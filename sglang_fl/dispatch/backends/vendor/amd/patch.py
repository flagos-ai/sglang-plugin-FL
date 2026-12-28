# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AMD ROCm patches for sglang's Triton fused-MoE runner and the PP receive path.

On ROCm, sglang's fused MoE calls sgl_kernel for moe_align_block_size and the
gated activations. sgl_kernel's ROCm build only targets the archs below, so on
other AMD GPUs (e.g. Radeon gfx1201) these calls are routed to FlagGems' Triton
kernels instead. The arch is checked on first call, when the device is known.

With pipeline parallelism over FlagCX, CommunicatorFL.recv_tensor_dict
reassembles TP-sliced tensors with an all_gather on the attention-TP group. It
runs on the scheduling stream, while the other micro-batch's CUDA graph may
still be running collectives on the same FlagCX communicator; on ROCm this
deadlocks (plain RCCL does the same). The attention-TP group therefore gets a
second FlagCX communicator that only this all_gather uses.

hipBLASLt, which serves the dense GEMMs (nn.Linear) on ROCm, is not batch
invariant by default: StaggerU starts each tile's K loop at an offset that
depends on the tile's position, and split-K solutions (which need workspace) are
picked by batch size. The same request can then give different tokens depending
on what it is batched with. TENSILE_DISABLE_STAGGERU=1 and
HIPBLASLT_WORKSPACE_SIZE=1 turn both off. They are read once per process, at its
first GEMM, so they are set here at plugin load; values already in the
environment win. SGLANG_FL_AMD_BATCH_INVARIANT_GEMM=0 keeps the vendor defaults.
"""

import functools
import importlib
import logging
import os

import torch

logger = logging.getLogger(__name__)

_SGL_KERNEL_ROCM_ARCHS = ("gfx942", "gfx950")
_use_flaggems_cache = {}


def _use_flaggems(device: torch.device) -> bool:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _use_flaggems_cache:
        arch = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
        _use_flaggems_cache[index] = arch not in _SGL_KERNEL_ROCM_ARCHS
        if _use_flaggems_cache[index]:
            logger.info(
                "fused MoE on %s: using FlagGems kernels instead of sgl_kernel", arch
            )
    return _use_flaggems_cache[index]


def _wrap_moe_align_block_size(original):
    def moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer=None,
        pad_sorted_token_ids=False,
    ):
        if not _use_flaggems(topk_ids.device):
            return original(
                topk_ids,
                num_experts,
                block_size,
                sorted_token_ids,
                experts_ids,
                num_tokens_post_pad,
                cumsum_buffer,
                pad_sorted_token_ids,
            )
        from flag_gems.fused.moe_align_block_size import moe_align_block_size_triton

        # FlagGems always fills unused sorted_token_ids slots with topk_ids.numel().
        moe_align_block_size_triton(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
        )

    return moe_align_block_size


def _wrap_silu_and_mul(original):
    def silu_and_mul(input, out, **kwargs):
        if kwargs or not _use_flaggems(input.device):
            return original(input, out, **kwargs)
        from flag_gems.fused.silu_and_mul import silu_and_mul_out

        d = input.shape[-1] // 2
        return silu_and_mul_out(input[..., :d], input[..., d:], out)

    return silu_and_mul


def _wrap_gelu_and_mul(original):
    def gelu_and_mul(input, out, **kwargs):
        if kwargs or not _use_flaggems(input.device):
            return original(input, out, **kwargs)
        from flag_gems.fused.gelu_and_mul import gelu_and_mul as gems_gelu_and_mul

        d = input.shape[-1] // 2
        out.copy_(gems_gelu_and_mul(input[..., :d], input[..., d:], "none"))
        return out

    return gelu_and_mul


_PATCHES = (
    ("moe_align_block_size", "sgl_moe_align_block_size", _wrap_moe_align_block_size),
    ("fused_moe", "silu_and_mul", _wrap_silu_and_mul),
    ("fused_moe", "gelu_and_mul", _wrap_gelu_and_mul),
)


_GC_TARGET = "sglang.srt.distributed.parallel_state.GroupCoordinator"
_PP_RECV_COMM = "_flagos_amd_pp_recv_comm"
_pp_recv_patched = False


class _PPRecvAllGatherGroup:
    """The attention-TP group as recv_tensor_dict sees it, with its all_gather
    on the group's PP-receive communicator."""

    def __init__(self, group, comm):
        self.world_size = group.world_size
        self.rank_in_group = group.rank_in_group
        self._comm = comm

    def _all_gather_into_tensor(self, output, input_):
        self._comm.all_gather(output, input_)


def _wrap_recv_tensor_dict(original):
    @functools.wraps(original)
    def recv_tensor_dict(self, src, recv_object_fn, all_gather_group=None):
        comm = getattr(all_gather_group, _PP_RECV_COMM, None)
        if comm is not None:
            all_gather_group = _PPRecvAllGatherGroup(all_gather_group, comm)
        return original(self, src, recv_object_fn, all_gather_group=all_gather_group)

    return recv_tensor_dict


def _create_pp_recv_comm(result, group, *args, **kwargs):
    """AFTER hook on GroupCoordinator.__init__.

    The PP group is created after the attention-TP group, on every rank and
    before the KV cache is sized, so creating the communicator here is collective
    over the attention-TP group.
    """
    # Ranks of one attention-TP group sit in different PP groups, so nothing
    # PP-group-local may decide whether this collective creation happens.
    if not getattr(group, "unique_name", "").startswith("pp:"):
        return
    if getattr(group, "world_size", 1) <= 1:
        return
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    try:
        attn_tp_group = get_attn_tp_group()
    except AssertionError as e:
        logger.warning(
            "AMD PP receive: attention-TP group not initialized when the PP group "
            "was created; the PP receive all_gather keeps the shared FlagCX "
            "communicator and can hang under concurrency with CUDA graphs (%s)",
            e,
        )
        return
    tp_flagcx = getattr(
        getattr(attn_tp_group, "fl_communicator", None), "_flagcx_comm", None
    )
    if not tp_flagcx or tp_flagcx.disabled:
        return
    if getattr(attn_tp_group, _PP_RECV_COMM, None) is not None:
        return
    from sglang_fl.distributed.device_communicators.flagcx import FlagCXCommunicator

    comm = FlagCXCommunicator(
        group=attn_tp_group.cpu_group, device=attn_tp_group.device
    )
    if not comm.available:
        raise RuntimeError(
            "FlagCX communicator for the PP receive all_gather failed to "
            f"initialize (world_size={attn_tp_group.world_size})"
        )
    setattr(attn_tp_group, _PP_RECV_COMM, comm)
    logger.info(
        "AMD PP receive: FlagCX communicator for the all_gather created "
        "(world_size=%d, rank=%d)",
        attn_tp_group.world_size,
        attn_tp_group.rank_in_group,
    )


def _patch_pp_recv_all_gather() -> None:
    global _pp_recv_patched
    if _pp_recv_patched:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from sglang_fl.distributed.communicator import CommunicatorFL

    CommunicatorFL.recv_tensor_dict = _wrap_recv_tensor_dict(
        CommunicatorFL.recv_tensor_dict
    )
    HookRegistry.register(
        f"{_GC_TARGET}.__init__", _create_pp_recv_comm, HookType.AFTER
    )
    _pp_recv_patched = True


def _set_hipblaslt_batch_invariant_env() -> None:
    flag = os.environ.get("SGLANG_FL_AMD_BATCH_INVARIANT_GEMM", "1").strip().lower()
    if flag in ("0", "false", "off"):
        return
    os.environ.setdefault("TENSILE_DISABLE_STAGGERU", "1")
    os.environ.setdefault("HIPBLASLT_WORKSPACE_SIZE", "1")
    logger.info(
        "AMD hipBLASLt: TENSILE_DISABLE_STAGGERU=%s HIPBLASLT_WORKSPACE_SIZE=%s",
        os.environ["TENSILE_DISABLE_STAGGERU"],
        os.environ["HIPBLASLT_WORKSPACE_SIZE"],
    )


def patch() -> None:
    if torch.version.hip is None:
        return
    _set_hipblaslt_batch_invariant_env()
    # import_module, not "import a.b.c as m": the triton_utils package re-exports
    # functions with the same names as these submodules.
    pkg = "sglang.srt.layers.moe.moe_runner.triton_utils"
    for module_name, attr, wrap in _PATCHES:
        try:
            module = importlib.import_module(f"{pkg}.{module_name}")
            original = getattr(module, attr)
        except (ImportError, AttributeError) as e:
            logger.warning(
                "AMD fused MoE patch: %s.%s not patched (%s)", module_name, attr, e
            )
            continue
        if getattr(original, "_flagos_amd_patched", False) is True:
            continue
        wrapped = wrap(original)
        wrapped._flagos_amd_patched = True
        setattr(module, attr, wrapped)
    logger.info("AMD fused MoE patch applied")
    _patch_pp_recv_all_gather()


patch()
