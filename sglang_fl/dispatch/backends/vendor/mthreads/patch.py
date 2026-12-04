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

from __future__ import annotations

import logging
import os
from functools import wraps

logger = logging.getLogger(__name__)

_patches_applied = False

_MUSA_FP32_TP_ALLREDUCE = os.environ.get(
    "SGLANG_MUSA_FP32_TP_ALLREDUCE", "0"
).lower() in ("1", "true")


def _patch_pp_send_recv_order() -> None:
    try:
        from sglang.srt.managers import scheduler_pp_mixin
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    except Exception as e:
        logger.warning("MUSA PP send/recv order patch skipped: %s", e)
        return

    import torch

    SchedulerPPMixin = scheduler_pp_mixin.SchedulerPPMixin
    can_skip_output_comm = getattr(scheduler_pp_mixin, "_pp_can_skip_output_comm", None)
    orig_fn = SchedulerPPMixin._pp_send_recv_and_preprocess_output_tensors

    @wraps(orig_fn)
    def pp_send_recv_and_preprocess_output_tensors_with_musa_order(
        self,
        next_first_rank_mb_id,
        next_mb_id,
        mbs,
        mb_metadata,
        last_rank_comm_queue,
        pp_outputs,
    ):
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        def _do_send():
            return self._pp_send_output_to_next_stage(
                next_first_rank_mb_id,
                mbs,
                last_rank_comm_queue,
                pp_outputs,
            )

        def _do_recv():
            nonlocal next_pp_outputs, batch_result, d2h_event
            target = mbs[next_mb_id]
            if target is None or target.forward_mode.is_prebuilt():
                return
            if can_skip_output_comm is not None and can_skip_output_comm(target):
                next_pp_outputs, batch_result, d2h_event = (
                    self._pp_make_skip_output_result(target, mb_metadata[next_mb_id])
                )
                return
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                next_pp_outputs = PPProxyTensors(self._pp_recv_dict_from_prev_stage())
            with self.copy_stream_ctx:
                self.copy_stream.wait_stream(self.schedule_stream)
                batch_result = self._pp_prep_batch_result(
                    target, mb_metadata[next_mb_id], next_pp_outputs
                )
                d2h_event = self.device_module.Event()
                d2h_event.record(self.device_module.current_stream())

        # SGLang 0.5.18 moved scheduler ranks into ParallelState (`ps`).
        parallel_state = getattr(self, "ps", self)
        if (parallel_state.pp_rank % 2) == 0:
            send_output_work = _do_send()
            _do_recv()
        else:
            _do_recv()
            send_output_work = _do_send()

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    SchedulerPPMixin._pp_send_recv_and_preprocess_output_tensors = (
        pp_send_recv_and_preprocess_output_tensors_with_musa_order
    )
    logger.info("MUSA PP send/recv ordering patch applied")


def _patch_pp_launch_batch_add_sync() -> None:
    try:
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
    except Exception as e:
        logger.warning("MUSA PP launch sync patch skipped: %s", e)
        return

    orig_fn = SchedulerPPMixin._pp_launch_batch

    @wraps(orig_fn)
    def pp_launch_batch_with_forward_stream_sync(self, *args, **kwargs):
        result, event = orig_fn(self, *args, **kwargs)
        self.forward_stream.synchronize()
        return result, event

    SchedulerPPMixin._pp_launch_batch = pp_launch_batch_with_forward_stream_sync
    logger.info("MUSA PP launch forward_stream sync patch applied")


def _patch_multimodal_mask() -> None:
    try:
        from importlib import import_module

        from sglang.srt.managers import mm_utils

        # 0.5.18 re-exports this function from mm_schedule. Patch the module
        # owning its globals, where the mask helper is actually looked up.
        mask_module = import_module(mm_utils.get_embedding_and_mask.__module__)
    except Exception as e:
        logger.warning("MUSA multimodal mask patch skipped: %s", e)
        return

    import torch

    def _get_multimodal_mask_loop(
        input_ids: torch.Tensor, placeholder_tensor: torch.Tensor
    ) -> torch.Tensor:
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token in placeholder_tensor:
            mask |= input_ids == token
        return mask.unsqueeze(-1)

    mask_module._get_multimodal_mask = _get_multimodal_mask_loop
    logger.info("MUSA multimodal mask patch applied to %s", mask_module.__name__)


def _patch_communication_op_fp32_all_reduce() -> None:
    """Patch communication_op.py TP all-reduce functions to use FP32 accumulation.

    Wraps tensor_model_parallel_all_reduce, attention_tensor_model_parallel_all_reduce,
    and moe_tensor_model_parallel_all_reduce to convert BF16 inputs to FP32 before
    all-reduce and convert back to BF16 after.

    Also updates selected imported references in consuming modules.
    """
    try:
        import sglang.srt.distributed as dist_pkg
        import sglang.srt.distributed.communication_op as comm_op
        import sglang.srt.layers.communicator as communicator
    except Exception as e:
        logger.warning("MUSA FP32 communication_op patch skipped: %s", e)
        return

    import torch

    def _tp_all_reduce_fp32(group, input_: torch.Tensor) -> torch.Tensor:
        if input_.dtype == torch.bfloat16:
            reduced = group.all_reduce(input_.float())
            return reduced.to(dtype=input_.dtype)
        return group.all_reduce(input_)

    def tensor_model_parallel_all_reduce_fp32(input_: torch.Tensor) -> torch.Tensor:
        from sglang.srt.distributed.parallel_state import get_tp_group

        return _tp_all_reduce_fp32(get_tp_group(), input_)

    def attention_tensor_model_parallel_all_reduce_fp32(
        input_: torch.Tensor,
    ) -> torch.Tensor:
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

        return _tp_all_reduce_fp32(get_attn_tp_group(), input_)

    def moe_tensor_model_parallel_all_reduce_fp32(
        input_: torch.Tensor,
    ) -> torch.Tensor:
        from sglang.srt.distributed.parallel_state import get_moe_tp_group

        return _tp_all_reduce_fp32(get_moe_tp_group(), input_)

    # Patch source module, the re-exported references in the package __init__, and
    # the names already bound by eager importers.
    for mod in (comm_op, dist_pkg, communicator):
        mod.tensor_model_parallel_all_reduce = tensor_model_parallel_all_reduce_fp32
        mod.attention_tensor_model_parallel_all_reduce = (
            attention_tensor_model_parallel_all_reduce_fp32
        )
        mod.moe_tensor_model_parallel_all_reduce = (
            moe_tensor_model_parallel_all_reduce_fp32
        )

    _modules_to_patch = [
        "sglang.srt.lora.layers",
        "sglang.srt.lora.triton_ops.fused_moe_lora_kernel",
    ]
    for mod_name in _modules_to_patch:
        try:
            mod = __import__(mod_name, fromlist=[""])
        except ImportError:
            continue
        if hasattr(mod, "tensor_model_parallel_all_reduce"):
            mod.tensor_model_parallel_all_reduce = tensor_model_parallel_all_reduce_fp32

    logger.info("MUSA FP32 communication_op all-reduce patch applied")


def _patch_parallel_state_fp32_reduce_scatter() -> None:
    """Patch GroupCoordinator.reduce_scatter_tensor to use FP32 accumulation.

    Converts BF16 inputs to FP32 before reduce-scatter and converts back to BF16 after.
    """
    try:
        from sglang.srt.distributed.parallel_state import GroupCoordinator
    except Exception as e:
        logger.warning("MUSA FP32 parallel_state patch skipped: %s", e)
        return

    import torch

    orig_reduce_scatter_tensor = GroupCoordinator.reduce_scatter_tensor

    @wraps(orig_reduce_scatter_tensor)
    def reduce_scatter_tensor_fp32(self, output: torch.Tensor, input: torch.Tensor):
        if input.dtype == torch.bfloat16:
            fp32_output = torch.empty_like(output, dtype=torch.float32)
            self._reduce_scatter_tensor(fp32_output, input.float())
            output.copy_(fp32_output.to(dtype=output.dtype))
            return
        orig_reduce_scatter_tensor(self, output, input)

    GroupCoordinator.reduce_scatter_tensor = reduce_scatter_tensor_fp32
    logger.info("MUSA FP32 parallel_state reduce_scatter patch applied")


def _patch_flagcx_fp32_all_reduce() -> None:
    """Cover eager-bound vision reductions routed through the FlagCX hook."""
    import torch

    from sglang_fl.distributed.communicator import CommunicatorFL

    original = CommunicatorFL.all_reduce

    @wraps(original)
    def all_reduce_fp32(self, input_: torch.Tensor) -> torch.Tensor:
        if (
            input_.device.type == "musa"
            and input_.dtype == torch.bfloat16
            and input_.ndim == 3
        ):
            # Vision embedding/linear layers bind communication_op functions
            # before the source-module patch. The active FlagCX hook also
            # bypasses GroupCoordinator's original method, so cover its actual
            # communicator entry point and retain the in-place return contract.
            # Qwen vision uses [images, patches, channels]. Limit this extra
            # coverage to that layout: promoting every 2D text-layer reduction
            # regressed cross-node Dense TP4 on this MUSA/FlagCX stack. Existing
            # source-level FP32 reductions remain unchanged.
            reduced = original(self, input_.float())
            input_.copy_(reduced)
            return input_
        return original(self, input_)

    CommunicatorFL.all_reduce = all_reduce_fp32
    logger.info("MUSA FP32 FlagCX vision all-reduce patch applied")


def _patch_fp32_tp_all_reduce() -> None:
    """Apply all FP32 TP all-reduce patches when SGLANG_MUSA_FP32_TP_ALLREDUCE=1."""
    if not _MUSA_FP32_TP_ALLREDUCE:
        logger.info(
            "MUSA FP32 TP all-reduce: disabled "
            "(set SGLANG_MUSA_FP32_TP_ALLREDUCE=1 to enable)"
        )
        return

    _patch_communication_op_fp32_all_reduce()
    _patch_flagcx_fp32_all_reduce()
    _patch_parallel_state_fp32_reduce_scatter()
    logger.info("MUSA FP32 TP all-reduce patches applied")


def _patch_vision_flash_attention() -> None:
    """Bind the varlen entry point used by VisionFlash3Attention on MUSA."""
    from sglang.srt.layers.attention import vision

    # 0.5.18 changed VisionFlash3Attention to call flash_attn_func, but only
    # binds that name in the CUDA branch. MUSA still imports the real varlen
    # implementation, which accepts the same packed Q/K/V and sequence lengths.
    if not hasattr(vision, "flash_attn_func"):
        vision.flash_attn_func = vision.flash_attn_varlen_func
        logger.info("MUSA vision FA3 varlen entry point installed")


def _patch_gdn_packed_decode_precision() -> None:
    """Backport SGLang's FP32 packed GDN beta calculation on MUSA."""
    from importlib.metadata import version

    from .runtime_config import (
        install_gdn_packed_decode_backport,
        needs_gdn_packed_decode_backport,
    )

    sglang_version = version("sglang")
    if not needs_gdn_packed_decode_backport(sglang_version):
        return

    try:
        from sglang.kernels.ops.attention.fla import fused_recurrent

        from .impl.gdn_precision import (
            fused_recurrent_gated_delta_rule_packed_decode_kernel_musa,
        )
    except ImportError as e:
        logger.warning("MUSA packed GDN precision backport skipped: %s", e)
        return

    if install_gdn_packed_decode_backport(
        fused_recurrent,
        fused_recurrent_gated_delta_rule_packed_decode_kernel_musa,
        sglang_version,
    ):
        logger.warning(
            "MUSA backported SGLang's FP32 beta fix for GDN packed decode; "
            "the packed fast path remains enabled"
        )
    else:
        logger.warning(
            "MUSA did not apply the SGLang 0.5.18 GDN precision backport "
            "because the installed packed kernel source did not match"
        )


def _apply_glm53_patches() -> None:
    from .patches.decode_hicache import setup_decode_hicache
    from .patches.decode_storage_admission import setup_decode_storage_admission
    from .patches.deepep_init import setup_deepep_init
    from .patches.dsa_fa3 import apply_dsa_fa3_patches
    from .patches.dsa_multistep_metadata import apply_musa_dsa_multistep_metadata_patch
    from .patches.eagle_draft_chain import setup_eagle_draft_chain
    from .patches.eagle_greedy import apply_eagle_greedy_patch
    from .patches.fp8_cache_scale import apply_fp8_cache_scale_patch
    from .patches.fp8_eager_prefill_moe import setup_fp8_eager_prefill_moe
    from .patches.fp8_prefill_moe import setup_fp8_prefill_moe
    from .patches.graph_allocator import apply_graph_allocator_patch
    from .patches.group_quant import setup_group_quant
    from .patches.glm53_flagcx_pcp import install_glm53_flagcx_pcp
    from .patches.hc_prenorm import apply_hc_prenorm_patch
    from .patches.hicache_direct_io import apply_hicache_direct_io_patch
    from .patches.hicache_host_alloc import setup_hicache_host_alloc
    from .patches.inductor_bench import apply_inductor_bench_patch
    from .patches.kpool import apply_kpool_patches
    from .patches.kda_verify_launch import setup_kda_verify_launch
    from .patches.lm_head import apply_lm_head_patch
    from .patches.mamba_snapshot import apply_mamba_snapshot_patches
    from .patches.masked_swiglu import setup_masked_swiglu
    from .patches.mhc_input_scatter import setup_musa_mhc_input_scatter
    from .patches.mhc_post import setup_mhc_post
    from .patches.moe_router import setup_moe_router
    from .patches.nextn_prefill_tail import install_nextn_prefill_tail
    from .patches.pd_interlock import apply_pd_interlock_patches
    from .patches.pcp_reorder_rows import setup_pcp_reorder
    from .patches.prefill_cache import setup_prefill_cache
    from .patches.prefill_chunk_limit import apply_prefill_chunk_limit_patch
    from .patches.prefill_graph import setup_prefill_capture_scope
    from .patches.radix_checkpoint import apply_radix_checkpoint_patch
    from .patches.swiglu_clamp import apply_swiglu_clamp_patch
    from .patches.verify_moe_dispatch import setup_musa_verify_fp8_moe

    setup_decode_hicache()
    setup_decode_storage_admission()
    apply_dsa_fa3_patches()
    install_glm53_flagcx_pcp()
    apply_musa_dsa_multistep_metadata_patch()
    setup_deepep_init()
    apply_eagle_greedy_patch()
    setup_eagle_draft_chain()
    apply_fp8_cache_scale_patch()
    setup_prefill_capture_scope()
    setup_fp8_prefill_moe()
    setup_fp8_eager_prefill_moe()
    setup_musa_verify_fp8_moe()
    apply_graph_allocator_patch()
    setup_group_quant()
    apply_hc_prenorm_patch()
    apply_hicache_direct_io_patch()
    setup_hicache_host_alloc()
    apply_inductor_bench_patch()
    apply_kpool_patches()
    setup_kda_verify_launch()
    apply_lm_head_patch()
    apply_mamba_snapshot_patches()
    setup_masked_swiglu()
    setup_mhc_post()
    setup_musa_mhc_input_scatter()
    setup_moe_router()
    install_nextn_prefill_tail()
    apply_pd_interlock_patches()
    setup_pcp_reorder()
    setup_prefill_cache()
    apply_prefill_chunk_limit_patch()
    apply_radix_checkpoint_patch()
    apply_swiglu_clamp_patch()


def apply_musa_patches() -> None:
    global _patches_applied
    if _patches_applied:
        return

    from sglang_fl.utils import has_stock_glm53_runtime

    from .triton_compat import patch_triton_pdl_symbols
    from .lifecycle import apply_musa_lifecycle_patches

    glm53_runtime = has_stock_glm53_runtime()
    patch_triton_pdl_symbols()
    if not glm53_runtime:
        _patch_gdn_packed_decode_precision()
    _patch_vision_flash_attention()
    _patch_pp_send_recv_order()
    _patch_pp_launch_batch_add_sync()
    _patch_multimodal_mask()
    _patch_fp32_tp_all_reduce()
    if glm53_runtime:
        _apply_glm53_patches()
    else:
        apply_musa_lifecycle_patches()
    _patches_applied = True
    logger.info("All MUSA PP patches applied successfully")


apply_musa_patches()
