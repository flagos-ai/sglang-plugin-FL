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

"""SGLang Platform Plugin — FlagGems-based multi-chip platform.

Registers as an SRTPlatform subclass via the `sglang.srt.platforms` entry_point.
Uses FlagGems DeviceDetector to identify hardware and provides device operations,
memory queries, distributed backend, and subsystem factory methods.

Activation logic:
  - Always activates (returns class path) regardless of hardware.
  - On NVIDIA: is_cuda_alike()=True, uses NCCL by default.
  - On non-NVIDIA (Ascend, etc.): is_cuda_alike()=False, uses hccl/flagcx.

Environment variables:
  SGLANG_FL_DIST_BACKEND=nccl|hccl|flagcx   Override distributed backend
  FLAGCX_PATH=<path>                         If set, default to flagcx backend
"""

import importlib
import logging
import os
from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import DeviceCapability, PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform

from sglang_fl.utils import has_stock_glm53_runtime

logger = logging.getLogger(__name__)

# Distributed backend mapping: vendor_name -> default backend
_DIST_BACKEND_MAP = {
    "nvidia": "nccl",
    "ascend": "hccl",
    "iluvatar": "nccl",
    "metax": "nccl",
    "cambricon": "cncl",
    "mthreads": "mccl",
    "thead": "nccl",
    "enflame": "eccl",
    "tsingmicro": "tccl",
    "hygon": "nccl",
}

# Attention backend mapping: vendor_name -> default backend
# The value must match a name registered in sglang.srt.layers.attention.attention_registry.
_ATTN_BACKEND_MAP = {
    "nvidia": "flashinfer",
    "ascend": "ascend",
    "mthreads": "fa3",
    "enflame": "fa3",
    # PPU's sgl_kernel.flash_attn imports sglang.srt.utils.is_ppu, which upstream
    # SGLang does not define, so fa3 cannot load on PPU; triton is validated.
    "thead": "triton",
    "kunlunxin": "kunlunxin",
    "iluvatar": "triton",
    "hygon": "hcu",
    "tsingmicro": "txda_oot",
    "metax": "triton",
}


class PlatformFL(SRTPlatform):
    """FlagGems-based multi-chip platform for SGLang.

    Provides device abstraction for NVIDIA, Ascend, Iluvatar, MetaX, etc.
    """

    _enum = PlatformEnum.OOT

    def __init__(self):
        super().__init__()
        from sglang_fl.utils import get_device_info

        info = get_device_info()
        if info is None:
            raise RuntimeError(
                "PlatformFL cannot initialize: DeviceDetector unavailable "
                "(flag_gems missing or hardware unrecognised)"
            )
        self._info = info
        self._vendor_name: str = info.vendor_name  # "nvidia", "ascend", ...
        self._device_type: str = info.device_type  # "cuda", "npu", ...
        self._dispatch_key: str = info.dispatch_key  # "CUDA", "NPU", ...
        self._device_count: int = info.device_count

        # Set class-level attributes expected by DeviceMixin
        self.device_name = self._device_type
        self.device_type = self._device_type
        if (
            self._device_type == "musa"
            and has_stock_glm53_runtime()
            and hasattr(self, "capabilities")
        ):
            self.capabilities = type(self.capabilities)(
                supports_triton=True,
                graph_capture=True,
            )

        # Resolve distributed backend
        self._dist_backend = self._resolve_dist_backend()

        logger.info(
            "PlatformFL initialized: vendor=%s, device=%s, dist_backend=%s, count=%d",
            self._vendor_name,
            self._device_type,
            self._dist_backend,
            self._device_count,
        )

    def _resolve_dist_backend(self) -> str:
        """Determine distributed backend from env or hardware detection."""
        # Explicit override
        env_backend = os.environ.get("SGLANG_FL_DIST_BACKEND", "").strip()
        if env_backend:
            return env_backend
        # FlagCX if available
        if "FLAGCX_PATH" in os.environ:
            return "flagcx"
        # Default by vendor
        return _DIST_BACKEND_MAP.get(self._vendor_name, "nccl")

    @property
    def vendor_name(self) -> str:
        return self._vendor_name

    # ------------------------------------------------------------------
    # Platform identity overrides
    # ------------------------------------------------------------------

    def is_cuda(self) -> bool:
        """True only for devices that can run NVIDIA CUDA kernels (sgl_kernel, flashinfer)."""
        # MetaX exposes torch.cuda but cannot run NVIDIA kernels; is_cuda_alike() stays True
        if self._vendor_name == "metax":
            return False
        return self._device_type == "cuda"

    def is_npu(self) -> bool:
        """Report the concrete device even though this is an OOT platform."""
        return self._device_type == "npu"

    def is_cuda_alike(self) -> bool:
        """True for devices that expose CUDA-compatible APIs."""
        # Iluvatar uses CUDA API but is not NVIDIA
        if self._vendor_name == "iluvatar":
            return False
        return self._device_type == "cuda"

    def is_out_of_tree(self) -> bool:
        return True

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        return (
            self._vendor_name == "mthreads"
            and self._device_type == "musa"
            and self._device_count > 0
            and algorithm == "EAGLE"
            and has_stock_glm53_runtime()
        )

    def support_mamba_cache_extra_buffer(self) -> bool:
        """Expose the snapshot support that SGLang enables for native MUSA."""
        if not (
            self._vendor_name == "mthreads"
            and self._device_type == "musa"
            and self._device_count > 0
            and has_stock_glm53_runtime()
        ):
            return False
        from sglang_fl.dispatch.backends.vendor.mthreads.patches.mamba_snapshot import (
            mamba_snapshots_available,
        )

        return mamba_snapshots_available()

    def get_compile_backend(self, mode: str | None = None):
        """Return the compilation backend for this platform.

        SGLang's NPU graph runner asks for ``npugraph_ex``. Because this
        platform remains ``PlatformEnum.OOT``, SGLang delegates compiler
        selection here instead of entering its built-in torchair branch.
        """
        if self._device_type == "npu":
            try:
                import torchair
                import torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce  # noqa: F401,E501
                from torchair.configs.compiler_config import CompilerConfig
            except ImportError as exc:
                raise ImportError(
                    "Ascend graph execution requires torchair for the SGLang "
                    "0.5.18 npugraph_ex compiler backend."
                ) from exc

            compiler_config = CompilerConfig()
            compiler_config.mode = "max-autotune"
            if mode == "npugraph_ex":
                compiler_config.mode = "reduce-overhead"
                compiler_config.debug.run_eagerly = True
            return torchair.get_npu_backend(compiler_config=compiler_config)

        if self._device_type == "txda":
            return "eager"
        return "inductor"

    def get_piecewise_backend_cls(self) -> type:
        """Return SGLang's CUDA piecewise compiler for NVIDIA only."""
        if self._vendor_name == "nvidia" and self._device_type == "cuda":
            from sglang.srt.compilation.cuda_piecewise_backend import (
                CUDAPiecewiseBackend,
            )

            return CUDAPiecewiseBackend
        return super().get_piecewise_backend_cls()

    # ------------------------------------------------------------------
    # Active methods (called by SGLang core)
    # ------------------------------------------------------------------

    def get_device_total_memory(self, device_id: int = 0) -> int:
        """Get total device memory in bytes."""
        if self._info.torch_device_fn is None:
            raise RuntimeError(f"No torch.{self._device_type} module available")
        props = self._info.torch_device_fn.get_device_properties(device_id)
        return props.total_memory

    def get_current_memory_usage(self, device: Optional[torch.device] = None) -> float:
        """Get current peak memory usage in bytes."""
        if self._info.torch_device_fn is None:
            return 0.0
        self._info.torch_device_fn.empty_cache()
        self._info.torch_device_fn.reset_peak_memory_stats(device)
        return self._info.torch_device_fn.max_memory_allocated(device)

    # ------------------------------------------------------------------
    # Planned methods (provide implementations for future core migration)
    # ------------------------------------------------------------------

    def get_device(self, local_rank: int) -> torch.device:
        # SGLang's ``utils.common.get_device()`` (no device id) falls back to
        # ``current_platform.get_device(None)`` and expects a device-type
        # *string* ("txda"); ServerArgs then calls ``.split(":")`` on it. This
        # is reached on TsingMicro when ``--device`` is not given (e.g.
        # ``python -m sglang.bench_offline_throughput``). Temporary,
        # tsingmicro-only fix; every other vendor and every rank-based call
        # keep returning a torch.device.
        if local_rank is None and self._vendor_name == "tsingmicro":
            return self._device_type
        return torch.device(self._device_type, local_rank)

    def set_device(self, device: torch.device) -> None:
        if self._info.torch_device_fn is not None:
            self._info.torch_device_fn.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return self._device_type

    def get_device_capability(self, device_id: int = 0) -> Optional[DeviceCapability]:
        if self._device_type == "cuda":
            major, minor = torch.cuda.get_device_capability(device_id)
            return DeviceCapability(major=major, minor=minor)
        # Non-CUDA devices don't have CUDA compute capability
        return None

    def empty_cache(self) -> None:
        if self._info.torch_device_fn is not None:
            self._info.torch_device_fn.empty_cache()

    def synchronize(self) -> None:
        if self._info.torch_device_fn is not None:
            self._info.torch_device_fn.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        if self._info.torch_device_fn is None:
            raise RuntimeError(f"No torch.{self._device_type} module available")
        return self._info.torch_device_fn.mem_get_info(device_id)

    def get_torch_distributed_backend_str(self) -> str:
        """Return the c10d backend used to bootstrap SGLang process groups.

        FlagCX is injected later through ``CommunicatorFL`` hooks; it is not a
        torch.distributed backend registered with c10d.  Keep the FlagCX
        selection in ``_dist_backend`` while bootstrapping with the existing
        per-vendor native backend.
        """
        if self._dist_backend == "flagcx":
            return _DIST_BACKEND_MAP.get(self._vendor_name, "nccl")
        return self._dist_backend

    def get_communicator_class(self) -> type | None:
        """Return FlagCX communicator class if flagcx backend is active."""
        if self._dist_backend == "flagcx":
            from sglang_fl.distributed.communicator import CommunicatorFL

            return CommunicatorFL
        return None

    # ------------------------------------------------------------------
    # SRTPlatform subsystem factory methods
    # ------------------------------------------------------------------

    def get_default_attention_backend(self) -> str:
        """Return attention backend name from the per-vendor map.

        Falls back to "torch_native" (PyTorch SDPA) for vendors not in the map.
        """
        return _ATTN_BACKEND_MAP.get(self._vendor_name, "torch_native")

    def get_graph_runner_cls(self) -> type:
        """Return graph runner class for this platform."""
        if self._device_type == "npu":
            from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
                NPUGraphRunner,
            )

            return NPUGraphRunner
        if self._device_type == "musa" and has_stock_glm53_runtime():
            from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
                DecodeCudaGraphRunner,
            )

            return DecodeCudaGraphRunner
        try:
            # SGLang >= 0.5.14 split the graph runner by execution phase.
            from sglang.srt.model_executor.runner import DecodeCudaGraphRunner

            return DecodeCudaGraphRunner
        except ImportError:
            # Compatibility for older SGLang versions that predate the split.
            from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

            return CudaGraphRunner

    def get_speculative_graph_runner_cls(self, algorithm: str, phase: str) -> type | None:
        if not self.supports_speculative_algorithm(algorithm):
            return None
        if phase == "draft_extend":
            from sglang.srt.runtime_context import attention_backends, get_spec

            spec = get_spec()
            prefill, decode = attention_backends()
            attention = decode if spec.speculative_attention_mode == "decode" else prefill
            backend = spec.speculative_draft_attention_backend or attention
            # The generic draft-worker resolver filters out DSA before selecting
            # the model worker. The extend backend uses the phase's DSA selection.
            if backend not in {"dsa", "nsa"}:
                return None
            from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
                EAGLEDraftExtendCudaGraphRunner,
            )

            return EAGLEDraftExtendCudaGraphRunner
        elif phase != "draft_decode":
            return None

        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
            EAGLEDraftCudaGraphRunner,
        )

        return EAGLEDraftCudaGraphRunner

    def get_mha_kv_pool_cls(self) -> type:
        if self._device_type == "npu":
            from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                NPUMHATokenToKVPool,
            )

            return NPUMHATokenToKVPool
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        return MHATokenToKVPool

    def get_mla_kv_pool_cls(self) -> type:
        if self._device_type == "npu":
            from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                NPUMLATokenToKVPool,
            )

            return NPUMLATokenToKVPool
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        return MLATokenToKVPool

    def get_dsa_kv_pool_cls(self) -> type:
        """Return the DSA KV pool (named NSA before SGLang 0.5.13)."""
        if self._device_type == "npu":
            from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                NPUMLATokenToKVPool,
            )

            return NPUMLATokenToKVPool
        try:
            from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

            return DSATokenToKVPool
        except ImportError:
            from sglang.srt.mem_cache.memory_pool import NSATokenToKVPool

            return NSATokenToKVPool

    # Compatibility entry point used by SGLang <= 0.5.12.
    def get_nsa_kv_pool_cls(self) -> type:
        return self.get_dsa_kv_pool_cls()

    def get_paged_allocator_cls(self) -> type:
        if self._device_type == "npu":
            from sglang_fl.dispatch.backends.vendor.ascend.allocator import (
                AscendPagedTokenToKVPoolAllocator,
            )

            return AscendPagedTokenToKVPoolAllocator

        from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator

        return PagedTokenToKVPoolAllocator

    # ------------------------------------------------------------------
    # Capability flags
    # ------------------------------------------------------------------

    def support_cuda_graph(self) -> bool:
        """Whether this device exposes a graph-capture API.

        - cuda: native torch.cuda.CUDAGraph
        - npu:  torch.npu.NPUGraph (via NPUGraphRunner override)
        - musa: torch_musa proxies torch.cuda.CUDAGraph, so the default
                CudaGraphRunner works unchanged
        - gcu:  CudaGraphRunner overrides _capture_graph
        """
        return self._device_type in ("cuda", "npu", "musa", "gcu")

    def support_piecewise_cuda_graph(self) -> bool:
        return self._vendor_name == "nvidia" and self._device_type == "cuda"

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device).partition(":")[0] != self._device_type:
            return False
        # TXDA ("txda"; the old entry "tsingmicro" is the vendor name and never
        # matched): torch_txda's pin_memory() returns an unpinned tensor
        # (is_pinned() stays False), so SGLang's pinned non_blocking copies
        # would gain nothing. Keep it off, as in every validated run.
        return self._device_type in ("cuda", "npu", "xpu", "musa")

    def supports_fp8(self) -> bool:
        if self._device_type == "cuda":
            cap = self.get_device_capability()
            return cap is not None and cap >= DeviceCapability(8, 9)
        return False

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init_backend(self) -> None:
        """One-time backend initialization in each worker.

        Auto-imports ``vendor/<vendor_name>/register_platform.py`` if present —
        that module is where vendor-specific ``@register_attention_backend``
        decorators live, which inject OOT backends into sglang's
        ``ATTENTION_BACKENDS`` dict. See ``vendor/template/`` for a skeleton.
        """
        vendor_module = (
            f"sglang_fl.dispatch.backends.vendor.{self._vendor_name}.register_platform"
        )
        try:
            importlib.import_module(vendor_module)
            status = "loaded"
        except ImportError:
            status = "absent"
        logger.info(
            "PlatformFL init_backend: vendor=%s, device=%s, vendor_module=%s",
            self._vendor_name,
            self._device_type,
            status,
        )

    # ------------------------------------------------------------------
    # BaseFusedOp / MultiPlatformOp integration
    # ------------------------------------------------------------------

    def get_dispatch_key_name(self) -> str:
        """Return the platform fallback key used by SGLang fused operators.

        SGLang 0.5.18 resolves BaseFusedOp without calling the legacy
        ``dispatch_forward`` hook.  NVIDIA therefore uses ``cuda`` so ops not
        overridden by sglang-plugin-FL retain their native CUDA implementation;
        registered FL bridges still take precedence in the OOT registry.

        Ascend, MUSA and Hygon retain their native vendor paths for operators
        outside the FL bridge set. Hygon DTK exposes the CUDA API, but HIP
        builds must prefer forward_hip before forward_cuda.
        """
        if self._vendor_name == "hygon":
            return "hip" if getattr(torch.version, "hip", None) is not None else "cuda"
        return {"nvidia": "cuda", "ascend": "npu", "mthreads": "musa"}.get(
            self._vendor_name, "oot"
        )

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply platform-specific defaults to server arguments.

        NVIDIA is skipped — sglang's own defaulting handles it. For other vendors,
        if the user didn't pick an attention backend, fill from _ATTN_BACKEND_MAP.
        """
        if self._vendor_name == "iluvatar":
            from sglang_fl.dispatch.backends.vendor.iluvatar.runtime_config import (
                apply_iluvatar_runtime_defaults,
            )

            apply_iluvatar_runtime_defaults(server_args)
        if self._vendor_name == "ascend":
            from sglang_fl.dispatch.backends.vendor.ascend.runtime_config import (
                apply_ascend_runtime_defaults,
            )

            apply_ascend_runtime_defaults(server_args)
        if self._vendor_name == "mthreads":
            from sglang_fl.dispatch.backends.vendor.mthreads.runtime_config import (
                apply_musa_runtime_defaults,
            )

            apply_musa_runtime_defaults(server_args)
        if self._vendor_name == "tsingmicro":
            from sglang_fl.dispatch.backends.vendor.tsingmicro.runtime_config import (
                apply_tsingmicro_runtime_defaults,
            )

            apply_tsingmicro_runtime_defaults(server_args)
        if self._vendor_name == "thead":
            from sglang_fl.dispatch.backends.vendor.thead.runtime_config import (
                apply_thead_runtime_defaults,
            )

            apply_thead_runtime_defaults(server_args)
        if self._vendor_name == "kunlunxin":
            server_args.mm_attention_backend = "sdpa"
            server_args.disable_cuda_graph = False
        if self._vendor_name == "nvidia":
            return
        if (
            self._vendor_name == "metax"
            and getattr(server_args, "mm_attention_backend", None) is None
        ):
            # Without flash_attn, vision SDPA falls back to the math path, which
            # FlagGems turns into per-shape bmm autotuning. Use SGLang's triton
            # vision attention (compiled by FlagTree) instead.
            server_args.mm_attention_backend = "triton_attn"
        if self._device_type == "gcu":
            server_args.device = "gcu"
            server_args.attention_backend = "fa3"
            server_args.mm_attention_backend = "fa3"
            server_args.page_size = 64
            server_args.watchdog_timeout = 100000
            server_args.disable_radix_cache = True
            return
        if (
            not hasattr(server_args, "attention_backend")
            or server_args.attention_backend is None
        ):
            server_args.attention_backend = self.get_default_attention_backend()
