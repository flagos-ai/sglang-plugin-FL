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

"""FlagCX-based OOT communicator for SGLang plugin.

Replaces torch.distributed collective ops with FlagCX API calls,
enabling cross-platform distributed communication on domestic chips.

Adapted from vllm-plugin-FL's PyFlagcxCommunicator pattern:
  https://github.com/flagos-ai/vllm-plugin-FL

Usage with an installed FlagCX wheel:
  SGLANG_FL_DIST_BACKEND=flagcx python -m sglang.launch_server ...

Set FLAGCX_PATH to use a source build of libflagcx.so at build/lib/libflagcx.so.
Use the source tree's Python wrapper when present, or the installed FlagCX
API for source builds that ship their bindings in a package.
"""

import contextlib
import ctypes
import importlib.util
import logging
import os
import sys
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import find_spec

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_FLAGCX_API_MODULE = "_sglang_fl_flagcx_api"


def _load_standalone_api_file(api_file: str):
    """Load src/flagcx/api.py standalone without executing flagcx/__init__.py."""
    module = sys.modules.get(_FLAGCX_API_MODULE)
    if module is not None and getattr(module, "__file__", None) == api_file:
        return module
    spec = importlib.util.spec_from_file_location(_FLAGCX_API_MODULE, api_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {api_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_FLAGCX_API_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_FLAGCX_API_MODULE, None)
        raise
    return module


def _import_flagcx_api():
    """Prefer the packaged API, retaining the legacy source-tree layout."""
    spec = find_spec("flagcx")
    if spec is not None and spec.submodule_search_locations is not None:
        if (
            PathFinder.find_spec("flagcx.api", spec.submodule_search_locations)
            is not None
        ):
            return import_module("flagcx.api")
    return import_module("plugin.interservice.flagcx_wrapper")


def _import_source_flagcx_api():
    """Import the API used with a library under an explicit FLAGCX_PATH."""
    flagcx_path = os.getenv("FLAGCX_PATH")
    if not flagcx_path:
        raise RuntimeError(
            "FLAGCX_PATH environment variable is not set. "
            "Set it to the FlagCX installation directory."
        )
    if not os.path.isdir(flagcx_path):
        raise RuntimeError(f"FLAGCX_PATH={flagcx_path} is not a valid directory.")

    if flagcx_path not in sys.path:
        sys.path.append(flagcx_path)

    # A legacy source build may coexist with a wheel for a different adaptor.
    wrapper_path = os.path.join(
        flagcx_path, "plugin", "interservice", "flagcx_wrapper.py"
    )
    if os.path.isfile(wrapper_path):
        return import_module("plugin.interservice.flagcx_wrapper")

    # FlagCX#645 moved the ctypes wrapper to src/flagcx/api.py. Load it
    # standalone when present in the source checkout so we do not trigger
    # flagcx/__init__.py (which loads the torch backend _C.so).
    api_file = os.path.join(flagcx_path, "src", "flagcx", "api.py")
    if os.path.isfile(api_file):
        return _load_standalone_api_file(api_file)

    return _import_flagcx_api()


def _import_flagcx_wrapper():
    """Return the source wrapper symbols used by existing callers."""
    api = _import_source_flagcx_api()
    return (
        api.FLAGCXLibrary,
        api.buffer_type,
        api.flagcxComm_t,
        api.flagcxDataTypeEnum,
        api.flagcxRedOpTypeEnum,
        api.flagcxUniqueId,
    )


def _load_collective_api():
    flagcx_path = os.getenv("FLAGCX_PATH")
    if flagcx_path:
        api = _import_source_flagcx_api()
        library_path = os.path.join(flagcx_path, "build", "lib", "libflagcx.so")
    else:
        from flagcx import api

        library_path = os.path.join(
            os.path.dirname(api.__file__), "lib", "libflagcx.so"
        )
    return api, library_path


class FlagCXCommunicator:
    """OOT communicator using FlagCX as the communication backend.

    Follows the same pattern as vllm-plugin-FL's PyFlagcxCommunicator:
    - Loads libflagcx.so via FLAGCXLibrary
    - Initializes FlagCX communicator via flagcxGetUniqueId + flagcxCommInitRank
    - Overrides all_reduce/reduce_scatter/all_gather to use FlagCX API
    """

    disabled: bool = False

    def __init__(self, group, device):
        self.group = group
        self.device = device

        self.available = False

        self._stream_cache = {}
        self._npu_comm_stream = None

        try:
            self._flagcx_api, library_path = _load_collective_api()
            self._buffer_type = self._flagcx_api.buffer_type
            self._dtype_enum = self._flagcx_api.flagcxDataTypeEnum
            self._redop_enum = self._flagcx_api.flagcxRedOpTypeEnum
        except Exception as e:
            logger.warning(
                f"FlagCX wrapper import failed: {e}. Falling back to torch.distributed."
            )
            self.disabled = True
            return

        try:
            self.flagcx = self._flagcx_api.FLAGCXLibrary(library_path)
        except Exception as e:
            logger.warning(f"Failed to load libflagcx.so from {library_path}: {e}")
            self.disabled = True
            return

        # Get rank/world_size from the process group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)

        if self.world_size <= 1:
            self.disabled = True
            return

        # Initialize FlagCX unique ID (rank 0 generates, then broadcast)
        if self.rank == 0:
            self.unique_id = self.flagcx.flagcxGetUniqueId()
        else:
            self.unique_id = self._flagcx_api.flagcxUniqueId()

        # Broadcast unique ID via torch.distributed (using the CPU group)
        tensor = torch.ByteTensor(list(self.unique_id.internal))
        ranks = dist.get_process_group_ranks(group)
        dist.broadcast(tensor, src=ranks[0], group=group)
        byte_list = tensor.tolist()
        for i, byte_val in enumerate(byte_list):
            self.unique_id.internal[i] = byte_val

        # Ensure device is a torch.device object
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device

        # Initialize FlagCX communicator
        device_str = str(self.device)
        if "musa" in device_str:
            device_ctx = torch.musa.device(self.device)
        elif "npu" in device_str:
            device_ctx = contextlib.nullcontext()
        else:
            device_ctx = torch.cuda.device(self.device)
        with device_ctx:
            self.comm = self.flagcx.flagcxCommInitRank(
                self.world_size, self.unique_id, self.rank
            )
            if self.device.type == "npu":
                # Create this eagerly: creating a previously unseen stream
                # during graph capture cannot establish a safe capture fork.
                with torch.npu.device(self.device):
                    self._npu_comm_stream = torch.npu.Stream()
            # Warmup: small all_reduce to ensure comm is ready
            warmup_data = torch.zeros(1, device=self.device)
            self._flagcx_all_reduce(warmup_data)
            self._sync_current_stream()
            del warmup_data

        self.available = True
        self.disabled = False
        logger.info(
            f"FlagCX communicator initialized: rank={self.rank}, "
            f"world_size={self.world_size}, device={self.device}"
        )

    def _get_raw_stream_handle(self):
        """Return the vendor-specific raw stream pointer (an int) for FlagCX streamCopy."""
        device_str = str(self.device)
        if "npu" in device_str:
            return torch.npu.current_stream().npu_stream
        if "musa" in device_str:
            return torch.musa.current_stream().musa_stream
        return torch.cuda.current_stream().cuda_stream

    def _sync_current_stream(self):
        """Synchronize the vendor-specific current stream for this device."""
        device_str = str(self.device)
        if "npu" in device_str:
            stream = torch.npu.current_stream()
        elif "musa" in device_str:
            stream = torch.musa.current_stream()
        else:
            stream = torch.cuda.current_stream()
        try:
            stream.synchronize()
        except RuntimeError as e:
            logger.error("stream.synchronize() failed on %s: %s", device_str, e)
            raise

    def _is_current_stream_capturing(self) -> bool:
        """Return whether the communicator's device is capturing a graph."""
        device_module = getattr(torch, self.device.type, None)
        is_capturing = getattr(device_module, "is_current_stream_capturing", None)
        return bool(is_capturing()) if callable(is_capturing) else False

    def _get_stream(self):
        """Bind a FlagCX stream onto the current vendor stream, with per-handle cache."""
        handle = self._get_raw_stream_handle()
        cached = self._stream_cache.get(handle)
        if cached is not None:
            return cached
        new_stream = self._flagcx_api.flagcxStream_t()
        self.flagcx.FLAGCX_CHECK(
            self.flagcx.devHandle.contents.streamCopy(
                ctypes.byref(new_stream),
                ctypes.c_void_p(handle),
            )
        )
        self._stream_cache[handle] = new_stream
        return new_stream

    def _flagcx_all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """Internal all_reduce using FlagCX API."""
        # Allocate on the caller's stream. NPU graph pools retain allocations
        # made on the capture stream, not on the communication side stream.
        out_tensor = torch.empty_like(tensor)
        if self.device.type != "npu":
            return self._flagcx_all_reduce_on_current_stream(tensor, out_tensor)

        # HCCL may use internal streams. Calling the raw FlagCX API directly
        # on the model's capture stream does not provide c10d's communication
        # stream dependencies: capture can fail, or (with AIV) later eager
        # collectives can observe incorrect results after capture succeeds.
        # Explicitly fork/join a persistent communication stream in both eager
        # and captured execution, without host synchronization or a fallback.
        forward_stream = torch.npu.current_stream(self.device)
        comm_stream = self._npu_comm_stream
        comm_stream.wait_stream(forward_stream)
        tensor.record_stream(comm_stream)
        out_tensor.record_stream(comm_stream)
        with torch.npu.stream(comm_stream):
            self._flagcx_all_reduce_on_current_stream(tensor, out_tensor)
        forward_stream.wait_stream(comm_stream)
        return out_tensor

    def _flagcx_all_reduce_on_current_stream(
        self, tensor: torch.Tensor, out_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Submit the unchanged native operation on the selected vendor stream."""
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxAllReduce(
            self._buffer_type(tensor.data_ptr()),
            self._buffer_type(out_tensor.data_ptr()),
            tensor.numel(),
            self._dtype_enum.from_torch(tensor.dtype),
            self._redop_enum.from_torch(torch.distributed.ReduceOp.SUM),
            self.comm,
            flagcx_stream,
        )
        return out_tensor

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        """All-reduce using FlagCX. Falls back to torch.distributed if disabled."""
        if self.disabled:
            return

        assert input_.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {input_.device}"
        )
        out = self._flagcx_all_reduce(input_)
        # Copy result back to input (in-place semantics expected by SGLang)
        input_.copy_(out)
        return input_

    def reduce_scatter(self, output: torch.Tensor, input_: torch.Tensor):
        """Reduce-scatter using FlagCX."""
        if self.disabled:
            return

        assert input_.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {input_.device}"
        )
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxReduceScatter(
            self._buffer_type(input_.data_ptr()),
            self._buffer_type(output.data_ptr()),
            output.numel(),
            self._dtype_enum.from_torch(input_.dtype),
            self._redop_enum.from_torch(torch.distributed.ReduceOp.SUM),
            self.comm,
            flagcx_stream,
        )

    def all_gather(self, output: torch.Tensor, input_: torch.Tensor):
        """All-gather using FlagCX."""
        if self.disabled:
            return

        assert input_.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {input_.device}"
        )
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxAllGather(
            self._buffer_type(input_.data_ptr()),
            self._buffer_type(output.data_ptr()),
            input_.numel(),
            self._dtype_enum.from_torch(input_.dtype),
            self.comm,
            flagcx_stream,
        )
        # SGLang's multi-image path releases the padded per-rank input as soon
        # as all_gather returns.  FlagCX only enqueues the operation, and unlike
        # c10d it does not return a Work object that keeps the input alive.  A
        # completion boundary here prevents the caching allocator from reusing
        # that storage while FlagCX is still reading it (notably when vision
        # work and model execution use different streams). Explicit stream
        # synchronization is forbidden inside CUDA/MUSA graph capture; graph
        # pools retain their captured allocations until replay completes.
        if not self._is_current_stream_capturing():
            self._sync_current_stream()

    def reduce_scatterv(
        self,
        output: torch.Tensor,
        input_: torch.Tensor,
        sizes: list,
        op=None,
    ):
        """Reduce-scatter with variable sizes using grouped Reduce ops."""
        if self.disabled:
            return

        assert input_.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {input_.device}"
        )
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxGroupStart(self.comm)
        split_offset = 0
        for root, split_size in enumerate(sizes):
            chunk = input_[split_offset : split_offset + split_size, ...]
            self.flagcx.flagcxReduce(
                self._buffer_type(chunk.data_ptr()),
                self._buffer_type(output.data_ptr()),
                chunk.numel(),
                self._dtype_enum.from_torch(input_.dtype),
                self._redop_enum.from_torch(torch.distributed.ReduceOp.SUM),
                root,
                self.comm,
                flagcx_stream,
            )
            split_offset += split_size
        self.flagcx.flagcxGroupEnd(self.comm)

    def all_gatherv(
        self,
        output: torch.Tensor,
        input_: torch.Tensor,
        sizes: list,
    ):
        """All-gather with variable sizes using grouped Broadcast ops."""
        if self.disabled:
            return

        assert input_.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {input_.device}"
        )
        assert output.shape[0] == sum(sizes)
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxGroupStart(self.comm)
        split_offset = 0
        for root, split_size in enumerate(sizes):
            dst_slice = output[split_offset : split_offset + split_size]
            self.flagcx.flagcxBroadcast(
                self._buffer_type(input_.data_ptr()),
                self._buffer_type(dst_slice.data_ptr()),
                dst_slice.numel(),
                self._dtype_enum.from_torch(input_.dtype),
                root,
                self.comm,
                flagcx_stream,
            )
            split_offset += split_size
        self.flagcx.flagcxGroupEnd(self.comm)

    def broadcast(self, tensor: torch.Tensor, src: int):
        """Broadcast tensor from src rank."""
        if self.disabled:
            return

        assert tensor.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {tensor.device}"
        )
        flagcx_stream = self._get_stream()
        if src == self.rank:
            sendbuff = self._buffer_type(tensor.data_ptr())
            recvbuff = self._buffer_type(tensor.data_ptr())
        else:
            sendbuff = self._buffer_type()
            recvbuff = self._buffer_type(tensor.data_ptr())
        self.flagcx.flagcxBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            self._dtype_enum.from_torch(tensor.dtype),
            src,
            self.comm,
            flagcx_stream,
        )

    def send(self, tensor: torch.Tensor, dst: int):
        """Send tensor to destination rank using FlagCX."""
        if self.disabled:
            return

        assert tensor.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {tensor.device}"
        )
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxSend(
            self._buffer_type(tensor.data_ptr()),
            tensor.numel(),
            self._dtype_enum.from_torch(tensor.dtype),
            dst,
            self.comm,
            flagcx_stream,
        )

    def recv(self, tensor: torch.Tensor, src: int):
        """Receive tensor from source rank using FlagCX."""
        if self.disabled:
            return

        assert tensor.device == self.device, (
            f"FlagCX communicator on {self.device}, but tensor on {tensor.device}"
        )
        flagcx_stream = self._get_stream()
        self.flagcx.flagcxRecv(
            self._buffer_type(tensor.data_ptr()),
            tensor.numel(),
            self._dtype_enum.from_torch(tensor.dtype),
            src,
            self.comm,
            flagcx_stream,
        )

    def group_start(self):
        """Start a group of collective operations."""
        self.flagcx.flagcxGroupStart(self.comm)

    def group_end(self):
        """End a group of collective operations."""
        self.flagcx.flagcxGroupEnd(self.comm)

    def __del__(self):
        """Free cached streams and destroy the FlagCX comm on GC / interpreter shutdown."""
        # self.flagcx may be missing (early-disabled path) or unusable (shutdown).
        flagcx = getattr(self, "flagcx", None)
        if flagcx is None:
            return
        cache = getattr(self, "_stream_cache", None)
        if cache:
            for cached_stream in cache.values():
                try:
                    flagcx.adaptor_stream_free(cached_stream)
                except Exception:
                    pass
            cache.clear()
        comm = getattr(self, "comm", None)
        if comm is not None:
            try:
                flagcx.flagcxCommDestroy(comm)
            except Exception:
                pass
            self.comm = None


def create_flagcx_communicator(group, device) -> FlagCXCommunicator:
    """Factory function for FlagCX communicator (registered with GroupCoordinator)."""
    return FlagCXCommunicator(group=group, device=device)
