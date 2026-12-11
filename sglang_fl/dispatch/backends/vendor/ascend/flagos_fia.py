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

"""Dense BF16 CANN attention on FlagOS tensors."""

import ctypes
from functools import lru_cache
from pathlib import Path
import os

import torch


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CANN status {status}")


@lru_cache(maxsize=1)
def _library():
    default = Path(__file__).with_name("libsglang_fl_ascend_fia.so")
    path = os.environ.get("SGLANG_FL_ASCEND_FIA_LIBRARY", str(default))
    try:
        library = ctypes.CDLL(path)
    except OSError as error:
        raise RuntimeError(
            f"Build the SGLang-FL CANN FIA library before selecting flagos_cann: {path}"
        ) from error
    ptr = ctypes.c_void_p
    integer = ctypes.c_int64
    library.sglang_fl_fia_prepare.argtypes = (
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        integer,
        integer,
        integer,
        integer,
        integer,
        ctypes.c_double,
        ctypes.POINTER(ptr),
        ctypes.POINTER(ctypes.c_uint64),
    )
    library.sglang_fl_fia_prepare.restype = ctypes.c_int
    library.sglang_fl_fia_enqueue.argtypes = (ptr, ptr, ptr)
    library.sglang_fl_fia_enqueue.restype = ctypes.c_int
    library.sglang_fl_fia_destroy.argtypes = (ptr,)
    library.sglang_fl_fia_destroy.restype = None
    return library


class AttentionPlan:
    """A prepared dense operator whose input, output and workspace addresses are fixed."""

    def __init__(
        self, query, key, value, output, *, scale, blocked=None, workspace=None
    ):
        q_len, q_heads, head_dim = query.shape
        kv_len, kv_heads, _ = key.shape
        if (
            query.device.type != "flagos"
            or kv_len < q_len
            or q_heads % kv_heads
            or key.shape != value.shape
            or key.shape[2] != head_dim
            or output.shape != query.shape
            or any(
                tensor.device != query.device
                or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
                for tensor in (query, key, value, output)
            )
        ):
            raise ValueError(
                "CANN attention requires contiguous BF16 Q, K, V and output on one FlagOS device"
            )
        if blocked is not None and (
            blocked.shape != (q_len, kv_len)
            or blocked.dtype != torch.bool
            or blocked.device != query.device
            or not blocked.is_contiguous()
        ):
            raise ValueError(
                "CANN attention requires a contiguous boolean [Q, KV] mask"
            )
        self.device = query.device
        self._library = _library()
        self._handle = ctypes.c_void_p()
        workspace_size = ctypes.c_uint64()
        _check(
            self._library.sglang_fl_fia_prepare(
                query.data_ptr(),
                key.data_ptr(),
                value.data_ptr(),
                blocked.data_ptr() if blocked is not None else None,
                output.data_ptr(),
                q_len,
                kv_len,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                ctypes.byref(self._handle),
                ctypes.byref(workspace_size),
            ),
            "aclnnFusedInferAttentionScoreV3GetWorkspaceSize",
        )
        self._tensors = (query, key, value, output, blocked)
        try:
            if workspace is None:
                workspace = torch.empty(
                    workspace_size.value, device=query.device, dtype=torch.uint8
                )
            if (
                workspace.device != query.device
                or workspace.dtype != torch.uint8
                or not workspace.is_contiguous()
                or workspace.numel() < workspace_size.value
            ):
                raise ValueError("Invalid shared CANN attention workspace")
            self.workspace = workspace
        except BaseException:
            self.close()
            raise

    def enqueue(self):
        if not self._handle.value:
            raise RuntimeError("CANN attention plan is closed")
        from torch_fl.accelerator.ascend.acl_stream import current_acl_raw_stream

        _check(
            self._library.sglang_fl_fia_enqueue(
                self._handle,
                self.workspace.data_ptr(),
                current_acl_raw_stream(self.device.index),
            ),
            "aclnnFusedInferAttentionScoreV3",
        )

    def close(self):
        """Release the plan after the caller retires every use on its stream."""
        if self._handle.value:
            self._library.sglang_fl_fia_destroy(self._handle)
            self._handle = ctypes.c_void_p()
        self._tensors = ()
        self.workspace = None
