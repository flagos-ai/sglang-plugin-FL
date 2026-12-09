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

"""Ascend FlagOS KV pool with a contiguous bank of layer buffers."""

import torch
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool


class FlagOSMHATokenToKVPool(MHATokenToKVPool):
    def _create_buffers(self):
        if self.head_dim != self.v_head_dim or self.enable_custom_mem_pool:
            super()._create_buffers()
            return

        shape = (self.size + self.page_size, self.head_num, self.head_dim)
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            bank = torch.zeros(
                (2 * self.layer_num, *shape), dtype=self.store_dtype, device=self.device
            )
        self.k_buffer = list(bank[: self.layer_num].unbind(0))
        self.v_buffer = list(bank[self.layer_num :].unbind(0))
        buffers = self.k_buffer + self.v_buffer
        self.data_ptrs = torch.tensor(
            [buf.data_ptr() for buf in buffers], dtype=torch.uint64, device=self.device
        )
        self.k_data_ptrs = self.data_ptrs[: self.layer_num]
        self.v_data_ptrs = self.data_ptrs[self.layer_num :]
        self.data_strides = torch.tensor(
            [buf.stride(0) * buf.element_size() for buf in buffers], device=self.device
        )
