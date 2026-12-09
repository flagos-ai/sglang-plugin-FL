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

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from sglang_fl.dispatch.backends.vendor.ascend import flagos_attention
from sglang_fl.dispatch.backends.vendor.ascend.flagos_kv_pool import (
    FlagOSMHATokenToKVPool,
)


def test_contiguous_layer_bank_keeps_kv_pointer_order():
    pool = FlagOSMHATokenToKVPool.__new__(FlagOSMHATokenToKVPool)
    pool.device = "cpu"
    pool.head_dim = pool.v_head_dim = 4
    pool.head_num = 2
    pool.size = 20
    pool.page_size = 4
    pool.layer_num = 3
    pool.store_dtype = torch.bfloat16
    pool.enable_custom_mem_pool = False
    pool.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())
    pool._create_buffers()
    banks = pool.k_buffer + pool.v_buffer
    addresses = [buffer.data_ptr() for buffer in banks]
    assert len({buffer.untyped_storage().data_ptr() for buffer in banks}) == 1
    assert pool.data_ptrs.tolist() == addresses
    assert pool.k_data_ptrs.tolist() == addresses[:3]
    assert pool.v_data_ptrs.tolist() == addresses[3:]


def test_prefill_mask_and_token_gather_are_request_local(monkeypatch):
    backend = flagos_attention.FlagOSCANNBackend.__new__(
        flagos_attention.FlagOSCANNBackend
    )
    actual = []

    def plan(q, k, v, out, *, scale, blocked):
        actual.append((q.shape[0], k[:, 0, 0].tolist(), blocked.tolist(), scale))

    monkeypatch.setattr(backend, "_run_fia", plan)
    tensor = torch.arange(20, dtype=torch.float32).reshape(10, 1, 2)
    indices = torch.tensor([[1, 4, 3], [5, 6, 7]])
    query = torch.zeros(3, 1, 2)
    backend._run_requests(
        query,
        torch.empty_like(query),
        tensor,
        tensor,
        indices,
        torch.tensor([1, 0]),
        [3, 2],
        [2, 1],
        [1, 1],
        0.25,
        True,
    )
    assert actual == [
        (2, [10.0, 12.0, 14.0], [[False, False, True], [False, False, False]], 0.25),
        (1, [2.0, 8.0], [[False, False]], 0.25),
    ]
