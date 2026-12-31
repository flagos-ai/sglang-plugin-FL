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

"""Validate the NVIDIA Native Host runner with an actual FlashInfer decode."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(
    os.environ.get("SGLANG_FL_NVIDIA_RUNTIME") != "flagos",
    reason="requires the NVIDIA Torch-FL runtime",
)
def test_nvidia_torch_fl_flashinfer_graph(monkeypatch):
    import torch
    import torch_fl  # noqa: F401
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    from sglang.srt.model_executor.runner_backend.utils import resolve_decode_backend
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from sglang_fl import nvidia_cuda_graph

    assert torch.version.cuda is None
    assert not torch.ops.flagos.cpu_fallback_allowed()
    assert current_platform.capabilities.graph_capture
    assert current_platform.capabilities.supports_flashinfer
    assert current_platform.get_graph_runner_cls().__name__ == "DecodeCudaGraphRunner"
    current_platform.init_backend()
    device = current_platform.get_device(0)
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    parallel = SimpleNamespace(tp_group=SimpleNamespace(barrier=lambda: None))
    monkeypatch.setattr(nvidia_cuda_graph, "get_parallel", lambda: parallel)
    backend = resolve_decode_backend(
        SimpleNamespace(
            device_module=torch.flagos,
            model_runner=SimpleNamespace(device=device.type),
        )
    )
    assert isinstance(backend, nvidia_cuda_graph.TorchFLCudaGraphBackend)
    capture_stream = torch.Stream(device=device)
    replay_stream = torch.Stream(device=device)
    rng = torch.Generator().manual_seed(3)

    with capture_stream:
        q = torch.randn(1, 4, 64, generator=rng, dtype=torch.bfloat16).to(device)
        paged_kv = tuple(
            torch.randn(2, 16, 2, 64, generator=rng, dtype=torch.bfloat16).to(device)
            for _ in range(2)
        )
        workspace = torch.zeros(8 * 1024 * 1024, device=device, dtype=torch.uint8)
        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty(2, device=device, dtype=torch.int32),
            paged_kv_indices_buffer=torch.empty(2, device=device, dtype=torch.int32),
            paged_kv_last_page_len_buffer=torch.empty(
                1, device=device, dtype=torch.int32
            ),
            backend="fa2",
        )
        wrapper.plan(
            torch.tensor([0, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            4,
            2,
            64,
            16,
            q_data_type=q.dtype,
            kv_data_type=q.dtype,
        )
        with backend.capture_session(capture_stream):
            backend.capture_one(
                "one_request", lambda: wrapper.run(q, paged_kv), (q, paged_kv)
            )
    replay_stream.wait_stream(capture_stream)

    try:
        with replay_stream, backend.replay_session():
            assert backend.can_run(None, "one_request")
            first = backend.replay("one_request", None)
            expected = wrapper.run(q, paged_kv)
            replay_stream.synchronize()
            torch.testing.assert_close(
                first.cpu(), expected.cpu(), atol=0.015, rtol=0.015
            )
            q.neg_()
            second = backend.replay("one_request", None)
            expected = wrapper.run(q, paged_kv)
            replay_stream.synchronize()
            assert second is first and second.device == device
            torch.testing.assert_close(
                second.cpu(), expected.cpu(), atol=0.015, rtol=0.015
            )
    finally:
        backend.cleanup()
    assert not backend.can_run(None, "one_request")
    mappings = Path("/proc/self/maps").read_text()
    assert "libtorch_cuda" not in mappings and "libc10_cuda" not in mappings
