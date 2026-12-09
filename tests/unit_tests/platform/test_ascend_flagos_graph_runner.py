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

from types import SimpleNamespace

import pytest
import torch

from sglang_fl.dispatch.backends.vendor.ascend.flagos_graph_runner import ACLGraphRunner


def test_aclgraph_runner_uses_capture_stream_and_no_shared_pool(monkeypatch):
    runner = ACLGraphRunner.__new__(ACLGraphRunner)
    runner.model_runner = SimpleNamespace(
        server_args=SimpleNamespace(debug_cuda_graph=False, enable_memory_saver=False)
    )
    runner.device_module = SimpleNamespace(synchronize=lambda: None)
    side = object()
    calls = []

    def operation():
        return "outputs"

    class Graph:
        def capture(self, fn, *, stream):
            calls.append((fn, stream))
            return fn()

    monkeypatch.setattr(torch, "flagos", SimpleNamespace(ACLGraph=Graph), raising=False)
    graph = runner._create_device_graph()
    assert runner.device_module.graph_pool_handle() is None
    assert runner._capture_graph(graph, None, side, operation) == "outputs"
    assert calls == [(operation, side)]


def test_aclgraph_runner_rejects_incompatible_memory_saver():
    runner = ACLGraphRunner.__new__(ACLGraphRunner)
    runner.model_runner = SimpleNamespace(
        server_args=SimpleNamespace(debug_cuda_graph=False, enable_memory_saver=True)
    )
    with pytest.raises(ValueError, match="memory saver"):
        runner._capture_graph(None, None, None, lambda: None)
