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

import pytest

from sglang.srt.platforms.interface import SRTPlatform

if not hasattr(SRTPlatform, "get_full_graph_backend_cls"):
    pytest.skip(
        "SGLang does not expose the full graph backend hook", allow_module_level=True
    )

from sglang_fl.dispatch.backends.vendor.ascend.flagos_graph_runner import (
    FullACLGraphBackend,
)


def test_aclgraph_backend_retains_inputs_and_orders_replay_stream():
    calls = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def synchronize(self):
            calls.append(("synchronize", self.name))

        def wait_stream(self, other):
            calls.append(("wait", self.name, other.name))

    capture_stream = Stream("capture")
    caller_stream = Stream("caller")

    class Graph:
        def capture(self, fn, *, stream):
            assert stream is capture_stream
            calls.append("capture")
            return fn()

        def replay(self):
            calls.append("replay")

        def reset(self):
            calls.append("reset")

    device = SimpleNamespace(
        ACLGraph=Graph,
        stream=lambda stream: nullcontext(),
        current_stream=lambda: caller_stream,
    )
    backend = FullACLGraphBackend(SimpleNamespace(device_module=device))
    inputs = object()

    def forward():
        calls.append("forward")
        return "outputs"

    with backend.capture_session(capture_stream):
        backend.capture_one("bucket", forward, capture_inputs=inputs)
    assert backend.can_run(None, "bucket")
    assert backend._graphs["bucket"][3] is inputs
    assert backend.replay("bucket", None) == "outputs"
    backend.cleanup()
    assert not backend.can_run(None, "bucket")
    assert calls == [
        "forward",
        "forward",
        ("synchronize", "capture"),
        "capture",
        "forward",
        ("wait", "capture", "caller"),
        "replay",
        ("wait", "caller", "capture"),
        "reset",
    ]


def test_aclgraph_backend_rejects_shared_memory_saver():
    with pytest.raises(ValueError, match="independent"):
        FullACLGraphBackend(SimpleNamespace(), enable_memory_saver=True)
