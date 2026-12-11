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

"""Use the SGLang full decode graph backend hook for Torch-FL ACLGraph."""

from contextlib import contextmanager

from sglang.srt.model_executor.runner_backend.base_graph_backend import BaseGraphBackend


class FullACLGraphBackend(BaseGraphBackend):
    def __init__(self, runner, *, enable_memory_saver=False, reuse_output_buffer=False):
        if enable_memory_saver or reuse_output_buffer:
            raise ValueError(
                "ACLGraph capture requires independent output and workspace storage"
            )
        self._device = runner.device_module
        self._capture_stream = None
        self._graphs = {}

    @contextmanager
    def capture_session(self, stream):
        if self._capture_stream is not None:
            raise RuntimeError("An ACLGraph capture session is already active")
        self._capture_stream = stream
        try:
            yield
        finally:
            self._capture_stream = None

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        stream = self._capture_stream
        if stream is None:
            raise RuntimeError("Initialize an ACLGraph capture session first")
        with self._device.stream(stream):
            for _ in range(2):
                forward_fn()
            stream.synchronize()
            if post_warmup_hook is not None:
                post_warmup_hook()

        graph = self._device.ACLGraph()
        output = graph.capture(forward_fn, stream=stream)
        if shape_key in self._graphs:
            self._graphs[shape_key][0].reset()
        self._graphs[shape_key] = (graph, stream, output, capture_inputs)

    def can_run(self, forward_batch, shape_key) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        yield

    def replay(self, shape_key, static_forward_batch, **kwargs):
        graph, stream, output, _ = self._graphs[shape_key]
        caller = self._device.current_stream()
        if caller != stream:
            stream.wait_stream(caller)
        graph.replay()
        if caller != stream:
            caller.wait_stream(stream)
        return output

    def cleanup(self):
        for graph, _, _, _ in self._graphs.values():
            graph.reset()
        self._graphs.clear()
