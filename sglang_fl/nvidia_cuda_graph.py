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

"""Full decode graph lifecycle for NVIDIA Torch-FL."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from sglang.srt.model_executor.runner_backend.base_graph_backend import BaseGraphBackend
from sglang.srt.runtime_context import get_parallel


@dataclass
class _Capture:
    graph: Any
    output: Any
    inputs: Any


class TorchFLCudaGraphBackend(BaseGraphBackend):
    """Capture each shape through the selected device's native graph allocator."""

    def __init__(self, runner, *, enable_memory_saver=False, reuse_output_buffer=False):
        if enable_memory_saver or reuse_output_buffer:
            raise ValueError("Torch-FL CUDA Graphs require independent capture storage")
        self._device = runner.device_module
        self._tp_group = get_parallel().tp_group
        self._stream = None
        self._captures = {}

    @contextmanager
    def capture_session(self, stream):
        if self._stream is not None:
            raise RuntimeError("A Torch-FL capture session is already active")
        self._stream = stream
        try:
            # SGLang normally selects the capture stream before entering here.
            scope = (
                nullcontext()
                if self._device.current_stream(stream.device) == stream
                else self._device.stream(stream)
            )
            with scope:
                yield
        finally:
            self._stream = None

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        stream = self._stream
        if stream is None:
            raise RuntimeError("Open a Torch-FL capture session first")

        graph = self._device.CUDAGraph()
        for _ in range(2):
            stream.synchronize()
            self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()
        stream.synchronize()
        output = graph.capture(forward_fn)

        previous = self._captures.get(shape_key)
        if previous is not None:
            previous.graph.reset()
        self._captures[shape_key] = _Capture(graph, output, capture_inputs)

    def can_run(self, forward_batch, shape_key):
        return shape_key in self._captures

    @contextmanager
    def replay_session(self):
        yield

    def replay(self, shape_key, static_forward_batch, **kwargs):
        capture = self._captures[shape_key]
        capture.graph.replay()
        return capture.output

    def cleanup(self):
        for key in tuple(self._captures):
            self._captures[key].graph.reset()
            del self._captures[key]
