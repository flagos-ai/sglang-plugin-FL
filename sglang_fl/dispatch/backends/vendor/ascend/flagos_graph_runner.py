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

"""Adapt the SGLang graph runner to Torch-FL ACLGraph."""

import torch
from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner


class _ACLGraphDevice:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def graph_pool_handle(self):
        # ACLGraph owns its capture allocations. SGLang does not need a
        # shared CUDA-style pool handle for this runner.
        return None


class ACLGraphRunner(CudaGraphRunner):
    @property
    def device_module(self):
        return self._device_module

    @device_module.setter
    def device_module(self, module):
        self._device_module = _ACLGraphDevice(module)

    def _create_device_graph(self):
        return torch.flagos.ACLGraph()

    def _capture_graph(self, graph, pool, stream, run_once_fn):
        args = self.model_runner.server_args
        if args.debug_cuda_graph or args.enable_memory_saver:
            raise ValueError(
                "ACLGraph requires graph debugging and memory saver to be disabled"
            )
        return graph.capture(run_once_fn, stream=stream)
