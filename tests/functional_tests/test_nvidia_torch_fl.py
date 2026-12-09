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

"""Smoke test the NVIDIA Native Host platform with an installed SGLang plugin."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(
    os.environ.get("SGLANG_FL_NVIDIA_RUNTIME") != "flagos",
    reason="requires the NVIDIA Torch-FL runtime",
)
def test_nvidia_torch_fl_eager():
    import torch
    import sglang_fl
    from sglang_fl.dispatch.backends.vendor.cuda.cuda import CudaBackend
    from sglang_fl.dispatch.bridge import rms_norm_bridge, silu_and_mul_bridge
    from sglang.srt.platforms import current_platform
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    assert sglang_fl.activate_platform() == "sglang_fl.platform:PlatformFL"
    assert torch.version.cuda is None and torch.version.hip is None
    assert not torch.ops.flagos.cpu_fallback_allowed()
    assert current_platform.is_nvidia_torch_fl
    assert current_platform.get_torch_distributed_backend_str() == "flagos"
    assert not CudaBackend().is_available()
    args = SimpleNamespace(
        device=None, attention_backend=None, disable_cuda_graph=False
    )
    current_platform.apply_server_args_defaults(args)
    assert args.device == "flagos" and args.attention_backend == "triton"
    device = current_platform.get_device(0)

    load_plugins()
    assert sglang_fl.is_plugin_active()
    publish(ServerArgs(model_path="dummy"), role="scheduler")

    x_cpu = torch.linspace(-2, 2, 256).reshape(4, 64).to(torch.bfloat16)
    x = x_cpu.to(device)
    activation = SiluAndMul()
    activated = activation(x)
    assert activation._fl_cached_fn.__func__ is silu_and_mul_bridge
    gate, up = x_cpu.float().chunk(2, dim=-1)
    ref_activation = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    assert activated.device == device
    torch.testing.assert_close(activated.cpu(), ref_activation, atol=0.015, rtol=0.015)

    layer = RMSNorm(32, eps=1e-6).to(device, dtype=torch.bfloat16)
    normalized = layer(activated)
    assert layer._fl_cached_fn.__func__ is rms_norm_bridge
    ref_input = activated.cpu().float()
    ref_norm = ref_input * torch.rsqrt(ref_input.square().mean(-1, keepdim=True) + 1e-6)
    assert normalized.device == device
    torch.testing.assert_close(normalized.cpu().float(), ref_norm, atol=0.02, rtol=0.02)
    mappings = Path("/proc/self/maps").read_text()
    assert "libtorch_cuda" not in mappings and "libc10_cuda" not in mappings
