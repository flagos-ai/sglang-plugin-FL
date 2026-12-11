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

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang_fl import activate_platform
from sglang_fl.dispatch.backends.vendor.ascend.ascend import AscendBackend
from sglang_fl.platform import PlatformFL
from sglang_fl.utils import get_device_info


@pytest.fixture
def flagos_device(monkeypatch):
    get_device_info.cache_clear()
    monkeypatch.setenv("SGLANG_FL_ASCEND_RUNTIME", "flagos")
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.setitem(
        sys.modules, "torch_fl", SimpleNamespace(_build_accelerator=lambda: "ascend")
    )
    monkeypatch.setattr(torch._C, "_get_privateuse1_backend_name", lambda: "flagos")
    device = SimpleNamespace(device_count=lambda: 2, mem_get_info=lambda _: (128, 256))
    monkeypatch.setattr(torch, "get_device_module", lambda name: device)
    yield device
    get_device_info.cache_clear()


def test_explicit_torch_fl_uses_flagos_runtime(flagos_device):
    assert activate_platform() == "sglang_fl.platform:PlatformFL"
    platform = PlatformFL()
    assert not AscendBackend().is_available()
    assert platform.device_type == "flagos"
    assert platform.get_available_memory() == (128, 256)
    assert platform.get_torch_distributed_backend_str() == "flagos"
    assert platform.get_default_attention_backend() == "torch_native"
    assert not platform.support_cuda_graph()


def test_flagos_worker_defaults(flagos_device):
    server_args = SimpleNamespace(
        device=None,
        attention_backend=None,
        disable_cuda_graph=False,
        disable_custom_all_reduce=False,
        sampling_backend=None,
    )
    platform = PlatformFL()
    platform.apply_server_args_defaults(server_args)
    assert server_args.device == "flagos"
    assert server_args.attention_backend == "torch_native"
    assert server_args.sampling_backend == "pytorch"
    assert server_args.disable_cuda_graph
    assert server_args.disable_custom_all_reduce
    server_args.attention_backend = "ascend"
    with pytest.raises(ValueError, match="FlagOS-compatible"):
        platform.apply_server_args_defaults(server_args)


def test_explicit_torch_fl_cannot_select_another_accelerator(
    flagos_device, monkeypatch
):
    monkeypatch.setattr(sys.modules["torch_fl"], "_build_accelerator", lambda: "hygon")
    with pytest.raises(RuntimeError, match="requires Ascend Torch-FL"):
        activate_platform()


def test_sglang_worker_device_config_accepts_flagos(flagos_device, monkeypatch):
    from importlib.metadata import version

    from packaging.version import Version

    if Version(version("sglang")) < Version("0.5.18"):
        pytest.skip("This SGLang release predates OOT worker device support")
    from sglang.srt import platforms

    platform = PlatformFL()
    monkeypatch.setitem(vars(platforms), "current_platform", platform)
    from sglang.srt.configs import device_config

    monkeypatch.setattr(device_config, "current_platform", platform)
    monkeypatch.setattr(torch, "device", lambda name: SimpleNamespace(type=name))
    config = device_config.DeviceConfig("flagos", 1)
    assert config.device.type == "flagos"
    assert config.gpu_id == 1


def test_aclgraph_requires_a_compatible_attention_factory(flagos_device, monkeypatch):
    from types import ModuleType

    torch_fl = sys.modules["torch_fl"]
    monkeypatch.setattr(
        torch_fl, "_C", SimpleNamespace(_capture_acl_graph=object()), raising=False
    )
    registry = ModuleType("sglang.srt.layers.attention.attention_registry")
    registry.ATTENTION_BACKENDS = {
        "graph_safe": SimpleNamespace(supports_flagos_aclgraph=True),
    }
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    from sglang_fl.platform import SRTPlatform

    monkeypatch.setattr(
        SRTPlatform, "get_full_graph_backend_cls", lambda self: None, raising=False
    )
    platform = PlatformFL()
    assert platform.support_cuda_graph()
    args = SimpleNamespace(
        device="flagos",
        attention_backend="torch_native",
        disable_cuda_graph=False,
        disable_custom_all_reduce=False,
        sampling_backend=None,
    )
    platform.apply_server_args_defaults(args)
    assert args.disable_cuda_graph
    args.attention_backend = "graph_safe"
    args.disable_cuda_graph = False
    platform.apply_server_args_defaults(args)
    assert not args.disable_cuda_graph
