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

"""Platform compatibility checks for SGLang 0.5.18 and 1.0."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

# Import SGLang first, matching its real entry-point lifecycle. Importing the
# plugin platform module directly while ``sglang.__init__`` is still pending
# reverses the platform-discovery order and can create an artificial cycle.
pytest.importorskip("sglang")

from sglang.srt.platforms.interface import SRTPlatform
from sglang_fl.platform import PlatformFL


def _platform(vendor: str, device_type: str):
    platform = PlatformFL.__new__(PlatformFL)
    platform._vendor_name = vendor
    platform._device_type = device_type
    return platform


def test_nvidia_uses_cuda_fused_op_fallback_key() -> None:
    assert _platform("nvidia", "cuda").get_dispatch_key_name() == "cuda"


def test_nvidia_uses_sglang_cuda_piecewise_backend(monkeypatch) -> None:
    module_name = "sglang.srt.compilation.cuda_piecewise_backend"
    fake_module = ModuleType(module_name)

    class FakeCUDAPiecewiseBackend:
        pass

    fake_module.CUDAPiecewiseBackend = FakeCUDAPiecewiseBackend
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    platform = _platform("nvidia", "cuda")

    assert platform.support_piecewise_cuda_graph() is True
    assert platform.get_piecewise_backend_cls() is FakeCUDAPiecewiseBackend


def _record_torch_device(monkeypatch):
    """Replace platform.torch.device with a recorder (no device type needs to
    be registered in the test environment)."""
    import sglang_fl.platform as platform_mod

    calls = []

    def fake_device(*args):
        calls.append(args)
        return ("torch.device",) + args

    monkeypatch.setattr(platform_mod.torch, "device", fake_device)
    return calls


def test_tsingmicro_get_device_without_rank_returns_type_string(monkeypatch) -> None:
    # SGLang's utils.common.get_device() falls back to
    # current_platform.get_device(None) and calls .split(":") on the result.
    calls = _record_torch_device(monkeypatch)
    platform = _platform("tsingmicro", "txda")
    assert platform.get_device(None) == "txda"
    assert calls == []
    assert platform.get_device(3) == ("torch.device", "txda", 3)


@pytest.mark.parametrize(
    ("vendor", "device_type"),
    [("nvidia", "cuda"), ("ascend", "npu"), ("mthreads", "musa"), ("hygon", "cuda")],
)
def test_other_vendors_get_device_unchanged(monkeypatch, vendor: str, device_type: str) -> None:
    calls = _record_torch_device(monkeypatch)
    platform = _platform(vendor, device_type)
    assert platform.get_device(None) == ("torch.device", device_type, None)
    assert platform.get_device(1) == ("torch.device", device_type, 1)
    assert calls == [(device_type, None), (device_type, 1)]


@pytest.mark.parametrize(
    ("vendor", "device_type"),
    [("ascend", "npu"), ("mthreads", "musa")],
)
def test_non_nvidia_piecewise_backend_remains_unsupported(
    vendor: str, device_type: str
) -> None:
    platform = _platform(vendor, device_type)

    assert platform.support_piecewise_cuda_graph() is False
    # SGLang 1.0 expresses "no platform backend" as None; older releases
    # signal the same result by raising NotImplementedError.
    if hasattr(PlatformFL, "capabilities"):
        assert platform.get_piecewise_backend_cls() is None
    else:
        with pytest.raises(NotImplementedError):
            platform.get_piecewise_backend_cls()


def test_ascend_uses_npu_fused_op_fallback_key() -> None:
    platform = _platform("ascend", "npu")

    assert platform.is_npu() is True
    assert platform.is_out_of_tree() is True
    assert platform.get_dispatch_key_name() == "npu"


def test_ascend_npugraph_uses_torchair_backend(monkeypatch) -> None:
    torchair = ModuleType("torchair")
    configs = ModuleType("torchair.configs")
    compiler_config = ModuleType("torchair.configs.compiler_config")
    ge = ModuleType("torchair.ge_concrete_graph")
    converter = ModuleType("torchair.ge_concrete_graph.ge_converter")
    experimental = ModuleType("torchair.ge_concrete_graph.ge_converter.experimental")
    hcom_patch = ModuleType(
        "torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce"
    )

    class CompilerConfig:
        def __init__(self):
            self.mode = None
            self.debug = ModuleType("debug")
            self.debug.run_eagerly = False

    calls = []
    compiler_config.CompilerConfig = CompilerConfig
    torchair.get_npu_backend = lambda *, compiler_config: (
        calls.append(compiler_config) or "npu-backend"
    )

    for module in (
        torchair,
        configs,
        compiler_config,
        ge,
        converter,
        experimental,
        hcom_patch,
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    backend = _platform("ascend", "npu").get_compile_backend("npugraph_ex")

    assert backend == "npu-backend"
    assert len(calls) == 1
    assert calls[0].mode == "reduce-overhead"
    assert calls[0].debug.run_eagerly is True


def test_mthreads_uses_musa_fused_op_fallback_key() -> None:
    assert _platform("mthreads", "musa").get_dispatch_key_name() == "musa"


def test_pin_memory_signature_accepts_device() -> None:
    platform = _platform("nvidia", "cuda")
    assert platform.is_pin_memory_available() is True
    assert platform.is_pin_memory_available("cuda") is True
    assert platform.is_pin_memory_available("cpu") is False


def test_tsingmicro_pin_memory_stays_off() -> None:
    # torch_txda's pin_memory() does not pin; see PlatformFL.is_pin_memory_available.
    platform = _platform("tsingmicro", "txda")
    assert platform.is_pin_memory_available() is False
    assert platform.is_pin_memory_available("txda") is False


@pytest.mark.parametrize(
    ("vendor", "device_type", "torch_backend"),
    [
        ("nvidia", "cuda", "nccl"),
        ("ascend", "npu", "hccl"),
        ("mthreads", "musa", "mccl"),
    ],
)
def test_flagcx_uses_vendor_backend_for_c10d_bootstrap(
    vendor: str, device_type: str, torch_backend: str
) -> None:
    from sglang_fl.distributed.communicator import CommunicatorFL

    platform = _platform(vendor, device_type)
    platform._dist_backend = "flagcx"

    assert platform.get_torch_distributed_backend_str() == torch_backend
    assert platform.get_communicator_class() is CommunicatorFL


def test_native_dist_backend_is_returned_unchanged() -> None:
    platform = _platform("nvidia", "cuda")
    platform._dist_backend = "nccl"

    assert platform.get_torch_distributed_backend_str() == "nccl"


def test_dsa_and_legacy_nsa_factories_are_aliases(monkeypatch) -> None:
    memory_pool = ModuleType("sglang.srt.mem_cache.memory_pool")

    class DSATokenToKVPool:
        pass

    memory_pool.DSATokenToKVPool = DSATokenToKVPool
    monkeypatch.setitem(sys.modules, memory_pool.__name__, memory_pool)

    platform = _platform("nvidia", "cuda")
    assert platform.get_dsa_kv_pool_cls() is platform.get_nsa_kv_pool_cls()


def _platform_for(monkeypatch, vendor, device):
    info = SimpleNamespace(
        vendor_name=vendor, device_type=device, device_count=2, dispatch_key="CUDA"
    )
    monkeypatch.setattr("sglang_fl.utils.get_device_info", lambda: info)
    return PlatformFL()


@pytest.mark.skipif(not hasattr(SRTPlatform, "capabilities"), reason="1.0 API")
def test_cuda_capabilities_do_not_leak_to_cuda_alias(monkeypatch):
    from sglang.srt.platforms.cuda import CudaSRTPlatform

    cuda = _platform_for(monkeypatch, "nvidia", "cuda")
    alias = _platform_for(monkeypatch, "metax", "cuda")
    assert cuda.supports_speculative_algorithm("EAGLE")
    assert not cuda.supports_speculative_algorithm("DFLASH")
    assert not alias.supports_speculative_algorithm("EAGLE")
    assert cuda.support_mamba_cache_extra_buffer()
    assert not alias.support_mamba_cache_extra_buffer()
    assert cuda.capabilities == CudaSRTPlatform.capabilities
    assert alias.capabilities.graph_capture
    assert not alias.capabilities.supports_pynccl
    assert not alias.capabilities.hicache_device_kernels
    assert not alias.capabilities.piecewise_graph
    assert all(cuda.get_kv_pool_cls(kind=k) is None for k in ("mha", "mla", "dsa"))


def test_cuda_memory_and_identity_queries(monkeypatch):
    cuda = _platform_for(monkeypatch, "nvidia", "cuda")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 4096)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=f"id{i}")
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"gpu{i}")
    assert cuda.get_current_memory_usage(torch.device("cuda:1")) == 4096
    assert cuda.get_device_uuid(1) == "id1"
    assert cuda.get_device_name(1) == "gpu1"


@pytest.mark.skipif(not hasattr(SRTPlatform, "capabilities"), reason="1.0 API")
def test_one_visible_device_reindexes_and_restores(monkeypatch):
    import os

    cuda = _platform_for(monkeypatch, "nvidia", "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    with cuda.reindex_device_id(1) as device_id:
        assert device_id == 0
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,3"
