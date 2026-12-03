# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest

from sglang_fl import platform as platform_module
from sglang_fl.platform import PlatformFL
from sglang_fl.dispatch.backends.vendor.mthreads.patches import mamba_snapshot


@pytest.mark.parametrize(
    ("vendor", "device", "count", "adapter_ready", "supported"),
    [
        ("mthreads", "musa", 8, True, True),
        ("mthreads", "musa", 8, False, False),
        ("mthreads", "musa", 0, True, False),
        ("mthreads", "cpu", 0, True, False),
        ("hygon", "cuda", 8, True, False),
    ],
)
def test_mamba_snapshot_platform_capability(
    monkeypatch, vendor, device, count, adapter_ready, supported
):
    monkeypatch.setattr(platform_module, "has_stock_glm53_runtime", lambda: True)
    monkeypatch.setattr(mamba_snapshot, "_snapshot_available", adapter_ready)
    platform = SimpleNamespace(
        _vendor_name=vendor, _device_type=device, _device_count=count
    )
    assert PlatformFL.support_mamba_cache_extra_buffer(platform) is supported


@pytest.mark.parametrize("glm53_runtime", [False, True])
def test_only_eagle_is_advertised_on_available_musa(monkeypatch, glm53_runtime):
    monkeypatch.setattr(
        platform_module, "has_stock_glm53_runtime", lambda: glm53_runtime
    )
    musa = SimpleNamespace(_vendor_name="mthreads", _device_type="musa", _device_count=8)
    assert PlatformFL.supports_speculative_algorithm(musa, "EAGLE") is glm53_runtime
    assert not PlatformFL.supports_speculative_algorithm(musa, "DFLASH")
    musa._device_count = 0
    assert not PlatformFL.supports_speculative_algorithm(musa, "EAGLE")


def test_musa_uses_stock_decode_graph_runner(monkeypatch):
    monkeypatch.setattr(platform_module, "has_stock_glm53_runtime", lambda: True)
    module = ModuleType("sglang.srt.model_executor.runner.decode_cuda_graph_runner")

    class DecodeCudaGraphRunner:
        pass

    module.DecodeCudaGraphRunner = DecodeCudaGraphRunner
    monkeypatch.setitem(sys.modules, module.__name__, module)
    platform = SimpleNamespace(_device_type="musa")
    assert PlatformFL.get_graph_runner_cls(platform) is DecodeCudaGraphRunner


@pytest.mark.parametrize(
    ("phase", "prefill", "decode", "mode", "override", "expected"),
    [
        ("draft_decode", "dsa", "dsa", "prefill", None, "decode"),
        ("draft_extend", "dsa", "triton", "prefill", None, "extend"),
        ("draft_extend", "triton", "nsa", "decode", None, "extend"),
        ("draft_extend", "dsa", "dsa", "prefill", "triton", None),
        ("draft_extend", "torch_native", "triton", "prefill", None, None),
        ("unknown", "dsa", "dsa", "prefill", None, None),
    ],
)
def test_stock_musa_draft_graph_selection(
    monkeypatch, phase, prefill, decode, mode, override, expected
):
    decode_module = ModuleType(
        "sglang.srt.speculative.eagle_draft_cuda_graph_runner"
    )
    extend_module = ModuleType(
        "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner"
    )

    class EAGLEDraftCudaGraphRunner:
        pass

    class EAGLEDraftExtendCudaGraphRunner:
        pass

    decode_module.EAGLEDraftCudaGraphRunner = EAGLEDraftCudaGraphRunner
    extend_module.EAGLEDraftExtendCudaGraphRunner = EAGLEDraftExtendCudaGraphRunner
    context = ModuleType("sglang.srt.runtime_context")
    context.attention_backends = lambda: (prefill, decode)
    context.get_spec = lambda: SimpleNamespace(
        speculative_attention_mode=mode, speculative_draft_attention_backend=override
    )
    for module in (decode_module, extend_module, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    platform = SimpleNamespace(
        supports_speculative_algorithm=lambda algorithm: algorithm == "EAGLE"
    )
    runners = {
        "decode": EAGLEDraftCudaGraphRunner,
        "extend": EAGLEDraftExtendCudaGraphRunner,
        None: None,
    }
    assert PlatformFL.get_speculative_graph_runner_cls(
        platform, "EAGLE", phase
    ) is runners[expected]
