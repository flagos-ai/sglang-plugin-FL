# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import sglang_fl.dispatch as dispatch
from sglang_fl.dispatch.backends.vendor.mthreads.patches import masked_swiglu


@pytest.mark.parametrize(
    "capture, bounded, missing, fail, expected",
    [
        (False, False, False, False, "masked_swiglu_fp8"),
        (True, True, False, False, "masked_swiglu_fp8_from_bounded_dispatch"),
        (True, False, False, False, "upstream"),
        (False, False, True, False, "upstream"),
        (True, True, False, True, "masked_swiglu_fp8_from_bounded_dispatch"),
    ],
)
def test_masked_dispatch_plans_before_gateup(
    monkeypatch, capture, bounded, missing, fail, expected
):
    layers = ModuleType("sglang.srt.layers")
    layers.deep_gemm_wrapper = SimpleNamespace(DEEPGEMM_SCALE_UE8M0=False)
    monkeypatch.setitem(sys.modules, layers.__name__, layers)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(is_current_stream_capturing=lambda: capture),
        raising=False,
    )
    events = []
    device = SimpleNamespace(type="musa", index=0)
    counts = SimpleNamespace(
        device=device, dtype=torch.int32, shape=(2,), is_contiguous=lambda: True
    )
    grouped = SimpleNamespace(device=device, ndim=3, shape=(2, 4, 128))
    inputs = SimpleNamespace(masked_m=counts, hidden_states=grouped)
    weights = SimpleNamespace(
        w13_weight=SimpleNamespace(size=lambda dim: 256), block_shape=(128, 128)
    )
    config = SimpleNamespace(
        activation="silu", gemm1_alpha=None, silu_mul_keep_fp32=True
    )
    runner = SimpleNamespace(config=config, use_swizzle=False, swiglu_limit=7.0)
    gateup = object()

    def resolve(name):
        events.append(("resolve", name))
        if missing:
            raise RuntimeError("no implementation")

        def provider(value, live_counts, *, swiglu_limit, keep_fp32):
            assert value is gateup and live_counts is counts
            assert swiglu_limit == 7.0 and keep_fp32
            events.append(("activation", name))
            if fail:
                raise RuntimeError("provider failed")
            return name

        return provider

    def upstream(*args, **kwargs):
        events.append(("activation", "upstream"))
        return "upstream"

    def run(*args):
        events.append(("gemm", "gateup"))
        result = masked_swiglu._varlen_swiglu(
            upstream,
            gateup,
            counts,
            128,
            2,
            swiglu_limit=7.0,
            silu_mul_keep_fp32=True,
        )
        events.append(("gemm", "down"))
        return result

    def call():
        return masked_swiglu._run_masked_gemm(
            run, runner, inputs, weights, {"deepep_v2_masked": bounded}
        )

    monkeypatch.setattr(dispatch, "resolve_op", resolve)
    if fail:
        with pytest.raises(RuntimeError, match="provider failed"):
            call()
    else:
        assert call() == expected
    if not capture or bounded:
        name = (
            "masked_swiglu_fp8_from_bounded_dispatch"
            if capture
            else "masked_swiglu_fp8"
        )
        assert events.pop(0) == ("resolve", name)
    assert events == [
        ("gemm", "gateup"),
        ("activation", expected),
        *([] if fail else [("gemm", "down")]),
    ]
    assert masked_swiglu._MASKED_ACTIVATION.get() is None
