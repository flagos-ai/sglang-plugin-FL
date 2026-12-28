# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from types import SimpleNamespace

import pytest
import torch

from sglang_fl.dispatch.backends.vendor.thead.patches.dsv4_w8a8_qkv_scales import (
    _load_weights,
)

_TARGET = "model.layers.2.self_attn.wqkv_a.weight_scale"
_Q = "layers.2.attn.wq_a.scale"
_KV = "model.layers.2.self_attn.wkv.weight_scale_inv"


def _model(quant="w8a8_int8", model_type="deepseek_v41", fused=True):
    return SimpleNamespace(
        config=SimpleNamespace(model_type=model_type, q_lora_rank=1280, head_dim=512),
        quant_config=SimpleNamespace(get_name=lambda: quant),
        named_parameters=lambda: [(_TARGET, torch.empty(1792, 1))] if fused else [],
    )


def _consume(model, weights, is_nextn=False):
    return list(weights)


@pytest.mark.parametrize("first_is_q", [True, False])
def test_split_scale_load_and_stream_lifetime(first_is_q):
    q = torch.arange(1280, dtype=torch.float32).reshape(-1, 1)
    kv = torch.arange(512, dtype=torch.float32).reshape(-1, 1) + 2000
    expected = torch.cat((q, kv), dim=0)
    first, second = ((_Q, q), (_KV, kv)) if first_is_q else ((_KV, kv), (_Q, q))
    other = ("layers.2.attn.compressor.wkv.scale", torch.ones(3, 1))

    def stream():
        yield first
        first[1].zero_()
        yield other
        yield second

    loaded = _load_weights(_consume, _model(), stream())
    assert [name for name, _ in loaded] == [other[0], _TARGET]
    assert loaded[0][1] is other[1]
    torch.testing.assert_close(loaded[1][1], expected, rtol=0, atol=0)


def test_already_combined_scale():
    scale = torch.randn(1792, 1)
    assert _load_weights(_consume, _model(), [(_TARGET, scale)])[0][1] is scale


@pytest.mark.parametrize(
    "kwargs,is_nextn",
    [
        ({"quant": "fp8"}, False),
        ({"model_type": "deepseek_v4"}, False),
        ({"fused": False}, False),
        ({}, True),
    ],
)
def test_only_fused_dsv41_w8a8_target_is_wrapped(kwargs, is_nextn):
    weights = [(_Q, torch.ones(1280, 1))]
    assert _load_weights(_consume, _model(**kwargs), weights, is_nextn) == weights


@pytest.mark.parametrize(
    "entries,error",
    [
        ([(_Q, 1280)], "incomplete"),
        ([(_Q, 1280), (_Q, 1280)], "invalid pair"),
        ([(_Q, 512), (_KV, 512)], "invalid W8A8"),
        ([(_Q, 1280), (_TARGET, 1792)], "combined and split"),
        ([(_Q, 1280), (_KV, 512), (_Q, 1280)], "duplicate"),
    ],
)
def test_invalid_scale_inputs(entries, error):
    weights = [(name, torch.ones(n, 1)) for name, n in entries]
    with pytest.raises(ValueError, match=error):
        _load_weights(_consume, _model(), weights)
