# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib.metadata import version

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "musa")
    or not torch.musa.is_available()
    or version("sglang").split("+", 1)[0] != "0.5.18",
    reason="requires SGLang 0.5.18 on MUSA",
)


@pytest.mark.parametrize(("rows", "renormalize"), [(0, True), (1, False), (47, True)])
def test_native_top8_matches_stable_expert_order(rows, renormalize):
    import sglang_fl

    sglang_fl.load_plugin()
    from sglang.srt.layers.moe import topk

    from sglang_fl.dispatch.backends.vendor.mthreads.impl.mtp_topk import (
        fused_topk_native_musa,
    )

    assert topk.fused_topk_native is fused_topk_native_musa
    logits = torch.randn(
        rows, 256, generator=torch.Generator().manual_seed(174)
    ).bfloat16()
    if rows:
        logits[0].fill_(-2)
        logits[0, :7] = 2
        logits[0, [12, 91, 136, 209, 250]] = 1
    if rows > 2:
        logits[1].zero_()
        logits[2].fill_(float("nan"))

    device_logits = logits.to("musa")
    weights, ids = topk.fused_topk_native(
        device_logits[:, :1], device_logits, 8, renormalize
    )
    torch.musa.synchronize()
    values, order = (
        logits.float().softmax(-1).sort(dim=-1, descending=True, stable=True)
    )
    expected = values[:, :8]
    if renormalize:
        expected = expected / expected.sum(-1, keepdim=True)
    torch.testing.assert_close(ids.cpu(), order[:, :8])
    torch.testing.assert_close(weights.cpu(), expected, equal_nan=True)


@pytest.mark.parametrize(
    ("device", "experts", "k", "biased", "scoring"),
    [
        ("cpu", 256, 8, False, "softmax"),
        ("musa", 128, 8, False, "softmax"),
        ("musa", 256, 4, False, "softmax"),
        ("musa", 256, 8, True, "softmax"),
        ("musa", 256, 8, False, "sigmoid"),
    ],
)
def test_other_gates_delegate_to_sglang(
    monkeypatch, device, experts, k, biased, scoring
):
    from unittest.mock import Mock

    from sglang.srt.layers.moe import topk

    from sglang_fl.dispatch.backends.vendor.mthreads.impl.mtp_topk import (
        fused_topk_native_musa,
    )

    logits = torch.zeros(1, experts, device=device)
    hidden = logits[:, :1]
    bias = logits[0] if biased else None
    original = Mock()
    monkeypatch.setattr(topk, "fused_topk_torch_native", original)
    result = fused_topk_native_musa(hidden, logits, k, True, bias, scoring)
    assert result is original.return_value
    original.assert_called_once_with(hidden, logits, k, True, bias, scoring)
