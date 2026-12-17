"""CPU checks for the SGLang 1.0 CUDA call contracts at the dispatch boundary."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_fl.dispatch import fla_patch
from sglang_fl.dispatch.backends.vendor.cuda.impl.rotary import rotary_embedding_cuda
from sglang_fl.dispatch.bridge import (
    fla_chunk,
    fla_fused_recurrent,
    rotary_embedding,
    topk,
)


@pytest.mark.parametrize("is_neox", [True, False])
def test_partial_rope_calls_cuda_kernel_with_original_cache(monkeypatch, is_neox):
    # Match the unified kernel's keyword-only is_neox and [tokens, heads, dim].
    cache = torch.arange(12, dtype=torch.float32).view(3, 4)
    positions = torch.tensor([2, 0])
    q = torch.zeros(2, 16, dtype=torch.bfloat16)
    k = torch.ones(2, 8, dtype=torch.bfloat16)
    layer = SimpleNamespace(head_size=8, is_neox_style=is_neox, cos_sin_cache=cache)
    calls = []

    def kernel(q, k, cos_sin_cache, positions, *, is_neox):
        calls.append((cos_sin_cache, positions, is_neox))
        assert q.shape == (2, 2, 4) and k.shape == (2, 1, 4)
        q.fill_(3)
        k.fill_(4)

    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.attention.rope",
        SimpleNamespace(apply_rope_with_cos_sin_cache_inplace=kernel),
    )
    monkeypatch.setattr(
        rotary_embedding,
        "call_op",
        lambda name, *a, **kw: rotary_embedding_cuda(*a, **kw),
    )
    qr, kr = rotary_embedding.rotary_embedding_bridge(layer, positions, q, k)
    assert len(calls) == 1
    passed_cache, passed_positions, passed_style = calls[0]
    assert (
        passed_cache is cache
        and passed_positions is positions
        and passed_style is is_neox
    )
    for result, shape, rotated, tail in ((qr, q.shape, 3, 0), (kr, k.shape, 4, 1)):
        assert result.shape == shape
        heads = result.view(2, -1, 8)
        assert (heads[..., :4] == rotated).all() and (heads[..., 4:] == tail).all()


@pytest.mark.parametrize("mode", ["inplace_update", "graph", "mapped"])
def test_chunk_modes_forward_original_buffers_to_native(monkeypatch, mode):
    tensor = torch.ones(1, 2, 1, 4)
    options = {
        "inplace_update": {"inplace_update": False},
        "graph": {
            "chunk_indices": torch.tensor([[0, 0]]),
            "chunk_offsets": torch.tensor([0, 1]),
        },
        "mapped": {
            "out": torch.empty_like(tensor),
            "output_indices": torch.tensor([1, 0]),
        },
    }[mode]
    native = Mock()
    monkeypatch.setattr(fla_patch, "_originals", {"chunk_gated_delta_rule": native})
    monkeypatch.setattr(fla_chunk, "call_op", Mock(side_effect=AssertionError))
    result = fla_chunk.chunk_gated_delta_rule_bridge(*([tensor] * 5), **options)
    native.assert_called_once()
    assert result is native.return_value
    for name, value in options.items():
        assert native.call_args.kwargs[name] is value


def test_recurrent_last_positional_argument_is_l2norm(monkeypatch):
    dispatch = Mock()
    monkeypatch.setattr(fla_fused_recurrent, "call_op", dispatch)
    x = torch.ones(1, 2, 1, 4)
    fla_fused_recurrent.fused_recurrent_gated_delta_rule_bridge(
        x, x, x, x, x, 0.5, None, False, None, True
    )
    assert dispatch.call_args.kwargs["use_qk_l2norm_in_kernel"] is True
    assert dispatch.call_args.kwargs["ssm_state_indices"] is None


@pytest.mark.parametrize("option", ["dynamic_expert_bias", "router_logits_partials"])
def test_topk_special_modes_reach_upstream_router(monkeypatch, option):
    native = Mock()
    monkeypatch.setattr(topk, "call_op", Mock(side_effect=AssertionError))
    hidden, logits, extra, count, placement = (object() for _ in range(5))
    output = topk.topk_bridge(
        SimpleNamespace(forward_cuda=native),
        hidden,
        logits,
        num_token_non_padded=count,
        expert_location_dispatch_info=placement,
        **{option: extra},
    )
    assert output is native.return_value
    native.assert_called_once()
    assert native.call_args.args == (hidden, logits)
    assert native.call_args.kwargs[option] is extra
    assert native.call_args.kwargs["num_token_non_padded"] is count
    assert native.call_args.kwargs["expert_location_dispatch_info"] is placement
