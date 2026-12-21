import sys
from types import SimpleNamespace

import pytest
import torch

import sglang_fl.dispatch.bridge.rotary_embedding as bridge
from sglang_fl.dispatch.backends.vendor.cuda.impl.rotary import rotary_embedding_cuda


def test_rotary_embedding_bridge_extracts_cache_and_forwards(monkeypatch) -> None:
    positions = torch.tensor([0, 2])
    query = torch.randn(2, 8)
    key = torch.randn(2, 8)
    cos = torch.randn(4, 4)
    sin = torch.randn(4, 4)
    obj = SimpleNamespace(
        cos_sin_cache=torch.cat([cos, sin], dim=-1),
        head_size=4,
        is_neox_style=True,
    )
    q_embed = torch.randn(2, 2, 4)
    k_embed = torch.randn(2, 2, 4)
    calls = []

    def fake_call_op(*args, **kwargs):
        calls.append((args, kwargs))
        return q_embed, k_embed

    monkeypatch.setattr(bridge, "call_op", fake_call_op)

    out_q, out_k = bridge.rotary_embedding_bridge(obj, positions, query, key)

    args, kwargs = calls[0]
    assert args[0] == "rotary_embedding"
    assert args[1] is obj
    assert args[2].shape == (2, 2, 4)
    assert args[3].shape == (2, 2, 4)
    torch.testing.assert_close(args[4], cos)
    torch.testing.assert_close(args[5], sin)
    assert args[6] is positions
    assert kwargs == {"rotary_interleaved": False, "inplace": True}
    torch.testing.assert_close(out_q, q_embed.reshape_as(query))
    torch.testing.assert_close(out_k, k_embed.reshape_as(key))


def test_rotary_embedding_bridge_applies_offsets(monkeypatch) -> None:
    positions = torch.tensor([0, 2])
    offsets = torch.tensor([1, 1])
    query = torch.randn(2, 8)
    key = torch.randn(2, 8)
    obj = SimpleNamespace(
        cos_sin_cache=torch.randn(4, 8),
        head_size=4,
        is_neox_style=False,
    )
    captured_positions = None

    def fake_call_op(*args, **kwargs):
        nonlocal captured_positions
        captured_positions = args[6]
        return args[2], args[3]

    monkeypatch.setattr(bridge, "call_op", fake_call_op)

    bridge.rotary_embedding_bridge(obj, positions, query, key, offsets=offsets)

    torch.testing.assert_close(captured_positions, positions + offsets)


def test_rotary_embedding_bridge_handles_partial_rotary_dim(monkeypatch) -> None:
    positions = torch.tensor([0, 1])
    query = torch.randn(2, 8)
    key = torch.randn(2, 8)
    pass_q = query.view(2, 2, 4)[..., 2:].clone()
    pass_k = key.view(2, 2, 4)[..., 2:].clone()
    obj = SimpleNamespace(
        cos_sin_cache=torch.randn(4, 2),
        head_size=4,
        is_neox_style=True,
    )

    def fake_call_op(*args, **kwargs):
        q_rot = args[2]
        k_rot = args[3]
        return torch.zeros_like(q_rot), torch.ones_like(k_rot)

    monkeypatch.setattr(bridge, "call_op", fake_call_op)

    out_q, out_k = bridge.rotary_embedding_bridge(obj, positions, query, key)
    out_q = out_q.view(2, 2, 4)
    out_k = out_k.view(2, 2, 4)

    torch.testing.assert_close(out_q[..., :2], torch.zeros_like(out_q[..., :2]))
    torch.testing.assert_close(out_q[..., 2:], pass_q)
    torch.testing.assert_close(out_k[..., :2], torch.ones_like(out_k[..., :2]))
    torch.testing.assert_close(out_k[..., 2:], pass_k)


def test_rotary_embedding_bridge_falls_through_for_fused_kv_arg() -> None:
    expected = (torch.randn(2, 8), torch.randn(2, 8))
    obj = SimpleNamespace(
        forward_native=lambda *args: expected,
        cos_sin_cache=torch.randn(4, 8),
        head_size=4,
    )

    result = bridge.rotary_embedding_bridge(
        obj,
        torch.tensor([0, 1]),
        torch.randn(2, 8),
        torch.randn(2, 8),
        fused_set_kv_buffer_arg=object(),
    )

    assert result is expected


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
        bridge,
        "call_op",
        lambda name, *a, **kw: rotary_embedding_cuda(*a, **kw),
    )
    qr, kr = bridge.rotary_embedding_bridge(layer, positions, q, k)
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
