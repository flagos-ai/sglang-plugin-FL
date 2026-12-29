# SPDX-License-Identifier: Apache-2.0
"""Unit checks plus a hardware comparison against the configured MetaX backend."""

import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_file(name):
    root = Path(__file__).resolve().parents[3]
    f = (
        root
        / "sglang_fl"
        / "dispatch"
        / "backends"
        / "vendor"
        / "metax"
        / "patches"
        / (name + ".py")
    )
    spec = importlib.util.spec_from_file_location(name, f)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mla = _load_file("c588_mla")


class Backend:
    def forward_extend(self, q, k, v, layer, forward_batch):
        if forward_batch.fail:
            raise ValueError("stop")
        return self.extend_attention_fwd()

    def extend_attention_fwd(self, *args, **kwargs):
        return "original"


def test_disabled_and_missing(monkeypatch):
    b = Backend()
    monkeypatch.delenv("SGLANG_FL_METAX_C588_MLA", raising=False)
    monkeypatch.setattr(mla, "_load", lambda: object())
    mla.install(b)
    assert "forward_extend" not in vars(b)
    monkeypatch.setenv("SGLANG_FL_METAX_C588_MLA", "1")
    monkeypatch.setattr(mla, "_load", lambda: None)
    mla.install(b)
    assert "forward_extend" not in vars(b)


def test_scope(monkeypatch):
    b = Backend()
    monkeypatch.setenv("SGLANG_FL_METAX_C588_MLA", "1")
    monkeypatch.setattr(mla, "_load", lambda: object())
    mla.install(b)
    wrapped = b.extend_attention_fwd
    mla.install(b)
    assert b.extend_attention_fwd is wrapped
    assert wrapped() == "original"
    monkeypatch.setattr(mla, "dispatch", lambda op, args, kwargs, prefix: prefix)
    batch = SimpleNamespace(extend_prefix_lens_cpu=[1024], fail=False)
    args = (None,) * 4
    assert b.forward_extend(*args, batch) == 1024
    assert wrapped() is None
    batch.extend_prefix_lens_cpu = [1024, 2048]
    assert b.forward_extend(*args, forward_batch=batch) is None
    batch.extend_prefix_lens_cpu = [3072]
    assert b.forward_extend(*args, forward_batch=batch) == 3072
    batch.fail = True
    with pytest.raises(ValueError):
        b.forward_extend(*args, batch)
    assert wrapped() is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 only",
)
@pytest.mark.parametrize("prefix", range(1024, 7169, 1024))
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.no_grad()
def test_exact_extend(prefix, dtype, monkeypatch):
    if mla._load() is None:
        pytest.skip("Build libc588_mla.so first")
    try:
        from sglang.kernels.ops.attention import extend_attention as att
    except ImportError:
        from sglang.srt.layers.attention.triton_ops import extend_attention as att
    mx = _load_file("triton_attention")
    monkeypatch.setattr(
        att,
        "_get_block_sizes_for_extend_attention",
        mx._get_block_sizes_for_extend_attention_metax,
    )
    monkeypatch.setattr(
        att, "_fwd_kernel", mx._ScenarioKernel(att._fwd_kernel, "flashattn-fwd")
    )
    gen = torch.Generator(device="cuda").manual_seed(2345 + prefix)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    q, k, v = rand(1024, 8, 576), rand(1024, 1, 576), rand(1024, 1, 512)
    buf = rand(2 * prefix, 1, 576)
    out = torch.empty((1024, 8, 512), device="cuda", dtype=q.dtype)
    idx = torch.randperm(len(buf), device="cuda", dtype=dtype, generator=gen)[:prefix]
    qo = torch.tensor([0, 1024], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, prefix], device="cuda", dtype=torch.int32)
    args = [
        q,
        k,
        v,
        out,
        buf,
        buf[:, :, :512],
        qo,
        kv,
        idx,
        None,
        True,
        None,
        1024,
        1.0,
        1.0,
        0.082,
    ]
    modern = (
        "extend_seq_lens_cpu" in inspect.signature(att.extend_attention_fwd).parameters
    )
    kw = (mla._KWARGS if modern else mla._LEGACY).copy()
    assert mla.eligible(args, kw, prefix)
    for bad in [
        {"page_size": 2},
        {"logit_cap": 1.0},
        {"extend_seq_lens_cpu": [512, 512]},
        {"sinks": q},
        {"score_mod": object()},
    ]:
        assert not mla.eligible(args, {**kw, **bad}, prefix)
    assert not mla.eligible(args, kw, prefix - 1)
    att.extend_attention_fwd(*args, **kw)
    args[3] = torch.empty_like(out)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected fallback")

    assert mla.dispatch(unexpected, args, kw, prefix) is None
    assert torch.equal(out, args[3])


def test_page_size(monkeypatch):
    monkeypatch.setenv("SGLANG_FL_METAX_C588_MLA", "1")
    monkeypatch.setattr(mla, "_load", lambda: object())
    backend = Backend()
    backend.page_size = 8
    mla.install(backend)
    assert "forward_extend" not in vars(backend)
