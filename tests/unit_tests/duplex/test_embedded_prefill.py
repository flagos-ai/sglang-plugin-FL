# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-side policy tests. Real graph equivalence needs a TP1 accelerator."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from sglang_fl.duplex import prefill  # noqa: E402


def make_batch(n=14):
    return SimpleNamespace(
        batch_size=1,
        input_ids=torch.arange(n),
        input_embeds=torch.ones(n, 3),
        forward_mode=SimpleNamespace(is_extend=lambda: True),
        mamba_track_mask=None,
        extend_prefix_lens_cpu=[21],
        replace_embeds=None,
    )


def test_exact_warmed_shape(monkeypatch):
    visits = []

    class Fake:
        def __init__(self, runner, fb, capacity):
            visits.append((len(fb.input_ids), capacity))

        def run(self, fb):
            return fb.input_embeds.clone()

    monkeypatch.setattr(prefill, "_MediaBucket", Fake)
    r = prefill.EmbeddedPrefillRunner(SimpleNamespace(runner=None, capacity=16384))
    batch = make_batch()
    assert not r.can_run_graph(batch)
    with pytest.raises(RuntimeError, match="live"):
        r.execute(batch)
    r.building = True
    assert r.can_run_graph(batch)
    a = r.execute(batch)
    r.building = False
    batch.input_embeds.add_(10)
    b = r.execute(batch)
    assert not torch.equal(a, b)
    assert visits == [(14, 16384)] and r.info() == dict(sizes=[14], replays=2)
    assert r.can_run_graph(make_batch())
    assert not r.can_run_graph(make_batch(45))
    for key, value in (
        ("batch_size", 2),
        ("mamba_track_mask", object()),
        ("input_embeds", None),
        ("extend_prefix_lens_cpu", None),
        ("replace_embeds", object()),
        ("forward_mode", SimpleNamespace(is_extend=lambda: False)),
    ):
        candidate = make_batch()
        setattr(candidate, key, value)
        assert not r.can_run_graph(candidate)
    r.enabled = False
    assert not r.can_run_graph(batch)


@pytest.mark.parametrize("wrong", [None, "logits", "hidden", "replay", "raise"])
def test_startup_crosscheck_and_cleanup(wrong):
    r = prefill.EmbeddedPrefillRunner(SimpleNamespace(role="test"))

    class Scratch:
        length = 9

        @contextmanager
        def speculative(self):
            n = self.length
            try:
                yield
            finally:
                self.length = n

    s = Scratch()
    calls = []

    def step():
        assert s.length == 9
        s.length += 14
        calls.append((r.enabled, r.building))
        if r.building and wrong == "raise":
            raise RuntimeError("capture failed")
        result = SimpleNamespace(
            logits=torch.ones(3), hidden=torch.ones(1), replay=r.enabled
        )
        if r.enabled and not r.building:
            if wrong in ("logits", "hidden"):
                getattr(result, wrong).zero_()
            if wrong == "replay":
                result.replay = False
        return result

    if wrong is None:
        r.warm(s, step)
        assert calls == [(False, False), (True, True), (True, False)]
    else:
        with pytest.raises(RuntimeError, match="capture failed|differs"):
            r.warm(s, step)
    assert s.length == 9 and not r.building and r.enabled


@pytest.mark.parametrize(
    "kind,hybrid,excluded",
    [
        ("musa", True, True),
        ("musa", False, False),
        ("cuda", True, False),
        ("cuda", False, False),
    ],
)
def test_prefill_policy(kind, hybrid, excluded):
    reason = prefill.prefill_exclusion(SimpleNamespace(type=kind), hybrid)
    assert reason == ("musa_hybrid_extend_replay_unsafe" if excluded else None)
