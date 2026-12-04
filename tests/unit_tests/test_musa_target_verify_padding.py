# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang_fl.dispatch.backends.vendor.mthreads.patches import target_verify_padding


def _batch(target, rows=5):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: target),
        input_ids=SimpleNamespace(shape=(rows,), device=SimpleNamespace(type="musa")),
    )


def _args():
    q = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
    return {
        "q_nope": q,
        "q_rope": q + 10,
        "page_table": torch.arange(20, dtype=torch.int32).reshape(5, 4),
    }


def test_replay_updates_captured_count_and_neutralizes_padding(monkeypatch):
    batch = _batch(True)
    runner = SimpleNamespace(enable_pdmux=False, raw_num_token=3)
    cpu_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda shape, *, dtype, device: cpu_empty(shape, dtype=dtype)
    )
    captured = target_verify_padding._capture_prepare(
        lambda _runner, _size, **kwargs: (batch,),
        runner,
        5,
    )
    count = batch._fl_target_verify_real_rows
    assert captured[0] is batch and count.item() == 5

    for rows in (3, 1, 5, 0):
        runner.raw_num_token = rows
        out = object()
        returned = target_verify_padding._load_batch(
            lambda *_args: out, runner, _batch(True)
        )
        assert returned is out and batch._fl_target_verify_real_rows is count
        initial = _args()
        args = dict(initial)
        target_verify_padding.mask_target_verify_padding(batch, args)
        for name in ("q_nope", "q_rope", "page_table"):
            assert torch.equal(args[name][:rows], initial[name][:rows])
        assert torch.count_nonzero(args["q_nope"][rows:]).item() == 0
        assert torch.count_nonzero(args["q_rope"][rows:]).item() == 0
        assert (args["page_table"][rows:] == -1).all()
        assert args["page_table"]._fl_target_verify_padding
        assert torch.equal(initial["page_table"], _args()["page_table"])


def test_non_verify_is_unchanged_and_invalid_page_layout_is_rejected():
    batch = _batch(False)
    batch._fl_target_verify_real_rows = torch.tensor(2, dtype=torch.int32)
    original = _args()
    args = dict(original)
    target_verify_padding.mask_target_verify_padding(batch, args)
    assert all(args[name] is original[name] for name in original)
    batch.forward_mode.is_target_verify = lambda: True
    args["page_table"] = args["page_table"][:-1]
    with pytest.raises(ValueError, match="page-table row per query"):
        target_verify_padding.mask_target_verify_padding(batch, args)
    assert args["q_nope"] is original["q_nope"]
