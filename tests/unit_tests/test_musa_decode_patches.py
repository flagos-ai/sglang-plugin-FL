# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang_fl.dispatch.backends.vendor.mthreads.patches import (
    eagle_greedy,
    radix_checkpoint,
)
from sglang_fl.dispatch.backends.vendor.mthreads.patches._function_patch import (
    install_body_patch,
    install_body_patches,
)


class _Checkpoint:
    def checkpoint_into_tree(self, req, *, up_to, **kwargs):
        kv_indices = req
        page_aligned_len = up_to
        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)
        return values


def test_checkpoint_updates_existing_reference_and_is_idempotent():
    cache = _Checkpoint()
    original = _Checkpoint.checkpoint_into_tree
    code = original.__code__
    callback_name = f"_sglang_fl_musa_{original.__name__}"
    inputs = torch.arange(8, dtype=torch.int64)
    calls = []

    def copy_prefix(owner, indices, length):
        calls.append((owner, length))
        return indices[:length].clone()

    try:
        assert install_body_patch(
            original, radix_checkpoint._change_checkpoint, copy_prefix
        )
        patched_code = original.__code__
        assert install_body_patch(
            original, radix_checkpoint._change_checkpoint, copy_prefix
        )
        assert original.__code__ is patched_code
        output = original(cache, inputs, up_to=4)
        inputs.fill_(-1)
        assert output.tolist() == [0, 1, 2, 3]
        assert calls == [(cache, 4)]
    finally:
        original.__code__ = code
        original.__globals__.pop(callback_name, None)


def test_unknown_checkpoint_remains_native():
    def unrelated(self, req, *, up_to, **kwargs):
        return req

    code = unrelated.__code__
    assert not install_body_patch(
        unrelated, radix_checkpoint._change_checkpoint, object()
    )
    assert unrelated.__code__ is code


def test_patch_group_is_not_installed_when_a_second_body_is_unsupported():
    def unrelated(self, req, *, up_to, **kwargs):
        return req

    original = _Checkpoint.checkpoint_into_tree
    code = original.__code__
    match = radix_checkpoint._change_checkpoint
    assert not install_body_patches(
        ((original, match, object()), (unrelated, match, object()))
    )
    assert original.__code__ is code
    assert "_sglang_fl_musa_checkpoint_into_tree" not in original.__globals__


def _verify_args(device="musa", topk=1, simulation=0):
    tensor = SimpleNamespace(
        device=SimpleNamespace(type=device),
        shape=(1, 4),
        dtype=torch.int32,
        is_contiguous=lambda: True,
    )
    output = [object() for _ in range(3)]
    return (
        SimpleNamespace(draft_token_num=4, max_tree_depth=4),
        simulation,
        dict(
            predicts=output[0],
            accept_index=output[1],
            accept_token_num=output[2],
            candidates=tensor,
            retrieve_index=tensor,
            retrieve_next_token=tensor,
            retrieve_next_sibling=tensor,
            target_predict=tensor,
            topk=topk,
        ),
    )


@pytest.mark.parametrize(
    ("device", "topk", "simulation"), [("cpu", 1, 0), ("musa", 2, 0), ("musa", 1, 2)]
)
def test_eagle_unsupported_calls_native(monkeypatch, device, topk, simulation):
    def unexpected(_):
        pytest.fail("unsupported verification reached dispatch")

    monkeypatch.setattr(eagle_greedy, "resolve_op", unexpected)
    verify_input, simulation, inputs = _verify_args(device, topk, simulation)
    native = lambda *args, **kwargs: ("pred", "index", "count")
    assert eagle_greedy._verify_and_count(
        native, verify_input, simulation, **inputs
    ) == ("pred", "index", "count", False)


def test_eagle_only_falls_back_before_dispatch_execution(monkeypatch):
    verify_input, simulation, inputs = _verify_args()
    calls = []

    def native(*args, **kwargs):
        calls.append("native")
        return "pred", "index", "count"

    def unavailable(op):
        assert op == "eagle_greedy_verify"
        raise RuntimeError("no implementation")

    def failing(*args):
        calls.append("fused")
        raise RuntimeError("device failure")

    monkeypatch.setattr(eagle_greedy, "resolve_op", unavailable)
    assert (
        eagle_greedy._verify_and_count(native, verify_input, simulation, **inputs)[-1]
        is False
    )
    monkeypatch.setattr(eagle_greedy, "resolve_op", lambda _: failing)
    with pytest.raises(RuntimeError, match="device failure"):
        eagle_greedy._verify_and_count(native, verify_input, simulation, **inputs)
    assert calls == ["native", "fused"]
