# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fuse greedy draft token selection and reuse the preallocated chain."""

import ast

import torch
from sglang_fl.dispatch import resolve_op

from ._function_patch import install_body_patches


def _select_topk1(logits, positions=None):
    if (
        logits.device.type == "musa"
        and logits.ndim == 2
        and logits.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and 0 < logits.shape[-1] < 2**31
        and (
            positions is None
            or (
                positions.device == logits.device
                and positions.shape == (logits.shape[0],)
                and positions.dtype in (torch.int32, torch.int64)
                and positions.stride(0) > 0
            )
        )
    ):
        try:
            select = resolve_op("draft_topk1_inplace")
        except RuntimeError:
            pass
        else:
            return select(logits, positions)
    indices = torch.argmax(logits, dim=-1, keepdim=True)
    probabilities = torch.ones_like(indices, dtype=torch.float32)
    if positions is not None:
        positions.add_(1)
    return probabilities, indices


def _match_branch(body, test, original, *, use_else=False):
    expected_test = ast.dump(ast.parse(test, mode="eval").body)
    source = ast.parse(original).body
    expected = [ast.dump(statement) for statement in source]
    matches = []
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.If) and ast.dump(node.test) == expected_test:
            branch = node.orelse if use_else else node.body
            if [ast.dump(statement) for statement in branch] == expected:
                matches.append(branch)
    return matches[0] if len(matches) == 1 else None


def _patch_draft_forward(body, callback):
    branch = _match_branch(
        body,
        "_is_cuda or _is_hip",
        "topk_index = torch.argmax(logits_output.next_token_logits, dim=-1, keepdim=True)\n"
        "topk_p = torch.ones_like(topk_index, dtype=torch.float32)\n"
        "forward_batch.positions.add_(1)",
        use_else=True,
    )
    if branch is None:
        return False
    chain = _match_branch(
        body,
        "draft_tokens_topk1 is not None",
        "input_ids = topk_index.flatten()",
    )
    if chain is None:
        return False
    chain_if = next(
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.If) and node.body is chain
    )
    if not chain_if.orelse:
        return False
    # The native final assembly already keeps every token in this chain and
    # returns preallocated parent and score-index tensors.
    direct = ast.parse(
        "if topk1_chain_fits:\n"
        "    input_ids = topk_index.flatten()\n"
        "    token_list.append(topk_index)"
    ).body[0]
    direct.orelse = chain_if.orelse
    chain_if.orelse = [direct]
    branch[:] = ast.parse(
        f"topk_p, topk_index = {callback}(logits_output.next_token_logits, forward_batch.positions)"
    ).body
    return True


def _patch_draft_extend(body, callback):
    branch = _match_branch(
        body,
        "self.topk == 1 and not _is_hip",
        "ret_topk_index = torch.argmax(draft_logits_output.next_token_logits, dim=-1, keepdim=True)\n"
        "ret_topk_p = torch.ones_like(ret_topk_index, dtype=torch.float32)\n"
        "ret_draft_probs = None",
    )
    if branch is None:
        return False
    branch[:2] = ast.parse(
        f"ret_topk_p, ret_topk_index = {callback}(draft_logits_output.next_token_logits)"
    ).body
    return True


def setup_eagle_draft_chain() -> None:
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    install_body_patches(
        (
            (EagleDraftWorker.draft_forward, _patch_draft_forward, _select_topk1),
            (
                EagleDraftWorker._draft_extend_for_decode,
                _patch_draft_extend,
                _select_topk1,
            ),
        )
    )
