# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import inspect

import torch

from sglang_fl.dispatch import resolve_op

from ._function_patch import install_body_patch


def _change_eagle_sample(body, callback):
    branches = [
        (i, node)
        for i, node in enumerate(body)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Call)
        and isinstance(node.test.func, ast.Name)
        and node.test.func.id == "_verify_uses_greedy"
    ]
    final_count = ast.parse("accept_lens = num_correct_drafts + 1").body[0]
    count_sites = [node for node in body if ast.dump(node) == ast.dump(final_count)]
    if len(branches) != 1 or len(count_sites) != 1:
        return False
    index, branch = branches[0]
    result = (
        ast.parse("predict, accept_index, num_correct_drafts = None").body[0].targets[0]
    )
    calls = [
        node
        for node in branch.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and ast.dump(node.targets[0]) == ast.dump(result)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "verify_tree_greedy_func"
    ]
    if len(calls) != 1:
        return False
    call = calls[0].value
    if call.args or [kw.arg for kw in call.keywords] != [
        "predicts",
        "accept_index",
        "accept_token_num",
        "candidates",
        "retrieve_index",
        "retrieve_next_token",
        "retrieve_next_sibling",
        "target_predict",
        "topk",
    ]:
        return False

    def reads_count(statement):
        return any(
            isinstance(node, ast.Name) and node.id == "num_correct_drafts"
            for node in ast.walk(statement)
        )

    # The only drafts-only consumers on this path are the HIP broadcast and
    # simulated acceptance. Neither is active while using the fused result.
    hip_test = ast.dump(ast.parse("_is_hip", mode="eval").body)
    simulation_test = ast.dump(ast.parse("SIMULATE_ACC_LEN > 0", mode="eval").body)
    for statement in branch.body[branch.body.index(calls[0]) + 1 :]:
        if reads_count(statement) and not (
            isinstance(statement, ast.If) and ast.dump(statement.test) == hip_test
        ):
            return False
    for statement in body[index + 1 : body.index(count_sites[0])]:
        if reads_count(statement) and not (
            isinstance(statement, ast.If)
            and ast.dump(statement.test) == simulation_test
        ):
            return False
    calls[0].targets[0].elts.append(ast.Name(id="committed_count", ctx=ast.Store()))
    call.func = ast.copy_location(ast.Name(id=callback, ctx=ast.Load()), call.func)
    call.args = [
        ast.Name(id="verify_tree_greedy_func", ctx=ast.Load()),
        ast.Name(id="verify_input", ctx=ast.Load()),
        ast.Name(id="SIMULATE_ACC_LEN", ctx=ast.Load()),
    ]
    body.insert(
        index, ast.copy_location(ast.parse("committed_count = False").body[0], branch)
    )
    site = count_sites[0]
    site.value = ast.copy_location(
        ast.parse(
            "num_correct_drafts if committed_count else num_correct_drafts + 1",
            mode="eval",
        ).body,
        site.value,
    )
    return True


def _verify_and_count(
    original,
    verify_input,
    simulation,
    *,
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrieve_index,
    retrieve_next_token,
    retrieve_next_sibling,
    target_predict,
    topk,
):
    inputs = (
        candidates,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        target_predict,
    )
    outputs = (predicts, accept_index, accept_token_num)
    selected = None
    if (
        candidates.device.type == "musa"
        and simulation <= 0
        and topk == 1
        and verify_input.draft_token_num == verify_input.max_tree_depth == 4
        and candidates.shape[0] > 0
        and all(
            t.device == candidates.device
            and t.shape == candidates.shape
            and t.is_contiguous()
            and t.dtype in (torch.int32, torch.int64)
            for t in inputs
        )
    ):
        try:
            selected = resolve_op("eagle_greedy_verify")
        except RuntimeError:
            # No implementation was selected. No output writes have started.
            pass
    if selected is None:
        return (*original(*outputs, *inputs, topk=topk), False)
    selected(*outputs, *inputs)
    return (*outputs, True)


def apply_eagle_greedy_patch() -> None:
    try:
        from sglang.srt.speculative import eagle_utils
    except ImportError:
        return

    target = getattr(eagle_utils, "eagle_sample", None)
    if target is None or getattr(eagle_utils, "_is_hip", False):
        return
    if tuple(inspect.signature(target).parameters) != (
        "verify_input",
        "batch",
        "logits_output",
        "grammar_mask",
        "uno_target_max_top_k",
        "watermark_state",
        "watermark_full_mask",
    ):
        return
    install_body_patch(target, _change_eagle_sample, _verify_and_count)
