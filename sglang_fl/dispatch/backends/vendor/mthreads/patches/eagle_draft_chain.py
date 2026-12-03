# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Append the only available draft token for the preallocated top-1 chain."""

import ast

from ._function_patch import install_body_patch


def _use_single_candidate(body, _callback):
    expected_fallback = (
        "input_ids, hidden_states, scores, tree_info = "
        "select_top_k_tokens(i, topk_p, topk_index, hidden_states, scores, self.topk)"
    )
    loops = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "draft_tokens_topk1 is not None"
        and [ast.unparse(statement) for statement in node.body]
        == ["input_ids = topk_index.flatten()"]
        and node.orelse
        and ast.unparse(node.orelse[0]) == expected_fallback
    ]
    has_preallocated_return = any(
        isinstance(node, ast.If)
        and ast.unparse(node.test) == "topk1_chain_fits"
        and any(isinstance(statement, ast.Return) for statement in node.body)
        for node in body
    )
    if len(loops) != 1 or not has_preallocated_return:
        return False

    direct = ast.parse(
        "if topk1_chain_fits:\n"
        "    input_ids = topk_index.flatten()\n"
        "    token_list.append(topk_index)\n"
    ).body[0]
    direct.orelse = loops[0].orelse
    loops[0].orelse = [direct]
    return True


def setup_eagle_draft_chain() -> None:
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    install_body_patch(EagleDraftWorker.draft_forward, _use_single_candidate, None)
