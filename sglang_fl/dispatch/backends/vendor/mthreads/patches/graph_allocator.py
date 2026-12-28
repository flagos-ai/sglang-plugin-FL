# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patch


def _capture_error_mode(runner):
    import torch

    # The pinned MUSA allocator grows the graph-private pool on demand.
    return "relaxed" if torch.device(runner.device).type == "musa" else "global"


def _route_capture_mode(body, callback, constructor, parameters):
    matches = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == constructor
        and not node.args
        and {keyword.arg for keyword in node.keywords} == parameters
    ]
    if len(matches) != 1:
        return False
    mode = ast.parse(f"{callback}(self._cuda_graph_runner)", mode="eval").body
    matches[0].keywords.append(ast.keyword(arg="capture_error_mode", value=mode))
    return True


def _route_full_capture_mode(body, callback):
    return _route_capture_mode(
        body, callback, "graph_ctx", {"cuda_graph", "pool", "stream"}
    )


def _route_breakable_capture_mode(body, callback):
    return _route_capture_mode(
        body,
        callback,
        "BreakableCUDAGraphCapture",
        {"cuda_graph", "pool", "stream", "barrier_fn"},
    )


def _append_replay_fence(body, callback):
    replay_scopes = [
        node
        for node in body
        if isinstance(node, ast.Try)
        and len(node.body) == 1
        and isinstance(node.body[0], ast.For)
        and ast.unparse(node.body[0].iter) == "enumerate(self._segments)"
        and len(node.finalbody) == 1
        and ast.unparse(node.finalbody[0]) == "_current_stream_var.reset(token)"
    ]
    if len(replay_scopes) != 1:
        return False
    replay_scopes[0].body.extend(ast.parse(f"{callback}(stream)").body)
    return True


def _finish_replay(stream):
    # Wait once for MUSA outputs, after all captured segments and eager breaks.
    stream.synchronize()


def _hybrid_uses_dsa(backend):
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    return isinstance(backend, HybridLinearAttnBackend) and isinstance(
        backend.full_attn_backend, DeepseekSparseAttnBackend
    )


def _include_hybrid_dsa(body, callback):
    if (
        len(body) != 2
        or not isinstance(body[-1], ast.Return)
        or ast.unparse(body[-1].value)
        != "isinstance(self.model_runner.attn_backend, DeepseekSparseAttnBackend)"
    ):
        return False
    body[-1].value = ast.BoolOp(
        op=ast.Or(),
        values=[
            body[-1].value,
            ast.parse(f"{callback}(self.model_runner.attn_backend)", mode="eval").body,
        ],
    )
    return True


def apply_graph_allocator_patch() -> None:
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    try:
        from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
            FullCudaGraphBackend,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "sglang.srt.model_executor.runner_backend",
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend",
        }:
            raise
        return
    install_body_patch(
        FullCudaGraphBackend.capture_one, _route_full_capture_mode, _capture_error_mode
    )
    try:
        from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
            BreakableCudaGraphBackend,
            BreakableCUDAGraph,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend":
            raise
        return
    install_body_patch(
        BreakableCudaGraphBackend.capture_one,
        _route_breakable_capture_mode,
        _capture_error_mode,
    )
    install_body_patch(BreakableCUDAGraph.replay, _append_replay_fence, _finish_replay)
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )

    dsa_backend = getattr(PrefillCudaGraphRunner, "_attn_backend_is_dsa", None)
    if isinstance(dsa_backend, property):
        install_body_patch(dsa_backend.fget, _include_hybrid_dsa, _hybrid_uses_dsa)
