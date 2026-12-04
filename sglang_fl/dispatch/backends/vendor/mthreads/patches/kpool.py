# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patches
from .kpool_query_shard import shard_ragged_kpool_queries
from .kpool_short_paged import short_paged_topk_on_musa


def _replace_tests(body, replacements):
    nodes = list(ast.walk(ast.Module(body=body, type_ignores=[])))
    for before, after in replacements.items():
        expected = ast.dump(ast.parse(before, mode="eval").body)
        matches = [
            node
            for node in nodes
            if isinstance(node, (ast.If, ast.Assert))
            and ast.dump(node.test) == expected
        ]
        if len(matches) != 1:
            return False
        matches[0].test = ast.parse(after, mode="eval").body
    return True


def _musa_kpool_forward(body, callback):
    return _replace_tests(
        body, {"is_cuda() or is_hip()": f"is_cuda() or is_hip() or {callback}()"}
    )


def _write_logical_draft_rows(write, batch, plan, **kwargs):
    key = kwargs["key"]
    if batch.forward_mode.is_draft_extend_v2():
        real = plan.req.numel() * plan.num_draft_tokens
        if key.shape[0] > real:
            score = kwargs["score"]
            cache_loc = kwargs["out_cache_loc"]
            if not (
                score.shape[0] == key.shape[0] == cache_loc.shape[0]
                and plan.write_loc.shape[0] == plan.req.numel()
            ):
                raise ValueError("Incompatible DSA draft-extend write rows")
            kwargs.update(
                key=key[:real],
                score=score[:real],
                out_cache_loc=cache_loc[:real],
            )
    return write(**kwargs)


def _musa_kpool_target_verify(body, callback):
    # Compose MUSA eligibility and draft-row routing in the same body install.
    if not _replace_tests(
        body,
        {"is_cuda() or is_hip()": 'is_cuda() or is_hip() or x.device.type == "musa"'},
    ):
        return False
    calls = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "kpool_write_tail_and_maybe_compress"
        and not node.args
        and {"key", "score", "out_cache_loc", "num_draft_tokens"}
        <= {kw.arg for kw in node.keywords}
    ]
    if len(calls) != 1:
        return False
    call = calls[0]
    call.args = [
        call.func,
        ast.Name(id="forward_batch", ctx=ast.Load()),
        ast.Name(id="plan", ctx=ast.Load()),
    ]
    call.func = ast.Name(id=callback, ctx=ast.Load())
    return True


def _cuda_or_musa_logits(logits):
    return logits.device.type in ("cuda", "musa")


def _musa_kpool_topk(body, callback):
    return _replace_tests(
        body,
        {
            "not logits.is_cuda or logits.dtype != torch.float32": (
                f"not {callback}(logits) or logits.dtype != torch.float32"
            ),
        },
    )


def _musa_compute_pool_schedule(body, callback):
    return _replace_tests(
        body,
        {
            "not is_cuda()": (
                f"pool_seqlens.numel() == 0 or not (is_cuda() or {callback}())"
            )
        },
    )


def _musa_paged_metadata(body, callback):
    layout = "not _is_kpool_layout_enabled(kpool, physical_page_size)"
    supported_mode = (
        "forward_mode.is_decode_or_idle() or forward_mode.is_target_verify()"
    )
    return _replace_tests(
        body,
        {
            f"{layout} or not is_cuda() or not ({supported_mode})": (
                f"{layout} or not (is_cuda() or {callback}()) or not ({supported_mode})"
            )
        },
    )


def _musa_write_plan(body, callback):
    layout = "not _is_kpool_layout_enabled(kpool, physical_page_size)"
    return _replace_tests(
        body,
        {
            f"{layout} or not (is_cuda() or is_hip())": (
                f"{layout} or not (is_cuda() or is_hip() or {callback}())"
            )
        },
    )


def _musa_replay_copy(body, callback):
    return _replace_tests(body, {"not _is_hip": f"not _is_hip and not {callback}()"})


def _init_kpool_on_musa(original, indexer, *args, **kwargs):
    import deep_gemm
    import torch
    from sglang.srt.utils import ceil_align

    original(indexer, *args, **kwargs)
    if indexer.alt_stream is not None:
        indexer.compress_gate_stream = torch.cuda.Stream()
    indexer.sm_count = deep_gemm.get_num_sms()
    indexer.half_device_sm_count = ceil_align(indexer.sm_count // 2, 8)


def _hadamard_on_musa(original, x, scale=1.0):
    if x.device.type != "musa":
        return original(x, scale=scale)

    from sglang_fl.dispatch import resolve_op

    return resolve_op("hadamard_transform")(x, scale=scale)


def _kpool_topk_on_musa(
    original,
    score,
    lengths,
    kpool,
    topk,
    page_table=None,
    topk_indices_offset=None,
    row_starts=None,
    seq_lens=None,
    page_table_row_index=None,
):
    if score.device.type != "musa":
        return original(
            score,
            lengths,
            kpool,
            topk,
            page_table,
            topk_indices_offset,
            row_starts,
            seq_lens,
            page_table_row_index,
        )

    from sglang.srt.runtime_context import get_model

    from sglang_fl.dispatch import resolve_op

    context_length = get_model().context_length
    return resolve_op("kpool_topk_transform")(
        score,
        lengths,
        kpool,
        topk,
        page_table=page_table,
        topk_indices_offset=topk_indices_offset,
        row_starts=row_starts,
        seq_lens=seq_lens,
        page_table_row_index=page_table_row_index,
        max_group_length=None if context_length is None else context_length // kpool,
    )


def apply_kpool_patches() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    try:
        from sglang.srt.layers.attention.dsa import (
            dsa_indexer_kpool,
            dsa_metadata_manager,
            kpool_fp8_index,
            kpool_plan,
        )
    except ImportError as exc:
        if getattr(exc, "name", None) not in {
            "sglang.srt.layers.attention.dsa",
            "sglang.srt.layers.attention.dsa.dsa_indexer_kpool",
            "sglang.srt.layers.attention.dsa.dsa_metadata_manager",
            "sglang.srt.layers.attention.dsa.kpool_fp8_index",
            "sglang.srt.layers.attention.dsa.kpool_plan",
        }:
            raise
        return
    import deep_gemm

    indexer = dsa_indexer_kpool.IndexerKPool
    if install_body_patches(
        (
            (
                indexer._forward_cuda_target_verify,
                _musa_kpool_target_verify,
                _write_logical_draft_rows,
            ),
            (indexer._forward_cuda_impl, _musa_kpool_forward, is_musa),
            (
                kpool_fp8_index.topk_from_pooled_history_logits,
                _musa_kpool_topk,
                _cuda_or_musa_logits,
            ),
            (
                kpool_plan._compute_pool_schedule_metadata,
                _musa_compute_pool_schedule,
                is_musa,
            ),
            (kpool_plan.init_pooled_paged_mqa_metadata, _musa_paged_metadata, is_musa),
            (
                kpool_plan.update_pooled_paged_mqa_metadata,
                _musa_paged_metadata,
                is_musa,
            ),
            (kpool_plan.update_kpool_write_plan, _musa_write_plan, is_musa),
            (
                dsa_metadata_manager.DSAMetadataManagementMixin._copy_base_replay_buffers,
                _musa_replay_copy,
                is_musa,
            ),
        )
    ):
        dsa_indexer_kpool.deep_gemm = deep_gemm
        HookRegistry.register(
            "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool.__init__",
            _init_kpool_on_musa,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.attention.dsa.dsa_indexer_kpool."
            "IndexerKPool._full_topk_for_short_sequence",
            short_paged_topk_on_musa,
            HookType.AROUND,
        )
        if hasattr(indexer, "_get_topk_ragged_kpool_plan"):
            HookRegistry.register(
                "sglang.srt.layers.attention.dsa.dsa_indexer_kpool."
                "IndexerKPool._get_topk_ragged_kpool_plan",
                shard_ragged_kpool_queries,
                HookType.AROUND,
            )
        HookRegistry.register(
            "sglang.kernels.ops.quantization.hadamard.hadamard_transform",
            _hadamard_on_musa,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.kernels.ops.attention.dsa.kpool_topk_transform."
            "fast_kpool_topk_transform_fused",
            _kpool_topk_on_musa,
            HookType.AROUND,
        )
