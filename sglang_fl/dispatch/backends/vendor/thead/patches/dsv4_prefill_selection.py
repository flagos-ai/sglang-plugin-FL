# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Route the dense DSV4.1 prefill writer through the vendor op registry."""

from importlib.util import find_spec

_INDEXER = "sglang.srt.layers.attention.dsv4.v41_indexer.full_topk"
_OP_NAME = "dsv4_prefill_topk"


def _try_select(original, out, request, chunk, blocks=None, *, flat=False):
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring

    enabled = getattr(scoring, "prefill_selection_fusion_enabled", None)
    if blocks is None and not flat and enabled is not None and enabled():
        from sglang_fl.dispatch import resolve_op

        # Resolve before handing over the output buffers. Once launched, errors
        # must propagate to the caller without retrying the native writer.
        try:
            select = resolve_op(_OP_NAME)
        except RuntimeError as exc:
            if not str(exc).startswith(
                (
                    f"No available implementation for op='{_OP_NAME}'",
                    f"No implementation selected for op='{_OP_NAME}'",
                )
            ):
                raise
        else:
            if select(
                chunk.scores,
                chunk.lens,
                chunk.tok,
                request.slots,
                out.page_indices,
                out.raw_indices,
                request.k,
            ):
                return True
    return original(out, request, chunk, blocks, flat=flat)


def patch_dsv4_prefill_selection(config) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from sglang_fl import _get_oot_filters, _oot_enabled_for

    _, whitelist, blacklist = _get_oot_filters(config)
    if not _oot_enabled_for(_OP_NAME, whitelist, blacklist):
        return

    try:
        available = find_spec(_INDEXER) is not None
    except ModuleNotFoundError as exc:
        if not _INDEXER.startswith(f"{exc.name}."):
            raise
        available = False
    if available:
        # FullTopKIndexer binds the writer on import. Hook that call site.
        HookRegistry.register(
            f"{_INDEXER}.try_fused_write_prefill", _try_select, HookType.AROUND
        )
