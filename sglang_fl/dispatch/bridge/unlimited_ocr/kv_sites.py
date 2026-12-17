"""Scope F2 index writes to N10's allocator-owned request slots."""

from contextvars import ContextVar


_prompt_table = ContextVar("ocr_prompt_table", default=None)
_decode_batch = ContextVar("ocr_decode_batch", default=None)


def _prompt_metadata(original, backend, batch, *args, **kwargs):
    if not batch.forward_mode.is_extend():
        return original(backend, batch, *args, **kwargs)
    token = _prompt_table.set(backend.graph_prompt_by_slot)
    try:
        return original(backend, batch, *args, **kwargs)
    finally:
        _prompt_table.reset(token)


def _prepare_decode(original, batch, *args, **kwargs):
    token = _decode_batch.set(batch)
    try:
        return original(batch, *args, **kwargs)
    finally:
        _decode_batch.reset(token)


def verified_write(schema, values):
    if schema == "index_copy_":
        return values[0] is _prompt_table.get()
    batch = _decode_batch.get()
    return (batch is not None and values[0] is batch.req_to_token_pool.req_to_token
            and isinstance(values[1], (tuple, list)) and len(values[1]) == 2
            and values[1][0] is batch.req_pool_indices)


def register_hooks(schemas):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if "index_copy_" in schemas:
        HookRegistry.register(
            "sglang.srt.hardware_backend.musa.attention.unlimited_segmented_backend"
            ".UnlimitedSegmentedBackend.init_forward_metadata", _prompt_metadata, HookType.AROUND,
        )
    if "_index_put_impl_" in schemas:
        HookRegistry.register(
            "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_decode",
            _prepare_decode, HookType.AROUND,
        )
