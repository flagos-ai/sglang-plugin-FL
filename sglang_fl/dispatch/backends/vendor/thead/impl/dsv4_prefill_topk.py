# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from functools import lru_cache


@lru_cache(maxsize=1)
def _ops():
    try:
        import flaggems_sglang
    except ModuleNotFoundError as exc:
        if exc.name != "flaggems_sglang":
            raise
        return None, None
    if flaggems_sglang.vendor_name != "thead":
        return None, None
    return (
        flaggems_sglang.get_op("can_dsv4_prefill_topk"),
        flaggems_sglang.get_op("dsv4_prefill_topk"),
    )


def try_dsv4_prefill_topk(scores, lengths, rows, slots, pages, raw, k) -> bool:
    supports, select = _ops()
    if supports is None or select is None:
        return False
    if not supports(scores, lengths, rows, slots, pages, raw, k):
        return False
    select(scores, lengths, rows, slots, pages, raw, k)
    return True
