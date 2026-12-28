# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import inspect
from ._function_patch import install_body_patch


def _change_checkpoint(body, callback):
    copy = ast.parse(
        "values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)"
    ).body[0]
    matches = [statement for statement in body if ast.dump(statement) == ast.dump(copy)]
    if len(matches) != 1:
        return False
    statement = matches[0]
    statement.value = ast.copy_location(
        ast.parse(
            f"{callback}(self, kv_indices, page_aligned_len)",
            mode="eval",
        ).body,
        statement.value,
    )
    return True


def apply_radix_checkpoint_patch() -> None:
    try:
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    except ImportError:
        return

    target = getattr(UnifiedRadixCache, "checkpoint_into_tree", None)
    if target is None or tuple(inspect.signature(target).parameters) != (
        "self",
        "req",
        "up_to",
        "kwargs",
    ):
        return
    from .radix_checkpoint_copy import copy_checkpoint_prefix

    install_body_patch(target, _change_checkpoint, copy_checkpoint_prefix)
