# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Exclude unsupported MUSA replacements before FlagGems takes over ATen."""

# FlagGems 1acd61ed silently drops out-of-range fills and loses NaNs in
# scalar clamp_max. Both the function and schema names are accepted by
# different versions of the registrar.
_NATIVE = (
    "pin_memory",
    "_pin_memory",
    "index_fill_",
    "index_fill_.int_Scalar",
    "index_fill_.int_Tensor",
    "clamp_max",
    "clamp_max.Tensor",
)


def filter_aten(whitelist, blacklist):
    if whitelist:
        return [name for name in whitelist if name not in _NATIVE], []
    return [], list(dict.fromkeys([*blacklist, *_NATIVE]))
