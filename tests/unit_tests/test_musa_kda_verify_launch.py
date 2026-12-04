# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def selector():
    root = Path(__file__).resolve().parents[2]
    path = root / (
        "sglang_fl/dispatch/backends/vendor/mthreads/patches/kda_verify_launch.py"
    )
    spec = spec_from_file_location("kda_verify_launch", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._verify_launch


@pytest.mark.parametrize(
    ("rows", "heads", "tile"),
    [
        (0, 8, 32),
        (1, 8, 8),
        (63, 8, 8),
        (385, 8, 8),
        (1, 64, 32),
        (2, 64, 16),
        (3, 64, 16),
        (4, 64, 8),
        (8, 64, 8),
        (9, 64, 32),
        (4, 16, 32),
    ],
)
def test_verify_launch(selector, rows, heads, tile):
    assert selector((32, 1), rows, heads, heads, 128, 128, True, True) == (tile, 1)


@pytest.mark.parametrize(
    ("native", "heads", "value_heads", "width", "is_kda", "verify"),
    [
        ((64, 1), 8, 8, 128, True, True),
        ((32, 2), 8, 8, 128, True, True),
        ((32, 1), 8, 4, 128, True, True),
        ((32, 1), 8, 8, 64, True, True),
        ((32, 1), 8, 8, 128, False, True),
        ((32, 1), 8, 8, 128, True, False),
    ],
)
def test_preserves_upstream_launch(
    selector, native, heads, value_heads, width, is_kda, verify
):
    assert (
        selector(native, 32, heads, value_heads, 128, width, is_kda, verify) == native
    )
