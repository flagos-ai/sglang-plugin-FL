# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest

from sglang_fl.duplex.bootstrap import requested


@pytest.mark.parametrize(
    ("args", "want"),
    [
        ("serve --model-path /model", False),
        ("serve fl-duplex", False),
        ("serve --model-type fl-duplex --model-type=llm", False),
        ("serve --model-type=llm --model-type fl-duplex", True),
        ("serve --model-type=fl-duplex", True),
        ("serve --model-type other --model-path fl-duplex", False),
        ("generate --model-type fl-duplex", False),
        ("serve --model-type", False),
    ],
)
def test_explicit_selector(args, want):
    assert requested(["sglang", *args.split()]) is want
