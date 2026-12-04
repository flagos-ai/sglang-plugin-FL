# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang_fl.platform import PlatformFL


@pytest.mark.parametrize(
    ("target", "pinned"),
    [(None, True), ("musa:0", True), (torch.device("cpu"), False), ("cuda", False)],
)
def test_pin_memory_checks_requested_device(target, pinned):
    platform = SimpleNamespace(_device_type="musa")
    assert PlatformFL.is_pin_memory_available(platform, target) is pinned
