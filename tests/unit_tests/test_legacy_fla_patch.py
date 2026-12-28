# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
import logging

import pytest

from sglang_fl.dispatch.fla_patch import patch_fla_functions


@pytest.mark.parametrize(
    ("missing", "reports_error"),
    [("sglang.srt.layers.attention.fla", False), ("triton", True)],
)
def test_fla_patch_distinguishes_missing_legacy_api_from_missing_dependency(
    monkeypatch, caplog, missing, reports_error
):
    normal_import = importlib.import_module

    def importing(name, *args, **kwargs):
        if name == "sglang.kernels.ops.attention.fla.chunk":
            raise ModuleNotFoundError(name=name)
        if name == "sglang.srt.layers.attention.fla.chunk":
            raise ModuleNotFoundError(f"missing {missing}", name=missing)
        return normal_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", importing)
    with caplog.at_level(logging.ERROR, logger="sglang_fl.dispatch.fla_patch"):
        assert patch_fla_functions() is None
    assert bool(caplog.records) is reports_error
