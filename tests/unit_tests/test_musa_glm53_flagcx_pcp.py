# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from sglang_fl.dispatch.backends.vendor.mthreads.patches import (
    glm53_flagcx_pcp as pcp,
)


def test_optional_resolver_module_absent(monkeypatch):
    def missing(_name):
        raise ModuleNotFoundError(name="sglang.srt.arg_groups")

    monkeypatch.setattr(pcp, "find_spec", missing)
    assert not pcp._has_pcp_resolution_hooks()
    monkeypatch.setattr(pcp, "find_spec", lambda _name: None)
    assert not pcp._has_pcp_resolution_hooks()


def test_optional_resolver_does_not_hide_broken_dependencies(monkeypatch):
    def missing(_name):
        raise ModuleNotFoundError(name="some_internal_resolver_dependency")

    monkeypatch.setattr(pcp, "find_spec", missing)
    with pytest.raises(ModuleNotFoundError) as exc:
        pcp._has_pcp_resolution_hooks()
    assert exc.value.name == "some_internal_resolver_dependency"


def test_accepts_only_supported_prefill_topology():
    config = dict(
        enable_prefill_cp=True,
        tp_size=8,
        attn_cp_size=8,
        attn_dp_size=1,
        dp_size=1,
        pp_size=1,
        cp_strategy="interleave",
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="flagcx",
        speculative_algorithm="EAGLE",
    )
    assert pcp._topology(SimpleNamespace(**config), 8)
    assert not pcp._topology(SimpleNamespace(**config), 1)
    for name, value in (
        ("disaggregation_mode", "decode"),
        ("disaggregation_transfer_backend", "mooncake"),
        ("attn_cp_size", 4),
        ("cp_strategy", "zigzag"),
    ):
        unsupported = SimpleNamespace(**(config | {name: value}))
        assert not pcp._topology(unsupported, 8)
