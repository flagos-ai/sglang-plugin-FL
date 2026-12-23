"""The PPU MoE patch must disable TLE where FlagGems defines the helper."""

import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

_PATCH = (
    Path(__file__).resolve().parents[3]
    / "sglang_fl/dispatch/backends/vendor/thead/patches/moe_flaggems.py"
)


@pytest.mark.parametrize("package", ["fused", "deprecated"])
def test_disable_tle_in_exported_align_module(monkeypatch, package):
    patch = runpy.run_path(str(_PATCH))
    monkeypatch.setenv("SGLANG_FL_THEAD_MOE_FLAGGEMS", "1")
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))

    def align(*args):
        return args

    # Keep both module paths isolated even if FlagGems is already loaded.
    for name in ("fused", "deprecated"):
        monkeypatch.delitem(
            sys.modules, f"flag_gems.{name}.moe_align_block_size", raising=False
        )
    impl = ModuleType(f"flag_gems.{package}.moe_align_block_size")
    impl.HAS_TLE = True
    align.__module__ = impl.__name__
    gems = ModuleType("flag_gems")
    gems.moe_align_block_size = align
    monkeypatch.setitem(sys.modules, impl.__name__, impl)
    monkeypatch.setitem(sys.modules, "flag_gems", gems)

    target = ModuleType(patch["_ALIGN_MOD"])
    target.moe_align_block_size = object()
    monkeypatch.setitem(sys.modules, target.__name__, target)
    fused = ModuleType(patch["_FUSED_MOE_MOD"])
    monkeypatch.setitem(sys.modules, fused.__name__, fused)
    for name in patch["_EXTRA_MODS"]:
        monkeypatch.setitem(sys.modules, name, None)

    patch["patch_moe_flaggems"]()

    assert impl.HAS_TLE is False
