#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prove the installed-wheel contract of the Enflame two-wheel CI image.

setup.sh runs this program twice, around the pinned test-runner install:

  --capture-runtime-snapshot FILE   record the distribution inventory
  --verify --runtime-evidence FILE  re-read it and check the contract

Only plugin-owned facts are asserted: the SGLang and sglang_fl wheels the
image installs, the entry points SGLang resolves them by, no standalone
triton distribution, and the presence of the real vendor sgl_kernel the
Enflame backend calls. What the Runtime owns (torch_gcu, FlagGems, FlagCX,
flash_attn, transformers versions) is printed, never asserted -- the Runtime
is read-only and may move under us.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import re
import sys

EXPECTED_WHEELS = {"sglang": "0.5.18", "sglang-fl": "0.1.0"}
# Exact (name, value): SGLang loads the plugin through these entry points, so
# a value typo that still parses would silently break activation.
EXPECTED_ENTRY_POINTS = {
    "sglang.srt.platforms": ("sglang_fl", "sglang_fl:activate_platform"),
    "sglang.srt.plugins": ("sglang_fl", "sglang_fl:load_plugin"),
}
# Operators the Enflame backend imports from sgl_kernel at module level and
# calls directly (vendor/enflame/impl, vendor/enflame/patches).
EXPECTED_SGL_KERNEL_MEMBERS = (
    "rmsnorm",
    "fused_add_rmsnorm",
    "gemma_rmsnorm",
    "gemma_fused_add_rmsnorm",
    "silu_and_mul",
    "merge_state_v2",
    "apply_rope_with_cos_sin_cache_inplace",
    "mrotary_embedding",
)


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def runtime_inventory(exclude_root: Path | None = None) -> dict[str, str]:
    """Canonical distribution name -> version.

    Anything located under ``exclude_root`` (the checkout) is skipped so that
    a source tree can never pass for an installed wheel.
    """
    inventory = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        if exclude_root is not None:
            origin = Path(dist.locate_file("")).resolve()
            if origin == exclude_root or exclude_root in origin.parents:
                continue
        inventory[canonical(name)] = dist.version
    return inventory


def inventory_drift(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Runtime distributions that changed or disappeared; additions are not drift."""
    return sorted(
        f"{name}: {version} -> {after.get(name, '<REMOVED>')}"
        for name, version in before.items()
        if after.get(name) != version
    )


def entry_point_failures(groups: dict[str, dict[str, str]]) -> list[str]:
    return [
        f"entry point {group}/{name} must be exactly {value!r}, "
        f"found {groups.get(group, {}).get(name)!r}"
        for group, (name, value) in EXPECTED_ENTRY_POINTS.items()
        if groups.get(group, {}).get(name) != value
    ]


def collected_entry_points() -> dict[str, dict[str, str]]:
    groups: dict[str, dict[str, str]] = {}
    for entry_point in metadata.entry_points():
        if entry_point.group in EXPECTED_ENTRY_POINTS:
            groups.setdefault(entry_point.group, {})[entry_point.name] = (
                entry_point.value
            )
    return groups


def wheel_origin_failures(plugin_root: Path) -> list[str]:
    """The plugin under test is the installed wheel, never the checkout."""
    import sglang_fl

    root = Path(metadata.distribution("sglang-fl").locate_file("")).resolve()
    module_file = Path(sglang_fl.__file__).resolve()
    if not module_file.is_relative_to(root):
        return [
            f"sglang_fl resolves from {module_file}, outside the installed "
            f"distribution root {root}"
        ]
    if module_file.is_relative_to(plugin_root):
        return [f"sglang_fl resolves from the checkout {plugin_root}: {module_file}"]
    return []


KERNEL_DISTRIBUTION_NAMES = ("sglang-kernel", "sgl-kernel")


def vendor_kernel_failures() -> list[str]:
    """The image must carry the real vendor sgl_kernel the backend calls.

    No placeholder semantics: the distribution, an importable module whose
    native extension is loaded, and every operator the backend calls must be
    present. Anything missing fails.
    """
    # The vendor builds carry either spelling of the distribution name.
    for name in KERNEL_DISTRIBUTION_NAMES:
        try:
            version = metadata.version(name)
            break
        except metadata.PackageNotFoundError:
            continue
    else:
        return [
            "none of "
            + ", ".join(KERNEL_DISTRIBUTION_NAMES)
            + " is installed: the image must carry the vendor kernel"
        ]
    module = importlib.import_module("sgl_kernel")
    native = getattr(module, "common_ops", None)
    if native is None or not hasattr(native, "__file__"):
        return ["sgl_kernel carries no native extension (common_ops)"]
    print(f"[enflame-env] sgl_kernel: distribution {version} from {module.__file__}")
    print(f"[enflame-env] sgl_kernel native extension: {native.__file__}")
    missing = [
        name
        for name in EXPECTED_SGL_KERNEL_MEMBERS
        if not callable(getattr(module, name, None))
    ]
    return [
        f"sgl_kernel.{name} is missing: the backend calls it directly"
        for name in missing
    ]


def _print_runtime_facts() -> None:
    """Print what the Runtime owns; never assert it (the Runtime is read-only)."""
    import torch

    print(
        f"[enflame-env] runtime torch={torch.__version__} torch.version.cuda={torch.version.cuda}"
    )
    for name in (
        "torch-gcu",
        "flag-gems",
        "flagcx",
        "flash-attn",
        "transformers",
        "enflame-modelopt",
    ):
        try:
            print(f"[enflame-env] runtime {name}={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"[enflame-env] runtime {name}=<no distribution>")
    spec = importlib.util.find_spec("triton")
    if spec is not None and spec.origin:
        print(f"[enflame-env] runtime triton module={spec.origin}")


def verify(*, runtime_evidence: Path | None, plugin_root: Path) -> int:
    plugin_root = plugin_root.resolve()
    after = runtime_inventory(plugin_root)
    before = json.loads(runtime_evidence.read_text()) if runtime_evidence else {}

    failures: list[str] = []
    if runtime_evidence is not None:
        failures += inventory_drift(before, after)
    failures += [
        f"{name} must be {version}, found {after.get(name)}"
        for name, version in EXPECTED_WHEELS.items()
        if after.get(name) != version
    ]
    failures += entry_point_failures(collected_entry_points())
    failures += wheel_origin_failures(plugin_root)
    failures += vendor_kernel_failures()
    if "triton" in after:
        failures.append(
            f"a standalone triton distribution is installed: {after['triton']}"
        )

    _print_runtime_facts()
    if runtime_evidence is not None:
        print(f"[enflame-env] test tooling added: {sorted(set(after) - set(before))}")

    for failure in failures:
        print(f"::error:: {failure}", file=sys.stderr)
    if not failures:
        print("[enflame-env] environment verification passed")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-runtime-snapshot", type=Path, metavar="FILE")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--runtime-evidence", type=Path, metavar="FILE")
    parser.add_argument("--plugin-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    plugin_root = args.plugin_root.resolve()

    if args.capture_runtime_snapshot is not None:
        inventory = runtime_inventory(plugin_root)
        args.capture_runtime_snapshot.write_text(json.dumps(inventory, sort_keys=True))
        print(f"[enflame-env] runtime snapshot: {len(inventory)} distributions")
        return 0
    if not args.verify:
        parser.error("--capture-runtime-snapshot or --verify [--runtime-evidence FILE]")
    return verify(runtime_evidence=args.runtime_evidence, plugin_root=plugin_root)


if __name__ == "__main__":
    sys.exit(main())
