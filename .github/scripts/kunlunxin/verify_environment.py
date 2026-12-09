#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prove the installed-wheel contract of the Kunlunxin two-wheel CI image.

check.sh runs this program with ``--require-gpu`` before setup; setup.sh runs
it twice more, around the pinned test-runner install:

  --capture-runtime-snapshot FILE   record the distribution inventory
  --verify --runtime-evidence FILE  re-read it and check the contract

Only plugin-owned facts are asserted: the SGLang and sglang_fl wheels the
image installs, the vendor wheels the ``kunlunxin`` extra names (read from
the installed sglang_fl metadata), the entry points SGLang resolves the
plugin by, no standalone triton distribution, and that the vendor kernel is
present: the shared libraries the CI configuration preloads make
``sgl_kernel`` importable. What the Runtime owns (torch, FlagTree,
FlagGems, FlagCX versions and locations) is printed, never asserted.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import sys

EXPECTED_WHEELS = {"sglang": "0.5.18", "sglang-fl": "0.1.0"}
PLUGIN_EXTRA = "kunlunxin"
# Exact (name, value): SGLang loads the plugin through these entry points, so
# a value typo that still parses would silently break activation.
EXPECTED_ENTRY_POINTS = {
    "sglang.srt.platforms": ("sglang_fl", "sglang_fl:activate_platform"),
    "sglang.srt.plugins": ("sglang_fl", "sglang_fl:load_plugin"),
}
# Registered by the Kunlunxin sgl_kernel build; the backend is built on them.
KLX_KERNEL_OPS = (
    "klx_attention_extend",
    "klx_attention_decode",
    "klx_gated_delta_net",
    "klx_fused_experts",
    "causal_conv1d_update",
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


def extra_failures(inventory: dict[str, str]) -> list[str]:
    """Every requirement of the installed plugin's ``kunlunxin`` extra holds."""
    from packaging.requirements import Requirement
    from packaging.version import Version

    failures = []
    for text in metadata.requires("sglang-fl") or []:
        requirement = Requirement(text)
        if requirement.marker is None or not requirement.marker.evaluate(
            {"extra": PLUGIN_EXTRA}
        ):
            continue
        installed = inventory.get(canonical(requirement.name))
        if installed is None:
            failures.append(
                f"{requirement.name} is required by sglang_fl[{PLUGIN_EXTRA}] "
                "but not installed"
            )
        elif not requirement.specifier.contains(Version(installed), prereleases=True):
            failures.append(
                f"{requirement.name} must be {requirement.specifier}, found {installed}"
            )
    return failures


def kernel_failures() -> list[str]:
    """The vendor kernel is present and importable, with its ops."""
    import torch

    try:
        import sgl_kernel  # noqa: F401
    except (ImportError, OSError) as exc:
        return [f"sgl_kernel is not importable (are its libraries preloaded?): {exc}"]
    return [
        f"torch.ops.sgl_kernel.{name} is not registered"
        for name in KLX_KERNEL_OPS
        if not hasattr(torch.ops.sgl_kernel, name)
    ]


def device_failures(min_gpus: int) -> list[str]:
    """Kunlunxin devices are visible and each one runs a real kernel."""
    # Import with a statement, not ``importlib.import_module``: Kunlunxin
    # patches ``builtins.__import__`` to run its symbol rewrite, and the
    # importlib path bypasses that hook. Loading torch that way leaves the
    # CUDA-compat kernels unrewritten, so every later kernel fails with
    # "invalid device function".
    import torch

    if not torch.cuda.is_available():
        return ["torch.cuda.is_available() is false (expected Kunlunxin CUDA-compat)"]

    # ``get_platform_name`` keys Kunlunxin off ``torch.xpu``: without that
    # attribute it reports "nvidia", dispatch/config/kunlunxin.yaml is never
    # loaded, and ``deny_vendors: [cuda]`` is silently dropped.
    if not hasattr(torch, "xpu"):
        return [
            "torch exposes no 'xpu' attribute; sglang_fl would report the "
            "platform as 'nvidia'"
        ]

    from sglang_fl.dispatch.config import utils as config_utils

    detected = config_utils.get_platform_name()
    if detected != "kunlunxin":
        return [
            f"get_platform_name() returned {detected!r}, expected 'kunlunxin'; "
            "dispatch/config/kunlunxin.yaml would be skipped"
        ]
    print(f"[kunlunxin] platform={detected}")

    count = torch.cuda.device_count()
    if count < min_gpus:
        return [f"need >= {min_gpus} GPUs, found {count}"]
    devices = ", ".join(f"{i}:{torch.cuda.get_device_name(i)}" for i in range(count))
    print(f"[kunlunxin] visible-gpus={count} ({devices})")

    # Device visibility is not device health: the CUDA-compat layer can
    # enumerate a P800 that then fails inside a kernel. Run a tiny real
    # computation per device.
    failures = []
    for index in range(count):
        probe = torch.arange(4, device=f"cuda:{index}", dtype=torch.float32)
        total = probe.square().sum().item()
        torch.cuda.synchronize(index)
        if total != 14.0:
            failures.append(f"cuda:{index} smoke failed: sum(square)={total} != 14.0")
        else:
            print(f"[kunlunxin] smoke cuda:{index}={total}")

    # The CI config forces SGLANG_FL_DIST_BACKEND=flagcx; a missing runtime
    # only fails later inside process-group bootstrap.
    try:
        import flagcx  # noqa: F401
    except Exception as exc:
        failures.append(f"import flagcx failed: {exc}")
    else:
        print(f"[kunlunxin] flagcx={getattr(flagcx, '__file__', '?')}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-runtime-snapshot", type=Path, metavar="FILE")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--runtime-evidence", type=Path, metavar="FILE")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--min-gpus", type=int, default=1)
    parser.add_argument("--plugin-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    if args.verify and args.runtime_evidence is None:
        parser.error("--verify needs --runtime-evidence")
    if args.min_gpus < 1:
        parser.error("--min-gpus must be at least 1")
    plugin_root = args.plugin_root.resolve()

    inventory = runtime_inventory(plugin_root)

    if args.capture_runtime_snapshot is not None:
        args.capture_runtime_snapshot.write_text(json.dumps(inventory, sort_keys=True))
        print(f"[kunlunxin] runtime snapshot: {len(inventory)} distributions")
        return 0

    failures = []
    if args.verify:
        before = json.loads(args.runtime_evidence.read_text())
        failures += inventory_drift(before, inventory)
        print(f"[kunlunxin] test tooling added: {sorted(set(inventory) - set(before))}")
    failures += [
        f"{name} must be {version}, found {inventory.get(name)}"
        for name, version in EXPECTED_WHEELS.items()
        if inventory.get(name) != version
    ]
    failures += extra_failures(inventory)
    failures += entry_point_failures(collected_entry_points())
    failures += wheel_origin_failures(plugin_root)
    failures += kernel_failures()
    if "triton" in inventory:
        failures.append(
            f"a standalone triton distribution is installed: {inventory['triton']}"
        )
    if args.require_gpu:
        failures += device_failures(args.min_gpus)

    print(
        "[kunlunxin] torch {}, flagtree {}, flag-gems {}, flagcx {}".format(
            *(
                inventory.get(name)
                for name in ("torch", "flagtree", "flag-gems", "flagcx")
            )
        )
    )
    for failure in failures:
        print(f"::error:: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
