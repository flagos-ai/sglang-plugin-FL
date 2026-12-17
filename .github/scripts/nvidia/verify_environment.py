#!/usr/bin/env python3
"""Verify the NVIDIA SGLang 1.0.0 release environment."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from packaging.specifiers import SpecifierSet

FLAGGEMS_REVISION = "3d8fd1287ebed3259b9f752667cb6778c23993b5"
FLAGTREE_REVISION = "c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0"
FLAGCX_REVISION = "5420beeddea4b83802fa01dab5c0f861c54b2400"
EXPECTED_RUNTIME_DISTRIBUTIONS = {
    "sglang": "==1.0.0",
    "torch": "==2.14.1+cu130",
    "sglang-kernel": "==0.4.11",
    "flashinfer-python": "==0.7.4",
    "sgl-flash-mla": "==1.0.5",
    "transformers": "==5.19.0",
    "xgrammar": "==0.2.7",
    "numpy": "",
    "packaging": ">=25.0",
    "PyYAML": "==6.0.1",
    "SQLAlchemy": ">=1.4.31,<2.1",
}

EXPECTED_CI_DISTRIBUTIONS = {
    "pytest": "==9.1.1",
    "pytest-timeout": "==2.4.0",
}


def _require_distribution(name: str, expected: str) -> None:
    try:
        actual = metadata.version(name)
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"required distribution is missing: {name}") from exc
    if actual not in SpecifierSet(expected):
        raise RuntimeError(f"{name} must be {expected}, found {actual}")
    print(f"[cuda-env] {name}={actual}")


def _require_git_distribution(name: str, repo: str, revision: str):
    dist = metadata.distribution(name)
    source = json.loads(dist.read_text("direct_url.json") or "{}")
    vcs = source.get("vcs_info", {})
    if (
        source.get("url") != repo
        or vcs.get("vcs") != "git"
        or vcs.get("commit_id") != revision
    ):
        raise RuntimeError(f"{name} must be installed from {repo}@{revision}")
    print(f"[cuda-env] {name}={dist.version} commit={revision}")
    return dist


def verify(
    *, require_gpu: bool = False, require_ci: bool = False, min_gpus: int = 1
) -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"Python must be 3.12, found {sys.version_info.major}.{sys.version_info.minor}"
        )
    print(f"[cuda-env] python={sys.version.split()[0]}")

    for name, expected in EXPECTED_RUNTIME_DISTRIBUTIONS.items():
        _require_distribution(name, expected)
    if platform.machine() == "x86_64":
        _require_distribution("sgl-fa3", "==0.1.0")
    if require_ci:
        root = Path("/opt/FlagCX")
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        if (
            revision != FLAGCX_REVISION
            or not (root / "build/lib/libflagcx.so").is_file()
        ):
            raise RuntimeError(f"Expected a native FlagCX build at {FLAGCX_REVISION}")
        print(f"[cuda-env] FlagCX={revision} path={root}")
        for name, expected in EXPECTED_CI_DISTRIBUTIONS.items():
            _require_distribution(name, expected)

    try:
        standalone = metadata.version("triton")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError(f"standalone triton={standalone} overlaps with FlagTree")

    flagtree = _require_git_distribution(
        "flagtree", "https://github.com/flagos-ai/FlagTree.git", FLAGTREE_REVISION
    )
    triton = importlib.import_module("triton")
    owned = {
        Path(flagtree.locate_file(p)).resolve()
        for p in flagtree.files or []
        if p.as_posix() == "triton/__init__.py"
    }
    if Path(triton.__file__).resolve() not in owned or triton.__version__ != "3.6.0":
        raise RuntimeError("triton must be FlagTree's 3.6.0 module")
    print(
        "[cuda-env] EXPERIMENTAL: FlagTree provides Triton 3.6.0; PyTorch "
        "2.14.1 requires triton~=3.8.0. This metadata constraint is NOT satisfied."
    )

    print(f"[cuda-env] triton={triton.__version__} path={triton.__file__}")
    torch = importlib.import_module("torch")
    if torch.version.cuda != "13.0":
        raise RuntimeError(f"PyTorch must use CUDA 13.0, found {torch.version.cuda}")
    print(f"[cuda-env] torch-cuda={torch.version.cuda}")

    for module_name in ("sglang", "flashinfer"):
        importlib.import_module(module_name)
        print(f"[cuda-env] imported {module_name}")

    kernel_files = metadata.files("sglang-kernel") or []
    normalized_kernel_files = {str(path).replace("\\", "/") for path in kernel_files}
    if not any(
        path.startswith("sgl_kernel/") and "/common_ops." in path
        for path in normalized_kernel_files
    ):
        raise RuntimeError("sglang-kernel wheel contains no common_ops library")
    print("[cuda-env] sglang-kernel wheel contains common_ops")

    flag_gems_dist = _require_git_distribution(
        "flag-gems", "https://github.com/flagos-ai/FlagGems.git", FLAGGEMS_REVISION
    )
    normalized_files = {
        str(path).replace("\\", "/") for path in flag_gems_dist.files or []
    }
    dsa_package = "flag_gems/deprecated/DSA/__init__.py"
    if dsa_package not in normalized_files:
        raise RuntimeError(f"FlagGems wheel is missing {dsa_package}")
    print(f"[cuda-env] FlagGems wheel contains {dsa_package}")

    if require_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is false")
        device_count = torch.cuda.device_count()
        if device_count < min_gpus:
            raise RuntimeError(
                f"at least {min_gpus} CUDA devices are required, found {device_count}"
            )
        devices = ", ".join(
            f"{index}:{torch.cuda.get_device_name(index)}"
            for index in range(device_count)
        )
        print(f"[cuda-env] visible-gpus={device_count} ({devices})")
        importlib.import_module("sgl_kernel")
        flag_gems = importlib.import_module("flag_gems")
        importlib.import_module("flag_gems.deprecated.DSA")
        # Exercise Triton JIT with FlagGems itself. Imports alone do not test
        # the compiler changes between the 0.5.x and 1.0.0 environments.
        values = torch.arange(17, dtype=torch.float32, device="cuda")
        torch.testing.assert_close(flag_gems.add(values, values), values + values)
        print("[cuda-env] FlagGems CUDA add passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="also require at least one CUDA device visible to PyTorch",
    )
    parser.add_argument(
        "--require-ci",
        action="store_true",
        help="also require the pinned test-runner distributions",
    )
    parser.add_argument(
        "--min-gpus",
        type=int,
        default=1,
        help="minimum visible GPU count when --require-gpu is enabled",
    )
    args = parser.parse_args()
    if args.min_gpus < 1:
        parser.error("--min-gpus must be at least 1")
    verify(
        require_gpu=args.require_gpu,
        require_ci=args.require_ci,
        min_gpus=args.min_gpus,
    )
    print("[cuda-env] environment verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
