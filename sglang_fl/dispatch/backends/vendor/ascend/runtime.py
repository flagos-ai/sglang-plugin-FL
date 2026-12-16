# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Identify the affected FlagTree stack on Ascend."""

import importlib.util
import os
from importlib import metadata
from pathlib import Path


def uses_flagtree_cann921() -> bool:
    try:
        if metadata.version("sglang") != "0.5.18":
            return False
        flagtree = metadata.distribution("flagtree")
    except metadata.PackageNotFoundError:
        return False
    # The local version identifies the Triton backend/ABI; the public
    # version changes independently (including for nightly wheels).
    if flagtree.version.partition("+")[2] != "ascend3.5":
        return False

    triton = importlib.util.find_spec("triton")
    owned_triton = Path(flagtree.locate_file("triton/__init__.py")).resolve()
    if (
        triton is None
        or triton.origin is None
        or Path(triton.origin).resolve() != owned_triton
    ):
        return False

    toolkit = Path(
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_HOME")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    for directory in ("aarch64-linux", "arm64-linux", "."):
        for filename in ("ascend_all_cann_install.info", "ascend_toolkit_install.info"):
            info = toolkit / directory / filename
            try:
                lines = info.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                name, separator, value = line.partition("=")
                if separator and name.strip().lower() == "version":
                    return value.strip().strip("\"'") == "9.2.1"
    return False
