#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install sglang-plugin-FL and test dependencies on NVIDIA CUDA.
set -euo pipefail
git config --global --add safe.directory "$(pwd)"
echo "=== Installing sglang-plugin-FL (CUDA) ==="
# The upstream image puts its /opt/sglang virtual environment first on PATH.
# Install only the editable plugin, without re-resolving the runtime.
python3 -m pip install \
    --no-deps --no-build-isolation -e .
python3 .github/scripts/nvidia/verify_environment.py \
    --require-gpu --require-ci --min-gpus 4
echo "=== Installation complete ==="
git rev-parse HEAD
python3 - <<'PY'
import pathlib
import sglang
import sglang_fl

print("Loaded", sglang.__file__, sglang_fl.__file__)
assert pathlib.Path(sglang_fl.__file__).resolve().parent == pathlib.Path.cwd() / "sglang_fl"
PY
echo "=== Checking two-rank native FlagCX all-reduce ==="
timeout 180s torchrun --standalone --nproc-per-node=2 /usr/local/bin/sglang-fl-flagcx-smoke.py
