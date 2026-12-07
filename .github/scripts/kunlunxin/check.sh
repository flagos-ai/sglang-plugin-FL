#!/bin/bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Check the Kunlunxin two-wheel CI image before any job installs into it:
# the installed-wheel contract (verify_environment.py) and the devices.
set -euo pipefail
# TEMP DIAGNOSTIC (PR #215, revert before merge)
bash .github/scripts/kunlunxin/klx_diag.sh
echo "=== Checking Kunlunxin XPU availability ==="
# The p800 e2e matrix uses TP=4, so fail early when the runner exposes too few
# devices rather than timing out during model launch.
python .github/scripts/kunlunxin/verify_environment.py \
    --plugin-root "$(pwd)" --require-gpu --min-gpus 4
