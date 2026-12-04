#!/bin/bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Prepare the Kunlunxin two-wheel CI image for testing.
#
# The image ships the application wheels (sglang, sglang_fl) and the vendor
# wheels of its kunlunxin extra; this job installs only the pinned test runner
# (test-requirements.txt) into the ephemeral container and proves the
# installed-wheel contract (verify_environment.py). The plugin checkout under
# test is never installed: tests exercise the installed wheel, and
# tests/run.py stages every pytest child outside the checkout.
#
# The Runtime's Bash environment (BASH_ENV=/etc/bash_env.sh) exports
# PYTHONPATH=/opt/flagtree for every CI step; tests/run.py keeps that entry
# while dropping any checkout path.
set -euo pipefail

PLUGIN_ROOT="$(pwd)"
VERIFY=.github/scripts/kunlunxin/verify_environment.py

git config --global --add safe.directory "$PLUGIN_ROOT"

# Job-time drift reference: the distribution inventory before the install.
SNAPSHOT="$(mktemp /tmp/kunlunxin-runtime-snapshot.XXXXXX)"
trap 'rm -f "$SNAPSHOT"' EXIT
python "$PLUGIN_ROOT/$VERIFY" \
  --capture-runtime-snapshot "$SNAPSHOT" --plugin-root "$PLUGIN_ROOT"

# The pinned runner is installed even where the Runtime already ships pytest,
# so the suite runs on one pytest version on every platform.
/usr/local/bin/uv pip install --python /flagos/bin/python3 \
  --default-index https://mirrors.cloud.tencent.com/pypi/simple \
  -r "$PLUGIN_ROOT/.github/scripts/kunlunxin/test-requirements.txt"

python "$PLUGIN_ROOT/$VERIFY" \
  --verify --runtime-evidence "$SNAPSHOT" --plugin-root "$PLUGIN_ROOT" \
  --require-gpu --min-gpus 4

# Every later pytest child tests the installed wheel; tests/run.py keeps the
# default checkout mode when this is unset.
export SGLANG_FL_TEST_SOURCE=wheel
if [ -n "${GITHUB_ENV:-}" ]; then
  printf 'SGLANG_FL_TEST_SOURCE=wheel\n' >> "$GITHUB_ENV"
fi
echo "=== Kunlunxin setup complete ==="
