#!/bin/bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Prepare the Enflame two-wheel CI image for testing.
#
# The image ships the two application wheels (sglang, sglang_fl) and the
# vendor sgl_kernel the backend calls; this job installs only the pinned
# test runner (test-requirements.txt) into the ephemeral container and proves
# the installed-wheel contract (verify_environment.py). The plugin checkout
# under test is never installed: tests exercise the installed wheel, and
# tests/run.py stages every pytest child outside the checkout.
#
# The Runtime's Bash environment (BASH_ENV=/etc/bash_env.sh) exposes the
# /opt/flagtree compiler slot; tests/run.py keeps that entry while dropping
# any checkout path.
set -euo pipefail

PLUGIN_ROOT="$(pwd)"
VERIFY=.github/scripts/enflame/verify_environment.py

git config --global --add safe.directory "$PLUGIN_ROOT"

# Job-time drift reference: the distribution inventory before the install.
SNAPSHOT="$(mktemp /tmp/enflame-runtime-snapshot.XXXXXX)"
trap 'rm -f "$SNAPSHOT"' EXIT
python "$PLUGIN_ROOT/$VERIFY" \
  --capture-runtime-snapshot "$SNAPSHOT" --plugin-root "$PLUGIN_ROOT"

# The only package the image does not carry yet is pytest-timeout; the Nexus
# PyPI proxy serves it (the Runtime configures no index of its own).
/usr/local/bin/uv pip install --python "$(command -v python)" \
  --no-cache \
  --default-index https://resource.flagos.net/repository/pypi-proxy/simple \
  -r "$PLUGIN_ROOT/.github/scripts/enflame/test-requirements.txt"

python "$PLUGIN_ROOT/$VERIFY" \
  --verify --runtime-evidence "$SNAPSHOT" --plugin-root "$PLUGIN_ROOT"

# Every later pytest child tests the installed wheel; tests/run.py keeps the
# default checkout mode when this is unset.
export SGLANG_FL_TEST_SOURCE=wheel
if [ -n "${GITHUB_ENV:-}" ]; then
  printf 'SGLANG_FL_TEST_SOURCE=wheel\n' >> "$GITHUB_ENV"
fi
echo "=== Enflame setup complete ==="
