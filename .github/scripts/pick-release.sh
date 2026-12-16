#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Run on the target checkout. Replay only commits that landed on the source
# first-parent line; a merged PR contributes its net change exactly once.
before=${1:?expected before SHA}
after=${2:?expected after SHA}
git rev-list --first-parent "$after" | grep -Fx "$before" >/dev/null || {
  echo 'Source history was rewritten; reconcile this push manually.' >&2
  exit 1
}
commits=$(git rev-list --reverse --first-parent "$before..$after")
for commit in $commits; do
  # --empty=drop handles redundant patches, not originally empty commits.
  if git diff --quiet "$commit^1" "$commit"; then
    continue
  fi
  mainline=()
  if git rev-parse --verify --quiet "$commit^2" >/dev/null; then
    mainline=(-m 1)
  fi
  if ! git cherry-pick -x --empty=drop "${mainline[@]}" "$commit"; then
    echo "Could not pick $commit; resolve manually. No partial branch will be pushed." >&2
    git cherry-pick --abort || true
    exit 1
  fi
done
