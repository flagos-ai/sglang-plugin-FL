#!/usr/bin/env bash
# Run from any directory: bash .github/scripts/tests/test-pick-release.sh
set -euo pipefail

picker=$(cd "$(dirname "$0")/.." && pwd)/pick-release.sh
[[ -f $picker ]] || { echo "Missing script: $picker" >&2; exit 1; }
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0

git init -q -b release "$scratch/repo"
cd "$scratch/repo"
git config user.name 'Fixture Author'
git config user.email 'fixture@example.invalid'

commit_file() {
    printf '%s\n' "$2" > "$1"
    git add -- "$1"
    git commit -qm "$3"
}
assert_eq() {
    if [[ $1 != "$2" ]]; then
        printf '%s: expected <%s>, got <%s>\n' "$3" "$1" "$2" >&2
        exit 1
    fi
}
assert_pick() {
    assert_eq "$(git show -s --format=%s "$1")" "$(git show -s --format=%s "$2")" 'picked subject'
    git show -s --format=%B "$1" | grep -Fx "(cherry picked from commit $2)" > /dev/null
}
assert_target() {
    assert_eq "$(git symbolic-ref --short HEAD)" target 'current branch'
    assert_eq "$(git rev-list --count "$target..HEAD")" "$1" 'number of picked commits'
    assert_eq "$(git status --porcelain)" '' 'working tree'
    assert_eq "$(git show HEAD:target-only)" keep 'target content'
}

commit_file shared base 'common base'
base=$(git rev-parse HEAD)
git checkout -qb target
commit_file target-only keep 'target baseline'
target=$(git rev-parse HEAD)
git checkout -q release
commit_file shared first 'first release change'
first=$(git rev-parse HEAD)
commit_file shared second 'second release change'
second=$(git rev-parse HEAD)
git checkout -qb topic
commit_file from-topic feature 'topic change'
topic=$(git rev-parse HEAD)
git checkout -q release
commit_file from-release mainline 'mainline change'
mainline=$(git rev-parse HEAD)
git merge -q --no-ff -m 'merge topic' topic
merge=$(git rev-parse HEAD)

git checkout -q target
bash "$picker" "$base" "$first"
assert_target 1
assert_pick HEAD "$first"
assert_eq "$(git show HEAD:shared)" first 'single pick'

# Reapplying the first commit is empty; the following dependent commit must still run.
bash "$picker" "$base" "$second"
assert_target 2
assert_pick HEAD "$second"
assert_eq "$(git show HEAD:shared)" second 'continue after empty pick'

git reset -q --hard "$target"
bash "$picker" "$base" "$merge"
assert_target 4
assert_pick HEAD~3 "$first"
assert_pick HEAD~2 "$second"
assert_pick HEAD~1 "$mainline"
assert_pick HEAD "$merge"
assert_eq "$(git show HEAD:from-topic)" feature 'merge first-parent delta'

# A side parent is an ancestor but is not a valid first-parent boundary.
git reset -q --hard "$target"
if bash "$picker" "$topic" "$merge"; then
    echo 'Expected non-first-parent range to fail' >&2; exit 1
fi
assert_target 0

commit_file shared divergent 'conflicting target change'
conflict_base=$(git rev-parse HEAD)
if bash "$picker" "$base" "$first"; then
    echo 'Expected conflicting pick to fail' >&2; exit 1
fi
assert_eq "$(git rev-parse HEAD)" "$conflict_base" 'conflict must not create a commit'
assert_eq "$(git rev-parse release)" "$merge" 'source branch unchanged'
printf 'All pick-release fixture tests passed.\n'
