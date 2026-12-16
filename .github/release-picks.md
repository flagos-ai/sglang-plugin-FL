# Release pick PRs

Each push to `dev/0.5.18` in the upstream repository opens at most one draft
PR against `release/v0.4.0`. It picks the new first-parent commits in order,
including the net change of merged PRs, onto a fresh release-based branch.
It does not backfill old pushes, write directly to release, or auto-merge.

- Enable **Settings → Actions → General → Allow GitHub Actions to create and
  approve pull requests** (organization policy must allow this). The job uses
  `GITHUB_TOKEN`; no PAT is needed. If PR creation is denied after the branch
  is pushed, fix permissions and rerun the original Actions run.
- Review and merge pick PRs in source order when changes depend on one another.
  If a pick conflicts, no partial branch is pushed. After a prerequisite PR
  merges, rerun the failed run, or resolve the reported commit manually on a
  new release-based branch. Rewritten source history requires manual review.
- A rerun respects an existing PR, even if closed. If all changes are already
  in release, no PR is needed. Verify required CI before marking the draft
  ready or merging; do not assume bot-created PRs have run every check.
