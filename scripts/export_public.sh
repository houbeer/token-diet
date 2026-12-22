#!/usr/bin/env bash
# Export a history-free copy of the repository for publication, leaving out material whose
# publication is not cleared (see docs/publication_status.md).
#
#   scripts/export_public.sh OUTDIR [--exclude-history]
#
# Always left out (derived from competition data or a private channel):
#   results/raw/  results/real_model_smoke/
# With --exclude-history, also left out: submissions/history/ (the 12 earlier submissions).
# The exact winning archive (submissions/winning/) is kept in both modes. Publish it only after
# the competition terms or the organizers allow it; otherwise remove it by hand and expect the
# equivalence tests to be skipped or to fail.
#
# The export is a fresh single-commit repository, so excluded files are not in its history.
set -euo pipefail
out="${1:?usage: export_public.sh OUTDIR [--exclude-history]}"
shift || true
excl=(':!results/raw' ':!results/real_model_smoke')
[ "${1:-}" = "--exclude-history" ] && excl+=(':!submissions/history')
[ -e "$out" ] && { echo "refusing to overwrite $out" >&2; exit 1; }
mkdir -p "$out"
git archive HEAD -- . "${excl[@]}" | tar -x -C "$out"
cd "$out"
git init -q -b main
git add -A
echo "exported $(git ls-files | wc -l) files to $out (not committed: review, then commit yourself)"
