#!/usr/bin/env bash
# Read-only repository health summary. It never creates, moves, or deletes files.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

echo "Repository: $repo_root"
echo
echo "== Git working tree =="
git status --short | awk '
  BEGIN { modified=0; deleted=0; untracked=0; other=0 }
  /^\?\?/ { untracked++; next }
  /^ M|^M |^MM|^AM/ { modified++; next }
  /^ D|^D / { deleted++; next }
  { other++ }
  END { printf "modified=%d deleted=%d untracked=%d other=%d\n", modified, deleted, untracked, other }
'

echo
echo "== Top-level disk usage =="
du -sh -- * .[^.]* 2>/dev/null | sort -h

echo
echo "== Largest first-level directories =="
for directory in DN_Maintenance LLM_GP_Project reports archive data MAIN SKILL SKILL_EXAMPLE deployment_package_20260608; do
  if [[ -d "$directory" ]]; then
    printf '\n[%s]\n' "$directory"
    du -sh "$directory"/* 2>/dev/null | sort -h | tail -10
  fi
done

echo
echo "== Files larger than 500 MiB =="
find . -path './.git' -prune -o -type f -size +500M -printf '%s\t%p\n' 2>/dev/null | sort -nr | \
  awk -F '\t' '{printf "%.2f GiB\t%s\n", $1 / 1073741824, $2}'

echo
echo "== Canonical entry points =="
for path in README_PIPELINE.md MAIN/README.md scripts/run_project_pipeline.py docs/REPOSITORY_MAP.md docs/CLEANUP_REGISTER.md; do
  if [[ -e "$path" ]]; then
    printf 'present  %s\n' "$path"
  else
    printf 'missing  %s\n' "$path"
  fi
done

echo
echo "Read docs/REPOSITORY_MAP.md before running experiments and docs/CLEANUP_REGISTER.md before removing assets."
