#!/usr/bin/env bash
# Plug-and-play patcher for users who already have Not-Another-P100-Engine / Strata-nemochonk
# and/or Strata-qwen4 checked out and want to apply the Dec 31 optimizations cleanly.
#
# Usage:
#   ./apply-dec31-optimizations.sh --nemochonk /path/to/Not-Another-P100-Engine [--qwen4 /path/to/Strata-qwen4] [--check]
set -euo pipefail

NC_DIR=""
Q4_DIR=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nemochonk) NC_DIR="$2"; shift 2 ;;
    --qwen4)     Q4_DIR="$2"; shift 2 ;;
    --check)     DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$NC_DIR" && -z "$Q4_DIR" ]]; then
  echo "Pass at least one of --nemochonk DIR or --qwen4 DIR" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$SCRIPT_DIR/../patches"

apply_one() {
  local name="$1"
  local dir="$2"
  local primary_patch="$3"
  local primary_label="$4"
  local fallback_patch="$5"
  local fallback_label="$6"

  if [[ ! -d "$dir" ]]; then
    echo "ERROR: $name directory not found: $dir" >&2
    exit 1
  fi
  echo "[$name] Checking $primary_label patch in $dir ..."
  if (cd "$dir" && git apply --check "$primary_patch" 2>/dev/null); then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[$name] OK (dry-run): $primary_label patch applies cleanly."
    else
      (cd "$dir" && git apply "$primary_patch")
      echo "[$name] Applied $primary_label Dec31 patch cleanly!"
    fi
  elif (cd "$dir" && git apply --check "$fallback_patch" 2>/dev/null); then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[$name] OK (dry-run): $fallback_label patch applies cleanly."
    else
      (cd "$dir" && git apply "$fallback_patch")
      echo "[$name] Applied $fallback_label Dec31 patch cleanly!"
    fi
  else
    echo "[$name] Patch did not apply cleanly against your checkout." >&2
    echo "[$name] Recommended: copy the standalone files from 'Kernel optimizations/src/$name/' or build directly from 'Dec31 Update/engine/$name/'." >&2
    exit 1
  fi
}

if [[ -n "$NC_DIR" ]]; then
  apply_one "nemochonk" "$NC_DIR" \
    "$PATCH_DIR/nemochonk-dec31-over-not-another-p100-engine.patch" "over-Not-Another-P100-Engine" \
    "$PATCH_DIR/nemochonk-dec31-over-dec29.patch" "over-Dec29"
fi

if [[ -n "$Q4_DIR" ]]; then
  apply_one "qwen4" "$Q4_DIR" \
    "$PATCH_DIR/qwen4-dec31-incremental-over-dec29.patch" "incremental-over-Dec29" \
    "$PATCH_DIR/qwen4-dec31-full.patch" "full-over-upstream"
fi
