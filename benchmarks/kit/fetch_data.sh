#!/usr/bin/env bash
# Fetch the two benchmark datasets at the commits docs/decisions.md and
# benchmarks/README.md say are in use, so a run anywhere reproduces the same
# input data. Safe to re-run: skips a file that is already the right size.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/benchmarks/data"
mkdir -p "$DATA"

LOCOMO_COMMIT=3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376
LME_COMMIT=98d7416c24c778c2fee6e6f3006e7a073259d48f

fetch() {
  local url="$1" out="$2" min_bytes="$3"
  if [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || stat -f%z "$out")" -ge "$min_bytes" ]; then
    echo "skip (already present): $out"
    return
  fi
  echo "fetching $out"
  curl -fL -o "$out" "$url"
  local size
  size="$(stat -c%s "$out" 2>/dev/null || stat -f%z "$out")"
  if [ "$size" -lt "$min_bytes" ]; then
    echo "error: $out is only $size bytes, expected at least $min_bytes; fetch likely failed" >&2
    exit 1
  fi
}

fetch "https://raw.githubusercontent.com/snap-research/locomo/${LOCOMO_COMMIT}/data/locomo10.json" \
  "$DATA/locomo10.json" 1000000

fetch "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/${LME_COMMIT}/longmemeval_s_cleaned.json" \
  "$DATA/longmemeval_s_cleaned.json" 100000000

echo "done. LoCoMo @ ${LOCOMO_COMMIT:0:12}, LongMemEval @ ${LME_COMMIT:0:12}"
