#!/usr/bin/env bash
# Single entrypoint for the reproducible benchmark kit. See kit/README.md.
#
# Free by default (no API key, no cost): fetches the pinned datasets, then
# runs the full retrieval + contradiction + stress suite (benchmarks/run_all.py).
#
# Usage:
#   benchmarks/kit/run.sh                       # free retrieval suite (~1-2 min)
#   benchmarks/kit/run.sh --full                 # free suite, full LongMemEval (~20-25 min)
#   benchmarks/kit/run.sh --qa --i-understand-the-cost   # + paid answer-accuracy (gpt-4o-mini, ~$0.20-0.50)
#   benchmarks/kit/run.sh --mem0                 # also run Mem0 OSS infer=False (no API key) as a baseline
#
# Every flag after `--` is passed through to benchmarks/run_all.py.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

FULL=0
QA=0
MEM0=0
COST_OK=0
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --full) FULL=1 ;;
    --qa) QA=1 ;;
    --mem0) MEM0=1 ;;
    --i-understand-the-cost) COST_OK=1 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) EXTRA_ARGS+=("$1") ;;
  esac
  shift
done

echo "== fetching pinned datasets =="
"$HERE/fetch_data.sh"

echo
echo "== free retrieval, contradiction and stress suite (no LLM, no cost) =="
RUN_ALL_ARGS=("${EXTRA_ARGS[@]}")
if [ "$FULL" = 1 ]; then
  RUN_ALL_ARGS+=(--longmemeval-limit 0)
fi
python "$ROOT/benchmarks/run_all.py" "${RUN_ALL_ARGS[@]}"

if [ "$MEM0" = 1 ]; then
  echo
  echo "== Mem0 OSS baseline, infer=False (no LLM, no cost) =="
  echo "   needs: pip install \"mem0ai[nlp]\" fastembed && python -m spacy download en_core_web_sm"
  python "$ROOT/benchmarks/mem0_bench.py" --embedder potion
fi

if [ "$QA" = 1 ]; then
  if [ "$COST_OK" != 1 ]; then
    cat >&2 <<'EOF'
error: --qa runs real LLM calls against OPENAI_API_KEY (or --provider anthropic
with ANTHROPIC_API_KEY) and costs real money. See kit/README.md#cost for the
current estimate (answer+judge for NoMem/Mem0 infer=False/full-context/none at
1,540 LoCoMo questions, 1,000-token budget: roughly $0.20-0.50 with --batch).
Re-run with --qa --i-understand-the-cost once you've confirmed that estimate
still looks right (prices and question counts can change).
EOF
    exit 1
  fi
  echo
  echo "== LoCoMo answer-accuracy (LLM-judged J); needs OPENAI_API_KEY or ANTHROPIC_API_KEY =="
  echo "   default systems: nomem, nomem-search, full, none (add mem0 with --mem0; mem0-infer and"
  echo "   other paid competitor extraction are not run automatically, see kit/README.md#cost)"
  QA_SYSTEMS="nomem,nomem-search,full,none"
  if [ "$MEM0" = 1 ]; then
    QA_SYSTEMS="nomem,nomem-search,mem0,full,none"
  fi
  python "$ROOT/benchmarks/qa_bench.py" --batch --systems "$QA_SYSTEMS"
  shopt -s nullglob
  ROWS=("$ROOT"/benchmarks/results/qa_*_rows.jsonl)
  shopt -u nullglob
  if [ "${#ROWS[@]}" -gt 0 ]; then
    python "$ROOT/benchmarks/bootstrap_ci.py" "${ROWS[@]}"
  fi
fi

echo
echo "done. Results: $ROOT/benchmarks/results/*.json"
