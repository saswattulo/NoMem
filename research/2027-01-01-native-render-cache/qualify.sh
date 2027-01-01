#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${BASE:?release checkout}" "${F:?private results directory}" "${POTION:?}" "${TIKTOKEN_CACHE_DIR:?}" "${NOMEM_TEST_POSTGRES:?disposable DB with public vector extension}"
export PYTHONHASHSEED=108 TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset OPENAI_API_KEY ANTHROPIC_API_KEY PYTHONOPTIMIZE
R=$(cd "$(dirname "$0")" && pwd)
PATCH=$(cd "$R/../.." && pwd)
cd "$PATCH"
test "$(git -C "$BASE" rev-parse HEAD)" = e084817b0b43c5903451e8b5cf1ad8fd97deef57
git diff --quiet fd46a2a -- nomem
git -C "$BASE" diff --quiet HEAD -- nomem
mkdir -p "$F"
export PYTHONPATH="$PATCH${EXTRA_SITE:+:$EXTRA_SITE}"
case "${1:-all}" in
all|sustain)
  test ! -e "$F/readyon" && test ! -e "$F/readyoff" || exit 1
  python "$R/qualification.py" sustain off >"$F/off.log" 2>&1 & first=$!
  python "$R/qualification.py" sustain on >"$F/on.log" 2>&1 & second=$!
  wait "$first"
  wait "$second"
  if [[ ${1:-all} == sustain ]]; then exit; fi ;;
mixed) ;;
*) exit 2 ;;
esac
PYTHONPATH="$PATCH/tests:$PYTHONPATH" python -m unittest -v test_render_cache.MemoTests.test_bounds_lru_and_oversized test_render_cache.MemoTests.test_failure_and_cleanup >"$F/cleanup.log" 2>&1
for backend in sqlite pg; do
 for workers in 1 4 16; do
  for trial in 0 1 2; do
   case $trial in
    0) order="base off on" ;;
    1) order="on base off" ;;
    2) order="off on base" ;;
   esac
   for arm in $order; do
    if [[ -e "$F/$backend-$workers-$trial-$arm.json" ]]; then continue; fi
    src=$PATCH
    if [[ $arm == base ]]; then src=$BASE; fi
    echo "$(date -u) $backend $workers $trial $arm"
    PYTHONPATH="$src${EXTRA_SITE:+:$EXTRA_SITE}" python "$R/qualification.py" "$backend" "$workers" "$arm" "$trial"
   done
  done
 done
done
