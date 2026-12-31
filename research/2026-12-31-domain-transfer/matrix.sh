#!/bin/bash
set -eu
export PYTHONPATH=../.. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1
domain=$1 split=$2
shift 2
for arm in "$@";do
 case $arm in
 R) opt=(--mode rules);;
 H) opt=(--mode hash);;
 P) opt=(--mode potion --model "$POTION");;
 V) opt=(--mode potion --model "$POTION" --profile "$domain.json");;
 S) opt=(--mode sentence --model "$D/bge");;
 *) exit 2;;
 esac
 python run.py --input "$D/$domain-$split.jsonl" --split "$split" --counter openai --budget 4000 --out "$D/$domain-$split-$arm" "${opt[@]}"
done
