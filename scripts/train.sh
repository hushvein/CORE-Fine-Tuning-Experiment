#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
 v1) lr=1e-4; data=./data;;
 v2) lr=1e-5; data=./data;;
 v3) lr=1e-5; data=./data/v3;;
 *) echo "Usage: bash scripts/train.sh {v1|v2|v3}" >&2; exit 2;;
esac
out="./adapters/core-$1"
if [ -e "$out" ]; then echo "Output already exists: $out. Preserve or rename it before rerunning." >&2; exit 1; fi
mlx_lm.lora --model mlx-community/Qwen3-1.7B-4bit --train \
 --data "$data" --fine-tune-type lora --mask-prompt --batch-size 1 \
 --num-layers 8 --iters 60 --learning-rate "$lr" --max-seq-length 512 \
 --steps-per-report 10 --steps-per-eval 20 --val-batches -1 \
 --save-every 20 --seed 42 --adapter-path "$out"
