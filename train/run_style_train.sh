#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MODEL="${MODEL:-$ROOT/models/Qwen3.6-27B}"
RUN_NAME="${RUN_NAME:-qwen36_27b_style_lora_$(date +%Y%m%d_%H%M%S)}"
OUT="$ROOT/runs/$RUN_NAME"
LOG="$ROOT/logs/$RUN_NAME.log"

mkdir -p "$OUT" "$(dirname "$LOG")"
cd "$ROOT"
source "$ROOT/venv/bin/activate"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export LD_LIBRARY_PATH="$ROOT/venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"

EXTRA_ARGS=()
if [[ "${NO_4BIT:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--no-4bit)
fi

python "$ROOT/train_style_lora.py" \
  --model "$MODEL" \
  --train-file "$ROOT/data/train_messages.jsonl" \
  --valid-file "$ROOT/data/valid_messages.jsonl" \
  --output-dir "$OUT" \
  --max-length "${MAX_LENGTH:-4096}" \
  --monologue-keep-ratio "${MONOLOGUE_KEEP_RATIO:-1.0}" \
  --learning-rate "${LEARNING_RATE:-8e-5}" \
  --epochs "${EPOCHS:-1.0}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --grad-accum "${GRAD_ACCUM:-16}" \
  --eval-steps "${EVAL_STEPS:-100}" \
  --save-steps "${SAVE_STEPS:-100}" \
  --lora-r "${LORA_R:-32}" \
  --lora-alpha "${LORA_ALPHA:-64}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$LOG"

python "$ROOT/smoke_style_lora.py" \
  --model "$MODEL" \
  --adapter "$OUT" \
  --output "$OUT/smoke_generations.jsonl" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOG"

echo "$OUT"
