#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VLLM_VENV:-$APP_DIR/.venv}"
LOG_DIR="$APP_DIR/logs"
PID_FILE="$APP_DIR/vllm.pid"

MODEL_REPO="${MODEL_REPO:-unsloth/Qwen3.6-27B-GGUF:Q4_K_M}"
TOKENIZER_REPO="${TOKENIZER_REPO:-Qwen/Qwen3.6-27B}"
HF_CONFIG_PATH="${HF_CONFIG_PATH:-Qwen/Qwen3.6-27B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.6-27b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.94}"

mkdir -p "$LOG_DIR"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "vLLM is already running with PID $(cat "$PID_FILE")"
  exit 0
fi

source "$VENV/bin/activate"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

nohup vllm serve "$MODEL_REPO" \
  --tokenizer "$TOKENIZER_REPO" \
  --hf-config-path "$HF_CONFIG_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-num-seqs 1 \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  > "$LOG_DIR/vllm.log" 2>&1 &

echo $! > "$PID_FILE"
echo "Started vLLM PID $(cat "$PID_FILE")"
echo "Log: $LOG_DIR/vllm.log"
echo "Endpoint: http://$HOST:$PORT/v1"
