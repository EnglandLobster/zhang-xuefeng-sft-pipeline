#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-full_$(date +%Y%m%d_%H%M%S)}"
FROM_INDEX="${2:-0}"
ROOT="${ZXF_NEMO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_DIR="$ROOT/out/$RUN_ID"
LOG_DIR="$ROOT/logs"
MANIFEST="$ROOT/manifests/all.jsonl"
SEGMENTS="$OUT_DIR/sortformer_stream/segments.jsonl"
LOG="$LOG_DIR/${RUN_ID}.resume_windowed.log"

mkdir -p "$OUT_DIR/sortformer_stream" "$LOG_DIR"

echo "[$(date --iso-8601=seconds)] resuming windowed diarization from index $FROM_INDEX" | tee -a "$LOG"
"${ZXF_NEMO_PYTHON:-python3}" \
  "$ROOT/bin/resume_sortformer_windowed.py" \
  --manifest "$MANIFEST" \
  --out-dir "$OUT_DIR/sortformer_stream" \
  --segments "$SEGMENTS" \
  --from-index "$FROM_INDEX" \
  --window-sec 1800 \
  --min-window-sec 300 | tee -a "$LOG"

echo "[$(date --iso-8601=seconds)] assigning host/caller roles" | tee -a "$LOG"
zxf-diar roles \
  --segments "$SEGMENTS" \
  --out "$OUT_DIR/role_segments.jsonl" \
  --summary "$OUT_DIR/role_summary.json" | tee -a "$LOG"

echo "[$(date --iso-8601=seconds)] done" | tee -a "$LOG"
