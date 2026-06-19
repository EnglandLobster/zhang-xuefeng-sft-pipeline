#!/usr/bin/env bash
set -euo pipefail

ROOT="${ZXF_NEMO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN_ID="${1:-full_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$ROOT/out/$RUN_ID"
LOG_DIR="$ROOT/logs"
MANIFEST="$ROOT/manifests/all.jsonl"

mkdir -p "$OUT_DIR" "$LOG_DIR" "$ROOT/manifests"

echo "[$(date --iso-8601=seconds)] building full manifest"
zxf-diar manifest --all --out "$MANIFEST"

echo "[$(date --iso-8601=seconds)] running SortFormer diarization"
"${ZXF_NEMO_PYTHON:-python3}" \
  "$ROOT/bin/run_sortformer_rttm.py" \
  --manifest "$MANIFEST" \
  --out-dir "$OUT_DIR/sortformer_stream"

echo "[$(date --iso-8601=seconds)] assigning host/caller roles"
zxf-diar roles \
  --segments "$OUT_DIR/sortformer_stream/segments.jsonl" \
  --out "$OUT_DIR/role_segments.jsonl" \
  --summary "$OUT_DIR/role_summary.json"

echo "[$(date --iso-8601=seconds)] done"
echo "segments=$OUT_DIR/sortformer_stream/segments.jsonl"
echo "role_segments=$OUT_DIR/role_segments.jsonl"
echo "role_summary=$OUT_DIR/role_summary.json"
