#!/usr/bin/env bash
# Fully-local, reproducible rebuild of the SFT datasets. Two clean stages:
#
#   STAGE A — probabilistic pipeline on ORIGINAL transcripts:
#     Build episodes from the term-corrected transcripts and apply the CACHED LLM
#     results (episode review, final-ASR correction, salvage decisions, salvage-ASR
#     correction, dialog segmentation). Because we rebuild from the exact text those
#     caches were computed on, every content_hash matches — 0 cache misses, 0 data
#     loss, and NO LLM calls. (A handful of known-failed episodes stay kept-uncorrected.)
#
#   STAGE B — deterministic expert dictionary (apply_homophone_dict.py):
#     Apply the human-verified homophone dictionary as the FINAL pass on the built
#     datasets. This is kept OUT of the transcript source on purpose: editing text
#     upstream would change every content_hash and cascade-invalidate every cache
#     above (that mistake cost a day of patching on 2026-06-13). The dictionary is an
#     order-independent, auditable, reversible layer — see bin/apply_homophone_dict.py.
#
# No server, audio, GPU, or LLM balance is needed. Outputs go to *_rebuild dirs;
# promote to canonical names once verified (see README "Local rebuild").
set -euo pipefail
cd "$(dirname "$0")"
R="$PWD"
PY=python3

echo "### A1. (re)generate clean term-corrected transcripts from the role-cleaned source"
$PY bin/apply_term_corrections.py --root "$R" >/dev/null

echo "### A2. build episodes (run-level split) + apply cached episode reviews"
$PY bin/build_training_messages.py --root "$R" \
  --transcript-root "$R/cleaning/transcripts_term_corrected" \
  --out-dir "$R/datasets_clean_terms_rebuild" \
  --allowed-source role_reasr_cleaned_terms >/dev/null
$PY bin/apply_episode_reviews.py --root "$R" \
  --messages "$R/datasets_clean_terms_rebuild/all_messages.jsonl" \
  --reviews "$R/cleaning/term_episode_llm_reviews.jsonl" \
  --out-dir "$R/datasets_final_terms_rebuild" >/dev/null

echo "### A3. apply cached final-ASR corrections (base set)"
$PY bin/apply_final_asr_corrections.py --root "$R" \
  --messages "$R/datasets_final_terms_rebuild/all_messages.jsonl" \
  --reviews "$R/cleaning/final_asr_llm_reviews.jsonl" \
  --out-dir "$R/datasets_final_terms_asr_corrected_rebuild" --keep-missing-review >/dev/null

echo "### A4. salvage (deduped) + apply cached salvage-ASR corrections"
$PY bin/apply_adops_salvage.py --root "$R" \
  --quarantine "$R/datasets_final_terms_rebuild/episode_quarantine.jsonl" \
  --salvage "$R/cleaning/adops_salvage.jsonl" \
  --kept "$R/datasets_final_terms_asr_corrected_rebuild/all_messages.jsonl" \
  --out-dir "$R/cleaning/salvaged_episodes_rebuild" >/dev/null
$PY bin/apply_final_asr_corrections.py --root "$R" \
  --messages "$R/cleaning/salvaged_episodes_rebuild/all_salvaged.jsonl" \
  --reviews "$R/cleaning/final_asr_reviews_salvage.jsonl" \
  --out-dir "$R/cleaning/salvaged_episodes_corrected_rebuild" --keep-missing-review >/dev/null

echo "### A5. assemble merged_input + build the three SFT views"
cat "$R/datasets_final_terms_asr_corrected_rebuild/all_messages.jsonl" \
    "$R/cleaning/salvaged_episodes_corrected_rebuild/all_messages.jsonl" \
    > "$R/cleaning/merged_input_with_salvage_rebuild.jsonl"
$PY bin/build_merged_turn_sft.py --root "$R" \
  --messages "$R/cleaning/merged_input_with_salvage_rebuild.jsonl" \
  --segmentation "$R/cleaning/dialog_segmentation.jsonl" \
  --out-dir "$R/datasets_final_terms_asr_corrected_merged_turn_rebuild" >/dev/null
$PY bin/build_uninterrupted_sft.py --root "$R" \
  --messages "$R/datasets_final_terms_asr_corrected_rebuild/all_messages.jsonl" \
  --out-dir "$R/datasets_final_terms_asr_corrected_uninterrupted_rebuild" >/dev/null
$PY bin/build_turn_level_sft.py --root "$R" \
  --messages "$R/datasets_final_terms_asr_corrected_rebuild/all_messages.jsonl" \
  --out-dir "$R/datasets_final_terms_asr_corrected_turn_level_rebuild" >/dev/null

echo "### B. deterministic expert homophone dictionary (final pass)"
$PY bin/apply_homophone_dict.py --root "$R" --datasets \
  datasets_final_terms_rebuild \
  datasets_final_terms_asr_corrected_rebuild \
  datasets_final_terms_asr_corrected_merged_turn_rebuild \
  datasets_final_terms_asr_corrected_uninterrupted_rebuild \
  datasets_final_terms_asr_corrected_turn_level_rebuild >/dev/null

echo "### verify: straddling livestreams + cross-split dup rows (want 0 / 0)"
$PY - "$R" <<'PYEOF'
import json, hashlib, sys
from collections import defaultdict
R = sys.argv[1]
fp = lambda ms: hashlib.sha256("\n".join(f"{m['role']}:{m['content']}" for m in ms if m['role'] != 'system').encode()).hexdigest()
for d in ["merged_turn", "uninterrupted", "turn_level"]:
    rows = [json.loads(l) for l in open(f"{R}/datasets_final_terms_asr_corrected_{d}_rebuild/all_messages.jsonl")]
    runs = defaultdict(set); seen = {}; cross = 0
    for r in rows:
        m = r["metadata"]; rk = (m.get("source_run_keys") or [m.get("source_run_key")])[0] or m.get("session_name")
        runs[rk].add(r["split"])
        f = fp(r["messages"])
        if f in seen and seen[f] != r["split"]: cross += 1
        seen.setdefault(f, r["split"])
    strad = sum(1 for v in runs.values() if len(v) > 1)
    print(f"  {d}: rows={len(rows)} straddling={strad} cross_split_dups={cross}")
PYEOF
echo "### done. (promote *_rebuild -> canonical names manually once verified)"
