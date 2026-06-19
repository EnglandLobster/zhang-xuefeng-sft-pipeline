# `zxf_training_data` — Role-aware ASR, cleaning, and SFT dataset build

This directory turns role-diarized transcripts into the final **style/persona** SFT
datasets used to LoRA fine-tune the digital-human base model. It covers **stages 2–8**
of the pipeline plus the deterministic **Stage B** expert-dictionary pass.

Upstream of this directory:

- [`../audio_prep/`](../audio_prep/README.md) — stage 0 (audio extraction, grouping, source-run context).
- [`../nemo_diarization/`](../nemo_diarization/README.md) — stage 1 (diarization → `host`/`caller` role segments).

Downstream:

- [`../train/`](../train/README.md) — LoRA fine-tuning on the built dataset.
- [`../serving/`](../serving/README.md) — optional self-hosted OpenAI-compatible LLM judge for the cleaning stages.

The published dataset that this pipeline produces lives on Hugging Face:
<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>. This repo is
**code/config/docs only** — it ships no audio, transcripts, datasets, weights, or secrets.

> **Goal: style/persona fidelity, not factual accuracy.** Facts are injected downstream
> (RAG/script); SFT carries voice and long-form coherence. So: keep the spoken register
> (fillers 各位朋友/对吧, code-switching, intentional rhetorical repetition); strip only
> real noise (ASR homophone errors, pathological stutters). Do **not** normalize
> spoken → written text. See the responsible-use note in the [root README](../README.md).

---

## Layout

```
zxf_training_data/
├── bin/                      # all pipeline scripts + the zxf-train-data CLI
├── cleaning/                 # LLM review jobs/results, quarantine, salvage, segmentation
│   └── homophone_dict_final.json   # Stage B expert homophone dictionary
└── rebuild_local.sh          # two-stage reproducible rebuild (reference; see note below)
```

Generated artifacts (`manifests/`, `status/`, `transcripts/`, `cleaning/*`, `datasets*/`)
are **data products** — don't hand-edit them; change the producing script and rebuild.
Each dataset dir carries a `summary.json` with row counts; check it before and after any
rebuild. There is no test suite — validate with `py_compile`, row-count accounting,
duplicate-ID checks, and `summary.json` inspection. Run LLM jobs bounded first
(`--max-jobs 100`) before any full run.

---

## Configuration

All paths have repo-relative defaults, so a fresh clone runs without editing code. Override
with environment variables when your layout differs:

| Variable | Used for | Default |
|---|---|---|
| `ZXF_DATA_ROOT` | this directory (training-data products root) | the `zxf_training_data` dir |
| `ZXF_ASR_PYTHON` | interpreter that runs the ASR venv (stage 2) | current `python3` |
| `ZXF_NEMO_PYTHON` | interpreter for NeMo speaker verification (stage 3, voice) | current `python3` |
| `HF_HOME` (or `ZXF_MODEL_CACHE`) | Hugging Face / model cache dir | `../model_cache/huggingface` |

The LLM stages (3, 4, 5, 6, 7, 8) call an **OpenAI-compatible chat-completions endpoint**.
Copy [`../.env.example`](../.env.example) to `.env` and fill in — the `run_*` scripts load
`.env` automatically (`--env-file` to point elsewhere):

```bash
LLM_BASE_URL=https://your-provider/v1
LLM_API_KEY=...
LLM_MODEL=your-model-id        # reviews / segmentation / salvage
LLM_MODEL_FAST=your-fast-id    # high-volume final ASR correction (use a NON-reasoning model)
```

`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` can also be passed per-script with
`--base-url` / `--api-key` / `--model`. Never commit or print real `.env` values. To self-host
the judge instead of using a hosted API, see [`../serving/`](../serving/README.md).

---

## The `zxf-train-data` CLI (stages 2–5)

`bin/zxf-train-data` wraps the manifest, role-ASR, cleaning, term-correction, episode-build,
and dataset-build stages. Subcommands, grouped by stage:

| Stage | Subcommands |
|---|---|
| **2** Role-aware ASR | `build-manifest` · `manifest-status` · `role-list` · `role-status` · `role-progress` · `role-run` · `role-tail` · `role-stop` |
| **3** Role cleaning | `build-cleaning-jobs` · `llm-review` · `build-voice-jobs` · `voice-review` · `apply-corrections` |
| **4** Term correction | `build-term-review-samples` · `build-term-jobs` · `term-review` · `apply-term-corrections` |
| **5** Episode build + review | `build-clean-dataset` · `build-term-dataset` · `audit-episode-context` · `build-episode-jobs` · `episode-review` · `apply-episode-reviews` · `build-term-episode-jobs` · `term-episode-review` · `apply-term-episode-reviews` · `build-dataset` |

Run `bin/zxf-train-data <subcommand> --help` for the full flag list of any command.

### Stage 2 — Role-aware ASR

Diarization (stage 1) maps the two recurring speakers to `host` → `assistant` and
`caller` → `user`; ASR re-runs on those role windows. **Final training text must have
`asr_source=role_reasr`** — old mixed-speaker ASR is banned as training text.

```bash
# Build role-ASR window manifests from the diarization role segments, then inspect:
bin/zxf-train-data build-manifest
bin/zxf-train-data manifest-status

# Smoke-test one group without marking it done:
bin/zxf-train-data role-run 1 --foreground --max-windows 2 --batch-windows 2 --force

# Run the full set sequentially in the background, then watch progress:
bin/zxf-train-data role-run --from 1 --to 85 --batch-windows 6
bin/zxf-train-data role-progress
bin/zxf-train-data role-tail 1 -f
```

`role-run` exposes the vLLM-ASR knobs (`--max-model-len`, `--max-num-seqs`,
`--gpu-memory-utilization`, `--max-new-tokens`); `--next N` runs the next *N* pending groups.

### Stage 3 — Role cleaning

LLM role review plus optional NeMo voice verification, then apply corrections. Suspicious
sessions are **quarantined by default**.

```bash
bin/zxf-train-data build-cleaning-jobs        # flag suspicious role sessions for LLM review
bin/zxf-train-data llm-review                 # OpenAI-compatible role review
bin/zxf-train-data build-voice-jobs           # optional speaker-verification jobs
bin/zxf-train-data voice-review               # optional NeMo speaker verification
bin/zxf-train-data apply-corrections          # writes cleaned transcripts (+ quarantine)
```

### Stage 4 — Conservative term correction

Homophone fixes for 高考 / 院校 / 选科 domain terms only. Corrections must be **exactly
reproducible as `from -> to` local replacements** — general LLM rewrites are rejected by
design. Output goes to a separate corrected source (`cleaning/transcripts_term_corrected/`);
the cleaned transcripts are not overwritten.

```bash
bin/zxf-train-data build-term-review-samples  # deterministic sample packs for discovering error patterns
bin/zxf-train-data build-term-jobs            # build the correction jobs
bin/zxf-train-data term-review --max-jobs 200 --concurrency 4
bin/zxf-train-data apply-term-corrections     # strict: --min-correction-confidence 0.85, --max-change-ratio 0.18
```

`build-term-review-samples` creates deterministic random + targeted packs for human/LLM
review before expanding the `build-term-jobs` patterns.

### Stage 5 — Episode building + LLM episode review

Source-run context (from [`../audio_prep/`](../audio_prep/README.md)) lets a QA episode span
adjacent chunks of the **same** livestream. Episode-level LLM review then gates the keep set
and labels episodes (`real_qa` / `monologue` / `ad_ops` …).

```bash
# Build the term-corrected dataset, audit it against source-run context:
bin/zxf-train-data build-term-dataset
bin/zxf-train-data audit-episode-context

# Build, run, and apply episode review (term-corrected path):
bin/zxf-train-data build-term-episode-jobs
bin/zxf-train-data term-episode-review --concurrency 10
bin/zxf-train-data apply-term-episode-reviews --reviews cleaning/term_episode_llm_reviews.jsonl
```

The non-term-corrected equivalents are `build-clean-dataset` / `build-episode-jobs` /
`episode-review` / `apply-episode-reviews`. `build-dataset` builds episodes and
`train/valid/test_messages.jsonl` directly from role-ASR; `--synthetic-questions FILE`
supplies teacher-model questions for monologue samples (see [Synthetic questions](#synthetic-questions-for-monologues)).
The final reviewed keep set lands in `datasets_final_terms/`.

---

## Post-CLI stages (run `bin/` scripts directly)

Stages 6–8 and Stage B are run as individual scripts. They share the
`--root` / `--env-file` / `--base-url` / `--api-key` / `--model` conventions and read `.env`.

### Stage 6 — Final ASR semantic correction

A second LLM pass over the **kept** samples, still emitting `from → to` replacement ops only.
`apply_*` recomputes the text locally from the surviving ops behind a per-op confidence gate.

```bash
# 1) build jobs from the reviewed keep set
python3 bin/build_final_asr_correction_jobs.py \
  --messages datasets_final_terms/all_messages.jsonl \
  --out cleaning/final_asr_correction_jobs.jsonl

# 2) run the LLM (use LLM_MODEL_FAST = a NON-reasoning model; reasoning models time out
#    on long full-episode prompts). --corrections-only emits from→to ops only.
python3 bin/run_final_asr_corrections.py \
  --jobs cleaning/final_asr_correction_jobs.jsonl \
  --out cleaning/final_asr_llm_reviews.jsonl \
  --model "$LLM_MODEL_FAST" --corrections-only --concurrency 4

# 3) apply locally with guards
python3 bin/apply_final_asr_corrections.py \
  --messages datasets_final_terms/all_messages.jsonl \
  --reviews cleaning/final_asr_llm_reviews.jsonl \
  --out-dir datasets_final_terms_asr_corrected
```

Apply-side guards: `--min-op-confidence 0.85` (per-correction floor), `--max-ops 24`
(skip the row if more ops survive), `--max-change-ratio 0.18` (skip if the diff is too
large), and `--keep-missing-review` to keep episodes lacking a review uncorrected rather
than quarantining them (they already passed episode review). On the run side, error rows are
written to a separate `.failed.jsonl` so they can be retried, and ambiguous `from` ops (where
the `from` string is not unique) are dropped into `risk_notes` rather than guessed.

### Stage 7 — Ad-ops salvage (livestream 控场/带货)

Recovers livestream 控场/互动 talk from the `ad_ops` quarantine by stripping selling spans.

**Policy:** `--keep-ads` (the default) **keeps** selling talk (报链接、催单) and tags the
row `register=livestream_selling`, because selling is part of the livestream persona; pass
`--no-keep-ads` to drop selling spans for a pure-QA model. Filter/downweight by the `register`
tag downstream when you want a pure-QA model.

```bash
# 1) LLM span-level salvage of the quarantined ad_ops episodes
python3 bin/run_adops_salvage.py \
  --quarantine datasets_final_terms/episode_quarantine.jsonl \
  --out cleaning/adops_salvage.jsonl \
  --label ad_ops --concurrency 8

# 2) apply salvage decisions, deduped against the already-kept set
python3 bin/apply_adops_salvage.py \
  --quarantine datasets_final_terms/episode_quarantine.jsonl \
  --salvage cleaning/adops_salvage.jsonl \
  --kept datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out-dir cleaning/salvaged_episodes
```

`apply_adops_salvage.py` fingerprint-dedupes salvaged rows against both `--kept` and each
other to prevent cross-split duplication.

### Stage 8 — Dialogue segmentation + SFT views

First label the dialogue structure with the LLM (back-channels, elicited supplements,
operation asides), then build the SFT views from those labels:

```bash
# Label dialogue structure on the reviewed messages
python3 bin/run_dialog_segmentation.py \
  --messages datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out cleaning/dialog_segmentation.jsonl \
  --concurrency 4

# Three SFT views (merged_turn is the RECOMMENDED training view):
python3 bin/build_merged_turn_sft.py \
  --messages cleaning/merged_input_with_salvage.jsonl \
  --segmentation cleaning/dialog_segmentation.jsonl \
  --out-dir datasets_final_terms_asr_corrected_merged_turn

python3 bin/build_uninterrupted_sft.py \
  --messages datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out-dir datasets_final_terms_asr_corrected_uninterrupted

python3 bin/build_turn_level_sft.py \
  --messages datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out-dir datasets_final_terms_asr_corrected_turn_level
```

The three views:

- **`merged_turn`** — ★ recommended. Segmentation-driven: fragmented assistant turns are
  merged into one coherent answer per QA exchange. Built from the salvage-merged input.
- **`uninterrupted`** — QA with interruptions removed (back-channels / clarifiers dropped).
- **`turn_level`** — one assistant turn per row.

All three apply consistent fingerprint deduplication (QA rows dedup by parent episode) so
there is no leakage or duplicate rows across `train/valid/test`.

---

## Stage B — Deterministic expert homophone dictionary

Stages 2–8 are the **probabilistic** pipeline (LLM, results cached by `content_hash`).
Systematic, high-frequency ASR homophone errors are corrected as a **final deterministic
pass on the built datasets** — never at the transcript source.

> ### CRITICAL RULE: never apply the dictionary at the transcript source
>
> Editing transcript text upstream changes every episode `content_hash` and
> **cascade-invalidates every hash-keyed LLM cache below it** (episode review, dialog
> segmentation, salvage decisions, ASR-correction reviews), forcing mass re-review/re-run
> and losing rows. This was learned the hard way on 2026-06-13. Probabilistic LLM caches run
> on **unedited** text; systematic deterministic fixes belong in Stage B.

```bash
python3 bin/apply_homophone_dict.py \
  --datasets datasets_final_terms_asr_corrected_merged_turn
# default: applies to all datasets_final_terms* dirs (excluding archives)
```

The pass is **reversible** (writes `all_messages.pre_homophone.jsonl` backups unless
`--no-backup`), **idempotent** (re-running is a no-op once the `from` strings are gone), and
**auditable** (writes `cleaning/homophone_dict_apply_audit.json` with per-rule replacement
counts).

### `homophone_dict_final.json` format

The dictionary records the domain expert's per-term decisions. Three sections, each entry
carries a `why`:

```json
{
  "confirmed_global": [
    { "from": "负分", "to": "赋分", "why": "高考无『负分』说法，等级赋分制只有『赋分』" }
  ],
  "context_dependent": [
    { "from": "燃油", "to": "南邮",
      "rule": "仅『燃油分』等院校语境→南邮；『航空燃油/燃油车』等真实燃油→保留",
      "why": "有些是南邮有些是真油" }
  ],
  "do_not_change": [
    { "term": "十五五", "why": "十五五规划真实存在 (2026-2030)，原文正确，曾误改为十四五已撤销" }
  ]
}
```

- **`confirmed_global`** — unambiguous ASR garble; replace-all (e.g. 复分→赋分, 正大→郑大,
  杭电←航电, 央国企←杨国旗, APP←阿婆婆, 综评←中平, 211←二二幺).
- **`context_dependent`** — guarded replacement; only fires in the academic context (the
  guard, e.g. `燃油分 → 南邮分`), real-world senses (航空燃油/燃油车) are kept. Each rule needs
  an explicit guard implemented in `apply_homophone_dict.py`; an unimplemented rule errors out
  rather than over-replacing.
- **`do_not_change`** — terms an earlier automated pass wrongly flagged; never touch.
  **`十五五` is a real five-year plan (2026–2030) and is NEVER changed to `十四五`.** Also
  `大力招生` and `文化生` (legitimate, not mis-recognitions).

---

## Local rebuild (`rebuild_local.sh`) — reference only

`rebuild_local.sh` is the two-stage reproducible rebuild. **Stage A** replays the cached LLM
results (episode review / final-ASR correction / salvage decisions / salvage-ASR correction /
dialog segmentation) on the original term-corrected transcripts — because the rebuild text is
exactly what those caches were computed on, every `content_hash` matches: **0 cache misses,
0 data loss, 0 LLM calls**, byte-identical output. **Stage B** then applies the homophone
dictionary on top. The script ends with a verification block that asserts
straddling-livestream count and cross-split duplicate rows are both `0`.

> **Note for this public repo:** `rebuild_local.sh` needs the private data products / LLM
> caches (the `transcripts/` and `cleaning/*` JSONL outputs), which are **not** shipped here.
> It is included as a reference/illustration of the two-stage architecture, **not** runnable
> from a fresh clone. Treat it as the canonical description of how Stage A and Stage B compose.

The architectural takeaway, restated: keep the probabilistic (LLM, hash-keyed cache) layer
strictly separate from the deterministic (expert dictionary) layer. Stage A never edits text
the caches depend on; Stage B is an order-independent final pass.

---

## Human review UI (`review_training_data_app.py`)

A local HTTP app for human review of built training data:

```bash
python3 bin/review_training_data_app.py \
  --dataset-dir datasets_final_terms_asr_corrected_merged_turn \
  --split-file train_messages.jsonl
# serves on http://127.0.0.1:8765 by default
```

`--host` defaults to `127.0.0.1` (loopback only) and `--port` to `8765`; review decisions are
written under `--review-dir`. Bind to a non-loopback host only on a trusted network.

---

## Synthetic questions for monologues

Monologue samples can be conditioned on a teacher-model question. Provide a JSONL file of:

```json
{"monologue_id": "monologue_000000001", "question": "孩子想学计算机但分数不高，应该怎么规划？"}
```

then build with `--synthetic-questions`:

```bash
bin/zxf-train-data build-dataset --synthetic-questions /path/to/synthetic_questions.jsonl
```

---

## Dataset schema

Splits are `train_messages.jsonl` / `valid_messages.jsonl` / `test_messages.jsonl` in OpenAI
**messages** format, one episode/sample per line. A schema-accurate **synthetic** example
(no real transcript content) lives at [`../examples/sample_messages.jsonl`](../examples/sample_messages.jsonl).

Top-level fields: `id`, `type`, `split`, `messages[]`, `metadata{}`. `messages` is a `system`
turn followed by alternating `user`/`assistant` turns. Key `metadata` fields:

| Field | Meaning |
|---|---|
| `source` | always `role_reasr` for training text |
| `source_run_key` / `split_key` | livestream-session split key — **splits are cut at session level, so there is NO leakage across train/valid/test** |
| `diarization_confidence` / `sample_weight` | diarization confidence (`sample_weight` = confidence) |
| `register` | `qa` or `livestream_selling` (see Stage 7 policy) |
| `content_hash` | text identity key for the LLM caches |
| `episode_review` | `{decision, label, confidence, evidence}` from stage 5 |
| `final_asr_review` | `{decision, confidence, job_id, model, proposed_corrections, correction_count}` from stage 6 |
| `parent_episode_id` / `merged_turn_index` / `source_view` | SFT-view provenance (stage 8) |
| `context_session_key` / `context_time_axis` / `source_run_keys[]` / `audio_ids[]` / `spans_audio_files` | source-run context (stage 5) |
| `group_id` / `start` / `end` / `duration` / `session_name` / `role_session_key` | session/segment provenance |

**Recommended training view:** `datasets_final_terms_asr_corrected_merged_turn`. Note that
`train/` computes loss **only on the last assistant turn** — earlier turns are context — so
the merged-turn view (one coherent answer per row) is the natural fit.

> Row counts and audit figures reported by the original run are in the
> [root README](../README.md); they describe one specific run and are not regenerated by a
> fresh clone. Always re-check the `summary.json` of whatever you build.
