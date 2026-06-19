# Pipeline walkthrough — stage 0 to training

This document walks the full pipeline end to end, from raw source video to a LoRA
adapter, with the real scripts, the two CLI wrappers (`zxf-diar`, `zxf-train-data`),
and a representative command for each stage. For the high-level "what this is and why
style over facts" framing, read the top-level [README](../README.md) first; for config
conventions read [.env.example](../.env.example).

The dataset this pipeline produces is published separately on Hugging Face:
<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>. **This repo is
code/config/docs only** — no audio, transcripts, datasets, weights, or secrets. The data
products named below (`transcripts/`, `cleaning/`, `datasets_*/`, …) are generated locally,
git-ignored, and not shipped; see the [glossary](#data-products-glossary) at the end.

## Goal recap (drives every cleaning decision)

The target is **style/persona fidelity, not factual accuracy**. The output is spoken
through TTS/an avatar; facts get injected downstream (RAG/script), and SFT carries the
voice and long-form coherence. So:

- Keep the spoken register: fillers (各位朋友 / 对吧), code-switching (sorry / run),
  intentional rhetorical repetition.
- Strip only real noise: ASR homophone errors and pathological in-word stutters
  (办办学, 差差距) — distinguish these from intentional repetition.
- Never normalize spoken → written.
- 带货 (selling) talk is part of the persona: it is **kept** and tagged
  `register=livestream_selling`, not deleted. Filter/downweight by that tag for a
  pure-QA model.

## Runtime environments

Three machines are involved. The repo runs from a fresh clone on all three because every
path is an env var with a repo-relative default (see `.env.example`).

| Environment | Runs | Modules |
|---|---|---|
| Audio/ASR/cleaning server (Linux + GPU) | stages 0–8 | `audio_prep/`, `nemo_diarization/`, `zxf_training_data/` |
| GPU training box (e.g. AutoDL) | LoRA training | `train/` |
| OpenAI-compatible LLM endpoint | the LLM review/correction stages | hosted API or self-hosted `serving/` |

Configure the LLM endpoint by copying `.env.example` to `.env` and filling in
`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` / `LLM_MODEL_FAST`. Never commit `.env`.

---

## Stage 0 — Audio prep (`audio_prep/`)

**Purpose:** turn a pile of source videos into deduplicated 16 kHz mono mp3, grouped into
~10 h batches, with source-run context so QA episodes can later span adjacent chunks of the
same livestream.

**Inputs:** source video files; a TSV manifest (`size\tpath` per line).
**Outputs:** `*.mp3` (16 kHz mono), `groups/` batch assignments + `audio_durations.tsv`,
`source_context/` (`source_files.jsonl`).
**Requires:** `ffmpeg` / `ffprobe` on PATH.

Key scripts and representative commands:

```bash
# 1. dedup source videos by size then by hash (writes verified-duplicate TSVs)
python audio_prep/verify_backup_duplicates.py          # ZXF_DEDUP_DIR=. by default
# or the shell wrapper:
bash audio_prep/verify_backup_duplicates.sh

# 2. video -> 16kHz mono mp3 via ffmpeg
python audio_prep/extract_audio.py \
  --manifest audio_prep/video_manifest.tsv \
  --out-dir  audio_prep \
  --workers 8 [--overwrite]
  # writes mp3s to audio_prep/audio/ and the master table to audio_prep/audio_manifest.tsv

# 3. pack mp3s into ~10h groups (group_XXXX)
GROUP_TARGET_HOURS=10 GROUP_MAX_HOURS=12 \
  python audio_prep/build_audio_groups.py

# 4. build source-run context (lets QA episodes cross adjacent chunks of one stream)
python audio_prep/build_source_context_manifest.py
```

**Invariants:**
- Audio is normalized to **16 kHz mono mp3** — this is the contract NeMo and the ASR runner
  assume downstream.
- Stable IDs: audio files are `zxf_NNNN_<hash>`; groups are `group_XXXX`. These IDs flow all
  the way to dataset `metadata.audio_ids` and `metadata.group_id`.

---

## Stage 1 — Role-aware diarization (`nemo_diarization/`, CLI `zxf-diar`)

**Purpose:** find who-spoke-when, then map the two recurring speakers to `host` (张雪峰 →
`assistant`) and `caller` (连麦人 → `user`). This role mapping is what makes the eventual
dataset a real two-party dialogue rather than a speaker-blind transcript.

**Inputs:** the group mp3s from stage 0.
**Outputs:** `role_segments.jsonl` (per-segment role + timing) and `role_summary.json`
(per-session host pick + durations).
**Default streaming model:** `nvidia/diar_streaming_sortformer_4spk-v2.1`
(override `ZXF_STREAMING_MODEL`). Diarization config:
`nemo_diarization/conf/diar_infer_meeting.upstream.yaml` (override `ZXF_DIAR_CONFIG`).

`zxf-diar` subcommands: `env`, `manifest`, `run-stream`, `run-separate`, `run-cluster`,
`roles`, `full`, `resume-windowed`. The underlying scripts are `make_manifest.py`,
`run_sortformer_rttm.py`, `run_sortformer_separation.py`, `run_clustering_diarizer.py`,
`assign_host_caller.py`, `resume_sortformer_windowed.py`, plus the shell drivers
`run_full_host_caller.sh` / `resume_full_host_caller_windowed.sh`.

```bash
zxf-diar env                                   # show torch / nemo / cuda versions

# build a NeMo manifest for one group
zxf-diar manifest --group 1 [--limit N] [--max-duration-sec SEC]

# streaming SortFormer diarization (RTTM/segments) for a manifest
zxf-diar run-stream --manifest nemo_diarization/manifests/group_0001.jsonl [--limit N]
# alternatives: run-separate (SortFormer separation) / run-cluster (clustering diarizer)

# map speakers -> host/caller, write role_segments + role_summary
zxf-diar roles \
  --segments out/sortformer_stream_XXXX/segments.jsonl \
  --out out/role_segments.jsonl \
  --summary out/role_summary.json \
  [--host-speaker session_name=speaker_0]      # manual override when the auto host pick is wrong

# one-shot: stream-diarize then assign roles for a whole run
zxf-diar full [RUN_ID]
# resume a long windowed run from an index
zxf-diar resume-windowed [RUN_ID] [FROM_INDEX]
```

**Invariants:**
- The host is picked per session (longest-speaking recurring speaker) and becomes the
  `assistant`; everyone else collapses to `caller` → `user`. `assign_host_caller.py`
  labels segments `张雪峰` / `连麦人` and merges adjacent same-role turns
  (`--merge-gap`, default 0.6 s).
- `role_segments.jsonl` + `role_summary.json` are the only stage-1 outputs the rest of the
  pipeline reads (via `ZXF_ROLE_SEGMENTS` / `ZXF_ROLE_SUMMARY`). Diarization confidence here
  becomes `metadata.diarization_confidence` (= `sample_weight`) downstream.

---

## Stages 2–8 — ASR, cleaning, dataset build (`zxf_training_data/`, CLI `zxf-train-data`)

All of stages 2–8 are wrapped by `zxf_training_data/bin/zxf-train-data`. Subcommands:

```
manifest-status  role-list  role-progress  role-status  role-run  role-stop  role-tail
build-manifest   build-cleaning-jobs  llm-review  build-voice-jobs  voice-review
apply-corrections  build-clean-dataset  build-term-review-samples  build-term-jobs
term-review  apply-term-corrections  build-term-dataset  audit-episode-context
build-term-episode-jobs  term-episode-review  apply-term-episode-reviews
build-episode-jobs  episode-review  apply-episode-reviews  build-dataset
```

The LLM stages (`llm-review`, `term-review`, `episode-review`, `term-episode-review`) all
take `--max-jobs`, `--concurrency`, `--dry-run`, `--response-format-json`. **Always run an
LLM stage bounded first** (e.g. `--max-jobs 100`) before a full run.

### Stage 2 — Role-aware ASR

**Purpose:** re-run ASR on the role windows so each transcript line carries its role and a
fresh, role-scoped transcription.
**Inputs:** `role_segments.jsonl` + the group mp3s.
**Outputs:** `manifests/group_XXXX.jsonl` (windows), `transcripts/group_XXXX/...`,
`status/group_XXXX.done`.
**Key scripts:** `build_role_asr_manifest.py`, `run_role_asr.py`.

```bash
# build per-group windows from diarization (merge gaps, clamp window length)
zxf-train-data build-manifest --merge-gap 1.0 \
  --min-window-seconds 2 --max-window-seconds 60 --padding-seconds 0.3
zxf-train-data manifest-status

# run role ASR (background by group; --next N picks the next N pending groups)
zxf-train-data role-run --next 4 --batch-windows 6 --gpu-memory-utilization 0.92
zxf-train-data role-progress                      # global progress
zxf-train-data role-tail group_0001 -f            # follow one group
zxf-train-data role-stop group_0001
```

**Invariants:**
- Training text **must have `asr_source=role_reasr`** (`run_role_asr.py` stamps this).
  Old mixed-speaker ASR is banned as training text — `build-dataset` filters by allowed
  source.
- ASR serving reuses the same Qwen-ASR vLLM venv (`ZXF_ASR_PYTHON`) used elsewhere.

### Stage 3 — Role cleaning

**Purpose:** LLM review of suspicious role assignments, optional voice (speaker)
verification, then apply corrections; suspicious sessions quarantine by default.
**Inputs:** role-ASR transcripts.
**Outputs:** `cleaning/transcripts_cleaned/` (+ a `.quarantine.jsonl`).
**Key scripts:** `build_cleaning_jobs.py`, `run_llm_reviews.py`,
`build_voice_verification_jobs.py`, `run_voice_verification.py`, `apply_role_corrections.py`.

```bash
zxf-train-data build-cleaning-jobs --review-confidence 0.85 --review-ratio 2.0
zxf-train-data llm-review --max-jobs 100 --concurrency 4    # bounded first, then full
# optional speaker-verification cross-check (needs the NeMo venv: ZXF_NEMO_PYTHON)
zxf-train-data build-voice-jobs --max-anchors 256 --targets-per-role 4
zxf-train-data voice-review --max-jobs 100
zxf-train-data apply-corrections \
  --min-llm-confidence 0.8 --min-voice-confidence 0.75 \
  [--voice-results PATH] [--allow-unreviewed-keep]
```

**Invariant:** sessions the review can't confidently keep go to quarantine, not to the
dataset. `--allow-unreviewed-keep` is an explicit opt-out, not the default.

### Stage 4 — Conservative term correction

**Purpose:** fix 高考/院校/选科 domain homophones (e.g. 万金天空→完形填空, 普通皮→普通批)
without rewriting.
**Inputs:** role-cleaned transcripts.
**Outputs:** `cleaning/transcripts_term_corrected/`.
**Key scripts:** `build_term_review_samples.py`, `build_term_correction_jobs.py`,
`run_term_correction_reviews.py`, `apply_term_corrections.py`.

```bash
zxf-train-data build-term-review-samples --random-size 120 --targeted-size 180 --seed 4100
zxf-train-data build-term-jobs [--exclude-numeric-aliases] [--require-education-context]
zxf-train-data term-review --max-jobs 100 --concurrency 4
zxf-train-data apply-term-corrections \
  --min-confidence 0.85 --min-correction-confidence 0.85 \
  --max-change-ratio 0.18 --max-abs-char-delta 24
```

**Invariant (load-bearing):** corrections must be **exactly reproducible as `from -> to`
local replacements**. `apply_term_corrections.py` re-applies the listed replacements itself
and rejects any review whose `corrected_text` is not reproducible from its own `from/to`
list (general LLM rewrites are rejected by design). It also caps change ratio and absolute
char delta per record.

### Stage 5 — Episode building + LLM episode review

**Purpose:** assemble term-corrected turns into dialogue **episodes** (using source-run
context so a QA can span adjacent chunks of one livestream), then have the LLM gate each
episode and label it (`real_qa` / `monologue` / `ad_ops` / …).
**Inputs:** term-corrected transcripts + `source_context/`.
**Outputs:** `datasets_clean_terms/` (episodes + `all_messages.jsonl`), episode reviews in
`cleaning/`, and the gated `datasets_final_terms/` (kept) + `episode_quarantine.jsonl`.
**Key scripts:** `build_training_messages.py`, `audit_episode_context.py`,
`build_episode_review_jobs.py` (and the term-dataset variants), `apply_episode_reviews.py`.

```bash
# build episodes (run-level split key — see invariant) and the term dataset
zxf-train-data build-term-dataset
zxf-train-data audit-episode-context           # sanity-check episodes vs source-video context

# review episodes (term-corrected variant), then apply
zxf-train-data build-term-episode-jobs
zxf-train-data term-episode-review --max-jobs 100 --concurrency 10
zxf-train-data apply-term-episode-reviews --min-confidence 0.8 \
  --out-dir datasets_final_terms
```

**Invariants:**
- **Splits are cut at the livestream-session level**, not the audio-chunk level. The split
  key is `metadata.source_run_key` (fallback `session_name`), recorded as
  `metadata.split_key`. This is what guarantees **no leakage** across train/valid/test —
  cutting at chunk level had previously leaked the same livestream into both train and test.
- Episode review decisions are cached by `content_hash`; re-applying on the same text is a
  pure replay (this is what makes the [two-stage rebuild](#two-stage-reproducibility-rebuild_localsh)
  deterministic).

### Stage 6 — Final ASR semantic correction (on kept samples)

**Purpose:** one more LLM pass over the kept episodes to catch ASR homophones the term stage
missed, still as local replacements only.
**Inputs:** `datasets_final_terms/all_messages.jsonl`.
**Outputs:** `cleaning/final_asr_llm_reviews.jsonl` →
`datasets_final_terms_asr_corrected/`.
**Key scripts:** `build_final_asr_correction_jobs.py`, `run_final_asr_corrections.py`,
`apply_final_asr_corrections.py`.

```bash
python zxf_training_data/bin/build_final_asr_correction_jobs.py --root zxf_training_data
# run with the FAST (non-reasoning) model and corrections-only output:
LLM_MODEL="$LLM_MODEL_FAST" \
  python zxf_training_data/bin/run_final_asr_corrections.py --root zxf_training_data \
  --corrections-only --concurrency 4
python zxf_training_data/bin/apply_final_asr_corrections.py --root zxf_training_data \
  --messages datasets_final_terms/all_messages.jsonl \
  --reviews  cleaning/final_asr_llm_reviews.jsonl \
  --out-dir  datasets_final_terms_asr_corrected --keep-missing-review
```

**Invariants:**
- Use `LLM_MODEL_FAST` (a **non-reasoning** model) here. Reasoning models time out on the
  long full-episode prompts. Run `--corrections-only`: the model returns `from→to` ops only;
  ambiguous ops (non-unique `from`) are dropped and noted rather than guessed.
- The apply step **recomputes text locally from the ops** (it does not trust any
  `corrected_messages` blob), with a per-op confidence gate of **0.85** and
  `--max-ops` / `--max-change-ratio` guards. `metadata.final_asr_review.correction_count`
  is the count actually applied.

### Stage 7 — Ad-ops salvage

**Purpose:** recover 控场/互动 (livestream control & interaction) talk — the "soul" — from
the `ad_ops` quarantine by stripping only the pure selling/operation spans verbatim.
**Inputs:** `datasets_final_terms/episode_quarantine.jsonl` + the kept set (for dedup).
**Outputs:** `cleaning/adops_salvage.jsonl` → salvaged episodes merged into
`cleaning/merged_input_with_salvage.jsonl`.
**Key scripts:** `run_adops_salvage.py`, `apply_adops_salvage.py`.

```bash
python zxf_training_data/bin/run_adops_salvage.py --root zxf_training_data --concurrency 4
python zxf_training_data/bin/apply_adops_salvage.py --root zxf_training_data --keep-ads \
  --quarantine datasets_final_terms/episode_quarantine.jsonl \
  --salvage    cleaning/adops_salvage.jsonl \
  --kept       datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out-dir    cleaning/salvaged_episodes
```

**Invariants:**
- Salvage only **deletes verbatim spans** (the LLM quotes them; `str.replace`-style), never
  rewrites — wording/style/jokes are preserved.
- Policy: `--keep-ads` **keeps** selling talk (报链接 / 催单) and tags the whole row
  `register=livestream_selling` (selling is part of the persona). 控场/互动 talk is
  salvaged unconditionally. Filter/downweight by `register` for a pure-QA model.
- `--kept` enables text-fingerprint dedup of salvaged rows against the kept set, so salvage
  cannot re-introduce cross-split duplicates.

### Stage 8 — Dialogue segmentation + SFT views

**Purpose:** label dialogue structure (back-channels, elicited supplements, operation
asides), then build the three SFT views.
**Inputs:** the merged kept+salvage messages.
**Outputs:** `cleaning/dialog_segmentation.jsonl`, then three dataset dirs.
**Key scripts:** `run_dialog_segmentation.py`, then `build_merged_turn_sft.py`,
`build_uninterrupted_sft.py`, `build_turn_level_sft.py`.

```bash
python zxf_training_data/bin/run_dialog_segmentation.py --root zxf_training_data \
  --messages cleaning/merged_input_with_salvage.jsonl --concurrency 4
# RECOMMENDED view: segmentation-driven merged turns
python zxf_training_data/bin/build_merged_turn_sft.py --root zxf_training_data \
  --messages      cleaning/merged_input_with_salvage.jsonl \
  --segmentation  cleaning/dialog_segmentation.jsonl \
  --out-dir       datasets_final_terms_asr_corrected_merged_turn
# alternative views
python zxf_training_data/bin/build_uninterrupted_sft.py --root zxf_training_data \
  --messages datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out-dir  datasets_final_terms_asr_corrected_uninterrupted
python zxf_training_data/bin/build_turn_level_sft.py --root zxf_training_data \
  --messages datasets_final_terms_asr_corrected/all_messages.jsonl \
  --out-dir  datasets_final_terms_asr_corrected_turn_level
```

**Invariants:**
- **`merged_turn` is the recommended training view.** It merges fragmented assistant turns
  using the segmentation labels and is the set the training defaults target.
- The view builders fingerprint-dedup rows (QA rows are de-duped per parent group) so the
  no-leakage property survives the view expansion.

---

## Stage B — Deterministic expert homophone dictionary

**Purpose:** apply systematic, high-frequency ASR homophone fixes (阿婆婆→APP,
杨国旗→央国企, 负分/复分→赋分, …) as a **final deterministic pass on the BUILT datasets**.
**Inputs:** the built `datasets_*` dirs + `cleaning/homophone_dict_final.json` (the only
data file in `cleaning/` that is committed — it's expert config, not a data product).
**Outputs:** rewritten `all_messages.jsonl` in each dataset dir, plus a
`.pre_homophone.jsonl` backup and an audit log.
**Key script:** `apply_homophone_dict.py`.

```bash
python zxf_training_data/bin/apply_homophone_dict.py --root zxf_training_data --datasets \
  datasets_final_terms \
  datasets_final_terms_asr_corrected \
  datasets_final_terms_asr_corrected_merged_turn \
  datasets_final_terms_asr_corrected_uninterrupted \
  datasets_final_terms_asr_corrected_turn_level
```

The dictionary records per-term expert decisions: `confirmed_global` (unambiguous
replace-all), `context_dependent` (guarded, e.g. 燃油→南邮 only inside 燃油分), and
`do_not_change` (terms an earlier automated pass wrongly flagged — e.g. **十五五 is a real
five-year plan and is NEVER changed to 十四五**). The pass is reversible (backups) and
idempotent.

**Critical rule:** **never apply the dictionary at the transcript source.** Editing text
upstream changes every episode `content_hash` and cascade-invalidates every hash-keyed LLM
cache below it (episode review, segmentation, salvage, final-ASR) — mass re-review and data
loss. This was learned the hard way on 2026-06-13. Probabilistic LLM caches run on
**unedited** text; systematic deterministic fixes are Stage B.

---

## Two-stage reproducibility (`rebuild_local.sh`)

`zxf_training_data/rebuild_local.sh` rebuilds all the datasets in two clean stages with **0
LLM calls**:

- **Stage A — probabilistic pipeline on the ORIGINAL term-corrected transcripts:** build
  episodes and **replay the CACHED LLM results** (episode review / final-ASR correction /
  salvage decisions / salvage-ASR correction / dialog segmentation). Because the rebuild text
  is exactly what those caches were computed on, every `content_hash` matches → 0 cache
  misses, 0 data loss, byte-identical output.
- **Stage B — deterministic dictionary:** `apply_homophone_dict.py` as the final pass.

It writes to `*_rebuild` dirs and prints a verification of straddling-livestream count and
cross-split duplicate count (want `0 / 0`); promote `*_rebuild` to canonical names manually
once verified.

```bash
bash zxf_training_data/rebuild_local.sh
```

**Note for this public repo:** `rebuild_local.sh` needs the private data products and LLM
caches (`transcripts/` + `cleaning/*`), which are **not** in this repo. It is included as a
reference/illustration of the two-stage architecture, **not runnable from a fresh clone**.

---

## Training (`train/`)

**Purpose:** LoRA fine-tune a Qwen3.6-27B base on the chosen SFT view (the `merged_turn`
dataset is recommended).
**Inputs (on the GPU box):** a ROOT dir containing `train_style_lora.py` +
`smoke_style_lora.py`, plus `data/` (`train_messages.jsonl`, `valid_messages.jsonl`),
`models/` (the base model), `venv/`, `runs/`, `logs/`.
**Outputs:** a LoRA adapter under `runs/<RUN_NAME>/`, plus `smoke_generations.jsonl`.
**Key scripts:** `run_style_train.sh` (driver), `train_style_lora.py`, `smoke_style_lora.py`.

```bash
# defaults: LoRA r=32, alpha=64, lr 8e-5, 1 epoch, max_len 4096, batch 1 x grad-accum 16.
# ROOT defaults to the script's own dir; most knobs are env-overridable.
ROOT=/path/to/zxf_style_train \
  LORA_R=32 LORA_ALPHA=64 LEARNING_RATE=8e-5 EPOCHS=1.0 MAX_LENGTH=4096 \
  bash train/run_style_train.sh
```

`run_style_train.sh` runs `train_style_lora.py` then `smoke_style_lora.py` (a post-train
generation smoke test). Env overrides include `MODEL`, `MAX_LENGTH`, `LEARNING_RATE`,
`EPOCHS`, `BATCH_SIZE`, `GRAD_ACCUM`, `LORA_R`, `LORA_ALPHA`, `MONOLOGUE_KEEP_RATIO`,
`NO_4BIT`.

**Invariant:** **loss is computed only on the LAST assistant turn**; earlier turns are
masked to `-100` and serve as context. This avoids supervising the same long answer
repeatedly across exploded turn-level samples and keeps the loss on the final response.

---

## Dataset schema (one episode/sample per JSONL line)

OpenAI `messages` format. Top level: `id`, `type`, `split`, `messages[]`, `metadata{}`.
`messages` is a `system` turn then alternating `user`/`assistant` turns. Notable metadata:

- `source` (`role_reasr`), `content_hash`, `split_key`, **`source_run_key`** (the split key —
  splits are cut at livestream-session level so there is no leakage),
  `session_name`, `role_session_key`, `source_run_keys[]`, `group_id`, `audio_ids[]`,
  `spans_audio_files`, `start` / `end` / `duration`.
- `diarization_confidence`, `sample_weight` (= diarization confidence).
- `register` (`qa` | `livestream_selling`), `source_view`.
- `episode_review{decision,label,confidence,evidence}`, `episode_review_match{...}`,
  `final_asr_review{decision,confidence,job_id,model,proposed_corrections,correction_count}`.
- merged-turn lineage: `parent_episode_id`, `parent_type`, `parent_content_hash`,
  `merged_turn_index`, `user_messages_seen`.

Each split is a file: `train_messages.jsonl` / `valid_messages.jsonl` /
`test_messages.jsonl`. A schema-accurate **synthetic** example lives at
[`examples/sample_messages.jsonl`](../examples/sample_messages.jsonl) — use it; do not invent
field names.

---

## Dataset lineage — which view to use

```
datasets_final_terms                              base reviewed set (stage 5)
  -> datasets_final_terms_asr_corrected           + final ASR semantic correction (stage 6)
       |- ..._merged_turn      ★ RECOMMENDED training view (segmentation-driven merged turns)
       |- ..._uninterrupted     QA without interruptions
       |- ..._turn_level        one assistant turn per row
```

Each dataset dir has a `summary.json` with row counts — check it before and after any
rebuild. (The original run reported the structural checks — straddling livestreams, cross-split
duplicate rows, duplicate IDs — all at 0 on `merged_turn`; treat any specific counts as
"reported by the original run".)

---

## Data products glossary

Everything below is **generated** by the pipeline, **git-ignored** (see
[`.gitignore`](../.gitignore)), and **not shipped** in this repo. Don't hand-edit a data
product — change the producing script and rebuild.

| Path | What it holds | Produced by |
|---|---|---|
| `audio_prep/audio/`, `*.mp3` | extracted 16 kHz mono audio | stage 0 |
| `audio_prep/groups/` | ~10 h batch assignments + `audio_durations.tsv` | stage 0 |
| `source_context/` | source-run context (`source_files.jsonl`) for cross-chunk episodes | stage 0 |
| `nemo_diarization/out/` | diarization runs; `role_segments.jsonl`, `role_summary.json` | stage 1 |
| `manifests/` | role-ASR window manifests (`group_XXXX.jsonl`) + `summary.json` | stage 2 |
| `transcripts/` | role-ASR transcripts per group | stage 2 |
| `status/`, `batches/`, `*.pid`, `*.done`, `*.nohup.log` | run-progress markers / background-job bookkeeping | stage 2 |
| `cleaning/` | all intermediate review jobs/results, quarantines, salvage, segmentation, corrected transcripts | stages 3–8 |
| `datasets_clean_terms/` | term-corrected episodes + `all_messages.jsonl` | stage 5 |
| `datasets_final_terms*/` | reviewed/corrected datasets and SFT views (each with `summary.json`) | stages 5–8 + Stage B |
| `runs/`, adapters, `*.safetensors` / `*.gguf` / `*.nemo` | model weights / LoRA checkpoints | training |

The one exception in `cleaning/` is `cleaning/homophone_dict_final.json` — that is
**committed** because it is expert config (the human-verified dictionary), not a data
product.

The cleaned dataset produced by this pipeline is published at
<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>.

---

## Responsible use

This pipeline clones the speaking style of a real, identifiable public figure. If you use
it, you are responsible for the legal and ethical basis of doing so: personality/publicity
rights and name & likeness, consent for and licensing of the source material, the source
platform's terms, and **clear disclosure that any generated output is AI-generated/
synthetic**. Style cloning of a real person without a proper basis can be unlawful and
harmful — treat that as a hard requirement, not a footnote.

## See also

- [README](../README.md) — project overview, lineage, quality notes.
- [.env.example](../.env.example) — authoritative list of config env vars.
- [examples/sample_messages.jsonl](../examples/sample_messages.jsonl) — schema-accurate synthetic sample.
