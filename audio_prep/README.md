# Stage 0 — Audio Preparation

This stage turns raw source videos (Zhang Xuefeng / 张雪峰 livestream and call-in
recordings) into clean, batch-able audio that the rest of the pipeline can consume.
It does four things, in order:

1. **Deduplicate** source videos by size + content hash, so the same stream is not
   processed twice.
2. **Extract audio** — transcode each video to a 16 kHz mono `.mp3` with `ffmpeg`.
3. **Group** the extracted MP3s into roughly 10-hour batches, each an independent ASR
   unit.
4. **Build source-run context** — reconstruct which MP3s are adjacent chunks of the
   *same* original livestream, so later QA episodes can span chunk boundaries.

The output of this stage feeds [Stage 1 — diarization](../nemo_diarization/README.md).

## Prerequisites

- **`ffmpeg` and `ffprobe`** must be installed and on `PATH`. `extract_audio.py` calls
  `ffmpeg` to transcode and `ffprobe` to validate every output; `build_audio_groups.py`
  uses `ffprobe` to measure durations. Verify with:

  ```bash
  ffmpeg -version && ffprobe -version
  ```

- Python 3 (standard library only for this stage; no extra pip deps).

## Outputs are data products (gitignored)

Everything this stage writes — `audio/`, `groups/`, `source_context/`, plus the
`*.tsv` manifests, `events.jsonl`, and `logs/` — is a **data product** and is excluded
by the repo `.gitignore`. This repository is code/config/docs only; it ships **no
audio, no transcripts, no datasets**. The cleaned dataset that this whole pipeline
produces is published separately on Hugging Face:
<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>.

Do not hand-edit generated artifacts; change the producing script and rebuild.

## Configuration

| Env var             | Used by                              | Default                          | Purpose                                            |
| ------------------- | ------------------------------------ | -------------------------------- | -------------------------------------------------- |
| `ZXF_DEDUP_DIR`     | `verify_backup_duplicates.py` / `.sh`| `.` (current dir)                | Directory holding the dedup input/output `.tsv`s   |
| `ZXF_AUDIO_ROOT`    | `build_audio_groups.py`, `build_source_context_manifest.py` | the `audio_prep/` dir itself | Root where `audio_manifest.tsv`, `groups/`, `source_context/` live |
| `GROUP_TARGET_HOURS`| `build_audio_groups.py`              | `10`                             | Target hours per ASR batch                         |
| `GROUP_MAX_HOURS`   | `build_audio_groups.py`              | `12`                             | Hard cap before a new batch is started             |

All paths have repo-relative defaults; see the root [`.env.example`](../.env.example)
for the authoritative env-var list.

---

## 0.1 — Deduplicate source videos

`verify_backup_duplicates.py` (and the equivalent shell version
`verify_backup_duplicates.sh`) confirm which "backup" videos are byte-identical copies
of "non-backup" originals, so duplicates are not ASR'd twice. The check is two-pass:
first match on file **size**, then verify the size matches with a full **SHA-256** of
each candidate.

It reads/writes a set of TSVs inside `ZXF_DEDUP_DIR`:

| File                                                 | Role     |
| ---------------------------------------------------- | -------- |
| `zhang_xuefeng_backup_duplicates_by_size.tsv`        | input — backup videos as `size<TAB>path` |
| `zhang_xuefeng_nonbackup_video_manifest.tsv`         | input — candidate originals as `size<TAB>path` |
| `zhang_xuefeng_nonbackup_same_size_candidates.tsv`   | output — originals whose size matches a backup |
| `zhang_xuefeng_backup_duplicate_hashes.tsv`          | output — `sha256<TAB>size<TAB>path` for backups |
| `zhang_xuefeng_nonbackup_same_size_hashes.tsv`       | output — `sha256<TAB>size<TAB>path` for candidates |
| `zhang_xuefeng_verified_backup_duplicates.tsv`       | output — backups confirmed `MATCH` to an original |

```bash
export ZXF_DEDUP_DIR=/path/to/dedup_tsvs
python3 verify_backup_duplicates.py
# or the shell equivalent
ZXF_DEDUP_DIR=/path/to/dedup_tsvs ./verify_backup_duplicates.sh
```

The Python script prints a running progress line per hashed file and a final
`verified=… bytes=… gib=…` summary of how much duplicate data was confirmed. Use the
de-duplicated set of originals as the input to audio extraction.

> Note: the shell variant uses `sha256sum`, which is GNU/Linux. On macOS use the Python
> version, or install coreutils. This stage normally runs on the Linux audio/ASR
> server.

---

## 0.2 — Extract audio (`extract_audio.py`)

Transcodes each source video to a **16 kHz, mono, 64 kbps MP3** — the format the ASR
stage expects. It runs `ffmpeg` with `-vn -ac 1 -ar 16000 -b:a 64k -f mp3`, writes to a
temp file first, then validates the result with `ffprobe` before promoting it.

```bash
python3 extract_audio.py \
  --manifest /path/to/video_manifest.tsv \
  --out-dir  /path/to/audio_prep \
  --workers 3            # parallel ffmpeg jobs (default 3)
  # --overwrite          # re-transcode even if a valid MP3 already exists
```

**Input manifest** (`--manifest`): tab-separated, one row per video, `size<TAB>path`.
Non-video extensions are skipped (recognized: `.mp4 .mov .mkv .avi .flv .m4v .ts .wmv
.webm`). Each surviving row gets a stable id `zxf_{index:04d}_{sha1(path)[:12]}` — the
same `zxf_XXXX_*` id convention used throughout the pipeline.

**Outputs** under `--out-dir`:

- `audio/zxf_XXXX_*.mp3` — the extracted audio.
- `logs/zxf_XXXX_*.ffmpeg.log` — per-file ffmpeg log.
- `audio_manifest.tsv` — the master table written atomically up front, with header
  `id  index  src_size  src_path  mp3_path`. This is the file later stages consume.
- `events.jsonl` — an append-only event log; each line is a JSON record with a `ts` and
  a `status` of `batch_started`, `started`, `done`, `skipped_existing`, `error`,
  `invalid_output`, or `batch_finished` (the final record carries the per-status
  counts). On success a `done` record also records `dst_size` and `elapsed_sec`.

Re-running is safe and incremental: without `--overwrite`, any destination MP3 that
already passes `ffprobe` validation is recorded as `skipped_existing` and not
re-transcoded.

---

## 0.3 — Group into ~10-hour batches (`build_audio_groups.py`)

Reads `audio_manifest.tsv` from `ZXF_AUDIO_ROOT`, measures each MP3's duration with
`ffprobe` (cached in `groups/audio_durations.tsv`), and packs files **in `index`
order** into batches that target `GROUP_TARGET_HOURS` and never exceed
`GROUP_MAX_HOURS`. Each batch becomes an independent ASR unit.

```bash
export ZXF_AUDIO_ROOT=/path/to/audio_prep
# optional: tune batch sizing
export GROUP_TARGET_HOURS=10 GROUP_MAX_HOURS=12
python3 build_audio_groups.py
```

**Outputs** under `groups/`:

- `audio_durations.tsv` — `id  duration_sec` duration cache (re-used on later runs).
- `manifests/group_XXXX.tsv` — one manifest per batch (`group_id  id  index
  duration_sec  mp3_size  mp3_path  src_size  src_path`).
- `groups.tsv` — the master queue of all batches.
- `groups.json` — machine-readable summary (target/max hours, total files, total hours,
  per-group stats).
- `status/` — convention dir for `group_XXXX.done` markers (write one only after a
  batch's ASR is complete and validated; resume from the first batch without a marker).
- `groups/README.md` — generated batch-queue notes.

The batch / `group_XXXX` ids produced here are what Stage 1 diarization iterates over.

---

## 0.4 — Build source-run context (`build_source_context_manifest.py`)

Source videos are often a single livestream sliced into many sequential files
(`..._2024-01-01_120000_0001`, `_0002`, …). This script reconstructs those **source
runs** so that later QA episodes can span adjacent chunks of the *same* stream instead
of being cut off at an arbitrary file boundary. It also recovers the time axis (each
file's offset within its run) used downstream for cross-chunk context.

It infers a `source_run_key` from each file's name using a small set of filename
patterns (Douyin date/time + sequence, short date/time, generic trailing sequence, a
manual `YYYYMMDD-NN-` form, and a single-file fallback), then orders files within a run
by sequence number.

```bash
export ZXF_AUDIO_ROOT=/path/to/audio_prep
python3 build_source_context_manifest.py \
  --manifest  audio_manifest.tsv            # default: $ZXF_AUDIO_ROOT/audio_manifest.tsv
  --durations groups/audio_durations.tsv    # default: $ZXF_AUDIO_ROOT/groups/audio_durations.tsv
  --out-dir   source_context                # default: $ZXF_AUDIO_ROOT/source_context
```

**Outputs** under `source_context/`:

- `source_files.jsonl` — every file enriched with its run key, position within the run,
  start/end offset in seconds, and previous/next file ids.
- `source_runs.jsonl` — one row per reconstructed run (file count, total duration,
  first/last file).
- `source_adjacency_edges.jsonl` — prev→next adjacency edges between chunks of the same
  run.
- `summary.json` — counts: total files, multi-file vs single-file runs, adjacency edge
  count, total/multi-file hours, and a breakdown of the filename-pattern kinds matched.

`source_files.jsonl` is the file later stages read via `ZXF_SOURCE_CONTEXT`; the
`source_run_key` it assigns is also the **split key** used at dataset-build time, so
train/valid/test are cut at the livestream-session level and there is no leakage across
splits.

---

## Next stage

With `audio/`, `groups/`, and `source_context/` in place, continue to
[Stage 1 — NeMo diarization](../nemo_diarization/README.md), which maps the two
recurring speakers to `host` (→ `assistant`) and `caller` (→ `user`).
