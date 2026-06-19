# Stage 1 — NeMo speaker diarization + host/caller role mapping

This module turns the grouped audio from [Stage 0 (`../audio_prep/`)](../audio_prep/)
into **role-labelled speech segments**: it answers *who spoke when*, then maps the two
recurring speakers of each recording to **host (张雪峰)** and **caller (连麦人)**. The
output (`role_segments.jsonl` + `role_summary.json`) is the windowing layer that
[Stage 2 (`../zxf_training_data/`)](../zxf_training_data/) re-runs ASR on — so that the
host's turns become `assistant` messages and the caller's turns become `user` messages.

Diarization here is deliberately **separate from ASR**. NeMo answers only the speaker
question; transcription happens later, on the role windows. Keeping the two stages apart
is what lets the pipeline guarantee that all training text carries
`asr_source=role_reasr` (old mixed-speaker ASR is banned as training text).

> This is GPU server code. It runs NVIDIA NeMo / NeMo Curator and needs a CUDA GPU plus
> `ffmpeg`/`ffprobe`. None of the source audio, manifests, or model weights are shipped
> in this repo — only the code and config.

---

## What it produces

```
nemo_diarization/
  out/<run_id>/
    sortformer_stream/
      segments.jsonl        # raw diarization: one speaker turn per line
      rttm/<session>.rttm   # standard RTTM (windowed runs only)
    role_segments.jsonl     # ★ host/caller-labelled, merged turns  → Stage 2
    role_summary.json       # ★ per-session host pick + durations    → Stage 2
```

`role_segments.jsonl` lines look like (synthetic):

```json
{"session_name": "zxf_0001_<hash>", "group_id": "group_0001", "id": "zxf_0001_<hash>",
 "index": 0, "audio_filepath": ".../zxf_0001_<hash>.mp3",
 "role": "host", "role_name": "张雪峰", "speakers": ["speaker_0"],
 "start": 12.34, "end": 41.02, "duration": 28.68, "role_source": "dominant_speaker"}
```

`role_summary.json` is keyed by session and records the host pick, per-speaker speech
durations, the host-to-second-speaker duration ratio, and whether the role assignment
came from the automatic `dominant_speaker` heuristic or a `manual_override`.

---

## How the role mapping works

1. **Diarize** each recording with SortFormer (streaming) or the clustering fallback,
   producing anonymous speaker labels (`speaker_0`, `speaker_1`, …) with start/end times.
2. **Assign roles** (`assign_host_caller.py`): for each session, sum total speech time
   per speaker; the **dominant (most-talking) speaker becomes `host`**, every other
   speaker becomes `caller`. This holds for the ZXF corpus because the streamer carries
   the conversation. If a session is mislabelled on inspection, override the host with
   `--host-speaker session=speaker_id`.
3. **Merge** adjacent same-role turns separated by less than `--merge-gap` seconds
   (default `0.6`) into single role turns, so the downstream ASR re-run sees coherent
   windows instead of fragments.

`role` is `host`/`caller`; `role_name` is `张雪峰`/`连麦人`. The role mapping is a pure
post-process over the diarization JSONL — no audio or GPU is touched — so you can re-run
it cheaply with different overrides or merge gaps.

---

## Models

| Path | Default | Override | Used by |
| --- | --- | --- | --- |
| Streaming SortFormer | `nvidia/diar_streaming_sortformer_4spk-v2.1` | `ZXF_STREAMING_MODEL` | `run-stream`, `resume-windowed` |
| Offline SortFormer (speaker separation) | `nvidia/diar_sortformer_4spk-v1` | `--model-path` | `run-separate` |
| Clustering fallback (VAD + TitaNet + clustering) | [`conf/diar_infer_meeting.upstream.yaml`](conf/diar_infer_meeting.upstream.yaml) | `ZXF_DIAR_CONFIG` / `--config` | `run-cluster` |

The **streaming SortFormer** path is the default and produces both `segments.jsonl` and
RTTM. The **clustering** path is the upstream NeMo meeting recipe (VAD `marblenet` →
`titanet_large` embeddings → spectral clustering, tuned for 3–5 speakers); use it as a
sanity-check / fallback when SortFormer output looks wrong. Models are downloaded to the
Hugging Face cache (see env vars below) on first use.

---

## Environment

Create an isolated NeMo virtualenv (separate from the ASR/LLM venvs) and install the
diarization stack. The authoritative, fully pinned list is
[`../requirements/diarization.full.txt`](../requirements/diarization.full.txt); the core
packages are:

```bash
python3 -m venv nemo-diarization-venv
source nemo-diarization-venv/bin/activate
pip install \
  "nemo-curator[audio_cuda12]" \
  nemo-toolkit \
  torch torchaudio \
  transformers
# or, to reproduce the original run exactly:
pip install -r requirements/diarization.full.txt
```

Point the CLI at this venv and your model cache via env vars (all have repo-relative
defaults, so a fresh clone runs without editing code):

| Env var | Meaning | Default |
| --- | --- | --- |
| `ZXF_NEMO_ROOT` | This module's root | the `nemo_diarization/` dir |
| `ZXF_NEMO_PYTHON` | Python interpreter to run the stage scripts | `python3` |
| `HF_HOME` / `ZXF_MODEL_CACHE` | Model download/cache dir | `nemo_diarization/model_cache/huggingface` |
| `ZXF_AUDIO_ROOT` | Stage 0 audio + group TSVs | the `audio_prep/` dir |
| `ZXF_STREAMING_MODEL` | Streaming SortFormer model id | `nvidia/diar_streaming_sortformer_4spk-v2.1` |
| `ZXF_DIAR_CONFIG` | Clustering YAML | [`conf/diar_infer_meeting.upstream.yaml`](conf/diar_infer_meeting.upstream.yaml) |

Verify the install:

```bash
zxf-diar env
# prints torch / torchaudio / nemo-curator / nemo-toolkit / transformers versions
# and torch_cuda / cuda.is_available()
```

> **GPU contention:** do not run diarization while a GPU-resident ASR or LLM server is
> using the same card — diarization can saturate GPU memory on its own. Pause the other
> job first, or run on a separate device.

---

## CLI — `zxf-diar`

The single entry point is [`bin/zxf-diar`](bin/zxf-diar) (a thin bash dispatcher; add
`bin/` to `PATH` or call it by path). Every subcommand forwards extra flags to the
underlying Python script.

```
usage: zxf-diar <command> [args]

commands:
  env
  manifest --group N [--limit N] [--max-duration-sec SEC]
  run-stream --manifest PATH [--limit N]
  run-separate --manifest PATH [--limit N]
  run-cluster --manifest PATH
  roles --segments PATH --out PATH
  full [RUN_ID]
  resume-windowed [RUN_ID] [FROM_INDEX]
```

### `env` — sanity check

```bash
zxf-diar env
```

Prints installed versions and whether CUDA is visible. Run this first on a new box.

### `manifest` — build a NeMo JSONL manifest

Reads the Stage 0 group TSVs (`audio_prep/groups/manifests/group_XXXX.tsv`) and emits a
NeMo inference manifest (`audio_filepath`, `duration`, `session_name`, `group_id`, …).

```bash
# small pilot: first 2 files of group 1
zxf-diar manifest --group 1 --limit 2

# whole corpus (used by `full`)
zxf-diar manifest --all --out nemo_diarization/manifests/all.jsonl

# cap by duration (e.g. only files <= 1h) and set an oracle speaker count
zxf-diar manifest --group 1 --max-duration-sec 3600 --num-speakers 2
```

Flags: `--group N | --all`, `--limit N` (0 = no limit), `--max-duration-sec SEC`,
`--num-speakers N` (0 = unknown), `--out PATH` (defaults to
`nemo_diarization/manifests/<group>.jsonl`). It prints the file count and total hours.

### `run-stream` — streaming SortFormer (the default diarizer)

```bash
# always start with --limit 1 and inspect the output by hand
zxf-diar run-stream --manifest nemo_diarization/manifests/group_0001.jsonl --limit 1
```

Writes to a timestamped `out/sortformer_stream_<ts>/` dir: `segments.jsonl` (one speaker
turn per line) and per-session RTTM under `rttm/`. Extra flags pass through to
[`run_sortformer_rttm.py`](bin/run_sortformer_rttm.py): `--model-path`, `--cache-dir`,
`--chunk-len` (default `340`), `--inference-batch-size` (default `1`).

### `run-separate` — offline Curator speaker separation

NeMo Curator's `SpeakerSeparationStage` (offline `diar_sortformer_4spk-v1`). Emits
`speaker_segments.jsonl` with one segment per speaker.

```bash
zxf-diar run-separate --manifest nemo_diarization/manifests/group_0001.jsonl --limit 1
```

Pass-through flags ([`run_sortformer_separation.py`](bin/run_sortformer_separation.py)):
`--exclude-overlaps/--no-exclude-overlaps` (default exclude), `--min-duration` (`0.8`),
`--gap-threshold` (`0.1`), `--buffer-time` (`0.5`).

### `run-cluster` — clustering fallback

Runs the upstream NeMo `ClusteringDiarizer` with the meeting YAML. Use when SortFormer
output is suspect.

```bash
zxf-diar run-cluster --manifest nemo_diarization/manifests/group_0001.jsonl
```

Pass-through flags ([`run_clustering_diarizer.py`](bin/run_clustering_diarizer.py)):
`--config PATH` (defaults to `ZXF_DIAR_CONFIG`), `--max-num-speakers` (`8`),
`--device cuda:0|cpu`.

### `roles` — map speakers to host/caller

```bash
zxf-diar roles \
  --segments out/sortformer_stream_<ts>/segments.jsonl \
  --out out/<run_id>/role_segments.jsonl \
  --summary out/<run_id>/role_summary.json
```

By default the dominant speaker per session becomes `host`. Override a specific session
after manual inspection (repeatable):

```bash
zxf-diar roles \
  --segments out/<run_id>/sortformer_stream/segments.jsonl \
  --out out/<run_id>/role_segments.jsonl \
  --host-speaker zxf_0001_<hash>=speaker_1 \
  --merge-gap 0.6
```

Flags ([`assign_host_caller.py`](bin/assign_host_caller.py)): `--segments` (required),
`--out` (required), `--summary` (defaults to `role_summary.json` next to `--out`),
`--host-speaker session=speaker` (append, repeatable), `--merge-gap SEC` (default `0.6`).

### `full` — end-to-end whole-corpus run

```bash
zxf-diar full                 # auto run id: full_<timestamp>
zxf-diar full my_run_2026     # explicit RUN_ID
```

[`run_full_host_caller.sh`](bin/run_full_host_caller.sh) chains the three steps:
build `manifests/all.jsonl` (`manifest --all`) → streaming SortFormer over the whole
corpus → `roles`. Final artifacts land in `out/<RUN_ID>/role_segments.jsonl` and
`out/<RUN_ID>/role_summary.json`.

### `resume-windowed` — resume long-audio runs

Long livestream files can OOM the streaming model. `resume-windowed` re-attacks an
existing run by **chunking each recording into windows** (default 30 min, splitting in
half on CUDA OOM down to a 5 min floor), skips sessions already present in
`segments.jsonl`, then re-runs `roles`.

```bash
# resume run "my_run_2026", picking up from manifest index 0
zxf-diar resume-windowed my_run_2026 0
```

Args: `[RUN_ID] [FROM_INDEX]`. The windowing driver
([`resume_sortformer_windowed.py`](bin/resume_sortformer_windowed.py), invoked by
[`resume_full_host_caller_windowed.sh`](bin/resume_full_host_caller_windowed.sh)) also
takes `--window-sec` (`1800`), `--min-window-sec` (`300`), and `--min-tail-window-sec`
(`1.0`); it uses `ffmpeg` to cut 16 kHz mono windows and `ffprobe` to validate them.

---

## Typical operating sequence

```bash
# 0. verify the box
zxf-diar env

# 1. tiny pilot: 1 file, eyeball the RTTM / segments
zxf-diar manifest --group 1 --limit 1
zxf-diar run-stream --manifest nemo_diarization/manifests/group_0001.jsonl --limit 1
zxf-diar roles \
  --segments out/sortformer_stream_<ts>/segments.jsonl \
  --out /tmp/pilot_role_segments.jsonl

# 2. full corpus once the pilot looks right
zxf-diar full corpus_v1

# 3. if long files OOM'd, resume with windowing
zxf-diar resume-windowed corpus_v1 0
```

Then point Stage 2 at the role outputs (via `ZXF_ROLE_SEGMENTS` / `ZXF_ROLE_SUMMARY` in
`.env`, or by copying `out/<RUN_ID>/role_segments.jsonl` and `role_summary.json` to where
[`../zxf_training_data/`](../zxf_training_data/) expects them).

---

## Notes

- Always start with `--limit 1` and inspect `segments.jsonl` / RTTM before a full run.
- `roles` is cheap and idempotent — re-run it freely to retune `--merge-gap` or apply
  `--host-speaker` overrides without re-diarizing.
- The clustering YAML is the upstream NeMo meeting recipe, tuned for 3–5 speakers; the
  ZXF call-in format (host + one caller) sits at the low end of that range, which is why
  SortFormer is the default and clustering is the fallback.
