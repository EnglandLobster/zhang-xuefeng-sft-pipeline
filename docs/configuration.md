# Configuration reference

Every runtime knob the pipeline reads, grouped by stage. **All paths have
repo-relative defaults**, so a fresh clone runs without editing any code — you
only need to set the LLM credentials for the LLM stages. Secrets and the
LLM-stage variables belong in a `.env` file at the repo root (copy
[`.env.example`](../.env.example)); everything else can be exported in your
shell or left at its default.

> Authoritative source: this table is generated from the actual `os.environ` /
> `${VAR}` reads in the scripts. If a variable is not listed here, no script
> reads it.

## LLM stages (cleaning / review — stages 3–7)

The review/segmentation/salvage/final-ASR scripts call an OpenAI-compatible
`/chat/completions` endpoint.

| Variable | Read by | Default | Notes |
|---|---|---|---|
| `LLM_BASE_URL` | all LLM-stage scripts | — (required) | API base, must expose `/chat/completions`. |
| `LLM_API_KEY` | all LLM-stage scripts | — (required) | Bearer token. `OPENAI_API_KEY` is accepted as a fallback. |
| `LLM_MODEL` | all LLM-stage scripts | — (required) | Model id; also overridable per run via `--model`. |
| `LLM_CONCURRENCY` | review/segmentation runners | `--concurrency` value | Max in-flight requests. |
| `LLM_RESPONSE_FORMAT_JSON` | review/segmentation runners | `1` | Send `response_format=json_object` when supported (`0`/`1`). |

**Operator-convenience variables** — present in `.env.example` for humans but
**not auto-read** by any script: `LLM_PROVIDER` (label only),
`LLM_RESPONSES_URL` (unused placeholder), `LLM_MODEL_FAST` (the fast/non-reasoning
model you pass via `--model` to the final ASR-correction stage; reasoning models
time out on long full-episode prompts).

## Path & model overrides

| Variable | Read by | Default |
|---|---|---|
| `ZXF_DATA_ROOT` | `zxf_training_data/bin/*` + `zxf-train-data` | the `zxf_training_data/` dir |
| `ZXF_NEMO_ROOT` | `nemo_diarization/bin/*` | the `nemo_diarization/` dir |
| `ZXF_NEMO_OUT` | `build_role_asr_manifest.py` | `nemo_diarization/out/` |
| `ZXF_ROLE_SEGMENTS` | `build_role_asr_manifest.py` | `$ZXF_NEMO_OUT/role_segments.jsonl` |
| `ZXF_ROLE_SUMMARY` | `build_role_asr_manifest.py` | `$ZXF_NEMO_OUT/role_summary.json` |
| `ZXF_AUDIO_ROOT` | `audio_prep/*`, `make_manifest.py` | the `audio_prep/` dir |
| `ZXF_SOURCE_CONTEXT` | `audit_episode_context.py` | `audio_prep/source_context/source_files.jsonl` |
| `HF_HOME` | NeMo + ASR + serving | `~/.cache/huggingface` (or repo `model_cache/`) |
| `ZXF_MODEL_CACHE` | NeMo runners | used if `HF_HOME` unset |
| `ZXF_STREAMING_MODEL` | `run_sortformer_rttm.py`, `resume_sortformer_windowed.py` | `nvidia/diar_streaming_sortformer_4spk-v2.1` |
| `ZXF_DIAR_CONFIG` | `run_clustering_diarizer.py` | `nemo_diarization/conf/diar_infer_meeting.upstream.yaml` |
| `ZXF_DEDUP_DIR` | `verify_backup_duplicates.py/.sh` | `.` |
| `ZXF_ASR_PYTHON` | `zxf-train-data` | `sys.executable` |
| `ZXF_NEMO_PYTHON` | `zxf-train-data`, `zxf-diar`, diar `*.sh` | `sys.executable` / `python3` |

## Stage 0 — audio prep (`audio_prep/`)

| Variable | Read by | Default |
|---|---|---|
| `GROUP_TARGET_HOURS` | `build_audio_groups.py` | `10` |
| `GROUP_MAX_HOURS` | `build_audio_groups.py` | `12` |

`extract_audio.py` takes CLI args only (`--manifest`, `--out-dir`, `--workers`,
`--overwrite`). `ffmpeg`/`ffprobe` must be on `PATH`.

## Stage 2 — role-aware ASR (`zxf_training_data/`)

| Variable | Read by | Default |
|---|---|---|
| `MAX_WINDOWS` / `BATCH_WINDOWS` | role-ASR runner | per-run / CLI |
| `MAX_NEW_TOKENS` | role-ASR runner | model default |
| `QWEN_ASR_MODEL` | role-ASR runner | configured ASR model |
| `VLLM_DTYPE`, `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_MODEL_LEN`, `VLLM_MAX_NUM_SEQS` | role-ASR runner (vLLM ASR) | vLLM defaults |

## Serving (`serving/vllm/start.sh`)

`MODEL_REPO`, `TOKENIZER_REPO`, `HF_CONFIG_PATH`, `SERVED_MODEL_NAME`, `HOST`
(`127.0.0.1`), `PORT` (`8000`), `MAX_MODEL_LEN` (`4096`),
`GPU_MEMORY_UTILIZATION` (`0.94`), `VLLM_VENV` (`./.venv`), `HF_HOME`,
`VLLM_WORKER_MULTIPROC_METHOD` (`spawn`). See [serving/README.md](../serving/README.md).

## Training (`train/run_style_train.sh`)

`ROOT` (script dir), `MODEL`, `RUN_NAME`, `MAX_LENGTH` (`4096`),
`MONOLOGUE_KEEP_RATIO` (`1.0`), `LEARNING_RATE` (`8e-5`), `EPOCHS` (`1.0`),
`BATCH_SIZE` (`1`), `GRAD_ACCUM` (`16`), `EVAL_STEPS` (`100`), `SAVE_STEPS`
(`100`), `LORA_R` (`32`), `LORA_ALPHA` (`64`), `NO_4BIT` (`1`),
`PYTORCH_CUDA_ALLOC_CONF`. See [train/README.md](../train/README.md).
