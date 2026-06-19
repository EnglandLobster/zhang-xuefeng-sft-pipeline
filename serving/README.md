# Self-hosted LLM serving (optional)

This directory holds **optional** infrastructure for serving the LLM "judge" that the
cleaning / review stages of the pipeline call. It is an alternative to using a hosted,
OpenAI-compatible API (e.g. Volcengine Ark). **You do not need anything in here if you
already have a hosted endpoint** — just point `.env` at that provider and skip this page.

## Why an LLM endpoint at all

Several stages in [`../zxf_training_data/`](../zxf_training_data/) delegate judgment to a
chat model over an **OpenAI-compatible `/chat/completions`** API:

- **Stage 3** role cleaning (`run_llm_reviews.py`)
- **Stage 4** conservative 高考/院校/选科 term correction (`run_term_correction_reviews.py`)
- **Stage 5** episode review (`run_llm_reviews.py`, via the `episode-review` subcommand; `apply_episode_reviews.py` then replays the cached decisions deterministically)
- **Stage 6** final ASR semantic correction (`run_final_asr_corrections.py`)
- **Stage 7** ad-ops / 控场 salvage (`run_adops_salvage.py`)
- **Stage 8** dialogue segmentation (`run_dialog_segmentation.py`)

All of these read three environment variables (typically from a `.env` at the repo root):

| Variable | Meaning |
| --- | --- |
| `LLM_BASE_URL` | Base URL exposing `/chat/completions` (e.g. `http://127.0.0.1:8000/v1`) |
| `LLM_API_KEY` | API key / token (any non-empty string for a local server with no auth) |
| `LLM_MODEL` | Model id used for reviews / segmentation / salvage |
| `LLM_MODEL_FAST` | Faster, **non-reasoning** model id for the high-volume final-ASR stage (reasoning models time out on long full-episode prompts) |

See [`../.env.example`](../.env.example) for the authoritative list. Because the contract
is just "OpenAI-compatible chat completions," you can satisfy it with a hosted API **or**
with a local server you run yourself — that is what the two subdirectories below provide.

> Note: the model here is the **reviewer / judge** for data cleaning, not the model you
> fine-tune. LoRA training of the persona base model lives in [`../train/`](../train/).

---

## `vllm/` — vLLM OpenAI-compatible server

[`vllm/`](vllm/) serves **Qwen3.6-27B GGUF (Q4_K_M)** through vLLM's OpenAI-compatible
server. The Q4_K_M quant is ~16 GB on disk and fits a single ~20 GB GPU; the official
BF16/FP8 checkpoints do not. The startup script pairs the GGUF weights with the official
`Qwen/Qwen3.6-27B` tokenizer and HF config so chat templating and tokenization stay correct.

### Prerequisites

- A single GPU with ~20 GB of VRAM.
- A Python virtualenv with `vllm` installed, referenced by `VLLM_VENV` (defaults to
  `vllm/.venv`).
- The GGUF weights pre-downloaded into the Hugging Face cache (`HF_HOME`) so startup does
  not have to fetch the large file. You can pull `unsloth/Qwen3.6-27B-GGUF:Q4_K_M` from
  Hugging Face or ModelScope and seed it into the cache.

### Start / test / stop

```bash
serving/vllm/start.sh    # launch vLLM in the background, write vllm.pid + logs/vllm.log
serving/vllm/test.sh     # send a sample /v1/chat/completions request via curl
serving/vllm/stop.sh     # kill the process recorded in vllm.pid
```

`start.sh` runs `vllm serve` detached (`nohup ... &`), records the PID in
`vllm/vllm.pid`, and logs to `vllm/logs/vllm.log`. It is idempotent: if a live PID is
already recorded it exits without starting a second instance. On success it prints the
endpoint, e.g.:

```text
Endpoint: http://127.0.0.1:8000/v1
```

The default **served model name** is `qwen3.6-27b` — that is the value you pass as the
`model` field (and as `LLM_MODEL`). `test.sh` simply POSTs a short Chinese prompt to
`http://127.0.0.1:8000/v1/chat/completions` so you can confirm the server answers.

### Tuning (environment overrides)

Every knob in `start.sh` has a default and is overridable via environment variable:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_REPO` | `unsloth/Qwen3.6-27B-GGUF:Q4_K_M` | Weights to serve (HF repo / GGUF tag) |
| `TOKENIZER_REPO` | `Qwen/Qwen3.6-27B` | Tokenizer source |
| `HF_CONFIG_PATH` | `Qwen/Qwen3.6-27B` | HF model config source |
| `SERVED_MODEL_NAME` | `qwen3.6-27b` | Name clients pass as `model` |
| `HOST` | `127.0.0.1` | Bind address (localhost by default) |
| `PORT` | `8000` | Port |
| `MAX_MODEL_LEN` | `4096` | Max context length |
| `GPU_MEMORY_UTILIZATION` | `0.94` | Fraction of VRAM vLLM may use |
| `VLLM_VENV` | `vllm/.venv` | Virtualenv to activate |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face / model cache |

Example — run with a shorter context on a tighter card:

```bash
MAX_MODEL_LEN=2048 GPU_MEMORY_UTILIZATION=0.90 serving/vllm/start.sh
```

The server is started with `--max-num-seqs 1`, `--enable-prefix-caching`, and
`--reasoning-parser qwen3`.

### Point `.env` at it

After `start.sh` reports its endpoint, set in your repo-root `.env`:

```dotenv
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_API_KEY=local-no-auth          # any non-empty string; the local server does not check it
LLM_MODEL=qwen3.6-27b
LLM_MODEL_FAST=qwen3.6-27b         # set to a faster non-reasoning model if you serve one
```

If you only serve one model, point both `LLM_MODEL` and `LLM_MODEL_FAST` at it; for the
final-ASR stage prefer a non-reasoning model to avoid timeouts on long prompts.

---

## `ollama/` — Ollama alternative

[`ollama/Modelfile`](ollama/Modelfile) is a minimal Ollama `Modelfile` that points at a
local Qwen3.6-27B Q4_K_M GGUF. Edit the `FROM` line to your weights path (or a registry
tag), then register and serve the model:

```bash
ollama create qwen3.6-27b -f serving/ollama/Modelfile
ollama run qwen3.6-27b          # quick sanity check
```

Ollama exposes an OpenAI-compatible API at `http://127.0.0.1:11434/v1`, so point `.env` at
that base URL instead:

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3.6-27b
LLM_MODEL_FAST=qwen3.6-27b
```

The Modelfile sets `num_ctx 4096`, `temperature 0.6`, `top_p 0.95`; adjust as needed.

---

## Note on ASR (stage 2)

The pipeline's **stage 2 role-aware ASR** ([`../zxf_training_data/`](../zxf_training_data/))
is served by the same Qwen-ASR vLLM virtualenv used here — i.e. the vLLM environment does
double duty as the ASR backend in stage 2 and (optionally) as the cleaning/review LLM judge
in this directory. They are separate model deployments sharing one venv; you can run either
or both depending on your setup.

---

## When to use this vs. a hosted API

| | Hosted API (Ark / OpenAI-compatible) | Self-hosted (`vllm/` or `ollama/`) |
| --- | --- | --- |
| Setup | None — just fill in `.env` | Provision a GPU, venv, and weights |
| Cost | Per-token billing | Your own hardware |
| Data | Leaves your machine | Stays local |
| Best for | Quick start, no GPU on hand | Privacy, offline runs, no API budget |

Either way the rest of the pipeline is unchanged: the cleaning/review scripts only ever see
`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` / `LLM_MODEL_FAST`.
