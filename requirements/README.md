# Requirements & virtual environments

This pipeline deliberately uses **several separate, isolated Python virtual
environments** — one per heavy GPU stack. **Do not try to install everything
into a single env.** The diarization (NeMo), ASR (vLLM + Qwen-ASR), and
LLM-serving (vLLM) stacks each pin mutually-incompatible versions of `torch`,
`transformers`, `tokenizers`, and the CUDA wheels, so a combined env will not
resolve. Keeping them apart is the supported layout, and it matches how the
three [runtime environments](../docs/) are physically split (audio/ASR/cleaning
server, GPU training box, optional self-hosted judge).

The orchestration/cleaning scripts in [`../zxf_training_data/`](../zxf_training_data/)
are the exception: they are almost pure Python standard library and run in
whatever interpreter you already have.

## What goes where

| Env | Purpose | Where it runs | Core packages | Curated file | Exact pins |
| --- | --- | --- | --- | --- | --- |
| **Diarization (NeMo)** | Stage 1 speaker diarization + host/caller role mapping ([`../nemo_diarization/`](../nemo_diarization/)) | Audio/ASR/cleaning server (GPU) | `nemo-toolkit`, `nemo-curator`, `torch`, `torchaudio`, `transformers`, `omegaconf`, `hydra-core`, `lightning` | [`diarization.txt`](diarization.txt) | [`diarization.full.txt`](diarization.full.txt) |
| **ASR** | Stage 2 role-aware ASR; can also serve ASR over an OpenAI-compatible endpoint | Audio/ASR/cleaning server (GPU) | `vllm`, `torch`, `transformers`, `accelerate` (+ `qwen-asr`, `funasr` — see below) | [`asr.txt`](asr.txt) | [`asr-vllm.full.txt`](asr-vllm.full.txt) |
| **LLM serving** *(optional)* | Self-hosted OpenAI-compatible judge for the cleaning/review stages ([`../serving/`](../serving/)) | Any box with a ~20 GB GPU | `vllm` | [`serving.txt`](serving.txt) | [`llm-serving-vllm.full.txt`](llm-serving-vllm.full.txt) |
| **Orchestration / cleaning** | Stages 2–8 cleaning, review, dataset build, segmentation, salvage ([`../zxf_training_data/`](../zxf_training_data/)) | Audio/ASR/cleaning server (CPU) | *stdlib only* + `ffmpeg` binary | *(none)* | *(none)* |
| **Training** | LoRA fine-tune of the Qwen3.6-27B base ([`../train/`](../train/)) | GPU training box (e.g. AutoDL) | `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`, `torch` | [`training.txt`](training.txt) | *(use your CUDA-matched wheels)* |

## About the `.full.txt` files

The `*.full.txt` files are **exact `pip freeze` snapshots from the reference
machines** — every transitive dependency, fully pinned. They exist so a run can
be reproduced byte-for-byte, not as a friendly install list. They were captured
on:

- **Python 3.12**, **CUDA 12.x** (the diarization/ASR/serving stacks pull
  matching `nvidia-*-cu12` / `cu13` wheels and a `+cu12x` `torch` build).
- A single **NVIDIA RTX 3080 20 GB** for the serving env — enough to run the
  Qwen3.6-27B **GGUF Q4_K_M** quantization that [`../serving/vllm/`](../serving/vllm/)
  defaults to.

Because these pins include CUDA-specific wheels and a particular driver/toolkit
combination, treat them as a record of *one known-good machine*. On different
hardware, install from the curated files instead and let your platform resolve
CUDA wheels, then pin from your own freeze if you need reproducibility.

> The four freezes: [`diarization.full.txt`](diarization.full.txt),
> [`asr-vllm.full.txt`](asr-vllm.full.txt),
> [`llm-serving-vllm.full.txt`](llm-serving-vllm.full.txt),
> [`funasr.full.txt`](funasr.full.txt). `funasr.full.txt` records a FunASR-based
> ASR variant used during development; the primary ASR path is the vLLM /
> `qwen-asr` stack in `asr-vllm.full.txt`.

## The curated files

The curated `*.txt` files list only the **top-level packages you actually ask
for**, unpinned, so a fresh clone can install on current hardware without
fighting CUDA pins. Each has a one-line header pointing back at the matching
`*.full.txt` for exact versions. Install one env at a time, in its own venv:

```bash
# 1. Diarization (NeMo) — on the audio/ASR/cleaning server
python3.12 -m venv ~/venvs/zxf-nemo
~/venvs/zxf-nemo/bin/pip install -r requirements/diarization.txt

# 2. ASR — separate venv on the same server
python3.12 -m venv ~/venvs/zxf-asr
~/venvs/zxf-asr/bin/pip install -r requirements/asr.txt

# 3. LLM serving (only if self-hosting the judge instead of a hosted API)
python3.12 -m venv ~/venvs/zxf-serving
~/venvs/zxf-serving/bin/pip install -r requirements/serving.txt

# 4. Training — on the GPU training box
python3.12 -m venv ~/venvs/zxf-train
~/venvs/zxf-train/bin/pip install -r requirements/training.txt
```

Point the pipeline at the right interpreters with the path env vars (see
[`../.env.example`](../.env.example)): `ZXF_NEMO_PYTHON` for the diarization
venv and `ZXF_ASR_PYTHON` for the ASR venv. Both default to repo-relative paths,
so set them to your venv interpreters.

## Orchestration / cleaning scripts: no heavy deps

Stages 2–8 of [`../zxf_training_data/`](../zxf_training_data/) (cleaning, LLM
review, term correction, episode build, final-ASR correction, ad-ops salvage,
dialogue segmentation, dataset/SFT-view build) and the local human-review UI run
on **Python standard library only**. The LLM calls go to an
OpenAI-compatible chat endpoint over **`urllib`** (no `openai` / `requests`
client to install), configured via [`../.env.example`](../.env.example)
(`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` / `LLM_MODEL_FAST`). The only
external requirement is the **`ffmpeg`** / `ffprobe` binary used by stage 0
audio prep ([`../audio_prep/`](../audio_prep/)) — install it from your OS
package manager, not from pip:

```bash
# macOS
brew install ffmpeg
# Debian/Ubuntu
sudo apt-get install -y ffmpeg
```

There is intentionally **no `requirements.txt` for this layer** — there is
nothing to pip-install beyond a working Python 3 and `ffmpeg`.

## A note on serving (optional)

The LLM-serving env is needed **only if you self-host the judge** for the
cleaning stages instead of pointing `LLM_BASE_URL` at a hosted API (e.g.
Volcengine Ark). See [`../serving/vllm/`](../serving/vllm/) for `start.sh` /
`stop.sh` / `test.sh` (serves the Qwen3.6-27B GGUF Q4_K_M on a single ~20 GB
GPU; OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`, served name
`qwen3.6-27b`) and [`../serving/ollama/`](../serving/ollama/) for an Ollama
`Modelfile` alternative. The serving env reuses the same vLLM stack as the ASR
env; install whichever one matches your serving box.
