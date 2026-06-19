<!-- Language: English | [简体中文](README.md) -->

# Zhang Xuefeng (张雪峰) Style SFT Pipeline

An open-source pipeline that turns livestream and call-in recordings of a Chinese public figure
(Zhang Xuefeng / 张雪峰, a well-known 高考 / 志愿填报 education streamer) into a **style / persona
SFT dataset** for LoRA fine-tuning a "digital human" base model whose output is spoken via TTS /
avatar. It runs end to end: audio prep → speaker diarization → role-aware ASR → multi-stage
LLM-assisted cleaning → episode building → OpenAI-format SFT views → LoRA training.

**The goal is style / persona fidelity, not factual accuracy.** Facts are injected downstream
(RAG / script); the fine-tune carries *voice* and long-form coherence. As a direct consequence the
cleaning stages **keep the spoken register** — fillers (各位朋友 / 对吧), code-switching, intentional
rhetorical repetition — and strip only real noise (ASR homophone errors, pathological stutters).
The pipeline never normalizes spoken text into written text. Livestream 控场 / 互动 and 带货
("selling") talk is part of the persona and is preserved, tagged `register=livestream_selling` so a
pure-QA model can filter or downweight it.

## What is — and is NOT — in this repo

This repository is **code, config, and docs only**. It contains **no audio, no transcripts, no
datasets, no model weights, and no secrets** (`.env` is git-ignored; only `.env.example` ships).

The cleaned dataset produced by this pipeline is published **separately** on Hugging Face:

> 📦 **Dataset:** https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data

Because the private data products and LLM caches are not in the repo, the two-stage reproducible
rebuild (`zxf_training_data/rebuild_local.sh`) is included as a **reference / illustration of the
architecture**, not as something runnable from a fresh clone. See [docs/dataset.md](docs/dataset.md)
for the schema and lineage.

## Pipeline overview

Five components run across three environments (an audio/ASR/cleaning server with a GPU, a GPU
training box, and an OpenAI-compatible LLM endpoint). Full details in [docs/pipeline.md](docs/pipeline.md).

```
 Stage 0          Stage 1               Stages 2–8                 Train            Serving (optional)
 audio_prep  ──▶  nemo_diarization ──▶  zxf_training_data  ──────▶ train      +    serving
 ─────────        ────────────────      ─────────────────         ─────            ───────────────────
 video → 16k      NeMo SortFormer       role ASR · cleaning ·      LoRA on a        self-hosted
 mono mp3,        diarization, map      term fix · episodes ·      Qwen3.6-27B      OpenAI-compatible
 ~10h groups,     2 speakers to         final-ASR · ad-ops         base; loss on    LLM judge for the
 source-run       host(→assistant) /    salvage · dialogue         LAST assistant   cleaning stages,
 context          caller(→user)         segmentation → SFT views   turn only        in place of an API
```

| Component | What it does | README |
|-----------|--------------|--------|
| **Stage 0 — `audio_prep/`** | Source-video dedup, video → 16 kHz mono mp3 (ffmpeg), ~10 h batching, source-run context so QA episodes can span adjacent chunks of the same stream | [audio_prep/README.md](audio_prep/README.md) |
| **Stage 1 — `nemo_diarization/`** | NeMo SortFormer / clustering diarization; maps the two recurring speakers to `host` (→ `assistant`) and `caller` (→ `user`). CLI: `zxf-diar` | [nemo_diarization/README.md](nemo_diarization/README.md) |
| **Stages 2–8 — `zxf_training_data/`** | Role-aware ASR, role cleaning, conservative term correction, episode build + LLM review, final ASR semantic correction, ad-ops salvage, dialogue segmentation, SFT views. CLI: `zxf-train-data` | [zxf_training_data/README.md](zxf_training_data/README.md) |
| **Train — `train/`** | LoRA fine-tune of a Qwen3.6-27B base; loss is computed only on the **last** assistant turn | [train/README.md](train/README.md) |
| **Serving — `serving/`** *(optional)* | Self-hosted OpenAI-compatible LLM judge (vLLM / Ollama) for the cleaning stages, instead of a hosted API | [serving/README.md](serving/README.md) |

→ See [docs/pipeline.md](docs/pipeline.md) for the full stage-by-stage command sequences and the
two-stage (probabilistic-then-deterministic) cleaning architecture.

## Quickstart

The repo is designed so a fresh clone runs **without editing code** — every path is an env var with
a sensible repo-relative default. The data products themselves still have to be produced on the
ASR/cleaning server.

```bash
# 1. Clone
git clone https://github.com/<your-org>/zhang-xuefeng-sft-pipeline.git
cd zhang-xuefeng-sft-pipeline

# 2. Pick a stage and install its deps into a venv.
#    Stages have isolated environments; see requirements/ for the pinned, captured manifests
#    (asr-vllm, diarization, funasr, llm-serving-vllm). Example for diarization:
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements/diarization.full.txt

# 3. Configure the LLM endpoint used by the cleaning / review stages
cp .env.example .env
$EDITOR .env            # set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL / LLM_MODEL_FAST
```

Then drive the two CLIs:

```bash
# Stage 1 — diarization + host/caller role assignment
nemo_diarization/bin/zxf-diar manifest --group 1 --limit 2
nemo_diarization/bin/zxf-diar full
# → outputs: role_segments.jsonl + role_summary.json

# Stages 2–8 — role ASR through SFT dataset
zxf_training_data/bin/zxf-train-data build-manifest
zxf_training_data/bin/zxf-train-data role-run
zxf_training_data/bin/zxf-train-data build-dataset
# (cleaning / term / episode / final-ASR / salvage / segmentation subcommands in between)
# → outputs: train_messages.jsonl / valid_messages.jsonl / test_messages.jsonl
```

The recommended training view is the **`merged_turn`** dataset. Feed its
`train_messages.jsonl` / `valid_messages.jsonl` into `train/run_style_train.sh` on the GPU box.

> Tip: run LLM stages bounded first (e.g. `--max-jobs 100`) before a full run. For the high-volume
> final ASR correction stage, set `LLM_MODEL_FAST` to a **non-reasoning** model — reasoning models
> time out on long full-episode prompts.

## Repository layout

```
.
├── audio_prep/                 Stage 0 — audio extraction, grouping, source context
│   ├── verify_backup_duplicates.py / .sh
│   ├── extract_audio.py            # video → 16 kHz mono mp3 (ffmpeg)
│   ├── build_audio_groups.py       # ~10 h batches (GROUP_TARGET_HOURS / GROUP_MAX_HOURS)
│   └── build_source_context_manifest.py
├── nemo_diarization/           Stage 1 — diarization + host/caller roles
│   ├── bin/zxf-diar                # CLI: env · manifest · run-stream · run-separate ·
│   │                               #      run-cluster · roles · full · resume-windowed
│   ├── bin/*.py / *.sh             # SortFormer / clustering / role assignment scripts
│   ├── conf/diar_infer_meeting.upstream.yaml
│   └── README.md
├── zxf_training_data/          Stages 2–8 — role ASR → cleaning → SFT views
│   ├── bin/zxf-train-data          # CLI for stages 2–5
│   ├── bin/*.py                    # stage scripts (cleaning, term, episode, final-ASR,
│   │                               #   salvage, segmentation, SFT-view builders, review app)
│   ├── cleaning/homophone_dict_final.json   # human-verified expert dictionary (Stage B)
│   └── rebuild_local.sh            # reference: two-stage reproducible rebuild
├── train/                      LoRA fine-tune (Qwen3.6-27B base)
│   ├── train_style_lora.py / run_style_train.sh / smoke_style_lora.py
├── serving/                    Optional self-hosted OpenAI-compatible LLM judge
│   ├── vllm/  (start.sh / stop.sh / test.sh / README.md)
│   └── ollama/Modelfile
├── requirements/               Pinned env manifests (asr-vllm / diarization / funasr / llm-serving-vllm)
├── examples/sample_messages.jsonl   Schema-accurate SYNTHETIC dataset sample
├── docs/                       pipeline.md · architecture.md · data-policy.md · dataset.md · configuration.md
├── .env.example                Authoritative list of LLM + path env vars
├── LICENSE · NOTICE            Apache-2.0
└── README.md · README.en.md
```

## Dataset

Output is OpenAI **messages** JSONL — one episode per line: a `system` turn then alternating
`user` / `assistant` turns, plus a rich `metadata` object. Splits are cut at the livestream-session
level (`source_run_key`) so there is **no leakage** across `train` / `valid` / `test`.

A schema-accurate synthetic sample lives at
[`examples/sample_messages.jsonl`](examples/sample_messages.jsonl). For the full field reference,
dataset lineage, and the recommended `merged_turn` view, see **[docs/dataset.md](docs/dataset.md)**.
The published data is on Hugging Face: https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data

## Configuration

Everything is configured through environment variables, all with repo-relative defaults. Copy the
template and fill it in:

```bash
cp .env.example .env
```

`.env.example` is the authoritative list. The LLM stages read `LLM_BASE_URL`, `LLM_API_KEY`
(or `OPENAI_API_KEY`), and `LLM_MODEL` (plus `LLM_CONCURRENCY`, `LLM_RESPONSE_FORMAT_JSON`);
`LLM_PROVIDER` / `LLM_RESPONSES_URL` / `LLM_MODEL_FAST` are operator-convenience vars, not
auto-read. Path overrides include
`ZXF_DATA_ROOT`, `ZXF_NEMO_ROOT`, `ZXF_NEMO_OUT`, `ZXF_AUDIO_ROOT`, `ZXF_ROLE_SEGMENTS`,
`ZXF_ROLE_SUMMARY`, `ZXF_SOURCE_CONTEXT`, `HF_HOME` / `ZXF_MODEL_CACHE`, `ZXF_ASR_PYTHON`,
`ZXF_NEMO_PYTHON`, `ZXF_STREAMING_MODEL`, and `ZXF_DIAR_CONFIG`. Full table and per-stage notes in
[docs/configuration.md](docs/configuration.md). **Never commit `.env`.**

## Responsible use

This pipeline clones the speaking style of a **real, identifiable public figure**. Before using it
on any person you are responsible for the legal and ethical basis: personality / publicity rights,
name and likeness, consent for the source material, and the policies of the platforms the recordings
came from. Any output of a model trained this way is **AI-generated / synthetic** and must be clearly
disclosed as such. Use this for research and for personas you are authorized to create.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
