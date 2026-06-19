# Training — Style/Persona LoRA

This stage fine-tunes a **LoRA adapter** on top of a Qwen3.6-27B base model so that
the resulting "digital human" speaks in Zhang Xuefeng's (张雪峰) register. It consumes
the published SFT dataset and produces an adapter you can load for serving/TTS.

The objective is **style/persona fidelity, not factual accuracy** — facts are injected
downstream (RAG/script). So the data deliberately keeps the spoken register (fillers like
各位朋友 / 对吧, code-switching, intentional rhetorical repetition) and the loss is shaped
to reward producing one complete, in-voice reply.

Files in this directory:

- [`train_style_lora.py`](train_style_lora.py) — the trainer (4-bit / bf16 LoRA SFT).
- [`run_style_train.sh`](run_style_train.sh) — env-driven launcher; runs the trainer then the smoke test.
- [`smoke_style_lora.py`](smoke_style_lora.py) — post-train generation smoke test.

## Target environment

A **single-GPU box** (for example an AutoDL instance). The trainer loads the 27B base in
4-bit (NF4) by default and trains only the LoRA adapter, so it is sized to fit on one GPU.
This stage is independent of the audio/ASR/cleaning server and of the LLM judge endpoint —
all it needs is the base model and the dataset splits.

## Expected deploy layout

`run_style_train.sh` assumes a self-contained `ROOT` directory. By default `ROOT` is the
directory the script lives in; override it with `ROOT=/path/to/box`. The layout is:

```
ROOT/
├── train_style_lora.py        # copied/placed here (run_style_train.sh runs "$ROOT/train_style_lora.py")
├── smoke_style_lora.py        # copied/placed here
├── run_style_train.sh
├── data/
│   ├── train_messages.jsonl   # from the HF dataset, merged_turn view (see below)
│   └── valid_messages.jsonl
├── models/
│   └── Qwen3.6-27B/           # the base model (default MODEL=$ROOT/models/Qwen3.6-27B)
├── venv/                      # the launcher does: source "$ROOT/venv/bin/activate"
├── runs/                      # output adapters: runs/<RUN_NAME>/
└── logs/                      # logs/<RUN_NAME>.log
```

Get the two `*_messages.jsonl` files from the published dataset:
<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>. Use the **`merged_turn`**
view (see [Which dataset view](#which-dataset-view-to-train-on)). Place them as
`data/train_messages.jsonl` and `data/valid_messages.jsonl`.

## How to run

```bash
# from inside ROOT (or set ROOT explicitly)
ROOT=/path/to/box bash run_style_train.sh
```

The launcher activates `venv/`, runs `train_style_lora.py`, writes the adapter to
`runs/<RUN_NAME>/`, then runs the smoke test against that adapter. On success it prints the
output run directory as the last line.

### Environment overrides

All knobs have sensible defaults; override any via env var:

| Env var | Default | Effect |
| --- | --- | --- |
| `ROOT` | script dir | Self-contained deploy root (data/, models/, venv/, runs/, logs/). |
| `MODEL` | `$ROOT/models/Qwen3.6-27B` | Base model path or HF id. |
| `RUN_NAME` | `qwen36_27b_style_lora_<timestamp>` | Names `runs/<RUN_NAME>/` and `logs/<RUN_NAME>.log`. |
| `MAX_LENGTH` | `4096` | Token cap per example (left-truncated to keep the supervised tail). |
| `LEARNING_RATE` | `8e-5` | Cosine schedule, 3% warmup. |
| `EPOCHS` | `1.0` | Number of epochs. |
| `BATCH_SIZE` | `1` | Per-device train batch size. |
| `GRAD_ACCUM` | `16` | Gradient accumulation steps (effective batch = `BATCH_SIZE × GRAD_ACCUM`). |
| `LORA_R` | `32` | LoRA rank. |
| `LORA_ALPHA` | `64` | LoRA alpha. |
| `MONOLOGUE_KEEP_RATIO` | `1.0` (launcher) | Down-samples `host_monologue_completion` rows; keep this fraction. |
| `NO_4BIT` | `1` (i.e. `--no-4bit` on) | When `1`, trains in bf16 without 4-bit quantization; set `NO_4BIT=0` to enable 4-bit (NF4) loading. |
| `EVAL_STEPS` / `SAVE_STEPS` | `100` | Eval / checkpoint cadence. |

Notes on the trainer defaults (set in `train_style_lora.py`): LoRA targets all attention and
MLP projections (`q/k/v/o_proj`, `gate/up/down_proj`), `lora_dropout=0.05`, cosine LR with
`warmup_ratio=0.03`, `max_grad_norm=1.0`, `gradient_checkpointing=True`, and `optim` is
`paged_adamw_8bit` when 4-bit is on, else `adamw_torch`. The trainer's own `--max-length`
default is 8192, but the launcher passes `4096`.

> `MONOLOGUE_KEEP_RATIO` filters rows whose `type` is `host_monologue_completion`. The
> launcher default of `1.0` keeps all of them; `train_style_lora.py`'s own default is `0.25`.
> Lower it if long single-speaker monologue completions are crowding out QA turns.

### 4-bit vs. bf16

By default the launcher sets `NO_4BIT=1`, which passes `--no-4bit` and trains the adapter on a
**bf16** base. To load the base in **4-bit NF4** (smaller memory footprint, paged 8-bit optimizer),
run with `NO_4BIT=0`. Choose based on the GPU's memory headroom for a 27B base.

## Key design choice: supervise only the last assistant turn

This is the most important detail in `train_style_lora.py` and you should not "fix" it.

For each sample, the trainer masks (`labels = -100`) every token **before** the final
assistant turn, so the loss is computed **only on the last assistant turn**. Earlier
user/assistant turns are fed as context but are not supervised:

- The model learns to **produce one complete, in-voice reply** conditioned on the dialogue
  so far — style/voice lives on the final answer.
- Multi-turn history acts as **conditioning**, not as additional training targets. The
  `merged_turn` and turn-level views explode long answers across many rows; supervising only
  the tail avoids re-counting the same long answers and keeps the gradient focused on the reply.

Two related behaviors in the same file:

- `normalize_messages_for_template()` drops any assistant message that appears **before the
  first user turn** (some calls open with a short host opener). Qwen3.6's chat template
  requires a user query before assistant content; this keeps the trainable prompt/answer pair
  intact without editing the source JSONL.
- Examples are **left-truncated** to `max_length` (the supervised tail is kept), and any example
  whose labels are entirely masked is dropped.

## Smoke test

After training, the launcher runs [`smoke_style_lora.py`](smoke_style_lora.py), which loads
the base + the freshly trained adapter and generates replies to a few held-out升学规划 prompts,
writing them to `runs/<RUN_NAME>/smoke_generations.jsonl`. Use it to eyeball voice/coherence
before deploying. It honors the same `NO_4BIT` flag and uses a non-impersonation system prompt
(the assistant answers in-style but does not claim to *be* Zhang Xuefeng).

Run it standalone:

```bash
python smoke_style_lora.py \
  --model models/Qwen3.6-27B \
  --adapter runs/<RUN_NAME> \
  --output runs/<RUN_NAME>/smoke_generations.jsonl
  # add --no-4bit to match a bf16 training run
```

## Which dataset view to train on

Train on the **`merged_turn`** view of the published dataset (segmentation-driven merged
assistant turns — the recommended training set). The other views (`turn_level`,
`uninterrupted`) are available for ablations.

The dataset carries metadata you can use to shape training:

- `register` is `qa` or `livestream_selling`. Selling talk (报链接 / 催单) is **kept** because
  it is part of the livestream persona; **filter or downweight** by `register=livestream_selling`
  if you want a pure-QA model.
- `sample_weight` (= diarization confidence) is available per row for weighting.

See **[`../docs/dataset.md`](../docs/dataset.md)** for the full schema, the view definitions,
and register-filtering / sample-weighting recipes. A schema-accurate synthetic row lives at
[`../examples/sample_messages.jsonl`](../examples/sample_messages.jsonl).

## Dependencies

Core training stack: `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`,
`bitsandbytes`. Pin versions to match the Qwen3.6 base you use (the trainer relies on the
model's chat template with `enable_thinking=False`). See the
[`../requirements/`](../requirements/) directory for the project's environment files.

## Responsible use

This stage clones the speaking style of a real, identifiable public figure. If you train and
deploy an adapter, you are responsible for personality / publicity rights, name and likeness,
consent for the source material, and platform policy — and for clearly disclosing that the
output is AI-generated / synthetic. The smoke-test system prompt is written so the model speaks
in-style without claiming to be the person; keep that posture in any deployment.
