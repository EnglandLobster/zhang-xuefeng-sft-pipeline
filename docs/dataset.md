# Dataset card & usage

This pipeline produces a **style/persona SFT dataset** for LoRA fine-tuning a "digital human"
base model whose output is spoken via TTS/avatar. The goal is **style/persona fidelity, not
factual accuracy** — facts are injected downstream (RAG/script); the SFT corpus carries voice
and long-form coherence. As a consequence the data deliberately keeps the spoken register
(fillers like 各位朋友 / 对吧, code-switching, intentional rhetorical repetition) and strips only
real noise (ASR homophone errors, pathological stutters). It is **not** normalized from spoken to
written Chinese.

This repository is **code / config / docs only**. The cleaned dataset built by this pipeline is
published separately on Hugging Face:

> **https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data**

A small, schema-accurate **synthetic** example (no real transcript content) lives at
[`examples/sample_messages.jsonl`](../examples/sample_messages.jsonl). Use it as the
authoritative reference for field names — do not invent fields that are not documented here.

> **Responsible use.** This clones the speaking style of a real, identifiable public figure
> (张雪峰). Using it carries obligations around personality / publicity rights, name and likeness,
> consent for source material, and platform policy. Clearly disclose that any generated output is
> AI-generated / synthetic. See the repository [README](../README.md) for the full notice.

---

## Format

One **episode / sample per line**, in **OpenAI messages JSONL**. Each line is a JSON object with
this top-level shape:

```json
{
  "id": "...",
  "type": "...",
  "split": "train | valid | test",
  "messages": [ { "role": "...", "content": "..." }, ... ],
  "metadata": { ... }
}
```

- `id` — stable per-row identifier.
- `type` — the row's structural type, e.g. `qa_merged_turn`, `monologue`,
  `host_monologue_completion`, `real_qa` / `multi_turn_qa` families. Turn-level views attach a
  `parent_type` describing the episode the row was exploded from (see metadata below).
- `split` — `train`, `valid`, or `test`. Mirrors the file the row lives in.
- `messages` — a leading **system** turn, then alternating **user** / **assistant** turns. The
  system turn sets the persona ("a high-energy 高考 / 志愿 streamer who answers in a colloquial,
  rhythmic style"). Training computes loss on the **last assistant turn only**; earlier turns are
  context (see [train/README.md](../train/README.md) and `train/run_style_train.sh`).

### `metadata` fields

Every field below appears in the schema. Grouped logically:

**Identity & lineage** — where the row came from and how to trace it back.

| field | meaning |
|---|---|
| `source` | always `role_reasr`. Training text must come from role-aware re-ASR; old mixed-speaker ASR is banned. |
| `content_hash` | hash of the episode text; the key every LLM cache is keyed on (episode review, final-ASR, salvage, segmentation). |
| `session_name` | human-readable name of the source livestream session. |
| `role_session_key` | key of the role-segmented session the episode was cut from. |
| `source_run_key` | **the split key** — identifies the livestream run. Splits are cut at this granularity so the same stream never spans train/valid/test (see [Splits](#splits--no-leakage)). |
| `split_key` | the resolved value actually used to bucket the row into a split (normally `source_run_key`, falling back to `session_name`). |
| `context_session_key` | session key used when building cross-chunk QA context. |
| `context_time_axis` | the time axis the context was assembled along. |
| `source_run_keys[]` | all source runs that contributed to this episode (an episode may span adjacent chunks of one stream). |
| `audio_ids[]` | stable IDs of the audio chunks behind the episode. |
| `spans_audio_files` | `true` if the episode was assembled across more than one audio file. |
| `group_id` | the ~10h audio group the source belongs to (e.g. `group_0000`). |
| `start`, `end`, `duration` | episode time span (seconds) within its source. |

**Diarization & quality** — how confident the speaker assignment was.

| field | meaning |
|---|---|
| `diarization_confidence` | confidence that the host/caller → assistant/user mapping is correct for this episode. |
| `sample_weight` | equals `diarization_confidence`. Intended as a per-row loss weight / drop threshold; the reference trainer does **not** consume it yet (see [Weighting recipe](#recipe-weight-or-drop-by-diarization-confidence)). |

**Review** — the cached LLM decisions that gated and corrected the row.

| field | meaning |
|---|---|
| `episode_review` | `{ decision, label, confidence, evidence }`. `decision` is keep/drop; `label` is the episode kind (`real_qa`, `monologue`, `ad_ops`, …); `evidence` is the model's justification. |
| `episode_review_match` | provenance of the cached episode review that was matched (e.g. `source`, `content_hash`, `review_job_id`) when replaying caches in the reproducible rebuild. |
| `final_asr_review` | `{ decision, confidence, job_id, model, proposed_corrections, correction_count }`. The stage-6 final ASR semantic-correction pass: `proposed_corrections` is what the LLM suggested, `correction_count` is how many ops actually passed the per-op confidence gate (0.85) and were applied locally. Absent on rows that skipped that stage. |

**View & turn** — present on the derived per-turn SFT views.

| field | meaning |
|---|---|
| `source_view` | which builder produced the row, e.g. `merged_turn` / `merged_turn_sft`, `uninterrupted`, `turn_level`, `monologue`. |
| `register` | Present **only on salvaged selling rows**, where it is set to `livestream_selling` (带货: 报链接 / 催单 — kept as part of the livestream persona). Most rows have **no** `register` field at all. Filter or downweight by this tag for a pure-QA model. |
| `parent_episode_id` | `id` of the episode this turn-level row was exploded from. |
| `parent_type` | `type` of that parent episode. |
| `parent_content_hash` | `content_hash` of the parent episode. |
| `merged_turn_index` | 1-based index of the target assistant turn within the parent episode (1 = opening turn). |
| `user_messages_seen` | how many user messages precede the target assistant turn in the row's context. |

---

## Splits — no leakage

Files are:

```
train_messages.jsonl
valid_messages.jsonl
test_messages.jsonl
```

each in OpenAI messages JSONL. **Splits are cut at the livestream-session level**, keyed on
`source_run_key` (resolved into `split_key`, falling back to `session_name`). Every row from a
given livestream run lands entirely in one split, so **there is no leakage** of the same stream
across train / valid / test.

This matters: an earlier version cut splits at the audio-chunk level, which let one stream straddle
train and test. That version is archived as comparison-only and must never be trained on. The
current builder fixed the split key and de-duplicates rows so that cross-split duplicate rows and
cross-split sessions are both 0 (reported by the original run).

> If you re-split or remix, **always group by `source_run_key`** before cutting, or you will
> reintroduce leakage.

---

## Views

The same reviewed episodes are exploded into three SFT views. They differ in how a single,
often-interrupted Zhang Xuefeng answer is turned into trainable targets.

| view | one row = | use it when |
|---|---|---|
| **`merged_turn`** ★ recommended | the conversation cleaned with dialogue-structure labels, then exploded to turn level: dropped caller back-channels / ASR echo, consecutive assistant fragments stitched back into one complete answer, user supplements merged into their question. The opening row is `system + first question -> full answer`. | default LoRA style training. |
| `uninterrupted` | each episode collapsed into a single clean QA: all assistant turns merged into one answer and all user turns collapsed into one rich prompt. | when you want whole-answer targets but not turn-level history. |
| `turn_level` | one assistant turn per row, with the preceding turns as context — every raw assistant fragment becomes its own target. | analysis, or when you want maximum row count and accept fragmented targets. |

Why `merged_turn` is recommended: `turn_level` explodes every raw fragment, so the model learns to
**answer half and stop** (a single answer is often chopped by a caller's "嗯 / 对 / 家长").
`uninterrupted` over-collapses the user side, so a short standalone question at inference time is
out of distribution. `merged_turn` consumes the LLM dialogue-segmentation labels (which **label**
structure, they do not rewrite text) to drop interjections / echo, stitch the answer back together,
and still produce both an opening `question -> full answer` row and genuine multi-turn rows.

The view metadata (`source_view`, `parent_*`, `merged_turn_index`, `user_messages_seen`) lets you
reconstruct which episode a row came from and where in it the target turn sits.

> Row counts per view and split are recorded in each dataset directory's `summary.json` (and on the
> Hugging Face dataset card). Check there for current numbers rather than hard-coding them.

---

## Loading

### With 🤗 `datasets`

If the published dataset exposes the JSONL splits directly:

```python
from datasets import load_dataset

ds = load_dataset("england-lobster/zhang-xuefeng-data")
print(ds)                      # train / valid / test splits
print(ds["train"][0]["messages"])
print(ds["train"][0]["metadata"]["register"])
```

If the splits are stored as named files in the repo, point at them explicitly:

```python
from datasets import load_dataset

ds = load_dataset(
    "england-lobster/zhang-xuefeng-data",
    data_files={
        "train": "train_messages.jsonl",
        "valid": "valid_messages.jsonl",
        "test": "test_messages.jsonl",
    },
)
```

(Adjust the relative paths / view subdirectory to match the layout on the dataset card.)

### Plain JSONL

```python
import json

def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

train = load_jsonl("train_messages.jsonl")
print(len(train), train[0]["type"])
print(train[0]["messages"][0]["role"])          # "system"
```

The synthetic [`examples/sample_messages.jsonl`](../examples/sample_messages.jsonl) is loadable the
same way and is useful for wiring up a collator before you download the full dataset.

---

## Recipes

### Recipe: filter by `register` (pure-QA model)

Selling talk (带货: 报链接 / 催单) is part of the livestream persona and is kept in the dataset,
tagged `register=livestream_selling`. For a pure-QA model, drop it:

```python
def is_qa(row):
    # selling rows are tagged `livestream_selling`; all other rows have no `register` field
    return row.get("metadata", {}).get("register") != "livestream_selling"

qa_only = [r for r in train if is_qa(r)]
```

With `datasets`:

```python
qa_only = ds["train"].filter(lambda r: r["metadata"].get("register") != "livestream_selling")
```

To instead **downweight** (rather than drop) selling rows, combine this with the weighting recipe
below — e.g. multiply `sample_weight` by a factor < 1 when `register == "livestream_selling"`.

### Recipe: weight or drop by diarization confidence / `sample_weight`

`sample_weight` equals `diarization_confidence`. Low-confidence rows are where speaker assignment
is least reliable (occasional role cross-talk in the lowest-confidence tail, per the original
run's audit). Two common strategies:

**Drop the low-confidence tail** (the original run's audit suggests dropping rows below ~0.7):

```python
THRESHOLD = 0.7
filtered = [r for r in train if r["metadata"]["sample_weight"] >= THRESHOLD]
```

**Weight the loss** by `sample_weight` instead of dropping (keeps all rows, trusts high-confidence
ones more). The reference trainer (`train/train_style_lora.py`) does not read `sample_weight` yet,
so this requires a small change on the training side — scale each row's loss by
`metadata["sample_weight"]`. The field is provided precisely so you can do this without
recomputing diarization.

> These two recipes compose: a typical "clean pure-QA" subset is
> `register != "livestream_selling"` **and** `sample_weight >= 0.7`.

---

## Provenance & reproducibility

Every row carries enough lineage (`content_hash`, `episode_review`, `final_asr_review`,
`source_run_key`, view `parent_*` fields) to trace it back to its source episode and to the cached
LLM decisions that produced it. The build is split into a **probabilistic** stage (LLM review /
correction / segmentation, cached by `content_hash`) and a **deterministic** stage (a
human-verified homophone dictionary applied as a final pass on the built dataset). The deterministic
fixes are never applied at the transcript source, because editing upstream text changes every
episode `content_hash` and cascade-invalidates every hash-keyed cache below it. See the
[README](../README.md) and the pipeline docs for the full two-stage architecture.

> Numbers such as row counts, confidence distributions, and audit results are **reported by the
> original run**; consult each dataset's `summary.json` and the Hugging Face dataset card for the
> authoritative current figures.
