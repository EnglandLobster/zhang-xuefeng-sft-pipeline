# Architecture & Design

This document explains *why* the pipeline is shaped the way it is — the design
decisions that are easy to get wrong and expensive to undo. For the stage-by-stage
command sequences, see the top-level [README](../README.md); for the dataset schema,
see [`examples/sample_messages.jsonl`](../examples/sample_messages.jsonl).

The single governing constraint is the project goal: **style / persona fidelity, not
factual accuracy**. The model is the base for a digital-human livestream whose output
is spoken via TTS / avatar. Facts are injected downstream (RAG / script); SFT only has
to carry voice and long-form coherence. Every cleaning decision below follows from that:
keep the spoken register (fillers 各位朋友/对吧, code-switching, intentional rhetorical
repetition); strip only real noise (ASR homophone errors, pathological stutters); never
normalize spoken → written.

---

## The two-stage architecture (the load-bearing decision)

Cleaning splits into two fundamentally different kinds of edit, and the whole pipeline
is organized so they never touch the same text:

- **Stage A — the probabilistic pipeline (LLM).** Role review, term correction, episode
  review, final-ASR semantic correction, ad-ops salvage, and dialogue segmentation are
  all *judgement calls* made by an LLM. Their results are cached, keyed by a
  `content_hash` computed over the exact transcript text the LLM saw.
- **Stage B — the deterministic expert dictionary.** A small set of *systematic,
  high-frequency* ASR homophone errors (阿婆婆→APP, 杨国旗→央国企, 负分/复分→赋分, …) are
  fixed by a human-verified lookup table applied as a final pass on the *already-built
  dataset* — never on the transcript source.

Stage B lives in [`zxf_training_data/cleaning/homophone_dict_final.json`](../zxf_training_data/cleaning/homophone_dict_final.json)
and is applied by [`bin/apply_homophone_dict.py`](../zxf_training_data/bin/apply_homophone_dict.py).

### Why the dictionary must NOT live at the transcript source

This is the rule the whole design exists to protect, and it was learned the hard way
(reported by the original run on 2026-06-13, after a day of patching):

> Every Stage A cache is keyed by `content_hash` over the transcript text. If you apply
> the homophone dictionary *upstream* — editing the transcripts — you change the
> `content_hash` of every episode that contains any dictionary term. That
> cascade-invalidates every hash-keyed cache below it: episode review, dialogue
> segmentation, salvage decisions, and the ASR-correction reviews all miss, forcing mass
> re-review / re-run and **losing rows** that no longer match a cached decision.

The fix is structural, not a patch: keep the two layers physically separate.

- Probabilistic LLM caches run on **unedited** text, so `content_hash` is stable and
  rebuilds hit 100% of the cache.
- Systematic deterministic corrections are applied **after** the dataset is built, where
  changing a string costs nothing downstream because nothing downstream is keyed off it.

`apply_homophone_dict.py` is designed to make Stage B safe to run repeatedly:

- **Auditable** — writes `cleaning/homophone_dict_apply_audit.json` with per-rule
  replacement counts and the `do_not_change` list.
- **Reversible** — writes a `<dataset>/all_messages.pre_homophone.jsonl` backup unless
  `--no-backup`.
- **Idempotent** — once the `from` strings are gone, re-running is a no-op.
- **Order-independent** — the result does not depend on when in the rebuild it runs,
  only that it runs last.

### How the dictionary encodes expert judgement

Each rule carries a domain-expert decision recorded inline in the JSON, sorted into
three buckets:

| Bucket | Meaning | Example |
|---|---|---|
| `confirmed_global` | replace-all; the `from` string is an unambiguous ASR garble | 负分 / 复分 → 赋分 (高考 has only 等级赋分制, never 负分) |
| `context_dependent` | guarded replacement, applied only in an academic context | 燃油 → 南邮 *only* in `燃油分` (real 航空燃油 / 燃油车 is kept) |
| `do_not_change` | a term an earlier automated pass wrongly flagged; never touch | 十五五 is a real five-year plan (2026–2030), NEVER changed to 十四五 |

The `do_not_change` bucket exists because an over-eager automated pass once "corrected"
十五五 → 十四五. Recording the *negative* decisions in the same artifact prevents that
regression from recurring.

---

## Role-aware ASR (why we re-run ASR per role)

The source material is two recurring speakers: the host (张雪峰) and a call-in caller.
A naïve single-pass ASR over the mixed audio produces transcripts where the two
speakers' words interleave, which is useless for an instruction-tuning dataset (we need
to know which words are the *assistant* and which are the *user*).

So the pipeline diarizes first ([`nemo_diarization/`](../nemo_diarization/), NeMo
SortFormer streaming or clustering), maps the two recurring speakers to
`host` (→ `assistant`) and `caller` (→ `user`), and then **re-runs ASR on the
role-segmented windows** ([`build_role_asr_manifest.py`](../zxf_training_data/bin/build_role_asr_manifest.py)
→ [`run_role_asr.py`](../zxf_training_data/bin/run_role_asr.py)). ASR on a clean
single-speaker window is markedly more accurate than ASR over crosstalk.

The hard invariant: **training text must have `metadata.source == "role_reasr"`**. The
old mixed-speaker ASR is banned as training text by design — it is kept only as context
for diarization, never as a supervised target.

The diarization step also yields a per-segment confidence that flows all the way through
to `metadata.diarization_confidence` and `metadata.sample_weight`, which is what lets a
trainer downweight low-confidence rows (see Known limitations below).

---

## Source-run context (why QA episodes can span audio chunks)

Long livestreams are chunked into ~30-minute audio files for ASR throughput. But a single
call-in QA exchange routinely straddles a chunk boundary — the question is at the end of
one file and the answer at the start of the next. If episodes were built strictly inside
one audio file, those exchanges would be truncated into half-questions and orphan answers.

Stage 0 therefore builds a **source-run context manifest**
([`audio_prep/build_source_context_manifest.py`](../audio_prep/build_source_context_manifest.py))
that records which chunks belong to the same original livestream and in what order. The
episode builder ([`build_training_messages.py`](../zxf_training_data/bin/build_training_messages.py))
uses this to let a QA episode span adjacent chunks of the *same* run along a shared time
axis. The relevant metadata:

- `context_session_key` — the conversation grouping key (the source run when a run spans
  multiple files, otherwise the role session).
- `context_time_axis` — `"source_run"` when the episode is stitched across run chunks,
  else `"role_session"`.
- `source_run_keys[]` / `spans_audio_files` — the set of contributing runs and whether the
  episode crossed an audio-file boundary.

---

## Split at session level (why there is no leakage)

The corollary of source-run context: because chunks of one livestream share callers,
topics, and overlapping context, splitting train/valid/test at the *chunk* level leaks a
single livestream across all three splits. Reported by the original run, a chunk-level
split put roughly 40% of the test set in leakage.

The fix is to cut the splits at the **livestream-session level**. The split key is
`source_run_key` (the source livestream), falling back to `session_name` for episodes
without a resolvable run (`session_name` never spans runs):

```python
# build_training_messages.py
def episode_split_key(episode: dict) -> str:
    return episode.get("source_run_key") or episode["session_name"]

def split_name(split_key: str) -> str:
    value = int(hashlib.sha1(split_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 90:  return "train"   # 90%
    if value < 95:  return "valid"   #  5%
    return "test"                    #  5%
```

The chosen key is recorded in `metadata.split_key`, and the assignment is a deterministic
hash so it is stable across rebuilds. Because the split is a property of the source run,
every episode of one livestream lands in the same split — no leakage.

> Caveat (reported by the original run): re-cutting the splits at session level changes
> train/valid/test membership wholesale, so eval numbers from a checkpoint trained on the
> old (leaky) split are **not comparable** to the new dataset. Re-train your baseline
> after a rebuild.

---

## Quarantine and salvage (fail-closed, then recover the soul)

The pipeline is **fail-closed**: anything the LLM flags as suspicious is quarantined by
default rather than silently kept. Role-cleaning quarantines suspicious sessions; episode
review quarantines episodes it cannot confidently label as `real_qa` / `monologue` (one
of its buckets is `ad_ops`).

That fail-closed default would, however, throw away the livestream's *control / interaction*
talk (控场/互动 — 点赞、连麦节奏) along with the pure selling. So a dedicated **salvage**
step recovers it from the `ad_ops` quarantine
([`run_adops_salvage.py`](../zxf_training_data/bin/run_adops_salvage.py) →
[`apply_adops_salvage.py`](../zxf_training_data/bin/apply_adops_salvage.py)):

- **带货 policy.** The default is `--keep-ads`: selling talk (报链接/催单) is **kept
  verbatim** because selling is part of the livestream persona. The row is tagged
  `register=livestream_selling` so a trainer can filter or downweight it for a pure-QA
  model. (`--strip-ads` is the opposite mode; the flag is a mutually-exclusive group with
  a `set_defaults(keep_ads=True)`.) 控场/互动 talk is salvaged unconditionally.
- **Dedup on re-injection.** Salvage re-injects episodes *after* the main keep set is
  built, so `apply_adops_salvage.py` deduplicates on a message-text fingerprint against
  the already-kept set (`--kept`) and within the salvage run itself. This closed a bug
  (reported by the original run) where un-deduplicated salvage produced fully duplicate
  rows across splits.

---

## Final-ASR correction: corrections-only + apply-side guards

Stage 6 runs one more LLM pass for *semantic* ASR correction over the kept episodes, but
it is deliberately conservative on both the generate and apply sides.

**Generate side** ([`run_final_asr_corrections.py`](../zxf_training_data/bin/run_final_asr_corrections.py)):
run with `--corrections-only` so the model emits only `from → to` ops (with a
`message_index`, `confidence`, and `reason`), never a free-form rewrite. Use a
**non-reasoning** fast model (`LLM_MODEL_FAST`) here — reasoning models time out on the
long full-episode prompts. Ambiguous ops (where `from` is not unique in the target
message) are dropped rather than guessed at, and failed jobs are written to a separate
`.failed.jsonl` so they can be retried instead of being poisoned into the done-set.

**Apply side** ([`apply_final_asr_corrections.py`](../zxf_training_data/bin/apply_final_asr_corrections.py)):
the text is **recomputed locally from the ops** — the apply step never trusts the model's
`corrected_messages` wholesale. Each op passes through guards before it lands:

- per-op confidence floor `--min-op-confidence` (default **0.85**);
- the `from` string must occur **exactly once** in the target message, else the op is
  dropped as `ambiguous_or_missing` (no replace-first position guessing);
- `--max-ops` (default 24) — too many surviving ops keeps the row unchanged;
- `--max-change-ratio` (default 0.18) — too large a diff keeps the row unchanged.

`metadata.final_asr_review.correction_count` records the number of ops *actually applied*,
not the number proposed, and every applied op is written to a per-row audit log. Episodes
that already passed episode review but lack a final-ASR review are kept uncorrected under
`--keep-missing-review` (tagged `final_asr_review.source = "missing_review_kept"`) rather
than being discarded.

---

## Reproducibility: replay the caches → byte-identical, 0 LLM calls

[`rebuild_local.sh`](../zxf_training_data/rebuild_local.sh) is the concrete embodiment of
the two-stage architecture. It rebuilds every dataset as a pure, local Python data
transform:

- **Stage A** rebuilds episodes from the original term-corrected transcripts and applies
  the **cached** LLM results (episode review, base + salvage final-ASR corrections,
  salvage decisions, dialogue segmentation). Because the rebuild text is *exactly* what
  those caches were computed on, every `content_hash` matches — reported by the original
  run as **0 cache misses, 0 data loss, 0 LLM calls**, and output that is byte-identical
  to the canonical datasets (reported ~24s).
- **Stage B** applies the homophone dictionary to the built `*_rebuild` datasets.

The script ends with an inline verifier that checks the two structural invariants —
**straddling livestreams across splits = 0** and **cross-split duplicate rows = 0** —
across the merged_turn / uninterrupted / turn_level views, then asks you to promote the
`*_rebuild` dirs to canonical names manually.

> Note for this public repo: `rebuild_local.sh` needs the private data products / LLM
> caches (the `transcripts/` and `cleaning/*` artifacts), which are **not** in this repo.
> It is included as a faithful, runnable-on-the-server reference for the architecture, not
> as something you can run from a fresh clone. The cleaned dataset itself is published
> separately on [Hugging Face](https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data).

---

## Known limitations / by-design tradeoffs

These are structural properties of a style-first dataset built from real livestream ASR,
not bugs. All of them are addressable *at training time via metadata* without rebuilding
the data — the recommended mitigations follow.

1. **`register=livestream_selling` dominates.** Selling talk is intentionally kept (it is
   part of the persona), but a model trained on the full mix can learn to hallucinate
   报链接 in a pure-QA setting. The dataset does not pre-filter this for you.
2. **Monologue prompt collapse.** Monologue completions share a single topic-free prompt
   (e.g. "请用你的风格把这个话题讲透。"). Conditioning effectively degenerates, so the model
   can learn "fixed question → arbitrary topic." (The builder has a
   `--synthetic-questions` path to back-fill topicalized prompts with a teacher model.)
3. **ASR homophone long tail.** The Stage B dictionary covers only the *known,
   high-frequency* garbles (reported by the original run as ~22 rules). Low-frequency,
   scattered homophone errors are not all caught — this is the ceiling of ASR-sourced text,
   not a cleaning omission. Extend the dictionary or add teacher-model semantic correction
   to converge further.
4. **Low-confidence role bleed.** Rows with low `diarization_confidence` (reported by the
   original run as ~1.3% of rows below 0.6) can show role crosstalk and choppy
   segmentation — the caller's question bleeding into an assistant turn.

### How a trainer mitigates via metadata

Every row carries the metadata needed to subset the data without touching the pipeline:

- **Filter by `register`** — drop or downsample rows where
  `metadata.register == "livestream_selling"` to get a pure-QA model (mitigates #1). Keep
  them to train the livestream persona. Training two LoRAs (one per register) is a clean
  way to compare.
- **Weight by `sample_weight`** — `metadata.sample_weight` derives from
  `diarization_confidence` (and is further scaled down for monologue / synthetic types,
  e.g. `real_qa` floored at 0.35, `host_monologue_completion` capped at 0.45). Use it as a
  per-row loss weight to down-weight noisy rows (mitigates #2, #4).
- **Drop `diarization_confidence < 0.7`** — the simplest fix for role bleed: filter out
  the low-confidence tail entirely (mitigates #4).

Note that the reference trainer ([`train/train_style_lora.py`](../train/train_style_lora.py))
computes loss **only on the last assistant turn** (earlier turns are context); a
`sample_weight` consumer would scale that final-turn loss. As shipped, the trainer does not
yet read `register` or `sample_weight` — wiring those in is the highest-leverage
data-quality improvement available without a rebuild.

---

## Responsible use

This pipeline clones the *speaking style* of a real, identifiable public figure (张雪峰).
If you build on it, you are responsible for the legal and ethical obligations that come
with that: personality / publicity rights, name and likeness, consent for the source
material, the source platform's terms, and clear disclosure that any generated output is
AI-generated / synthetic. The dataset is style-only and carries no claim to factual
accuracy; do not present its output as statements by the real person.
