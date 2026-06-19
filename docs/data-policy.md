# Data & Responsible-Use Policy

This document defines how the pipeline treats the data, why it cleans the way it
does, what the published artifacts do and do not contain, and the legal/ethical
obligations that come with cloning the speaking style of a real, identifiable
public figure. Read it before you train, publish, or deploy anything derived from
this project.

See also: [`../NOTICE`](../NOTICE) (scope of this repo + third-party components),
[`../LICENSE`](../LICENSE) (Apache-2.0), and
[`../examples/sample_messages.jsonl`](../examples/sample_messages.jsonl)
(schema-accurate synthetic example).

---

## 1. The goal is style/persona fidelity, not factual accuracy

The model this pipeline feeds is the **base layer of a digital-human livestream
persona** (张雪峰, a Chinese 高考/志愿 education streamer). Its output is spoken via
TTS / an avatar. The SFT corpus is therefore engineered to carry **voice and
long-form coherence**, not facts.

- Facts are expected to be injected **downstream** (RAG / a written script /
  retrieval at inference time). The fine-tune should make the model *sound like
  the persona* and *stay coherent over multi-turn, long answers*.
- This is an explicit design decision, not a limitation we forgot to fix. Do not
  treat outputs as factual; in any deployment, facts should come from a verified
  source, not from the persona weights.

### Concrete cleaning consequences

Because the objective is register fidelity, the cleaning stages are deliberately
conservative. Every rule below follows from "keep the voice, strip only real
noise."

- **Keep the spoken register.** Fillers and discourse markers (各位朋友, 对吧,
  懂我意思吧), code-switching (sorry, run), and intentional rhetorical repetition
  are *signal*, not noise. They are preserved verbatim.
- **Do NOT normalize spoken → written text.** No rewriting colloquial phrasing
  into formal prose, no sentence "cleanup," no summarization. General LLM
  rewrites are rejected by design.
- **Strip only real noise.** Two categories qualify:
  1. **ASR homophone errors** — the recognizer heard the wrong same-sounding
     word (e.g. 负分/复分 → 赋分, where 赋分 is the actual Gaokao term).
  2. **Pathological stutters** — broken-record ASR artifacts and dysfluent
     fragments that carry no meaning.
- **Distinguish intentional repetition from stutters.** Rhetorical repetition
  ("我跟你讲，我跟你讲啊…") is part of how the persona speaks and is **kept**. A
  pathological ASR stutter (the same token machine-repeated) is noise and is
  removed. When in doubt, the pipeline keeps the text.
- **All corrections are exact, reproducible `from -> to` local replacements.**
  Term correction (stage 4), final ASR semantic correction (stage 6), and the
  Stage-B expert dictionary all recompute text locally from explicit replacement
  ops, so every change is auditable, reversible, and idempotent. Free-form model
  rewrites are never applied to training text.

---

## 2. Register policy: livestream selling and 控场/互动 talk

Selling talk and livestream operation talk are part of this persona. The policy
is to **keep them and label them**, so a downstream consumer can choose what to
train on.

- **控场/互动 talk is salvaged unconditionally.** Livestream floor-control and
  audience-interaction talk (点赞, 连麦节奏, pacing asides) is recovered from the
  `ad_ops` quarantine because it is core to the livestream persona's "soul." The
  salvage step (`run_adops_salvage.py` → `apply_adops_salvage.py`) never rewrites
  text; it only re-types and re-injects episodes.
- **带货 (selling) talk is kept and tagged.** The salvage run uses `--keep-ads`
  (the default): selling spans (报链接, 下单, 催单) are detected but **not
  deleted**, and the whole row is stamped `register=livestream_selling`. Selling
  is part of the streamer's persona, so for a digital-human base model it belongs
  in the corpus.
- **Everything else is tagged `register=qa`** (or `standard`).

### How to get a pure-QA subset

The `register` field on each row is your filter. The training script does **not**
currently read `register`, so you select the subset yourself before training:

- **Filter:** drop every row where `metadata.register == "livestream_selling"`
  to get a selling-free QA corpus.
- **Downweight:** instead of dropping, keep the rows but lower their loss weight,
  if you want the persona to still be *able* to do selling while biasing toward QA.
- **Two datasets:** rebuild once with selling kept and once filtered out, and
  train (or mix) two LoRA adapters — a livestream-selling variant and a pure-QA
  variant.

Two related metadata fields help here:

- `sample_weight` equals the row's `diarization_confidence`. Low-confidence rows
  (< ~0.7) have more role cross-talk; downweight or drop them.
- `episode_review.label` (`real_qa` / `monologue` / `ad_ops` / …) lets you slice
  by content type independently of `register`.

See the schema in [`../examples/sample_messages.jsonl`](../examples/sample_messages.jsonl)
for the exact field names — do not invent others.

---

## 3. Data provenance

- The dataset is **derived from recordings of a real, identifiable public
  figure** (张雪峰) — livestream and call-in audio. It was produced by running
  the stages in this repo: audio prep → NeMo diarization (host→assistant,
  caller→user) → role-aware ASR → role/term cleaning → episode building and
  review → ASR semantic correction → ad-ops salvage → dialogue segmentation →
  SFT views, with a final deterministic expert-dictionary pass (Stage B).
- Because the source is third-party recorded speech, **the recordings carry the
  rights of their speakers, publishers, and platforms.** Provenance does not
  transfer those rights to you. See section 5.
- Splits are cut at **livestream-session level** (`source_run_key`), so there is
  no leakage of the same stream across train/valid/test. This is a quality
  property of the dataset, not a rights statement.

---

## 4. What is and is NOT in this repository

This repository is **code, configuration, and documentation only.** The
authoritative scope statement is [`../NOTICE`](../NOTICE); in summary:

**Present in this repo:** the pipeline source (audio prep, diarization, cleaning,
dataset build, training, optional serving), configuration with repo-relative
defaults, a `.env.example`, and a single **synthetic** schema example.

**NOT present in this repo:**

- any raw or processed **audio**,
- any **ASR transcripts** derived from third-party recordings,
- any built **datasets** / JSONL splits,
- trained **model weights** or LoRA adapters,
- any **API keys, credentials, server hostnames, or absolute server paths**.

The cleaned SFT dataset produced by this pipeline is published **separately** on
the Hugging Face Hub:
<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>

> Note on reproducibility: `zxf_training_data/rebuild_local.sh` is included as a
> reference illustration of the two-stage (probabilistic caches + deterministic
> dictionary) architecture. It depends on private data products and LLM caches
> (transcripts + `cleaning/*`) that are **not** in this repo, so it is not
> runnable from a fresh clone.

---

## 5. Responsible use and impersonation

This project produces a model that **imitates the speaking style of a real,
identifiable person.** Voice- and persona-cloning carries real legal and ethical
obligations. Read this section as binding guidance for any use of the code or the
published dataset.

- **Personality & publicity rights / name & likeness.** A real person's voice,
  speaking style, name, and likeness can be protected (personality rights,
  rights of publicity, and analogous protections under PRC and other law).
  Cloning the persona of a named individual can infringe those rights even when
  you only train on style. Cloning style does not make the result unattributable.
- **Consent for source material.** You are responsible for the rights to your
  source recordings — copyright, the speaker's and platform's terms, and any
  consent required to record, transcribe, and train on that audio. Having a copy
  of a recording is not the same as having the right to use it for model
  training or deployment.
- **Platform & policy compliance.** Livestream platforms, model hubs, app
  stores, and TTS/avatar providers have their own rules on synthetic media,
  impersonation, and AI-generated content. Comply with all of them, plus
  applicable local law (including AI-generated-content labeling requirements).
- **Mandatory disclosure that output is synthetic.** Any deployment must clearly
  and conspicuously disclose that the generated speech/avatar is **AI-generated
  and synthetic**, and is **not** the real person speaking. Do not present
  outputs as statements by the real individual. Do not use this to deceive,
  defraud, defame, or impersonate.
- **You are responsible for your source rights and your use.** The authors and
  contributors provide this pipeline as-is for research and engineering. Using
  it to build, publish, or operate a persona model — and securing every right,
  consent, license, and disclosure that entails — is **your** responsibility.

This software is licensed under **Apache-2.0** (see [`../LICENSE`](../LICENSE)).
The license grants you rights **in the code**; it grants no rights in any
third party's voice, likeness, recordings, or persona, and it disclaims
warranties and liability. The Responsible-use notice in [`../NOTICE`](../NOTICE)
is part of the project's distribution terms — keep it with any redistribution.
