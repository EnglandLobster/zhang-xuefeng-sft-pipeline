#!/usr/bin/env python3
"""Apply ad_ops salvage decisions: strip selling spans, re-inject the soul.

Consumes cleaning/adops_salvage.jsonl (from run_adops_salvage.py) and the
quarantined episodes (datasets_final_terms/episode_quarantine.jsonl). For each
salvaged episode it:

1. Deletes the LLM-quoted ``drops`` spans verbatim from each assistant turn
   (no rewriting), then drops now-empty / trivial turns and dangling user
   turns so the conversation stays well-formed.
2. Re-types the episode from ``salvage_label`` and stamps
   ``metadata.episode_review = {decision: keep, ...}`` so it flows through the
   downstream filters in build_merged_turn_sft.py.
3. Recomputes ``metadata.content_hash`` (content changed) and keeps the
   original ``split`` so no train/valid/test leakage is introduced.
4. Dedups against the already-kept dataset (``--kept``) and within the salvage
   output itself: the quarantine can contain a second ingest of an episode that
   was kept under a different id, and salvaging it would put near-identical
   text in two splits.

Ads policy: the default is ``--keep-ads`` (selling talk is part of the
livestream persona; rows are tagged ``register=livestream_selling`` so a
pure-QA dataset can filter them). ``--strip-ads`` deletes the quoted spans and
discards pure-ad episodes instead.

QA episodes still need per-message structure labels to pass
build_merged_turn_sft.py's segmentation gate, so they are written to a
separate file (run_dialog_segmentation.py is then run on it). Monologues need
no segmentation and are ready to merge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))

SYSTEM_TEXT = "你是张雪峰，按张雪峰本人风格回答升学规划、专业选择、就业和考研相关问题。"
MONOLOGUE_USER_PROMPT = "请用你的风格把这个话题讲透。"

QA_LABELS = {"real_qa", "multi_turn_qa"}


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp.replace(path)
    return count


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def stable_hash(payload: dict) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def episode_key(row: dict) -> str:
    return str((row.get("metadata") or {}).get("content_hash") or row.get("id") or "")


def apply_drops(messages: list[dict], drops: list[dict]) -> list[dict]:
    """Delete each drop span verbatim from its message; keep role/order."""
    by_idx: dict[int, list[str]] = {}
    for d in drops:
        by_idx.setdefault(int(d["message_index"]), []).append(str(d["span"]))
    out = []
    for index, message in enumerate(messages):
        content = str(message.get("content") or "")
        for span in sorted(by_idx.get(index, []), key=len, reverse=True):
            content = content.replace(span, "", 1)
        out.append({"role": message.get("role"), "content": clean_space(content)})
    return out


def rebuild_qa(messages: list[dict], min_answer_chars: int) -> list[dict] | None:
    """Keep system + well-formed user/assistant turns after span removal."""
    system = next((m for m in messages if m.get("role") == "system"), None)
    body = [m for m in messages if m.get("role") in {"user", "assistant"} and m.get("content")]
    # Drop leading assistant-with-no-question and trailing dangling user.
    # Require at least one user->assistant pair with a substantive answer.
    kept: list[dict] = []
    for m in body:
        if not m["content"]:
            continue
        if kept and kept[-1]["role"] == m["role"]:
            kept[-1]["content"] = f"{kept[-1]['content']}\n\n{m['content']}"
        else:
            kept.append(dict(m))
    # must contain a user then assistant somewhere with a long enough answer
    has_pair = any(
        kept[i]["role"] == "user" and kept[i + 1]["role"] == "assistant" and len(kept[i + 1]["content"]) >= min_answer_chars
        for i in range(len(kept) - 1)
    )
    if not has_pair:
        return None
    result = ([system] if system else [{"role": "system", "content": SYSTEM_TEXT}]) + kept
    return result


def rebuild_monologue(messages: list[dict], min_answer_chars: int) -> list[dict] | None:
    """Merge all assistant content into one monologue completion."""
    parts = [m["content"] for m in messages if m.get("role") == "assistant" and m.get("content")]
    answer = clean_space("\n\n".join(parts))
    if len(answer) < min_answer_chars:
        return None
    return [
        {"role": "system", "content": SYSTEM_TEXT},
        {"role": "user", "content": MONOLOGUE_USER_PROMPT},
        {"role": "assistant", "content": answer},
    ]


def build_salvaged_row(quar_row: dict, salvage: dict, args: argparse.Namespace) -> dict | None:
    label = salvage["salvage_label"]
    drops = salvage.get("drops") or []

    if args.keep_ads:
        # Selling talk is part of ZXF's soul (user's call): keep every word,
        # never delete drops. We only use salvage_label to type the episode and
        # we tag it so the selling register can be filtered later if a purely
        # text-QA model is wanted. "discard" (LLM thought nothing survives after
        # removing ads) becomes a selling monologue here, since the ads ARE the
        # content we want for the digital-human base model.
        messages = [dict(m) for m in (quar_row.get("messages") or [])]
        has_ads = len(drops) > 0 or label == "discard"
        if label in QA_LABELS:
            out_messages = rebuild_qa(messages, args.min_answer_chars)
            out_type = "real_qa_multi_turn"
            review_label = "multi_turn_qa" if label == "multi_turn_qa" else "real_qa"
        else:  # host_monologue or discard -> selling monologue
            out_messages = rebuild_monologue(messages, args.min_answer_chars)
            out_type = "host_monologue_completion"
            review_label = "host_monologue"
        register = "livestream_selling" if has_ads else "standard"
    else:
        if label == "discard":
            return None
        cleaned = apply_drops(quar_row.get("messages") or [], drops)
        if label in QA_LABELS:
            out_messages = rebuild_qa(cleaned, args.min_answer_chars)
            out_type = "real_qa_multi_turn"
            review_label = "multi_turn_qa" if label == "multi_turn_qa" else "real_qa"
        else:  # host_monologue
            out_messages = rebuild_monologue(cleaned, args.min_answer_chars)
            out_type = "host_monologue_completion"
            review_label = "host_monologue"
        register = "standard"
    if not out_messages:
        return None

    metadata = dict(quar_row.get("metadata") or {})
    parent_hash = metadata.get("content_hash")
    metadata["episode_review"] = {
        "decision": "keep",
        "label": review_label,
        "confidence": salvage.get("confidence", 0.0),
        "evidence": salvage.get("evidence", ""),
        "source": "adops_salvage",
    }
    metadata["register"] = register
    metadata["adops_salvage"] = {
        "parent_content_hash": parent_hash,
        "keep_ads": args.keep_ads,
        "ad_spans_detected": len(drops),
        "ad_spans_removed": 0 if args.keep_ads else len(drops),
        "original_salvage_label": label,
        "model": salvage.get("model"),
    }
    sample_id = f"{quar_row.get('id')}_salvaged"
    metadata["content_hash"] = stable_hash({"id": sample_id, "messages": out_messages, "parent": parent_hash})
    metadata.pop("episode_review_match", None)
    metadata.pop("final_asr_review", None)
    return {
        "id": sample_id,
        "type": out_type,
        "split": quar_row.get("split"),
        "messages": out_messages,
        "metadata": metadata,
    }


def messages_fingerprint(messages: list[dict]) -> str:
    body = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in messages or [] if m.get("role") != "system")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply ad_ops salvage decisions (see module docstring for the ads policy).")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--quarantine", type=Path)
    parser.add_argument("--salvage", type=Path)
    parser.add_argument("--kept", type=Path, help="Already-kept dataset to dedup against (default: datasets_final_terms_asr_corrected/all_messages.jsonl).")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-answer-chars", type=int, default=180)
    ads = parser.add_mutually_exclusive_group()
    ads.add_argument(
        "--keep-ads",
        dest="keep_ads",
        action="store_true",
        help="Keep ZXF's selling talk verbatim and tag register=livestream_selling (default).",
    )
    ads.add_argument(
        "--strip-ads",
        dest="keep_ads",
        action="store_false",
        help="Delete selling spans, drop pure-ad episodes.",
    )
    parser.set_defaults(keep_ads=True)
    args = parser.parse_args()

    quarantine_path = args.quarantine or args.root / "datasets_final_terms" / "episode_quarantine.jsonl"
    salvage_path = args.salvage or args.root / "cleaning" / "adops_salvage.jsonl"
    kept_path = args.kept or args.root / "datasets_final_terms_asr_corrected" / "all_messages.jsonl"
    out_dir = args.out_dir or args.root / "cleaning" / "salvaged_episodes"

    quar_by_hash = {episode_key(r): r for r in read_jsonl(quarantine_path)}
    salvage_rows = [r for r in read_jsonl(salvage_path) if not r.get("error")]
    kept_fingerprints = set()
    if kept_path.exists():
        kept_fingerprints = {messages_fingerprint(r.get("messages") or []) for r in read_jsonl(kept_path)}

    qa_rows: list[dict] = []
    mono_rows: list[dict] = []
    discarded = 0
    dropped_empty = 0
    selling_rows = 0
    dropped_duplicate_of_kept = 0
    dropped_duplicate_salvage = 0
    seen_fingerprints: set[str] = set()
    for s in salvage_rows:
        quar = quar_by_hash.get(str(s.get("content_hash")))
        if not quar:
            continue
        sal = dict(s.get("salvage") or {})
        sal["model"] = s.get("model")
        # In strip-ads mode, discard pure-ad episodes. In keep-ads mode they are
        # kept as selling monologues (the ads are the wanted content).
        if not args.keep_ads and sal.get("salvage_label") == "discard":
            discarded += 1
            continue
        row = build_salvaged_row(quar, sal, args)
        if not row:
            dropped_empty += 1
            continue
        # The quarantine can hold a second ingest of an episode that was kept
        # under a different id (different turn_ids -> different content_hash),
        # so dedup on message text against the kept set and within this run.
        fp = messages_fingerprint(row.get("messages") or [])
        if fp in kept_fingerprints:
            dropped_duplicate_of_kept += 1
            continue
        if fp in seen_fingerprints:
            dropped_duplicate_salvage += 1
            continue
        seen_fingerprints.add(fp)
        if (row.get("metadata") or {}).get("register") == "livestream_selling":
            selling_rows += 1
        if row["type"] == "host_monologue_completion":
            mono_rows.append(row)
        else:
            qa_rows.append(row)

    write_jsonl(out_dir / "salvaged_qa.jsonl", qa_rows)
    write_jsonl(out_dir / "salvaged_monologues.jsonl", mono_rows)
    write_jsonl(out_dir / "all_salvaged.jsonl", qa_rows + mono_rows)

    salvaged_chars = sum(
        len(m["content"]) for row in (qa_rows + mono_rows) for m in row["messages"] if m["role"] == "assistant"
    )
    summary = {
        "created_at": now_ts(),
        "quarantine": str(quarantine_path),
        "salvage": str(salvage_path),
        "keep_ads": args.keep_ads,
        "kept_dataset": str(kept_path),
        "salvage_rows": len(salvage_rows),
        "salvaged_qa": len(qa_rows),
        "salvaged_monologues": len(mono_rows),
        "livestream_selling_tagged": selling_rows,
        "discarded_pure_ad": discarded,
        "dropped_too_short": dropped_empty,
        "dropped_duplicate_of_kept": dropped_duplicate_of_kept,
        "dropped_duplicate_salvage": dropped_duplicate_salvage,
        "salvaged_assistant_chars": salvaged_chars,
        "rows_by_split": dict(Counter(r.get("split") for r in (qa_rows + mono_rows))),
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
