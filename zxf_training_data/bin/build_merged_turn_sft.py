#!/usr/bin/env python3
"""Build a merged-turn SFT view driven by LLM dialogue-structure labels.

Two problems this fixes versus the existing views:

- ``turn_level`` explodes every raw assistant fragment into its own target.
  Because a single Zhang Xuefeng answer is often chopped into several fragments
  by a parent back-channel ("嗯", "对", "家长"), the model learns to stop after
  one or two sentences (the "answers half and stops" bug).
- ``uninterrupted`` merges every assistant turn into one answer AND collapses
  every user turn (including elicited supplements) into a single rich prompt,
  so a short standalone question at inference time is out of distribution.

Instead of brittle heuristics, this builder consumes per-message structure
labels produced by run_dialog_segmentation.py (the LLM labels; it does not
rewrite text). Using those labels it:

1. Drops user ``interjection`` and ``echo`` messages. ``echo`` is an ASR
   mis-cut where a fragment of Zhang Xuefeng's own line leaked into the user
   turn; dropping it lets the surrounding answer stitch cleanly. Assistant
   turns are kept in full — speaker diarization plus voiceprint verification
   already isolated Zhang Xuefeng, so his selling / "点赞点到X万" / calling the
   co-host "接班老师" up as an example are all his own words and stay.
2. Stitches consecutive assistant ``zxf`` fragments (split apart by a dropped
   interjection/echo) back into one complete answer.
3. Merges user ``supplement`` messages into the preceding ``new_question`` so
   the question carries its real follow-up context. If two retained user turns
   become adjacent after filtering, they are also merged because no assistant
   reply separates them in the trainable conversation.
4. Explodes the cleaned conversation into turn-level samples. The first sample
   is ``system + opening question -> full answer``, directly teaching the model
   to answer simple standalone questions well; later samples carry genuine
   multi-turn history.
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


def review_label(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("label")


def review_decision(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("decision")


def load_segmentation(path: Path) -> dict[str, dict[int, str]]:
    """Map content_hash -> {message_index: label}, skipping error rows."""
    mapping: dict[str, dict[int, str]] = {}
    if not path.exists():
        return mapping
    for row in read_jsonl(path):
        if row.get("error"):
            continue
        key = str(row.get("content_hash") or "")
        labels = {int(item["index"]): str(item["label"]) for item in row.get("labels") or []}
        if key and labels:
            mapping[key] = labels
    return mapping


def char_overlap_ratio(a: str, b: str) -> float:
    """Fraction of the shorter string's char trigrams also present in the other.

    Used only to catch ASR echo: a tiny assistant fragment that just parrots the
    user line right before it. It is deliberately blunt so it cannot fire on
    Zhang Xuefeng's own short retorts (which never字面-repeat the question).
    """
    def grams(s: str) -> set[str]:
        s = re.sub(r"[\s，。！？、,.!?]", "", s)
        return {s[i : i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / min(len(ga), len(gb))


def is_assistant_echo(text: str, prev_user_text: str | None, max_chars: int = 15, min_overlap: float = 0.8) -> bool:
    """An assistant fragment that is just an ASR echo of the preceding user turn.

    Both conditions must hold: it is very short AND it almost verbatim repeats
    the user line. This protects against mis-cut openers like the parent's
    "我是河北高三的。" leaking onto the assistant side, without ever touching a
    genuine short Zhang Xuefeng reply.
    """
    if not prev_user_text:
        return False
    if len(text) > max_chars:
        return False
    return char_overlap_ratio(text, prev_user_text) >= min_overlap


def stitch_with_labels(row: dict, labels: dict[int, str]) -> tuple[dict | None, list[dict]]:
    """Build (system, body) of complete turns using LLM structure labels.

    Drops interjection/echo on the user side, stitches answer fragments, folds
    supplements into the preceding question, and drops the rare assistant-side
    ASR echo (a tiny fragment parroting the user line just before it).
    """
    messages = row.get("messages") or []
    system = next((dict(m) for m in messages if m.get("role") == "system"), None)
    body: list[dict] = []
    last_raw_user_text: str | None = None
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        label = labels.get(index)
        if label is None:
            # Unlabeled message: be conservative and skip it rather than guess.
            continue
        text = clean_space(message.get("content"))
        if not text:
            continue
        if role == "user":
            last_raw_user_text = text
            if label in {"interjection", "echo"}:
                continue
            if body and body[-1]["role"] == "user":
                body[-1]["content"] = f"{body[-1]['content']}\n{text}"
            else:  # new_question, or supplement with no question to attach to
                body.append({"role": "user", "content": text})
        else:  # assistant: diarization + voiceprint already isolated ZXF, keep all
            # Guard against ASR echo wrongly cut onto the assistant side.
            if is_assistant_echo(text, last_raw_user_text):
                continue
            if body and body[-1]["role"] == "assistant":
                body[-1]["content"] = f"{body[-1]['content']}\n\n{text}"
            else:
                body.append({"role": "assistant", "content": text})
    return system, body


def explode_merged_row(row: dict, labels: dict[int, str], args: argparse.Namespace) -> list[dict]:
    system, body = stitch_with_labels(row, labels)
    out: list[dict] = []
    history: list[dict] = []
    assistant_index = 0
    user_seen = 0
    for message in body:
        history.append(message)
        if message["role"] == "user":
            user_seen += 1
            continue
        if user_seen == 0:
            continue
        if len(message["content"]) < args.min_answer_chars:
            continue
        assistant_index += 1
        sample_messages: list[dict] = []
        if system:
            sample_messages.append(dict(system))
        sample_messages.extend(dict(item) for item in history)
        sample_messages[-1]["content"] = sample_messages[-1]["content"][: args.max_answer_chars].strip()

        metadata = dict(row.get("metadata") or {})
        metadata.update(
            {
                "source_view": "merged_turn_sft",
                "parent_episode_id": row.get("id"),
                "parent_type": row.get("type"),
                "parent_content_hash": metadata.get("content_hash"),
                "merged_turn_index": assistant_index,
                "user_messages_seen": user_seen,
            }
        )
        sample_id = f"{row.get('id')}_merged_{assistant_index:03d}"
        metadata["content_hash"] = stable_hash(
            {
                "id": sample_id,
                "messages": sample_messages,
                "parent_content_hash": metadata.get("parent_content_hash"),
            }
        )
        out.append(
            {
                "id": sample_id,
                "type": "qa_merged_turn",
                "split": row.get("split"),
                "messages": sample_messages,
                "metadata": metadata,
            }
        )
    return out


def keep_monologue_row(row: dict) -> dict | None:
    if row.get("type") != "host_monologue_completion":
        return None
    if review_decision(row) != "keep" or review_label(row) != "host_monologue":
        return None
    out = dict(row)
    out["id"] = f"{row.get('id')}_completion"
    out.setdefault("metadata", {})["source_view"] = "merged_turn_sft"
    out["metadata"]["parent_episode_id"] = row.get("id")
    out["metadata"]["parent_type"] = row.get("type")
    out["metadata"]["parent_content_hash"] = out["metadata"].get("content_hash")
    out["metadata"]["content_hash"] = stable_hash(
        {
            "id": out["id"],
            "messages": out.get("messages") or [],
            "parent_content_hash": out["metadata"].get("parent_content_hash"),
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a merged-turn SFT view from LLM dialogue-structure labels.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--segmentation", type=Path, help="dialog_segmentation.jsonl from run_dialog_segmentation.py")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-answer-chars", type=int, default=180)
    parser.add_argument("--max-answer-chars", type=int, default=6000)
    parser.add_argument("--no-monologues", action="store_true")
    args = parser.parse_args()

    in_path = args.messages or args.root / "datasets_final_terms_asr_corrected" / "all_messages.jsonl"
    seg_path = args.segmentation or args.root / "cleaning" / "dialog_segmentation.jsonl"
    out_dir = args.out_dir or args.root / "datasets_final_terms_asr_corrected_merged_turn"

    segmentation = load_segmentation(seg_path)
    if not segmentation:
        raise SystemExit(f"no segmentation labels loaded from {seg_path}; run run_dialog_segmentation.py first")

    rows = list(read_jsonl(in_path))
    qa_by_parent: dict[str, list[dict]] = {}
    monologue_rows: list[dict] = []
    parent_qa_ids = set()
    missing_segmentation = 0
    for row in rows:
        is_qa = str(row.get("type") or "").startswith("real_qa") and review_decision(row) == "keep" and review_label(row) in {"real_qa", "multi_turn_qa"}
        if is_qa:
            labels = segmentation.get(episode_key(row))
            if labels is None:
                missing_segmentation += 1
            else:
                exploded = explode_merged_row(row, labels, args)
                if exploded:
                    parent_qa_ids.add(row.get("id"))
                    qa_by_parent[row.get("id")] = exploded
        if not args.no_monologues:
            monologue = keep_monologue_row(row)
            if monologue:
                monologue_rows.append(monologue)

    # Content-level dedup to prevent train/valid/test leakage from episodes that
    # were ingested twice under different ids. QA is deduped per parent (the whole
    # multi-turn group shares one fingerprint, so it stays intact and in one
    # split); monologues are deduped per row. We keep the first occurrence.
    def messages_fingerprint(messages: list[dict]) -> str:
        body = "\n".join(f"{m['role']}:{m['content']}" for m in messages if m.get("role") != "system")
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    qa_rows: list[dict] = []
    dropped_dup_parents = 0
    seen_qa: set[str] = set()
    for parent_id, group in qa_by_parent.items():
        # Fingerprint the first turn (the shared opening question + answer). Two
        # ingests of the same call may expand to a different number of later
        # turns, but their turn-1 prefix is identical, so this reliably catches
        # duplicate source episodes regardless of how many turns they produced.
        first = min(group, key=lambda r: (r.get("metadata") or {}).get("merged_turn_index", 1))
        fp = messages_fingerprint(first["messages"])
        if fp in seen_qa:
            dropped_dup_parents += 1
            parent_qa_ids.discard(parent_id)
            continue
        seen_qa.add(fp)
        qa_rows.extend(group)

    qa_message_fingerprints = {messages_fingerprint(row["messages"]) for row in qa_rows}
    deduped_monologues: list[dict] = []
    dropped_dup_monologues = 0
    dropped_cross_type_monologues = 0
    seen_mono: set[str] = set()
    for row in monologue_rows:
        fp = messages_fingerprint(row["messages"])
        if fp in seen_mono:
            dropped_dup_monologues += 1
            continue
        if fp in qa_message_fingerprints:
            dropped_cross_type_monologues += 1
            continue
        seen_mono.add(fp)
        deduped_monologues.append(row)
    monologue_rows = deduped_monologues

    all_rows = qa_rows + monologue_rows
    write_jsonl(out_dir / "qa_merged_turn_messages.jsonl", qa_rows)
    write_jsonl(out_dir / "monologue_messages.jsonl", monologue_rows)
    write_jsonl(out_dir / "all_messages.jsonl", all_rows)
    for split in ["train", "valid", "test"]:
        write_jsonl(out_dir / f"{split}_messages.jsonl", (row for row in all_rows if row.get("split") == split))

    first_turn = sum(1 for row in qa_rows if (row.get("metadata") or {}).get("merged_turn_index") == 1)
    summary = {
        "created_at": now_ts(),
        "input": str(in_path),
        "segmentation": str(seg_path),
        "input_rows": len(rows),
        "parent_qa_episodes": len(parent_qa_ids),
        "qa_episodes_missing_segmentation": missing_segmentation,
        "qa_merged_turn_messages": len(qa_rows),
        "first_turn_simple_question_samples": first_turn,
        "dropped_duplicate_qa_parents": dropped_dup_parents,
        "dropped_duplicate_monologues": dropped_dup_monologues,
        "dropped_cross_type_monologues": dropped_cross_type_monologues,
        "monologue_messages": len(monologue_rows),
        "all_messages": len(all_rows),
        "rows_by_split": dict(Counter(row.get("split") for row in all_rows)),
        "rows_by_type": dict(Counter(row.get("type") for row in all_rows)),
        "min_answer_chars": args.min_answer_chars,
        "max_answer_chars": args.max_answer_chars,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
