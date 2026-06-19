#!/usr/bin/env python3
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

ACK_RE = re.compile(r"^(嗯+|啊+|对+|是+|好+|可以|行|没错|不是|呃|哦)[，。！？!?\s]*$")
OPERATION_RE = re.compile(r"(接班老师|耳机|hello|Hello|麦|连麦|直播间|小黄车|客服)")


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


def review_label(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("label")


def review_decision(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("decision")


def clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def is_tiny_or_ack(text: str, min_chars: int) -> bool:
    text = clean_space(text)
    if len(text) < min_chars:
        return True
    return bool(ACK_RE.match(text))


def is_short_clarifying_question(text: str, max_chars: int) -> bool:
    text = clean_space(text)
    if len(text) > max_chars:
        return False
    if "？" not in text and "?" not in text:
        return False
    advice_markers = ("建议", "选", "报", "专业", "院校", "就业", "考研", "考公", "能走", "分数", "位次")
    return not any(marker in text for marker in advice_markers)


def keep_assistant_turn(text: str, min_chars: int, max_question_chars: int) -> tuple[bool, str | None]:
    text = clean_space(text)
    if not text:
        return False, "empty"
    if is_tiny_or_ack(text, min_chars):
        return False, "tiny_or_ack"
    if is_short_clarifying_question(text, max_question_chars):
        return False, "short_clarifying_question"
    if OPERATION_RE.search(text) and len(text) < 260:
        return False, "operation_chatter"
    return True, None


def collect_user_prompt(messages: list[dict], max_chars: int) -> str:
    user_parts: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        text = clean_space(message.get("content"))
        if not text or is_tiny_or_ack(text, 8):
            continue
        user_parts.append(text)

    if not user_parts:
        return ""
    first, *rest = user_parts
    prompt = first
    if rest:
        supplements = []
        used = len(prompt)
        for item in rest:
            if used + len(item) + 8 > max_chars:
                break
            supplements.append(item)
            used += len(item) + 8
        if supplements:
            prompt += "\n\n后续补充信息：\n" + "\n".join(f"- {item}" for item in supplements)
    return prompt[:max_chars].strip()


def build_uninterrupted_qa(row: dict, args: argparse.Namespace) -> dict | None:
    if not str(row.get("type") or "").startswith("real_qa"):
        return None
    if review_decision(row) != "keep" or review_label(row) not in {"real_qa", "multi_turn_qa"}:
        return None

    messages = row.get("messages") or []
    system = next((dict(m) for m in messages if m.get("role") == "system"), None)
    user_prompt = collect_user_prompt(messages, args.max_user_chars)
    if not user_prompt:
        return None

    kept_parts: list[str] = []
    skipped = Counter()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        keep, reason = keep_assistant_turn(
            str(message.get("content") or ""),
            min_chars=args.min_assistant_turn_chars,
            max_question_chars=args.max_clarifying_question_chars,
        )
        if keep:
            kept_parts.append(clean_space(message.get("content")))
        else:
            skipped[reason or "skipped"] += 1

    answer = "\n\n".join(kept_parts).strip()
    if len(answer) < args.min_answer_chars:
        return None

    out_messages = []
    if system:
        out_messages.append(system)
    out_messages.extend(
        [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": answer[: args.max_answer_chars].strip()},
        ]
    )
    metadata = dict(row.get("metadata") or {})
    metadata.update(
        {
            "source_view": "uninterrupted_sft",
            "parent_episode_id": row.get("id"),
            "parent_type": row.get("type"),
            "parent_content_hash": metadata.get("content_hash"),
            "merged_assistant_turns": len(kept_parts),
            "skipped_assistant_turns": dict(skipped),
            "user_prompt_chars": len(user_prompt),
            "assistant_answer_chars": len(out_messages[-1]["content"]),
        }
    )
    sample_id = f"{row.get('id')}_uninterrupted"
    metadata["content_hash"] = stable_hash(
        {
            "id": sample_id,
            "messages": out_messages,
            "parent_content_hash": metadata.get("parent_content_hash"),
        }
    )
    return {
        "id": sample_id,
        "type": "qa_uninterrupted_answer",
        "split": row.get("split"),
        "messages": out_messages,
        "metadata": metadata,
    }


def keep_monologue_row(row: dict) -> dict | None:
    if row.get("type") != "host_monologue_completion":
        return None
    if review_decision(row) != "keep" or review_label(row) != "host_monologue":
        return None
    out = dict(row)
    out["id"] = f"{row.get('id')}_completion"
    out.setdefault("metadata", {})["source_view"] = "uninterrupted_sft"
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
    parser = argparse.ArgumentParser(description="Build de-interrupted SFT rows from reviewed ZXF episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-assistant-turn-chars", type=int, default=24)
    parser.add_argument("--max-clarifying-question-chars", type=int, default=120)
    parser.add_argument("--min-answer-chars", type=int, default=180)
    parser.add_argument("--max-answer-chars", type=int, default=6000)
    parser.add_argument("--max-user-chars", type=int, default=1800)
    parser.add_argument("--no-monologues", action="store_true")
    args = parser.parse_args()

    in_path = args.messages or args.root / "datasets_final_terms_asr_corrected" / "all_messages.jsonl"
    out_dir = args.out_dir or args.root / "datasets_final_terms_asr_corrected_uninterrupted"
    rows = list(read_jsonl(in_path))

    qa_rows: list[dict] = []
    monologue_rows: list[dict] = []
    for row in rows:
        qa = build_uninterrupted_qa(row, args)
        if qa:
            qa_rows.append(qa)
        if not args.no_monologues:
            monologue = keep_monologue_row(row)
            if monologue:
                monologue_rows.append(monologue)

    # Content-level dedup: the same episode can be ingested twice under
    # different ids (different turn_ids -> different content_hash), and without
    # this the two copies can land in different splits as exact-duplicate text.
    def messages_fingerprint(messages: list[dict]) -> str:
        body = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in messages if m.get("role") != "system")
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def dedup_rows(items: list[dict], seen: set[str]) -> tuple[list[dict], int]:
        out, dropped = [], 0
        for item in items:
            fp = messages_fingerprint(item.get("messages") or [])
            if fp in seen:
                dropped += 1
                continue
            seen.add(fp)
            out.append(item)
        return out, dropped

    seen_fingerprints: set[str] = set()
    qa_rows, dropped_duplicate_qa = dedup_rows(qa_rows, seen_fingerprints)
    monologue_rows, dropped_duplicate_monologues = dedup_rows(monologue_rows, seen_fingerprints)

    all_rows = qa_rows + monologue_rows
    write_jsonl(out_dir / "qa_uninterrupted_messages.jsonl", qa_rows)
    write_jsonl(out_dir / "monologue_messages.jsonl", monologue_rows)
    write_jsonl(out_dir / "all_messages.jsonl", all_rows)
    for split in ["train", "valid", "test"]:
        write_jsonl(out_dir / f"{split}_messages.jsonl", (row for row in all_rows if row.get("split") == split))

    summary = {
        "created_at": now_ts(),
        "input": str(in_path),
        "input_rows": len(rows),
        "qa_uninterrupted_messages": len(qa_rows),
        "monologue_messages": len(monologue_rows),
        "dropped_duplicate_qa": dropped_duplicate_qa,
        "dropped_duplicate_monologues": dropped_duplicate_monologues,
        "all_messages": len(all_rows),
        "rows_by_split": dict(Counter(row.get("split") for row in all_rows)),
        "rows_by_type": dict(Counter(row.get("type") for row in all_rows)),
        "min_assistant_turn_chars": args.min_assistant_turn_chars,
        "max_clarifying_question_chars": args.max_clarifying_question_chars,
        "min_answer_chars": args.min_answer_chars,
        "max_answer_chars": args.max_answer_chars,
        "max_user_chars": args.max_user_chars,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
