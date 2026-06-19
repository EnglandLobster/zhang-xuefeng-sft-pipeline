#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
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


def split_history(messages: list[dict], max_history_messages: int) -> list[dict]:
    if max_history_messages <= 0 or len(messages) <= max_history_messages:
        return [dict(item) for item in messages]
    system = [messages[0]] if messages and messages[0].get("role") == "system" else []
    body = messages[1:] if system else messages
    keep_body = body[-max(1, max_history_messages - len(system)) :]
    return [dict(item) for item in system + keep_body]


def review_label(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("label")


def review_decision(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("decision")


def explode_qa_row(row: dict, max_history_messages: int) -> list[dict]:
    if not str(row.get("type") or "").startswith("real_qa"):
        return []
    if review_decision(row) != "keep" or review_label(row) not in {"real_qa", "multi_turn_qa"}:
        return []

    messages = row.get("messages") or []
    history: list[dict] = []
    out = []
    assistant_index = 0
    user_seen = 0
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if not role or not content:
            continue
        history.append({"role": role, "content": content})
        if role == "user":
            user_seen += 1
        if role != "assistant" or user_seen == 0:
            continue
        assistant_index += 1
        sample_messages = split_history(history, max_history_messages)
        metadata = dict(row.get("metadata") or {})
        metadata.update(
            {
                "source_view": "turn_level_sft",
                "parent_episode_id": row.get("id"),
                "parent_type": row.get("type"),
                "parent_content_hash": metadata.get("content_hash"),
                "qa_assistant_turn_index": assistant_index,
                "qa_user_messages_seen": user_seen,
                "max_history_messages": max_history_messages,
            }
        )
        sample_id = f"{row.get('id')}_assistant_{assistant_index:03d}"
        payload = {
            "id": sample_id,
            "type": "qa_turn",
            "split": row.get("split"),
            "messages": sample_messages,
            "metadata": metadata,
        }
        payload["metadata"]["content_hash"] = stable_hash(
            {
                "id": sample_id,
                "messages": sample_messages,
                "parent_content_hash": metadata.get("parent_content_hash"),
            }
        )
        out.append(payload)
    return out


def keep_monologue_row(row: dict) -> dict | None:
    if row.get("type") != "host_monologue_completion":
        return None
    if review_decision(row) != "keep" or review_label(row) != "host_monologue":
        return None
    out = dict(row)
    out["id"] = f"{row.get('id')}_completion"
    out.setdefault("metadata", {})["source_view"] = "turn_level_sft"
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
    parser = argparse.ArgumentParser(description="Build a turn-level SFT view from reviewed episode-level messages.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--max-history-messages",
        type=int,
        default=0,
        help="0 keeps full conversation history; otherwise keep system plus recent messages.",
    )
    parser.add_argument("--no-monologues", action="store_true")
    args = parser.parse_args()

    in_path = args.messages or args.root / "datasets_final_terms" / "all_messages.jsonl"
    out_dir = args.out_dir or args.root / "datasets_final_terms_turn_level"
    rows = list(read_jsonl(in_path))

    qa_rows: list[dict] = []
    monologue_rows: list[dict] = []
    parent_qa_ids = set()
    dropped_duplicate_qa_parents = 0
    dropped_duplicate_monologues = 0
    seen_fingerprints: set[str] = set()

    # Content-level dedup (mirrors build_merged_turn_sft.py): the same episode
    # can be ingested twice under different ids, and without this the copies
    # can land in different splits as exact-duplicate text. QA is deduped per
    # parent on the first exploded sample so a duplicate episode is dropped
    # whole and stays in one split.
    def messages_fingerprint(messages: list[dict]) -> str:
        body = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in messages if m.get("role") != "system")
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    for row in rows:
        exploded = explode_qa_row(row, args.max_history_messages)
        if exploded:
            fp = messages_fingerprint(exploded[0].get("messages") or [])
            if fp in seen_fingerprints:
                dropped_duplicate_qa_parents += 1
            else:
                seen_fingerprints.add(fp)
                parent_qa_ids.add(row.get("id"))
                qa_rows.extend(exploded)
        if not args.no_monologues:
            monologue = keep_monologue_row(row)
            if monologue:
                fp = messages_fingerprint(monologue.get("messages") or [])
                if fp in seen_fingerprints:
                    dropped_duplicate_monologues += 1
                else:
                    seen_fingerprints.add(fp)
                    monologue_rows.append(monologue)

    all_rows = qa_rows + monologue_rows
    write_jsonl(out_dir / "qa_turn_messages.jsonl", qa_rows)
    write_jsonl(out_dir / "monologue_messages.jsonl", monologue_rows)
    write_jsonl(out_dir / "all_messages.jsonl", all_rows)
    for split in ["train", "valid", "test"]:
        write_jsonl(out_dir / f"{split}_messages.jsonl", (row for row in all_rows if row.get("split") == split))

    summary = {
        "created_at": now_ts(),
        "input": str(in_path),
        "input_rows": len(rows),
        "parent_qa_episodes": len(parent_qa_ids),
        "qa_turn_messages": len(qa_rows),
        "monologue_messages": len(monologue_rows),
        "dropped_duplicate_qa_parents": dropped_duplicate_qa_parents,
        "dropped_duplicate_monologues": dropped_duplicate_monologues,
        "all_messages": len(all_rows),
        "rows_by_split": dict(Counter(row.get("split") for row in all_rows)),
        "rows_by_type": dict(Counter(row.get("type") for row in all_rows)),
        "max_history_messages": args.max_history_messages,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
