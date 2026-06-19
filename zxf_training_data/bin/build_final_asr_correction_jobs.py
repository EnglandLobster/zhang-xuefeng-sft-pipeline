#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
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


def stable_hash(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def message_payload(messages: list[dict]) -> list[dict]:
    return [
        {"role": msg.get("role"), "content": str(msg.get("content") or "")}
        for msg in messages
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ASR semantic correction jobs from final kept ZXF episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    messages_path = args.messages or args.root / "datasets_final_terms" / "all_messages.jsonl"
    out_path = args.out or args.root / "cleaning" / "final_asr_correction_jobs.jsonl"
    jobs = []
    for idx, row in enumerate(read_jsonl(messages_path), 1):
        messages = message_payload(row.get("messages") or [])
        payload = {
            "job_id": f"final_asr_{idx:09d}",
            "created_at": now_ts(),
            "task": "final_asr_semantic_correction",
            "episode_id": row.get("id"),
            "content_hash": row.get("content_hash") or (row.get("metadata") or {}).get("content_hash"),
            "type": row.get("type"),
            "split": row.get("split"),
            "session_name": (row.get("metadata") or {}).get("session_name"),
            "role_session_key": (row.get("metadata") or {}).get("role_session_key"),
            "source_run_key": (row.get("metadata") or {}).get("source_run_key"),
            "group_id": (row.get("metadata") or {}).get("group_id"),
            "start": (row.get("metadata") or {}).get("start"),
            "end": (row.get("metadata") or {}).get("end"),
            "duration": (row.get("metadata") or {}).get("duration"),
            "episode_review": (row.get("metadata") or {}).get("episode_review"),
            "messages": messages,
        }
        payload["messages_sha256"] = stable_hash(messages)
        jobs.append(payload)

    count = write_jsonl(out_path, jobs)
    summary = {
        "created_at": now_ts(),
        "input": str(messages_path),
        "out": str(out_path),
        "jobs": count,
    }
    atomic_write_json(out_path.with_name("final_asr_correction_jobs_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
