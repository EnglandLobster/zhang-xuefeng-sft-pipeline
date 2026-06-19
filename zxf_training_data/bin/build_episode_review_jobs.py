#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def truncate_messages(messages: list[dict], max_chars: int) -> list[dict]:
    out = []
    for item in messages:
        content = str(item.get("content") or "")
        out.append({"role": item.get("role"), "content": content[:max_chars]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LLM episode review jobs from cleaned dataset episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-message-chars", type=int, default=1800)
    args = parser.parse_args()

    episodes_path = args.episodes or args.root / "datasets_clean" / "episodes.jsonl"
    out_path = args.out or args.root / "cleaning" / "episode_review_jobs.jsonl"
    if not episodes_path.exists():
        raise SystemExit(f"episodes not found: {episodes_path}; run build-clean-dataset first")
    jobs = []
    for episode in read_jsonl(episodes_path):
        jobs.append(
            {
                "job_id": f"episode_review_{len(jobs) + 1:09d}",
                "created_at": now_ts(),
                "task": "episode_review",
                "episode_id": episode["id"],
                "content_hash": episode.get("content_hash") or (episode.get("metadata") or {}).get("content_hash"),
                "type": episode.get("type"),
                "session_name": episode.get("session_name"),
                "role_session_key": episode.get("role_session_key"),
                "group_id": episode.get("group_id"),
                "start": episode.get("start"),
                "end": episode.get("end"),
                "duration": episode.get("duration"),
                "messages": truncate_messages(episode.get("messages") or [], args.max_message_chars),
                "metadata": episode.get("metadata") or {},
                "decision_schema": {
                    "decision": "keep|exclude|uncertain",
                    "label": "real_qa|multi_turn_qa|host_monologue|ad_ops|other_speaker|bad_asr|role_uncertain|mismatch",
                    "confidence": "0.0-1.0",
                    "evidence": "short Chinese explanation",
                },
            }
        )
    write_jsonl(out_path, jobs)
    summary = {"created_at": now_ts(), "episodes": len(jobs), "out": str(out_path)}
    atomic_write_json(out_path.with_name("episode_review_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
