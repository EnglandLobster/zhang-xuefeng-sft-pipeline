#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
    if not path.exists():
        return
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


def load_reviews(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    by_id = {}
    by_hash = {}
    for row in read_jsonl(path) or []:
        episode_id = row.get("episode_id")
        if episode_id:
            by_id[episode_id] = row
        content_hash = row.get("content_hash")
        if content_hash:
            by_hash[content_hash] = row
    return by_id, by_hash


def row_content_hash(row: dict) -> str | None:
    metadata = row.get("metadata") or {}
    return row.get("content_hash") or metadata.get("content_hash")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply episode LLM reviews and build final message splits.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-confidence", type=float, default=0.8)
    parser.add_argument("--allow-unreviewed-keep", action="store_true")
    parser.add_argument(
        "--allow-id-fallback",
        action="store_true",
        help="When content_hash misses but episode_id matches a review, apply that review's "
        "original decision (keep/exclude). Use after deterministic text edits (e.g. homophone "
        "dictionary) that change the hash but not the episode's keep/quarantine nature.",
    )
    args = parser.parse_args()

    messages_path = args.messages or args.root / "datasets_clean" / "all_messages.jsonl"
    reviews_path = args.reviews or args.root / "cleaning" / "episode_llm_reviews.jsonl"
    out_dir = args.out_dir or args.root / "datasets_final"
    if not messages_path.exists():
        raise SystemExit(f"messages not found: {messages_path}; run build-clean-dataset first")
    reviews_by_id, reviews_by_hash = load_reviews(reviews_path)
    kept = []
    quarantine = []
    for row in read_jsonl(messages_path):
        content_hash = row_content_hash(row)
        review = None
        missing_source = "missing_llm_review"
        match_source = "content_hash"
        if content_hash:
            review = reviews_by_hash.get(content_hash)
            if not review and row["id"] in reviews_by_id:
                if args.allow_id_fallback:
                    review = reviews_by_id[row["id"]]
                    match_source = "episode_id_fallback"
                else:
                    missing_source = "review_content_hash_mismatch"
        else:
            review = reviews_by_id.get(row["id"])
            match_source = "episode_id"
        if not review:
            if args.allow_unreviewed_keep:
                out = dict(row)
                out.setdefault("metadata", {})["episode_review"] = {"decision": "keep", "source": "unreviewed_keep_override"}
                kept.append(out)
            else:
                out = dict(row)
                out.setdefault("metadata", {})["episode_review"] = {"decision": "quarantine", "source": missing_source}
                quarantine.append(out)
            continue
        result = review.get("review") or {}
        decision = result.get("decision")
        confidence = float(result.get("confidence") or 0)
        out = dict(row)
        out.setdefault("metadata", {})["episode_review"] = result
        out.setdefault("metadata", {})["episode_review_match"] = {
            "source": match_source,
            "content_hash": content_hash,
            "review_job_id": review.get("job_id"),
        }
        if decision == "keep" and confidence >= args.min_confidence:
            kept.append(out)
        else:
            quarantine.append(out)

    write_jsonl(out_dir / "all_messages.jsonl", kept)
    write_jsonl(out_dir / "train_messages.jsonl", (row for row in kept if row.get("split") == "train"))
    write_jsonl(out_dir / "valid_messages.jsonl", (row for row in kept if row.get("split") == "valid"))
    write_jsonl(out_dir / "test_messages.jsonl", (row for row in kept if row.get("split") == "test"))
    write_jsonl(out_dir / "episode_quarantine.jsonl", quarantine)
    summary = {
        "created_at": now_ts(),
        "input_messages": len(kept) + len(quarantine),
        "kept_messages": len(kept),
        "quarantine_messages": len(quarantine),
        "kept_by_split": dict(Counter(row.get("split") for row in kept)),
        "kept_by_type": dict(Counter(row.get("type") for row in kept)),
        "quarantine_by_type": dict(Counter(row.get("type") for row in quarantine)),
        "quarantine_review_sources": dict(
            Counter((row.get("metadata") or {}).get("episode_review", {}).get("source") for row in quarantine)
        ),
        "min_confidence": args.min_confidence,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
