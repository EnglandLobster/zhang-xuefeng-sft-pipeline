#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
OPENING_PATTERN = re.compile(
    r"(高[一二三山而]|高考|考生|男孩|女孩|选科|物|化|生|政|史|地|历|理科|文科|我是|我们是|我家)"
)
RISK_CHARS = "吴无雾五午舞花华划话证正政生升身声地的第立力里理内山三杉邮优油游院元系细贸冒茂"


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


def sort_key(row: dict) -> tuple:
    return (
        int(row.get("index") or 0),
        row.get("session_name") or "",
        float(row.get("start") or 0.0),
        float(row.get("end") or 0.0),
        row.get("window_id") or "",
    )


def compact(row: dict) -> dict:
    return {
        "window_id": row.get("window_id"),
        "session_name": row.get("session_name"),
        "group_id": row.get("group_id"),
        "role": row.get("role"),
        "role_name": row.get("role_name"),
        "start": row.get("start"),
        "end": row.get("end"),
        "text": row.get("text"),
    }


def sample(rows: list[dict], size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if len(rows) <= size:
        return list(rows)
    return rng.sample(rows, size)


def risk_char_count(text: str) -> int:
    return sum(text.count(ch) for ch in RISK_CHARS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic random review samples for ASR term discovery.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--random-size", type=int, default=120)
    parser.add_argument("--targeted-size", type=int, default=180)
    parser.add_argument("--seed", type=int, default=4100)
    args = parser.parse_args()

    input_path = args.input or args.root / "cleaning" / "role_transcripts.cleaned.jsonl"
    out_dir = args.out_dir or args.root / "cleaning" / "review_samples"
    if not input_path.exists():
        raise SystemExit(f"input transcripts not found: {input_path}; run apply-corrections first")

    rows = [row for row in read_jsonl(input_path) if (row.get("text") or "").strip()]
    rows.sort(key=sort_key)
    random_pool = [row for row in rows if 8 <= len(row.get("text") or "") <= 180]
    opening_pool = [
        row
        for row in rows
        if row.get("role") == "caller"
        and len(row.get("text") or "") <= 220
        and OPENING_PATTERN.search(row.get("text") or "")
    ]
    homophone_pool = [
        row
        for row in rows
        if 6 <= len(row.get("text") or "") <= 220 and risk_char_count(row.get("text") or "") >= 2
    ]

    outputs = {
        "random_shard_a.jsonl": sample(random_pool, args.random_size, args.seed + 1),
        "random_shard_b.jsonl": sample(random_pool, args.random_size, args.seed + 2),
        "random_shard_c.jsonl": sample(random_pool, args.random_size, args.seed + 3),
        "caller_opening_subjects.jsonl": sample(opening_pool, args.targeted_size, args.seed + 101),
        "homophone_risk.jsonl": sample(homophone_pool, args.targeted_size, args.seed + 201),
    }
    counts = {name: write_jsonl(out_dir / name, (compact(row) for row in sample_rows)) for name, sample_rows in outputs.items()}
    summary = {
        "created_at": now_ts(),
        "input": str(input_path),
        "out_dir": str(out_dir),
        "input_records": len(rows),
        "random_pool": len(random_pool),
        "caller_opening_subjects_pool": len(opening_pool),
        "homophone_risk_pool": len(homophone_pool),
        "seed": args.seed,
        "counts": counts,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

