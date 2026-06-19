#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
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


def clean_text(text: str) -> str:
    text = (text or "").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def role_session_key(row: dict) -> str:
    return row.get("role_session_key") or row.get("role_session") or row["session_name"]


def load_transcripts(root: Path) -> list[dict]:
    rows = []
    for path in sorted((root / "transcripts").glob("group_*/group_*.jsonl")):
        for row in read_jsonl(path):
            row = dict(row)
            row["text"] = clean_text(row.get("text") or "")
            rows.append(row)
    if not rows:
        raise SystemExit(f"no transcripts under {root / 'transcripts'}")
    return rows


def segment_payload(row: dict) -> dict:
    return {
        "window_id": row["window_id"],
        "role_session_key": role_session_key(row),
        "session_name": row["session_name"],
        "group_id": row.get("group_id"),
        "audio_filepath": row["audio_filepath"],
        "role_name": row["role_name"],
        "start": row["start"],
        "end": row["end"],
        "duration": row["duration"],
        "text": row.get("text", "")[:180],
    }


def build_anchor_segments(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    candidates = []
    for row in rows:
        duration = float(row.get("duration") or 0)
        if row.get("role_name") != "张雪峰":
            continue
        if float(row.get("diarization_confidence") or 0) < args.anchor_confidence:
            continue
        if duration < args.min_anchor_seconds or duration > args.max_anchor_seconds:
            continue
        if len(row.get("text") or "") < args.min_anchor_chars:
            continue
        candidates.append(row)
    # Spread anchors across sessions to reduce accidental contamination.
    by_session: defaultdict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_session[row["session_name"]].append(row)
    anchors = []
    for session_rows in by_session.values():
        session_rows.sort(key=lambda r: (len(r.get("text") or ""), float(r.get("duration") or 0)), reverse=True)
        anchors.extend(session_rows[: args.anchors_per_session])
    anchors.sort(key=lambda r: (r.get("group_id") or "", r.get("session_name") or "", float(r.get("start") or 0)))
    return [segment_payload(row) for row in anchors[: args.max_anchors]]


def build_target_jobs(rows: list[dict], review_jobs: list[dict], args: argparse.Namespace) -> list[dict]:
    wanted = {job["role_session_key"] for job in review_jobs}
    by_key_role: defaultdict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = role_session_key(row)
        if key in wanted and args.min_target_seconds <= float(row.get("duration") or 0) <= args.max_target_seconds:
            by_key_role[(key, row["role_name"])].append(row)
    jobs = []
    for job in review_jobs:
        key = job["role_session_key"]
        targets = {}
        for role_name in ["张雪峰", "连麦人"]:
            role_rows = by_key_role.get((key, role_name), [])
            role_rows.sort(key=lambda r: (len(r.get("text") or ""), float(r.get("duration") or 0)), reverse=True)
            targets[role_name] = [segment_payload(row) for row in role_rows[: args.targets_per_role]]
        if targets["张雪峰"] or targets["连麦人"]:
            jobs.append(
                {
                    "job_id": f"voice_review_{len(jobs) + 1:08d}",
                    "created_at": now_ts(),
                    "role_session_key": key,
                    "session_name": job.get("session_name"),
                    "group_id": job.get("group_id"),
                    "reasons": job.get("reasons", []),
                    "targets": targets,
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build speaker verification jobs for suspicious role sessions.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--review-jobs", type=Path)
    parser.add_argument("--anchor-confidence", type=float, default=0.95)
    parser.add_argument("--min-anchor-seconds", type=float, default=8.0)
    parser.add_argument("--max-anchor-seconds", type=float, default=30.0)
    parser.add_argument("--min-anchor-chars", type=int, default=60)
    parser.add_argument("--anchors-per-session", type=int, default=1)
    parser.add_argument("--max-anchors", type=int, default=256)
    parser.add_argument("--min-target-seconds", type=float, default=4.0)
    parser.add_argument("--max-target-seconds", type=float, default=30.0)
    parser.add_argument("--targets-per-role", type=int, default=4)
    args = parser.parse_args()

    out_dir = args.out_dir or args.root / "cleaning"
    rows = load_transcripts(args.root)
    review_jobs = list(read_jsonl(args.review_jobs or out_dir / "role_review_jobs.jsonl"))
    anchors = build_anchor_segments(rows, args)
    jobs = build_target_jobs(rows, review_jobs, args)
    write_jsonl(out_dir / "voice_anchor_segments.jsonl", anchors)
    write_jsonl(out_dir / "voice_verification_jobs.jsonl", jobs)
    summary = {
        "created_at": now_ts(),
        "anchors": len(anchors),
        "voice_jobs": len(jobs),
        "review_jobs": len(review_jobs),
    }
    atomic_write_json(out_dir / "voice_jobs_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
