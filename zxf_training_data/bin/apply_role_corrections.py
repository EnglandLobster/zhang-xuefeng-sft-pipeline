#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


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


def load_transcripts(root: Path) -> list[dict]:
    files = sorted((root / "transcripts").glob("group_*/group_*.jsonl"))
    rows = []
    for path in files:
        for row in read_jsonl(path):
            rows.append(row)
    if not rows:
        raise SystemExit(f"no role transcripts found under {root / 'transcripts'}")
    return rows


def load_reviews(path: Path) -> dict[str, dict]:
    reviews = {}
    for row in read_jsonl(path) or []:
        key = row.get("role_session_key")
        if key:
            reviews[key] = row
    return reviews


def load_review_jobs(path: Path) -> dict[str, dict]:
    jobs = {}
    for row in read_jsonl(path) or []:
        key = row.get("role_session_key")
        if key:
            jobs[key] = row
    return jobs


def load_voice(path: Path | None) -> dict[str, dict]:
    if not path:
        return {}
    voice = {}
    for row in read_jsonl(path) or []:
        key = row.get("role_session_key")
        if key:
            voice[key] = row
    return voice


def role_session_key(row: dict) -> str:
    return row.get("role_session_key") or row.get("role_session") or row["session_name"]


def swap_role(row: dict) -> dict:
    row = dict(row)
    if row.get("role") == "host" or row.get("role_name") == "张雪峰":
        row["role"] = "caller"
        row["role_name"] = "连麦人"
    elif row.get("role") == "caller" or row.get("role_name") == "连麦人":
        row["role"] = "host"
        row["role_name"] = "张雪峰"
    return row


def voice_conflicts(llm_decision: str, voice_row: dict | None, threshold: float) -> bool:
    if not voice_row:
        return False
    voice_decision = voice_row.get("voice_decision") or voice_row.get("decision")
    voice_conf = float(voice_row.get("confidence") or 0)
    if voice_decision not in {"keep", "swap"} or voice_conf < threshold:
        return False
    return llm_decision in {"keep", "swap"} and voice_decision != llm_decision


def decide_session(
    key: str,
    review_jobs: dict[str, dict],
    llm_reviews: dict[str, dict],
    voice_rows: dict[str, dict],
    args: argparse.Namespace,
) -> dict:
    if key not in review_jobs:
        return {
            "role_session_key": key,
            "decision": "keep",
            "confidence": 1.0,
            "source": "auto_keep_no_review_signals",
        }

    review = llm_reviews.get(key)
    voice = voice_rows.get(key)
    if not review:
        if args.allow_unreviewed_keep:
            return {
                "role_session_key": key,
                "decision": "keep",
                "confidence": 0.35,
                "source": "unreviewed_keep_override",
            }
        return {
            "role_session_key": key,
            "decision": "quarantine",
            "confidence": 0.0,
            "source": "missing_llm_review",
            "reasons": review_jobs[key].get("reasons", []),
        }

    llm = review.get("review") or {}
    decision = llm.get("decision")
    confidence = float(llm.get("confidence") or 0)
    if decision == "uncertain" or confidence < args.min_llm_confidence:
        return {
            "role_session_key": key,
            "decision": "quarantine",
            "confidence": confidence,
            "source": "llm_uncertain_or_low_confidence",
            "llm_review": llm,
            "voice": voice,
            "reasons": review_jobs[key].get("reasons", []),
        }
    if voice_conflicts(decision, voice, args.min_voice_confidence):
        return {
            "role_session_key": key,
            "decision": "quarantine",
            "confidence": min(confidence, float(voice.get("confidence") or 0)),
            "source": "llm_voice_conflict",
            "llm_review": llm,
            "voice": voice,
            "reasons": review_jobs[key].get("reasons", []),
        }
    if decision == "exclude_other_speaker":
        return {
            "role_session_key": key,
            "decision": "exclude_other_speaker",
            "confidence": confidence,
            "source": "llm_review",
            "llm_review": llm,
            "voice": voice,
            "reasons": review_jobs[key].get("reasons", []),
        }
    if decision in {"keep", "swap"}:
        return {
            "role_session_key": key,
            "decision": decision,
            "confidence": confidence,
            "source": "llm_review",
            "llm_review": llm,
            "voice": voice,
            "reasons": review_jobs[key].get("reasons", []),
        }
    return {
        "role_session_key": key,
        "decision": "quarantine",
        "confidence": confidence,
        "source": "bad_llm_decision",
        "llm_review": llm,
        "voice": voice,
        "reasons": review_jobs[key].get("reasons", []),
    }


def write_grouped_transcripts(path_root: Path, rows: list[dict]) -> None:
    by_group: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_group[row.get("group_id") or "group_unknown"].append(row)
    for group_id, group_rows in by_group.items():
        group_rows.sort(key=lambda r: (int(r.get("index") or 0), r.get("session_name") or "", float(r.get("start") or 0)))
        write_jsonl(path_root / group_id / f"{group_id}.jsonl", group_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply role corrections and produce cleaned/quarantine transcripts.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--review-jobs", type=Path)
    parser.add_argument("--llm-reviews", type=Path)
    parser.add_argument("--voice-results", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-llm-confidence", type=float, default=0.8)
    parser.add_argument("--min-voice-confidence", type=float, default=0.75)
    parser.add_argument("--allow-unreviewed-keep", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir or args.root / "cleaning"
    review_jobs = load_review_jobs(args.review_jobs or out_dir / "role_review_jobs.jsonl")
    llm_reviews = load_reviews(args.llm_reviews or out_dir / "role_llm_reviews.jsonl")
    voice_rows = load_voice(args.voice_results)
    rows = load_transcripts(args.root)

    keys = {role_session_key(row) for row in rows}
    corrections = {
        key: decide_session(key, review_jobs, llm_reviews, voice_rows, args)
        for key in keys
    }

    cleaned = []
    quarantine = []
    for row in rows:
        key = role_session_key(row)
        correction = corrections[key]
        decision = correction["decision"]
        if decision == "keep":
            out = dict(row)
            out["asr_source"] = "role_reasr_cleaned"
            out["cleaning"] = {
                "role_decision": "keep",
                "role_decision_source": correction["source"],
                "role_decision_confidence": correction["confidence"],
            }
            cleaned.append(out)
        elif decision == "swap":
            out = swap_role(row)
            out["asr_source"] = "role_reasr_cleaned"
            out["cleaning"] = {
                "role_decision": "swap",
                "role_decision_source": correction["source"],
                "role_decision_confidence": correction["confidence"],
            }
            cleaned.append(out)
        else:
            out = dict(row)
            out["quarantine"] = {
                "role_decision": decision,
                "role_decision_source": correction["source"],
                "role_decision_confidence": correction["confidence"],
                "reasons": correction.get("reasons", []),
            }
            quarantine.append(out)

    write_jsonl(out_dir / "role_corrections.jsonl", corrections.values())
    write_jsonl(out_dir / "role_transcripts.cleaned.jsonl", cleaned)
    write_jsonl(out_dir / "role_transcripts.quarantine.jsonl", quarantine)
    grouped_root = out_dir / "transcripts_cleaned"
    write_grouped_transcripts(grouped_root, cleaned)
    summary = {
        "created_at": now_ts(),
        "input_records": len(rows),
        "cleaned_records": len(cleaned),
        "quarantine_records": len(quarantine),
        "record_accounting_ok": len(rows) == len(cleaned) + len(quarantine),
        "session_decisions": dict(Counter(item["decision"] for item in corrections.values())),
        "cleaned_role_counts": dict(Counter(row["role_name"] for row in cleaned)),
        "quarantine_role_counts": dict(Counter(row["role_name"] for row in quarantine)),
        "grouped_transcripts": str(grouped_root),
    }
    atomic_write_json(out_dir / "cleaning_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
