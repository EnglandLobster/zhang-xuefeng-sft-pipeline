#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))

HOST_CUES = [
    "家长",
    "孩子",
    "专业",
    "大学",
    "高考",
    "考研",
    "就业",
    "录取",
    "分数",
    "学校",
    "大家注意",
    "我跟你说",
    "我告诉你",
    "你听懂了吗",
    "对不对",
    "是不是",
    "拍链接",
    "几号链接",
]
CALLER_CUES = [
    "老师",
    "张老师",
    "您好",
    "你好",
    "我想问",
    "想咨询",
    "请问",
    "我们家",
    "我家",
    "孩子今年",
    "能听到",
    "喂",
    "好的",
    "谢谢",
]
OTHER_SPEAKER_CUES = [
    "贝贝老师",
    "周老师",
    "我和张老师",
    "张老师休息",
    "继续直播",
    "公屏上",
    "打在评论区",
    "我们团队",
    "我们来继续",
]
AD_OPS_CUES = [
    "拍链接",
    "几号链接",
    "小黄车",
    "直播间",
    "评论区",
    "扣",
    "福袋",
    "下单",
]


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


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


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def clean_text(text: str) -> str:
    text = (text or "").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_transcripts(root: Path) -> list[dict]:
    files = sorted((root / "transcripts").glob("group_*/group_*.jsonl"))
    if not files:
        raise SystemExit(f"no transcripts found under {root / 'transcripts'}")
    rows: list[dict] = []
    for path in files:
        for row in read_jsonl(path):
            if row.get("asr_source") != "role_reasr":
                raise SystemExit(f"unexpected asr_source in {path}: {row.get('asr_source')}")
            row = dict(row)
            row["text"] = clean_text(row.get("text") or "")
            rows.append(row)
    rows.sort(key=lambda r: (r.get("role_session_key") or r["session_name"], float(r["start"]), float(r["end"])))
    return rows


def count_cues(text: str, cues: list[str]) -> int:
    return sum(text.count(cue) for cue in cues)


def cue_names(text: str, cues: list[str], limit: int = 8) -> list[str]:
    return [cue for cue in cues if cue in text][:limit]


def role_session_key(row: dict) -> str:
    return row.get("role_session_key") or row.get("role_session") or row["session_name"]


def make_snippets(rows: list[dict], max_snippets: int, max_chars: int) -> list[dict]:
    if not rows:
        return []
    selected = []
    # Prefer longer, information-rich windows, but keep timeline order in output.
    candidates = sorted(rows, key=lambda r: (len(r.get("text") or ""), float(r.get("duration") or 0)), reverse=True)
    for row in candidates[: max_snippets * 2]:
        text = clean_text(row.get("text") or "")
        if not text:
            continue
        selected.append(
            {
                "window_id": row["window_id"],
                "role_name": row["role_name"],
                "start": row["start"],
                "end": row["end"],
                "duration": row["duration"],
                "text": text[:max_chars],
            }
        )
        if len(selected) >= max_snippets:
            break
    selected.sort(key=lambda r: (r["start"], r["end"]))
    return selected


def summarize_role(rows: list[dict]) -> dict:
    chars = sum(len(row.get("text") or "") for row in rows)
    seconds = sum(float(row.get("duration") or 0) for row in rows)
    text = " ".join(row.get("text") or "" for row in rows)
    return {
        "window_count": len(rows),
        "seconds": round(seconds, 3),
        "chars": chars,
        "avg_chars": round(chars / len(rows), 1) if rows else 0,
        "host_cue_hits": count_cues(text, HOST_CUES),
        "caller_cue_hits": count_cues(text, CALLER_CUES),
        "other_speaker_cue_hits": count_cues(text, OTHER_SPEAKER_CUES),
        "ad_ops_cue_hits": count_cues(text, AD_OPS_CUES),
        "question_marks": text.count("？") + text.count("?"),
        "cue_examples": {
            "host": cue_names(text, HOST_CUES),
            "caller": cue_names(text, CALLER_CUES),
            "other_speaker": cue_names(text, OTHER_SPEAKER_CUES),
            "ad_ops": cue_names(text, AD_OPS_CUES),
        },
    }


def build_session_summary(rows: list[dict], args: argparse.Namespace) -> dict:
    by_role: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_role[row["role_name"]].append(row)
    first = rows[0]
    role_summaries = {role: summarize_role(role_rows) for role, role_rows in by_role.items()}
    confs = [float(row.get("diarization_confidence") or 0.5) for row in rows]
    reasons = []
    ratio = first.get("host_to_second_ratio")
    ratio_float = float(ratio) if ratio is not None else None
    min_conf = min(confs) if confs else 0.5
    if min_conf < args.review_confidence:
        reasons.append("low_diarization_confidence")
    if ratio_float is not None and ratio_float < args.review_ratio:
        reasons.append("low_host_to_second_ratio")

    host = role_summaries.get("张雪峰", {})
    caller = role_summaries.get("连麦人", {})
    if host.get("caller_cue_hits", 0) >= args.role_cue_threshold:
        reasons.append("host_side_has_caller_cues")
    if caller.get("host_cue_hits", 0) >= args.role_cue_threshold:
        reasons.append("caller_side_has_host_cues")
    if host.get("other_speaker_cue_hits", 0) or caller.get("other_speaker_cue_hits", 0):
        reasons.append("other_speaker_cues")
    if caller.get("chars", 0) > host.get("chars", 0) * 1.8 and caller.get("host_cue_hits", 0) > 0:
        reasons.append("caller_side_long_hostlike_text")

    return {
        "role_session_key": role_session_key(first),
        "session_name": first["session_name"],
        "group_id": first.get("group_id"),
        "audio_filepath": first.get("audio_filepath"),
        "start": round(min(float(row["start"]) for row in rows), 3),
        "end": round(max(float(row["end"]) for row in rows), 3),
        "window_count": len(rows),
        "host_to_second_ratio": ratio_float,
        "min_diarization_confidence": round(min_conf, 3),
        "reasons": sorted(set(reasons)),
        "roles": role_summaries,
        "snippets": {
            role: make_snippets(role_rows, args.snippets_per_role, args.snippet_chars)
            for role, role_rows in by_role.items()
        },
    }


def build_jobs(rows: list[dict], args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    by_role_session: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_role_session[role_session_key(row)].append(row)

    review_jobs = []
    auto_keep = []
    other_speaker_candidates = []
    for key, session_rows in by_role_session.items():
        summary = build_session_summary(session_rows, args)
        base = {
            "job_id": f"role_review_{len(review_jobs) + 1:08d}",
            "created_at": now_ts(),
            "task": "role_session_review",
            "decision_schema": {
                "decision": "keep|swap|exclude_other_speaker|uncertain",
                "confidence": "0.0-1.0",
                "evidence": "short Chinese explanation",
                "affected_roles": ["张雪峰", "连麦人"],
            },
            **summary,
        }
        if "other_speaker_cues" in summary["reasons"]:
            other_speaker_candidates.append(base)
        if summary["reasons"]:
            review_jobs.append(base)
        else:
            auto_keep.append(
                {
                    "role_session_key": key,
                    "session_name": summary["session_name"],
                    "group_id": summary.get("group_id"),
                    "decision": "keep",
                    "confidence": summary["min_diarization_confidence"],
                    "reason": "high_confidence_no_review_signals",
                }
            )
    return review_jobs, auto_keep, other_speaker_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LLM and voice review jobs for role-cleaning.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--review-confidence", type=float, default=0.85)
    parser.add_argument("--review-ratio", type=float, default=2.0)
    parser.add_argument("--role-cue-threshold", type=int, default=3)
    parser.add_argument("--snippets-per-role", type=int, default=6)
    parser.add_argument("--snippet-chars", type=int, default=360)
    args = parser.parse_args()

    out_dir = args.out_dir or args.root / "cleaning"
    rows = load_transcripts(args.root)
    review_jobs, auto_keep, other_speaker_candidates = build_jobs(rows, args)
    write_jsonl(out_dir / "role_review_jobs.jsonl", review_jobs)
    write_jsonl(out_dir / "role_auto_keep_sessions.jsonl", auto_keep)
    write_jsonl(out_dir / "other_speaker_candidates.jsonl", other_speaker_candidates)
    summary = {
        "created_at": now_ts(),
        "input_records": len(rows),
        "review_jobs": len(review_jobs),
        "auto_keep_sessions": len(auto_keep),
        "other_speaker_candidates": len(other_speaker_candidates),
        "reason_counts": dict(Counter(reason for job in review_jobs for reason in job.get("reasons", []))),
        "defaults": {
            "review_confidence": args.review_confidence,
            "review_ratio": args.review_ratio,
            "role_cue_threshold": args.role_cue_threshold,
        },
    }
    atomic_write_json(out_dir / "role_review_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
