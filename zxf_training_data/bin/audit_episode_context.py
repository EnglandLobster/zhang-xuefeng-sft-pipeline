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
DEFAULT_SOURCE_CONTEXT = Path(os.environ.get("ZXF_SOURCE_CONTEXT", str(DEFAULT_ROOT.parent / "audio_prep" / "source_context" / "source_files.jsonl")))

CONTINUATION_CUES = [
    "刚才",
    "这个问题",
    "你这个问题",
    "你家孩子",
    "你们家孩子",
    "家长你",
    "同学你",
    "所以说的话",
    "像刚才",
    "我刚才",
    "你问",
    "你说老师",
    "能听懂",
]

AD_OR_BROADCAST_PATTERNS = [
    re.compile(r"提分笔记"),
    re.compile(r"直播间"),
    re.compile(r"小黄车"),
    re.compile(r"下单|拍[一两本个]?|买[一两本个]?|退回来"),
    re.compile(r"扣[一二三四五六七八九0-9]"),
    re.compile(r"课程|优惠|扫码|链接"),
]


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def context_start(row: dict) -> float:
    return float(row.get("context_start") if row.get("context_start") is not None else row.get("start") or 0.0)


def context_end(row: dict) -> float:
    return float(row.get("context_end") if row.get("context_end") is not None else row.get("end") or 0.0)


def load_source_context(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["id"]: row for row in read_jsonl(path) if row.get("id")}


def assistant_text(episode: dict) -> str:
    parts = []
    for msg in episode.get("messages") or []:
        if msg.get("role") == "assistant":
            parts.append(str(msg.get("content") or ""))
    return " ".join(parts)


def has_ad_or_broadcast_cue(text: str) -> bool:
    return any(pattern.search(text) for pattern in AD_OR_BROADCAST_PATTERNS)


def continuation_hits(text: str) -> list[str]:
    return [cue for cue in CONTINUATION_CUES if cue in text]


def nearest_callers(turn: dict, callers: list[dict]) -> dict:
    start = context_start(turn)
    end = context_end(turn)
    prev = None
    next_ = None
    for caller in callers:
        c_start = context_start(caller)
        c_end = context_end(caller)
        if c_end <= start:
            distance = start - c_end
            if prev is None or distance < prev["distance_sec"]:
                prev = {"turn_id": caller["turn_id"], "distance_sec": round(distance, 3), "text": caller.get("text", "")[:160]}
        elif c_start >= end:
            distance = c_start - end
            if next_ is None or distance < next_["distance_sec"]:
                next_ = {"turn_id": caller["turn_id"], "distance_sec": round(distance, 3), "text": caller.get("text", "")[:160]}
        else:
            return {
                "nearest_caller_direction": "overlap",
                "nearest_caller_distance_sec": 0.0,
                "prev_caller": prev,
                "next_caller": next_,
            }
    candidates = []
    if prev:
        candidates.append(("prev", prev))
    if next_:
        candidates.append(("next", next_))
    if not candidates:
        return {
            "nearest_caller_direction": None,
            "nearest_caller_distance_sec": None,
            "prev_caller": prev,
            "next_caller": next_,
        }
    direction, item = min(candidates, key=lambda pair: pair[1]["distance_sec"])
    return {
        "nearest_caller_direction": direction,
        "nearest_caller_distance_sec": item["distance_sec"],
        "prev_caller": prev,
        "next_caller": next_,
    }


def classify(row: dict) -> str:
    nearest = row.get("nearest_caller_distance_sec")
    continuation = bool(row.get("continuation_cues"))
    ad = bool(row.get("ad_or_broadcast_cue"))
    boundary = bool(row.get("near_source_boundary_180s"))
    if nearest is not None and nearest <= 180:
        return "qa_context_risk"
    if continuation and nearest is not None and nearest <= 600:
        return "qa_context_risk"
    if boundary and row.get("source_boundary_context_possible"):
        return "source_boundary_review"
    if ad and (nearest is None or nearest > 300):
        return "likely_broadcast_or_ad"
    if nearest is None or nearest > 600:
        return "likely_standalone"
    return "needs_review"


def audit(args: argparse.Namespace) -> tuple[list[dict], list[dict], dict]:
    episodes = read_jsonl(args.episodes)
    turns = read_jsonl(args.turns)
    source_context = load_source_context(args.source_context)
    turn_by_id = {turn["turn_id"]: turn for turn in turns}
    callers_by_context: defaultdict[str, list[dict]] = defaultdict(list)
    qa_turn_ids = {
        turn_id
        for ep in episodes
        if str(ep.get("type") or "").startswith("real_qa")
        for turn_id in (ep.get("turn_ids") or [])
    }
    for turn in turns:
        if turn.get("role") == "caller":
            callers_by_context[turn.get("context_session_key") or turn.get("role_session_key")].append(turn)
    for callers in callers_by_context.values():
        callers.sort(key=context_start)

    monologue_rows = []
    spanning_qa = []
    for episode in episodes:
        metadata = episode.get("metadata") or {}
        if (metadata.get("spans_audio_files") or False) and str(episode.get("type") or "").startswith("real_qa"):
            spanning_qa.append(
                {
                    "episode_id": episode["id"],
                    "type": episode.get("type"),
                    "context_session_key": episode.get("context_session_key"),
                    "source_run_key": episode.get("source_run_key"),
                    "start": episode.get("start"),
                    "end": episode.get("end"),
                    "duration": episode.get("duration"),
                    "audio_ids": metadata.get("audio_ids") or [],
                    "text_head": assistant_text(episode)[:260],
                }
            )
        if episode.get("type") != "host_monologue_completion":
            continue
        turn_ids = episode.get("turn_ids") or []
        if not turn_ids or turn_ids[0] not in turn_by_id:
            continue
        turn = turn_by_id[turn_ids[0]]
        src = source_context.get(turn.get("id") or "", {})
        src_duration = float(src.get("duration_sec") or 0.0)
        seconds_to_file_start = float(turn.get("start") or 0.0)
        seconds_to_file_end = max(0.0, src_duration - float(turn.get("end") or 0.0)) if src_duration else None
        text = assistant_text(episode)
        nearest = nearest_callers(turn, callers_by_context.get(turn.get("context_session_key") or "", []))
        row = {
            "episode_id": episode["id"],
            "turn_id": turn["turn_id"],
            "session_name": episode.get("session_name"),
            "role_session_key": episode.get("role_session_key"),
            "context_session_key": episode.get("context_session_key"),
            "context_time_axis": episode.get("context_time_axis"),
            "source_run_key": episode.get("source_run_key"),
            "audio_id": turn.get("id"),
            "start": episode.get("start"),
            "end": episode.get("end"),
            "duration": episode.get("duration"),
            "local_start": turn.get("start"),
            "local_end": turn.get("end"),
            "seconds_to_file_start": round(seconds_to_file_start, 3),
            "seconds_to_file_end": round(seconds_to_file_end, 3) if seconds_to_file_end is not None else None,
            "source_run_position": turn.get("source_run_position"),
            "source_run_file_count": turn.get("source_run_file_count"),
            "source_boundary_context_possible": bool(turn.get("source_boundary_context_possible")),
            "near_source_boundary_180s": (
                seconds_to_file_start <= 180
                or (seconds_to_file_end is not None and seconds_to_file_end <= 180)
            ),
            "overlaps_qa_turn": turn["turn_id"] in qa_turn_ids,
            "continuation_cues": continuation_hits(text),
            "ad_or_broadcast_cue": has_ad_or_broadcast_cue(text),
            "text_head": text[:260],
            **nearest,
        }
        row["classification"] = classify(row)
        monologue_rows.append(row)

    summary = {
        "created_at": now_ts(),
        "episodes": len(episodes),
        "turns": len(turns),
        "qa_episodes": sum(1 for ep in episodes if str(ep.get("type") or "").startswith("real_qa")),
        "monologue_episodes": len(monologue_rows),
        "spanning_audio_qa_episodes": len(spanning_qa),
        "monologue_classification_counts": dict(Counter(row["classification"] for row in monologue_rows)),
        "monologue_nearest_caller_buckets": dict(Counter(distance_bucket(row.get("nearest_caller_distance_sec")) for row in monologue_rows)),
        "monologue_overlapping_qa_turns": sum(1 for row in monologue_rows if row["overlaps_qa_turn"]),
        "monologue_near_source_boundary_180s": sum(1 for row in monologue_rows if row["near_source_boundary_180s"]),
        "monologue_with_continuation_cues": sum(1 for row in monologue_rows if row["continuation_cues"]),
        "monologue_with_ad_or_broadcast_cue": sum(1 for row in monologue_rows if row["ad_or_broadcast_cue"]),
    }
    return monologue_rows, spanning_qa, summary


def distance_bucket(value: float | None) -> str:
    if value is None:
        return "no_caller"
    if value <= 90:
        return "<=90s"
    if value <= 180:
        return "90-180s"
    if value <= 300:
        return "180-300s"
    if value <= 600:
        return "300-600s"
    return ">600s"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit whether host monologue episodes are truly standalone.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset-dir", type=Path, help="Dataset directory containing episodes.jsonl and role_turns.jsonl.")
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--turns", type=Path)
    parser.add_argument("--source-context", type=Path, default=DEFAULT_SOURCE_CONTEXT)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir or args.root / "datasets_clean_terms"
    args.episodes = args.episodes or dataset_dir / "episodes.jsonl"
    args.turns = args.turns or dataset_dir / "role_turns.jsonl"
    out_dir = args.out_dir or args.root / "cleaning" / "pretraining_audit"
    monologues, spanning_qa, summary = audit(args)
    write_jsonl(out_dir / "monologue_context_audit.jsonl", monologues)
    write_jsonl(out_dir / "qa_spanning_audio_files.jsonl", spanning_qa)
    write_jsonl(
        out_dir / "monologue_review_priority.jsonl",
        sorted(
            (
                row
                for row in monologues
                if row["classification"] in {"qa_context_risk", "source_boundary_review", "needs_review"}
            ),
            key=lambda row: (
                {"qa_context_risk": 0, "source_boundary_review": 1, "needs_review": 2}.get(row["classification"], 9),
                row.get("nearest_caller_distance_sec") if row.get("nearest_caller_distance_sec") is not None else 10**9,
            ),
        ),
    )
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
