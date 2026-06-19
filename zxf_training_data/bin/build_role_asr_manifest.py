#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


_NEMO_OUT = Path(
    os.environ.get("ZXF_NEMO_OUT", str(Path(__file__).resolve().parents[2] / "nemo_diarization" / "out"))
)
DEFAULT_ROLE_SEGMENTS = Path(os.environ.get("ZXF_ROLE_SEGMENTS", str(_NEMO_OUT / "role_segments.jsonl")))
DEFAULT_ROLE_SUMMARY = Path(os.environ.get("ZXF_ROLE_SUMMARY", str(_NEMO_OUT / "role_summary.json")))
DEFAULT_OUT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty jsonl: {path}")
    return rows


def load_role_summary(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_group_id(value: str) -> str:
    if value.isdigit():
        return f"group_{int(value):04d}"
    if value.startswith("group_"):
        return value
    raise SystemExit(f"bad group id: {value}")


def group_sort_key(group_id: str | None) -> int:
    if not group_id or "_" not in group_id:
        return 10**9
    return int(group_id.rsplit("_", 1)[1])


def role_session_key(row: dict) -> str:
    return row.get("role_session") or row["session_name"]


def role_confidence(summary_item: dict | None) -> float:
    if not summary_item:
        return 0.5
    if summary_item.get("role_source") == "manual_override":
        return 1.0
    ratio = summary_item.get("host_to_second_ratio")
    if ratio is None:
        return 0.99
    ratio = float(ratio)
    if ratio >= 3.0:
        return 0.95
    if ratio >= 2.0:
        return 0.85
    if ratio >= 1.5:
        return 0.70
    if ratio >= 1.2:
        return 0.55
    return 0.35


def sort_rows(rows: list[dict]) -> list[dict]:
    return sorted(
        rows,
        key=lambda row: (
            group_sort_key(row.get("group_id")),
            int(row.get("index") or 0),
            row.get("session_name") or "",
            float(row["start"]),
            float(row["end"]),
            row.get("role") or "",
        ),
    )


def can_merge(prev: dict, row: dict, max_gap: float) -> bool:
    return (
        prev["session_name"] == row["session_name"]
        and prev.get("audio_filepath") == row.get("audio_filepath")
        and prev.get("group_id") == row.get("group_id")
        and prev.get("role_session") == row.get("role_session")
        and prev["role"] == row["role"]
        and float(row["start"]) - float(prev["end"]) <= max_gap
    )


def merge_segments(rows: Iterable[dict], max_gap: float) -> list[dict]:
    merged: list[dict] = []
    for raw in rows:
        row = dict(raw)
        row["start"] = float(row["start"])
        row["end"] = float(row["end"])
        row["duration"] = round(max(0.0, row["end"] - row["start"]), 3)
        row["source_segment_count"] = int(row.get("source_segment_count") or 1)
        row["speakers"] = list(row.get("speakers") or [])
        if merged and can_merge(merged[-1], row, max_gap):
            last = merged[-1]
            last["end"] = max(float(last["end"]), row["end"])
            last["duration"] = round(float(last["end"]) - float(last["start"]), 3)
            last["source_segment_count"] += row["source_segment_count"]
            last["speakers"] = sorted(set(last.get("speakers") or []) | set(row.get("speakers") or []))
        else:
            merged.append(row)
    return merged


def split_turn(turn: dict, max_window_seconds: float, min_window_seconds: float, padding_seconds: float) -> list[dict]:
    start = float(turn["start"])
    end = float(turn["end"])
    duration = max(0.0, end - start)
    if duration < min_window_seconds:
        return []

    split_count = max(1, math.ceil(duration / max_window_seconds))
    window_length = duration / split_count
    windows: list[dict] = []
    for split_index in range(split_count):
        w_start = start + split_index * window_length
        w_end = end if split_index == split_count - 1 else start + (split_index + 1) * window_length
        if w_end - w_start < min_window_seconds:
            continue
        clip_start = max(0.0, w_start - (padding_seconds if split_index == 0 else 0.0))
        clip_end = w_end + (padding_seconds if split_index == split_count - 1 else 0.0)
        window = dict(turn)
        window.update(
            {
                "start": round(w_start, 3),
                "end": round(w_end, 3),
                "duration": round(w_end - w_start, 3),
                "clip_start": round(clip_start, 3),
                "clip_end": round(clip_end, 3),
                "clip_duration": round(clip_end - clip_start, 3),
                "split_index": split_index,
                "split_count": split_count,
            }
        )
        windows.append(window)
    return windows


def build_windows(rows: list[dict], summary: dict[str, dict], args: argparse.Namespace) -> list[dict]:
    filtered = rows
    if args.groups:
        wanted = {normalize_group_id(group) for group in args.groups}
        filtered = [row for row in filtered if row.get("group_id") in wanted]

    merged = merge_segments(sort_rows(filtered), args.merge_gap)
    windows: list[dict] = []
    group_seq: defaultdict[str, int] = defaultdict(int)
    for turn in merged:
        group_id = turn.get("group_id") or "group_unknown"
        summary_item = summary.get(role_session_key(turn)) or summary.get(turn["session_name"])
        for window in split_turn(turn, args.max_window_seconds, args.min_window_seconds, args.padding_seconds):
            group_seq[group_id] += 1
            window_id = f"{group_id}_rolew_{group_seq[group_id]:06d}"
            window.update(
                {
                    "window_id": window_id,
                    "asr_source": "role_reasr",
                    "role_session_key": role_session_key(window),
                    "role_source": (summary_item or {}).get("role_source"),
                    "host_to_second_ratio": (summary_item or {}).get("host_to_second_ratio"),
                    "diarization_confidence": role_confidence(summary_item),
                }
            )
            windows.append(window)
    return windows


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


def summarize(windows: list[dict], args: argparse.Namespace) -> dict:
    by_group: Counter[str] = Counter()
    by_role: Counter[str] = Counter()
    seconds_by_role: Counter[str] = Counter()
    sessions = set()
    for row in windows:
        by_group[row["group_id"]] += 1
        by_role[row["role_name"]] += 1
        seconds_by_role[row["role_name"]] += float(row["duration"])
        sessions.add(row["session_name"])
    return {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "role_segments": str(args.role_segments),
        "role_summary": str(args.role_summary),
        "window_count": len(windows),
        "session_count": len(sessions),
        "group_count": len(by_group),
        "windows_by_group": dict(sorted(by_group.items())),
        "windows_by_role": dict(by_role),
        "hours_by_role": {role: round(seconds / 3600.0, 3) for role, seconds in seconds_by_role.items()},
        "merge_gap": args.merge_gap,
        "min_window_seconds": args.min_window_seconds,
        "max_window_seconds": args.max_window_seconds,
        "padding_seconds": args.padding_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build role-aware ASR window manifests from diarization roles.")
    parser.add_argument("--role-segments", type=Path, default=DEFAULT_ROLE_SEGMENTS)
    parser.add_argument("--role-summary", type=Path, default=DEFAULT_ROLE_SUMMARY)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--groups", nargs="*", help="Optional group ids to rebuild, e.g. 1 group_0002")
    parser.add_argument("--merge-gap", type=float, default=1.0)
    parser.add_argument("--min-window-seconds", type=float, default=2.0)
    parser.add_argument("--max-window-seconds", type=float, default=60.0)
    parser.add_argument("--padding-seconds", type=float, default=0.3)
    args = parser.parse_args()

    rows = read_jsonl(args.role_segments)
    summary = load_role_summary(args.role_summary)
    windows = build_windows(rows, summary, args)
    if not windows:
        raise SystemExit("no role ASR windows generated")

    manifest_dir = args.out_root / "manifests"
    by_group: defaultdict[str, list[dict]] = defaultdict(list)
    for window in windows:
        by_group[window["group_id"]].append(window)

    for group_id, group_rows in sorted(by_group.items(), key=lambda item: group_sort_key(item[0])):
        write_jsonl(manifest_dir / f"{group_id}.jsonl", group_rows)
    write_jsonl(manifest_dir / "role_asr_manifest.jsonl", windows)
    summary_payload = summarize(windows, args)
    atomic_write_json(manifest_dir / "summary.json", summary_payload)

    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
