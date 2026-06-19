#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty segments file: {path}")
    return rows


def parse_override(values: list[str]) -> dict[str, str]:
    overrides = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"bad override, expected session=speaker: {value}")
        session, speaker = value.split("=", 1)
        overrides[session.strip()] = speaker.strip()
    return overrides


def speaker_durations(rows: list[dict]) -> dict[str, dict[str, float]]:
    durations: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        session = row.get("role_session") or row["session_name"]
        speaker = row["speaker"]
        duration = float(row.get("duration") or (float(row["end"]) - float(row["start"])))
        durations[session][speaker] += max(duration, 0.0)
    return durations


def pick_hosts(durations: dict[str, dict[str, float]], overrides: dict[str, str]) -> dict[str, dict]:
    hosts = {}
    for session, speakers in durations.items():
        if not speakers:
            continue
        sorted_speakers = sorted(speakers.items(), key=lambda item: item[1], reverse=True)
        host = overrides.get(session) or sorted_speakers[0][0]
        host_duration = speakers.get(host, 0.0)
        second_duration = sorted_speakers[1][1] if len(sorted_speakers) > 1 else 0.0
        total_duration = sum(speakers.values())
        hosts[session] = {
            "host_speaker": host,
            "host_duration": round(host_duration, 3),
            "caller_duration": round(total_duration - host_duration, 3),
            "total_speech_duration": round(total_duration, 3),
            "speaker_durations": {k: round(v, 3) for k, v in sorted_speakers},
            "host_to_second_ratio": round(host_duration / second_duration, 3) if second_duration > 0 else None,
            "role_source": "manual_override" if session in overrides else "dominant_speaker",
        }
    return hosts


def merge_role_segments(rows: list[dict], max_gap: float) -> list[dict]:
    merged = []
    for row in rows:
        if (
            merged
            and merged[-1]["session_name"] == row["session_name"]
            and merged[-1]["role"] == row["role"]
            and float(row["start"]) - float(merged[-1]["end"]) <= max_gap
        ):
            merged[-1]["end"] = row["end"]
            merged[-1]["duration"] = round(float(merged[-1]["end"]) - float(merged[-1]["start"]), 3)
            merged[-1]["speakers"] = sorted(set(merged[-1]["speakers"]) | {row["speaker"]})
        else:
            merged.append(
                {
                    "session_name": row["session_name"],
                    "group_id": row.get("group_id"),
                    "id": row.get("id"),
                    "index": row.get("index"),
                    "audio_filepath": row.get("audio_filepath"),
                    "role_session": row.get("role_session"),
                    "role": row["role"],
                    "role_name": row["role_name"],
                    "speakers": [row["speaker"]],
                    "start": row["start"],
                    "end": row["end"],
                    "duration": row["duration"],
                }
            )
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Map diarization speakers to host/caller roles.")
    parser.add_argument("--segments", type=Path, required=True, help="SortFormer segments.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output role_segments.jsonl")
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--host-speaker", action="append", default=[], help="Manual override: session_name=speaker_0")
    parser.add_argument("--merge-gap", type=float, default=0.6, help="Merge adjacent same-role turns separated by this many seconds.")
    args = parser.parse_args()

    rows = read_jsonl(args.segments)
    rows.sort(key=lambda r: (r["session_name"], float(r["start"]), float(r["end"])))
    overrides = parse_override(args.host_speaker)
    hosts = pick_hosts(speaker_durations(rows), overrides)

    role_rows = []
    for row in rows:
        role_session = row.get("role_session") or row["session_name"]
        host = hosts[role_session]["host_speaker"]
        role_row = dict(row)
        role_row["role"] = "host" if row["speaker"] == host else "caller"
        role_row["role_name"] = "张雪峰" if role_row["role"] == "host" else "连麦人"
        role_row["host_speaker"] = host
        role_row["role_source"] = hosts[role_session]["role_source"]
        role_rows.append(role_row)

    merged = merge_role_segments(role_rows, args.merge_gap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_path = args.summary or args.out.with_name("role_summary.json")
    summary_path.write_text(json.dumps(hosts, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {args.out}")
    print(f"wrote {summary_path}")
    for session, item in hosts.items():
        print(
            f"{session}: host={item['host_speaker']} "
            f"host_sec={item['host_duration']} caller_sec={item['caller_duration']} "
            f"source={item['role_source']}"
        )


if __name__ == "__main__":
    main()
