#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


BASE = Path(os.environ.get("ZXF_AUDIO_ROOT", str(Path(__file__).resolve().parent)))
DEFAULT_MANIFEST = BASE / "audio_manifest.tsv"
DEFAULT_DURATIONS = BASE / "groups" / "audio_durations.tsv"
DEFAULT_OUT_DIR = BASE / "source_context"


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def stable_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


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


def read_durations(path: Path) -> dict[str, float]:
    durations: dict[str, float] = {}
    if not path.exists():
        return durations
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            durations[row["id"]] = float(row["duration_sec"])
    return durations


def read_manifest(path: Path, durations: dict[str, float]) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            src_path = Path(row["src_path"])
            mp3_path = Path(row["mp3_path"])
            rows.append(
                {
                    "id": row["id"],
                    "index": int(row["index"]),
                    "src_path": row["src_path"],
                    "src_exists": src_path.exists(),
                    "src_size_manifest": int(row["src_size"]),
                    "src_size_current": src_path.stat().st_size if src_path.exists() else None,
                    "src_ext": src_path.suffix.lower(),
                    "mp3_path": row["mp3_path"],
                    "mp3_exists": mp3_path.exists(),
                    "mp3_size_current": mp3_path.stat().st_size if mp3_path.exists() else None,
                    "duration_sec": durations.get(row["id"]),
                }
            )
    rows.sort(key=lambda item: item["index"])
    return rows


def compact_parent(path: Path) -> str:
    try:
        return str(path.parent.relative_to(BASE.parent.parent))
    except ValueError:
        return str(path.parent)


def infer_family(src_path: str) -> dict:
    path = Path(src_path)
    stem = path.stem
    parent = compact_parent(path)

    patterns = [
        (
            "douyin_date_time_4seq",
            re.compile(r"^(?P<prefix>.+?_\d{4}-\d{2}-\d{2}_\d{6})_(?P<seq>\d{4})$"),
        ),
        (
            "douyin_date_time_dash_3seq",
            re.compile(r"^(?P<prefix>.+?_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_(?P<seq>\d{3,4})$"),
        ),
        (
            "short_date_time_4seq",
            re.compile(r"^(?P<prefix>\d{2}-\d{2}_\d{6})_(?P<seq>\d{4})$"),
        ),
        (
            "generic_trailing_seq",
            re.compile(r"^(?P<prefix>.+)_(?P<seq>\d{3,4})$"),
        ),
    ]
    for kind, pattern in patterns:
        match = pattern.match(stem)
        if match:
            prefix = match.group("prefix")
            seq = int(match.group("seq"))
            family = f"{parent}/{prefix}"
            return {
                "source_family": family,
                "source_family_kind": kind,
                "source_seq": seq,
                "source_seq_text": match.group("seq"),
                "source_run_key": f"run_{stable_id(family)}",
            }

    manual = re.match(r"^(?P<date>\d{8})-(?P<seq>\d{2})-", stem)
    if manual:
        family = f"{parent}/{manual.group('date')}"
        return {
            "source_family": family,
            "source_family_kind": "manual_date_dash_seq",
            "source_seq": int(manual.group("seq")),
            "source_seq_text": manual.group("seq"),
            "source_run_key": f"run_{stable_id(family)}",
        }

    family = f"{parent}/{stem}"
    return {
        "source_family": family,
        "source_family_kind": "single_file_or_unknown",
        "source_seq": None,
        "source_seq_text": None,
        "source_run_key": f"run_{stable_id(family)}",
    }


def enrich_runs(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    enriched = []
    by_run: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        item = {**row, **infer_family(row["src_path"])}
        by_run[item["source_run_key"]].append(item)

    runs = []
    edges = []
    for run_key, run_rows in sorted(by_run.items(), key=lambda item: min(row["index"] for row in item[1])):
        run_rows.sort(key=lambda row: (row["source_seq"] is None, row["source_seq"] if row["source_seq"] is not None else row["index"], row["index"]))
        offset = 0.0
        total_duration = 0.0
        for pos, row in enumerate(run_rows):
            duration = float(row.get("duration_sec") or 0.0)
            row["source_run_file_count"] = len(run_rows)
            row["source_run_position"] = pos + 1
            row["source_run_offset_sec"] = round(offset, 3)
            row["source_run_start_sec"] = round(offset, 3)
            row["source_run_end_sec"] = round(offset + duration, 3)
            row["source_run_prev_id"] = run_rows[pos - 1]["id"] if pos > 0 else None
            row["source_run_next_id"] = run_rows[pos + 1]["id"] if pos + 1 < len(run_rows) else None
            row["source_boundary_context_possible"] = len(run_rows) > 1 and (pos > 0 or pos + 1 < len(run_rows))
            offset += duration
            total_duration += duration
        for prev, nxt in zip(run_rows, run_rows[1:]):
            edges.append(
                {
                    "source_run_key": run_key,
                    "prev_id": prev["id"],
                    "next_id": nxt["id"],
                    "prev_index": prev["index"],
                    "next_index": nxt["index"],
                    "prev_src_path": prev["src_path"],
                    "next_src_path": nxt["src_path"],
                    "prev_duration_sec": prev.get("duration_sec"),
                    "next_duration_sec": nxt.get("duration_sec"),
                    "seq_gap": (
                        nxt["source_seq"] - prev["source_seq"]
                        if nxt.get("source_seq") is not None and prev.get("source_seq") is not None
                        else None
                    ),
                    "index_gap": nxt["index"] - prev["index"],
                }
            )
        first = run_rows[0]
        last = run_rows[-1]
        runs.append(
            {
                "source_run_key": run_key,
                "source_family": first["source_family"],
                "source_family_kind": first["source_family_kind"],
                "file_count": len(run_rows),
                "duration_sec": round(total_duration, 3),
                "duration_hours": round(total_duration / 3600.0, 3),
                "first_index": first["index"],
                "last_index": last["index"],
                "first_id": first["id"],
                "last_id": last["id"],
                "first_src_path": first["src_path"],
                "last_src_path": last["src_path"],
                "has_sequence_numbers": any(row.get("source_seq") is not None for row in run_rows),
            }
        )
        enriched.extend(run_rows)
    enriched.sort(key=lambda row: row["index"])
    return enriched, runs, edges


def summarize(rows: list[dict], runs: list[dict], edges: list[dict]) -> dict:
    files_in_multi = [row for row in rows if row["source_run_file_count"] > 1]
    return {
        "created_at": now_ts(),
        "manifest_rows": len(rows),
        "source_exists": sum(1 for row in rows if row["src_exists"]),
        "mp3_exists": sum(1 for row in rows if row["mp3_exists"]),
        "by_source_ext": dict(Counter(row["src_ext"] for row in rows)),
        "source_runs": len(runs),
        "multi_file_source_runs": sum(1 for run in runs if run["file_count"] > 1),
        "files_in_multi_file_source_runs": len(files_in_multi),
        "single_file_source_runs": sum(1 for run in runs if run["file_count"] == 1),
        "adjacency_edges": len(edges),
        "total_duration_hours": round(sum(float(row.get("duration_sec") or 0.0) for row in rows) / 3600.0, 3),
        "multi_file_duration_hours": round(sum(float(row.get("duration_sec") or 0.0) for row in files_in_multi) / 3600.0, 3),
        "source_family_kinds": dict(Counter(row["source_family_kind"] for row in rows)),
        "largest_runs": sorted(runs, key=lambda run: (run["file_count"], run["duration_sec"]), reverse=True)[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build source-video continuity manifests for ZXF MP3 extracts.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--durations", type=Path, default=DEFAULT_DURATIONS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    rows = read_manifest(args.manifest, read_durations(args.durations))
    source_files, source_runs, edges = enrich_runs(rows)
    write_jsonl(args.out_dir / "source_files.jsonl", source_files)
    write_jsonl(args.out_dir / "source_runs.jsonl", source_runs)
    write_jsonl(args.out_dir / "source_adjacency_edges.jsonl", edges)
    summary = summarize(source_files, source_runs, edges)
    atomic_write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
