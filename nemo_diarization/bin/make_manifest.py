#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


GROUP_ROOT = Path(os.environ.get("ZXF_AUDIO_ROOT", str(Path(__file__).resolve().parents[2] / "audio_prep"))) / "groups"
DEFAULT_OUT = Path(os.environ.get("ZXF_NEMO_ROOT", str(Path(__file__).resolve().parents[1]))) / "manifests"


def normalize_group_id(value: str) -> str:
    value = value.strip()
    if value.isdigit():
        return f"group_{int(value):04d}"
    if value.startswith("group_"):
        return value
    raise SystemExit(f"bad group id: {value}")


def read_group_manifest(group_id: str) -> list[dict]:
    path = GROUP_ROOT / "manifests" / f"{group_id}.tsv"
    if not path.exists():
        raise SystemExit(f"group manifest not found: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_all_group_manifests() -> list[dict]:
    rows: list[dict] = []
    for path in sorted((GROUP_ROOT / "manifests").glob("group_*.tsv")):
        with path.open(encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f, delimiter="\t"))
    if not rows:
        raise SystemExit(f"no group manifests found under {GROUP_ROOT / 'manifests'}")
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def build_entry(row: dict, *, num_speakers: int | None) -> dict:
    session_name = row["id"]
    entry = {
        "audio_filepath": row["mp3_path"],
        "offset": 0,
        "duration": float(row["duration_sec"]),
        "label": "infer",
        "text": "-",
        "num_speakers": num_speakers,
        "rttm_filepath": None,
        "uem_filepath": None,
        "session_name": session_name,
        "group_id": row["group_id"],
        "id": row["id"],
        "index": int(row["index"]),
        "src_path": row["src_path"],
    }
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NeMo diarization JSONL manifest from ZXF group TSV.")
    parser.add_argument("--group", help="Group id, e.g. 1 or group_0001.")
    parser.add_argument("--all", action="store_true", help="Build a manifest for all groups.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of files; 0 means no limit.")
    parser.add_argument("--max-duration-sec", type=float, default=0, help="Keep files up to this duration; 0 disables.")
    parser.add_argument("--num-speakers", type=int, default=0, help="Oracle speaker count if known; 0 means unknown.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.all:
        group_id = "all"
        rows = read_all_group_manifests()
    elif args.group:
        group_id = normalize_group_id(args.group)
        rows = read_group_manifest(group_id)
    else:
        raise SystemExit("provide --group or --all")
    if args.max_duration_sec > 0:
        rows = [r for r in rows if float(r["duration_sec"]) <= args.max_duration_sec]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows selected")

    out = args.out or DEFAULT_OUT / f"{group_id}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    num_speakers = args.num_speakers if args.num_speakers > 0 else None
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(build_entry(row, num_speakers=num_speakers), ensure_ascii=False) + "\n")

    total_hours = sum(float(r["duration_sec"]) for r in rows) / 3600
    print(f"wrote {out}")
    print(f"files={len(rows)} hours={total_hours:.3f}")


if __name__ == "__main__":
    main()
