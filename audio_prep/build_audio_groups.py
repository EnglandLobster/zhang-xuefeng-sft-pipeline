import csv
import json
import os
import subprocess
from pathlib import Path


BASE = Path(os.environ.get("ZXF_AUDIO_ROOT", str(Path(__file__).resolve().parent)))
AUDIO_MANIFEST = BASE / "audio_manifest.tsv"
OUT_DIR = BASE / "groups"
DURATION_CACHE = OUT_DIR / "audio_durations.tsv"
TARGET_HOURS = float(os.environ.get("GROUP_TARGET_HOURS", "10"))
MAX_HOURS = float(os.environ.get("GROUP_MAX_HOURS", "12"))


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    return float(out)


def fmt_bytes(n: int) -> str:
    value = float(n)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TiB"


def load_manifest() -> list[dict[str, object]]:
    rows = []
    with AUDIO_MANIFEST.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            mp3_path = Path(row["mp3_path"])
            if not mp3_path.exists():
                raise FileNotFoundError(mp3_path)
            rows.append(
                {
                    "id": row["id"],
                    "index": int(row["index"]),
                    "src_size": int(row["src_size"]),
                    "src_path": row["src_path"],
                    "mp3_path": row["mp3_path"],
                    "mp3_size": mp3_path.stat().st_size,
                }
            )
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def load_duration_cache() -> dict[str, float]:
    if not DURATION_CACHE.exists():
        return {}
    cache = {}
    with DURATION_CACHE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cache[row["id"]] = float(row["duration_sec"])
    return cache


def write_duration_cache(rows: list[dict[str, object]]) -> None:
    with DURATION_CACHE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "duration_sec"], delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "duration_sec": f"{row['duration_sec']:.3f}"})


def enrich_durations(rows: list[dict[str, object]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_duration_cache()
    changed = False
    for row in rows:
        cached = cache.get(str(row["id"]))
        if cached is None:
            cached = ffprobe_duration(Path(str(row["mp3_path"])))
            changed = True
        row["duration_sec"] = cached
    if changed or not DURATION_CACHE.exists():
        write_duration_cache(rows)


def build_groups(rows: list[dict[str, object]]) -> list[list[dict[str, object]]]:
    target_sec = TARGET_HOURS * 3600
    max_sec = MAX_HOURS * 3600
    groups = []
    current = []
    current_sec = 0.0
    for row in rows:
        duration = float(row["duration_sec"])
        if current and current_sec + duration > max_sec:
            groups.append(current)
            current = []
            current_sec = 0.0
        current.append(row)
        current_sec += duration
        if current_sec >= target_sec:
            groups.append(current)
            current = []
            current_sec = 0.0
    if current:
        groups.append(current)
    return groups


def write_group_manifests(groups: list[list[dict[str, object]]]) -> list[dict[str, object]]:
    manifests_dir = OUT_DIR / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    fields = [
        "group_id",
        "id",
        "index",
        "duration_sec",
        "mp3_size",
        "mp3_path",
        "src_size",
        "src_path",
    ]
    for group_no, rows in enumerate(groups, start=1):
        group_id = f"group_{group_no:04d}"
        manifest_path = manifests_dir / f"{group_id}.tsv"
        with manifest_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "group_id": group_id,
                        "id": row["id"],
                        "index": row["index"],
                        "duration_sec": f"{float(row['duration_sec']):.3f}",
                        "mp3_size": row["mp3_size"],
                        "mp3_path": row["mp3_path"],
                        "src_size": row["src_size"],
                        "src_path": row["src_path"],
                    }
                )
        total_duration = sum(float(r["duration_sec"]) for r in rows)
        total_mp3_size = sum(int(r["mp3_size"]) for r in rows)
        summaries.append(
            {
                "group_id": group_id,
                "item_count": len(rows),
                "duration_sec": round(total_duration, 3),
                "duration_hours": round(total_duration / 3600, 3),
                "mp3_size_bytes": total_mp3_size,
                "mp3_size_human": fmt_bytes(total_mp3_size),
                "first_index": rows[0]["index"],
                "last_index": rows[-1]["index"],
                "first_id": rows[0]["id"],
                "last_id": rows[-1]["id"],
                "first_src": rows[0]["src_path"],
                "last_src": rows[-1]["src_path"],
                "manifest_path": str(manifest_path),
                "status_path": str(OUT_DIR / "status" / f"{group_id}.done"),
            }
        )
    return summaries


def write_summary(summaries: list[dict[str, object]], rows: list[dict[str, object]]) -> None:
    fields = [
        "group_id",
        "item_count",
        "duration_hours",
        "mp3_size_human",
        "first_index",
        "last_index",
        "first_id",
        "last_id",
        "manifest_path",
        "status_path",
    ]
    with (OUT_DIR / "groups.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for summary in summaries:
            writer.writerow({field: summary[field] for field in fields})

    with (OUT_DIR / "groups.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "target_hours": TARGET_HOURS,
                "max_hours": MAX_HOURS,
                "total_files": len(rows),
                "total_duration_hours": round(
                    sum(float(r["duration_sec"]) for r in rows) / 3600, 3
                ),
                "total_mp3_size_human": fmt_bytes(sum(int(r["mp3_size"]) for r in rows)),
                "group_count": len(summaries),
                "groups": summaries,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    (OUT_DIR / "status").mkdir(exist_ok=True)
    (OUT_DIR / "README.md").write_text(
        "\n".join(
            [
                "# Zhang Xuefeng audio groups",
                "",
                f"- target duration per group: {TARGET_HOURS:g} hours",
                f"- max duration per group: {MAX_HOURS:g} hours",
                f"- total files: {len(rows)}",
                f"- group count: {len(summaries)}",
                "",
                "Use `groups.tsv` as the master queue. Each `manifests/group_XXXX.tsv` is an independent ASR unit.",
                "",
                "Recommended status convention:",
                "",
                "- write ASR output to `transcripts/group_XXXX/` or `transcripts/group_XXXX.jsonl`",
                "- create `status/group_XXXX.done` only after all files in the group are complete and validated",
                "- if interrupted, resume from the first group without a `.done` file",
                "",
                "Do not delete intermediate raw ASR JSON. Keep raw, normalized, and cleaned text as separate artifacts.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    rows = load_manifest()
    enrich_durations(rows)
    groups = build_groups(rows)
    summaries = write_group_manifests(groups)
    write_summary(summaries, rows)
    print(
        json.dumps(
            {
                "out_dir": str(OUT_DIR),
                "file_count": len(rows),
                "group_count": len(summaries),
                "total_duration_hours": round(
                    sum(float(r["duration_sec"]) for r in rows) / 3600, 3
                ),
                "target_hours": TARGET_HOURS,
                "max_hours": MAX_HOURS,
                "first_groups": summaries[:3],
                "last_group": summaries[-1],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
