#!/usr/bin/env python3
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".m4v", ".ts", ".wmv", ".webm"}


def read_manifest(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            size_text, src = line.split("\t", 1)
            suffix = Path(src).suffix.lower()
            if suffix not in VIDEO_EXTS:
                continue
            digest = hashlib.sha1(src.encode("utf-8")).hexdigest()[:12]
            audio_id = f"zxf_{idx:04d}_{digest}"
            rows.append(
                {
                    "index": idx,
                    "id": audio_id,
                    "src_size": int(size_text),
                    "src": src,
                }
            )
    return rows


def probe_audio(path: Path):
    if not path.exists() or path.stat().st_size <= 0:
        return False
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        return False
    try:
        streams = json.loads(proc.stdout).get("streams", [])
    except json.JSONDecodeError:
        return False
    return bool(streams)


class Recorder:
    def __init__(self, event_log: Path, manifest_path: Path):
        self.event_log = event_log
        self.manifest_path = manifest_path
        self.lock = threading.Lock()

    def event(self, payload):
        payload = dict(payload)
        payload["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        line = json.dumps(payload, ensure_ascii=False)
        with self.lock:
            with self.event_log.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def write_manifest(self, rows, audio_dir: Path):
        tmp = self.manifest_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write("id\tindex\tsrc_size\tsrc_path\tmp3_path\n")
            for row in rows:
                dst = audio_dir / f"{row['id']}.mp3"
                f.write(
                    f"{row['id']}\t{row['index']}\t{row['src_size']}\t"
                    f"{row['src']}\t{dst}\n"
                )
        tmp.replace(self.manifest_path)


def extract_one(row, audio_dir: Path, log_dir: Path, recorder: Recorder, overwrite: bool):
    dst = audio_dir / f"{row['id']}.mp3"
    tmp = audio_dir / f".{row['id']}.tmp.mp3"
    log = log_dir / f"{row['id']}.ffmpeg.log"

    if not overwrite and probe_audio(dst):
        recorder.event({"status": "skipped_existing", **row, "dst": str(dst)})
        return "skipped_existing"

    src = row["src"]
    recorder.event({"status": "started", **row, "dst": str(dst)})
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i",
        src,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        "-f",
        "mp3",
        str(tmp),
    ]

    started = time.time()
    with log.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)

    elapsed = time.time() - started
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        recorder.event(
            {
                "status": "error",
                **row,
                "dst": str(dst),
                "returncode": proc.returncode,
                "elapsed_sec": round(elapsed, 3),
                "log": str(log),
            }
        )
        return "error"

    os.replace(tmp, dst)
    if not probe_audio(dst):
        recorder.event(
            {
                "status": "invalid_output",
                **row,
                "dst": str(dst),
                "elapsed_sec": round(elapsed, 3),
                "log": str(log),
            }
        )
        return "invalid_output"

    recorder.event(
        {
            "status": "done",
            **row,
            "dst": str(dst),
            "dst_size": dst.stat().st_size,
            "elapsed_sec": round(elapsed, 3),
            "log": str(log),
        }
    )
    return "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    audio_dir = args.out_dir / "audio"
    log_dir = args.out_dir / "logs"
    audio_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(args.manifest)
    recorder = Recorder(args.out_dir / "events.jsonl", args.out_dir / "audio_manifest.tsv")
    recorder.write_manifest(rows, audio_dir)
    recorder.event(
        {
            "status": "batch_started",
            "manifest": str(args.manifest),
            "out_dir": str(args.out_dir),
            "workers": args.workers,
            "count": len(rows),
        }
    )

    counts = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(extract_one, row, audio_dir, log_dir, recorder, args.overwrite)
            for row in rows
        ]
        for future in concurrent.futures.as_completed(futures):
            status = future.result()
            counts[status] = counts.get(status, 0) + 1

    recorder.event({"status": "batch_finished", "counts": counts})
    print(json.dumps({"status": "batch_finished", "counts": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
