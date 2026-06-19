#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from nemo_curator.stages.audio.inference.sortformer import InferenceSortformerStage
from nemo_curator.tasks.audio_task import AudioTask


DEFAULT_CACHE = os.environ.get("HF_HOME") or os.environ.get("ZXF_MODEL_CACHE") or str(Path(__file__).resolve().parents[1] / "model_cache" / "huggingface")
DEFAULT_STREAMING_MODEL = os.environ.get(
    "ZXF_STREAMING_MODEL", "nvidia/diar_streaming_sortformer_4spk-v2.1"
)


def read_manifest(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


def existing_sessions(path: Path) -> set[str]:
    sessions = set()
    if not path.exists():
        return sessions
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                sessions.add(json.loads(line)["session_name"])
            except Exception:
                continue
    return sessions


def extract_window(src: str, start: float, duration: float, dst: Path) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        src,
        "-ac",
        "1",
        "-ar",
        "16000",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def write_rttm(path: Path, session_name: str, segments: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for seg in segments:
            duration = float(seg["end"]) - float(seg["start"])
            if duration <= 0:
                continue
            f.write(
                f"SPEAKER {session_name} 1 {float(seg['start']):.3f} {duration:.3f} "
                f"<NA> <NA> {seg['speaker']} <NA> <NA>\n"
            )


def write_segments(path: Path, item: dict, role_session: str, segments: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for seg in segments:
            payload = {
                "session_name": item["session_name"],
                "role_session": role_session,
                "group_id": item.get("group_id"),
                "id": item.get("id"),
                "index": item.get("index"),
                "audio_filepath": item["audio_filepath"],
                "start": round(float(seg["start"]), 3),
                "end": round(float(seg["end"]), 3),
                "duration": round(float(seg["end"]) - float(seg["start"]), 3),
                "speaker": seg["speaker"],
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def diarize_file(stage: InferenceSortformerStage, path: Path, session_name: str) -> list[dict]:
    task = AudioTask(
        task_id=session_name,
        dataset_name="zxf",
        data={"audio_filepath": str(path), "session_name": session_name},
        filepath_key="audio_filepath",
    )
    result = stage.process(task)
    return list(result.data.get("diar_segments") or [])


def diarize_window(
    stage: InferenceSortformerStage,
    item: dict,
    window_start: float,
    window_duration: float,
    window_index: int,
    tmp_dir: Path,
    min_window_sec: float,
) -> list[dict]:
    session_name = item["session_name"]
    role_session = f"{session_name}__win{window_index:05d}_{int(window_start):08d}"
    tmp_path = tmp_dir / f"{role_session}.wav"
    extract_window(item["audio_filepath"], window_start, window_duration, tmp_path)
    extracted_duration = probe_duration(tmp_path)
    if extracted_duration < 0.5:
        print(
            json.dumps(
                {
                    "status": "skip_window",
                    "session_name": session_name,
                    "window_start": round(window_start, 3),
                    "window_duration": round(window_duration, 3),
                    "extracted_duration": round(extracted_duration, 3),
                    "reason": "too_short_or_empty",
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return []
    try:
        segments = diarize_file(stage, tmp_path, role_session)
    except Exception as exc:
        message = str(exc).lower()
        if "index 0 is out of bounds" in message:
            print(
                json.dumps(
                    {
                        "status": "skip_window",
                        "session_name": session_name,
                        "window_start": round(window_start, 3),
                        "window_duration": round(window_duration, 3),
                        "extracted_duration": round(extracted_duration, 3),
                        "reason": "empty_audio",
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return []
        if "out of memory" not in message or window_duration <= min_window_sec:
            raise
        torch.cuda.empty_cache()
        half = window_duration / 2.0
        print(
            json.dumps(
                {
                    "status": "split_window",
                    "session_name": session_name,
                    "window_start": round(window_start, 3),
                    "window_duration": round(window_duration, 3),
                    "reason": "cuda_oom",
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        first = diarize_window(stage, item, window_start, half, window_index * 2, tmp_dir, min_window_sec)
        second = diarize_window(stage, item, window_start + half, window_duration - half, window_index * 2 + 1, tmp_dir, min_window_sec)
        return first + second
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass

    adjusted = []
    for seg in segments:
        speaker = f"win{window_index:05d}:{seg['speaker']}"
        adjusted.append(
            {
                "start": float(seg["start"]) + window_start,
                "end": float(seg["end"]) + window_start,
                "speaker": speaker,
                "role_session": role_session,
            }
        )
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume SortFormer diarization with windowing for long audio.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--from-index", type=int, default=0)
    parser.add_argument("--window-sec", type=float, default=1800.0)
    parser.add_argument("--min-window-sec", type=float, default=300.0)
    parser.add_argument("--min-tail-window-sec", type=float, default=1.0)
    parser.add_argument("--model-path", default=DEFAULT_STREAMING_MODEL)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rttm_dir = args.out_dir / "rttm"
    rows = read_manifest(args.manifest)
    done = existing_sessions(args.segments)
    rows = [r for r in rows if int(r.get("index") or 0) >= args.from_index and r["session_name"] not in done]
    print(json.dumps({"status": "resume_start", "remaining": len(rows), "from_index": args.from_index}, ensure_ascii=False), flush=True)
    if not rows:
        return

    stage = InferenceSortformerStage(
        model_path=args.model_path,
        cache_dir=args.cache_dir,
        rttm_out_dir=None,
        inference_batch_size=1,
    )
    stage.setup()

    tmp_root = Path(tempfile.mkdtemp(prefix="zxf_diar_window_", dir="/tmp"))
    try:
        for i, item in enumerate(rows, start=1):
            session_started = time.time()
            duration = float(item["duration"])
            n_windows = max(1, math.ceil(duration / args.window_sec))
            total_segments = 0
            for w in range(n_windows):
                start = w * args.window_sec
                length = min(args.window_sec, duration - start)
                if length <= 0:
                    continue
                if length < args.min_tail_window_sec:
                    print(
                        json.dumps(
                            {
                                "status": "skip_window",
                                "i": i,
                                "n": len(rows),
                                "session_name": item["session_name"],
                                "window": w + 1,
                                "windows": n_windows,
                                "start": round(start, 3),
                                "duration": round(length, 3),
                                "reason": "short_tail",
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    continue
                before = time.time()
                segments = diarize_window(stage, item, start, length, w, tmp_root, args.min_window_sec)
                role_sessions: dict[str, list[dict]] = {}
                for seg in segments:
                    role_sessions.setdefault(seg["role_session"], []).append(seg)
                for role_session, role_segments in role_sessions.items():
                    write_segments(args.segments, item, role_session, role_segments)
                    write_rttm(rttm_dir / f"{item['session_name']}.rttm", item["session_name"], role_segments)
                total_segments += len(segments)
                print(
                    json.dumps(
                        {
                            "status": "window_done",
                            "i": i,
                            "n": len(rows),
                            "session_name": item["session_name"],
                            "window": w + 1,
                            "windows": n_windows,
                            "start": round(start, 3),
                            "duration": round(length, 3),
                            "segments": len(segments),
                            "elapsed_sec": round(time.time() - before, 3),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            print(
                json.dumps(
                    {
                        "status": "session_done",
                        "i": i,
                        "n": len(rows),
                        "session_name": item["session_name"],
                        "segments": total_segments,
                        "elapsed_sec": round(time.time() - session_started, 3),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        for child in tmp_root.glob("*"):
            try:
                child.unlink()
            except FileNotFoundError:
                pass
        try:
            tmp_root.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
