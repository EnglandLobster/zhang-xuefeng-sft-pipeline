#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from nemo_curator.stages.audio.segmentation.speaker_separation import SpeakerSeparationStage
from nemo_curator.tasks.audio_task import AudioTask


DEFAULT_OFFLINE_MODEL = "nvidia/diar_sortformer_4spk-v1"


def read_manifest(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeMo Curator offline SpeakerSeparationStage.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model-path", default=DEFAULT_OFFLINE_MODEL)
    parser.add_argument("--exclude-overlaps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-duration", type=float, default=0.8)
    parser.add_argument("--gap-threshold", type=float, default=0.1)
    parser.add_argument("--buffer-time", type=float, default=0.5)
    args = parser.parse_args()

    rows = read_manifest(args.manifest, args.limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    segments_path = args.out_dir / "speaker_segments.jsonl"
    if segments_path.exists():
        segments_path.unlink()

    stage = SpeakerSeparationStage(
        model_path=args.model_path,
        exclude_overlaps=args.exclude_overlaps,
        min_duration=args.min_duration,
        gap_threshold=args.gap_threshold,
        buffer_time=args.buffer_time,
    )
    stage.setup()

    started = time.time()
    with segments_path.open("a", encoding="utf-8") as f:
        for i, item in enumerate(rows, start=1):
            session_name = item.get("session_name") or Path(item["audio_filepath"]).stem
            task = AudioTask(task_id=session_name, dataset_name="zxf", data=item, filepath_key="audio_filepath")
            before = time.time()
            speaker_tasks = stage.process(task)
            segment_count = 0
            for speaker_task in speaker_tasks:
                speaker_id = speaker_task.data["speaker_id"]
                for start, end in speaker_task.data.get("diar_segments") or []:
                    segment_count += 1
                    f.write(
                        json.dumps(
                            {
                                "session_name": session_name,
                                "group_id": item.get("group_id"),
                                "id": item.get("id"),
                                "index": item.get("index"),
                                "audio_filepath": item["audio_filepath"],
                                "speaker": speaker_id,
                                "start": round(float(start), 3),
                                "end": round(float(end), 3),
                                "duration": round(float(end) - float(start), 3),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(
                json.dumps(
                    {
                        "status": "done",
                        "i": i,
                        "n": len(rows),
                        "session_name": session_name,
                        "speakers": len(speaker_tasks),
                        "segments": segment_count,
                        "elapsed_sec": round(time.time() - before, 3),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    print(f"wrote {segments_path}")
    print(f"elapsed_sec={time.time() - started:.3f}")


if __name__ == "__main__":
    main()
