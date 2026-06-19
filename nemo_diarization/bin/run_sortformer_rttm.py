#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
import os
from pathlib import Path

from nemo_curator.stages.audio.inference.sortformer import InferenceSortformerStage
from nemo_curator.tasks.audio_task import AudioTask


DEFAULT_CACHE = os.environ.get("HF_HOME") or os.environ.get("ZXF_MODEL_CACHE") or str(Path(__file__).resolve().parents[1] / "model_cache" / "huggingface")
DEFAULT_STREAMING_MODEL = os.environ.get(
    "ZXF_STREAMING_MODEL", "nvidia/diar_streaming_sortformer_4spk-v2.1"
)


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


def write_segments_jsonl(path: Path, item: dict, segments: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for seg in segments:
            payload = {
                "session_name": item.get("session_name") or Path(item["audio_filepath"]).stem,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NVIDIA NeMo SortFormer diarization and write RTTM/JSONL.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model-path", default=DEFAULT_STREAMING_MODEL)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE)
    parser.add_argument("--chunk-len", type=int, default=340)
    parser.add_argument("--inference-batch-size", type=int, default=1)
    args = parser.parse_args()

    rows = read_manifest(args.manifest, args.limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rttm_dir = args.out_dir / "rttm"
    segments_path = args.out_dir / "segments.jsonl"
    if segments_path.exists():
        segments_path.unlink()

    stage = InferenceSortformerStage(
        model_path=args.model_path,
        cache_dir=args.cache_dir,
        rttm_out_dir=str(rttm_dir),
        chunk_len=args.chunk_len,
        inference_batch_size=args.inference_batch_size,
    )
    stage.setup()

    started = time.time()
    for i, item in enumerate(rows, start=1):
        session_name = item.get("session_name") or Path(item["audio_filepath"]).stem
        task = AudioTask(task_id=session_name, dataset_name="zxf", data=item, filepath_key="audio_filepath")
        before = time.time()
        result = stage.process(task)
        segments = list(result.data.get("diar_segments") or [])
        write_segments_jsonl(segments_path, item, segments)
        print(
            json.dumps(
                {
                    "status": "done",
                    "i": i,
                    "n": len(rows),
                    "session_name": session_name,
                    "segments": len(segments),
                    "elapsed_sec": round(time.time() - before, 3),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    print(f"wrote {segments_path}")
    print(f"wrote RTTM files under {rttm_dir}")
    print(f"elapsed_sec={time.time() - started:.3f}")


if __name__ == "__main__":
    main()
