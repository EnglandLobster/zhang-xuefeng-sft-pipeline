#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from nemo.collections.asr.models import EncDecSpeakerLabelModel


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {row["job_id"] for row in read_jsonl(path) if row.get("job_id")}


def extract_wav(segment: dict, dst: Path, padding: float) -> None:
    start = max(0.0, float(segment["start"]) - padding)
    end = float(segment["end"]) + padding
    duration = max(0.1, end - start)
    subprocess.run(
        [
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
            segment["audio_filepath"],
            "-ac",
            "1",
            "-ar",
            "16000",
            str(dst),
        ],
        check=True,
    )


def to_numpy_embedding(raw) -> np.ndarray:
    if isinstance(raw, tuple):
        raw = raw[0]
    if isinstance(raw, torch.Tensor):
        raw = raw.detach().cpu().float().numpy()
    arr = np.asarray(raw, dtype=np.float32)
    arr = arr.reshape(-1)
    norm = np.linalg.norm(arr)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("bad embedding norm")
    return arr / norm


def embed_segment(model, segment: dict, tmp_dir: Path, padding: float) -> np.ndarray:
    wav = tmp_dir / f"{segment['window_id']}.wav"
    extract_wav(segment, wav, padding)
    try:
        raw = model.get_embedding(str(wav))
        return to_numpy_embedding(raw)
    finally:
        try:
            wav.unlink()
        except FileNotFoundError:
            pass


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def mean_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    arr = np.stack(embeddings, axis=0).mean(axis=0)
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("bad mean embedding norm")
    return arr / norm


def stable_anchor_key(anchors: list[dict], model_name: str, padding: float) -> str:
    compact = [
        {
            "audio_filepath": item.get("audio_filepath"),
            "window_id": item.get("window_id"),
            "start": item.get("start"),
            "end": item.get("end"),
        }
        for item in anchors
    ]
    payload = {"model_name": model_name, "padding": padding, "anchors": compact}
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_anchor_cache(path: Path, cache_key: str) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["cache_key"]) != cache_key:
                return None
            anchor = np.asarray(data["anchor"], dtype=np.float32)
    except Exception:
        return None
    norm = np.linalg.norm(anchor)
    if norm == 0 or not np.isfinite(norm):
        return None
    return anchor / norm


def save_anchor_cache(path: Path, cache_key: str, anchor: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, cache_key=np.array(cache_key), anchor=anchor.astype(np.float32))
    tmp.replace(path)


def score_role(model, role_segments: list[dict], anchor: np.ndarray, tmp_dir: Path, padding: float) -> dict:
    scores = []
    for segment in role_segments:
        try:
            emb = embed_segment(model, segment, tmp_dir, padding)
            scores.append(cosine(anchor, emb))
        except Exception as exc:  # noqa: BLE001 - keep per-segment failure visible.
            scores.append(float("nan"))
    finite = [s for s in scores if math.isfinite(s)]
    return {
        "segment_count": len(role_segments),
        "valid_count": len(finite),
        "scores": [round(s, 4) if math.isfinite(s) else None for s in scores],
        "mean_similarity": round(float(np.mean(finite)), 4) if finite else None,
        "max_similarity": round(float(np.max(finite)), 4) if finite else None,
    }


def decide(host_score: dict, caller_score: dict, min_similarity: float, margin: float) -> tuple[str, float]:
    host = host_score.get("mean_similarity")
    caller = caller_score.get("mean_similarity")
    if host is None and caller is None:
        return "uncertain", 0.0
    host_v = host if host is not None else -1.0
    caller_v = caller if caller is not None else -1.0
    diff = host_v - caller_v
    best = max(host_v, caller_v)
    if best < min_similarity or abs(diff) < margin:
        return "uncertain", max(0.0, min(0.7, best))
    confidence = min(0.99, 0.55 + abs(diff))
    return ("keep" if diff > 0 else "swap"), round(confidence, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeMo speaker verification for suspicious ZXF role sessions.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--anchor-cache", type=Path)
    parser.add_argument("--model-name", default="nvidia/speakerverification_en_titanet_large")
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--padding", type=float, default=0.2)
    parser.add_argument("--min-similarity", type=float, default=0.45)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()

    cleaning = args.root / "cleaning"
    anchors_path = args.anchors or cleaning / "voice_anchor_segments.jsonl"
    jobs_path = args.jobs or cleaning / "voice_verification_jobs.jsonl"
    out_path = args.out or cleaning / "voice_verification_results.jsonl"
    anchor_cache_path = args.anchor_cache or cleaning / "voice_anchor_embedding.npz"
    anchors = list(read_jsonl(anchors_path))
    jobs = list(read_jsonl(jobs_path))
    if args.max_jobs > 0:
        jobs = jobs[: args.max_jobs]
    if not anchors:
        raise SystemExit(f"no anchors in {anchors_path}")

    done = done_ids(out_path)
    pending_total = sum(1 for job in jobs if job.get("job_id") not in done)
    print(
        json.dumps(
            {
                "event": "start",
                "jobs": len(jobs),
                "already_done": len(done),
                "pending": pending_total,
                "out": str(out_path),
                "anchor_cache": str(anchor_cache_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    model = EncDecSpeakerLabelModel.from_pretrained(args.model_name)
    model.eval()
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        model = model.cuda()

    tmp_dir = Path(tempfile.mkdtemp(prefix="zxf_voice_", dir="/tmp"))
    try:
        cache_key = stable_anchor_key(anchors, args.model_name, args.padding)
        anchor = load_anchor_cache(anchor_cache_path, cache_key)
        if anchor is None:
            print(json.dumps({"event": "anchor_cache_miss", "anchors": len(anchors)}, ensure_ascii=False), flush=True)
            anchor_embeddings = [embed_segment(model, segment, tmp_dir, args.padding) for segment in anchors]
            anchor = mean_embedding(anchor_embeddings)
            save_anchor_cache(anchor_cache_path, cache_key, anchor)
        else:
            print(json.dumps({"event": "anchor_cache_hit", "anchors": len(anchors)}, ensure_ascii=False), flush=True)
        processed = 0
        for job in jobs:
            if job["job_id"] in done:
                continue
            host_score = score_role(model, job.get("targets", {}).get("张雪峰", []), anchor, tmp_dir, args.padding)
            caller_score = score_role(model, job.get("targets", {}).get("连麦人", []), anchor, tmp_dir, args.padding)
            voice_decision, confidence = decide(host_score, caller_score, args.min_similarity, args.margin)
            append_jsonl(
                out_path,
                {
                    "job_id": job["job_id"],
                    "created_at": now_ts(),
                    "role_session_key": job["role_session_key"],
                    "session_name": job.get("session_name"),
                    "group_id": job.get("group_id"),
                    "voice_decision": voice_decision,
                    "confidence": confidence,
                    "host_role_score": host_score,
                    "caller_role_score": caller_score,
                    "model_name": args.model_name,
                    "anchor_count": len(anchors),
                },
            )
            processed += 1
            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(
                    json.dumps(
                        {"event": "progress", "processed": processed, "pending_total": pending_total},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        print(json.dumps({"event": "done", "processed": processed, "out": str(out_path)}, ensure_ascii=False, indent=2), flush=True)
    finally:
        for path in tmp_dir.glob("*"):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
