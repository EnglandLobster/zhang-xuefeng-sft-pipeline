#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from qwen_asr import Qwen3ASRModel


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
DEFAULT_MODEL_ID = os.environ.get("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")


def normalize_group_id(value: str) -> str:
    if value.isdigit():
        return f"group_{int(value):04d}"
    if value.startswith("group_"):
        return value
    raise SystemExit(f"bad group id: {value}")


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(json_safe(payload), ensure_ascii=False, indent=2))


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


def result_to_dict(result: Any) -> dict:
    if hasattr(result, "__dict__"):
        return json_safe(dict(result.__dict__))
    return {"text": str(result)}


class RoleASRRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.group_id = normalize_group_id(args.group)
        self.root = args.root
        self.manifest_path = args.manifest or self.root / "manifests" / f"{self.group_id}.jsonl"
        self.out_root = self.root / "transcripts" / self.group_id
        self.window_dir = self.out_root / "windows"
        self.tmp_dir = self.out_root / "tmp"
        self.log_path = self.out_root / "events.jsonl"
        self.status_path = self.root / "status" / f"{self.group_id}.done"
        self.running_path = self.out_root / f"{self.group_id}.running"

    def log_event(self, payload: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": now_ts(), **json_safe(payload)}, ensure_ascii=False) + "\n")
            f.flush()

    def window_output_path(self, row: dict) -> Path:
        session = row["session_name"]
        return self.window_dir / session / f"{row['window_id']}.json"

    def tmp_clip_path(self, row: dict) -> Path:
        return self.tmp_dir / f"{row['window_id']}.mp3"

    def load_existing_window(self, row: dict) -> dict | None:
        path = self.window_output_path(row)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def make_clip(self, row: dict) -> Path:
        clip_path = self.tmp_clip_path(row)
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{float(row['clip_start']):.3f}",
                "-t",
                f"{float(row['clip_duration']):.3f}",
                "-i",
                row["audio_filepath"],
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                str(clip_path),
            ]
        )
        return clip_path

    def payload_from_result(self, row: dict, result: Any, infer_seconds: float, batch_size: int) -> dict:
        text = getattr(result, "text", str(result)).strip()
        keep_keys = [
            "window_id",
            "session_name",
            "group_id",
            "id",
            "index",
            "audio_filepath",
            "role_session",
            "role_session_key",
            "role",
            "role_name",
            "speakers",
            "start",
            "end",
            "duration",
            "clip_start",
            "clip_end",
            "clip_duration",
            "split_index",
            "split_count",
            "source_segment_count",
            "role_source",
            "host_to_second_ratio",
            "diarization_confidence",
        ]
        payload = {key: row.get(key) for key in keep_keys if key in row}
        payload.update(
            {
                "asr_source": "role_reasr",
                "text": text,
                "char_count": len(text),
                "infer_seconds": round(infer_seconds, 3),
                "batch_size": batch_size,
                "raw_results": [result_to_dict(result)],
            }
        )
        return payload

    def transcribe_batch(self, model: Any, rows: list[dict]) -> list[dict]:
        if not rows:
            return []
        clip_paths: list[Path] = []
        try:
            for row in rows:
                clip_paths.append(self.make_clip(row))
            audio_paths = [str(path) for path in clip_paths]
            t0 = time.time()
            results = model.transcribe(audio=audio_paths, language=["Chinese"] * len(audio_paths))
            infer_seconds = time.time() - t0
            if len(results) != len(rows):
                raise RuntimeError(f"vLLM returned {len(results)} results for {len(rows)} inputs")
            payloads = []
            for row, result in zip(rows, results):
                payload = self.payload_from_result(row, result, infer_seconds, len(rows))
                atomic_write_json(self.window_output_path(row), payload)
                payloads.append(payload)
            return payloads
        finally:
            for clip_path in clip_paths:
                try:
                    clip_path.unlink()
                except FileNotFoundError:
                    pass

    def aggregate(self, manifest_rows: list[dict]) -> dict:
        records: list[dict] = []
        lines: list[str] = []
        current_session = None
        for row in manifest_rows:
            path = self.window_output_path(row)
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            records.append(payload)
            if payload["session_name"] != current_session:
                current_session = payload["session_name"]
                lines.append("")
                lines.append(f"## {current_session} | {payload.get('group_id')} | index={payload.get('index')}")
                lines.append(f"source: {payload.get('audio_filepath')}")
                lines.append("")
            lines.append(
                f"[{payload['start']:.3f}-{payload['end']:.3f}] "
                f"{payload['role_name']}: {payload.get('text', '')}"
            )

        group_jsonl = self.out_root / f"{self.group_id}.jsonl"
        tmp_jsonl = group_jsonl.with_suffix(group_jsonl.suffix + ".tmp")
        with tmp_jsonl.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(json_safe(record), ensure_ascii=False) + "\n")
        tmp_jsonl.replace(group_jsonl)
        atomic_write_text(self.out_root / f"{self.group_id}.txt", "\n".join(lines).lstrip() + "\n")
        return {
            "record_count": len(records),
            "jsonl_path": str(group_jsonl),
            "text_path": str(self.out_root / f"{self.group_id}.txt"),
        }

    def log_window_done(
        self,
        payload: dict,
        completed_windows: int,
        total_windows: int,
        cached: bool = False,
        batch_id: str | None = None,
        batch_index: int | None = None,
        batch_pos: int | None = None,
    ) -> None:
        event = {
            "status": "window_done",
            "window_id": payload["window_id"],
            "session_name": payload["session_name"],
            "role_name": payload["role_name"],
            "start": payload["start"],
            "end": payload["end"],
            "duration": payload["duration"],
            "char_count": payload.get("char_count"),
            "infer_seconds": payload.get("infer_seconds"),
            "batch_size": payload.get("batch_size"),
            "completed_windows": completed_windows,
            "total_windows": total_windows,
        }
        if cached:
            event["cached"] = True
        if batch_id:
            event["batch_id"] = batch_id
        if batch_index is not None:
            event["batch_index"] = batch_index
        if batch_pos is not None:
            event["batch_pos"] = batch_pos
        self.log_event(event)

    def flush_batch(self, model: Any, batch: list[dict], completed_windows: int, total_windows: int) -> int:
        batch_index = getattr(self, "_batch_index", 0) + 1
        self._batch_index = batch_index
        batch_id = f"{self.group_id}-role-batch-{batch_index:05d}"
        audio_seconds = sum(float(row["duration"]) for row in batch)
        self.log_event(
            {
                "status": "batch_started",
                "batch_id": batch_id,
                "batch_index": batch_index,
                "batch_size": len(batch),
                "audio_seconds": round(audio_seconds, 3),
                "total_windows": total_windows,
            }
        )
        t0 = time.time()
        payloads = self.transcribe_batch(model, batch)
        elapsed = time.time() - t0
        self.log_event(
            {
                "status": "batch_done",
                "batch_id": batch_id,
                "batch_index": batch_index,
                "batch_size": len(payloads),
                "audio_seconds": round(audio_seconds, 3),
                "elapsed_sec": round(elapsed, 3),
                "realtime_factor": round(audio_seconds / elapsed, 3) if elapsed else None,
            }
        )
        for batch_pos, payload in enumerate(payloads, start=1):
            completed_windows += 1
            self.log_window_done(
                payload,
                completed_windows,
                total_windows,
                batch_id=batch_id,
                batch_index=batch_index,
                batch_pos=batch_pos,
            )
        return completed_windows

    def run(self) -> None:
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.window_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        manifest_rows = read_jsonl(self.manifest_path)
        if self.args.max_windows > 0:
            manifest_rows = manifest_rows[: self.args.max_windows]
        total_windows = len(manifest_rows)

        running_payload = {
            "group_id": self.group_id,
            "started_at": now_ts(),
            "manifest": str(self.manifest_path),
            "total_windows": total_windows,
            "max_windows": self.args.max_windows,
            "batch_windows": self.args.batch_windows,
            "model": self.args.model,
            "backend": "qwen-asr-vllm-role-reasr",
            "vllm_dtype": self.args.vllm_dtype,
            "vllm_gpu_memory_utilization": self.args.gpu_memory_utilization,
            "vllm_max_model_len": self.args.max_model_len,
            "vllm_max_num_seqs": self.args.max_num_seqs,
            "max_new_tokens": self.args.max_new_tokens,
        }
        atomic_write_json(self.running_path, running_payload)
        self.log_event({"status": "group_started", **running_payload})

        t0 = time.time()
        model = Qwen3ASRModel.LLM(
            model=self.args.model,
            dtype=self.args.vllm_dtype,
            gpu_memory_utilization=self.args.gpu_memory_utilization,
            max_model_len=self.args.max_model_len,
            max_num_seqs=self.args.max_num_seqs,
            max_inference_batch_size=self.args.batch_windows,
            max_new_tokens=self.args.max_new_tokens,
            trust_remote_code=True,
        )
        self.log_event({"status": "model_loaded", "elapsed_sec": round(time.time() - t0, 3)})

        completed_windows = 0
        batch: list[dict] = []
        for row in manifest_rows:
            cached = self.load_existing_window(row)
            if cached:
                completed_windows += 1
                self.log_window_done(cached, completed_windows, total_windows, cached=True)
                continue
            batch.append(row)
            if len(batch) >= self.args.batch_windows:
                completed_windows = self.flush_batch(model, batch, completed_windows, total_windows)
                batch = []
        if batch:
            completed_windows = self.flush_batch(model, batch, completed_windows, total_windows)

        aggregate_info = self.aggregate(manifest_rows)
        done_payload = {
            "group_id": self.group_id,
            "finished_at": now_ts(),
            "manifest": str(self.manifest_path),
            "windows": total_windows,
            "max_windows": self.args.max_windows,
            "elapsed_sec": round(time.time() - t0, 3),
            **aggregate_info,
        }
        atomic_write_json(self.out_root / f"{self.group_id}.done.json", done_payload)
        if self.args.max_windows <= 0:
            atomic_write_json(self.status_path, done_payload)
        try:
            self.running_path.unlink()
        except FileNotFoundError:
            pass
        self.log_event({"status": "group_finished", **done_payload})
        print(json.dumps(done_payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run role-aware Qwen3-ASR from diarization windows.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--group", required=True, help="group id, e.g. 1 or group_0001")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--batch-windows", type=int, default=int(os.environ.get("BATCH_WINDOWS", "6")))
    parser.add_argument("--max-windows", type=int, default=int(os.environ.get("MAX_WINDOWS", "0")))
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--vllm-dtype", default=os.environ.get("VLLM_DTYPE", "float16"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.92")))
    parser.add_argument("--max-model-len", type=int, default=int(os.environ.get("VLLM_MAX_MODEL_LEN", "4096")))
    parser.add_argument("--max-num-seqs", type=int, default=int(os.environ.get("VLLM_MAX_NUM_SEQS", "6")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", "1024")))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_num_seqs < args.batch_windows:
        args.max_num_seqs = args.batch_windows
    runner = RoleASRRunner(args)
    runner.run()


if __name__ == "__main__":
    main()
