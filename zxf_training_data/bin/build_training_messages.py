#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
SYSTEM_PROMPT = "你是张雪峰，按张雪峰本人风格回答升学规划、专业选择、就业和考研相关问题。"
MONOLOGUE_USER_PROMPT = "请用你的风格把这个话题讲透。"
SYNTHETIC_JOB_INSTRUCTION = (
    "根据下面这段张雪峰的回答，反推出一个真实用户可能提出的问题。"
    "只输出一个自然、具体的问题，不要解释。"
)


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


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


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clean_text(text: str) -> str:
    text = (text or "").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sort_key(row: dict) -> tuple:
    return (
        int(row.get("index") or 0),
        row.get("session_name") or "",
        role_session_key(row),
        float(row.get("start") or 0.0),
        float(row.get("end") or 0.0),
        row.get("role") or "",
    )


def role_session_key(row: dict) -> str:
    return row.get("role_session_key") or row.get("role_session") or row.get("session_name") or ""


def context_session_key(row: dict) -> str:
    return row.get("context_session_key") or role_session_key(row)


def row_context_start(row: dict) -> float:
    return float(row.get("context_start") if row.get("context_start") is not None else row.get("start") or 0.0)


def row_context_end(row: dict) -> float:
    return float(row.get("context_end") if row.get("context_end") is not None else row.get("end") or 0.0)


def context_sort_key(row: dict) -> tuple:
    return (
        context_session_key(row),
        row_context_start(row),
        row_context_end(row),
        row.get("role") or "",
        int(row.get("index") or 0),
    )


def load_source_context(path: Path | None) -> dict[str, dict]:
    if not path or not path.exists():
        return {}
    out = {}
    for row in read_jsonl(path):
        row_id = row.get("id")
        if row_id:
            out[row_id] = row
    return out


def attach_source_context(records: list[dict], source_context: dict[str, dict]) -> None:
    for row in records:
        item = source_context.get(row.get("id") or "")
        row["role_session_key"] = role_session_key(row)
        if not item:
            row["context_session_key"] = row["role_session_key"]
            row["context_start"] = float(row.get("start") or 0.0)
            row["context_end"] = float(row.get("end") or 0.0)
            row["context_time_axis"] = "role_session"
            continue
        run_file_count = int(item.get("source_run_file_count") or 1)
        source_run_key = item.get("source_run_key")
        offset = float(item.get("source_run_offset_sec") or 0.0)
        row["source_run_key"] = source_run_key
        row["source_run_file_count"] = run_file_count
        row["source_run_position"] = item.get("source_run_position")
        row["source_run_offset_sec"] = round(offset, 3)
        row["source_run_prev_id"] = item.get("source_run_prev_id")
        row["source_run_next_id"] = item.get("source_run_next_id")
        row["source_boundary_context_possible"] = bool(item.get("source_boundary_context_possible"))
        row["src_path"] = item.get("src_path")
        row["context_session_key"] = source_run_key if source_run_key and run_file_count > 1 else row["role_session_key"]
        row["context_start"] = round(offset + float(row.get("start") or 0.0), 3)
        row["context_end"] = round(offset + float(row.get("end") or 0.0), 3)
        row["context_time_axis"] = "source_run" if source_run_key and run_file_count > 1 else "role_session"


def load_role_transcripts(transcript_root: Path, allowed_sources: set[str]) -> list[dict]:
    files = sorted(transcript_root.glob("group_*/group_*.jsonl"))
    if not files:
        raise SystemExit(f"no role ASR group jsonl files under: {transcript_root}")

    records: list[dict] = []
    bad_source = Counter()
    for path in files:
        for row in read_jsonl(path):
            source = row.get("asr_source")
            if source not in allowed_sources:
                bad_source[str(source)] += 1
                continue
            text = clean_text(row.get("text") or "")
            if not text:
                continue
            row = dict(row)
            row["text"] = text
            records.append(row)

    if bad_source:
        raise SystemExit(f"refusing disallowed ASR sources in training input: {dict(bad_source)}")
    if not records:
        raise SystemExit("no non-empty role_reasr transcript records found")
    records.sort(key=sort_key)
    return records


def split_name(split_key: str) -> str:
    value = int(hashlib.sha1(split_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 90:
        return "train"
    if value < 95:
        return "valid"
    return "test"


def stable_json_hash(payload: dict) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def episode_content_hash(episode: dict) -> str:
    return stable_json_hash(
        {
            "type": episode.get("type"),
            "session_name": episode.get("session_name"),
            "role_session_key": episode.get("role_session_key"),
            "context_session_key": episode.get("context_session_key"),
            "context_time_axis": episode.get("context_time_axis"),
            "source_run_key": episode.get("source_run_key"),
            "start": episode.get("start"),
            "end": episode.get("end"),
            "turn_ids": episode.get("turn_ids") or [],
            "messages": episode.get("messages") or [],
        }
    )


def attach_episode_content_hashes(episodes: list[dict]) -> None:
    for episode in episodes:
        content_hash = episode_content_hash(episode)
        episode["content_hash"] = content_hash
        episode.setdefault("metadata", {})["content_hash"] = content_hash


def merge_record_into_turn(turn: dict, row: dict) -> None:
    turn["end"] = max(float(turn["end"]), float(row["end"]))
    turn["context_end"] = max(float(turn.get("context_end") or turn["end"]), row_context_end(row))
    turn["duration"] = round(float(turn["context_end"]) - float(turn.get("context_start") or turn["start"]), 3)
    turn["text"] = clean_text(turn["text"] + " " + row["text"])
    turn["window_ids"].append(row["window_id"])
    turn["source_window_count"] += 1
    turn["diarization_confidence"] = min(
        float(turn.get("diarization_confidence") or 1.0),
        float(row.get("diarization_confidence") or 0.5),
    )


def build_turns(records: list[dict], args: argparse.Namespace) -> list[dict]:
    turns: list[dict] = []
    for row in records:
        if row["role"] not in {"host", "caller"}:
            continue
        if (
            turns
            and turns[-1]["session_name"] == row["session_name"]
            and turns[-1].get("audio_filepath") == row.get("audio_filepath")
            and turns[-1]["context_session_key"] == context_session_key(row)
            and turns[-1]["role"] == row["role"]
            and row_context_start(row) - float(turns[-1].get("context_end") or turns[-1]["end"]) <= args.turn_merge_gap
            and len(turns[-1]["text"]) + len(row["text"]) <= args.max_turn_chars
            and row_context_end(row) - float(turns[-1].get("context_start") or turns[-1]["start"]) <= args.max_turn_seconds
        ):
            merge_record_into_turn(turns[-1], row)
            continue
        turns.append(
            {
                "turn_id": f"turn_{len(turns) + 1:09d}",
                "session_name": row["session_name"],
                "role_session_key": role_session_key(row),
                "context_session_key": context_session_key(row),
                "context_time_axis": row.get("context_time_axis") or "role_session",
                "source_run_key": row.get("source_run_key"),
                "source_run_file_count": row.get("source_run_file_count"),
                "source_run_position": row.get("source_run_position"),
                "source_run_offset_sec": row.get("source_run_offset_sec"),
                "source_run_prev_id": row.get("source_run_prev_id"),
                "source_run_next_id": row.get("source_run_next_id"),
                "source_boundary_context_possible": row.get("source_boundary_context_possible"),
                "src_path": row.get("src_path"),
                "group_id": row.get("group_id"),
                "id": row.get("id"),
                "index": row.get("index"),
                "audio_filepath": row.get("audio_filepath"),
                "role": row["role"],
                "role_name": row["role_name"],
                "start": float(row["start"]),
                "end": float(row["end"]),
                "context_start": row_context_start(row),
                "context_end": row_context_end(row),
                "duration": round(row_context_end(row) - row_context_start(row), 3),
                "text": row["text"],
                "window_ids": [row["window_id"]],
                "source_window_count": 1,
                "diarization_confidence": float(row.get("diarization_confidence") or 0.5),
            }
        )
    return turns


def append_message(messages: list[dict], role: str, text: str) -> None:
    text = clean_text(text)
    if not text:
        return
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"] = clean_text(messages[-1]["content"] + " " + text)
    else:
        messages.append({"role": role, "content": text})


def episode_weight(ep_type: str, confidence: float) -> float:
    if ep_type.startswith("real_qa"):
        return round(max(0.35, min(1.0, confidence)), 3)
    if ep_type == "synthetic_monologue_qa":
        return round(max(0.25, min(0.7, confidence * 0.7)), 3)
    if ep_type == "host_monologue_completion":
        return round(max(0.15, min(0.45, confidence * 0.45)), 3)
    return 0.3


def build_qa_episodes(turns: list[dict], args: argparse.Namespace) -> list[dict]:
    by_session: defaultdict[str, list[dict]] = defaultdict(list)
    for turn in turns:
        by_session[turn["context_session_key"]].append(turn)

    episodes: list[dict] = []
    for conversation_key, session_turns in by_session.items():
        session_turns.sort(key=context_sort_key)
        i = 0
        while i < len(session_turns):
            turn = session_turns[i]
            if turn["role"] != "caller" or len(turn["text"]) < args.min_question_chars:
                i += 1
                continue

            block: list[dict] = []
            j = i
            first_start = row_context_start(turn)
            last_end = first_start
            while j < len(session_turns):
                item = session_turns[j]
                if block and row_context_start(item) - last_end > args.max_episode_gap:
                    break
                if row_context_end(item) - first_start > args.max_episode_seconds:
                    break
                block.append(item)
                last_end = row_context_end(item)
                j += 1
                if args.max_episode_turns > 0 and len(block) >= args.max_episode_turns:
                    break

            if not any(item["role"] == "host" for item in block[1:]):
                i += 1
                continue

            messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
            confidence = 1.0
            user_count = 0
            assistant_count = 0
            for item in block:
                confidence = min(confidence, float(item.get("diarization_confidence") or 0.5))
                if item["role"] == "caller":
                    append_message(messages, "user", item["text"])
                    user_count += 1
                elif item["role"] == "host":
                    append_message(messages, "assistant", item["text"])
                    assistant_count += 1
            if assistant_count == 0 or user_count == 0:
                i += 1
                continue
            ep_type = "real_qa_multi_turn" if user_count > 1 and assistant_count > 1 else "real_qa_single_turn"
            start = min(row_context_start(item) for item in block)
            end = max(row_context_end(item) for item in block)
            source_run_keys = sorted({item.get("source_run_key") for item in block if item.get("source_run_key")})
            audio_ids = sorted({item.get("id") for item in block if item.get("id")})
            episodes.append(
                {
                    "id": f"episode_{len(episodes) + 1:09d}",
                    "type": ep_type,
                    "session_name": block[0]["session_name"],
                    "role_session_key": block[0].get("role_session_key"),
                    "context_session_key": conversation_key,
                    "context_time_axis": block[0].get("context_time_axis") or "role_session",
                    "source_run_key": source_run_keys[0] if len(source_run_keys) == 1 else None,
                    "group_id": block[0].get("group_id"),
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(end - start, 3),
                    "turn_ids": [item["turn_id"] for item in block],
                    "messages": messages,
                    "metadata": {
                        "source": "role_reasr",
                        "context_session_key": conversation_key,
                        "context_time_axis": block[0].get("context_time_axis") or "role_session",
                        "source_run_keys": source_run_keys,
                        "audio_ids": audio_ids,
                        "spans_audio_files": len(audio_ids) > 1,
                        "diarization_confidence": round(confidence, 3),
                        "sample_weight": episode_weight(ep_type, confidence),
                    },
                }
            )
            i = max(j, i + 1)
    return episodes


def caller_ranges(turns: list[dict]) -> dict[str, list[tuple[float, float]]]:
    ranges: defaultdict[str, list[tuple[float, float]]] = defaultdict(list)
    for turn in turns:
        if turn["role"] == "caller":
            ranges[turn["context_session_key"]].append((row_context_start(turn), row_context_end(turn)))
    return ranges


def has_nearby_caller(turn: dict, callers: list[tuple[float, float]], buffer_seconds: float) -> bool:
    start = row_context_start(turn)
    end = row_context_end(turn)
    for c_start, c_end in callers:
        if c_end >= start - buffer_seconds and c_start <= end + buffer_seconds:
            return True
    return False


def build_monologue_items(
    turns: list[dict],
    args: argparse.Namespace,
    blocked_turn_ids: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    blocked_turn_ids = blocked_turn_ids or set()
    callers_by_session = caller_ranges(turns)
    candidates: list[dict] = []
    completion_episodes: list[dict] = []
    for turn in turns:
        if turn["role"] != "host":
            continue
        if turn["turn_id"] in blocked_turn_ids:
            continue
        if len(turn["text"]) < args.min_monologue_chars and float(turn["duration"]) < args.min_monologue_seconds:
            continue
        if has_nearby_caller(turn, callers_by_session.get(turn["context_session_key"], []), args.monologue_caller_buffer):
            continue
        confidence = float(turn.get("diarization_confidence") or 0.5)
        monologue_id = f"monologue_{len(candidates) + 1:09d}"
        item = {
            "monologue_id": monologue_id,
            "session_name": turn["session_name"],
            "role_session_key": turn["role_session_key"],
            "context_session_key": turn["context_session_key"],
            "context_time_axis": turn.get("context_time_axis") or "role_session",
            "source_run_key": turn.get("source_run_key"),
            "audio_ids": [turn.get("id")] if turn.get("id") else [],
            "group_id": turn.get("group_id"),
            "start": round(row_context_start(turn), 3),
            "end": round(row_context_end(turn), 3),
            "duration": round(float(turn["duration"]), 3),
            "assistant_text": turn["text"],
            "turn_ids": [turn["turn_id"]],
            "source": "role_reasr",
            "diarization_confidence": round(confidence, 3),
            "teacher_instruction": SYNTHETIC_JOB_INSTRUCTION,
        }
        candidates.append(item)
        if args.include_monologue_completion:
            ep_type = "host_monologue_completion"
            completion_episodes.append(
                {
                    "id": f"episode_mono_{len(completion_episodes) + 1:09d}",
                    "type": ep_type,
                    "session_name": turn["session_name"],
                    "role_session_key": turn["role_session_key"],
                    "context_session_key": turn["context_session_key"],
                    "context_time_axis": turn.get("context_time_axis") or "role_session",
                    "source_run_key": turn.get("source_run_key"),
                    "group_id": turn.get("group_id"),
                    "start": item["start"],
                    "end": item["end"],
                    "duration": item["duration"],
                    "turn_ids": [turn["turn_id"]],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": MONOLOGUE_USER_PROMPT},
                        {"role": "assistant", "content": turn["text"]},
                    ],
                    "metadata": {
                        "source": "role_reasr",
                        "context_session_key": turn["context_session_key"],
                        "context_time_axis": turn.get("context_time_axis") or "role_session",
                        "source_run_keys": [turn.get("source_run_key")] if turn.get("source_run_key") else [],
                        "audio_ids": [turn.get("id")] if turn.get("id") else [],
                        "spans_audio_files": False,
                        "diarization_confidence": round(confidence, 3),
                        "sample_weight": episode_weight(ep_type, confidence),
                    },
                }
            )
    return candidates, completion_episodes


def load_synthetic_questions(path: Path | None) -> dict[str, str]:
    if not path:
        return {}
    questions = {}
    for row in read_jsonl(path):
        monologue_id = row.get("monologue_id")
        question = clean_text(row.get("question") or row.get("user_question") or "")
        if monologue_id and question:
            questions[monologue_id] = question
    return questions


def build_synthetic_episodes(candidates: list[dict], questions: dict[str, str]) -> list[dict]:
    episodes = []
    for item in candidates:
        question = questions.get(item["monologue_id"])
        if not question:
            continue
        confidence = float(item.get("diarization_confidence") or 0.5)
        ep_type = "synthetic_monologue_qa"
        episodes.append(
            {
                "id": f"episode_synth_{len(episodes) + 1:09d}",
                "type": ep_type,
                "session_name": item["session_name"],
                "role_session_key": item.get("role_session_key"),
                "context_session_key": item.get("context_session_key"),
                "context_time_axis": item.get("context_time_axis"),
                "source_run_key": item.get("source_run_key"),
                "group_id": item.get("group_id"),
                "start": item["start"],
                "end": item["end"],
                "duration": item["duration"],
                "turn_ids": item["turn_ids"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": item["assistant_text"]},
                ],
                "metadata": {
                    "source": "role_reasr+synthetic_question",
                    "context_session_key": item.get("context_session_key"),
                    "context_time_axis": item.get("context_time_axis"),
                    "source_run_keys": [item.get("source_run_key")] if item.get("source_run_key") else [],
                    "audio_ids": item.get("audio_ids") or [],
                    "spans_audio_files": False,
                    "diarization_confidence": round(confidence, 3),
                    "sample_weight": episode_weight(ep_type, confidence),
                    "monologue_id": item["monologue_id"],
                },
            }
        )
    return episodes


def episode_split_key(episode: dict) -> str:
    # Split by source livestream, not by ~30-min audio chunk: chunks of the same
    # run share callers, topics, and overlapping context, so chunk-level hashing
    # leaks one livestream across train/valid/test. session_name is the fallback
    # for episodes without a resolvable source run (it never spans runs).
    return episode.get("source_run_key") or episode["session_name"]


def messages_from_episodes(episodes: list[dict]) -> list[dict]:
    rows = []
    for episode in episodes:
        split_key = episode_split_key(episode)
        split = split_name(split_key)
        rows.append(
            {
                "id": episode["id"],
                "type": episode["type"],
                "split": split,
                "messages": episode["messages"],
                "metadata": {
                    **episode["metadata"],
                    "content_hash": episode.get("content_hash"),
                    "split_key": split_key,
                    "session_name": episode["session_name"],
                    "role_session_key": episode.get("role_session_key"),
                    "context_session_key": episode.get("context_session_key"),
                    "context_time_axis": episode.get("context_time_axis"),
                    "source_run_key": episode.get("source_run_key"),
                    "group_id": episode.get("group_id"),
                    "start": episode["start"],
                    "end": episode["end"],
                    "duration": episode["duration"],
                },
            }
        )
    return rows


def summarize(records: list[dict], turns: list[dict], episodes: list[dict], messages: list[dict]) -> dict:
    qa_turn_ids = {
        turn_id
        for ep in episodes
        if str(ep.get("type") or "").startswith("real_qa")
        for turn_id in (ep.get("turn_ids") or [])
    }
    monologue_turn_ids = {
        turn_id
        for ep in episodes
        if ep.get("type") == "host_monologue_completion"
        for turn_id in (ep.get("turn_ids") or [])
    }
    return {
        "created_at": now_ts(),
        "role_transcript_records": len(records),
        "turns": len(turns),
        "episodes": len(episodes),
        "messages": len(messages),
        "sessions": len({row["session_name"] for row in records}),
        "role_sessions": len({role_session_key(row) for row in records}),
        "context_sessions": len({context_session_key(row) for row in records}),
        "records_by_context_time_axis": dict(Counter(row.get("context_time_axis") for row in records)),
        "episodes_by_type": dict(Counter(ep["type"] for ep in episodes)),
        "episodes_by_context_time_axis": dict(Counter(ep.get("context_time_axis") for ep in episodes)),
        "episodes_spanning_audio_files": sum(1 for ep in episodes if (ep.get("metadata") or {}).get("spans_audio_files")),
        "messages_by_split": dict(Counter(row["split"] for row in messages)),
        "messages_by_type": dict(Counter(row["type"] for row in messages)),
        "qa_turns": len(qa_turn_ids),
        "monologue_turns": len(monologue_turn_ids),
        "monologue_turns_overlapping_qa": len(monologue_turn_ids & qa_turn_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Zhang Xuefeng SFT messages from role-aware ASR transcripts.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--transcript-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--source-context", type=Path, default=None)
    parser.add_argument("--synthetic-questions", type=Path)
    parser.add_argument("--allowed-source", action="append", default=["role_reasr", "role_reasr_cleaned"])
    parser.add_argument("--turn-merge-gap", type=float, default=1.5)
    parser.add_argument("--max-turn-seconds", type=float, default=240.0)
    parser.add_argument("--max-turn-chars", type=int, default=3000)
    parser.add_argument("--max-episode-gap", type=float, default=45.0)
    parser.add_argument("--max-episode-seconds", type=float, default=1200.0)
    parser.add_argument("--max-episode-turns", type=int, default=0, help="0 disables turn-count truncation.")
    parser.add_argument("--min-question-chars", type=int, default=4)
    parser.add_argument("--min-monologue-seconds", type=float, default=45.0)
    parser.add_argument("--min-monologue-chars", type=int, default=120)
    parser.add_argument("--monologue-caller-buffer", type=float, default=90.0)
    parser.add_argument("--include-monologue-completion", action="store_true", default=True)
    parser.add_argument("--no-monologue-completion", dest="include_monologue_completion", action="store_false")
    args = parser.parse_args()

    transcript_root = args.transcript_root or args.root / "transcripts"
    out_dir = args.out_dir or args.root / "datasets"
    source_context_path = args.source_context
    if source_context_path is None:
        candidate = args.root.parent / "zhang_xuefeng_mp3" / "source_context" / "source_files.jsonl"
        source_context_path = candidate if candidate.exists() else None
    records = load_role_transcripts(transcript_root, set(args.allowed_source))
    attach_source_context(records, load_source_context(source_context_path))
    records.sort(key=context_sort_key)
    turns = build_turns(records, args)
    qa_episodes = build_qa_episodes(turns, args)
    qa_turn_ids = {turn_id for ep in qa_episodes for turn_id in (ep.get("turn_ids") or [])}
    monologue_candidates, monologue_episodes = build_monologue_items(turns, args, blocked_turn_ids=qa_turn_ids)
    synthetic_episodes = build_synthetic_episodes(monologue_candidates, load_synthetic_questions(args.synthetic_questions))
    episodes = qa_episodes + synthetic_episodes + monologue_episodes
    attach_episode_content_hashes(episodes)
    messages = messages_from_episodes(episodes)

    write_jsonl(out_dir / "role_transcripts.jsonl", records)
    write_jsonl(out_dir / "role_turns.jsonl", turns)
    write_jsonl(out_dir / "episodes.jsonl", episodes)
    write_jsonl(out_dir / "monologue_candidates.jsonl", monologue_candidates)
    write_jsonl(
        out_dir / "synthetic_question_jobs.jsonl",
        (
            {
                "monologue_id": item["monologue_id"],
                "instruction": item["teacher_instruction"],
                "assistant_text": item["assistant_text"],
                "metadata": {
                    "session_name": item["session_name"],
                    "role_session_key": item.get("role_session_key"),
                    "context_session_key": item.get("context_session_key"),
                    "context_time_axis": item.get("context_time_axis"),
                    "source_run_key": item.get("source_run_key"),
                    "audio_ids": item.get("audio_ids") or [],
                    "group_id": item.get("group_id"),
                    "start": item["start"],
                    "end": item["end"],
                    "source": item["source"],
                },
            }
            for item in monologue_candidates
        ),
    )
    write_jsonl(out_dir / "train_messages.jsonl", (row for row in messages if row["split"] == "train"))
    write_jsonl(out_dir / "valid_messages.jsonl", (row for row in messages if row["split"] == "valid"))
    write_jsonl(out_dir / "test_messages.jsonl", (row for row in messages if row["split"] == "test"))
    write_jsonl(out_dir / "all_messages.jsonl", messages)
    summary = summarize(records, turns, episodes, messages)
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
