#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))


ROLE_SYSTEM_PROMPT = """你是语音转写数据清洗员。任务是判断张雪峰直播数据中的说话人角色是否正确。

已知角色：
- 张雪峰：主播/回答者/讲解者，常以“家长”“孩子”“我跟你说”“大家注意”等方式讲解升学、专业、就业、考研。
- 连麦人：提问者/家长/学生，常说“老师您好”“我想问”“我们家孩子”“请问”等。
- 其他主播/助教/带货搭档：不是张雪峰本人，即使在讲解，也不能作为张雪峰 assistant 进入主训练集。

请只输出 JSON，不要输出 Markdown。"""


ROLE_USER_TEMPLATE = """请判断下面这个 role_session 的角色标注是否正确。

你必须输出：
{{
  "decision": "keep" | "swap" | "exclude_other_speaker" | "uncertain",
  "confidence": 0.0 到 1.0,
  "evidence": "简短中文理由",
  "affected_roles": ["张雪峰", "连麦人"]
}}

决策含义：
- keep：当前 张雪峰/连麦人 标注可信。
- swap：当前 张雪峰 和 连麦人 主要标反，应互换。
- exclude_other_speaker：包含非张雪峰主播/助教/带货搭档，不能进入主训练集。
- uncertain：证据不足或混杂严重，进入隔离池。

数据：
{job_json}
"""

EPISODE_SYSTEM_PROMPT = """你是训练数据质检员。任务是判断张雪峰直播转写构造出的对话/独白样本是否适合进入主训练集。

主训练集只保留：
- 真实连麦问答：user 是提问者，assistant 是张雪峰本人回答。
- 高质量多轮问答：上下文连贯，角色没有混乱。
- 高质量张雪峰本人独白：不是其他主播/助教/带货搭档。

排除：
- 广告运营、带货、引导点赞/评论/下单。
- 非张雪峰主播/助教。
- ASR明显坏、问题和回答不匹配、角色混乱。

请只输出 JSON，不要输出 Markdown。"""

EPISODE_USER_TEMPLATE = """请判断下面这个训练样本是否适合进入主训练集。

你必须输出：
{{
  "decision": "keep" | "exclude" | "uncertain",
  "label": "real_qa" | "multi_turn_qa" | "host_monologue" | "ad_ops" | "other_speaker" | "bad_asr" | "role_uncertain" | "mismatch",
  "confidence": 0.0 到 1.0,
  "evidence": "简短中文理由"
}}

数据：
{job_json}
"""


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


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


def stable_hash(payload: dict) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def done_key(row: dict) -> str | None:
    job_id = row.get("job_id")
    if not job_id:
        return None
    content_hash = row.get("content_hash")
    if content_hash:
        return f"{job_id}:{content_hash}"
    return str(job_id)


def load_done(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    for row in read_jsonl(path):
        key = done_key(row)
        if key:
            done.add(key)
    return done


def parse_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def validate_role_decision(obj: dict) -> dict:
    allowed = {"keep", "swap", "exclude_other_speaker", "uncertain"}
    decision = obj.get("decision")
    if decision not in allowed:
        raise ValueError(f"bad decision: {decision}")
    confidence = float(obj.get("confidence"))
    if confidence < 0 or confidence > 1:
        raise ValueError(f"bad confidence: {confidence}")
    evidence = str(obj.get("evidence") or "").strip()
    affected_roles = obj.get("affected_roles") or []
    if not isinstance(affected_roles, list):
        affected_roles = [str(affected_roles)]
    return {
        "decision": decision,
        "confidence": round(confidence, 3),
        "evidence": evidence,
        "affected_roles": affected_roles,
    }


def validate_episode_decision(obj: dict) -> dict:
    allowed_decisions = {"keep", "exclude", "uncertain"}
    allowed_labels = {
        "real_qa",
        "multi_turn_qa",
        "host_monologue",
        "ad_ops",
        "other_speaker",
        "bad_asr",
        "role_uncertain",
        "mismatch",
    }
    decision = obj.get("decision")
    label = obj.get("label")
    if decision not in allowed_decisions:
        raise ValueError(f"bad episode decision: {decision}")
    if label not in allowed_labels:
        raise ValueError(f"bad episode label: {label}")
    confidence = float(obj.get("confidence"))
    if confidence < 0 or confidence > 1:
        raise ValueError(f"bad confidence: {confidence}")
    return {
        "decision": decision,
        "label": label,
        "confidence": round(confidence, 3),
        "evidence": str(obj.get("evidence") or "").strip(),
    }


def chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    return value + "/chat/completions"


def openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    temperature: float,
    timeout: float,
    use_response_format: bool,
) -> str:
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if use_response_format:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        chat_url(base_url),
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        if len(detail) > 1200:
            detail = detail[:1200] + "...<truncated>"
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    return payload["choices"][0]["message"]["content"]


def build_role_messages(job: dict) -> list[dict]:
    compact = {
        "role_session_key": job.get("role_session_key"),
        "session_name": job.get("session_name"),
        "group_id": job.get("group_id"),
        "host_to_second_ratio": job.get("host_to_second_ratio"),
        "min_diarization_confidence": job.get("min_diarization_confidence"),
        "reasons": job.get("reasons"),
        "roles": job.get("roles"),
        "snippets": job.get("snippets"),
    }
    return [
        {"role": "system", "content": ROLE_SYSTEM_PROMPT},
        {"role": "user", "content": ROLE_USER_TEMPLATE.format(job_json=json.dumps(compact, ensure_ascii=False, indent=2))},
    ]


def build_episode_messages(job: dict) -> list[dict]:
    compact = {
        "episode_id": job.get("episode_id"),
        "content_hash": job.get("content_hash"),
        "type": job.get("type"),
        "session_name": job.get("session_name"),
        "role_session_key": job.get("role_session_key"),
        "group_id": job.get("group_id"),
        "start": job.get("start"),
        "end": job.get("end"),
        "messages": job.get("messages"),
        "metadata": job.get("metadata"),
    }
    return [
        {"role": "system", "content": EPISODE_SYSTEM_PROMPT},
        {"role": "user", "content": EPISODE_USER_TEMPLATE.format(job_json=json.dumps(compact, ensure_ascii=False, indent=2))},
    ]


def review_job(
    job: dict,
    task: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    timeout: float,
    retries: int,
    response_format_json: bool,
) -> tuple[str, dict]:
    job_id = job["job_id"]
    messages = build_role_messages(job) if task == "role" else build_episode_messages(job)
    request_hash = stable_hash(
        {
            "task": task,
            "model": model,
            "messages": messages,
            "response_format_json": response_format_json,
        }
    )
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            content = openai_chat(base_url, api_key, model, messages, temperature, timeout, response_format_json)
            raw_decision = parse_json_object(content)
            decision = validate_role_decision(raw_decision) if task == "role" else validate_episode_decision(raw_decision)
            return (
                "success",
                {
                    "job_id": job_id,
                    "role_session_key": job.get("role_session_key"),
                    "episode_id": job.get("episode_id"),
                    "content_hash": job.get("content_hash"),
                    "type": job.get("type"),
                    "start": job.get("start"),
                    "end": job.get("end"),
                    "session_name": job.get("session_name"),
                    "group_id": job.get("group_id"),
                    "created_at": now_ts(),
                    "request_hash": request_hash,
                    "model": model,
                    "review": decision,
                },
            )
        except Exception as exc:  # noqa: BLE001 - store failure details for batch review.
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2**attempt, 20))
    return (
        "failed",
        {
            "job_id": job_id,
            "role_session_key": job.get("role_session_key"),
            "episode_id": job.get("episode_id"),
            "content_hash": job.get("content_hash"),
            "type": job.get("type"),
            "start": job.get("start"),
            "end": job.get("end"),
            "session_name": job.get("session_name"),
            "group_id": job.get("group_id"),
            "created_at": now_ts(),
            "request_hash": request_hash,
            "model": model,
            "error": last_error,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible LLM reviews for ZXF cleaning jobs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--failed", type=Path)
    parser.add_argument("--task", choices=["role", "episode"], default="role")
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--concurrency", type=int, default=int(os.environ.get("LLM_CONCURRENCY", "1")))
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL"))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    parser.add_argument(
        "--response-format-json",
        action="store_true",
        default=os.environ.get("LLM_RESPONSE_FORMAT_JSON", "").lower() in {"1", "true", "yes", "on"},
        help="Send OpenAI response_format={type:json_object}; leave off for Ark models that reject it.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate jobs and print the first prompt without calling LLM.")
    args = parser.parse_args()

    if args.task == "role":
        jobs_path = args.jobs or args.root / "cleaning" / "role_review_jobs.jsonl"
        out_path = args.out or args.root / "cleaning" / "role_llm_reviews.jsonl"
    else:
        jobs_path = args.jobs or args.root / "cleaning" / "episode_review_jobs.jsonl"
        out_path = args.out or args.root / "cleaning" / "episode_llm_reviews.jsonl"
    failed_path = args.failed or args.root / "cleaning" / "llm_failed.jsonl"
    jobs = list(read_jsonl(jobs_path))
    if args.max_jobs > 0:
        jobs = jobs[: args.max_jobs]
    if args.dry_run:
        messages = build_role_messages(jobs[0]) if args.task == "role" else build_episode_messages(jobs[0])
        print(json.dumps(messages, ensure_ascii=False, indent=2))
        return
    if not args.base_url or not args.api_key or not args.model:
        raise SystemExit("LLM_BASE_URL, LLM_API_KEY/OPENAI_API_KEY, and LLM_MODEL are required")

    done = load_done(out_path)
    pending_total = sum(1 for job in jobs if done_key(job) not in done)
    print(
        json.dumps(
            {
                "event": "start",
                "task": args.task,
                "model": args.model,
                "jobs": len(jobs),
                "already_done": len(done),
                "pending": pending_total,
                "concurrency": args.concurrency,
                "out": str(out_path),
                "failed": str(failed_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    processed = 0
    failed = 0
    pending_jobs = [job for job in jobs if done_key(job) not in done]

    def store_result(status: str, payload: dict) -> None:
        nonlocal processed, failed
        if status == "success":
            append_jsonl(out_path, payload)
            processed += 1
        else:
            append_jsonl(failed_path, payload)
            failed += 1
        completed_now = processed + failed
        if args.progress_every > 0 and completed_now % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "task": args.task,
                        "processed": processed,
                        "failed": failed,
                        "pending_total": pending_total,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    worker_args = (
        args.task,
        args.base_url,
        args.api_key,
        args.model,
        args.temperature,
        args.timeout,
        args.retries,
        args.response_format_json,
    )
    if args.concurrency <= 1:
        for job in pending_jobs:
            status, payload = review_job(job, *worker_args)
            store_result(status, payload)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(review_job, job, *worker_args) for job in pending_jobs]
            for future in concurrent.futures.as_completed(futures):
                status, payload = future.result()
                store_result(status, payload)
    print(
        json.dumps(
            {"event": "done", "processed": processed, "failed": failed, "out": str(out_path), "failed_path": str(failed_path)},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
