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

TERM_SYSTEM_PROMPT = """你是高考升学领域 ASR 术语修正员。你的任务是只修正语音识别中的专有名词、固定术语、院校/专业/选科组合错误。

必须遵守：
- 只改明显的术语错误，例如“强击计划”->“强基计划”，“五花生”->“物化生”，“四电四油”->“四电四邮”。
- 保留原来的口语、语气、顺序、停顿和表达方式。
- 不润色、不扩写、不总结、不把口语改成书面语。
- 不凭空补充原文没有的信息。
- 如果没有足够把握，返回 keep 或 uncertain，并保持 corrected_text 等于原文。
- corrected_text 只能由 corrections 列出的 from -> to 替换得到，不能包含其他任何文字改动。

请只输出 JSON，不要输出 Markdown。"""

TERM_USER_TEMPLATE = """请对下面这条张雪峰直播 ASR 文本做保守术语修正。

你必须输出：
{{
  "decision": "correct" | "keep" | "uncertain",
  "confidence": 0.0 到 1.0,
  "corrected_text": "完整文本；没有高置信修正时必须等于原文",
  "corrections": [
    {{
      "from": "原文中的错误片段",
      "to": "修正后的术语",
      "type": "exam_policy" | "subject_combo" | "school_group" | "school" | "major" | "numbered_project" | "other",
      "confidence": 0.0 到 1.0,
      "reason": "简短中文理由"
    }}
  ]
}}

候选命中只是提示，不代表一定要改。尤其注意：“强基化学”可能是在说强基里的化学方向，不一定等于“强基计划”。

常见规范术语：
{terms}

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


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if not path.exists():
        return done
    for row in read_jsonl(path):
        if row.get("job_id") and row.get("text_sha256"):
            done.add((row["job_id"], row["text_sha256"]))
    return done


def done_key(job: dict) -> tuple[str, str]:
    return (str(job.get("job_id") or ""), str(job.get("text_sha256") or ""))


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


def validate_term_decision(obj: dict, source_text: str) -> dict:
    allowed = {"correct", "keep", "uncertain"}
    decision = obj.get("decision")
    if decision not in allowed:
        raise ValueError(f"bad decision: {decision}")
    confidence = float(obj.get("confidence"))
    if confidence < 0 or confidence > 1:
        raise ValueError(f"bad confidence: {confidence}")
    corrected_text = str(obj.get("corrected_text") or "").strip()
    if not corrected_text:
        corrected_text = source_text
    corrections = obj.get("corrections") or []
    if not isinstance(corrections, list):
        raise ValueError("corrections must be a list")
    normalized = []
    for item in corrections:
        if not isinstance(item, dict):
            raise ValueError("bad correction item")
        from_text = str(item.get("from") or "").strip()
        to_text = str(item.get("to") or "").strip()
        if not from_text or not to_text:
            raise ValueError("correction from/to are required")
        item_conf = float(item.get("confidence"))
        if item_conf < 0 or item_conf > 1:
            raise ValueError(f"bad correction confidence: {item_conf}")
        normalized.append(
            {
                "from": from_text,
                "to": to_text,
                "type": str(item.get("type") or "other"),
                "confidence": round(item_conf, 3),
                "reason": str(item.get("reason") or "").strip(),
            }
        )
    if decision == "correct" and corrected_text == source_text:
        decision = "keep"
    if decision == "correct" and not normalized:
        raise ValueError("correct decision requires corrections")
    if decision in {"keep", "uncertain"}:
        corrected_text = source_text
        normalized = []
    return {
        "decision": decision,
        "confidence": round(confidence, 3),
        "corrected_text": corrected_text,
        "corrections": normalized,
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


def build_messages(job: dict) -> list[dict]:
    compact = {
        "job_id": job.get("job_id"),
        "window_id": job.get("window_id"),
        "session_name": job.get("session_name"),
        "group_id": job.get("group_id"),
        "role_name": job.get("role_name"),
        "start": job.get("start"),
        "end": job.get("end"),
        "matched_terms": job.get("matched_terms"),
        "text": job.get("text"),
        "neighbors": job.get("neighbors"),
    }
    terms = "、".join(job.get("canonical_terms") or [])
    return [
        {"role": "system", "content": TERM_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": TERM_USER_TEMPLATE.format(
                terms=terms,
                job_json=json.dumps(compact, ensure_ascii=False, indent=2),
            ),
        },
    ]


def review_job(
    job: dict,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    timeout: float,
    retries: int,
    response_format_json: bool,
) -> tuple[str, dict]:
    job_id = job["job_id"]
    messages = build_messages(job)
    request_hash = stable_hash(
        {
            "task": "term",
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
            decision = validate_term_decision(raw_decision, str(job.get("text") or ""))
            return (
                "success",
                {
                    "job_id": job_id,
                    "window_id": job.get("window_id"),
                    "session_name": job.get("session_name"),
                    "group_id": job.get("group_id"),
                    "created_at": now_ts(),
                    "request_hash": request_hash,
                    "model": model,
                    "text_sha256": job.get("text_sha256"),
                    "matched_terms": job.get("matched_terms") or [],
                    "review": decision,
                },
            )
        except Exception as exc:  # noqa: BLE001 - persisted for batch audit.
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(min(2**attempt, 20))
    return (
        "failed",
        {
            "job_id": job_id,
            "window_id": job.get("window_id"),
            "session_name": job.get("session_name"),
            "group_id": job.get("group_id"),
            "created_at": now_ts(),
            "request_hash": request_hash,
            "model": model,
            "text_sha256": job.get("text_sha256"),
            "error": last_error,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible LLM reviews for term correction jobs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--failed", type=Path)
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
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs_path = args.jobs or args.root / "cleaning" / "term_correction_jobs.jsonl"
    out_path = args.out or args.root / "cleaning" / "term_llm_reviews.jsonl"
    failed_path = args.failed or args.root / "cleaning" / "term_llm_failed.jsonl"
    jobs = list(read_jsonl(jobs_path))
    if args.dry_run:
        if not jobs:
            print(json.dumps({"event": "dry_run", "jobs": 0}, ensure_ascii=False))
            return
        print(json.dumps(build_messages(jobs[0]), ensure_ascii=False, indent=2))
        return
    if not args.base_url or not args.api_key or not args.model:
        raise SystemExit("LLM_BASE_URL, LLM_API_KEY/OPENAI_API_KEY, and LLM_MODEL are required")

    done = load_done(out_path)
    pending_jobs = [job for job in jobs if done_key(job) not in done]
    if args.max_jobs > 0:
        # Slice after the done-filter so --max-jobs N always means "the next N
        # unprocessed jobs", not "the first N rows of the file".
        pending_jobs = pending_jobs[: args.max_jobs]
    pending_total = len(pending_jobs)
    print(
        json.dumps(
            {
                "event": "start",
                "task": "term",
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
                        "task": "term",
                        "processed": processed,
                        "failed": failed,
                        "pending_total": pending_total,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    worker_args = (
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
            {
                "event": "done",
                "processed": processed,
                "failed": failed,
                "out": str(out_path),
                "failed_path": str(failed_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
