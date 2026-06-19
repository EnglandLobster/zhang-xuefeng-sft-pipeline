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

SYSTEM_PROMPT = """你是中文语音识别(ASR)转写校对专家。

【这段文本是什么】
这是张雪峰高考升学**直播间录播/连麦的录音，被 ASR 自动转成的文字稿**，话题集中在升学规划、专业选择、高考志愿、考研就业。因为来源是**语音听写**，几乎所有错误都是**听错音**造成的——同音字、近音词、连读切错、口音误听（张雪峰带东北口音），而**不是打字笔误**。所以你判断一个词对不对，要靠耳朵想：「这个字串如果读出来，在上下文里本来最可能是哪个词？」例如「央国企」被听成「杨国旗」、「赋分」被听成「负分」、「地头蛇」被听成「地图车」。

【对话角色】
样本里 assistant 是**张雪峰本人**（主播），user 是**连麦的家长或学生**。这是真实双人对话，不是书面问答。

【这份文本的用途】
它会用来训练数字人，最终经 TTS **由数字人开口说出来**。所以判断标准始终是：**「张雪峰本人会不会这么说」**——是他的口语就保留，只修听错的字。

你的任务不是润色、不是改写、不是总结，而是识别并修正明显由 ASR 听写造成的错字、错词、同音词、近音词和错误断句。

必须遵守：
1. 只修正有充分上下文证据的 ASR 听写错误；优先往「同音/近音」方向想，而不是往「改写更通顺」方向想。
2. 保留张雪峰原有口语风格，包括“家长”“孩子”“对吧”“明白吗”“我跟你说”“呃”等。
3. 不要把口语改成书面语，不要压缩重复句式。
4. 不要删除脏话、东北话、直播口头禅，除非它明显是 ASR 幻觉。
5. 不要改变观点、建议、学校层次、分数、城市、省份、科类、专业判断。
6. 不确定就不要改；如果文本整体 ASR 坏到无法可靠修正，标记 quarantine_bad_asr。
7. 不要纠正涉及时事/政策的专有名词，除非你能从上下文确认它是听错（例如「十五五规划」是真实存在的，不要改成「十四五」）。
8. system message 通常不要修改，除非存在明显错字。
9. 每一处 correction 都必须是局部最小编辑：能改 2 个字就不要替换 20 个字。
10. 不要把“这个这个”“对吧对吧”这类可能属于真实口语停顿/重复的片段整体删掉；只有“办办学”“差差距”这类明显单词内部 ASR 重复才可以合并。
11. 输出必须是 JSON，不要输出 Markdown 或解释性自然语言。"""

DOMAIN_GUIDE = """重点关注这些领域 ASR 错误：

高考志愿与录取：强基、强基计划、综评、综合评价、提前批、普通批、平行志愿、顺序志愿、投档线、录取线、省控线、特控线、一分一段、位次、省排、服从调剂、不服从调剂、退档、滑档、院校专业组、专业组、招生计划、招生简章。

选科与分数：物化生、物化地、物化政、物生地、物生政、史政地、史政生、历政地、赋分、原始分、排名、一本线、本科线、特招线。

学校与组合：985、211、双一流、C9、两电一邮、四电四邮、五院四系、两财一贸、建筑老八校、国防七子、兵工七子、南邮、杭电、南信大、哈工程、国科大、郑大、武大、西电。

专业与就业：计算机科学与技术、软件工程、人工智能、电子信息、通信工程、自动化、电气工程及其自动化、临床医学、口腔医学、法学、汉语言文学、会计学、审计学、金融学、船舶与海洋工程、播音主持、公费师范生、定向师范、警校、军校。

升学考试与学习：考研、保研、复试、调剂、专升本、第二学位、完形填空、阅读理解、七选五、语法填空、应用文、续写、单词、语法。

示例：
- “我们万金天空是不是特别愿意考这种东西？” -> “我们完形填空是不是特别愿意考这种东西？”
- “孩子是吴花生，想学计算机。” -> “孩子是物化生，想学计算机。”
- “普通皮能不能走？” -> “普通批能不能走？”
- “省牌大概三万名。” -> “位次大概三万名。”（仅在分数排名语境下）
- “吭哧瘪肚”“嘎嘎背”“家长”“对吧”这类口语/方言不要改。"""

USER_TEMPLATE = """请对下面这条最终保留训练样本做 ASR 语义纠错。

输出 JSON schema：
{{
  "decision": "keep" | "correct" | "quarantine_bad_asr",
  "confidence": 0.0 到 1.0,
  "corrected_messages": [
    {{"role": "system|user|assistant", "content": "完整修正后文本"}}
  ],
  "corrections": [
    {{
      "message_index": 0,
      "from": "原文错误片段",
      "to": "修正片段",
      "reason": "简短中文理由",
      "confidence": 0.0 到 1.0
    }}
  ],
  "risk_notes": []
}}

要求：
- corrected_messages 必须与原 messages 数量一致、role 顺序一致。
- keep 时 corrected_messages 必须等于原 messages，corrections 为空。
- correct 时只允许做 ASR 纠错，不允许润色、扩写、删改观点。
- quarantine_bad_asr 只用于文本整体 ASR 坏到无法可靠修正。
- correction 的 from/to 必须尽量短，禁止用一个很短的新片段替换包含完整语义的长片段。

领域提示：
{domain_guide}

样本：
{job_json}
"""

CORRECTIONS_ONLY_USER_TEMPLATE = """请对下面这条最终保留训练样本做 ASR 语义纠错。

这次只输出“局部替换操作”，不要复写全文。程序会根据你的 corrections 自动替换原文。

输出 JSON schema：
{{
  "decision": "keep" | "correct" | "quarantine_bad_asr",
  "confidence": 0.0 到 1.0,
  "corrections": [
    {{
      "message_index": 0,
      "from": "原文错误片段",
      "to": "修正片段",
      "reason": "简短中文理由",
      "confidence": 0.0 到 1.0
    }}
  ],
  "risk_notes": []
}}

要求：
- keep 时 corrections 必须为空。
- correct 时只输出有充分上下文证据的 ASR 纠错操作。
- from 必须是原文中逐字连续出现的最短片段；不能意译，不能写近似片段。
- 每个 correction 必须是局部最小编辑：能改 2 个字就不要替换 20 个字。
- 不要把“这个这个”“对吧对吧”这类可能属于真实口语停顿/重复的片段整体删掉。
- 只有“办办学”“差差距”这类明显单词内部 ASR 重复才可以合并。
- quarantine_bad_asr 只用于文本整体 ASR 坏到无法可靠修正。

领域提示：
{domain_guide}

样本：
{job_json}
"""


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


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


def stable_hash(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def done_key(row: dict) -> tuple[str, str]:
    return str(row.get("job_id") or ""), str(row.get("messages_sha256") or "")


def load_done(path: Path) -> set[tuple[str, str]]:
    # Error rows must not count as done, or a transient API failure permanently
    # blocks the job from ever being retried (it then quarantines downstream as
    # missing_review). New runs write errors to a separate .failed file, but
    # legacy review files may still contain inline error rows.
    if not path.exists():
        return set()
    return {done_key(row) for row in read_jsonl(path) if not row.get("error")}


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


def original_messages(job: dict) -> list[dict]:
    return [{"role": m.get("role"), "content": str(m.get("content") or "")} for m in job.get("messages") or []]


def apply_corrections(source_messages: list[dict], corrections: list[dict]) -> list[dict]:
    updated = [{"role": m["role"], "content": m["content"]} for m in source_messages]
    for item in corrections:
        msg_idx = item["message_index"]
        content = updated[msg_idx]["content"]
        from_text = item["from"]
        to_text = item["to"]
        if from_text not in content:
            raise ValueError(f"from text not found during apply: {from_text}")
        updated[msg_idx]["content"] = content.replace(from_text, to_text, 1)
    return updated


def validate_result(obj: dict, job: dict, corrections_only: bool = False) -> dict:
    allowed = {"keep", "correct", "quarantine_bad_asr"}
    decision = obj.get("decision")
    if decision not in allowed:
        raise ValueError(f"bad decision: {decision}")
    confidence = float(obj.get("confidence"))
    if not 0 <= confidence <= 1:
        raise ValueError(f"bad confidence: {confidence}")

    source_messages = original_messages(job)
    corrections = obj.get("corrections") or []
    if not isinstance(corrections, list):
        raise ValueError("corrections must be list")
    normalized_corrections = []
    for item in corrections:
        if not isinstance(item, dict):
            raise ValueError("bad correction item")
        msg_idx = int(item.get("message_index"))
        if msg_idx < 0 or msg_idx >= len(source_messages):
            raise ValueError("bad message_index")
        from_text = str(item.get("from") or "").strip()
        to_text = str(item.get("to") or "").strip()
        item_conf = float(item.get("confidence"))
        if not from_text or not to_text:
            raise ValueError("correction from/to required")
        if not 0 <= item_conf <= 1:
            raise ValueError("bad correction confidence")
        if from_text not in source_messages[msg_idx]["content"]:
            matching_indexes = [idx for idx, message in enumerate(source_messages) if from_text in message["content"]]
            if len(matching_indexes) == 1:
                msg_idx = matching_indexes[0]
            else:
                raise ValueError(f"from text not found: {from_text}")
        if len(from_text) >= 12 and len(to_text) * 2 < len(from_text):
            raise ValueError(f"over-compression correction rejected: {from_text} -> {to_text}")
        normalized_corrections.append(
            {
                "message_index": msg_idx,
                "from": from_text,
                "to": to_text,
                "reason": str(item.get("reason") or "").strip(),
                "confidence": round(item_conf, 3),
            }
        )

    if corrections_only:
        # Without the full corrected_messages cross-check, a from-text that
        # occurs more than once in the target message is ambiguous: replace-first
        # may edit the wrong occurrence. Drop such ops instead of guessing.
        unambiguous = []
        ambiguous_dropped = 0
        for op in normalized_corrections:
            if source_messages[op["message_index"]]["content"].count(op["from"]) != 1:
                ambiguous_dropped += 1
                continue
            unambiguous.append(op)
        normalized_corrections = unambiguous
        normalized_messages = apply_corrections(source_messages, normalized_corrections)
        if ambiguous_dropped:
            risk_notes = obj.get("risk_notes") if isinstance(obj.get("risk_notes"), list) else []
            risk_notes.append({"ambiguous_corrections_dropped": ambiguous_dropped})
            obj = {**obj, "risk_notes": risk_notes}
    else:
        corrected = obj.get("corrected_messages")
        if decision == "quarantine_bad_asr":
            corrected = source_messages
        if not isinstance(corrected, list) or len(corrected) != len(source_messages):
            raise ValueError("corrected_messages length mismatch")

        normalized_messages = []
        for idx, (src, dst) in enumerate(zip(source_messages, corrected, strict=True)):
            if not isinstance(dst, dict):
                raise ValueError("bad corrected message")
            if dst.get("role") != src.get("role"):
                raise ValueError(f"role mismatch at message {idx}")
            normalized_messages.append({"role": src.get("role"), "content": str(dst.get("content") or "")})
        expected_messages = apply_corrections(source_messages, normalized_corrections)
        if normalized_messages != expected_messages:
            raise ValueError("corrected_messages do not match listed corrections")

    any_changed = normalized_messages != source_messages
    if decision == "keep":
        normalized_messages = source_messages
        normalized_corrections = []
    elif decision == "correct":
        if not any_changed:
            decision = "keep"
            normalized_corrections = []
        elif not normalized_corrections:
            raise ValueError("correct decision requires corrections")
    return {
        "decision": decision,
        "confidence": round(confidence, 3),
        "corrected_messages": normalized_messages,
        "corrections": normalized_corrections,
        "risk_notes": obj.get("risk_notes") if isinstance(obj.get("risk_notes"), list) else [],
    }


def chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    return value + "/chat/completions"


def openai_chat(base_url: str, api_key: str, model: str, messages: list[dict], temperature: float, timeout: float, response_format_json: bool) -> str:
    body = {"model": model, "messages": messages, "temperature": temperature}
    if response_format_json:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        chat_url(base_url),
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"HTTP {exc.code}: {detail[:1200]}") from exc
    return payload["choices"][0]["message"]["content"]


def build_messages(job: dict, corrections_only: bool = False) -> list[dict]:
    compact = {
        "job_id": job.get("job_id"),
        "episode_id": job.get("episode_id"),
        "content_hash": job.get("content_hash"),
        "type": job.get("type"),
        "split": job.get("split"),
        "session_name": job.get("session_name"),
        "group_id": job.get("group_id"),
        "start": job.get("start"),
        "end": job.get("end"),
        "episode_review": job.get("episode_review"),
        "messages": job.get("messages"),
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (CORRECTIONS_ONLY_USER_TEMPLATE if corrections_only else USER_TEMPLATE).format(
                domain_guide=DOMAIN_GUIDE,
                job_json=json.dumps(compact, ensure_ascii=False, indent=2),
            ),
        },
    ]


def review_job(job: dict, args: argparse.Namespace) -> tuple[str, dict]:
    messages = build_messages(job, corrections_only=args.corrections_only)
    request_hash = stable_hash({"model": args.model, "messages": messages, "response_format_json": args.response_format_json})
    last_error = None
    for attempt in range(1, args.retries + 1):
        try:
            content = openai_chat(
                args.base_url,
                args.api_key,
                args.model,
                messages,
                args.temperature,
                args.timeout,
                args.response_format_json,
            )
            result = validate_result(parse_json_object(content), job, corrections_only=args.corrections_only)
            return job["job_id"], {
                "job_id": job["job_id"],
                "episode_id": job.get("episode_id"),
                "content_hash": job.get("content_hash"),
                "messages_sha256": job.get("messages_sha256"),
                "created_at": now_ts(),
                "model": args.model,
                "request_hash": request_hash,
                "review": result,
                "raw_response": content,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(min(2 ** attempt, 20))
    error_row = {
        "job_id": job["job_id"],
        "episode_id": job.get("episode_id"),
        "content_hash": job.get("content_hash"),
        "messages_sha256": job.get("messages_sha256"),
        "created_at": now_ts(),
        "model": args.model,
        "error": last_error,
        "request_hash": request_hash,
    }
    if args.fallback_keep_on_error:
        error_row["fallback_error"] = error_row.pop("error")
        error_row["review"] = {
            "decision": "keep",
            "confidence": 0.0,
            "corrected_messages": original_messages(job),
            "corrections": [],
            "risk_notes": [{"fallback_keep_on_error": last_error}],
        }
    return job["job_id"], error_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM ASR semantic corrections for final kept ZXF episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--model")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--response-format-json", action="store_true")
    parser.add_argument("--corrections-only", action="store_true")
    parser.add_argument("--fallback-keep-on-error", action="store_true")
    args = parser.parse_args()

    load_dotenv(args.env_file)
    args.base_url = args.base_url or os.environ.get("LLM_BASE_URL")
    args.api_key = args.api_key or os.environ.get("LLM_API_KEY")
    args.model = args.model or os.environ.get("LLM_MODEL")
    if not args.base_url or not args.api_key or not args.model:
        raise SystemExit("LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL are required")

    jobs_path = args.jobs or args.root / "cleaning" / "final_asr_correction_jobs.jsonl"
    out_path = args.out or args.root / "cleaning" / "final_asr_llm_reviews.jsonl"
    failed_path = out_path.with_name(out_path.stem + ".failed.jsonl")
    done = load_done(out_path)
    jobs = [job for job in read_jsonl(jobs_path) if done_key(job) not in done]
    if args.max_jobs:
        jobs = jobs[: args.max_jobs]
    if not jobs:
        print(json.dumps({"created_at": now_ts(), "status": "nothing_to_do", "out": str(out_path)}, ensure_ascii=False), flush=True)
        return

    print(json.dumps({"created_at": now_ts(), "jobs": len(jobs), "out": str(out_path), "model": args.model}, ensure_ascii=False), flush=True)
    completed = 0
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(review_job, job, args) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            _, row = future.result()
            # Failed jobs go to a separate file so they stay retryable: the
            # reviews file feeds load_done and the downstream apply step.
            append_jsonl(failed_path if row.get("error") else out_path, row)
            completed += 1
            if row.get("error"):
                errors += 1
            if completed % 20 == 0 or completed == len(jobs):
                print(json.dumps({"completed": completed, "total": len(jobs), "errors": errors}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
