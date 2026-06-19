#!/usr/bin/env python3
"""LLM-driven dialogue structure labeling for ZXF QA episodes.

Heuristics (ACK_RE / OPERATION_RE) cannot enumerate every parent
back-channel, elicited supplement, or livestream operation aside, and they
cannot reliably tell whether a parent utterance opens a *new* question or
merely interjects mid-answer. That boundary decision is exactly what causes
the "answers half and stops" behaviour when a single Zhang Xuefeng answer is
split across several assistant fragments.

This script asks the LLM to label each message structurally WITHOUT rewriting
any text. The downstream builder (build_merged_turn_sft.py) consumes these
labels to stitch fragmented answers back into complete turns and to split on
genuine new questions only. Keeping the LLM to labeling (not rewriting)
preserves the original speech style verbatim and avoids hallucinated content.

Labels:
- user.new_question  : a genuine new question that should open a new QA turn
- user.supplement    : extra info for the current question; merge into it
- user.interjection  : back-channel / ack / off-topic chatter; drop it
- user.echo          : ASR mis-attribution — a fragment of what Zhang Xuefeng
                       just said, wrongly cut into the user turn (e.g. an echo
                       of his previous line); drop it without breaking the
                       stitch of the surrounding assistant answer
- assistant.zxf      : everything in an assistant turn (speaker diarization +
                       voiceprint already isolated Zhang Xuefeng, so keep it
                       all — selling, "点赞点到X万", calling the co-host
                       "接班老师" up as a live example are all his own words)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))

SYSTEM_PROMPT = """你是中文对话结构标注专家，处理张雪峰升学规划直播连麦语料。

语料来自语音转写。说话人分离（NeMo diarization）和声纹验证已经把 assistant 轮基本净化为张雪峰本人，所以 assistant 的内容一律视为张雪峰说的，全部保留——包括卖货、催点赞“点到多少万”、招呼“接班老师”上来当连麦案例，这些都是他本人的直播内容和特色，不要丢。

真正的结构噪声在 user 轮，有两类：
1. 家长/学生的纯附和（“嗯”“对”“是吧”“好的”），把张雪峰一段完整回答切成了好几段。
2. ASR 错切/回声：把张雪峰刚说的半句话错误地切到了 user 轮（比如 user 轮内容几乎是上一条 assistant 末尾的复述）。

你的唯一任务是给每条消息打结构标签，绝对不要改写、不要润色、不要总结任何文本。

标签定义：
- 对 user 消息：
  - new_question：一个真正的新问题/新咨询，应当开启新一轮问答。
  - supplement：不是新问题，只是对“当前正在咨询的问题”补充信息（补分数、补省份、补孩子情况、回答张雪峰的反问等）。
  - interjection：纯附和、口头确认、跑题闲聊，没有实质信息。
  - echo：明显是把张雪峰刚说的话错切/回声到了 user 轮（内容与上一条 assistant 末尾高度重复、或是连麦切换时的串音），不是连麦者真正在说的话。
- 对 assistant 消息：
  - zxf：assistant 轮的全部内容，一律标 zxf 保留。

判断原则：
- 只有当家长抛出一个明显不同的新诉求时才标 new_question；围绕同一个孩子/同一件事的追加细节一律 supplement。
- 张雪峰回答中间被一句附和或一段回声打断，前后两段 assistant 都标 zxf（程序会自动缝合），中间那条 user 标 interjection 或 echo。
- 拿不准 user 是 new_question 还是 supplement 时，倾向 supplement。
- 只输出 JSON，不要输出 Markdown 或解释。"""

USER_TEMPLATE = """请对下面这段连麦对话的每条消息打结构标签。

输出 JSON schema：
{{
  "labels": [
    {{"index": 整数, "role": "user|assistant", "label": "标签"}}
  ]
}}

要求：
- 必须为每一条非 system 消息输出一条 label，index 与下方给出的 index 完全一致。
- user 的 label 只能是 new_question / supplement / interjection / echo。
- assistant 的 label 只能是 zxf。
- 不要修改任何文本，只标注。

对话（index 为消息在原数组中的绝对下标）：
{dialog_json}
"""

USER_LABELS = {"new_question", "supplement", "interjection", "echo"}
ASSISTANT_LABELS = {"zxf"}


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
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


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


def episode_key(row: dict) -> str:
    return str((row.get("metadata") or {}).get("content_hash") or row.get("id") or "")


def is_qa_episode(row: dict) -> bool:
    if not str(row.get("type") or "").startswith("real_qa"):
        return False
    review = (row.get("metadata") or {}).get("episode_review") or {}
    return review.get("decision") == "keep" and review.get("label") in {"real_qa", "multi_turn_qa"}


def labelable_messages(row: dict) -> list[dict]:
    out = []
    for index, message in enumerate(row.get("messages") or []):
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        out.append({"index": index, "role": role, "content": str(message.get("content") or "")})
    return out


def validate_labels(obj: dict, dialog: list[dict]) -> list[dict]:
    raw = obj.get("labels")
    if not isinstance(raw, list):
        raise ValueError("labels must be a list")
    by_index = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("bad label item")
        idx = int(item.get("index"))
        label = str(item.get("label") or "").strip()
        by_index[idx] = label
    normalized = []
    for message in dialog:
        idx = message["index"]
        if idx not in by_index:
            raise ValueError(f"missing label for index {idx}")
        label = by_index[idx]
        allowed = USER_LABELS if message["role"] == "user" else ASSISTANT_LABELS
        if label not in allowed:
            raise ValueError(f"bad label {label!r} for {message['role']} at index {idx}")
        normalized.append({"index": idx, "role": message["role"], "label": label})
    return normalized


def chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    return value if value.endswith("/chat/completions") else value + "/chat/completions"


def openai_chat(args, messages: list[dict]) -> str:
    body = {"model": args.model, "messages": messages, "temperature": args.temperature}
    if args.response_format_json:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        chat_url(args.base_url),
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"HTTP {exc.code}: {detail[:1200]}") from exc
    return payload["choices"][0]["message"]["content"]


def label_episode(row: dict, args) -> dict:
    key = episode_key(row)
    dialog = labelable_messages(row)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(dialog_json=json.dumps(dialog, ensure_ascii=False, indent=2))},
    ]
    last_error = None
    for attempt in range(1, args.retries + 1):
        try:
            content = openai_chat(args, prompt)
            labels = validate_labels(parse_json_object(content), dialog)
            return {
                "content_hash": key,
                "episode_id": row.get("id"),
                "created_at": now_ts(),
                "model": args.model,
                "labels": labels,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(min(2 ** attempt, 20))
    return {
        "content_hash": key,
        "episode_id": row.get("id"),
        "created_at": now_ts(),
        "model": args.model,
        "error": last_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM dialogue structure labeling for ZXF QA episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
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
    args = parser.parse_args()

    load_dotenv(args.env_file)
    args.base_url = args.base_url or os.environ.get("LLM_BASE_URL")
    args.api_key = args.api_key or os.environ.get("LLM_API_KEY")
    args.model = args.model or os.environ.get("LLM_MODEL")
    if not args.base_url or not args.api_key or not args.model:
        raise SystemExit("LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL are required")

    in_path = args.messages or args.root / "datasets_final_terms_asr_corrected" / "all_messages.jsonl"
    out_path = args.out or args.root / "cleaning" / "dialog_segmentation.jsonl"
    done = {str(r.get("content_hash")) for r in read_jsonl(out_path)} if out_path.exists() else set()

    episodes = [row for row in read_jsonl(in_path) if is_qa_episode(row) and episode_key(row) not in done]
    if args.max_jobs:
        episodes = episodes[: args.max_jobs]
    if not episodes:
        print(json.dumps({"created_at": now_ts(), "status": "nothing_to_do", "out": str(out_path)}, ensure_ascii=False), flush=True)
        return

    print(json.dumps({"created_at": now_ts(), "jobs": len(episodes), "out": str(out_path), "model": args.model}, ensure_ascii=False), flush=True)
    completed = errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(label_episode, row, args) for row in episodes]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            append_jsonl(out_path, row)
            completed += 1
            if row.get("error"):
                errors += 1
            if completed % 20 == 0 or completed == len(episodes):
                print(json.dumps({"completed": completed, "total": len(episodes), "errors": errors}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
