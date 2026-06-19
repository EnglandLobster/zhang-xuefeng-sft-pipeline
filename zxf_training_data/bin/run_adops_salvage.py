#!/usr/bin/env python3
"""LLM-driven span-level salvage of ad_ops-quarantined ZXF episodes.

Background: the episode-level LLM review excluded 2269 episodes as ``ad_ops``.
But audit showed ~80% of that text is real college-advising Q&A, life stories,
and values monologue — the "soul" — with selling lines mixed in sentence by
sentence (62% of ad_ops episodes are single-turn, and soft-ad passages often
carry no keyword). Dropping the whole episode threw the soul out with the ad.

This script salvages them WITHOUT rewriting any text:
- The LLM reads each assistant turn and returns ``drop_spans``: verbatim
  substrings that are pure selling / livestream operation (链接/下单/点到X万连麦/
  发货/赠品/价格/商品名推销...). It must quote them exactly, not paraphrase.
- The program deletes those spans literally (str.replace, like the ASR
  corrector's from/to), leaving the soul text untouched.
- The LLM also returns ``salvage_label`` for the cleaned episode:
  real_qa / multi_turn_qa / host_monologue / discard (if nothing of value
  remains after removing ads).

Only labeling + verbatim deletion — no generation — so ZXF's wording, style,
jokes, swearing and values are preserved exactly.

Reuses the LLM client pattern (dotenv / threadpool / retry / resume / JSON
parse) from run_llm_reviews.py and run_final_asr_corrections.py.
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

SYSTEM_PROMPT = """你是张雪峰直播语料的"带货剥离"清洗员。

你面对的样本之前被整条判为"广告(ad_ops)"丢弃了。但事实是：这些样本里绝大部分是张雪峰真正有价值的内容——升学规划问答、专业分析、人生感悟、社会观察、段子、价值观输出(这些是"灵魂"，必须保留)，只是中间夹杂了带货/直播运营的句子。

你的任务：把"纯带货/纯运营"的句子逐字摘出来(供程序删除)，其余灵魂内容原样保留。

必须删除(drop)的，只有这几类纯运营句：
- 报商品链接/下单：如"X号链接"、"拍一号链接"、"赶紧拍"、"下单"、"现货/发货/七天物流/退换货"、"赠品/送你"、"定价XXX卖XXX"、"原价/优惠"、"小黄车/客服"。
- 催互动话术：如"点赞点到X万再连麦"、"评论区扣个X"、"想连麦的扣1"。
- 纯推销商品：成段介绍"提分笔记/分层练/错题本/真题/预测卷/教辅"等自家商品的购买理由、价格、怎么拍、送什么(即使没出现链接号，只要整句是在劝你买，也算)。

绝对不要删(keep)的灵魂内容：
- 任何升学/专业/就业/考研的分析和建议。
- 人生感悟、社会观察、价值观、励志金句、段子、个人经历、脏话口头禅("他妈""牛逼"等)。
- 张雪峰讲解知识点、命题趋势、学习方法(即使这是为了引出商品，讲解本身的干货要留)。

判断原则：
- drop_spans 必须是原文中逐字连续出现的片段，不能意译、不能改写、不能合并跨多处的文字。宁可分成多个短 span，也不要写一个不精确的长 span。
- 拿不准一句话是不是带货时，倾向保留(keep)。带货是少数，灵魂是多数。
- 只输出 JSON，不要输出 Markdown 或解释。"""

USER_TEMPLATE = """请对下面这个被误判为广告的样本做"带货剥离"。

输出 JSON：
{{
  "drops": [
    {{"message_index": 整数, "span": "原文中逐字连续的纯带货片段"}}
  ],
  "salvage_label": "real_qa" | "multi_turn_qa" | "host_monologue" | "discard",
  "confidence": 0.0 到 1.0,
  "evidence": "简短中文理由"
}}

字段说明：
- drops：所有需要删除的纯带货/运营片段。span 必须能在对应 message_index 的原文里逐字搜到。没有要删的就给空数组。
- salvage_label：删除带货后，剩余内容属于哪类——
  - real_qa / multi_turn_qa：剩余是连麦问答(user 提问，assistant 是张雪峰回答)。
  - host_monologue：剩余是张雪峰大段独白(讲道理、讲段子、讲人生)。
  - discard：删完带货后几乎不剩有价值内容(整条本就是纯广告)，应丢弃。
- message_index 用下方每条消息前标注的 index。

样本：
{job_json}
"""

LABELS = {"real_qa", "multi_turn_qa", "host_monologue", "discard"}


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


def review_label(row: dict) -> str | None:
    return ((row.get("metadata") or {}).get("episode_review") or {}).get("label")


def indexed_messages(row: dict) -> list[dict]:
    out = []
    for index, message in enumerate(row.get("messages") or []):
        if message.get("role") == "system":
            continue
        out.append({"index": index, "role": message.get("role"), "content": str(message.get("content") or "")})
    return out


def validate_result(obj: dict, row: dict) -> dict:
    label = str(obj.get("salvage_label") or "").strip()
    if label not in LABELS:
        raise ValueError(f"bad salvage_label: {label}")
    confidence = float(obj.get("confidence"))
    if not 0 <= confidence <= 1:
        raise ValueError(f"bad confidence: {confidence}")
    messages = row.get("messages") or []
    drops = obj.get("drops") or []
    if not isinstance(drops, list):
        raise ValueError("drops must be a list")
    normalized = []
    skipped: list[dict] = []
    for item in drops:
        if not isinstance(item, dict):
            raise ValueError("bad drop item")
        idx = int(item.get("message_index"))
        span = str(item.get("span") or "")
        if idx < 0 or idx >= len(messages):
            raise ValueError(f"bad message_index {idx}")
        if not span:
            continue
        if span not in str(messages[idx].get("content") or ""):
            # Span must be deleted verbatim. If the LLM's quote drifts slightly
            # (a punctuation/char off), skip just this span rather than failing
            # the whole episode — a missed ad line is far cheaper than losing the
            # whole salvaged answer, and we never delete text that isn't matched.
            skipped.append({"message_index": idx, "span": span})
            continue
        normalized.append({"message_index": idx, "span": span})
    return {
        "salvage_label": label,
        "confidence": round(confidence, 3),
        "drops": normalized,
        "skipped_spans": skipped,
        "evidence": str(obj.get("evidence") or "").strip(),
    }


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


def build_prompt(row: dict, msgs: list[dict]) -> list[dict]:
    compact = {
        "episode_id": row.get("id"),
        "type": row.get("type"),
        "messages": msgs,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(job_json=json.dumps(compact, ensure_ascii=False, indent=2))},
    ]


def chunk_messages(msgs: list[dict], max_chars: int) -> list[list[dict]]:
    """Split indexed messages into chunks under max_chars (keeps absolute index)."""
    chunks: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for m in msgs:
        mlen = len(m["content"])
        if current and size + mlen > max_chars:
            chunks.append(current)
            current = []
            size = 0
        current.append(m)
        size += mlen
    if current:
        chunks.append(current)
    return chunks


def call_with_retry(row: dict, msgs: list[dict], args) -> dict:
    """One LLM call over a message subset; returns validated result, raises on failure."""
    prompt = build_prompt(row, msgs)
    last_error = None
    for attempt in range(1, args.retries + 1):
        try:
            content = openai_chat(args, prompt)
            return validate_result(parse_json_object(content), row)
        except Exception as exc:
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(last_error)


def salvage_episode(row: dict, args) -> dict:
    key = episode_key(row)
    msgs = indexed_messages(row)
    total_chars = sum(len(m["content"]) for m in msgs)
    try:
        if total_chars <= args.chunk_chars:
            result = call_with_retry(row, msgs, args)
        else:
            # Long episode: split by messages so no single request is truncated.
            # drops carry absolute message_index so they merge cleanly; label is
            # voted (any QA -> multi_turn_qa, else monologue, all discard -> discard).
            all_drops: list[dict] = []
            all_skipped: list[dict] = []
            labels: list[str] = []
            confs: list[float] = []
            for chunk in chunk_messages(msgs, args.chunk_chars):
                part = call_with_retry(row, chunk, args)
                all_drops.extend(part["drops"])
                all_skipped.extend(part.get("skipped_spans") or [])
                labels.append(part["salvage_label"])
                confs.append(part["confidence"])
            non_discard = [l for l in labels if l != "discard"]
            if not non_discard:
                merged_label = "discard"
            elif any(l in {"real_qa", "multi_turn_qa"} for l in non_discard):
                merged_label = "multi_turn_qa"
            else:
                merged_label = "host_monologue"
            result = {
                "salvage_label": merged_label,
                "confidence": round(sum(confs) / len(confs), 3) if confs else 0.0,
                "drops": all_drops,
                "skipped_spans": all_skipped,
                "evidence": "chunked salvage merge",
            }
        return {
            "content_hash": key,
            "episode_id": row.get("id"),
            "split": row.get("split"),
            "created_at": now_ts(),
            "model": args.model,
            "salvage": result,
        }
    except Exception as exc:
        return {
            "content_hash": key,
            "episode_id": row.get("id"),
            "split": row.get("split"),
            "created_at": now_ts(),
            "model": args.model,
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM span-level salvage of ad_ops quarantined episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--quarantine", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--model")
    parser.add_argument("--label", default="ad_ops", help="quarantine label to salvage")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--chunk-chars", type=int, default=4000, help="split an episode into message chunks under this size")
    parser.add_argument("--response-format-json", action="store_true")
    args = parser.parse_args()

    load_dotenv(args.env_file)
    args.base_url = args.base_url or os.environ.get("LLM_BASE_URL")
    args.api_key = args.api_key or os.environ.get("LLM_API_KEY")
    args.model = args.model or os.environ.get("LLM_MODEL")
    if not args.base_url or not args.api_key or not args.model:
        raise SystemExit("LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL are required")

    quarantine_path = args.quarantine or args.root / "datasets_final_terms" / "episode_quarantine.jsonl"
    out_path = args.out or args.root / "cleaning" / "adops_salvage.jsonl"
    done = {str(r.get("content_hash")) for r in read_jsonl(out_path)} if out_path.exists() else set()

    episodes = [
        row
        for row in read_jsonl(quarantine_path)
        if review_label(row) == args.label and episode_key(row) not in done
    ]
    if args.max_jobs:
        episodes = episodes[: args.max_jobs]
    if not episodes:
        print(json.dumps({"created_at": now_ts(), "status": "nothing_to_do", "out": str(out_path)}, ensure_ascii=False), flush=True)
        return

    print(json.dumps({"created_at": now_ts(), "jobs": len(episodes), "out": str(out_path), "model": args.model}, ensure_ascii=False), flush=True)
    completed = errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(salvage_episode, row, args) for row in episodes]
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
