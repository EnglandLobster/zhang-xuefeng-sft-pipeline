#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
ALLOWED_TARGET_TERMS = {
    "强基计划",
    "强基",
    "强基线",
    "综合评价",
    "综评",
    "提前批",
    "普通批",
    "平行志愿",
    "顺序志愿",
    "服从调剂",
    "不服从调剂",
    "调剂",
    "退档",
    "滑档",
    "专业调剂",
    "院校专业组",
    "专业组",
    "一分一段",
    "位次",
    "省份",
    "分数线",
    "投档线",
    "录取线",
    "省控线",
    "特控线",
    "省排",
    "省排名",
    "校排",
    "高一",
    "高二",
    "高三",
    "新高三",
    "高三年级",
    "成绩",
    "赋分",
    "赋完分",
    "物化生",
    "物化地",
    "物化政",
    "物生地",
    "物生政",
    "历政地",
    "历地政",
    "历地生",
    "历生地",
    "历政生",
    "史政生",
    "史政地",
    "史地政",
    "四电四邮",
    "两电一邮",
    "五院四系",
    "两财一贸",
    "C9",
    "985",
    "211",
    "双一流",
    "杭电",
    "南信大",
    "南邮",
    "国科大",
    "哈工程",
    "郑大",
    "武大",
    "西电",
    "建筑老八校",
    "国防七子",
    "兵工七子",
    "电力二龙四虎",
    "电子信息",
    "计算机科学与技术",
    "软件工程",
    "人工智能",
    "自动化",
    "电气工程",
    "电气工程及其自动化",
    "电气",
    "电气类",
    "通信工程",
    "船舶与海洋工程",
    "播音主持",
    "播音与主持",
    "临床医学",
    "口腔医学",
    "法学",
    "汉语言文学",
    "会计学",
    "审计学",
    "金融学",
    "公费师范生",
    "定向师范",
    "师范",
    "警校",
    "军校",
    "招生简章",
    "招生计划",
    "志愿填报",
    "填报",
    "选科",
    "第二学位",
    "录走",
    "够到",
    "四调",
    "高考预测卷",
    "双非",
    "黑龙江",
    "河南财经政法",
}


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def stable_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def read_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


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


def load_reviews(path: Path) -> dict[str, dict]:
    reviews = {}
    for row in read_jsonl(path) or []:
        window_id = row.get("window_id")
        if window_id and row.get("review"):
            reviews[window_id] = row
    return reviews


def change_ratio(original: str, corrected: str) -> float:
    if original == corrected:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(None, original, corrected).ratio()


def is_allowed_target(to_text: str) -> bool:
    if to_text in ALLOWED_TARGET_TERMS:
        return True
    return any(term in to_text for term in ALLOWED_TARGET_TERMS if len(term) >= 2)


def apply_listed_replacements(text: str, corrections: list[dict]) -> str:
    out = text
    for item in sorted(corrections, key=lambda r: len(str(r.get("from") or "")), reverse=True):
        from_text = str(item.get("from") or "")
        to_text = str(item.get("to") or "")
        out = out.replace(from_text, to_text)
    return out


def validate_review(row: dict, review_row: dict, args: argparse.Namespace) -> tuple[bool, str, dict]:
    text = str(row.get("text") or "")
    review = review_row.get("review") or {}
    decision = review.get("decision")
    confidence = float(review.get("confidence") or 0)
    corrected = str(review.get("corrected_text") or "")
    corrections = review.get("corrections") or []
    if review_row.get("text_sha256") and review_row["text_sha256"] != stable_text_hash(text):
        return False, "text_hash_mismatch", {}
    if decision != "correct":
        return False, f"review_{decision or 'missing'}", {}
    if confidence < args.min_confidence:
        return False, "low_review_confidence", {}
    if not corrected or corrected == text:
        return False, "no_text_change", {}
    if len(corrections) > args.max_corrections_per_record:
        return False, "too_many_corrections", {}
    ratio = change_ratio(text, corrected)
    if ratio > args.max_change_ratio:
        return False, "change_ratio_too_high", {"change_ratio": round(ratio, 4)}
    if abs(len(corrected) - len(text)) > args.max_abs_char_delta:
        return False, "char_delta_too_high", {"char_delta": len(corrected) - len(text)}
    normalized = []
    for item in corrections:
        from_text = str(item.get("from") or "").strip()
        to_text = str(item.get("to") or "").strip()
        conf = float(item.get("confidence") or 0)
        if conf < args.min_correction_confidence:
            return False, "low_correction_confidence", {"correction": item}
        if not from_text or not to_text:
            return False, "bad_correction_record", {"correction": item}
        if from_text not in text:
            return False, "correction_source_not_found", {"correction": item}
        if not is_allowed_target(to_text):
            return False, "correction_target_not_allowed", {"correction": item}
        normalized.append(
            {
                "from": from_text,
                "to": to_text,
                "type": str(item.get("type") or "other"),
                "confidence": round(conf, 3),
                "reason": str(item.get("reason") or "").strip(),
            }
        )
    expected = apply_listed_replacements(text, normalized)
    if corrected != expected:
        return False, "corrected_text_not_listed_replacements", {"expected": expected, "actual": corrected}
    return True, "applied", {"confidence": round(confidence, 3), "change_ratio": round(ratio, 4), "corrections": normalized}


def write_grouped_transcripts(path_root: Path, rows: list[dict]) -> None:
    by_group: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_group[row.get("group_id") or "group_unknown"].append(row)
    for group_id, group_rows in by_group.items():
        group_rows.sort(key=lambda r: (int(r.get("index") or 0), r.get("session_name") or "", float(r.get("start") or 0)))
        write_jsonl(path_root / group_id / f"{group_id}.jsonl", group_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply conservative term corrections to cleaned role transcripts.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--out-grouped", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--corrections-out", type=Path)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--min-correction-confidence", type=float, default=0.85)
    parser.add_argument("--max-change-ratio", type=float, default=0.18)
    parser.add_argument("--max-abs-char-delta", type=int, default=24)
    parser.add_argument("--max-corrections-per-record", type=int, default=4)
    args = parser.parse_args()

    input_path = args.input or args.root / "cleaning" / "role_transcripts.cleaned.jsonl"
    reviews_path = args.reviews or args.root / "cleaning" / "term_llm_reviews.jsonl"
    out_path = args.out or args.root / "cleaning" / "role_transcripts.term_corrected.jsonl"
    grouped_root = args.out_grouped or args.root / "cleaning" / "transcripts_term_corrected"
    summary_path = args.summary or args.root / "cleaning" / "term_correction_summary.json"
    corrections_path = args.corrections_out or args.root / "cleaning" / "term_corrections.jsonl"
    if not input_path.exists():
        raise SystemExit(f"input transcripts not found: {input_path}; run apply-corrections first")
    if not reviews_path.exists():
        raise SystemExit(f"term reviews not found: {reviews_path}; run term-review first")

    reviews = load_reviews(reviews_path)
    rows_out = []
    correction_rows = []
    status_counts: Counter[str] = Counter()
    correction_type_counts: Counter[str] = Counter()
    for row in read_jsonl(input_path) or []:
        out = dict(row)
        out["asr_source"] = "role_reasr_cleaned_terms"
        window_id = out.get("window_id")
        review_row = reviews.get(window_id)
        if not review_row:
            status_counts["not_reviewed"] += 1
            out["term_correction"] = {"decision": "not_reviewed"}
            rows_out.append(out)
            continue
        ok, status, detail = validate_review(out, review_row, args)
        status_counts[status] += 1
        correction_record = {
            "window_id": window_id,
            "job_id": review_row.get("job_id"),
            "session_name": out.get("session_name"),
            "group_id": out.get("group_id"),
            "status": status,
            "model": review_row.get("model"),
            "detail": detail,
            "review": review_row.get("review"),
        }
        if ok:
            corrected_text = review_row["review"]["corrected_text"]
            out["text"] = corrected_text
            out["char_count"] = len(corrected_text)
            out["term_correction"] = {
                "decision": "correct",
                "confidence": detail["confidence"],
                "change_ratio": detail["change_ratio"],
                "model": review_row.get("model"),
                "job_id": review_row.get("job_id"),
                "corrections": detail["corrections"],
            }
            for item in detail["corrections"]:
                correction_type_counts[item["type"]] += 1
        else:
            out["term_correction"] = {
                "decision": "skipped" if status.startswith(("low_", "change_", "char_", "too_", "bad_", "correction_", "text_")) else status,
                "reason": status,
                "model": review_row.get("model"),
                "job_id": review_row.get("job_id"),
                **detail,
            }
        correction_rows.append(correction_record)
        rows_out.append(out)

    write_jsonl(out_path, rows_out)
    write_grouped_transcripts(grouped_root, rows_out)
    write_jsonl(corrections_path, correction_rows)
    summary = {
        "created_at": now_ts(),
        "input": str(input_path),
        "reviews": str(reviews_path),
        "out": str(out_path),
        "grouped_transcripts": str(grouped_root),
        "input_records": len(rows_out),
        "reviewed_records": len(correction_rows),
        "applied_records": status_counts.get("applied", 0),
        "status_counts": dict(status_counts),
        "correction_type_counts": dict(correction_type_counts),
        "min_confidence": args.min_confidence,
        "min_correction_confidence": args.min_correction_confidence,
        "max_change_ratio": args.max_change_ratio,
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
