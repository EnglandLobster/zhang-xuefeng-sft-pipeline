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

WU = "物五吴无雾巫未午舞务误欧"
HUA = "化花划话华"
SHENG = "生升身声牲山"
DI = "地第剂滴Dd"
ZHENG = "政正证症针"
SHI = "史时实"
LI = "历立力里内务"
PI = "批皮Pp比"

CANONICAL_TERMS = [
    "强基计划",
    "综合评价",
    "综评",
    "提前批",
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
    "投档线",
    "录取线",
    "省控线",
    "特控线",
    "高一",
    "高二",
    "高三",
    "新高三",
    "高三年级",
    "成绩",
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
    "普通批",
    "强基",
    "强基线",
    "赋分",
    "位次",
    "省份",
    "选科",
    "填报",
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
    "通信工程",
    "船舶与海洋工程",
    "播音主持",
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
    "院校专业组",
    "分数线",
    "招生简章",
    "招生计划",
    "志愿填报",
    "第二学位",
    "录走",
    "够到",
    "四调",
    "高考预测卷",
    "黑龙江",
    "河南财经政法",
]

SUSPECT_PATTERNS: list[tuple[str, str]] = [
    ("高一", r"高(一|1|壹|衣)"),
    ("高二", r"高(二|贰|而)"),
    ("高三", r"高(三|山|杉)"),
    ("新高三", r"(写|现)高三"),
    ("高三年级", r"三年三年级"),
    ("成绩", r"成就是(?=基础不好)"),
    ("强基线", r"(强|墙|枪|抢|将)(基|机|击|级|极|记|急|几|鸡)线"),
    ("强基", r"(强|墙|枪|抢|将)(基|机|击|级|极|记|急|几|鸡)(?=计划|笔试|校测|转段|报名|招生|综评|普通批|[，。；、\\s]|$)"),
    ("强基计划", r"(强|墙|枪|抢|将)(基|机|击|级|极|记|急|几|鸡)(计划|计画|划)"),
    ("物化生", rf"[{WU}][{HUA}][{SHENG}]"),
    ("物化地", rf"(?:[{WU}][{HUA}][{WU}][{HUA}][{DI}]|[{WU}][{HUA}][，, ]*[{DI}])"),
    ("物化政", rf"[{WU}][{HUA}][{ZHENG}]"),
    ("物生地", rf"[{WU}][{SHENG}][{DI}]"),
    ("物生政", rf"[{WU}][{SHENG}][{ZHENG}]"),
    ("历政地", rf"[{LI}][{ZHENG}][{DI}]"),
    ("历地政", rf"[{LI}][{DI}][{ZHENG}]"),
    ("历地生", rf"[{LI}][{DI}][{SHENG}]"),
    ("历生地", rf"[{LI}][{SHENG}][{DI}]"),
    ("历政生", rf"[{LI}][{ZHENG}][{SHENG}]"),
    ("史政生", rf"[{SHI}][{ZHENG}][{SHENG}](?:物)?"),
    ("史政地", rf"[{SHI}][{ZHENG}][{DI}]"),
    ("史地政", rf"[{SHI}][{DI}][{ZHENG}]"),
    ("四电四邮", r"(四|4)(电|点|店)(四|4|寺)(邮|优|油|游|有|由)"),
    ("两电一邮", r"(两|俩|2)(电|点|店)(一|1|幺)(邮|优|油|游|有|由)"),
    ("五院四系", r"(五|5)(院|元)(四|4)(系|细)"),
    ("两财一贸", r"(两|俩|2)(财|才)(一|1|幺)(贸|冒|茂)"),
    ("一分一段", r"(一|1)分(一|1|幺)(段|档)"),
    ("省份", r"省分(?=最低|招生|录取|位次|分数)|各个省分"),
    ("填报", r"添(?=.{0,8}(专业|志愿|院校专业组|调剂))|填填报"),
    ("选科", r"选课(?=是啥|组合|要求)|推荐专业.{0,12}选课"),
    ("院校专业组", r"院校专业(组|主|祖)|院校组专业|院校组(?=.{0,12}(退档|调剂|分组))"),
    ("专业组", r"专业(组|主|祖)(?=志愿|调剂|[，。；、\\s]|$)"),
    ("平行志愿", r"(平行|平型|凭行|平形)(志愿|自愿)"),
    ("调剂", r"调(记|寄|计(?!划))"),
    ("退档", r"退当"),
    ("滑档", r"滑当"),
    ("服从调剂", r"服从(调剂|调记|调计|调寄)"),
    ("不服从调剂", r"不服从(调剂|调记|调计|调寄)"),
    ("提前批", rf"前提前[{PI}]|(?:提前|提钱|题前)[{PI}](?=次|的|[，。；、\\s]|$)"),
    ("普通批", rf"普通[{PI}](?=次|的|嘛|吧|二|[，。；、\\s]|$)"),
    ("综评", r"综评|宗评|踪评|综凭|中评|中频|中屏|综频|总评|总凭"),
    ("双一流", r"双(一|1|幺)(流|留|刘)"),
    ("985", r"九八五|九八伍"),
    ("211", r"二一一|二幺幺|二二幺|二一幺|二二一|两一一|两幺幺"),
    ("C9", r"C九|西九"),
    ("赋分", r"(?:赋|复|付)(?:完|外)(?:分|复个)|付分|负分|赋粉"),
    ("位次", r"省(排|牌|拍|排名|名次)|审(排|牌)|排位|[一二三四五六七八九十百千万0-9]+位(?=左右|左|右)"),
    ("录取线", r"录取(先|现)"),
    ("投档线", r"投档(先|现)"),
    ("省控线", r"省控(先|现)"),
    ("特控线", r"特控(先|现)"),
    ("播音主持", r"广播[语与]?主持"),
    ("杭电", r"航航电|航电呀|航电(?=的电子信息|.*分组|.*录取位次)"),
    ("南信大", r"男性呀"),
    ("船舶与海洋工程", r"传播与海洋工程"),
    ("录走", r"撸走"),
    ("四调", r"(自调|试调)(?=.{0,20}(一本线|高.*分|高三))"),
    ("高考预测卷", r"高考[一依]?缩卷|一缩卷"),
    ("第二学位", r"第二问题吗[？?]学位"),
    ("师范", r"示范(?=.{0,10}(专业|学校|院校|大学))|想示范"),
    ("够到", r"扣到(?=那个?南邮|南邮)"),
    ("黑龙江", r"黑黑龙江"),
    ("河南财经政法", r"河河南政法"),
    ("电气工程及其自动化", r"电(气|器)工程(及其|及|暨其)?自动化"),
]

EDU_CONTEXT_CUES = [
    "高考",
    "强基",
    "综评",
    "普通批",
    "批次",
    "志愿",
    "填报",
    "专业",
    "专业组",
    "大学",
    "院校",
    "录取",
    "分数",
    "分数线",
    "位次",
    "省排",
    "选科",
    "调剂",
    "退档",
    "滑档",
    "赋分",
    "招生",
    "简章",
    "计划书",
    "物理",
    "化学",
    "生物",
    "政治",
    "历史",
    "地理",
    "考研",
    "保研",
    "就业",
    "本科",
    "专科",
    "本博贯通",
    "春考",
    "模考",
]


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


def clean_text(text: str) -> str:
    text = (text or "").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sort_key(row: dict) -> tuple:
    return (
        int(row.get("index") or 0),
        row.get("session_name") or "",
        float(row.get("start") or 0.0),
        float(row.get("end") or 0.0),
        row.get("window_id") or "",
    )


def is_contextual(text: str) -> bool:
    return any(cue in text for cue in EDU_CONTEXT_CUES)


def compile_patterns() -> list[tuple[str, re.Pattern[str]]]:
    return [(target, re.compile(pattern)) for target, pattern in SUSPECT_PATTERNS]


def find_matches(text: str, patterns: list[tuple[str, re.Pattern[str]]], include_numeric_aliases: bool) -> list[dict]:
    matches: list[dict] = []
    for target, pattern in patterns:
        if not include_numeric_aliases and target in {"985", "211"}:
            continue
        for match in pattern.finditer(text):
            value = match.group(0)
            if value == target:
                continue
            matches.append(
                {
                    "target": target,
                    "matched": value,
                    "start": match.start(),
                    "end": match.end(),
                }
            )
    return matches


def make_neighbors(rows: list[dict], index: int, radius: int, max_chars: int) -> list[dict]:
    if radius <= 0:
        return []
    row = rows[index]
    session_name = row.get("session_name")
    out = []
    for j in range(max(0, index - radius), min(len(rows), index + radius + 1)):
        if j == index:
            continue
        item = rows[j]
        if item.get("session_name") != session_name:
            continue
        out.append(
            {
                "window_id": item.get("window_id"),
                "role_name": item.get("role_name"),
                "start": item.get("start"),
                "end": item.get("end"),
                "text": clean_text(item.get("text") or "")[:max_chars],
            }
        )
    return out


def build_jobs(rows: list[dict], args: argparse.Namespace) -> tuple[list[dict], Counter]:
    patterns = compile_patterns()
    jobs = []
    match_counts: Counter[str] = Counter()
    for i, row in enumerate(rows):
        text = clean_text(row.get("text") or "")
        if len(text) < args.min_chars:
            continue
        matches = find_matches(text, patterns, args.include_numeric_aliases)
        if not matches:
            continue
        if args.require_education_context and not is_contextual(text):
            continue
        for item in matches:
            match_counts[item["target"]] += 1
        job = {
            "job_id": f"term_correction_{len(jobs) + 1:09d}",
            "created_at": now_ts(),
            "task": "term_correction",
            "window_id": row.get("window_id"),
            "session_name": row.get("session_name"),
            "group_id": row.get("group_id"),
            "role": row.get("role"),
            "role_name": row.get("role_name"),
            "start": row.get("start"),
            "end": row.get("end"),
            "text": text,
            "text_sha256": stable_text_hash(text),
            "matched_terms": matches,
            "canonical_terms": CANONICAL_TERMS,
            "neighbors": make_neighbors(rows, i, args.context_radius, args.context_chars),
            "decision_schema": {
                "decision": "correct|keep|uncertain",
                "confidence": "0.0-1.0",
                "corrected_text": "corrected full text; original text if no confident correction",
                "corrections": [
                    {
                        "from": "original substring",
                        "to": "correct term",
                        "type": "exam_policy|subject_combo|school_group|school|major|numbered_project|other",
                        "confidence": "0.0-1.0",
                        "reason": "short Chinese explanation",
                    }
                ],
            },
        }
        jobs.append(job)
        if args.max_jobs and len(jobs) >= args.max_jobs:
            break
    return jobs, match_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LLM jobs for conservative Gaokao/domain term correction.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--min-chars", type=int, default=4)
    parser.add_argument("--context-radius", type=int, default=1)
    parser.add_argument("--context-chars", type=int, default=220)
    parser.add_argument("--include-numeric-aliases", action="store_true", default=True)
    parser.add_argument("--exclude-numeric-aliases", dest="include_numeric_aliases", action="store_false")
    parser.add_argument("--require-education-context", action="store_true")
    args = parser.parse_args()

    input_path = args.input or args.root / "cleaning" / "role_transcripts.cleaned.jsonl"
    out_path = args.out or args.root / "cleaning" / "term_correction_jobs.jsonl"
    summary_path = args.summary or args.root / "cleaning" / "term_correction_jobs_summary.json"
    if not input_path.exists():
        raise SystemExit(f"input transcripts not found: {input_path}; run apply-corrections first")

    rows = [dict(row, text=clean_text(row.get("text") or "")) for row in read_jsonl(input_path)]
    rows.sort(key=sort_key)
    jobs, match_counts = build_jobs(rows, args)
    write_jsonl(out_path, jobs)
    summary = {
        "created_at": now_ts(),
        "input": str(input_path),
        "out": str(out_path),
        "input_records": len(rows),
        "jobs": len(jobs),
        "match_counts": dict(match_counts),
        "include_numeric_aliases": args.include_numeric_aliases,
        "require_education_context": args.require_education_context,
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
