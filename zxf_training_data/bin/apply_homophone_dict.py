#!/usr/bin/env python3
"""Apply the human-verified homophone dictionary as the FINAL deterministic pass.

Design rationale (2026-06-13): systematic, high-frequency ASR homophone errors
(阿婆婆→APP, 杨国旗→央国企, 负分→赋分 …) are corrected here, on the FINAL built
datasets, NOT at the transcript source. Applying them upstream would change every
episode's content_hash and cascade-invalidate every hash-keyed LLM cache (episode
review, dialog segmentation, salvage decisions, ASR-correction reviews), causing
mass data loss. Keeping this as a final, order-independent, auditable post-pass
means the probabilistic LLM pipeline runs on the text its caches were computed on
(0 cache misses), and the deterministic expert dictionary is a clean separate layer.

Every rule carries a human (domain-expert) decision recorded in homophone_dict_final.json:
  - confirmed_global:   replace-all, the `from` string is an unambiguous ASR garble
  - context_dependent:  guarded replacement (e.g. 燃油→南邮 only in `燃油分`, real fuel kept)
  - do_not_change:      terms an earlier automated pass WRONGLY flagged; never touch
                        (e.g. 十五五 is a real five-year plan, NOT an error for 十四五)

Reversible: writes `<dataset>/all_messages.pre_homophone.jsonl` backups unless --no-backup.
Idempotent: re-running is a no-op once `from` strings are gone. Writes an audit log.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
from typing import Iterable


DEFAULT_ROOT = Path(os.environ.get("ZXF_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_fixer(dict_path: Path):
    d = json.loads(dict_path.read_text(encoding="utf-8"))
    global_pairs = [(r["from"], r["to"]) for r in d.get("confirmed_global", [])]
    # context_dependent rules are encoded as explicit (find, replace) guards
    context_pairs = []
    for r in d.get("context_dependent", []):
        if r["from"] == "燃油" and r["to"] == "南邮":
            context_pairs.append(("燃油分", "南邮分"))  # academic context only; real fuel (航空燃油) kept
        else:
            raise SystemExit(f"context rule not implemented, add a guard: {r}")
    counts: Counter = Counter()

    def fix(text: str) -> str:
        for a, b in global_pairs:
            if a in text:
                counts[(a, b)] += text.count(a)
                text = text.replace(a, b)
        for a, b in context_pairs:
            if a in text:
                counts[(a, b)] += text.count(a)
                text = text.replace(a, b)
        return text

    return fix, counts, d


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the expert homophone dictionary to final datasets (deterministic post-pass).")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dict", type=Path)
    parser.add_argument("--datasets", nargs="*", help="dataset dir names under root; default = all datasets_final_terms*")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    dict_path = args.dict or args.root / "cleaning" / "homophone_dict_final.json"
    fix, counts, d = build_fixer(dict_path)

    if args.datasets:
        dataset_dirs = [args.root / n for n in args.datasets]
    else:
        dataset_dirs = sorted(p for p in args.root.glob("datasets_final_terms*") if p.is_dir() and "archive" not in p.name)

    audit_rows = []
    files_touched = 0
    for ddir in dataset_dirs:
        for jpath in sorted(ddir.glob("*.jsonl")):
            if jpath.name.endswith(".pre_homophone.jsonl"):
                continue
            rows = list(read_jsonl(jpath))
            changed = False
            for r in rows:
                for m in r.get("messages") or []:
                    c = m.get("content")
                    if not c:
                        continue
                    nc = fix(c)
                    if nc != c:
                        m["content"] = nc
                        changed = True
            if changed:
                if not args.no_backup and jpath.name == "all_messages.jsonl":
                    bak = jpath.with_suffix(".pre_homophone.jsonl")
                    if not bak.exists():
                        bak.write_text(jpath.read_text(encoding="utf-8"), encoding="utf-8")
                write_jsonl(jpath, rows)
                files_touched += 1

    summary = {
        "created_at": now_ts(),
        "dict": str(dict_path),
        "datasets": [str(p) for p in dataset_dirs],
        "files_touched": files_touched,
        "replacements": {f"{a}->{b}": n for (a, b), n in sorted(counts.items(), key=lambda x: -x[1])},
        "total_replacements": sum(counts.values()),
        "do_not_change": [r["term"] for r in d.get("do_not_change", [])],
    }
    audit_path = args.root / "cleaning" / "homophone_dict_apply_audit.json"
    audit_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
