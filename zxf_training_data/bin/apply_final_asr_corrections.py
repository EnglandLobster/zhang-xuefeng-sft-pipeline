#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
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


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_reviews(path: Path) -> dict[tuple[str, str], dict]:
    reviews = {}
    for row in read_jsonl(path) or []:
        if row.get("error") or not row.get("review"):
            continue
        key = (str(row.get("episode_id") or ""), str(row.get("messages_sha256") or ""))
        reviews[key] = row
    return reviews


def messages_sha(row: dict) -> str:
    import hashlib

    messages = [{"role": m.get("role"), "content": str(m.get("content") or "")} for m in row.get("messages") or []]
    text = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def apply_ops(messages: list[dict], ops: list[dict], min_op_confidence: float) -> tuple[list[dict], list[dict], Counter]:
    """Re-apply correction ops locally instead of trusting review[corrected_messages].

    Drops ops below the per-op confidence floor and ops whose from-text is not
    unique in the target message (replace-first would guess the position).
    """
    updated = [{"role": m.get("role"), "content": str(m.get("content") or "")} for m in messages]
    applied: list[dict] = []
    dropped: Counter = Counter()
    for op in ops or []:
        from_text = str(op.get("from") or "")
        to_text = str(op.get("to") or "")
        try:
            op_conf = float(op.get("confidence") or 0)
        except (TypeError, ValueError):
            op_conf = 0.0
        idx = op.get("message_index")
        if not from_text or not to_text or not isinstance(idx, int) or idx < 0 or idx >= len(updated):
            dropped["malformed"] += 1
            continue
        if op_conf < min_op_confidence:
            dropped["low_op_confidence"] += 1
            continue
        content = updated[idx]["content"]
        if content.count(from_text) != 1:
            dropped["ambiguous_or_missing"] += 1
            continue
        updated[idx]["content"] = content.replace(from_text, to_text, 1)
        applied.append(op)
    return updated, applied, dropped


def change_ratio(before: list[dict], after: list[dict]) -> float:
    a = "\n".join(m["content"] for m in before)
    b = "\n".join(m["content"] for m in after)
    return 1.0 - difflib.SequenceMatcher(a=a, b=b).ratio()


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply final ASR semantic corrections to final kept ZXF episodes.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-confidence", type=float, default=0.75)
    parser.add_argument("--min-op-confidence", type=float, default=0.85, help="Per-correction confidence floor (mirrors the term pipeline).")
    parser.add_argument("--max-ops", type=int, default=24, help="Keep the row unchanged if more ops than this survive filtering.")
    parser.add_argument("--max-change-ratio", type=float, default=0.18, help="Keep the row unchanged if the diff ratio exceeds this.")
    parser.add_argument("--keep-missing-review", action="store_true", help="Keep episodes lacking a final-ASR review uncorrected instead of quarantining them (they already passed episode review).")
    args = parser.parse_args()

    in_path = args.messages or args.root / "datasets_final_terms" / "all_messages.jsonl"
    reviews_path = args.reviews or args.root / "cleaning" / "final_asr_llm_reviews.jsonl"
    out_dir = args.out_dir or args.root / "datasets_final_terms_asr_corrected"
    reviews = load_reviews(reviews_path)

    kept = []
    quarantine = []
    audit = []
    status_counts = Counter()
    correction_counts = Counter()
    op_drop_counts = Counter()
    for row in read_jsonl(in_path) or []:
        row_hash = messages_sha(row)
        review_row = reviews.get((str(row.get("id") or ""), row_hash))
        out = dict(row)
        metadata = dict(out.get("metadata") or {})
        if not review_row:
            # These episodes already passed episode review (they are in the keep
            # set); they only lack the final ASR-polish review (e.g. stale review
            # file after an upstream rebuild). --keep-missing-review keeps them
            # uncorrected rather than quarantining those good episodes; the
            # default stays fail-closed.
            if args.keep_missing_review:
                status_counts["kept_missing_review"] += 1
                metadata["final_asr_review"] = {"decision": "keep", "source": "missing_review_kept", "correction_count": 0}
                out["metadata"] = metadata
                kept.append(out)
            else:
                status_counts["missing_review"] += 1
                metadata["final_asr_review"] = {"decision": "quarantine_bad_asr", "source": "missing_review"}
                out["metadata"] = metadata
                quarantine.append(out)
            continue
        review = review_row["review"]
        decision = review.get("decision")
        confidence = float(review.get("confidence") or 0)
        review_meta = {
            "decision": decision,
            "confidence": confidence,
            "job_id": review_row.get("job_id"),
            "model": review_row.get("model"),
            "proposed_corrections": len(review.get("corrections") or []),
            "correction_count": 0,
        }
        metadata["final_asr_review"] = review_meta
        if decision == "quarantine_bad_asr":
            status_counts["quarantine_bad_asr"] += 1
            out["metadata"] = metadata
            quarantine.append(out)
            continue
        if decision == "correct" and confidence >= args.min_confidence:
            # Recompute the corrected text from the ops with apply-side guards,
            # rather than trusting review["corrected_messages"] wholesale.
            updated, applied, dropped = apply_ops(out.get("messages") or [], review.get("corrections") or [], args.min_op_confidence)
            for reason, n in dropped.items():
                op_drop_counts[reason] += n
            guard = None
            if len(applied) > args.max_ops:
                guard = "too_many_ops"
            elif applied and change_ratio(
                [{"content": str(m.get("content") or "")} for m in out.get("messages") or []],
                [{"content": m["content"]} for m in updated],
            ) > args.max_change_ratio:
                guard = "change_ratio_exceeded"
            if guard:
                status_counts[f"kept_guard_{guard}"] += 1
                review_meta["apply_guard"] = guard
            elif applied:
                status_counts["corrected"] += 1
                review_meta["correction_count"] = len(applied)
                out["messages"] = updated
                for item in applied:
                    correction_counts[item.get("to")] += 1
                    audit.append(
                        {
                            "episode_id": row.get("id"),
                            "job_id": review_row.get("job_id"),
                            "message_index": item.get("message_index"),
                            "from": item.get("from"),
                            "to": item.get("to"),
                            "confidence": item.get("confidence"),
                            "reason": item.get("reason"),
                        }
                    )
            else:
                status_counts["kept_no_applicable_ops"] += 1
        else:
            status_counts["kept"] += 1
        out["metadata"] = metadata
        kept.append(out)

    write_jsonl(out_dir / "all_messages.jsonl", kept)
    for split in ["train", "valid", "test"]:
        write_jsonl(out_dir / f"{split}_messages.jsonl", (row for row in kept if row.get("split") == split))
    write_jsonl(out_dir / "episode_quarantine.jsonl", quarantine)
    write_jsonl(out_dir / "final_asr_correction_audit.jsonl", audit)
    summary = {
        "created_at": now_ts(),
        "input": str(in_path),
        "reviews": str(reviews_path),
        "out_dir": str(out_dir),
        "input_messages": len(kept) + len(quarantine),
        "kept_messages": len(kept),
        "quarantine_messages": len(quarantine),
        "status_counts": dict(status_counts),
        "correction_targets_top": dict(correction_counts.most_common(50)),
        "ops_dropped": dict(op_drop_counts),
        "min_confidence": args.min_confidence,
        "min_op_confidence": args.min_op_confidence,
        "max_ops": args.max_ops,
        "max_change_ratio": args.max_change_ratio,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
