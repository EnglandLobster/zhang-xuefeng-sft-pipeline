#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import time
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "zxf_training_data" / "datasets_final_terms_asr_corrected_uninterrupted"
DEFAULT_REVIEW_DIR = ROOT / "zxf_training_data" / "reviews"
STATUSES = {"pending", "ok", "edited", "issue", "reject"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def dataset_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.name)


def split_segments(content: str) -> list[str]:
    text = str(content or "").strip()
    if not text:
        return [""]
    pieces = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    return pieces or [text]


def join_segments(segments: list[dict[str, Any]]) -> str:
    return "\n\n".join(str(seg.get("text") or "").strip() for seg in segments if str(seg.get("text") or "").strip())


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, dataset_dir: Path, review_dir: Path, split_file: str) -> None:
        self.dataset_dir = dataset_dir
        self.split_file = split_file
        self.source_path = dataset_dir / split_file
        self.review_path = review_dir / f"{dataset_name(dataset_dir)}__{split_file.replace('.jsonl', '')}__review_state.json"
        self.export_path = dataset_dir / f"{split_file.replace('.jsonl', '')}_reviewed.jsonl"
        self.rows = read_jsonl(self.source_path)
        self.row_by_id = {str(row.get("id")): row for row in self.rows}
        self.reviews = self._load_reviews()

    def _load_reviews(self) -> dict[str, dict[str, Any]]:
        if not self.review_path.exists():
            return {}
        data = json.loads(self.review_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "items" in data:
            return dict(data.get("items") or {})
        if isinstance(data, dict):
            return data
        return {}

    def save_reviews(self) -> None:
        payload = {
            "dataset_dir": str(self.dataset_dir),
            "source_file": str(self.source_path),
            "updated_at": now_iso(),
            "items": self.reviews,
        }
        atomic_write_json(self.review_path, payload)

    def status_for(self, row_id: str) -> str:
        status = (self.reviews.get(row_id) or {}).get("status") or "pending"
        return status if status in STATUSES else "pending"

    def counts(self) -> dict[str, Any]:
        status_counts = Counter(self.status_for(str(row.get("id"))) for row in self.rows)
        type_counts = Counter(str(row.get("type") or "") for row in self.rows)
        split_counts = Counter(str(row.get("split") or "") for row in self.rows)
        return {
            "total": len(self.rows),
            "statuses": {key: status_counts.get(key, 0) for key in ["pending", "ok", "edited", "issue", "reject"]},
            "types": dict(type_counts),
            "splits": dict(split_counts),
        }

    def row_summary(self, row: dict[str, Any]) -> dict[str, Any]:
        messages = row.get("messages") or []
        assistant_text = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "assistant")
        user_text = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        metadata = row.get("metadata") or {}
        row_id = str(row.get("id") or "")
        review = self.reviews.get(row_id) or {}
        return {
            "id": row_id,
            "type": row.get("type"),
            "split": row.get("split"),
            "status": self.status_for(row_id),
            "tags": review.get("tags") or [],
            "note": review.get("note") or "",
            "assistant_chars": len(assistant_text),
            "user_chars": len(user_text),
            "preview": (assistant_text or user_text).replace("\n", " ")[:180],
            "group_id": metadata.get("group_id"),
            "audio_ids": metadata.get("audio_ids") or [],
            "parent_episode_id": metadata.get("parent_episode_id") or row.get("id"),
        }

    def list_items(self, params: dict[str, list[str]]) -> dict[str, Any]:
        q = (params.get("q") or [""])[0].strip().lower()
        status_filter = (params.get("status") or [""])[0].strip()
        type_filter = (params.get("type") or [""])[0].strip()
        tag_filter = (params.get("tag") or [""])[0].strip()
        offset = int((params.get("offset") or ["0"])[0] or 0)
        limit = max(1, min(200, int((params.get("limit") or ["40"])[0] or 40)))

        summaries = []
        for row in self.rows:
            item = self.row_summary(row)
            row_id = item["id"]
            review = self.reviews.get(row_id) or {}
            if status_filter and item["status"] != status_filter:
                continue
            if type_filter and item["type"] != type_filter:
                continue
            if tag_filter and tag_filter not in (review.get("tags") or []):
                continue
            if q:
                haystack = json.dumps(
                    {
                        "id": row_id,
                        "type": row.get("type"),
                        "messages": row.get("messages"),
                        "metadata": row.get("metadata"),
                        "note": review.get("note"),
                    },
                    ensure_ascii=False,
                ).lower()
                if q not in haystack:
                    continue
            summaries.append(item)

        return {
            "items": summaries[offset : offset + limit],
            "total_filtered": len(summaries),
            "offset": offset,
            "limit": limit,
            "counts": self.counts(),
        }

    def get_item(self, row_id: str) -> dict[str, Any]:
        row = self.row_by_id.get(row_id)
        if not row:
            raise KeyError(row_id)
        review = self.reviews.get(row_id) or {}
        review_messages = review.get("messages")
        messages = []
        source_messages = row.get("messages") or []
        for index, message in enumerate(source_messages):
            saved_message = None
            if isinstance(review_messages, list) and index < len(review_messages):
                saved_message = review_messages[index]
            content = str((saved_message or {}).get("content") if saved_message else message.get("content") or "")
            saved_segments = (saved_message or {}).get("segments") if saved_message else None
            segments = saved_segments if isinstance(saved_segments, list) else [
                {"text": text, "status": "pending", "note": ""} for text in split_segments(content)
            ]
            messages.append(
                {
                    "index": index,
                    "role": message.get("role"),
                    "source_content": message.get("content") or "",
                    "content": content,
                    "segments": segments,
                }
            )

        return {
            "row": row,
            "summary": self.row_summary(row),
            "review": {
                "status": self.status_for(row_id),
                "tags": review.get("tags") or [],
                "note": review.get("note") or "",
                "updated_at": review.get("updated_at"),
                "messages": messages,
            },
        }

    def save_item(self, row_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if row_id not in self.row_by_id:
            raise KeyError(row_id)
        status = str(payload.get("status") or "pending")
        if status not in STATUSES:
            status = "pending"
        messages = payload.get("messages")
        if not isinstance(messages, list):
            messages = []

        normalized_messages = []
        source_messages = self.row_by_id[row_id].get("messages") or []
        for index, source_message in enumerate(source_messages):
            item = messages[index] if index < len(messages) and isinstance(messages[index], dict) else {}
            role = source_message.get("role")
            segments = item.get("segments")
            if not isinstance(segments, list):
                content = str(item.get("content") or source_message.get("content") or "")
                segments = [{"text": text, "status": "pending", "note": ""} for text in split_segments(content)]
            clean_segments = []
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                seg_status = str(seg.get("status") or "pending")
                if seg_status not in STATUSES:
                    seg_status = "pending"
                clean_segments.append(
                    {
                        "text": str(seg.get("text") or ""),
                        "status": seg_status,
                        "note": str(seg.get("note") or ""),
                    }
                )
            content = join_segments(clean_segments)
            normalized_messages.append({"role": role, "content": content, "segments": clean_segments})

        tags = payload.get("tags") or []
        if not isinstance(tags, list):
            tags = []
        self.reviews[row_id] = {
            "status": status,
            "tags": [str(tag) for tag in tags if str(tag).strip()],
            "note": str(payload.get("note") or ""),
            "messages": normalized_messages,
            "updated_at": now_iso(),
        }
        self.save_reviews()
        return self.get_item(row_id)

    def export_reviewed(self) -> dict[str, Any]:
        out_rows = []
        skipped = 0
        edited = 0
        for row in self.rows:
            row_id = str(row.get("id") or "")
            review = self.reviews.get(row_id) or {}
            status = self.status_for(row_id)
            if status == "reject":
                skipped += 1
                continue
            out = json.loads(json.dumps(row, ensure_ascii=False))
            saved_messages = review.get("messages")
            if isinstance(saved_messages, list) and status in {"edited", "ok", "issue"}:
                new_messages = []
                changed = False
                for index, message in enumerate(out.get("messages") or []):
                    if index < len(saved_messages) and isinstance(saved_messages[index], dict):
                        content = str(saved_messages[index].get("content") or "")
                        if content and content != str(message.get("content") or ""):
                            changed = True
                            message = dict(message)
                            message["content"] = content
                    new_messages.append(message)
                out["messages"] = new_messages
                if changed:
                    edited += 1
            metadata = dict(out.get("metadata") or {})
            metadata["human_review"] = {
                "status": status,
                "tags": review.get("tags") or [],
                "note": review.get("note") or "",
                "updated_at": review.get("updated_at"),
            }
            out["metadata"] = metadata
            out_rows.append(out)
        atomic_write_jsonl(self.export_path, out_rows)
        return {"export_path": str(self.export_path), "rows": len(out_rows), "skipped_reject": skipped, "edited_rows": edited}


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ZXF Training Data Review</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f8fb;
      --panel: #ffffff;
      --line: #d9dee8;
      --text: #18202f;
      --muted: #637083;
      --brand: #176b87;
      --ok: #1c7c54;
      --warn: #a35b00;
      --bad: #b3261e;
      --edit: #5f4bb6;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--text); background: var(--bg); }
    button, input, select, textarea { font: inherit; }
    button { border: 1px solid var(--line); background: #fff; color: var(--text); border-radius: 6px; padding: 7px 10px; cursor: pointer; }
    button.primary { background: var(--brand); border-color: var(--brand); color: #fff; }
    button.ok { background: var(--ok); border-color: var(--ok); color: #fff; }
    button.edit { background: var(--edit); border-color: var(--edit); color: #fff; }
    button.issue { background: var(--warn); border-color: var(--warn); color: #fff; }
    button.reject { background: var(--bad); border-color: var(--bad); color: #fff; }
    button:disabled { opacity: .45; cursor: not-allowed; }
    .app { display: grid; grid-template-columns: 390px 1fr; height: 100vh; min-height: 0; }
    .sidebar { border-right: 1px solid var(--line); background: var(--panel); display: flex; flex-direction: column; min-height: 0; }
    .top { padding: 12px; border-bottom: 1px solid var(--line); display: grid; gap: 9px; }
    .title { font-weight: 700; font-size: 16px; }
    .meta { color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
    .filters { display: grid; grid-template-columns: 1fr 110px; gap: 8px; }
    .filters input, .filters select, .note textarea, .seg textarea { width: 100%; border: 1px solid var(--line); border-radius: 6px; padding: 8px; background: #fff; color: var(--text); }
    .counts { display: grid; grid-template-columns: repeat(5, 1fr); gap: 5px; }
    .pill { border: 1px solid var(--line); border-radius: 6px; padding: 5px 6px; text-align: center; font-size: 12px; background: #fbfcfe; }
    .list { overflow: auto; min-height: 0; }
    .item { padding: 10px 12px; border-bottom: 1px solid var(--line); cursor: pointer; display: grid; gap: 5px; }
    .item.active { background: #eaf5f8; border-left: 4px solid var(--brand); padding-left: 8px; }
    .item-head { display: flex; gap: 6px; align-items: center; justify-content: space-between; }
    .item-id { font-weight: 650; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .badge { border-radius: 999px; padding: 2px 7px; font-size: 12px; background: #eef1f6; color: var(--muted); white-space: nowrap; }
    .badge.ok { background: #e4f4ec; color: var(--ok); }
    .badge.edited { background: #eeebfb; color: var(--edit); }
    .badge.issue { background: #fff1db; color: var(--warn); }
    .badge.reject { background: #fde8e7; color: var(--bad); }
    .preview { color: var(--muted); font-size: 12px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
    .main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
    .toolbar { padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--line); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .toolbar .spacer { flex: 1; }
    .content { overflow: auto; padding: 16px; display: grid; gap: 12px; }
    .empty { margin: 48px auto; color: var(--muted); }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
    .card-head { padding: 10px 12px; border-bottom: 1px solid var(--line); display: flex; gap: 8px; align-items: center; justify-content: space-between; }
    .card-body { padding: 12px; display: grid; gap: 10px; }
    .row-info { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
    .kv { border: 1px solid var(--line); border-radius: 6px; padding: 7px 8px; background: #fbfcfe; min-width: 0; }
    .kv b { display: block; font-size: 11px; color: var(--muted); font-weight: 500; }
    .kv span { overflow-wrap: anywhere; }
    .tags { display: flex; gap: 6px; flex-wrap: wrap; }
    .tag { border: 1px solid var(--line); border-radius: 999px; padding: 5px 9px; background: #fff; cursor: pointer; }
    .tag.on { background: #eaf5f8; border-color: var(--brand); color: var(--brand); }
    .message { display: grid; gap: 8px; }
    .role { font-weight: 700; text-transform: uppercase; letter-spacing: .02em; color: var(--brand); }
    .seg { border: 1px solid var(--line); border-radius: 8px; background: #fff; overflow: hidden; }
    .seg-head { padding: 8px; background: #fbfcfe; border-bottom: 1px solid var(--line); display: flex; align-items: center; gap: 8px; }
    .seg textarea.text { min-height: 100px; resize: vertical; border: 0; border-radius: 0; line-height: 1.65; }
    .seg textarea.note-input { min-height: 42px; resize: vertical; background: #fffaf2; }
    .seg-foot { padding: 8px; display: grid; grid-template-columns: 1fr 190px; gap: 8px; border-top: 1px solid var(--line); background: #fbfcfe; }
    .note textarea { min-height: 70px; resize: vertical; }
    .status-select { border: 1px solid var(--line); border-radius: 6px; padding: 7px 8px; background: #fff; }
    .changed { outline: 2px solid #f0bf4c; outline-offset: -2px; }
    @media (max-width: 900px) {
      .app { grid-template-columns: 1fr; }
      .sidebar { height: 42vh; border-right: 0; border-bottom: 1px solid var(--line); }
      .row-info { grid-template-columns: 1fr 1fr; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="top">
        <div>
          <div class="title">训练数据 Review</div>
          <div id="datasetMeta" class="meta"></div>
        </div>
        <div class="filters">
          <input id="search" placeholder="搜索文本 / id / group_id">
          <select id="statusFilter">
            <option value="">全部状态</option>
            <option value="pending">待 review</option>
            <option value="ok">没问题</option>
            <option value="edited">已修改</option>
            <option value="issue">有问题</option>
            <option value="reject">丢弃</option>
          </select>
        </div>
        <div class="filters">
          <select id="typeFilter"><option value="">全部类型</option></select>
          <select id="tagFilter">
            <option value="">全部标签</option>
            <option value="asr">ASR错字</option>
            <option value="role">角色混乱</option>
            <option value="interrupt">插话/截断</option>
            <option value="cleanup">需清洗</option>
            <option value="domain">专业术语</option>
          </select>
        </div>
        <div id="counts" class="counts"></div>
      </div>
      <div id="list" class="list"></div>
    </aside>
    <main class="main">
      <div class="toolbar">
        <button id="prevBtn">上一条</button>
        <button id="nextBtn">下一条</button>
        <button id="okBtn" class="ok">没问题</button>
        <button id="editedBtn" class="edit">保存修改</button>
        <button id="issueBtn" class="issue">标问题</button>
        <button id="rejectBtn" class="reject">丢弃</button>
        <span class="spacer"></span>
        <button id="exportBtn" class="primary">导出 reviewed JSONL</button>
      </div>
      <div id="content" class="content"><div class="empty">选择左侧一条数据开始 review</div></div>
    </main>
  </div>
  <script>
    const TAGS = [
      ["asr", "ASR错字"],
      ["role", "角色混乱"],
      ["interrupt", "插话/截断"],
      ["cleanup", "需清洗"],
      ["domain", "专业术语"],
    ];
    const STATUS_LABEL = {pending:"待 review", ok:"没问题", edited:"已修改", issue:"有问题", reject:"丢弃"};
    let state = {items: [], selectedId: null, item: null, dirty: false, offset: 0, limit: 80, counts: null};

    async function api(path, opts={}) {
      const res = await fetch(path, {headers: {"Content-Type": "application/json"}, ...opts});
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }
    function badge(status) { return `<span class="badge ${esc(status)}">${STATUS_LABEL[status] || status}</span>`; }
    function setDirty(v=true) {
      state.dirty = v;
      document.getElementById("editedBtn").disabled = !state.selectedId;
      if (state.item) document.querySelectorAll(".content textarea").forEach(x => x.classList.toggle("changed", v));
    }
    async function loadConfig() {
      const cfg = await api("/api/config");
      document.getElementById("datasetMeta").innerHTML = `${esc(cfg.source_file)}<br>review: ${esc(cfg.review_file)}`;
      const typeFilter = document.getElementById("typeFilter");
      Object.keys(cfg.counts.types || {}).sort().forEach(t => {
        const opt = document.createElement("option");
        opt.value = t; opt.textContent = `${t} (${cfg.counts.types[t]})`;
        typeFilter.appendChild(opt);
      });
    }
    function renderCounts(counts) {
      const s = counts.statuses || {};
      document.getElementById("counts").innerHTML = ["pending","ok","edited","issue","reject"].map(k =>
        `<div class="pill"><b>${s[k] || 0}</b><br>${STATUS_LABEL[k]}</div>`
      ).join("");
    }
    async function loadList() {
      const q = new URLSearchParams({
        q: document.getElementById("search").value,
        status: document.getElementById("statusFilter").value,
        type: document.getElementById("typeFilter").value,
        tag: document.getElementById("tagFilter").value,
        offset: state.offset,
        limit: state.limit,
      });
      const data = await api(`/api/items?${q}`);
      state.items = data.items;
      state.counts = data.counts;
      renderCounts(data.counts);
      const list = document.getElementById("list");
      list.innerHTML = data.items.map((item, idx) => `
        <div class="item ${item.id === state.selectedId ? "active" : ""}" data-id="${esc(item.id)}" data-idx="${idx}">
          <div class="item-head">
            <div class="item-id">${esc(item.id)}</div>
            ${badge(item.status)}
          </div>
          <div class="meta">${esc(item.type)} · ${esc(item.split)} · A:${item.assistant_chars} · U:${item.user_chars}</div>
          <div class="preview">${esc(item.preview)}</div>
        </div>
      `).join("") || `<div class="empty">没有匹配项</div>`;
      list.querySelectorAll(".item").forEach(el => el.addEventListener("click", () => selectItem(el.dataset.id)));
    }
    async function selectItem(id) {
      if (!id) return;
      if (state.dirty && !confirm("当前修改还没保存，继续会丢失页面上的未保存改动。继续？")) return;
      const data = await api(`/api/item/${encodeURIComponent(id)}`);
      state.selectedId = id;
      state.item = data;
      state.dirty = false;
      renderItem();
      await loadList();
    }
    function renderItem() {
      const {summary, review, row} = state.item;
      const m = row.metadata || {};
      document.getElementById("content").innerHTML = `
        <div class="card">
          <div class="card-head">
            <div><b>${esc(summary.id)}</b> ${badge(review.status)}</div>
            <select id="rowStatus" class="status-select">
              ${Object.keys(STATUS_LABEL).map(k => `<option value="${k}" ${review.status===k?"selected":""}>${STATUS_LABEL[k]}</option>`).join("")}
            </select>
          </div>
          <div class="card-body">
            <div class="row-info">
              <div class="kv"><b>type</b><span>${esc(summary.type)}</span></div>
              <div class="kv"><b>split</b><span>${esc(summary.split)}</span></div>
              <div class="kv"><b>group</b><span>${esc(summary.group_id || "")}</span></div>
              <div class="kv"><b>audio</b><span>${esc((summary.audio_ids || []).join(", "))}</span></div>
              <div class="kv"><b>parent</b><span>${esc(summary.parent_episode_id || "")}</span></div>
              <div class="kv"><b>chars</b><span>assistant ${summary.assistant_chars} / user ${summary.user_chars}</span></div>
              <div class="kv"><b>source_view</b><span>${esc(m.source_view || "")}</span></div>
              <div class="kv"><b>review</b><span>${esc(((m.episode_review || {}).label || "") + " " + ((m.episode_review || {}).confidence || ""))}</span></div>
            </div>
            <div>
              <div class="meta">问题标签</div>
              <div class="tags" id="tags">${TAGS.map(([id,label]) => `<span class="tag ${(review.tags || []).includes(id) ? "on" : ""}" data-tag="${id}">${label}</span>`).join("")}</div>
            </div>
            <div class="note">
              <div class="meta">整条批注</div>
              <textarea id="rowNote" placeholder="这里写整条样本的问题、判断或处理建议">${esc(review.note || "")}</textarea>
            </div>
          </div>
        </div>
        ${review.messages.map(renderMessage).join("")}
      `;
      document.getElementById("rowStatus").addEventListener("change", () => setDirty());
      document.getElementById("rowNote").addEventListener("input", () => setDirty());
      document.querySelectorAll(".tag").forEach(el => el.addEventListener("click", () => { el.classList.toggle("on"); setDirty(); }));
      document.querySelectorAll("textarea, select.seg-status").forEach(el => el.addEventListener("input", () => setDirty()));
      document.querySelectorAll("[data-seg-ok]").forEach(btn => btn.addEventListener("click", () => {
        const seg = btn.closest(".seg");
        seg.querySelector(".seg-status").value = "ok";
        setDirty();
      }));
    }
    function renderMessage(message) {
      return `
        <div class="card message" data-msg-index="${message.index}">
          <div class="card-head"><div class="role">${esc(message.role)} #${message.index}</div><div class="meta">source chars ${String(message.source_content || "").length}</div></div>
          <div class="card-body">
            ${(message.segments || []).map((seg, i) => renderSegment(message.index, i, seg)).join("")}
          </div>
        </div>`;
    }
    function renderSegment(mi, si, seg) {
      return `
        <div class="seg" data-seg-index="${si}">
          <div class="seg-head">
            <span class="badge">段 ${si + 1}</span>
            <select class="seg-status">
              ${Object.keys(STATUS_LABEL).map(k => `<option value="${k}" ${(seg.status || "pending")===k?"selected":""}>${STATUS_LABEL[k]}</option>`).join("")}
            </select>
            <button data-seg-ok type="button">本段没问题</button>
          </div>
          <textarea class="text" spellcheck="false">${esc(seg.text || "")}</textarea>
          <div class="seg-foot">
            <textarea class="note-input" placeholder="本段批注：ASR错字、角色错、要删、要改...">${esc(seg.note || "")}</textarea>
            <div class="meta">可以直接修改左侧文本；批注不进入导出正文。</div>
          </div>
        </div>`;
    }
    function collectPayload(statusOverride=null) {
      const messages = [];
      document.querySelectorAll(".message").forEach(msgEl => {
        const segments = [];
        msgEl.querySelectorAll(".seg").forEach(segEl => {
          segments.push({
            text: segEl.querySelector("textarea.text").value,
            status: segEl.querySelector(".seg-status").value,
            note: segEl.querySelector(".note-input").value,
          });
        });
        messages.push({segments});
      });
      return {
        status: statusOverride || document.getElementById("rowStatus").value,
        tags: [...document.querySelectorAll(".tag.on")].map(el => el.dataset.tag),
        note: document.getElementById("rowNote").value,
        messages,
      };
    }
    async function save(status=null, moveNext=false) {
      if (!state.selectedId) return;
      const data = await api(`/api/item/${encodeURIComponent(state.selectedId)}`, {method: "POST", body: JSON.stringify(collectPayload(status))});
      state.item = data;
      state.dirty = false;
      renderItem();
      await loadList();
      if (moveNext) await nextItem();
    }
    async function nextItem() {
      const idx = state.items.findIndex(x => x.id === state.selectedId);
      if (idx >= 0 && idx + 1 < state.items.length) await selectItem(state.items[idx + 1].id);
    }
    async function prevItem() {
      const idx = state.items.findIndex(x => x.id === state.selectedId);
      if (idx > 0) await selectItem(state.items[idx - 1].id);
    }
    let timer = null;
    function scheduleList() { clearTimeout(timer); timer = setTimeout(() => { state.offset = 0; loadList(); }, 250); }
    document.getElementById("search").addEventListener("input", scheduleList);
    ["statusFilter","typeFilter","tagFilter"].forEach(id => document.getElementById(id).addEventListener("change", () => { state.offset = 0; loadList(); }));
    document.getElementById("prevBtn").addEventListener("click", prevItem);
    document.getElementById("nextBtn").addEventListener("click", nextItem);
    document.getElementById("okBtn").addEventListener("click", () => save("ok", true));
    document.getElementById("editedBtn").addEventListener("click", () => save("edited", false));
    document.getElementById("issueBtn").addEventListener("click", () => save("issue", true));
    document.getElementById("rejectBtn").addEventListener("click", () => save("reject", true));
    document.getElementById("exportBtn").addEventListener("click", async () => {
      const out = await api("/api/export", {method: "POST", body: "{}"});
      alert(`已导出 ${out.rows} 条\\n${out.export_path}`);
    });
    document.addEventListener("keydown", e => {
      if (e.target && ["TEXTAREA","INPUT","SELECT"].includes(e.target.tagName)) return;
      if (e.key === "j") nextItem();
      if (e.key === "k") prevItem();
      if (e.key === "1") save("ok", true);
      if (e.key === "2") save("edited", false);
      if (e.key === "3") save("issue", true);
      if (e.key === "4") save("reject", true);
    });
    (async function init(){ await loadConfig(); await loadList(); if (state.items[0]) await selectItem(state.items[0].id); })().catch(err => alert(err.message));
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    store: ReviewStore

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")

    def send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, content_type: str = "text/html; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)
            if path == "/":
                self.send_text(HTML)
            elif path == "/api/config":
                self.send_json(
                    {
                        "dataset_dir": str(self.store.dataset_dir),
                        "source_file": str(self.store.source_path),
                        "review_file": str(self.store.review_path),
                        "export_file": str(self.store.export_path),
                        "counts": self.store.counts(),
                    }
                )
            elif path == "/api/items":
                self.send_json(self.store.list_items(params))
            elif path.startswith("/api/item/"):
                self.send_json(self.store.get_item(unquote(path.removeprefix("/api/item/"))))
            else:
                self.send_json({"error": "not found"}, 404)
        except KeyError as exc:
            self.send_json({"error": f"unknown id: {exc}"}, 404)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path.startswith("/api/item/"):
                row_id = unquote(path.removeprefix("/api/item/"))
                self.send_json(self.store.save_item(row_id, self.read_body()))
            elif path == "/api/export":
                self.send_json(self.store.export_reviewed())
            else:
                self.send_json({"error": "not found"}, 404)
        except KeyError as exc:
            self.send_json({"error": f"unknown id: {exc}"}, 404)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local browser review UI for ZXF training JSONL files.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split-file", default="train_messages.jsonl")
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not (args.dataset_dir / args.split_file).exists():
        raise SystemExit(f"missing source file: {args.dataset_dir / args.split_file}")

    Handler.store = ReviewStore(args.dataset_dir, args.review_dir, args.split_file)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Review app: http://{args.host}:{args.port}")
    print(f"Source: {Handler.store.source_path}")
    print(f"Review state: {Handler.store.review_path}")
    print(f"Export target: {Handler.store.export_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
