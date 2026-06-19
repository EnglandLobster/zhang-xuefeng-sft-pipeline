# 张雪峰风格 SFT 流水线

> English: [README.en.md](README.en.md)

把张雪峰（一位知名的中文高考/志愿教育主播）的直播 / 连麦录音，转写、清洗成 LoRA **风格微调**语料的开源流水线。产物用于微调一个"数字人"底座模型，其输出经 TTS / 数字人形象播出。

**目标是风格 / 人设保真，不是事实准确。** 事实可以由下游 RAG / 台本注入，SFT 只负责"说话像他"和长程连贯。由此推出的所有数据决策：

- 保留口语语域：口头禅（各位朋友 / 对吧）、中英夹杂（sorry / run）、有意的修辞性重复——**不做口语 → 书面语规范化**。
- 只清真噪声：ASR 同音字错误、病理性结巴——并与有意的反复强调区分开。
- 直播控场 / 互动话术（点赞、连麦节奏）有价值，从广告隔离区无条件抢救回来；带货话术本身（报链接、催单）**保留并打 `register=livestream_selling` 标签**（带货也是张雪峰直播人设的一部分），需要纯问答模型时可按该标签过滤或降权。

## 这个仓库是什么

**仅含代码 / 配置 / 文档。** 仓库内**没有**任何音频、转写、数据集、模型权重或密钥。本流水线产出的清洗后数据集单独发布在 Hugging Face：

- 数据集：<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>

许可证：Apache-2.0（见 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)）。所有脚本的路径配置都有相对仓库的默认值，密钥与端点通过环境变量注入（见[配置](#配置)），从一份干净 clone 即可运行而不必改源码。

## 三类运行环境

本流水线跨三类机器运行，各阶段对硬件的要求不同：

| 环境 | 用途 | 涉及目录 |
|---|---|---|
| **音频 / ASR / 清洗服务器**（Linux + GPU） | 阶段 0 音频准备、阶段 1 NeMo diarization、阶段 2–8（角色 ASR、清洗、数据集构建） | `audio_prep/`、`nemo_diarization/`、`zxf_training_data/` |
| **GPU 训练机**（如 AutoDL） | LoRA 微调 | `train/` |
| **OpenAI 兼容 LLM 端点** | 驱动清洗 / 评审的 LLM 阶段（阶段 2–8）。可用托管 API（如 Volcengine Ark），也可用 [`serving/`](serving/) 里自建的 vLLM / Ollama | `serving/`（可选） |

## 目录结构

```
zhang-xuefeng-sft-pipeline/
├── README.md / README.en.md             # 文档入口（中文 / 英文）
├── LICENSE / NOTICE                     # Apache-2.0
├── .env.example                         # LLM 端点 + 路径覆盖的环境变量模板
├── docs/                                # 补充文档与笔记
├── examples/
│   └── sample_messages.jsonl            # 合成示例：数据集 schema 参考（非真实数据）
├── requirements/                        # 各环境的依赖清单（diarization / asr-vllm / funasr / llm-serving）
│
├── audio_prep/                          # 阶段 0：去重 → 抽音 → 分组 → 源上下文
├── nemo_diarization/                    # 阶段 1：NeMo SortFormer diarization + host/caller 角色映射
├── zxf_training_data/                   # 阶段 2–8：角色 ASR、清洗、术语纠错、Episode、SFT 视图
│   ├── bin/                             # ★ 全部流水线脚本（按下文阶段分组）
│   ├── cleaning/                        # 同音词典等可发布配置
│   └── rebuild_local.sh                 # 两段式可复现重建（参考实现，需私有数据产物）
├── train/                               # LoRA 训练（train_style_lora.py / run_style_train.sh / smoke）
└── serving/                             # 可选：自建 OpenAI 兼容 LLM 评审端点（vllm / ollama）
```

生成物（转写、隔离区、评审 jobs、数据集等）是数据产品，**不在本仓库**：它们在服务器上由脚本生成，最终清洗集发布在 Hugging Face。请勿手改生成物——改产出脚本后重建。

## 流水线全景

每个阶段 = 一组脚本（阶段 2–8 多数有 `zxf_training_data/bin/zxf-train-data` 子命令包装；diarization 有 `nemo_diarization/bin/zxf-diar`）。通用约定：LLM 任务先 `--max-jobs 100` 有界试跑；可疑会话默认进隔离区；所有纠错必须能精确还原为 `from -> to` 局部替换（通用 LLM 改写一律拒绝）。

### 阶段 0 — 音频准备 · [`audio_prep/`](audio_prep/)

源视频去重 → 转 16kHz 单声道 mp3 → 分约 10 小时的批组 → 生成源场次上下文（让 QA episode 能跨同场直播的相邻音频块）。需要 `ffmpeg` / `ffprobe`。

- `verify_backup_duplicates.py` / `.sh` — 源视频去重核验
- `extract_audio.py` — ffmpeg 抽音；参数 `--manifest` / `--out-dir` / `--workers` / `--overwrite`
- `build_audio_groups.py` — 分组；环境变量 `GROUP_TARGET_HOURS` / `GROUP_MAX_HOURS`
- `build_source_context_manifest.py` — 源场次上下文清单

### 阶段 1 — 角色感知 diarization · [`nemo_diarization/`](nemo_diarization/)

NeMo SortFormer（流式）或聚类 diarization，再把两个高频说话人映射为 `host`（→ assistant）/ `caller`（→ user）。输出 `role_segments.jsonl` + `role_summary.json`。

- CLI `zxf-diar`，子命令：`env` / `manifest` / `run-stream` / `run-separate` / `run-cluster` / `roles` / `full` / `resume-windowed`
- 脚本：`make_manifest.py`、`run_sortformer_rttm.py`、`run_sortformer_separation.py`、`run_clustering_diarizer.py`、`assign_host_caller.py`、`resume_sortformer_windowed.py`，及 `run_full_host_caller.sh` / `resume_full_host_caller_windowed.sh`
- 配置：`conf/diar_infer_meeting.upstream.yaml`
- 默认流式模型：`nvidia/diar_streaming_sortformer_4spk-v2.1`（用 `ZXF_STREAMING_MODEL` 覆盖）

### 阶段 2 — 角色感知 ASR · [`zxf_training_data/bin/`](zxf_training_data/bin/)

按角色窗口重跑 ASR。训练文本**必须** `asr_source=role_reasr`；旧混说话人 ASR 禁止入训。

- `build_role_asr_manifest.py` → `run_role_asr.py`

### 阶段 3 — 角色清洗

LLM 角色评审 + 可选声纹校验，可疑会话默认隔离。

- `build_cleaning_jobs.py` / `run_llm_reviews.py` / `build_voice_verification_jobs.py` / `run_voice_verification.py` / `apply_role_corrections.py`

### 阶段 4 — 保守术语纠错

高考 / 院校 / 选科领域词的同音字修复，严格限定为可复现的 `from -> to` 局部替换——通用 LLM 改写按设计拒绝。

- `build_term_review_samples.py` / `build_term_correction_jobs.py` / `run_term_correction_reviews.py` / `apply_term_corrections.py`

### 阶段 5 — Episode 构建 + LLM 评审

用源场次上下文让 QA episode 跨同场直播的相邻音频块；episode 级 LLM 评审做最终去留（标签：`real_qa` / `monologue` / `ad_ops` 等）。

- `build_training_messages.py` / `audit_episode_context.py` / `build_episode_review_jobs.py` / `apply_episode_reviews.py`

### 阶段 6 — 最终 ASR 语义纠错

对保留样本再过一遍 LLM 语义纠错，仍只允许局部替换。

- `build_final_asr_correction_jobs.py` / `run_final_asr_corrections.py` / `apply_final_asr_corrections.py`
- `run_final_asr_corrections.py` 跑 `--corrections-only`，建议把 `LLM_MODEL_FAST` 配成**非推理模型**（推理模型在长 episode 全文模式下会超时）
- `apply_final_asr_corrections.py` 按 op 在本地重算文本，带 per-op 置信门槛 0.85、`--max-ops`、`--max-change-ratio`

### 阶段 7 — 广告区抢救

从 `ad_ops` 隔离区找回直播控场 / 互动 / 带货内容。

- `run_adops_salvage.py` / `apply_adops_salvage.py`
- 政策：`--keep-ads` **保留**带货话术（报链接 / 催单）并整条打 `register=livestream_selling`（带货是直播人设的一部分）；需要纯问答模型时按该标签过滤 / 降权。

### 阶段 8 — 对话结构分段 + SFT 视图

LLM 标注 back-channel、被打断的补充、运营性插话，再据此构建训练视图。

- `run_dialog_segmentation.py`
- `build_turn_level_sft.py`（每行一个 assistant turn）/ `build_uninterrupted_sft.py`（无打断 QA）/ `build_merged_turn_sft.py`（合并轮次，**推荐训练视图**）

### Stage B — 专家同音词典（确定性后处理）

阶段 2–8 是**概率管线**（LLM，结果按 `content_hash` 缓存）。系统性、高频的 ASR 同音错词（如 负分 / 复分 → 赋分；而 十五五 是真实存在的五年规划，**绝不**改成 十四五）单独作为**最后一道确定性替换**，施加在*已建好的数据集*上，**不是 transcript 源头**。

- `cleaning/homophone_dict_final.json` — 人工核验词典：`confirmed_global`（全局替换）/ `context_dependent`（带守卫）/ `do_not_change`（禁改），每条带领域判定理由
- `apply_homophone_dict.py` — 可审计、可逆、幂等的最终替换

> **关键规则：绝不在 transcript 源头施加词典。** 上游改文本会改掉每个 episode 的 `content_hash`，连环失效下游所有 hash 缓存（评审 / 分段 / salvage / ASR 纠错），造成大规模数据丢失（这个教训花了一整天）。根因修复就是把概率层与确定性层彻底分开（见下文[两段式架构](#两段式架构)）。

## 配置

所有路径都有相对仓库的默认值，因此一份干净 clone 无需改源码即可运行。复制 `.env.example` 为 `.env` 后填入端点：

```bash
cp .env.example .env
# 然后填入 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL / LLM_MODEL_FAST
```

LLM 阶段脚本实际读取：`LLM_BASE_URL`、`LLM_API_KEY`（或 `OPENAI_API_KEY`）、`LLM_MODEL`，以及 `LLM_CONCURRENCY`、`LLM_RESPONSE_FORMAT_JSON`。`LLM_PROVIDER`、`LLM_RESPONSES_URL`、`LLM_MODEL_FAST` 仅为操作者便利变量、脚本不自动读取——`LLM_MODEL_FAST` 是你手动用 `--model` 传给高吞吐最终 ASR 纠错阶段的快速非推理模型。完整对照见 [docs/configuration.md](docs/configuration.md)。

可选路径覆盖（均有默认值，权威列表见 [`.env.example`](.env.example)）：`ZXF_DATA_ROOT`、`ZXF_NEMO_ROOT`、`ZXF_NEMO_OUT`、`ZXF_AUDIO_ROOT`、`ZXF_ROLE_SEGMENTS`、`ZXF_ROLE_SUMMARY`、`ZXF_SOURCE_CONTEXT`、`HF_HOME`（或 `ZXF_MODEL_CACHE`）、`ZXF_ASR_PYTHON`、`ZXF_NEMO_PYTHON`、`ZXF_STREAMING_MODEL`、`ZXF_DIAR_CONFIG`、`ZXF_DEDUP_DIR`。

依赖清单分环境放在 [`requirements/`](requirements/)：`diarization.full.txt`、`asr-vllm.full.txt`、`funasr.full.txt`、`llm-serving-vllm.full.txt`。

**永远不要提交 `.env` 或打印其中的值。**

## 数据集 schema

OpenAI messages 格式，每行一个 episode / 样本（一条 system turn，后接交替的 user / assistant turn）。顶层字段：`id`、`type`、`split`、`messages[]`、`metadata{}`。

`metadata` 关键字段：

- `source`（`role_reasr`）、`content_hash`、`group_id`、`start` / `end` / `duration`
- `context_session_key`、`context_time_axis`、`source_run_keys[]`、`audio_ids[]`、`spans_audio_files`
- `diarization_confidence`、`sample_weight`（= diarization 置信度）
- `split_key`、`session_name`、`role_session_key`、`source_run_key`（**切分键** —— split 在直播场次级切，因此 train / valid / test **无泄漏**）
- `episode_review{decision, label, confidence, evidence}`、`episode_review_match{...}`
- `final_asr_review{decision, confidence, job_id, model, proposed_corrections, correction_count}`
- `source_view`、`register`（`qa` | `livestream_selling`）
- `parent_episode_id`、`parent_type`、`parent_content_hash`、`merged_turn_index`、`user_messages_seen`

split 文件：`train_messages.jsonl` / `valid_messages.jsonl` / `test_messages.jsonl`。**推荐训练视图：merged_turn 数据集。** 一份 schema 准确的合成示例见 [`examples/sample_messages.jsonl`](examples/sample_messages.jsonl)（请以它为准，不要臆造其它字段名）。

## 训练 · [`train/`](train/)

对 Qwen3.6-27B 基座做 LoRA 微调。

- `train_style_lora.py` / `run_style_train.sh` / `smoke_style_lora.py`
- 默认超参（见 `run_style_train.sh`）：LoRA `r=32`、`alpha=64`、lr `8e-5`、1 epoch、`max_len 4096`、batch `1` × grad-accum `16`
- **重要：loss 只对最后一个 assistant turn 计算**，之前的轮次仅作上下文
- GPU 机上的部署布局：一个 ROOT 目录，内含 `train_style_lora.py` + `smoke_style_lora.py`，以及 `data/`（`train_messages.jsonl`、`valid_messages.jsonl`）、`models/`（基座模型）、`venv/`、`runs/`、`logs/`
- `run_style_train.sh` 的 `ROOT` 默认是脚本自身目录，可用 `ROOT=...` 覆盖；多数旋钮可用环境变量覆盖（`MODEL`、`MAX_LENGTH`、`LEARNING_RATE`、`EPOCHS`、`LORA_R`、`LORA_ALPHA` 等）
- `smoke_style_lora.py` 做训后生成冒烟测试

```bash
ROOT=/path/to/train_root train/run_style_train.sh
```

## 自建 LLM 评审端点（可选）· [`serving/`](serving/)

清洗阶段可不用托管 API，改用自建的 OpenAI 兼容端点：

- `serving/vllm/`（`start.sh` / `stop.sh` / `test.sh`）：serve 一个 Qwen3.6-27B GGUF Q4_K_M，可塞进单张约 20GB 显存的 GPU；端点 `http://127.0.0.1:8000/v1`，serve 名 `qwen3.6-27b`。环境变量覆盖：`MODEL_REPO` / `TOKENIZER_REPO` / `SERVED_MODEL_NAME` / `HOST` / `PORT` / `MAX_MODEL_LEN` / `GPU_MEMORY_UTILIZATION` / `VLLM_VENV`
- `serving/ollama/`（`Modelfile` 指向本地 GGUF）

同一套 Qwen-ASR vLLM venv 也用于阶段 2 的 ASR serving。

## 两段式架构

> 设计动机：早期把同音词典塞回 transcript 源头，改掉了每个 episode 的 `content_hash`，连环失效下游所有 hash 缓存（评审 / 分段 / salvage / ASR 纠错），造成大规模数据丢失和"一直打补丁"。根因修复 = 把概率层与确定性层彻底分开。

- **Stage A — 概率管线（LLM 缓存命中）**：在**原始 term-corrected transcript** 上构建 episode，套用**已缓存的 LLM 结果**（episode 评审 / 最终 ASR 纠错 / salvage 决策 / salvage-ASR 纠错 / 对话分段）。因为重建文本就是这些缓存当初计算时见到的文本，所有 `content_hash` 100% 命中 → 0 失配、0 数据丢失、0 次 LLM 调用、字节级一致输出。
- **Stage B — 确定性专家词典**：`apply_homophone_dict.py` 把人工核验的同音词典作为最后一道替换，施加在*已建好的数据集*上。**绝不放进 transcript 源头。**

`rebuild_local.sh` 实现了这条两段式重建，是纯本地 Python 数据变换。

> **公开仓库说明**：`rebuild_local.sh` 依赖私有数据产物 / LLM 缓存（transcript + `cleaning/*`），这些**不在本仓库**。它作为架构的**参考 / 示例**保留，无法从一份干净 clone 直接跑通。完整的、可复现、字节级一致的重建由原始运行报告。

## 数据集

清洗后的数据集发布在 Hugging Face：<https://huggingface.co/datasets/england-lobster/zhang-xuefeng-data>。split 按直播场次切，train / valid / test **无泄漏**；推荐训练视图是 `merged_turn`。具体行数与血缘以数据集卡片及各目录 `summary.json` 为准（本仓库不重复声明，以免与发布数据脱节）。

## 负责任使用

本流水线克隆的是一位**真实、可识别的公众人物**的说话风格。使用前请正视相应的法律与伦理义务：

- **人格权 / 公开权**：姓名、肖像、声音的商业化使用可能需要授权。
- **源素材合规**：取得录音 / 视频的使用许可，遵守平台条款。
- **明确披露**：清楚标注输出为 AI 生成 / 合成内容，不得冒充本人。

本项目仅提供研究与工程参考，使用者须自行确保其用途合法、合规、获授权。

## 许可证

Apache-2.0，见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。仓库仅含代码 / 配置 / 文档，不含任何音频、转写、数据集、模型权重或密钥。
