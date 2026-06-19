#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


IGNORE_INDEX = -100


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Zhang Xuefeng style LoRA adapter.")
    parser.add_argument("--model", required=True, help="Base model path or Hugging Face id.")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--valid-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--monologue-keep-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260607)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def load_rows(path, seed, monologue_keep_ratio, max_rows=0):
    rng = random.Random(seed)
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row_type = row.get("type")
            if row_type == "host_monologue_completion" and rng.random() > monologue_keep_ratio:
                continue
            rows.append(row)
    rng.shuffle(rows)
    if max_rows > 0:
        rows = rows[:max_rows]
    return rows


def render_chat(tokenizer, messages, add_generation_prompt=False):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def normalize_messages_for_template(messages):
    """Make chat history acceptable to strict user-first chat templates.

    Some source calls begin with a short Zhang Xuefeng opener before the caller's
    first retained question. That is useful context for permissive templates, but
    Qwen3.6's template requires a user query before assistant content. Dropping
    only this pre-user assistant context preserves the trainable prompt/answer
    pair and keeps the source JSONL immutable.
    """
    out = []
    seen_user = False
    for message in messages:
        role = message.get("role")
        if role == "system":
            out.append(message)
            continue
        if role == "user":
            seen_user = True
            out.append(message)
            continue
        if role == "assistant" and seen_user:
            out.append(message)
    return out


def encode_example(tokenizer, messages, max_length):
    messages = normalize_messages_for_template(messages)

    # Only supervise the final assistant turn. Earlier assistant turns are
    # conversational history (context), so masking them avoids re-counting the
    # same long answers across exploded turn-level samples and keeps the loss
    # focused on producing one complete reply per prompt.
    last_assistant_index = max(
        (i for i, m in enumerate(messages) if m["role"] == "assistant"),
        default=-1,
    )
    if last_assistant_index < 0:
        return None

    full_text = render_chat(tokenizer, messages)
    prefix_text = render_chat(tokenizer, messages[:last_assistant_index], add_generation_prompt=True)
    input_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
    supervised_start = len(prefix_ids)
    if input_ids[:supervised_start] != prefix_ids:
        supervised_start = 0
        for left, right in zip(input_ids, prefix_ids):
            if left != right:
                break
            supervised_start += 1
    labels = [IGNORE_INDEX] * min(supervised_start, len(input_ids))
    labels.extend(input_ids[len(labels) :])

    if len(input_ids) > max_length:
        input_ids = input_ids[-max_length:]
        labels = labels[-max_length:]

    if all(label == IGNORE_INDEX for label in labels):
        return None

    attention_mask = [1] * len(input_ids)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


class MessageDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.examples = []
        for row in rows:
            encoded = encode_example(tokenizer, row["messages"], max_length)
            if encoded is not None:
                self.examples.append(encoded)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


@dataclass
class DataCollator:
    tokenizer: AutoTokenizer

    def __call__(self, features):
        max_len = max(len(feature["input_ids"]) for feature in features)
        pad_id = self.tokenizer.pad_token_id
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [pad_id] * pad_len)
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_len)
            batch["labels"].append(feature["labels"] + [IGNORE_INDEX] * pad_len)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def main():
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_rows(
        args.train_file,
        seed=args.seed,
        monologue_keep_ratio=args.monologue_keep_ratio,
        max_rows=args.max_train_rows,
    )
    valid_rows = load_rows(
        args.valid_file,
        seed=args.seed + 1,
        monologue_keep_ratio=args.monologue_keep_ratio,
        max_rows=256,
    )

    train_dataset = MessageDataset(train_rows, tokenizer, args.max_length)
    valid_dataset = MessageDataset(valid_rows, tokenizer, args.max_length)
    print(
        json.dumps(
            {
                "train_examples": len(train_dataset),
                "valid_examples": len(valid_dataset),
                "max_length": args.max_length,
                "monologue_keep_ratio": args.monologue_keep_ratio,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    quantization_config = None
    if not args.no_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    architectures = set(getattr(config, "architectures", None) or [])
    model_cls = AutoModelForImageTextToText if any("ConditionalGeneration" in name for name in architectures) else AutoModelForCausalLM
    print(
        json.dumps(
            {
                "model_type": getattr(config, "model_type", None),
                "architectures": sorted(architectures),
                "model_loader": model_cls.__name__,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    model = model_cls.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quantization_config,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    effective_steps = math.ceil(len(train_dataset) / (args.batch_size * args.grad_accum))
    logging_steps = max(5, min(20, effective_steps // 10 or 5))
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        gradient_checkpointing=True,
        report_to=[],
        optim="paged_adamw_8bit" if quantization_config is not None else "adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=DataCollator(tokenizer),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
