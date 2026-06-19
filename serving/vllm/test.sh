#!/usr/bin/env bash
set -euo pipefail

curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data '{
    "model": "qwen3.6-27b",
    "messages": [
      {"role": "user", "content": "用一句话介绍你自己。"}
    ],
    "max_tokens": 128,
    "temperature": 0.2
  }'
