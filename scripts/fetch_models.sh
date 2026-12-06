#!/usr/bin/env bash
# Download the small open LLM for the llm service (Qwen2.5-0.5B-Instruct, Q4_K_M GGUF, Apache-2.0) and copy the L52
# mini-CLIP checkpoint into artifacts/. Free; nothing is paid for.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models artifacts
f=models/qwen2.5-0.5b-instruct-q4_k_m.gguf
# Download to "$f.part" and rename only when curl succeeds, so a cut download never leaves a half file under "$f".
if [ ! -s "$f" ]; then
  curl -fL --retry 3 -o "$f.part" \
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
  mv "$f.part" "$f"
fi
cp -n ../lessons/L52-clip/resources/lecture1/ai01_L52_mini_clip.pt artifacts/mini_clip.pt 2>/dev/null || true
ls -la "$f" artifacts/mini_clip.pt
