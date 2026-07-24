#!/usr/bin/env bash
# Fetches the model weights used by the pipeline and the iOS app.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p checkpoints models

MOBILECLIP_URL="https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_s2.pt"
QWEN_URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"

if [ ! -f checkpoints/mobileclip_s2.pt ]; then
  echo "downloading MobileCLIP-S2 checkpoint (~1.4 GB)..."
  curl -L --fail -o checkpoints/mobileclip_s2.pt "$MOBILECLIP_URL"
else
  echo "checkpoints/mobileclip_s2.pt already present"
fi

if [ ! -f models/qwen2.5-1.5b-instruct-q4_k_m.gguf ]; then
  echo "downloading Qwen2.5-1.5B-Instruct Q4_K_M (~1.0 GB)..."
  curl -L --fail -o models/qwen2.5-1.5b-instruct-q4_k_m.gguf "$QWEN_URL"
else
  echo "models/qwen2.5-1.5b-instruct-q4_k_m.gguf already present"
fi

echo "done."
