#!/usr/bin/env bash
# Download Qwen2.5-3B-Instruct Q4_K_M from HuggingFace into ./models/
# Requirements: curl (or wget), ~2 GB free disk space

set -euo pipefail

MODELS_DIR="$(dirname "$0")/models"
MODEL_FILE="qwen2.5-3b-instruct-q4_k_m.gguf"
MODEL_PATH="${MODELS_DIR}/${MODEL_FILE}"

MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"

mkdir -p "${MODELS_DIR}"

if [[ -f "${MODEL_PATH}" ]]; then
  echo "✓ Model already present at ${MODEL_PATH}"
  ls -lh "${MODEL_PATH}"
  exit 0
fi

echo "Downloading ${MODEL_FILE} (~2 GB) …"
echo "URL: ${MODEL_URL}"
echo ""

if command -v curl &>/dev/null; then
  curl -L --progress-bar --retry 3 --retry-delay 5 \
    -o "${MODEL_PATH}" \
    "${MODEL_URL}"
elif command -v wget &>/dev/null; then
  wget --show-progress --tries=3 \
    -O "${MODEL_PATH}" \
    "${MODEL_URL}"
else
  echo "Error: neither curl nor wget found."
  echo "Install curl: apt-get install -y curl"
  exit 1
fi

echo ""
echo "✓ Model downloaded to ${MODEL_PATH}"
echo "  Size: $(du -sh "${MODEL_PATH}" | cut -f1)"