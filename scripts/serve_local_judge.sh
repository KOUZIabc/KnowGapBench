#!/usr/bin/env bash
set -euo pipefail

# Usage: scripts/serve_local_judge.sh [vllm|sglang] [model] [tensor parallel size]
engine=${1:-vllm}
model=${2:-Qwen/Qwen3.8-27B}
parallel=${3:-1}
host=${HOST_ADDRESS:-127.0.0.1}
port=${PORT:-8000}

case "$engine" in
  vllm)
    exec vllm serve "$model" --host "$host" --port "$port" --tensor-parallel-size "$parallel"
    ;;
  sglang)
    exec python -m sglang.launch_server --model-path "$model" --host "$host" --port "$port" --tp "$parallel"
    ;;
  *)
    echo "Choose vllm or sglang" >&2
    exit 2
    ;;
esac
