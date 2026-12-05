#!/usr/bin/env bash
# Reproducible setup for the Session 4 inference labs (Linux / macOS / Git Bash).
# Usage (from repo root):  bash workflow/setup.sh [--skip-pull]
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
command -v "$PY" >/dev/null 2>&1 || PY=python

echo "==> Installing Python dependencies"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt

echo "==> Checking Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama not found. Install: curl -fsSL https://ollama.com/install.sh | sh" >&2
  exit 1
fi
alive() { curl -sf http://127.0.0.1:11434/api/version >/dev/null; }
if ! alive; then
  echo "Starting 'ollama serve' in the background..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 30); do alive && break; sleep 1; done
  alive || { echo "Ollama did not start" >&2; exit 1; }
fi
echo "Ollama $(curl -s http://127.0.0.1:11434/api/version) is running"

MODELS=("llama3.2:1b" "qwen2.5:3b-instruct-q4_K_M" "qwen2.5:3b-instruct-q8_0" "martain7r/finance-llama-8b:q4_k_m")
if [[ "${1:-}" != "--skip-pull" ]]; then
  for m in "${MODELS[@]}"; do
    echo "==> ollama pull $m"
    ollama pull "$m"
  done
fi

echo "==> Building fintech-analyst from workflow/Modelfile.fintech"
ollama create fintech-analyst -f workflow/Modelfile.fintech
ollama list
echo "Setup complete. Next: $PY workflow/run_all.py"
