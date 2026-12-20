#!/usr/bin/env bash
# One-command setup for a fresh Kaggle or Colab GPU session.
# Usage: bash cloud/setup.sh
set -euo pipefail

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
  echo "No GPU visible. Enable a GPU accelerator in the notebook settings and rerun."; exit 1; }

echo "== Installing MuJoCo Playground =="
pip install -q "playground[rl]==1.1.0" huggingface_hub

echo "== Checking environment =="
python "$(dirname "$0")/check_env.py"
