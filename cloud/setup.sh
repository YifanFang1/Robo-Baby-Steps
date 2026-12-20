#!/usr/bin/env bash
# One-command setup for a fresh Kaggle or Colab GPU session.
# Usage: bash cloud/setup.sh
set -euo pipefail

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
  echo "No GPU visible. Enable a GPU accelerator in the notebook settings and rerun."; exit 1; }

echo "== Installing MuJoCo Playground =="
# Pin the whole stack to the versions on the Mac (known to work together). Pinning only
# playground let Kaggle pair a mujoco_warp with a mismatched mujoco (crash: no 'nefm0dof').
pip install -q "playground[rl]==1.1.0" huggingface_hub \
  "mujoco==4.1.0" "mujoco-warp==4.1.0" "warp-lang==1.18.0" \
  "reaf==2.0.0" "reaf-sim==1.1.0" "rsl-rl-lib==5.4.2"
python -c "import mujoco, mujoco_warp; print('mujoco', mujoco.__version__, '| mujoco_warp', getattr(mujoco_warp, '__version__', '?'))"

echo "== Checking environment =="
python "$(dirname "$0")/check_env.py"
