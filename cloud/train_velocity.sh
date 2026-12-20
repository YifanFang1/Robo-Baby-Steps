#!/usr/bin/env bash
# Velocity-command walking on a cloud GPU. One script for every velocity stage:
#   v1   (flat):  ENV=G1VelocityWalk  ITERS=1500 bash cloud/train_velocity.sh
#   v1.5 (rough): ENV=G1VelocityRough ITERS=3000 bash cloud/train_velocity.sh
# Run from the repo root after `bash cloud/setup.sh`. Foreground on purpose: Kaggle
# "Save Version" stops background jobs when the notebook ends.
set -euo pipefail

ENV="${ENV:-G1VelocityRough}"
NWORLD="${NWORLD:-4096}"
ITERS="${ITERS:-3000}"
SEED="${SEED:-0}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOGDIR="${LOGDIR:-/kaggle/working/runs/${ENV}_n${NWORLD}_s${SEED}}"

cd "$REPO"
mkdir -p "$(dirname "$LOGDIR")"
python train/velocity.py train \
  --env="$ENV" \
  --seed="$SEED" \
  --logdir="$LOGDIR" \
  --overrides="{\"nworld\": $NWORLD, \"max_iterations\": $ITERS}" \
  2>&1 | tee "$LOGDIR.log"
