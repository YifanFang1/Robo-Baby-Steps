#!/usr/bin/env bash
# Velocity-command walking on a cloud GPU. One script for every velocity stage:
#   v1   (flat):  ENV=G1VelocityWalk  ITERS=1500 bash cloud/train_velocity.sh
#   v1.5 (rough): ENV=G1VelocityRough ITERS=3000 bash cloud/train_velocity.sh
#   v1.5 warm-started from v1 (recommended):
#     ENV=G1VelocityRough ITERS=1500 RESUME=policies/v1_velocity.pt \
#       ENV_OVERRIDES='{"ramp_steps": 24000}' bash cloud/train_velocity.sh
#   v1.75 (get up after a fall, from scratch):
#     run 1: ENV=G1GetUp ITERS=3000 bash cloud/train_velocity.sh
#     run 2: ENV=G1GetUp ITERS=3000 ENTROPY=0.01 \
#       ENV_OVERRIDES='{"rise_weight": 2.0, "assist_cutoff": 2.0, "easy_prob": 0.33}' bash cloud/train_velocity.sh
#   RESUME loads the policy + optimizer and continues the iteration count; the critic
#   starts fresh because the rewards changed.
# Run from the repo root after `bash cloud/setup.sh`. Foreground on purpose: Kaggle
# "Save Version" stops background jobs when the notebook ends.
set -euo pipefail

ENV="${ENV:-G1VelocityRough}"
NWORLD="${NWORLD:-4096}"
ITERS="${ITERS:-3000}"
SEED="${SEED:-0}"
SAVE="${SAVE:-100}"  # checkpoint every N iterations (was Playground's 500; run 6 lost its best to a collapse)
ENTROPY="${ENTROPY:-0.005}"  # PPO exploration bonus; higher keeps actions random for longer
RESUME="${RESUME:-}"
ENV_OVERRIDES="${ENV_OVERRIDES:-{\}}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOGDIR="${LOGDIR:-/kaggle/working/runs/${ENV}_n${NWORLD}_s${SEED}}"

cd "$REPO"
# Playground silently trains from scratch if the resume file is missing: fail loudly instead.
if [ -n "$RESUME" ] && [ ! -f "$REPO/$RESUME" ]; then
  echo "RESUME checkpoint not found: $REPO/$RESUME"; exit 1
fi
mkdir -p "$(dirname "$LOGDIR")"
python train/velocity.py train \
  --env="$ENV" \
  --seed="$SEED" \
  --logdir="$LOGDIR" \
  --overrides="{\"nworld\": $NWORLD, \"max_iterations\": $ITERS, \"save_interval\": $SAVE, \"algorithm.entropy_coef\": $ENTROPY}" \
  --env_overrides="$ENV_OVERRIDES" \
  ${RESUME:+--resume_path="$REPO/$RESUME"} \
  2>&1 | tee "$LOGDIR.log"
