#!/usr/bin/env bash
# Baseline: G1 tracks a moderate-speed LAFAN1 walking clip (decision A, seconds 211-226).
# Usage (repo root): NWORLD=4096 ITERS=8000 bash cloud/train_g1_walk.sh
# Runs in the foreground on purpose: Kaggle "Save Version" stops background jobs when the notebook ends.
set -euo pipefail

NWORLD="${NWORLD:-4096}"
ITERS="${ITERS:-8000}"
SEED="${SEED:-0}"
START=6330
FRAMES=450
REPO="$(cd "$(dirname "$0")/.." && pwd)"
MOTION="$REPO/motions/walk1_subject1_f${START}_${FRAMES}.npz"
LOGDIR="${LOGDIR:-/kaggle/working/runs/g1_walk_n${NWORLD}_s${SEED}}"

[ -f "$MOTION" ] || (cd "$REPO" && python cloud/prepare_motion.py motions --start "$START" --frames "$FRAMES")

playground train rsl_rl \
  --env=G1WholeBodyTracking \
  --env_overrides="{\"trajectory_path\": \"$MOTION\"}" \
  --seed="$SEED" \
  --logdir="$LOGDIR" \
  --overrides="{\"nworld\": $NWORLD, \"max_iterations\": $ITERS}"
