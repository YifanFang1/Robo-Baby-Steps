#!/usr/bin/env bash
# The run the Kaggle notebook starts. Edit this file for a new run; the notebook itself
# never has to change (it clones the repo, runs cloud/setup.sh, then this).
set -euo pipefail
cd "$(dirname "$0")/.."

# v1.75 run 3 (2026-12-26): slow the get-up down. Fine-tune run 2 without the assist, with
# penalties on body speed above 0.5 m/s and joint speed above 4 rad/s, ramped in over the
# first 500 iterations.
export ENV=G1GetUp ITERS=1500 RESUME=policies/v175_getup_r2_2999.pt
export ENV_OVERRIDES='{"assist": false, "rise_weight": 2.0, "easy_prob": 0.1, "fast_body_weight": -3.0, "fast_joints_weight": -0.02, "slow_ramp_steps": 12000}'
bash cloud/train_velocity.sh
