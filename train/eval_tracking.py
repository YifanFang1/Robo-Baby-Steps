"""Headless evaluation of a G1WholeBodyTracking policy.

Runs the policy with no viewer, records every step the three quantities the
task's early-termination checks use, and reports which check ends each episode.

Usage (repo root, inside the .venv):
  python train/eval_tracking.py \
    --checkpoint runs/kaggle_v1/runs/g1_walk_n4096_s0/model_5999.pt \
    --motion runs/kaggle_v1/Robo-Baby-Steps/motions/walk1_subject1_f6330_450.npz \
    --device cpu --episodes 3 --out runs/eval/cpu_play.csv

Termination limits come from the task itself (playground 1.1.0, whole_body/tracking):
  bad_anchor_pos_z        |root height error|              > 0.25
  bad_anchor_ori          |gravity-z tilt difference|      > 0.8
  bad_motion_body_pos_z   |hand/foot height error| (any)  > 0.25
"""
import argparse
import csv
import dataclasses
import json
import os

import torch
from mujoco_playground._src import xpu
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
from reaf.simulation.torch import math as pg_math
from rsl_rl import runners as rsl_rl_runners

CONTROL_DT = 0.02  # task._CONTROL_TIMESTEP


def tracking_errors(f, ee_indexes):
    """Same formulas as the task's termination checks, for world 0."""
    out = {}
    if "motion/anchor_pos_ref" in f:
        out["anchor_z_err"] = (f["motion/anchor_pos_ref"][:, -1] - f["motion/anchor_pos_robot"][:, -1]).abs()[0].item()
        g = torch.zeros_like(f["motion/anchor_pos_ref"])
        g[:, 2] = -1.0
        ref = pg_math.quat_rotate_inverse(f["motion/anchor_quat_ref"], g)
        rob = pg_math.quat_rotate_inverse(f["motion/anchor_quat_robot"], g)
        out["anchor_ori_err"] = (ref[:, 2] - rob[:, 2]).abs()[0].item()
    if ee_indexes is not None and "motion/body_pos_relative" in f:
        err = (f["motion/body_pos_relative"][:, ee_indexes, -1] - f["motion/body_pos_robot"][:, ee_indexes, -1]).abs()[0]
        out["ee_z_err_max"] = err.max().item()
        out["ee_z_err_argmax"] = int(err.argmax().item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--env", default="G1WholeBodyTracking")
    ap.add_argument("--device", default=None, help="cpu, cuda:0 (default: cuda if available)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--train_mode", action="store_true",
                    help="use training settings (pushes, noise, random starts) instead of play mode")
    ap.add_argument("--out", default="runs/eval/eval.csv")
    args = ap.parse_args()

    device = xpu.resolve_device(args.device)
    entry = env_registry.get(args.env)
    agent_cfg = entry.runner_cfg
    agent_cfg.nworld = 1
    overrides = {"trajectory_path": os.path.abspath(args.motion)}
    if not args.train_mode:
        overrides["play"] = True

    env = entry.env_builder(nworld=1, device=device, **overrides)
    env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions,
                                            cfg=entry.runner_cfg.vecenv_wrapper_cfg)
    runner = rsl_rl_runners.OnPolicyRunner(env, dataclasses.asdict(agent_cfg), device=device)
    runner.load(checkpoint.read_checkpoint(args.checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)

    # Hook the task's termination check to see the features and each check's verdict.
    task_layer = env.unwrapped.task_layer
    terms, ee_indexes = [], None
    for checker in task_layer._termination_checkers:  # pylint: disable=protected-access
        for term in getattr(checker, "_terms", []):
            name = term.func.__name__.replace("termination_", "")
            terms.append((name, term))
            if "body_indexes" in term.params:
                ee_indexes = term.params["body_indexes"]
    print("termination checks:", [n for n, _ in terms], "| end-effector body indexes:", ee_indexes)

    last = {}
    original_check = task_layer.check_for_termination

    def hooked_check(features):
        last.clear()
        last.update(tracking_errors(features, ee_indexes))
        fired = []
        for name, term in terms:
            if bool((term.func(features, **term.params)[0] > 0).item()):
                fired.append(name)
        last["fired"] = "+".join(fired)
        return original_check(features)

    task_layer.check_for_termination = hooked_check

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows, summary = [], []
    obs = env.get_observations()
    for ep in range(args.episodes):
        for step in range(args.max_steps):
            with torch.inference_mode():
                actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            row = {"episode": ep, "step": step, "t_sec": round((step + 1) * CONTROL_DT, 3), **last}
            rows.append(row)
            if bool(dones[0].item()):
                timeout = bool(extras.get("time_outs", torch.zeros(1))[0].item())
                reason = "timeout" if timeout else (last.get("fired") or "unknown")
                summary.append((ep, step + 1, reason))
                break
        else:
            summary.append((ep, args.max_steps, "max_steps"))
            env.reset()
            obs = env.get_observations()

    keys = ["episode", "step", "t_sec", "anchor_z_err", "anchor_ori_err", "ee_z_err_max", "ee_z_err_argmax", "fired"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\nmode: {'train' if args.train_mode else 'play'} | device: {device} | per-step log: {args.out}")
    for ep, n, reason in summary:
        print(f"episode {ep}: {n} steps ({n * CONTROL_DT:.2f} s), ended by: {reason}")
    ep_rows = [r for r in rows if r["episode"] == summary[0][0]]
    print("\nlast 10 steps of episode 0:")
    for r in ep_rows[-10:]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
