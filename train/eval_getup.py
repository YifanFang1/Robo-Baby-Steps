"""Evaluate a G1GetUp policy: how often, and how fast, does the robot get up?

Runs N robots for one episode each in play mode (no assist force, no observation noise),
starting from random fallen poses, and reports by starting side (back / front / side):
  success    standing (pelvis > 0.65 m and upright) at the end AND for the whole last second
  ever_up    stood at some point, even if it fell again
  time_up    median seconds until first standing (robots that stood)
  pelvis_z   mean pelvis height at the end (m)
  pose_err   mean joint distance from the default pose at the end (rad per joint), for
             successful robots: small = easy hand-over to the walking policy
  max_speed  mean of each robot's peak joint speed (rad/s): high = violent motion
  max_body   mean of each robot's peak pelvis speed (m/s)

  python train/eval_getup.py --checkpoint runs/.../model_2999.pt
  python train/eval_getup.py --checkpoint ... --worlds 100 --seed 1
"""
import argparse
import contextlib
import csv
import dataclasses
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import sim.g1_getup as g1g  # noqa: E402
from sim.g1_getup import mdp  # noqa: E402
from sim.g1_velocity import task as v1  # noqa: E402
from mujoco_playground._src import xpu  # noqa: E402
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from mujoco_playground.robots.g1.sim import device as g1_device  # noqa: E402
from rsl_rl import runners as rsl_rl_runners  # noqa: E402

DT = v1.CONTROL_DT


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--worlds", type=int, default=50)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default="runs/eval/getup.csv")
  args = ap.parse_args()

  device = xpu.resolve_device(args.device)
  entry = env_registry.get(g1g.ENV_ID)
  env = entry.env_builder(nworld=args.worlds, device=device, play=True, episode_length_secs=args.seconds)
  env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
  agent_cfg = dataclasses.replace(entry.runner_cfg)
  agent_cfg.nworld = args.worlds
  with contextlib.redirect_stdout(io.StringIO()):  # silence model printouts
    runner = rsl_rl_runners.OnPolicyRunner(env, dataclasses.asdict(agent_cfg), device=device)
  runner.load(checkpoint.read_checkpoint(args.checkpoint), map_location=device)
  policy = runner.get_inference_policy(device=device)

  feats = {}
  tl = env.unwrapped.task_layer
  original = tl.check_for_termination
  def hook(f):
    feats.update({k: f[k].clone() for k in ("loco/base_height", "loco/projected_gravity",
                                             "robot/joint_pos", "robot/joint_vel", "getup/peak_speed")})
    return original(f)
  tl.check_for_termination = hook

  torch.manual_seed(args.seed)  # which fallen poses and headings
  env.reset()
  obs = env.get_observations()
  default_q = torch.tensor(g1_device.KNEES_BENT_JOINT_POS, dtype=torch.float32, device=device)
  n = args.worlds
  steps = int(round(args.seconds / DT)) - 1  # stop just before the timeout resets the robots
  last_second = steps - int(round(1.0 / DT))
  first_up = torch.full((n,), float("nan"), device=device)
  held = torch.ones(n, dtype=torch.bool, device=device)
  max_speed = torch.zeros(n, device=device)
  facing = None
  for step in range(steps):
    with torch.inference_mode():
      actions = policy(obs)
    obs, *_ = env.step(actions)
    if facing is None:
      facing = -feats["loco/projected_gravity"][:, 0]  # pelvis forward axis: +1 face up, -1 face down
    up = mdp.is_standing(feats) > 0
    first_up = torch.where(up & first_up.isnan(), (step + 1) * DT, first_up)
    if step >= last_second:
      held &= up
    max_speed = torch.maximum(max_speed, feats["robot/joint_vel"].abs().amax(dim=1))
  pose_err = (feats["robot/joint_pos"] - default_q).abs().mean(dim=1)
  height = feats["loco/base_height"]
  env.close()

  groups = {"back": facing > 0.5, "front": facing < -0.5, "side": facing.abs() <= 0.5,
            "all": torch.ones(n, dtype=torch.bool, device=device)}
  rows = []
  for name, g in groups.items():
    if not bool(g.any()):
      continue
    rows.append({
        "start": name, "robots": int(g.sum()),
        "success": held[g].float().mean().item(),
        "ever_up": (~first_up[g].isnan()).float().mean().item(),
        "time_up": first_up[g].nanmedian().item(),
        "pelvis_z": height[g].mean().item(),
        "pose_err": pose_err[g & held].mean().item(),
        "max_speed": max_speed[g].mean().item(),
        "max_body": feats["getup/peak_speed"][g].mean().item(),
    })
  print(f"\nenv={g1g.ENV_ID} device={device} worlds={n} seconds={args.seconds} (no assist)")
  keys = [k for k in rows[0] if k not in ("start", "robots")]
  print(f"{'start':>6} {'robots':>7} | " + " ".join(f"{k:>10}" for k in keys))
  for r in rows:
    vals = [f"{r[k]:>10.0%}" if k in ("success", "ever_up") else f"{r[k]:>10.3f}" for k in keys]
    print(f"{r['start']:>6} {r['robots']:>7} | " + " ".join(vals))
  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print("saved", args.out)


if __name__ == "__main__":
  main()
