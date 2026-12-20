"""Evaluate a G1VelocityWalk policy on a fixed grid of commands.

For each command, runs N parallel robots for one episode in play mode (no
observation noise, no random pushes, fixed command) and reports:
  success   fraction of robots that never triggered a fall termination
  lin_err   mean |commanded - actual| base xy velocity (m/s), after 1 s warm-up
  yaw_err   mean |commanded - actual| yaw rate (rad/s), after 1 s warm-up
  head_rp   mean torso (head) roll/pitch angular speed (rad/s): nodding and rocking
  head_yaw  mean torso yaw rate beyond the commanded turn (rad/s): side-to-side head shake
  steps_per_s, stride_m   step frequency and distance per step (stride_m is
            meaningless for the standing and turn-in-place commands)
Optional: a single shove of --push m/s at the episode midpoint in a random
horizontal direction, to measure push recovery.
--impl cpp runs classic MuJoCo C instead of MuJoCo Warp (sim-to-sim check).

  python train/eval_velocity.py --checkpoint runs/kaggle_vel_v1/runs/vel_v1/model_1499.pt
  python train/eval_velocity.py --checkpoint ... --impl cpp
  python train/eval_velocity.py --checkpoint ... --push 1.0
"""
import argparse
import contextlib
import csv
import io
import json
import re
import dataclasses
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import sim.g1_velocity as g1v  # noqa: E402
import sim.g1_rough  # noqa: E402,F401  (registers G1VelocityRough)
from mujoco_playground._src import xpu  # noqa: E402
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from rsl_rl import runners as rsl_rl_runners  # noqa: E402

DT = g1v.task.CONTROL_DT
COMMANDS = [  # vx, vy, yaw_rate
    (0.0, 0.0, 0.0),
    (0.25, 0.0, 0.0),
    (0.5, 0.0, 0.0),
    (0.75, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (-0.5, 0.0, 0.0),
    (0.0, 0.3, 0.0),
    (0.0, -0.3, 0.0),
    (0.0, 0.0, 0.5),
    (0.5, 0.0, -0.5),
]


def run_command(args, entry, cmd, device):
    nworld = 1 if args.impl == "cpp" else args.worlds
    env = entry.env_builder(nworld=nworld, device=device, impl=args.impl, play=True,
                            fixed_command=list(cmd), episode_length_secs=args.seconds,
                            **json.loads(args.env_kwargs))
    env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
    agent_cfg = dataclasses.replace(entry.runner_cfg) if dataclasses.is_dataclass(entry.runner_cfg) else entry.runner_cfg
    agent_cfg.nworld = nworld
    with contextlib.redirect_stdout(io.StringIO()):  # silence model printouts
      runner = rsl_rl_runners.OnPolicyRunner(env, dataclasses.asdict(agent_cfg), device=device)
    runner.load(checkpoint.read_checkpoint(args.checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)

    feats = {}
    tl = env.unwrapped.task_layer
    original = tl.check_for_termination
    def hook(f):
        feats["lin"] = f["loco/base_lin_vel_b"][:, :2].clone()
        feats["yaw"] = f["loco/base_ang_vel_b"][:, 2].clone()
        feats["touchdowns"] = f["loco/feet_first_contact"].sum(dim=1).clone()
        return original(f)
    tl.check_for_termination = hook

    sim_ = env.unwrapped.device_layer.sim
    fv = int(sim_.mj_model.joint("floating_base_joint").dofadr[0])
    torso = int(sim_.mj_model.body("torso_link").id)  # the head/cameras are fixed to the torso
    cmd_t = torch.tensor(cmd, dtype=torch.float32, device=device)
    n_steps = int(round(args.seconds / DT))
    alive = torch.ones(nworld, dtype=torch.bool, device=device)
    lin_err_sum = torch.zeros(nworld, device=device)
    yaw_err_sum = torch.zeros(nworld, device=device)
    counted = torch.zeros(nworld, device=device)
    head_rp_sum = torch.zeros(nworld, device=device)   # torso roll/pitch rate (nodding, rocking)
    head_yaw_sum = torch.zeros(nworld, device=device)  # torso yaw rate beyond the commanded turn
    speed_sum = torch.zeros(nworld, device=device)
    touchdowns = torch.zeros(nworld, device=device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    # classic MuJoCo C runs one world at a time, so run episodes back to back
    episodes = args.worlds if args.impl == "cpp" else 1
    alive_all = []
    for ep in range(episodes):
      if ep > 0:
        env.reset()
        alive = torch.ones(nworld, dtype=torch.bool, device=device)
      obs = env.get_observations()
      for step in range(n_steps - 1):
          if args.push > 0 and step == n_steps // 2:
              angle = torch.rand(nworld, generator=gen) * 2 * math.pi
              delta = torch.stack([torch.cos(angle), torch.sin(angle)], 1).to(device) * args.push
              qvel = sim_.data.qvel
              qvel[:, fv:fv + 2] = qvel[:, fv:fv + 2] + delta.to(qvel.dtype)
          with torch.inference_mode():
              actions = policy(obs)
          obs, _, dones, extras = env.step(actions)
          timeouts = extras.get("time_outs", torch.zeros_like(dones)).bool()
          fell = dones.bool() & ~timeouts
          if step * DT >= 1.0:
              live = alive & ~fell
              lin_err_sum += torch.where(live, (feats["lin"] - cmd_t[:2]).norm(dim=1), 0.0)
              yaw_err_sum += torch.where(live, (feats["yaw"] - cmd_t[2]).abs(), 0.0)
              counted += live.float()
              w = sim_.data.cvel[:, torso, :3].float()  # world-frame angular velocity
              head_rp_sum += torch.where(live, w[:, :2].norm(dim=1), 0.0)
              head_yaw_sum += torch.where(live, (w[:, 2] - cmd_t[2]).abs(), 0.0)
              speed_sum += torch.where(live, feats["lin"].norm(dim=1), 0.0)
              touchdowns += torch.where(live, feats["touchdowns"], 0.0)
          alive &= ~fell
      alive_all.append(alive.clone())
    env.close()
    c = counted.clamp(min=1)
    # "tracked": stayed up AND moved as commanded (mean error within 30% of the command,
    # at least 0.1). "success" alone only means "didn't fall": a robot that ignores the
    # command and stands still scores 100% there (first v1.5 run, 2026-12-20).
    ok = ((lin_err_sum / c) <= max(0.1, 0.3 * math.hypot(cmd[0], cmd[1]))) & \
         ((yaw_err_sum / c) <= max(0.1, 0.3 * abs(cmd[2])))
    steps = touchdowns / (c * DT)
    return {
        "vx": cmd[0], "vy": cmd[1], "yaw": cmd[2],
        "success": torch.cat(alive_all).float().mean().item(),
        "tracked": torch.cat([a & ok for a in alive_all]).float().mean().item(),
        "lin_err": (lin_err_sum / c).mean().item(),
        "yaw_err": (yaw_err_sum / c).mean().item(),
        "head_rp": (head_rp_sum / c).mean().item(),
        "head_yaw": (head_yaw_sum / c).mean().item(),
        "steps_per_s": steps.mean().item(),
        # stride = speed / step rate; undefined (nan) when the robot takes no steps
        "stride_m": torch.where(steps > 0.1, (speed_sum / c) / steps.clamp(min=1e-6),
                                torch.full_like(steps, float("nan"))).nanmean().item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--env", default=g1v.ENV_ID, help="G1VelocityWalk (v1) or G1VelocityRough (v1.5)")
    ap.add_argument("--env_kwargs", default="{}", help='extra env options as JSON, e.g. {"terrain_level": 5}')
    ap.add_argument("--impl", default="warp", choices=["warp", "cpp"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--push", type=float, default=0.0, help="shove size in m/s at the episode midpoint (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = xpu.resolve_device(args.device)
    entry = env_registry.get(args.env)
    rows = [run_command(args, entry, cmd, device) for cmd in COMMANDS]

    print(f"\nenv={args.env} {args.env_kwargs} impl={args.impl} device={device} worlds={args.worlds} "
          f"seconds={args.seconds} push={args.push}")
    keys = ("success", "tracked", "lin_err", "yaw_err", "head_rp", "head_yaw", "steps_per_s", "stride_m")
    print(f"{'vx':>6} {'vy':>6} {'yaw':>6} | " + " ".join(f"{k:>11}" for k in keys))
    for r in rows:
        vals = [f"{r[k]:>11.0%}" if k in ("success", "tracked") else f"{r[k]:>11.3f}" for k in keys]
        print(f"{r['vx']:>6.2f} {r['vy']:>6.2f} {r['yaw']:>6.2f} | " + " ".join(vals))
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    print(f"{'mean':>20} | " + " ".join(f"{mean[k]:>11.0%}" if k in ("success", "tracked") else f"{mean[k]:>11.3f}" for k in keys))

    extra = re.sub(r"[^A-Za-z0-9]+", "-", args.env_kwargs).strip("-")
    tag = "" if args.env == g1v.ENV_ID else f"{args.env}_{extra}_" if extra else f"{args.env}_"
    out = args.out or f"runs/eval/velocity_{tag}{args.impl}_push{args.push}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
