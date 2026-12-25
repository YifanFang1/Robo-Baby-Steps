"""N1 harness: run the trained locomotion policy, steered by a goal-reaching controller.

The robot starts standing on flat ground (terrain level 0). It is given a sequence of goal
points relative to its start position, one after another; for each goal the harness
records whether it got within --tolerance metres, how long that took, the path length
compared with the straight-line distance, and falls. It saves a top-down plot of the path.

  python nav/goto.py --controller forward --goals "3,0"
  python nav/goto.py --controller mine --goals "3,0;3,3;0,3;0,0"
  python nav/goto.py --controller mine --random 8 --seed 1
"""
import argparse
import contextlib
import dataclasses
import io
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import sim.g1_velocity as g1v  # noqa: E402
import sim.g1_rough  # noqa: E402,F401
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from rsl_rl import runners as rsl_rl_runners  # noqa: E402

from nav import controllers  # noqa: E402

DT = g1v.task.CONTROL_DT
# Start on the terrain's flat part (its 16 m border plus the first row of tiles), with 12 m
# of flat ground in front and behind. The default spawn tile is only flat for 4 m ahead.
START_XY = (12.0, 40.0)
LIMITS = {k: v for k, v in g1v.task.COMMAND_RANGES.items()}  # vx, vy, wz training ranges


def parse_goals(text: str) -> list[tuple[float, float]]:
  return [tuple(float(v) for v in p.split(",")) for p in text.split(";") if p.strip()]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", default="policies/v15_r4_4996.pt")
  ap.add_argument("--env", default="G1VelocityRough")
  ap.add_argument("--controller", default="forward", choices=sorted(controllers.CONTROLLERS))
  ap.add_argument("--goals", default="3,0", help='goal points relative to the start, "x,y;x,y;..."')
  ap.add_argument("--random", type=int, default=0, help="instead of --goals: N random goals 1.5-5 m away")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--tolerance", type=float, default=0.3, help="metres; 'reached' when this close")
  ap.add_argument("--timeout", type=float, default=30.0, help="seconds allowed per goal")
  ap.add_argument("--settle", type=float, default=2.0, help="seconds watched after reaching a goal")
  ap.add_argument("--plot", default="runs/nav/goto.png")
  args = ap.parse_args()

  if args.random:
    rng = random.Random(args.seed)
    goals, (px, py) = [], (0.0, 0.0)
    for _ in range(args.random):
      d, a = rng.uniform(1.5, 5.0), rng.uniform(-math.pi, math.pi)
      px, py = max(-6.0, min(6.0, px + d * math.cos(a))), max(-6.0, min(6.0, py + d * math.sin(a)))
      goals.append((px, py))
  else:
    goals = parse_goals(args.goals)

  per_goal_s = args.timeout + args.settle
  entry = env_registry.get(args.env)
  env = entry.env_builder(nworld=1, device="cpu", play=True, fixed_command=[0.0, 0.0, 0.0],
                          terrain_level=0, episode_length_secs=per_goal_s * len(goals) + 5.0)
  env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
  cfg = entry.runner_cfg
  cfg = dataclasses.replace(cfg) if dataclasses.is_dataclass(cfg) else cfg
  cfg.nworld = 1
  with contextlib.redirect_stdout(io.StringIO()):
    runner = rsl_rl_runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device="cpu")
  runner.load(checkpoint.read_checkpoint(args.checkpoint), map_location="cpu")
  policy = runner.get_inference_policy(device="cpu")

  u = env.unwrapped
  producer = u.task_layer.get_component_by_name("velocity_command")
  data = u.device_layer.sim.data
  fq = int(u.device_layer.sim.mj_model.joint("floating_base_joint").qposadr[0])

  data.qpos[0, fq:fq + 2] = torch.tensor(START_XY, dtype=data.qpos.dtype)

  def pose():
    q = data.qpos[0]
    x, y = float(q[fq]), float(q[fq + 1])
    w, qx, qy, qz = (float(v) for v in q[fq + 3:fq + 7])
    yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return x, y, yaw

  ctrl = controllers.CONTROLLERS[args.controller]()
  obs = env.get_observations()
  x0, y0, _ = pose()
  print(f"controller={args.controller} checkpoint={args.checkpoint} start=({x0:.2f}, {y0:.2f})")
  print(f"{'goal':>14} {'dist_m':>7} {'reached':>8} {'time_s':>7} {'path/straight':>14} "
        f"{'final_err_m':>12} {'drift_after_m':>14} {'fell':>5}")

  trail, results = [], []
  for gxr, gyr in goals:
    gx, gy = x0 + gxr, y0 + gyr
    ctrl.reset()
    sx, sy, _ = pose()
    straight = math.hypot(gx - sx, gy - sy)
    path, reached_t, reach_xy, fell = 0.0, None, None, False
    px, py = sx, sy
    for step in range(int(per_goal_s / DT)):
      x, y, yaw = pose()
      vx, vy, wz = ctrl.step(x, y, yaw, gx, gy, DT)
      vx = max(LIMITS["vx"][0], min(LIMITS["vx"][1], vx))
      vy = max(LIMITS["vy"][0], min(LIMITS["vy"][1], vy))
      wz = max(LIMITS["wz"][0], min(LIMITS["wz"][1], wz))
      producer.command[0] = torch.tensor([vx, vy, wz], dtype=producer.command.dtype)
      with torch.inference_mode():
        a = policy(obs)
      obs, _, dones, extras = env.step(a)
      if bool(dones[0]) and not bool(extras.get("time_outs", torch.zeros_like(dones))[0]):
        fell = True
        break
      x, y, _ = pose()
      if reached_t is None:  # path efficiency counts the trip to the goal, not the settle period
        path += math.hypot(x - px, y - py)
      px, py = x, y
      trail.append((x - x0, y - y0))
      if reached_t is None and math.hypot(gx - x, gy - y) < args.tolerance:
        reached_t, reach_xy = (step + 1) * DT, (x, y)
      if reached_t is not None and (step + 1) * DT >= reached_t + args.settle:
        break
      if reached_t is None and (step + 1) * DT >= args.timeout:
        break
    x, y, _ = pose()
    err = math.hypot(gx - x, gy - y)
    drift = math.hypot(x - reach_xy[0], y - reach_xy[1]) if reach_xy else float("nan")
    ratio = path / max(straight, 1e-6)
    results.append((reached_t is not None, reached_t, ratio, err, fell))
    print(f"{f'({gxr:.1f},{gyr:.1f})':>14} {straight:>7.2f} {str(reached_t is not None):>8} "
          f"{reached_t if reached_t else float('nan'):>7.2f} {ratio:>14.2f} {err:>12.2f} {drift:>14.2f} {str(fell):>5}")
    if fell:
      print("  robot fell; the episode reset, so the remaining goals are skipped")
      break
  env.close()

  ok = [r for r in results if r[0]]
  print(f"\nreached {len(ok)}/{len(goals)} goals"
        + (f" | mean time {sum(r[1] for r in ok) / len(ok):.1f} s | mean path/straight "
           f"{sum(r[2] for r in ok) / len(ok):.2f}" if ok else ""))

  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    if trail:
      ax.plot([p[0] for p in trail], [p[1] for p in trail], lw=1.2, label="robot path")
    ax.scatter([g[0] for g in goals], [g[1] for g in goals], marker="x", s=60, color="C3", label="goals")
    for i, g in enumerate(goals):
      ax.add_patch(plt.Circle(g, args.tolerance, fill=False, ls="--", color="C3", lw=0.8))
      ax.annotate(str(i + 1), g, textcoords="offset points", xytext=(6, 6))
    ax.scatter([0], [0], marker="o", color="k", label="start")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"N1 goal reaching: controller '{args.controller}'")
    ax.legend(loc="best")
    fig.savefig(args.plot, dpi=120, bbox_inches="tight")
    print("plot saved to", args.plot)
  except Exception as e:  # plotting is optional
    print("plot skipped:", e)


if __name__ == "__main__":
  main()
