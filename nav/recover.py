"""Walk, get knocked down, get up, keep walking (v1.75): two policies and a switch.

The walking policy (v1.5) drives until the robot falls; the get-up policy (v1.75) takes
over until it stands steadily; then walking resumes. Neither policy knows about the other.

The switch, per robot:
  WALK  -> GETUP  when the pelvis is below 0.35 m or tilted more than 60 degrees (the same
                  test that counts as a fall in training)
  GETUP -> WALK   when the robot has been upright, at standing height and nearly still for
                  0.5 s. Different thresholds each way, plus the hold time, so it can't
                  flicker between the two.
After a hand-over the walking policy first stands for --settle seconds, then walks again.

Test: N robots walk, all get one hard shove in a random direction, and we count who fell,
who got up, and who was still walking at the commanded speed at the end.

  python nav/recover.py                       # 20 robots, 4 m/s shove
  python nav/recover.py --shove 5 --worlds 40
  python nav/recover.py --save runs/nav/recover.npz    # also save the motion of every robot
"""
import argparse
import contextlib
import dataclasses
import io
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import sim.g1_getup  # noqa: E402,F401
import sim.g1_rough  # noqa: E402,F401
import sim.g1_velocity as g1v  # noqa: E402
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from rsl_rl import runners as rsl_rl_runners  # noqa: E402

DT = g1v.task.CONTROL_DT
START_XY = (12.0, 40.0)  # flat part of the terrain, 12 m each way (see nav/goto.py)
WALK, GETUP = 0, 1
# The walking observation is [command 3, gait clock 2, then body rotation, gravity, joint
# angles, joint speeds, last action]. The get-up observation is that second part, same order.
GETUP_OBS_START = 5


class Switch:
  """Decides, for every robot, which policy is in control."""

  def __init__(self, n: int, hold_s: float = 0.5):
    self.mode = torch.zeros(n, dtype=torch.long)
    self.steady = torch.zeros(n)  # seconds of steady standing so far
    self.since_walk = torch.full((n,), 1e9)  # seconds since the walking policy took over
    self.hold_s = hold_s

  def update(self, height, gravity_z, joint_vel, body_vel):
    fallen = (height < 0.35) | (gravity_z > -0.5)
    standing = (height > 0.68) & (gravity_z < -0.97) & (joint_vel.abs().amax(dim=1) < 1.5) & (body_vel < 0.2)
    self.steady = torch.where(standing, self.steady + DT, 0.0)
    to_getup = (self.mode == WALK) & fallen
    to_walk = (self.mode == GETUP) & (self.steady >= self.hold_s)
    self.mode = torch.where(to_getup, GETUP, torch.where(to_walk, WALK, self.mode))
    self.since_walk = torch.where(to_walk, 0.0, self.since_walk + DT)
    return to_getup, to_walk


def make_env(name: str, n: int, **kwargs):
  entry = env_registry.get(name)
  env = entry.env_builder(nworld=n, device="cpu", play=True, **kwargs)
  return entry, vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)


def load_policy(entry, env, n: int, path: str):
  cfg = dataclasses.replace(entry.runner_cfg)
  cfg.nworld = n
  with contextlib.redirect_stdout(io.StringIO()):
    runner = rsl_rl_runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device="cpu")
  runner.load(checkpoint.read_checkpoint(path), map_location="cpu")
  return runner.get_inference_policy(device="cpu")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--walk", default="policies/v15_r4_4996.pt")
  ap.add_argument("--getup", default="policies/v175_getup_r2_2999.pt")
  ap.add_argument("--worlds", type=int, default=20)
  ap.add_argument("--speed", type=float, default=0.5, help="forward command, m/s")
  ap.add_argument("--shove", type=float, default=4.0, help="sudden velocity change at --shove_at, m/s")
  ap.add_argument("--shove_at", type=float, default=3.0, help="seconds")
  ap.add_argument("--seconds", type=float, default=15.0)
  ap.add_argument("--settle", type=float, default=0.5, help="seconds of standing after each hand-over")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--save", default="", help="write joint positions and modes of every robot to this .npz")
  args = ap.parse_args()
  n = args.worlds
  torch.manual_seed(args.seed)

  # The get-up environment is only built to load its policy; the simulation is the walking one.
  entry, env = make_env("G1GetUp", 1)
  getup = load_policy(entry, env, 1, args.getup)
  env.close()
  entry, env = make_env("G1VelocityRough", n, fixed_command=[0.0, 0.0, 0.0], terrain_level=0,
                        end_on_fall=False, episode_length_secs=args.seconds + 5.0)
  walk = load_policy(entry, env, n, args.walk)

  u = env.unwrapped
  producer = u.task_layer.get_component_by_name("velocity_command")
  sim_ = u.device_layer.sim
  data = sim_.data
  root = sim_.mj_model.joint("floating_base_joint")
  fq, fv = int(root.qposadr[0]), int(root.dofadr[0])
  data.qpos[:, fq:fq + 2] = torch.tensor(START_XY, dtype=data.qpos.dtype)

  feats = {}
  original = u.task_layer.check_for_termination
  def hook(f):
    feats.update({k: f[k].clone() for k in ("loco/base_height", "loco/projected_gravity", "loco/base_lin_vel_b",
                                             "robot/joint_vel")})
    return original(f)
  u.task_layer.check_for_termination = hook

  switch = Switch(n)
  obs = env.get_observations()
  steps, shove_step = int(args.seconds / DT), int(args.shove_at / DT)
  falls = torch.zeros(n, dtype=torch.long)
  fell_at, up_at = torch.full((n,), float("nan")), torch.full((n,), float("nan"))
  end_speed, end_n = torch.zeros(n), 0
  log_q, log_mode = [], []
  for step in range(steps):
    if step == shove_step:
      angle = torch.rand(n) * 2 * math.pi
      data.qvel[:, fv:fv + 2] += (torch.stack([angle.cos(), angle.sin()], 1) * args.shove).to(data.qvel.dtype)
    walking = (switch.mode == WALK) & (switch.since_walk >= args.settle)
    producer.command[:] = 0.0
    producer.command[:, 0] = torch.where(walking, args.speed, 0.0)
    with torch.no_grad():
      a_walk = walk(obs)
      a_getup = getup({"policy": obs["policy"][:, GETUP_OBS_START:]})
      action = torch.where((switch.mode == GETUP).unsqueeze(1), a_getup, a_walk)
      obs, *_ = env.step(action)
    to_getup, to_walk = switch.update(feats["loco/base_height"], feats["loco/projected_gravity"][:, 2],
                                      feats["robot/joint_vel"], feats["loco/base_lin_vel_b"].norm(dim=1))
    now = (step + 1) * DT
    falls += to_getup.long()
    fell_at = torch.where(to_getup & fell_at.isnan(), now, fell_at)
    up_at = torch.where(to_walk, now, up_at)
    if step >= steps - int(2.0 / DT):
      end_speed += feats["loco/base_lin_vel_b"][:, 0]
      end_n += 1
    log_q.append(data.qpos.float().numpy().copy())
    log_mode.append(switch.mode.numpy().copy())
  env.close()

  fell = falls > 0
  back = fell & (switch.mode == WALK)
  speed = end_speed / end_n
  ok = (switch.mode == WALK) & ((speed - args.speed).abs() < max(0.1, 0.3 * abs(args.speed)))
  print(f"\nwalk={args.walk} getup={args.getup}\n{n} robots at {args.speed} m/s, one {args.shove} m/s shove")
  print(f"knocked down:            {int(fell.sum())}/{n}")
  if bool(fell.any()):
    print(f"back on their feet:      {int(back.sum())}/{int(fell.sum())}")
    print(f"walking again at speed:  {int((ok & fell).sum())}/{int(fell.sum())}")
    print(f"fall to hand-back:       median {(up_at - fell_at)[back].nanmedian():.2f} s")
    print(f"fell more than once:     {int((falls > 1).sum())}")
  print(f"walking at the end, all: {int(ok.sum())}/{n} (mean forward speed {speed.mean():.2f} m/s)")
  if args.save:
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    np.savez_compressed(args.save, qpos=np.array(log_q), mode=np.array(log_mode), dt=DT)
    print("saved", args.save)


if __name__ == "__main__":
  main()
