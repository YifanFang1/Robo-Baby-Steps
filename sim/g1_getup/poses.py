"""Make the pool of fallen poses that G1GetUp episodes start from (run once).

Drops the G1 from 1.2 m in a uniformly random orientation, with its PD joints holding a
random target pose, lets it land and settle for 3 s, and keeps the final pose if the robot
is down and still. Plain MuJoCo on the CPU, one robot at a time (about a minute for 1000).
The robot sits at x = y = 0 on flat ground in every saved pose; the resetter adds a random
heading.

  python sim/g1_getup/poses.py                       # 1000 poses -> sim/g1_getup/fallen_poses.npz
  python sim/g1_getup/poses.py --n 200 --seed 1 --out /tmp/test.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco_playground.robots.g1.sim import device as g1_device  # noqa: E402
from mujoco_playground.robots.g1.sim import scene as g1_scene  # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fallen_poses.npz")


def random_quat(rng: np.random.Generator) -> np.ndarray:
  q = rng.normal(size=4)  # normalized 4D Gaussian = uniform over all orientations
  return q / np.linalg.norm(q)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--n", type=int, default=1000)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--settle_s", type=float, default=3.0)
  ap.add_argument("--max_pelvis_z", type=float, default=0.5, help="keep only poses this low (really fallen)")
  ap.add_argument("--out", default=DEFAULT_OUT)
  args = ap.parse_args()

  m = g1_scene.g1_scene_spec().compile()
  d = mujoco.MjData(m)
  root = m.joint("floating_base_joint")
  fq = int(root.qposadr[0])
  names = g1_device.JOINT_NAMES
  q_adr = np.array([int(m.joint(j).qposadr[0]) for j in names])
  act = np.array([int(m.actuator(j).id) for j in names])
  lo = np.array([m.joint(j).range[0] for j in names])
  hi = np.array([m.joint(j).range[1] for j in names])
  default = np.array(g1_device.KNEES_BENT_JOINT_POS)
  rng = np.random.default_rng(args.seed)
  steps = int(args.settle_s / m.opt.timestep)

  root_pos, root_quat, joint_pos = [], [], []
  tries = 0
  while len(root_pos) < args.n:
    tries += 1
    mujoco.mj_resetData(m, d)
    # Random target pose: somewhere between the default pose and a uniform draw inside
    # the joint limits, so limbs end up anywhere from tucked to splayed.
    blend = rng.uniform(0.0, 0.6)
    target = np.clip(default + blend * (rng.uniform(lo, hi) - default), lo, hi)
    d.qpos[q_adr] = target
    d.qpos[fq:fq + 3] = [0.0, 0.0, 1.2]
    d.qpos[fq + 3:fq + 7] = random_quat(rng)
    d.ctrl[act] = target
    for _ in range(steps):
      mujoco.mj_step(m, d)
    z = d.qpos[fq + 2]
    if not np.isfinite(d.qpos).all() or z > args.max_pelvis_z or np.abs(d.qvel).max() > 0.5:
      continue  # landed upright, still moving, or blew up: skip
    root_pos.append([0.0, 0.0, z + 0.005])  # tiny lift so nothing starts inside the floor
    root_quat.append(d.qpos[fq + 3:fq + 7].copy())
    joint_pos.append(d.qpos[q_adr].copy())

  np.savez(args.out, root_pos=np.array(root_pos, np.float32), root_quat=np.array(root_quat, np.float32),
           joint_pos=np.array(joint_pos, np.float32), joint_names=np.array(names), seed=args.seed)
  zs = np.array(root_pos)[:, 2]
  w, x, y, zq = np.array(root_quat).T
  facing = 2 * (x * zq - w * y)  # world-z of the pelvis forward axis: +1 face up, -1 face down
  print(f"saved {len(root_pos)} poses ({tries} drops) -> {args.out}")
  print(f"pelvis height: min {zs.min():.2f} median {np.median(zs):.2f} max {zs.max():.2f} m")
  print(f"on its back {np.mean(facing > 0.5):.0%}, front {np.mean(facing < -0.5):.0%}, "
        f"side or other {np.mean(np.abs(facing) <= 0.5):.0%}")


if __name__ == "__main__":
  main()
