"""Make the pool of half-up starting poses for G1GetUp's easy starts (run once).

Two kinds, half each:
  - squats, from nearly standing down to a deep crouch, feet flat, balanced over the feet
  - half-kneels: one foot flat in front, the other knee on the ground (left or right)
Small random joint offsets are added. Each pose is placed so its lowest point touches the
floor. The poses are not required to stay up by themselves: the policy has to balance.

  python sim/g1_getup/easy_poses.py     # 1000 poses -> sim/g1_getup/easy_poses.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco_playground.robots.g1.sim import device as g1_device  # noqa: E402
from mujoco_playground.robots.g1.sim import scene as g1_scene  # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "easy_poses.npz")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--n", type=int, default=1000)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default=DEFAULT_OUT)
  args = ap.parse_args()

  m = g1_scene.g1_scene_spec().compile()
  d = mujoco.MjData(m)
  names = list(g1_device.JOINT_NAMES)
  j = {n: i for i, n in enumerate(names)}
  fq = int(m.joint("floating_base_joint").qposadr[0])
  q_adr = np.array([int(m.joint(n).qposadr[0]) for n in names])
  lo = np.array([m.joint(n).range[0] for n in names]) + 0.02
  hi = np.array([m.joint(n).range[1] for n in names]) - 0.02
  floor = m.geom("terrain").id
  geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and g != floor]
  feet = [m.body(b).id for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
  default = np.array(g1_device.KNEES_BENT_JOINT_POS)
  rng = np.random.default_rng(args.seed)
  seg = np.zeros(6)

  def pose(q, pitch):
    """Set joints and body pitch; return the drop needed to touch the floor."""
    d.qpos[:] = 0
    d.qpos[q_adr] = q
    d.qpos[fq:fq + 3] = [0, 0, 1.0]
    d.qpos[fq + 3:fq + 7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    mujoco.mj_forward(m, d)
    return min(mujoco.mj_geomDistance(m, d, g, floor, 2.0, seg) for g in geoms)

  root_pos, root_quat, joint_pos = [], [], []
  for i in range(args.n):
    q = default.copy()
    pitch = 0.0
    if i % 2 == 0:  # squat
      knee = rng.uniform(0.3, 1.9)
      ankle = -min(knee / 2, 0.8)
      for s in ("left", "right"):
        q[j[f"{s}_knee_joint"]], q[j[f"{s}_ankle_pitch_joint"]] = knee, ankle
      best = None
      for lean in np.linspace(0.0, 1.0, 21):  # lean forward until balanced over the feet
        for s in ("left", "right"):
          q[j[f"{s}_hip_pitch_joint"]] = -(knee + ankle) - lean
        pose(q, lean)
        off = abs(d.subtree_com[1][0] - (np.mean([d.xpos[b][0] for b in feet]) + 0.035))
        if best is None or off < best[0]:
          best = (off, lean, q.copy())
      _, pitch, q = best
    else:  # half-kneel
      front, back = ("left", "right") if rng.random() < 0.5 else ("right", "left")
      thigh = rng.uniform(1.2, 1.6)
      q[j[f"{front}_hip_pitch_joint"]], q[j[f"{front}_knee_joint"]] = -thigh, thigh
      q[j[f"{front}_ankle_pitch_joint"]] = 0.0
      q[j[f"{back}_hip_pitch_joint"]] = rng.uniform(-0.1, 0.2)
      q[j[f"{back}_knee_joint"]], q[j[f"{back}_ankle_pitch_joint"]] = rng.uniform(1.6, 1.9), 0.4
    q = np.clip(q + rng.uniform(-0.05, 0.05, len(q)), lo, hi)
    drop = pose(q, pitch)
    root_pos.append([0.0, 0.0, 1.0 - drop + 0.003])
    root_quat.append(d.qpos[fq + 3:fq + 7].copy())
    joint_pos.append(q)

  np.savez(args.out, root_pos=np.array(root_pos, np.float32), root_quat=np.array(root_quat, np.float32),
           joint_pos=np.array(joint_pos, np.float32), joint_names=np.array(names), seed=args.seed)
  z = np.array(root_pos)[:, 2]
  print(f"saved {args.n} poses -> {args.out}")
  print(f"pelvis height: squats {z[::2].min():.2f}-{z[::2].max():.2f} m, half-kneels {z[1::2].min():.2f}-{z[1::2].max():.2f} m")


if __name__ == "__main__":
  main()
