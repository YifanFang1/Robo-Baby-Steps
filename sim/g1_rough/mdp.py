"""New reward terms for v1.5. Everything from v1 is reused from sim.g1_velocity.mdp."""

from collections.abc import Mapping

import torch

F = Mapping[str, torch.Tensor]


def head_stability(f: F) -> torch.Tensor:
  """Torso (head) rotation: nodding/rocking, plus twisting beyond the commanded turn.

  The G1 head and cameras are rigid on the torso, so this is camera shake.
  """
  w = f["loco/torso_ang_vel_w"]
  shake = torch.sum(torch.square(w[:, :2]), dim=1) + torch.square(w[:, 2] - f["cmd/velocity"][:, 2])
  # ramp is 1 unless the env was built with ramp_steps > 0; recent_shove is 1 for ~1 s
  # after a shove only when shove easing is on (otherwise always 0)
  return f["loco/ramp"] * (1.0 - f["loco/recent_shove"]) * shake


def stand_still(f: F, qvel_key: str = "robot/joint_vel") -> torch.Tensor:
  """Joint motion while the command says stand still (0 when walking)."""
  return f["loco/standing"] * torch.sum(torch.square(f[qvel_key]), dim=1)


def stand_pose(f: F, default_joint_pos: torch.Tensor, qpos_key: str = "robot/joint_pos") -> torch.Tensor:
  """Squared joint distance from the default (knees-bent, balanced) pose, only while the
  command says stand still (0 when walking)."""
  dq = f[qpos_key] - default_joint_pos.to(f[qpos_key].device)
  return f["loco/standing"] * torch.sum(torch.square(dq), dim=1)


def fell(f: F, min_height: float = 0.35, max_tilt_cos: float = 0.5) -> torch.Tensor:
  """1 on the step a fall termination fires (same tests as the terminations), else 0.
  With a negative weight this makes falling cost something, instead of just ending the
  rewards, so a robot never gains by giving up."""
  low = f["loco/base_height"] < min_height
  tipped = f["loco/projected_gravity"][:, 2] > -max_tilt_cos
  return (low | tipped).float()


def stand_calm(f: F, sigma: float = 100.0, qvel_key: str = "robot/joint_vel") -> torch.Tensor:
  """Positive reward for keeping the joints still while told to stand (1 = perfectly still).

  sigma sets how fast the reward fades: a wobbling standing robot has a summed squared
  joint speed of ~50-250, so sigma=100 still gives a usable signal from there (0.1-0.6)
  instead of ~0 (sigma=4 gave exactly 0 in the first check, 2026-12-21)."""
  return f["loco/standing"] * torch.exp(-torch.sum(torch.square(f[qvel_key]), dim=1) / sigma)


def stand_pose_reward(f: F, default_joint_pos: torch.Tensor, sigma: float = 1.0,
                      qpos_key: str = "robot/joint_pos") -> torch.Tensor:
  """Positive reward for holding the default knees-bent pose while told to stand."""
  dq = f[qpos_key] - default_joint_pos.to(f[qpos_key].device)
  return f["loco/standing"] * torch.exp(-torch.sum(torch.square(dq), dim=1) / sigma)


def feet_air_time(f: F, target: float = 0.4, max_air: float = 0.8) -> torch.Tensor:
  """Step-length reward (the legged_gym "feet_air_time" term, adapted).

  On the step a foot touches down, adds (time it was in the air - target): a 0.1 s shuffle
  scores -0.3, a proper 0.45 s swing +0.05. Air time is capped at max_air so long hops
  aren't rewarded. Only while the command asks to move (0 when told to stand still).
  target 0.4 s matches the step clock's swing phase (45% of a 0.9-1.2 s cycle).
  """
  air = torch.clamp(f["loco/feet_last_air_time"], max=max_air)
  per_foot = (air - target) * f["loco/feet_first_contact"]
  return (1.0 - f["loco/standing"]) * per_foot.sum(dim=1)


def metric_head_rp(f: F) -> torch.Tensor:
  return f["loco/torso_ang_vel_w"][:, :2].norm(dim=1)


def metric_ramp(f: F) -> torch.Tensor:
  return f["loco/ramp"]


def metric_terrain_level(f: F) -> torch.Tensor:
  return f["loco/terrain_level"]
