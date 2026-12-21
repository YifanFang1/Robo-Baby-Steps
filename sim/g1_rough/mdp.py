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
  return f["loco/ramp"] * shake  # ramp is 1 unless the env was built with ramp_steps > 0


def stand_still(f: F, qvel_key: str = "robot/joint_vel") -> torch.Tensor:
  """Joint motion while the command says stand still (0 when walking)."""
  return f["loco/standing"] * torch.sum(torch.square(f[qvel_key]), dim=1)


def stand_pose(f: F, default_joint_pos: torch.Tensor, qpos_key: str = "robot/joint_pos") -> torch.Tensor:
  """Squared joint distance from the default (knees-bent, balanced) pose, only while the
  command says stand still (0 when walking)."""
  dq = f[qpos_key] - default_joint_pos.to(f[qpos_key].device)
  return f["loco/standing"] * torch.sum(torch.square(dq), dim=1)


def metric_head_rp(f: F) -> torch.Tensor:
  return f["loco/torso_ang_vel_w"][:, :2].norm(dim=1)


def metric_ramp(f: F) -> torch.Tensor:
  return f["loco/ramp"]


def metric_terrain_level(f: F) -> torch.Tensor:
  return f["loco/terrain_level"]
