"""Rewards, terminations and metrics for the G1 velocity-command task.

Every function takes the task feature dict `f` and returns one value per world.
Reward weights live in task.py.
"""

from collections.abc import Mapping

from reaf.simulation.torch import termination_checker
import torch

_TERMINATE = termination_checker.TerminationResult.TERMINATE
_DO_NOT_TERMINATE = termination_checker.TerminationResult.DO_NOT_TERMINATE

F = Mapping[str, torch.Tensor]


# ---- command tracking (positive) ----

def track_lin_vel_xy(f: F, std: float) -> torch.Tensor:
  err = torch.sum(torch.square(f["cmd/velocity"][:, :2] - f["loco/base_lin_vel_b"][:, :2]), dim=1)
  return torch.exp(-err / std**2)


def track_ang_vel_z(f: F, std: float) -> torch.Tensor:
  err = torch.square(f["cmd/velocity"][:, 2] - f["loco/base_ang_vel_b"][:, 2])
  return torch.exp(-err / std**2)


def alive(f: F) -> torch.Tensor:
  return torch.ones_like(f["loco/base_height"])


# ---- gait (shapes the stepping pattern) ----

def gait_contact(f: F, stance_ratio: float) -> torch.Tensor:
  """Number of feet whose contact matches the gait clock (0, 1 or 2)."""
  stance = f["loco/leg_phase"] < stance_ratio
  contact = f["loco/feet_contact"] > 0
  return (~(stance ^ contact)).float().sum(dim=1)


def feet_swing_height(f: F, target: float, rest_height: float) -> torch.Tensor:
  """Squared error from the target clearance for feet in the air."""
  clearance = f["loco/feet_height"] - rest_height
  swing = f["loco/feet_contact"] <= 0
  return torch.sum(torch.square(clearance - target) * swing, dim=1)


def feet_slip(f: F) -> torch.Tensor:
  """Squared foot velocity while the foot is on the ground."""
  v2 = torch.sum(torch.square(f["loco/feet_vel_w"]), dim=-1)
  return torch.sum(v2 * f["loco/feet_contact"], dim=1)


# ---- stability and regularization (negative weights) ----

def lin_vel_z_l2(f: F) -> torch.Tensor:
  return torch.square(f["loco/base_lin_vel_b"][:, 2])


def ang_vel_xy_l2(f: F) -> torch.Tensor:
  return torch.sum(torch.square(f["loco/base_ang_vel_b"][:, :2]), dim=1)


def flat_orientation_l2(f: F) -> torch.Tensor:
  return torch.sum(torch.square(f["loco/projected_gravity"][:, :2]), dim=1)


def base_height_l2(f: F, target: float) -> torch.Tensor:
  return torch.square(f["loco/base_height"] - target)


def joint_deviation_l2(f: F, default_joint_pos: torch.Tensor, joint_indexes: list[int],
                       qpos_key: str = "robot/joint_pos") -> torch.Tensor:
  q = f[qpos_key][:, joint_indexes]
  d = default_joint_pos.to(device=q.device, dtype=q.dtype)[joint_indexes]
  return torch.sum(torch.square(q - d), dim=1)


# ---- observations ----

def obs_joint_pos_rel(f: F, default_joint_pos: torch.Tensor, qpos_key: str = "robot/joint_pos") -> torch.Tensor:
  q = f[qpos_key]
  return q - default_joint_pos.to(device=q.device, dtype=q.dtype)


def obs_base_height(f: F) -> torch.Tensor:
  return f["loco/base_height"].unsqueeze(1)


# ---- terminations ----

def _term(cond: torch.Tensor) -> torch.Tensor:
  return torch.where(cond, _TERMINATE, _DO_NOT_TERMINATE)


def term_base_too_low(f: F, min_height: float) -> torch.Tensor:
  return _term(f["loco/base_height"] < min_height)


def term_bad_orientation(f: F, max_tilt_cos: float) -> torch.Tensor:
  """Terminate when the pelvis tilts too far (gravity z in body frame above -cos)."""
  return _term(f["loco/projected_gravity"][:, 2] > -max_tilt_cos)


# ---- metrics ----

def metric_lin_vel_error(f: F) -> torch.Tensor:
  return torch.norm(f["cmd/velocity"][:, :2] - f["loco/base_lin_vel_b"][:, :2], dim=1)


def metric_ang_vel_error(f: F) -> torch.Tensor:
  return torch.abs(f["cmd/velocity"][:, 2] - f["loco/base_ang_vel_b"][:, 2])
