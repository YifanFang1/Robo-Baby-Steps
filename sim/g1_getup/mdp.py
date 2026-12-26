"""Reward terms for G1GetUp (v1.75). Regularizers and penalties are reused from v1 /
Playground (see task.py); the three task rewards are below.

Features you can read from `f` (one value per world unless noted):
  f["getup/head_height"]       head height above the floor, m (1.23 standing, ~0.1-0.3 lying)
  f["loco/base_height"]        pelvis height, m (0.76 in the default knees-bent pose)
  f["loco/projected_gravity"]  (n, 3) gravity in the pelvis frame; [:, 2] is -1 upright,
                               0 lying on back/front/side, +1 upside down
  f["robot/joint_pos"]         (n, 29) joint angles, rad
  f["robot/joint_vel"]         (n, 29) joint speeds, rad/s
  f["loco/feet_contact"]       (n, 2) 1 if that foot touches the ground
Each function returns a tensor of shape (n,). The weight (sign and size) lives in task.py,
so return a positive "how good" number here; 0..1 keeps the weights easy to compare.
"""

from collections.abc import Mapping

import torch

F = Mapping[str, torch.Tensor]

STAND_HEAD_HEIGHT = 1.23  # head height in the default standing pose, m
STAND_PELVIS_HEIGHT = 0.65  # pelvis above this (and upright) counts as standing
UPRIGHT_COS = 0.9  # pelvis tilt within ~25 degrees of vertical counts as upright


def is_standing(f: F) -> torch.Tensor:
  """1.0 where the robot is up (pelvis high and upright), else 0.0. Same test the
  assist curriculum uses to count a success."""
  high = f["loco/base_height"] > STAND_PELVIS_HEIGHT
  upright = f["loco/projected_gravity"][:, 2] < -UPRIGHT_COS
  return (high & upright).float()


# ---- task rewards ----

def head_height(f: F) -> torch.Tensor:
  """Reward for getting the head up: 0 lying down, 1 at full standing height.

  The main "progress" signal. Things to decide:
    - shape: linear in height (every cm counts the same) vs. a curve that pays more near
      the top (pushes the last part of standing up, which is the hardest)
    - clamp it so going higher than standing (jumping) earns nothing extra
  """
  # Linear, so the first push off the floor pays as much per cm as the last.
  return torch.clamp(f["getup/head_height"] / STAND_HEAD_HEIGHT, 0.0, 1.0)


def upright(f: F) -> torch.Tensor:
  """Reward for an upright pelvis: 0 lying or upside down, 1 perfectly vertical.

  Hint: projected_gravity[:, 2] goes -1 (upright) .. +1 (upside down). Turn that into
  0..1. Decide whether lying flat (0) should earn anything at all.
  """
  # Lying flat earns nothing, so lying there is never worth it.
  return torch.clamp(-f["loco/projected_gravity"][:, 2], min=0.0)


def stand_pose(f: F, default_joint_pos: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
  """Bonus for settling into the default knees-bent pose, only once standing.

  Without it the policy may stand up in a strange crouch or with arms out, which makes
  the hand-over to the walking policy harder (it starts every step from that pose).
  Hint: is_standing(f) * a 0..1 closeness score of joint_pos to default_joint_pos; see
  stand_pose_reward in sim/g1_rough/mdp.py for an exp(-squared distance / sigma) example.
  """
  q = f["robot/joint_pos"]
  dq = q - default_joint_pos.to(q.device)
  return is_standing(f) * torch.exp(-torch.sum(torch.square(dq), dim=1) / sigma)


def rise(f: F, low: float = 0.5, high: float = 0.72) -> torch.Tensor:
  """Reward for the last stretch, from kneeling to standing: 0 up to pelvis height `low`
  (a tall kneel), 1 at `high` (standing), times how upright the pelvis is.

  Run 1 stopped at a tall kneel, where head_height and upright already paid ~65% of the
  standing reward. With this term (weight 2) a kneel earns about a third.
  """
  h = torch.clamp((f["loco/base_height"] - low) / (high - low), 0.0, 1.0)
  return h * upright(f)


# ---- regularizers (written; weights in task.py) ----

def joint_vel_l2(f: F) -> torch.Tensor:
  """Summed squared joint speed: penalizes violent flailing and flips."""
  return torch.sum(torch.square(f["robot/joint_vel"]), dim=1)


def ang_vel_l2(f: F) -> torch.Tensor:
  """Squared pelvis rotation speed: penalizes rolling and spinning fast (hard impacts)."""
  return torch.sum(torch.square(f["loco/base_ang_vel_b"]), dim=1)


# ---- slow-down penalties (run 3): only speed above a comfortable limit costs anything ----

def fast_body(f: F, limit: float = 0.5) -> torch.Tensor:
  """Squared speed of the pelvis and torso above `limit` m/s, summed. Rising from the floor
  to standing moves the pelvis ~0.65 m, so staying under 0.5 m/s takes over a second."""
  over = torch.clamp(f["getup/body_speed"] - limit, min=0.0)
  return f["getup/slow_ramp"] * torch.sum(torch.square(over), dim=1)


def fast_joints(f: F, limit: float = 4.0) -> torch.Tensor:
  """Squared joint speed above `limit` rad/s, summed over the joints."""
  over = torch.clamp(f["robot/joint_vel"].abs() - limit, min=0.0)
  return f["getup/slow_ramp"] * torch.sum(torch.square(over), dim=1)


# ---- metrics ----

def metric_head_height(f: F) -> torch.Tensor:
  return f["getup/head_height"]


def metric_standing(f: F) -> torch.Tensor:
  return is_standing(f)


def metric_body_speed(f: F) -> torch.Tensor:
  return f["getup/peak_speed"]


def metric_slow_ramp(f: F) -> torch.Tensor:
  return f["getup/slow_ramp"]


def metric_assist(f: F) -> torch.Tensor:
  return f["getup/assist"]


def metric_success_rate(f: F) -> torch.Tensor:
  return f["getup/success_rate"]


# ---- critic-only observations (scalars need a (n, 1) shape) ----

def obs_head_height(f: F) -> torch.Tensor:
  return f["getup/head_height"].unsqueeze(1)


def obs_assist(f: F) -> torch.Tensor:
  return (f["getup/assist"] / 100.0).unsqueeze(1)  # ~0-2, a similar scale to the other inputs
