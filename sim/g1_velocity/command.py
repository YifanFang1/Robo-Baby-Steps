"""Velocity command, gait clock and locomotion state for the G1 velocity task.

VelocityCommandProducer (TaskLayer feature producer) holds, per world:
  - the commanded base velocity [vx, vy, yaw_rate] (base frame),
  - a gait clock (left/right leg phase in [0, 1)),
  - per-foot air time and first-contact flags,
and publishes locomotion features computed from the body-tracking and
foot-contact measurements. State only advances in `on_step`.

VelocityCommandResetter (environment resetter) puts the robot in the default
bent-knee pose on reset and resamples commands on reset and on a timer.
"""

from collections.abc import Mapping
from typing import Any

from dm_env import specs
import numpy as np
from reaf.simulation.torch import environment
from reaf.simulation.torch import feature_producer
from reaf.simulation.torch import math as pg_math
import torch

PELVIS, LEFT_FOOT, RIGHT_FOOT = 0, 1, 2  # indices into BODY_NAMES
BODY_NAMES = ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")


class VelocityCommandProducer(feature_producer.FeatureProducer):
  """Commands, gait clock, and locomotion features."""

  def __init__(
      self,
      *,
      nworld: int = 1,
      xpu_device: str = "cpu",
      name: str = "velocity_command",
      ranges: Mapping[str, tuple[float, float]],
      standing_prob: float = 0.1,
      fixed_command: tuple[float, float, float] | None = None,
      gait_period_s: float = 0.8,
      step_dt: float = 0.02,
      body_tracking_device_name: str = "body_tracking",
      contact_device_name: str = "feet_contact",
  ) -> None:
    super().__init__()
    self._name = name
    self._nworld = nworld
    self._device = torch.device(xpu_device)
    self._lo = torch.tensor([ranges[k][0] for k in ("vx", "vy", "wz")], device=self._device)
    self._hi = torch.tensor([ranges[k][1] for k in ("vx", "vy", "wz")], device=self._device)
    self._standing_prob = standing_prob
    self._fixed = (
        torch.tensor(fixed_command, dtype=torch.float32, device=self._device)
        if fixed_command is not None else None
    )
    self._period = gait_period_s
    self._dt = step_dt
    self._bt = body_tracking_device_name
    self._contact = contact_device_name

    n, d = nworld, self._device
    self.command = torch.zeros(n, 3, device=d)
    self.gait_time = torch.zeros(n, device=d)
    self.air_time = torch.zeros(n, 2, device=d)
    self.last_air_time = torch.zeros(n, 2, device=d)  # air time at the latest touchdown
    self.first_contact = torch.zeros(n, 2, device=d)

  @property
  def name(self) -> str:
    return self._name

  # ---- state changes (called by the resetter / framework) ----

  def resample(self, env_mask: torch.Tensor) -> None:
    n = self._nworld
    if self._fixed is not None:
      new = self._fixed.expand(n, 3)
    else:
      new = self._lo + torch.rand(n, 3, device=self._device) * (self._hi - self._lo)
      standing = torch.rand(n, device=self._device) < self._standing_prob
      new = torch.where(standing.unsqueeze(1), torch.zeros_like(new), new)
      # Tiny commands are ambiguous for the gait; treat them as standing.
      small = new[:, :2].norm(dim=1) < 0.1
      new[:, :2] = torch.where(small.unsqueeze(1), torch.zeros_like(new[:, :2]), new[:, :2])
    self.command[:] = torch.where(env_mask.unsqueeze(1), new, self.command)

  def reset_worlds(self, env_mask: torch.Tensor) -> None:
    m = env_mask.unsqueeze(1)
    self.gait_time[:] = torch.where(env_mask, 0.0, self.gait_time)
    self.air_time[:] = torch.where(m, 0.0, self.air_time)
    self.last_air_time[:] = torch.where(m, 0.0, self.last_air_time)
    self.first_contact[:] = torch.where(m, 0.0, self.first_contact)

  def on_step(self, required_features: Mapping[str, torch.Tensor]) -> None:
    contact = self._feet_contact(required_features)
    touchdown = (self.air_time > 0) & (contact > 0)
    self.first_contact[:] = touchdown.float()
    self.last_air_time[:] = torch.where(touchdown, self.air_time + self._dt, self.last_air_time)
    self.air_time[:] = torch.where(contact > 0, 0.0, self.air_time + self._dt)
    self.gait_time += self._dt

  # ---- features ----

  def _feet_contact(self, f: Mapping[str, torch.Tensor]) -> torch.Tensor:
    found = f[f"{self._contact}/found"]  # (n, 2, k)
    return (found.reshape(found.shape[0], 2, -1)[..., 0] > 0).float()

  def required_features_keys(self) -> set[str]:
    bt = self._bt
    return {f"{bt}/body_pos_w", f"{bt}/body_quat_w", f"{bt}/body_lin_vel_w",
            f"{bt}/body_ang_vel_w", f"{self._contact}/found"}

  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    f32 = np.float32
    return {
        "cmd/velocity": specs.Array(shape=(3,), dtype=f32),
        "cmd/phase_obs": specs.Array(shape=(2,), dtype=f32),
        "loco/leg_phase": specs.Array(shape=(2,), dtype=f32),
        "loco/base_lin_vel_b": specs.Array(shape=(3,), dtype=f32),
        "loco/base_ang_vel_b": specs.Array(shape=(3,), dtype=f32),
        "loco/projected_gravity": specs.Array(shape=(3,), dtype=f32),
        "loco/base_height": specs.Array(shape=(), dtype=f32),
        "loco/feet_contact": specs.Array(shape=(2,), dtype=f32),
        "loco/feet_height": specs.Array(shape=(2,), dtype=f32),
        "loco/feet_vel_w": specs.Array(shape=(2, 3), dtype=f32),
        "loco/feet_air_time": specs.Array(shape=(2,), dtype=f32),
        "loco/feet_first_contact": specs.Array(shape=(2,), dtype=f32),
        "loco/feet_last_air_time": specs.Array(shape=(2,), dtype=f32),
    }

  def produce_features(self, required_features: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    f, bt = required_features, self._bt
    pos = f[f"{bt}/body_pos_w"].float()
    quat = f[f"{bt}/body_quat_w"].float()
    lin = f[f"{bt}/body_lin_vel_w"].float()
    ang = f[f"{bt}/body_ang_vel_w"].float()
    q_base = quat[:, PELVIS]
    gravity = torch.zeros_like(pos[:, PELVIS])
    gravity[:, 2] = -1.0

    phase = torch.remainder(self.gait_time / self._period, 1.0)
    leg_phase = torch.stack([phase, torch.remainder(phase + 0.5, 1.0)], dim=1)
    phase_obs = torch.stack([torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)], dim=1)

    return {
        "cmd/velocity": self.command.clone(),
        "cmd/phase_obs": phase_obs,
        "loco/leg_phase": leg_phase,
        "loco/base_lin_vel_b": pg_math.quat_rotate_inverse(q_base, lin[:, PELVIS]),
        "loco/base_ang_vel_b": pg_math.quat_rotate_inverse(q_base, ang[:, PELVIS]),
        "loco/projected_gravity": pg_math.quat_rotate_inverse(q_base, gravity),
        "loco/base_height": pos[:, PELVIS, 2],
        "loco/feet_contact": self._feet_contact(f),
        "loco/feet_height": pos[:, [LEFT_FOOT, RIGHT_FOOT], 2],
        "loco/feet_vel_w": lin[:, [LEFT_FOOT, RIGHT_FOOT]],
        "loco/feet_air_time": self.air_time.clone(),
        "loco/feet_first_contact": self.first_contact.clone(),
        "loco/feet_last_air_time": self.last_air_time.clone(),
    }

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    del env_mask


class VelocityCommandResetter(environment.EnvironmentReset):
  """Default-pose reset with small randomization; timed command resampling."""

  def __init__(
      self,
      *,
      joint_names: tuple[str, ...],
      default_joint_pos: list[float],
      root_pos: tuple[float, float, float],
      joint_noise: float = 0.05,
      yaw_range: float = 3.14159,
      root_vel_range: float = 0.1,
      resample_interval_s: tuple[float, float] = (4.0, 8.0),
      control_timestep: float = 0.02,
      root_joint_name: str = "floating_base_joint",
      command_name: str = "velocity_command",
  ) -> None:
    self._joint_names = tuple(joint_names)
    self._default = default_joint_pos
    self._root_pos = root_pos
    self._joint_noise = joint_noise
    self._yaw_range = yaw_range
    self._vel_range = root_vel_range
    self._interval = resample_interval_s
    self._dt = control_timestep
    self._root_joint_name = root_joint_name
    self._command_name = command_name
    self._cmd: Any = None
    self._timers: torch.Tensor | None = None

  def _producer(self) -> Any:
    if self._cmd is None:
      self._cmd = self._env.task_layer.get_component_by_name(self._command_name)
    return self._cmd

  def _sample_timers(self, n: int, device: torch.device) -> torch.Tensor:
    lo, hi = self._interval
    return torch.rand(n, device=device) * (hi - lo) + lo

  def on_startup(self) -> None:
    if self._env is None or self._timers is not None:
      return
    sim = self._env.device_layer.sim
    m, device = sim.mj_model, sim.data.qpos.device
    self._q_adr = torch.tensor([int(m.joint(j).qposadr[0]) for j in self._joint_names], device=device)
    self._v_adr = torch.tensor([int(m.joint(j).dofadr[0]) for j in self._joint_names], device=device)
    root = m.joint(self._root_joint_name)
    self._fq, self._fv = int(root.qposadr[0]), int(root.dofadr[0])
    self._default_t = torch.tensor(self._default, dtype=torch.float32, device=device)
    self._timers = self._sample_timers(self._env.nworld, device)

  def on_reset(self, config: Any, env_mask: torch.Tensor) -> None:
    del config
    data = self._env.device_layer.sim.data
    n, device = self._env.nworld, data.qpos.device
    mask = env_mask.unsqueeze(1)
    fq, fv = self._fq, self._fv

    joint_pos = self._default_t.expand(n, -1) + (torch.rand(n, len(self._joint_names), device=device) * 2 - 1) * self._joint_noise
    root_pos = torch.tensor(self._root_pos, device=device).expand(n, 3)
    yaw = (torch.rand(n, device=device) * 2 - 1) * self._yaw_range
    zeros = torch.zeros(n, device=device)
    root_quat = pg_math.quat_from_euler_xyz(zeros, zeros, yaw)
    root_vel = (torch.rand(n, 6, device=device) * 2 - 1) * self._vel_range

    qd, vd = data.qpos.dtype, data.qvel.dtype
    data.qpos[:, self._q_adr] = torch.where(mask, joint_pos.to(qd), data.qpos[:, self._q_adr])
    data.qvel[:, self._v_adr] = torch.where(mask, torch.zeros_like(joint_pos).to(vd), data.qvel[:, self._v_adr])
    data.qpos[:, fq:fq + 3] = torch.where(mask, root_pos.to(qd), data.qpos[:, fq:fq + 3])
    data.qpos[:, fq + 3:fq + 7] = torch.where(mask, root_quat.to(qd), data.qpos[:, fq + 3:fq + 7])
    data.qvel[:, fv:fv + 6] = torch.where(mask, root_vel.to(vd), data.qvel[:, fv:fv + 6])

    cmd = self._producer()
    cmd.resample(env_mask)
    cmd.reset_worlds(env_mask)
    self._timers[:] = torch.where(env_mask, self._sample_timers(n, device), self._timers)

  def on_step(self) -> None:
    if self._env is None or self._timers is None:
      return
    self._timers -= self._dt
    due = self._timers < 1e-6
    if due.any():
      self._producer().resample(due)
      self._timers[:] = torch.where(due, self._sample_timers(self._env.nworld, self._timers.device), self._timers)
