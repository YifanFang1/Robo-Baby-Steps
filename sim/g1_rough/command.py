"""v1.5 additions on top of the v1 command/reset logic (v1 itself is unchanged).

RoughCommandProducer extends v1's VelocityCommandProducer with:
  - ground-relative heights: pelvis and foot heights are measured from the
    terrain under them, not from z = 0
  - a speed-dependent gait clock: slower rhythm when walking slowly (longer
    strides), faster when walking fast; the phase is integrated so a command
    change never makes the clock jump
  - a standing mode: on a zero command the clock stops and both feet are
    expected on the ground, so the robot learns to stand still instead of
    marching in place
  - torso (head) angular velocity, for the steady-head reward
  - an optional ramp (0 -> 1 over the first ramp_steps control steps) that scales the
    sustained forces and the steady-head penalty, so they start gentle; 0 = off (full
    strength from the start, the original v1.5 behavior)

RoughResetter extends v1's VelocityCommandResetter with:
  - a terrain curriculum: each robot has a difficulty level; it moves up a
    level when it walked far enough last episode and down when it fell well
    short of its commanded distance; it spawns on a tile of its level
  - sustained horizontal forces on the torso (like someone leaning on it or wind)
"""

from collections.abc import Mapping
from typing import Any

from dm_env import specs
import numpy as np
import torch

from mujoco_playground.tasks.whole_body.tracking import reset as tracking_reset
from sim.g1_velocity import command as v1
from . import terrain as terrain_lib

TORSO = 3
BODY_NAMES = v1.BODY_NAMES + ("torso_link",)  # pelvis, left foot, right foot, torso (head)


def _standing(cmd: torch.Tensor, threshold: float) -> torch.Tensor:
  return (cmd[:, :2].norm(dim=1) < threshold) & (cmd[:, 2].abs() < threshold)


class RoughCommandProducer(v1.VelocityCommandProducer):

  def __init__(self, *, terrain: terrain_lib.Terrain, gait_period_slow_s: float = 1.2,
               gait_period_fast_s: float = 0.9, fast_speed: float = 1.0,
               stand_threshold: float = 0.1, ramp_steps: int = 0,
               heading_prob: float = 0.0, heading_gain: float = 0.5, **kwargs) -> None:
    super().__init__(**kwargs)
    # Heading commands (legged_gym "heading_command" mode): a share of non-standing commands
    # carry a target direction instead of a fixed turn rate; every step the turn rate is
    # set to heading_gain * (target - current heading), clipped to the turn range. The
    # policy still only sees a turn rate. 0 = off (fixed turn rates only, the old behavior).
    self._heading_prob = heading_prob if self._fixed is None else 0.0
    self._heading_gain = heading_gain
    self.heading_mode = torch.zeros(self._nworld, dtype=torch.bool, device=self._device)
    self.target_heading = torch.zeros(self._nworld, device=self._device)
    self._ramp_steps = ramp_steps
    self._steps = 0  # control steps taken (same for every world)
    # seconds left in the "just shoved" window (set by ShoveResetter; stays 0 otherwise)
    self.shove_timer = torch.zeros(self._nworld, device=self._device)
    self._ground = terrain_lib.TerrainLookup(terrain, self._device)
    self._p_slow, self._p_fast, self._fast_speed = gait_period_slow_s, gait_period_fast_s, fast_speed
    self._stand_thr = stand_threshold
    self.phase = torch.zeros(self._nworld, device=self._device)
    self.terrain_level = torch.zeros(self._nworld, device=self._device)  # set by RoughResetter, for logging

  def _speed_period(self) -> torch.Tensor:
    s = (self.command[:, :2].norm(dim=1) / self._fast_speed).clamp(0.0, 1.0)
    return self._p_slow + (self._p_fast - self._p_slow) * s

  def ramp(self) -> float:
    """0 -> 1 over the first ramp_steps control steps (always 1 when the ramp is off)."""
    return 1.0 if self._ramp_steps <= 0 else min(1.0, self._steps / self._ramp_steps)

  def standing(self) -> torch.Tensor:
    return _standing(self.command, self._stand_thr)

  def resample(self, env_mask: torch.Tensor) -> None:
    super().resample(env_mask)
    if self._heading_prob <= 0:
      return
    n, d = self._nworld, self._device
    still = self.command.abs().sum(dim=1) == 0  # stand-still commands stay stand-still
    use = (torch.rand(n, device=d) < self._heading_prob) & ~still
    self.heading_mode[:] = torch.where(env_mask, use, self.heading_mode)
    target = (torch.rand(n, device=d) * 2 - 1) * torch.pi
    self.target_heading[:] = torch.where(env_mask, target, self.target_heading)

  def reset_worlds(self, env_mask: torch.Tensor) -> None:
    super().reset_worlds(env_mask)
    self.phase[:] = torch.where(env_mask, 0.0, self.phase)
    self.shove_timer[:] = torch.where(env_mask, 0.0, self.shove_timer)

  def on_step(self, required_features: Mapping[str, torch.Tensor]) -> None:
    super().on_step(required_features)
    if self._heading_prob > 0 and bool(self.heading_mode.any()):
      q = required_features[f"{self._bt}/body_quat_w"][:, v1.PELVIS].float()  # w, x, y, z
      yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
      err = torch.remainder(self.target_heading - yaw + torch.pi, 2 * torch.pi) - torch.pi
      wz = (self._heading_gain * err).clamp(float(self._lo[2]), float(self._hi[2]))
      self.command[:, 2] = torch.where(self.heading_mode, wz, self.command[:, 2])
    self._steps += 1
    self.shove_timer[:] = (self.shove_timer - self._dt).clamp(min=0.0)
    advanced = torch.remainder(self.phase + self._dt / self._speed_period(), 1.0)
    self.phase[:] = torch.where(self.standing(), 0.0, advanced)

  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    out = dict(super().produced_features_spec())
    out["loco/torso_ang_vel_w"] = specs.Array(shape=(3,), dtype=np.float32)
    out["loco/standing"] = specs.Array(shape=(), dtype=np.float32)
    out["loco/terrain_level"] = specs.Array(shape=(), dtype=np.float32)
    out["loco/ramp"] = specs.Array(shape=(), dtype=np.float32)
    out["loco/recent_shove"] = specs.Array(shape=(), dtype=np.float32)
    return out

  def produce_features(self, required_features: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    out = dict(super().produce_features(required_features))
    bt = self._bt
    pos = required_features[f"{bt}/body_pos_w"].float()
    ang = required_features[f"{bt}/body_ang_vel_w"].float()
    standing = self.standing()

    leg = torch.stack([self.phase, torch.remainder(self.phase + 0.5, 1.0)], dim=1)
    out["loco/leg_phase"] = torch.where(standing.unsqueeze(1), torch.zeros_like(leg), leg)  # both feet = stance
    clock = torch.stack([torch.sin(2 * torch.pi * self.phase), torch.cos(2 * torch.pi * self.phase)], dim=1)
    out["cmd/phase_obs"] = torch.where(standing.unsqueeze(1), torch.zeros_like(clock), clock)  # (0, 0) = stand

    feet = [v1.LEFT_FOOT, v1.RIGHT_FOOT]
    out["loco/base_height"] = pos[:, v1.PELVIS, 2] - self._ground(pos[:, v1.PELVIS, :2])
    out["loco/feet_height"] = pos[:, feet, 2] - self._ground(pos[:, feet, :2])
    out["loco/torso_ang_vel_w"] = ang[:, TORSO]
    out["loco/standing"] = standing.float()
    out["loco/terrain_level"] = self.terrain_level.clone()
    out["loco/ramp"] = torch.full((self._nworld,), self.ramp(), device=self._device)
    out["loco/recent_shove"] = (self.shove_timer > 0).float()
    return out


class RoughResetter(v1.VelocityCommandResetter):

  def __init__(self, *, terrain: terrain_lib.Terrain, curriculum: bool = True,
               fixed_level: int | None = None, max_init_level: int = 2,
               spawn_noise_m: float = 0.3, force_max_n: float = 40.0,
               force_duration_s: tuple[float, float] = (1.0, 3.0),
               force_interval_s: tuple[float, float] = (3.0, 8.0),
               torso_body: str = "torso_link", seed: int = 0,
               episode_length_s: float = 20.0, **kwargs) -> None:
    super().__init__(**kwargs)
    self._episode_s = episode_length_s
    self._terrain = terrain
    self._curriculum = curriculum and fixed_level is None
    self._fixed_level = fixed_level
    self._max_init = max_init_level
    self._spawn_noise = spawn_noise_m
    self._force_max = force_max_n
    self._force_dur = force_duration_s
    self._force_int = force_interval_s
    self._torso_body = torso_body
    self._seed = seed
    self.levels = None

  def on_startup(self) -> None:
    first = self._timers is None
    super().on_startup()
    if not first or self._env is None:
      return
    sim = self._env.device_layer.sim
    n, d = self._env.nworld, sim.data.qpos.device
    cfg = self._terrain.cfg
    self._ground = terrain_lib.TerrainLookup(self._terrain, d)
    g = torch.Generator(device="cpu").manual_seed(self._seed)
    if self._fixed_level is not None:
      self.levels = torch.full((n,), int(self._fixed_level), dtype=torch.long, device=d)
    else:
      self.levels = torch.randint(0, self._max_init + 1, (n,), generator=g).to(d)
    self.spawn_xy = torch.zeros(n, 2, device=d)
    self._last_xy = torch.zeros(n, 2, device=d)  # robot xy on the latest step
    self.alive_time = torch.zeros(n, device=d)
    self._started = torch.zeros(n, dtype=torch.bool, device=d)
    self._torso_id = int(sim.mj_model.body(self._torso_body).id)
    self._force = torch.zeros(n, 3, device=d)
    self._force_on = torch.zeros(n, device=d)  # seconds of force left
    self._force_wait = self._uniform(n, self._force_int, d)
    self._tile = cfg.tile_m

  def _uniform(self, n, rng_range, device):
    lo, hi = rng_range
    return torch.rand(n, device=device) * (hi - lo) + lo

  def on_reset(self, config: Any, env_mask: torch.Tensor) -> None:
    data = self._env.device_layer.sim.data
    fq = self._fq
    n, d = self._env.nworld, data.qpos.device
    cfg = self._terrain.cfg

    # Curriculum: judge last episode before the robot is moved.
    if self._curriculum:
      # The framework has already reset qpos to the model default before on_reset runs,
      # so use the position recorded on the episode's last step (see on_step).
      walked = (self._last_xy - self.spawn_xy).norm(dim=1)
      # Judge against the full episode (legged_gym rule), not the time survived: a robot
      # that falls early covers little ground and moves down, instead of being excused.
      expected = self._producer().command[:, :2].norm(dim=1) * self._episode_s
      up = walked > self._tile / 2
      down = (walked < 0.5 * expected) & ~up
      judged = env_mask & self._started
      self.levels = torch.where(judged & up, self.levels + 1, self.levels)
      self.levels = torch.where(judged & down, self.levels - 1, self.levels)
      self.levels = self.levels.clamp(0, cfg.levels - 1)

    super().on_reset(config, env_mask)  # default pose, command, timers (v1 behavior)

    # Move the robot onto a random tile of its level, standing on the ground.
    col = torch.randint(0, cfg.cols, (n,), device=d)
    cx = cfg.border_m + (self.levels.float() + 0.5) * cfg.tile_m
    cy = cfg.border_m + (col.float() + 0.5) * cfg.tile_m
    xy = torch.stack([cx, cy], dim=1) + (torch.rand(n, 2, device=d) * 2 - 1) * self._spawn_noise
    z = self._ground(xy) + self._root_pos[2] + 0.02
    root = torch.cat([xy, z.unsqueeze(1)], dim=1)
    mask = env_mask.unsqueeze(1)
    data.qpos[:, fq:fq + 3] = torch.where(mask, root.to(data.qpos.dtype), data.qpos[:, fq:fq + 3])
    self.spawn_xy = torch.where(mask, xy, self.spawn_xy)
    self._last_xy = torch.where(mask, xy, self._last_xy)
    self.alive_time = torch.where(env_mask, 0.0, self.alive_time)
    self._started = self._started | env_mask
    self._producer().terrain_level[:] = self.levels.float()

    # No force carries over into a new episode.
    self._force_on = torch.where(env_mask, 0.0, self._force_on)
    data.xfrc_applied[:, self._torso_id, :3] = torch.where(
        mask, torch.zeros_like(self._force).to(data.xfrc_applied.dtype), data.xfrc_applied[:, self._torso_id, :3])

  def on_step(self) -> None:
    super().on_step()
    if self._env is None or self.levels is None:
      return
    n, d = self._env.nworld, self.levels.device
    self.alive_time += self._dt
    self._last_xy = self._env.device_layer.sim.data.qpos[:, self._fq:self._fq + 2].float().clone()
    if self._force_max <= 0:
      return
    # Sustained push: wait, then hold a random horizontal force for a while.
    self._force_on = (self._force_on - self._dt).clamp(min=0.0)
    self._force_wait -= self._dt
    start = self._force_wait <= 0
    if start.any():
      angle = torch.rand(n, device=d) * 2 * torch.pi
      mag = torch.rand(n, device=d) * self._force_max * self._producer().ramp()
      new_force = torch.stack([torch.cos(angle) * mag, torch.sin(angle) * mag, torch.zeros(n, device=d)], 1)
      self._force = torch.where(start.unsqueeze(1), new_force, self._force)
      self._force_on = torch.where(start, self._uniform(n, self._force_dur, d), self._force_on)
      self._force_wait = torch.where(start, self._uniform(n, self._force_int, d), self._force_wait)
    active = (self._force_on > 0).unsqueeze(1)
    data = self._env.device_layer.sim.data
    applied = torch.where(active, self._force, torch.zeros_like(self._force))
    data.xfrc_applied[:, self._torso_id, :3] = applied.to(data.xfrc_applied.dtype)


class ShoveResetter(tracking_reset.PushRobotResetter):
  """Playground's random velocity shoves, plus a note to the command producer of which
  robots were just shoved, so rewards can ease off while they recover (see
  mdp.head_stability). Same shoves as PushRobotResetter otherwise."""

  def __init__(self, *, ease_s: float = 1.0, command_name: str = "velocity_command", **kwargs) -> None:
    super().__init__(**kwargs)
    self._ease_s = ease_s
    self._command_name = command_name
    self._cmd = None

  def on_step(self) -> None:
    if self._env is None or self._timers is None:
      return super().on_step()
    shoved = (self._timers - self._control_timestep) < 1e-6  # same test the parent uses
    super().on_step()
    if self._ease_s > 0 and shoved.any():
      if self._cmd is None:
        self._cmd = self._env.task_layer.get_component_by_name(self._command_name)
      t = self._cmd.shove_timer
      t[:] = torch.where(shoved, torch.full_like(t, self._ease_s), t)
