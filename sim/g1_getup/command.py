"""State and resets for G1GetUp (v1.75).

GetUpProducer extends v1's VelocityCommandProducer (its command is fixed at zero and
unused; we keep it for the shared locomotion features: base height, projected gravity,
body velocities, foot contacts) and adds:
  - getup/head_height: height of the head (a point 0.43 m up the torso, where the G1's
    head collision sphere sits; 1.23 m in the default standing pose)
  - getup/body_speed: speed of the pelvis and the torso, m/s; getup/peak_speed: the fastest
    the pelvis has moved so far this episode (logging)
  - getup/slow_ramp: 0 -> 1 over the first slow_ramp_steps control steps, scales the
    slow-down penalties so they start gently (always 1 when the ramp is off)
  - getup/assist and getup/success_rate: the current assist force and last round's
    success rate, for the critic and for logging

GetUpResetter extends v1's VelocityCommandResetter with:
  - fallen starts: each episode starts from a random pose in fallen_poses.npz (made by
    poses.py), turned to a random heading
  - the assist (HoST-style): an upward force on the pelvis while it is below standing
    height, shrunk on a curriculum. After each round of episodes (as many as there are
    worlds) the success rate decides: above assist_up -> lower the force one step;
    below assist_down -> raise it one step (never above the starting force)
  - easy starts (easy_prob > 0): that share of episodes starts from a squat or half-kneel
    in easy_poses.npz instead, so the policy experiences standing early on. They don't
    count towards the success rate, which only measures getting up from the floor
"""

from collections.abc import Mapping
from typing import Any

from dm_env import specs
import numpy as np
from reaf.simulation.torch import math as pg_math
import torch

from sim.g1_velocity import command as v1

TORSO = 3
BODY_NAMES = v1.BODY_NAMES + ("torso_link",)  # pelvis, left foot, right foot, torso
HEAD_OFFSET = (0.0, 0.0, 0.43)  # head collision sphere, in the torso frame


class GetUpProducer(v1.VelocityCommandProducer):

  def __init__(self, *, slow_ramp_steps: int = 0, **kwargs) -> None:
    super().__init__(**kwargs)
    self._ramp_steps, self._steps = slow_ramp_steps, 0
    self.peak_speed = torch.zeros(self._nworld, device=self._device)
    self.assist_n = 0.0  # set by GetUpResetter
    self.success_rate = 0.0
    self._head = torch.tensor(HEAD_OFFSET, device=self._device)

  def reset_worlds(self, env_mask: torch.Tensor) -> None:
    super().reset_worlds(env_mask)
    self.peak_speed[:] = torch.where(env_mask, 0.0, self.peak_speed)

  def on_step(self, required_features: Mapping[str, torch.Tensor]) -> None:
    super().on_step(required_features)
    self._steps += 1
    speed = required_features[f"{self._bt}/body_lin_vel_w"].float()[:, v1.PELVIS].norm(dim=1)
    self.peak_speed[:] = torch.maximum(self.peak_speed, speed)

  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    out = dict(super().produced_features_spec())
    for k in ("getup/head_height", "getup/assist", "getup/success_rate", "getup/peak_speed", "getup/slow_ramp"):
      out[k] = specs.Array(shape=(), dtype=np.float32)
    out["getup/body_speed"] = specs.Array(shape=(2,), dtype=np.float32)
    return out

  def produce_features(self, required_features: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    out = dict(super().produce_features(required_features))
    bt = self._bt
    pos = required_features[f"{bt}/body_pos_w"].float()[:, TORSO]
    quat = required_features[f"{bt}/body_quat_w"].float()[:, TORSO]
    head = pos + pg_math.quat_rotate(quat, self._head.expand(pos.shape[0], 3))
    n = self._nworld
    out["getup/head_height"] = head[:, 2]
    vel = required_features[f"{bt}/body_lin_vel_w"].float()[:, [v1.PELVIS, TORSO]]
    out["getup/body_speed"] = vel.norm(dim=2)
    out["getup/peak_speed"] = self.peak_speed.clone()
    ramp = 1.0 if self._ramp_steps <= 0 else min(1.0, self._steps / self._ramp_steps)
    out["getup/slow_ramp"] = torch.full((n,), ramp, device=self._device)
    out["getup/assist"] = torch.full((n,), self.assist_n, device=self._device)
    out["getup/success_rate"] = torch.full((n,), self.success_rate, device=self._device)
    return out


class GetUpResetter(v1.VelocityCommandResetter):

  def __init__(self, *, poses_path: str, assist_start_n: float = 200.0, assist_step_n: float = 10.0,
               assist_up: float = 0.8, assist_down: float = 0.3, stand_height: float = 0.65,
               stand_tilt_cos: float = 0.9, pelvis_body: str = "pelvis",
               assist_cutoff: float | None = None, easy_poses_path: str = "",
               easy_prob: float = 0.0, **kwargs) -> None:
    super().__init__(**kwargs)
    self._poses_path = poses_path
    self._assist_start = assist_start_n
    self._assist_step = assist_step_n
    self._assist_up, self._assist_down = assist_up, assist_down
    self._stand_h, self._stand_cos = stand_height, stand_tilt_cos
    self._pelvis_body = pelvis_body
    self._cutoff = stand_height if assist_cutoff is None else assist_cutoff  # no lift above this pelvis height
    self._easy_path, self._easy_prob = easy_poses_path, easy_prob
    self._poses = None

  def on_startup(self) -> None:
    first = self._timers is None
    super().on_startup()
    if not first or self._env is None:
      return
    sim = self._env.device_layer.sim
    n, d = self._env.nworld, sim.data.qpos.device
    pools = [self._load(self._poses_path)]
    self._n_fallen = len(pools[0]["root_pos"])
    if self._easy_prob > 0:
      pools.append(self._load(self._easy_path))
    # one table: fallen poses first, then easy ones
    self._poses = {k: torch.tensor(np.concatenate([p[k] for p in pools]), device=d) for k in pools[0]}
    self._easy = torch.zeros(n, dtype=torch.bool, device=d)  # this episode started half-up
    self._pelvis_id = int(sim.mj_model.body(self._pelvis_body).id)
    self._last_h = torch.zeros(n, device=d)  # pelvis height / tilt on the latest step
    self._last_gz = torch.zeros(n, device=d)
    self._started = torch.zeros(n, dtype=torch.bool, device=d)
    self._round_ok, self._round_n = 0.0, 0
    self._producer().assist_n = self._assist_start

  def _load(self, path: str) -> dict[str, np.ndarray]:
    p = np.load(path)
    assert list(p["joint_names"]) == list(self._joint_names), f"{path}: joint order differs; make the poses again"
    return {k: p[k] for k in ("root_pos", "root_quat", "joint_pos")}

  def _judge(self, env_mask: torch.Tensor) -> None:
    """Score the episodes that just ended; after a full round, move the assist."""
    judged = env_mask & self._started & ~self._easy
    if not bool(judged.any()):
      return
    ok = (self._last_h > self._stand_h) & (self._last_gz < -self._stand_cos)
    self._round_ok += float(ok[judged].float().sum())
    self._round_n += int(judged.sum())
    if self._round_n < self._env.nworld:
      return
    cmd = self._producer()
    rate = self._round_ok / self._round_n
    cmd.success_rate = rate
    if self._assist_start > 0:
      if rate > self._assist_up:
        cmd.assist_n = max(0.0, cmd.assist_n - self._assist_step)
      elif rate < self._assist_down:
        cmd.assist_n = min(self._assist_start, cmd.assist_n + self._assist_step)
    self._round_ok, self._round_n = 0.0, 0

  def on_reset(self, config: Any, env_mask: torch.Tensor) -> None:
    # The framework has already reset qpos before on_reset runs, so judge from the values
    # recorded on the episode's last step (see on_step).
    self._judge(env_mask)
    super().on_reset(config, env_mask)  # zero command, timers, producer state

    data = self._env.device_layer.sim.data
    n, d, fq, fv = self._env.nworld, data.qpos.device, self._fq, self._fv
    idx = torch.randint(0, self._n_fallen, (n,), device=d)
    if self._easy_prob > 0:
      easy = torch.rand(n, device=d) < self._easy_prob
      n_easy = self._poses["root_pos"].shape[0] - self._n_fallen
      idx = torch.where(easy, self._n_fallen + torch.randint(0, n_easy, (n,), device=d), idx)
      self._easy = torch.where(env_mask, easy, self._easy)
    yaw = (torch.rand(n, device=d) * 2 - 1) * self._yaw_range
    zeros = torch.zeros(n, device=d)
    turn = pg_math.quat_from_euler_xyz(zeros, zeros, yaw)
    quat = pg_math.quat_mul(turn, self._poses["root_quat"][idx])  # heading change about world z
    mask = env_mask.unsqueeze(1)
    qd, vd = data.qpos.dtype, data.qvel.dtype
    data.qpos[:, fq:fq + 3] = torch.where(mask, self._poses["root_pos"][idx].to(qd), data.qpos[:, fq:fq + 3])
    data.qpos[:, fq + 3:fq + 7] = torch.where(mask, quat.to(qd), data.qpos[:, fq + 3:fq + 7])
    data.qpos[:, self._q_adr] = torch.where(mask, self._poses["joint_pos"][idx].to(qd), data.qpos[:, self._q_adr])
    data.qvel[:, fv:fv + 6] = torch.where(mask, torch.zeros(n, 6, device=d, dtype=vd), data.qvel[:, fv:fv + 6])
    data.qvel[:, self._v_adr] = torch.where(mask, torch.zeros_like(data.qvel[:, self._v_adr]), data.qvel[:, self._v_adr])
    data.xfrc_applied[:, self._pelvis_id, :] = torch.where(
        mask, torch.zeros_like(data.xfrc_applied[:, self._pelvis_id, :]), data.xfrc_applied[:, self._pelvis_id, :])
    self._last_h = torch.where(env_mask, self._poses["root_pos"][idx, 2], self._last_h)
    self._last_gz = torch.where(env_mask, 0.0, self._last_gz)
    self._started = self._started | env_mask

  def on_step(self) -> None:
    super().on_step()
    if self._env is None or self._poses is None:
      return
    data = self._env.device_layer.sim.data
    fq = self._fq
    q = data.qpos[:, fq + 3:fq + 7].float()
    self._last_h = data.qpos[:, fq + 2].float().clone()
    self._last_gz = -(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))  # gravity z in the pelvis frame: -1 = upright
    assist = self._producer().assist_n
    if assist <= 0:
      return
    lift = torch.where(self._last_h < self._cutoff, assist, 0.0)
    data.xfrc_applied[:, self._pelvis_id, 2] = lift.to(data.xfrc_applied.dtype)
