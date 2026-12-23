"""State and resets for G1GetUp (v1.75).

GetUpProducer extends v1's VelocityCommandProducer (its command is fixed at zero and
unused; we keep it for the shared locomotion features: base height, projected gravity,
body velocities, foot contacts) and adds:
  - getup/head_height: height of the head (a point 0.43 m up the torso, where the G1's
    head collision sphere sits; 1.23 m in the default standing pose)
  - getup/assist and getup/success_rate: the current assist force and last round's
    success rate, for the critic and for logging

GetUpResetter extends v1's VelocityCommandResetter with:
  - fallen starts: each episode starts from a random pose in fallen_poses.npz (made by
    poses.py), turned to a random heading
  - the assist (HoST-style): an upward force on the pelvis while it is below standing
    height, shrunk on a curriculum. After each round of episodes (as many as there are
    worlds) the success rate decides: above assist_up -> lower the force one step;
    below assist_down -> raise it one step (never above the starting force)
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

  def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
    self.assist_n = 0.0  # set by GetUpResetter
    self.success_rate = 0.0
    self._head = torch.tensor(HEAD_OFFSET, device=self._device)

  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    out = dict(super().produced_features_spec())
    for k in ("getup/head_height", "getup/assist", "getup/success_rate"):
      out[k] = specs.Array(shape=(), dtype=np.float32)
    return out

  def produce_features(self, required_features: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    out = dict(super().produce_features(required_features))
    bt = self._bt
    pos = required_features[f"{bt}/body_pos_w"].float()[:, TORSO]
    quat = required_features[f"{bt}/body_quat_w"].float()[:, TORSO]
    head = pos + pg_math.quat_rotate(quat, self._head.expand(pos.shape[0], 3))
    n = self._nworld
    out["getup/head_height"] = head[:, 2]
    out["getup/assist"] = torch.full((n,), self.assist_n, device=self._device)
    out["getup/success_rate"] = torch.full((n,), self.success_rate, device=self._device)
    return out


class GetUpResetter(v1.VelocityCommandResetter):

  def __init__(self, *, poses_path: str, assist_start_n: float = 200.0, assist_step_n: float = 10.0,
               assist_up: float = 0.8, assist_down: float = 0.3, stand_height: float = 0.65,
               stand_tilt_cos: float = 0.9, pelvis_body: str = "pelvis", **kwargs) -> None:
    super().__init__(**kwargs)
    self._poses_path = poses_path
    self._assist_start = assist_start_n
    self._assist_step = assist_step_n
    self._assist_up, self._assist_down = assist_up, assist_down
    self._stand_h, self._stand_cos = stand_height, stand_tilt_cos
    self._pelvis_body = pelvis_body
    self._poses = None

  def on_startup(self) -> None:
    first = self._timers is None
    super().on_startup()
    if not first or self._env is None:
      return
    sim = self._env.device_layer.sim
    n, d = self._env.nworld, sim.data.qpos.device
    p = np.load(self._poses_path)
    assert list(p["joint_names"]) == list(self._joint_names), "fallen_poses.npz joint order differs; rerun poses.py"
    self._poses = {k: torch.tensor(p[k], device=d) for k in ("root_pos", "root_quat", "joint_pos")}
    self._pelvis_id = int(sim.mj_model.body(self._pelvis_body).id)
    self._last_h = torch.zeros(n, device=d)  # pelvis height / tilt on the latest step
    self._last_gz = torch.zeros(n, device=d)
    self._started = torch.zeros(n, dtype=torch.bool, device=d)
    self._round_ok, self._round_n = 0.0, 0
    self._producer().assist_n = self._assist_start

  def _judge(self, env_mask: torch.Tensor) -> None:
    """Score the episodes that just ended; after a full round, move the assist."""
    judged = env_mask & self._started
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
    idx = torch.randint(0, self._poses["root_pos"].shape[0], (n,), device=d)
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
    lift = torch.where(self._last_h < self._stand_h, assist, 0.0)  # no lift once standing
    data.xfrc_applied[:, self._pelvis_id, 2] = lift.to(data.xfrc_applied.dtype)
