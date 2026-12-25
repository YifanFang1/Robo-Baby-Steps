"""Record the walking policy in MuJoCo and export it for playback in Unity.

Unity only displays the motion: every pose comes from the MuJoCo simulation. Writes two
files into --out (default runs/unity, not tracked by git):
  g1_model.bytes    the G1's visual meshes, grouped by body
  g1_replay.bytes   position and rotation of every body at 50 Hz, plus the command
Copy both, with unity/G1Replay/, into the Unity project's Assets folder (see unity/README.md).

  python unity/export_replay.py
  python unity/export_replay.py --script "0,0,0:1; 0.6,0,0:5; 0.4,0,0.4:4; 0,0,0:2"

--script is a list of "vx,vy,turn_rate:seconds" (m/s, m/s, rad/s). It is a command
sequence, not a path: the policy drifts a little, so check the printed end position.

Axes: MuJoCo is x forward, y left, z up (right-handed); Unity is x right, y up, z forward
(left-handed). Everything is converted here, so the Unity scripts use the values as is.
"""
import argparse
import contextlib
import dataclasses
import io
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

VERSION = 1
CREASE_COS = math.cos(math.radians(35))  # edges sharper than this stay sharp when shaded
START_XY = (3.0, 40.0)  # on the terrain's flat border: ~20 m of flat ground ahead, more to each side
DEFAULT_SCRIPT = "0,0,0:1; 0.5,0,0:4; 0.5,0,0.4:4; 0.8,0,0:4; 0.5,0,-0.4:4; 0,0,0:3"


# ---- MuJoCo -> Unity axes ----

def to_unity_vec(v: np.ndarray) -> np.ndarray:
  return np.stack([-v[..., 1], v[..., 2], v[..., 0]], axis=-1)


def to_unity_quat(q: np.ndarray) -> np.ndarray:
  """(w, x, y, z) in MuJoCo axes -> (x, y, z, w) in Unity axes. The axis change is a
  mirror, so the rotation axis also flips sign."""
  return np.concatenate([-to_unity_vec(q[..., 1:]), q[..., :1]], axis=-1)


# ---- robot meshes ----

def shade(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Vertices, normals, faces with smooth shading across soft edges and split vertices
  along hard ones (otherwise the machined parts look like melted plastic)."""
  tri = verts[faces]
  area_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
  length = np.linalg.norm(area_n, axis=1)
  faces, area_n = faces[length > 0], area_n[length > 0]
  unit = area_n / np.linalg.norm(area_n, axis=1, keepdims=True)
  around = [[] for _ in range(len(verts))]
  for fi, f in enumerate(faces):
    for v in f:
      around[v].append(fi)
  around = [np.array(a, dtype=int) for a in around]
  seen, out_v, out_n, out_f = {}, [], [], np.empty_like(faces)
  for fi, f in enumerate(faces):
    for c, v in enumerate(f):
      near = around[v]
      n = area_n[near[unit[near] @ unit[fi] >= CREASE_COS]].sum(axis=0)
      n = n / np.linalg.norm(n)
      key = (int(v), *np.round(n, 2).tolist())
      if key not in seen:
        seen[key] = len(out_v)
        out_v.append(verts[v])
        out_n.append(n)
      out_f[fi, c] = seen[key]
  return np.array(out_v), np.array(out_n), out_f


def write_model(m: mujoco.MjModel, path: str) -> None:
  meshes = []
  for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
      continue
    k = int(m.geom_dataid[g])
    va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    verts = m.mesh_vert[va:va + vn].astype(np.float64) @ rot.reshape(3, 3).T + m.geom_pos[g]  # body frame
    v, n, f = shade(verts, m.mesh_face[fa:fa + fn])
    mat = int(m.geom_matid[g])
    rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
    # The mirror turns triangles inside out; swapping two corners turns them back.
    meshes.append((int(m.geom_bodyid[g]) - 1, m.mesh(k).name, rgba,
                   to_unity_vec(v), to_unity_vec(n), f[:, [0, 2, 1]]))
  bodies = [m.body(b).name for b in range(1, m.nbody) if m.body(b).name != "terrain"]
  with open(path, "wb") as fh:
    def text(s: str):
      b = s.encode()
      assert len(b) < 128
      fh.write(bytes([len(b)]) + b)  # the layout C#'s BinaryReader.ReadString expects
    fh.write(b"G1MD" + struct.pack("<ii", VERSION, len(bodies)))
    for b in bodies:
      text(b)
    fh.write(struct.pack("<i", len(meshes)))
    for body, name, rgba, v, n, f in meshes:
      fh.write(struct.pack("<i", body))
      text(name)
      fh.write(np.asarray(rgba, "<f4").tobytes() + struct.pack("<ii", len(v), f.size))
      fh.write(v.astype("<f4").tobytes() + n.astype("<f4").tobytes() + f.astype("<i4").tobytes())
  print(f"{path}: {len(bodies)} bodies, {len(meshes)} meshes, {sum(len(x[5]) for x in meshes):,} triangles, "
        f"{os.path.getsize(path) / 1e6:.1f} MB")


# ---- motion ----

def parse_script(s: str) -> list[tuple[tuple[float, ...], float]]:
  out = []
  for part in filter(None, (p.strip() for p in s.split(";"))):
    try:
      cmd, secs = part.split(":")
      vx, vy, wz = (float(x) for x in cmd.split(","))
      out.append(((vx, vy, wz), float(secs)))
    except ValueError:
      raise SystemExit(f'bad --script part "{part}": expected "vx,vy,turn_rate:seconds"') from None
  return out


def record(args, script) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray, np.ndarray, float]:
  import torch
  import sim.g1_velocity as g1v
  import sim.g1_rough  # noqa: F401
  from sim.g1_rough import terrain as terrain_lib
  from mujoco_playground._src.rl import env_registry
  from mujoco_playground._src.rl.rsl_rl import checkpoint, vecenv_wrapper
  from rsl_rl import runners

  dt, limits = g1v.task.CONTROL_DT, g1v.task.COMMAND_RANGES
  entry = env_registry.get(args.env)
  env = entry.env_builder(nworld=1, device="cpu", play=True, fixed_command=[0.0, 0.0, 0.0],
                          terrain_level=0, episode_length_secs=sum(s for _, s in script) + 5.0)
  env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
  cfg = dataclasses.replace(entry.runner_cfg)
  cfg.nworld = 1
  with contextlib.redirect_stdout(io.StringIO()):
    runner = runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device="cpu")
  runner.load(checkpoint.read_checkpoint(args.checkpoint), map_location="cpu")
  policy = runner.get_inference_policy(device="cpu")
  sim = env.unwrapped.device_layer.sim
  producer = env.unwrapped.task_layer.get_component_by_name("velocity_command")
  m = sim.mj_model
  root = int(m.joint("floating_base_joint").qposadr[0])
  sim.data.qpos[0, root:root + 2] = torch.tensor(START_XY, dtype=sim.data.qpos.dtype)
  ground = terrain_lib.TerrainLookup(terrain_lib.generate(terrain_lib.TerrainConfig()), "cpu")
  qpos, cmds = [], []
  obs = env.get_observations()
  for cmd, secs in script:
    cmd = [min(max(c, limits[k][0]), limits[k][1]) for c, k in zip(cmd, ("vx", "vy", "wz"))]
    for _ in range(int(round(secs / dt))):
      producer.command[0] = torch.tensor(cmd, dtype=producer.command.dtype)
      with torch.inference_mode():
        obs, _, dones, _ = env.step(policy(obs))
      if bool(dones[0]):
        raise SystemExit(f"the robot fell after {len(qpos) * dt:.1f} s; nothing exported")
      if float(ground(sim.data.qpos[:1, root:root + 2].float()).abs().max()) > 0.005:
        raise SystemExit(f"the robot walked off the flat area after {len(qpos) * dt:.1f} s (Unity's floor "
                         "is flat, so its feet would sink or float); use a shorter or curvier --script")
      qpos.append(sim.data.qpos[0].double().numpy().copy())
      cmds.append(cmd)
  env.close()
  robot = [b for b in range(1, m.nbody) if m.body(b).name != "terrain"]
  d = mujoco.MjData(m)
  pos, quat = [], []
  for q in qpos:  # plain MuJoCo turns joint angles into body poses
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    pos.append(d.xpos[robot].copy())
    quat.append(d.xquat[robot].copy())
  pos, quat = np.array(pos), np.array(quat)
  pos[..., :2] -= pos[0, 0, :2].copy()  # start at the origin (the terrain tile sits elsewhere)
  return m, pos, quat, np.array(cmds), dt


def write_replay(path, pos, quat, cmds, dt) -> None:
  poses = np.concatenate([to_unity_vec(pos), to_unity_quat(quat)], axis=-1)  # (frame, body, 7)
  with open(path, "wb") as fh:
    fh.write(b"G1RP" + struct.pack("<iiif", VERSION, len(poses), poses.shape[1], dt))
    fh.write(cmds.astype("<f4").tobytes() + poses.astype("<f4").tobytes())
  end = pos[-1, 0]
  print(f"{path}: {len(poses)} frames ({len(poses) * dt:.0f} s), {os.path.getsize(path) / 1e6:.1f} MB; "
        f"ends {end[0]:+.1f} m forward, {end[1]:+.1f} m left of the start")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", default="policies/v15_r4_4996.pt")
  ap.add_argument("--env", default="G1VelocityRough")
  ap.add_argument("--script", default=DEFAULT_SCRIPT)
  ap.add_argument("--out", default="runs/unity")
  args = ap.parse_args()
  m, pos, quat, cmds, dt = record(args, parse_script(args.script))
  os.makedirs(args.out, exist_ok=True)
  write_model(m, os.path.join(args.out, "g1_model.bytes"))
  write_replay(os.path.join(args.out, "g1_replay.bytes"), pos, quat, cmds, dt)


if __name__ == "__main__":
  main()
