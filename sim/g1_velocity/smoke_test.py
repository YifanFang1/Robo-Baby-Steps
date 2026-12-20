"""CPU smoke test for G1VelocityWalk. Run before spending any GPU time.

Builds the env, holds the default pose (zero actions) for 2 s, and prints the
observation sizes, each reward term, termination status and foot/base heights.

  python sim/g1_velocity/smoke_test.py                       # v1 (default)
  python sim/g1_velocity/smoke_test.py --env G1VelocityRough \
      --kwargs '{"terrain_level": 5}'                          # v1.5 on a mid-difficulty tile
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402
import sim.g1_velocity as g1v  # noqa: E402
import sim.g1_rough  # noqa: E402,F401
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--env", default=g1v.ENV_ID)
ap.add_argument("--kwargs", default="{}", help="extra env options as JSON")
args = ap.parse_args()
entry = env_registry.get(args.env)
env = entry.env_builder(nworld=2, device="cpu", play=True, fixed_command=[0.5, 0.0, 0.0], **json.loads(args.kwargs))
env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)

features = {}
tl = env.unwrapped.task_layer
orig = tl.check_for_termination
def hook(f):
  features.clear()
  features.update({k: v for k, v in f.items() if k.startswith(("loco/", "cmd/"))})
  return orig(f)
tl.check_for_termination = hook

obs = env.get_observations()
print({k: tuple(v.shape) for k, v in obs.items()})
sums, steps, done_at = {}, 100, None
for i in range(steps):
  obs, rew, dones, extras = env.step(torch.zeros(2, env.num_actions))
  for k, v in extras["reward_terms_per_world"].items():
    sums[k] = sums.get(k, 0.0) + float(v[0])
  if i in (0, 4):
    print(f"step {i}: base_height={features['loco/base_height'][0]:.3f} "
          f"feet_height={features['loco/feet_height'][0].tolist()} "
          f"feet_contact={features['loco/feet_contact'][0].tolist()} "
          f"gravity={features['loco/projected_gravity'][0].tolist()}"
          + (f" phase_obs={features['cmd/phase_obs'][0].tolist()}" if "cmd/phase_obs" in features else ""))
  if done_at is None and bool(dones[0]):
    done_at = i
print("\nmean per-step reward term (world 0, zero actions = stand still while commanded 0.5 m/s):")
for k, v in sorted(sums.items()):
  print(f"  {k:22s} {v / steps:+.4f}")
print("terminated at step:", done_at, "(None = stayed up for 2 s)")
print("command:", features["cmd/velocity"][0].tolist(), "| base vel:", features["loco/base_lin_vel_b"][0].tolist())
