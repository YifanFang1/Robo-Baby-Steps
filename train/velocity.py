"""Train or play the G1 velocity-command task with Playground's RSL-RL scripts.

Registers G1VelocityWalk (v1, the default), G1VelocityRough (v1.5) and G1GetUp (v1.75; pass
--env=<id>), then hands off to `playground train/play rsl_rl`, so
every flag those commands accept works here too.

  python train/velocity.py train --device=cpu --overrides='{"nworld": 64, "max_iterations": 5}'
  python train/velocity.py play --resume_path=runs/.../model_XXXX.pt --device=cpu \
      --env_overrides='{"play": true, "fixed_command": [0.5, 0.0, 0.0]}'
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim.g1_velocity  # noqa: E402,F401  (registers G1VelocityWalk, v1)
import sim.g1_rough  # noqa: E402,F401  (registers G1VelocityRough, v1.5)
import sim.g1_getup  # noqa: E402,F401  (registers G1GetUp, v1.75)
from absl import app  # noqa: E402

if len(sys.argv) < 2 or sys.argv[1] not in ("train", "play"):
  sys.exit("usage: python train/velocity.py {train|play} [flags]")
mode = sys.argv.pop(1)
if not any(a.startswith("--env=") for a in sys.argv):
  sys.argv.append(f"--env={sim.g1_velocity.ENV_ID}")

if mode == "train":
  from mujoco_playground.rl.rsl_rl import train as entry
else:
  from mujoco_playground.rl.rsl_rl import play as entry
app.run(entry.main)
