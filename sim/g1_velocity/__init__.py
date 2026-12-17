"""G1 velocity-command walking task. Importing this module registers it as "G1VelocityWalk"."""

from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import env_rl_config

from . import task

ENV_ID = "G1VelocityWalk"

try:
  env_registry.get(ENV_ID)
except ValueError:
  env_registry.register(
      ENV_ID,
      env_rl_config.G1WholeBodyTrackingRslRlOnPolicyRunnerCfg(),  # same PPO settings as the baseline
      env_cfg_fn=task.g1_velocity_env,
  )
