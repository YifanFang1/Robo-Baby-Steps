"""G1 rough-ground velocity walking (v1.5). Importing this registers "G1VelocityRough"."""

from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import env_rl_config

from . import task

ENV_ID = "G1VelocityRough"

try:
  env_registry.get(ENV_ID)
except ValueError:
  env_registry.register(
      ENV_ID,
      env_rl_config.G1WholeBodyTrackingRslRlOnPolicyRunnerCfg(),  # same PPO settings as v1
      env_cfg_fn=task.g1_rough_env,
  )
