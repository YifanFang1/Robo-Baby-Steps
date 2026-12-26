"""G1 rough-ground velocity walking (v1.5).

Same policy inputs, commands and core rewards as v1 (sim/g1_velocity/task.py,
which is untouched), plus:
  - terrain: heightfield of bumps, mounds and pits with a difficulty curriculum
  - sustained horizontal forces on the torso, on top of v1's quick shoves
  - steady-head penalty (torso rotation speed, excluding commanded turns)
  - stand-still mode on zero commands (no marching in place)
  - speed-dependent gait rhythm (1.2 s cycle when slow -> 0.9 s at 1 m/s) for longer strides
"""

from mujoco_playground.robots.g1.sim import device as g1_device
from mujoco_playground.robots.g1.sim import scene as g1_scene
from mujoco_playground.tasks.whole_body.tracking import mdp as tracking_mdp
from mujoco_playground.tasks.whole_body.tracking import motion_command
from mujoco_playground.tasks.whole_body.tracking import reset as tracking_reset
from reaf.simulation import torch as device
from reaf.simulation.torch import action_history
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import mujoco_types
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors
from reaf.simulation.torch import resetter as common_resetter
import mujoco
import torch

from sim.g1_velocity import mdp as v1_mdp
from sim.g1_velocity import task as v1
from . import command
from . import mdp
from . import terrain as terrain_lib

TERRAIN = terrain_lib.TerrainConfig()
GAIT_PERIOD_SLOW_S = 1.2
GAIT_PERIOD_FAST_S = 0.9
FORCE_MAX_N = 40.0
HEAD_STABILITY_WEIGHT = -0.1
STAND_STILL_WEIGHT = -0.01


def _scene(terrain: terrain_lib.Terrain, xml_uri: str | None) -> mujoco.MjSpec:
  spec = g1_scene.g1_robot_spec(xml_uri)
  g1_scene._apply_tracking_mujoco_options(spec)  # pylint: disable=protected-access
  terrain_lib.add_to_spec(spec, terrain, name="terrain")
  spec.worldbody.add_light(pos=[0.0, 0.0, 1.5], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  return spec


def g1_rough_env(
    episode_length_secs: float = 20.0,
    play: bool = False,
    fixed_command: tuple[float, float, float] | None = None,
    terrain_level: int | None = None,
    curriculum: bool = True,
    forces: bool = True,
    head_stability_weight: float = HEAD_STABILITY_WEIGHT,
    stand_still_weight: float = STAND_STILL_WEIGHT,
    stand_pose_weight: float = 0.0,
    standing_prob: float = 0.1,
    yaw_track_weight: float = 0.5,
    track_lin_weight: float = 1.0,
    track_std: float = 0.5,
    air_time_weight: float = 0.0,
    air_time_target: float = 0.4,
    heading_prob: float = 0.0,
    force_max_n: float = FORCE_MAX_N,
    fall_penalty: float = 0.0,
    shove_max: float = 0.5,
    shove_ease_s: float = 0.0,
    stand_reward_weight: float = 0.0,
    ramp_steps: int = 0,
    end_on_fall: bool = True,
    xml_uri: str | None = None,
) -> config.Environment:
  """Environment config.

  Args:
    episode_length_secs: Episode timeout.
    play: Evaluation mode: no observation noise, shoves, sustained forces, reset
      randomization or command changes.
    fixed_command: Fixed [vx, vy, yaw_rate] (play / evaluation).
    terrain_level: Spawn every robot on this difficulty level (0 = flat) and turn
      the curriculum off. None = curriculum.
    curriculum: Move robots between levels by performance (training).
    forces: Sustained torso forces on/off (training; always off in play).
    head_stability_weight, stand_still_weight: weights of the two new rewards
      (set 0 to switch one off for an ablation).
    stand_pose_weight: Penalty on joint distance from the default (knees-bent) pose while
      the command is "stand still" (0 = off). The stand_still term only penalizes joint
      speed, which says nothing about which pose to hold.
    standing_prob: Share of sampled commands that are "stand still" (training only).
    yaw_track_weight: Weight of the yaw-rate tracking reward (v1 and the first v1.5 runs: 0.5).
    track_lin_weight: Weight of the xy-velocity tracking reward (v1: 1.0).
    track_std: Width of both tracking rewards, exp(-error^2 / std^2). Smaller = stricter:
      with 0.5 a 0.1 m/s miss still earns 96%; with 0.25 it earns 85%. Run 5 (2026-12-21,
      from model_4996) uses 0.25 with track_lin_weight 2.0, because run 4 traded precision
      for safety (lin_err 0.124 vs v1 0.04).
    force_max_n: Largest sustained torso force in N.
    Defaults of these four reproduce the original v1.5 config. Run 3 (2026-12-21, continued
    from the warm-start model_2998) uses stand_pose_weight=-0.2, standing_prob=0.25,
    yaw_track_weight=1.0, force_max_n=25: that policy tipped over within 0.5 s when told to
    stand, drifted ~0.15 rad/s in heading, and recovered worse from shoves than v1.
    fall_penalty: Weight of a one-time penalty on the step a fall ends the episode
      (negative, e.g. -200; 0 = off). Without it falling only stops the rewards.
    shove_max: Largest quick shove in m/s per axis (v1 and earlier v1.5 runs: 0.5).
    shove_ease_s: Seconds after each shove during which the steady-head penalty is off, so
      it doesn't fight the torso motion needed to recover (0 = off).
    stand_reward_weight: Weight of two positive standing rewards (joints still, default pose
      held) while the command is "stand still" (0 = off). Replaces the penalties
      stand_still_weight / stand_pose_weight, which should then be 0.
    Run 4 (2026-12-21, from model_3997): fall_penalty=-200, shove_max=1.0, shove_ease_s=1.0,
    stand_reward_weight=0.5, stand_still_weight=0, stand_pose_weight=0, standing_prob=0.25,
    yaw_track_weight=1.0, force_max_n=25.
    air_time_weight, air_time_target: Step-length reward (mdp.feet_air_time): on each
      touchdown, (seconds in the air - target); penalizes shuffling, rewards real steps.
      0 = off. Run 6 (2026-12-22, from run 4's model_4996): track_std 0.34 with both
      tracking weights 1.0, plus this term, because run 5 (track_std 0.25, speed weight
      2.0) shuffled at 4-6 steps/s and stopped turning in place.
    heading_prob: Share of moving commands given as a target heading (turn rate computed
      each step from the heading error, legged_gym's heading mode) instead of a fixed turn
      rate; trains heading holding and turning to a direction. 0 = off. Run 6 uses 0.5.
    ramp_steps: Ramp the sustained forces and the steady-head penalty from 0 to full
      strength over this many control steps (24 per training iteration, so 24000 =
      1000 iterations). 0 = full strength from the start. Use with a warm start from v1:
      from scratch, full-strength forces and head penalty taught the robot to stand
      still instead of walking (first v1.5 run, 2026-12-20).
    end_on_fall: End the episode when the robot falls. False lets a fallen robot stay down,
      for running the get-up policy in this environment (nav/recover.py).
    xml_uri: Optional G1 MJCF override.
  """
  nj = g1_device.NUM_JOINTS
  default_q = torch.tensor(g1_device.KNEES_BENT_JOINT_POS, dtype=torch.float32)
  terrain = terrain_lib.generate(TERRAIN)
  base_scene = _scene(terrain, xml_uri)
  robot_model = g1_scene.g1_robot_spec(xml_uri).compile()
  soft_limits = torch.tensor(
      mujoco_types.soft_joint_limits(robot_model, g1_device.JOINT_NAMES, g1_device.SOFT_JOINT_POS_LIMIT_FACTOR),
      dtype=torch.float32,
  )

  devices = {
      "robot": config.Component(
          device.ActuatorDevice, targets=list(g1_device.JOINT_NAMES), measurements=["joint_pos", "joint_vel"]),
      "body_tracking": config.Component(
          motion_command.BodyTrackingDevice, body_names=command.BODY_NAMES,
          imu_lin_vel_sensor=g1_device.IMU_LIN_VEL_SENSOR, imu_ang_vel_sensor=g1_device.IMU_ANG_VEL_SENSOR),
      "feet_contact": config.Component(device.ContactSensorDevice, fields=("found",)).configure_spec(
          objtype="body", objname=(command.BODY_NAMES[1], command.BODY_NAMES[2]),
          reftype="geom", refname="terrain", reduce="none", num=1),
      "self_collision": config.Component(
          device.ContactSensorDevice, fields=("found", "force"), history_length=v1.DECIMATION).configure_spec(
          objtype="xbody", objname=(g1_device.ROOT_BODY_NAME,), reftype="xbody",
          refname=g1_device.ROOT_BODY_NAME, reduce="none", num=1),
  }

  velocity_command = config.Component(
      command.RoughCommandProducer,
      terrain=terrain,
      ranges=v1.COMMAND_RANGES,
      standing_prob=0.0 if play else standing_prob,
      fixed_command=tuple(fixed_command) if fixed_command is not None else None,
      gait_period_s=GAIT_PERIOD_FAST_S,  # unused by v1.5's clock; kept for the parent class
      gait_period_slow_s=GAIT_PERIOD_SLOW_S,
      gait_period_fast_s=GAIT_PERIOD_FAST_S,
      step_dt=v1.CONTROL_DT,
      ramp_steps=0 if play else ramp_steps,
      heading_prob=0.0 if play else heading_prob,
  )
  action_history_comp = config.Component(
      action_history.ActionHistory, key="action", history_length=1, feature_shape=(nj,))
  action_scale = config.Component(
      processors.TransformActions, input_key="action", output_key="robot/ctrl",
      scale=g1_device.ACTION_SCALE_VECTOR, offset=g1_device.KNEES_BENT_JOINT_POS)

  R = config.Reward
  rewards = {
      "track_lin_vel_xy": R(v1_mdp.track_lin_vel_xy, std=track_std, weight=track_lin_weight),
      "track_ang_vel_z": R(v1_mdp.track_ang_vel_z, std=track_std, weight=yaw_track_weight),
      "alive": R(v1_mdp.alive, weight=0.15),
      "gait_contact": R(v1_mdp.gait_contact, stance_ratio=v1.STANCE_RATIO, weight=0.18),
      "feet_swing_height": R(v1_mdp.feet_swing_height, target=0.08, rest_height=v1.FOOT_REST_HEIGHT, weight=-20.0),
      "feet_slip": R(v1_mdp.feet_slip, weight=-0.2),
      "lin_vel_z": R(v1_mdp.lin_vel_z_l2, weight=-2.0),
      "ang_vel_xy": R(v1_mdp.ang_vel_xy_l2, weight=-0.05),
      "flat_orientation": R(v1_mdp.flat_orientation_l2, weight=-1.0),
      "base_height": R(v1_mdp.base_height_l2, target=v1.BASE_HEIGHT_TARGET, weight=-10.0),
      "action_rate": R(tracking_mdp.reward_action_rate_l2, action_key="action",
                       history_key="action_history", weight=-0.01),
      "joint_limit": R(tracking_mdp.reward_joint_pos_limits, soft_joint_pos_limits=soft_limits,
                       qpos_key="robot/joint_pos", weight=-5.0),
      "self_collisions": R(tracking_mdp.reward_self_collision, sensor_key="self_collision/force_history",
                           force_threshold=10.0, weight=-1.0),
      "hip_deviation": R(v1_mdp.joint_deviation_l2, default_joint_pos=default_q,
                         joint_indexes=v1.HIP_ROLL_YAW, weight=-1.0),
      "upper_body_deviation": R(v1_mdp.joint_deviation_l2, default_joint_pos=default_q,
                                joint_indexes=v1.UPPER_BODY, weight=-0.1),
  }
  if head_stability_weight:
    rewards["head_stability"] = R(mdp.head_stability, weight=head_stability_weight)
  if stand_still_weight:
    rewards["stand_still"] = R(mdp.stand_still, weight=stand_still_weight)
  if air_time_weight:
    rewards["feet_air_time"] = R(mdp.feet_air_time, target=air_time_target, weight=air_time_weight)
  if fall_penalty:
    rewards["fell"] = R(mdp.fell, weight=fall_penalty)
  if stand_reward_weight:
    rewards["stand_calm"] = R(mdp.stand_calm, weight=stand_reward_weight)
    rewards["stand_pose_reward"] = R(mdp.stand_pose_reward, default_joint_pos=default_q,
                                     weight=stand_reward_weight)
  if stand_pose_weight:
    rewards["stand_pose"] = R(mdp.stand_pose, default_joint_pos=default_q, weight=stand_pose_weight)

  terminations = {} if not end_on_fall else {
      "base_too_low": config.Term(v1_mdp.term_base_too_low, min_height=0.35),
      "bad_orientation": config.Term(v1_mdp.term_bad_orientation, max_tilt_cos=0.5),
  }

  metrics = {
      "loco/lin_vel_error": config.Metric(v1_mdp.metric_lin_vel_error, reduce="last"),
      "loco/ang_vel_error": config.Metric(v1_mdp.metric_ang_vel_error, reduce="last"),
      "loco/head_rp": config.Metric(mdp.metric_head_rp, reduce="last"),
      "loco/terrain_level": config.Metric(mdp.metric_terrain_level, reduce="last"),
      "loco/ramp": config.Metric(mdp.metric_ramp, reduce="last"),
  }

  def proprio(with_noise: bool) -> dict:
    n = (lambda lo: {"noise": noise.uniform(-lo, lo)}) if with_noise else (lambda lo: {})
    return {
        "command": config.Obs("cmd/velocity").configure(output_shape=(3,)),
        "gait_phase": config.Obs("cmd/phase_obs").configure(output_shape=(2,)),
        "base_ang_vel": config.Obs("loco/base_ang_vel_b").configure(output_shape=(3,), **n(0.2)),
        "projected_gravity": config.Obs("loco/projected_gravity").configure(output_shape=(3,), **n(0.05)),
        "joint_pos": config.Obs(v1_mdp.obs_joint_pos_rel, default_joint_pos=default_q).configure(
            output_shape=(nj,), **n(0.01)),
        "joint_vel": config.Obs("robot/joint_vel").configure(output_shape=(nj,), **n(0.5)),
        "actions": config.Obs("action").configure(output_shape=(nj,)),
    }

  critic_terms = proprio(with_noise=False)
  critic_terms.update({
      "base_lin_vel": config.Obs("loco/base_lin_vel_b").configure(output_shape=(3,)),
      "base_height": config.Obs(v1_mdp.obs_base_height).configure(output_shape=(1,)),
      "feet_contact": config.Obs("loco/feet_contact").configure(output_shape=(2,)),
  })
  observations = {
      "policy": config.ObsGroup(terms=proprio(with_noise=True), enable_noise=not play),
      "critic": config.ObsGroup(terms=critic_terms, enable_noise=False),
  }

  resetters = {
      "domain_randomization": config.Component(
          common_resetter.DomainRandomizationResetter,
          terms=[
              config.Term(model_randomization.randomize_field, trigger="startup", field="body_ipos",
                          pattern="torso_link", noise=noise.uniform_per_axis(v1.COM_OFFSET_RANGES)),
              config.Term(model_randomization.randomize_field, trigger="startup", field="geom_friction",
                          pattern=g1_device.FOOT_GEOM_REGEX,
                          noise=noise.uniform_per_axis({0: v1.FOOT_FRICTION_RANGE}, op="replace")),
          ],
      ),
      "velocity_reset": config.Component(
          command.RoughResetter,
          terrain=terrain,
          curriculum=curriculum and not play,
          fixed_level=terrain_level,
          force_max_n=0.0 if (play or not forces) else force_max_n,
          joint_names=g1_device.JOINT_NAMES,
          default_joint_pos=g1_device.KNEES_BENT_JOINT_POS,
          root_pos=g1_device.KNEES_BENT_ROOT_POS,
          joint_noise=0.0 if play else 0.05,
          yaw_range=0.0 if play else 3.14159,
          root_vel_range=0.0 if play else 0.1,
          resample_interval_s=(1e9, 1e9) if play else (4.0, 8.0),
          control_timestep=v1.CONTROL_DT,
          spawn_noise_m=0.0 if play else 0.3,
          episode_length_s=episode_length_secs,
      ),
  }
  if not play:
    shove_range = {"x": (-shove_max, shove_max), "y": (-shove_max, shove_max)}
    resetters["push_robot"] = config.Component(
        command.ShoveResetter, velocity_range=shove_range, ease_s=shove_ease_s,
        interval_range_s=(5.0, 10.0), control_timestep=v1.CONTROL_DT)

  return config.Environment(
      base_scene=base_scene,
      device_layer=config.DeviceLayer(devices=devices),
      task_layer=config.TaskLayer(
          command_processors={"action_scale": action_scale},
          feature_producers={"velocity_command": velocity_command},
          command_feature_producers={"action_history": action_history_comp},
          rewards=rewards,
          metrics=metrics,
          terminations=terminations,
      ),
      observation_adapter=observations,
      resetters=resetters,
      # Heightfield contacts need far bigger contact/constraint buffers than flat ground.
      sim=config.Sim(control_timestep=v1.CONTROL_DT, simulation_timestep=v1.SIM_DT, nconmax=120, njmax=1200),
      episode_length_secs=episode_length_secs,
  )
