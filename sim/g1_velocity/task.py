"""G1 velocity-command walking task (v1: reward-shaped, no motion prior).

The policy gets a commanded base velocity [vx, vy, yaw_rate] and a gait clock,
and is rewarded for matching the command while stepping in an alternating gait.
Reward recipe adapted from Unitree's public G1 rl_gym velocity task, extended to
the 29-DoF G1 (waist and arms penalized for drifting from the default pose).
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
import torch

from . import command
from . import mdp

CONTROL_DT = 0.02
SIM_DT = 0.005
DECIMATION = int(round(CONTROL_DT / SIM_DT))

COMMAND_RANGES = {"vx": (-0.5, 1.0), "vy": (-0.3, 0.3), "wz": (-0.5, 0.5)}
PUSH_RANGE = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
FOOT_FRICTION_RANGE = (0.3, 1.2)
COM_OFFSET_RANGES = {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}

# Ankle-roll-link origin height when the foot is flat on the ground. Measured by
# sim/g1_velocity/smoke_test.py; update if the smoke test reports otherwise.
FOOT_REST_HEIGHT = 0.035
BASE_HEIGHT_TARGET = 0.75
GAIT_PERIOD_S = 0.8
STANCE_RATIO = 0.55

HIP_ROLL_YAW = [g1_device.JOINT_NAMES.index(n) for n in (
    "left_hip_roll_joint", "left_hip_yaw_joint", "right_hip_roll_joint", "right_hip_yaw_joint")]
UPPER_BODY = list(range(g1_device.JOINT_NAMES.index("waist_yaw_joint"), g1_device.NUM_JOINTS))


def g1_velocity_env(
    episode_length_secs: float = 20.0,
    play: bool = False,
    fixed_command: tuple[float, float, float] | None = None,
    xml_uri: str | None = None,
) -> config.Environment:
  """Environment config.

  Args:
    episode_length_secs: Episode timeout.
    play: Evaluation mode: no observation noise, pushes, reset randomization
      or command resampling surprises (a fixed `fixed_command` if given).
    fixed_command: Fixed [vx, vy, yaw_rate] for every episode (play / evaluation).
    xml_uri: Optional G1 MJCF override.
  """
  nj = g1_device.NUM_JOINTS
  default_q = torch.tensor(g1_device.KNEES_BENT_JOINT_POS, dtype=torch.float32)
  base_scene = g1_scene.g1_scene_spec(xml_uri)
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
          device.ContactSensorDevice, fields=("found", "force"), history_length=DECIMATION).configure_spec(
          objtype="xbody", objname=(g1_device.ROOT_BODY_NAME,), reftype="xbody",
          refname=g1_device.ROOT_BODY_NAME, reduce="none", num=1),
  }

  velocity_command = config.Component(
      command.VelocityCommandProducer,
      ranges=COMMAND_RANGES,
      standing_prob=0.0 if play else 0.1,
      fixed_command=tuple(fixed_command) if fixed_command is not None else None,
      gait_period_s=GAIT_PERIOD_S,
      step_dt=CONTROL_DT,
  )
  action_history_comp = config.Component(
      action_history.ActionHistory, key="action", history_length=1, feature_shape=(nj,))
  action_scale = config.Component(
      processors.TransformActions, input_key="action", output_key="robot/ctrl",
      scale=g1_device.ACTION_SCALE_VECTOR, offset=g1_device.KNEES_BENT_JOINT_POS)

  R = config.Reward
  rewards = {
      # task
      "track_lin_vel_xy": R(mdp.track_lin_vel_xy, std=0.5, weight=1.0),
      "track_ang_vel_z": R(mdp.track_ang_vel_z, std=0.5, weight=0.5),
      "alive": R(mdp.alive, weight=0.15),
      # gait
      "gait_contact": R(mdp.gait_contact, stance_ratio=STANCE_RATIO, weight=0.18),
      "feet_swing_height": R(mdp.feet_swing_height, target=0.08, rest_height=FOOT_REST_HEIGHT, weight=-20.0),
      "feet_slip": R(mdp.feet_slip, weight=-0.2),
      # stability
      "lin_vel_z": R(mdp.lin_vel_z_l2, weight=-2.0),
      "ang_vel_xy": R(mdp.ang_vel_xy_l2, weight=-0.05),
      "flat_orientation": R(mdp.flat_orientation_l2, weight=-1.0),
      "base_height": R(mdp.base_height_l2, target=BASE_HEIGHT_TARGET, weight=-10.0),
      # regularization
      "action_rate": R(tracking_mdp.reward_action_rate_l2, action_key="action",
                       history_key="action_history", weight=-0.01),
      "joint_limit": R(tracking_mdp.reward_joint_pos_limits, soft_joint_pos_limits=soft_limits,
                       qpos_key="robot/joint_pos", weight=-5.0),
      "self_collisions": R(tracking_mdp.reward_self_collision, sensor_key="self_collision/force_history",
                           force_threshold=10.0, weight=-1.0),
      "hip_deviation": R(mdp.joint_deviation_l2, default_joint_pos=default_q,
                         joint_indexes=HIP_ROLL_YAW, weight=-1.0),
      "upper_body_deviation": R(mdp.joint_deviation_l2, default_joint_pos=default_q,
                                joint_indexes=UPPER_BODY, weight=-0.1),
  }

  terminations = {
      "base_too_low": config.Term(mdp.term_base_too_low, min_height=0.35),
      "bad_orientation": config.Term(mdp.term_bad_orientation, max_tilt_cos=0.5),
  }

  metrics = {
      "loco/lin_vel_error": config.Metric(mdp.metric_lin_vel_error, reduce="last"),
      "loco/ang_vel_error": config.Metric(mdp.metric_ang_vel_error, reduce="last"),
  }

  def proprio(with_noise: bool) -> dict:
    n = (lambda lo: {"noise": noise.uniform(-lo, lo)}) if with_noise else (lambda lo: {})
    return {
        "command": config.Obs("cmd/velocity").configure(output_shape=(3,)),
        "gait_phase": config.Obs("cmd/phase_obs").configure(output_shape=(2,)),
        "base_ang_vel": config.Obs("loco/base_ang_vel_b").configure(output_shape=(3,), **n(0.2)),
        "projected_gravity": config.Obs("loco/projected_gravity").configure(output_shape=(3,), **n(0.05)),
        "joint_pos": config.Obs(mdp.obs_joint_pos_rel, default_joint_pos=default_q).configure(
            output_shape=(nj,), **n(0.01)),
        "joint_vel": config.Obs("robot/joint_vel").configure(output_shape=(nj,), **n(0.5)),
        "actions": config.Obs("action").configure(output_shape=(nj,)),
    }

  critic_terms = proprio(with_noise=False)
  critic_terms.update({
      "base_lin_vel": config.Obs("loco/base_lin_vel_b").configure(output_shape=(3,)),
      "base_height": config.Obs(mdp.obs_base_height).configure(output_shape=(1,)),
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
                          pattern="torso_link", noise=noise.uniform_per_axis(COM_OFFSET_RANGES)),
              config.Term(model_randomization.randomize_field, trigger="startup", field="geom_friction",
                          pattern=g1_device.FOOT_GEOM_REGEX,
                          noise=noise.uniform_per_axis({0: FOOT_FRICTION_RANGE}, op="replace")),
          ],
      ),
      "velocity_reset": config.Component(
          command.VelocityCommandResetter,
          joint_names=g1_device.JOINT_NAMES,
          default_joint_pos=g1_device.KNEES_BENT_JOINT_POS,
          root_pos=g1_device.KNEES_BENT_ROOT_POS,
          joint_noise=0.0 if play else 0.05,
          yaw_range=0.0 if play else 3.14159,
          root_vel_range=0.0 if play else 0.1,
          resample_interval_s=(1e9, 1e9) if play else (4.0, 8.0),
          control_timestep=CONTROL_DT,
      ),
  }
  if not play:
    resetters["push_robot"] = config.Component(
        tracking_reset.PushRobotResetter, velocity_range=PUSH_RANGE,
        interval_range_s=(5.0, 10.0), control_timestep=CONTROL_DT)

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
      sim=config.Sim(control_timestep=CONTROL_DT, simulation_timestep=SIM_DT, nconmax=35, njmax=350),
      episode_length_secs=episode_length_secs,
  )
