"""G1 getting up after a fall (v1.75): a separate policy from walking.

Every episode starts lying on the ground in a random fallen pose (fallen_poses.npz, made
by poses.py) and lasts 10 s with no early ending: the robot has to get itself up and stay
up. Trained from scratch; the walking policies (v1, v1.5) are untouched. A simple switch
(later, in code) hands control to the walking policy once this one has the robot standing.

What differs from the walking tasks:
  - no fall terminations (the robot starts fallen)
  - no upper-body / hip "stay near the default pose" penalties: the arms must push off
  - extra penalties on joint speed and body spin, so it doesn't learn violent flips
  - the assist: an upward pelvis force that fades on a curriculum (see command.py)
  - bigger contact buffers: a lying robot touches the ground in many places at once
Policy inputs: body rotation speed, gravity direction, joint angles and speeds, last
action (93 numbers; no command or gait clock). The critic also sees pelvis height and
speed, head height, foot contacts and the current assist force.
"""

import os

from mujoco_playground.robots.g1.sim import device as g1_device
from mujoco_playground.robots.g1.sim import scene as g1_scene
from mujoco_playground.tasks.whole_body.tracking import mdp as tracking_mdp
from mujoco_playground.tasks.whole_body.tracking import motion_command
from reaf.simulation import torch as device
from reaf.simulation.torch import action_history
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import mujoco_types
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors
from reaf.simulation.torch import resetter as common_resetter
import torch

from sim.g1_velocity import mdp as v1_mdp
from sim.g1_velocity import task as v1
from . import command
from . import mdp

POSES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fallen_poses.npz")
EASY_POSES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "easy_poses.npz")


def g1_getup_env(
    episode_length_secs: float = 10.0,
    play: bool = False,
    assist: bool = True,
    assist_start_n: float = 200.0,
    assist_step_n: float = 10.0,
    head_height_weight: float = 1.0,
    upright_weight: float = 0.5,
    stand_pose_weight: float = 0.5,
    rise_weight: float = 0.0,
    assist_cutoff: float = 0.65,
    easy_prob: float = 0.0,
    fast_body_weight: float = 0.0,
    fast_joints_weight: float = 0.0,
    slow_ramp_steps: int = 0,
    action_rate_weight: float = -0.01,
    joint_vel_weight: float = -1e-3,
    ang_vel_weight: float = -0.02,
    self_collision_weight: float = -0.1,
    poses_path: str = POSES_PATH,
    xml_uri: str | None = None,
    fixed_command=None,  # accepted and ignored, so the shared eval/play tools can pass it
) -> config.Environment:
  """Environment config.

  Args:
    episode_length_secs: Episode length; every episode runs to the end (no falls end it).
    play: Evaluation mode: no observation noise, no assist, no randomization of the
      model (fallen poses and headings are still random).
    assist: Upward pelvis force on a fading curriculum (training only).
    assist_start_n: Starting force in N (the robot weighs ~33 kg = ~330 N, so 200 N
      carries about 60% of its weight). It moves down/up by assist_step_n after each
      round of episodes when the success rate is above 80% / below 30%.
    head_height_weight, upright_weight, stand_pose_weight: the three task rewards in mdp.py.
    rise_weight: Extra reward for going from a tall kneel to standing (mdp.rise; 0 = off).
    assist_cutoff: Pelvis height in m above which the assist switches off.
    easy_prob: Share of training episodes that start in a squat or half-kneel
      (easy_poses.npz) instead of fallen. Always 0 in play.
    Defaults of these three reproduce run 1 (2026-12-25), which stopped at a tall kneel.
    Run 2 uses rise_weight=2, assist_cutoff=2 (the lift stays on while standing and only
    the curriculum removes it), easy_prob=0.33, and PPO entropy_coef 0.01 (was 0.005).
    fast_body_weight, fast_joints_weight: Penalties on pelvis/torso speed above 0.5 m/s and
      joint speed above 4 rad/s (0 = off). Run 2 stands up in ~0.5 s, too violent for a
      real robot; run 3 fine-tunes it with these.
    slow_ramp_steps: Ramp those two penalties from 0 to full over this many control steps
      (24 per training iteration). 0 = full strength from the start.
    action_rate_weight, joint_vel_weight, ang_vel_weight: smoothness penalties. The action
      rate weight matches walking's -0.01: at -0.05 early random motion cost more per step
      than standing earns, which would teach the robot to lie still. Smooth out jerky
      motion in a later fine-tuning run by raising it.
    self_collision_weight: Penalty on the robot touching itself. Lighter than walking's
      -1.0: lying and pushing up, limbs touch the body far more often (~0.9 of steps in
      the first check vs. almost never while walking).
    poses_path: Pool of fallen starting poses (sim/g1_getup/poses.py).
    xml_uri: Optional G1 MJCF override.
  """
  del fixed_command
  nj = g1_device.NUM_JOINTS
  default_q = torch.tensor(g1_device.KNEES_BENT_JOINT_POS, dtype=torch.float32)
  base_scene = g1_scene.g1_scene_spec(xml_uri)  # flat floor (geom "terrain")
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

  state = config.Component(
      command.GetUpProducer,
      ranges=v1.COMMAND_RANGES,
      standing_prob=0.0,
      fixed_command=(0.0, 0.0, 0.0),  # unused; the producer is kept for its body features
      gait_period_s=1.0,
      step_dt=v1.CONTROL_DT,
      slow_ramp_steps=0 if play else slow_ramp_steps,
  )
  action_history_comp = config.Component(
      action_history.ActionHistory, key="action", history_length=1, feature_shape=(nj,))
  action_scale = config.Component(
      processors.TransformActions, input_key="action", output_key="robot/ctrl",
      scale=g1_device.ACTION_SCALE_VECTOR, offset=g1_device.KNEES_BENT_JOINT_POS)

  R = config.Reward
  rewards = {
      "head_height": R(mdp.head_height, weight=head_height_weight),
      "upright": R(mdp.upright, weight=upright_weight),
      "stand_pose": R(mdp.stand_pose, default_joint_pos=default_q, weight=stand_pose_weight),
      "action_rate": R(tracking_mdp.reward_action_rate_l2, action_key="action",
                       history_key="action_history", weight=action_rate_weight),
      "joint_vel": R(mdp.joint_vel_l2, weight=joint_vel_weight),
      "ang_vel": R(mdp.ang_vel_l2, weight=ang_vel_weight),
      "joint_limit": R(tracking_mdp.reward_joint_pos_limits, soft_joint_pos_limits=soft_limits,
                       qpos_key="robot/joint_pos", weight=-5.0),
      "self_collisions": R(tracking_mdp.reward_self_collision, sensor_key="self_collision/force_history",
                           force_threshold=10.0, weight=self_collision_weight),
  }

  if rise_weight:
    rewards["rise"] = R(mdp.rise, weight=rise_weight)

  if fast_body_weight:
    rewards["fast_body"] = R(mdp.fast_body, weight=fast_body_weight)
  if fast_joints_weight:
    rewards["fast_joints"] = R(mdp.fast_joints, weight=fast_joints_weight)

  metrics = {
      "getup/peak_speed": config.Metric(mdp.metric_body_speed, reduce="last"),
      "getup/slow_ramp": config.Metric(mdp.metric_slow_ramp, reduce="last"),
      "getup/head_height": config.Metric(mdp.metric_head_height, reduce="last"),
      "getup/standing": config.Metric(mdp.metric_standing, reduce="last"),
      "getup/assist_n": config.Metric(mdp.metric_assist, reduce="last"),
      "getup/success_rate": config.Metric(mdp.metric_success_rate, reduce="last"),
  }

  def proprio(with_noise: bool) -> dict:
    n = (lambda lo: {"noise": noise.uniform(-lo, lo)}) if with_noise else (lambda lo: {})
    return {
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
      "head_height": config.Obs(mdp.obs_head_height).configure(output_shape=(1,)),
      "feet_contact": config.Obs("loco/feet_contact").configure(output_shape=(2,)),
      "assist": config.Obs(mdp.obs_assist).configure(output_shape=(1,)),
  })
  observations = {
      "policy": config.ObsGroup(terms=proprio(with_noise=True), enable_noise=not play),
      "critic": config.ObsGroup(terms=critic_terms, enable_noise=False),
  }

  resetters = {
      "getup_reset": config.Component(
          command.GetUpResetter,
          poses_path=poses_path,
          assist_start_n=assist_start_n if (assist and not play) else 0.0,
          assist_step_n=assist_step_n,
          assist_cutoff=assist_cutoff,
          easy_poses_path=EASY_POSES_PATH,
          easy_prob=0.0 if play else easy_prob,
          joint_names=g1_device.JOINT_NAMES,
          default_joint_pos=g1_device.KNEES_BENT_JOINT_POS,
          root_pos=g1_device.KNEES_BENT_ROOT_POS,
          joint_noise=0.0,
          yaw_range=3.14159,
          root_vel_range=0.0,
          resample_interval_s=(1e9, 1e9),
          control_timestep=v1.CONTROL_DT,
      ),
  }
  if not play:
    resetters["domain_randomization"] = config.Component(
        common_resetter.DomainRandomizationResetter,
        terms=[
            config.Term(model_randomization.randomize_field, trigger="startup", field="body_ipos",
                        pattern="torso_link", noise=noise.uniform_per_axis(v1.COM_OFFSET_RANGES)),
            config.Term(model_randomization.randomize_field, trigger="startup", field="geom_friction",
                        pattern=g1_device.FOOT_GEOM_REGEX,
                        noise=noise.uniform_per_axis({0: v1.FOOT_FRICTION_RANGE}, op="replace")),
        ],
    )

  return config.Environment(
      base_scene=base_scene,
      device_layer=config.DeviceLayer(devices=devices),
      task_layer=config.TaskLayer(
          command_processors={"action_scale": action_scale},
          feature_producers={"velocity_command": state},
          command_feature_producers={"action_history": action_history_comp},
          rewards=rewards,
          metrics=metrics,
          terminations={},
      ),
      observation_adapter=observations,
      resetters=resetters,
      # Lying on the floor makes many contacts at once (back, arms, legs, head).
      sim=config.Sim(control_timestep=v1.CONTROL_DT, simulation_timestep=v1.SIM_DT, nconmax=300, njmax=3000),
      episode_length_secs=episode_length_secs,
  )
