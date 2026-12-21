"""Step-by-step trace of one robot under one fixed command: why did it fall?

Prints, every step: pelvis height above the ground, tilt (gravity z in the pelvis
frame; -1 = upright, termination above -0.5), forward speed, gait clock input,
foot contacts and the size of the policy's action. Stops at the first termination
and names which check fired.

--train_like runs with training conditions instead of play mode (observation noise, random
start pose and velocity, quick shoves; no sustained forces), and --episodes N repeats the
episode N times with one summary line each: does a behavior that fails in the clean eval
also fail under the conditions the policy was trained in?

  python train/trace_episode.py --checkpoint runs/.../model_2998.pt --env G1VelocityRough \\
      --env_kwargs '{"terrain_level": 0}' --cmd 0 0 0
"""
import argparse
import contextlib
import dataclasses
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import sim.g1_velocity as g1v  # noqa: E402
import sim.g1_rough  # noqa: E402,F401
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from rsl_rl import runners as rsl_rl_runners  # noqa: E402

MIN_HEIGHT, MAX_TILT_COS = 0.35, 0.5  # same thresholds as the tasks' terminations


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--env", default=g1v.ENV_ID)
  ap.add_argument("--env_kwargs", default="{}")
  ap.add_argument("--cmd", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "YAW"))
  ap.add_argument("--steps", type=int, default=150, help="max control steps (50 = 1 s)")
  ap.add_argument("--every", type=int, default=1, help="print every Nth step")
  ap.add_argument("--train_like", action="store_true", help="training conditions, not play mode")
  ap.add_argument("--episodes", type=int, default=1, help="repeat N episodes, one summary line each")
  args = ap.parse_args()

  entry = env_registry.get(args.env)
  kw = json.loads(args.env_kwargs)
  if args.train_like and args.env != g1v.ENV_ID:
    kw.setdefault("forces", False)
  env = entry.env_builder(nworld=1, device="cpu", play=not args.train_like, fixed_command=list(args.cmd),
                          episode_length_secs=args.steps * g1v.task.CONTROL_DT + 1.0, **kw)
  env = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
  cfg = entry.runner_cfg
  cfg = dataclasses.replace(cfg) if dataclasses.is_dataclass(cfg) else cfg
  cfg.nworld = 1
  with contextlib.redirect_stdout(io.StringIO()):
    runner = rsl_rl_runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device="cpu")
  runner.load(checkpoint.read_checkpoint(args.checkpoint), map_location="cpu")
  policy = runner.get_inference_policy(device="cpu")

  feats = {}
  tl = env.unwrapped.task_layer
  original = tl.check_for_termination
  def hook(f):
    for k in ("loco/base_height", "loco/projected_gravity", "loco/base_lin_vel_b", "cmd/phase_obs",
              "loco/feet_contact", "loco/base_ang_vel_b"):
      if k in f:
        feats[k] = f[k][0].clone()
    return original(f)
  tl.check_for_termination = hook

  print(f"env={args.env} {args.env_kwargs} cmd={args.cmd} "
        f"{'TRAINING conditions' if args.train_like else 'play mode'}")
  verbose = args.episodes == 1
  print(f"{'step':>4} {'t(s)':>5} {'height':>7} {'tilt_gz':>8} {'vx':>6} {'vy':>6} {'yaw_rate':>8} "
        f"{'phase_obs':>15} {'feet':>7} {'|action|':>8} {'max|a|':>7} {'reward':>8}")
  obs = env.get_observations()
  for ep in range(args.episodes):  # the env resets itself after each episode ends
    end, obs = run_episode(args, env, policy, obs, feats, verbose)
    if not verbose:
      print(f"episode {ep + 1}: {end}")
  env.close()


def run_episode(args, env, policy, obs, feats, verbose):
  for step in range(args.steps):
    with torch.inference_mode():
      a = policy(obs)
    obs, rew, dones, extras = env.step(a)
    h = feats["loco/base_height"].item()
    gz = feats["loco/projected_gravity"][2].item()
    v = feats["loco/base_lin_vel_b"]
    w = feats["loco/base_ang_vel_b"][2].item()
    ph = feats.get("cmd/phase_obs", torch.zeros(2))
    fc = feats["loco/feet_contact"]
    done = bool(dones[0])
    if verbose and (step % args.every == 0 or done):
      print(f"{step:>4} {step * g1v.task.CONTROL_DT:>5.2f} {h:>7.3f} {gz:>8.3f} {v[0].item():>6.2f} "
            f"{v[1].item():>6.2f} {w:>8.2f} {ph[0].item():>7.2f},{ph[1].item():>6.2f} "
            f"{int(fc[0])},{int(fc[1]):>5} {a.norm().item():>8.2f} {a.abs().max().item():>7.2f} {rew[0].item():>8.4f}")
    if done:
      timeout = bool(extras.get("time_outs", torch.zeros_like(dones))[0])
      why = [n for n, hit in (("timeout", timeout), (f"base_too_low (height < {MIN_HEIGHT})", h < MIN_HEIGHT),
                              (f"bad_orientation (tilt_gz > -{MAX_TILT_COS})", gz > -MAX_TILT_COS)) if hit]
      msg = (f"ENDED at step {step} ({step * g1v.task.CONTROL_DT:.2f} s): "
             f"{', '.join(why) if why else 'not explained by height/tilt (another termination fired)'}")
      if verbose:
        print("\nEPISODE " + msg)
      return msg, obs
  msg = f"still up after {args.steps} steps ({args.steps * g1v.task.CONTROL_DT:.1f} s)"
  if verbose:
    print("\n" + msg)
  return msg, obs


if __name__ == "__main__":
  main()
