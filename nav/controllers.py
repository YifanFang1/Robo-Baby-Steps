"""Goal-reaching controllers: turn "robot pose + goal" into a velocity command.

The locomotion policy only understands body-frame velocity commands:
  vx  forward speed (m/s),   trained range -0.5 .. 1.0
  vy  sideways speed (m/s),  trained range -0.3 .. 0.3  (positive = robot's left)
  wz  turn rate (rad/s),     trained range -0.5 .. 0.5  (positive = counter-clockwise)
The harness clips commands to these ranges. A command with |(vx, vy)| < 0.1 and |wz| < 0.1
puts the v1.5 policy in stand-still mode.

Poses are in the world frame: x, y in metres, yaw in radians (0 = world +x,
counter-clockwise positive). The goal is a world-frame point (gx, gy).

Write your controller as a class with reset() and step(); register it in CONTROLLERS.
"""
import math


def wrap_angle(a: float) -> float:
  """Wrap an angle to [-pi, pi)."""
  return (a + math.pi) % (2 * math.pi) - math.pi


class Controller:
  """Interface. step() is called every control step (dt = 0.02 s)."""

  def reset(self) -> None:
    pass

  def step(self, x: float, y: float, yaw: float, gx: float, gy: float, dt: float) -> tuple[float, float, float]:
    raise NotImplementedError


class StandStill(Controller):
  """Always commands zero: harness check (the robot should stand where it starts)."""

  def step(self, x, y, yaw, gx, gy, dt):
    return 0.0, 0.0, 0.0


class ForwardOnly(Controller):
  """Walks straight ahead at 0.5 m/s, ignoring the goal: harness check (the trajectory
  plot should be a straight line, curving only by the policy's heading drift)."""

  def step(self, x, y, yaw, gx, gy, dt):
    return 0.5, 0.0, 0.0


class MyController(Controller):
  """Yours. Decisions to make (see the chat for the mainstream options):
    1. control law: how distance and bearing to the goal become (vx, vy, wz)
    2. arrival: when to stop and what to do once there
    3. smoothing: whether to limit how fast the command can change
  """

  def reset(self) -> None:
    pass

  def step(self, x, y, yaw, gx, gy, dt):
    raise NotImplementedError("implement your control law here")


CONTROLLERS = {"stand": StandStill, "forward": ForwardOnly, "mine": MyController}
