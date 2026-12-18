"""Travel and striking headings for G1, and physically measured locomotion."""

import torch


def wrap(angle):
  return torch.atan2(angle.sin(), angle.cos())


def travel_command(
  cmd,
  root,
  goal,
  yaw,
  facing,
  eta,
  receiving,
  bias,
  enabled,
  guarded=False,
  staged=False,
  split=False,
  tilt=None,
):
  delta = goal - root
  distance = delta.norm(dim=1)
  court_angle = wrap(torch.atan2(delta[:, 1], delta[:, 0]) - facing)
  # Exactly behind, choose the forehand sidestep before turning instead of
  # alternating ±pi as the measured pelvis moves around the target line.
  rear = court_angle.abs() > 2.80
  court_angle = torch.where(
    rear, torch.where(facing.cos() > 0, 2.45, -2.45), court_angle
  )
  travel = ((distance - 0.45) / 0.90).clamp(0, 1)
  lead = torch.where(receiving, ((eta - 0.18) / 0.32).clamp(0, 1), 1.0)
  if guarded:
    # Budget time for turning back into the shot. The waiting receiver stays
    # partly open to the opponent, even when recovering towards its own end line.
    lead = torch.where(
      receiving,
      ((eta - 0.33 - wrap(yaw - facing).abs() * 0.15) / 0.48).clamp(0, 1),
      1.0,
    )
    court_angle = torch.where(receiving, court_angle, court_angle.clamp(-0.75, 0.75))
    travel = ((distance - 0.65) / 0.95).clamp(0, 1)
  gate = travel * lead * enabled
  steering = court_angle.clamp(-2.10, 2.10) + 0.65 * torch.tanh(3 * bias[:, 0])
  if staged:
    # Commit to a sweeping turn only on an incoming ball with a long
    # approach. A player retreating to base keeps tracking the live court.
    travel = ((distance - 0.76) / 0.90).clamp(0, 1)
    lead = ((eta - 0.35) / 0.40).clamp(0, 1)
    margin = 1.0 - ((tilt - 0.14) / 0.18).clamp(0, 1)
    gate = enabled * receiving * travel * lead * margin
    steering = court_angle.clamp(-1.52, 1.52) + 0.40 * torch.tanh(3 * bias[:, 0])
    if split:
      recovery = ((distance - 0.56) / 0.8).clamp(0, 1) * margin * enabled
      gate = torch.where(receiving, gate, recovery)
      waiting = court_angle.clamp(-0.85, 0.85) + 0.20 * torch.tanh(3 * bias[:, 0])
      steering = torch.where(receiving, steering, waiting)
  target = facing + gate * steering
  err = wrap(target - yaw)
  # The HOMIE gait accepts simultaneous body-forward, sideways and yaw commands.
  # A short ball stays on the previous net-facing command close to contact.
  new = cmd.clone()
  new[:, 2] = torch.lerp(cmd[:, 2], (3.4 * err).clamp(-2.45, 2.45), gate)
  boost = 1.0 + gate * (0.35 + 0.33 * torch.tanh(3 * bias[:, 1]))
  if staged:
    # The published walk prior was calibrated around 0.95 rad/s. Reserve
    # horizontal velocity for support during the pivot, accelerating once
    # the torso actually faces the running lane.
    turn = (2.8 * err).clamp(-0.95, 0.95)
    new[:, 2] = torch.lerp(cmd[:, 2], turn, gate)
    pivot = (err.abs() / 0.80).clamp(0, 1)
    boost = 1.0 + gate * (0.22 * (1.0 - pivot) - 0.48 * pivot)
  new[:, :2] = cmd[:, :2] * boost[:, None]
  return new, gate, target


def sample_post_physics(env, env_ids):
  if getattr(env, "turn_sampling", False):
    roots = env.scene["power"].data.rootq
    vels = env.scene["power"].data.rootv
    data = env.sim.data
    quat = torch.stack([data.qpos[:, k + 3 : k + 7] for k in roots], 1)
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    velocity = torch.stack([data.qvel[:, k : k + 2] for k in vels], 1)
    env.turn_measure = (yaw, velocity)


class Motion:
  """First-point metrics sampled before any environment auto-reset."""

  def __init__(self, yaw, *, direct_flight=True):
    self.direct_flight = direct_flight
    self.prev = yaw.clone()
    self.delta = torch.zeros_like(yaw)
    self.low = self.delta.clone()
    self.high = self.delta.clone()
    self.peak = self.delta.clone()
    self.upright_peak = self.delta.clone()
    self.fast_time = self.delta.clone()
    self.fast_run = self.delta.clone()
    self.forward_time = self.delta.clone()
    self.forward_bout = self.delta.clone()
    self.max_forward_bout = self.delta.clone()
    self.fast_yaw = self.delta.clone()
    self.fast_yaw_peak = self.delta.clone()
    self.longest_fast = self.delta.clone()
    self.support = self.delta.long()
    self.flight = self.delta.clone()
    self.flight_seen = self.delta.bool()
    self.cycles = self.delta.long()
    self.since_cycle = torch.full_like(yaw, float("inf"))
    self.streak = self.cycles.clone()
    self.longest_streak = self.cycles.clone()

  def step(self, yaw, v, metrics, dt):
    increment = wrap(yaw - self.prev)
    self.delta = self.delta + increment
    self.prev = yaw
    self.low = torch.minimum(self.low, self.delta)
    self.high = torch.maximum(self.high, self.delta)
    speed = v.norm(dim=-1)
    fast = (speed >= 1.5) & (metrics["upright"] > 0.78) & (metrics["fallen"] == 0)
    self.peak = torch.maximum(self.peak, speed)
    self.upright_peak = torch.maximum(
      self.upright_peak,
      torch.where((metrics["upright"] > 0.78) & (metrics["fallen"] == 0), speed, 0.0),
    )
    self.fast_time += dt * fast
    aligned = (v[..., 0] * yaw.cos() + v[..., 1] * yaw.sin()) >= 0.7071 * speed
    front = fast & aligned
    self.forward_time += dt * front
    self.forward_bout = torch.where(front, self.forward_bout + dt, 0.0)
    self.max_forward_bout = torch.maximum(self.max_forward_bout, self.forward_bout)
    self.fast_run = torch.where(fast, self.fast_run + dt, 0.0)
    self.longest_fast = torch.maximum(self.longest_fast, self.fast_run)
    self.fast_yaw = torch.where(fast, self.fast_yaw + increment, 0.0)
    self.fast_yaw_peak = torch.maximum(
      self.fast_yaw_peak, torch.where(self.fast_run >= 0.119, self.fast_yaw.abs(), 0.0)
    )
    left = metrics["left_contact"] > 0
    right = metrics["right_contact"] > 0
    air = (
      (~left)
      & (~right)
      & (metrics["left_clearance"] > 0.01)
      & (metrics["right_clearance"] > 0.01)
      & fast
    )
    self.flight = torch.where(air, self.flight + dt, 0.0)
    self.flight_seen |= self.flight >= 0.019
    stance = torch.where(left & ~right, 1, torch.where(right & ~left, 2, 0))
    landing = stance > 0
    exchanged = (
      landing & fast & self.flight_seen & (self.support > 0) & (self.support != stance)
    )
    self.cycles += exchanged.long()
    consecutive = fast & ~(left & right) & (self.since_cycle <= 0.60)
    self.streak = torch.where(consecutive, self.streak, 0) + exchanged.long()
    self.longest_streak = torch.maximum(self.longest_streak, self.streak)
    self.since_cycle = torch.where(exchanged, 0.0, self.since_cycle + dt)
    # Training credits a flight followed by the opposite single support even
    # through a brief stabilizing two-foot contact. Acceptance metrics require
    # a direct transfer to the opposite foot.
    interrupt = (left | right) if self.direct_flight else landing
    self.flight_seen &= ~(interrupt | ~fast)
    self.support = torch.where(landing, stance, self.support)
    valid_support = fast & ~(left & right) if self.direct_flight else fast
    self.support = torch.where(valid_support, self.support, 0)

  def row(self, i):
    return dict(
      yaw_range_deg=torch.rad2deg(self.high[i] - self.low[i]).tolist(),
      peak_speed_m_s=self.peak[i].tolist(),
      peak_upright_speed_m_s=self.upright_peak[i].tolist(),
      turn_during_fast_segment_deg=torch.rad2deg(self.fast_yaw_peak[i]).tolist(),
      seconds_above_1p5_m_s=self.fast_time[i].tolist(),
      longest_above_1p5_s=self.longest_fast[i].tolist(),
      fast_forward_seconds=self.forward_time[i].tolist(),
      longest_fast_forward_s=self.max_forward_bout[i].tolist(),
      fast_flight_foot_exchanges=self.cycles[i].tolist(),
      consecutive_fast_flight_exchanges=self.longest_streak[i].tolist(),
    )


def video_gait_trace(frames, roots, dt):
  """Yaw relative to starting stance and XY speed from recorded physical poses."""
  import numpy as np

  position = np.stack([frame[0] for frame in frames])
  out = []
  for k in roots:
    w, x, y, z = position[:, k + 3 : k + 7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    velocity = (
      np.diff(position[:, k : k + 2], axis=0, prepend=position[:1, k : k + 2]) / dt
    )
    out.append(
      np.stack((np.rad2deg(yaw - yaw[0]), np.linalg.norm(velocity, axis=1)), axis=1)
    )
  return np.stack(out, axis=1)
