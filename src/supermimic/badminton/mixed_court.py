"""Batched whole-court locomotion, target placement, and competitive exercise."""

import torch

from .duel_openings import draw_opening, launch_opening
from .power_task import IDX
from .scene import HALF_LENGTH, HALF_WIDTH, SIDES

STANDARD, RUN, PLACEMENT, DUEL = -1, 0, 1, 2
MODES = ("run", "placement", "duel")
ARRIVAL_RADIUS = 0.45
ARRIVAL_SPEED = 0.80
ARRIVAL_TICKS = 5
RUN_SECONDS = 6.0


def match_mode(mode):
  return (mode == DUEL) | (mode == STANDARD)


def court_assignments(ids, *, reply_courts=None):
  if reply_courts is not None:
    # Repeat the same count in each live/live or frozen-opponent quarter.
    quarter = reply_courts // 4
    each_drill = (3 * quarter + 8) // 16
    local = ids % quarter
    return torch.where(
      local < each_drill, RUN, torch.where(local < 2 * each_drill, PLACEMENT, DUEL)
    )
  slot = ids % 8
  return torch.where(slot < 3, RUN, torch.where(slot < 6, PLACEMENT, DUEL))


def local_corners(ids):
  corner = ids % 4
  # Forward court x; player's anatomical left is positive local y.
  xy = torch.stack(
    (torch.where(corner < 2, 1.22, 5.64), torch.where(corner % 2 == 0, 1.94, -1.94)), 1
  )
  return torch.stack(
    (xy * xy.new_tensor([-1.0, 1.0]), xy * xy.new_tensor([1.0, -1.0])), 1
  )


def target_inputs(x, mode, target, receiver, side):
  """Replace two previous hip-yaw action samples only during placement instruction."""
  who = side.long()
  intended = (mode == PLACEMENT) & (receiver == who)
  sign = 1.0 - 2.0 * who
  x[:, -30] = torch.where(intended, sign * target[:, 0] / HALF_LENGTH, x[:, -30])
  x[:, -24] = torch.where(intended, sign * target[:, 1] / HALF_WIDTH, x[:, -24])
  return x


def running_command(motor, root, goal, yaw, facing, speed, action):
  delta = goal - root
  dist = delta.norm(dim=1)
  bearing = torch.atan2(delta[:, 1], delta[:, 0])

  def wrap(v):
    return torch.atan2(v.sin(), v.cos())

  # Keep the travel bearing until braking, then recover the receiving stance.
  mix = ((dist - 0.36) / 0.65).clamp(0, 1)
  heading = yaw + wrap(facing - yaw) + mix * wrap(bearing - facing)
  heading = heading + 0.24 * mix * action[:, 29].mul(3).tanh()
  err = wrap(heading - yaw)
  cmd = motor.command_to(
    root, yaw, goal, heading, speed=speed.clamp(1.75, 2.20), lateral_speed=1.28
  )
  pivot = (err.abs() / 1.05).clamp(0, 1)
  throttle = 1.0 + 0.20 * torch.tanh(3 * action[:, 30])
  cmd[:, :2] *= (throttle * (1.0 - 0.70 * pivot) * (0.35 + 0.65 * mix))[:, None]
  cmd[:, 2] = (2.50 * err).clamp(-1.15, 1.15)
  return cmd, mix, heading


class MixedCourt:
  def __init__(self, n, device):
    self.fixed_mode = None
    self.reply_curriculum = False
    self.fixed_run_corners = False
    self.mode = torch.zeros(n, device=device, dtype=torch.long)
    self.receiver = torch.zeros_like(self.mode)
    self.run_goal = torch.zeros(n, 2, 2, device=device)
    self.best_gap = torch.zeros(n, 2, device=device)
    self.last_new_progress = torch.zeros_like(self.best_gap)
    self.landing_goal = torch.zeros(n, 2, device=device)
    self.receive_target = torch.zeros_like(self.landing_goal)
    self.hold = torch.zeros(n, 2, device=device, dtype=torch.long)
    self.arrived = torch.zeros_like(self.hold, dtype=torch.bool)
    self.last_arrived = self.arrived.clone()
    self.just_arrived = self.arrived.clone()
    self.last_mode = self.mode.clone()
    self.last_receiver = self.receiver.clone()
    self.last_run_goal = self.run_goal.clone()
    self.last_landing_goal = self.landing_goal.clone()
    self.last_receive_target = self.receive_target.clone()
    self.replayable = torch.zeros_like(self.mode, dtype=torch.bool)
    self.last_replayable = self.replayable.clone()

  def finish(self, env):
    s = env.scene["power"].data
    pos = torch.stack([env.sim.data.qpos[:, k : k + 2] for k in s.rootq], 1)
    vel = torch.stack([env.sim.data.qvel[:, k : k + 2] for k in s.rootv], 1)
    gap = (self.run_goal - pos).norm(dim=-1)
    # The trainer reads the reward after auto-reset. Retain this transition's
    # new ground separately from the next episode's initial best distance.
    self.last_new_progress.copy_((self.best_gap - gap).clamp(0.0, 0.10))
    self.best_gap.copy_(torch.minimum(self.best_gap, gap))
    stable = (
      (gap <= ARRIVAL_RADIUS)
      & (vel.norm(dim=-1) <= ARRIVAL_SPEED)
      & (s.metrics["fallen"] == 0)
      & (s.metrics["upright"] > 0.82)
    )
    self.hold = torch.where(stable, self.hold + 1, 0)
    self.just_arrived = (
      (self.mode == RUN)[:, None] & (self.hold >= ARRIVAL_TICKS) & ~self.arrived
    )
    self.just_arrived &= (s.metrics["left_contact"] > 0) | (
      s.metrics["right_contact"] > 0
    )
    self.arrived |= self.just_arrived
    self.last_arrived.copy_(self.arrived)
    self.last_mode.copy_(self.mode)
    self.last_receiver.copy_(self.receiver)
    self.last_run_goal.copy_(self.run_goal)
    self.last_landing_goal.copy_(self.landing_goal)
    self.last_receive_target.copy_(self.receive_target)
    self.last_replayable.copy_(self.replayable)
    # The live shuttle can touch the floor at any time during unrelated running.
    run_end = (
      self.arrived.all(1)
      | (s.metrics["fallen"] > 0).any(1)
      | (env.episode_length_buf * env.step_dt >= RUN_SECONDS - 1e-5)
    )
    return torch.where(self.mode == RUN, run_end, s.court[:, 12] > 0.5)

  def rewards(
    self,
    sensor,
    previous_hits,
    old_root,
    initial_reward,
    done,
    invalid,
    *,
    dt=0.02,
    exchange=None,
    approach=None,
  ):
    mode = self.last_mode
    m = sensor.last_metrics
    root = torch.stack((m["last_root_x"], m["last_root_y"]), -1)
    delta = self.last_run_goal - old_root
    distance = delta.norm(dim=-1)
    remaining = (self.last_run_goal - root).norm(dim=-1)
    progress = (distance - remaining).clamp(-0.10, 0.10)
    # Brake before the target. Quick and upright movement is valuable only
    # when the measured pelvis advances in the direction of the actual goal.
    toward = ((root - old_root) * delta).sum(-1) / (distance.clamp_min(0.08) * dt)
    desired = (3.2 * (distance - 0.28).clamp_min(0)).sqrt().clamp(max=2.0)
    upright = (m["upright"] > 0.82) & (m["fallen"] == 0)
    advancing = (progress > 0) & upright
    pace = torch.exp(-1.6 * (toward - desired).square()) * advancing
    gait = 2.2 * progress + 1.6 * self.last_new_progress * pace - 0.008
    if exchange is not None:
      fast_new_ground = self.last_new_progress >= 1.25 * dt
      gait += (
        0.18
        * exchange
        * advancing
        * fast_new_ground
        * (toward >= 1.25)
        * (distance > 0.70)
      )
    gait = torch.where(self.last_arrived & ~self.just_arrived, 0.0, gait)
    gait += 1.25 * self.just_arrived - 1.25 * m["fallen"] * done[:, None]
    hitter = torch.arange(2, device=mode.device) == self.last_receiver[:, None]
    hit = (m["hits"] - previous_hits).clamp_min(0) * hitter
    valid, err = self.first_shot_landing(sensor, done, invalid)
    cross = (m["legal_returns"] > 0) & hitter
    placement = hitter * (
      0.60 * hit
      + torch.where(done[:, None], cross.float(), 0.0)
      + (valid * torch.exp(-0.5 * (err / 0.95).square()) * 3.0)[:, None]
      - 0.60 * ((done[:, None]) & (m["hits"] == 0))
      - 1.25 * m["fallen"] * done[:, None]
    )
    if approach is not None:
      placement += 0.25 * hitter * approach
    # The partner progresses toward its ready position during the drill; only
    # a real match can award a competitive point to either robot.
    result = torch.where(
      (mode == RUN)[:, None],
      gait,
      torch.where((mode == PLACEMENT)[:, None], placement, initial_reward),
    )
    return torch.where(invalid[:, None], 0.0, result)

  def first_shot_landing(self, sensor, done, invalid):
    m, c = sensor.last_metrics, sensor.last_court
    who = self.last_receiver
    own = m["hits"].gather(1, who[:, None]).flatten()
    valid = (
      (self.last_mode == PLACEMENT)
      & done
      & ~invalid
      & (c[:, 12] == 1)
      & (c[:, 9].long() == who)
      & (own == 1)
      & (m["hits"].sum(1) == 1)
    )
    err = (c[:, 13:15] - self.last_landing_goal).norm(dim=-1)
    return valid, err


def mixed_end(env):
  return env.mixed_court.finish(env)


def _roots(env, ids, xy):
  s = env.scene["power"].data
  for i, name in enumerate(SIDES):
    player = env.scene[name]
    state = player.data.default_root_state[ids].clone()
    state[:, :2] = xy[:, i]
    player.write_root_state_to_sim(state, env_ids=ids)
    s.values[ids, i, IDX["last_root_x"]] = xy[:, i, 0]
    s.values[ids, i, IDX["last_root_y"]] = xy[:, i, 1]


def _run(env, ids):
  if not len(ids):
    return
  c, s = env.mixed_court, env.scene["power"].data
  a = torch.rand(len(ids), 2, 6, device=env.device)
  sign = a.new_tensor([-1.0, 1.0])
  start = torch.stack((sign * (0.85 + 5.10 * a[:, :, 0]), 4.25 * (a[:, :, 1] - 0.5)), 2)
  goal = torch.stack((sign * (0.85 + 5.10 * a[:, :, 2]), 4.25 * (a[:, :, 3] - 0.5)), 2)
  # For short draws, use the farther end of the half court.
  far = torch.stack(
    (
      sign
      * torch.where(
        start[:, :, 0].abs() > 3.3, 1.00 + 0.4 * a[:, :, 4], 5.25 + 0.65 * a[:, :, 4]
      ),
      4.25 * (a[:, :, 5] - 0.5),
    ),
    2,
  )
  goal = torch.where(((goal - start).norm(dim=-1) < 1.65)[:, :, None], far, goal)
  if c.fixed_run_corners:
    start[:, :, :] = start.new_tensor([[-3.40, 0.0], [3.40, 0.0]])
    goal = local_corners(ids)
  _roots(env, ids, start)
  c.run_goal[ids] = goal
  c.best_gap[ids] = (goal - start).norm(dim=-1)
  s.skills[ids] = 0
  s.court[ids, 1] = 1.0
  s.court[ids, 9] = -1.0
  # Park the unplayed shuttle outside both lanes, only at episode start.
  p = torch.zeros(len(ids), 3, device=env.device)
  p[:, 1] = 4.0
  p[:, 2] = 0.025
  ball = env.scene["shuttle"]
  state = ball.data.default_root_state[ids].clone()
  state[:, :3] = p
  state[:, 7:] = 0.0
  ball.write_root_state_to_sim(state, env_ids=ids)


def _shots(env, ids, mode):
  if not len(ids):
    return
  c, s = env.mixed_court, env.scene["power"].data
  # Pure match conditions preserve the original six-value historical opening
  # representation. Spatial changes are derived solely from its five saved draws.
  draw, who = draw_opening(
    env, ids, getattr(env, "use_opening_replay", False) and mode == DUEL
  )
  c.receiver[ids] = who
  if mode == STANDARD:
    c.receive_target[ids], _ = launch_opening(env, ids, draw, who)
    return
  # Uniform stratified 3x3 incoming locations in placement, broad new physical
  # launches in half of competition points. Each launch is written only on reset.
  spatial = (
    (draw[:, 0] >= 0.48) if mode == DUEL else torch.ones_like(who, dtype=torch.bool)
  )
  full = draw.clone()
  full[:, 0] = 1.0
  if mode == PLACEMENT:
    zone = torch.randint(9, (len(ids),), device=env.device)
    full[:, 1] = (zone % 3 + draw[:, 1]) / 3
    full[:, 2] = (zone // 3 + draw[:, 2]) / 3
  adjusted = torch.where(spatial[:, None], full, draw)
  target, eta = launch_opening(env, ids, adjusted, who)
  c.receive_target[ids] = target
  sign = (2 * who - 1).float()
  idx = torch.arange(len(ids), device=env.device)
  # Give the receiver both attainable and extended approaches from varying
  # starting stances. The other player starts in its own legal half.
  phi = 6.2831853 * draw[:, 4]
  reach = 0.12 + 1.80 * draw[:, 3].square()
  at = target + torch.stack(
    (sign * 0.40 + reach * phi.cos(), -0.34 + reach * phi.sin()), 1
  )
  at[:, 0] = sign * (at[:, 0] * sign).clamp(0.72, 6.15)
  at[:, 1].clamp_(-2.25, 2.25)
  origins = (
    target.new_tensor([[-2.45, 0.0], [2.45, 0.0]]).expand(len(ids), 2, 2).clone()
  )
  starts = origins.clone()
  starts[idx, who] = at
  starts[idx, 1 - who, 0] = -sign * (1.25 + 3.85 * draw[:, 3])
  starts[idx, 1 - who, 1] = 3.5 * (draw[:, 4] - 0.5)
  _roots(env, ids, torch.where(spatial[:, None, None], starts, origins))
  s.values[ids, :, IDX["eta"]] = torch.where(
    torch.arange(2, device=env.device) == who[:, None], eta[:, None], -1.0
  )
  if mode == PLACEMENT:
    s.skills[ids] = 4
    z = torch.randint(9, (len(ids),), device=env.device)
    jitter = torch.rand(len(ids), 2, device=env.device)
    depth = 0.65 + 5.45 * ((z % 3 + jitter[:, 0]) / 3)
    width = 4.60 * ((z // 3 + jitter[:, 1]) / 3 - 0.5)
    c.landing_goal[ids] = torch.stack((-sign * depth, width), 1)
  else:
    c.replayable[ids] = True


def reset_mixed(env, env_ids, skill="rally"):
  if not len(env_ids):
    return
  if not hasattr(env, "mixed_court"):
    env.mixed_court = MixedCourt(env.num_envs, env.device)
  c = env.mixed_court
  modes = (
    court_assignments(
      env_ids, reply_courts=env.num_envs if c.reply_curriculum else None
    )
    if c.fixed_mode is None
    else torch.full_like(env_ids, c.fixed_mode)
  )
  c.mode[env_ids] = modes
  c.hold[env_ids] = 0
  c.arrived[env_ids] = False
  c.run_goal[env_ids] = 0.0
  c.best_gap[env_ids] = 0.0
  c.landing_goal[env_ids] = 0.0
  c.receive_target[env_ids] = 0.0
  c.replayable[env_ids] = False
  c.receiver[env_ids] = 0
  _run(env, env_ids[modes == RUN])
  for mode in (PLACEMENT, DUEL, STANDARD):
    _shots(env, env_ids[modes == mode], mode)


class MixedCounts:
  def __init__(self, device):
    self.data = torch.zeros(3, 11, dtype=torch.float64, device=device)
    self.start_cells = torch.zeros(9, device=device)
    self.aim_cells = torch.zeros(9, device=device)
    self.landed_cells = torch.zeros(9, device=device)

  def add(self, c, sensor, done, bad):
    mode = c.last_mode
    good = done & ~bad
    hits = sensor.last_metrics["hits"]
    crosses = sensor.last_metrics["legal_returns"]
    valid, error = c.first_shot_landing(sensor, done, bad)
    for i in range(3):
      ids = mode == i
      finished = ids & good
      self.data[i] += torch.stack(
        (
          ids.sum(),
          finished.sum(),
          (finished * (hits.sum(1) if i != RUN else 0)).sum(),
          (finished * (crosses.sum(1) if i != RUN else 0)).sum(),
          (finished & (hits.min(1).values > 0) & (i != RUN)).sum(),
          (finished * (sensor.last_metrics["fallen"].sum(1))).sum(),
          (c.just_arrived * ids[:, None]).sum(),
          (finished & c.last_arrived.all(1)).sum(),
          (valid & ids).sum(),
          torch.where(valid & ids, error, 0.0).sum(),
          (ids & done & bad).sum(),
        )
      )

    def bins(xy):
      depth = (3 * xy[:, 0].abs() / HALF_LENGTH).long().clamp(0, 2)
      lane = (3 * (xy[:, 1] + HALF_WIDTH) / (2 * HALF_WIDTH)).long().clamp(0, 2)
      return depth + 3 * lane

    place = ((mode == PLACEMENT) & good).float()
    self.start_cells.scatter_add_(0, bins(c.last_receive_target), place)
    self.aim_cells.scatter_add_(0, bins(c.last_landing_goal), place)
    self.landed_cells.scatter_add_(0, bins(sensor.last_court[:, 13:15]), valid.float())

  def report(self):
    labels = (
      "court_steps",
      "episodes",
      "hits",
      "crossings",
      "both_hit",
      "player_falls",
      "waypoint_arrivals",
      "both_arrived",
      "first_legal_landings",
      "landing_error_m_sum",
      "numerical_failures",
    )
    rows = {
      mode: dict(zip(labels, values, strict=True))
      for mode, values in zip(MODES, self.data.tolist(), strict=True)
    }
    rows["placement"].update(
      incoming_bins=self.start_cells.long().tolist(),
      target_bins=self.aim_cells.long().tolist(),
      actual_landing_bins=self.landed_cells.long().tolist(),
    )
    return rows
