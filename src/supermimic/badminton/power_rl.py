"""Joint PPO for role-conditioned, free-base, two-player badminton."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from .footwork import JOINTS, WEIGHTS
from .intent_rl import IntentPolicy
from .power_motor import BatchedG1Motor
from .scene import SIDES


def stack_sides(states, key):
  return torch.cat([s[key] for s in states])


class PlayerNetwork(nn.Module):
  """State encoder shared by the G1s, separate tactical prior and role condition."""

  def __init__(self, n):
    super().__init__()
    self.body = nn.Sequential(
      nn.Linear(n, 192), nn.LayerNorm(192), nn.ELU(), nn.Linear(192, 128), nn.ELU()
    )
    self.tactics = nn.Linear(128, 7 + 9)
    self.control = nn.Sequential(nn.Linear(128 + 16, 128), nn.ELU(), nn.Linear(128, 32))
    self.value = nn.Linear(128, 1)
    self.option_head = nn.Sequential(nn.Linear(144, 64), nn.Tanh(), nn.Linear(64, 6))
    nn.init.zeros_(self.option_head[-1].weight)
    nn.init.zeros_(self.option_head[-1].bias)
    self.option_log_std = nn.Parameter(torch.full((6,), -0.6))
    self.role_control = nn.ModuleList(nn.Linear(128, 32, bias=False) for _ in SIDES)
    self.role_tactics = nn.ModuleList(nn.Linear(128, 16, bias=False) for _ in SIDES)
    for head in (*self.role_control, *self.role_tactics):
      nn.init.zeros_(head.weight)
    self.log_std = nn.Parameter(torch.full((32,), -1.6))
    for head in (self.tactics, self.control[-1]):
      nn.init.orthogonal_(head.weight, 0.008)
      nn.init.zeros_(head.bias)

  def decide(
    self,
    x,
    family_prior,
    zones,
    decision,
    held_family,
    held_zone,
    fixed=None,
    deterministic=False,
    option_logp=False,
  ):
    h = self.body(x)
    # In the input schema the handedness flag follows receiving status.
    left = x[:, sum((29, 29, 3, 3, 3, 2, 1, 2, 1, 2, 2, 2, 1)) :][:, :1] > 0.5
    correction = (
      1.25
      * (
        self.tactics(h)
        + torch.where(left, self.role_tactics[0](h), self.role_tactics[1](h))
      ).tanh()
    )
    family_dist = Categorical(
      logits=family_prior + correction[:, :7], validate_args=False
    )
    f = (
      (family_dist.logits.argmax(1) if deterministic else family_dist.sample())
      if fixed is None
      else fixed[0]
    )
    family = torch.where(decision, f, held_family)
    idx = torch.arange(len(x), device=x.device)
    zone_prior = zones[idx, family]
    zone_dist = Categorical(logits=zone_prior + correction[:, 7:], validate_args=False)
    z = (
      (zone_dist.logits.argmax(1) if deterministic else zone_dist.sample())
      if fixed is None
      else fixed[1]
    )
    zone = torch.where(decision, z, held_zone)
    condition = torch.cat(
      (nn.functional.one_hot(family, 7), nn.functional.one_hot(zone, 9)), 1
    )
    mean = self.control(torch.cat((h, condition.float()), 1))
    mean = mean + torch.where(left, self.role_control[0](h), self.role_control[1](h))
    dist = Normal(mean, self.log_std.clamp(-3.0, -0.7).exp(), validate_args=False)
    act = (
      (mean if deterministic else dist.sample()) if fixed is None else fixed[2][:, :32]
    )
    option_mu = self.option_head(torch.cat((h, condition.float()), 1))
    option_dist = Normal(
      option_mu, self.option_log_std.clamp(-2.0, -0.25).exp(), validate_args=False
    )
    option = (
      (option_mu if deterministic else option_dist.sample())
      if fixed is None
      else fixed[2][:, 32:]
    )
    stroke_logp = (
      family_dist.log_prob(family)
      + zone_dist.log_prob(zone)
      + option_dist.log_prob(option).sum(1)
    )
    logp = dist.log_prob(act).sum(1) + decision * stroke_logp
    kf = torch.sum(
      family_dist.probs * (family_dist.logits - family_prior.log_softmax(1)), dim=1
    )
    kz = torch.sum(
      zone_dist.probs * (zone_dist.logits - zone_prior.log_softmax(1)), dim=1
    )
    result = (
      torch.cat((act, option), 1),
      family,
      zone,
      logp,
      self.value(h).squeeze(1),
      decision * (kf + kz),
    )
    return (*result, stroke_logp) if option_logp else result


class PlayerController:
  def __init__(
    self,
    env,
    profiles,
    athletic=False,
    student=None,
    reach=1.0,
    air=None,
    scripted_players=None,
  ):
    self.env = env
    self.athletic = athletic
    self.air = None
    if air:
      from .air_policy import AirPolicy

      self.air = AirPolicy.load(air, env.device)
      self.active_air = torch.zeros(2 * env.num_envs, 6, device=env.device)
    self.reach = reach
    self.ground = None
    self.ground_contact = "direct"
    if student:
      from .ground_student import GroundStudent

      self.ground = GroundStudent.load(student, env.device)
    self.ground_plan = None
    self.ground_hint = None
    self.option = torch.zeros(2 * env.num_envs, 6, device=env.device)
    self.ground_time = torch.full((2 * env.num_envs,), 2.0, device=env.device)
    self.ground_lock = torch.zeros_like(self.ground_time, dtype=torch.bool)
    self.n = n = env.num_envs
    self.dev = env.device
    self.motor = BatchedG1Motor().to(self.dev).eval()
    self.history, self.previous = self.motor.initial_state(n * 2)
    self.role = torch.arange(2, device=self.dev).repeat_interleave(n)
    self.left = self.role == 0
    self.ready = self.motor.ready_targets(self.left)
    if scripted_players is not None:
      self.tactic = ()
      self.centres = torch.stack(
        [player.receiver_centres_m for player in scripted_players]
      )
    else:
      self.tactic = [
        IntentPolicy.load(profiles / (name + ".pt"), self.dev)
        for name in ("lin_dan", "lee_chong_wei")
      ]
      self.centres = torch.stack(
        [
          torch.tensor(
            np.asarray([p.receiver_xy_m(i // 3, i % 3) for i in range(9)]),
            device=self.dev,
            dtype=torch.float32,
          )
          for p in self.tactic
        ]
      )
    self.gains = []
    self.orders = []
    self.last_cross = torch.zeros(2 * n, device=self.dev)
    self.last_hits = self.last_cross.clone()
    self.closest = self.last_cross.clone()
    self.ground_start = torch.ones_like(self.last_cross, dtype=torch.bool)
    env.sim.expand_model_fields(
      ("actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange")
    )
    m = env.sim.mj_model
    for side in SIDES:
      ids = torch.tensor(
        [m.actuator(side + "/" + name + "_joint").id for name in JOINTS],
        device=self.dev,
      )
      self.gains.append(ids)
      names = env.action_manager.get_term(side)._target_names
      self.orders.append([JOINTS.index(name.removesuffix("_joint")) for name in names])
      # Targets include damping compensation. Hardware force envelopes stay in the model.
      env.sim.model.actuator_ctrlrange[:, ids, 0] = -8.0
      env.sim.model.actuator_ctrlrange[:, ids, 1] = 8.0
    self.turn = torch.full((2 * n,), -1, device=self.dev, dtype=torch.long)
    self.fam = torch.full_like(self.turn, 4)
    self.zone = torch.full_like(self.turn, 4)
    self.prev_family = torch.full_like(self.turn, -1)
    self.jump = torch.full((n * 2,), -2.0, device=self.dev)
    self.swing = self.jump.clone()
    self.last_action = torch.zeros(n * 2, 32, device=self.dev)
    self.just_reset = torch.ones(2 * n, dtype=torch.bool, device=self.dev)
    from .power_court import FootworkCourse

    self.course = FootworkCourse(n, self.dev)
    profiles_dir = WEIGHTS.parent / "athletes_fullcourt"
    motion = [
      json.loads((profiles_dir / (k + ".json")).read_text())["motor"]["footwork"]
      for k in ("lin_dan", "lee_chong_wei")
    ]
    self.running_speed = torch.tensor(
      [a["movement_speed_mps"]["p75"] for a in motion], device=self.dev
    )[self.role]
    self.ready_area = torch.tensor(
      [
        [-(1 - 2 * i) * a["base_xy_m"][1], -(1 - 2 * i) * a["base_xy_m"][0]]
        for i, a in enumerate(motion)
      ],
      device=self.dev,
    )[self.role]

  def state(self):
    from .power_task import power_motor_state

    states = [power_motor_state(self.env, s) for s in SIDES]
    # Auto-reset reuses these simulation buffers. Rewards for a terminal
    # transition must retain the skill and pelvis position which generated it.
    for state in states:
      state["skill_id"] = state["skill_id"].clone()
      state["root_xy"] = state["root_xy"].clone()
    mixed = getattr(self.env, "mixed_court", None)
    if mixed is not None:
      from .mixed_court import PLACEMENT, RUN

      for i, st in enumerate(states):
        available = (mixed.mode != RUN) & (
          (mixed.mode != PLACEMENT) | (mixed.receiver == i)
        )
        st["receiving"] = st["receiving"] & available
    pos = stack_sides(states, "root_xy")
    own = torch.nan_to_num(
      torch.stack(((2 * self.role - 1) * pos[:, 1], pos[:, 0].abs()), dim=1)
    ).clamp(-20, 20)
    opp = torch.cat(own.chunk(2)[::-1])
    receiving = stack_sides(states, "receiving").bool().reshape(-1)
    decision = receiving & ((self.turn != 1) | self.just_reset)
    # A received shot comes from the opposite player's previously selected stroke.
    opponent_family = torch.cat(self.fam.chunk(2)[::-1])
    old = self.prev_family
    self.prev_family = torch.where(decision & ~self.just_reset, opponent_family, old)
    prev = self.prev_family.chunk(2)
    families = []
    zones = []
    for i, p in enumerate(self.tactic):
      enc = p.encode_batch(
        own.chunk(2)[i], opp.chunk(2)[i], prev[i], torch.full_like(prev[i], -1)
      )
      f, z, line = p(enc)
      lane = torch.arange(9, device=self.dev) // 3 - 1
      own_lateral = own.chunk(2)[i][:, 0]
      alignment = own_lateral[:, None] * lane
      labels = torch.where(lane == 0, 1, torch.where(alignment < 0, 0, 2))
      line_log = line.log_softmax(2)
      mapped = line_log.gather(2, labels[:, None, :].expand(-1, 7, -1))
      # Near the centre a straight/cross distinction is poorly determined.
      z = z + 0.5 * (own_lateral.abs() / 0.65).clamp(0, 1)[:, None, None] * mapped
      families.append(f)
      zones.append(z)
    ball = stack_sides(states, "ball_pos")
    vel = stack_sides(states, "ball_vel")
    goal = stack_sides(states, "goal_xy")
    forward = (1 - 2 * self.role)[:, None]
    skill = stack_sides(states, "skill_id").reshape(-1)
    if self.athletic:
      from .power_court import forecast

      self.course.prepare(pos)
      high = receiving & (
        (skill == 1)
        | (skill == 2)
        | (skill == 3)
        | ((self.fam == 1) & (ball[:, 2] > 1.8))
      )
      self.low_flight = forecast(ball, vel, pos, self.role, torch.zeros_like(high))
      if getattr(self, "momentum_intercept", False):
        # A running G1 keeps part of its measured velocity while the gait
        # responds. Include that drift only in candidate reachability; the
        # actual foot command still targets the measured world-space shuttle.
        eta = self.low_flight[:, :1]
        measured_v = stack_sides(states, "root_vel")[:, :2].clamp(-2.5, 2.5)
        drift = measured_v * (-0.20 * torch.expm1(-eta / 0.20))
        self.low_flight = forecast(
          ball, vel, pos + drift, self.role, torch.zeros_like(high)
        )
      self.high_flight = forecast(ball, vel, pos, self.role, torch.ones_like(high))
      self.flight = torch.where(high[:, None], self.high_flight, self.low_flight)
      eta = self.flight[:, 0]
      delta = torch.stack(
        (
          (1.0 - 2.0 * self.role) * torch.where(high, 0.25, 0.40),
          torch.full_like(eta, 0.34),
        ),
        1,
      )
      predicted_goal = self.flight[:, 1:3] - delta
      goal = torch.where(receiving[:, None], predicted_goal, self.ready_area)
      route = (
        self.course.goal
        if mixed is None
        else mixed.run_goal.transpose(0, 1).reshape(-1, 2)
      )
      goal = torch.where((skill == 0)[:, None], route, goal)
      ground_time = torch.where(receiving, eta, -1.0)
      for i, side_state in enumerate(states):
        side_state["goal_xy"] = goal.chunk(2)[i]
        side_state["time_to_hit"] = ground_time.chunk(2)[i]
    ttc = stack_sides(states, "time_to_hit").clamp(0, 3).reshape(-1)
    speed = torch.cat([self.env.scene[s].data.root_link_lin_vel_b for s in SIDES])
    items = (
      stack_sides(states, "q") - self.ready,
      0.055 * stack_sides(states, "dq"),
      stack_sides(states, "gravity_b"),
      0.25 * stack_sides(states, "omega_b"),
      speed * 0.5,
      (ball[:, :2] - pos) * forward * 0.5,
      ball[:, 2:3] * 0.5,
      vel[:, :2] * forward * 0.1,
      vel[:, 2:3] * 0.1,
      (goal - pos) * forward,
      own * 0.3,
      opp * 0.3,
      receiving[:, None],
      self.left[:, None],
      ttc[:, None],
      self.jump[:, None],
      self.swing[:, None],
      nn.functional.one_hot(skill, 6),
      stack_sides(states, "sole_clearance").reshape(len(pos), -1) * 5,
      self.last_action,
    )
    x = torch.nan_to_num(
      torch.cat(items, 1).float(), nan=0.0, posinf=8.0, neginf=-8.0
    ).clamp(-8, 8)
    if hasattr(self, "turn_mask"):
      # Two formerly redundant previous translation-command slots now also
      # tell the running actor the actual pelvis heading relative to the net.
      angle = stack_sides(states, "yaw").reshape(-1) - stack_sides(
        states, "heading"
      ).reshape(-1)
      x[:, -3] = torch.where(self.turn_mask, angle.sin(), x[:, -3])
      x[:, -2] = torch.where(self.turn_mask, angle.cos() - 1.0, x[:, -2])
    if mixed is not None:
      from .mixed_court import target_inputs

      x = target_inputs(
        x,
        mixed.mode.repeat(2),
        mixed.landing_goal.repeat(2, 1),
        mixed.receiver.repeat(2),
        self.role,
      )
    return states, (
      x,
      # Each scripted player computes its embedded priors from these court coordinates.
      torch.cat(families) if self.tactic else own,
      torch.cat(zones) if self.tactic else opp,
      decision,
      self.fam.clone(),
      self.zone.clone(),
    )

  def drive(self, states, act, family, zone):
    n = self.n
    rec = stack_sides(states, "receiving").reshape(-1).bool()
    skill = stack_sides(states, "skill_id").reshape(-1)
    ttc = stack_sides(states, "time_to_hit").reshape(-1)
    ball = stack_sides(states, "ball_pos")
    root = stack_sides(states, "root_xy")
    goal = stack_sides(states, "goal_xy")
    if self.athletic:
      shot_drill = (skill == 1) | (skill == 2) | (skill == 3)
      sign = 1.0 - 2.0 * self.role
      high_goal = self.high_flight[:, 1:3] - torch.stack(
        (sign * 0.25, torch.full_like(sign, 0.34)), 1
      )
      can_jump = rec & (
        shot_drill
        | (
          (skill == 5)
          & (family == 1)
          & (ball[:, 2] > 1.75)
          & (self.high_flight[:, 3] > 1.65)
          & ((high_goal - root).norm(dim=1) < 0.60)
          & (self.high_flight[:, 0] > 0.34)
        )
      )
      high = can_jump | ((self.jump >= 0) & (self.jump < 1.21))
      self.flight = torch.where(high[:, None], self.high_flight, self.low_flight)
      ttc = torch.where(rec, self.flight[:, 0], -1.0)
      new_goal = self.flight[:, 1:3] - torch.stack(
        (sign * torch.where(high, 0.25, 0.40), torch.full_like(sign, 0.34)), 1
      )
      goal = torch.where((rec & (skill != 0))[:, None], new_goal, goal)
    self.ground_start = (self.turn != 1) | self.just_reset
    if self.air is not None:
      choice = self.air(self.air.observation(states, self.role), self.role)
      self.active_air = torch.where(
        (self.ground_start & rec)[:, None], choice, self.active_air
      )
    if act.shape[1] > 32:
      self.option = torch.where(
        (self.ground_start & rec)[:, None], act[:, 32:].tanh(), self.option
      )
      act = act[:, :32]
      forward = 1.0 - 2.0 * self.role
      local_goal = torch.stack(
        (forward * self.option[:, 0] * 0.17, self.option[:, 1] * 0.14), 1
      )
      goal += local_goal * rec[:, None]
    self.turn = rec.long()
    self.fam, self.zone = family, zone
    start = (self.jump < 0) & (
      ((skill == 1) & rec)
      | (((skill == 2) | (skill == 3)) & rec)
      | (
        (skill == 5)
        & rec
        & (family == 1)
        & (ball[:, 2] > 1.75)
        & ((goal - root).norm(dim=1) < 0.85)
      )
    )
    if self.athletic:
      start &= can_jump
    start &= (ttc < 0.70) & (ttc > 0.34)
    self.jump = torch.where(
      start, (0.648 - ttc + 0.026 * self.option[:, 2]).clamp(0, 0.20), self.jump
    )
    swing_start = rec & (ttc <= 0.70) & (ttc >= 0) & (self.swing < 0)
    self.swing = torch.where(swing_start, (0.648 - ttc).clamp(0, 0.58), self.swing)
    self.swing = torch.where(start, self.jump, self.swing)
    heading = stack_sides(states, "heading").reshape(-1)
    cmd = self.motor.command_to(
      root,
      stack_sides(states, "yaw"),
      goal,
      heading,
      speed=(1.15 * self.running_speed if self.athletic else 2.2),
      lateral_speed=(0.92 * self.running_speed if self.athletic else 1.8),
    )
    # In self-play the waiting player can defend space with a two-axis velocity
    # correction, conditioned on opponent position, shuttle and its own stance.
    waiting_gain = getattr(self, "defensive_velocity", 0.25)
    command_gain = torch.where(rec, 0.25, waiting_gain)
    cmd[:, :2] += command_gain[:, None] * act[:, 29:31].tanh()
    if hasattr(self, "turn_mask"):
      from .turn_running import travel_command

      yaw = stack_sides(states, "yaw").reshape(-1)
      cmd, self.travel_gate, self.travel_heading = travel_command(
        cmd,
        root,
        goal,
        yaw,
        heading,
        ttc,
        rec,
        act[:, 29:31],
        self.turn_mask,
        guarded=getattr(self, "guarded_running", False),
        staged=getattr(self, "staged_running", False),
        split=getattr(self, "split_running", False),
        tilt=stack_sides(states, "gravity_b")[:, :2].norm(dim=1),
      )
      if getattr(self, "guarded_running", False):
        # The original 0.25 residual multiplier leaves very little policy
        # authority over hip/knee/ankle action when the gait must accelerate.
        act = act.clone()
        act[:, :12] *= (
          1.0
          + (1.5 if getattr(self, "staged_running", False) else 3.0)
          * self.travel_gate[:, None]
        )
      self.travel_target = goal.clone()
      self.travel_root = root.clone()
    mixed = getattr(self.env, "mixed_court", None)
    if mixed is not None:
      from .mixed_court import RUN, running_command

      run = (mixed.mode == RUN).repeat(2)
      cmd_run, gate_run, heading_run = running_command(
        self.motor,
        root,
        goal,
        stack_sides(states, "yaw"),
        heading,
        self.running_speed,
        act,
      )
      cmd = torch.where(run[:, None], cmd_run, cmd)
      if hasattr(self, "turn_mask"):
        self.travel_gate = torch.where(run, gate_run, self.travel_gate)
        self.travel_heading = torch.where(run, heading_run, self.travel_heading)
    gain = getattr(self, "leg_gain", 1.0)
    if gain != 1.0:
      run = skill == 0
      boost = torch.where(run, gain * 1.25, gain)
      act = act.clone()
      act[:, :12] *= boost[:, None]
    jump_active = (self.jump >= 0) & (self.jump <= 1.21)
    cmd = torch.where(jump_active[:, None], 0.0, cmd)
    st = self.swing + torch.where(self.swing >= 0, act[:, 31].tanh() * 0.045, 0.0)
    q = stack_sides(states, "q")
    dq = stack_sides(states, "dq")
    targets, self.history, self.previous = self.motor(
      q,
      dq,
      stack_sides(states, "omega_b"),
      stack_sides(states, "gravity_b"),
      cmd,
      self.ready,
      self.left,
      self.jump,
      st,
      act[:, :29],
      self.history,
      self.previous,
    )
    braced = (
      ((skill == 1) | (skill == 2) | (skill == 3))
      if self.athletic
      else torch.zeros_like(jump_active)
    )
    if self.athletic:
      settle = braced & ~jump_active
      targets[:, :15] = torch.where(
        settle[:, None],
        self.ready[:, :15] + 0.25 * act[:, :15].tanh() * self.motor.residual_scale[:15],
        targets[:, :15],
      )
      if self.ground is not None:
        self.ground_upper(states, act, family, zone, targets, jump_active, braced)
    if hasattr(self, "active_air"):
      from .air_policy import AirPolicy

      targets = AirPolicy.apply_targets(targets, self.jump, self.role, self.active_air)
    model = self.env.sim.model
    k = torch.where(
      (jump_active | braced)[:, None], self.motor.jump_k, self.motor.gait_k
    )
    d = torch.where(
      (jump_active | braced)[:, None], self.motor.jump_d, self.motor.gait_d
    )
    for i, ids in enumerate(self.gains):
      ki = k[i * n : (i + 1) * n]
      di = d[i * n : (i + 1) * n]
      model.actuator_gainprm[:, ids, 0] = ki
      model.actuator_biasprm[:, ids, 1] = -ki
      model.actuator_biasprm[:, ids, 2] = -di
    self.last_action = act.tanh()
    self.just_reset.fill_(False)
    return torch.cat(
      [
        half[:, order]
        for half, order in zip(targets.chunk(2), self.orders, strict=True)
      ],
      dim=1,
    )

  def ground_upper(self, states, act, family, zone, targets, jumping, braced):
    from .ground_motor import GroundPlan

    q = stack_sides(states, "q")
    pos = stack_sides(states, "root_xy")
    root = torch.cat((pos, stack_sides(states, "root_z").reshape(-1, 1)), 1)
    quat = torch.cat([self.env.scene[side].data.root_link_quat_w for side in SIDES])
    rec = stack_sides(states, "receiving").reshape(-1)
    skill = stack_sides(states, "skill_id").reshape(-1)
    sign = 1.0 - 2.0 * self.role
    desired = self.centres[self.role, zone]
    opponent = torch.cat(pos.chunk(2)[::-1])
    # The demonstrations label the receiving stance. Offset toward the racket
    # and vary the commanded shuttle flight with the selected family.
    target = torch.stack((sign * desired[:, 1], sign * desired[:, 0] + 0.34), 1)
    neutral = opponent + torch.stack((-sign * 0.40, torch.full_like(sign, 0.34)), 1)
    target = torch.lerp(neutral, target, self.reach)
    pt = self.low_flight[:, 1:4]
    delta = target - pt[:, :2]
    dist = delta.norm(dim=1).clamp_min(0.15)
    times = dist.new_tensor([1.10, 0.64, 0.84, 0.83, 1.08, 0.88, 0.75])
    flight = (times[family] + 0.044 * (dist - 4.1)).clamp(0.60, 1.35)
    out_xy = (
      delta
      * (torch.expm1(0.20946 * dist.clamp(max=10)) / (0.20946 * flight * dist))[:, None]
    )
    vz = ((1.27 - pt[:, 2]) / flight + 5.85 * flight).clamp(-1.0, 9.0)
    outgoing = torch.cat((out_xy.clamp(-25, 25), vz[:, None]), 1)
    if self.reach < 1.0:
      relaxed = torch.stack(
        (9.1 * sign, 2.0 * (neutral[:, 1] - pt[:, 1]), 4.8 - 0.7 * (pt[:, 2] - 1.26)), 1
      )
      outgoing = torch.lerp(relaxed, outgoing, self.reach)
    measured = torch.where(self.left[:, None], q[:, 15:22], q[:, 22:])
    if self.ground_hint is not None:
      self.ground_hint = torch.where(
        self.ground_start[:, None], measured, self.ground_hint
      )
    outgoing[:, :2] *= 1.0 + 0.16 * self.option[:, 5:6]
    plan = self.ground.direct(
      root,
      quat,
      q,
      pt,
      self.low_flight[:, 4:7],
      outgoing,
      self.left,
      stack_sides(states, "root_vel"),
      target,
      sign,
      hint=self.ground_hint,
    )
    if self.ground_contact == "geometric":
      # Live returns can approach the receiver with a moving, turned pelvis.
      # Keep the calibrated preparation and drive; translate the planned
      # contact pose with a small face-preserving IK correction before lock.
      played = (self.env.scene["power"].data.court[:, 8] > 0).repeat(2)
      eligible = rec & played & (skill == 5) & ~jumping & ~braced & ~self.ground_lock
      eligible &= self.low_flight[:, 0] <= 0.28
      plan = self.ground.correct_return(
        plan,
        root,
        quat,
        q,
        pt,
        self.left,
        stack_sides(states, "root_vel"),
        self.low_flight[:, 0],
        eligible,
      )
    if self.ground_hint is None:
      self.ground_hint = plan.ik
    else:
      self.ground_hint = torch.where(
        (self.ground_start & rec)[:, None], plan.ik, self.ground_hint
      )
    active = rec & ~braced & (skill != 0) & ~jumping
    self.ground_time = torch.where(
      self.ground_lock, self.ground_time - 0.02, self.low_flight[:, 0]
    )
    write = ~self.ground_lock
    if self.ground_plan is None:
      self.ground_plan = plan
    else:
      self.ground_plan = GroundPlan(
        *(
          torch.where(write.reshape((-1,) + (1,) * (x.ndim - 1)), x, old)
          for x, old in zip(plan, self.ground_plan, strict=True)
        )
      )
    prior = self.ground.upper(
      self.ground_plan,
      self.ready,
      self.left,
      self.ground_time + 0.025 * self.option[:, 2],
    )
    elbow_shift = 0.18 * self.option[:, 3]
    wrist_shift = 0.19 * self.option[:, 4]
    prior[:, 3] += elbow_shift * self.left
    prior[:, 10] += elbow_shift * (~self.left)
    prior[:, 5] += wrist_shift * self.left
    prior[:, 12] += wrist_shift * (~self.left)
    use = (active | self.ground_lock) & ~jumping & ~braced
    targets[:, 15:] = torch.where(
      use[:, None],
      prior + act[:, 15:29].tanh() * self.motor.residual_scale[15:],
      targets[:, 15:],
    )
    self.ground_lock = (self.ground_lock & (self.ground_time > -0.28)) | (
      active & ~self.ground_lock & (self.ground_time <= 0.116)
    )

  def after(self, done):
    mask = done.repeat(2)
    self.history.masked_fill_(mask[:, None, None], 0)
    self.previous.masked_fill_(mask[:, None], 0)
    self.last_action.masked_fill_(mask[:, None], 0)
    self.jump = torch.where(
      (self.jump >= 0) & (self.jump < 1.36) & ~mask, self.jump + self.env.step_dt, -2.0
    )
    self.swing = torch.where(
      (self.swing >= 0) & (self.swing < 1.10) & ~mask,
      self.swing + self.env.step_dt,
      -2.0,
    )
    self.ground_lock.masked_fill_(mask, False)
    self.last_hits.masked_fill_(mask, 0)
    self.closest.masked_fill_(mask, 0)
    self.last_cross.masked_fill_(mask, 0)
    self.turn.masked_fill_(mask, -1)
    self.prev_family.masked_fill_(mask, -1)
    self.option.masked_fill_(mask[:, None], 0)
    # drive() receives sampled tensors retained by the on-policy rollout buffer.
    self.fam = torch.where(mask, 4, self.fam)
    self.zone = torch.where(mask, 4, self.zone)
    self.just_reset = mask


def update(model, opt, batch, bootstrap, args):
  fields = list(zip(*batch, strict=True))
  x, fp, zp, de, hf, hz, a, f, z, lp, v, r, d, *extra = map(torch.stack, fields)
  actor_weight = extra[0].flatten() if extra else None
  adv = torch.zeros_like(r)
  acc = torch.zeros_like(bootstrap)
  nxt = bootstrap
  for t in reversed(range(len(batch))):
    alive = 1.0 - d[t]
    gamma = getattr(args, "gamma", 0.99)
    lam = getattr(args, "gae_lambda", 0.95)
    acc = r[t] + gamma * alive * nxt - v[t] + gamma * lam * alive * acc
    adv[t] = acc
    nxt = v[t]
  ret = (adv + v).flatten()
  adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-6)
  tensors = [u.flatten(0, 1) for u in (x, fp, zp, de, hf, hz, a, f, z, lp)]
  total = 0.0
  for _ in range(args.epochs):
    for ids in torch.randperm(len(adv), device=adv.device).split(args.minibatch):
      bx, bfp, bzp, bde, bhf, bhz, ba, bf, bz, blp = [u[ids] for u in tensors]
      _, _, _, nlp, nv, kl = model.decide(bx, bfp, bzp, bde, bhf, bhz, (bf, bz, ba))
      ratio = (nlp - blp).clamp(-10, 10).exp()
      surrogate = torch.minimum(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids])
      if actor_weight is None:
        pg = -surrogate.mean()
      else:
        w = actor_weight[ids]
        pg = -(surrogate * w).sum() / w.sum()
      loss = (
        pg
        + 0.5 * nn.functional.smooth_l1_loss(nv, ret[ids])
        + 0.08 * kl.sum() / bde.sum().clamp_min(1)
      )
      opt.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), 0.7, error_if_nonfinite=True)
      opt.step()
      total += loss.detach()
  return float(total)


def main(argv=None, athlete_defaults=False):
  from mjlab.envs import ManagerBasedRlEnv

  from .power_task import make_power_cfg

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--courts", type=int, default=128)
  ap.add_argument("--iterations", type=int, default=300)
  ap.add_argument("--horizon", type=int, default=24)
  ap.add_argument("--epochs", type=int, default=3)
  ap.add_argument("--minibatch", type=int, default=1024)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=93211)
  ap.add_argument("--out", type=Path, default=WEIGHTS.parent / "power_rl")
  ap.add_argument("--profiles", type=Path, default=WEIGHTS.parent / "athletes_intent")
  ap.add_argument("--skill", default="all")
  ap.add_argument("--resume", type=Path)
  ap.add_argument("--eval", action="store_true")
  ap.add_argument("--exchanges", action="store_true")
  ap.add_argument("--athletic", action="store_true")
  ap.add_argument("--student", type=Path)
  ap.add_argument("--motion", type=Path)
  ap.add_argument("--air", type=Path)
  ap.add_argument("--intent-reach", type=float, default=1.0)
  ap.add_argument("--video", type=Path)
  ap.add_argument("--dt", type=float, default=0.0005)
  if athlete_defaults:
    ap.set_defaults(
      athletic=True,
      exchanges=True,
      motion=WEIGHTS.parent / "athletes_motion" / "motion.pt",
      student=WEIGHTS.parent / "power_rl" / "ground_student.pt",
      profiles=WEIGHTS.parent / "athletes_intent_expanded",
      courts=512,
      out=WEIGHTS.parent / "power_runs" / time.strftime("%Y%m%d_%H%M%S"),
    )
  args = ap.parse_args(argv)
  torch.manual_seed(args.seed)
  torch.set_num_threads(1)
  args.out.mkdir(parents=True, exist_ok=True)
  cfg = make_power_cfg(
    skill=args.skill,
    players=2,
    physics_dt=args.dt,
    episode_length_s=30 if args.skill == "rally" else 4,
  )
  if args.athletic:
    from mjlab.managers.termination_manager import TerminationTermCfg

    from .power_court import athletic_end, numerical_failure, prepared_serve

    cfg.terminations["numerical"] = TerminationTermCfg(func=numerical_failure)
    cfg.terminations["physical_end"].func = athletic_end
    cfg.events["serve"].func = prepared_serve
    if args.exchanges:
      from .power_court import exchange_serve

      cfg.events["serve"].func = exchange_serve
    if args.skill != "rally":
      cfg.episode_length_s = 6.0
  cfg.scene.num_envs = args.courts
  cfg.sim.mujoco.timestep = args.dt
  cfg.decimation = round(0.02 / args.dt)
  cfg.seed = args.seed
  env = ManagerBasedRlEnv(cfg, device=args.device)
  ctl = PlayerController(
    env, args.profiles, args.athletic, args.student, args.intent_reach, args.air
  )
  motion = None
  if args.motion:
    from .motion_reward import MotionReward

    motion = MotionReward.load(args.motion, env.device)
    body_ids = motion.body_ids(env.sim.mj_model)
  env.reset(seed=args.seed)
  with torch.no_grad():
    states, inp = ctl.state()
  model = PlayerNetwork(inp[0].shape[1]).to(args.device)
  opt = torch.optim.Adam(model.parameters(), lr=2e-4)
  start = 0
  inherited_steps = 0
  if args.resume:
    ck = torch.load(args.resume, map_location=args.device, weights_only=True)
    missing, extra = model.load_state_dict(ck["network"], strict=False)
    if extra or any(
      not k.startswith(
        ("role_control.", "role_tactics.", "option_head.", "option_log_std")
      )
      for k in missing
    ):
      raise ValueError(f"Incompatible motor checkpoint: {missing} {extra}")
    if not args.eval:
      if not missing:
        opt.load_state_dict(ck["optimizer"])
      start = ck["iteration"]
      if "player_steps" in ck:
        inherited_steps = int(ck["player_steps"])
      else:
        origin = args.resume.parent / "training_origin.json"
        prior = args.resume.parent / "progress.jsonl"
        if not prior.is_file():
          raise ValueError("Missing rollout history for legacy checkpoint")
        records = [json.loads(line) for line in prior.read_text().splitlines()]
        last = next(row for row in records if row["iteration"] == start)
        inherited_steps = int(last["player_steps"])
        if origin.is_file():
          meta = json.loads(origin.read_text())
          inherited_steps = (
            meta["inherited_steps"]
            + (start - meta["inherited_iteration"]) * meta["batch_player_steps"]
          )
  if args.eval and not args.resume:
    print("Evaluation of untrained residual network", flush=True)
  if not args.eval:
    origin = dict(
      inherited_iteration=start,
      inherited_steps=inherited_steps,
      batch_player_steps=args.horizon * args.courts * 2,
    )
    (args.out / "training_origin.json").write_text(json.dumps(origin, indent=2) + "\n")
  path = args.out / (
    "eval_" + args.skill + "_" + str(args.seed) + ".jsonl"
    if args.eval
    else "progress.jsonl"
  )
  tic = time.monotonic()
  frames = []
  with path.open("w" if args.eval or not args.resume else "a") as log:
    for iteration in range(start, start + args.iterations):
      batch = []
      sums = {}
      ended = 0
      reward_sum = 0.0
      with torch.no_grad():
        for _ in range(args.horizon):
          act, f, z, lp, v, _ = model.decide(*inp, deterministic=args.eval)
          action = ctl.drive(states, act, f, z)
          _, _, term, trunc, _ = env.step(action)
          done = term | trunc
          p = env.scene["power"].data
          reward = p.player_rewards.T.reshape(-1).clone()
          m = p.last_metrics
          if motion is not None:
            xpose = motion.observe(env.sim.data.xpos, body_ids)
            airborne = (ctl.jump >= 0) & (ctl.jump <= 1.21)
            phase = torch.where(airborne, ctl.jump - 0.648, -ctl.ground_time)
            eligible = (
              stack_sides(states, "receiving").reshape(-1) | ctl.ground_lock | airborne
            ) & ~done.repeat(2)
            weight = (
              torch.exp(-m["rack_distance"].T.reshape(-1).clamp(0, 2).square())
              * eligible
            )
            imitation = motion.style_reward(xpose, ctl.role, f, phase) * weight
            reward += 0.018 * imitation
            sums["pose_reward_sum"] = sums.get("pose_reward_sum", 0.0) + imitation.sum()
          cross = m["legal_returns"].T.reshape(-1)
          gain = (cross - ctl.last_cross).clamp(0, 1)
          # For a legal crossing, the measured lateral coordinate at the net
          # should lie on the line to the selected opponent receiving region.
          destination = ctl.centres[ctl.role, z]
          pos = stack_sides(states, "root_xy")
          forward = 1.0 - 2.0 * ctl.role
          target_y = forward * destination[:, 0]
          fraction = (
            pos[:, 0].abs() / (destination[:, 1] + pos[:, 0].abs()).clamp_min(0.2)
          ).clamp(0, 1)
          expected = torch.lerp(pos[:, 1], target_y, fraction)
          shape_vz = m["net_vz"].T.reshape(-1)
          shape_h = m["net_height"].T.reshape(-1)
          family_h = reward.new_tensor([2.65, 1.76, 1.66, 1.88, 2.75, 1.77, 1.80])[f]
          reward += 0.45 * gain * torch.exp(-2.5 * (shape_h - family_h).square())
          reward += 0.35 * gain * (f == 1) * (shape_vz < -0.6)
          reward += (
            0.7
            * gain
            * torch.exp(-1.5 * (m["net_lateral"].T.reshape(-1) - expected).square())
          )
          # Reward each player when the partner sustains the exchange.
          reward += 0.5 * torch.cat(gain.chunk(2)[::-1])
          if args.exchanges:
            counts = m["hits"].T.reshape(-1)
            second = m["hits"].sum(1).repeat(2) >= 2
            new_hit = (counts - ctl.last_hits).clamp(0, 1)
            reward += 4.0 * new_hit * second + 3.5 * gain * second
            reward += 2.0 * torch.cat((new_hit * second).chunk(2)[::-1])
            ctl.last_hits = counts.clone()
            # Acquiring the live incoming return pays only for an improvement
            # during the receiving turn and stops after a hit or a dead ball.
            receiving = stack_sides(states, "receiving").reshape(-1)
            dist = m["rack_distance"].T.reshape(-1)
            proximity = (
              torch.exp(-4.0 * dist.square())
              * receiving
              * (m["hits"].sum(1).repeat(2) >= 1)
            )
            ctl.closest = torch.where(ctl.ground_start, 0.0, ctl.closest)
            reward += 1.5 * (proximity - ctl.closest).clamp_min(0)
            ctl.closest = torch.maximum(ctl.closest, proximity)
          if args.athletic:
            bad = env.termination_manager.get_term("numerical").repeat(2)
            reward = torch.where(bad, -3.0, reward)
            sums["numerical_terminated"] = (
              sums.get("numerical_terminated", 0.0) + bad.sum() / 2
            )
          ctl.last_cross = cross.clone()
          if args.athletic:
            post_pos = torch.cat(
              [env.scene[s].data.root_link_pos_w[:, :2] for s in SIDES]
            )
            speed = torch.cat(
              [env.scene[s].data.root_link_lin_vel_w[:, :2] for s in SIDES]
            )
            foot = stack_sides(states, "skill_id").reshape(-1) == 0
            reward += ctl.course.score(
              post_pos, speed, m["upright"].T.reshape(-1), done.repeat(2), foot
            )
            for key, val in (
              ("footwork_players", torch.ones_like(reward)),
              ("waypoints", ctl.course.count),
              ("path_m", ctl.course.distance),
              ("footwork_peak_speed", ctl.course.peak),
            ):
              sums[key] = sums.get(key, 0.0) + (val * foot * done.repeat(2)).sum()
            ctl.course.clear(done.repeat(2))
          reward_sum = reward_sum + reward.mean()
          events = (
            "power_smash_crossings",
            "complete_smash_recoveries",
            "hits",
            "air_hits",
            "legal_returns",
            "takeoffs",
            "landings",
            "fallen",
            "fast_arrivals",
            "smash_crossings",
            "smash_landed_in",
            "smash_recoveries",
          )
          hit_count = m["hits"].sum(dim=1)
          for count in (1, 2, 4, 8):
            name = f"courts_with_{count}_hits"
            sums[name] = sums.get(name, 0.0) + ((hit_count >= count) & done).sum()
          for name in (*events, "max_clearance", "peak_pelvis_speed", "release_speed"):
            values = m[name]
            if values.ndim > 1:
              values = values.sum(dim=1) if name in events else values.amax(dim=1)
            sums[name] = sums.get(name, 0.0) + (values.float() * done).sum()
          ended = ended + done.sum()
          if args.eval and args.video and len(frames) < 1500:
            frames.append(
              (
                env.sim.data.qpos[0].cpu().numpy().copy(),
                int(m["hits"][0].sum()),
                int(m["legal_returns"][0].sum()),
              )
            )
          if not args.eval:
            batch.append((*inp, act, f, z, lp, v, reward, done.repeat(2).float()))
          ctl.after(done)
          states, inp = ctl.state()
        boot = model.value(model.body(inp[0])).squeeze(1)
      loss = None if args.eval else update(model, opt, batch, boot, args)
      num_ended = int(ended)
      stats = {k: float(val) for k, val in sums.items()}
      steps = inherited_steps + (iteration + 1 - start) * args.horizon * args.courts * 2
      record = dict(
        iteration=iteration + 1,
        player_steps=steps,
        batch_player_steps=args.horizon * args.courts * 2,
        seconds=round(time.monotonic() - tic, 2),
        episodes=num_ended,
        terminal_sums=stats,
        reward=float(reward_sum) / args.horizon,
        loss=loss,
      )
      print(json.dumps(record), file=log, flush=True)
      if (
        iteration == start
        or (iteration + 1) % 10 == 0
        or iteration + 1 == start + args.iterations
      ):
        print(json.dumps(record), flush=True)
        if not args.eval:
          ck = dict(
            motion=str(args.motion.resolve()) if args.motion else "",
            air=str(args.air.resolve()) if args.air else "",
            player_steps=steps,
            network=model.state_dict(),
            optimizer=opt.state_dict(),
            iteration=iteration + 1,
            seed=args.seed,
            input_dim=inp[0].shape[1],
            athletic=args.athletic,
            student=str(args.student.resolve()) if args.student else "",
            intent_reach=args.intent_reach,
            profiles=str(args.profiles.resolve()),
            physics_dt=args.dt,
          )
          checkpoint = args.out / "players.pt"
          torch.save(ck, checkpoint.with_suffix(".tmp"))
          checkpoint.with_suffix(".tmp").replace(checkpoint)
          if (iteration + 1) % 100 == 0:
            torch.save(ck, args.out / f"players_{iteration + 1}.pt")
  if frames:
    from types import SimpleNamespace

    from .recording import write_video

    write_video(SimpleNamespace(model=env.sim.mj_model), frames, args.video)
  env.close()


if __name__ == "__main__":
  main()
