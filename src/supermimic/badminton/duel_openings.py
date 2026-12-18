"""One randomized free-flight opening per point on the full singles court."""

from functools import lru_cache

import mujoco
import numpy as np
import torch

from .scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, READY_X, shuttle_spec


class ExchangeOpenings:
  """Revisit initial conditions from points in which both rackets hit the shuttle."""

  def __init__(self, num_courts, device, capacity=8192, fraction=0.35):
    self.bank = torch.zeros((capacity, 6), device=device)
    self.current = torch.zeros((num_courts, 6), device=device)
    self.previous = torch.zeros_like(self.current)
    self.fresh = torch.zeros(num_courts, device=device, dtype=torch.bool)
    self.previous_fresh = torch.zeros_like(self.fresh)
    self.fraction = fraction
    self.admitted = self.reused = 0

  def sample(self, ids, draw, receiver):
    self.previous[ids] = self.current[ids]
    self.previous_fresh[ids] = self.fresh[ids]
    new = torch.cat((draw, receiver[:, None]), dim=1)
    size = min(len(self.bank), self.admitted)
    repeat = torch.zeros_like(receiver, dtype=torch.bool)
    if size:
      repeat = torch.rand(len(ids), device=draw.device) < self.fraction
      ix = torch.randint(size, (len(ids),), device=draw.device)
      new = torch.where(repeat[:, None], self.bank[ix], new)
      self.reused += int(repeat.sum())
    self.fresh[ids] = ~repeat
    self.current[ids] = new
    return new[:, :5], new[:, 5].long()

  def record(self, done, hits):
    # After auto-reset the completed opening is in previous, including the
    # first step of the new point. Never re-enrol a sampled historical opening.
    valid = done & self.previous_fresh & (hits > 0).all(dim=1)
    rows = self.previous[valid]
    if len(rows):
      size = len(self.bank)
      offset = self.admitted + max(0, len(rows) - size)
      kept = rows[-size:]
      ix = (offset + torch.arange(len(kept), device=rows.device)) % size
      self.bank[ix] = kept
      self.admitted += len(rows)
      self.previous_fresh[valid] = False

  def state_dict(self):
    return dict(
      bank=self.bank[: min(self.admitted, len(self.bank))].cpu().clone(),
      admitted=self.admitted,
      reused=self.reused,
      fraction=self.fraction,
      capacity=len(self.bank),
    )

  def restore(self, state):
    if state["capacity"] != len(self.bank) or state["fraction"] != self.fraction:
      raise ValueError(
        "Opening replay configuration differs from the saved training run"
      )
    entries = state["bank"]
    self.bank[: len(entries)] = entries.to(self.bank)
    self.admitted, self.reused = state["admitted"], state["reused"]


@lru_cache(maxsize=1)
def launch_profiles():
  """Calibrate only the launch range, flight time and runout using the native shuttle."""
  spec = shuttle_spec()
  spec.option.timestep = PHYSICS_DT
  spec.option.density = 1.20
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  model = spec.compile()
  profiles = []
  for z, vx, vz in (
    (1.82, 8.4, 1.6),
    (1.95, 8.2, 2.8),
    (2.05, 10.0, 4.0),
    (2.03, 12.0, 5.4),
    (2.08, 15.0, 6.5),
    (2.10, 17.0, 7.8),
    (2.10, 21.0, 9.2),
  ):
    data = mujoco.MjData(model)
    data.qpos[:3] = [0, 0, z]
    v = np.array([vx, 0, vz])
    mujoco.mju_quatZ2Vec(data.qpos[3:7], -v / np.linalg.norm(v))
    data.qvel[:3] = v
    while data.qpos[2] > 1.25:
      mujoco.mj_step(model, data, nstep=2)
    distance, time = data.qpos[0], data.time
    while data.qpos[2] > 0.013:
      mujoco.mj_step(model, data, nstep=2)
    profiles.append([z, vx, vz, distance, time, data.qpos[0] - distance])
  return profiles


def sample_openings(draw, receiver, profiles):
  """Continuous coordinates; a third of feeds are within a step of the ready stance."""
  local = draw[:, 0] < 0.33
  full = draw[:, 0] >= 0.63
  depth = torch.where(full, 0.95 + 4.70 * draw[:, 1], 1.35 + 2.60 * draw[:, 1])
  depth = torch.where(local, 1.74 + 0.83 * draw[:, 1], depth)
  width = torch.where(full, 2.25, 1.35)
  y = torch.where(local, -0.27 + 1.15 * draw[:, 2], width * (2 * draw[:, 2] - 1))
  # Pick a loft which puts the release inside the opposite half and gives the
  # receiver time to chase a corner. The model never sees the nominated point.
  preferred_range = depth + 0.76 + draw[:, 3] * 1.72 + (~local) * 0.75
  which = (preferred_range[:, None] - profiles[:, 3]).abs().argmin(1)
  z, speed, up, distance, time, runout = profiles[which].unbind(1)
  depth = torch.minimum(depth, HALF_LENGTH - runout - 0.13)
  source_y = 1.8 * (2 * draw[:, 4] - 1)
  sine = ((y - source_y) / distance).clamp(-0.42, 0.42)
  # Keep the actual first floor contact inside the singles sidelines.
  sine = torch.minimum(sine, (HALF_WIDTH - 0.08 - y) / runout)
  sine = torch.maximum(sine, (-HALF_WIDTH + 0.08 - y) / runout)
  cosine = (1 - sine.square()).sqrt()
  sign = 2 * receiver.float() - 1
  position = torch.stack(
    (sign * (depth - distance * cosine), y - distance * sine, z), 1
  )
  velocity = torch.stack((sign * speed * cosine, speed * sine, up), 1)
  target = torch.stack((sign * depth, y), 1)
  return position, velocity, target, time


def draw_opening(env, env_ids, replay=False):
  if not hasattr(env, "_duel_launch_profiles"):
    env._duel_launch_profiles = torch.tensor(
      launch_profiles(), dtype=torch.float32, device=env.device
    )
  receiver = torch.randint(2, (len(env_ids),), device=env.device)
  draw = torch.rand(len(env_ids), 5, device=env.device)
  if replay:
    draw, receiver = env.opening_replay.sample(env_ids, draw, receiver)
  return draw, receiver


def launch_opening(env, env_ids, draw, receiver):
  from .power_task import IDX, SKILLS

  sensor = env.scene["power"].data
  p, vel, target, eta = sample_openings(draw, receiver, env._duel_launch_profiles)
  write_opening(env, env_ids, p, vel)
  sensor.skills[env_ids] = SKILLS.index("rally")
  sensor.court[env_ids, 0] = receiver.float()
  sensor.court[env_ids, 3:6] = p
  sensor.court[env_ids, 6] = 1.0
  sensor.court[env_ids, 9] = -1.0
  for side in range(2):
    rootx = (2 * side - 1) * READY_X
    sensor.values[env_ids, side, IDX["last_root_x"]] = rootx
    sensor.values[env_ids, side, IDX["goal_x"]] = rootx
    sensor.values[env_ids, side, IDX["eta"]] = torch.where(receiver == side, eta, -1.0)

  return target, eta


def duel_serve(env, env_ids, skill="rally"):
  if skill != "rally":
    raise ValueError("Competitive openings require the rally skill")
  if len(env_ids):
    draw, receiver = draw_opening(
      env, env_ids, getattr(env, "use_opening_replay", False)
    )
    launch_opening(env, env_ids, draw, receiver)


def write_opening(env, env_ids, p, vel):
  ball = env.scene["shuttle"]
  state = ball.data.default_root_state[env_ids].clone()
  axis = -torch.nn.functional.normalize(vel, dim=1)
  state[:, :3] = p
  state[:, 3:7] = torch.nn.functional.normalize(
    torch.stack(
      (1 + axis[:, 2], -axis[:, 1], axis[:, 0], torch.zeros_like(axis[:, 0])), 1
    ),
    dim=1,
  )
  state[:, 7:10] = vel
  state[:, 10:] = 0
  ball.write_root_state_to_sim(state, env_ids=env_ids)
