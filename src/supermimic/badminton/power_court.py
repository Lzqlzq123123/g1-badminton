"""Intercept guidance and free-base footwork drills for the physical rally policy."""

import torch
import warp as wp

from .power_task import _finished


@wp.kernel
def _forecast(
  ball: wp.array2d(dtype=float),
  velocity: wp.array2d(dtype=float),
  root: wp.array2d(dtype=float),
  side: wp.array(dtype=int),
  airborne: wp.array(dtype=int),
  out: wp.array2d(dtype=float),
):
  n = wp.tid()
  sign = float(1 - 2 * side[n])
  hand = float(1 - 2 * side[n])  # near left, far right, in their local forehand frame
  p = wp.vec3(ball[n, 0], ball[n, 1], ball[n, 2])
  v = wp.vec3(velocity[n, 0], velocity[n, 1], velocity[n, 2])
  height = float(1.31)
  reach = float(0.40)
  if airborne[n] != 0:
    height = 1.84
    reach = 0.25
  best = float(1.0e5)
  pt = p
  vt = v
  eta = float(0.0)
  # The physical shuttle is never written by this predictor. The fitted drag
  # is used for short-range targeting, including the 20 ms after each impact.
  for j in range(1, 81):
    t = float(j) * 0.020
    a = wp.vec3(0.0, 0.0, -9.81)
    # Positive drag factor remains stable for fast post-impact velocities.
    mid = v + 0.010 * a
    next_v = mid / (1.0 + 0.020 * 0.20946 * wp.length(mid)) + 0.010 * a
    p += 0.010 * (v + next_v)
    v = next_v
    dx = p[0] - sign * reach - root[n, 0]
    dy = p[1] - sign * hand * 0.34 - root[n, 1]
    dist = wp.sqrt(dx * dx + dy * dy)
    feasible = wp.max(0.0, dist - wp.max(0.0, t - 0.15) * 1.35)
    score = 1.4 * feasible + 0.45 * dist + wp.abs(p[2] - height) + 0.12 * t
    if sign * p[0] > -0.25 or wp.abs(p[1]) > 3.15 or p[2] < 0.65 or p[2] > 2.45:
      score += 5.0
    if score < best:
      best = score
      pt = p
      vt = v
      eta = t
  out[n, 0] = eta
  for k in range(3):
    out[n, 1 + k] = pt[k]
    out[n, 4 + k] = vt[k]


def forecast(ball, velocity, root, side, airborne):
  out = torch.empty(len(ball), 7, device=ball.device)
  args = [
    wp.from_torch(t.contiguous())
    for t in (ball, velocity, root, side.int(), airborne.int(), out)
  ]
  wp.launch(
    _forecast,
    dim=len(ball),
    inputs=args,
    device=str(ball.device),
    stream=wp.stream_from_torch(torch.cuda.current_stream(ball.device))
    if ball.is_cuda
    else None,
  )
  return out


def athletic_end(env):
  s = env.scene["power"].data
  foot = s.skills == 0
  # Locomotion runs through successive random waypoints after the first
  # shuttle lands. Stroke trials remain live until the rally physically ends.
  return torch.where(foot, s.metrics["fallen"].amax(dim=1) > 0.5, _finished(env))


class FootworkCourse:
  def __init__(self, n, device):
    self.goal = torch.zeros(2 * n, 2, device=device)
    self.sign = 1.0 - 2.0 * torch.arange(2, device=device).repeat_interleave(n)
    self.age = torch.full_like(self.sign, 10.0)
    self.start = self.goal.clone()
    self.due = torch.ones_like(self.sign, dtype=torch.bool)
    self.before = self.sign.clone()
    self.count = torch.zeros_like(self.sign)
    self.distance = torch.zeros_like(self.sign)
    self.last_pos = self.goal.clone()
    self.peak = torch.zeros_like(self.sign)

  def prepare(self, pos):
    reset = self.due
    target = torch.rand_like(pos)
    target[:, 0] = -self.sign * (1.0 + 4.7 * target[:, 0])
    target[:, 1] = 2.22 * (2 * target[:, 1] - 1.0)
    self.goal = torch.where(reset[:, None], target, self.goal)
    self.start = torch.where(reset[:, None], pos, self.start)
    self.age = torch.where(reset, 0.0, self.age)
    self.before = (self.goal - pos).norm(dim=1)
    self.last_pos = pos.clone()

  def score(self, pos, actual_v, up, done, foot):
    after = (self.goal - pos).norm(dim=1)
    move = (self.before - after).clamp(-0.09, 0.09)
    toward = ((self.goal - self.last_pos) * actual_v).sum(1) / self.before.clamp_min(
      0.12
    )
    arrival = (
      (after < 0.36) & (self.age > 0.32) & ((self.start - self.goal).norm(dim=1) > 0.8)
    )
    self.distance += (pos - self.last_pos).norm(dim=1).clamp(0, 0.09) * ~done
    self.peak = torch.maximum(self.peak, actual_v.norm(dim=1) * ~done)
    self.count += arrival.float() * ~done
    self.due = arrival | (self.age > 2.9) | done
    self.age += 0.02
    value = (2.4 * move + 0.014 * toward.clamp(-1.6, 2.6) + 1.4 * arrival) * up.clamp(
      0, 1
    )
    return torch.where(foot & ~done, value, 0.0)

  def clear(self, done):
    for item in (self.count, self.peak, self.distance):
      item.masked_fill_(done, 0)


def prepared_serve(env, env_ids, skill):
  """Initialize a drill from a previously settled, physically attained G1 stance."""
  from .power_task import _serve
  from .scene import SIDES

  _serve(env, env_ids, skill)
  if not hasattr(env, "_settled_stance"):
    import mujoco

    from .cooperative import CooperativeCourt
    from .footwork import JOINTS

    c = CooperativeCourt(hands=("left", "right"))
    d = c.new_data()
    mujoco.mj_step(c.model, d, nstep=1000)
    env._settled_stance = []
    for side in SIDES:
      j = c.model.joint(side + "/floating_base_joint")
      q = int(j.qposadr[0])
      v = int(j.dofadr[0])
      joints = [c.model.joint(side + "/" + k + "_joint").id for k in JOINTS]
      tensors = [
        torch.tensor(a.copy(), device=env.device, dtype=torch.float32)
        for a in (
          d.qpos[q : q + 7],
          d.qvel[v : v + 6],
          d.qpos[c.model.jnt_qposadr[joints]],
          d.qvel[c.model.jnt_dofadr[joints]],
        )
      ]
      env._settled_stance.append(tensors)
  s = env.scene["power"].data
  skills = s.skills[env_ids]
  rows = env_ids[(skills == 1) | (skills == 2) | (skills == 3)]
  if len(rows):
    data = env.sim.data
    for i, (root, vel, q, dq) in enumerate(env._settled_stance):
      k = s.rootq[i]
      v = s.rootv[i]
      data.qpos[rows, k : k + 7] = root
      data.qvel[rows, v : v + 6] = vel
      data.qpos[rows[:, None], s.poses[i][None, :]] = q
      data.qvel[rows[:, None], s.dofs[i][None, :]] = dq


def exchange_serve(env, env_ids, skill):
  """Blend narrow return-to-forehand samples with full-width, random incoming feeds."""
  prepared_serve(env, env_ids, skill)
  sensor = env.scene["power"].data
  n = len(env_ids)
  draw = torch.rand(n, 7, device=env.device)
  if skill == "all":
    from .power_task import _serve

    extra = env_ids[torch.rand(n, device=env.device) < 0.52]
    if len(extra):
      _serve(env, extra, "rally")
  narrow = (draw[:, 0] < 0.72) & (sensor.skills[env_ids] == 5)
  rows = env_ids[narrow]
  draw = draw[narrow]
  if len(rows) == 0:
    return
  receiver = sensor.court[rows, 0]
  sign = 2 * receiver - 1
  p = torch.stack(
    (
      -sign * (0.85 + 0.25 * draw[:, 1]),
      -sign * (0.08 + 0.45 * (draw[:, 2] - 0.5)),
      1.75 + 0.15 * draw[:, 3],
    ),
    1,
  )
  v = torch.stack(
    (
      sign * (7.4 + 1.8 * draw[:, 4]),
      0.55 * (draw[:, 5] - 0.5),
      0.75 + 1.3 * draw[:, 6],
    ),
    1,
  )
  ball = env.scene["shuttle"]
  st = ball.data.default_root_state[rows].clone()
  axis = -torch.nn.functional.normalize(v, dim=1)
  st[:, :3] = p
  st[:, 3:7] = torch.nn.functional.normalize(
    torch.stack((1 + axis[:, 2], -axis[:, 1], axis[:, 0], torch.zeros_like(sign)), 1),
    dim=1,
  )
  st[:, 7:10] = v
  st[:, 10:] = 0
  ball.write_root_state_to_sim(st, env_ids=rows)
  sensor.court[rows, 3:6] = p


def numerical_failure(env):
  q = env.sim.data.qpos
  dq = env.sim.data.qvel
  return ~(torch.isfinite(q).all(1) & torch.isfinite(dq).all(1))
