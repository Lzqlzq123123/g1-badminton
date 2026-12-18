"""Learn a target-conditioned three-axis wrist stroke from physical shuttle landings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc
from torch import nn

from .cooperative import CooperativeCourt
from .footwork import WEIGHTS
from .match import Match, strike_features
from .scene import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT, PHYSICS_DT, SIDES
from .stroke import StrokePlanner, state_of
from .stroke_model import StrokeModel

# Coordinates are depth and lateral metres in a net-facing player's court frame.
TARGETS = np.array([[x, y] for x in (2.1, 5.4) for y in (-1.5, 0.0, 1.5)])


def bank(power):
  samples = 2 * qmc.Sobol(6, scramble=True, seed=307).random_base2(power) - 1
  # First three columns set the string-bed orientation at impact. Last three
  # specify wrist joint velocities in rad/s, including rotation about the forearm.
  return np.vstack([np.zeros(6), samples * [0.30, 0.23, 0.24, 6.0, 7.0, 6.0]])


def apply_wrist(commands, arm, eta, actions, ctrlrange):
  """Apply signed wrist angle and angular-velocity commands to each candidate."""
  t = np.arange(commands.shape[1]) * PHYSICS_DT - eta
  # C1 onset from the shared preparation, then accelerate through the shuttle.
  phase = np.clip((t + 0.12) / 0.075, 0, 1)
  envelope = (phase * phase * (3 - 2 * phase))[None, :, None]
  reach = 0.055 * np.tanh(t / 0.055)
  speed_profile = 1 - np.tanh(t / 0.055) ** 2
  residual = actions[:, None, :3] + actions[:, None, 3:] * (
    reach[:, None] + speed_profile[:, None] * arm.lead[None, -3:]
  )
  idx = arm.a[-3:]
  targets = commands[:, :, idx] + envelope * residual * arm.joint_mirror[-3:]
  commands[:, :, idx] = np.clip(targets, *ctrlrange[idx].T)


class PlacementMatch(Match):
  def step(self, ctrl):
    hits = len(self.strokes)
    super().step(ctrl)
    if len(self.strokes) > hits:
      stroke = self.strokes[-1]
      side = SIDES.index(stroke["side"])
      arm = self.court.wrist_arms[side]
      sign = 1 - 2 * side
      normal = self.data.site_xmat[arm.site].reshape(3, 3)[:, 2].copy()
      if normal[0] * sign < 0:
        normal *= -1
      normal[:2] *= sign
      stroke.update(
        face_normal=normal.tolist(),
        wrist_at_contact_deg=np.rad2deg(self.data.qpos[arm.q[-3:]]).tolist(),
        wrist_speed_at_contact_rad_s=self.data.qvel[arm.v[-3:]].tolist(),
      )


class WristCourt:
  def __init__(self, workers):
    self.court = CooperativeCourt(hands=("left", "right"))
    self.planner = StrokePlanner(self.court, workers=workers)
    self.court.wrist_arms = self.planner.arms
    self.base = StrokeModel.load(WEIGHTS.parent / "g1_cooperative_stroke.npz")
    self.m = self.court.model
    self.center_cache = {}

  def setup(self, seed, record=False):
    side = int(np.random.default_rng(seed).integers(2))
    # Single-player placement drill. Park the partner outside the sideline so
    # every successful return can be followed all the way to its actual floor contact.
    for i, side_name in enumerate(SIDES):
      adr = self.m.joint(side_name + "/floating_base_joint").qposadr[0]
      self.m.key_qpos[0, adr + 1] = 0.0 if i == side else 4.4
    env = PlacementMatch(self.court, seed, 4.5, record)
    pl = self.planner
    arm = pl.arms[side]
    eta, _, _, _, _, prep = pl.prepare(env.data, side)
    env.prepare(prep, max(0, round((eta - pl.strike_horizon) / PHYSICS_DT)))
    eta, point, vel, normal, speed, _ = pl.prepare(env.data, side, arm.hint)
    basis = pl.basis(env.data, side, point, normal, speed)
    common = strike_features(pl, env.data, side, point, vel)
    prior = self.base.predict(common)
    pl.balance_offset = self.court.balance(env.data)
    if seed not in self.center_cache:
      # Establish one common, target-independent reachable impact. Only the
      # three wrist actuators are allowed to change between the target trials.
      rng = np.random.default_rng(21187 + seed)
      center = prior.copy()
      scale = np.array([0.065, 0.075, 0.065, 0.15, 0.18, 0.24])
      for factor in (1.0, 0.7, 0.42, 0.23):
        samples = np.vstack(
          (
            center,
            prior,
            np.zeros(6),
            center + rng.normal(size=(24, 6)) * scale * factor,
          )
        )
        losses, info = pl.predict(env.data, side, basis, samples, eta)
        k = int(np.argmin(losses))
        center = samples[k]
        if info[k, 1] and info[k, 6] > 1.59 and np.linalg.norm(info[k, 2:4]) < 0.25:
          break
      self.center_cache[seed] = center.copy()
    params = self.center_cache[seed]
    neutral = pl.controls(side, basis, params[None], eta)[0]
    q = env.data.qpos[arm.q].copy()
    dq = env.data.qvel[arm.v].copy()
    x = np.r_[
      side,
      common[:5],
      q * arm.joint_mirror,
      dq * arm.joint_mirror,
      env.data.xpos[self.court.pelves[side], 2],
      eta,
      params,
      basis[0] * arm.joint_mirror,
    ]
    return env, side, eta, neutral, x

  def controls(self, side, eta, neutral, actions):
    arm = self.planner.arms[side]
    out = np.broadcast_to(neutral, (len(actions), *neutral.shape)).copy()
    apply_wrist(out, arm, eta, actions, self.m.actuator_ctrlrange)
    return out

  def sample(self, prepared, actions):
    env, side, eta, ctrl, _ = prepared
    pl = self.planner
    cmds = self.controls(side, eta, ctrl, actions)
    states, sensors = pl.pool.rollout(
      self.m,
      pl.work,
      state_of(self.m, env.data),
      cmds,
      initial_warmstart=env.data.qacc_warmstart,
    )
    faces = sensors[:, :, pl.contact[side]] > 0
    other = (sensors[:, :, pl.any_contact] > 0) & ~faces
    starts = faces[:, 0].astype(int) + np.sum(faces[:, 1:] & ~faces[:, :-1], axis=1)
    clean = (starts == 1) & ~other.any(1) & ~faces[:, -1]
    ids = np.flatnonzero(clean)
    # [touch, legal first landing, depth, lateral, cork clearance, apex]
    out = np.zeros((len(actions), 6))
    out[:, 0] = clean
    if not len(ids):
      return out
    end = states[ids, -1]
    bq = pl.bq + 1
    bv = 1 + self.m.nq + pl.bv
    init = np.c_[np.zeros(len(ids)), end[:, bq : bq + 7], end[:, bv : bv + 6]]
    flight, _ = pl.pool.rollout(pl.shuttle, pl.flight_work, init, nstep=4200)
    sign = 1 - 2 * side
    pos = flight[:, :, 1:4].copy()
    pos[:, :, :2] *= sign
    # Interpolate first cork contact with the floor and vertical net plane.
    net = pos[:, :, 0] >= 0
    floor = pos[:, :, 2] <= 0.013
    k = net.argmax(1)
    h = floor.argmax(1)
    row = np.arange(len(ids))

    def between(index, axis, ref):
      left = pos[row, np.maximum(0, index - 1)]
      right = pos[row, index]
      denom = right[:, axis] - left[:, axis]
      alpha = np.divide(
        ref - left[:, axis],
        denom,
        out=np.zeros_like(denom),
        where=np.abs(denom) > 1e-12,
      )
      return left + alpha.clip(0, 1)[:, None] * (right - left)

    crossing = between(k, 0, 0)
    landing = between(h, 2, 0.013)
    clearance = crossing[:, 2] - NET_HEIGHT - 0.013
    out[ids, 1] = (
      net.any(1)
      & floor.any(1)
      & (k < h)
      & (clearance > 0)
      & (np.abs(crossing[:, 1]) <= HALF_WIDTH)
      & (landing[:, 0] > 0)
      & (landing[:, 0] <= HALF_LENGTH)
      & (np.abs(landing[:, 1]) <= HALF_WIDTH)
    )
    out[ids, 2:4] = landing[:, :2]
    out[ids, 4] = clearance
    out[ids, 5] = pos[:, :, 2].max(1)
    return out

  def capture(self, seed, action, target, record=False, lock_wrist=False):
    env, side, eta, base, _ = self.setup(seed, record)
    arm = self.planner.arms[side]
    cmds = self.controls(side, eta, base, action[None])[0]
    if lock_wrist:
      cmds[:, arm.a[-3:]] = env.data.qpos[arm.q[-3:]] + arm.offset[-3:]
    history = []
    sign = 1 - 2 * side
    for u in cmds:
      if env.reason:
        break
      env.step(u)
      q = env.data.qpos[arm.q].copy()
      history.append(q)
    # Recover from the previous motor target through a smooth release.
    last = cmds[-1]
    ready = self.court.ready.copy()
    if lock_wrist:
      ready[arm.a[-3:]] = cmds[-1, arm.a[-3:]]
    for i in range(round(3.5 / PHYSICS_DT)):
      if env.reason:
        break
      r = min(1.0, i * PHYSICS_DT / 0.20)
      r = r * r * (3 - 2 * r)
      env.step((1 - r) * last + r * ready if r < 1 else ready)
    end = env.data.qpos[env.bq : env.bq + 3].copy()
    end[:2] *= sign
    hit = bool(env.strokes)
    s = env.strokes[0] if hit else {}
    legal = (
      env.reason == "floor"
      and hit
      and bool(env.crossings)
      and bool(s.get("landed_in_opposing_singles_court"))
      and env.crossings[0]["cork_clearance_m"] > 0
      and env.crossings[0]["within_singles"]
    )
    flight_normal = np.array(s.get("face_normal", [0, 0, 0]))
    rec = dict(
      seed=seed,
      side=SIDES[side],
      target=list(map(float, target)),
      action=action.tolist(),
      wrist_locked=lock_wrist,
      hit=hit,
      legal=legal,
      reason=env.reason,
      landing=end[:2].tolist() if env.reason == "floor" else None,
      error=float(np.linalg.norm(end[:2] - target)) if legal else None,
      face_normal=s.get("face_normal"),
      face_elevation_deg=float(np.degrees(np.arcsin(np.clip(flight_normal[2], -1, 1))))
      if hit
      else None,
      face_yaw_deg=float(np.degrees(np.arctan2(flight_normal[1], flight_normal[0])))
      if hit
      else None,
      wrist_at_contact_deg=s.get("wrist_at_contact_deg"),
      wrist_speed_at_contact_rad_s=s.get("wrist_speed_at_contact_rad_s"),
      wrist_excursion_deg=np.rad2deg(np.ptp(history, axis=0)[-3:]).tolist()
      if len(history)
      else None,
      stroke=s,
      crossings=env.crossings,
      initial_shuttle=env.serve_state,
    )
    return rec, env.frames


def collect(args):
  lab = WristCourt(args.workers)
  actions = bank(args.power)
  obs = []
  outcomes = []
  seeds = []
  try:
    for seed in range(args.seed, args.seed + args.feeds):
      prep = lab.setup(seed)
      obs.append(prep[-1])
      seeds.append(seed)
      values = np.vstack(
        [
          lab.sample(prep, group)
          for group in np.array_split(actions, (len(actions) + 31) // 32)
        ]
      )
      outcomes.append(values)
      print(seed, int(values[:, 0].sum()), int(values[:, 1].sum()), flush=True)
    np.savez_compressed(
      args.out, obs=obs, actions=actions, outcomes=outcomes, seeds=seeds
    )
  finally:
    lab.planner.pool.close()


class LandingModel(nn.Module):
  """Predict contact legality and the result of a candidate wrist command."""

  def __init__(self, width):
    super().__init__()
    self.predictor = nn.Sequential(
      nn.Linear(width + 6, 128),
      nn.SiLU(),
      nn.Linear(128, 128),
      nn.SiLU(),
      nn.Linear(128, 96),
      nn.SiLU(),
      nn.Linear(96, 6),
    )

  def forward(self, x, action):
    return self.predictor(torch.cat((x, action), -1))


WRIST_SCALE = np.array([0.30, 0.23, 0.24, 6.0, 7.0, 6.0])
FLIGHT_SCALE = np.array([2.0, 1.4, 0.55, 1.0])


def model_context(x, neutral):
  return np.concatenate(
    (x, np.clip(neutral, [-1, -1, -2, -4, -2, 0], [1, 1, 8, 4, 4, 6])), axis=-1
  )


def train(args):
  rng = np.random.default_rng(5941)
  torch.manual_seed(5941)
  torch.set_num_threads(1)
  files = [np.load(p) for p in sorted(args.samples)]
  actions = files[0]["actions"]
  if not all(np.array_equal(z["actions"], actions) for z in files):
    raise ValueError("Inconsistent motor command arrays across training shards")
  obs = np.concatenate([z["obs"] for z in files])
  outcomes = np.concatenate([z["outcomes"] for z in files])
  seeds = np.concatenate([z["seeds"] for z in files])
  if len(set(seeds)) != len(seeds):
    raise ValueError("Training shards contain repeated incoming seeds")
  x = model_context(obs, outcomes[:, 0])
  mean = x.mean(0)
  std = np.maximum(x.std(0), 0.035)
  relative = (outcomes[:, :, 2:6] - outcomes[:, 0:1, 2:6]) / FLIGHT_SCALE

  def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=args.device)

  inputs = tensor(np.clip((x - mean) / std, -8, 8))
  u = tensor(actions / WRIST_SCALE)
  labels = tensor(outcomes[:, :, :2])
  result = tensor(relative.clip(-12, 12))
  members = []
  for _ in range(3):
    net = LandingModel(x.shape[1]).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    sampled = np.asarray(rng.choice(len(x), len(x), replace=True))
    ii = np.repeat(sampled, len(u))
    aa = np.tile(np.arange(len(u)), len(sampled))
    orders = np.arange(len(ii))
    for _ in range(args.epochs):
      rng.shuffle(orders)
      for b in np.array_split(orders, max(1, len(orders) // 512)):
        i = torch.as_tensor(ii[b], device=args.device)
        j = torch.as_tensor(aa[b], device=args.device)
        pred = net(inputs[i], u[j])
        lbl = labels[i, j]
        legal = lbl[:, 1]
        loss = nn.functional.binary_cross_entropy_with_logits(pred[:, :2], lbl) + (
          nn.functional.smooth_l1_loss(pred[:, 2:], result[i, j], reduction="none")
          * legal[:, None]
        ).sum() / legal.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    members.append(net.cpu().state_dict())
  torch.save(
    dict(
      members=members,
      mean=torch.tensor(mean),
      std=torch.tensor(std),
      seeds=torch.tensor(seeds),
      actions=torch.tensor(actions),
      samples=int(len(x) * len(actions)),
      legal_samples=int(outcomes[:, :, 1].sum()),
    ),
    args.out,
  )
  print(
    f"{len(x)} independent feeds, {len(x) * len(actions)} physical wrist actions, {int(outcomes[:, :, 1].sum())} legal projected returns",
    flush=True,
  )


def cost(values, target, high, arc_weight=0.35):
  # Aim at the ground. Tall clears and flatter short placements carry different apex requests.
  desired_apex = 3.0 if high else 2.05
  metric = (
    np.sum((values[:, 2:4] - target) ** 2, axis=1)
    + arc_weight * (values[:, 5] - desired_apex) ** 2
  )
  return (
    metric
    + 28 * (1 - values[:, 1])
    + 6 * (1 - values[:, 0])
    + 3 * np.maximum(0.06 - values[:, 4], 0) ** 2
  )


class WristPolicy:
  def __init__(self, path):
    meta = torch.load(path, map_location="cpu", weights_only=True)
    self.mean = meta["mean"].numpy()
    self.std = meta["std"].numpy()
    self.actions = meta["actions"].numpy()
    self.seeds = meta["seeds"].tolist()
    self.members = []
    for w in meta["members"]:
      net = LandingModel(len(self.mean))
      net.load_state_dict(w)
      self.members.append(net.eval())

  @torch.inference_mode()
  def values(self, x, neutral, actions):
    f = np.clip((model_context(x, neutral) - self.mean) / self.std, -8, 8)
    ix = torch.as_tensor(f, dtype=torch.float32).expand(len(actions), -1)
    a = torch.as_tensor(actions / WRIST_SCALE, dtype=torch.float32)
    ensemble = torch.stack([m(ix, a) for m in self.members])
    out = ensemble.mean(0).numpy()
    out[:, :2] = ensemble[:, :, :2].sigmoid().mean(0).numpy()
    out[:, 2:] = out[:, 2:] * FLIGHT_SCALE + neutral[2:6]
    return out

  def select(self, lab, prep, target, high, verified, preflight=None, arc_weight=0.35):
    neutral = lab.sample(prep, np.zeros((1, 6)))[0] if preflight is None else preflight
    # The same state and IK are shared. A single network inference ranks wrist motions
    # by the requested first landing. Physical refinement uses copies of that state.
    vals = self.values(prep[-1], neutral, self.actions)
    score = cost(vals, target, high, arc_weight)
    rank = np.argsort(score)
    if not verified:
      return self.actions[rank[0]]
    ids = np.unique(np.r_[0, rank[:12], np.arange(0, len(rank), 9)])
    outer = self.actions[ids]
    obs = lab.sample(prep, outer)
    metric = cost(obs, target, high, arc_weight)
    i = np.argmin(metric)
    best = outer[i].copy()
    best_cost = metric[i]
    rng = np.random.default_rng(38594)
    for scale in (0.22, 0.075):
      if best_cost < 0.045:
        break
      directions = np.vstack((np.eye(6), -np.eye(6), rng.normal(size=(12, 6))))
      choices = np.clip(
        best + scale * directions * WRIST_SCALE, -1.4 * WRIST_SCALE, 1.4 * WRIST_SCALE
      )
      cand = lab.sample(prep, choices)
      c = cost(cand, target, high, arc_weight)
      winner = np.argmin(c)
      if c[winner] < best_cost:
        best, best_cost = choices[winner], c[winner]
    return best


def evaluate(args):
  torch.set_num_threads(1)
  lab = WristCourt(args.workers)
  policy = WristPolicy(args.weights)
  recs = []
  try:
    for seed in range(args.seed, args.seed + args.feeds):
      if seed in policy.seeds:
        raise ValueError("Training seed included in evaluation")
      prep = lab.setup(seed)
      neutral = lab.sample(prep, np.zeros((1, 6)))[0]
      baseline, _ = lab.capture(seed, np.zeros(6), TARGETS[0])
      locked, _ = lab.capture(seed, np.zeros(6), TARGETS[0], lock_wrist=True)
      for k, target in enumerate(TARGETS):
        choices = {}
        for mode in ("network", "network_physics"):
          action = policy.select(
            lab, prep, target, k >= 3, mode == "network_physics", neutral
          )
          r, _ = lab.capture(seed, action, target)
          choices[mode] = r
        for mode, old in [("common_arm", baseline), ("hold_wrist", locked)]:
          r = old.copy()
          r["target"] = target.tolist()
          r["error"] = (
            float(np.linalg.norm(np.asarray(r["landing"]) - target))
            if r["legal"]
            else None
          )
          choices[mode] = r
        recs.append(dict(seed=seed, target_id=k, **choices))
      print(
        "eval",
        seed,
        [
          (
            mode,
            sum(r[mode]["legal"] for r in recs[-6:]),
            sum(r[mode]["legal"] and r[mode]["error"] <= 0.75 for r in recs[-6:]),
          )
          for mode in choices
        ],
        flush=True,
      )
      args.out.write_text(json.dumps(recs, ensure_ascii=False, allow_nan=False) + "\n")
  finally:
    lab.planner.pool.close()


def evaluate_arcs(args):
  torch.set_num_threads(1)
  lab = WristCourt(args.workers)
  policy = WristPolicy(args.weights)
  rows = []
  target = np.array([3.35, 0.0])
  try:
    for seed in range(args.seed, args.seed + args.feeds):
      if seed in policy.seeds:
        raise ValueError("Seed was used in training")
      prepared = lab.setup(seed)
      neutral = lab.sample(prepared, np.zeros((1, 6)))[0]
      row = {}
      for label, high in [("flat", False), ("lift", True)]:
        command = policy.select(
          lab, prepared, target, high, True, neutral, arc_weight=4.0
        )
        row[label], _ = lab.capture(seed, command, target)
      rows.append(row)
    args.out.write_text(json.dumps(rows, allow_nan=False) + "\n")
  finally:
    lab.planner.pool.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  s = p.add_subparsers(dest="task", required=True)
  g = s.add_parser("collect")
  g.add_argument("--out", type=Path, required=True)
  g.add_argument("--seed", type=int, default=372000)
  g.add_argument("--feeds", type=int, default=32)
  g.add_argument("--power", type=int, default=6)
  g.add_argument("--workers", type=int, default=6)
  t = s.add_parser("train")
  t.add_argument("--out", type=Path, required=True)
  t.add_argument("--samples", type=Path, nargs="+", required=True)
  t.add_argument("--epochs", type=int, default=65)
  t.add_argument("--device", default="cuda")
  e = s.add_parser("evaluate")
  e.add_argument("--out", type=Path, required=True)
  e.add_argument("--weights", type=Path, required=True)
  e.add_argument("--seed", type=int, default=496100)
  e.add_argument("--feeds", type=int, default=8)
  e.add_argument("--workers", type=int, default=4)
  arc = s.add_parser("arcs")
  arc.add_argument("--weights", type=Path, required=True)
  arc.add_argument("--out", type=Path, required=True)
  arc.add_argument("--seed", type=int, default=691200)
  arc.add_argument("--feeds", type=int, default=10)
  arc.add_argument("--workers", type=int, default=4)
  args = p.parse_args()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  {"collect": collect, "train": train, "evaluate": evaluate, "arcs": evaluate_arcs}[
    args.task
  ](args)


if __name__ == "__main__":
  main()
