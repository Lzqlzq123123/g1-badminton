"""Learn whether to commit immediately or observe the previous landing first.

In sampling we replay the *physical prefix*, not a motor trace. One binary
decision changes. The two feet must independently pass the causal support
test even when the policy asks to move early. Deployment needs only the
current estimated flight, proprioception and the player's own previous plan.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from .g1_cycle_readiness import stance
from .g1_cycle_rk import flight

LABELS = (
  "previous_stable",
  "contact",
  "returned",
  "jump",
  "run",
  "point_stable",
  "continued",
  "won",
)
WEIGHT = (0.85, 0.16, 1.22, 0.82, 0.32, 1.02, 0.78, 0.31)


def scores(y):
  return np.asarray(y) @ WEIGHT


def features(p, tick, state, drag):
  now = tick * 0.01
  pos = np.asarray(state[:3])
  v = np.asarray(state[3:])
  sign = 1 if p.hand == "left" else -1
  mirror = np.array([sign, 1.0, 1.0])
  aim = np.r_[p.stance + p.translation, 0.0]
  # Time is relative to the motor reservation, so the model sees what
  # would remain if it lets the entire original motion finish.
  delay = (p.free - tick) * 0.01
  stamps = np.maximum(
    0.0, delay + np.array([-0.08, 0.08, 0.18, 0.32, 0.48, 0.68, 0.88, 1.05, 1.25])
  )
  d, w = flight(v, stamps, k=drag)
  route = (pos + d - aim) * mirror
  prior = p.docs[p.last_stroke]
  z = np.r_[
    stance(p, now),
    sign,
    drag,
    delay,
    (pos - aim) * mirror,
    v * mirror,
    aim[:2] * mirror[:2],
    now - p.latest["impact"],
    prior["lead"] * 0.01,
    prior["follow"] * 0.01,
    prior["point"][2],
    np.asarray(p.latest["requested"]) * mirror,
    route.ravel(),
    w[:, 2],
  ].astype(np.float32)
  if not np.isfinite(z).all():
    raise ValueError("Nonfinite timing observations")
  return z


def decide(p, tick, index, entry, state, drag):
  """Record one choice per shuttle flight, before the second observation can arrive."""
  if "timing_cap" in entry:
    return entry["timing_cap"]
  if not p.active or p.last_stroke < 0 or tick >= p.free or not p.latest:
    return 0
  prior = p.docs[p.last_stroke]
  if prior["point"][2] < 1.8 or prior["outgoing"][2] >= -0.3:
    return 0
  cap, margin = p.timing(p, tick, index, features(p, tick, state, drag))
  if not isinstance(cap, int) or not 0 <= cap <= 60 or not np.isfinite(margin):
    raise ValueError("Invalid timing action")
  entry.update(timing_cap=cap, timing_value=float(margin), timing_tick=tick)
  return cap


def targets(row, index):
  if index < 2 or index >= len(row["decisions"]):
    raise ValueError("Missing decision at sampled turn")
  strokes = row["cycles"]
  side = row["decisions"][index]["side"]
  previous = strokes[index - 2]
  if previous["side"] != side:
    raise ValueError("Unexpected receiving side")
  shot = strokes[index] if index < len(strokes) else {}
  hit = bool(shot.get("side") == side and shot.get("planned"))
  good = hit and shot.get("legal") and shot.get("stable")
  end = row["fault"] != "end"
  return np.asarray(
    [
      bool(previous.get("stable")),
      hit,
      bool(good),
      bool(good and shot.get("bilateral_cycle")),
      bool(good and shot.get("approach_m", 0.0) >= 0.8),
      end and row["stable"],
      end and row["stable"] and row["nets"] >= index + 4,
      end and row["winner"] == side,
    ],
    dtype=np.float32,
  )


class Trial:
  def __init__(self, cap):
    self.cap = cap
    self.replay = self.matched = False
    self.turn = None

  def __call__(self, player, tick, index, state):
    from . import g1_cycle_match as match

    if (self.turn is not None and not self.replay) or self.matched:
      return 0, 0.0
    snapshots = []
    for p in match._players:
      body = p if p.frame is None else p.body
      snapshots.extend((body.d.qpos.copy(), body.d.qvel.copy(), body.d.ctrl.copy()))
    if not self.replay:
      self.tick, self.turn = tick, index
      self.x = state.copy()
      self.start = snapshots
      return 0, 0.0
    if (
      self.tick != tick
      or self.turn != index
      or not np.array_equal(self.x, state)
      or not all(
        np.array_equal(x, y) for x, y in zip(self.start, snapshots, strict=True)
      )
    ):
      raise ValueError("Motor or observation prefix changed")
    self.matched = True
    return self.cap, 0.0


def paired(job):
  from . import g1_cycle_match as match

  key, seed, cap = job
  trial = Trial(cap)
  for p in match._players:
    p.timing = trial
  try:
    point = key, seed, False
    a = match.run(point)
    if trial.turn is None:
      return None
    trial.replay = True
    b = match.run(point)
    if not trial.matched:
      raise ValueError("Missing intervention")
    i = trial.turn
    e, f = a["decisions"][i], b["decisions"][i]
    if (
      not np.array_equal(a["velocities"][:i], b["velocities"][:i])
      or not np.array_equal(e["state"], f["state"])
      or e["side"] != f["side"]
      or e["timing_cap"] != 0
      or f["timing_cap"] != cap
    ):
      raise ValueError("Inconsistent pre-treatment sequence")
    return dict(
      seed=seed,
      turn=i,
      side=e["side"],
      x=trial.x,
      y=np.stack([targets(a, i), targets(b, i)]),
      earlier=f.get("recovered_ticks", 0),
      shots=[s.get("shot") or "" for s in (e, f)],
      nets=[a["nets"], b["nets"]],
    )
  finally:
    for p in match._players:
      p.timing = None


def collect(args):
  from . import g1_cycle_match as match
  from .g1_cycle_bundle import FILES, REPEATED

  cfg = json.loads((args.preset / "summary.json").read_text())["config"]
  if (
    cfg["play"] != "duel"
    or not cfg["position_sensor"]
    or not cfg["relative_starts"]
    or cfg.get("timing_policy")
    or cfg.get("release_ticks")
    or cfg.get("handoff_delay")
    or cfg.get("duel_temperature")
    or not 1 <= args.cap <= 60
    or min(args.workers, args.chunk, args.trials) < 1
    or args.seed < 0
  ):
    raise ValueError("Require a deterministic measured duel without a release policy")
  torch.set_num_threads(1)
  for k in FILES | REPEATED:
    if cfg.get(k):
      cfg[k] = list(map(Path, cfg[k])) if k in REPEATED else Path(cfg[k])
  cfg.update(lazy_motions=True)
  match._args = SimpleNamespace(**cfg)
  match._goals = json.loads(cfg["test_goals"].read_text())
  match._players, match._docs = match.make(match._args)
  args.out.mkdir(exist_ok=args.resume, parents=True)
  cfg_out = dict(
    preset=cfg,
    cap=args.cap,
    seed=args.seed,
    trials=args.trials,
    chunk=args.chunk,
    labels=LABELS,
  )
  settings = json.dumps(cfg_out, default=str, indent=2)
  path = args.out / "config.json"
  if args.resume:
    if json.loads(path.read_text()) != json.loads(settings):
      raise ValueError("Mismatched timing data")
  else:
    path.write_text(settings)
  total = early = 0
  start = monotonic()
  keys = cfg["keys"]
  with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
    for j in range(0, args.trials, args.chunk):
      out = args.out / f"timing_{j:06}.npz"
      end = min(j + args.chunk, args.trials)
      if not out.exists():
        jobs = [(keys[i % len(keys)], args.seed + i, args.cap) for i in range(j, end)]
        data = [item for item in pool.map(paired, jobs) if item is not None]
        cols = (
          {k: np.stack([v[k] for v in data]) for k in data[0]}
          if data
          else dict(seed=np.empty(0, int), earlier=np.empty(0, int))
        )
        temp = out.with_suffix(".part")
        with temp.open("wb") as stream:
          np.savez_compressed(stream, **cols)
        temp.replace(out)
      with np.load(out, allow_pickle=False) as z:
        total += len(z["seed"])
        early += int((z["earlier"] > 0).sum())
      print(end, total, early, round(monotonic() - start, 2), flush=True)


WIDTH = 93
VERSION = "g1_timing_1"


def load(folder, prefix=None):
  """Read whole, sealed chunks only. Count attempted launches, including misses."""
  cfg = json.loads((folder / "config.json").read_text())
  total, step, start = cfg["trials"], cfg["chunk"], cfg["seed"]
  n = total if prefix is None else prefix
  if (
    tuple(cfg["labels"]) != LABELS
    or not 1 <= cfg["cap"] <= 60
    or step <= 0
    or not 0 < n <= total
    or (n < total and n % step)
  ):
    raise ValueError("Incompatible timing data or partial chunk")
  obs, paired_labels, seeds = [], [], []
  for offset in range(0, n, step):
    with np.load(folder / f"timing_{offset:06}.npz", allow_pickle=False) as data:
      ids = data["seed"]
      if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.unique(ids).size != ids.size
        or np.any(ids < start + offset)
        or np.any(ids >= start + min(offset + step, n))
      ):
        raise ValueError("Duplicate or misplaced launch")
      if not ids.size:
        continue
      turns, x, y = data["turn"], data["x"], data["y"]
      if (
        turns.shape != ids.shape
        or turns.dtype.kind not in "iu"
        or np.any(turns < 2)
        or x.shape != (ids.size, WIDTH)
        or not np.isfinite(x).all()
        or y.shape != (ids.size, 2, len(LABELS))
        or not np.isin(y, (0, 1)).all()
      ):
        raise ValueError("Invalid timing trial")
      obs.append(x)
      paired_labels.append(y)
      seeds.append(ids)
  if not seeds:
    raise ValueError("No qualifying trials")
  return (
    torch.as_tensor(np.concatenate(obs), dtype=torch.float32),
    torch.as_tensor(np.concatenate(paired_labels), dtype=torch.float32),
    torch.from_numpy(np.concatenate(seeds) % 5 == 0),
    cfg["cap"],
    n,
  )


def network():
  nn = torch.nn
  return nn.Sequential(
    nn.Linear(WIDTH, 64),
    nn.SiLU(),
    nn.Linear(64, 32),
    nn.SiLU(),
    nn.Linear(32, 2 * len(LABELS)),
  )


def delta(values):
  diff = values[..., 1, :] - values[..., 0, :]
  return diff @ diff.new_tensor(WEIGHT)


def margin(pred):
  d = delta(pred.sigmoid())
  return d.mean(0) - 0.25 * d.std(0, unbiased=False)


class Policy:
  def __init__(self, path, minimum):
    state = torch.load(path, map_location="cpu", weights_only=True)
    self.cap = state["cap"]
    self.mean, self.std = state["mean"], state["std"]
    if (
      state["version"] != VERSION
      or tuple(state["labels"]) != LABELS
      or not state["members"]
      or type(self.cap) is not int
      or not 1 <= self.cap <= 60
      or not 0 <= minimum <= sum(WEIGHT)
      or self.mean.shape != (WIDTH,)
      or self.std.shape != (WIDTH,)
      or not torch.isfinite(self.mean).all()
      or not torch.isfinite(self.std).all()
      or (self.std <= 0).any()
    ):
      raise ValueError("Incompatible timing model")
    self.minimum = minimum
    self.members = []
    for weights in state["members"]:
      model = network()
      model.load_state_dict(weights)
      self.members.append(model.eval())

  @torch.inference_mode()
  def __call__(self, player, tick, index, state):
    x = torch.as_tensor(state, dtype=torch.float32)
    if x.shape != (WIDTH,) or not torch.isfinite(x).all():
      raise ValueError("Invalid timing observation")
    x = ((x - self.mean) / self.std).clamp(-5.0, 5.0)
    estimates = torch.stack([m(x).view(2, -1) for m in self.members])
    gain = margin(estimates).item()
    if not np.isfinite(gain):
      raise ValueError("Invalid timing prediction")
    return (self.cap if gain > self.minimum else 0), gain


def configure(players, args):
  path = getattr(args, "timing_policy", None)
  if path and (
    getattr(args, "release_ticks", 0)
    or getattr(args, "handoff_delay", 0)
    or args.play != "duel"
    or not args.relative_starts
    or not args.position_sensor
  ):
    raise ValueError(
      "Timing policy needs measured relative-start duels without fixed handoff rules"
    )
  policy = Policy(path, getattr(args, "timing_min", 0.1)) if path else None
  for p in players:
    p.timing = policy


def objective(logits, labels):
  # Keep the absolute outcome probabilities calibrated, and also fit
  # within-launch contrasts so frequent identical outcomes do not dominate.
  change = delta(labels)
  loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
  diff = torch.nn.functional.smooth_l1_loss(
    delta(logits.sigmoid()), change, reduction="none", beta=0.6
  )
  return loss + 0.52 * (diff * (1 + (change.abs() > 0.05))).mean()


def train(args):
  torch.set_num_threads(1)
  if min(args.members, args.epochs, args.batch) < 1 or not 0 < args.lr < 1:
    raise ValueError("Invalid training arguments")
  x, y, valid, cap, n = load(args.samples, args.prefix)
  if valid.sum() < 10 or (~valid).sum() < 32:
    raise ValueError("Insufficient independent training/validation launches")
  args.out.mkdir(parents=True, exist_ok=False)
  mean, std = x[~valid].mean(0), x[~valid].std(0).clamp_min(0.008)
  x = ((x - mean) / std).clamp(-5.0, 5.0)
  members, best_epochs, predictions = [], [], []
  xf, yf = x[~valid], y[~valid]
  xv, yv = x[valid], y[valid]
  for i in range(args.members):
    torch.manual_seed(args.seed + 911 * i)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best, best_epoch = np.inf, 0
    for epoch in range(1, args.epochs + 1):
      for batch in torch.randperm(len(xf)).split(args.batch):
        out = model(xf[batch]).view(-1, 2, len(LABELS))
        loss = objective(out, yf[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
      with torch.inference_mode():
        out = model(xv).view_as(yv)
        score = objective(out, yv).item()
        if score < best:
          best, best_epoch = score, epoch
          weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
          held = out.clone()
        if epoch - best_epoch >= 24:
          break
    if not best_epoch:
      raise ValueError("Nonfinite validation objective")
    members.append(weights)
    best_epochs.append(best_epoch)
    predictions.append(held)
  pred = margin(torch.stack(predictions))
  truth = delta(yv)
  result = dict(
    launches=n,
    training=len(xf),
    validation=len(yv),
    cap=cap,
    changed=int((truth.abs() > 0.001).sum()),
    uniform=float(truth.mean()),
    positive=float(truth.clamp_min(0).mean()),
    epochs=best_epochs,
    arms=yv.sum(0).int().tolist(),
    labels=LABELS,
    thresholds={},
  )
  for threshold in (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45):
    take = pred > threshold
    result["thresholds"][str(threshold)] = dict(
      count=int(take.sum()),
      gain=float((truth * take).mean()),
      better=int((take & (truth > 0.001)).sum()),
      worse=int((take & (truth < -0.001)).sum()),
      outcomes=torch.where(take[:, None], yv[:, 1], yv[:, 0]).sum(0).int().tolist(),
    )
  torch.save(
    dict(version=VERSION, cap=cap, labels=LABELS, members=members, mean=mean, std=std),
    args.out / "timing.pt",
  )
  result["config"] = vars(args)
  (args.out / "metrics.json").write_text(json.dumps(result, default=str, indent=2))
  print(json.dumps(result, default=str))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="command", required=True)
  c = sub.add_parser("collect")
  c.add_argument("--preset", type=Path, required=True)
  c.add_argument("--out", type=Path, required=True)
  c.add_argument("--workers", type=int, default=6)
  c.add_argument("--trials", type=int, default=4096)
  c.add_argument("--seed", type=int, default=81965271)
  c.add_argument("--chunk", type=int, default=64)
  c.add_argument("--cap", type=int, default=36)
  c.add_argument("--resume", action="store_true")
  t = sub.add_parser("train")
  t.add_argument("--samples", type=Path, required=True)
  t.add_argument("--out", type=Path, required=True)
  t.add_argument("--prefix", type=int)
  t.add_argument("--seed", type=int, default=28921)
  t.add_argument("--epochs", type=int, default=145)
  t.add_argument("--members", type=int, default=7)
  t.add_argument("--batch", type=int, default=96)
  t.add_argument("--lr", type=float, default=0.003)
  args = parser.parse_args()
  (collect if args.command == "collect" else train)(args)
