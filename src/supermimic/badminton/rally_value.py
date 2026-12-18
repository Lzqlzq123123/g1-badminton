"""Conservative Monte Carlo action-value learning from measured full-court rallies."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .athletes import DIRECTIONS, FAMILIES

PLAYERS = ("lin_dan", "lee_chong_wei")
GAMMA = 0.80
HORIZON = 5
N_ACTIONS = len(FAMILIES) * len(DIRECTIONS)


def context(height, lateral, speed, previous):
  previous_code = np.zeros(len(FAMILIES))
  if previous in FAMILIES:
    previous_code[FAMILIES.index(previous)] = 1
  return np.r_[
    1.0,
    np.clip((height - 1.3) / 0.40, -2, 2),
    np.clip(lateral / 0.6, -2, 2),
    np.clip((speed - 4) / 2, -2, 2),
    previous_code,
  ]


def physical_examples(result):
  strokes = result["strokes"]
  times = np.array([s["time"] for s in strokes])
  net = np.array([c["time"] for c in result["crossings"]])
  rewards = []
  for j, shot in enumerate(strokes):
    next_time = times[j + 1] if j + 1 < len(times) else np.inf
    crossing = ((net >= times[j] - 0.0004) & (net < next_time)).any()
    # A hit followed by an opposing contact must have a legal crossing logged.
    continuation = (
      crossing and j + 1 < len(strokes) and strokes[j + 1]["side"] != shot["side"]
    )
    in_bounds = bool(shot.get("landed_in_opposing_singles_court", False))
    rewards.append(0.32 * crossing + 0.68 * continuation + 0.08 * in_bounds)
  rows = []
  for j, shot in enumerate(strokes):
    obs = shot.get("observation", {})
    intent = shot.get("intent", {})
    if (
      shot.get("player") not in PLAYERS
      or intent.get("family") not in FAMILIES
      or intent.get("direction") not in DIRECTIONS
    ):
      continue
    keys = ("intercept_height", "intercept_lateral", "incoming_speed")
    if any(k not in obs for k in keys):
      continue
    if result["reason"] == "time_limit" and j + HORIZON >= len(strokes):
      continue
    # Unknown policy preferences for missing swings are never inferred.
    future = np.array(rewards[j : j + HORIZON])
    discount = GAMMA ** np.arange(HORIZON)
    target = float(future @ discount[: len(future)] / discount.sum())
    seed = result["seed"]
    identity = (
      seed,
      shot["side"],
      round(float(shot["time"]), 4),
      *np.round(shot["position"], 3),
      intent["family"],
      intent["direction"],
    )
    actor = PLAYERS.index(shot["player"])
    act = FAMILIES.index(intent["family"]) * len(DIRECTIONS) + DIRECTIONS.index(
      intent["direction"]
    )
    x = context(*(obs[k] for k in keys), obs.get("incoming_family"))
    rows.append((identity, seed, actor, act, x, target))
  return rows


def dataset(root):
  paths = [
    root / "mobile_stroke_training.json",
    *sorted((root / "development").glob("fullcourt*.json")),
  ]
  seen = set()
  samples = defaultdict(list)
  digests = {}
  n_rallies = 0
  for path in paths:
    data = json.loads(path.read_text())
    trials = data.get("episodes") or data.get("trials") or [data]
    kept = False
    for result in trials:
      if result.get("exchange") != "fullcourt" or "strokes" not in result:
        continue
      if (
        not 8000 <= result["seed"] < 8700
        or 8451 <= result["seed"] <= 8456
        or 8491 <= result["seed"] <= 8494
      ):
        continue
      ident = (
        result["seed"],
        tuple(
          (s["side"], s["time"], tuple(np.round(s["position"], 3)))
          for s in result["strokes"]
        ),
        result["reason"],
      )
      if ident in seen:
        continue
      seen.add(ident)
      n_rallies += 1
      kept = True
      for row in physical_examples(result):
        samples[row[0]].append(row)
    if kept:
      digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
  rows = [
    (
      entries[0][1],
      entries[0][2],
      entries[0][3],
      entries[0][4],
      np.mean([r[5] for r in entries]),
    )
    for entries in samples.values()
  ]
  return [np.array(v) for v in zip(*rows, strict=True)], dict(
    source_sha256=digests, unique_rollouts=n_rallies
  )


class RallyValue:
  """Regularized V(s) plus shared and per-player action advantages.

  Each distinct seed has similar leverage. Family, direction and their interaction
  use progressively stronger shrinkage. Unsupported joint actions retain zero tilt.
  """

  def __init__(self, weights, counts):
    self.weights, self.counts = weights, counts

  @staticmethod
  def design(x, player, action):
    fam, line = divmod(action, len(DIRECTIONS))
    # Identical pretreatment variables are available in logged and live play.
    b = np.r_[x[:4], x[1] * x[2]]
    variables = [x]
    for k, n, w in (
      (player, 2, 1.0),
      (fam, 7, 1.0),
      (line, 3, 0.65),
      (action, N_ACTIONS, 0.45),
      (player * 7 + fam, 14, 0.50),
      (player * N_ACTIONS + action, 42, 0.25),
    ):
      basis = np.zeros((n, len(b)))
      basis[k] = b * w
      variables.append(basis.ravel())
    return np.concatenate(variables)

  @classmethod
  def fit(cls, data):
    seeds, players, actions, xs, ys = data
    freq = Counter(seeds.tolist())
    weight = np.array([1 / np.sqrt(freq[k]) for k in seeds])
    weight /= weight.mean()
    x = np.stack(
      [
        cls.design(v, int(p), int(a))
        for v, p, a in zip(xs, players, actions, strict=True)
      ]
    )
    penalty = np.full(x.shape[1], 3.0)
    penalty[0] = 0.03
    coef = np.linalg.solve(
      x.T @ (weight[:, None] * x) + np.diag(penalty), x.T @ (weight * ys)
    )
    counts = np.zeros((2, N_ACTIONS), int)
    np.add.at(counts, (players, actions), 1)
    return cls(coef, counts)

  @classmethod
  def load(cls, path):
    with np.load(path, allow_pickle=False) as data:
      return cls(data["weights"], data["counts"])

  def distribution(self, player, x, prior, kl=0.035):
    """A KL-constrained exponential policy improvement around the human prior."""
    p = PLAYERS.index(player)
    values = np.array([self.design(x, p, a) @ self.weights for a in range(N_ACTIONS)])
    flat = np.asarray(prior).reshape(-1)
    support = self.counts[p] + 0.30 * self.counts[1 - p]
    advantage = (values - (values @ flat)) * support / (support + 5)
    tilt = np.clip(4.0 * advantage, -0.65, 0.65)
    for _ in range(12):
      prob = flat * np.exp(tilt)
      prob /= prob.sum()
      divergence = np.sum(
        prob * np.log(np.maximum(prob, 1e-12) / np.maximum(flat, 1e-12))
      )
      if divergence <= kl:
        break
      tilt *= 0.8
    return prob.reshape(7, 3), dict(
      offline_q=values.reshape(7, 3).tolist(), prior_kl=float(divergence)
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../rally_results"))
  parser.add_argument(
    "--out", type=Path, default=Path("../checkpoints/power_rally_offline")
  )
  args = parser.parse_args()
  data, meta = dataset(args.data)
  seeds, players, actions, xs, targets = data
  unique = np.unique(seeds)
  folds = np.random.default_rng(19037).permutation(unique)
  pred = np.zeros(len(seeds))
  const = np.zeros_like(pred)
  for ids in np.array_split(folds, 5):
    keep = ~np.isin(seeds, ids)
    m = RallyValue.fit([v[keep] for v in data])
    for j in np.where(~keep)[0]:
      pred[j] = m.design(xs[j], int(players[j]), int(actions[j])) @ m.weights
    const[~keep] = targets[keep].mean()
  model = RallyValue.fit(data)
  meta.update(
    seeds=unique.tolist(),
    actions=len(targets),
    by_athlete=dict(zip(PLAYERS, model.counts.sum(1).tolist(), strict=True)),
    counts=model.counts.reshape(2, 7, 3).tolist(),
    gamma=GAMMA,
    horizon_strokes=HORIZON,
    reward="0.32 legal net crossing + 0.68 subsequent opponent contact + 0.08 verified opponent in-bounds floor",
    leave_seeds_out_rmse=float(np.sqrt(np.mean((pred - targets) ** 2))),
    fold_training_mean_rmse=float(np.sqrt(np.mean((const - targets) ** 2))),
    limitations="Actions are observed at racket contact. Attempts without any contact lack a shot-family annotation. Behavior comes from earlier mobile controllers; policy improvement requires paired live evaluation.",
  )
  args.out.mkdir(exist_ok=True, parents=True)
  np.savez_compressed(
    args.out / "critic.npz", weights=model.weights, counts=model.counts
  )
  (args.out / "training.json").write_text(json.dumps(meta, indent=2) + "\n")
  print(
    {
      k: meta[k]
      for k in (
        "unique_rollouts",
        "actions",
        "by_athlete",
        "leave_seeds_out_rmse",
        "fold_training_mean_rmse",
      )
    },
    flush=True,
  )


if __name__ == "__main__":
  main()
