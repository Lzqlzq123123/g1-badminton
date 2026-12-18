"""Augment a frozen 65-example mobile inverse model with four live corner feeds."""

import argparse
import hashlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from supermimic.badminton.athletes import PlayerStyle
from supermimic.badminton.fullcourt import FullCourt
from supermimic.badminton.match import play_match
from supermimic.scripts.train_mobile_badminton import MobilePlanner, MobilePrior

# Two trials per training corner, and four paired tests with unseen serve seeds.
TRAIN = (
  (8911, "front-left"),
  (8913, "front-left"),
  (8912, "front-right"),
  (8914, "front-right"),
  (8915, "rear-left"),
  (8918, "rear-left"),
  (8916, "rear-right"),
  (8917, "rear-right"),
)
TEST = (
  (8941, "front-left"),
  (8942, "front-right"),
  (8942, "rear-left"),
  (8941, "rear-right"),
)
# Both evaluation seeds reach the far end first. Keep this limitation in the report.


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def old_training_rows(baseline, original):
  """Recover the immutable selected raw rows, verifying against every fitted array."""
  old = MobilePrior.load(baseline)
  recovered = old.residual.centers * old.residual.scale + old.residual.mean
  if len(recovered) != 65:
    raise ValueError("Expected the frozen 65-example baseline")
  with np.load(original, allow_pickle=False) as archive:
    features, actions = archive["observed_features"], archive["expert_actions"]
    ids = []
    for x in recovered:
      matches = np.flatnonzero(np.max(np.abs(features - x), axis=1) < 1e-10)
      if len(matches) != 1:
        raise ValueError("Ambiguous original training row")
      ids.append(int(matches[0]))
    if len(set(ids)) != len(ids):
      raise ValueError("Duplicate source row")
    f, a, seeds = features[ids], actions[ids], archive["seeds"][ids]
  reproduced = old.fit(f, a)
  for field in vars(old.residual):
    np.testing.assert_allclose(
      getattr(old.residual, field),
      getattr(reproduced.residual, field),
      atol=1e-10,
      rtol=1e-10,
    )
  return f, a, seeds, ids


def run_trial(task):
  phase, seed, corner, model, args = task
  styles = [
    PlayerStyle.load(args.profiles / (p + ".json"))
    for p in ("lin_dan", "lee_chong_wei")
  ]
  court = FullCourt(serve=corner, weights_dir=args.walkers, gait_priors=args.gait)
  captured = []

  def observe(index, features, actions, aligned):
    captured.append((index, features.copy(), actions.copy(), aligned))

  with MobilePlanner(
    court,
    args.workers,
    MobilePrior.load(model),
    styles,
    reach=0.28 if phase == "train" else None,
  ) as planner:
    result = play_match(
      court,
      planner,
      seed,
      args.seconds,
      observed_stroke=observe if phase == "train" else None,
    )
  accepted = []
  discard = Counter()
  for i, f, a, aligned in captured:
    hit = result["strokes"][i]
    if not aligned:
      discard["repaired_face_basis"] += 1
      continue
    if i >= len(result["crossings"]):
      discard["no_legal_net_crossing"] += 1
      continue
    # Crossing the vertical net plane alone does not prove that the shot stayed in.
    next_strike = (
      i + 1 < len(result["strokes"]) and result["strokes"][i + 1]["side"] != hit["side"]
    )
    landed = bool(hit.get("landed_in_opposing_singles_court"))
    if not next_strike and not landed:
      discard["no_opponent_contact_or_in_bounds_landing"] += 1
      continue
    accepted.append(
      dict(
        index=i + 1,
        features=f.tolist(),
        actions=a.tolist(),
        side=hit["side"],
        contact=hit["position"],
        next_strike=next_strike,
        landed_in=landed,
        intercept_adjustment_s=hit.get("intercept_adjustment_seconds"),
      )
    )
  return dict(
    phase=phase,
    seed=seed,
    corner=corner,
    weight_sha256=digest(model),
    accepted=accepted,
    discarded=dict(discard),
    episode=result,
  )


def execute(tasks, args):
  rows = []
  with ProcessPoolExecutor(
    max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
  ) as pool:
    for job in as_completed([pool.submit(run_trial, task) for task in tasks]):
      r = job.result()
      episode = r["episode"]
      name = f"{r['phase']}_{r['seed']}_{r['corner']}"
      (args.folder / (name + ".json")).write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
      )
      print(
        name,
        "hits",
        episode["hits"],
        "legal crossings",
        episode["returns"],
        "accepted",
        len(r["accepted"]),
        flush=True,
      )
      rows.append(r)
  return sorted(rows, key=lambda r: (r["seed"], r["corner"]))


def stats(test):
  return dict(
    legal_crossings=sum(r["episode"]["returns"] for r in test),
    corners_with_return=sum(r["episode"]["returns"] > 0 for r in test),
    full_duration=sum(r["episode"]["reason"] == "time_limit" for r in test),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--folder", type=Path, required=True)
  p.add_argument("--baseline", type=Path, required=True)
  p.add_argument("--original", type=Path, required=True)
  p.add_argument("--profiles", type=Path, required=True)
  p.add_argument("--walkers", type=Path, required=True)
  p.add_argument("--gait", type=Path, required=True)
  p.add_argument("--seconds", type=float, default=4.5)
  p.add_argument("--workers", type=int, default=3)
  p.add_argument("--jobs", type=int, default=5)
  args = p.parse_args()
  args.folder.mkdir(parents=True, exist_ok=True)
  f, a, seed_ids, ids = old_training_rows(args.baseline, args.original)
  stable = [
    args.baseline,
    args.original,
    args.gait,
    *sorted(args.profiles.glob("*.json")),
    *sorted(args.profiles.glob("*.npz")),
    *sorted(args.walkers.glob("*.onnx")),
  ]
  weights = {str(k): digest(k) for k in stable}
  protocol = dict(
    training=TRAIN,
    paired_holdout=TEST,
    trial_seconds=args.seconds,
    training_lead_m=0.28,
    holdout_lead_m=None,
    jump="off",
    fast_approach=False,
    selection="More total legal net crossings and no reduction in corners with at least one return; ties retain baseline.",
    heldout_coverage="Each test seed has a far-side first receiver; the same four seeded corner feeds are replayed by the two models as normal closed-loop trials.",
    baseline_original_rows=ids,
    input_sha256=weights,
  )
  (args.folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  first = execute(
    [("train", s, c, args.baseline, args) for s, c in TRAIN]
    + [("baseline", s, c, args.baseline, args) for s, c in TEST],
    args,
  )
  train = [r for r in first if r["phase"] == "train"]
  baseline = [r for r in first if r["phase"] == "baseline"]
  additions = [(r, one) for r in train for one in r["accepted"]]
  if not additions:
    raise RuntimeError("No physically verified corner examples")
  full_f = np.vstack((f, *[s["features"] for _, s in additions]))
  full_a = np.vstack((a, *[s["actions"] for _, s in additions]))
  augmented = args.folder / "g1_moving_corners.npz"
  MobilePrior.load(args.baseline).fit(full_f, full_a).save(augmented)
  source_ids = np.r_[seed_ids, [r["seed"] for r, _ in additions]]
  np.savez_compressed(
    args.folder / "aligned_samples.npz",
    observed_features=full_f,
    expert_actions=full_a,
    seeds=source_ids,
  )
  if any(digest(path) != h for path, h in weights.items()):
    raise RuntimeError("Frozen comparison input changed")
  challenger = execute([("candidate", s, c, augmented, args) for s, c in TEST], args)
  if any(digest(path) != h for path, h in weights.items()):
    raise RuntimeError("Frozen comparison input changed")
  old, new = stats(baseline), stats(challenger)
  wins = (
    new["legal_crossings"] > old["legal_crossings"]
    and new["corners_with_return"] >= old["corners_with_return"]
  )
  paired = []
  for o, n in zip(baseline, challenger, strict=True):
    if (o["seed"], o["corner"], o["episode"]["initial_serve"]) != (
      n["seed"],
      n["corner"],
      n["episode"]["initial_serve"],
    ):
      raise ValueError("Test serve inputs differ")
    paired.append(
      dict(
        seed=o["seed"],
        corner=o["corner"],
        first_receiver=o["episode"]["initial_serve"]["receiver"],
        baseline={k: o["episode"][k] for k in ("hits", "returns", "seconds", "reason")},
        candidate={
          k: n["episode"][k] for k in ("hits", "returns", "seconds", "reason")
        },
      )
    )
  per_corner = {
    c: sum(len(r["accepted"]) for r in train if r["corner"] == c) for _, c in TEST
  }
  report = dict(
    protocol="protocol.json",
    baseline_rows=len(f),
    new_rows=len(additions),
    total_rows=len(full_f),
    new_rows_by_opening_corner=per_corner,
    actual_contact_depth_m=[round(abs(s["contact"][0]), 3) for _, s in additions],
    new_rows_by_actual_hitter=dict(Counter(s["side"] for _, s in additions)),
    files=dict(
      augmented=str(augmented),
      augmented_sha256=digest(augmented),
      baseline=str(args.baseline),
      baseline_sha256=digest(args.baseline),
      sample_sha256=digest(args.folder / "aligned_samples.npz"),
    ),
    baseline=old,
    candidate=new,
    comparisons=paired,
    selected="augmented" if wins else "baseline",
    selected_weight=str(augmented if wins else args.baseline),
  )
  (args.folder / "comparison.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
