"""Train independent placement policies on points between two simulated G1 robots."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from supermimic.scripts.train_mobile_badminton import MobilePrior

from .athletes import PlayerStyle
from .curved_net import select_net
from .duel_scoring import native_outcome
from .footwork import WEIGHTS
from .fullcourt import launch_velocity
from .fullcourt_jump import JumpFullCourt
from .game import launch_racket_serve
from .intent_rl import IntentPolicy
from .match import play_match
from .power_match import RoleMatchPlanner
from .recording import write_video
from .scene import SIDES
from .stroke import StrokePlanner

NAMES = ("lin_dan", "lee_chong_wei")
# Each action is a requested interception plane in the opponent's court, metres
# from the net and lateral metres in the hitter's own forward-facing coordinates.
ZONES = np.array([[d, y] for d in (1.15, 2.65, 4.55) for y in (-1.72, 0, 1.72)])
N_FEATURES = 11
# After a player's last stroke, choose a base for their next return. Coordinates
# are home depth and lateral offset relative to the line of the actual live ball.
COVER = np.array([[2.6, 0.0], [2.6, 0.9], [2.6, -0.9], [1.75, 0.25], [3.75, 0.25]])
WEIGHT_SHAPE = (2, N_FEATURES, len(ZONES) + len(COVER))


def distribution(weights, obs):
  logits = np.asarray(obs) @ weights
  e = np.exp(logits - np.max(logits))
  return e / e.sum()


class DuelCourt(JumpFullCourt):
  def serve_velocity(self, side, origin, velocity):
    if self.serve != "standard":
      return super().serve_velocity(side, origin, velocity)
    # This one stochastic incoming shuttle is the only external input in the point.
    # Every later translation/rotation is the result of native aerodynamics and contact.
    sign = 2 * side - 1
    depth, lane, height, flight = self.feed
    target = np.array([sign * depth, sign * lane, height])
    return origin, launch_velocity(self.planner.shuttle, origin, target, flight)


class DuelPlanner(RoleMatchPlanner):
  def play_jump_turn(self, env, side, previous, rng):
    if getattr(self.court, "air_option", None) is not None:
      return self.court.air_option.play(self, env, side, previous)
    return super().play_jump_turn(env, side, previous, rng)

  def predict(self, data, side, basis, params, time_to_hit):
    cost, flight = super().predict(data, side, basis, params, time_to_hit)
    if getattr(self.court, "duel_repair_face", False):
      # Give contact and predicted net clearance precedence over the exact
      # desired placement while the player is stretched. Keep native rollouts
      # and the model's original cost ordering within each class of candidates.
      hit = flight[:, 0].astype(bool)
      clears = (flight[:, 7] > 0.15) & (flight[:, 6] > 1.58)
      cost = 12 * cost / (12 + cost) + np.where(hit, 15 * ~clears, 30)
    return cost, flight

  def choose(self, data, side, basis, time_to_hit, prior=None, verbose=False):
    """Track ground placement within a finite per-swing native simulation budget."""
    self.balance_offset = self.court.balance(data)
    nominal = StrokePlanner.controls(self, side, basis, np.zeros((1, 6)), time_to_hit)[
      0
    ]
    self.preview_drive(data, nominal)
    self.schedules[(id(basis), len(nominal))] = (basis, nominal)
    base = np.zeros(6) if prior is None else prior
    bound = np.array([0.2, 0.17, 0.19, 0.75, 0.72, 0.88])
    scale = np.array([0.045, 0.032, 0.038, 0.14, 0.12, 0.17])
    best = np.clip(base, -bound, bound)
    loss_best = np.inf
    info_best = None
    for width in (1.0, 0.35):
      candidates = np.vstack(
        [best, np.zeros(6), best + self.rng.normal(size=(18, 6)) * width * scale]
      )
      if info_best is not None and info_best[1]:
        refine = self.target_updates(
          data, side, basis, time_to_hit, best, info_best, scale, (0.0015,)
        )
        if len(refine):
          candidates = np.vstack([candidates, refine])
      candidates = np.clip(candidates, -bound, bound)
      costs, info = self.predict(data, side, basis, candidates, time_to_hit)
      k = int(np.argmin(costs))
      if costs[k] < loss_best:
        best, loss_best, info_best = candidates[k], float(costs[k]), info[k]
      if info_best[1] and info_best[6] > 1.57 and np.linalg.norm(info_best[2:4]) < 0.32:
        break
    return best, info_best, loss_best

  def observation_for(self, data, side):
    sign = 1 - 2 * side
    opponent = 1 - side
    own, other = data.xpos[self.court.pelves, :2][[side, opponent]]
    other_dof = self.court.walkers[opponent].angular - 3
    v = data.qvel[other_dof : other_dof + 2]
    return np.clip(
      np.array(
        [
          1.0,
          abs(own[0]) / 3 - 1,
          sign * own[1] / 1.4,
          abs(other[0]) / 3 - 1,
          sign * other[1] / 1.4,
          sign * v[0],
          sign * v[1],
          abs(self.interception[0]) / 3 - 1,
          sign * self.interception[1] / 1.4,
          self.interception[2] - 1.2,
          self.court.arrival_time - data.time - 0.65,
        ]
      ),
      -2,
      2,
    )

  def start_turn(self, data, side, previous, rng):
    if self.court.turning is not None:
      self.court.turn_live = (
        not self.court.turning.from_third
        or (previous is not None and previous.get("kind") != "service")
        or self.court.serve != "standard"
      )
      if getattr(self.court, "running_gait", None) is not None:
        for walker in self.court.walkers:
          walker.running_gait = (
            self.court.running_gait if self.court.turn_live else None
          )
    super().start_turn(data, side, previous, rng)
    sign = 1 - 2 * side
    opponent = 1 - side
    own, other = data.xpos[self.court.pelves, :2][[side, opponent]]
    obs = self.observation_for(data, side)
    action = None
    if self.actors is not None:
      prob = distribution(self.actors[side, :, : len(ZONES)], obs)
      action = int(self.selection_rng[side].choice(len(ZONES), p=prob))
      target = sign * ZONES[action]
      self.destination = target.copy()
      self.tactical_destination = target.copy()
      self.target_x = abs(target[0])
      self.max_stroke_speed = 10.5
      self.launch_cache.clear()
    self.turns.append(
      dict(
        side=side,
        time_s=float(
          data.time - getattr(self.court, "point_start_time", self.time_origin)
        ),
        obs=obs.tolist(),
        action=action,
        target_xy=self.destination.tolist(),
        opponent_xy=other.tolist(),
        own_xy=own.tolist(),
        incoming_intercept=self.interception.tolist(),
      )
    )
    if (
      previous is not None
      and self.actors is not None
      and self.actors.shape[-1] > len(ZONES)
    ):
      # The waiting player only observes where the shuttle is currently going.
      # They do not observe the returner's private zone or sampled shot family.
      defensive_obs = self.observation_for(data, opponent)
      prob = distribution(self.actors[opponent, :, len(ZONES) :], defensive_obs)
      choice = int(self.cover_rng[opponent].choice(len(COVER), p=prob))
      depth, line = COVER[choice]
      target = np.array([sign * depth, line * (1 if self.interception[1] >= 0 else -1)])
      self.court.goals[opponent] = target
      self.covers.append(
        dict(
          side=opponent,
          time_s=float(
            data.time - getattr(self.court, "point_start_time", self.time_origin)
          ),
          obs=defensive_obs.tolist(),
          action=choice,
          target_xy=target.tolist(),
          own_xy=other.tolist(),
        )
      )
    if getattr(self, "reception", None) is not None:
      self.reception.choose(self, data, side)


def episode(
  task,
  *,
  server_and_score=None,
  reception=None,
  turning=None,
  running_gait=None,
  leg_trace_path=None,
  air_option=False,
  opening_feed=None,
  opening_flight_s=1.65,
):
  seed, mode, weights, seconds, workers, video = task
  if opening_feed is not None and (
    server_and_score is not None
    or opening_feed not in {"rear-left", "rear-right", "front-left", "front-right"}
    or not np.isfinite(opening_flight_s)
    or opening_flight_s <= 0
  ):
    raise ValueError(
      "A corner feed needs its own opening, a valid quadrant, and a positive flight time"
    )
  torch.set_num_threads(1)
  rng = np.random.default_rng(np.random.SeedSequence([seed, 7157]))
  with select_net("bwf"):
    court = DuelCourt(
      jump_mode="policy",
      jump_motor="fast",
      jump_iterations=3,
      jump_workers=workers,
      fast_approach=True,
    )
    if hasattr(turning, "reset"):
      turning.reset(seed)
    court.air_option = None
    if air_option:
      from .native_air_option import AirOption

      court.air_option = AirOption(workers, seed)
    court.turning = turning
    if opening_feed:
      court.serve = opening_feed
      court.start_at_base = True
      court.feed_time = opening_flight_s
    court.running_gait = running_gait
    if running_gait is not None and (turning is None or not turning.from_third):
      for walker in court.walkers:
        walker.running_gait = running_gait
    court.duel_leg_metrics = mode != "selfplay"
    court.duel_leg_trace_path = leg_trace_path
    court.predict_intercept_pose = reception is not None
    court.feed = [
      rng.uniform(1.75, 3.1),
      rng.uniform(-0.80, 0.80),
      rng.uniform(1.1, 1.4),
      rng.uniform(0.79, 1.05),
    ]
    physical_service = opening_feed is None and (
      server_and_score is not None or seed % 4 == 0
    )
    if physical_service:
      if server_and_score is None:
        server, score = (int(rng.integers(2)) for _ in range(2))
      else:
        server, scoreboard = server_and_score
        score = scoreboard[server]

      def service():
        delivery = launch_racket_serve(court, server, score, workers=workers)
        for walker in court.walkers:
          walker.reset()
        court.goals = delivery.data.xpos[court.pelves, :2].copy()
        court.commands.fill(0)
        court.next_command = 0.0
        court.arrival_time = np.inf
        court.active_receiver = None
        court.height.fill(0.74)
        court.point_start_time = delivery.release_time
        return delivery

      court.racket_serve_start = service
    paths = WEIGHTS.parent
    profiles = [
      PlayerStyle.load(paths / "athletes_fullcourt" / (n + ".json")) for n in NAMES
    ]
    heads = [
      IntentPolicy.load(paths / "athletes_intent_expanded" / (n + ".pt")) for n in NAMES
    ]
    try:
      with DuelPlanner(
        court,
        workers,
        MobilePrior.load(paths / "g1_moving_aligned.npz"),
        profiles,
        heads,
        0.40 if mode == "cooperative" else None,
      ) as pl:
        pl.actors = weights
        pl.reception = reception
        pl.turns = []
        pl.covers = []
        pl.cover_rng = [
          np.random.default_rng(np.random.SeedSequence([seed, s, 67110]))
          for s in (0, 1)
        ]
        pl.selection_rng = [
          np.random.default_rng(np.random.SeedSequence([seed, side, 1319]))
          for side in (0, 1)
        ]
        r = play_match(court, pl, seed, seconds, record=bool(video))
        if video:
          court.video_title = {
            "zh": "G1 全场自博弈 · 实时来球选点与回位",
            "en": "G1 competitive self-play / placement and recovery",
          }
          if server_and_score is not None:
            near, far = scoreboard
            serving_side = ("林丹侧", "李宗伟侧")[server]
            court.video_title = {
              "zh": f"林丹侧  {near} — {far}  李宗伟侧    ·    {serving_side}发球",
              "en": f"Lin Dan {near} - {far} Lee Chong Wei  /  {SIDES[server]} serves",
            }
          if not physical_service:
            court.video_opening = {"zh": "随机来球开局", "en": "Variable opening feed"}
          for index, shot in enumerate(r["strokes"]):
            xy = shot.get("desired_receiver_contact_xy")
            if xy is None or shot.get("jump_attempt") is not None:
              continue
            hand = "林丹侧" if shot["side"] == "near" else "李宗伟侧"
            shot["video_caption"] = {
              "zh": f"第 {index + 1} 拍 · {hand} · 目标深 {abs(xy[0]):.1f} m / 横 {xy[1]:+.1f} m",
              "en": f"Stroke {index + 1} / target depth {abs(xy[0]):.1f} m, lateral {xy[1]:+.1f} m",
            }
          write_video(court, r.pop("frames"), video, profiles, r["strokes"])
        if court.air_option is not None:
          r["air_options"] = court.air_option.events
        outcome = native_outcome(r)
        if hasattr(turning, "decisions"):
          r["turn_decisions"] = turning.decisions
        if reception is not None:
          r["reception_decisions"] = reception.decisions
        r.update(
          run=mode,
          winner=outcome["winner"],
          outcome=outcome,
          decisions=pl.turns,
          cover_decisions=pl.covers,
          opening_mode="physical_racket_service"
          if physical_service
          else "variable_feed",
          feed_target=None if physical_service else list(court.feed),
          reward_rule="terminal win +1, loss -1 and +0.15 per own legal net return",
          placement_mode="cooperative 0.4 m reach cap"
          if weights is None
          else "absolute opponent court interception targets",
        )
        if opening_feed:
          r.update(
            opening_mode="corner_feed_from_base",
            feed_target=None,
            quadrant=opening_feed,
            requested_flight_time_s=opening_flight_s,
          )
        return r
    finally:
      court.close()


def update(actors, moments, baseline, batch, step, lr, *, cover=False):
  # Score-function gradient credits only the actions sampled by the live actor.
  # Undecided/time-limited points receive only shaping for observed legal returns.
  grads = np.zeros_like(actors)
  values = [[], []]
  for row in batch:
    strokes = row["strokes"]
    visits = row["cover_decisions" if cover else "decisions"]
    for i, d in enumerate(visits):
      side = d["side"]
      if row["trainable"][side] is False:
        continue
      # Match a turn to the actual next legal strike. A missed swing has no
      # credit even when a future stroke by that player passes over the net.
      end = visits[i + 1]["time_s"] if i + 1 < len(visits) else np.inf
      if cover:
        end = next((t["time_s"] for t in visits[i + 1 :] if t["side"] == side), np.inf)
      hit = next(
        (
          h
          for h in strokes
          if h["side"] == SIDES[side]
          and d["time_s"] - 0.0006 <= h["time"] <= end + 0.0006
        ),
        None,
      )
      if not cover and hit and hit.get("jump_attempt") is not None:
        continue
      cross = bool(
        hit
        and any(
          hit["time"] <= c["time"]
          and c["cork_clearance_m"] > 0
          and c["within_singles"]
          and not any(hit["time"] < s["time"] < c["time"] for s in strokes)
          for c in row["crossings"]
        )
      )
      term = 0 if row["winner"] is None else (1 if row["winner"] == side else -1)
      if row["winner"] is None and not cross:
        continue
      reward = term + 0.15 * cross
      obs = np.asarray(d["obs"])
      score = -distribution(actors[side], obs)
      score[d["action"]] += 1
      grads[side] += np.outer(obs, score) * (reward - baseline[side])
      values[side].append(reward)
  for side in (0, 1):
    if not values[side]:
      continue
    grad = grads[side] / len(values[side])
    moments[0, side] = 0.9 * moments[0, side] + 0.1 * grad
    moments[1, side] = 0.999 * moments[1, side] + 0.001 * grad**2
    actors[side] += (
      lr
      * (moments[0, side] / (1 - 0.9**step))
      / (np.sqrt(moments[1, side] / (1 - 0.999**step)) + 1e-8)
    )
    np.clip(actors[side], -3, 3, out=actors[side])
    baseline[side] = 0.8 * baseline[side] + 0.2 * np.mean(values[side])
  return [len(v) for v in values]


def train(a, pool):
  rng = np.random.default_rng(a.seed)
  state = a.out / "state.npz"
  actors = np.zeros(WEIGHT_SHAPE)
  moments = np.zeros((2, *WEIGHT_SHAPE))
  baseline = np.zeros((2, 2))
  history = [actors.copy()]
  first = 0
  if a.resume:
    with np.load(state) as ck:
      actors, moments, baseline = ck["actors"], ck["moments"], ck["baseline"]
      history = list(ck["history"])
      first = int(ck["generation"])
      rng.bit_generator.state = json.loads(str(ck["rng"]))
      if "batch_size" in ck and (
        int(ck["batch_size"]) != a.batch or int(ck["seed"]) != a.seed
      ):
        raise ValueError("Keep the original training seed and batch size when resuming")
    if actors.shape[-1] == len(ZONES):
      pad = ((0, 0), (0, 0), (0, len(COVER)))
      actors = np.pad(actors, pad)
      moments = np.pad(moments, ((0, 0), *pad))
      history = [np.pad(h, pad) for h in history]
      baseline = np.stack((baseline, np.zeros(2)))
    # A crash after appending point records but before the atomic checkpoint
    # should replay that uncommitted generation exactly once.
    log = a.out / "training.jsonl"
    with log.open("r+b") as file:
      while line := file.readline():
        try:
          gen = json.loads(line)["generation"]
        except (ValueError, KeyError):
          gen = first
        if gen >= first:
          file.seek(-len(line), os.SEEK_CUR)
          file.truncate()
          break
  elif state.exists() or (a.out / "training.jsonl").exists():
    raise FileExistsError("Use --resume for an existing native duel training directory")
  for gen in range(first, first + a.generations):
    tasks = []
    trainable = []
    for j in range(a.batch):
      frozen = j % 4 if j % 4 < 2 and gen else -1
      opponent = history[rng.integers(len(history))] if frozen >= 0 else actors
      ws = actors.copy()
      if frozen >= 0:
        ws[frozen] = opponent[frozen]
      tasks.append(
        (a.seed + gen * a.batch + j, "selfplay", ws, a.seconds, a.workers, None)
      )
      trainable.append([frozen != s for s in (0, 1)])
    batch = list(pool.imap(episode, tasks))
    with (a.out / "training.jsonl").open("a") as f:
      for row, live in zip(batch, trainable, strict=True):
        row.update(generation=gen, trainable=live)
        f.write(json.dumps(row, allow_nan=False) + "\n")
    taken = update(
      actors[:, :, : len(ZONES)],
      moments[:, :, :, : len(ZONES)],
      baseline[0],
      batch,
      gen + 1,
      a.lr,
    )
    cover_taken = update(
      actors[:, :, len(ZONES) :],
      moments[:, :, :, len(ZONES) :],
      baseline[1],
      batch,
      gen + 1,
      a.lr,
      cover=True,
    )
    history.append(actors.copy())
    history = history[-12:]
    tmp = state.with_suffix(".tmp.npz")
    np.savez(
      tmp,
      actors=actors,
      moments=moments,
      baseline=baseline,
      history=history,
      generation=gen + 1,
      batch_size=a.batch,
      seed=a.seed,
      rng=json.dumps(rng.bit_generator.state),
    )
    os.replace(tmp, state)
    for s, name in enumerate(NAMES):
      np.save(a.out / (name + ".npy"), actors[s])
    print(
      "generation",
      gen + 1,
      "point wins",
      *[sum(v["winner"] == s for v in batch) for s in (0, 1)],
      "legal returns",
      sum(v["returns"] for v in batch),
      "decisions",
      taken,
      "cover decisions",
      cover_taken,
      flush=True,
    )


def evaluate(a, pool):
  with np.load(a.out / "state.npz") as ck:
    final = ck["actors"]
  print("evaluating", flush=True)
  tasks = []
  zero = np.zeros_like(final)
  configurations = dict(
    cooperative=None,
    initial=zero,
    trained=final,
    near_vs_initial=np.stack([final[0], zero[1]]),
    far_vs_initial=np.stack([zero[0], final[1]]),
  )
  for seed in range(a.eval_seed, a.eval_seed + a.eval_points):
    for mode in a.eval_modes:
      tasks.append((seed, mode, configurations[mode], a.seconds, a.workers, None))
  best = None
  temp = a.out / "holdout.partial.jsonl"
  with temp.open("w") as f:
    for row in pool.imap(episode, tasks):
      f.write(json.dumps(row, allow_nan=False) + "\n")
      f.flush()
      if row["run"] == "trained":
        rank = (
          row["outcome"]["scored"] and row["returns"] >= 2,
          row["returns"],
          row["hits"],
        )
        if best is None or rank > best[0]:
          best = (rank, row)
  os.replace(temp, a.out / "holdout.jsonl")
  if best:
    selected = best[1]
    movie = a.out / "heldout_real_time.part.mp4"
    replay = episode(
      (
        selected["seed"],
        "trained",
        final,
        a.seconds,
        a.workers,
        str(movie),
      )
    )
    if (
      replay["outcome"] != selected["outcome"]
      or replay["returns"] != selected["returns"]
    ):
      raise RuntimeError("Video replay does not match the evaluated native point")
    os.replace(movie, a.out / "heldout_real_time.mp4")


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--mode", choices=("train", "eval", "both"), default="both")
  ap.add_argument("--parallel", type=int, default=8)
  ap.add_argument("--workers", type=int, default=1)
  ap.add_argument("--generations", type=int, default=8)
  ap.add_argument("--batch", type=int, default=16)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--seed", type=int, default=371000)
  ap.add_argument("--eval-seed", type=int, default=843000)
  ap.add_argument("--eval-points", type=int, default=12)
  ap.add_argument(
    "--eval-modes",
    nargs="+",
    default=["cooperative", "initial", "trained", "near_vs_initial", "far_vs_initial"],
  )
  ap.add_argument("--lr", type=float, default=0.09)
  ap.add_argument("--resume", action="store_true")
  a = ap.parse_args()
  if min(a.batch, a.parallel, a.workers, a.generations, a.eval_points) <= 0:
    ap.error("positive worker and sample counts required")
  torch.set_num_threads(1)
  a.out.mkdir(exist_ok=True, parents=True)
  with mp.get_context("fork").Pool(a.parallel) as pool:
    if a.mode in ("both", "train"):
      train(a, pool)
    if a.mode in ("both", "eval"):
      evaluate(a, pool)


if __name__ == "__main__":
  main()
