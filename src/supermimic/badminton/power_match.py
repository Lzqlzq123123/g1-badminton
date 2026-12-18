"""Play a native full-court match using learned role intent and a trained jump stroke."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.scripts.train_mobile_badminton import JumpMobilePlanner, MobilePrior

from .athletes import CONTACTS, FAMILIES, PlayerStyle, classify_contact
from .footwork import WEIGHTS
from .fullcourt_jump import JumpFullCourt
from .intent_rl import IntentPolicy
from .match import play_match
from .rally_value import RallyValue, context
from .scene import HALF_WIDTH, NET_HEIGHT
from .smash_rl import FEED, SPREAD, LearnedSmash, StrikeActor


class MobileLearnedSmash(LearnedSmash):
  def __init__(self, court, side, *, actor, workers, proposals):
    super().__init__(court, side, actor, workers)
    self.proposals = proposals

  def project(self, drives):
    """Independently check the proposed drives through racket release and net flight."""
    state, signal = self.pool.rollout(self.model, self.work, self.initial, drives)
    state, signal = state[0], signal[0]
    position = state[:, 1 + self.bq : 4 + self.bq] * self.frame
    hits = np.flatnonzero(signal[:, self.touch] > 0)
    result = dict(physical_contact=bool(len(hits)), accept=False)
    if not len(hits):
      return result
    first = hits[0]
    end = min(len(state) - 1, hits[-1] + 2)
    d = self.work[0]
    mujoco.mj_setState(self.model, d, state[first], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    mujoco.mj_forward(self.model, d)
    airborne = (
      not self.jump.feet_on_floor(d).any() and self.jump.sole_clearance(d).min() > 0.01
    )
    iv = 1 + self.model.nq + self.bv
    outgoing = state[end, iv : iv + 3] * self.frame
    net = np.flatnonzero(position[end:, 0] > 0)
    result.update(airborne=bool(airborne), outgoing=outgoing.tolist())
    if not len(net):
      return result
    idx = end + net[0]
    p, q = position[idx - 1 : idx + 1]
    cross = p + (q - p) * (-p[0] / (q[0] - p[0]))
    tape = signal[first : idx + 1, self.model.sensor("net_contact").adr[0]].max() > 0
    result.update(
      crossing_xyz=cross.tolist(),
      accept=bool(
        airborne
        and outgoing[0] > 4
        and outgoing[2] < 0
        and not tape
        and cross[2] > NET_HEIGHT + 0.014
        and abs(cross[1]) <= HALF_WIDTH
      ),
    )
    return result

  def plan(self, data, rng, iterations, *, verify_stance_recovery=True):
    # Record the actual distribution shift. The actor clips its six live-ball
    # features to five feed ranges; the subsequent search uses the unclipped physics.
    pos = data.qpos[self.bq : self.bq + 3].copy()
    pos[:2] -= data.xpos[self.jump.pelvis, :2] - [(-1, 1)[self.side] * 2.45, 0]
    observed = np.r_[pos * self.frame, data.qvel[self.bv : self.bv + 3] * self.frame]
    normalized = (observed - FEED) / SPREAD
    controls, info = super().plan(
      data, rng, iterations, verify_stance_recovery=verify_stance_recovery
    )
    projection = self.project(controls)
    info.update(
      accept_jump=projection["accept"],
      projection=projection,
      live_feed_coordinates=observed.tolist(),
      standardized_feed_features=normalized.tolist(),
      features_outside_training_range=int((np.abs(normalized) > 1).sum()),
      actor_inputs_clipped=int((np.abs(normalized) > 5).sum()),
      additional_proposals_per_round=self.proposals,
    )
    return controls, info


class RoleMatchPlanner(JumpMobilePlanner):
  def __init__(self, court, workers, ground, profiles, role_models, reach, critic=None):
    super().__init__(court, workers, ground, profiles, reach=reach)
    self.spatial = role_models
    self.critic = critic
    self.decisions = []
    self.time_origin = None

  def choose_intent(self, data, side, point, lateral, speed, history, rng):
    if self.time_origin is None:
      self.time_origin = data.time
    choice = super().choose_intent(data, side, point, lateral, speed, history, rng)
    # Include missed swings so the next training round has the chosen action
    # even when the physical contact detector never fires.
    self.decisions.append(
      dict(
        time_s=float(data.time - self.time_origin),
        player=self.profiles[side].name,
        family=choice.family,
        direction=choice.direction,
        observation=dict(self.observation),
      )
    )
    return choice

  def select_role_intent(
    self, policy, own, opp, side, point, lateral, speed, history, rng
  ):
    contact = CONTACTS[classify_contact(lateral, point[2])]
    families, regions = policy.probabilities(
      own, opp, history[0] if history else None, contact
    )
    direction_prior = np.array(
      [policy.direction_probabilities(contact, f) for f in FAMILIES]
    )
    joint = families[:, None] * direction_prior
    self.observation["human_joint_prior"] = joint.tolist()
    if self.critic is not None:
      x = context(point[2], lateral, speed, history[0] if history else None)
      joint, notes = self.critic.distribution(policy.athlete, x, joint)
      self.observation.update(notes, offline_joint_policy=joint.tolist())
    families = joint.sum(axis=1)
    family = int(rng.choice(len(families), p=families))
    directions = joint[family] / families[family]
    direction = int(rng.choice(len(directions), p=directions))
    chosen = self.profiles[side].realize(family, direction, point[2], speed)
    self.observation.update(
      intent_network=policy.athlete,
      contact_class=contact,
      neural_direction_given_family=directions.tolist(),
    )
    return families, regions, np.ones_like(families), chosen


def summarize(result):
  attempts = result["jump_attempts"]
  return {
    k: result[k]
    for k in ("seed", "seconds", "reason", "hits", "returns", "pelvis_path_length_m")
  } | dict(
    jump_attempts=sum("jump_start_s" in a for a in attempts),
    strict_power_crossings=sum(
      bool(a.get("contact_was_airborne"))
      and bool(a.get("net_crossing"))
      and a.get("outgoing_velocity") is not None
      and float(np.linalg.norm(a["outgoing_velocity"])) >= 15
      and a["outgoing_velocity"][2] <= -1.5
      for a in attempts
    ),
    stable_landed_airborne_crossings=sum(
      bool(a.get("contact_was_airborne"))
      and bool(a.get("net_crossing"))
      and "first_stable_landing_s" in a
      for a in attempts
    ),
    rejected_jump_proposals=sum(a.get("ground_fallback", False) for a in attempts),
    airborne_contacts=sum(a.get("contact_was_airborne", False) for a in attempts),
    airborne_downward_crossings=sum(
      bool(a.get("contact_was_airborne"))
      and bool(a.get("net_crossing"))
      and a.get("outgoing_velocity") is not None
      and a["outgoing_velocity"][2] < 0
      for a in attempts
    ),
  )


def main():
  root = WEIGHTS.parent
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--seeds", nargs="+", type=int, required=True)
  p.add_argument("--seconds", type=float, default=30.0)
  p.add_argument("--workers", type=int, default=4)
  p.add_argument(
    "--reach",
    type=float,
    default=0.20,
    help="Receiver-relative target lead cap in m, 0 selects unbounded tactics",
  )
  p.add_argument("--proposals", type=int, default=18)
  p.add_argument("--mode", choices=("opportunity", "policy"), default="policy")
  p.add_argument(
    "--serve",
    default="standard",
    choices=("standard", "rear-left", "rear-right", "front-left", "front-right"),
  )
  p.add_argument("--profiles", type=Path, default=root / "athletes_fullcourt")
  p.add_argument("--intent", type=Path, default=root / "athletes_intent")
  p.add_argument("--strike", type=Path, default=root / "power_rl/smash.pt")
  p.add_argument("--ground", type=Path, default=root / "g1_moving_aligned.npz")
  p.add_argument(
    "--critic", type=Path, help="Apply a fitted conservative rally action-value head"
  )
  p.add_argument("--out", type=Path, required=True)
  p.add_argument(
    "--video",
    type=Path,
    help="Render the rally with most airborne downward crossings, then most legal returns",
  )
  a = p.parse_args()
  if a.proposals < 0 or a.workers < 1 or a.seconds <= 0:
    p.error("Invalid proposal count, worker count or duration")
  a.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  strike = StrikeActor().eval()
  saved = torch.load(a.strike, map_location="cpu", weights_only=True)
  strike.load_state_dict(saved["actor"])
  names = ("lin_dan", "lee_chong_wei")
  role_paths = [a.intent / (name + ".pt") for name in names]
  heads = [IntentPolicy.load(path) for path in role_paths]
  profiles = [PlayerStyle.load(a.profiles / (name + ".json")) for name in names]
  critic = RallyValue.load(a.critic) if a.critic else None
  if a.critic:
    fit = json.loads(a.critic.with_name("training.json").read_text())
    overlap = set(a.seeds).intersection(fit["seeds"])
    if overlap:
      raise ValueError(
        f"Evaluation seeds overlap the offline training set: {sorted(overlap)}"
      )
  files = [
    a.strike,
    a.ground,
    WEIGHTS / "walk.onnx",
    WEIGHTS / "stand.onnx",
    *role_paths,
    *[a.profiles / (name + ".json") for name in names],
  ]
  if a.critic:
    files.append(a.critic)
  provenance = {
    str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
  }
  settings = dict(
    offline_critic=bool(a.critic),
    horizon_seconds=a.seconds,
    mode=a.mode,
    serve=a.serve,
    proposals_per_round=a.proposals,
    lead_cap_m=a.reach or None,
    trained_strike_trajectories=saved.get("trajectories"),
    sha256=provenance,
  )
  trials = []
  best = None
  for seed in a.seeds:
    court = JumpFullCourt(
      jump_mode=a.mode,
      serve=a.serve,
      fast_approach=a.reach == 0,
      jump_factory=partial(
        MobileLearnedSmash, actor=strike, workers=a.workers, proposals=a.proposals
      ),
    )
    try:
      with RoleMatchPlanner(
        court,
        a.workers,
        MobilePrior.load(a.ground),
        profiles,
        heads,
        a.reach or None,
        critic=critic,
      ) as planner:
        result = play_match(court, planner, seed, a.seconds, record=bool(a.video))
      result["control_decisions"] = planner.decisions
      frames = result.pop("frames", None)
      result["control"] = settings
      entry = summarize(result)
      trials.append(entry)
      (a.out / f"{seed}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
      )
      print(entry, flush=True)
      key = (entry["airborne_downward_crossings"], entry["returns"])
      if a.video and (best is None or key > best[0]):
        from .recording import write_video

        write_video(court, frames, a.video, profiles, result["strokes"])
        best = (key, seed)
      summary = dict(
        control=settings, trials=trials, video_seed=best[1] if best else None
      )
      (a.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
      )
    finally:
      court.close()


if __name__ == "__main__":
  main()
