"""Independent two-player PPO on full-court G1 badminton with a frozen opponent pool."""

import argparse
import copy
import errno
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch

from .footwork import WEIGHTS
from .power_rl import PlayerController, PlayerNetwork, stack_sides, update

NAMES = ("lin_dan", "lee_chong_wei")
BASELINE = WEIGHTS.parent / "power_athletes_final" / "players_800.pt"
PUBLISHED = WEIGHTS.parent / "g1_selfplay_league" / "official"
DEST = PUBLISHED.parent / "training"


def atomic_save(path, data):
  temp = path.with_suffix(".tmp")
  torch.save(data, temp)
  temp.replace(path)


def archive_generation(output, iteration):
  """Publish the three immutable files together after the resume is committed."""
  folder = output / "generations"
  folder.mkdir(exist_ok=True)
  target = folder / f"{iteration:06d}"
  names = [*(name + ".pt" for name in NAMES), "resume.pt"]
  if target.exists():
    if not all((target / name).is_file() for name in names):
      raise ValueError(f"Incomplete existing checkpoint archive: {target}")
    return target
  with tempfile.TemporaryDirectory(dir=folder) as tmp:
    stage = Path(tmp) / "checkpoint"
    stage.mkdir()
    for name in names:
      try:
        os.link(output / name, stage / name)
      except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.ENOTSUP, errno.EPERM, errno.EMLINK):
          raise
        shutil.copy2(output / name, stage / name)
    try:
      stage.rename(target)
    except OSError as exc:
      if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not all(
        (target / name).is_file() for name in names
      ):
        raise
  return target


def cpu_weights(model):
  return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def record_physical_frame(env, env_ids):
  # This hook runs before any terminated court is automatically reset.
  if getattr(env, "league_frames", None) is not None:
    s = env.scene["power"].data
    env.league_frames.append(
      (
        env.sim.data.qpos.detach().cpu().numpy().copy(),
        s.metrics["hits"].sum(1).long().cpu().numpy().copy(),
        s.metrics["legal_returns"].sum(1).long().cpu().numpy().copy(),
      )
    )


def environment(args):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg

  from .curved_net import select_net
  from .duel_openings import duel_serve
  from .power_court import numerical_failure
  from .power_task import make_power_cfg

  with select_net(args.net):
    cfg = make_power_cfg(
      skill="rally",
      num_envs=args.courts,
      episode_length_s=args.point_seconds,
      physics_dt=args.dt,
      duel_rules=True,
    )
  cfg.seed = args.seed
  if args.turn_run:
    from mjlab.managers.event_manager import EventTermCfg

    from .turn_running import sample_post_physics

    cfg.events["measure_turns"] = EventTermCfg(func=sample_post_physics, mode="step")
  if args.video:
    from mjlab.managers.event_manager import EventTermCfg

    cfg.events["capture_match"] = EventTermCfg(func=record_physical_frame, mode="step")
  cfg.events["serve"].func = duel_serve
  cfg.events["serve"].params = {"skill": "rally"}
  cfg.terminations["numerical"] = TerminationTermCfg(func=numerical_failure)
  if getattr(args, "mixed_curriculum", False):
    from .mixed_court import MixedCourt, mixed_end, reset_mixed

    cfg.events["serve"].func = reset_mixed
    cfg.terminations["physical_end"].func = mixed_end
  env = ManagerBasedRlEnv(cfg, device=args.device)
  env.leg_gain = getattr(args, "leg_gain", 1.0)
  env.ground_contact = getattr(args, "ground_contact", "direct")
  if getattr(args, "mixed_curriculum", False) and not hasattr(env, "mixed_court"):
    env.mixed_court = MixedCourt(env.num_envs, env.device)
  return env


def controller(env):
  ctl = PlayerController(
    env,
    WEIGHTS.parent / "athletes_intent_expanded",
    athletic=True,
    student=WEIGHTS.parent / "power_rl" / "ground_student.pt",
    reach=1.0,
  )
  # The opponent's nine receiving regions cover the singles court in metres.
  # Their indices stay compatible with the supervised role-specific tactical priors.
  centres = [
    [lane, depth] for lane in (-1.80, 0.0, 1.80) for depth in (1.45, 3.65, 5.65)
  ]
  ctl.leg_gain = getattr(env, "leg_gain", 1.0)
  ctl.ground_contact = getattr(env, "ground_contact", "direct")
  ctl.defensive_velocity = 1.8
  ctl.centres[:] = torch.tensor(centres, device=env.device)
  return ctl


def reset(env, ctl, seed):
  env.reset(seed=seed)
  ctl.after(torch.ones(env.num_envs, device=env.device, dtype=torch.bool))
  ctl.ground_plan = None
  ctl.ground_hint = None
  return ctl.state()


def sliced(items, index):
  return tuple(x[index] for x in items)


def compete(live, frozen, inp, n, *, evaluate=False, option_logp=False):
  # First quarter: current near vs frozen far. Middle half: current vs current.
  # Last quarter: frozen near vs current far. A point keeps its assigned opponents.
  q = n // 4
  intervals = (
    (live[0], 0, n - q),
    (frozen[0], n - q, n),
    (frozen[1], n, n + q),
    (live[1], n + q, 2 * n),
  )
  output = []
  for net, start, end in intervals:
    output.append(
      net.decide(
        *sliced(inp, slice(start, end)), deterministic=evaluate, option_logp=option_logp
      )
    )
  return tuple(torch.cat(pieces) for pieces in zip(*output, strict=True))


def competitive_reward(sensor, stats, previous_returns, done, invalid):
  from .duel_scoring import point_rewards, power_winners

  won = power_winners(sensor.last_court)
  won = torch.where(done & ~invalid, won, -1)
  points = point_rewards(won).to(previous_returns)
  measured = sensor.last_metrics
  crossed = (measured["legal_returns"] - previous_returns).clamp_min(0)
  # Finite potential for closing the distance to an observed live incoming shuttle.
  # One turn can earn at most 0.12, compared with 1 per crossing and 6 per point.
  receiving = stats["receiving"]
  proximity = torch.exp(-2.5 * measured["rack_distance"].square())
  before = torch.where(stats["new_turn"], 0.0, stats["nearest"])
  gain = (proximity - before).clamp_min(0) * receiving
  stats["approach_gain"] = gain
  stats["nearest"] = torch.where(
    done[:, None], 0.0, torch.maximum(before, proximity * receiving)
  )
  # A synthetic feed which nobody returned cannot earn a point for the other side.
  missed_opening = (done & (won < 0) & ~invalid & (measured["hits"].sum(1) == 0))[
    :, None
  ]
  penalty = stats.get("miss_cost", 0.20) * receiving * missed_opening
  reward = (
    6.0 * points
    + crossed
    + 0.12 * gain
    - penalty
    - 0.25 * measured["fallen"] * done[:, None]
  )
  reward = torch.where(invalid[:, None], 0.0, reward)
  return reward, won


def accounts(n, device):
  return {
    k: torch.zeros(n, device=device, dtype=torch.float64)
    for k in (
      "episodes",
      "scored",
      "near_wins",
      "far_wins",
      "no_hit",
      "hits",
      "crossings",
      "second_contact",
      "both_crossed",
      "timeout",
      "invalid",
    )
  }


def accumulate(count, sensor, done, won, trunc, bad):
  hits = sensor.last_metrics["hits"]
  crosses = sensor.last_metrics["legal_returns"]
  stats = {
    "episodes": done,
    "scored": won >= 0,
    "near_wins": won == 0,
    "far_wins": won == 1,
    "no_hit": hits.sum(1) == 0,
    "hits": hits.sum(1),
    "crossings": crosses.sum(1),
    "second_contact": hits.sum(1) >= 2,
    "both_crossed": crosses.min(1).values > 0,
    "timeout": trunc,
    "invalid": bad,
  }
  for k, value in stats.items():
    count[k] += torch.where(done, value.to(count[k]), 0.0)


def load_bank(seed_ck, args, env):
  nets = [PlayerNetwork(seed_ck["input_dim"]).to(env.device) for _ in NAMES]
  opts = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in nets]
  bank = {}
  for net in nets:
    net.load_state_dict(seed_ck["network"])
  bank[0] = [cpu_weights(m) for m in nets]
  step = 0
  memories = None
  if args.resume:
    ck = torch.load(args.resume, map_location="cpu", weights_only=True)
    step = ck["iteration"]
    for i, net in enumerate(nets):
      net.load_state_dict(ck["players"][i])
      opts[i].load_state_dict(ck["optimizers"][i])
    bank = ck["archive"]
    memories = ck.get("winning_strokes")
    if "successful_openings" in ck:
      env.opening_replay.restore(ck["successful_openings"])
    if tuple(ck["court_centres"]) != (1.45, 3.65, 5.65):
      raise ValueError("Incompatible court layout")
  if args.players:
    for side, name in enumerate(NAMES):
      ck = torch.load(
        args.players / (name + ".pt"), map_location="cpu", weights_only=True
      )
      if ck["input_dim"] != seed_ck["input_dim"] or ck["side"] != side:
        raise ValueError(f"Incompatible player weights for {name}")
      nets[side].load_state_dict(ck["network"])
  return nets, opts, bank, step, memories


def evaluation(env, ctl, learners, baseline, args, phase, *, cases=None):
  from .athletes import FAMILIES
  from .duel_scoring import REASONS, power_reasons, power_winners

  env.use_opening_replay = False
  if hasattr(env, "mixed_court"):
    from .mixed_court import STANDARD

    env.mixed_court.fixed_mode = STANDARD
  best_frames = best_row = best_rank = None
  out = {}
  for case, nets in (
    ("baseline_vs_baseline", baseline),
    ("steering_before_ppo", baseline),
    ("near_vs_baseline", [learners[0], baseline[1]]),
    ("baseline_vs_far", [baseline[0], learners[1]]),
    ("current_vs_current", learners),
  ):
    if case == "steering_before_ppo" and (not args.turn_run or phase != "after"):
      continue
    if args.turn_run:
      env.turn_sampling = True
      ctl.turn_mask = torch.tensor(
        [
          case in ("near_vs_baseline", "current_vs_current", "steering_before_ppo"),
          case in ("baseline_vs_far", "current_vs_current", "steering_before_ppo"),
        ],
        device=env.device,
      ).repeat_interleave(env.num_envs)
    if args.movement_only and case in ("near_vs_baseline", "baseline_vs_far"):
      continue
    if cases is not None and case not in cases:
      continue
    if phase == "before" and case != "baseline_vs_baseline":
      continue
    if phase == "after" and case == "baseline_vs_baseline":
      continue
    rows = []
    for block in range(args.eval_batches):
      seed = args.eval_seed + block
      torch.manual_seed(seed)
      states, inp = reset(env, ctl, seed)
      n = env.num_envs
      active = torch.ones(n, device=env.device, dtype=torch.bool)
      path = torch.zeros((n, 2), device=env.device)
      prev = stack_sides(states, "root_xy").reshape(2, n, 2).transpose(0, 1)
      if args.turn_run:
        from .turn_running import Motion

        motion = Motion(stack_sides(states, "yaw").reshape(2, n).T)
      hist = torch.zeros((n, 2), device=env.device)
      sensor = env.scene["power"].data
      opening = (
        env.sim.data.qpos[:, sensor.ballq : sensor.ballq + 3].detach().cpu().tolist()
      )
      opening_velocity = (
        env.sim.data.qvel[:, sensor.ballv : sensor.ballv + 3].detach().cpu().tolist()
      )
      opener = sensor.court[:, 0].long().cpu().tolist()
      shot_rows = [[] for _ in range(n)]
      choices = [[] for _ in range(n)]
      joint_low = joint_high = None
      nearest_reply = torch.full_like(path, float("inf"))
      if args.video and case == "current_vs_current":
        env.league_frames = []
        record_physical_frame(env, None)
      for step in range(math.ceil(args.point_seconds / env.step_dt) + 2):
        both = [
          m.decide(*sliced(inp, slice(i * n, (i + 1) * n)), deterministic=True)
          for i, m in enumerate(nets)
        ]
        a, f, z = [torch.cat(x) for x in list(zip(*both, strict=True))[:3]]
        # Measured joint range at live 50 Hz states, before reset can change them.
        joints = torch.stack(
          (
            states[0]["q"][:, [3, 9, 19, 20, 21]],
            states[1]["q"][:, [3, 9, 26, 27, 28]],
          ),
          dim=1,
        )
        joint_low = joints if joint_low is None else torch.minimum(joint_low, joints)
        joint_high = joints if joint_high is None else torch.maximum(joint_high, joints)
        ctrl = ctl.drive(states, a * args.gain, f, z)
        _, _, term, trunc, _ = env.step(ctrl)
        done = term | trunc
        m = sensor.last_metrics
        if args.turn_run:
          motion.step(*env.turn_measure, m, env.step_dt)
        xy = torch.stack((m["last_root_x"], m["last_root_y"]), -1)
        path += (xy - prev).norm(dim=-1) * active[:, None]
        if args.compare_intercepts:
          # Only count frames in a receiving turn after the opponent's shot
          # physically cleared the net, while the point was still in play.
          receiving = stack_sides(states, "receiving").reshape(2, n).T
          on_reply = (m["legal_returns"].flip(1) > 0) & receiving & active[:, None]
          nearest_reply = torch.where(
            on_reply, torch.minimum(nearest_reply, m["rack_distance"]), nearest_reply
          )
        now = m["hits"].clone()
        changed = (now > hist) & active[:, None]
        for eid, side in changed.nonzero().tolist():
          j = side * n + eid
          choices[eid].append(
            dict(side=side, family=FAMILIES[int(f[j])], zone=int(z[j]))
          )
          if args.turn_run:
            when = float(motion.since_cycle[eid, side])
            choices[eid][-1]["mobility_at_impact"] = dict(
              time_since_fast_flight_exchange_s=when if math.isfinite(when) else None,
              yaw_range_deg=float(
                torch.rad2deg(motion.high[eid, side] - motion.low[eid, side])
              ),
              peak_upright_speed_m_s=float(motion.upright_peak[eid, side]),
              longest_above_1p5_s=float(motion.longest_fast[eid, side]),
              fast_turn_deg=float(torch.rad2deg(motion.fast_yaw_peak[eid, side])),
            )
          shot_rows[eid].append(
            [side, *[float(m["hit_" + d][eid, side]) for d in "xyz"]]
          )
        winners = power_winners(sensor.last_court)
        reasons = power_reasons(sensor.last_court)
        bad = env.termination_manager.get_term("numerical")
        for eid in (active & done).nonzero().flatten().tolist():
          rows.append(
            dict(
              court=eid,
              seed=seed,
              opening_xyz=opening[eid],
              opening_velocity=opening_velocity[eid],
              first_receiver=opener[eid],
              winner=-1 if bool(bad[eid]) else int(winners[eid]),
              reason="numerical"
              if bool(bad[eid])
              else (
                "timeout"
                if bool(trunc[eid]) and int(winners[eid]) < 0
                else REASONS[int(reasons[eid])]
              ),
              seconds=round((step + 1) * env.step_dt, 3),
              hits=now[eid].long().tolist(),
              crossings=m["legal_returns"][eid].long().tolist(),
              path_m=path[eid].tolist(),
              contacts=shot_rows[eid],
              **(
                dict(
                  locomotion=motion.row(eid), fallen=m["fallen"][eid].long().tolist()
                )
                if args.turn_run
                else {}
              ),
              stroke_choices=choices[eid],
              closest_racket_to_reply_m=[
                v if math.isfinite(v) else None for v in nearest_reply[eid].tolist()
              ]
              if args.compare_intercepts
              else None,
              knee_range_deg=torch.rad2deg(
                (joint_high - joint_low)[eid, :, :2]
              ).tolist(),
              racket_wrist_roll_pitch_yaw_range_deg=torch.rad2deg(
                (joint_high - joint_low)[eid, :, 2:]
              ).tolist(),
              takeoffs=m["takeoffs"][eid].long().tolist(),
              air_hits=m["air_hits"][eid].long().tolist(),
              smash_crossings=m["smash_crossings"][eid].long().tolist(),
              power_smash_crossings=m["power_smash_crossings"][eid].long().tolist(),
              peak_receiving_speed_m_s=m["peak_pelvis_speed"][eid].tolist(),
              terminal_xyz=sensor.last_court[eid, 13:16].tolist(),
              floor_xyz=(
                sensor.last_court[eid, 13:16].tolist()
                if int(reasons[eid]) in (1, 2) and not bool(bad[eid])
                else None
              ),
            )
          )
        active &= ~done
        if not active.any():
          break
        hist = now
        prev = xy.clone()
        ctl.after(done)
        states, inp = ctl.state()
      if active.any():
        raise RuntimeError("Physical evaluation horizon exceeded")
      if args.video and case == "current_vs_current":
        for row in rows[-n:]:
          rank = (
            min(row["crossings"]),
            sum(row["crossings"]),
            sum(row["hits"]),
            row["seconds"],
          )
          if args.turn_run:
            measured = []
            for choice in row["stroke_choices"]:
              hit = choice["mobility_at_impact"]
              last = hit["time_since_fast_flight_exchange_s"]
              measured.append(
                (
                  last is not None and last <= 0.65,
                  hit["yaw_range_deg"] >= 45,
                  hit["longest_above_1p5_s"] >= 0.199,
                  min(hit["fast_turn_deg"], 60.0),
                  min(hit["yaw_range_deg"], 140.0),
                )
              )
            rank = (
              not any(row["fallen"]),
              bool(measured),
              max(measured, default=(False, False, False, 0.0, 0.0)),
              *rank,
            )
          if best_rank is None or rank > best_rank:
            eid = row["court"]
            length = round(row["seconds"] / env.step_dt) + 1
            best_frames = [
              (q[eid].copy(), int(h[eid]), int(c[eid]))
              for q, h, c in env.league_frames[:length]
            ]
            best_rank, best_row = rank, row
        env.league_frames = None
    out[case] = rows
  if best_frames:
    from types import SimpleNamespace

    from .recording import write_video

    args.video.parent.mkdir(parents=True, exist_ok=True)
    gait_trace = None
    if args.turn_run:
      from .turn_running import video_gait_trace

      gait_trace = video_gait_trace(
        best_frames, env.scene["power"].data.rootq, env.step_dt
      )
    write_video(
      SimpleNamespace(
        model=env.sim.mj_model,
        exchange="fullcourt",
        gait_trace=gait_trace,
        video_title={
          "zh": "两侧独立 PPO · 完整实速一分",
          "en": "Independent PPO · complete point at real speed",
        },
      ),
      best_frames,
      args.video,
      profiles=True,
      strokes=[
        {
          "video_caption": {
            "zh": f"第{i}拍  ·  {['林丹侧', '李宗伟侧'][choice['side']]}  ·  意图 {choice['family']}  ·  目标区 {choice['zone'] + 1}",
            "en": f"Stroke {i} · {NAMES[choice['side']]} · {choice['family']} · zone {choice['zone'] + 1}",
          }
        }
        for i, choice in enumerate(best_row["stroke_choices"], 1)
      ],
    )
    args.video.with_suffix(".json").write_text(
      json.dumps(
        dict(
          selection=(
            "unfallen point with a hitter, then same hitter's measured fast flight exchange within 0.65s preceding impact, turn and sustained speed before impact, then rally"
            if args.turn_run
            else "maximum minimum legal crossings by both sides, then total legal crossings, contacts and duration"
          ),
          episode=best_row,
          searched_first_points=args.courts * args.eval_batches,
          point_time_limit_seconds=args.point_seconds,
          control_hz=round(1.0 / env.step_dt),
          video_fps=25,
          frames=len(best_frames),
          checkpoint=str(args.resume or args.players or args.out / "resume.pt"),
        ),
        ensure_ascii=False,
        indent=2,
      )
    )
  return out


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, default=DEST)
  ap.add_argument("--report", type=Path)
  ap.add_argument("--baseline", type=Path, default=BASELINE)
  weights = ap.add_mutually_exclusive_group()
  weights.add_argument("--resume", type=Path, help="Restorable league checkpoint")
  weights.add_argument(
    "--players",
    type=Path,
    help="Evaluate the two exported player weights in a directory",
  )
  ap.add_argument("--courts", type=int, default=256)
  ap.add_argument("--iterations", type=int, default=64)
  ap.add_argument("--generation", type=int, default=8)
  ap.add_argument(
    "--save-generations",
    nargs="?",
    const=-1,
    type=int,
    help="archive full checkpoints every N iterations (flag alone: use --generation)",
  )
  ap.add_argument(
    "--no-save-generations", dest="save_generations", action="store_const", const=0
  )
  ap.add_argument("--horizon", type=int, default=32)
  ap.add_argument("--seed", type=int, default=442951)
  ap.add_argument("--eval-seed", type=int, default=741041)
  ap.add_argument("--eval-batches", type=int, default=2)
  ap.add_argument("--gain", type=float, default=0.25)
  ap.add_argument("--lr", type=float, default=8e-5)
  ap.add_argument("--point-seconds", type=float, default=8.0)
  ap.add_argument("--dt", type=float, default=0.0005)
  ap.add_argument("--epochs", type=int, default=2)
  ap.add_argument("--minibatch", type=int, default=1024)
  ap.add_argument("--net", choices=("bwf", "flat"), default="bwf")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument(
    "--movement-only",
    action="store_true",
    help="Measure original, steering alone and trained self-play with identical openings",
  )
  ap.add_argument("--turn-style", choices=["wide", "guarded", "staged", "split"])
  ap.add_argument("--only-eval", action="store_true")
  ap.add_argument(
    "--turn-run",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Train or evaluate turn-to-run and return-to-strike control",
  )
  ap.add_argument(
    "--compare-intercepts",
    action="store_true",
    help="Paired evaluation of stationary versus velocity-aware ground intercepts",
  )
  ap.add_argument("--miss-cost", type=float, default=1.5)
  ap.add_argument("--memory-weight", type=float, default=0.05)
  ap.add_argument(
    "--opening-replay", action=argparse.BooleanOptionalAction, default=True
  )
  ap.add_argument("--video", type=Path)
  ap.add_argument(
    "--mixed-curriculum", action=argparse.BooleanOptionalAction, default=None
  )
  ap.add_argument(
    "--skip-evaluation",
    action="store_true",
    help="Leave validation to a separate held-out process",
  )
  ap.add_argument(
    "--reply-curriculum",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="allocate more competitive courts and weight live receivers after actual crossings during PPO",
  )
  ap.add_argument("--leg-gain", type=float)
  ap.add_argument(
    "--ground-contact",
    choices=("direct", "geometric"),
    help="ground stroke planner (default: inherit checkpoint)",
  )
  ap.add_argument("--gamma", type=float, default=0.99)
  ap.add_argument("--gae-lambda", type=float, default=0.95)
  args = ap.parse_args(argv)
  if any(
    v is None
    for v in (
      args.turn_run,
      args.turn_style,
      args.mixed_curriculum,
      args.leg_gain,
      args.ground_contact,
      args.reply_curriculum,
      args.save_generations,
    )
  ):
    source = args.resume or (
      args.players / (NAMES[0] + ".pt") if args.players else None
    )
    metadata = (
      torch.load(source, map_location="cpu", weights_only=True) if source else {}
    )
    settings = metadata.get("config", metadata)
    if args.mixed_curriculum is None:
      args.mixed_curriculum = settings.get("mixed_curriculum", False)
    if args.leg_gain is None:
      args.leg_gain = settings.get("leg_gain", 2.0 if args.mixed_curriculum else 1.0)
    if args.save_generations is None:
      args.save_generations = settings.get("save_generations", 0)
    if args.reply_curriculum is None:
      args.reply_curriculum = settings.get("reply_curriculum", False)
    if args.ground_contact is None:
      args.ground_contact = settings.get("ground_contact", "direct")
    if args.turn_run is None:
      args.turn_run = bool(settings.get("turn_run", False))
    if args.turn_style is None:
      args.turn_style = settings.get("turn_style", "wide")
  if args.save_generations == -1:
    args.save_generations = args.generation
  if args.save_generations < 0:
    ap.error("--save-generations needs a positive interval or 0 to disable")
  if args.courts < 4 or args.courts % 4 or args.generation < 1 or args.horizon < 1:
    ap.error("Use a positive horizon/generation and a court count divisible by four")
  if args.reply_curriculum and not args.mixed_curriculum and not args.only_eval:
    ap.error("--reply-curriculum trains on the mixed curriculum")
  if args.skip_evaluation and args.only_eval:
    ap.error("An evaluation-only run needs evaluation enabled")
  if not (0 < args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and args.leg_gain > 0):
    ap.error("Invalid discount, GAE lambda or leg gain")
  if args.point_seconds <= 0:
    ap.error("--point-seconds must be positive")
  if args.only_eval and not (args.resume or args.players):
    if not all((PUBLISHED / (name + ".pt")).is_file() for name in NAMES):
      ap.error("No published players found; use --players or --resume")
    args.players = PUBLISHED
  if args.compare_intercepts and not args.only_eval:
    ap.error("--compare-intercepts is an evaluation of fixed learned weights")
  if args.players and not args.only_eval:
    ap.error("Use --resume to continue training with optimizer and opponent history")
  if args.report is None:
    args.report = WEIGHTS.parent.parent / "rally_results" / "selfplay_league"
    args.report = args.report / ("play" if args.only_eval else "training")
  if not args.only_eval:
    args.out.mkdir(exist_ok=True, parents=True)
  args.report.mkdir(exist_ok=True, parents=True)
  torch.set_num_threads(1)
  torch.manual_seed(args.seed)
  env = environment(args)
  try:
    from .duel_openings import ExchangeOpenings
    from .league_memory import StrokeCredit, WinningStrokes

    env.opening_replay = ExchangeOpenings(env.num_envs, env.device)
    ctl = controller(env)
    ctl.guarded_running = args.turn_style in ("guarded", "staged", "split")
    ctl.staged_running = args.turn_style in ("staged", "split")
    ctl.split_running = args.turn_style == "split"
    seed_ck = torch.load(args.baseline, map_location="cpu", weights_only=True)
    nets, opts, bank, start, saved_memories = load_bank(seed_ck, args, env)
    base = [copy.deepcopy(n).eval() for n in nets]
    for i, b in enumerate(base):
      b.load_state_dict(bank[0][i])
      if args.turn_run:
        reference = torch.load(
          PUBLISHED / (NAMES[i] + ".pt"), map_location="cpu", weights_only=True
        )
        b.load_state_dict(reference["network"])
        ctl.parent_iteration = reference["iteration"]
    opponents = [copy.deepcopy(b) for b in base]
    if args.compare_intercepts:
      trials = {}
      video = args.video
      with torch.no_grad():
        for method in ("stationary", "momentum"):
          if video:
            args.video = video.with_name(f"{video.stem}_{method}{video.suffix}")
          ctl.momentum_intercept = method == "momentum"
          result = evaluation(
            env, ctl, nets, base, args, "after", cases={"current_vs_current"}
          )
          trials[method] = result["current_vs_current"]
      (args.report / "intercept_probe.json").write_text(
        json.dumps(trials, allow_nan=False)
      )
      return
    with torch.no_grad():
      # Use a separately seeded, fixed first-point evaluation; each freeze-facing
      # comparison below starts from the identical per-court physical state.
      if not args.skip_evaluation:
        pre = evaluation(env, ctl, nets, base, args, "before")
        (args.report / "baseline.json").write_text(json.dumps(pre, allow_nan=False))
    if args.only_eval:
      with torch.no_grad():
        res = evaluation(env, ctl, nets, base, args, "after")
        (args.report / "evaluation.json").write_text(json.dumps(res, allow_nan=False))
      return
    torch.manual_seed(args.seed + start)
    sensor = env.scene["power"].data
    n = args.courts
    slices = [slice(0, n - n // 4), slice(n + n // 4, 2 * n)]
    mixed = getattr(env, "mixed_court", None)
    if mixed is not None:
      from .mixed_court import MixedCounts, match_mode

      mixed.fixed_mode = None
      mixed.reply_curriculum = args.reply_curriculum
    if args.reply_curriculum:
      from .reply_curriculum import ReplyCounts, reply_weights
    memories = []
    strokes = []
    env.use_opening_replay = args.opening_replay
    env.turn_sampling = args.turn_run
    t0 = time.monotonic()
    for it in range(start, start + args.iterations):
      if it == start or it % args.generation == 0:
        if it not in bank:
          bank[it] = [cpu_weights(m) for m in nets]
        ids = sorted(bank)
        order = it // args.generation
        ages = (
          [ids[-1], ids[(order // 2) % len(ids)]]
          if order % 2
          else [ids[(order // 2) % len(ids)], ids[-1]]
        )
        for s, net in enumerate(opponents):
          net.load_state_dict(bank[ages[s]][s])
        if args.turn_run:
          ctl.turn_mask = torch.ones(2 * n, device=env.device, dtype=torch.bool)
          ctl.turn_mask[n - n // 4 : n] = ages[0] > ctl.parent_iteration
          ctl.turn_mask[n : n + n // 4] = ages[1] > ctl.parent_iteration
        with torch.no_grad():
          states, inp = reset(env, ctl, args.seed + it)
          if not strokes:
            for side in range(2):
              eligible = torch.arange(n, device=env.device)
              eligible = eligible < n - n // 4 if side == 0 else eligible >= n // 4
              ii = slice(side * n, (side + 1) * n)
              sample = sliced(inp, ii)
              example_action = inp[0].new_zeros((n, 38))
              strokes.append(StrokeCredit(sample, example_action, eligible))
              if args.memory_weight:
                store = WinningStrokes(sample, example_action, eligible)
                if saved_memories:
                  store.load_state_dict(saved_memories[side])
                memories.append(store)
          for store in (*memories, *strokes):
            store.boundary()
          if args.turn_run and ctl.guarded_running:
            from .turn_running import Motion

            measured_gait = Motion(
              stack_sides(states, "yaw").reshape(2, n).T, direct_flight=False
            )
          previous = torch.zeros((n, 2), device=env.device)
          previous_hits = torch.zeros_like(previous)
          tracker = {"nearest": torch.zeros_like(previous), "miss_cost": args.miss_cost}
      buffer = [[], []]
      counts = accounts(n, env.device)
      reply_counts = ReplyCounts(env.device) if args.reply_curriculum else None
      if mixed is not None:
        task_counts = MixedCounts(env.device)
      with torch.no_grad():
        for _ in range(args.horizon):
          if reply_counts is not None:
            # Store the two policy owners in exactly the same order as compete.
            # env.step can change the receiver or reset the court immediately.
            phase_weight = reply_weights(
              mixed.mode, sensor.court, sensor.metrics["legal_returns"]
            )
            phase_weight = phase_weight.T.reshape(-1)
          act, f, z, lp, v, _, stroke_lp = compete(
            nets, opponents, inp, n, option_logp=True
          )
          tracker["receiving"] = stack_sides(states, "receiving").reshape(2, n).T.bool()
          tracker["new_turn"] = inp[3].reshape(2, n).T
          action = ctl.drive(states, act * args.gain, f, z)
          _, _, term, trunc, _ = env.step(action)
          done = term | trunc
          bad = env.termination_manager.get_term("numerical")
          reward, won = competitive_reward(sensor, tracker, previous, done, bad)
          alternating = None
          if args.turn_run:
            from .turn_running import wrap

            yaw, velocity = env.turn_measure
            before = (ctl.travel_target - ctl.travel_root).norm(dim=1).reshape(2, n).T
            root = torch.stack(
              (sensor.last_metrics["last_root_x"], sensor.last_metrics["last_root_y"]),
              -1,
            )
            gap = (ctl.travel_target.reshape(2, n, 2).transpose(0, 1) - root).norm(
              dim=-1
            )
            progress = (before - gap).clamp(-0.07, 0.07)
            alignment = wrap(ctl.travel_heading.reshape(2, n).T - yaw).cos()
            gate = ctl.travel_gate.reshape(2, n).T
            # Real progress in metres and heading quality, only in transit.
            # Spinning on the spot gives zero. A point outcome is still ±6.
            mobility = gate * (
              0.65 * progress + 0.18 * progress.clamp_min(0) * alignment
            )
            if ctl.guarded_running:
              cycles = measured_gait.cycles.clone()
              measured_gait.step(yaw, velocity, sensor.last_metrics, env.step_dt)
              alternating = measured_gait.cycles - cycles
              mobility += 0.08 * alternating * gate * (progress > 0.010)
              measured_gait.support.masked_fill_(done[:, None], 0)
              measured_gait.flight_seen.masked_fill_(done[:, None], False)
              measured_gait.flight.masked_fill_(done[:, None], 0.0)
            reward += torch.where(bad[:, None], 0.0, mobility)
          competitive = done
          if mixed is not None:
            root_before = (
              stack_sides(states, "root_xy").reshape(2, n, 2).transpose(0, 1)
            )
            reward = mixed.rewards(
              sensor,
              previous_hits,
              root_before,
              reward,
              done,
              bad,
              dt=env.step_dt,
              exchange=alternating,
              approach=tracker["approach_gain"],
            )
            previous_hits = torch.where(done[:, None], 0.0, sensor.last_metrics["hits"])
            competitive = done & match_mode(mixed.last_mode)
            won = torch.where(competitive, won, -1)
            task_counts.add(mixed, sensor, done, bad)
            if reply_counts is not None:
              reply_counts.finish(mixed.last_mode, sensor.last_metrics, done, bad, won)
          accumulate(counts, sensor, competitive, won, trunc, bad)
          if env.use_opening_replay:
            replay_done = (
              done & ~bad if mixed is None else done & ~bad & mixed.last_replayable
            )
            env.opening_replay.record(replay_done, sensor.last_metrics["hits"])
          for side, stroke in enumerate(strokes):
            ii = slice(side * n, (side + 1) * n)
            stroke.step(
              sliced(inp, ii),
              act[ii],
              f[ii],
              z[ii],
              stroke_lp[ii],
              reward[:, side],
              done,
              bad,
            )
          for side, store in enumerate(memories):
            ii = slice(side * n, (side + 1) * n)
            store.collect(
              sliced(inp, ii),
              act[ii],
              f[ii],
              z[ii],
              sensor.last_metrics["hits"][:, side],
              sensor.last_metrics["legal_returns"][:, side],
              won == side,
              done,
            )
          previous = torch.where(
            done[:, None], 0.0, sensor.last_metrics["legal_returns"]
          )
          transition = (
            *inp,
            act,
            f,
            z,
            lp,
            v,
            reward.T.reshape(-1),
            done.repeat(2).float(),
          )
          if reply_counts is not None:
            transition += (phase_weight,)
          for b, sl in zip(buffer, slices, strict=True):
            b.append(sliced(transition, sl))
          ctl.after(done)
          states, inp = ctl.state()
        boot = [
          m.value(m.body(inp[0][sl])).squeeze(1)
          for m, sl in zip(nets, slices, strict=True)
        ]
      losses = [
        update(m, o, b, v, args)
        for m, o, b, v in zip(nets, opts, buffer, boot, strict=True)
      ]
      turns = [stroke.learn(nets[i], opts[i]) for i, stroke in enumerate(strokes)]
      replayed = [
        m.learn(nets[i], opts[i], args.memory_weight) for i, m in enumerate(memories)
      ]
      row = {k: int(v.sum()) for k, v in counts.items()}
      if mixed is not None:
        row["curriculum"] = task_counts.report()
      if reply_counts is not None:
        row["reply_curriculum"] = reply_counts.report(buffer)
      row.update(
        iteration=it + 1,
        opp_near_far=ages,
        seconds=round(time.monotonic() - t0, 2),
        robot_steps=args.courts * args.horizon * 2,
        ppo_samples=args.courts * args.horizon * 3 // 2,
        loss=losses,
        completed_strokes_ppo=turns,
        winning_strokes_saved=[m.insertions for m in memories],
        winning_strokes_sampled=replayed,
        admitted_openings=int(env.opening_replay.admitted),
        replayed_openings=int(env.opening_replay.reused),
      )
      with (args.report / "train.jsonl").open("a" if it > 0 else "w") as file:
        print(json.dumps(row, allow_nan=False), file=file)
      print(json.dumps(row), flush=True)
      last = it + 1 == start + args.iterations
      generation_end = (it + 1) % args.generation == 0 or last
      archive = args.save_generations and (
        (it + 1) % args.save_generations == 0 or last
      )
      if generation_end or archive:
        if generation_end and len(bank) > 6:
          bank.pop(sorted(bank)[1])
        save = [cpu_weights(m) for m in nets]
        for i, name in enumerate(NAMES):
          atomic_save(
            args.out / (name + ".pt"),
            dict(
              network=save[i],
              iteration=it + 1,
              input_dim=seed_ck["input_dim"],
              side=i,
              mixed_curriculum=args.mixed_curriculum,
              leg_gain=args.leg_gain,
              ground_contact=args.ground_contact,
              turn_run=args.turn_run,
              turn_style=args.turn_style,
            ),
          )
        atomic_save(
          args.out / "resume.pt",
          dict(
            iteration=it + 1,
            players=save,
            optimizers=[o.state_dict() for o in opts],
            archive=bank,
            winning_strokes=[m.state_dict() for m in memories],
            successful_openings=env.opening_replay.state_dict(),
            court_centres=(1.45, 3.65, 5.65),
            config={
              k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
          ),
        )
        if archive:
          archive_generation(args.out, it + 1)
    if not args.skip_evaluation:
      with torch.no_grad():
        res = evaluation(env, ctl, nets, base, args, "after")
        (args.report / "evaluation.json").write_text(json.dumps(res, allow_nan=False))
  finally:
    env.close()


if __name__ == "__main__":
  main()
