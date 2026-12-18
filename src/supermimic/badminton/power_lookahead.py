"""Evaluate a frozen two-G1 PPO with live replanning in independent GPU physics courts."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg

from .athletes import DIRECTIONS, FAMILIES
from .footwork import WEIGHTS
from .power_court import athletic_end, exchange_serve, numerical_failure
from .power_rl import PlayerController, PlayerNetwork
from .power_task import make_power_cfg
from .scene import HALF_LENGTH, HALF_WIDTH, SIDES


def build_env(count, dt, device, seed, branch):
  cfg = make_power_cfg("rally", num_envs=count, physics_dt=dt, episode_length_s=30)
  cfg.events["serve"].func = exchange_serve
  cfg.seed = seed
  cfg.auto_reset = False
  if branch:
    # Finished branches must keep the same shuttle. Their first floor contact is
    # latched by PowerSensor and stops contributing to the search score.
    cfg.terminations = {}
  else:
    cfg.terminations["physical_end"].func = athletic_end
    cfg.terminations["numerical"] = TerminationTermCfg(func=numerical_failure)
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset(seed=seed)
  return env


def copy_world_field(source, target, name):
  src = getattr(source, name)[:]
  dest = getattr(target, name)[:]
  if dest.numel():
    dest.copy_(src.expand_as(dest))


def repeat_players(value, n):
  return value.repeat_interleave(n, dim=0)


def fork_live(live, branch):
  """All assignments target branch-only storage. The live world is never restored."""
  a, b = live.env, branch.env
  for name in ("actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange"):
    copy_world_field(a.sim.model, b.sim.model, name)
  for name in (
    "time",
    "qpos",
    "qvel",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
  ):
    copy_world_field(a.sim.data, b.sim.data, name)
  for name in ("act", "mocap_pos", "mocap_quat", "eq_active"):
    if getattr(
      a.sim.mj_model,
      {"act": "na", "mocap_pos": "nmocap", "mocap_quat": "nmocap", "eq_active": "neq"}[
        name
      ],
    ):
      copy_world_field(a.sim.data, b.sim.data, name)
  b.sim.forward()
  copy_world_field(a.sim.data, b.sim.data, "qacc_warmstart")
  for name in ("_action", "_prev_action", "_prev_prev_action"):
    copy_world_field(a.action_manager, b.action_manager, name)
  for side in SIDES:
    aa, bb = a.scene[side].data, b.scene[side].data
    for key in ("joint_pos_target", "joint_vel_target", "joint_effort_target"):
      if hasattr(aa, key):
        copy_world_field(aa, bb, key)
  for key in ("court", "values", "last_values", "player_rewards", "skills"):
    copy_world_field(a.scene["power"].data, b.scene["power"].data, key)
  copy_world_field(
    a.reward_manager.get_term_cfg("physical").func,
    b.reward_manager.get_term_cfg("physical").func,
    "previous",
  )
  b.episode_length_buf.copy_(a.episode_length_buf.expand_as(b.episode_length_buf))
  b.common_step_counter = a.common_step_counter
  b._sim_step_counter = a._sim_step_counter
  for key in (
    "history",
    "previous",
    "option",
    "ground_time",
    "ground_lock",
    "last_cross",
    "last_hits",
    "closest",
    "ground_start",
    "turn",
    "fam",
    "zone",
    "prev_family",
    "jump",
    "swing",
    "last_action",
    "just_reset",
    "ground_hint",
    "low_flight",
    "high_flight",
    "flight",
    "active_air",
  ):
    if hasattr(live, key):
      v = getattr(live, key)
      setattr(branch, key, None if v is None else repeat_players(v, branch.n))
  plan = live.ground_plan
  branch.ground_plan = (
    type(plan)(*(repeat_players(t, branch.n) for t in plan)) if plan else None
  )
  for key, v in vars(live.course).items():
    setattr(branch.course, key, repeat_players(v, branch.n))


def proposals(base, count, seed):
  draws = (
    torch.quasirandom.SobolEngine(6, scramble=True, seed=seed).draw(count).to(base)
  )
  box = (2 * draws - 1) * 0.985
  k = count // 2
  box[:k] = (base + box[:k] * 0.55).clamp(-0.985, 0.985)
  box[0] = base
  if count > 1:
    box[1] = 0
  return box


def counters(sensor):
  return torch.stack([sensor.metrics[k] for k in ("hits", "legal_returns")], dim=-1)


def pending_athlete_crossing(court, side):
  # The curriculum feed has a pending net crossing with last hitter -1.
  return court[:, 6] * (court[:, 9] == side)


def evaluate_batch(
  live, branch, net, live_inputs, actions, actor, horizon, options, reply_offsets
):
  fork_live(live, branch)
  env, sensor = branch.env, branch.env.scene["power"].data
  base = actions[0][actor, 32:].tanh()
  count = len(options)
  raw = options.clamp(-0.99999, 0.99999).atanh()
  raw[0] = actions[0][actor, 32:]
  other = 1 - actor
  initial = counters(sensor).clone()
  incoming_pending = pending_athlete_crossing(sensor.court, other)
  near = torch.full((count, 2), 20.0, device=env.device)
  touched_floor = sensor.court[:, 10].bool().clone()
  landed = torch.zeros(count, 3, device=env.device)
  crossed_prior = torch.zeros(count, device=env.device)
  continuing = torch.ones(count, dtype=torch.bool, device=env.device)
  masked_counts = torch.zeros_like(initial)
  rows = slice(actor * count, (actor + 1) * count)
  reply_rows = slice(other * count, (other + 1) * count)
  reply_used = torch.zeros_like(continuing)
  replies = torch.zeros_like(raw)
  sim_steps = round(horizon / env.step_dt)
  input_difference = None
  for step in range(1, sim_steps + 1):
    state, inp = branch.state()
    a, f, z, *_ = net.decide(*inp, deterministic=True)
    if step == 1:
      input_difference = (
        (inp[0] - repeat_players(live_inputs[0], count)).abs().amax().item()
      )
      if not (
        torch.equal(f, repeat_players(actions[1], count))
        and torch.equal(z, repeat_players(actions[2], count))
      ):
        raise RuntimeError(
          "Fork changed the live role intent before candidate injection"
        )
      a[rows, 32:] = raw
    if reply_offsets is not None and step > 1:
      response = inp[3][reply_rows] & ~reply_used & (masked_counts[:, actor, 0] >= 1)
      native = a[reply_rows, 32:]
      bounded = (native.tanh() + reply_offsets).clamp(-0.995, 0.995)
      modified = response & reply_offsets.abs().any(-1)
      a[reply_rows, 32:] = torch.where(modified[:, None], bounded.atanh(), native)
      replies = torch.where(response[:, None], a[reply_rows, 32:].tanh(), replies)
      reply_used |= response
    env.step(branch.drive(state, a, f, z))
    branch.after(torch.zeros_like(continuing))
    delta = counters(sensor) - initial
    # A pending incoming trajectory may cross after fork but before the actor hits.
    crossed_prior = torch.maximum(
      crossed_prior, torch.minimum(delta[:, other, 1], incoming_pending)
    )
    masked_counts = torch.where(continuing[:, None, None], delta, masked_counts)
    valid = continuing & (sensor.court[:, 1] < 0.5)
    near[:, 0] = torch.where(
      valid & (delta[:, actor, 0] < 1),
      torch.minimum(near[:, 0], sensor.metrics["rack_distance"][:, actor]),
      near[:, 0],
    )
    near[:, 1] = torch.where(
      valid & (delta[:, actor, 1] >= 1) & (delta[:, other, 0] < 1),
      torch.minimum(near[:, 1], sensor.metrics["rack_distance"][:, other]),
      near[:, 1],
    )
    floor = (sensor.court[:, 10] > 0.5) & ~touched_floor
    xyz = env.sim.data.qpos[:, sensor.ballq : sensor.ballq + 3]
    landed = torch.where(floor[:, None], xyz, landed)
    touched_floor |= floor
    continuing &= ~athletic_end(env) & ~numerical_failure(env)
    if not continuing.any():
      break
  own_hits, own_cross = masked_counts[:, actor, :].unbind(-1)
  opp_hits, opp_cross = masked_counts[:, other, :].unbind(-1)
  opp_cross = (opp_cross - crossed_prior).clamp_min(0)
  inside = (
    touched_floor
    & (landed[:, 0].abs() <= HALF_LENGTH)
    & (landed[:, 1].abs() <= HALF_WIDTH)
  )
  theirs = landed[:, 0] * (1 - 2 * actor) > 0
  score = (
    180 * own_cross
    + 140 * opp_hits
    + 160 * opp_cross
    + 35 * own_hits
    + 8 * torch.exp(-2.5 * near[:, 1])
    - 1.25 * near[:, 1].clamp(max=8.0) * (own_cross > 0)
    + 3 * torch.exp(-4 * near[:, 0])
    - 0.55 * near[:, 0].clamp(max=4.0) * (own_hits == 0)
    + 0.15 * (inside & theirs & (own_cross > 0)).float()
    - 0.0003 * (options - base).square().sum(1)
  )
  choice = int(torch.nan_to_num(score, nan=-1e6).argmax())

  def row(i):
    return dict(
      hits=int(own_hits[i]),
      crossings=int(own_cross[i]),
      opponent_hits=int(opp_hits[i]),
      opponent_crossings=int(opp_cross[i]),
      opponent_closest_racket_m=round(float(near[i, 1]), 4)
      if near[i, 1] < 19
      else None,
      floor_xyz=landed[i].tolist() if touched_floor[i] else None,
      landing_inside=bool(inside[i]) if touched_floor[i] else None,
    )

  info = dict(
    actor=actor,
    family=int(actions[1][actor]),
    zone=int(actions[2][actor]),
    proposal=choice,
    option=options[choice].tolist(),
    native_option=base.tolist(),
    preview_reply_option=replies[choice].tolist()
    if reply_offsets is not None and reply_used[choice]
    else None,
    control_steps=step,
    physics_substeps=step * env.cfg.decimation,
    clone_max_observation_error=input_difference,
    unchanged_ppo=row(0),
    selected=row(choice),
    candidates_with_hit=int((own_hits > 0).sum()),
    candidates_with_crossing=int((own_cross > 0).sum()),
    candidates_with_next_hit=int((opp_hits > 0).sum()),
    candidates_with_next_crossing=int((opp_cross > 0).sum()),
  )
  return raw[choice], info, score


def live_state(controller):
  data = controller.env.sim.data
  sensor = controller.env.scene["power"].data
  fields = (
    data.qpos[:],
    data.qvel[:],
    data.qacc_warmstart[:],
    data.time[:],
    sensor.court,
    sensor.values,
    controller.turn,
    controller.fam,
    controller.zone,
    controller.history,
    controller.previous,
    controller.option,
  )
  return torch.cat([v.reshape(-1).double() for v in fields])


def plan_turn(
  live,
  branch,
  net,
  live_inputs,
  actions,
  actor,
  count,
  horizon,
  seed,
  rounds,
  search_reply,
  previous_hint,
):
  base = actions[0][actor, 32:].tanh()
  start_time = time.monotonic()
  before = live_state(live)
  options = proposals(base, count, seed)
  if previous_hint is not None:
    options[1] = options.new_tensor(previous_hint)
  reply_offsets = None
  if search_reply:
    reply_offsets = proposals(base.new_zeros(6), count, seed + 38177)
    reply_offsets[: max(1, count // 4)] = 0
  best, round_reports = None, []
  for iteration in range(rounds):
    raw, info, score = evaluate_batch(
      live, branch, net, live_inputs, actions, actor, horizon, options, reply_offsets
    )
    ranked = torch.nan_to_num(score, nan=-1e6).argsort(descending=True)
    quality = float(score[ranked[0]])
    if best is None or quality > best[0]:
      best = (quality, raw, info, iteration)
    round_reports.append(
      dict(
        round=iteration + 1,
        best=info["selected"],
        hit=info["candidates_with_hit"],
        crossing=info["candidates_with_crossing"],
        next_hit=info["candidates_with_next_hit"],
        next_crossing=info["candidates_with_next_crossing"],
      )
    )
    if info["candidates_with_next_crossing"] > 0 or iteration + 1 == rounds:
      break
    # Reuse the best physical candidates and search their surroundings. Every
    # ranking still comes from a fresh full rollout from the same live state.
    k = min(6, max(1, count // 8))
    elites = options[ranked[:k]].clone()
    noise = (
      torch.quasirandom.SobolEngine(
        6, scramble=True, seed=seed + 17231 * (iteration + 1)
      )
      .draw(count)
      .to(base)
    )
    scale = max(0.16, 0.65 * 0.63**iteration)
    options = (
      elites[torch.arange(count, device=score.device) % k] + (2 * noise - 1) * scale
    ).clamp(-0.995, 0.995)
    options[0] = base
    options[1 : k + 1] = elites
    block = max(1, count // 6)
    options[-block:] = 1.99 * noise[-block:] - 0.995
    if search_reply:
      top_reply = reply_offsets[ranked[:k]].clone()
      noise_reply = (
        torch.quasirandom.SobolEngine(
          6, scramble=True, seed=seed + 38177 + 17231 * (iteration + 1)
        )
        .draw(count)
        .to(base)
      )
      reply_offsets = (
        top_reply[torch.arange(count, device=base.device) % k]
        + (2 * noise_reply - 1) * scale
      ).clamp(-1.0, 1.0)
      reply_offsets[0] = 0
      reply_offsets[1 : k + 1] = top_reply
      # Retain a native reply group even during refined search.
      reply_offsets[-block:] = 0
  _, raw, info, idx = best
  if not torch.equal(before, live_state(live)):
    raise RuntimeError(
      "Planning modified the live integration, event or controller state"
    )
  info["live_state_preserved"] = True
  info["planning_wall_seconds"] = round(time.monotonic() - start_time, 3)
  info["search_round"] = idx + 1
  info["rounds"] = round_reports
  return raw, info


def run(
  seed,
  reach,
  live_env,
  branch,
  net,
  ck,
  seconds,
  horizon,
  rounds,
  search_reply,
  use_search,
  out,
):
  live = PlayerController(
    live_env, Path(ck["profiles"]), True, Path(ck["student"]), reach
  )
  live_env.reset(seed=seed)
  sensor = live_env.scene["power"].data
  trialname = f"{seed}_reach{reach:g}_{'search' if use_search else 'baseline'}"
  frames, plans, events, strokes = [], [], [], []
  previous_hint = None
  old = counters(sensor)[0].int().cpu().numpy()

  def frame():
    return (
      live_env.sim.data.qpos[0].cpu().numpy().copy(),
      int(old[:, 0].sum()),
      int(old[:, 1].sum()),
    )

  frames.append(frame())
  initial = hashlib.sha256(
    frames[0][0].tobytes() + live_env.sim.data.qvel[0].cpu().numpy().tobytes()
  ).hexdigest()
  for step in range(1, round(seconds / live_env.step_dt) + 1):
    states, inp = live.state()
    acts = net.decide(*inp, deterministic=True)
    a, f, z = acts[:3]
    if use_search and inp[3].any():
      side = int(torch.nonzero(inp[3]).item())
      raw, info = plan_turn(
        live,
        branch,
        net,
        inp,
        acts,
        side,
        branch.n,
        horizon,
        seed + len(plans) * 7907,
        rounds,
        search_reply,
        previous_hint,
      )
      previous_hint = info["preview_reply_option"]
      a[side, 32:] = raw
      info["time_s"] = round((step - 1) * live_env.step_dt, 6)
      plans.append(info)
      print(trialname, "planned", len(plans), json.dumps(info), flush=True)
    _, _, term, trunc, _ = live_env.step(live.drive(states, a, f, z))
    live.after(term | trunc)
    now = counters(sensor)[0].int().cpu().numpy()
    for hit_side in np.flatnonzero(now[:, 0] > old[:, 0]):
      lateral = (2 * hit_side - 1) * float(states[hit_side]["root_xy"][0, 1])
      lane = int(z[hit_side]) // 3 - 1
      direction = 1 if lane == 0 else (0 if lane * lateral < 0 else 2)
      strokes.append(
        dict(
          player=("lin_dan", "lee_chong_wei")[hit_side],
          intent=dict(
            family=FAMILIES[int(f[hit_side])],
            direction=DIRECTIONS[direction],
            receiver_zone=int(z[hit_side]),
          ),
        )
      )
    if not np.array_equal(now, old):
      print(
        trialname,
        "live event",
        round(step * live_env.step_dt, 3),
        now.tolist(),
        flush=True,
      )
      events.append(
        dict(
          time_s=round(step * live_env.step_dt, 6),
          players=now.tolist(),
          shuttle_xyz=live_env.sim.data.qpos[
            0, sensor.ballq : sensor.ballq + 3
          ].tolist(),
        )
      )
    old = now
    frames.append(frame())
    if (term | trunc).any():
      break
  result = dict(
    seed=seed,
    reach=reach,
    lookahead=use_search,
    initial_state_sha256=initial,
    seconds=round(step * live_env.step_dt, 6),
    floor_contact=bool(sensor.court[0, 10]),
    terminal_ball_xyz=live_env.sim.data.qpos[
      0, sensor.ballq : sensor.ballq + 3
    ].tolist(),
    hits=int(old[:, 0].sum()),
    legal_crossings=int(old[:, 1].sum()),
    planning_wall_seconds=round(sum(p["planning_wall_seconds"] for p in plans), 3),
    players=old.tolist(),
    events=events,
    strokes=strokes,
    plans=plans,
  )
  (out / (trialname + ".json")).write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )
  print(
    trialname,
    "complete",
    result["hits"],
    result["legal_crossings"],
    result["seconds"],
    flush=True,
  )
  return result, frames


@torch.no_grad()
def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--checkpoint",
    type=Path,
    default=WEIGHTS.parent / "power_athletes_final/players_600.pt",
  )
  p.add_argument("--seeds", type=int, nargs="+", default=[813701, 813703])
  p.add_argument("--reach", type=float, nargs="+", default=[0.20, 1.0])
  p.add_argument("--branches", type=int, default=64)
  p.add_argument(
    "--search-reply",
    action="store_true",
    help="Also sample bounded response offsets after the first physical hit. Only the current actor option is committed.",
  )
  p.add_argument("--rounds", type=int, default=1)
  p.add_argument("--horizon", type=float, default=2.0)
  p.add_argument("--seconds", type=float, default=30.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument(
    "--out", type=Path, default=Path("../rally_results/power_lookahead_600")
  )
  p.add_argument("--video", type=Path)
  args = p.parse_args()
  if not (
    args.branches >= 2
    and args.rounds >= 1
    and 0.02 <= args.horizon <= 10
    and 0.02 <= args.seconds <= 30
    and all(0 <= r <= 1 for r in args.reach)
  ):
    p.error("Invalid branch count, horizon, match duration or reach")
  args.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  net = PlayerNetwork(ck["input_dim"]).to(args.device).eval()
  net.load_state_dict(ck["network"])
  live = build_env(1, ck["physics_dt"], args.device, args.seeds[0], False)
  fork = build_env(args.branches, ck["physics_dt"], args.device, args.seeds[0], True)
  summary = dict(
    checkpoint=str(args.checkpoint.resolve()),
    sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    source_sha256={
      name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
      for name in (
        "power_lookahead.py",
        "power_rl.py",
        "power_task.py",
        "power_court.py",
        "ground_student.py",
        "power_motor.py",
      )
    },
    motor_and_intent_sha256={
      str(path): hashlib.sha256(path.read_bytes()).hexdigest()
      for path in [
        Path(ck["student"]),
        *(
          Path(ck["profiles"]) / (name + ".pt") for name in ("lin_dan", "lee_chong_wei")
        ),
      ]
    },
    iteration=ck["iteration"],
    player_steps=ck["player_steps"],
    fixed_seeds=args.seeds,
    physics_dt=ck["physics_dt"],
    control_dt=live.step_dt,
    branches=args.branches,
    search_rounds=args.rounds,
    sampled_opponent_reply=args.search_reply,
    horizon_s=args.horizon,
    episode_limit_s=args.seconds,
    players=["lin_dan_left_hand", "lee_chong_wei_right_hand"],
    event_columns=["registered_racket_contact", "legal_net_crossing"],
    family_order=list(FAMILIES),
    zone_definition="9 receiver stance categories in the receiver frame, lateral-major then depth; not annotated shuttle landing cells",
    planning="one unique live world; forward-only cloned branch worlds; only the selected option is applied to the live actor",
    reach_definition="0 is receiver-centred cooperative placement and outgoing speed, 1 uses full athlete target range",
    initialisation="one curriculum feed; no mid-rally resets or trajectory injection",
    trials=[],
  )
  best = (-1, -1, -1)
  try:
    for reach in args.reach:
      ctl = PlayerController(
        fork, Path(ck["profiles"]), True, Path(ck["student"]), reach
      )
      for seed in args.seeds:
        previous_hash = None
        for use_search in (False, True):
          result, frames = run(
            seed,
            reach,
            live,
            ctl,
            net,
            ck,
            args.seconds,
            args.horizon,
            args.rounds,
            args.search_reply,
            use_search,
            args.out,
          )
          if (
            previous_hash is not None
            and previous_hash != result["initial_state_sha256"]
          ):
            raise RuntimeError(
              "Paired evaluation opened with different real shuttle or robot state"
            )
          previous_hash = result["initial_state_sha256"]
          summary["trials"].append(
            {k: v for k, v in result.items() if k not in ("events", "plans", "strokes")}
          )
          key = (result["legal_crossings"], result["hits"], result["seconds"])
          if use_search and key > best and args.video:
            from .recording import write_video

            args.video.parent.mkdir(parents=True, exist_ok=True)
            write_video(
              SimpleNamespace(model=live.sim.mj_model, exchange="fullcourt"),
              frames,
              args.video,
              profiles=True,
              strokes=result["strokes"],
            )
            best = key
            summary["video"] = dict(
              path=str(args.video.resolve()),
              seed=seed,
              reach=reach,
              live_frames=len(frames),
            )
          (args.out / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
          )
  finally:
    live.close()
    fork.close()


if __name__ == "__main__":
  main()
