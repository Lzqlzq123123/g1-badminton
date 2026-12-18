"""Head-to-head comparison on identical mixed-court physical initial conditions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import league_ppo as league
from .duel_scoring import REASONS
from .mixed_court import DUEL, PLACEMENT, RUN
from .mixed_report import METRICS, compare, point_row, summarize
from .power_rl import PlayerNetwork, stack_sides

MODES = dict(run=RUN, placement=PLACEMENT, duel=DUEL)
GROUND_CONTACT = ("direct", "geometric")


def load_players(folder, device):
  actors, meta = [], []
  for i, name in enumerate(league.NAMES):
    path = folder / (name + ".pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("side", i) not in (i, name):
      raise ValueError(f"{path} is not the expected actor {i}")
    actor = PlayerNetwork(ck["input_dim"])
    actor.load_state_dict(ck["network"])
    actors.append(actor.to(device).eval())
    meta.append(
      dict(
        name=name,
        file=str(path.absolute()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        iteration=ck.get("iteration"),
        exported_leg_gain=ck.get("leg_gain", 1.0),
        exported_ground_contact=ck.get(
          "ground_contact", ck.get("config", {}).get("ground_contact", "direct")
        ),
      )
    )
  return actors, meta


def ground_contact(metadata, override=None):
  if override is not None:
    return override
  modes = {m["exported_ground_contact"] for m in metadata}
  if len(modes) != 1 or not modes.issubset(GROUND_CONTACT):
    raise ValueError(f"Ground contact modes disagree or are unsupported: {modes}")
  return modes.pop()


def open_rows(env, states, inp, mode, seed):
  device_data = env.sim.data
  mixed = env.mixed_court
  sensor = env.scene["power"].data

  def array(value):
    return value.detach().cpu().numpy()

  q, v = array(device_data.qpos), array(device_data.qvel)
  yaw = array(stack_sides(states, "yaw").reshape(2, env.num_envs).T)
  root = array(
    stack_sides(states, "root_xy").reshape(2, env.num_envs, 2).transpose(0, 1)
  )
  who = array(mixed.receiver)
  run, landing, receive = (
    array(x) for x in (mixed.run_goal, mixed.landing_goal, mixed.receive_target)
  )
  actual_modes = array(mixed.mode)
  if not (actual_modes == MODES[mode]).all():
    raise RuntimeError("environment did not apply requested fixed mode")
  actor_inputs = [array(x) for x in inp]
  result = []
  for i in range(env.num_envs):
    # Include the two full-body poses and velocities, live shuttle (including
    # orientation/spin), receiver and every instruction the policies receive.
    opening = hashlib.sha256()
    for x in (actual_modes[i], q[i], v[i], who[i], run[i], landing[i], receive[i]):
      opening.update(np.ascontiguousarray(x).tobytes())
    sensor_obs = hashlib.sha256()
    for x in actor_inputs:
      sensor_obs.update(np.ascontiguousarray(x[[i, i + env.num_envs]]).tobytes())
    result.append(
      dict(
        mode=mode,
        seed=seed,
        court=i,
        fingerprint=opening.hexdigest(),
        input_fingerprint=sensor_obs.hexdigest(),
        receiver=int(who[i]),
        root_xy=root[i].tolist(),
        yaw=yaw[i].tolist(),
        shuttle_xyz=q[i, sensor.ballq : sensor.ballq + 3].tolist(),
        shuttle_velocity=v[i, sensor.ballv : sensor.ballv + 3].tolist(),
        run_goal=run[i].tolist() if mode == "run" else None,
        landing_goal=landing[i].tolist() if mode == "placement" else None,
        receive_target=receive[i].tolist() if mode != "run" else None,
      )
    )
  return result


@torch.inference_mode()
def block(env, ctl, actors, args, mode, seed, n_select):
  env.use_opening_replay = False
  env.turn_sampling = True
  env.mixed_court.fixed_mode = MODES[mode]
  env.mixed_court.fixed_run_corners = mode == "run"
  torch.manual_seed(seed)
  states, inp = league.reset(env, ctl, seed)
  starts = open_rows(env, states, inp, mode, seed)
  if getattr(env, "league_frames", None) is not None:
    league.record_physical_frame(env, None)
  n = env.num_envs
  sensor = env.scene["power"].data
  end = torch.zeros(n, dtype=torch.int64, device=env.device)
  terminal = torch.zeros(n, 6, device=env.device)
  frames = []
  for t in range(1, math.ceil(args.point_seconds / env.step_dt) + 3):
    decisions = [
      actor.decide(*league.sliced(inp, slice(i * n, (i + 1) * n)), deterministic=True)
      for i, actor in enumerate(actors)
    ]
    a, f, z = (torch.cat(x) for x in list(zip(*decisions, strict=True))[:3])
    # Before the step, live joints are guaranteed to belong to this opening.
    # Final post-step root/feet/shuttle use the pre-reset physics sensor buffers.
    joints = torch.stack(
      (
        states[0]["q"][:, [3, 9, 19, 20, 21, 12, 18, 15, 4, 10]],
        states[1]["q"][:, [3, 9, 26, 27, 28, 12, 25, 22, 4, 10]],
      ),
      1,
    )
    _, _, term, trunc, _ = env.step(ctl.drive(states, a * args.gain, f, z))
    done = term | trunc
    m = sensor.last_metrics
    yaw, vxy = env.turn_measure
    sample = torch.stack(
      [m[k] for k in METRICS] + [yaw, vxy[..., 0], vxy[..., 1], *joints.unbind(-1)], -1
    )
    frames.append(sample)
    first_end = (end == 0) & done
    end = torch.where(first_end, t, end)
    bad = env.termination_manager.get_term("numerical")
    s = sensor.last_court
    values = torch.stack((s[:, 11], s[:, 12], s[:, 13], s[:, 14], bad, trunc), -1)
    terminal = torch.where(first_end[:, None], values, terminal)
    if (end[:n_select] > 0).all().item():
      break
    ctl.after(done)
    states, inp = ctl.state()
  ends = end.tolist()
  if not all(ends[:n_select]):
    raise RuntimeError("at least one opening had no terminal sample")
  data = torch.stack(frames).cpu().numpy()
  outcomes = terminal.cpu().tolist()
  rows = []
  for i, (one, w) in enumerate(
    zip(starts[:n_select], outcomes[:n_select], strict=True)
  ):
    winner, reason, x, y, bad, trunc = w
    if bad:
      why = "numerical"
    elif mode == "run":
      why = "run_end"
    elif trunc and int(winner) == 0:
      why = "timeout"
    else:
      why = REASONS[int(reason)]
    result = point_row(
      one,
      data[:, i],
      ends[i],
      dict(
        reason=why, winner=None if bad or not winner else int(winner) - 1, xy=[x, y]
      ),
      env.step_dt,
    )
    if mode == "run" and not bad:
      p = result["movement"]
      result["reason"] = (
        "fall"
        if any(x["fallen"] for x in p)
        else ("both_settled" if all(x["settled"] for x in p) else "run_deadline")
      )
    rows.append(result)
  return rows


def write_json(path, obj):
  temp = path.with_suffix(".tmp")
  temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
  temp.replace(path)


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--players", type=Path, required=True)
  ap.add_argument(
    "--compare-players", type=Path, help="before-training weight directory"
  )
  ap.add_argument("--mode", nargs="+", choices=MODES, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument(
    "--points",
    type=int,
    default=1024,
    help="distinct (seed, court) openings per mode and policy",
  )
  ap.add_argument(
    "--video",
    action="store_true",
    help="write matched real-time videos from the first block of each mode",
  )
  ap.add_argument(
    "--run-points",
    type=int,
    help="optional separate number of four-corner running trials",
  )
  ap.add_argument("--courts", type=int, default=128)
  ap.add_argument("--seed", type=int, default=928031)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--gain", type=float, default=0.25)
  ap.add_argument("--leg-gain", type=float, default=2.0)
  ap.add_argument(
    "--ground-contact",
    choices=GROUND_CONTACT,
    help="Override the candidate's exported ground stroke controller",
  )
  ap.add_argument(
    "--compare-ground-contact",
    choices=GROUND_CONTACT,
    help="Override the reference's exported ground stroke controller",
  )
  ap.add_argument(
    "--compare-leg-gain", type=float, help="default: same controller gain as candidate"
  )
  ap.add_argument("--point-seconds", type=float, default=8)
  args = ap.parse_args(argv)
  if (
    args.points < 1
    or (args.run_points is not None and args.run_points < 1)
    or args.courts < 1
    or args.point_seconds < 6
    or len(set(args.mode)) != len(args.mode)
  ):
    ap.error(
      "positive unique modes/courts/openings and a six-second or larger deadline are required"
    )
  from .power_task import FIELDS

  if not set(METRICS) <= set(FIELDS):
    raise ValueError("missing physics metrics")
  args.net = "bwf"
  args.dt = 0.0005
  args.turn_run = True
  args.mixed_curriculum = True
  args.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  torch.manual_seed(args.seed)
  env = league.environment(args)
  try:
    players, pm = load_players(args.players, env.device)
    variants = [("players", players, args.leg_gain)]
    configs = {"players": pm}
    if args.compare_players:
      baseline, bc = load_players(args.compare_players, env.device)
      variants.insert(
        0,
        (
          "compare_players",
          baseline,
          args.compare_leg_gain if args.compare_leg_gain is not None else args.leg_gain,
        ),
      )
      configs["compare_players"] = bc
    ground_modes = {
      name: ground_contact(
        metadata,
        args.ground_contact if name == "players" else args.compare_ground_contact,
      )
      for name, metadata in configs.items()
    }
    result = dict(
      policies=configs,
      implementation_sha256={
        filename: hashlib.sha256(
          Path(__file__).with_name(filename).read_bytes()
        ).hexdigest()
        for filename in (
          "mixed_eval.py",
          "mixed_report.py",
          "mixed_court.py",
          "league_ppo.py",
          "ground_student.py",
          "power_rl.py",
          "power_task.py",
        )
      },
      controller_gains={name: g for name, _, g in variants},
      ground_contact=ground_modes,
      openings_per_mode={
        m: (args.run_points or args.points) if m == "run" else args.points
        for m in args.mode
      },
      parallel_courts=args.courts,
      seed=args.seed,
      field_m=[13.4, 5.18],
      physics_dt=args.dt,
      control_dt=env.step_dt,
      history_replay=False,
      court_motion="split",
      opening_method="one free physical shuttle feed per rally",
      measurement="first episode only; all motion samples are live physics at 50 Hz, counters at 2 kHz. Joint ranges end immediately before the final 20 ms control step.",
      modes={},
    )
    for mode in args.mode:
      per_mode = {}
      number = result["openings_per_mode"][mode]
      samples = {}
      selected = None
      mode_dir = args.out / mode
      mode_dir.mkdir(exist_ok=True)
      for name, actors, leg_gain in variants:
        ctl = league.controller(env)
        ctl.leg_gain = leg_gain
        ctl.ground_contact = ground_modes[name]
        ctl.guarded_running = ctl.staged_running = ctl.split_running = True
        ctl.turn_mask = torch.ones(
          2 * env.num_envs, device=env.device, dtype=torch.bool
        )
        rows = []
        for b, start in enumerate(range(0, number, args.courts)):
          count = min(args.courts, number - start)
          capture = args.video and b == 0
          if capture:
            from .mixed_video import FrameTap, choose

            env.league_frames = FrameTap(env)
          rows.extend(block(env, ctl, actors, args, mode, args.seed + b, count))
          if capture:
            if selected is None:
              selected = choose(rows, mode)
            for eid in selected:
              row = rows[eid]
              tag = (
                "训练前"
                if name == "compare_players"
                else "训练后"
                if len(variants) == 2
                else "评估模型"
              )
              samples.setdefault(eid, []).append(
                (row, env.league_frames.court(row), tag)
              )
            env.league_frames = None
          print(f"{mode} {name} {len(rows)}/{number}", flush=True)
        per_mode[name] = rows
        with (mode_dir / (name + ".jsonl")).open("w") as stream:
          for r in rows:
            stream.write(json.dumps(r, allow_nan=False) + "\n")
      agg = {k: summarize(r) for k, r in per_mode.items()}
      if "compare_players" in per_mode:
        agg["paired"] = compare(per_mode["compare_players"], per_mode["players"])
      result["modes"][mode] = agg
      write_json(args.out / "summary.json", result)
      if samples:
        from .mixed_video import pair

        for eid, variants_at_court in samples.items():
          pair(env.sim.mj_model, variants_at_court, mode, mode_dir / f"court_{eid}.mp4")
  finally:
    env.close()


if __name__ == "__main__":
  main()
