"""Evaluate exactly one complete physical point per seeded court, on both G1s."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from supermimic.badminton.power_court import athletic_end, prepared_serve
from supermimic.badminton.power_rl import PlayerController, PlayerNetwork
from supermimic.badminton.power_task import make_power_cfg
from supermimic.badminton.recording import write_video


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


PLAYER_NAMES = ("lin_dan", "lee_chong_wei")


def load_scripted_players(directory, ck, source_hash, profiles, device):
  manifest_bytes = (directory / "manifest.json").read_bytes()
  manifest = json.loads(manifest_bytes)
  if (
    manifest["source_sha256"] != source_hash or manifest["iteration"] != ck["iteration"]
  ):
    raise ValueError(
      "The exported player manifest and --weights come from different checkpoints"
    )
  runtime = manifest["shared_runtime"]
  for field, value in (
    ("athletic", ck["athletic"]),
    ("physics_step_s", ck["physics_dt"]),
    ("intent_reach", ck["intent_reach"]),
    ("ground_controller", ck.get("student")),
  ):
    if runtime[field] != value:
      raise ValueError(
        f"Export manifest differs from the source checkpoint for {field}"
      )
  modules = []
  records = []
  for name, hand in zip(PLAYER_NAMES, ("left", "right"), strict=True):
    card = manifest["players"][name]
    path = directory / (name + ".ts")
    raw = path.read_bytes()
    if (
      card["artifact"] != path.name
      or card["racket_hand"] != hand
      or hashlib.sha256(raw).hexdigest() != card["sha256"]
    ):
      raise ValueError(f"Mismatched {name} artifact, handedness or SHA-256")
    if profiles is not None and sha(profiles / (name + ".pt")) != card["intent_sha256"]:
      raise ValueError(f"The {name} intent prior in --profiles differs from the export")
    module = torch.jit.load(io.BytesIO(raw), map_location=device).eval()
    if module.role_left != float(hand == "left"):
      raise ValueError(f"The exported module for {name} uses the wrong racket hand")
    modules.append(module)
    records.append(
      dict(
        athlete=name,
        path=str(path),
        sha256=card["sha256"],
        intent_sha256=card["intent_sha256"],
      )
    )
  return modules, records, hashlib.sha256(manifest_bytes).hexdigest()


def propose_for_each_player(modules, ctl, inp):
  obs, own, opponent, decision, held_family, held_zone = inp
  actions, families, zones = [], [], []
  for role, player in enumerate(modules):
    rows = slice(role * ctl.n, (role + 1) * ctl.n)
    previous = ctl.prev_family[rows]
    motor, option, family, zone = player.propose(
      obs[rows],
      own[rows],
      opponent[rows],
      previous,
      torch.full_like(previous, -1),
      decision[rows],
      held_family[rows],
      held_zone[rows],
    )
    # drive owns the option latch, bounds, and the common motor controller.
    actions.append(torch.cat((motor, option), dim=1))
    families.append(family)
    zones.append(zone)
  return torch.cat(actions), torch.cat(families), torch.cat(zones)


@torch.no_grad()
def run(args):
  torch.manual_seed(args.seed)
  torch.set_num_threads(1)
  supplied = Path(args.weights)
  frozen = supplied.read_bytes()
  digest = hashlib.sha256(frozen).hexdigest()
  ck = torch.load(io.BytesIO(frozen), map_location="cpu", weights_only=True)
  athletic = ck.get("athletic", False)
  profiles = args.profiles or Path(ck["profiles"])
  student = args.student or (Path(ck["student"]) if ck.get("student") else None)
  modules = records = None
  if getattr(args, "players", None):
    intent_sources = profiles if args.profiles or profiles.is_dir() else None
    modules, records, manifest_digest = load_scripted_players(
      args.players, ck, digest, intent_sources, args.device
    )
  cfg = make_power_cfg(
    skill=args.skill,
    players=2,
    num_envs=args.courts,
    episode_length_s=args.seconds,
    physics_dt=args.dt,
  )
  if athletic:
    cfg.terminations["physical_end"].func = athletic_end
    from mjlab.managers.termination_manager import TerminationTermCfg

    from supermimic.badminton.power_court import numerical_failure

    cfg.terminations["numerical"] = TerminationTermCfg(func=numerical_failure)
    cfg.events["serve"].func = prepared_serve
  cfg.seed = args.seed
  env = ManagerBasedRlEnv(cfg, device=args.device)
  air = args.air or (Path(ck["air"]) if ck.get("air") else None)
  ctl = PlayerController(
    env, profiles, athletic, student, args.intent_reach, air, scripted_players=modules
  )
  env.reset(seed=args.seed)
  states, inp = ctl.state()
  if modules is None:
    network = PlayerNetwork(inp[0].shape[1]).to(args.device)
    missing, extra = network.load_state_dict(ck["network"], strict=False)
    if extra or any(
      not k.startswith(
        ("role_control.", "role_tactics.", "option_head.", "option_log_std")
      )
      for k in missing
    ):
      raise ValueError((extra, missing))
    network.eval()
  motion = None
  if ck.get("motion"):
    from supermimic.badminton.motion_reward import MotionReward

    motion = MotionReward.load(ck["motion"], args.device)
    body_ids = motion.body_ids(env.sim.mj_model)
  pose_sum = torch.zeros(2, device=args.device)
  pose_hits = torch.zeros_like(pose_sum)
  previous_hits = torch.zeros(2 * args.courts, device=args.device)
  active = torch.ones(args.courts, device=args.device, dtype=torch.bool)
  rows = [None] * args.courts
  trajectory = []
  footwork_goals = []
  path = torch.zeros(args.courts, 2, device=args.device)
  speed = path.clone()
  upright_speed = path.clone()
  live_distance = path.clone()
  spot = torch.stack([s["root_xy"] for s in states], 1)
  low = spot.clone()
  high = spot.clone()
  previous = spot.clone()
  tally = torch.zeros(args.courts, 2, 7, device=args.device, dtype=torch.long)
  fields = (
    "hits",
    "legal_returns",
    "takeoffs",
    "landings",
    "air_hits",
    "smash_crossings",
    "power_smash_crossings",
    "smash_landed_in",
    "smash_recoveries",
    "complete_smash_recoveries",
    "fallen",
    "hit_clearance",
    "release_vz",
    "release_speed",
  )
  for i in range(env.max_episode_length + 2):
    if modules is None:
      act, f, z, _, _, _ = network.decide(*inp, deterministic=True)
    else:
      act, f, z = propose_for_each_player(modules, ctl, inp)
    if args.zero_residual:
      act.zero_()
    elif args.residual_gain != 1.0:
      act.mul_(args.residual_gain)
    decision = inp[3] & active.repeat(2)
    tally += torch.stack(
      torch.nn.functional.one_hot(f, 7).mul(decision[:, None]).chunk(2), dim=1
    )
    p = env.scene["power"].data
    if args.video:
      trajectory.append(
        (
          env.sim.data.qpos.detach().cpu().numpy().copy(),
          p.metrics["hits"].sum(1).long().cpu().numpy().copy(),
          p.metrics["legal_returns"].sum(1).long().cpu().numpy().copy(),
        )
      )
      if args.skill == "footwork":
        footwork_goals.append(
          ctl.course.goal.view(2, args.courts, 2).transpose(0, 1).cpu().numpy().copy()
        )
    playable = p.court[:, 1].clone() < 0.5
    action = ctl.drive(states, act, f, z)
    _, _, term, trunc, _ = env.step(action)
    done = term | trunc
    last = p.last_metrics
    if motion is not None:
      now_hits = last["hits"].T.reshape(-1)
      scored = (now_hits > previous_hits) & active.repeat(2) & ~done.repeat(2)
      measured = motion.observe(env.sim.data.xpos, body_ids)
      hit_style = motion.style_reward(measured, ctl.role, f, torch.zeros_like(now_hits))
      pose_sum += (scored * hit_style).reshape(2, -1).sum(1)
      pose_hits += scored.reshape(2, -1).sum(1)
      previous_hits = now_hits.clone()
    if args.skill == "footwork":
      pos = torch.cat(
        [env.scene[s].data.root_link_pos_w[:, :2] for s in ("near", "far")]
      )
      vel = torch.cat(
        [env.scene[s].data.root_link_lin_vel_w[:, :2] for s in ("near", "far")]
      )
      ctl.course.score(
        pos,
        vel,
        last["upright"].T.reshape(-1),
        done.repeat(2),
        torch.ones_like(ctl.left),
      )
      playable.fill_(True)
    # Use the pre-reset root sample. A reset can never add to speed, range or path.
    current = torch.stack(
      [env.scene[s].data.root_link_pos_w[:, :2] for s in ("near", "far")], 1
    )
    delta = (current - previous).norm(dim=2)
    live = (active & ~done)[:, None]
    path += delta * live
    speed = torch.maximum(speed, delta / env.step_dt * live)
    stable = (
      live & playable[:, None] & (last["upright"] > 0.90) & (last["root_z"] > 0.55)
    )
    upright_speed = torch.maximum(upright_speed, delta / env.step_dt * stable)
    live_distance += delta * stable
    low = torch.where(live[:, :, None], torch.minimum(low, current), low)
    high = torch.where(live[:, :, None], torch.maximum(high, current), high)
    previous = current.clone()
    terminal = (active & done).nonzero().flatten().tolist()
    if terminal:
      read = {key: last[key][terminal].cpu().tolist() for key in fields if key in last}
      for j, idx in enumerate(terminal):
        rows[idx] = dict(
          court=idx,
          seconds=(i + 1) * env.step_dt,
          terminated=bool(term[idx]),
          timeout=bool(trunc[idx]),
          **{k: v[j] for k, v in read.items()},
          intent_decisions=tally[idx].tolist(),
          path_m=path[idx].tolist(),
          waypoints=ctl.course.count.reshape(2, args.courts)[:, idx].tolist(),
          peak_speed_mps=speed[idx].tolist(),
          upright_live_peak_speed_mps=upright_speed[idx].tolist(),
          upright_live_path_m=live_distance[idx].tolist(),
          court_range_xy_m=(high[idx] - low[idx]).tolist(),
        )
    active &= ~done
    if not active.any():
      break
    ctl.course.clear(done.repeat(2))
    ctl.after(done)
    states, inp = ctl.state()
  if any(r is None for r in rows):
    raise RuntimeError("Unfinished first episode")

  def total(key):
    return np.array([sum(r[key]) for r in rows])

  hits = total("hits")
  returns = total("legal_returns")
  power = total("power_smash_crossings")

  def video_rank(k):
    row = rows[k]
    if args.skill == "footwork":
      return (sum(row["waypoints"]), min(row["upright_live_path_m"]), row["seconds"])
    if args.skill == "smash":
      return (
        sum(row["complete_smash_recoveries"]),
        power[k],
        sum(row["smash_crossings"]),
        returns[k],
      )
    return (hits[k], returns[k], power[k], row["seconds"])

  best = max(range(len(rows)), key=video_rank)
  summary = dict(
    courts=len(rows),
    hits=int(hits.sum()),
    waypoints=int(total("waypoints").sum()),
    legal_returns=int(returns.sum()),
    max_hits=int(hits.max()),
    median_upright_live_peak_mps=np.median(
      [r["upright_live_peak_speed_mps"] for r in rows], axis=0
    ).tolist(),
    best_rally_s=rows[best]["seconds"],
    median_hits=float(np.median(hits)),
    contact_style_scored=pose_hits.int().tolist(),
    contact_style_proxy=(pose_sum / pose_hits.clamp_min(1)).tolist(),
    max_returns=int(returns.max()),
    courts_reaching={n: int((hits >= n).sum()) for n in (1, 2, 4, 8)},
    air_hits=int(total("air_hits").sum()),
    smash_crossings=int(total("smash_crossings").sum()),
    power_smash_crossings=int(power.sum()),
    smash_landed_in=int(total("smash_landed_in").sum()),
    complete_smash_recoveries=int(total("complete_smash_recoveries").sum()),
    median_peak_speed_per_player=np.median(
      [r["peak_speed_mps"] for r in rows], axis=0
    ).tolist(),
    max_peak_speed_per_player=np.max(
      [r["peak_speed_mps"] for r in rows], axis=0
    ).tolist(),
    mean_path_m_per_player=np.mean([r["path_m"] for r in rows], axis=0).tolist(),
    best_court=int(best),
  )
  output = dict(
    summary=summary,
    weights_sha256=digest,
    intent_profiles=str(profiles),
    intent_sha256=[r["intent_sha256"] for r in records]
    if records
    else [sha(profiles / (n + ".pt")) for n in PLAYER_NAMES],
    ground_sha256=sha(student) if student else None,
    seed=args.seed,
    checkpoint_iteration=ck["iteration"],
    skill=args.skill,
    timestep=args.dt,
    intent_placement_fraction=args.intent_reach,
    zero_joint_residual=args.zero_residual,
    residual_gain=0.0 if args.zero_residual else args.residual_gain,
    air_sha256=sha(air) if air else None,
    control_dt=env.step_dt,
    episodes=rows,
  )
  if records is not None:
    output["torchscript_players"] = dict(
      manifest=str(args.players / "manifest.json"),
      manifest_sha256=manifest_digest,
      athletes=records,
      propose_calls_per_player=[i + 1, i + 1],
      rows_per_call=args.courts,
    )
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
  if args.video:
    length = round(rows[best]["seconds"] / env.step_dt)
    frames = [(q[best], int(h[best]), int(r[best])) for q, h, r in trajectory[:length]]
    write_video(
      SimpleNamespace(model=env.sim.mj_model, exchange="fullcourt"),
      frames,
      args.video,
      footwork_goals=[g[best] for g in footwork_goals[:length]],
    )
  env.close()
  print(json.dumps(summary), flush=True)


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--weights", type=Path, required=True)
  p.add_argument(
    "--players",
    type=Path,
    help="Directory of the two exported TorchScript decision policies and their manifest",
  )
  p.add_argument("--report", type=Path, required=True)
  p.add_argument("--video", type=Path)
  p.add_argument("--student", type=Path)
  p.add_argument("--air", type=Path)
  p.add_argument("--profiles", type=Path)
  p.add_argument("--skill", default="rally")
  p.add_argument("--seed", type=int, default=765311)
  p.add_argument("--courts", type=int, default=128)
  p.add_argument("--seconds", type=float, default=12.0)
  p.add_argument("--dt", type=float, default=0.0005)
  p.add_argument("--intent-reach", type=float, default=1.0)
  p.add_argument("--zero-residual", action="store_true")
  p.add_argument(
    "--residual-gain",
    type=float,
    default=1.0,
    help="Scale learned joint, gait and stroke residuals before the shared motor.",
  )
  p.add_argument("--device", default="cuda:0")
  run(p.parse_args(argv))


if __name__ == "__main__":
  main()
