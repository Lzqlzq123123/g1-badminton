"""Fit and compare feedback stride gains in two free G1s on a regulation court."""

import argparse
import hashlib
import json
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from .cooperative import CooperativeCourt
from .footwork import CONTROL_DT, G1Footwork
from .leg_control import DEFAULT_WEIGHTS, StrideWeights, install_leg_control

TRAIN_SEEDS = (3103, 9032)
TEST_SEEDS = (43891, 23912, 10771, 55774)
SAMPLE_DT = 0.01


class ProbeCourt(CooperativeCourt):
  def __init__(self):
    super().__init__(hands=("left", "right"))
    self.walkers = [G1Footwork(self.model, s) for s in ("near", "far")]
    self.commands = np.zeros((2, 3))
    self.feet = np.array(
      [
        [self.model.body(f"{s}/{leg}_ankle_roll_link").id for leg in ("left", "right")]
        for s in ("near", "far")
      ]
    )
    self.floor = self.model.geom("floor").id
    self.geoms = {
      int(g): k
      for k, b in enumerate(self.feet.flat)
      for g in np.flatnonzero(self.model.geom_bodyid == b)
    }

  def drive(self, data, ctrl):
    for w, cmd in zip(self.walkers, self.commands, strict=True):
      w.apply(data, cmd, ctrl)

  def contacts(self, data):
    result = np.zeros(4, dtype=bool)
    for c in data.contact:
      if self.floor == c.geom1:
        other = c.geom2
      elif self.floor == c.geom2:
        other = c.geom1
      else:
        continue
      k = self.geoms.get(other)
      if k is not None:
        result[k] = True
    return result.reshape(2, 2)


def commands(seed):
  rng = np.random.default_rng(seed)
  # Both participants see the same prescribed segment lengths. The two
  # players draw their own signed directions and magnitudes in body axes.
  schedule = []
  for mode, length in [
    ("stand", 0.5),
    ("side", 1.25),
    ("reverse", 1.0),
    ("diagonal", 1.4),
    ("reverse", 1.25),
    ("stand", 0.5),
    ("forward", 1.2),
    ("reverse", 0.95),
    ("side", 1.1),
    ("reverse", 1.0),
    ("stand", 1.05),
  ]:
    vx = rng.uniform(0.54, 0.95, 2)
    vy = rng.uniform(0.42, 0.72, 2) * rng.choice([-1, 1], 2)
    v = np.zeros((2, 3))
    if mode == "side":
      v[:, 1] = vy
    elif mode == "diagonal":
      v[:, 0] = vx * rng.choice([-1, 1], 2)
      v[:, 1] = vy * 0.80
    elif mode == "forward":
      v[:, 0] = vx
    elif mode == "reverse":
      v = -schedule[-1][1] * rng.uniform(0.84, 1.03, (2, 1))
    schedule.append((length, v))
  return schedule


def summaries(court, trajectory, schedule):
  clock, positions, feet, support, pose, up, command, segment = trajectory
  dt = SAMPLE_DT
  output = []
  for p in range(2):
    mirror = 1 - 2 * p
    steps = []
    q = np.rad2deg(pose[:, p])
    for leg in range(2):
      ground = support[:, p, leg]
      departures = np.flatnonzero(ground[:-1] & ~ground[1:])
      landings = np.flatnonzero(~ground[:-1] & ground[1:]) + 1
      for t in departures:
        next_down = landings[landings > t]
        if not len(next_down):
          continue
        j = int(next_down[0])
        if j - t < 5 or not np.linalg.norm(command[t, p, :2]) > 0.2:
          continue
        path = feet[t : j + 1, p, leg]
        travel = mirror * (path[-1, :2] - path[0, :2])
        steps.append(
          {
            "swing_s": (j - t) * dt,
            "step_m": float(np.linalg.norm(travel)),
            "side_m": abs(travel[1]),
            "forward_m": abs(travel[0]),
            "rise_m": max(0, path[:, 2].max() - (path[0, 2] + path[-1, 2]) * 0.5),
            "knee_rom_deg": float(np.ptp(q[t : j + 1, leg, 3])),
            "hip_rom_deg": float(np.ptp(q[t : j + 1, leg, 0])),
            "hip_roll_rom_deg": float(np.ptp(q[t : j + 1, leg, 1])),
            "command": command[t, p].tolist(),
          }
        )
    end = []
    for k, (duration, v) in enumerate(schedule):
      idx = np.flatnonzero(segment == k)
      if not len(idx):
        continue
      achieved = (
        mirror * (positions[idx[-1], p, :2] - positions[idx[0], p, :2]) / duration
      )
      end.append(
        {
          "cmd": v[p].tolist(),
          "actual_mean_velocity_xy": achieved.tolist(),
          "speed_error": float(np.linalg.norm(achieved - v[p, :2])),
        }
      )
    moving = np.linalg.norm(command[:, p, :2], axis=1) > 0.2

    def median(key, mask, steps=steps):
      entries = [s[key] for s in steps if mask(s)]
      return float(np.median(entries)) if entries else 0.0

    def all_steps(s):
      return True

    moving_segments = [s for s in end if np.linalg.norm(s["cmd"][:2]) > 0.2]
    last = positions[-min(len(clock), 36) :, p, :2]
    player = dict(
      survived_s=round(float(clock[-1]), 3),
      min_pelvis_m=float(positions[:, p, 2].min()),
      max_tilt_deg=float(np.rad2deg(np.arccos(np.clip(up[:, p].min(), -1, 1)))),
      stationary_end_speed_mps=float(
        np.linalg.norm(last[-1] - last[0]) / (dt * (len(last) - 1))
      ),
      mean_velocity_error_mps=float(
        np.mean([s["speed_error"] for s in moving_segments])
      )
      if moving_segments
      else 10.0,
      single_step_count=len(steps),
      step_median_m=median("step_m", all_steps),
      side_step_median_m=median(
        "side_m", lambda s: abs(s["command"][1]) > abs(s["command"][0])
      ),
      forward_step_median_m=median(
        "forward_m", lambda s: abs(s["command"][0]) > abs(s["command"][1])
      ),
      swing_knee_rom_deg=median("knee_rom_deg", all_steps),
      swing_hip_rom_deg=median("hip_rom_deg", all_steps),
      swing_hip_roll_rom_deg=median("hip_roll_rom_deg", all_steps),
      swing_ankle_rise_m=median("rise_m", all_steps),
      knee_excursion_deg=float(
        np.mean(np.ptp(np.percentile(q[moving, :, 3], [5, 95], axis=0), axis=0))
      )
      if moving.any()
      else 0.0,
      segments=end,
      steps=steps,
    )
    output.append(player)
  return output


def rollout(court, seed, weights, strength, record=False):
  schedule = commands(seed)
  install_leg_control(court, strength=strength, weights=weights)
  data = court.new_data()
  for w in court.walkers:
    w.reset()
  all_q = []
  samples = []
  tick = 0
  dq = int(round(SAMPLE_DT / court.model.opt.timestep))
  for segment, (duration, cmd) in enumerate(schedule):
    court.commands[:] = cmd
    for _ in range(round(duration / SAMPLE_DT)):
      if tick % round(CONTROL_DT / SAMPLE_DT) == 0:
        court.drive(data, data.ctrl)
      mujoco.mj_step(court.model, data, nstep=dq)
      samples.append(
        (
          float(data.time),
          data.xpos[court.pelves].copy(),
          data.xpos[court.feet].copy(),
          court.contacts(data),
          np.stack([data.qpos[w.q[:12]].reshape(2, 6) for w in court.walkers]),
          data.xmat[court.pelves, -1].copy(),
          cmd.copy(),
          segment,
        )
      )
      if record and tick % 2 == 0:
        all_q.append(data.qpos.copy())
      tick += 1
      if np.min(data.xpos[court.pelves, 2]) < 0.38:
        break
    if np.min(data.xpos[court.pelves, 2]) < 0.38:
      break
  trajectory = tuple(np.asarray(a) for a in zip(*samples, strict=True))
  return summaries(court, trajectory, schedule), np.asarray(all_q)


def score(row, reference):
  # Include translational and coordination quality as well as joint motion.
  # Added ROM without purposeful displacement receives little credit.
  if row["min_pelvis_m"] < 0.50 or row["max_tilt_deg"] > 34 or row["survived_s"] < 11:
    return -3.0
  terms = {
    "side_step_median_m": 0.36,
    "forward_step_median_m": 0.14,
    "step_median_m": 0.12,
    "swing_knee_rom_deg": 0.18,
    "swing_hip_rom_deg": 0.08,
    "swing_ankle_rise_m": 0.12,
  }
  scale = sum(
    w * np.clip((row[k] / max(reference[k], 0.01) - 1), -0.8, 0.8)
    for k, w in terms.items()
  )
  return float(
    scale
    - 2.3
    * max(0, row["mean_velocity_error_mps"] - reference["mean_velocity_error_mps"])
    - 1.4 * max(0, row["stationary_end_speed_mps"] - 0.08)
    - 0.012 * max(0, row["max_tilt_deg"] - reference["max_tilt_deg"] - 5)
  )


_PROBE = None


def task(job):
  global _PROBE
  if _PROBE is None:
    _PROBE = ProbeCourt()
  seed, weights, strength, protect = job
  _PROBE.protect_support = protect
  return rollout(_PROBE, seed, weights, strength)[0]


def write(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def compare_video(path, weights, seed, protect=False):
  """Render real 50 Hz trajectories from matched trials at normal speed."""
  from collections import deque

  import imageio_ffmpeg
  from PIL import Image, ImageDraw, ImageFont

  court = ProbeCourt()
  court.protect_support = protect
  model = court.model
  trials = [rollout(court, seed, weights, s, record=True)[1] for s in (0, 1)]
  np.testing.assert_array_equal(trials[0][0], trials[1][0])
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    path.with_suffix(".npz"),
    baseline_qpos_50hz=trials[0],
    fitted_qpos_50hz=trials[1],
    first_sample_s=0.01,
    seed=seed,
  )
  schedule = commands(seed)
  ends = np.cumsum([length for length, _ in schedule])
  data = mujoco.MjData(model)
  w, h = 630, 432
  model.vis.global_.offwidth = max(w, model.vis.global_.offwidth)
  model.vis.global_.offheight = max(h, model.vis.global_.offheight)
  camera = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(camera)
  camera.azimuth, camera.elevation, camera.distance = (36, -13, 3.1)
  # One fixed camera for both sequences. Feet and proximity to the painted
  # lines stay comparable across the sequence.
  data.qpos[:] = trials[0][0]
  mujoco.mj_forward(model, data)
  camera.lookat[:] = [*data.xpos[court.pelves[0], :2], 0.65]
  options = mujoco.MjvOption()
  options.sitegroup[:] = [0, 1, 0, 0, 0, 0]
  options.geomgroup[3:] = 0
  cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  font = (
    ImageFont.truetype(str(cjk), 18, index=2)
    if cjk.exists()
    else ImageFont.load_default(size=18)
  )
  titles = (
    ["原步态", "拟合的大步步态"]
    if cjk.exists()
    else ["Original gait", "Fitted longer strides"]
  )
  stream = imageio_ffmpeg.write_frames(
    str(path),
    (2 * w, h),
    fps=25,
    codec="libx264",
    quality=7,
    macro_block_size=1,
    output_params=["-movflags", "+faststart"],
  )
  trail = [[deque(maxlen=8) for _ in range(2)] for _ in range(2)]
  palette = ((115, 228, 255, 230), (255, 192, 95, 230))
  stream.send(None)
  try:
    with mujoco.Renderer(model, height=h, width=w) as renderer:
      for j in range(0, min(map(len, trials)), 2):
        t = 0.01 + 0.02 * j
        cmd = schedule[min(len(ends) - 1, np.searchsorted(ends, t))][1][0]
        frame = Image.new("RGB", (2 * w, h))
        for i, series in enumerate(trials):
          data.qpos[:] = series[j]
          mujoco.mj_forward(model, data)
          renderer.update_scene(data, camera=camera, scene_option=options)
          image = Image.fromarray(renderer.render())
          d = ImageDraw.Draw(image, "RGBA")
          view = renderer.scene.camera
          origin = (view[0].pos + view[1].pos) / 2
          forward, up = view[0].forward, view[0].up
          focal = h / (2 * np.tan(np.deg2rad(model.vis.global_.fovy / 2)))
          for leg, foot in enumerate(data.xpos[court.feet[0]]):
            r = foot - origin
            x = int(w / 2 + focal * (np.cross(forward, up) @ r) / (forward @ r))
            y = int(h / 2 - focal * (up @ r) / (forward @ r))
            trail[i][leg].append((x, y))
            if len(trail[i][leg]) > 1:
              d.line(list(trail[i][leg]), fill=palette[leg], width=3)
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=palette[leg])
          separation = 100 * np.linalg.norm(
            np.diff(data.xpos[court.feet[0], :2], axis=0)
          )
          measure = (
            f"两踝水平距离  {separation:02.0f} cm"
            if cjk.exists()
            else f"Ankle spacing  {separation:.0f} cm"
          )
          d.rectangle((w - 205, 10, w - 12, 45), fill=(17, 32, 39, 215))
          d.text((w - 197, 14), measure, fill="white", font=font)
          d.rectangle((10, 10, 270, 45), fill=(17, 32, 39, 215))
          d.text((18, 14), f"{titles[i]}     {t:05.2f} s", fill="white", font=font)
          label = (
            f"同一移动指令    向前 {cmd[0]:+.2f}   向左 {cmd[1]:+.2f} m/s"
            if cjk.exists()
            else f"Forward {cmd[0]:+.2f}   Left {cmd[1]:+.2f} m/s"
          )
          d.rectangle((10, h - 44, w - 12, h - 10), fill=(17, 32, 39, 215))
          d.text((18, h - 42), label, fill="white", font=font)
          frame.paste(image, (i * w, 0))
        stream.send(np.asarray(frame).tobytes())
  finally:
    stream.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
  p.add_argument(
    "--output",
    type=Path,
    default=DEFAULT_WEIGHTS.parents[1].parent / "rally_results/leg_stride_v2",
  )
  p.add_argument("--workers", type=int, default=4)
  p.add_argument("--candidates", type=int, default=32)
  p.add_argument("--evaluate", action="store_true")
  p.add_argument(
    "--protect-support",
    action="store_true",
    help="Apply joint residuals to swing feet according to measured sole clearance",
  )
  p.add_argument(
    "--flex",
    action="store_true",
    help="Search additionally for swing/support knee contrast on an independent seed suite",
  )
  p.add_argument(
    "--video",
    type=Path,
    help="Render a held-out paired trial instead of running a search",
  )
  p.add_argument("--video-seed", type=int, default=TEST_SEEDS[0])
  args = p.parse_args()
  if args.video:
    compare_video(
      args.video,
      StrideWeights.load(args.weights),
      args.video_seed,
      args.protect_support,
    )
    return
  train_seeds = (7731, 16606, 56570) if args.flex else TRAIN_SEEDS
  test_seeds = (20589, 84197, 14567, 77298) if args.flex else TEST_SEEDS
  ctx = mp.get_context("fork")
  with ctx.Pool(args.workers) as pool:
    if args.evaluate:
      best = StrideWeights.load(args.weights)
    else:
      rng = np.random.default_rng(78424)
      guesses = [
        StrideWeights(),
        StrideWeights(0, 0, 0, 0, 0, 0.45),
        StrideWeights(0, 0, 0, 0, 0.065, 0.5),
        StrideWeights(0, 0, 0, 0, 0.075, 0.25),
        StrideWeights(0, 0, 0, 0, 0.045, 0.65),
      ]
      while len(guesses) < args.candidates:
        guesses.append(
          StrideWeights(
            *rng.uniform(
              [0, 0.0, 0.0, -0.025, -0.02, 0.15], [0.028, 0.10, 0.20, 0.05, 0.09, 0.72]
            )
          )
        )
      if args.flex:
        rng = np.random.default_rng(55395)
        guesses = [
          StrideWeights(0, 0.05, 0.15, 0.015, 0.035, 0.4, contrast)
          for contrast in (0.08, 0.16, 0.25, 0.35)
        ]
        while len(guesses) < args.candidates:
          guesses.append(
            StrideWeights(
              *rng.uniform(
                [0, 0, 0, -0.015, 0, 0.18, 0.02],
                [0.02, 0.125, 0.23, 0.06, 0.085, 0.69, 0.40],
              )
            )
          )
      guesses = guesses[: args.candidates]
      ref = pool.map(
        task, [(s, StrideWeights(), 0, args.protect_support) for s in train_seeds]
      )
      print("baseline ready", flush=True)
      out = pool.imap(
        task,
        [(s, g, 1.0, args.protect_support) for g in guesses for s in train_seeds],
        chunksize=1,
      )
      ranks = []
      for i in range(len(guesses)):
        scores = []
        for rr in ref:
          result = next(out)
          for v, b in zip(result, rr, strict=True):
            value = score(v, b)
            if args.flex and value > -3:
              keys = (
                "side_step_median_m",
                "forward_step_median_m",
                "swing_knee_rom_deg",
                "swing_hip_rom_deg",
              )
              gain = [np.clip(v[k] / max(b[k], 1e-3) - 1, -0.8, 0.8) for k in keys]
              value += 0.48 * gain[2] + 0.16 * gain[3] + 0.33 * min(gain)
            scores.append(value)
        ranks.append((float(np.mean(scores)), i, scores))
        print(i, round(ranks[-1][0], 4), flush=True)
      index = max(ranks)[1]
      best = guesses[index]
      ranked = [
        dict(index=i, score=s, per_role_seed=scores, weights=asdict(guesses[i]))
        for s, i, scores in sorted(ranks, reverse=True)
      ]
      write(
        args.weights,
        dict(
          weights=asdict(best),
          training_seeds=train_seeds,
          optimizer="Seeded native-physics direct policy search on desired locomotion input and joint residuals.",
          ranking=ranked,
        ),
      )
    test = pool.map(
      task,
      [(s, best, scale, args.protect_support) for s in test_seeds for scale in (0, 1)],
    )
  results = {}
  for i, s in enumerate(test_seeds):
    sched = commands(s)
    results[s] = dict(
      command_sha256=hashlib.sha256(
        b"".join(v.tobytes() for _, v in sched)
      ).hexdigest(),
      baseline=test[2 * i],
      fitted=test[2 * i + 1],
    )
  keys = [k for k in test[0][0] if k not in ("segments", "steps")]
  means = {
    k: [
      float(np.mean([r[method][p][k] for r in results.values() for p in (0, 1)]))
      for method in ("baseline", "fitted")
    ]
    for k in keys
  }
  write(
    args.output / "gait_evaluation.json",
    dict(
      weights=asdict(best),
      protect_support=args.protect_support,
      train_seeds=train_seeds,
      heldout_seeds=test_seeds,
      heldout_player_trials=2 * len(test_seeds),
      units="m, s and degrees. Each swing is measured from floor contact loss to first recontact, at 100 Hz, minimum 50 ms. Translational step is the world displacement of that same ankle. Commanded speed errors compare each entire moving segment, including reversals, in the initial facing court axes. No change to root, shuttle or actuator gains.",
      mean_over_player_trials=means,
      tests=results,
    ),
  )
  print(json.dumps(means, indent=2), flush=True)


if __name__ == "__main__":
  main()
