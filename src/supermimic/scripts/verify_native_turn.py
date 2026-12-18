"""Summarize paired live G1 gait and render the same player on the same service."""

import argparse
import json
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.badminton import native_duel
from supermimic.badminton.court_turn import CourtTurnPolicy
from supermimic.badminton.gait_measurement import THRESHOLDS
from supermimic.badminton.leg_measurement import LegRecorder
from supermimic.badminton.native_duel_receive import Reception
from supermimic.badminton.native_turn_eval import net3
from supermimic.badminton.running_gait import RunningGait
from supermimic.badminton.scene import SIDES


def read_rows(path):
  return {
    x["seed"]: x for line in path.read_text().splitlines() if (x := json.loads(line))
  }


def summary(rows):
  samples = [r["duel_legs"][s]["gait"] for r in rows for s in SIDES]
  swing_lengths = [
    v for r in rows for side in SIDES for v in r["duel_legs"][side]["step_m"]
  ]
  knee_ranges = [
    v
    for r in rows
    for side in SIDES
    for v in r["duel_legs"][side]["knee_excursion_deg"]
  ]
  yaw_error = []
  misses = []
  stance = []
  for row in rows:
    path = np.asarray(row["turn_motion"]["path_50hz"])
    error = (path[:, 1:3] - path[:, 3:5] + 180) % 360 - 180
    yaw_error.extend(np.abs(error).ravel())
    misses.extend(m["racket_distance_m"] for m in row["miss_diagnostics"])
    for h in row["strokes"]:
      if h.get("kind") == "service" or "planned_interception_xy" not in h:
        continue
      side = SIDES.index(h["side"])
      stance.append(
        float(
          np.linalg.norm(
            np.asarray(h["pelvis_xy"][side]) - h["planned_interception_xy"]
          )
        )
      )

  def values(k):
    return [r[k] for r in samples if r[k] is not None]

  return dict(
    points=len(rows),
    robot_points=len(samples),
    contacts_including_service=sum(r["hits"] for r in rows),
    crossings=sum(r["returns"] for r in rows),
    third_shot_crossed=sum(net3(r) for r in rows),
    longest_contacts=max(r["hits"] for r in rows),
    falls=sum(r["fall_observed"] for r in samples),
    peak_yaw_median_deg=float(np.median(values("peak_yaw_from_net_deg"))),
    upright_peak_yaw_median_deg=float(
      np.median(values("upright_peak_yaw_from_net_deg"))
    ),
    upright_peak_yaw_max_deg=float(np.max(values("upright_peak_yaw_from_net_deg"))),
    upright_over45_s=sum(values("upright_over_45deg_s")),
    peak_speed_median_mps=float(np.median(values("peak_speed_mps"))),
    upright_peak_speed_median_mps=float(np.median(values("upright_peak_speed_mps"))),
    complete_moving_steps=sum(values("complete_moving_steps")),
    step_length_median_m=float(np.median(swing_lengths)) if swing_lengths else None,
    step_length_p90_m=float(np.quantile(swing_lengths, 0.90))
    if swing_lengths
    else None,
    knee_excursion_median_deg=float(np.median(knee_ranges)) if knee_ranges else None,
    alternating_landings=sum(values("alternating_foot_landings")),
    alternating_flights=sum(values("alternating_flight_transfers")),
    verified_running_bouts=sum(values("observed_running_bouts")),
    forward_running_bouts=sum(values("forward_running_bouts")),
    bilateral_jumps=sum(values("bilateral_jump_count")),
    median_stance_slip_mps=float(np.median(values("stance_slip_mps"))),
    yaw_to_command_abs_deg_median=float(np.median(yaw_error)),
    post_service_racket_contacts=len(stance),
    contact_pelvis_goal_error_median_m=float(np.median(stance)) if stance else None,
    miss_diagnostics=len(misses),
    post_missed_swing_racket_distance_median_m=float(np.median(misses))
    if misses
    else None,
  )


def contact_heading(row, side):
  path = np.asarray(row["turn_motion"]["path_50hz"])
  measured = []
  for i, h in enumerate(row["strokes"][2:], 2):
    if h["side"] != SIDES[side]:
      continue
    stamp = h["time"]
    nxt = row["strokes"][i + 1]["time"] if i + 1 < len(row["strokes"]) else np.inf
    clean = any(
      stamp <= c["time"] < nxt and c["within_singles"] and c["cork_clearance_m"] > 0
      for c in row["crossings"]
    )
    j = int(np.abs(path[:, 0] - stamp).argmin())
    yaw = h.get("striker_pelvis_yaw_from_net_deg")
    measured.append(
      dict(
        stroke=i + 1,
        time_s=stamp,
        over_net=clean,
        pelvis_yaw_from_net_deg=float(path[j, side + 1] if yaw is None else yaw),
        torso_yaw_from_net_deg=h.get("striker_torso_yaw_from_net_deg"),
        source="nearest 50 Hz sample" if yaw is None else "native contact step",
        sample_distance_ms=float(abs(path[j, 0] - stamp) * 1000)
        if yaw is None
        else 0.0,
      )
    )
  return measured


def pick_pair(old, new):
  choices = []
  for seed, row in new.items():
    fixed = old[seed]
    assert fixed["initial_serve"] == row["initial_serve"]
    assert (
      fixed["strokes"][0]["outgoing_velocity"] == row["strokes"][0]["outgoing_velocity"]
    )
    for s, name in enumerate(SIDES):
      changed = row["duel_legs"][name]["gait"]
      base = fixed["duel_legs"][name]["gait"]
      delta = (
        changed["upright_peak_yaw_from_net_deg"] - base["upright_peak_yaw_from_net_deg"]
      )
      clean = [h for h in contact_heading(row, s) if h["over_net"]]
      hit = bool(clean)
      at_impact = max((abs(h["pelvis_yaw_from_net_deg"]) for h in clean), default=0.0)
      stable = not any(
        r["duel_legs"][k]["gait"]["fall_observed"] for r in (row, fixed) for k in SIDES
      )
      choices.append(
        (
          (
            stable,
            hit,
            bool(changed["observed_running_bouts"]),
            at_impact >= 30.0 and delta > 10.0,
            delta,
            len(row["strokes"]),
          ),
          seed,
          s,
        )
      )
  _, seed, side = max(choices)
  return seed, side


def court_map(draw, model, data, selected, trail):
  w, h = 149, 77
  x0, y0 = 590, 13
  draw.rounded_rectangle(
    (x0 - 7, y0 - 6, x0 + w + 7, y0 + h + 6), radius=6, fill="#193633"
  )
  draw.rectangle((x0, y0, x0 + w, y0 + h), outline="#869C92")
  draw.line((x0 + w * 0.5, y0, x0 + w * 0.5, y0 + h), fill="#C8D3C9")

  def xy(p):
    return (int(x0 + (p[0] + 6.7) / 13.4 * w), int(y0 + (2.59 - p[1]) / 5.18 * h))

  for i, name in enumerate(SIDES):
    b = model.body(name + "/pelvis").id
    pos = data.xpos[b]
    tint = "#F3CD79" if i == selected else "#99D6CE"
    px, py = xy(pos)
    fx, fy = xy(pos[:2] + 0.58 * data.xmat[b].reshape(3, 3)[:2, 0])
    draw.line((px, py, fx, fy), fill=tint, width=3)
    draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=tint)
  trail.append(xy(data.geom("shuttle/cork").xpos))
  if len(trail) > 1:
    draw.line(list(trail), fill="#EFD795", width=1)
  px, py = trail[-1]
  draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#FCF1A5")


def render_clip(court, frames, path, role, title, stored, expected):
  width, height, fps = 756, 378, 25
  model = court.model
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
  model.vis.global_.offheight = max(model.vis.global_.offheight, height)
  data = mujoco.MjData(model)
  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(cam)
  cam.azimuth, cam.elevation, cam.distance = (44 + 180 * role, -14, 3.5)
  opts = mujoco.MjvOption()
  opts.sitegroup[:] = [0, 1, 0, 0, 0, 0]
  opts.geomgroup[3:] = 0
  fontpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
  bold = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
  fonts = [
    ImageFont.truetype(p, z, index=2)
    for p, z in ((bold, 26), (fontpath, 20), (fontpath, 17))
  ]
  a = stored["leg"]
  index = {q.tobytes(): i for i, q in enumerate(a["qpos_50hz"])}
  trail = deque(maxlen=15)
  gid = model.geom("shuttle/cork").id
  b = model.body(SIDES[role] + "/pelvis").id
  stream = imageio_ffmpeg.write_frames(
    str(path),
    (width, height + 144),
    fps=fps,
    codec="libx264",
    macro_block_size=1,
    quality=8,
    output_params=["-threads", "2", "-movflags", "+faststart"],
  )
  stream.send(None)
  anchor = (
    expected["decisions"][0]["own_xy"]
    if expected["decisions"][0]["side"] == role
    else expected["decisions"][0]["opponent_xy"]
  )
  exact_contacts = {h["stroke"]: h for h in contact_heading(expected, role)}
  times = []
  hits = 0
  matched = 0
  try:
    with mujoco.Renderer(model, height=height, width=width) as renderer:
      for i, (pose, hits, cross) in enumerate(frames[::2]):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [*(0.53 * data.xpos[b, :2] + 0.47 * np.asarray(anchor)), 0.73]
        renderer.update_scene(data, camera=cam, scene_option=opts)
        view = renderer.scene.camera
        origin = (view[0].pos + view[1].pos) / 2
        forward, up = view[0].forward, view[0].up
        focal = (height / 2) / np.tan(np.deg2rad(model.vis.global_.fovy / 2))

        def project(v, origin=origin, forward=forward, up=up, focal=focal):
          rel = v - origin
          depth = forward @ rel
          return (
            (
              width / 2 + focal * (np.cross(forward, up) @ rel) / depth,
              height / 2 - focal * (up @ rel) / depth,
            )
            if depth > 0.05
            else (-100.0, -100.0)
          )

        photo = Image.fromarray(renderer.render())
        p = ImageDraw.Draw(photo, "RGBA")
        ball = project(data.geom_xpos[gid])
        if 0 <= ball[0] < width and 0 <= ball[1] < height:
          p.ellipse(
            (ball[0] - 5, ball[1] - 5, ball[0] + 5, ball[1] + 5),
            outline="#FFDD72",
            width=2,
          )
        hip = data.xpos[b].copy()
        hip[2] = 0.025
        facing = data.xmat[b].reshape(3, 3)[:, 0].copy()
        facing[2] = 0
        facing /= max(0.04, np.linalg.norm(facing))
        start = np.array(project(hip))
        tip = np.array(project(hip + 0.60 * facing))
        d = tip - start
        d /= max(0.1, np.linalg.norm(d))
        n = np.array([-d[1], d[0]])
        p.line([tuple(start), tuple(tip)], fill="#EEC878", width=4)
        p.polygon(
          [tuple(tip), tuple(tip - 10 * d + 5 * n), tuple(tip - 10 * d - 5 * n)],
          fill="#EEC878",
        )
        court_map(p, model, data, role, trail)
        hit = exact_contacts.get(hits)
        if hit is not None and -0.02 <= i / fps - hit["time_s"] <= 0.44:
          face = f"第 {hits} 拍触球   骨盆 {hit['pelvis_yaw_from_net_deg']:+.0f}°"
          if hit["torso_yaw_from_net_deg"] is not None:
            face += f"   躯干 {hit['torso_yaw_from_net_deg']:+.0f}°"
          box = p.textbbox((0, 0), face, font=fonts[2])
          p.rounded_rectangle((10, 11, 28 + box[2], 45), radius=6, fill="#213833")
          p.text((19, 13), face, font=fonts[2], fill="#FFDB7F")
        canvas = Image.new("RGB", (width, height + 144), "#142829")
        canvas.paste(photo, (0, 52))
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 7), title, fill="#F3F6EC", font=fonts[0])
        draw.text(
          (width - 15, 14),
          f"{i / fps:.2f} 秒  ·  {hits} 拍  ·  {cross} 过网",
          fill="#DAE3D8",
          font=fonts[1],
          anchor="rt",
        )
        j = index.get(pose.tobytes())
        y = height + 57
        if j is not None:
          matched += 1
          times.append(float(a["t"][j]))
          theta = np.degrees(
            np.angle(np.exp(1j * (a["yaw_rad"][j, role] - role * np.pi)))
          )
          speed = np.linalg.norm(a["pelvis_vxy"][j, role])
          left, right = a["contact"][j, role]
          support = (
            "双脚承重"
            if left and right
            else "左脚支撑"
            if left
            else "右脚支撑"
            if right
            else "双脚无载荷"
          )
          msg = f"相对球网偏转 {theta:+.0f}°     实测速度 {speed:.2f} m/s     {support}"
        else:
          msg = "发球准备"
        draw.text((15, y), msg, font=fonts[1], fill="#F2CE7E")
        draw.text(
          (15, y + 40),
          f"地面箭头指骨盆朝向   ·   本分确认跑步 {expected['duel_legs'][SIDES[role]]['gait']['observed_running_bouts']} 段",
          font=fonts[2],
          fill="#BDCEC7",
        )
        stream.send(np.asarray(canvas).tobytes())
  finally:
    stream.close()
  assert matched >= (len(frames[::2]) - 7), (matched, len(frames[::2]))
  assert all(b > a for a, b in zip(times, times[1:], strict=False))
  assert hits == expected["hits"]
  return dict(
    frames=len(frames[::2]), pose_matched_frames=matched, last_observed_hits=hits
  )


def video_row(row, title, role, turn, running, path, offense, receive):
  seed = row["seed"]
  s = seed % 2
  d = seed // 2 % 2
  captured = {}
  orig_arrays = LegRecorder.arrays
  orig_observe = LegRecorder.observe

  def arrays(rec):
    result = orig_arrays(rec)
    captured["leg"] = result
    return result

  def observe(rec, data, elapsed, save_pose=False):
    return orig_observe(rec, data, elapsed, save_pose=True)

  def write(court, frames, destination, profiles, strokes):
    captured["clip"] = render_clip(court, frames, path, role, title, captured, row)

  with (
    patch.object(native_duel, "write_video", write),
    patch.object(LegRecorder, "arrays", arrays),
    patch.object(LegRecorder, "observe", observe),
  ):
    replay = native_duel.episode(
      (seed, "audit", offense, 8.0, 1, path),
      server_and_score=(s, [d, d]),
      reception=Reception(receive, seed, keep_service_return=True),
      turning=turn,
      running_gait=running,
    )
  assert (
    replay["initial_serve"] == row["initial_serve"]
    and replay["winner"] == row["winner"]
    and replay["returns"] == row["returns"]
    and replay["seconds"] == row["seconds"]
  )
  np.testing.assert_allclose(
    [h["position"] for h in replay["strokes"]],
    [h["position"] for h in row["strokes"]],
    rtol=0,
    atol=1e-8,
  )
  return captured["clip"]


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--baseline", type=Path, required=True)
  p.add_argument("--candidate", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--policy", type=Path)
  p.add_argument("--gait", type=Path)
  p.add_argument("--video", action="store_true")
  p.add_argument(
    "--tactics", type=Path, default=Path("../rally_results/native_duel/state.npz")
  )
  p.add_argument(
    "--reception",
    type=Path,
    default=Path("../rally_results/native_duel_reception/reception.npz"),
  )
  args = p.parse_args()
  old = read_rows(args.baseline)
  new = read_rows(args.candidate)
  assert old.keys() == new.keys()
  seed, side = pick_pair(old, new)
  args.out.mkdir(parents=True, exist_ok=True)
  base = old[seed]
  candidate = new[seed]
  report = dict(
    seeds=sorted(old),
    selection="Prefer a pair without a fall and a return that physically crosses the net from shot three onward by the displayed player. Then prioritize verified running, an impact at least 30 degrees away from square to the net with over 10 degrees of upright peak yaw gain, and the largest upright yaw gain. This example is selected for visualization only.",
    upright_definition="Pelvis lean ≤30° and height ≥0.55 m; exclude the final 0.25 s before a recorded fall. Peak speed measured on the free joint in world x/y.",
    running_thresholds=THRESHOLDS,
    baseline=summary(list(old.values())),
    candidate=summary(list(new.values())),
    winner_changes=sum(old[s]["winner"] != new[s]["winner"] for s in old),
    selected_seed=seed,
    tracked_side=SIDES[side],
  )
  report["selected"] = {
    name: dict(
      seconds=row["seconds"],
      hits=row["hits"],
      returns=row["returns"],
      winner=row["winner"],
      gait=row["duel_legs"][SIDES[side]]["gait"],
      tracked_contacts_after_second=contact_heading(row, side),
    )
    for name, row in [("baseline", base), ("candidate", candidate)]
  }
  (args.out / "gait_comparison.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  if not args.video:
    return
  with np.load(args.tactics) as f:
    actors = f["actors"]
  with np.load(args.reception) as f:
    rx = f["actors"]
  turn = CourtTurnPolicy.load(args.policy) if args.policy else None
  gait = RunningGait.load(args.gait) if args.gait else None
  with tempfile.TemporaryDirectory(prefix="g1_turn_video_") as tmp:
    folder = Path(tmp)
    labels = ["原控制", "新控制"]
    clips = []
    person = "近侧 · 林丹风格" if side == 0 else "远侧 · 李宗伟风格"
    for i, row in enumerate((base, candidate)):
      path = folder / f"{i}.mp4"
      clips.append(
        video_row(
          row,
          f"{labels[i]}   {person}",
          side,
          turn if i else None,
          gait if i else None,
          path,
          actors,
          rx,
        )
      )
    n = max(c["frames"] for c in clips)
    filters = []
    for i, c in enumerate(clips):
      missing = n - c["frames"]
      f = f"[{i}:v]tpad=stop_mode=clone:stop={missing},setsar=1"
      if missing:
        text = folder / f"end_{i}.txt"
        text.write_text("本分已结束")
        f += f",drawbox=x=198:y=185:w=360:h=64:color=0x142829@0.86:t=fill:enable='gte(n,{c['frames']})',drawtext=fontfile=/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc:textfile={text}:fontcolor=white:fontsize=30:x=(w-tw)/2:y=200:enable='gte(n,{c['frames']})'"
      filters.append(f + f"[v{i}]")
    filters.append(
      "[v0][v1]hstack,drawbox=x=754:y=0:w=4:h=ih:color=0x63817A:t=fill[out]"
    )
    video = args.out / "same_serve_turning.mp4"
    subprocess.run(
      [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(folder / "0.mp4"),
        "-i",
        str(folder / "1.mp4"),
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[out]",
        "-an",
        "-frames:v",
        str(n),
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
      ],
      check=True,
    )
    subprocess.run(
      ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"],
      check=True,
    )
    report["video_frame_verification"] = dict(clips=clips, frame_count=n, fps=25)
    (args.out / "gait_comparison.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
  main()
