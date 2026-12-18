"""Compare simultaneous, native G1 leg traces from two matched badminton feeds."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.curved_net import curved_model, select_net
from supermimic.badminton.leg_measurement import SIDES, contact_stances, summarize
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH

W, H, PAGE_H = 600, 354, 742
FPS = 25
BG = (21, 32, 40)
FG = (238, 243, 243)
MUTED = (177, 195, 198)
LOAD, AIR = (128, 239, 179), (255, 168, 85)
ROLE = ((112, 216, 242), (252, 199, 107))
NAMES = ("林丹", "李宗伟")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


@lru_cache
def font(size):
  return ImageFont.truetype(FONT, size, index=2)


def label(draw, x, y, message, size=18, color=FG):
  draw.text((x, y), message, font=font(size), fill=color)


def read_run(path):
  report = json.loads(path.read_text())
  trace = path.with_suffix(".legs.npz")
  if not trace.exists():
    trace = Path(report["leg_trace_file"])
  with np.load(trace, allow_pickle=False) as z:
    a = dict(z)
  if bool(a["geometric_only"]):
    raise ValueError("Use native support-force recordings for a measured comparison")
  stances = contact_stances(a, report["strokes"])
  return dict(path=path, trace=trace, r=report, a=a, stances=stances)


def nearest(ts, t):
  j = int(np.clip(np.searchsorted(ts, t), 0, len(ts) - 1))
  if j and t - ts[j - 1] < ts[j] - t:
    j -= 1
  return j


def ground_map(draw, x, y, a, i):
  # Equal scale on both axes. One image pixel length always represents the
  # same horizontal distance for either player and either controller.
  scale = 20
  cx, cy = x + 148, y + 63

  def point(xy):
    return (cx + xy[0] * scale, cy - xy[1] * scale)

  draw.rectangle(
    [point((-HALF_LENGTH, HALF_WIDTH)), point((HALF_LENGTH, -HALF_WIDTH))],
    fill=(33, 70, 69),
    outline=MUTED,
    width=1,
  )
  for gx in np.arange(-6.5, 6.6, 0.5):
    color = (124, 151, 147) if gx % 1 == 0 else (67, 102, 99)
    draw.line(
      (point((gx, HALF_WIDTH)), point((gx, -HALF_WIDTH))),
      fill=color,
      width=2 if gx == 0 else 1,
    )
  for gy in np.arange(-2.5, 2.6, 0.5):
    draw.line(
      (point((-HALF_LENGTH, gy)), point((HALF_LENGTH, gy))), fill=(74, 102, 100)
    )
  for s in range(2):
    v = a["pelvis"][: i + 1 : 5, s, :2]
    points = [point(xy) for xy in v]
    current = point(a["pelvis"][i, s, :2])
    if points:
      draw.line([*points, current], fill=ROLE[s], width=3)
    px, py = current
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=ROLE[s], outline=FG)
  label(draw, x + 18, y + 117, "骨盆轨迹　每小格 0.5 米", 15, MUTED)


def sim_picture(model, renderer, data, opt, camera, ids, a, index, t, side):
  data.qpos[:] = a["qpos_50hz"][index]
  mujoco.mj_forward(model, data)
  renderer.update_scene(data, camera=camera, scene_option=opt)
  left, right = renderer.scene.camera
  origin = (left.pos + right.pos) * 0.5
  forward, up = left.forward.copy(), left.up.copy()
  across = np.cross(forward, up)
  focal = H * 0.5 / np.tan(np.deg2rad(model.vis.global_.fovy * 0.5))

  def project(point):
    offset = np.asarray(point) - origin
    depth = forward @ offset
    if depth <= 0.04:
      return None
    return (
      round(W * 0.5 + focal * (across @ offset) / depth),
      round(H * 0.5 - focal * (up @ offset) / depth),
    )

  pic = Image.fromarray(renderer.render())
  dr = ImageDraw.Draw(pic, "RGBA")
  i = nearest(a["t"], t)
  for s in [0, 1] if side is None else [side]:
    pelvis = a["pelvis"][i, s]
    # Physically anchored distance ruler, next to the actual feet. Fixed 0.5 m
    # tick separation. Keep the rule on the visible-camera side of the shoes.
    y0 = pelvis[1] - 0.44
    x0 = np.floor(pelvis[0]) - (0.5 if side is not None else 0)
    ticks = np.arange(x0, x0 + 1.51, 0.5)
    ends = [project([x, y0, 0.012]) for x in ticks]
    if all(z is not None for z in ends):
      dr.line(ends, fill=(234, 244, 230, 205), width=2)
      for x in ticks:
        dr.line(
          (project([x, y0 - 0.055, 0.012]), project([x, y0 + 0.055, 0.012])),
          fill=(243, 248, 241, 225),
          width=2,
        )
    for f in range(2):
      p = project(data.xpos[ids[s, f]])
      if p is None:
        continue
      xx, yy = p
      color = LOAD if a["contact"][i, s, f] else AIR
      rad = 4 if side is None else 6
      dr.ellipse(
        (xx - rad, yy - rad, xx + rad, yy + rad),
        outline=(*color, 255),
        width=2 if side is None else 3,
      )
      if side is not None:
        dr.text(
          (xx + (7 if f == 0 else -18), yy - 15),
          ("左", "右")[f],
          fill=(*color, 255),
          font=font(15),
          stroke_width=1,
          stroke_fill=(14, 29, 36, 230),
        )
  ball = project(data.geom_xpos[model.geom("shuttle/cork").id])
  if ball and 2 <= ball[0] < W - 2 and 2 <= ball[1] < H - 2:
    x, y = ball
    dr.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255, 216, 94, 255), width=2)
  return pic


def compact(report):
  return {
    side: {
      k: v[k]
      for k in (
        "footsteps",
        "same_foot_step_m",
        "swing_sole_clearance_m",
        "court_coverage",
        "fall_observed",
        "support_slip",
      )
    }
    for side, v in report["sides"].items()
  }


def write_comparison(src, dst, out, titles, start=0.0, wide_s=4.0):
  runs = [read_run(p) for p in (src, dst)]
  r0, r1 = [r["r"] for r in runs]
  if r0["seed"] != r1["seed"] or r0["initial_serve"] != r1["initial_serve"]:
    raise ValueError("Seed / initial shuttle state / receiver mismatch")
  common = min(float(r["a"]["qpos_times_s"][-1]) for r in runs)
  if start >= common or wide_s <= 0:
    raise ValueError("No common-time frames for the requested interval")
  windows = [(None, start, min(common, start + wide_s), 1.0)]
  # Use each role's first complete swing from either controller, in real time.
  # Both columns always show exactly the same simulation time and camera.
  for s, side in enumerate(SIDES):
    first = []
    for r in runs:
      ss = r["r"]["leg_measurement"]["sides"][side]
      first.extend(
        e["toeoff_s"]
        for e in ss["complete_swings"]
        if e["kind"] == "step" and start <= e["toeoff_s"] and e["landing_s"] <= common
      )
    lo = max(start, min(first, default=start + 0.35) - 0.22)
    lo = max(start, min(lo, common - 1.55))
    windows.append((s, lo, min(common, lo + 1.55), 0.4))
  profile = r0.get("net_profile", "flat")
  if profile != r1.get("net_profile", "flat"):
    raise ValueError("Compared runs use different nets")
  with select_net(profile):
    model = CooperativeCourt(hands=("left", "right")).model
  if curved_model(model) != (profile == "bwf"):
    raise ValueError("Replay net differs from the measured match")
  for r in runs:
    if r["a"]["qpos_50hz"].shape[1] != model.nq:
      raise ValueError("State width / visual model mismatch")
  model.vis.global_.offwidth = max(W, model.vis.global_.offwidth)
  model.vis.global_.offheight = max(H, model.vis.global_.offheight)
  data = mujoco.MjData(model)
  opt = mujoco.MjvOption()
  opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
  opt.geomgroup[3:] = 0
  ids = np.array(
    [
      [model.body(f"{side}/{foot}_ankle_roll_link").id for foot in ("left", "right")]
      for side in SIDES
    ]
  )
  out.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio_ffmpeg.write_frames(
    str(out),
    (2 * W, PAGE_H),
    fps=FPS,
    codec="libx264",
    pix_fmt_out="yuv420p",
    quality=8,
    macro_block_size=1,
  )
  writer.send(None)
  common_summary = [summarize(r["a"], until=common) for r in runs]

  def panel(k, trace_idx, t, camera, focus, stage):
    r = runs[k]
    a = r["a"]
    pic = sim_picture(model, renderer, data, opt, camera, ids, a, trace_idx, t, focus)
    img = Image.new("RGB", (W, PAGE_H), BG)
    draw = ImageDraw.Draw(img)
    label(draw, 14, 8, titles[k], 28)
    label(draw, 14, 53, stage, 18, MUTED)
    label(draw, W - 295, 55, f"同球 #{r['r']['seed']}", 16, MUTED)
    label(draw, W - 143, 55, f"开球后 {t:05.2f} s", 17)
    img.paste(pic, (0, 88))
    draw = ImageDraw.Draw(img)
    i = nearest(a["t"], t)
    for s, side in enumerate(SIDES):
      events = r["r"]["leg_measurement"]["sides"][side]["complete_swings"]
      steps = [e for e in events if e["kind"] == "step" and e["landing_s"] <= t + 1e-9]
      recent = steps[-1] if steps else None
      short = "—" if recent is None else f"{recent['step_m'] * 100:.0f} cm"
      clearance = (
        "—" if recent is None else f"{recent['peak_clearance_m'] * 100:.1f} cm"
      )
      y = 450 + s * 38
      label(draw, 15, y, NAMES[s], 20, ROLE[s])
      label(draw, 102, y, f"{len(steps)} 步　最近一步 {short}　抬脚 {clearance}", 19)
    ground_map(draw, 0, 521, a, i)
    for s in range(2):
      angles = a["flex_deg"][i, s]
      label(
        draw,
        300,
        531 + 49 * s,
        f"{NAMES[s]}　左膝 {angles[0, 1]:.0f}°　右膝 {angles[1, 1]:.0f}°",
        18,
        ROLE[s],
      )
      label(
        draw,
        300,
        556 + 49 * s,
        f"　　　　左髋 {angles[0, 0]:.0f}°　右髋 {angles[1, 0]:.0f}°",
        16,
        MUTED,
      )
    label(draw, 14, 665, "踝标记", 16, MUTED)
    label(draw, 82, 665, "绿色支撑", 16, LOAD)
    label(draw, 172, 665, "橙色摆动", 16, AIR)
    label(draw, 264, 665, "地面短刻度相距 0.5 米", 16, MUTED)
    measured = [row for row in r["stances"] if row["contact_s"] <= t + 1e-9]
    if measured:
      v = measured[-1]
      who = NAMES[SIDES.index(v["side"])]
      label(
        draw,
        14,
        703,
        f"第{v['stroke']}拍 {who}　踝距 {v['ankle_separation_xy_m'] * 100:.0f} cm　持拍侧 / 对侧膝 {v['racket_side_knee_flexion_deg']:.0f}° / {v['opposite_knee_flexion_deg']:.0f}°",
        17,
        FG,
      )
    else:
      label(draw, 14, 703, "待首次触拍后显示击球站距及双膝角度", 16, MUTED)
    return img

  frames = 0
  cover = None
  try:
    with mujoco.Renderer(model, height=H, width=W) as renderer:
      for focus, lo, hi, rate in windows:
        name = (
          "双机侧视 · 原速 1×" if focus is None else f"{NAMES[focus]}下肢 · 慢镜 0.4×"
        )
        last = None
        cached = None
        for t in np.arange(lo, hi + 1e-9, rate / FPS):
          ix = [nearest(r["a"]["qpos_times_s"], t) for r in runs]
          key = tuple(ix)
          if key != last:
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            cohort = np.concatenate(
              [r["a"]["pelvis"][nearest(r["a"]["t"], t)] for r in runs]
            )
            if focus is None:
              p = cohort.mean(axis=0)
              # Same projected scale on both panels, includes both players' feet.
              cam.lookat[:] = [p[0], p[1], 0.75]
              extent = float(np.ptp(cohort[:, 0]))
              cam.azimuth, cam.elevation, cam.distance = (
                90,
                -13,
                max(6.4, (extent + 1.6) / 1.25),
              )
            else:
              poses = cohort[[focus, 2 + focus]]
              p = poses.mean(axis=0)
              cam.lookat[:] = [p[0], p[1], 0.58]
              span = float(np.linalg.norm(poses[0, :2] - poses[1, :2]))
              cam.azimuth, cam.elevation, cam.distance = 67, -11, max(2.15, 1.15 + span)
            canvas = Image.new("RGB", (2 * W, PAGE_H), BG)
            for k in range(2):
              canvas.paste(panel(k, ix[k], float(t), cam, focus, name), (k * W, 0))
            dr = ImageDraw.Draw(canvas)
            dr.line((W, 0, W, PAGE_H), fill=(86, 112, 118), width=2)
            cached = np.asarray(canvas)
            last = key
            if focus == 0 and cover is None and t >= lo + 0.64 * (hi - lo):
              cover = canvas.copy()
          writer.send(cached.tobytes())
          frames += 1
  finally:
    writer.close()
  if cover is not None:
    cover.save(out.with_suffix(".jpg"), quality=93)
  meta = dict(
    seed=r0["seed"],
    initial_serve=r0["initial_serve"],
    net_profile=profile,
    common_duration_s=common,
    fps=FPS,
    frames=frames,
    video_duration_s=frames / FPS,
    traces=[str(r["trace"].resolve()) for r in runs],
    matches=[
      dict(
        path=str(r["path"].resolve()),
        hits=r["r"]["hits"],
        returns=r["r"]["returns"],
        end=r["r"]["reason"],
        seconds=r["r"]["seconds"],
      )
      for r in runs
    ],
    full=[compact(r["r"]["leg_measurement"]) for r in runs],
    during_shared_time=[compact(r) for r in common_summary],
    racket_contact_stances=[r["stances"] for r in runs],
    racket_contact_stances_shared=[
      [h for h in r["stances"] if h["contact_s"] <= common] for r in runs
    ],
    shown=[
      dict(
        focus="both" if f is None else SIDES[f], start_s=lo, end_s=hi, replay_rate=rate
      )
      for f, lo, hi, rate in windows
    ],
  )
  out.with_suffix(".json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
  )
  return meta


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("baseline", type=Path)
  p.add_argument("candidate", type=Path)
  p.add_argument("out", type=Path)
  p.add_argument("--titles", nargs=2, default=["原步法", "新步法"])
  p.add_argument("--start", type=float, default=0.0)
  p.add_argument("--wide-seconds", type=float, default=4.0)
  p.add_argument("--selection", help="Record how this illustrative seed was selected")
  a = p.parse_args()
  meta = write_comparison(
    a.baseline, a.candidate, a.out, a.titles, a.start, a.wide_seconds
  )
  if a.selection:
    meta["selection"] = a.selection
    a.out.with_suffix(".json").write_text(
      json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
  print(a.out, meta["frames"], meta["matches"])


if __name__ == "__main__":
  main()
