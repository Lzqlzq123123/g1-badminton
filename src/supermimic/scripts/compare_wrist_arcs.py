"""Compare lower and lifted returns of one live feed to the same court target."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.scripts.compare_swing_closeup import (
  BG,
  FG,
  FONT,
  SUB,
  ContactCourt,
  H,
  W,
  render_sequence,
)

COLORS = ((120, 215, 208), (252, 179, 94))
SIZE = (1080, 872)


class ArcCourt(ContactCourt):
  def setup(self, seed, record=False):
    prepared = super().setup(seed, record)
    env, side = prepared[:2]
    advance = env.step
    self.flight = []
    self.release_velocity = None
    sensor = self.planner.contact[side]

    def measure(ctrl):
      was_touching = env.data.sensordata[sensor] > 0
      advance(ctrl)
      if env.strokes:
        self.flight.append(
          (float(env.data.time - env.start), *env.data.qpos[env.bq : env.bq + 3])
        )
        if (
          self.release_velocity is None
          and was_touching
          and env.data.sensordata[sensor] <= 0
        ):
          self.release_velocity = env.data.qvel[env.bv : env.bv + 3].copy()

    env.step = measure
    return prepared


def compare(source, out, seed):
  rows = json.loads(source.read_text())
  row = next(r for r in rows if r["flat"]["seed"] == seed)
  labels = ["flat", "lift"]
  raw = [row[k] for k in labels]
  if not (
    raw[0]["initial_shuttle"] == raw[1]["initial_shuttle"]
    and raw[0]["target"] == raw[1]["target"]
  ):
    raise ValueError("Different incoming state or target")
  side = raw[0]["side"]
  local = 1 if side == "near" else -1
  lab = ArcCourt(3)
  runs = []
  try:
    for candidate in raw:
      actual, saved = lab.capture(
        seed, np.asarray(candidate["action"]), candidate["target"], record=True
      )
      if not actual["legal"] or actual["stroke"]["time"] != candidate["stroke"]["time"]:
        raise ValueError("Replay failed")
      for key in ("landing", "face_normal", "wrist_at_contact_deg"):
        np.testing.assert_allclose(actual[key], candidate[key], atol=1e-8, rtol=0)
      np.testing.assert_allclose(
        actual["stroke"]["outgoing_velocity"],
        candidate["stroke"]["outgoing_velocity"],
        atol=1e-8,
        rtol=0,
      )
      if lab.release_velocity is None:
        raise ValueError("No release from the racket")
      runs.append(
        dict(
          frames=np.stack([x[0] for x in saved]),
          exact=lab.first_hit_q.copy(),
          flight=np.asarray(lab.flight),
          release=lab.release_velocity.copy(),
          measured=actual,
        )
      )
    if not np.array_equal(runs[0]["frames"][0], runs[1]["frames"][0]):
      raise ValueError("Different G1/shuttle state at start")
    model = lab.m
    model.vis.global_.offwidth = max(W, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(H, model.vis.global_.offheight)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    m = np.mean([s["stroke"]["position"] for s in raw], axis=0)
    cam.lookat[:] = [m[0] - 0.15 * local, m[1] + 0.04, 1.19]
    cam.azimuth, cam.elevation, cam.distance = (
      (-30 if side == "near" else -61),
      -6,
      1.6,
    )
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
    opt.geomgroup[3:] = 0
    with mujoco.Renderer(model, height=H, width=W) as rend:
      for r in runs:
        r["images"] = render_sequence(
          model, r["frames"], r["measured"], rend, cam, opt
        )[0]
        r["hit_frame"] = render_sequence(
          model, [r["exact"]], r["measured"], rend, cam, opt
        )[0][0]
  finally:
    lab.planner.pool.close()
  who = "林丹角色 G1 · 左手" if side == "near" else "李宗伟角色 G1 · 右手"
  fonts = {
    i: ImageFont.truetype(FONT, i, index=2) for i in (15, 17, 19, 21, 23, 28, 34)
  }
  target = raw[0]["target"]

  def title(draw, xy, msg, size, color=FG):
    draw.text(xy, msg, fill=color, font=fonts[size])

  def page(times, stage, final=False):
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    title(d, (22, 10), "同一目标，平推与上挑", 34)
    title(
      d,
      (23, 61),
      f"{who}    同一来球 · 目标距网 {target[0]:.2f} 米，横向 {target[1]:.2f} 米",
      21,
      SUB,
    )
    title(d, (770, 17), stage, 23)
    title(d, (770, 59), "青色手腕 · 红色拍面法向", 17, SUB)
    for k, (r, t) in enumerate(zip(runs, times, strict=True)):
      x = 540 * k
      accent = COLORS[k]
      info = r["measured"]
      hit = info["stroke"]["time"]
      seq = r["images"]
      idx = min(len(seq) - 1, max(0, round(t / 0.02)))
      d.rectangle((x + 6, 106, x + 534, 110), fill=accent)
      title(d, (x + 17, 115), ["平推 · 低弧线", "上挑 · 高弧线"][k], 28, accent)
      pic = r["hit_frame"] if final or abs(hit - t) <= 0.0041 else seq[idx]
      image.paste(pic.resize((540, 369), Image.Resampling.LANCZOS), (x, 161))
      d = ImageDraw.Draw(image)
      title(d, (x + 16, 538), f"触拍仰角  {info['face_elevation_deg']:.1f}°", 23)
      title(d, (x + 245, 538), f"离拍向上速度  {r['release'][2]:.2f} m/s", 21)
      path = r["flight"]
      highest = int(path[:, 3].argmax())
      high = path[highest, 3]
      x0 = x + 30
      y0 = 763
      ww = 476
      hh = 162
      z_max = max(3.1, max(float(z["flight"][:, 3].max()) for z in runs) + 0.15)

      def project(depth, z, x0=x0, y0=y0, ww=ww, hh=hh, z_max=z_max):
        return (x0 + (depth + 2.55) / 6.65 * ww, y0 - z / z_max * hh)

      # Each line is the actual cork trajectory since contact in one native replay.
      d.rectangle((x0, y0 - hh, x0 + ww, y0), fill=(24, 51, 60))
      for z in (1, 2, 3):
        start, end = project(-2.55, z), project(4.1, z)
        d.line([start, end], fill=(58, 81, 87), width=1)
        title(d, (x0 + 3, start[1] - 18), f"{z} m", 15, SUB)
      d.line([project(0, 0), project(0, 1.524)], fill=(190, 208, 203), width=2)
      nx, ny = project(0, 1.524)
      title(d, (nx - 14, ny + 2), "网", 15, SUB)
      i = len(path) if final else int(np.searchsorted(path[:, 0], t, side="right"))
      sub = path[:i:10]
      pts = [project(local * px, z) for _, px, _, z in sub]
      if len(pts) > 1:
        d.line(pts, fill=accent, width=3)
      if i and (final or i >= highest):
        xp, yp = project(local * path[highest, 1], high)
        d.ellipse((xp - 4, yp - 4, xp + 4, yp + 4), fill=accent)
      tx, ty = project(target[0], 0)
      d.line((tx - 5, ty, tx + 5, ty), fill=FG, width=2)
      d.line((tx, ty - 5, tx, ty + 5), fill=FG, width=2)
      if final or i >= len(path):
        px, py = project(info["landing"][0], 0)
        d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=accent)
      title(d, (x + 22, 782), f"实测最高点  {high:.2f} m", 23, accent)
      title(d, (x + 250, 782), f"落点误差  {info['error']:.2f} m", 23, accent)
      title(
        d,
        (x + 22, 828),
        f"实际落点（深度，横向） = ({info['landing'][0]:.2f}, {info['landing'][1]:+.2f}) m",
        17,
        SUB,
      )
      if k:
        d.line((x, 114, x, 860), fill=(59, 78, 85))
    return image

  h = np.array([r["measured"]["stroke"]["time"] for r in runs])
  end = max(float(r["flight"][-1, 0]) for r in runs)
  out.parent.mkdir(parents=True, exist_ok=True)
  cover = page(h, "触拍瞬间 · 实际飞行路径", True)
  cover.save(out.with_suffix(".jpg"), quality=94)
  writer = imageio_ffmpeg.write_frames(
    str(out),
    SIZE,
    fps=25,
    codec="libx264",
    macro_block_size=1,
    quality=8,
    output_params=["-movflags", "+faststart"],
  )
  writer.send(None)

  def write(pic, n=1):
    p = np.asarray(pic).tobytes()
    for _ in range(n):
      writer.send(p)

  try:
    for t in np.arange(0, end + 0.2, 0.04):
      write(page([t, t], "实速  1× · 同时开球"))
    for dt in np.arange(-0.23, 0.30, 0.008):
      write(page(h + dt, "慢放  0.2× · 触拍对齐"))
    write(cover, 55)
  finally:
    writer.close()
  output = dict(
    seed=seed,
    initial_shuttle=raw[0]["initial_shuttle"],
    target=target,
    selection="Prespecified representative seed 691203 from the ten reported matched-feed trials.",
    samples={},
  )
  for key, r in zip(labels, runs, strict=True):
    rec = r["measured"]
    output["samples"][key] = dict(
      hitter=side,
      legal=rec["legal"],
      face_elevation_deg=rec["face_elevation_deg"],
      hit_s=rec["stroke"]["time"],
      release_velocity_from_first_detached_native_step_mps=r["release"].tolist(),
      registered_outgoing_mps=rec["stroke"]["outgoing_velocity"],
      apex_m=float(r["flight"][:, 3].max()),
      registered_5ms_sampled_apex_m=rec["stroke"]["flight_apex_height_m"],
      landing=rec["landing"],
      error_m=rec["error"],
    )
  out.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n")
  return output


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--seed", type=int, default=691203)
  args = parser.parse_args()
  print(compare(args.source, args.output, args.seed))
