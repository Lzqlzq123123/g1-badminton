"""Render measured same-feed wrist ablations, using the original WristCourt geometry."""

import argparse
import json
from collections import deque
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.badminton.wrist_placement import WristCourt

W, H = 480, 328
KEYS = ("old", "short_right", "deep_left")
TITLES = ("原腕指令", "近右落点", "深左落点")
ACCENTS = ((157, 182, 193), (122, 218, 208), (244, 176, 91))
BG = (17, 30, 40)
FG = (241, 245, 244)
SUB = (172, 191, 198)
WRIST = (82, 234, 224)
NORMAL = (255, 126, 104)
BALL = (255, 215, 99)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CANVAS = (W * 3, 776)


def render_sequence(model, states, record, renderer, cam, opt):
  side = record["side"]
  hand = "right" if side == "far" else "left"
  sign = 1 if side == "near" else -1
  wrist = model.body(f"{side}/{hand}_wrist_yaw_link").id
  face = model.geom(f"{side}/strings").id
  cork = model.geom("shuttle/cork").id
  data = mujoco.MjData(model)
  frames = []
  paths = []
  wrist_history = deque(maxlen=7)
  for q in states:
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam, scene_option=opt)
    left, right = renderer.scene.camera
    origin = (left.pos + right.pos) / 2
    forward = left.forward.copy()
    up = left.up.copy()
    across = np.cross(forward, up)
    fac = (H / 2) / np.tan(np.deg2rad(model.vis.global_.fovy / 2))

    def project(point, origin=origin, forward=forward, up=up, across=across, fac=fac):
      r = point - origin
      z = float(forward @ r)
      if z < 0.05:
        return None
      return (
        round(W / 2 + fac * float(across @ r) / z),
        round(H / 2 - fac * float(up @ r) / z),
      )

    img = Image.fromarray(renderer.render())
    d = ImageDraw.Draw(img)
    x = project(data.xpos[wrist])
    wrist_history.append(x)
    if len(wrist_history) > 1:
      d.line(list(wrist_history), fill=WRIST, width=3)
    d.ellipse((x[0] - 4, x[1] - 4, x[0] + 4, x[1] + 4), outline=WRIST, width=3)
    p = data.geom_xpos[face]
    normal = data.geom_xmat[face].reshape(3, 3)[:, 2].copy()
    if sign * normal[0] < 0:
      normal *= -1
    a, b = project(p), project(p + 0.24 * normal)
    if a and b:
      d.line([a, b], fill=NORMAL, width=3)
      dr = np.asarray(a) - b
      length = np.linalg.norm(dr)
      if length > 4:
        dr = dr / length
        sidevec = np.array([-dr[1], dr[0]])
        d.polygon(
          [
            b,
            tuple(np.asarray(b) + dr * 9 + sidevec * 4),
            tuple(np.asarray(b) + dr * 9 - sidevec * 4),
          ],
          fill=NORMAL,
        )
    raw = data.geom_xpos[cork]
    xy = project(raw)
    if xy and -5 < xy[0] < W + 5 and -5 < xy[1] < H + 5:
      d.ellipse((xy[0] - 6, xy[1] - 6, xy[0] + 6, xy[1] + 6), outline=BALL, width=2)
    frames.append(img)
    paths.append((sign * raw[:2]).copy())
  return frames, np.asarray(paths)


class ContactCourt(WristCourt):
  def setup(self, seed, record=False):
    prepared = super().setup(seed, record)
    env = prepared[0]
    advance = env.step
    self.first_hit_q = None

    def capture_step(ctrl):
      before = len(env.strokes)
      advance(ctrl)
      if before == 0 and env.strokes and self.first_hit_q is None:
        self.first_hit_q = env.data.qpos.copy()

    env.step = capture_step
    return prepared


def compare(source, out):
  records = json.loads(source.with_suffix(".json").read_text())
  with np.load(source.with_suffix(".npz"), allow_pickle=False) as arr:
    qs = [arr[k] for k in KEYS]
  rr = [records[k] for k in KEYS]
  original = rr[0]
  if not all(
    r["initial_shuttle"] == original["initial_shuttle"]
    and r["seed"] == original["seed"]
    and r["side"] == original["side"]
    and r["legal"]
    for r in rr
  ):
    raise ValueError("Unmatched initial shuttle, hitter or legal floor result")
  if not all(np.array_equal(q[0], qs[0][0]) for q in qs):
    raise ValueError("Different starting state")
  lab = ContactCourt(3)
  try:
    m = lab.m
    m.vis.global_.offwidth = max(W, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(H, m.vis.global_.offheight)
    if m.nq != qs[0].shape[1]:
      raise ValueError("State/model mismatch")
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    middle = np.mean([r["stroke"]["position"] for r in rr], axis=0)
    cam.lookat[:] = [middle[0] + 0.15, middle[1] + 0.04, 1.25]
    cam.azimuth, cam.elevation, cam.distance = -61, -6, 1.92
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
    opt.geomgroup[3:] = 0
    with mujoco.Renderer(m, height=H, width=W) as renderer:
      native = [
        render_sequence(m, q, r, renderer, cam, opt)
        for q, r in zip(qs, rr, strict=True)
      ]
      exact = []
      for r in rr:
        replay, _ = lab.capture(r["seed"], np.array(r["action"]), r["target"])
        if (
          replay["stroke"]["time"] != r["stroke"]["time"]
          or not np.allclose(replay["landing"], r["landing"], rtol=0, atol=1e-8)
          or not np.allclose(replay["face_normal"], r["face_normal"], rtol=0, atol=1e-8)
        ):
          raise ValueError(
            "Physical replay does not reproduce saved contact, face, and landing"
          )
        overlay = render_sequence(m, [lab.first_hit_q], r, renderer, cam, opt)[0][0]
        exact.append(overlay)
  finally:
    lab.planner.pool.close()
  fs = {n: ImageFont.truetype(FONT, n, index=2) for n in (15, 17, 19, 21, 26, 31, 36)}

  def text(d, pos, s, size=19, color=FG):
    d.text(pos, s, font=fs[size], fill=color, stroke_width=0)

  def make(times, mode, landing=False):
    im = Image.new("RGB", CANVAS, BG)
    d = ImageDraw.Draw(im)
    text(d, (21, 9), "同一来球，三种腕部控制", 36)
    text(
      d,
      (23, 58),
      "李宗伟角色 G1 · 右手     仅调整腕部三个电机，其他关节指令相同",
      21,
      SUB,
    )
    text(d, (950, 16), mode, 26)
    text(d, (950, 59), "青色  手腕     红色  拍面法向     黄色  羽毛球", 17, SUB)
    for k, (r, (seq, path), t) in enumerate(zip(rr, native, times, strict=True)):
      dx = W * k
      accent = ACCENTS[k]
      idx = int(np.clip(round(t / 0.02), 0, len(seq) - 1))
      contact = r["stroke"]["time"]
      x0 = dx + 17
      d.rectangle((dx + 5, 104, dx + W - 5, 107), fill=accent)
      text(d, (x0, 115), TITLES[k], 26, accent)
      text(d, (dx + 262, 121), f"首次触拍 {contact:.4f} 秒", 17, SUB)
      im.paste(
        exact[k] if landing or abs(t - contact) < 0.0041 else seq[idx], (dx, 161)
      )
      d = ImageDraw.Draw(im)
      text(
        d,
        (x0, 501),
        f"触拍仰角 {r['face_elevation_deg']:.1f}°　偏航 {r['face_yaw_deg']:+.1f}°",
        21,
      )
      # The experiment's local coordinates are longitudinal depth and signed
      # lateral position; positive lateral appears on the right of this map.
      mx = dx + 26
      my = 551
      ww = 140
      hh = 174

      def overhead(point, mx=mx, my=my, ww=ww, hh=hh):
        depth, lat = point
        return (mx + ww * (0.5 + lat / 5.18), my + hh * (1 - depth / 6.7))

      d.rectangle(
        (mx, my, mx + ww, my + hh), fill=(24, 68, 68), outline=(201, 219, 214), width=2
      )
      for dep in (1.98, 5.94):
        y = overhead((dep, 0))[1]
        d.line((mx, y, mx + ww, y), fill=(96, 132, 130), width=1)
      d.line(
        (mx + ww / 2, my, mx + ww / 2, my + hh * 0.705), fill=(96, 132, 130), width=1
      )
      d.line((mx, my + hh, mx + ww, my + hh), fill=(236, 243, 239), width=4)
      text(d, (mx + 49, my + hh + 3), "球网", 15, SUB)
      cutting = idx if not landing else len(path) - 1
      tr = [
        overhead(p)
        for p in path[int(np.ceil(contact / 0.02)) : cutting + 1]
        if 0 <= p[0] <= 6.7 and abs(p[1]) <= 2.59
      ]
      if len(tr) > 1:
        d.line(tr, fill=accent, width=3)
      if tr:
        a, b = tr[-1]
        d.ellipse((a - 3, b - 3, a + 3, b + 3), fill=accent)
      if k and (landing or t >= contact):
        a, b = overhead(r["target"])
        d.line((a - 5, b, a + 5, b), fill=FG, width=1)
        d.line((a, b - 5, a, b + 5), fill=FG, width=1)
      finished = landing or idx == len(seq) - 1
      if finished:
        a, b = overhead(r["landing"])
        d.ellipse((a - 6, b - 6, a + 6, b + 6), fill=accent, outline=FG, width=2)
      hx = dx + 187
      text(d, (hx, my + 4), "对场实际落点  /  米", 17, SUB)
      depth, lat = r["landing"]
      text(
        d,
        (hx, my + 37),
        f"({depth:.2f}, {lat:+.2f})" if finished else "飞行中",
        31,
        accent,
      )
      text(
        d,
        (hx, my + 90),
        f"过网净空  {100 * r['crossings'][0]['cork_clearance_m']:.1f} cm",
        19,
      )
      text(d, (hx, my + 132), "深度，从网量起 · 横向向右为正", 15, SUB)
      if k:
        d.line((dx, 111, dx, 760), fill=(60, 81, 89), width=1)
    return im

  h = np.array([r["stroke"]["time"] for r in rr])
  # The cover uses the replayed first physical contact, with its full landing trace.
  cover = make(h, "触拍近景 · 落点俯视", True)
  out.parent.mkdir(parents=True, exist_ok=True)
  cover.save(out.with_suffix(".jpg"), quality=95)
  stream = imageio_ffmpeg.write_frames(
    str(out),
    CANVAS,
    fps=25,
    codec="libx264",
    quality=8,
    macro_block_size=1,
    output_params=["-movflags", "+faststart"],
  )
  stream.send(None)

  def emit(im, n=1):
    pix = np.asarray(im).tobytes()
    for _ in range(n):
      stream.send(pix)

  try:
    for t in np.arange(0, max(len(q) * 0.02 for q in qs) + 0.16, 0.04):
      emit(make([t] * 3, "实速  1× · 同时开球"))
    for dt in np.arange(-0.26, 0.29, 0.008):
      emit(make(h + dt, "慢放  0.2× · 按触拍对齐"))
    emit(cover, 55)
  finally:
    stream.close()
  return dict(
    seed=original["seed"],
    used=list(KEYS),
    landing_depth_lateral_m=[r["landing"] for r in rr],
    source_capture_hz=50,
    exact_contact_s=h.tolist(),
    contact_frame_verified_by_independent_native_replay=True,
    checks="Replayed hit times identical, landings and impact normals within 1e-8; cover uses actual 2 kHz hit state.",
  )


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("source", type=Path)
  ap.add_argument("out", type=Path)
  args = ap.parse_args()
  audit = compare(args.source, args.out)
  args.out.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n")
  print(audit)
