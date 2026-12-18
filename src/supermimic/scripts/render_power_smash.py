"""Render two synchronized cameras of a verified physical overhead strike."""

import argparse
from collections import deque
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from supermimic.badminton.attack_search import FrontStrike
from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.smash_rl import StrikeActor, attack_position
from supermimic.scripts.check_badminton_jump import trial


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--weights", type=Path, required=True)
  ap.add_argument("--side", choices=("near", "far"), required=True)
  ap.add_argument("--seed", type=int, required=True)
  args = ap.parse_args()
  torch.set_num_threads(1)
  ck = torch.load(args.weights / "smash.pt", weights_only=True)
  actor = StrikeActor()
  actor.load_state_dict(ck["actor"])
  world = CooperativeCourt(hands=("left", "right"))
  model = world.model
  side = ("near", "far").index(args.side)
  delta = attack_position(world, ck["net_distance"])
  agent = FrontStrike(world, side, actor, np.load(args.weights / "robust_actions.npy"))
  try:
    rec, frames = trial(
      world,
      agent,
      args.seed,
      0,
      True,
      feed_translation=delta * agent.frame * np.array([1, 0, 0]),
    )
  finally:
    agent.close()
  v = np.asarray(rec.get("outgoing", []))
  if not rec["valid_airborne_downward_return"] or np.linalg.norm(v) < 15 or v[2] > -1.5:
    raise ValueError("Requested episode did not produce a verified strong return")
  render_smash(
    model,
    frames,
    args.out,
    side,
    ck["net_distance"],
    v,
    rec["contact"]["sole_clearance"],
    rec["crossing"]["cork_bottom_above_tape_m"],
    include_slow_motion=True,
  )


def render_smash(
  model,
  frames,
  path,
  side,
  distance,
  velocity,
  sole_clearance,
  clearance,
  *,
  include_slow_motion=False,
  contacts=(),
):
  """Render synchronized 50 Hz match samples, including the entire live exchange."""
  v = np.asarray(velocity)
  data = mujoco.MjData(model)
  model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 960)
  model.vis.global_.offheight = max(int(model.vis.global_.offheight), 700)
  width, height = 1280, 720
  font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
  font = ImageFont.truetype(font_path, 20, index=2)
  heading = ImageFont.truetype(font_path, 30, index=2)
  wide, zoom = mujoco.MjvCamera(), mujoco.MjvCamera()
  for camera in (wide, zoom):
    mujoco.mjv_defaultCamera(camera)
  wide.azimuth, wide.elevation, wide.distance = 105, -15, 8.9
  wide.lookat[:] = [0, 0, 1.0]
  if distance > 3.0:
    wide.azimuth, wide.elevation, wide.distance = 98, -19, 13.0
  zoom.azimuth, zoom.elevation, zoom.distance = (113 if side else 70), -6, 3.0
  zoom.lookat[:] = [(2 * side - 1) * distance, 0.10, 1.06]
  opt = mujoco.MjvOption()
  opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
  opt.geomgroup[3:] = 0
  out = imageio_ffmpeg.write_frames(
    str(path),
    (width, height),
    fps=25 if include_slow_motion else 50,
    codec="libx264",
    quality=8,
    output_params=["-movflags", "+faststart"],
  )
  out.send(None)
  ray = model.geom("shuttle/cork").id

  def panel(renderer, camera, h, w, trail):
    renderer.update_scene(data, camera=camera, scene_option=opt)
    shot = Image.fromarray(renderer.render())
    eye = renderer.scene.camera
    origin = (eye[0].pos + eye[1].pos) * 0.5
    forward, up = eye[0].forward, eye[0].up
    loc = data.geom_xpos[ray] - origin
    dep = forward @ loc
    if dep > 0.05:
      focal = (h / 2) / np.tan(np.deg2rad(model.vis.global_.fovy / 2))
      px = int(w / 2 + focal * (np.cross(forward, up) @ loc) / dep)
      py = int(h / 2 - focal * (up @ loc) / dep)
      trail.append((px, py))
      paint = ImageDraw.Draw(shot)
      if len(trail) > 1:
        paint.line(list(trail), fill="#ffd258", width=2)
      paint.ellipse((px - 5, py - 5, px + 5, py + 5), outline="#ffe890", width=2)
    return shot

  segments = [("原速 1×", range(0, len(frames), 2 if include_slow_motion else 1))]
  if include_slow_motion:
    slow = [int(0.32 / 0.02) + i // 2 for i in range(round((1.19 - 0.32) * 100))]
    segments.append(("慢放 ×0.25", [i for i in slow if i < len(frames)]))
  lower = np.asarray(sole_clearance) * 100
  handed = ("左手", "右手")[side]
  try:
    with (
      mujoco.Renderer(model, height=490, width=730) as ra,
      mujoco.Renderer(model, height=490, width=510) as rb,
    ):
      for label, indexes in segments:
        ta, tb = deque(maxlen=4), deque(maxlen=4)
        for i in indexes:
          q, hits, cross = frames[i]
          data.qpos[:] = q
          mujoco.mj_forward(model, data)
          im = Image.new("RGB", (width, height), "#14232c")
          draw = ImageDraw.Draw(im)
          draw.text((16, 9), f"宇树 G1   {handed}跳杀", fill="white", font=heading)
          draw.text(
            (988, 19), f"{label}    仿真 {i * 0.02:.2f} s", fill="#fbd76b", font=font
          )
          im.paste(panel(ra, wide, 490, 730, ta), (14, 65))
          im.paste(panel(rb, zoom, 490, 510, tb), (756, 65))
          draw.text(
            (18, 562),
            f"{'双机对局' if contacts else '击球专项'}    触拍 {hits} 次    越网 {cross} 次",
            fill="#c9d9de",
            font=font,
          )
          draw.text((762, 562), "同一时刻 · 持拍侧近景", fill="#c9d9de", font=font)
          if hits:
            draw.text(
              (18, 603),
              f"首拍  |  左脚离地 {lower[0]:.1f} cm    右脚离地 {lower[1]:.1f} cm",
              fill="white",
              font=heading,
            )
            draw.text(
              (18, 656),
              f"离拍球速 {np.linalg.norm(v):.2f} m/s    垂直分量 {v[2]:.2f} m/s"
              + (
                f"    首拍越网净空 {clearance * 100:.1f} cm"
                if cross and clearance is not None
                else ""
              ),
              fill="#fbd76b",
              font=font,
            )
          else:
            draw.text(
              (18, 612),
              ("后场高球" if distance > 3.0 else "前场高球")
              + " · 从实际来球状态决定挥拍",
              font=heading,
              fill="white",
            )
          if contacts and 1 < hits <= len(contacts):
            label_info = contacts[hits - 1].get("video_caption", {}).get("zh", "")
            draw.text((762, 658), label_info, fill="#fbd76b", font=font)
          out.send(np.asarray(im))
  finally:
    out.close()


if __name__ == "__main__":
  main()
