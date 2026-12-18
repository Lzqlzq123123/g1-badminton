"""Render the states of an actual match with its measured contact counters."""

from collections import deque
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def set_camera(camera):
  camera.azimuth, camera.elevation, camera.distance = 102, -9, 7.3
  camera.lookat[:] = [0, 0, 1.06]


def write_video(court, frames, path, profiles=None, strokes=(), footwork_goals=()):
  width, height, fps = 960, 540, 25
  model = court.model
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
  model.vis.global_.offheight = max(model.vis.global_.offheight, height)
  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(camera)
  set_camera(camera)
  whole_court = getattr(court, "exchange", "") == "fullcourt"
  if whole_court:
    camera.azimuth, camera.elevation, camera.distance = 99, -19, 11.7
    camera.lookat[:] = [0, 0, 0.85]
  options = mujoco.MjvOption()
  options.sitegroup[:] = [0, 1, 0, 0, 0, 0]
  options.geomgroup[3:] = 0
  stream = imageio_ffmpeg.write_frames(
    str(path),
    (width, height),
    fps=fps,
    codec="libx264",
    macro_block_size=1,
    quality=7,
    output_params=["-movflags", "+faststart"],
  )
  trail = deque(maxlen=5)
  overhead_path = deque(maxlen=35)
  previous_hits = 0
  font = ImageFont.load_default(size=24)
  cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  label_font = (
    ImageFont.truetype(str(cjk), 18, index=2)
    if cjk.exists()
    else ImageFont.load_default(size=18)
  )
  families = {
    "lift": "挑球",
    "smash": "下压",
    "net": "网前球",
    "block": "挡球",
    "clear": "高远球",
    "drop": "吊球",
    "drive": "平抽",
  }
  lines = {"straight": "直线", "middle": "中路", "cross": "斜线"}
  caption_font = (
    ImageFont.truetype(str(cjk), 15, index=2)
    if cjk.exists()
    else ImageFont.load_default(size=15)
  )

  def overhead(x, y):
    sx, sy = (14.0, 15.8) if whole_court else (33, 47)
    return (int(np.clip(840 + sx * x, 746, 935)), int(np.clip(91 - sy * y, 50, 132)))

  stream.send(None)
  try:
    with mujoco.Renderer(model, height=height, width=width) as renderer:
      for i, (q, hits, returns) in enumerate(frames[::2]):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera, scene_option=options)
        view = renderer.scene.camera
        origin = (view[0].pos + view[1].pos) / 2
        forward, up = view[0].forward, view[0].up
        relative = data.geom("shuttle/cork").xpos - origin
        depth = forward @ relative
        focal = (height / 2) / np.tan(np.deg2rad(model.vis.global_.fovy / 2))
        x = int(width / 2 + focal * (np.cross(forward, up) @ relative) / depth)
        y = int(height / 2 - focal * (up @ relative) / depth)
        trail.append((x, y))
        image = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(image, "RGBA")
        if len(trail) > 1:
          draw.line(list(trail), fill=(255, 200, 78, 165), width=2)
        draw.ellipse(
          (x - 7, y - 7, x + 7, y + 7), outline=(255, 211, 105, 245), width=2
        )
        draw.rounded_rectangle((18, 16, 530, 61), radius=9, fill=(20, 36, 44, 220))
        draw.text(
          (31, 24),
          (
            f"G1    {i / fps:05.2f} s     Footwork"
            if footwork_goals
            else f"G1    {i / fps:05.2f} s     Contacts {hits}     Returns {returns}"
          ),
          font=font,
          fill="white",
        )
        gait_trace = getattr(court, "gait_trace", None)
        if gait_trace is not None:
          values = gait_trace[2 * i]
          draw.rounded_rectangle((18, 65, 436, 120), radius=7, fill=(20, 36, 44, 218))
          for side, (angle, speed) in enumerate(values):
            label = ["近方", "远方"][side] if cjk.exists() else ["Near", "Far"][side]
            message = (
              f"{label}   转角 {angle:+.0f}°     骨盆速度 {speed:.2f} m/s"
              if cjk.exists()
              else f"{label}   yaw {angle:+.0f}°    pelvis {speed:.2f} m/s"
            )
            draw.text(
              (29, 68 + 23 * side),
              message,
              font=caption_font,
              fill=(143, 220, 231) if side == 0 else (255, 183, 152),
            )
        if footwork_goals:
          draw.rounded_rectangle((733, 16, 945, 142), radius=8, fill=(16, 34, 40, 232))
          draw.text(
            (742, 20),
            "随机跑位 · 空圈为目标" if cjk.exists() else "Footwork targets",
            font=caption_font,
            fill="white",
          )
          draw.rectangle((744, 47, 936, 133), outline=(111, 163, 151), width=1)
          draw.line((840, 47, 840, 133), fill=(166, 193, 185), width=1)
          for side, goal, tint in zip(
            ("near", "far"),
            footwork_goals[2 * i],
            ((123, 217, 239), (255, 170, 132)),
            strict=True,
          ):
            px, py = overhead(*data.body(side + "/pelvis").xpos[:2])
            gx, gy = overhead(*goal)
            draw.ellipse((gx - 4, gy - 4, gx + 4, gy + 4), outline=tint, width=2)
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=tint)
        if profiles:
          if hits != previous_hits:
            overhead_path.clear()
            previous_hits = hits
          ball_x, ball_y = data.geom("shuttle/cork").xpos[:2]
          overhead_path.append(overhead(ball_x, ball_y))
          draw.rounded_rectangle((733, 16, 945, 142), radius=8, fill=(16, 34, 40, 232))
          draw.text(
            (744, 19),
            ("单打全场俯视" if whole_court else "击球区俯视")
            if cjk.exists()
            else "Overhead",
            font=caption_font,
            fill="white",
          )
          draw.rectangle((744, 47, 936, 133), outline=(111, 163, 151), width=1)
          draw.line((840, 47, 840, 133), fill=(166, 193, 185), width=1)
          yaw_labels = []
          for side, name, tint in (
            ("near", "林丹" if cjk.exists() else "Lin", (123, 217, 239)),
            ("far", "李宗伟" if cjk.exists() else "Lee", (255, 170, 132)),
          ):
            root = data.body(side + "/pelvis").xpos
            px, py = overhead(*root[:2])
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=tint)
            if getattr(court, "turning", None) is not None:
              direction = data.body(side + "/pelvis").xmat.reshape(3, 3)[:2, 0]
              direction = direction / max(np.linalg.norm(direction), 1e-6)
              fx, fy = overhead(*(root[:2] + 1.05 * direction))
              draw.line((px, py, fx, fy), fill=tint, width=3)
              yaw = np.arctan2(direction[1], direction[0]) - (
                0 if side == "near" else np.pi
              )
              yaw = np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw)))
              yaw_labels.append(f"{name} {yaw:+.0f}°")
            rel = root + [0, 0, -0.71] - origin
            depth_root = forward @ rel
            lx = int(width / 2 + focal * (np.cross(forward, up) @ rel) / depth_root)
            ly = int(height / 2 - focal * (up @ rel) / depth_root) + 5
            draw.text(
              (lx, ly),
              name,
              anchor="mt",
              font=caption_font,
              fill=tint,
              stroke_width=2,
              stroke_fill=(25, 43, 47),
            )
          if yaw_labels:
            draw.rounded_rectangle((18, 67, 362, 98), radius=7, fill=(20, 36, 44, 220))
            tag = "骨盆相对球网" if cjk.exists() else "Pelvis yaw from net"
            draw.text(
              (28, 70),
              tag + "   " + " / ".join(yaw_labels),
              font=caption_font,
              fill="white",
            )
          if len(overhead_path) > 1:
            draw.line(list(overhead_path), fill=(255, 214, 125), width=2)
          px, py = overhead_path[-1]
          draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 217, 138))
          draw.rounded_rectangle(
            (18, height - 72, 508, height - 10), radius=7, fill=(21, 36, 44, 225)
          )
          title = (
            "林丹风格 G1（左手）  对  李宗伟风格 G1（右手）"
            if cjk.exists()
            else "Lin Dan style (left-handed)  /  Lee Chong Wei style (right-handed)"
          )
          lang = "zh" if cjk.exists() else "en"
          title = getattr(court, "video_title", {}).get(lang, title)
          draw.text((28, height - 70), title, font=label_font, fill="white")
          stroke = strokes[hits - 1] if hits and hits <= len(strokes) else {}
          label = "开局喂球" if cjk.exists() else "Initial feed"
          label = getattr(court, "video_opening", {}).get(lang, label)
          if strokes and strokes[0].get("kind") == "service":
            if hits == 0:
              label = (
                "发球准备 · 羽球自由下落"
                if cjk.exists()
                else "Service · shuttle release"
              )
            elif hits == 1:
              label = (
                "第 1 拍 · 球拍发球" if cjk.exists() else "Stroke 1 · racket service"
              )
            else:
              label = f"第 {hits} 拍" if cjk.exists() else f"Stroke {hits}"
          if "intent" in stroke:
            who = "林丹" if stroke["player"] == "lin_dan" else "李宗伟"
            family, line = stroke["intent"]["family"], stroke["intent"]["direction"]
            label = (
              f"第 {hits} 拍  ·  {who}风格的选择   {families[family]} / {lines[line]}"
              if cjk.exists()
              else f"Intent: {stroke['player']}  {family} / {line}"
            )
          if "video_caption" in stroke:
            label = stroke["video_caption"][lang]
          draw.text((28, height - 43), label, font=label_font, fill=(255, 217, 142))
        stream.send(np.asarray(image).tobytes())
  finally:
    stream.close()
