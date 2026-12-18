"""Real-time paired videos and a 50 Hz stance-slip check on selected court traces."""

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .footwork import CONTROL_DT
from .scene import SIDES

CORNER_NAMES = ("前左", "前右", "后左", "后右")
SELECTION = {
  "run": "first court of each fixed corner, ids 0..3",
  "placement": "within first block, lowest court id with a legal first-shot floor on the reference policy; else first physical net crossing, then court 0",
  "duel": "within first block, longest actual contact count on reference policy, then most crossings, then lowest id",
}


class FrameTap:
  """Receives league.record_physical_frame inside the live, pre-reset environment event."""

  def __init__(self, env):
    self.env = env
    self.frames = []

  def append(self, frame):
    q, h, crosses = frame
    d = self.env.sim.data
    m = self.env.scene["power"].data.metrics
    contact = (
      np.stack(
        [m[k].detach().cpu().numpy() for k in ("left_contact", "right_contact")], -1
      )
      > 0
    )
    self.frames.append((q, h, crosses, d.qvel.detach().cpu().numpy().copy(), contact))

  def court(self, row):
    eid = row["court"]
    n = round(row["seconds"] / self.env.step_dt) + 1
    f = self.frames[:n]
    return tuple(np.stack([rec[i][eid] for rec in f]) for i in range(len(f[0])))


def choose(rows, mode):
  if mode == "run":
    return list(range(min(4, len(rows))))
  if mode == "placement":
    return [
      max(
        rows, key=lambda r: (r["first_legal_floor"], r["first_crossed"], -r["court"])
      )["court"]
    ]
  return [
    max(
      rows,
      key=lambda r: (
        len(r["shots"]),
        sum(s["crossed"] for s in r["shots"]),
        -r["court"],
      ),
    )["court"]
  ]


def check_fast_bouts(forward, upright, contact, clearance, slip):
  from .mixed_report import bouts

  count = verified = 0
  examples = []
  for start, stop in bouts(upright & (forward >= 1.5)):
    if (stop - start) * CONTROL_DT < 0.20 - 1e-7:
      continue
    previous = None
    in_flight = False
    source_tick = 0
    last_landing = -100
    last_clean = False
    for k in range(start, stop):
      feet = contact[k]
      if feet.all():
        previous = None
        last_landing = -100
        in_flight = last_clean = False
      elif not feet.any():
        if previous is not None and clearance[k].min() > 0.01:
          in_flight = True
      else:
        foot = int(feet[1])
        if previous is not None and (
          (not in_flight and foot != previous) or (in_flight and foot == previous)
        ):
          last_clean = False
          last_landing = -100
        if in_flight and previous is not None and foot != previous:
          speed = [slip[source_tick, previous], slip[k, foot]]
          known = np.isfinite(speed).all()
          clean = bool(known and max(speed) <= 0.25)
          if (k - last_landing) * CONTROL_DT <= 0.60 + 1e-7:
            count += 1
            verified += int(clean and last_clean)
          examples.append(
            dict(
              takeoff_s=float(source_tick * CONTROL_DT),
              landing_s=float(k * CONTROL_DT),
              from_foot=int(previous),
              to_foot=foot,
              stance_slip_m_s=[float(x) if np.isfinite(x) else None for x in speed],
              both_support_endpoints_below_0p25_m_s=clean,
            )
          )
          last_landing = k
          last_clean = clean
        previous = foot
        source_tick = k
        in_flight = False
  return dict(
    adjacent_transfer_pairs=count,
    pairs_with_all_measured_stances_below_0p25_m_s=verified,
    transfers=examples,
  )


def observations(model, frames):
  """Use recorded Warp sole contact; derive tangential velocity from measured qvel.

  Reconstruct floor contacts at each measured pose, compute the material point
  velocity J(q)*qvel at each contacting sole point, take the median per foot.
  In the absence of a corresponding geometric point, return unknown.
  """
  from .leg_measurement import LegRecorder

  q, _, _, vel, contacts = frames
  data = mujoco.MjData(model)
  rec = LegRecorder(model)
  slip = np.full(contacts.shape, np.nan)
  forward = np.zeros((len(q), 2))
  heights = np.zeros_like(slip)
  upright = np.zeros((len(q), 2), bool)
  for k in range(len(q)):
    data.qpos[:] = q[k]
    data.qvel[:] = vel[k]
    mujoco.mj_fwdPosition(model, data)
    estimates = [[[], []], [[], []]]
    for ix in range(data.ncon):
      c = data.contact[ix]
      g0, g1 = c.geom
      geom = g1 if g0 == rec.floor else g0 if g1 == rec.floor else -1
      ids = rec.geom_indices.get(geom)
      if ids is None or not contacts[k][ids] or c.dist > 0.0005:
        continue
      mujoco.mj_jac(model, data, rec.jac, None, c.pos, model.geom_bodyid[geom])
      estimates[ids[0]][ids[1]].append(float(np.linalg.norm(rec.jac[:2] @ vel[k])))
    for side in range(2):
      yaw = np.arctan2(data.xmat[rec.pelves[side], 3], data.xmat[rec.pelves[side], 0])
      upright[k, side] = (
        data.xmat[rec.pelves[side], 8] > 0.78 and data.xpos[rec.pelves[side], 2] > 0.46
      )
      rv = rec.root_v[side]
      forward[k, side] = vel[k, rv] * np.cos(yaw) + vel[k, rv + 1] * np.sin(yaw)
      for foot in range(2):
        geoms = rec.foot_geoms[side, foot]
        heights[k, side, foot] = (
          np.min(
            data.geom_xpos[geoms, 2]
            - model.geom_size[geoms, 0]
            - model.geom_size[geoms, 1] * np.abs(data.geom_xmat[geoms, 8])
          )
          - data.geom_xpos[rec.floor, 2]
        )
        if estimates[side][foot]:
          slip[k, side, foot] = np.median(estimates[side][foot])
  quality = []
  for side in range(2):
    stance = contacts[1:, side]
    values = slip[1:, side][stance]
    known = values[np.isfinite(values)]
    quality.append(
      dict(
        fast_forward_transfer_check=check_fast_bouts(
          forward[:, side],
          upright[:, side],
          contacts[:, side],
          heights[:, side],
          slip[:, side],
        ),
        observed_stance_foot_samples=int(stance.sum()),
        matching_contact_geometry_samples=len(known),
        median_stance_material_speed_m_s=float(np.median(known))
        if len(known)
        else None,
        p90_stance_material_speed_m_s=float(np.quantile(known, 0.9))
        if len(known)
        else None,
        fraction_over_0p25_m_s=float(np.mean(known > 0.25)) if len(known) else None,
        simultaneous_clearance_above_1cm_samples=int(
          np.sum((~stance.any(axis=1)) & (heights[1:, side].min(axis=1) > 0.01))
        ),
      )
    )
  return forward, slip, heights, quality


def pair(model, clips, mode, out):
  """Each clip includes the same opening through its own first terminal event."""
  out.parent.mkdir(exist_ok=True, parents=True)
  width, height = 736, 448
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
  model.vis.global_.offheight = max(model.vis.global_.offheight, height)
  data = mujoco.MjData(model)
  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(cam)
  opt = mujoco.MjvOption()
  opt.geomgroup[3:] = 0
  opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
  fontpath = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  big = ImageFont.truetype(str(fontpath), 21, index=2)
  small = ImageFont.truetype(str(fontpath), 15, index=2)
  n = len(clips)
  stream = imageio_ffmpeg.write_frames(
    str(out),
    (width * n, height),
    fps=25,
    codec="libx264",
    macro_block_size=1,
    quality=7,
    output_params=["-movflags", "+faststart"],
  )
  length = max(len(clip[1][0]) for clip in clips)
  focus = 0
  if mode == "run":
    # A close camera follows the same robot on each side of the comparison.
    focus = next(
      (
        s
        for s in range(2)
        if any(row["movement"][s]["sampled_forward_run"] for row, _, _ in clips)
      ),
      0,
    )
  diagnostics = [observations(model, f) for _, f, _ in clips]
  stream.send(None)
  try:
    with mujoco.Renderer(model, height=height, width=width) as renderer:
      # The first image is t=0. The final image extends to the next 25 Hz
      # presentation tick, followed by a clearly labelled 0.4-second end card.
      ticks = range(0, 2 * (int(np.ceil((length - 1) / 2)) + 11), 2)
      for it in ticks:
        sheet = Image.new("RGB", (width * n, height))
        for j, (row, frames, label) in enumerate(clips):
          q, h, c, _, contact = frames
          k = min(it, len(q) - 1)
          data.qpos[:] = q[k]
          mujoco.mj_forward(model, data)
          if mode == "run":
            pos = data.body(SIDES[focus] + "/pelvis").xpos
            cam.azimuth, cam.elevation, cam.distance = 100, -14, 3.9
            cam.lookat[:] = [pos[0], pos[1], 0.73]
          else:
            cam.azimuth, cam.elevation, cam.distance = 99, -21, 13.0
            cam.lookat[:] = [0, 0, 0.90]
          renderer.update_scene(data, camera=cam, scene_option=opt)
          im = Image.fromarray(renderer.render())
          draw = ImageDraw.Draw(im, "RGBA")
          title = (
            ("四角走位 · " + CORNER_NAMES[row["court"] % 4])
            if mode == "run"
            else ("指定落点" if mode == "placement" else "双机对打")
          )
          draw.rectangle((0, 0, width, 37), fill=(15, 31, 44, 225))
          draw.text(
            (10, 4),
            f"{label}   {title}   {k * CONTROL_DT:.2f} 秒",
            font=big,
            fill="white",
          )
          draw.rectangle((0, height - 58, width, height), fill=(15, 31, 44, 225))
          if mode == "run":
            v, slip, heights, _ = diagnostics[j]
            feet = contact[k, focus]
            support = (
              "双脚"
              if feet.all()
              else "左脚"
              if feet[0]
              else "右脚"
              if feet[1]
              else "无"
            )
            if k == 0:
              support = "未采样"
            measured = slip[k, focus]
            known = measured[np.isfinite(measured)]
            slip_text = "—" if not len(known) else f"{np.max(known):.2f} m/s"
            line = f"{['近方', '远方'][focus]}   骨盆前向 {v[k, focus]:.2f} m/s   支撑 {support}   支撑脚滑速 {slip_text}"
            line2 = f"双脚最小净空 {max(0, heights[k, focus].min()) * 100:.1f} cm"
          else:
            line = f"实际触拍 {int(h[k])}    合法过网 {int(c[k])}"
            line2 = "自由来球   真实拍面接触"
            # Mark the measured cork projection for visibility.
            camera = renderer.scene.camera
            origin = (camera[0].pos + camera[1].pos) * 0.5
            forward, up = camera[0].forward, camera[0].up
            point = data.geom("shuttle/cork").xpos - origin
            d = float(point @ forward)
            if d > 0.1:
              focal = (height * 0.5) / np.tan(np.deg2rad(model.vis.global_.fovy * 0.5))
              x = width * 0.5 + focal * (np.cross(forward, up) @ point) / d
              y = height * 0.5 - focal * (up @ point) / d
              draw.ellipse(
                (x - 5, y - 5, x + 5, y + 5), outline=(255, 217, 89), width=2
              )
          draw.text((11, height - 54), line, font=small, fill="white")
          draw.text((11, height - 28), line2, font=small, fill=(183, 226, 227))
          if it >= len(q) - 1:
            draw.rounded_rectangle(
              (width - 152, 43, width - 7, 80), radius=6, fill=(22, 30, 40, 225)
            )
            draw.text(
              (width - 142, 48),
              "本组已结束" if mode == "run" else "本分已结束",
              font=big,
              fill="white",
            )
          sheet.paste(im, (j * width, 0))
        stream.send(np.asarray(sheet).tobytes())
  finally:
    stream.close()
  subprocess.run(
    ["ffmpeg", "-nostdin", "-v", "error", "-i", str(out), "-f", "null", "-"], check=True
  )
  out.with_suffix(".json").write_text(
    json.dumps(
      dict(
        selection=SELECTION[mode],
        playback_rate=1,
        physics_hz=2000,
        sampling_hz=50,
        video_fps=25,
        camera_focus=focus if mode == "run" else None,
        decoded_frames=len(ticks),
        labelled_end_hold_s=0.4,
        slip_method="Material velocity J(q)qvel at the geometrically reconstructed native floor contact points. Only actually loaded Warp support frames are accepted. Per-foot sample is median across available points; missing pairs omitted.",
        variants=[
          dict(label=label, episode=row, selected_trace_support_slip=diagnostics[j][3])
          for j, (row, _, label) in enumerate(clips)
        ],
      ),
      ensure_ascii=False,
      indent=2,
      allow_nan=False,
    )
  )
