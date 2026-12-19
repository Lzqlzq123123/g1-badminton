"""Render complete audited cycles, including the post-point motor trace."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import ImageDraw
from scipy.io import wavfile

from .court_film import (
    ACCENT,
    ICE,
    LIME,
    PANEL,
    SLATE,
    Overlay,
    Rig,
    encoder,
    font,
    soundtrack,
    timeline,
)
from .court_view import Render, sample
from .g1_broadcast import Motion, annotated
from .mimic_motor import build
from .motor_assay import render_pose


def extend(trace, info, report, data):
    """Continue display with the independently re-stepped recovery state."""
    if (
        report.get("recovery_error") != 0.0
        or info["fault"] != "ground"
        or "after_q" not in trace
        or not np.array_equal(trace["q"][-1], trace["after_q"][0])
    ):
        raise ValueError("Expected verified continuous recovery after ground contact")
    tail = trace["after_q"]
    dt = 0.0005
    k = np.unique(np.r_[np.arange(4, len(tail), 4), len(tail) - 1])
    t = (k + int(trace["physics_end"])) * dt
    for j, hand in enumerate(info["handedness"]):
        m, d, w = build(hand)
        v = np.empty((len(k), 35))
        sole = np.empty((len(k), 2))
        for i, h in enumerate(k):
            d.qpos[:] = tail[h, j]
            mujoco.mj_fwdPosition(m, d)
            sole[i] = w.sole_clearance(d)
            mujoco.mj_differentiatePos(m, v[i], dt, tail[h - 1, j], tail[h, j])
        for key, extra in [("t", t), ("v", v), ("sole", sole)]:
            name = f"{key}_{j}"
            data[name] = np.concatenate([data[name], extra])
    trace["t"] = np.r_[trace["t"], t]
    poses = np.stack([render_pose(tail[k, j]) for j in (0, 1)], axis=1)
    trace["x"] = np.concatenate([trace["x"], poses])
    settled = trace["ball"][-1].copy()
    settled[3:] = 0.0
    trace["ball"] = np.concatenate([trace["ball"], np.tile(settled, (len(k), 1))])
    trace["arc"] = np.r_[trace["arc"], np.full(len(k), trace["arc"][-1])]
    if not (np.diff(trace["t"]) > 0.0).all():
        raise ValueError("Invalid display clock")


class OverlayEnd(Overlay):
    def apply(self, frame, mat, t, b, rate, caption):
        im = super().apply(frame, mat, t, b, rate, caption)
        draw = ImageDraw.Draw(im, "RGBA")
        s = self.s
        for side, x in enumerate((53, 1399)):
            v, z = self.measured.at(t, side)

            def text(offset, value, color=ICE, style="regular", size=22, x=x):
                draw.text(
                    ((x + offset) * s, 161 * s),
                    value,
                    fill=color,
                    font=font(round(size * s), style),
                    anchor="lm",
                )

            draw.rounded_rectangle(
                tuple(round(a * s) for a in (x, 126, x + 468, 195)), radius=round(10 * s), fill=PANEL
            )
            text(17, ("蓝方", "红方")[side], ACCENT[side], "bold", 23)
            text(94, f"{v:.2f}", ICE, "digits", 30)
            text(172, "m/s", SLATE)
            text(234, "双脚离地", SLATE)
            text(348, f"{z * 100:.0f}", LIME if z > 0.01 else ICE, "digits", 30)
            text(411, "cm", SLATE)
        return im

    def shuttle(self, im, mat, t, b):
        if t <= self.ground:
            super().shuttle(im, mat, t, b)


def render(args):
    source = args.source
    audit = source.with_name(source.name + "_audit")
    with np.load(source / "pair.npz") as file:
        trace = dict(file)
    with np.load(audit / "samples.npz") as file:
        data = dict(file)
    report = json.loads((audit / "metrics.json").read_text())
    info = annotated(json.loads((source / "metrics.json").read_text()), report)
    if info["fault"] == "fall" and args.show_fall:
        # A failed episode has no post-point continuation. Stop at the last
        # simulated frame and label the failure, with no synthetic recovery.
        from .g1_cycle_measure import check

        check(info, report)
        if "after_q" in trace:
            raise ValueError("Unexpected post-fall extension")
    else:
        extend(trace, info, report, data)
    w = args.width
    h = w * 9 // 16
    engine = Render(w, h, info["handedness"], args.aa)
    overlay = OverlayEnd(w, h, trace, info, "physical")
    overlay.measured = Motion(data)
    overlay.ground = info["duration"]
    camera = Rig(trace)
    end = float(trace["t"][-1])
    segments = [(0.0, end, 1.0, args.view)]
    clips = ([args.close] if args.close else []) + getattr(args, "more_close", [])
    for index in clips:
        if not 1 <= index <= len(report["strokes"]):
            raise ValueError("Close-up requires an existing stroke")
        shot = report["strokes"][index - 1]
        start = max(0.0, (shot["jump"]["takeoff_s"] or shot["time"]) - 0.72)
        stop = min(end, (shot["jump"]["landing_s"] or shot["time"]) + 0.84)
        segments.append((start, stop, args.rate, f"tracking{shot['side']}"))
    frames = []
    audio = []
    for a, b, rate, cam in segments:
        audio.append((a, b, rate, len(frames) / args.fps))
        frames.extend((a + t, cam, rate) for t in timeline(b - a, args.fps, rate))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as scratch:
        wav = Path(scratch) / "audio.wav"
        wavfile.write(wav, 48000, soundtrack(info, audio, len(frames) / args.fps))
        with subprocess.Popen(encoder(w, h, args.fps, wav, args.out), stdin=subprocess.PIPE) as proc:
            for i, (t, cam, rate) in enumerate(frames):
                x, b = sample(trace, t)
                view = camera.camera(t, cam)
                if cam.startswith("tracking"):
                    eye, look, _ = view
                    view = (eye, look, 39.0)
                image, projection = engine.render(x, b, view)
                label = args.caption
                if info["fault"] == "fall" and t >= info["duration"] - 1.45:
                    labels = ["蓝方", "红方"]
                    side = "、".join(labels[j] for j, flag in enumerate(report["during_falls"]) if flag)
                    label = side + "失稳  ·  仿真终止"
                elif t > info["duration"]:
                    label = "球已落地  ·  制动回稳"
                elif rate != 1.0:
                    label = "同一回合  ·  动作慢放"
                im = overlay.apply(image, projection, t, b, rate, label)
                proc.stdin.write(im.tobytes())
                if i % 240 == 0:
                    print(i, len(frames), flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--aa", type=int, default=2)
    p.add_argument("--close", type=int, default=0, help="One-based hit number for optional slow motion")
    p.add_argument(
        "--more-close", type=int, action="append", default=[], help="Add another measured slow-motion stroke"
    )
    p.add_argument("--rate", type=float, default=0.5)
    p.add_argument("--view", default="auto")
    p.add_argument(
        "--show-fall", action="store_true", help="Allow a labelled failure that terminates at the fall"
    )
    p.add_argument("--caption", default="学生策略  ·  全身控制")
    render(p.parse_args())
