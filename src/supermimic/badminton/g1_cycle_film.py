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


def sequence_cues(info, report, index):
    """Require measured events on consecutive turns by the same player."""
    i = index - 1
    hits, cycles, decisions = report["strokes"], info["cycles"], info["aim"]
    if not 0 <= i < min(len(hits), len(cycles), len(decisions)) - 2:
        raise ValueError("A recovery sequence needs three recorded hits")
    first, middle, last = hits[i : i + 3]
    a, b, c = decisions[i : i + 3]
    side = first["side"]
    if not (
        a["side"] == c["side"] == last["side"] == side
        and b["side"] == middle["side"] == 1 - side
        and cycles[i]["bilateral_cycle"]
        and cycles[i + 1].get("legal")
        and cycles[i + 2].get("legal") and cycles[i + 2].get("stable")
        and 0 < c.get("recovered_ticks", 0) <= 60
        and "support_confirmed" in c and "reserved_until" in c
    ):
        raise ValueError("Unverified jump, early approach or return")
    approach = c.get("approach", c["start"])
    saved = c["recovered_ticks"] * 10
    if (
        abs((c["reserved_until"] - approach) * 1000 - saved) > 1e-5
        or abs(c["reserved_until"] - a["free"]) > 1e-6
        or not first["time"] < middle["time"] < last["time"]
    ):
        raise ValueError("Inconsistent handoff clock")
    times = np.array([
        a.get("approach", a["start"]), first["jump"]["takeoff_s"], first["time"],
        first["jump"]["landing_s"], c["support_confirmed"], approach, last["time"],
    ], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Invalid recovery event order")
    return side, times, saved


def milestones(im, t, times, side):
    """Progress strip for a single same-side close-up. Clocks are in sim seconds."""
    draw = ImageDraw.Draw(im, "RGBA")
    s = im.width / 1920
    draw.rounded_rectangle(tuple(round(a * s) for a in (574, 934, 1412, 1028)), radius=round(10 * s), fill=PANEL)
    active = np.searchsorted(times, t + 1.0e-8, side="right") - 1
    for i, label in enumerate(("助跑", "起跳", "扣杀", "着地", "站稳", "接步", "回球")):
        x = 645 + 116 * i
        ink = LIME if i == active else ICE if i < active else SLATE
        draw.text((x * s, 961 * s), label, font=font(round(24*s), "bold"), fill=ink, anchor="mm")
        draw.text((x * s, 1001 * s), f"{times[i]:.2f}", font=font(round(25*s), "digits"),
                  fill=ink, anchor="mm")
        color = LIME if i == active else ACCENT[side] if i < active else (58, 79, 96)
        draw.rounded_rectangle(tuple(round(a*s) for a in (x-47, 979, x+47, 983)),
                               radius=round(2*s), fill=color)


class LoadStrip:
    """Show the 500 Hz audit until the measured force data ends."""

    def __init__(self, info, report, data, index):
        from .g1_audit import jump, propulsion

        i = index - 1
        if (info.get("assisted", True) or not 0 <= i < min(
                len(report["strokes"]), len(info["cycles"]), len(info["aim"]))):
            raise ValueError("Expected an unassisted measured run-up")
        hit, cycle, aim = report["strokes"][i], info["cycles"][i], info["aim"][i]
        self.side = s = hit["side"]
        if (s not in (0, 1) or s != cycle["side"] or s != aim["side"]
                or not aim.get("step") or not cycle.get("bilateral_cycle")
                or not cycle.get("stable") or not hit.get("push", {}).get("bilateral")):
            raise ValueError("Expected a complete supported jump with a preparatory step")
        self.load = data[f"load_{s}"]
        self.t = data[f"t_{s}"][:len(self.load)]
        sole = data[f"sole_{s}"][:len(self.load)]
        if (self.load.shape != (len(self.t), 2) or self.load.shape != sole.shape
                or not len(self.t) or not np.isfinite(self.load).all() or np.min(self.load) < 0.
                or not np.allclose(np.diff(self.t), .002, atol=1.e-9, rtol=0.)
                or not self.t[0] < hit["time"] < self.t[-1]):
            raise ValueError("Expected measured per-foot support at 500 Hz")
        flight = jump(self.t, sole, hit["time"])
        force = propulsion(self.t, self.load, flight)
        if (not force["bilateral"] or force["support_s"] != hit["push"]["support_s"]
                or any(not np.isclose(flight[k], hit["jump"][k], atol=1.e-8, rtol=0.)
                       for k in ("takeoff_s", "landing_s")
                       if flight[k] is not None)
                or flight["landing_s"] is None):
            raise ValueError("Inconsistent support, takeoff or landing")
        self.times = np.asarray([aim["approach"], aim["start"], flight["takeoff_s"],
                                 hit["time"], flight["landing_s"]], dtype=float)
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0.):
            raise ValueError("Invalid run-up clock")
        self.overlap = round(force["support_s"] * 1000)
        self.scale = max(500., np.ceil(self.load.max() / 500.) * 500.)

    def read(self, t):
        if not self.t[0] <= t <= self.t[-1]:
            return None
        return self.load[self.t.searchsorted(t + 1.e-9, side="right") - 1]

    def draw(self, im, t):
        s = im.width / 1920
        draw = ImageDraw.Draw(im, "RGBA")

        def box(x, y, w, h, color):
            bounds = tuple(round(v*s) for v in (x, y, x+w, y+h))
            draw.rounded_rectangle(bounds, radius=max(1, round(min(11, h/2)*s)), fill=color)

        def text(x, y, value, color, size, style="bold", anchor="mm"):
            draw.text((x*s, y*s), value, font=font(round(size*s), style), fill=color, anchor=anchor)

        box(567, 928, 837, 102, PANEL)
        here = np.searchsorted(self.times, t + 1.e-8, side="right") - 1
        for j, name in enumerate(("预备步", "助跑", "起跳", "触球", "着地")):
            x = 651 + 167*j
            ink = LIME if j == here else ICE if j < here else SLATE
            text(x, 954, name, ink, 25)
            text(x, 1002, f"{self.times[j]:.3f}", ink, 24, "digits")
            box(x-63, 978, 126, 4, LIME if j == here else ACCENT[self.side] if j < here else (58, 79, 96))
        live = self.read(t)
        if live is None:
            if t > self.times[-1]:
                box(704, 51, 512, 71, PANEL)
                text(960, 85, f"起跳前双脚共同承力   {self.overlap} ms", ICE, 28)
            return
        box(573, 29, 774, 135, PANEL)
        text(604, 59, "足底法向力", ICE, 25, anchor="lm")
        text(1319, 60, "500 Hz   /   近 0.6 秒", SLATE, 21, "regular", "rm")
        text(922, 59, f"量程  {self.scale:.0f} N", SLATE, 20, "regular", "lm")
        visible = (self.t > t-.60) & (self.t <= t + 1.e-9)
        x = (917. + (self.t[visible] - (t-.60)) * 660.) * s
        for j, (label, color) in enumerate(zip(("左脚", "右脚"), ((88, 232, 211), (255, 183, 98)))):
            y = 100 + j * 38
            text(604, y, label, color, 24, anchor="lm")
            text(790, y, f"{live[j]:.0f}", ICE, 27, "digits", "rm")
            text(802, y, "N", SLATE, 20, "regular", "lm")
            box(917, y+11, 396, 2, (68, 90, 109))
            z = (y + 11. - 30. * self.load[visible, j] / self.scale) * s
            if len(x) > 1:
                draw.line(list(zip(x, z)), fill=color, width=max(1, round(2.4*s)))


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
    timing = getattr(args, "compare_timing", None)
    reference = timing or getattr(args, "compare_wrist", None)
    comparison = None
    if reference:
        from .g1_cycle_wristfilm import Comparison

        comparison = Comparison(
            reference, source, args.compare_index, w, args.aa, args.fps, timing=bool(timing)
        )
    overlay = OverlayEnd(w, h, trace, info, "physical")
    overlay.measured = Motion(data)
    overlay.ground = info["duration"]
    camera = Rig(trace)
    end = float(trace["t"][-1])
    segments = [(0.0, end, 1.0, args.view)]
    recovery = getattr(args, "recovery_sequence", 0)
    if recovery:
        side, times, saved = sequence_cues(info, report, recovery)
        segments.append((max(0., times[0] - 0.12), min(end, times[-1] + 0.59),
                         args.rate, f"tracking{side}"))
    strip = None
    if getattr(args, "force_sequence", 0):
        strip = LoadStrip(info, report, data, args.force_sequence)
        force_part = len(segments)
        segments.append((max(0., strip.times[0] - .15), min(end, strip.times[-1] + .85),
                         args.rate, f"tracking{strip.side}"))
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
    for part, (a, b, rate, cam) in enumerate(segments):
        audio.append((a, b, rate, len(frames) / args.fps))
        frames.extend((a + t, cam, rate, part) for t in timeline(b - a, args.fps, rate))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as scratch:
        wav = Path(scratch) / "audio.wav"
        music = soundtrack(info, audio, len(frames) / args.fps)
        if comparison is not None:
            music = np.concatenate([comparison.audio(), music])
        wavfile.write(wav, 48000, music)
        with subprocess.Popen(encoder(w, h, args.fps, wav, args.out), stdin=subprocess.PIPE) as proc:
            if comparison is not None:
                for j, (t, rate) in enumerate(comparison.frames):
                    proc.stdin.write(comparison.frame(t, rate).tobytes())
                    if j % 120 == 0:
                        print("compare", j, len(comparison.frames), flush=True)
                del comparison
            # Create the main GL context after any side-by-side rendering.
            engine = Render(w, h, info["handedness"], args.aa)
            for i, (t, cam, rate, part) in enumerate(frames):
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
                if recovery and part == 1:
                    player = ("蓝方", "红方")[side]
                    detail = f"提前 {saved} ms 接步" if t >= times[5] else "跳杀后衔接下一拍"
                    label = f"{player}  ·  {detail}"
                if strip is not None and part == force_part:
                    label = ("蓝方", "红方")[strip.side] + "  ·  蹬地与落地"
                im = overlay.apply(image, projection, t, b, rate, label)
                if strip is not None and part == force_part:
                    strip.draw(im, t)
                if recovery and part == 1:
                    milestones(im, t, times, side)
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
    p.add_argument(
        "--recovery-sequence", type=int, default=0,
        help="First hit number of a verified jump, early approach and same-side return",
    )
    p.add_argument("--force-sequence", type=int, default=0,
                   help="One-based jump after a preparatory step, with measured loads")
    p.add_argument("--rate", type=float, default=0.5)
    p.add_argument("--view", default="auto")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--compare-timing", type=Path, help="Matched baseline before waiting for support")
    group.add_argument("--compare-wrist", type=Path, help="Matched original before changing follow-up wrists")
    p.add_argument("--compare-index", type=int, default=5, help="One-based shot for matched comparison")
    p.add_argument(
        "--show-fall", action="store_true", help="Allow a labelled failure that terminates at the fall"
    )
    p.add_argument("--caption", default="学生策略  ·  全身控制")
    render(p.parse_args())
