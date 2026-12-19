"""Compare audited starts with different serves or opposite racket hands."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile

from .court_film import ICE, LIME, SLATE, Overlay, encoder, font, soundtrack, timeline
from .court_view import Render, sample
from .g1_broadcast import Motion
from .g1_cycle_film import extend


class Take:
    def __init__(self, source):
        audit = source.with_name(source.name + "_audit")
        with np.load(source / "pair.npz") as file:
            self.trace = dict(file)
        with np.load(audit / "samples.npz") as file:
            data = dict(file)
        self.report = json.loads((audit / "metrics.json").read_text())
        self.info = json.loads((source / "metrics.json").read_text())
        if not self.report["same_grid"] or any(
            self.report[k] != 0.0 for k in ("max_motor_q_error", "max_ball_error", "recovery_error")
        ):
            raise ValueError("Comparison requires independently verified dynamics")
        extend(self.trace, self.info, self.report, data)
        self.motion = Motion(data)
        self.shot = self.report["strokes"][0]
        self.side = self.shot["side"]
        self.hit = self.shot["time"]
        self.t0 = self.shot["jump"]["takeoff_s"]
        self.t1 = self.shot["jump"]["landing_s"]
        if not (
            self.info["cycles"][0]["bilateral_cycle"]
            and self.shot["push"]["bilateral"]
            and self.t0 < self.hit < self.t1
        ):
            raise ValueError("Comparison requires a bilateral jump smash with landing")

    def label(self, time):
        first = self.info["aim"][0]
        if time < first.get("decision_s", 0.05):
            return "观察来球"
        if time < first["start"]:
            return "准备启动"
        if time < self.t0:
            return "跑动接球"
        if time < self.hit - 0.09:
            return "双脚起跳"
        if time < self.hit + 0.10:
            return "挥拍扣杀"
        if time < self.t1:
            return "空中随挥"
        return "落地回稳"


def check_pair(a, b):
    def policy(take):
        return {k: v for k, v in take.info["config"].items() if k not in ("out", "opening")}

    if (
        a.side != b.side
        or policy(a) != policy(b)
        or any(not np.array_equal(a.trace[key], b.trace[key]) for key in ("initial_0", "initial_1"))
        or not np.array_equal(a.info["opening"][:3], b.info["opening"][:3])
        or np.array_equal(a.info["opening"][3:], b.info["opening"][3:])
    ):
        raise ValueError("Only the opening velocity may change")
    return abs(a.info["cycles"][0]["root_at_launch"][1] - b.info["cycles"][0]["root_at_launch"][1])


def opposite_end(a, b):
    """Show both approaches and landings, ending before either next stroke."""

    def controller(take):
        return {k: v for k, v in take.info["config"].items() if k not in ("out", "seed", "keys", "opening")}

    if a.side != 0 or b.side != 1 or controller(a) != controller(b):
        raise ValueError("Expected left and right starts with the same controller")
    ends = []
    for take in (a, b):
        plans = [r for r in take.info["aim"] if r["side"] == take.side and r.get("shot")]
        stop = min(float(take.trace["t"][-1]), plans[0]["free"] + 0.50)
        if len(plans) > 1:
            stop = min(stop, plans[1].get("approach", plans[1]["start"]))
        ends.append(stop)
    if min(ends) < max(a.t1, b.t1) + 0.40:
        raise ValueError("Not enough time to show both recoveries")
    return min(ends)


def render(args):
    takes = [Take(path) for path in args.sources]
    shift = 0.0 if args.opposite else check_pair(*takes)
    side = takes[0].side
    w, h = 1920, 1080
    vw, vh = 950, 796
    end = min(t.trace["t"][-1] for t in takes)
    start = max(0.0, min(t.t0 for t in takes) - 0.62)
    finish = min(end, max(t.t1 for t in takes) + 0.98)
    if args.opposite:
        end = finish = opposite_end(*takes)
        start = 0.0
    pieces = [(0.0, end, 1.0), (start, finish, 0.33)]
    frames, audio = [], []
    for a, b, rate in pieces:
        audio.append((a, b, rate, len(frames) / args.fps))
        frames.extend((a + dt, rate) for dt in timeline(b - a, args.fps, rate))
    engine = Render(vw, vh, takes[0].info["handedness"], args.aa)
    overlays = [Overlay(vw, vh, t.trace, t.info, "physical") for t in takes]
    for o in overlays:
        o.s = 0.87
    colors = [(91, 226, 253), (254, 197, 113)]
    origin = np.mean([t.trace["q"][0, side, :2] for t in takes], axis=0)
    landing = np.mean([t.info["cycles"][0]["root_at_launch"][:2] for t in takes], axis=0)
    center = np.r_[origin * 0.30 + landing * 0.70, 1.265]
    direction = 1 - 2 * side
    bg = (7, 20, 34)

    def view(time, rate):
        slow = rate != 1.0
        # Both panels use one fixed physical camera for the entire segment.
        delta = [3.45 * direction, -3.30, 0.95] if slow else [4.42 * direction, -0.38, 1.65]
        camera = (center + delta, center, 40.4 if slow else 43.0)
        image = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(image, "RGBA")

        def text(x, y, msg, size, color=ICE, style="bold", anchor="lm"):
            draw.text((x, y), msg, font=font(size, style), fill=color, anchor=anchor)

        if args.opposite:
            text(36, 46, "G1   /   前场后撤跳杀", 36)
            text(946, 46, "同一学生策略   ·   两次独立开局", 29, LIME, anchor="mm")
        else:
            text(36, 46, "G1   /   同一起点，改变来球初速度", 36)
            text(946, 46, f"两次起跳位置横向相差  {shift:.2f} m", 29, LIME, anchor="mm")
        text(1598, 46, "慢放  0.33×" if slow else "原速  1×", 27, SLATE, anchor="rm")
        text(1880, 47, f"{time:.2f} s", 32, ICE, "digits", "rm")
        for j, take in enumerate(takes):
            x = 6 + 958 * j
            poses, ball = sample(take.trace, time)
            if args.opposite:
                sign = 1 - 2 * take.side
                p0 = take.trace["q"][0, take.side, :2]
                p1 = np.array(take.info["cycles"][0]["root_at_launch"][:2])
                target = np.r_[p0 * 0.46 + p1 * 0.54, 1.12]
                if slow:
                    current = np.array(
                        [
                            np.interp(
                                time,
                                take.trace["t"][: len(take.trace["q"])],
                                take.trace["q"][:, take.side, j],
                            )
                            for j in (0, 1)
                        ]
                    )
                    target[:2] = 0.19 * target[:2] + 0.81 * current
                    target[2] = 1.27
                    camera = (target + [3.1 * sign, -2.62, 0.62], target, 41.8)
                else:
                    camera = (target + [1.35 * sign, -5.52, 1.08], target, 41.8)
            rgb, projection = engine.render(poses, ball, camera)
            panel = Image.fromarray(rgb)
            if time <= take.info["duration"]:
                overlays[j].shuttle(panel, projection, time, ball)
            image.paste(panel, (x, 94))
            col = colors[j]
            draw.rectangle((x, 90, x + vw - 1, 94), fill=col)
            draw.rounded_rectangle(
                (x + 22, 116, x + (389 if args.opposite else 254), 177), radius=10, fill=(*bg, 218)
            )
            if args.opposite:
                text(x + 40, 145, ("蓝方左手", "红方右手")[j], 28, col)
                text(x + 205, 145, take.label(time), 28)
            else:
                text(x + 40, 145, "AB"[j], 31, col, "digits")
                text(x + 85, 145, take.label(time), 28)
            if not slow and time < 1.02 and not args.opposite:
                v0 = take.info["opening"][3:]
                draw.rounded_rectangle((x + vw - 514, 116, x + vw - 22, 177), radius=10, fill=(*bg, 218))
                text(x + vw - 495, 145, "初速度", 24, SLATE)
                text(x + vw - 36, 146, " ".join(f"{v:+.2f}" for v in v0) + " m/s", 24, ICE, "digits", "rm")
            speed, z = take.motion.at(time, take.side)
            y = take.info["cycles"][0]["root_at_launch"][1]
            speed_out = take.shot["outgoing_mps"]
            metrics = [
                ("水平速度", f"{speed:.2f} m/s"),
                ("双脚离地", f"{100 * z:.0f} cm"),
                ("起跳横向坐标", f"{y:+.2f} m" if time >= take.t0 else "–"),
                ("出球速度", f"{speed_out:.1f} m/s" if time >= take.hit else "–"),
            ]
            if args.opposite:
                r = take.info["cycles"][0]
                metrics[2] = ("起跳前位移", f"{r['approach_m']:.2f} m" if time >= take.t0 else "–")
                if time >= take.t1:
                    metrics[1] = ("落地后", f"{time - take.t1:.2f} s")
            for k, (label, value) in enumerate(metrics):
                tx = x + 32 + k * 231
                text(tx, 940, label, 25, SLATE, "regular")
                text(tx, 996, value, 32, col if k == 2 else ICE, "digits")
            draw.rectangle((x + 30, 1048, x + vw - 30, 1051), fill=(41, 61, 81))
            draw.rectangle((x + 30, 1048, x + 30 + (vw - 60) * time / end, 1051), fill=col)
        return image

    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.preview:
        preview = Image.new("RGB", (1920, 1080))
        for i, t in enumerate([0.15, takes[0].hit, takes[0].hit, takes[0].t1 + 0.21]):
            tile = view(t, 1.0 if i < 2 else 0.33).resize((960, 540), Image.Resampling.LANCZOS)
            preview.paste(tile, (i % 2 * 960, i // 2 * 540))
        preview.save(args.out)
        return
    with TemporaryDirectory() as scratch:
        wav = Path(scratch) / "track.wav"
        sources = [soundtrack(t.info, audio, len(frames) / args.fps) for t in takes]
        wavfile.write(wav, 48000, np.mean(sources, axis=0).astype(sources[0].dtype))
        with subprocess.Popen(encoder(w, h, args.fps, wav, args.out), stdin=subprocess.PIPE) as proc:
            for i, (time, rate) in enumerate(frames):
                proc.stdin.write(view(time, rate).tobytes())
                if i % 120 == 0:
                    print(i, len(frames), flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aa", type=int, default=2)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--opposite", action="store_true", help="Compare two independent rallies, left then right"
    )
    parser.add_argument("--preview", action="store_true")
    render(parser.parse_args())
