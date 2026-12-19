"""Side-by-side view of a matched, audited first return under two launch speeds."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile

from .court_film import ICE, SLATE, Overlay, encoder, font, soundtrack, timeline
from .court_view import Render, sample
from .g1_cycle_measure import check

W, H = 1920, 1080
TILE = (958, 764)
BG = (7, 19, 32)
TEXT = (240, 247, 250)
MUTE = (148, 180, 200)
ACCENTS = ((90, 228, 219), (251, 189, 98))


def validate(a, b, ta, tb):
    """Find the first change in an actual motor command, in physics ticks."""
    if a["seed"] != b["seed"] or a["stances"] != b["stances"] or a["handedness"] != b["handedness"]:
        raise ValueError("Changed participants")
    if a["opening"][:3] != b["opening"][:3] or a["opening"][3:] == b["opening"][3:]:
        raise ValueError("Expected a velocity-only contrast")
    settings = []
    for info, trace, zone in ((a, ta, "twin_drop"), (b, tb, "twin_clear")):
        cfg = dict(info["config"])
        cfg.pop("out", None)
        if cfg.pop("zone") != zone or info["assisted"] or not np.array_equal(trace["serve"], info["opening"]):
            raise ValueError("Unexpected paired test")
        settings.append(cfg)
    if settings[0] != settings[1]:
        raise ValueError("Different controllers or settings")
    for key in ("initial_0", "initial_1"):
        if not np.array_equal(ta[key], tb[key]):
            raise ValueError("Initial robot state changed")
    side = int(a["opening"][0] < 0)
    key = "motor_ticks_" + str(side)
    n = min(len(ta[key]), len(tb[key]))
    if not np.array_equal(ta[key][:n], tb[key][:n]):
        raise ValueError("Different control clocks")
    cmd = "motor_" + str(side)
    delta = np.flatnonzero(np.any(ta[cmd][:n] != tb[cmd][:n], axis=1))
    if not len(delta) or delta[0] == 0:
        raise ValueError("Expected an identical prefix and a control response")
    change = int(ta[key][delta[0]]) * .0005
    if change < min(z["aim"][0]["decision_s"] for z in (a, b)) - 1e-8:
        raise ValueError("Early control divergence")
    return change


class Flight:
    def __init__(self, source):
        audit = source.with_name(source.name + "_audit")
        info = self.info = json.loads((source / "metrics.json").read_text())
        report = json.loads((audit / "metrics.json").read_text())
        check(info, report)
        with np.load(source / "pair.npz", allow_pickle=False) as f:
            self.trace = dict(f)
        self.cycle = c = info["cycles"][0]
        self.side = c["side"]
        if not c["planned"] or not c["legal"] or not c["stable"] or self.side != int(info["opening"][0] < 0):
            raise ValueError("Demo requires audited first returns")
        self.hit = c["time"]
        self.first = report["strokes"][0]
        self.speed = np.linalg.norm(info["opening"][3:])
        self.start = self.trace["q"][0, self.side, 0]
        self.overlay = Overlay(*TILE, self.trace, info, "physical")
        self.overlay.s = .86
        self.sign = 1 - 2 * self.side
        self.shift = (c["root_at_hit"][0] - self.start) * self.sign

    def tile(self, engine, t, slow):
        x, b = sample(self.trace, t)
        # Identical fixed angle at normal speed, same lens following each
        # actual robot during the second pass. The ball is never re-timed.
        if slow:
            o = np.r_[x[self.side, :2], 1.04]
            jump = self.first["jump"]
            if jump["flight_s"] > .22:
                o[2] += .36 * np.exp(-((t - self.hit) / .39) ** 2)
            view = (o + np.array([1.28 * self.sign, -4.14, .89]), o, 40.0)
        else:
            o = np.array([-3.7 * self.sign, -.9, 1.23])
            view = (o + np.array([.0, -5.84, 1.23]), o, 43.0)
        rgb, mat = engine.render(x, b, view)
        im = Image.fromarray(rgb)
        self.overlay.shuttle(im, mat, t, b)
        return im, x[self.side, 0], b


def write(draw, x, y, msg, size, color=TEXT, style="regular", anchor="lm"):
    draw.text((x, y), msg, font=font(size, style), fill=color, anchor=anchor)


def side_view(draw, f, t, pos, ball, x, color):
    """Miniature side projection includes the part above the main camera."""
    x0, bottom = x + 169, 1038
    sx, sz = 21., 16.
    draw.line((x0 - 141, bottom, x0 + 141, bottom), fill=(95, 131, 151), width=2)
    net = round(bottom - sz * 1.524)
    draw.line((x0, bottom, x0, net), fill=SLATE, width=3)
    draw.line((x0 - 3, net, x0 + 3, net), fill=ICE, width=2)
    ix = f.trace["t"].searchsorted(t, side="right")
    start = f.trace["t"].searchsorted(max(.0, t - 2.36))
    r = f.trace["ball"][start:ix:3]
    px = [(x0 + sx * p[0], bottom - sz * p[2]) for p in r] + [(x0 + sx * ball[0], bottom - sz * ball[2])]
    if len(px) > 1:
        draw.line(px, fill=color, width=2)
    cx, cy = px[-1]
    draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=ICE)
    origin = x0 + sx * f.start
    draw.line((origin, bottom + 3, origin, bottom + 14), fill=SLATE, width=2)
    mark = x0 + sx * pos
    draw.polygon([(mark, bottom + 2), (mark - 6, bottom + 11), (mark + 6, bottom + 11)], fill=color)


class Scene:
    def __init__(self, left, right, aa):
        self.pair = (a, b) = (Flight(left), Flight(right))
        self.change = validate(a.info, b.info, a.trace, b.trace)
        if a.shift < .5 or b.shift > -.5 or not b.cycle["bilateral_cycle"]:
            raise ValueError("Expected forward footwork and a backward jump smash")
        self.stop = min(min(float(f.trace["t"][-1]) for f in self.pair), max(
            f.info["aim"][0]["free"] for f in self.pair
        ) + .21)
        if self.stop <= b.first["jump"]["landing_s"]:
            raise ValueError("Incomplete landing")
        self.engine = Render(*TILE, a.info["handedness"], aa)
        print("First command change", self.change, "s, showing", self.stop, "s", flush=True)

    def frame(self, t, rate):
        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)
        side = self.pair[0].side
        label = ["蓝方", "红方"][side]
        write(draw, 34, 58, "G1", 42, ACCENTS[0], "digits")
        write(draw, 114, 55, "同一站位，两种来球", 37, TEXT, "bold")
        if rate == 1.0:
            note = "两局起点相同，只改变发球初速度"
            speed = "同步原速"
        else:
            note = f"{label}电机指令首次出现差异  ·  {self.change * 1000:.0f} ms"
            speed = f"慢放 {rate:.2f}×"
        write(draw, 990, 57, note, 25, MUTE, anchor="mm")
        write(draw, 1610, 56, speed, 25, TEXT, "bold", anchor="rm")
        write(draw, 1880, 58, f"{t:05.2f} s", 38, TEXT, "digits", "rm")
        for j, f in enumerate(self.pair):
            x = j * 962
            col = ACCENTS[j]
            tile, pos, ball = f.tile(self.engine, t, rate < 1)
            canvas.paste(tile, (x, 106))
            name = ("前场短球", "后场高球")[j]
            draw.rectangle((x, 106, x + 957, 110), fill=col)
            draw.rounded_rectangle((x + 22, 129, x + 362, 190), radius=9, fill=BG)
            write(draw, x + 40, 158, name, 27, col, "bold")
            write(draw, x + 341, 159, f"初速 {f.speed:.1f} m/s", 23, ICE, anchor="rm")
            side_view(draw, f, t, pos, ball, x, col)
            dx = (pos - f.start) * f.sign if t < f.hit else f.shift
            flag = "接近球网" if dx > .025 else "远离球网" if dx < -.025 else "起始位置"
            write(draw, x + 369, 936, ("击球时" if t >= f.hit else "实时") + "纵向位移", 22, MUTE)
            write(draw, x + 369, 999, f"{dx:+.2f} m", 43, col, "digits")
            write(draw, x + 731, 936, flag, 22, MUTE)
            if t < f.hit:
                value = f"球高 {ball[2]:.2f} m"
            else:
                value = f"出球 {f.first['outgoing_mps']:.1f} m/s"
            write(draw, x + 731, 994, value, 26, TEXT, "bold")
            if t >= f.hit:
                text = "双脚起跳扣杀" if f.cycle["bilateral_cycle"] else "上网回球"
                if t >= f.info["aim"][0]["free"]:
                    text += "   /   首拍结束"
                draw.rounded_rectangle((x + 22, 782, x + 411, 841), radius=9, fill=BG)
                write(draw, x + 42, 811, f"{f.hit:.2f} s   {text}", 23, col, "bold")
        return canvas


def render(args):
    scene = Scene(args.short, args.deep, args.aa)
    if args.stills:
        for k, (t, speed) in enumerate(((.05, 1.), (scene.pair[0].hit, 1.), (scene.pair[1].hit, 1.),
                                        (scene.pair[0].hit, .45), (scene.pair[1].hit, .45),
                                        (scene.stop, .45))):
            scene.frame(t, speed).resize((1152, 648), Image.Resampling.LANCZOS).save(
                args.out.with_name(f"{args.out.stem}_{k}.jpg"), quality=93
            )
        return
    frames, audio = [], []
    for start, rate in ((0., 1.), (0., .45)):
        audio.append((start, scene.stop, rate, len(frames) / args.fps))
        frames.extend((start + t, rate) for t in timeline(scene.stop - start, args.fps, rate))
    duration = len(frames) / args.fps
    with TemporaryDirectory() as scratch:
        wav = Path(scratch) / "synth.wav"
        left, right = [soundtrack(f.info, audio, duration).astype(float) for f in scene.pair]
        stereo = left * [.82, .19] + right * [.19, .82]
        wavfile.write(wav, 48000, np.clip(stereo, -32767, 32767).astype(np.int16))
        with subprocess.Popen(encoder(W, H, args.fps, wav, args.out), stdin=subprocess.PIPE) as proc:
            for j, (t, rate) in enumerate(frames):
                proc.stdin.write(scene.frame(t, rate).tobytes())
                if j % 120 == 0:
                    print(j, len(frames), flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Failed to encode match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("deep", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--aa", type=int, default=2)
    parser.add_argument("--stills", action="store_true")
    render(parser.parse_args())
