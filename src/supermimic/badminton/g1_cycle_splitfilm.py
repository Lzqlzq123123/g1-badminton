"""Synchronized side-by-side rendering of measured post-swing interventions.

The movie is downstream of the two complete forward simulations. Neither
the camera nor the visual alignment feeds any data back to the controller.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

from .court_film import encoder, font, soundtrack, timeline
from .court_view import Render, project, sample
from .g1_cycle_ab import verify
from .motor_assay import render_pose

INK = "#0A121D"
MUTED = "#ACC0CD"
ICE = "#F1F6F9"
CYAN = "#49D9E9"
LIME = "#CCF877"
CORAL = "#FF886F"
face = lru_cache(maxsize=40)(font)
W, H = 1600, 900
TILE = (800, 648)


def load(path, i, item):
    with np.load(path / f"run_{i:02d}.npz", allow_pickle=False) as data:
        sides = [{k: data[k][j] for k in data.files} for j in (0, 1)]
    checks = verify(item["rows"], sides)
    if any(item[k] != v for k, v in checks.items()):
        raise ValueError("Inconsistent synchronized record")
    for t in sides:
        t["x"] = render_pose(t["q"])
    return sides


class Scene:
    def __init__(self, root, i, item, renderer):
        self.index = i
        self.item = item
        self.a, self.b = item["rows"]
        self.sides = load(root, i, item)
        self.renderer = renderer
        t = self.sides[0]["t"]
        self.duration = t[-1]
        self.root = gaussian_filter1d(
            np.mean([s["q"][:, :2] for s in self.sides], axis=0), 44, axis=0, mode="nearest"
        )
        self.sign = 1 if self.a["start_xy"][0] > 0 else -1
        self.right = self.a["chosen"].endswith("_right")
        self.hand = "右" if self.right else "左"

    def camera(self, t, close):
        idx = int(np.clip(round(t * 200), 0, len(self.root) - 1))
        r = self.root[idx]
        high = np.exp(-(((t - self.a["strike_s"]) / 0.39) ** 2))
        # The very same smoothed camera is used for both counterfactuals.
        target = np.r_[r, 0.91 + 0.39 * high]
        delta = np.array([-1.32 * self.sign, -4.11, 1.08])
        if close:
            delta = np.array([-1.94 * self.sign, -3.28, 0.72])
        return target + delta, target, 42.0

    def frame(self, t, rate, freeze=False):
        im = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(im)

        def text(x, y, value, size, color=ICE, style="regular", anchor="lm"):
            draw.text((x, y), value, font=face(size, style), fill=color, anchor=anchor)

        def line(x1, y1, x2, y2, fill, width=1):
            draw.line((x1, y1, x2, y2), fill=fill, width=width)

        view = self.camera(t, rate < 1.0)
        hit = self.a["strike_s"]
        first = self.item["first_command_change"]
        for j, (trace, row) in enumerate(zip(self.sides, (self.a, self.b), strict=True)):
            x, b = sample(trace, t)
            # The existing doubles renderer has two mesh slots. Keep the
            # unused mesh outside the arena, including its shadow map.
            outside = x.copy()
            outside[:3] = [300, 300, -100]
            poses = [outside, x] if self.right else [x, outside]
            # Interpolate each flight up to the measured impact separately.
            # A single line across the impulse would round off the turn.
            if abs(t - hit) < 0.005:
                from .video_flight import rk4

                speed = row["incoming"] if t < hit else row["outgoing"]
                dx, v = rk4(np.array(speed), t - hit, k=row["physical_drag"])
                b = np.r_[row["point"] + dx, v]
            rgb, mat = self.renderer.render(poses, b, view)
            tile = Image.fromarray(rgb)
            dot = ImageDraw.Draw(tile)
            if t < row["strike_s"] + 0.11:
                pt = project(mat, b[None, :3], *TILE)[0]
                px, py = pt
                if 0 < px < TILE[0] and 0 < py < TILE[1]:
                    dot.ellipse((px - 10, py - 10, px + 10, py + 10), outline="#E7FB8D", width=2)
            left = 800 * j
            im.paste(tile, (left, 86))
            m = int(np.clip(round(t * 200), 0, len(trace["t"]) - 1))
            color = (CYAN, LIME)[j]
            line(left + 30, 763, left + 30, 811, color, 6)
            text(left + 51, 786, ("原控制器", "落地 PPO")[j], 31, color, "bold")
            text(left + 247, 785, "水平速度", 20, MUTED)
            text(left + 342, 785, f"{np.linalg.norm(trace['v'][m, :2]):.2f}", 24, ICE, "digits")
            text(left + 413, 785, "m/s", 19, MUTED)
            text(left + 504, 785, "骨盆高度", 20, MUTED)
            text(left + 599, 785, f"{trace['q'][m, 2]:.2f}", 24, ICE, "digits")
            text(left + 670, 785, "m", 19, MUTED)
            outcome = None
            fallen = row.get("first_fall_s")
            if fallen is not None and t >= fallen:
                outcome, fill = "摔倒", CORAL
            elif t >= self.duration - 0.08:
                outcome, fill = ("恢复站稳", LIME) if row["stable"] else ("未站稳", CORAL)
            if outcome:
                cx = left + 400
                draw.rounded_rectangle((cx - 99, 650, cx + 99, 708), radius=13, fill=INK)
                text(cx, 678, outcome, 30, fill, "bold", "mm")
        line(799, 86, 799, 734, INK, 4)
        text(31, 41, "G1", 36, CYAN, "digits")
        line(107, 24, 107, 62, "#526274", 2)
        text(135, 41, f"{self.hand}手后撤跳杀", 32, ICE, "bold")
        text(389, 42, f"样本 {self.index:02d}   /   {self.a['seed']}", 21, MUTED)
        m = self.a
        stage = "准备"
        if t > 0.18:
            stage = "助跑"
        if t >= m["takeoff_s"]:
            stage = "双脚腾空"
        if t >= hit:
            stage = "触拍"
        if t >= first:
            stage = "空中调整"
        if t >= m["touchdown_s"]:
            stage = "落地恢复"
        color = LIME if t >= first else ICE
        text(1032, 41, stage, 27, color, "bold", "mm")
        text(
            1318,
            42,
            ("末帧定格" if freeze else "原速  1×" if rate == 1.0 else f"慢放  {rate:g}×"),
            23,
            MUTED,
            "bold",
            "rm",
        )
        text(1564, 42, f"{t:05.3f} s", 26, ICE, "digits", "rm")
        line(32, 827, 1568, 827, "#243849", 1)
        gap = 1000 * (first - hit)
        note = f"两侧指令相同至触拍后 {gap:.0f} ms" if t < first else f"触拍后 {gap:.0f} ms 右侧切换落地策略"
        text(30, 861, note, 23, color, "bold")
        text(844, 861, f"起跳前位移  {m['approach_m']:.2f} m", 22, ICE, anchor="mm")
        text(1188, 861, f"峰值  {m['peak_mps']:.2f} m/s", 22, ICE, anchor="mm")
        text(
            1572,
            861,
            (f"出球  {m['impact_speed']:.1f} m/s" if t >= hit else "同一来球"),
            22,
            ICE,
            anchor="rm",
        )
        line(0, H - 3, int(W * t / self.duration), H - 3, color, 5)
        return im


def render(args):
    rows = json.loads((args.source / "metrics.json").read_text())
    if not rows:
        raise ValueError("Empty intervention list")
    clips = []
    renderer = Render(*TILE, ["left", "right"], args.aa)
    for i, item in enumerate(rows, 1):
        clips.append(Scene(args.source, i, item, renderer))
    if args.preview:
        args.out.mkdir(parents=True, exist_ok=False)
        for i, clip in enumerate(clips):
            for j, (t, rate) in enumerate(
                [(0.18, 1.0), (clip.a["strike_s"], 1.0), (clip.a["touchdown_s"], 0.5), (clip.duration, 1.0)]
            ):
                im = clip.frame(t, rate, t >= clip.duration)
                im.resize((960, 540), Image.Resampling.LANCZOS).save(args.out / f"{i}_{j}.jpg", quality=94)
        return
    frames = []
    hits = []
    for i, clip in enumerate(clips):
        stages = [(0.0, 1.0)]
        if i == 0 and args.slow:
            stages.append((clip.a["takeoff_s"] - 0.19, 0.50))
        for start, rate in stages:
            shot = clip.a
            hits.append(
                dict(
                    time=(shot["strike_s"] - start) / rate + len(frames) / args.fps,
                    approach=shot["impact_speed"],
                    point=shot["point"],
                )
            )
            frames.extend(
                (clip, start + dt, rate, False) for dt in timeline(clip.duration - start, args.fps, rate)
            )
            frames.extend([(clip, clip.duration, rate, True)] * int(args.fps * 0.91))
    duration = len(frames) / args.fps
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory() as d:
        wav = Path(d) / "hits.wav"
        wavfile.write(wav, 48000, soundtrack(dict(hits=hits), [(0, duration, 1, 0)], duration))
        cmd = encoder(W, H, args.fps, wav, args.out)
        cmd[cmd.index("-crf") + 1] = "18"
        cmd[cmd.index("-threads") + 1] = "4"
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for i, (clip, t, rate, hold) in enumerate(frames):
                process.stdin.write(clip.frame(t, rate, hold).tobytes())
                if i % 180 == 0:
                    print(i, len(frames), flush=True)
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--aa", type=int, default=2)
    p.add_argument("--slow", action="store_true")
    p.add_argument("--preview", action="store_true")
    render(p.parse_args())
