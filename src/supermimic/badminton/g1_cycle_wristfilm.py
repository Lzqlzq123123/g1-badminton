"""Compare two real wrist-control outcomes on a synchronized physics clock."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from .court_film import Overlay, font, soundtrack, timeline
from .court_view import Render, project, sample
from .g1_cycle_measure import check

BG = (7, 20, 34)
INK = (241, 247, 251)
DIM = (152, 184, 206)
GOLD = (253, 192, 104)
AQUA = (96, 231, 215)


def validate(a, b, ta, tb, i, *, timing=False):
    """Require a matched prefix, one changed policy and a measured intervention."""
    policy = "timing_policy" if timing else "followup_rescue"
    if i < 2 or any(a[k] != b[k] for k in ("opening", "seed", "handedness", "stances")):
        raise ValueError("Expected one matched opening")
    settings, aims = [], []
    for config, trace, extra in ((a, ta, False), (b, tb, True)):
        cfg = dict(config["config"])
        cfg.pop("out", None)
        # Single-game execution always uses a lazy book in match.make().
        if cfg.get("trials") == 1 and len(cfg["keys"]) == 1:
            cfg.pop("lazy_motions", None)
        if (
            bool(cfg.pop(policy, None)) != extra
            or config["assisted"]
            or not np.array_equal(trace["serve"], config["opening"])
            or i + 1 >= len(config["hits"])
            or i >= len(config["nets"])
            or i >= len(config["aim"])
        ):
            raise ValueError("Expected unassisted comparison with a legal reply")
        settings.append(cfg)
        aim = dict(config["aim"][i])
        if timing:
            aims.append(aim)
            continue
        if not aim.get("rescue"):
            raise ValueError("Both programs must make a correction")
        aim["rescue"] = dict(aim["rescue"])
        aim["rescue"].pop("effort", None)
        aims.append(aim)
    if (
        settings[0] != settings[1]
        or (not timing and aims[0] != aims[1])
        or a["hits"][:i] != b["hits"][:i]
        or a["aim"][:i] != b["aim"][:i]
    ):
        raise ValueError("Other policies, settings or plans changed")
    side = a["hits"][i]["side"]
    if b["hits"][i]["side"] != side:
        raise ValueError("Inconsistent player")
    if timing:
        old, new = aims
        if (
            any(old[k] != new[k] for k in ("time", "side", "shot", "approach", "start"))
            or old["side"] != side
            or not (a["hits"][i - 1]["time"] <= old["time"] <= new["await_support"]
                    <= old["decision_s"] < new["decision_s"] == new["support_confirmed"]
                    <= new["reserved_until"])
            or not (new["decision_s"] <= new["approach"] <= new["start"]
                    < min(g["hits"][i]["time"] for g in (a, b)))
            or not 0 < old["samples"] < new["samples"]
            or any(g["hits"][i+1]["side"] != 1 - side for g in (a, b))
        ):
            raise ValueError("Expected more observations through support and an identical approach time")
    changes = []
    for j in (0, 1):
        if not np.array_equal(ta[f"initial_{j}"], tb[f"initial_{j}"]):
            raise ValueError("Initial pose or velocity changed")
        key, clock = f"motor_{j}", f"motor_ticks_{j}"
        n = min(len(ta[key]), len(tb[key]))
        xa, xb = ta[clock][:n], tb[clock][:n]
        if len(xa) != n or not np.array_equal(xa, xb) or np.any(np.diff(xa) <= 0):
            raise ValueError("Control clocks changed")
        altered = ta[key][:n] != tb[key][:n]
        ticks = np.flatnonzero(altered.any(1))
        if j != side:
            changes.append(float(xa[ticks[0]] * 0.0005) if len(ticks) else np.inf)
            continue
        if not len(ticks) or ticks[0] == 0:
            raise ValueError("No matched motor prefix")
        start = 15 if a["handedness"][j] == "left" else 22
        columns = np.flatnonzero(altered[ticks[0]])
        if not timing and (columns.min() < start or columns.max() >= start + 7):
            raise ValueError("First change was not confined to the striking arm")
        changes.append(float(xa[ticks[0]] * 0.0005))
    change = changes[side]
    event = aims[0]["decision_s"] if timing else aims[0]["rescue"]["at"]
    if (
        not np.isclose(change, event, atol=1e-9, rtol=0.0)
        or changes[1 - side] <= change
        or (timing and changes[1-side] < min(g["hits"][i]["time"] for g in (a, b)))
    ):
        raise ValueError(
            "Motor change is not synchronized to the first differing correction"
        )
    u, v = [np.asarray(p["hits"][i]["normal"]) for p in (a, b)]
    if not np.allclose([np.linalg.norm(u), np.linalg.norm(v)], 1.0) or not all(
        change < p["hits"][i]["time"] < p["nets"][i]["time"] < p["hits"][i + 1]["time"]
        for p in (a, b)
    ):
        raise ValueError("Invalid face geometry or event order")
    angle = float(np.degrees(np.arccos(np.clip(u @ v, -1.0, 1.0))))
    gap = abs(a["nets"][i]["point"][1] - b["nets"][i]["point"][1])
    return change, angle, gap


class Comparison:
    """Side-by-side prelude. Both cameras use the same view at every tick."""

    def __init__(self, reference, candidate, number, width, aa, fps, *, timing=False):
        self.i = i = number - 1
        self.info, self.data = [], []
        for folder in (reference, candidate):
            audit = folder.with_name(folder.name + "_audit")
            game = json.loads((folder / "metrics.json").read_text())
            check(game, json.loads((audit / "metrics.json").read_text()))
            self.info.append(game)
            with np.load(folder / "pair.npz", allow_pickle=False) as npz:
                self.data.append(dict(npz))
        a, b = self.info
        self.timing = timing
        self.change, self.angle, self.gap = validate(a, b, *self.data, i, timing=timing)
        self.side = a["hits"][i]["side"]
        self.hit = max(g["hits"][i]["time"] for g in self.info)
        self.net = max(g["nets"][i]["time"] for g in self.info)
        self.reply = max(g["hits"][i + 1]["time"] for g in self.info)
        self.size = (width, width * 9 // 16)
        self.s = width / 1600
        self.tile = (width // 2 - 2, int(570 * self.s) // 2 * 2)
        self.engine = Render(*self.tile, a["handedness"], aa)
        self.overlays = [
            Overlay(*self.tile, d, g, "physical")
            for d, g in zip(self.data, self.info, strict=True)
        ]
        for ov in self.overlays:
            ov.s = self.s * 0.72
        self.frames = []
        self.parts = []
        self.fps = fps
        start = max(a["hits"][i - 1]["time"] + 0.02, self.change - 1.48)
        end = min(self.reply + 0.62, *(float(d["t"][-1]) for d in self.data))
        if timing:
            first = a["hits"][i-2]["time"]
            start = max(0., first - .38)
            self.plans = [g["aim"][i] for g in self.info]
            self.both_start = self.plans[1]["approach"]
            self.reply_gap = abs(a["hits"][i+1]["point"][1] - b["hits"][i+1]["point"][1])
            periods = [
                (self.change, 0.50),
                (self.both_start, 0.35),
                (self.hit + 0.08, 0.21),
                (self.net + 0.10, 0.42),
                (self.reply - 0.2, 0.68),
                (end, 0.34),
            ]
        else:
            periods = [
                (self.change - 0.10, 0.65),
                (self.hit + 0.08, 0.09),
                (self.net + 0.10, 0.10),
                (end, 0.35),
            ]
        for stop, rate in periods:
            if stop <= start:
                raise ValueError("No time for a matched view")
            self.parts.append((start, stop, rate, len(self.frames) / fps))
            self.frames.extend(
                (start + dt, rate) for dt in timeline(stop - start, fps, rate)
            )
            start = stop

    def audio(self):
        left, right = [
            soundtrack(g, self.parts, len(self.frames) / self.fps).astype(float)
            for g in self.info
        ]
        return np.clip(
            left * [0.81, 0.19] + right * [0.19, 0.81], -32767, 32767
        ).astype(np.int16)

    def frame(self, t, rate):
        canvas = Image.new("RGB", self.size, BG)
        draw = ImageDraw.Draw(canvas)
        s = self.s

        def label(x, y, value, n=23, col=INK, style="regular", anchor="lm"):
            draw.text(
                (round(x * s), round(y * s)),
                value,
                font=font(round(n * s), style),
                fill=col,
                anchor=anchor,
            )

        def line(x1, y1, x2, y2, col, th=2):
            draw.line(
                (round(x1 * s), round(y1 * s), round(x2 * s), round(y2 * s)),
                fill=col,
                width=max(1, round(th * s)),
            )

        label(38, 36, f"同一开局   /   前 {self.i} 拍相同", 22, AQUA, "bold")
        player = ("蓝方", "红方")[self.side]
        if self.timing:
            u, v = self.plans
            if t < self.change:
                title = f"{player}跳杀落地   ·   何时决定第 {self.i + 1} 拍？"
            elif t < v["decision_s"]:
                title = "左侧已选定回球   ·   右侧继续观察来球与落地支撑"
            elif t < self.both_start:
                title = f"右侧晚决策 {v['decision_s']-u['decision_s']:.2f} 秒   ·   确认双脚支撑"
            elif t < self.hit:
                title = f"两版都从 {self.both_start:.2f} 秒开始接球动作"
            elif t < self.net:
                title = "同一球路起手   ·   两次触球后的飞行轨迹分开"
            elif t < self.reply:
                title = f"第 {self.i + 1} 拍   ·   过网位置横向相差 {self.gap * 100:.1f} 厘米"
            else:
                title = f"第 {self.i + 2} 拍   ·   对方击球点横向相差 {self.reply_gap * 100:.1f} 厘米"
        elif t < self.change:
            title = f"第 {self.i + 1} 拍   ·   {player}助跑起跳"
        elif t < self.hit:
            title = f"触球前约 {1000 * (self.hit - self.change):.0f} ms   ·   两版持拍臂的指令开始不同"
        elif t < self.net:
            title = f"触球时   ·   拍面方向相差 {self.angle:.2f}°"
        else:
            title = f"过网时   ·   羽球的横向位置相差 {self.gap * 100:.2f} cm"
        label(36, 87, title, 36, INK, "bold")
        label(1560, 36, "同步慢放   /   仿真时间", 20, DIM, "regular", "rm")
        label(1560, 88, f"{rate:.2f}×     {t:06.3f} s", 31, INK, "digits", "rm")
        points = [sample(d, t) for d in self.data]
        side = self.side if t < self.hit + 0.08 else 1 - self.side
        reach = self.hit if side == self.side else self.reply
        sign = 1 - 2 * side
        mid = np.mean([q[side, :2] for q, _ in points], axis=0)
        close = np.exp(-(((t - reach) / 0.42) ** 2))
        centre = np.r_[mid, 1.0 + (0.42 * close if side == self.side else 0.0)]
        view = (centre + np.array([1.32 * sign, -4.04, 0.82]), centre, 42.0)
        if self.timing:
            # Both views must include the feet and the high contact point.
            centre[2] = 1.25
            view = (centre + np.array([sign * 1.5, -4.65, .67]), centre, 43.)
        at_net = self.hit + 0.08 <= t < self.net + (0.28 if self.timing else 0.10)
        if at_net:
            centre = np.mean([g["nets"][self.i]["point"] for g in self.info], axis=0)
            view = (centre + np.array([sign * -3.95, 0.0, 0.32]), centre, 34.0)
        # The two measured ball positions are rendered separately. The two
        # frames intentionally have a common camera origin and lens.
        for j, ((q, ball), g, overlay) in enumerate(
            zip(points, self.info, self.overlays, strict=True)
        ):
            img, mat = self.engine.render(q, ball, view)
            tile = Image.fromarray(img)
            overlay.shuttle(tile, mat, t, ball)
            if at_net and t >= self.net:
                # Mark the actual crossing in both traces. Grey is the
                # alternative at the same net plane, not a predicted target.
                pen = ImageDraw.Draw(tile)
                for idx, game in enumerate(self.info):
                    mark = np.asarray(game["nets"][self.i]["point"])
                    px, py = project(mat, mark, *self.tile)
                    col = (GOLD, AQUA)[idx] if idx == j else (188, 193, 193)
                    r = 9 if idx == j else 6
                    pen.ellipse((px - r, py - r, px + r, py + r), outline=col, width=3)
                    pen.line((px, py + r, px, py + 52), fill=col, width=2)
            x0 = 0 if j == 0 else self.size[0] - self.tile[0]
            canvas.paste(tile, (x0, round(143 * s)))
            x = 800 * j
            color = (GOLD, AQUA)[j]
            line(x + 1, 140, x + 798, 140, color, 5)
            names = ("原决策时机", "落地观察策略") if self.timing else ("原补拍策略", "对打数据蒸馏后")
            label(x + 33, 753, names[j], 29, color, "bold")
            label(
                x + 762,
                753,
                f"整局过网 {g['net_crossings']} 次",
                23,
                INK,
                "regular",
                "rm",
            )
            line(x + 34, 789, x + 764, 789, (44, 70, 88))
            hit = g["hits"][self.i]
            v = np.asarray(hit["outgoing"])
            pos = g["nets"][self.i]["point"]
            metrics = (
                ("触球高度", f"{hit['point'][2]:.2f} m"),
                ("出球速度", f"{np.linalg.norm(v):.2f} m/s"),
                ("过网横坐标", f"{pos[1]:+.3f} m"),
            )
            reveal = (self.hit, self.hit, self.net)
            if self.timing:
                plan = self.plans[j]
                decision = plan["decision_s"]
                metrics = (
                    ("决策时间", f"{decision:.2f} s"),
                    ("来球观测次数", str(plan["samples"])),
                    ("接球动作开始", f"{self.both_start:.2f} s"),
                )
                reveal = (decision, decision, self.both_start)
            for col, (name, value) in enumerate(metrics):
                u = x + 34 + 253 * col
                label(u, 818, name, 20, DIM)
                show = t >= reveal[col]
                label(
                    u, 863, value if show else "—", 28, INK if show else DIM, "digits"
                )
        return canvas
