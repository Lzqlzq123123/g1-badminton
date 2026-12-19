"""Why did the student stay in place on independent feeds?

Recreate a recorded observation with its delay and noise. Compare the point
cloud of all nominal racket centres with the predicted path. Ignoring stroke
lead time is a diagnostic counterfactual only. No controls are executed here.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .g1_cycle import Cycle
from .g1_cycle_frame import Stance
from .g1_cycle_route import load_steps
from .g1_cycle_sensor import Sensor
from .g1_rally import Air


def observation(row, sensor, watch):
    ball = np.array(row["initial_ball"])
    air = Air(0.0, ball[:3], ball[3:], drag=row["physical_drag"])
    last = watch + sensor.refresh
    inputs = air.state(np.arange(last + 1) * 0.01)
    filter_ = sensor.start(row["seed"])
    for tick, position in enumerate(inputs):
        state = filter_.read(tick, position[:3])
        if (
            tick >= watch
            and state is not None
            and filter_.n == row["samples"]
            and np.allclose(state, row["estimated_state"], atol=1.0e-7, rtol=1.0e-7)
        ):
            return tick, filter_.drag
    raise ValueError(f"Cannot reproduce sensor history for {row['seed']}")


def cloud(docs, steps):
    centres = np.array([x["point"] for x in docs])
    homes = np.array([x["home"] for x in docs])
    ends = np.array([x["finish_home"] for x in docs]) - homes
    centres[:, :2] -= homes
    shifts = np.vstack([np.zeros(2)] + [s.offset for s in steps])
    durations = np.array([0] + [s.ticks for s in steps])
    clocks = durations[:, None] + np.array([x["lead"] for x in docs])
    pts = centres[None] + np.pad(shifts, ((0, 0), (0, 1)))[:, None]
    return pts.reshape(-1, 3), (ends[None] + shifts[:, None]).reshape(-1, 2), clocks.ravel()


def classify(path, centres, ticks, radius):
    """Classify the first constraint to relax, keeping the court fixed."""
    if not len(path):
        return "no_time"
    if not len(centres):
        return "coverage"
    d = path[:, :3]
    dist = (centres * centres).sum(1)[:, None] + (d * d).sum(1) - 2.0 * centres @ d.T
    i, t = np.nonzero(dist < radius**2)
    if not len(i):
        return "coverage"
    late = int((ticks[i] - t).min())
    if late <= 0:
        return "risk_filter"
    return "short_12" if late <= 12 else "short_more"


def analyze(data):
    cfg = SimpleNamespace(**data["config"])
    sensor = Sensor.options(cfg)
    if sensor is None or not cfg.relative_starts:
        raise ValueError("Need position sensing and relative starts")
    _, docs = Cycle.load(Path(cfg.model))
    steps = load_steps([Path(x) for x in cfg.footwork or []])
    clouds = {side: cloud([d for d in docs.values() if d["hand"] == side], steps[side]) for side in steps}
    report = {}
    for row in data["rows"]:
        count = report.setdefault(row["zone"], Counter())
        if row["chosen"]:
            count["chosen"] += 1
            continue
        if "estimated_state" not in row:
            count["no_observation"] += 1
            continue
        tick, drag = observation(row, sensor, cfg.watch)
        state = np.array(row["estimated_state"])
        air = Air(0.01 * tick, state[:3], state[3:], drag=drag)
        stop, _ = air.fault()
        clock = np.arange(tick, int(np.ceil(100.0 * stop - 1.0e-8)))
        if not len(clock):
            count["no_time"] += 1
            continue
        path = air.state(clock * 0.01)
        points, end, lead = clouds[docs[row["key"]]["hand"]]
        frame = Stance(np.zeros(2), row["start_xy"], row["start_yaw"])
        centres = frame.global_position(points)
        rest = frame.global_position(np.c_[end, np.zeros(len(end))])
        ok = (centres[:, 0] * state[3] > 0.0) & (abs(centres[:, 1]) < 3.25) & (abs(centres[:, 0]) < 7.2)
        ok &= (rest[:, 0] * np.sign(state[3]) > 0.48) & (abs(rest[:, 0]) < 7.95) & (abs(rest[:, 1]) < 3.65)
        count[classify(path, centres[ok], lead[ok], cfg.reach)] += 1
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    for file in p.parse_args().files:
        print(json.dumps(dict(case=file.stem, zones=analyze(json.loads(file.read_text())))), flush=True)
