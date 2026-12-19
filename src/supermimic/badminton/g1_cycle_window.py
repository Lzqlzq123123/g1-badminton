"""Diagnose why an independent court feed had no selected approach.

Read-only, offline. Reconstruct the last delayed estimate and its own drag,
then compare all contact times, with and without the real preparation time.
A geometrically possible contact is not a claim of a successful return.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from .g1_cycle import Cycle
from .g1_cycle_access import cloud, observation
from .g1_cycle_route import load_steps, playable
from .g1_cycle_sensor import Sensor
from .g1_rally import Air


class ReachSet:
    """Candidate centres in a translating and rotating stance frame."""

    def __init__(self, docs, steps):
        motions = [SimpleNamespace(offset=s, ticks=n) for s, n in steps]
        self.centres, self.land, self.duration = cloud(docs, motions)
        self.tree = cKDTree(self.centres)

    def margin(self, path, start_xy, yaw, direction, radius):
        """Best slack (ticks), negative if late. None means no geometry."""
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        local = np.asarray(path, dtype=float).copy()
        local[:, :2] = (local[:, :2] - start_xy) @ rot
        near = self.tree.query_ball_point(local, radius)
        ids = np.asarray([i for hits in near for i in hits], dtype=int)
        if not len(ids):
            return None
        ticks = np.repeat(np.arange(len(local)), [len(hits) for hits in near])
        centre = self.centres[ids, :2] @ rot.T + start_xy
        land = self.land[ids] @ rot.T + start_xy
        valid = playable(centre, land, direction)
        valid &= np.linalg.norm(local[ticks] - self.centres[ids], axis=1) < radius
        if not np.any(valid):
            return None
        return int((ticks - self.duration[ids])[valid].max())


def classify(slack):
    if slack is None:
        return "geometry"
    if slack >= 0:
        return "filtered"
    if slack >= -10:
        return "late_1_10"
    return "late_11_30" if slack >= -30 else "late_31_plus"


def reconstruct(row, sensor, watch):
    """Replay sensor samples, verifying the estimate before extrapolating."""
    tick, drag = observation(row, sensor, watch)
    estimate = np.asarray(row["estimated_state"])
    air = Air(tick * 0.01, estimate[:3], estimate[3:], drag=drag)
    grid = np.arange(tick, int(np.ceil(air.fault()[0] * 100 - 1e-8)))
    path = air.state(grid * 0.01)[:, :3] if len(grid) else np.empty((0, 3))
    return tick, path, np.sign(estimate[3])


def diagnose(data):
    config = SimpleNamespace(**data["config"])
    sensor = Sensor.options(config)
    if sensor is None or not config.relative_starts:
        raise ValueError("Requires position sensing and portable starts")
    student, docs = Cycle.load(Path(config.model))
    del student
    steps = load_steps([Path(p) for p in config.footwork or []], calibration=getattr(config, "step_calibration", 0.0))
    tables = {
        side: ReachSet(
            [d for d in docs.values() if d["hand"] == side],
            [(s.offset, s.ticks) for s in motions],
        )
        for side, motions in steps.items()
    }
    groups = {}
    for row in data["rows"]:
        if row.get("chosen"):
            continue
        stats = groups.setdefault(row["zone"], Counter())
        if row.get("feed_fault"):
            stats["feed_fault"] += 1
        elif "estimated_state" not in row:
            stats["no_estimate"] += 1
        else:
            _, path, direction = reconstruct(row, sensor, config.watch)
            if not len(path):
                stats["no_time"] += 1
                continue
            hand = docs[row["key"]]["hand"]
            remaining = tables[hand].margin(
                path, row["start_xy"], row["start_yaw"], direction, config.reach
            )
            stats[classify(remaining)] += 1
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    args = parser.parse_args()
    for name in args.source:
        print(name.stem, json.dumps(diagnose(json.loads(name.read_text())), sort_keys=True), flush=True)
