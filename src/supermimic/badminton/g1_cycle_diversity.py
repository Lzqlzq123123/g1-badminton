"""Penalise nearby recent receive locations and measure actual running.

The controller uses causal estimates in world coordinates. The examiner
uses the measured base locations, not the request or the nominal footstep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def repetition(points, history):
    if not history:
        return np.zeros(len(points))
    # Three hand widths or one change in body posture should not suffice to
    # make a virtually identical intercept count as a new part of the court.
    recent = np.asarray(history[-9:])[:, :3]
    d = (points[:, None, :] - recent) / np.array([0.61, 0.76, 0.55])
    proximity = np.exp(-0.5 * np.square(d).sum(-1))
    weight = 0.88 ** np.arange(len(recent) - 1, -1, -1)
    return np.log1p(proximity @ weight)


def metrics(row):
    selected = [c for c in row["cycles"] if c.get("planned") and c.get("legal")]
    large = [c for c in selected if c.get("approach_m", 0.0) >= 0.8]
    spans = []
    travelled = []
    by_hand = []
    distinct = set()
    for side in range(2):
        actions = [c for c in large if c["side"] == side]
        by_hand.append(len(actions))
        points = np.array([c["root_at_launch"][:2] for c in actions])
        span = 0.0
        if len(points) > 1:
            span = float(np.linalg.norm(points[:, None] - points, axis=-1).max())
        spans.append(span)
        travelled.append(sum(c["approach_m"] for c in actions))
        distinct.update((side, c["shot"]) for c in actions)
    closed = row.get("fault") in ("ground", "net", "double_hit") and row["stable"]
    long = closed and row["nets"] >= 8
    return dict(
        large=len(large),
        large_types=len(distinct),
        by_side=by_hand,
        max_span=spans,
        metered_approach=travelled,
        both_move=int(long and min(by_hand) > 0),
        both_wide=int(long and min(spans) >= 1.0),
    )


def summary(rows):
    m = list(map(metrics, rows))
    return dict(
        points=len(rows),
        **{k: sum(a[k] for a in m) for k in ("large", "large_types", "both_move", "both_wide")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="+", type=Path)
    for path in p.parse_args().source:
        with (path / "results.jsonl").open() as records:
            print(path.name, json.dumps(summary([json.loads(s) for s in records])))
