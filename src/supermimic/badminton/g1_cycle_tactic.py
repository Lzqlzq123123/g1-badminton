"""Learn practice placements from the measured outcome of earlier rallies.

Empirical action values condition on the current stroke and requested return.
A decision gets credit only for observed subsequent crossings and a controlled
recovery. A miss remains a zero, and rare actions shrink towards the prior.
The table only changes the request sent to the motor policy.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def examples(row):
    for i, event in enumerate(row["decisions"]):
        goal = event.get("aim")
        if goal is None or not event.get("shot"):
            continue
        steps = max(0, row["nets"] - i)
        # Weight two subsequent interactions more than the current strike.
        value = 0.15 * float(steps >= 1) + 0.36 * float(steps >= 2) + 0.28 * float(steps >= 3)
        value += 0.12 * float(steps >= 4) + 0.09 * float(steps >= 2 and row["stable"])
        if not row["stable"]:
            value *= 0.78
        yield event["shot"], goal["receiver"], value


def fit(paths, prior=14.0):
    if not prior > 0.0:
        raise ValueError("Use a positive prior")
    cases = defaultdict(list)
    count = 0
    for path in paths:
        with path.open() as f:
            for line in f:
                count += 1
                for shot, receiver, y in examples(json.loads(line)):
                    cases[shot, receiver].append(y)
    if not cases:
        raise ValueError("There are no placement examples")
    result = {}
    for (shot, receiver), scores in sorted(cases.items()):
        avg = (sum(scores) + 0.60 * prior) / (len(scores) + prior)
        result.setdefault(shot, {})[receiver] = dict(count=len(scores), value=avg)
    return dict(version=1, episodes=count, prior=prior, actions=result)


class Placement:
    def __init__(self, path, gain):
        config = json.loads(path.read_text())
        if config["version"] != 1 or not np.isfinite(gain) or gain < 0.0:
            raise ValueError("Invalid placement model")
        self.values = config["actions"]
        self.gain = gain

    def bias(self, shot, receivers):
        values = self.values.get(shot, {})
        return self.gain * np.array([0.6 - values.get(name, {}).get("value", 0.6) for name in receivers])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=float, default=14.0)
    args = parser.parse_args()
    config = fit(args.samples, args.prior)
    args.out.write_text(json.dumps(config, indent=2, allow_nan=False))
    print("episodes", config["episodes"], "contexts", len(config["actions"]))
