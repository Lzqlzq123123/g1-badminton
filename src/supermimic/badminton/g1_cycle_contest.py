"""Evaluate a competitive candidate on both sides of identical unseen feeds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def index(rows):
    by_seed = {(r["seed"], r["key"]): r for r in rows}
    if not by_seed or len(by_seed) != len(rows):
        raise ValueError("Expected unique nonempty launches")
    return by_seed


def compare(near, far, *, draws=5000):
    a, b = index(near), index(far)
    if a.keys() != b.keys():
        raise ValueError("Different experiments")
    w = np.zeros((len(a), 2), int)
    ends = Counter()
    skills = np.zeros((2, 4), dtype=int)
    for i, key in enumerate(sorted(a)):
        if any(a[key].get(k) != b[key].get(k) for k in ("opening", "stances")):
            raise ValueError("Different initial states")
        for seat, row in enumerate((a[key], b[key])):
            ends[row["decision"]] += 1
            who = row["winner"]
            if who is not None:
                w[i, int(who != seat)] += 1
            for team in range(2):
                side = seat ^ team
                skills[team, 0] += row["side_ok"][side]
                for c in row["cycles"]:
                    if c.get("side") != side or not c.get("legal"):
                        continue
                    skills[team, 1] += 1
                    skills[team, 2] += int(c.get("bilateral_cycle", False))
                    skills[team, 3] += int(c.get("approach_m", 0.0) >= 0.8)
    # The pair, including any invalid serve or timeout, is the sampling unit.
    gain = 0.5 * (w[:, 0] - w[:, 1])
    rng = np.random.default_rng(1763)
    boot = np.concatenate(
        [gain[rng.integers(len(w), size=(min(128, draws - j), len(w)))].mean(1) for j in range(0, draws, 128)]
    )
    return dict(
        games=2 * len(w),
        pairs=len(w),
        wins=w.sum(0).tolist(),
        sweeps=(w == 2).sum(0).tolist(),
        split=int((w == 1).all(1).sum()),
        timeouts=ends["end"],
        reasons=dict(ends),
        labels=["standing", "legal", "bilateral_cycle", "large"],
        performance=skills.tolist(),
        point_difference=float(gain.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def evaluate(near, far):
    configs = [json.loads((path / "summary.json").read_text())["config"] for path in (near, far)]
    if not all(cfg.get("play") == "duel" and cfg.get("duel_split") for cfg in configs):
        raise ValueError("Expected separate policies in both games")
    left, right = configs
    if (left.get("duel_policy"), left.get("duel_other")) != (
        right.get("duel_other"),
        right.get("duel_policy"),
    ):
        raise ValueError("Opponent policies have not been swapped")
    for k in set(left) | set(right):
        if k not in ("duel_policy", "duel_other", "workers", "out") and left.get(k) != right.get(k):
            raise ValueError("Different evaluation settings for " + k)
    data = [list(map(json.loads, (p / "results.jsonl").read_text().splitlines())) for p in (near, far)]
    if len(data[0]) != len(left["keys"]) * left["trials"]:
        raise ValueError("Incomplete contest")
    return compare(*data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("near", type=Path)
    ap.add_argument("far", type=Path)
    args = ap.parse_args()
    print(json.dumps(evaluate(args.near, args.far), indent=2))
