"""Paired evaluation of complete attempts, grouped by random seed.

Do not match one policy's hits to the other policy's hits. Every launch,
including a rejection, stays in both denominators. Repeated severity levels
or court zones sharing the same motor disturbance stay in one bootstrap unit.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TRIAL = ("chosen", "contact", "cross", "inside", "return_stable", "bilateral_cycle", "cycle_01", "fall")
MATCH = (
    "nets",
    "stable",
    "stable8",
    "both",
    "bilateral_cycles",
    "timeout",
    "finished8",
    "finished20",
    "finished_both",
    "unreturned",
    "finished8_both_jumps",
    "finished8_both_move",
    "finished8_both_wide",
    "finished8_both_jump_01",
    "large_approaches",
)
INITIAL = (
    "initial_ball",
    "start_xy",
    "start_yaw",
    "physical_drag",
    "response_lag",
    "motor_amplitude",
    "initial_velocity",
    "initial_joint_noise",
    "opening",
    "stances",
)


def read(source):
    if source.is_dir():
        with (source / "results.jsonl").open() as stream:
            return [json.loads(line) for line in stream]
    return json.loads(source.read_text())["rows"]


def key(row):
    return row["seed"], row["key"], row.get("level"), row.get("zone")


def values(row, match):
    if match:
        cycles = [c for c in row["cycles"] if c["bilateral_cycle"]]
        from .g1_cycle_diversity import metrics

        finished = row["stable"] and row.get("fault") in ("ground", "net", "double_hit")
        bilateral = finished and row["nets"] >= 8 and {c["side"] for c in cycles} == {0, 1}
        motion = metrics(row)
        audit = row.get("motor_audit") or []
        strict = len(audit) == 2 and all(q.get("joint_excess_rad", np.inf) <= 0.10 for q in audit)
        return [
            row["nets"],
            row["stable"],
            row["stable"] and row["nets"] >= 8,
            row["stable"] and len({c["side"] for c in cycles}) == 2,
            len(cycles),
            row.get("fault") == "end",
            finished and row["nets"] >= 8,
            finished and row["nets"] >= 20,
            finished and len({c["side"] for c in cycles}) == 2,
            row["nets"] == 0,
            bilateral,
            motion["both_move"],
            motion["both_wide"],
            bilateral and strict,
            motion["large"],
        ]
    if row.get("chosen") and not all(
        k in row for k in ("contact", "return_stable", "bilateral_cycle", "fall")
    ):
        raise ValueError("Incomplete physical outcome")
    strict = bool(row.get("bilateral_cycle"))
    if strict and (not row["return_stable"] or row["fall"]):
        raise ValueError("Invalid jump label")
    within = strict and row.get("max_joint_excess_rad", np.inf) <= 0.1
    return [within if k == "cycle_01" else bool(row.get(k)) for k in TRIAL]


SEQUENCES = (
    "games_after_run",
    "games_after_jump",
    "games_repeat_jump",
    "games_after_jump_stable",
)


def sequence_values(game):
    """Count a complete sequence at most once per launch, including misses in the denominator."""
    from .g1_cycle_chains import count

    stats = count([game])
    recovered = stats["after_jump"]["games_with_return"]
    finished = game["stable"] and game.get("fault") in ("ground", "net", "double_hit")
    return [
        stats["after_run"]["games_with_return"],
        recovered,
        bool(stats["after_jump"]["jump_again"]),
        recovered and finished,
    ]


LIMITS = ("self_02", "joint_10", "ground_04", "bounded", "bounded8", "bounded_both8")


def limit_values(game):
    """Apply named screening bands to both robots over the whole point.

    Values are simulation diagnostics. They are not real-world safety limits.
    """
    audit = game.get("motor_audit") or []
    if len(audit) != 2 or any(a.get("hz") != 200 for a in audit):
        raise ValueError("Expected two complete 200 Hz contact logs")
    measured = np.asarray([[a.get(k, np.nan) for k in (
        "self_depth_m", "joint_excess_rad", "ground_depth_m"
    )] for a in audit], dtype=float)
    if not np.isfinite(measured).all() or measured.min() < 0.:
        raise ValueError("Invalid contact or joint maximum")
    fails = measured.max(axis=0) > [.02, .10, .04]
    bounded = not fails.any()
    finish = game["stable"] and game.get("fault") in ("ground", "net", "double_hit")
    long = bool(bounded and finish and game["nets"] >= 8)
    sides = {c["side"] for c in game["cycles"] if c["bilateral_cycle"]}
    return [*fails.tolist(), bounded, long, long and sides == {0, 1}]


def paired(reference, result, *, samples=4000, seed=4187, sequences=False, limits=False):
    if not reference or not result or samples <= 0:
        raise ValueError("Empty comparison")
    base, new = ({key(r): r for r in rows} for rows in (reference, result))
    if len(base) != len(reference) or len(new) != len(result) or base.keys() != new.keys():
        raise ValueError("Expected the same unique set of launch IDs in both runs")
    match = "nets" in reference[0]
    labels = MATCH if match else TRIAL
    if sequences:
        if not match:
            raise ValueError("Sequences require full games")
        labels += SEQUENCES
    if limits:
        if not match:
            raise ValueError("Two-player contact limits require full games")
        labels += LIMITS
    groups = defaultdict(list)
    for k, a in base.items():
        b = new[k]
        if ("nets" in a) != match or ("nets" in b) != match:
            raise ValueError("Cannot mix one-shot tests with rallies")
        if any(a.get(field) != b.get(field) for field in INITIAL):
            raise ValueError("Physical initial conditions differ for " + str(k))
        both = [
            values(row, match)
            + (sequence_values(row) if sequences else [])
            + (limit_values(row) if limits else [])
            for row in (a, b)
        ]
        groups[k[0]].append(both)
    sizes = np.array([len(g) for g in groups.values()])
    totals = np.array([np.sum(g, axis=0, dtype=np.int64) for g in groups.values()])
    delta = totals[:, 1] - totals[:, 0]
    # Draw groups of correlated measurements. Use the actual number of
    # shots in each draw rather than assuming a balanced design.
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, samples, 128):
        ix = rng.integers(len(sizes), size=(min(128, samples - start), len(sizes)))
        means.append(delta[ix].sum(axis=1) / sizes[ix].sum(axis=1)[:, None])
    lo, hi = np.quantile(np.vstack(means), [0.025, 0.975], axis=0)
    x, y = totals.sum(axis=0)
    count = len(base)
    metrics = {
        name: dict(
            reference=int(u),
            candidate=int(v),
            mean_change=float(v - u) / count,
            ci95=[float(lower), float(upper)],
        )
        for name, u, v, lower, upper in zip(labels, x, y, lo, hi, strict=True)
    }
    return dict(attempts=count, seeds=len(groups), samples=samples, bootstrap_seed=seed, metrics=metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--seed", type=int, default=4187)
    p.add_argument("--sequences", action="store_true", help="Include next-return outcomes per opening")
    p.add_argument("--limits", action="store_true", help="Report 200 Hz joint and penetration bands")
    a = p.parse_args()
    summary = paired(
        read(a.reference), read(a.candidate), samples=a.samples, seed=a.seed, sequences=a.sequences, limits=a.limits
    )
    content = json.dumps(summary, indent=2, allow_nan=False)
    if a.out:
        with a.out.open("x") as stream:
            stream.write(content + "\n")
    print(content)
