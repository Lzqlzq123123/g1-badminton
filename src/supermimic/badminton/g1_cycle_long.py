"""Resolve time-limited exchanges by simulating them again from the serve.

Only cases that reached the clock are recomputed. Closed cases remain in
the denominator. A new run is rejected if an earlier command decision,
contact time or outgoing velocity has changed. Neither a prior decision nor
a trajectory is passed to the new controller.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from . import g1_cycle_match as match
from .g1_cycle_candidates import settings


def verify(old, new):
    if old["fault"] != "end" or any(new.get(k) != old.get(k) for k in ("key", "seed", "opening", "stances")):
        raise ValueError("Different starting point or a previously closed rally")
    if new["duration"] < old["duration"] or new["contacts"] < old["contacts"] or new["nets"] < old["nets"]:
        raise ValueError("Shorter than the previous interval")
    n = old["contacts"]
    if new["velocities"][:n] != old["velocities"] or len(old["velocities"]) != n:
        raise ValueError("Earlier contact changed")
    if len(new["decisions"]) < len(old["decisions"]):
        raise ValueError("Missing observations")
    for i, ev in enumerate(old["decisions"]):
        # There may be a final partially observed feed on the old clock.
        now = new["decisions"][i]
        for k in ("time", "side", "state"):
            if ev.get(k) != now.get(k):
                raise ValueError("Different earlier feed")
        if ev.get("shot") and any(
            ev.get(k) != now.get(k)
            for k in ("shot", "step", "impact", "requested", "predicted", "start", "decision_s")
        ):
            raise ValueError("Changed the selected earlier action")


def run(args):
    started = monotonic()
    summary = json.loads((args.source / "summary.json").read_text())
    cfg = summary["config"].copy()
    rows = [json.loads(s) for s in (args.source / "results.jsonl").read_text().splitlines()]
    expected = [
        (k, cfg["seed"] + 10000 * i + j) for i, k in enumerate(cfg["keys"]) for j in range(cfg["trials"])
    ]
    if summary["n"] != len(rows) or [(r["key"], r["seed"]) for r in rows] != expected:
        raise ValueError("Incomplete source batch")
    cap = cfg["duration"]
    if not cap < args.duration <= 300 or args.workers < 1:
        raise ValueError("Increase the duration to at most 300 seconds")
    idx = [i for i, r in enumerate(rows) if r["fault"] == "end"]
    if any(abs(rows[i]["duration"] - cap) > 0.001 for i in idx):
        raise ValueError("Inconsistent initial time limit")
    cfg.update(duration=args.duration, out=str(args.out), workers=args.workers)
    args.out.mkdir(parents=True, exist_ok=False)
    if idx:
        setup = settings(cfg)
        setup.out = args.out
        match._goals = json.loads(Path(cfg["test_goals"]).read_text()) if cfg.get("test_goals") else None
        match._args = setup
        match._players, match._docs = match.make(setup)
        jobs = [(*expected[i], False) for i in idx]
        with ProcessPoolExecutor(
            min(args.workers, len(idx)), mp_context=multiprocessing.get_context("fork")
        ) as pool:
            for i, r in zip(idx, pool.map(match.run, jobs), strict=True):
                fresh = json.loads(json.dumps(r, default=match.encode, allow_nan=False))
                verify(rows[i], fresh)
                print(fresh["seed"], fresh["nets"], fresh["stable"], fresh["fault"], flush=True)
                rows[i] = fresh

    def histogram(key):
        return np.bincount([r[key] for r in rows]).tolist()

    with (args.out / "results.jsonl").open("w") as fp:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=fp)
    report = dict(
        config=cfg,
        source=str(args.source),
        previous_limit=cap,
        checked_seeds=[rows[i]["seed"] for i in idx],
        n=len(rows),
        elapsed=monotonic() - started,
        standing=sum(r["stable"] for r in rows),
        censored=sum(r["fault"] == "end" for r in rows),
        contacts=histogram("contacts"),
        nets=histogram("nets"),
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("verified", len(idx), "total", len(rows), "still timed out", report["censored"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--workers", default=4, type=int)
    run(parser.parse_args())
