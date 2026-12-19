"""Re-simulate paired landing decisions and verify the identical motor prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import g1_cycle_native as native
from .g1_cycle_bundle import FILES, REPEATED, check, resolve_assets


def verify(rows, traces):
    before, after = rows
    for k in (
        "seed",
        "key",
        "level",
        "initial_ball",
        "chosen",
        "scheduled",
        "strike_s",
        "outgoing",
        "landing",
    ):
        if k not in before or before[k] != after.get(k):
            raise ValueError("Changed flight or initial condition: " + k)
    if not before["contact"] or not after["contact"]:
        raise ValueError("Need an actual paired impact")
    a, b = traces
    if not all(np.array_equal(a[key], b[key]) for key in ("t", "ball", "arc")):
        raise ValueError("Changed time or ball trajectory")
    diff = np.flatnonzero(np.any(a["ctrl"] != b["ctrl"], axis=1))
    if not len(diff):
        raise ValueError("No difference in motor commands")
    idx = int(diff[0])
    start = a["t"][idx]
    if start < max(before["strike_s"], before["scheduled"] + 0.09) - 1e-9:
        raise ValueError("Changed a control command before the landing decision")
    digest = hashlib.sha256()
    for key in ("q", "v", "ctrl", "sole", "load"):
        # At a sample tick the command is issued before the subsequent mj_step.
        end = idx if key == "ctrl" else idx + 1
        if not np.array_equal(a[key][:end], b[key][:end]):
            raise ValueError("Changed a state before the first control change")
        digest.update(a[key][:end].tobytes())
    return dict(
        first_command_change=float(start),
        prefix_sha256=digest.hexdigest(),
        flight_sha256=hashlib.sha256(a["ball"].tobytes()).hexdigest(),
    )


def collect(bundle, out, cases, tests):
    manifest = check(bundle)
    data = []
    for name in cases:
        case = manifest["cases"][name]
        if case["kind"] != "trials":
            raise ValueError("Choose a single-receiver trial preset")
        data.append(resolve_assets(bundle, manifest, case["config"]))
    ignored = {"landing_policy", "workers", "out"}
    if any(data[0].get(k) != data[1].get(k) for k in set(data[0]) | set(data[1]) if k not in ignored):
        raise ValueError("Presets differ beyond the landing controller")
    if data[0].get("landing_policy") or not data[1].get("landing_policy"):
        raise ValueError("Specify baseline then post-swing policy")
    paired = [[] for _ in tests]
    for cfg in data:
        for key in FILES | REPEATED:
            if cfg.get(key):
                cfg[key] = [Path(s) for s in cfg[key]] if key in REPEATED else Path(cfg[key])
        jobs = native.prepare(SimpleNamespace(**cfg))
        for i, (seed, level) in enumerate(tests):
            selections = [item for item in jobs if item[1] == seed and item[2] == level]
            if len(selections) != 1:
                raise ValueError("Need one unique job per seed and level")
            trace = {}
            row = native.run(selections[0], trace=trace)
            paired[i].append((row, trace))
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for pair in paired:
        rows, traces = zip(*pair, strict=True)
        summary = verify(rows, traces)
        item = dict(cases=cases, rows=rows, **summary)
        results.append(item)
        print(rows[0]["seed"], rows[0]["level"], rows[0]["fall"], rows[1]["fall"], summary, flush=True)
        with (out / f"run_{len(results):02d}.npz").open("xb") as fp:
            np.savez_compressed(fp, **{key: np.stack([t[key] for t in traces]) for key in traces[0]})
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cases", nargs=2, default=["landing11test", "landing12test"])
    p.add_argument("--seed", nargs="+", type=int, required=True)
    p.add_argument("--level", type=float, default=1.48)
    args = p.parse_args()
    collect(args.bundle, args.out, args.cases, [(s, args.level) for s in args.seed])
