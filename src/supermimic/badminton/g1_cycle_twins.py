"""Matched input test of the deployed receiver, including rejected feeds.

One paired sample is the same two robots, initial poses, noise seed and
shuttle position. Change only launch velocity. Score movement in world
coordinates between the initial stance and physical contact, never from
the nominal action name or its intended endpoint.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .g1_cycle_evidence import read


def response(row):
    side = int(row["opening"][0] < 0)
    decision = row["decisions"][0]
    if decision["side"] != side or decision["state"] != row["opening"]:
        raise ValueError("First observed flight does not match launch")
    first = row["cycles"][0] if row["cycles"] else {}
    shot = decision["shot"]
    planned = first.get("planned", False)
    if planned and (first["side"] != side or first["shot"] != shot or not shot):
        raise ValueError("Opening impact mismatched")
    travel = None
    if planned:
        x0 = row["stances"][side]["start"][0]
        travel = (first["root_at_hit"][0] - x0) * (1 - 2 * side)
        if not np.isfinite(travel):
            raise ValueError("Invalid physical displacement")
    success = bool(planned and first["legal"] and first["stable"])
    if first.get("bilateral_cycle") and not success:
        raise ValueError("Bilateral jump must be a legal stable return")
    return dict(
        shot=shot,
        cross=bool(row["nets"]),
        contact=bool(first),
        legal=bool(planned and first["legal"]),
        success=success,
        jump=bool(first.get("bilateral_cycle")),
        toward_net_m=travel,
        nets=row["nets"],
        finish=row["stable"] and row["fault"] in ("net", "double_hit", "ground"),
    )


def compare(short, deep, *, verify=False):
    def by_id(rows):
        mapping = {(r["key"], r["seed"]): r for r in rows}
        if not mapping or len(mapping) != len(rows):
            raise ValueError("Expected unique, nonempty pairs")
        return mapping

    a, b = map(by_id, (short, deep))
    if a.keys() != b.keys():
        raise ValueError("Cannot discard unmatched trials")
    result = []
    counts = Counter()
    for key, seed in sorted(a):
        x, y = a[key, seed], b[key, seed]
        if not x["stances"] or x["stances"] != y["stances"]:
            raise ValueError("The same receiver must start at the same pose")
        if x["opening"][:3] != y["opening"][:3] or x["opening"][3:] == y["opening"][3:]:
            raise ValueError("Only flight velocity may change")
        if verify:
            from .g1_cycle_native import TWINS, twin_feed

            for r, zone in zip((x, y), TWINS, strict=True):
                expected = twin_feed(key.rsplit("_", 1)[-1], seed, zone)
                if not np.array_equal(r["opening"], expected):
                    raise ValueError("Unexpected feed geometry")
        u, v = map(response, (x, y))
        for name, trial in (("short", u), ("deep", v)):
            counts[name + "_choice"] += int(bool(trial["shot"]))
            for field in ("contact", "cross", "legal", "success", "jump", "finish"):
                counts[name + "_" + field] += int(trial[field])
        selected = bool(u["shot"] and v["shot"])
        changed = selected and u["shot"] != v["shot"]
        forward, back = u["toward_net_m"], v["toward_net_m"]
        opposite = forward is not None and back is not None and forward >= 0.5 and back <= -0.5
        both = u["success"] and v["success"]
        responsive = both and opposite
        high = responsive and v["jump"]
        for name, flag in (
            ("selected", selected),
            ("different_shots", changed),
            ("both_contact", u["contact"] and v["contact"]),
            ("opposite", opposite),
            ("both_success", both),
            ("responsive", responsive),
            ("with_jump", high),
            ("both_end8", u["finish"] and v["finish"] and min(u["nets"], v["nets"]) >= 8),
        ):
            counts[name] += int(flag)
        result.append(dict(key=key, seed=seed, short=u, deep=v, opposite=opposite, responsive=responsive))
    return dict(pairs=len(result), counts=dict(counts), rows=result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("short", type=Path)
    p.add_argument("deep", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    configs = []
    for path, zone in ((args.short, "twin_drop"), (args.deep, "twin_clear")):
        cfg = json.loads((path / "summary.json").read_text())["config"]
        if cfg.pop("zone") != zone or cfg.get("opening"):
            raise ValueError("Use paired test zones without a forced launch")
        for k in ("out", "workers"):
            cfg.pop(k, None)
        configs.append(cfg)
    if configs[0] != configs[1]:
        raise ValueError("Controller and simulation settings must be identical")
    output = compare(read(args.short), read(args.deep), verify=True)
    if output["pairs"] != len(configs[0]["keys"]) * configs[0]["trials"]:
        raise ValueError("Incomplete paired experiment")
    if args.out:
        args.out.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n")
    print(output["pairs"], output["counts"])


if __name__ == "__main__":
    main()
