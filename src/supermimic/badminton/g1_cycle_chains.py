"""What happens to the same player after a successful return or jump smash?

Descriptive counts only. Conditioning on an opponent's reply selects a
different set of opportunities for each policy, so compare these alongside
the unconditional number of successful sequences per original opening.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .g1_cycle_evidence import read


def count(rows):
    def columns():
        return dict(
            completed=0, opportunity=0, planned=0, contact=0, returned=0, jump_again=0, games_with_return=0
        )

    stats = {k: columns() for k in ("after_return", "after_run", "after_jump")}
    for row in rows:
        decisions = row["decisions"]
        cycles = row["cycles"]
        successes = set()
        for i, shot in enumerate(cycles):
            if not (shot.get("planned") and shot.get("legal") and shot.get("stable")):
                continue
            keys = ["after_return"]
            if shot["approach_m"] >= 0.8:
                keys.append("after_run")
            if shot["bilateral_cycle"]:
                keys.append("after_jump")
            for key in keys:
                stats[key]["completed"] += 1
            # A smash winner, net fault, unconfirmed time limit or an
            # opposing shot that went out creates no new receiving duty.
            if i + 1 >= len(cycles) or i + 2 > row["nets"] or not cycles[i + 1].get("legal"):
                continue
            side = shot["side"]
            if cycles[i + 1]["side"] == side:
                raise ValueError("Expected alternating legal shots")
            event = decisions[i + 2] if i + 2 < len(decisions) else {}
            planned = event.get("side") == side and bool(event.get("shot"))
            next_hit = cycles[i + 2] if i + 2 < len(cycles) else {}
            hit = planned and next_hit.get("side") == side and next_hit.get("planned", False)
            returned = bool(hit and next_hit.get("legal") and next_hit.get("stable"))
            for key in keys:
                out = stats[key]
                out["opportunity"] += 1
                out["planned"] += int(planned)
                out["contact"] += int(hit)
                out["returned"] += int(returned)
                out["jump_again"] += int(returned and next_hit["bilateral_cycle"])
                if returned:
                    successes.add(key)
        for key in successes:
            stats[key]["games_with_return"] += 1
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = []
    for path in args.games:
        rows = read(path)
        data = dict(run=path.name, games=len(rows), **count(rows))
        summary.append(data)
        print(json.dumps(data, allow_nan=False))
    if args.out:
        with args.out.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
