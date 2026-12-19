"""Generate a self-contained, paired shot-selection diagnostic from native trials."""

import argparse
import json
from pathlib import Path

from supermimic.badminton.g1_cycle_evidence import key, paired, read


def compact(r):
    state = (
        5
        if r.get("fall")
        else 4
        if r.get("bilateral_cycle")
        else 3
        if r.get("return_stable")
        else 2
        if r.get("contact")
        else 1
        if r.get("chosen")
        else 0
    )
    takeoff = r.get("takeoff_s") is not None
    return [
        state,
        int(bool(r.get("contact"))),
        round(r["approach_m"], 3) if takeoff else None,
        round(r["flight_s"], 3) if takeoff else None,
        round(r["impact_speed"], 2) if r.get("contact") else None,
    ]


def one(reference, candidate, names):
    before = read(reference)
    after = read(candidate)
    paired(before, after, samples=1)
    rows = []
    current = {key(r): r for r in after}
    regions = {"front": "前场", "middle": "中场", "deep": "后场", "loft": "高球"}
    for r in before:
        x, y, _ = r["untouched_landing"]
        rows.append(
            [r["seed"], round(x, 4), round(y, 4), regions[r["zone"]], compact(r), compact(current[key(r)])]
        )
    rows.sort(key=lambda r: ["前场", "中场", "后场", "高球"].index(r[3]))
    first = next((i for i, r in enumerate(rows) if r[5][0] == 4 and r[4][0] != 4), 0)
    return dict(name=names[0], arms=names[1:], first=first, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pair",
        nargs=5,
        action="append",
        required=True,
        metavar=("NAME", "BASE", "VARIANT", "FILE1", "FILE2"),
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    planes = [one(Path(a), Path(b), names) for *names, a, b in args.pair]
    text = json.dumps(planes, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_name("court-coverage.html").read_text()
    data = template.replace("__G1_SHOTS__", text)
    if len(data.encode("utf8")) > 990000:
        raise ValueError("Split into smaller reports")
    args.out.write_text(data)
