"""Quantify running, takeoff, racket contact, wrist motion and landing from a verified rally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def wrist_range(t, q, contact, hand, window=0.24):
    """Excursion of roll, pitch and yaw in the final window before impact."""
    if hand not in ("left", "right") or window <= 0:
        raise ValueError("Invalid arm or time span")
    idx = 7 + (19 if hand == "left" else 26)
    points = (t <= contact) & (t >= contact - window)
    if points.sum() < 2:
        raise ValueError("Insufficient pre-contact encoder history")
    return np.ptp(q[points, idx : idx + 3], axis=0)


def check(info, report):
    required = ["max_ball_error", "max_motor_q_error"]
    if info.get("fault") == "fall":
        if (
            report.get("fault") != "fall"
            or not any(report.get("during_falls", []))
            or "recovery_error" in report
        ):
            raise ValueError("Missing independently verified fall")
    else:
        required.append("recovery_error")
    if not report["same_grid"] or any(not 0 <= report.get(k, np.inf) < 1.0e-7 for k in required):
        raise ValueError("Motor and shuttle rerun was not exact")
    for hit, c, s in zip(info["hits"], info["cycles"], report["strokes"], strict=True):
        if not hit["side"] == s["side"] == c["side"] or not np.allclose(
            [s["time"], c["time"]], hit["time"], atol=1.0e-6, rtol=0.0
        ):
            raise ValueError("Stroke mismatch")
        if not c["bilateral_cycle"]:
            continue
        jump = s["jump"]
        if (
            jump["landing_s"] is None
            or jump["takeoff_s"] is None
            or not jump["takeoff_s"] < hit["time"] < jump["landing_s"]
        ):
            raise ValueError("Incomplete flight around a graded smash")


def measure(folder):
    info = json.loads((folder / "metrics.json").read_text())
    audit = folder.with_name(folder.name + "_audit")
    report = json.loads((audit / "metrics.json").read_text())
    check(info, report)
    rows = []
    with np.load(audit / "samples.npz") as samples:
        data = [(samples[f"t_{s}"], samples[f"q_{s}"]) for s in (0, 1)]
    for i, c in enumerate(info["cycles"]):
        if not c["bilateral_cycle"]:
            continue
        side = c["side"]
        hand = info["handedness"][side]
        t, q = data[side]
        hit = info["hits"][i]
        jump = report["strokes"][i]["jump"]
        wrist = wrist_range(t, q, c["time"], hand)
        start = info["aim"][i]
        rows.append(
            dict(
                hit=i + 1,
                side=side,
                arm=hand,
                shot=c["shot"],
                approach_s=start.get("approach", start["start"]),
                takeoff_s=jump["takeoff_s"],
                contact_s=c["time"],
                landing_s=jump["landing_s"],
                approach_m=c["approach_m"],
                peak_mps=c["peak_mps"],
                left_ns=c["push"]["left_ns"],
                right_ns=c["push"]["right_ns"],
                low_foot_m=min(jump["left_m"], jump["right_m"]),
                flight_s=jump["flight_s"],
                shuttle_height=c["impact_height"],
                racket_mps=float(np.linalg.norm(hit["face"])),
                outgoing_mps=float(np.linalg.norm(hit["outgoing"])),
                wrist_range_rad=wrist.tolist(),
                support_n=c["support"],
                recovery_mps=c["speed_after"],
            )
        )
    summary = {}
    for side in (0, 1):
        chosen = [r for r in rows if r["side"] == side]
        metrics = (
            {}
            if not chosen
            else {key: np.median([r[key] for r in chosen], axis=0).tolist() for key in list(chosen[0])[8:]}
        )
        summary[str(side)] = dict(n=len(chosen), median=metrics)
    return dict(
        seed=info["seed"], nets=info["net_crossings"], fault=info["fault"], summary=summary, cycles=rows
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    print(json.dumps(measure(p.parse_args().case), indent=2, allow_nan=False))
