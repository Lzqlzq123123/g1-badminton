"""Learn transition costs from consecutive motor-controlled returns.

Before committing to an approach, predict the chance of completing the
next actions given both players' previous strokes. This augments the
single-receive picker. It never evaluates live counterfactual dynamics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .g1_cycle_sequence import Continuation, train

LABELS = ("cross", "two", "recovered", "cycle", "miss", "near_failure")


def encode(event, own, rival, meta):
    a = meta[event["shot"]]
    side = a[0]
    mirror = np.array([side, 1.0, 1.0])
    now = event["decision_s"]
    start = event["start"]
    approach = event.get("approach", start)
    at = event["impact"]
    req = np.asarray(event.get("nominal_request", event["requested"])) * mirror
    history = []
    for last in (own, rival):
        if not last or last["shot"] not in meta:
            history.extend(np.zeros(16))
            continue
        history.extend(meta[last["shot"]])
        history.extend(
            [
                1.0,
                np.clip(now - last["impact"], -1.0, 5.0),
                np.clip(approach - last["free"], -2.0, 4.0),
                np.clip(at - last["free"], -2.0, 5.0),
            ]
        )
    pred = np.array(event["predicted"]) * np.tile(mirror, 2)
    delta = req - a[9:12]
    return np.r_[
        a,
        history,
        pred,
        pred[3:] - a[6:9],
        req,
        delta,
        np.abs(delta),
        np.linalg.norm(delta),
        event["gap"],
        start - approach,
        approach - now,
        at - now,
        float(event.get("step") is not None),
    ]


def examples(row, meta):
    previous = [None, None]
    events = row["decisions"]
    cycles = row.get("cycles", [])
    last = max((i for i, e in enumerate(events) if e.get("shot")), default=-1)
    for i, event in enumerate(events):
        if not event.get("shot"):
            continue
        side = event["side"]
        own = previous[side]
        previous[side] = event
        if event["shot"] not in meta or not {"predicted", "decision_s", "gap", "requested"} <= event.keys():
            continue
        # Do not label a still-playable shot near a time cap as a failed one.
        if row.get("fault") == "end" and i + 2 > last:
            continue
        c = cycles[i] if i < len(cycles) else {}
        x = encode(event, own, previous[1 - side], meta)
        y = np.array(
            [
                row["nets"] > i,
                row["nets"] > i + 1,
                c.get("stable", False) and c.get("legal", False),
                c.get("bilateral_cycle", False),
                not c,
                i >= last - 1 and not row["stable"],
            ],
            dtype=np.float32,
        )
        yield row["seed"], x, y


class Transition(Continuation):
    def __init__(self, path, docs, gain):
        super().__init__(path, docs, gain, labels=LABELS)

    @torch.inference_mode()
    def cost(self, p, other, option, request):
        gap, at, i, predicted, step = option[:5]
        start = 0.01 * (at - p.docs[i]["lead"])
        event = dict(
            shot=p.names[i],
            predicted=predicted,
            requested=request,
            gap=gap,
            step=None if step is None else step.name,
            decision_s=p.step * 0.01,
            start=start,
            impact=0.01 * at,
            approach=start - (step.ticks * 0.01 if step else 0.0),
        )
        x = encode(event, p.latest, other.latest, self.meta)
        scores = torch.stack(
            [m(torch.as_tensor(x, dtype=torch.float32)).sigmoid() for m in self.models]
        ).numpy()
        scores[:, :4] = 1.0 - scores[:, :4]
        # Nonnegative penalty preserves choose_request's lower bound.
        costs = scores @ np.array([0.33, 0.22, 0.27, 0.105, 0.32, 1.24])
        return float(self.gain * (costs.mean() + 0.42 * costs.std()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--samples", nargs="+", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=112)
    p.add_argument("--ensemble", type=int, default=5)
    p.add_argument("--width", type=int, default=112)
    p.add_argument("--seed", type=int, default=709873)
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args(), example_fn=examples, labels=LABELS)
