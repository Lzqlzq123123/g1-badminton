"""Select a motion and return with a learned, non-privileged rally value.

Supervised targets come from executed points. Runtime inputs stop at the
decision tick. In particular, unlike the practice scorer, the policy never
asks the second controller about its skills or recovery clock.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .g1_cycle_partner import axes
from .g1_cycle_rk import flight
from .g1_cycle_sequence import Continuation, train, utility

LABELS = ("over", "reply", "third", "fifth", "jump3", "unstable")
REPLY_LABELS = ("over", "reply", "third", "fifth", "opponent_jump", "breakdown")


def features(actor, forecast, pose, gap, remaining, elapsed, request, duration, goal):
    """Symmetric features. No receiver descriptors, clock, or actual landing."""
    sign = actor[0]
    side = int(sign < 0.0)
    axes3 = np.array([sign, 1.0, 1.0])
    target = np.asarray(goal)
    local = axes(side, pose[2]) @ (target[:2] - pose[:2])
    dv = np.asarray(request) * axes3 - actor[9:12]
    return np.r_[
        actor,
        np.asarray(forecast) * np.tile(axes3, 2),
        pose[:2] * axes3[:2],
        sign * pose[2],
        target * axes3,
        local,
        gap,
        remaining,
        elapsed,
        request * axes3,
        dv,
        abs(dv),
        np.linalg.norm(dv),
        duration,
        duration - actor[2],
        duration + remaining,
        np.linalg.norm(local),
    ]


def sample(row, meta, *, reply=False):
    if not row.get("stances"):
        return
    events = []
    for i, e in enumerate(row["decisions"]):
        target = e.get("aim") or {}
        if e.get("shot") not in meta or "decision_s" not in e or not target.get("flight"):
            continue
        events.append((i, e, target["flight"], e.get("nominal_request", e["requested"])))
    if not events:
        return
    delta = flight(np.array([t[3] for t in events]), np.array([t[2] for t in events]), steps=32)[0]
    for (i, e, duration, request), offset in zip(events, delta, strict=True):
        stance = row["stances"][1 - e["side"]]
        pose = np.r_[stance["start"], stance["yaw"]]
        goal = e["predicted"][:3] + offset
        x = features(
            meta[e["shot"]],
            e["predicted"],
            pose,
            e["gap"],
            e["impact"] - e["decision_s"],
            e["decision_s"] - e["time"],
            request,
            duration,
            goal,
        )
        # The last decision, including a physically missed ball, is supervised.
        n = row["nets"] - i
        jumps = any(c["bilateral_cycle"] for c in row["cycles"][i : i + 3])
        breakdown = not row["stable"]
        if reply:
            # Do not turn a time cut into negative supervision. A failure
            # many shots later is weak evidence about this particular shot.
            if row.get("fault") == "end" and n < 5:
                continue
            nxt = row["cycles"][i + 1] if i + 1 < len(row["cycles"]) else {}
            jumps = n >= 2 and nxt.get("side") == 1 - e["side"] and nxt.get("bilateral_cycle", False)
            breakdown = breakdown and n <= 2
        y = np.array([n >= 1, n >= 2, n >= 3, n >= 5, jumps, breakdown], dtype=np.float32)
        yield row["seed"], x, y


def unique_examples(reply=False):
    seen = set()

    def read(row, meta):
        for seed, x, y in sample(row, meta, reply=reply):
            key = (seed, x.astype("f").tobytes(), y.tobytes())
            if key in seen:
                continue
            seen.add(key)
            yield seed, x, y

    return read


def overhead(velocity, target):
    """Soft preference for a lift with time to run up to a high contact.

    Uses the requested take-off speed and predicted interception from
    the student's own proposals. It is not a jump label or a flight rule.
    """
    height = (target["predicted_intercept"][2] - 2.10) / 0.35
    loft = (velocity[2] - 13.0) / 2.0
    lead = (target["flight"] - 1.25) / 0.25
    return float(max(0.0, min(1.0, height, loft, lead)))


def repetition_cost(history, proposals):
    """Moderate the tendency to request a long string of identical replies.

    Compare this player's own earlier intentions only. Allow a single
    repetition without any penalty, then bound the extra cost.
    """
    from .g1_cycle_diversity import repetition

    return np.clip(repetition(proposals, history) - np.log(2.0), 0.0, 1.0)


class Rally(Continuation):
    def __init__(self, path, docs, gain, routes, prior, jump=None, lift=0.0, variety=0.0):
        super().__init__(path, docs, gain, labels=LABELS if jump is None else REPLY_LABELS)
        if jump is not None and not 0.0 <= jump <= 2.0:
            raise ValueError("Invalid jump bonus")
        self.jump = jump
        if not 0.0 <= lift <= 2.0:
            raise ValueError("Invalid overhead preference")
        self.lift = lift
        if not 0 <= variety <= 2:
            raise ValueError("Invalid target variation cost")
        self.variety = variety
        if not 1 <= routes <= 16 or not 0.0 <= prior <= 2.0 or not 0.0 < gain <= 4.0:
            raise ValueError("Invalid student routing weights")
        self.routes = routes
        self.prior = prior

    @torch.inference_mode()
    def ranked(self, p, side, options, now, elapsed, *, attack_drag=None):
        candidates = []
        inputs = []
        seen = set()
        for rank, choice in enumerate(options):
            gap, at, index, forecast, _, cost = choice
            if index in seen:
                continue
            seen.add(index)
            duration = at * 0.01 - now
            meta = self.meta[p.names[index]]
            intents = p.partner.propose(
                side,
                p.docs[index],
                p.court_pose,
                forecast,
                duration,
                gap,
                getattr(p, "incoming_context", None),
            )
            if attack_drag is not None:
                from itertools import chain
                from .g1_cycle_attack import propose

                intents = chain(intents, propose(forecast, p.docs[index]["outgoing"], attack_drag))
            for velocity, target in intents:
                inputs.append(
                    features(
                        meta,
                        forecast,
                        p.court_pose,
                        gap,
                        duration,
                        elapsed,
                        velocity,
                        target["flight"],
                        target["predicted_intercept"],
                    )
                )
                candidates.append((choice, velocity, target, cost, rank))
            if len(seen) >= self.routes:
                break
        if not inputs:
            return []
        z = torch.as_tensor(np.stack(inputs), dtype=torch.float32)
        scores = torch.stack([model(z).sigmoid() for model in self.models]).numpy()
        if self.jump is None:
            votes = utility(scores)
        else:
            votes = scores @ np.array([0.22, 0.51, 0.29, 0.19, self.jump, -0.66])
        value = votes.mean(0) - 0.5 * votes.std(0)
        # Keep low-support steering alternatives from exploiting an uncertain
        # return estimate. Never adjust the trajectory or the contact event.
        score = [
            cost - self.gain * val - self.prior * np.log(max(target["confidence"], 1.0e-7))
            for val, (_, _, target, cost, _) in zip(value, candidates, strict=True)
        ]
        if self.lift:
            for j, (_, velocity, target, _, _) in enumerate(candidates):
                score[j] -= self.lift * overhead(velocity, target) * float(scores[:, j, 1].mean())
        if self.variety:
            targets = np.array([entry[2]["predicted_intercept"] for entry in candidates])
            score = np.array(score) + self.variety * repetition_cost(p.intent_history, targets)
        ordered = []
        for i in np.argsort(score, kind="stable"):
            choice, velocity, target, _, rank = candidates[i]
            audit = dict(
                student_fallback=False,
                selected_rank=rank,
                routes_compared=len(seen),
                actions_considered=len(inputs),
                rally_value=float(value[i]),
            )
            ordered.append((choice, velocity, target, audit, float(score[i])))
        return ordered

    def choose(self, p, side, options, now, elapsed):
        ranked = self.ranked(p, side, options, now, elapsed)
        if not ranked:
            return options[0], np.array(p.docs[options[0][2]]["outgoing"]), None, dict(student_fallback=True)
        return ranked[0][:4]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--samples", nargs="+", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--record", type=Path, help="Also save independent training inputs and split identifiers"
    )
    parser.add_argument("--epochs", type=int, default=84)
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--seed", type=int, default=486187)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--reply",
        action="store_true",
        help="Learn success of the next player's jump, without rewarding repeated low shots",
    )
    args = parser.parse_args()
    train(args, example_fn=unique_examples(args.reply), labels=REPLY_LABELS if args.reply else LABELS)
