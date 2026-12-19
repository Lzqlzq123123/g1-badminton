"""Ask the cooperative teacher for actions on states visited by a student.

Label generation runs offline, never in the controller. Given either a
distilled or competitive rollout, it recovers the opponent's nominal stance
as it was known to the teacher and re-labels the student's own selected
approach. No future hit, result, successful interception or endpoint is
required. Verification mode cannot write any training samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .g1_cycle_frame import Stance
from .g1_cycle_partner import SPREAD, axes, encode, last_plan, memory


def support(docs, start, prev, now):
    """Reconstruct the controller's requested end of support, not a future measurement."""
    if prev is None:
        return start.copy(), 0
    k = prev["shot"]
    if k not in docs:
        raise ValueError("Missing receiver goal")
    # A post-recovery stabilization step can be appended later. Its ending
    # time is not observable before the corresponding call to Ready.book.
    until = prev["free"]
    if prev.get("ready_start", -1) >= now:
        until = prev["ready_start"]
    position = np.asarray(docs[k]["finish_home"]) + np.asarray(prev.get("displacement", [0.0, 0.0]))
    return position, round(until * 100)


class Receiver:
    def __init__(self, docs, hand, law):
        self.goals = {k: v for k, v in docs.items() if v["hand"] == hand}
        self.names = list(self.goals)
        self.docs = list(self.goals.values())
        self.leads = np.array([a["lead"] * 0.01 for a in self.docs])
        self.centres = np.array([k + "_parent" not in law for k in self.names])
        self.home = np.array([a["home"] for a in self.docs])
        self.points = np.array([a["point"] for a in self.docs])
        self.index = {k: i for i, k in enumerate(self.names)}
        self.changed_stance = False

    def available(self):
        return np.ones(len(self.docs), dtype=bool)

    def locate(self, origin, pose, previous, now):
        frame = Stance(origin, np.asarray(pose["start"]) - origin, pose["yaw"])
        at, self.free = support(self.goals, origin, previous, now)
        shifted = self.points.copy()
        shifted[:, :2] += at - self.home
        self.world_points = frame.global_position(shifted)
        self.world_starts = np.broadcast_to(frame.global_position(np.r_[at, 0.0])[:2], self.home.shape)


def queries(game, docs, receivers, settings, verify, openings=None):
    from .g1_cycle_match import request

    initial = [r.home[0] for r in receivers]
    opening = (openings or docs)[game["key"]]
    initial[int(opening["hand"] == "right")] = np.asarray(opening["home"])
    history = [None, None]
    for i, entry in enumerate(game["decisions"]):
        if not entry.get("shot") or "decision_s" not in entry:
            continue
        side = entry["side"]
        old = history[side]
        history[side] = entry
        nomination = entry["shot"]
        actor, other = receivers[side], receivers[1 - side]
        idx = actor.index[nomination]
        pose = game["stances"][1 - side]
        other.locate(initial[1 - side], pose, history[1 - side], entry["decision_s"])
        proxy = SimpleNamespace(docs=actor.docs, names=actor.names, **settings)
        desired, aim = request(
            proxy,
            other,
            idx,
            np.asarray(entry["predicted"]),
            round(100 * entry["impact"]),
            "pressure",
            0.0,
            settings["reaction"],
        )
        if verify:
            original = entry.get("aim")
            if (original is None) != (aim is None):
                raise ValueError(f"Different availability at {game['seed']}/{i}")
            if aim is not None:
                if (
                    original["receiver"] != aim["receiver"]
                    or abs(original["flight"] - aim["flight"]) > 1.0e-8
                ):
                    raise ValueError(f"Different request at {game['seed']}/{i}")
                command = entry.get("nominal_request", entry["requested"])
                np.testing.assert_allclose(desired, command, atol=1.0e-8, rtol=1.0e-7)
            yield aim is not None
            continue
        if aim is None:
            continue
        # All opponent-side information above ends at the supervision target.
        origin = np.r_[pose["start"], pose["yaw"]]
        point = other.world_points[other.index[aim["receiver"]]]
        local = axes(side, origin[2]) @ (point[:2] - origin[:2])
        label = np.r_[local, point[2], aim["flight"]] / SPREAD
        input_motion = encode(
            side,
            entry["predicted"],
            docs[nomination],
            origin,
            entry["impact"] - entry["decision_s"],
            entry["gap"],
        )
        context = memory(
            side,
            origin,
            entry["estimated_state"],
            entry["decision_s"] - entry["time"],
            entry["decision_drag"],
            i == 0,
            entry["time"],
            last_plan(old),
        )
        yield np.concatenate((input_motion, context)), label.astype(np.float32), i


def collect(args):
    from .g1_cycle import Cycle
    from .g1_cycle_sequence import Continuation
    from .g1_cycle_tactic import Placement

    torch.set_num_threads(1)
    if args.verify and (args.out or args.demonstrations):
        raise ValueError("Verification cannot write training data")
    if not args.verify and not args.out:
        raise ValueError("Supply an output directory")
    if not 0 < args.weight <= 8:
        raise ValueError("Invalid query weight")
    _, docs = Cycle.load(args.model)
    from .g1_cycle_banks import read_laws

    with read_laws(args.law) as source:
        law = set(source)
    receivers = [Receiver(docs, hand, law) for hand in ("left", "right")]
    settings = dict(
        central_targets=True,
        placement=Placement(args.placement, args.placement_gain) if args.placement else None,
        continuation=Continuation(args.continuation, docs, args.gain),
        reaction=args.reaction,
    )
    seen = set()
    x, y, seeds, w = [], [], [], []
    checked, active, points = 0, 0, 0
    for folder in args.rollouts:
        cfg = json.loads((folder / "summary.json").read_text())["config"]
        if not cfg.get("relative_starts") or not cfg.get("position_sensor") or cfg.get("opponent_front"):
            raise ValueError("Rollouts need standard calibrated starts and measured positions")
        if args.verify:
            if (
                cfg["play"] != "pressure"
                or cfg.get("scatter")
                or cfg.get("lift_width")
                or cfg.get("variety_cost")
            ):
                raise ValueError("Verify unperturbed pressure labels only")
        elif cfg["play"] not in ("student", "duel"):
            raise ValueError("Only student rollouts can be relabeled")
        openings = json.loads(Path(cfg["test_goals"]).read_text()) if cfg.get("test_goals") else docs
        with (folder / "results.jsonl").open() as stream:
            for line in stream:
                game = json.loads(line)
                if not game.get("stances"):
                    raise ValueError("Missing start calibration")
                points += 1
                for sample in queries(game, docs, receivers, settings, args.verify, openings):
                    if args.verify:
                        checked += 1
                        active += int(sample)
                        continue
                    inputs, target, index = sample
                    key = (game["seed"], index, inputs.tobytes(), target.tobytes())
                    if key in seen:
                        continue
                    seen.add(key)
                    x.append(inputs)
                    y.append(target)
                    seeds.append(game["seed"])
                    # Do not give high weight to the same repeating chain.
                    w.append(args.weight / (1.0 + 0.045 * index))
    if args.verify:
        if not checked:
            raise ValueError("Empty verification")
        print(json.dumps(dict(games=points, checked=checked, active=active)))
        return
    if not x:
        raise ValueError("No usable queries")
    dataset = dict(
        inputs=np.stack(x), labels=np.stack(y), seed=np.array(seeds), weight=np.array(w, np.float32)
    )
    report = dict(config=vars(args), points=points, queries=len(x), query_seeds=len(set(seeds)))
    for path in args.demonstrations or []:
        with np.load(path, allow_pickle=False) as previous:
            if not np.array_equal(previous["seed"] % 7 == 3, previous["valid"]):
                raise ValueError("Changed demonstration split")
            points += int(previous["games"])
            for k in dataset:
                dataset[k] = np.concatenate([previous[k], dataset[k]])
    mask = dataset["seed"] % 7 == 3
    report.update(total=len(mask), validation=int(mask.sum()), unique_seeds=len(np.unique(dataset["seed"])))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "samples.npz", **dataset, valid=mask, games=points)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    print({k: v for k, v in report.items() if k != "config"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--law", type=Path, required=True)
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--placement-gain", type=float, default=2.4)
    parser.add_argument("--continuation", type=Path, required=True)
    parser.add_argument("--gain", type=float, default=2.8)
    parser.add_argument("--reaction", type=float, default=0.135)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--demonstrations", type=Path, nargs="+")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path)
    collect(parser.parse_args())
