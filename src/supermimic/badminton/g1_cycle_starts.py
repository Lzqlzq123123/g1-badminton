"""Start new GPU trials from measured states between successive strokes.

Sample only the first control tick of an approach or swing, before its
command. Store the actual posture, support velocity and planar tracking
error in the local court frame. No predicted ball or subsequent controls
are carried into a new training episode.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import mujoco
import numpy as np
import torch


def relative_state(q, v, frame, origin):
    """Invert only the known starting frame and reference translation."""
    pos, speed = q.copy(), v.copy()
    if frame is not None:
        pos[:3] = (q[:3] - frame.t) @ frame.R
        mujoco.mju_mulQuat(pos[3:7], frame.inverse, q[3:7])
        speed[:3] = v[:3] @ frame.R
    pos[:2] -= origin
    return pos, speed


def collect_starts(row, players):
    """Use the 200 Hz pre-step log without changing any MjData."""
    visits = []
    previous = set()
    for e in row["decisions"]:
        if not e["shot"]:
            continue
        side = e["side"]
        if side not in previous:
            previous.add(side)
            continue
        p = players[side]
        # A later swing following a preparatory step exposes its own
        # non-equilibrium launch. Do not duplicate step-free examples.
        start = round(e["start"] * 100)
        approach = round(e.get("approach", e["start"]) * 100)
        if approach > start or approach < round(e["decision_s"] * 100):
            raise ValueError("Invalid scheduled movement interval")
        for tick in sorted({approach, start}):
            if tick * .01 >= row["duration"]:
                continue
            sample = p.motion_log.samples[2 * tick]
            if abs(sample[0] - tick * .01) > 1e-8:
                raise ValueError("Unexpected pre-step clock")
            q, v = relative_state(sample[1], sample[2], p.frame, p.nom[tick, :2])
            visits.append(dict(
                q=q, v=v, side=side, seed=row["seed"], tick=tick,
                shot=e["shot"], stepped=approach < start, after_step=tick > approach,
            ))
    return visits


def valid_starts(q, v):
    """Reject states beyond the support regime. Never inspect later success."""
    return (
        np.isfinite(q).all(1)
        & np.isfinite(v).all(1)
        & (np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1.0) < 1e-4)
        & (np.linalg.norm(q[:, :2], axis=1) < 0.30)
        & (q[:, 2] > 0.60)
        & (q[:, 2] < 0.86)
        & (np.linalg.norm(q[:, 4:6], axis=1) < 0.18)
        & (np.linalg.norm(v[:, :3], axis=1) < 0.80)
        & (np.linalg.norm(v[:, 3:6], axis=1) < 4.0)
        & (np.abs(v[:, 6:]).max(1) < 16.0)
    )


class TransferStarts:
    """Draw by receiving hand. Any independent next stroke can be requested."""

    def __init__(self, folders, bank, device, share, priority=0.0):
        if not 0. <= priority <= 1.:
            raise ValueError("Invalid probability of sampling a difficult start")
        self.priority = priority
        hands = {name.rsplit("_", 1)[-1] for name in bank.names}
        if len(hands) != 1 or not hands <= {"left", "right"} or not 0.0 < share <= 1.0:
            raise ValueError("Need one receiving hand and a positive sampling share")
        self.share = share
        hand = hands.pop()
        parts = {True: [], False: []}
        for folder in folders:
            for path in sorted(folder.glob("transfer_*.npz")):
                with np.load(path, allow_pickle=False) as data:
                    q, v, side, seed = (data[k] for k in ("q", "v", "side", "seed"))
                if (
                    q.shape != (len(seed), 36)
                    or v.shape != (len(seed), 35)
                    or side.shape != (len(seed),)
                    or seed.shape != side.shape
                    or not np.issubdtype(seed.dtype, np.integer)
                    or not np.isin(side, [0, 1]).all()
                ):
                    raise ValueError("Invalid transferred support batch")
                valid = valid_starts(q, v) & (side == int(hand == "right"))
                for train, arrays in parts.items():
                    keep = valid & ((seed % 7 != 0) == train)
                    if keep.any():
                        arrays.append(np.column_stack((q[keep], v[keep])))
        if not all(parts.values()):
            raise ValueError("Need transferred states in each seed split")
        self.batch = {
            train: torch.as_tensor(np.vstack(arrays), device=device, dtype=torch.float32)
            for train, arrays in parts.items()
        }
        if priority:
            # Emphasize positions and velocities that would produce the
            # greatest errors over the next quarter second. Never sample
            # by whether a subsequent swing hit, missed or resulted in a fall.
            train = self.batch[True]
            pos = torch.linalg.vector_norm(train[:, :2], dim=1)
            speed = torch.linalg.vector_norm(train[:, 36:39], dim=1)
            spin = torch.linalg.vector_norm(train[:, 39:42], dim=1)
            stress = pos + .25 * speed + .035 * spin
            self.hard = stress.topk((len(train) + 3) // 4).indices
        print("transferred starts", hand, {k: len(v) for k, v in self.batch.items()}, flush=True)

    def reset(self, q, v, ix, rng, training):
        data = self.batch[training]
        use = torch.randint(len(data), (len(q),), generator=rng, device=q.device)
        mask = torch.rand(len(q), generator=rng, device=q.device) < self.share
        if training and self.priority:
            rare = torch.rand(len(q), generator=rng, device=q.device) < self.priority
            select = torch.randint(len(self.hard), (len(q),), generator=rng, device=q.device)
            use = torch.where(rare, self.hard[select], use)
        x = data[use]
        # 'q' has already been initialized to this episode's standing pose.
        # No live state is ever modified during an exchange.
        x[:, :2] += q[:, :2]
        q.copy_(torch.where(mask[:, None], x[:, :36], q))
        v.copy_(torch.where(mask[:, None], x[:, 36:], v))
        return mask


def sample(job):
    from . import g1_cycle_match as match

    result = match.run(job)
    return result["nets"], result["stable"], collect_starts(result, match._players)


def collect(args):
    from . import g1_cycle_match as match
    from .g1_cycle_bundle import FILES, REPEATED

    if args.workers < 1 or args.chunk < 1 or args.trials < 1 or not 0 <= args.temperature <= 2:
        raise ValueError("Invalid collection size or exploration")
    cfg = json.loads((args.preset / "summary.json").read_text())["config"]
    if cfg["play"] != "duel" or not cfg["position_sensor"] or not cfg["relative_starts"]:
        raise ValueError("Expected a measured duel with translated running routes")
    for k in FILES | REPEATED:
        if cfg.get(k):
            cfg[k] = [Path(p) for p in cfg[k]] if k in REPEATED else Path(cfg[k])
    torch.set_num_threads(1)
    cfg.update(lazy_motions=True, duel_temperature=args.temperature, workers=args.workers)
    if args.handoff_delay is not None:
        cfg["handoff_delay"] = args.handoff_delay
    match._args = SimpleNamespace(**cfg)
    match._goals = json.loads(cfg["test_goals"].read_text()) if cfg.get("test_goals") else None
    match._players, match._docs = match.make(match._args)
    args.out.mkdir(exist_ok=False, parents=True)
    record = dict(parameters=vars(args), preset=cfg, version=1)
    (args.out / "config.json").write_text(json.dumps(record, default=str, indent=2))
    keys = cfg["keys"]
    t = monotonic()
    games = nets = stable = total = valid = stepped = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for start in range(0, args.trials, args.chunk):
            jobs = [
                (keys[i % len(keys)], args.seed + i, False)
                for i in range(start, min(args.trials, start + args.chunk))
            ]
            rows = []
            for count, ok, items in pool.map(sample, jobs, chunksize=2):
                games += 1
                nets += count
                stable += int(ok)
                rows.extend(items)
            if rows:
                batch = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
                keep = valid_starts(batch["q"], batch["v"])
                total += len(rows)
                valid += int(keep.sum())
                stepped += int(batch["after_step"][keep].sum())
                temp = args.out / "batch.tmp.npz"
                np.savez_compressed(temp, **batch)
                temp.replace(args.out / f"transfer_{start:06}.npz")
            stats = dict(
                games=games, nets=nets, stable=stable, collected=total, eligible=valid, after_step=stepped,
                seconds=round(monotonic() - t, 2),
            )
            (args.out / "metrics.json").write_text(json.dumps(stats, indent=2))
            print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--trials", type=int, default=3072)
    p.add_argument("--chunk", type=int, default=96)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=9542278)
    p.add_argument("--temperature", type=float, default=.35)
    p.add_argument("--handoff-delay", type=int)
    collect(p.parse_args())
