"""Sample pre-impact states reached after real student approaches on GPU.

Every approach begins in perturbed two-foot support before the flight.
Only a snapshot, the current request and sensor-derived forecast are saved.
Additional short terminal trials never count as completed shot cycles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from .g1_cycle_rl import Course
from .g1_cycle_warp import common


@torch.no_grad()
def gather(task, args, index):
    task.reset(1.0, args.seed + index * 101)
    b, ix = task.bank, task.idx
    # Vary the requested velocity on the same physical approach.
    desired = task.desired
    noise = (torch.rand_like(desired) * 2.0 - 1.0) * (0.83 + 0.078 * desired.abs())
    noise[:, 1] *= 2.3
    if args.tactical:
        # A lift deep enough for either a cross-court run or a long retreat,
        # interleaved with short clears and defensive shots.
        wing = torch.tensor([k.startswith("wing") for k in b.names], device=ix.device)[ix]
        mode = torch.rand_like(desired[:, 0])
        shift = desired.new_tensor([3.0, -4.66, 2.54])
        if args.hand == "right":
            shift[0] *= -1
        noise[wing & (mode < 0.56)] += shift
        noise[wing & (mode < 0.105), 2] += 6.75
        drive = desired.norm(dim=1) > 34.0
        noise[drive] *= desired.new_tensor([0.62, 1.25, 0.75])
        compact = (mode > 0.67) & ~wing
        noise[compact] *= 0.32
    if getattr(args, "lift", False):
        import numpy as np

        from .video_flight import shoot

        sign = 1.0 if args.hand == "left" else -1.0
        rng = np.random.default_rng(args.seed + index * 11)
        # Vary the desired return on each independent approach. These are
        # requests for the arm, never post-contact shuttle assignments.
        other = np.array([4.84 * sign, -1.3, 2.50])
        n = len(desired)
        end = other + rng.uniform([-0.14, -0.20, -0.09], [0.14, 0.20, 0.09], (n, 3))
        target = shoot(end - task.start.cpu().numpy(), rng.uniform(1.516, 1.65, n), steps=32)
        keep = torch.rand(n, device=ix.device) < 0.84
        noise[keep] = torch.as_tensor(target, device=ix.device, dtype=desired.dtype)[keep] - desired[keep]
    old = desired - task.arrival
    norm = old.norm(dim=1, keepdim=True)
    unit = old / norm
    change = old + noise
    speed = change.norm(dim=1, keepdim=True)
    aim = change / speed
    extra = (task.arrival * (aim - unit)).sum(1, keepdim=True) + (speed - norm) * (
        1.0 + 0.005 / task.mass[:, None]
    ) / 1.72
    delta = torch.cat([torch.zeros_like(aim), aim - unit, extra], dim=1)
    task.aim += (task.maps[ix, :, :7] @ delta[:, :, None]).squeeze(-1)
    task.desired = desired + noise
    capture = task.lead - args.window
    end = int(capture.max())
    q = torch.zeros_like(task.q)
    v = torch.zeros_like(task.v)
    warm = torch.zeros_like(v)
    valid = torch.zeros_like(task.fell)
    zero = torch.zeros_like(task.last)
    for k in range(end + 1):
        select = capture == k
        q = torch.where(select[:, None], task.q, q)
        v = torch.where(select[:, None], task.v, v)
        warm = torch.where(select[:, None], task.clear[0], warm)
        valid |= select & ~task.fell & ~task.broken & ~task.hit_ok
        if k == end:
            break
        dx = task.observe(k)[1]
        task.advance(k, dx, zero)
    if task.broken.any():
        raise ArithmeticError("GPU contact allocation exceeded")
    data = dict(
        idx=ix,
        q=q,
        v=v,
        warm=warm,
        offset=task.offset,
        forecast=task.job[:, 7:13],
        goal=task.desired,
        aim=task.aim,
        good=valid,
    )
    return {k: x.cpu() for k, x in data.items()}


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    now = monotonic()
    for hand in args.hands:
        args.hand = hand
        task = Course(args)
        for i in range(args.batches):
            sample = gather(task, args, i)
            path = args.out / f"{hand}_{i:04}.pt"
            torch.save(dict(names=task.bank.names, window=args.window, **sample), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(hand, i, int(sample["good"].sum()), round(monotonic() - now, 2), flush=True)
        del task


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--hands", nargs="+", default=["left", "right"])
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--tactical", action="store_true")
    p.add_argument("--lift", action="store_true")
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--batches", type=int, default=8)
    p.set_defaults(strength=1.0, inverse=None, margin=0.0, focus=1.0, level=1.3, noise=0.019, samples=384)
    main(p.parse_args())
