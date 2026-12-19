"""Train a near-court attack student from position-only rally simulations."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .g1_cycle_clearance import partitions
from .g1_cycle_pitch import SCALE, VERSION, WIDTH, infer, network


def load(folder, prefix=None):
    manifest = json.loads((folder / "config.json").read_text())
    chunk, size = manifest["chunk"], manifest["attempts"]
    n = size if prefix is None else prefix
    if (
        manifest["version"] != VERSION
        or manifest["width"] != WIDTH
        or not 2 <= manifest["window"] <= 6
        or chunk < 1
        or not 1 <= n <= size
        or (n != size and n % chunk)
    ):
        raise ValueError("Invalid training prefix")
    dims = dict(
        seed=(),
        rank=(),
        active=(),
        x=(WIDTH,),
        teacher=(14,),
        jac=(19, 14),
        loss=(2,),
        baseline=(5,),
        adjusted=(5,),
    )
    parts = {k: [] for k in dims}
    for start in range(0, n, chunk):
        with np.load(folder / f"batch_{start:06}.npz", allow_pickle=False) as z:
            m = len(z["seed"])
            if m > min(chunk, n - start):
                raise ValueError("Too many branch decisions")
            for k, shape in dims.items():
                a = z[k]
                if a.shape != (m, *shape) or not np.isfinite(a).all():
                    raise ValueError("Invalid depth signal " + k)
                parts[k].append(a)
    data = {k: np.concatenate(rows) for k, rows in parts.items()}
    seed, rank = data["seed"], data["rank"]
    if (
        not len(seed)
        or len(set(zip(seed, rank, strict=True))) != len(seed)
        or seed.dtype.kind not in "iu"
        or rank.dtype.kind not in "iu"
        or data["active"].dtype.kind != "b"
        or (np.abs(data["teacher"]) > SCALE + 0.00001).any()
        or np.any(data["teacher"][~data["active"]] != 0.0)
        or np.any(
            data["adjusted"][~data["active"]] != data["baseline"][~data["active"]]
        )
    ):
        raise ValueError("Invalid branch labels")
    return data, manifest["window"]


def objective(pred, active, teacher, jac, weight, consistency):
    """Penalize servo error and its first-order effect in the teacher's units."""
    gate = F.binary_cross_entropy_with_logits(pred[:, 0], active)
    command = SCALE * pred[:, 1:].tanh()
    delta = command - teacher
    direct = F.smooth_l1_loss(
        delta / SCALE, torch.zeros_like(delta), beta=0.10, reduction="none"
    ).mean(1)
    impact = (jac @ delta.unsqueeze(-1)).squeeze(-1)
    response = F.smooth_l1_loss(
        impact, torch.zeros_like(impact), beta=0.5, reduction="none"
    ).mean(1)
    priorities = weight * active
    mimic = (
        priorities * (direct + consistency * response)
    ).sum() / priorities.sum().clamp_min(1.0)
    return gate + 5.0 * mimic


@torch.inference_mode()
def report(models, x, active, teacher, jac):
    prob, command = infer(models, x)
    keep = active.bool()

    def rmse(values):
        return float(values.square().mean().sqrt())

    target = teacher[keep]
    residual = command[keep] - target
    return dict(
        n=len(x),
        positive=int(keep.sum()),
        brier=float((prob - active).square().mean()),
        zero_rmse=rmse(target),
        rmse=rmse(residual),
        zero_response=rmse(jac[keep] @ target.unsqueeze(-1)),
        response=rmse(jac[keep] @ residual.unsqueeze(-1)),
        thresholds={
            str(t): dict(
                used=int((prob >= t).sum()),
                matched=int(((prob >= t) & keep).sum()),
                rmse=rmse((prob >= t)[:, None] * command - teacher),
            )
            for t in (0.15, 0.3, 0.4, 0.55, 0.7)
        },
    )


def train(args):
    torch.set_num_threads(1)
    if (
        min(args.members, args.hidden, args.batch, args.epochs) < 1
        or args.seed < 0
        or not 0.0 < args.lr < 1.0
        or not 0.0 <= args.consistency <= 3.0
    ):
        raise ValueError("Invalid optimization settings")
    data, window = load(args.samples, args.prefix)
    seeds = data["seed"]
    fit, tune, test = partitions(seeds)
    groups = []
    for mask in (fit, tune, test):
        groups.append(
            dict(
                seeds=len(np.unique(seeds[mask])),
                decisions=int(mask.sum()),
                positive=int(data["active"][mask].sum()),
                baseline=data["baseline"][mask].sum(0).tolist(),
                teacher=data["adjusted"][mask].sum(0).tolist(),
            )
        )
    print(groups, flush=True)
    if min(g["positive"] for g in groups) < 5:
        raise ValueError("Need more independent examples")
    args.out.mkdir(parents=True, exist_ok=False)
    x, active, y, jac, raw = (
        torch.from_numpy(data[k]).float()
        for k in ("x", "active", "teacher", "jac", "loss")
    )
    mean, scale = x[fit].mean(0), x[fit].std(0).clamp_min(0.005)
    x = ((x - mean) / scale).clamp(-7.0, 7.0)
    weight = 1.0 + 0.12 * (raw[:, 0] - raw[:, 1]).clamp(0.0, 64.0).sqrt()

    def loss(model, ids):
        return objective(
            model(x[ids]), active[ids], y[ids], jac[ids], weight[ids], args.consistency
        )

    indices = torch.from_numpy(np.flatnonzero(fit))
    models, history = [], []
    for member in range(args.members):
        torch.manual_seed(args.seed + 5417 * member)
        model = network(args.hidden)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        best, at, state = float("inf"), -1, None
        for epoch in range(args.epochs):
            order = indices[torch.randperm(len(indices))]
            for ids in order.split(args.batch):
                value = loss(model, ids)
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            with torch.no_grad():
                score = float(loss(model, tune))
            if score < best:
                best, at = score, epoch
                state = copy.deepcopy(model.state_dict())
            if epoch - at >= 18:
                break
        if state is None:
            raise ArithmeticError("Nonfinite depth optimization")
        model.load_state_dict(state)
        models.append(model.eval())
        history.append(dict(loss=best, epoch=at + 1))
        print(member, history[-1], flush=True)
    outputs = dict(config=vars(args), history=history, groups=groups, window=window)
    for name, mask in (("validation", tune), ("test", test)):
        outputs[name] = report(models, x[mask], active[mask], y[mask], jac[mask])
    print(outputs["test"], flush=True)
    (args.out / "metrics.json").write_text(
        json.dumps(outputs, indent=2, default=str, allow_nan=False)
    )
    torch.save(
        dict(
            version=VERSION,
            window=window,
            models=[m.state_dict() for m in models],
            hidden=args.hidden,
            mean=mean,
            scale=scale,
        ),
        args.out / "pitch.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", type=int)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=144)
    parser.add_argument("--seed", type=int, default=35881)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.0018)
    parser.add_argument("--consistency", type=float, default=0.42)
    train(parser.parse_args())
