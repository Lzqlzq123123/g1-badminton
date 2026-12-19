"""Native to MuJoCo Warp landing curriculum.

The only saved initial conditions are isolated snapshots at the first
post-contact policy tick. Initial-state sampling may oversample failures
on the training split. Held-out trials always use uniform frequencies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def perturb(start, scale, seed, *, training):
    """Sample a local velocity impulse and uncertain drives at a training reset.

    The recorded poses, observations prior to this point, and the native
    evaluation are never rewritten. A separate generator preserves the
    exploration and sampling streams in matched runs.
    """
    if not 0.0 <= scale <= 2.0:
        raise ValueError("Invalid recovery disturbance")
    if not training or not scale:
        return start
    v = start["v"]
    rng = torch.Generator(device=v.device).manual_seed(seed + 1394311)
    draw = torch.rand((len(v), 65), dtype=v.dtype, device=v.device, generator=rng)
    draw = (draw * 2 - 1) * scale
    delta = draw[:, :35].clone()
    delta[:, :3] *= 0.055
    delta[:, 3:6] *= 0.08
    delta[:, 6:] *= 0.045
    return dict(
        start,
        v=v + delta,
        bias=start["bias"] + 0.0004 * draw[:, 35:64],
        response=(start["response"] + 0.008 * draw[:, 64]).clamp(0.0, 0.12),
    )


def split(seed, failed, hard):
    if not 0.0 <= hard < 1.0:
        raise ValueError("Expected a hard-sample fraction below one")
    # Keep both hands of a given trial in the same split. Collection uses
    # two seed blocks offset by 10000.
    seed = np.asarray(seed)
    if seed.ndim != 1 or not np.issubdtype(seed.dtype, np.integer) or len(set(seed)) != len(seed):
        raise ValueError("Duplicate or invalid snapshot seed")
    valid = seed % 5 == 0
    if not valid.any() or valid.all():
        raise ValueError("Need both training and holdout starts")
    train = (~valid).astype(float)
    train /= train.sum()
    bad = np.asarray(failed, dtype=bool) & ~valid
    if bad.any():
        train = train * (1.0 - hard) + bad * (hard / bad.sum())
    return train, valid / valid.sum()


WIDTHS = dict(q=36, v=35, previous=29, last=29, offset=2, forecast=6, desired=3, bias=29, goal=3, finish=2)


class Recovery:
    def __init__(self, paths, bank, device, lag, repeat, hard):
        lookup = {name: i for i, name in enumerate(bank.names)}
        if not lookup or len(lookup) != len(bank.names):
            raise ValueError("Expected one or more unique motion names")
        parts = []
        keys = list(WIDTHS) + ["seed", "age", "lag", "response", "fell", "stable"]
        for path in paths:
            with np.load(Path(path), allow_pickle=False) as data:
                # A file mixes both hands and many actions. Resolve every
                # measured state to its own feedback law before sampling.
                ids = np.array([lookup.get(v, -1) for v in data["name"]], dtype=np.int64)
                active = ids >= 0
                if active.any():
                    parts.append(dict({key: data[key][active] for key in keys}, motion=ids[active]))
        if not parts:
            raise ValueError("No states for " + bank.names[0])
        x = {key: np.concatenate([piece[key] for piece in parts]) for key in parts[0]}
        n = len(x["seed"])
        for key, a in x.items():
            if a.shape != ((n, WIDTHS[key]) if key in WIDTHS else (n,)) or not np.isfinite(a).all():
                raise ValueError("Bad snapshot " + key)

        def attr(key):
            return np.array([bank.docs[name][key] for name in bank.names])[x["motion"]]

        if np.any(x["age"] != np.floor(x["age"])) or np.any(x["lag"] != np.floor(x["lag"])):
            raise ValueError("Fractional snapshot clock")
        if (
            not np.all(x["age"] == attr("lead") + x["lag"])
            or np.any(x["lag"] < lag)
            or np.any(x["lag"] >= lag + repeat)
            or np.any(x["lag"] >= attr("follow"))
            or not np.allclose(x["goal"], attr("point"))
            or not np.allclose(x["finish"], attr("finish_home"))
        ):
            raise ValueError("Snapshot clock or movement mismatch")
        if not np.allclose(np.linalg.norm(x["q"][:, 3:7], axis=1), 1.0, atol=1.0e-5):
            raise ValueError("Bad orientation")
        if np.any((x["response"] < 0.0) | (x["response"] > 1.0)) or np.any(abs(x["last"]) > 1.00001):
            raise ValueError("Out-of-range control history")
        train, valid = split(x["seed"], x["fell"] | ~x["stable"], hard)
        self.size = [np.count_nonzero(valid), np.count_nonzero(train)]
        self.steps = int(attr("follow").max()) - lag
        self.probs = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in (valid, train)]
        self.values = {
            k: torch.as_tensor(
                v,
                device=device,
                dtype=(
                    torch.long
                    if k in ("lag", "age", "seed", "motion")
                    else torch.bool
                    if k in ("fell", "stable")
                    else torch.float32
                ),
            )
            for k, v in x.items()
        }

    def sample(self, training, n, seed):
        probs = self.probs[int(training)]
        if training:
            gen = torch.Generator(device=probs.device).manual_seed(seed)
            ids = torch.multinomial(probs, n, replacement=True, generator=gen)
        else:
            # Fixed probe cycles through all held-out rows, with replication
            # when there are fewer rows than requested worlds.
            rows = torch.nonzero(probs > 0).flatten()
            ids = rows[torch.arange(n, device=probs.device) % len(rows)]
        return {k: v[ids] for k, v in self.values.items()}


def initial_states(pool, training, count, seed, amplitude, paired):
    """Start both members at the very same perturbed post-impact state."""
    grouped = training and paired
    if grouped and (count % 2 or count < 2):
        raise ValueError("Landing pairs require an even number of simulation worlds")
    size = count // 2 if grouped else count
    states = perturb(pool.sample(training, size, seed), amplitude, seed, training=training)
    if not grouped:
        return states
    return {k: torch.cat((v, v), 0) for k, v in states.items()}


def explore(mu, std, paired):
    """Antithetic PPO exploration. Each actor retains its own conditional Gaussian."""
    if not paired:
        return mu + std * torch.randn_like(mu)
    if len(mu) % 2 or len(mu) < 2:
        raise ValueError("Expected two equal groups of worlds")
    half = torch.randn_like(mu[: len(mu) // 2])
    return mu + std * torch.cat((half, -half))


def correction_weight(x):
    """Use only current tracking errors, never the eventual success label."""
    # features() scales horizontal error by 30 and velocity by 3.6.
    # Compare an extrapolated stopping position and the tilt to reference.
    error = x[..., :2] / 30.0 + (0.24 / 3.6) * x[..., 35:37]
    radius = error.norm(dim=-1, keepdim=True) / 0.128
    tilt = x[..., 3:5].norm(dim=-1, keepdim=True) / (14.0 * 0.20)
    rotation = x[..., 38:40].norm(dim=-1, keepdim=True) / (1.35 * 2.2)
    risk = torch.maximum(torch.maximum(radius, tilt), rotation)
    return ((risk - 0.23) / 0.77).clamp(0.0, 1.0)


def overlay(x, anchor, raw, gain):
    """Add a bounded post-impact correction to the frozen controller.

    PPO samples raw, and its likelihood is scored in that same space. The
    deterministic map to motor targets includes the measured-state gate.
    """
    if (
        not 0.0 < gain <= 4.0
        or x.shape[-1] != 195
        or raw.shape != anchor.shape
        or raw.shape != (*x.shape[:-1], 29)
    ):
        raise ValueError("Invalid landing correction input")
    delta = correction_weight(x) * gain * raw.tanh()
    # Allow a wider range at the feet and waist than on the light arms.
    return anchor.tanh() + torch.cat(
        [delta[..., :12], 0.68 * delta[..., 12:15], 0.22 * delta[..., 15:]], dim=-1
    )


def policy_id(actor):
    """The additive policy is meaningful only with the exact frozen weights."""
    import hashlib

    digest = hashlib.sha256()
    for k, w in sorted(actor.state_dict().items()):
        digest.update(k.encode())
        digest.update(w.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialize_correction(actor, optimizer):
    """Transfer the hidden layers without changing a single motor at step zero."""
    head = actor.actor[-1]
    for parameter in head.parameters():
        torch.nn.init.zeros_(parameter)
        optimizer.state.pop(parameter, None)


def braking_score(q, v, q_ref, v_ref):
    """Use estimated stopping displacement of the pelvis relative to the teacher.

    The horizon sqrt(h/g) is a shaping heuristic. This does not assume
    the floating pelvis is the whole body's centre of mass. Keep the
    nominal horizontal velocity so a running recovery can still score.
    """
    tau = (q_ref[:, 2:3].clamp(0.38, 1.05) / 9.81).sqrt()
    dv = v[:, :2] - v_ref[:, :2]
    error = (q[:, :2] - q_ref[:, :2]) + tau * dv

    def vertical(p):
        w, x, y, z = p[:, 3:7].unbind(-1)
        return torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)

    tilt = (vertical(q) - vertical(q_ref)).square().sum(-1)
    return 1.0 / (1.0 + error.square().sum(-1) / 0.092**2 + dv.square().sum(-1) / 0.59**2 + tilt / 0.17**2)
