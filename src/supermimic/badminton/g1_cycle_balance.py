"""Offline feedback distillation under contact and command uncertainty.

Estimate transitions of the full 29-motor plant around each support change,
solve a stochastic finite-horizon regulator, then select with nonlinear
rollouts including landing. No solver is used by the deployed policy.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np

from .g1_ddp import Model, hit_terms, refine_prior, riccati
from .g1_skills import equilibrium
from .mimic_motor import build


@lru_cache(maxsize=4)
def plant(hand, threads=1):
    m, d, w = build(hand)
    return Model(m, w, threads, contact_segments=True), d, w


def transition(folder, cache, threads, seed):
    """Different contact depths and uncertainties give several local modes."""
    cache.mkdir(exist_ok=True, parents=True)
    name = folder.name
    hand = name.rsplit("_", 1)[1]
    model, _, _ = plant(hand, threads)
    data = dict(np.load(folder / "control.npz"))
    n = len(data["ctrl"])
    rng = np.random.default_rng(seed)
    stack = []
    for offset in (0.0, 0.0009, -0.0009, 0.0028, -0.0028, 0.005, -0.005):
        q = data["q"][:-1].copy()
        v = data["v"][:-1] + data["recoil"]
        if offset:
            q[:, 2] += offset
            q[:, 7:] += rng.normal(0, 0.002, (n, 29))
            v += rng.normal(0, 0.032, (n, 35))
        F, _ = model.linearize(q, v, data["ctrl"], data["steps"], pieces=2 if offset else 4)
        if offset:
            stack.append(F.astype("f"))
        else:
            np.save(cache / (name + ".npy"), F)
    np.save(cache / (name + "_e.npy"), np.stack(stack))


def feedback(modes, H, mix, risk):
    """Quadratic value propagation through random contact linearizations."""
    n, nx, nz = modes.shape[1:]
    if H.shape != (n + 1, nz, nz) or not 0.0 <= mix <= 1.0 or not 0.0 <= risk <= 1.0:
        raise ValueError("Incompatible quadratic model")
    w = np.r_[1.0 - mix, np.full(len(modes) - 1, mix / (len(modes) - 1))]
    mean = np.einsum("k,kijh->ijh", w, modes)
    if not risk:
        return riccati(mean, np.zeros((n, nx)), H, np.zeros((n + 1, nz)))[0]
    K = np.empty((n, nz - nx, nx))
    P = H[-1, :nx, :nx]
    for i in range(n - 1, -1, -1):
        f = mean[i]
        A = H[i] + f.T @ P @ f
        diff = modes[:, i] - f
        covariance = diff.swapaxes(-2, -1) @ (P @ diff)
        A += risk * np.einsum("k,kij->ij", w, covariance)
        A = (A.T + A) * 0.5
        K[i] = np.linalg.solve(A[nx:, nx:], -A[nx:, :nx])
        P = A[:nx, :nx] + A[:nx, nx:] @ K[i]
        P = (P + P.T) * 0.5
    if not np.isfinite(K).all():
        raise ArithmeticError("Unstable feedback synthesis")
    return K


def candidate(sim, b, obs, dynamics, params):
    if not params:
        return b["K"]
    effort, mix, risk, pose, rate, root, terminal, aim = params
    obj = refine_prior(sim, b, effort, terminal, aim, pose, rate)
    obj.Q[:6] *= root
    obj.Q[35:41] *= root
    H, _ = obj.quadratic(0, obj.X, obj.U, 0.0)
    return feedback(dynamics, H, mix, risk)


def assess(sim, d, w, b, doc, K, seed, trials):
    n = len(K)
    lead = doc["lead"]
    hold = 65
    goal = doc.get("finish_home", doc["home"])
    q, u = equilibrium(sim.m, w, doc["hand"], goal)

    def ext(a, v):
        return np.concatenate([a, np.broadcast_to(v, (hold,) + v.shape)])

    X = np.column_stack([b["q"], b["v"]])
    ref = ext(X[:-1], np.r_[q, np.zeros(35)])
    ref = np.vstack([ref, ref[-1]])
    U = ext(b["ctrl"], u)
    gains = ext(K, b["rest_gain"])
    steps = np.full(n + hold, 20)
    rng = np.random.default_rng(seed)
    shifts = np.repeat(U[None], trials, axis=0)
    # Include both small initial push-off errors and tracking errors at strike.
    amplitudes = rng.uniform(0.004, 0.028, (trials, 1, 1))
    shifts[1:, :4] += rng.normal(size=(trials - 1, 4, 29)) * amplitudes[1:] * sim.span
    j = 15 if doc["hand"] == "left" else 22
    shifts[1:, lead - 12 : lead, j : j + 7] += (
        rng.normal(size=(trials - 1, 1, 7)) * amplitudes[1:] * sim.span[j : j + 7] * 2.0
    )
    recoil = ext(b["recoil"], np.zeros(35))
    x, _, _ = sim.shoot(
        X[0],
        np.zeros(35),
        ref,
        shifts,
        steps,
        gains,
        np.zeros_like(U),
        np.zeros(trials),
        cap=0.60,
        recoil=recoil,
    )
    h = np.array([hit_terms(sim, d, y, b["hits"][lead])[0] for y in x[:, lead]])
    e = np.linalg.norm(x[:, :, :3] - ref[None, :, :3], axis=-1)
    distance = e.max(1)
    speed = np.linalg.norm(x[:, -20:, 36:39], axis=2).max(1)
    tilt = np.linalg.norm(x[:, -20:, 4:6], axis=2).max(1)
    stand = (distance < 0.32) & (e[:, -1] < 0.25) & (speed < 0.38) & (tilt < 0.165)
    contact = np.linalg.norm(h[:, :3], axis=1)
    quality = np.linalg.norm((h - h[:1]) / np.r_[[0.047] * 3, [0.057] * 3, 1.7], axis=1)
    value = 3.0 * stand + 0.7 * (distance < 0.16) + 1.4 / (1.0 + (distance / 0.055) ** 2)
    value += (
        0.6 / (1.0 + (speed / 0.075) ** 2) + 0.6 / (1.0 + (contact / 0.064) ** 2) + 0.6 / (1.0 + quality**2)
    )
    value += 0.2 / (1.0 + (e[:, -1] / 0.045) ** 2)
    return dict(
        score=round(float(value.mean()), 5),
        stand=int(stand.sum()),
        trials=trials,
        hit=int((contact < 0.10).sum()),
        drift=round(float(np.median(distance)), 5),
        end=round(float(np.median(speed)), 5),
    )


def proposals():
    yield ()
    for mix, risk in ((0.0, 0.0), (0.65, 0.0), (1.0, 0.0), (0.7, 0.03), (0.9, 0.16), (0.96, 0.55)):
        for effort, pose, rate, root, terminal, aim in (
            (0.21, 1.0, 1.0, 1.0, 25.0, 1.25),
            (0.109, 1.5, 0.65, 3.0, 35.0, 1.7),
            (0.355, 1.0, 0.8, 2.5, 40.0, 2.1),
            (0.175, 1.0, 1.25, 0.7, 14.0, 1.5),
        ):
            yield effort, mix, risk, pose, rate, root, terminal, aim


def search(job):
    folder, cache, out, seed, trials, params = job
    name = folder.name
    dest = out / name
    b = dict(np.load(folder / "control.npz"))
    doc = json.loads((folder / "metrics.json").read_text())
    sim, d, w = plant(doc["hand"])
    F = np.load(cache / (name + ".npy"))
    ens = np.load(cache / (name + "_e.npy"))
    dynamics = np.concatenate([F[None], ens])
    # Reject singular differences at discrete changes of the active set.
    norm = np.abs(dynamics).max((2, 3))
    ii, jj = np.where(norm > 600.0)
    dynamics[ii, jj] = dynamics[norm[:, jj].argmin(0), jj]
    candidates = []
    best = -np.inf
    for param in params:
        try:
            K = candidate(sim, b, doc, dynamics, param)
            metrics = assess(sim, d, w, b, doc, K, seed, trials)
        except (FloatingPointError, ArithmeticError, np.linalg.LinAlgError):
            continue
        candidates.append(dict(metrics, params=param))
        if metrics["score"] > best:
            best = metrics["score"]
            chosen = K
    dest.mkdir(exist_ok=False, parents=True)
    doc["feedback"] = max(candidates, key=lambda x: x["score"])
    (dest / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    (dest / "search.json").write_text(json.dumps(candidates, indent=2, allow_nan=False))
    np.savez(dest / "control.npz", **dict(b, K=chosen))
    return name, candidates[0], doc["feedback"]


def train(args):
    t = monotonic()
    for i, p in enumerate(args.skills):
        if not all((args.cache / (p.name + end)).is_file() for end in (".npy", "_e.npy")):
            transition(p, args.cache, args.workers, args.seed + i)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    jobs = [(p, args.cache, args.out, args.seed, args.trials, list(proposals())) for p in args.skills]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, a, b in pool.map(search, jobs):
            print(
                name,
                a["stand"],
                b["stand"],
                a["score"],
                b["score"],
                b["params"],
                round(monotonic() - t, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", nargs="+", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=193578)
    p.add_argument("--workers", type=int, default=16)
    train(p.parse_args())
