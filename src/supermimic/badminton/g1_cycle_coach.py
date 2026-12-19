"""Batched offline arm corrections conditioned on real approach states.

The teacher operates on independent short branches only. It solves for the
14 amplitudes of two smooth motor pulses per hitting-arm joint. Endpoint
costs use the measured string plane, contact Jacobian and inertia; they are
not a reward for an actual hit. Only a separate continuous trial with the
student and the moving shuttle can make that determination.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import warp as wp

from .g1_aim import basis
from .g1_cycle import Cycle
from .g1_cycle_native import synthesize
from .g1_cycle_warp import common
from .g1_swing_warp import Swings, tangent


class TerminalBank:
    def __init__(self, args, m, d, device):
        net, docs = Cycle.load(args.model)
        self.site = m.site("near/sweet_spot").id
        self.names = getattr(args, "bank_names", None) or [
            k for k, v in docs.items() if v["hand"] == args.hand
        ]
        self.n = len(self.names)
        self.T = args.window
        from .g1_cycle_banks import load_laws

        data = load_laws(args.law)
        self.combined = bool(data.get("combined", False))
        rows = []
        for k in self.names:
            b = synthesize(net, docs[k], m, d)
            end = docs[k]["lead"]
            s = slice(end - self.T, end)
            law = data[k + "_law"][-self.T :]
            if len(law) < self.T:
                law = np.pad(law, ((self.T - len(law), 0), (0, 0), (0, 0)))
            rows.append(
                dict(
                    q=b["q"][s],
                    v=b["v"][s],
                    u=b["ctrl"][s],
                    K=b["K"][s] + law[:, :, :70],
                    after_q=b["q"][end],
                    after_v=b["v"][end],
                    after_k=b["K"][end],
                    after_u=b["ctrl"][end],
                    D=law[:, :, 70:],
                    sign=b["hits"][end, 0],
                    endpoint=data[k + "_endpoint"],
                )
            )
        for key in rows[0]:
            setattr(
                self,
                key,
                torch.as_tensor(np.stack([r[key] for r in rows]), device=device, dtype=torch.float32),
            )


def pulse(hand, window, span):
    return basis(hand, np.arange(window + 1, dtype=float), span)


class Teacher(Swings):
    def __init__(self, args):
        super().__init__(args, TerminalBank)
        self.sweep = None
        if getattr(args, "moving", False):
            from .g1_cycle_surface import Sweep

            self.sweep = Sweep(self)
        self.delta = torch.tensor(
            pulse(args.hand, args.window, self.span.cpu().numpy()), dtype=torch.float32, device=self.device
        )
        self.jac = torch.empty((self.n, 3, 35), device=self.device)
        self.inv = torch.empty_like(self.v)
        self.body = torch.full(
            (self.n,), int(self.m.site_bodyid[self.bank.site]), dtype=torch.int32, device=self.device
        )

    def reset(self, amplitude, seed):
        self.record.fill_(1.0)

    def observe(self, t):
        return self.q, self.v

    def evaluate(self, state, params):
        import mujoco_warp as mw

        ix = state["idx"]
        b = self.bank
        self.q.copy_(state["q"])
        self.v.copy_(state["v"])
        self.ctrl[:, self.act] = b.u[ix, 0]
        self.clear[0].copy_(state["warm"])
        self.clear[1].zero_()
        failed = torch.zeros_like(ix, dtype=torch.bool)
        active = 15 if self.args.hand == "left" else 22
        for k in range(self.steps):
            dx = tangent(self.q, self.v, b.q[ix, k], b.v[ix, k])
            dx[:, :2] -= state["offset"]
            feedback = (b.K[ix, k] @ dx[:, :, None]).squeeze(-1)
            bias = (b.D[ix, k] @ state["aim"][:, :, None]).squeeze(-1)
            if b.combined:
                inc = (feedback + bias).clamp(-0.60 * self.span, 0.60 * self.span)
            else:
                inc = feedback.clamp(-0.60 * self.span, 0.60 * self.span) + bias
            # The joint PD torque loop always remains active. Reduce only
            # the outer feedback that resists moving the hitting arm.
            inc[:, active : active + 7] *= self.args.arm_feedback
            u = b.u[ix, k] + inc + params @ self.delta[:, k]
            self.ctrl[:, self.act] = u
            graph = self.sweep.graph[0] if self.sweep is not None and k + 1 == self.steps else self.graph
            wp.capture_launch(graph, stream=self.stream)
            failed |= (self.overflow & self.mask).ne(0)
        forecast = state["forecast"]
        pos, velocity = forecast[:, :3], forecast[:, 3:]
        if self.sweep is not None:
            dx = tangent(self.q, self.v, b.after_q[ix], b.after_v[ix])
            dx[:, :2] -= state["offset"]
            inc = (b.after_k[ix] @ dx[:, :, None]).squeeze(-1)
            self.ctrl[:, self.act] = b.after_u[ix] + inc.clamp(-0.60 * self.span, 0.60 * self.span)
            wp.capture_launch(self.sweep.graph[1], stream=self.stream)
            failed |= (self.overflow & self.mask).ne(0)
            pos, velocity, timing = self.sweep.locate(self, state)
        normal = self.matrix[:, :, 2] * b.sign[ix, None]
        local = (self.matrix.transpose(1, 2) @ (pos - self.spot)[:, :, None]).squeeze(-1)
        contact = pos - 0.013 * normal
        with wp.ScopedStream(self.stream):
            mw.crb(self.model, self.data)
            mw.factor_m(self.model, self.data)
            mw.jac(
                self.model,
                self.data,
                wp.from_torch(self.jac),
                None,
                wp.from_torch(contact, dtype=wp.vec3),
                wp.from_torch(self.body),
            )
            row = (normal[:, None, :] @ self.jac).squeeze(1).contiguous()
            mw.solve_m(self.model, self.data, wp.from_torch(self.inv), wp.from_torch(row))
        speed = (row * self.v).sum(1)
        inverse_mass = (row * self.inv).sum(1)
        rel = speed - (velocity * normal).sum(1)
        out = velocity + normal * (1.72 * rel / (1.0 + 0.005 * inverse_mass))[:, None]
        diff = state["goal"] - velocity
        direction = torch.nn.functional.normalize(diff, dim=1)
        required = (direction * velocity).sum(1) + diff.norm(dim=1) * (1.0 + 0.005 * inverse_mass) / 1.72
        depth = local[:, 2] * b.sign[ix] - 0.017
        lateness = depth / 0.00075
        if self.sweep is not None:
            lateness = depth / 0.00075 + timing / self.args.timing
        err = torch.cat(
            [
                lateness[:, None],
                (normal - direction) / 0.0035,
                (speed - required)[:, None] / 0.073,
                local[:, 0:1] / 0.048,
                local[:, 1:2] / 0.037,
            ],
            dim=1,
        )
        if not torch.isfinite(err).all() or failed.any():
            raise ArithmeticError(f"Invalid branch {int(failed.sum())}")
        return err, torch.cat([depth[:, None], local[:, :2], out, inverse_mass[:, None]], dim=1)


def expanded(items, repeats):
    return {k: x.repeat_interleave(repeats, 0) for k, x in items.items()}


@torch.no_grad()
def optimize(task, batch, args):
    n = len(batch["idx"])
    width = 14
    count = width + 1
    if n * count != task.n:
        raise ValueError("Expected one center and one probe per mode")
    obs = expanded(batch, count)
    dev = task.device
    base = torch.zeros((n, width), device=dev)
    probes = torch.cat([torch.zeros((1, width), device=dev), torch.eye(width, device=dev)], dim=0)
    step = torch.full((n,), args.epsilon, device=dev)
    trust = torch.full_like(step, args.trust)
    reg = torch.full_like(step, args.reg)
    best = torch.full_like(trust, 1.0e15)
    params = base.clone()
    record = torch.zeros((n, 7), device=dev)
    jac = torch.empty((n, 7, width), device=dev)
    history = []
    for j in range(args.loops + 1):
        perturbed = params[:, None, :] + probes[None] * step[:, None, None]
        errs, values = task.evaluate(obs, perturbed.flatten(0, 1))
        allerr = errs.reshape(n, count, -1)
        error = allerr[:, 0]
        feat = values[::count]
        if j == 0:
            raw = feat.clone()
        score = error.square().sum(1) + args.reg * params.square().sum(1)
        take = score < best
        base = torch.where(take[:, None], params, base)
        best = torch.minimum(best, score)
        record = torch.where(take[:, None], feat, record)
        history.append(best.clone())
        impact = (allerr[:, 1:] - error[:, None]) / step[:, None, None]
        jac = torch.where(take[:, None, None], impact.transpose(1, 2), jac)
        if j == args.loops:
            break
        # A rejected step backs off from the previous iterate. Numerical
        # probes cannot be mistaken for changes to the live arm or shuttle.
        A = impact.transpose(1, 2).double()
        gram = A @ A.transpose(1, 2)
        gram.diagonal(dim1=1, dim2=2).add_(reg[:, None])
        rhs = error.double() - (args.reg / reg)[:, None] * (A @ params.double()[:, :, None]).squeeze(-1)
        solution = torch.linalg.solve_ex(gram, rhs[:, :, None])[0]
        correction = (-(A.transpose(1, 2) @ solution).squeeze(-1)).float() - params * (args.reg / reg)[
            :, None
        ]
        correction *= torch.minimum(torch.ones_like(trust), trust / correction.norm(dim=1).clamp_min(1.0e-7))[
            :, None
        ]
        proposal = (params + correction).clamp(-args.bound, args.bound)
        params = torch.where(take[:, None], proposal, 0.4 * params + 0.6 * base)
        step = torch.where(take, (step * 0.72).clamp_min(0.00024), step)
        trust = torch.where(take, (trust * 1.2).clamp_max(max(0.30, args.trust)), trust * 0.58)
        reg = torch.where(take, (reg * 0.72).clamp_min(args.reg), reg * 1.6)
    return dict(
        **batch,
        raw=raw,
        achieved=record,
        correction=base,
        jac=jac,
        merit=best,
        progress=torch.stack(history, dim=1),
    )


def inputs(folder, hand, window, keys):
    order = None
    loaded = []
    for path in sorted(folder.glob(hand + "_*.pt")):
        x = torch.load(path, weights_only=True, map_location="cpu")
        if x.pop("window") != window:
            raise ValueError("Incompatible measurement horizon")
        names = x.pop("names")
        if loaded and names != order:
            raise ValueError("Different skills in the same hand")
        order = names
        mask = x.pop("good")
        if keys:
            mask &= torch.tensor([name in keys for name in names])[x["idx"]]
        loaded.append({k: v[mask] for k, v in x.items()})
    if not loaded or not any(len(item["idx"]) for item in loaded):
        raise ValueError("No measured state batches for the requested hand and skills")
    return order, {k: torch.cat([r[k] for r in loaded]) for k in loaded[0]}


def stats(data):
    result = []
    for key in ("raw", "achieved"):
        z = data[key]
        err = (z[:, 3:6] - data["goal"]).norm(dim=1)
        radius = (z[:, 1:3] / z.new_tensor([0.135, 0.101])).norm(dim=1)
        ok = (err < 0.4) & (radius < 0.9) & (z[:, 0].abs() < 0.0016)
        result.append(
            [
                round(float(v), 4)
                for v in (z[:, 0].abs().median(), err.median(), radius.median(), ok.float().mean())
            ]
        )
    return result


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.worlds = args.group * 15
    args.out.mkdir(exist_ok=args.resume, parents=True)
    cfg = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "resume"}, default=str))
    config = args.out / "config.json"
    if args.resume:
        if (dict(moving=False, timing=0.030) | json.loads(config.read_text())) != cfg:
            raise ValueError("Refusing to mix teacher settings")
    else:
        config.write_text(json.dumps(cfg, indent=2))
    t = monotonic()
    for hand in args.hands:
        args.hand = hand
        names, states = inputs(args.samples_from, hand, args.window, args.keys)
        args.bank_names = names
        task = Teacher(args)
        if task.bank.names != names:
            raise ValueError("Measurement and policy skills differ")
        order = torch.randperm(len(states["idx"]))
        batches = order.split(args.group)
        for i, indices in enumerate(batches[: args.batches]):
            if len(indices) != args.group:
                continue
            file = args.out / f"{hand}_{i:04}.pt"
            if args.resume and file.is_file():
                saved = torch.load(file, weights_only=True, map_location="cpu")
                if (
                    saved["names"] != names
                    or saved["window"] != args.window
                    or any(not torch.equal(v[indices], saved[k]) for k, v in states.items())
                    or not torch.isfinite(saved["correction"]).all()
                ):
                    raise ValueError(f"Measurements changed in {file}")
                print("checked", file.name, flush=True)
                continue
            sample = {k: v[indices].cuda() for k, v in states.items()}
            result = optimize(task, sample, args)
            data = {k: v.cpu() for k, v in result.items()}
            tmp = args.out / "save.tmp"
            torch.save(dict(names=names, window=args.window, **data), tmp)
            tmp.replace(file)
            print(hand, i, round(monotonic() - t, 2), stats(data), flush=True)
        del task


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--samples-from", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--moving", action="store_true")
    p.add_argument("--timing", type=float, default=0.030)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--hands", nargs="+", default=["left", "right"])
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--group", type=int, default=384)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--batches", type=int)
    p.add_argument("--epsilon", type=float, default=0.0028)
    p.add_argument("--arm-feedback", type=float, default=1.0)
    p.add_argument("--bound", type=float, default=0.39)
    p.add_argument("--reg", type=float, default=80.0)
    p.add_argument("--trust", type=float, default=0.15)
    main(p.parse_args())
