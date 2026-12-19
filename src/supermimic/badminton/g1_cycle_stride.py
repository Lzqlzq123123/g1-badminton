"""Precompute approach geometry from the frozen actuator student.

The feature table is independent of test launches and outcomes. All lookups
at run time use the candidate index and the proposed step, never the future
trajectory of either player.
"""

from __future__ import annotations

import numpy as np
import torch


def descriptor(q, v, soles, lead):
    """Pelvis displacement and speed until the predicted final takeoff."""
    from .g1_audit import jump

    if not 0 <= lead < len(q) or len(q) != len(v) or np.shape(soles) != (len(q), 2):
        raise ValueError("Bad stride description")
    air = jump(np.arange(len(q)) * 0.01, soles, lead * 0.01)
    takeoff = air["takeoff_s"]
    i = lead if takeoff is None else round(takeoff * 100.0)
    delta = q[i, :2] - q[0, :2]
    speed = np.linalg.norm(v[: i + 1, :2], axis=1)
    path = np.linalg.norm(np.diff(q[: i + 1, :2], axis=0), axis=1).sum()
    return np.asarray(
        [
            *delta,
            speed.max(),
            path,
            0.01 * i,
            0.01 * (lead - i),
            air["flight_s"],
            air["peak_low_foot_m"],
            *v[i, :3],
            q[i, 2],
            q[lead, 2],
            soles[lead].min(),
        ],
        np.float32,
    )


def catalogue(path, footwork, names):
    import mujoco

    from .g1_cycle import Cycle
    from .g1_cycle_route import load_steps
    from .mimic_motor import build

    policy, docs = Cycle.load(path)
    models = {hand: build(hand) for hand in ("left", "right")}
    body = []
    for name in names:
        if name not in docs:
            raise ValueError("Missing motion " + name)
        doc = docs[name]
        model, data, mot = models[doc["hand"]]
        arr = policy.generate(doc)
        heights = []
        for pose in arr["q"]:
            data.qpos[:] = pose
            mujoco.mj_fwdPosition(model, data)
            heights.append(mot.sole_clearance(data))
        body.append(descriptor(arr["q"], arr["v"], np.asarray(heights), doc["lead"]))
    body.append(np.zeros_like(body[0]))
    steps = []
    for hand, options in load_steps(footwork).items():
        sign = 1 if hand == "left" else -1
        for s in options:
            peak = np.linalg.norm(s.commands["v"][:, :2], axis=1).max()
            steps.append([sign, *s.offset, 0.01 * s.ticks, peak])
    result = dict(
        body=torch.as_tensor(np.stack(body)), steps=torch.tensor(steps, dtype=torch.float32).reshape(-1, 5)
    )
    if not all(torch.isfinite(t).all() for t in result.values()):
        raise ValueError("Nonfinite nominal movement")
    return result


def infer(player, index, table):
    """Compute descriptors for new motor experts in separate kinematic data.

    Keep the unknown entry in the embedding and the zero row in the archived
    table. Only geometric features may differentiate unseen actions.
    """
    import mujoco

    if table is None:
        raise ValueError("A stride-trained preference policy is required")
    body = table["body"]
    count = len(body) - 1
    if (body.shape != (count + 1, 14) or index.shape != (len(player.docs),)
        or np.any(index < 0) or np.any(index > count)):
        raise ValueError("Invalid stride index")
    new_index = index.copy()
    missing = np.flatnonzero(index == count)
    if not len(missing):
        return new_index, table
    scratch = mujoco.MjData(player.m)
    descriptors = []
    for i in missing:
        plan = player.book[int(i)]
        soles = []
        for pose in plan["q"]:
            scratch.qpos[:] = pose
            mujoco.mj_fwdPosition(player.m, scratch)
            soles.append(player.mot.sole_clearance(scratch))
        values = descriptor(plan["q"], plan["v"], np.asarray(soles), player.docs[i]["lead"])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite student stride")
        new_index[i] = len(body) + len(descriptors)
        descriptors.append(values)
    extra = torch.as_tensor(np.stack(descriptors), dtype=body.dtype, device=body.device)
    return new_index, dict(table, body=torch.cat((body, extra), 0))


def inputs(x, ids, table):
    """Combine signed step and stroke displacement, with exact step matching."""
    body = table["body"][ids]
    shift = x[:, 29:31]
    steps = table["steps"]
    peak = torch.zeros_like(x[:, 0])
    idx = torch.zeros_like(ids)
    matched = torch.zeros_like(ids, dtype=torch.bool)
    if len(steps):
        key = x[:, [0, 29, 30, 37]]
        # Compare signed offsets, duration and side. If a new step is not
        # in the table, use the stroke peak without claiming extra speed.
        error = (key[:, None] - steps[None, :, :4]).abs().amax(2)
        diff, idx = error.min(1)
        matched = diff < 1.0e-5
        peak = torch.where(matched, steps[idx, 4], peak)
    move = body[:, :2]
    combined = (shift + move).norm(dim=1)
    maximum = torch.maximum(body[:, 2], peak)
    direct = move.norm(dim=1)
    length = shift.norm(dim=1)
    prj = (move * shift).sum(1) / direct.clamp_min(0.01)
    floor = torch.minimum((combined - 0.8) / 0.12, (maximum - 2.0) / 0.22)
    ratios = [
        combined,
        maximum,
        direct,
        peak,
        prj,
        direct + length - combined,
        floor.clamp(-4.0, 4.0),
        ((combined - 0.8) / 0.08).sigmoid(),
        combined / (x[:, 1] + x[:, 37]).clamp_min(0.04),
    ]
    features = [torch.stack(ratios, 1), body]
    if "pressure" in table:
        from .g1_cycle_pushprior import lookup

        features.append(lookup(table["pressure"], x, ids, idx, matched))
    return torch.cat(features, 1)
