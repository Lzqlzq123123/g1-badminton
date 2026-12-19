"""Training distribution for the transition between two rallies' strokes.

Only initial states are retained from student visits. The new flight and the
subsequent actions are drawn independently. No future state, fall label or
previous action trace is made available to the policy.
"""

from __future__ import annotations

import numpy as np
import torch


def support_data(folders, names):
    """Separate validation points by launch seed, including both athletes."""
    items = {k: [] for k in names}
    for folder in folders:
        for path in sorted(folder.glob("init_*.npz")):
            with np.load(path, allow_pickle=False) as data:
                key = data["name"]
                q, v = data["q"], data["v"]
                seed = data["seed"]
                if q.shape != (len(key), 36) or v.shape != (len(key), 35) or seed.shape != key.shape:
                    raise ValueError("Malformed stance examples")
                valid = (
                    np.isfinite(q).all(1)
                    & np.isfinite(v).all(1)
                    & (np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1.0) < 1e-4)
                    & (q[:, 2] > 0.62)
                    & (q[:, 2] < 0.85)
                    & (np.linalg.norm(q[:, 4:6], axis=1) < 0.17)
                    & (np.linalg.norm(v[:, :3], axis=1) < 0.42)
                )
                for name in names:
                    ix = (key == name) & valid
                    if ix.any():
                        items[name].append(np.column_stack([q[ix], v[ix], seed[ix]]))
    return {k: np.vstack(v) for k, v in items.items() if v}


class SupportStarts:
    def __init__(self, folders, bank, device, share):
        if not 0.0 < share <= 1.0:
            raise ValueError("Invalid proportion of preceding rally postures")
        self.share = share
        items = support_data(folders, bank.names)
        if not items:
            raise ValueError("No relevant support samples")
        self.batch = {}
        for training in (True, False):
            rows = []
            for i, k in enumerate(bank.names):
                data = items.get(k, np.empty((0, 72)))
                z = data[((data[:, -1].astype(int) % 7) != 0) == training, :71]
                rows.append(z)
                if len(z) and np.linalg.norm(z[:, :2] - bank.q[i, 0, :2].cpu().numpy(), axis=1).max() > 0.38:
                    raise ValueError("Incompatible stance for " + k)
            sizes = np.array(list(map(len, rows)))
            if not sizes.sum():
                raise ValueError("Need examples in both training and validation splits")
            print(
                "support starts",
                "train" if training else "validation",
                dict(zip(bank.names, sizes.tolist(), strict=True)),
                flush=True,
            )
            indices = np.maximum(0, sizes.cumsum() - sizes)
            self.batch[training] = (
                torch.as_tensor(sizes, device=device),
                torch.as_tensor(indices, device=device),
                torch.as_tensor(np.vstack(rows), device=device, dtype=torch.float32),
            )

    def reset(self, q, v, ix, rng, training):
        sizes, base, data = self.batch[training]
        a, b = torch.rand((2, len(q)), device=q.device, generator=rng)
        mask = (sizes[ix] > 0) & (a < self.share)
        use = (base[ix] + (sizes[ix] * b).long()).clamp_max(len(data) - 1)
        x = data[use]
        q.copy_(torch.where(mask[:, None], x[:, :36], q))
        v.copy_(torch.where(mask[:, None], x[:, 36:], v))
        return mask


def coefficients(offset, radius, scale):
    length = offset.norm(dim=1, keepdim=True).clamp_min(1.0e-7)
    x, y = (offset / length * (length * scale / radius).clamp_max(1.0)).unbind(1)
    return torch.stack([x, y, x * x, 2.0 * x * y, y * y], dim=1)


class RunningField:
    """Same learned translations and feedback gains as the native student.

    The flight-dependent offset is chosen once. K is evaluated per tick to
    avoid replicating every 29 by 70 matrix across thousands of worlds.
    """

    def __init__(self, path, bank, device, scale, feedback):
        with np.load(path) as w:
            keys = [k for k in bank.names if k + "_size" in w]
            if len(keys) != 1:
                raise ValueError("Expected one running field per hand")
            name = keys[0]
            self.key = bank.names.index(name)
            self.radius = float(w[name + "_size"])
            self.scale = scale

            def put(x):
                return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=torch.float32)

            self.weights = put(w[name + "_weights"])
            self.ticks = (self.weights.shape[1] - 8) // 100
            if self.ticks != bank.docs[name]["lead"] + bank.docs[name]["follow"]:
                raise ValueError("Wrong running field horizon")
            self.gains = None
            if feedback:
                tensor = w[name + "_gains"].reshape(5, self.ticks, -1)
                self.gains = put(tensor.transpose(1, 0, 2) * feedback)

    def reset(self, bank, idx, job, offset):
        xy = job[:, 7:9] - offset - bank.goal[idx, :2]
        z = coefficients(xy, self.radius, self.scale) * (idx == self.key)[:, None]
        v = z @ self.weights
        self.coef = z
        self.path = v[:, :-8].reshape(len(idx), self.ticks, 100)
        self.rows = torch.arange(len(idx), device=idx.device)
        return v[:, -8:]

    def current(self, age):
        step = age.clamp(0, self.ticks - 1)
        active = ((age >= 0) & (age < self.ticks))[:, None]
        return self.path[self.rows, step] * active

    def matrix(self, age):
        step = age.clamp(0, self.ticks - 1)
        active = ((age >= 0) & (age < self.ticks))[:, None, None]
        value = torch.bmm(self.coef[:, None], self.gains[step])
        return value.reshape(len(step), 29, 70) * active


def randomize_start(q, v, generator, strength):
    """Noise only at initialization. No state writes during the approach."""
    if not 0.0 <= strength <= 2.0:
        raise ValueError("Expected 0 to 2 times the nominal perturbations")

    def sample(size):
        return 2.0 * torch.rand((len(q), size), generator=generator, device=q.device) - 1.0

    # Keep some nominal cases to guard performance on clean starts.
    amplitude = strength * ((sample(1) + 0.6).clamp(0.0, 1.0))
    q[:, 7:] += 0.0027 * amplitude * sample(29)
    v[:, 3:6] += 0.036 * amplitude * sample(3)
    v[:, 6:] += 0.050 * amplitude * sample(29)
    bias = 0.0016 * amplitude * sample(29)
    lag = 0.021 * amplitude * (1.0 + sample(1))
    return bias, lag


def vary_return(desired, incoming, inverse_mass, variation, margin=0.0):
    """Convert a changed request to a difference in contact coordinates.

    The same physical inbound velocity is used in both requests. This must
    never modify the shuttle. It changes only the command and its reward.
    """
    initial = desired - incoming
    initial[:, 2] += margin
    shifted = initial + variation
    lengths = torch.linalg.vector_norm(initial, dim=1)
    changed = torch.linalg.vector_norm(shifted, dim=1)
    difference = shifted / changed[:, None].clamp_min(0.1) - initial / lengths[:, None].clamp_min(0.1)
    speed = (incoming * difference).sum(1) + (changed - lengths) * (1.0 + 0.005 * inverse_mass) / 1.72
    return torch.cat((torch.zeros_like(difference), difference, speed[:, None]), dim=1)
