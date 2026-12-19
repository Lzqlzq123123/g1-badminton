"""Measure a moving contact in a short offline branch for distillation.

Record bracket states at every 0.5 ms physics step, find a potential crossing
of the intended side of the string plane and interpolate the free joint on
that step. The optimizer receives continuous errors even for shots outside
the ellipse. Only native swept contacts are counted by the benchmark.
"""

from __future__ import annotations

import torch
import warp as wp

from .video_flight import DRAG


@wp.kernel
def _capture(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    spot: wp.array2d(dtype=wp.vec3),
    orient: wp.array2d(dtype=wp.mat33),
    site: int,
    frame: int,
    position: wp.array3d(dtype=float),
    velocity: wp.array3d(dtype=float),
    plane: wp.array3d(dtype=float),
):
    i = wp.tid()
    for j in range(36):
        position[frame, j, i] = q[i, j]
    for j in range(35):
        velocity[frame, j, i] = v[i, j]
    for j in range(3):
        plane[frame, j, i] = spot[i, site][j]
        plane[frame, j + 3, i] = orient[i, site][j, 2]


def flight_at(start, dt):
    """Midpoint integration from the central estimate, |dt| <= 10 ms."""
    v = start[..., 3:]
    gravity = v.new_tensor([0.0, 0.0, -9.81])
    a = gravity - DRAG * v.norm(dim=-1, keepdim=True) * v
    mid = v + 0.5 * dt * a
    accel = gravity - DRAG * mid.norm(dim=-1, keepdim=True) * mid
    return start[..., :3] + dt * mid, v + dt * accel


class Sweep:
    def __init__(self, teacher):
        import mujoco_warp as mw

        self.steps = n = teacher.args.substeps
        self.worlds = teacher.n
        self.center = n - 1
        self.step = teacher.dt
        self.time = (
            torch.arange(1 - n, n + 1, device=teacher.device, dtype=torch.float32)[:, None, None] * self.step
        )
        self.index = torch.arange(self.worlds, device=teacher.device)
        self.store = [torch.empty((2 * n, w, self.worlds), device=teacher.device) for w in (36, 35, 6)]
        buffers = [wp.from_torch(r) for r in self.store]
        data = teacher.data

        def inputs(k):
            return [data.qpos, data.qvel, data.site_xpos, data.site_xmat, teacher.bank.site, k, *buffers]

        wp.launch(_capture, dim=self.worlds, inputs=inputs(0), stream=teacher.stream)
        torch.cuda.synchronize()
        self.graph = []
        with wp.ScopedStream(teacher.capture_stream):
            for half in range(2):
                with wp.ScopedCapture(
                    device="cuda:0", stream=teacher.capture_stream, force_module_load=False
                ) as cap:
                    for k in range(half * n, (1 + half) * n):
                        mw.step(teacher.model, data)
                        mw.fwd_kinematics(teacher.model, data)
                        wp.launch(_capture, dim=self.worlds, inputs=inputs(k))
                self.graph.append(cap.graph)

    def locate(self, teacher, state):
        import mujoco_warp as mw

        b = teacher.bank
        ix = state["idx"]
        world = self.index
        q, v, plane = (r.transpose(1, 2) for r in self.store)
        forecast = state["forecast"]
        pos = flight_at(forecast[None], self.time)[0]
        normal = plane[:, :, 3:] * b.sign[ix][None, :, None]
        error = ((pos - plane[:, :, :3]) * normal).sum(2) - 0.017
        crosses = (error[:-1] >= 0.0) & (error[1:] < 0.0)
        penalty = (error[:-1].abs() + error[1:].abs()).clamp_max(1.0)
        cost = torch.where(crosses, self.time[:-1, :, 0].abs(), 2.0 + penalty)
        lo = cost.argmin(0)
        hi = lo + 1
        a = error[lo, world]
        c = error[hi, world]
        fraction = torch.where(
            crosses[lo, world], a / (a - c).clamp_min(1.0e-7), (c.abs() < a.abs()).float()
        ).clamp(0.0, 1.0)

        def interp(x):
            return torch.lerp(x[lo, world], x[hi, world], fraction[:, None])

        hit_q = interp(q)
        hit_q[:, 3:7] = torch.nn.functional.normalize(hit_q[:, 3:7], dim=1)
        # This is a contact measurement in a scratch branch. No continuation
        # or deployment trajectory is generated from this interpolated state.
        teacher.q.copy_(hit_q)
        teacher.v.copy_(interp(v))
        with wp.ScopedStream(teacher.stream):
            mw.fwd_kinematics(teacher.model, teacher.data)
        dt = ((lo - self.center) + fraction) * self.step
        r, u = flight_at(forecast, dt[:, None])
        return r, u, error[self.center]
