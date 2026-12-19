"""Batch short ballistic predictions without changing the shot model."""

from __future__ import annotations

import ctypes as ct
import subprocess
from functools import lru_cache

import numpy as np

from . import video_flight as reference


@lru_cache(maxsize=1)
def kernel():
    from .g1_fit import native

    try:
        fn = native("g1_cycle_rk").predict_flights
    except (OSError, subprocess.CalledProcessError):
        return None
    fn.restype = None
    fn.argtypes = [ct.c_size_t, ct.c_int, *([ct.c_void_p] * 5)]
    return fn


def flight(v, t, k=reference.DRAG, steps=40):
    v, t, k = (np.asarray(a, dtype=np.float64) for a in (v, t, k))
    if v.shape[-1:] != (3,) or not isinstance(steps, (int, np.integer)) or not 1 <= steps <= 65536:
        return reference.flight(v, t, k, steps)
    fn = kernel()
    if fn is None:
        return reference.flight(v, t, k, steps)
    shape = np.broadcast_shapes(v.shape[:-1], t.shape, k.shape)
    initial = np.require(np.broadcast_to(v, (*shape, 3)), requirements=["C", "A"])
    times = np.require(np.broadcast_to(t, shape), requirements=["C", "A"])
    drag = np.require(np.broadcast_to(k, shape), requirements=["C", "A"])
    dx = np.empty_like(initial)
    terminal = np.empty_like(initial)
    fn(
        times.size,
        int(steps),
        initial.ctypes.data,
        times.ctypes.data,
        drag.ctypes.data,
        dx.ctypes.data,
        terminal.ctypes.data,
    )
    if not np.isfinite(terminal).all() or not np.isfinite(dx).all():
        return reference.flight(v, t, k, steps)
    return dx, terminal


def shoot(delta, t, k=reference.DRAG, steps=40):
    return reference.shoot(delta, t, k, steps, integrator=flight)
