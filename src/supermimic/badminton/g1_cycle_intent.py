"""Adjust the requested racket outcome for an off-axis approach.

This is an optional pre-strike calculation. Inputs are the sensor forecast,
a nominal *request* and an estimated drag. No simulated future state is used.
Actual shuttle dynamics and contact are independent of this module.
"""

from __future__ import annotations

import math

import numpy as np


def height(start, horizontal, rise, distance, drag, steps=32):
    """Height at a horizontal distance, with quadratic drag.

    Parameterize by horizontal distance s. If w = dz/ds, b = 1/(ds/dt)^2,
    w' = -g*b and b' = 2*k*b*sqrt(1+w*w). Stop below ground.
    """
    w = rise / horizontal
    b = 1.0 / (horizontal * horizontal)
    ds = distance / steps
    z = start
    for _ in range(steps):
        half_w = w - 4.905 * ds * b
        half_b = b + ds * drag * b * math.sqrt(1.0 + w * w)
        z += ds * half_w
        if z < 0.0:
            break
        w -= 9.81 * ds * half_b
        b += 2.0 * ds * drag * half_b * math.sqrt(1.0 + half_w * half_w)
    return z


def aim(forecast, baseline, drag, gain):
    """Choose a direction and elevation before movement begins, in court axes."""
    if not 0.0 <= gain <= 1.0 or not 0.0 <= drag <= 1.0:
        raise ValueError("Invalid racket intent parameters")
    before = np.asarray(baseline, dtype=float)
    x, y, z = map(float, forecast[:3])
    vx, vy, vz = map(float, before)
    if not gain or abs(vx) < 2.0 or x * vx >= 0.0 or z < 0.04:
        return before.copy()
    # Keep the intended line when there is room. A translated acceleration
    # run can put a once safe cross-court shot beyond the opposite sideline.
    horizontal = math.hypot(vx, vy)
    depth = abs(x)
    far = depth + (4.8 if vz < 0.0 else 5.65)
    mark = y + far * vy / abs(vx)
    change = math.atan2(float(np.clip(mark, -1.72, 1.72)) - y, far) - math.atan2(vy, abs(vx))
    azimuth = math.atan2(vy, abs(vx)) + float(np.clip(change, -0.22, 0.22))
    sx = math.cos(azimuth)
    if sx < 0.45:
        return before.copy()
    reach = depth / sx
    net_y = y + depth * math.tan(azimuth)
    margin = 1.524 + 0.026 * (net_y / 3.05) ** 2 + (0.205 if vz < 0.0 else 0.32)
    # Keep the original shot type and a small adaptation budget.
    budget = 3.8 if horizontal > 29.0 else 2.4
    hi = min(-0.50, vz + budget) if vz < -0.5 else vz + budget
    if height(z, horizontal, vz, reach, drag) < margin:
        lo = vz
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if height(z, horizontal, mid, reach, drag) < margin:
                lo = mid
            else:
                hi = mid
        vz = hi
    proposal = np.array([math.copysign(horizontal * sx, vx), horizontal * math.sin(azimuth), vz])
    return before + gain * (proposal - before)
