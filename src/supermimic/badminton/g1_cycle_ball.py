"""Vector evaluation of the current free-flight ODE on the physics clock.

The array is private to the contact solver. Never provide later samples
to a controller. A new impact produces a new Air object and discards any
remaining samples of the interrupted initial-value problem.
"""

from __future__ import annotations

import math

import numpy as np


class FlightSamples:
    def __init__(self, step, *, chunk=512):
        if not math.isfinite(step) or step <= 0 or chunk < 1:
            raise ValueError("Require a positive clock period and chunk length")
        self.step, self.chunk = step, chunk
        self.arc = None
        self.start = 0
        self.data = ()

    def at(self, arc, tick, t):
        if tick * self.step != t:
            # Net, ground and external interrupts can lie between clock ticks.
            return arc.state(t)
        if self.arc is not arc or not self.start <= tick < self.start + len(self.data):
            end = min(tick + self.chunk, 1 + math.floor(arc.end / self.step))
            if tick >= end:
                return arc.state(t)
            ticks = np.arange(tick, end, dtype=np.int64)
            states = arc.state(ticks * self.step)
            self.start, self.arc, self.data = tick, arc, states
        return self.data[tick - self.start]
