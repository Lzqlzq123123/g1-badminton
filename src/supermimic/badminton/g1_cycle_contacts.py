"""Read foot loads, floor and self-contact depths in one pass over mjData."""

from __future__ import annotations

import ctypes as ct

import mujoco
import numpy as np

from .g1_fit import native, pointer


class ContactAudit:
    def __init__(self, model, feet):
        ids = np.asarray(feet)
        if (
            ids.ndim != 2
            or ids.shape[0] != 2
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= model.ngeom).any()
            or np.intersect1d(ids[0], ids[1]).size
        ):
            raise ValueError("Need disjoint contact geometries for both G1 feet")
        self.model = model
        self.floor = model.geom("floor").id
        self.labels = np.full(model.ngeom, -1, dtype=np.int32)
        self.labels[ids[0]] = 0
        self.labels[ids[1]] = 1
        self.labels.setflags(write=False)
        self.labels_ptr = ct.c_void_p(self.labels.ctypes.data)
        self.buffer = np.empty(7)
        self.out = pointer(self.buffer)
        self.lib = native("g1_cycle_contacts")

    def _data(self, d):
        if not isinstance(d, mujoco.MjData) or d.model is not self.model:
            raise ValueError("Contact audit must use data belonging to the same model")
        return pointer(d)

    def measure(self, d):
        if self.lib.measure_contacts(
            pointer(self.model), self._data(d), self.floor, self.labels_ptr, self.out
        ):
            raise ValueError("Invalid floor")
        result = self.buffer
        pair = (int(result[5]), int(result[6])) if result[3] > 0 else None
        return result[:2].copy(), float(result[2]), float(result[3]), pair

    def floor_contact(self, d):
        idx = self.lib.deepest_floor(self._data(d), self.floor, self.labels_ptr, self.model.ngeom, self.out)
        if idx < 0:
            return None, 0.0
        name = self.model.geom(idx).name or self.model.body(self.model.geom_bodyid[idx]).name
        return name, float(self.buffer[0])
