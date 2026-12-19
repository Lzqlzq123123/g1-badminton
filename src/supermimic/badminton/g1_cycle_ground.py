"""Change contact conditions in independent MuJoCo Warp worlds.

Surface parameters affect the simulated plant only. No material id, friction
or compliance enters the control observation. World slots are reused with
different incoming flights, starting states and actions on every update.
"""

from __future__ import annotations

import numpy as np
import torch


def domains(strength):
    if not 0.0 <= strength <= 1.5:
        raise ValueError("Invalid ground variation")
    table = np.array(
        [
            [0.020, 0.600],  # control
            [0.019, 0.590],
            [0.017, 0.615],
            [0.020, 0.565],
            [0.018, 0.577],
            [0.015, 0.598],
            [0.021, 0.628],
            [0.019, 0.556],
        ]
    )
    return table[0] + strength * (table - table[0])


def material(source, feet, values):
    if source.ndim != 3 or source.shape[0] != 1:
        raise ValueError("Expected one original geom table")
    out = source.repeat(len(values), 1, 1)
    ids = torch.as_tensor(feet, dtype=torch.long, device=source.device).ravel()
    out[:, ids, 0] = torch.as_tensor(values, dtype=source.dtype, device=source.device)[:, None]
    return out.contiguous()


def install(plant, strength):
    """Use Warp's worldid modulo broadcast axis for two contact arrays."""
    import warp as wp

    table = domains(strength)
    if plant.n % len(table):
        raise ValueError("Give equal numbers of environments to all contact models")
    feet = plant.foot_capsules.ravel()
    plant.ground_table = table
    plant.ground_arrays = []
    for name, column in (("geom_solref", 0), ("geom_friction", 1)):
        field = getattr(plant.model, name)
        data = wp.to_torch(field)
        expected = table[0, column]
        if not torch.allclose(data[0, feet, 0], torch.full_like(data[0, feet, 0], expected)):
            raise ValueError(f"Unexpected default for {name}")
        replacement = material(data, feet, table[:, column])
        plant.ground_arrays.append(replacement)
        setattr(plant.model, name, wp.from_torch(replacement, dtype=field.dtype))


def report(plant, inside):
    table = plant.ground_table
    data = torch.stack((plant.fell, plant.closed, inside & plant.closed, plant.hit_ok), -1).float()
    groups = data.reshape(-1, len(table), 4).mean(0).cpu().numpy()
    return [
        dict(
            seconds=float(time),
            friction=float(mu),
            fall=float(a),
            stable=float(b),
            return_stable=float(c),
            hit=float(d),
            count=len(data) // len(table),
        )
        for (time, mu), (a, b, c, d) in zip(table, groups, strict=True)
    ]
