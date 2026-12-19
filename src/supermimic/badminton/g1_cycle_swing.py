"""Run the deployed swing actors in asynchronous PPO worlds.

A launch only schedules a decision time. The actor reads the actual body
error when that time arrives. All network calls, commands and physics stay
on the simulation device. Native contact correction at 60 and 30 ms is
still evaluated separately, as it requires a second contact simulation.
"""

from __future__ import annotations

import numpy as np
import torch

from .g1_aim import basis
from .g1_cycle_guard import Guard, action
from .g1_cycle_reflex import Swing, descriptor


class SwingBank:
    def __init__(self, paths, guard, bank, law, hand, span):
        self.device = span.device
        self.arm = slice(15, 22) if hand == "left" else slice(22, 29)
        gains = span.cpu().numpy()
        available = {}
        for file in paths:
            model = Swing(file)
            for name, network in model.actors.items():
                if name in available:
                    raise ValueError(f"Duplicate swing policy for {name}")
                available[name] = model.window, model.residual, network.eval().to(self.device)
        self.models = {}
        self.windows = np.zeros(len(bank.names), dtype=int)
        self.shifts = span.new_zeros((len(bank.names), 2))
        counter = Guard(guard) if guard else None
        self.free = None
        if counter is not None:
            self.guard_lead = counter.lead
            self.free = span.new_zeros((len(bank.names), 12, 29))
        for i, k in enumerate(bank.names):
            parent = str(law.get(k + "_parent", k))
            if counter is not None:
                c = counter.gains.get(k, counter.gains.get(parent))
                if c is not None:
                    self.free[i] = span.new_tensor(action(hand, gains, c))
            key = k if k in available else parent
            if key not in available:
                continue
            if key != k:
                self.shifts[i] = span.new_tensor(
                    np.subtract(bank.docs[k]["point"][:2], bank.docs[key]["point"][:2])
                )
            window, residual, module = available[key]
            if window <= 0 or window > bank.docs[k].get("lead", window):
                raise ValueError(f"Invalid activation window for {key}")
            self.windows[i] = window
            pulse = span.new_tensor(basis(hand, np.arange(window + 1), gains)[:, :, self.arm])
            self.models[i] = (residual, module, pulse)
        if not self.models:
            raise ValueError("No swing policies match the chosen hand and goals")

    def reset(self, ids, lead, arrival, goal):
        # One index transfer per collection. Never synchronize a GPU mask
        # per control tick or export live robot state for inference.
        selected, impact = torch.stack((ids, lead)).cpu().numpy()
        self.ids, self.lead = ids, lead
        windows = self.windows[selected]
        self.start = lead - lead.new_tensor(windows)
        self.events = {}
        self.goal = goal
        self.arrival = arrival.clone()
        self.arrival[:, :2] -= self.shifts[ids]
        self.onset = impact - windows
        replace = np.zeros(len(self.windows), dtype=bool)
        for i, (residual, model, pulse) in self.models.items():
            replace[i] = not residual
            ix = np.flatnonzero(selected == i)
            for k in np.unique(self.onset[ix]):
                rows = ix[self.onset[ix] == k]
                self.events.setdefault(int(k), []).append((ids.new_tensor(rows), model, pulse))
        self.replace = torch.as_tensor(replace, device=self.device)[ids, None]
        self.buffer = goal.new_zeros((len(ids), int(self.windows.max()), 7))
        self.worlds = torch.arange(len(ids), device=self.device)
        self.first = int(self.onset.min())
        self.stop = int(impact.max())
        if self.free is not None:
            self.first = min(self.first, int(impact.min()) - self.guard_lead)
            self.stop += 12 - self.guard_lead

    def apply(self, k, dx, base, guided, policy):
        if k < self.first or k >= self.stop:
            return policy
        for rows, model, pulse in self.events.get(k, ()):
            descriptor_at_start = descriptor(dx[rows], self.arrival[rows], self.goal[rows])
            coeff = model(descriptor_at_start)
            self.buffer[rows, : pulse.shape[1]] = torch.einsum("ni,ijk->njk", coeff, pulse)
        elapsed = k - self.start
        update = self.buffer[self.worlds, elapsed.clamp(0, self.buffer.shape[1] - 1)]
        active = (elapsed >= 0) & (k < self.lead)
        # Match native control. PPO keeps driving the legs, waist and
        # free arm. The striking arm has one owner during its final swing.
        anchor = torch.where(self.replace, base[:, self.arm], guided[:, self.arm])
        u = policy.clone()
        u[:, self.arm] = torch.where(active[:, None], anchor + update, policy[:, self.arm])
        if self.free is not None:
            t = k - self.lead + self.guard_lead
            u += self.free[self.ids, t.clamp(0, 11)] * ((t >= 0) & (t < 12))[:, None]
        return u
