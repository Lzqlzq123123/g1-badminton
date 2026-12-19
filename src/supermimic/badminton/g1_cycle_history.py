"""Shared actor, value function and physical outcome prediction for a rally.

Each player remembers two of its own actions. Training labels may use the
outcome of a point. At inference the history is made up of selected motor
proposals, never of their simulated consequences.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .g1_cycle_duel import WIDTH, DuelNet

FORMAT = "g1_duel_memory_v1"
CONTEXT = 24
LABELS = (
    "legal",
    "stable",
    "jump",
    "run",
    "spread",
    "reply",
    "reply_jump",
    "reply_run",
    "third",
    "both_ok",
    "win",
)


def expand(proposals, previous):
    """Append causal, side-normalised geometry and timing to the original 40 inputs."""
    x = np.asarray(proposals, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("Expected current strike proposals")
    if len(previous) > 2 or any(
        a.shape != (WIDTH,) or not np.isfinite(a).all() or np.any(x[:, 0] != a[0]) for a in previous
    ):
        raise ValueError("Invalid same-side history")
    a = np.zeros((len(x), CONTEXT), dtype=np.float32)
    own = x[:, 1:3] * 4.0
    rival = x[:, 3:5] * 4.0
    impact = x[:, 5:7] * [5.0, 2.6]
    landing = x[:, 22:24] * [6.7, 2.59]
    a[:, 0:2] = (impact - own) / 2.0
    a[:, 2:4] = (landing - rival) / 2.0
    a[:, 4] = np.linalg.norm(impact - own, axis=1) / 2.0
    a[:, 5] = x[:, 20] - x[:, 17] - x[:, 19]
    a[:, 6] = x[:, 24] * 2.0 - x[:, 18]
    a[:, 7] = np.minimum(3.0, np.linalg.norm(impact - own, axis=1) / np.maximum(0.12, x[:, 20])) / 2.0
    for lag, prev in enumerate(reversed(previous)):
        start = 8 + lag * 8
        old = prev[5:7] * [5.0, 2.6]
        aim = prev[22:24] * [6.7, 2.59]
        a[:, start] = 1.0
        a[:, start + 1 : start + 3] = (impact - old) / 2.0
        a[:, start + 3 : start + 5] = (landing - aim) / 2.0
        a[:, start + 5] = np.linalg.norm(impact - old, axis=1)
        a[:, start + 6] = np.linalg.norm(landing - aim, axis=1)
        a[:, start + 7] = np.linalg.norm(rival - aim, axis=1) / 2.0
    return np.column_stack([x, np.clip(a, -4.0, 4.0)])


def events(row, i):
    """Realized labels for the selected action, with missing outcomes masked."""
    e = row["decisions"][i]
    side = e["side"]

    def stroke(j):
        if j < 0 or j >= len(row["cycles"]):
            return {}
        r = row["cycles"][j]
        if r["side"] != (side + (j - i)) % 2:
            return {}
        return r if r.get("legal") else {}

    s, following = stroke(i), stroke(i + 1)

    def running(q):
        return q.get("stable", False) and q.get("approach_m", 0.0) >= 0.8

    prev = stroke(i - 2)
    spread = 0.0
    if s.get("stable") and prev.get("stable"):
        diff = np.subtract(s["root_at_hit"][:2], prev["root_at_hit"][:2])
        spread = float(np.clip((np.linalg.norm(diff) - 0.30) / 1.2, 0.0, 1.0))
    label = np.array(
        [
            bool(s),
            s.get("stable", False),
            s.get("bilateral_cycle", False),
            running(s),
            spread,
            bool(following),
            following.get("bilateral_cycle", False),
            running(following),
            bool(stroke(i + 2)),
            row["stable"],
            row["winner"] == side if row["winner"] is not None else -1.0,
        ],
        dtype=np.float32,
    )
    if row["fault"] == "end":
        if i >= len(row["cycles"]):
            label[:5] = -1.0
        if i + 1 >= len(row["cycles"]):
            label[5:8] = -1.0
        if i + 2 >= len(row["cycles"]):
            label[8] = -1.0
    return label


def court_credit(row):
    """Incremental coverage with a joint and self-contact cost per player.

    The first stable run establishes an anchor. Only a new maximum distance
    from an earlier launch earns more credit, limited to 1.6 m per side.
    All consequences are training labels, never model inputs.
    """
    before = [[], []]
    span = np.zeros(2)
    gain = {}
    for i, event in enumerate(row["cycles"]):
        if not (event.get("planned") and event.get("legal") and event.get("stable")):
            continue
        side = event["side"]
        if event.get("approach_m", 0.0) < 0.8:
            continue
        at = np.asarray(event["root_at_launch"][:2])
        if not np.isfinite(at).all() or at.shape != (2,):
            raise ValueError("Cannot grade a non-finite takeoff")
        if before[side]:
            distance = np.linalg.norm(np.asarray(before[side]) - at, axis=1).max()
            previous = span[side]
            span[side] = max(previous, min(distance, 1.6))
            # Reward expansion, and give extra credit to the trailing side.
            other = span[1 - side]
            gain[i] = 1.8 * (span[side] - previous) + 1.5 * (min(span[side], other) - min(previous, other))
        else:
            gain[i] = 0.2
        before[side].append(at)
    audit = row.get("motor_audit")
    if audit is None or len(audit) != 2:
        raise ValueError("Court reward needs a measured audit for both players")
    cost = []
    for item in audit:
        excess = np.asarray([item["joint_excess_rad"], item["self_depth_m"], item["ground_depth_m"]])
        if not np.isfinite(excess).all() or (excess < 0).any():
            raise ValueError("Invalid joint or contact depth")
        severity = np.maximum(excess - [0.089, 0.018, 0.030], 0.0)
        cost.append(float(min(2.0, severity @ [7.0, 19.0, 10.0])))
    return gain, cost


def rewards(row, win, reply, agility, *, movement_return=False, court_return=False, recovery_bonus=0., forward_bonus=0.):
    """Back up a bounded rally return. Repeated stationary feeds do not compound forever."""
    if court_return and not movement_return:
        raise ValueError("Court credit requires movement return")
    if not 0. <= forward_bonus <= 5.:
        raise ValueError("Invalid forward jump credit")
    if not 0. <= recovery_bonus <= 4.:
        raise ValueError("Expected a finite recovery bonus in [0, 4]")
    gains, costs = court_credit(row) if court_return else ({}, [0.0, 0.0])
    labels = {}
    score = {}
    active_finish = (
        movement_return
        and row["stable"]
        and row["winner"] is not None
        and {event["side"] for event in row["cycles"] if event.get("legal") and event.get("bilateral_cycle")}
        == {0, 1}
    )
    future = np.zeros(2)
    discount = np.ones(2)
    for i in reversed(range(len(row["decisions"]))):
        decision = row["decisions"][i]
        if not decision.get("shot"):
            continue
        side = decision["side"]
        label = events(row, i)
        labels[i] = label
        over, stable, jump, run, spread, back, other_jump, other_run, third, _, _ = np.maximum(0.0, label)
        own_ok = row["side_ok"][side]
        if over:
            repeated = (
                i >= 2
                and not run
                and not jump
                and spread < 0.09
                and row["decisions"][i - 2].get("shot") == decision["shot"]
            )
            own = agility * (1.15 * jump + 0.44 * run + 0.58 * spread)
            pair = agility * (0.82 * other_jump + 0.30 * other_run + 0.54 * jump * other_jump)
            local = 0.34 + 0.28 * stable + own + pair + reply * (0.6 * back + 0.28 * third)
            if movement_return:
                # No per-shot reply income from a stationary exchange, even
                # when several similar shots have different controller IDs.
                moving = max(jump, run, spread, other_jump, other_run)
                if i >= 2:
                    local = (
                        0.025 * stable
                        + own
                        + pair
                        + moving * (0.26 * stable + reply * (0.6 * back + 0.28 * third))
                    )
                if active_finish and jump:
                    local += 0.55 * agility
            elif repeated:
                local -= min(0.95, 0.42 + 0.52 * reply)
            if recovery_bonus and stable and back and third and (jump or run):
                # Credit the launch choice only after an actual opponent
                # reply and a legal, settled stroke by the same player.
                # A winner or a missing future cannot earn this bonus.
                same = row["cycles"][i + 2]
                if same.get("stable") and same.get("planned"):
                    local += recovery_bonus * (1.0 if jump else .45)
            if not stable:
                local -= 0.72
        elif label[0] < 0.0:
            local = 0.0
        else:
            local = -0.68
        bonus = 0.0 if row["winner"] is None else (win if row["winner"] == side else -win)
        if court_return:
            local += agility * (gains.get(i, 0.0) + 0.65 * gains.get(i + 1, 0.0))
            bonus -= costs[side]
        if forward_bonus:
            from .g1_cycle_attack import movement_credit

            local += forward_bonus * movement_credit(row, i)
        if not own_ok:
            bonus -= 1.9
        future[side] = local + 0.76 * future[side]
        score[i] = float(future[side] + discount[side] * bonus)
        discount[side] *= 0.95
    return score, labels


class RallyMemory(nn.Module):
    """PPO residual student with a shared encoder and action-specific outcome heads."""

    checkpoint_format = FORMAT
    width = WIDTH + CONTEXT

    def __init__(self, base=None):
        super().__init__()
        self.base = DuelNet() if base is None else base
        self.base.requires_grad_(False)
        self.encoder = nn.Sequential(
            nn.Linear(self.width, 112), nn.LayerNorm(112), nn.SiLU(), nn.Linear(112, 96), nn.SiLU()
        )
        self.actor = nn.Sequential(nn.Linear(192, 80), nn.SiLU(), nn.Linear(80, 1))
        self.critic = nn.Sequential(nn.Linear(96, 80), nn.SiLU(), nn.Linear(80, 1))
        self.targets = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, len(LABELS)))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def proposal_logits(self, x, prior):
        return self.base(x[..., :WIDTH], prior)[0]

    def forward(self, x, prior):
        prev = self.proposal_logits(x, prior)
        h = self.encoder(x)
        pool = (h * prev.softmax(-1).unsqueeze(-1)).sum(-2)
        z = torch.cat([h, h - pool.unsqueeze(-2)], -1)
        logits = prev + 2.9 * torch.tanh(self.actor(z).squeeze(-1) / 2.9)
        return logits, self.critic(pool).squeeze(-1)

    def supervise(self, chosen, labels):
        y = self.targets(self.encoder(chosen))
        select = labels >= 0
        loss = nn.functional.binary_cross_entropy_with_logits(y, labels.clamp_min(0), reduction="none")
        return (loss * select).sum() / select.sum().clamp_min(1)
