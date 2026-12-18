"""Apply distilled PD targets to the active shot in a native G1 exchange."""

import numpy as np
import torch

from .g1_bridge import Student
from .g1_swing_actor import vector


class BridgeActor:
    def __init__(self, player, state):
        cfg = state["config"]
        self.p = player
        self.lead = cfg["lead"]
        self.extra = cfg["extra"]
        self.model = Student(self.lead + self.extra)
        self.model.load_state_dict(state["student"])
        self.model.eval()
        self.scale = vector(cfg["scale"][int(player.hand == "right")])
        self.use_feedback = state["iteration"] > 0

    def start(self, begin, end, aim):
        if end - begin != self.lead:
            raise ValueError("Student window does not match the scheduled swing")
        return BridgeStroke(self, begin, end, aim.outgoing)


class BridgeStroke:
    def __init__(self, policy, begin, end, desired):
        self.policy = policy
        self.begin, self.end = begin, end
        self.desired = vector(desired)
        self.last = torch.zeros(1, 29)
        self.count = 0

    @torch.inference_mode()
    def step(self, j, measured):
        actor = self.policy
        p = actor.p
        if j != p.step or j != self.begin + self.count or j >= self.end + actor.extra:
            raise ValueError("Invalid student tick")
        q, v, ball = map(vector, (p.d.qpos, p.d.qvel, measured))
        if self.count == 0:
            self.chunk = actor.model.start(q, v, ball, self.desired, p.hand)
        command = self.chunk[:, self.count]
        if actor.use_feedback:
            command, self.last = actor.model.act(
                q,
                v,
                ball,
                self.desired,
                p.hand,
                command,
                self.last,
                self.end - j,
                actor.scale,
            )
        u = command[0].numpy()
        if not np.isfinite(u).all():
            raise ArithmeticError("Nonfinite student command")
        diff = u - p.u[j]
        # Athlete allocates a private command and gain buffer for every tick.
        # Bypass reference feedback on this tick only, preserve recovery gains.
        p.K[j].fill(0.0)
        p.u[j] = u
        self.count += 1
        return diff
