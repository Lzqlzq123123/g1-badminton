"""Competitive stroke policy and per-point scoring for two motor students.

The action is an index into feasible movement and racket requests. Only
the player's own proposals, present positions and the observed forecast
enter the policy. The simulator still decides whether contact happens.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .g1_cycle_intent import aim
from .video_flight import DRAG
from .video_pair import CORK


def adjudicate(info, q, ball, receiver):
    """Return winner and reason. Treat a launch as a neutral feed."""
    fault = info["fault"]
    if fault == "fall":
        out = (q[:, 2] < 0.33) | ((q[:, 4:6] ** 2).sum(-1) > 0.41)
        if out.sum() == 1:
            return int(out[0]), "fall"
        return None, "simultaneous"
    if fault in ("end", "interrupted", "no_serve"):
        return None, fault
    x, y = ball[:2]
    inside = abs(x) <= 6.7 and abs(y) <= 2.59
    if not info["hits"]:
        if fault == "ground" and inside and (2 * receiver - 1) * x > 0:
            return 1 - receiver, "feed_miss"
        return None, "feed_invalid"
    last = info["hits"][-1]["side"]
    if fault in ("double_hit", "net"):
        return 1 - last, fault
    if fault != "ground":
        raise ValueError("Unexpected end of point")
    if info["net_crossings"] < len(info["hits"]) or x * (1 - 2 * last) <= 0:
        return 1 - last, "short"
    return (last, "inside") if inside else (1 - last, "outside")


def project(points, requests, drag):
    """Unopposed prediction only. Integrate drag with a gravity split.

    The speed and displacement substeps for drag alone are analytic.
    Interpolate the first centre-plane and floor crossings. A net height
    of zero means that the shuttle fell before reaching the plane.
    """
    pos = np.array(points, dtype=float, copy=True)
    vel = np.array(requests, dtype=float, copy=True)
    n = len(pos)
    out = np.zeros((n, 4))
    live = np.ones(n, dtype=bool)
    dt = 0.0125
    for i in range(280):
        vel[:, 2] -= 4.905 * dt
        s = np.linalg.norm(vel, axis=1) * drag * dt
        length = np.log1p(s) / np.maximum(s, 1.0e-14)
        dx = vel * (dt * np.where(s > 1.0e-14, length, 1.0))[:, None]
        new = pos + dx
        net = (pos[:, 0] * new[:, 0] <= 0.0) & live & (out[:, 3] == 0.0) & (np.abs(dx[:, 0]) > 1.0e-12)
        if net.any():
            out[net, 3] = np.maximum(0.0, pos[net, 2] - dx[net, 2] * pos[net, 0] / dx[net, 0])
        stop = live & (new[:, 2] <= CORK)
        if stop.any():
            share = np.clip((CORK - pos[stop, 2]) / np.minimum(dx[stop, 2], -1.0e-12), 0.0, 1.0)
            out[stop, :2] = pos[stop, :2] + dx[stop, :2] * share[:, None]
            out[stop, 2] = (i + share) * dt
            live[stop] = False
            if not live.any():
                break
        pos = new
        vel /= 1.0 + s[:, None]
        vel[:, 2] -= 4.905 * dt
    out[live, :2] = new[live, :2]
    out[live, 2] = 3.5
    return out


def athletic(c):
    """Bounded motion reward from the measured legal stroke and recovery."""
    if not c.get("legal") or not c.get("stable"):
        return 0.0
    travel = float(np.clip((c.get("approach_m", 0.0) - 0.5) / 1.0, 0.0, 1.0))
    return 0.45 * travel + 0.55 * float(c.get("bilateral_cycle", False))


def credit(row, win=1.65, gamma=0.91, *, reply=0.0, agility=0.0):
    """Backward returns on each player's own decisions, including misses."""
    future = np.zeros(2)
    for side in range(2):
        if row["winner"] is not None:
            future[side] = win if row["winner"] == side else -win
        if not row["side_ok"][side]:
            future[side] -= 1.25
    result = {}
    for i in reversed(range(len(row["decisions"]))):
        e = row["decisions"][i]
        if not e.get("shot"):
            continue
        side = e["side"]
        c = row["cycles"][i] if i < len(row["cycles"]) else {}
        if not c or c.get("side", side) != side:
            local = -0.70
        elif not c.get("legal"):
            local = -0.52
        else:
            local = 0.55 + 0.25 * c["stable"] + 0.44 * c["bilateral_cycle"] + 0.18 * min(c["approach_m"], 1.5)
            # Shared rally bonus applies once, only for a legal reply.
            if agility:
                local += agility * athletic(c)
            if (reply or agility) and i + 1 < len(row["cycles"]):
                response = row["cycles"][i + 1]
                if response.get("side") == 1 - side and response.get("legal"):
                    local += reply * (1.0 + 0.35 * response["bilateral_cycle"])
                    if agility:
                        local += 0.65 * agility * athletic(response)
        result[i] = local + future[side]
        future[side] = gamma * result[i]
    return result


DIRECTIONS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.6, -0.45],
        [-1.0, 0.6, -0.45],
    ]
)
WIDTH = 40


def offers(p, other_xy, options, drag=DRAG, *, plans=None):
    """Make steering alternatives without consulting an opponent controller."""
    side = 1 if p.hand == "left" else -1
    m = np.array([side, 1.0, 1.0])
    body = p.body if getattr(p, "frame", None) is not None else p
    own = body.d.qpos[:2] * m[:2]
    rival = other_xy * m[:2]
    raw = []
    for j, option in enumerate(options):
        gap, at, index, forecast, step, cost = option
        doc = p.docs[index]
        # An optional frozen student supplies the centre of the action
        # set. Its features are restricted to pre-serve measurements and
        # this player's forecast. No receiver plan or completion time.
        goal = None
        if plans is not None:
            # A frozen student ranked complete (route, aim) pairs, so two
            # different intents may share the same movement.
            _, v, goal, _, cost = plans[j]
        elif getattr(p, "partner", None) is not None:
            v, goal = p.partner.choose(
                int(p.hand == "right"),
                doc,
                p.court_pose,
                forecast,
                (at - p.step) * 0.01,
                gap,
                getattr(p, "incoming_context", None),
            )
        if goal is None:
            v = aim(forecast, doc["outgoing"], drag, 0.92)
        scale = getattr(p, "duel_scale", 1.0)
        fast = np.linalg.norm(v) > 29.0
        yaw = DIRECTIONS[:, 0] * scale * (0.082 if fast else 0.134)
        vy = v[1] * np.cos(yaw) + abs(v[0]) * np.sin(yaw)
        vx = np.sign(v[0]) * (abs(v[0]) * np.cos(yaw) - v[1] * np.sin(yaw))
        vz = v[2] + DIRECTIONS[:, 1] * scale * (1.35 if fast else 1.12)
        if v[2] < -0.50:
            vz = vz.clip(max=-0.34)
        requests = np.column_stack([vx, vy, vz])
        requests += DIRECTIONS[:, 2:3] * scale * v[None] * (0.063 if fast else 0.105)
        delta = requests - doc["outgoing"]
        approach = 0 if step is None else step.ticks * 0.01
        raw.append((forecast, requests, delta, gap, cost, doc, approach, at * 0.01))
    v = np.vstack([z[1] for z in raw])
    dv = np.vstack([z[2] for z in raw])
    count = len(DIRECTIONS)

    def repeat(a):
        return np.repeat(np.array(a, dtype=float), count, axis=0)

    shot = repeat([r[0] for r in raw])
    end = project(shot[:, :3], v, drag)
    goal = end[:, :2] * m[:2]
    distance = np.linalg.norm(goal - rival, axis=1)
    limit = np.maximum(0.0, np.abs(goal[:, 1]) - 2.24) + np.maximum(0.0, goal[:, 0] - 6.28)
    low = np.maximum(0.0, 1.66 - end[:, 3])
    gap = repeat([z[3] for z in raw])
    penalty = repeat([z[4] - raw[0][4] for z in raw])
    prior = -penalty / 0.145 - 0.29 * np.square(np.tile(DIRECTIONS, (len(raw), 1))).sum(1)
    prior -= np.clip(2.55 * limit + 4.6 * low, 0.0, 5.0) + 0.04 * np.linalg.norm(dv, axis=1)
    doc = repeat(
        [
            [
                z[5]["lead"] * 0.01,
                z[5]["follow"] * 0.01,
                z[6],
                z[7] - p.step * 0.01,
                np.linalg.norm(np.subtract(z[5]["point"][:2], z[5]["home"])),
            ]
            for z in raw
        ]
    )
    features = np.column_stack(
        [
            np.tile(np.r_[side, own / 4.0, rival / 4.0], (len(v), 1)),
            shot[:, :3] * m / [5.0, 2.6, 2.5],
            shot[:, 3:] * m / 14.0,
            v * m / 25.0,
            dv * m / 3.0,
            doc,
            goal / [6.7, 2.59],
            end[:, 2:] / 2.0,
            (goal - rival) / 4.0,
            distance / 5.0,
            gap * 2.0,
            penalty,
            limit,
            low,
            np.tile(DIRECTIONS, (len(raw), 1)),
            np.abs(dv) / 3.0,
            np.linalg.norm(dv, axis=1) / 5.0,
        ]
    )
    if features.shape[1] != WIDTH or not np.isfinite(features).all():
        raise ValueError(f"Bad proposal features {features.shape}")
    return features.astype("f").clip(-5.0, 5.0), prior.astype("f"), v, end


def adjust_prior(prior, scores, gain):
    """Reweight a proposal set before both sampling and PPO logging."""
    if (
        prior.ndim != 1
        or prior.shape != scores.shape
        or not len(prior)
        or not np.isfinite(scores).all()
        or not np.isfinite(prior).all()
        or not 0.0 <= gain <= 4.0
    ):
        raise ValueError("Invalid expected return scores")
    weight = np.exp(prior.astype(float) - float(prior.max()))
    delta = scores.astype(float) - float(scores @ weight) / weight.sum()
    return prior + (3.25 * np.tanh(gain * delta / 3.25)).astype(prior.dtype)


def motion_offers(ranked, routes, extra=0):
    """Retain top aim proposals and offer the best omitted movement per goal.

    One motor sequence can have many target locations. The learned actor
    still decides among all available actions, including its original set.
    """
    if not 1 <= routes <= 12 or int(extra) != extra or not 0 <= extra <= 16:
        raise ValueError("Invalid proposal budget")
    result = ranked[:routes]
    if not extra or len(result) == len(ranked):
        return result
    seen = {plan[0][2] for plan in result}
    for plan in ranked[routes:]:
        key = plan[0][2]
        if key in seen:
            continue
        seen.add(key)
        result.append(plan)
        if len(result) >= routes + extra:
            break
    return result


class DuelNet(nn.Module):
    """A set of offers of variable size, with a shared value baseline."""

    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(WIDTH, 80), nn.SiLU(), nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.critic = nn.Sequential(
            nn.Linear(WIDTH, 80), nn.SiLU(), nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, x, prior):
        residual = 3.0 * torch.tanh(self.actor(x).squeeze(-1) / 3.0)
        logits = prior + residual
        average = (x * prior.softmax(-1).unsqueeze(-1)).sum(-2)
        return logits, self.critic(average).squeeze(-1)


def load_policy(path=None):
    # Initialization always adds zero logits to the geometric prior.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(179)
        actor = DuelNet()
    if path:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        from .g1_cycle_history import FORMAT, RallyMemory

        if saved["format"] == FORMAT:
            actor = RallyMemory()
        elif saved["format"] == "g1_duel_chain_v1":
            from .g1_cycle_forecast import ChainForecast

            actor = ChainForecast()
        elif saved["format"] == "g1_duel_outcomes_v1":
            from .g1_cycle_forecast import ActionForecast

            actor = ActionForecast()
        elif saved["format"] != "g1_duel_v1":
            raise ValueError("Expected a rally policy checkpoint")
        actor.load_state_dict(saved["network"])
    return actor.eval()


class Duel:
    def __init__(self, network, routes=3, collect=False, *, temperature=0.0):
        if not 0 <= temperature <= 1.5 or (collect and temperature):
            raise ValueError("Set temperature only for evaluation, between 0 and 1.5")
        self.temperature = temperature
        if not 1 <= routes <= 12:
            raise ValueError("Expected up to 12 feasible approaches")
        self.network = network
        self.routes = routes
        self.collect = collect
        self.replica = 0
        self.reset(0)

    def reset(self, seed):
        self.random = np.random.default_rng([seed, self.replica] if self.replica else seed)
        self.rollout = []
        self.previous = []

    def draw(self, logits):
        """Sample the learned policy with a private stream per side and point."""
        if not self.temperature:
            return int(logits.argmax())
        if logits.ndim != 1 or not torch.isfinite(logits).all():
            raise ValueError("Invalid actor logits")
        prob = ((logits.double() - logits.max()) / self.temperature).softmax(0).numpy()
        return int(self.random.choice(len(prob), p=prob))

    @torch.inference_mode()
    def choose(self, p, rival, choices, drag, *, now=None, elapsed=None):
        plans = None
        if getattr(p, "rally", None) is not None:
            if now is None or elapsed is None:
                raise ValueError("Ranked intentions require observation timing")
            extras = {"attack_drag": drag} if getattr(p.rally, "attack_offers", False) else {}
            ranked = p.rally.ranked(p, int(p.hand == "right"), choices, now, elapsed, **extras)
            plans = motion_offers(ranked, self.routes, getattr(p, "extra_motions", 0)) or None
        if plans:
            selected = [entry[0] for entry in plans]
        else:
            selected = []
            seen = set()
            for candidate in choices:
                if candidate[2] in seen:
                    continue
                selected.append(candidate)
                seen.add(candidate[2])
                if len(selected) == self.routes:
                    break
        x, prior, request, end = offers(p, rival, selected, drag, plans=plans)
        receive = getattr(p, "receive_score", None)
        if receive is not None:
            scores = receive.score(p, selected, request, end, drag)
            prior = adjust_prior(prior, scores, p.receive_gain)
        support = None
        readiness = getattr(p, "readiness_model", None)
        chain = readiness is not None and p.latest is not None
        rerank = getattr(p, "decision_model", None) is not None and not self.collect
        if rerank and p.decision_recovery:
            rerank = p.latest is not None
        offense = getattr(p, "offense_model", None)
        comparison = {}
        if offense is not None and (self.collect or rerank or self.temperature):
            raise ValueError("Paired choices cannot replace sampled or reranked PPO actions")
        if getattr(p, "log_support", False) or chain or rerank or offense is not None:
            from .g1_cycle_readiness import inputs

            support = inputs(p, now, selected, x)
        if chain:
            movement, risk = readiness.score(support)
            prior = adjust_prior(prior, movement, p.readiness_gain)
        launch = getattr(p, "forward_model", None)
        if launch is not None:
            bonus, forecast = launch.score(p, selected, x)
            prior = prior + p.forward_gain * bonus
        use_memory = getattr(self.network, "width", WIDTH) != WIDTH
        if use_memory:
            from .g1_cycle_history import expand

            x = expand(x, self.previous)
        logits, value = self.network(torch.from_numpy(x), torch.from_numpy(prior))
        if self.collect:
            prob = logits.double().softmax(0).numpy()
            k = int(self.random.choice(len(prob), p=prob))
            self.rollout.append(
                dict(state=x, prior=prior, choice=k, logp=float(np.log(prob[k])), value=float(value))
            )
        else:
            if rerank:
                original = int(logits.argmax())
                logits, difference = p.decision_model.score(support, logits, prior, p.decision_scale)
            k = self.draw(logits)
            if offense is not None:
                names = [p.names[s[2]] for s in selected for _ in DIRECTIONS]
                k, comparison = offense.choose(support, logits.numpy(), prior, names)
            probe = getattr(self, "intervention", None)
            if probe is not None:
                k = probe(p, rival, now, selected, x, prior, logits.numpy(), request, k)
        if use_memory:
            self.previous.append(x[k, :WIDTH].copy())
            del self.previous[:-2]
        rank, angle = divmod(k, len(DIRECTIONS))
        target = dict(style="duel", predicted_landing=end[k, :2], predicted_net_height=float(end[k, 3]))
        audit = dict(duel_alternatives=len(logits), duel_rank=rank, duel_steer=angle, **comparison)
        if launch is not None:
            audit.update(forward_max=float(bonus.max()), forward_selected=float(bonus[k]),
                         forward_probability=forecast[rank].tolist())
        if rerank:
            audit.update(decision_switch=k != original, decision_gain=float(difference[k]))
        if support is not None and getattr(p, "log_support", False):
            audit["support_input"] = support[k].copy()
        if chain:
            audit["transition_risk"] = float(risk[k])
        if receive is not None:
            audit["receive_score"] = float(scores[k])
        if plans:
            target["student_cluster"] = plans[rank][2]["cluster"]
            if getattr(p.rally, "variety", 0.0):
                target["predicted_intercept"] = plans[rank][2]["predicted_intercept"]
            audit.update(plans[rank][3])
        elif getattr(p, "rally", None) is not None:
            audit["student_fallback"] = True
        if getattr(getattr(p, "rally", None), "attack_offers", False):
            audit.update(attack_candidates=sum(plan[2].get("style") == "attack" for plan in plans or ()),
                         attack_chosen=bool(plans and plans[rank][2].get("style") == "attack"))
        return selected[rank], request[k], target, audit
