"""On-policy rally training in native MuJoCo.

The two players sample from a shared competitive actor. The lower motion
controllers remain frozen. Workers and parent share a CPU policy, which is
updated only after the barrier at the end of each group of complete points.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from . import g1_cycle_match as match
from .g1_cycle_candidates import settings
from .g1_cycle_duel import WIDTH, Duel, credit, load_policy


def pack(samples):
    if not samples:
        raise ValueError("No sampled actions")
    n, m = len(samples), max(len(s["prior"]) for s in samples)
    width = samples[0]["state"].shape[-1]
    from .g1_cycle_history import RallyMemory

    if width not in (WIDTH, RallyMemory.width) or any(
        s["state"].shape != (len(s["prior"]), width) for s in samples
    ):
        raise ValueError("Inconsistent proposal dimensions")
    x = torch.zeros((n, m, width))
    prior = torch.full((n, m), -torch.inf)
    for i, s in enumerate(samples):
        count = len(s["prior"])
        if not 0 <= s["choice"] < count:
            raise ValueError("Unobserved action")
        x[i, :count] = torch.as_tensor(s["state"])
        prior[i, :count] = torch.as_tensor(s["prior"])
    a = torch.tensor([s["choice"] for s in samples], dtype=torch.long)
    values = torch.tensor([[s["logp"], s["value"], s["target"]] for s in samples], dtype=torch.float32)
    if not torch.isfinite(values).all() or not torch.isfinite(x).all():
        raise ValueError("Nonfinite sample")
    return x, prior, a, values


def logged_proposals(state, prior, chosen, selected=False):
    """Keep all executed features, likelihoods and labels in the small log.

    The PPO update always uses the complete in-memory batch. Choice IDs
    remain indices into the original ordered set of proposals.
    """
    if not selected:
        return dict(state=state, prior=prior)
    i = np.arange(len(chosen))
    return dict(
        selected_state=state[i, chosen],
        selected_prior=prior[i, chosen],
        proposal_count=np.isfinite(prior).sum(axis=1),
    )


def group_advantages(samples):
    """First action leave-one-out control variate for repeated launches.

    Only compare the first receiver in identical pre-action states. Subsequent
    decisions depend on sampled moves. They use the ordinary critic. The
    critic target itself is unchanged, even in a group with identical scores.
    """
    from collections import defaultdict

    groups = defaultdict(list)
    advantages = np.array([s["target"] - s["value"] for s in samples], dtype=np.float32)
    for j, s in enumerate(samples):
        if s["opening"]:
            groups[s["seed"]].append(j)
    changed = 0
    for ids in groups.values():
        if len(ids) < 2:
            continue
        first = samples[ids[0]]
        if len({samples[j]["replica"] for j in ids}) != len(ids):
            raise ValueError("Repeated sample in a launch group")
        for j in ids[1:]:
            current = samples[j]
            if current["side"] != first["side"] or any(
                not np.array_equal(current[k], first[k]) for k in ("state", "prior")
            ):
                raise ValueError("Inconsistent first action states")
        scores = np.array([samples[j]["target"] for j in ids])
        advantages[ids] = (scores - scores.mean()) * len(ids) / (len(ids) - 1)
        changed += int(np.ptp(scores) > 0.001)
    return torch.from_numpy(advantages), changed


def update(net, opt, batch, epochs, clip=0.16, *, advantages=None, labels=None):
    x, prior, a, values = batch
    prev, old_v, target = values.T
    with torch.no_grad():
        logits, v = net(x, prior)
        old = torch.distributions.Categorical(logits=logits)
        if not torch.allclose(old.log_prob(a), prev, atol=2.0e-5, rtol=1.0e-5) or not torch.allclose(
            v, old_v, atol=2.0e-5, rtol=1.0e-5
        ):
            raise ValueError("Off-policy behavior likelihood or critic")
    adv = target - old_v if advantages is None else advantages
    if adv.shape != target.shape or not torch.isfinite(adv).all():
        raise ValueError("Invalid policy advantages")
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(0.01)
    for _epoch in range(epochs):
        for j in torch.randperm(len(x)).split(192):
            logits, current = net(x[j], prior[j])
            policy = torch.distributions.Categorical(logits=logits)
            ratio = (policy.log_prob(a[j]) - prev[j]).exp()
            surrogate = torch.minimum(ratio * adv[j], ratio.clamp(1.0 - clip, 1.0 + clip) * adv[j])
            value = nn.functional.smooth_l1_loss(current, target[j])
            objective = -surrogate.mean() + 0.49 * value - 0.009 * policy.entropy().mean()
            if labels is not None:
                objective = objective + 0.44 * net.supervise(x[j, a[j]], labels[j])
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.83, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            logits, _ = net(x, prior)
            new = torch.distributions.Categorical(logits=logits)
            kl = float(torch.distributions.kl_divergence(old, new).mean())
        if kl > 0.018:
            break
    return dict(
        count=len(x),
        kl=kl,
        epochs=_epoch + 1,
        entropy=float(new.entropy().mean()),
        target=float(target.mean()),
        value_mae=float(abs(old_v - target).mean()),
    )


def sample(item):
    key, seed, zone, level, win, replica = item
    for player in match._players:
        player.duel.replica = replica
    match._args.zone = zone
    match._args.level = level
    result = match.run((key, seed, False))
    labels = None
    if getattr(match._args, "rally_memory", False):
        from .g1_cycle_history import rewards

        reward, labels = rewards(
            result,
            win,
            match._args.reply_bonus,
            match._args.agility_bonus,
            movement_return=getattr(match._args, "movement_return", False),
            court_return=getattr(match._args, "court_return", False),
            recovery_bonus=getattr(match._args, "recovery_bonus", 0.0),
            forward_bonus=getattr(match._args, "forward_bonus", 0.0),
        )
    else:
        reward = credit(result, win, reply=match._args.reply_bonus, agility=match._args.agility_bonus)
    data = []
    by_side = [iter(p.duel.rollout) for p in match._players]
    for i, e in enumerate(result["decisions"]):
        if i in reward:
            s = next(by_side[e["side"]])
            if labels is not None:
                s["targets"] = labels[i]
            data.append(dict(s, target=reward[i], seed=seed, side=e["side"], replica=replica, opening=i == 0))
    if any(next(it, None) is not None for it in by_side):
        raise ValueError("Unmatched action")
    record = dict(
        key=key,
        seed=seed,
        zone=zone,
        level=level,
        replica=replica,
        **{
            k: result[k]
            for k in ("winner", "decision", "side_ok", "contacts", "nets", "stable", "duration", "fault")
        },
    )
    record["cycles"] = sum(bool(s.get("bilateral_cycle")) for s in result["cycles"])
    if getattr(match._args, "attack_offers", False):
        from .g1_cycle_attack import forward_jump, movement_credit

        record.update(
            front_offered=sum(int(bool(d.get("attack_candidates"))) for d in result["decisions"]),
            front_chosen=sum(int(bool(d.get("attack_chosen"))) for d in result["decisions"]),
            forward_jumps=sum(forward_jump(c) for c in result["cycles"]),
            earned_jumps=sum(forward_jump(c) and movement_credit(result, i) >= 1.
                             for i, c in enumerate(result["cycles"])),
        )
    record["action"] = [a["choice"] for a in data]
    return record, data


def games(count, first, win, repeat=1, *, lift_share=0., smash_share=0.):
    # Independent serves, mixed court positions and perturbed known overheads.
    if not (0. <= lift_share <= 1. and 0. <= smash_share <= 1. and lift_share + smash_share <= 1.):
        raise ValueError("Invalid lift and smash mixture")
    if repeat < 1 or count % repeat:
        raise ValueError("Incomplete launch groups")
    for i in range(count // repeat):
        seed = first + i
        hand = "left" if i % 2 == 0 else "right"
        rng = np.random.default_rng(seed + 7612341)
        zone = rng.choice(
            ["loft", "loft", "loft", "loft", "middle", "deep", "front", "drill", "drill", "drill"]
        )
        key = "get71_" + hand
        if zone == "drill" and rng.uniform() < 0.50:
            key = "ret62_left" if hand == "left" else "ret61_right"
        level = float(rng.uniform(0.63, 1.46))
        if lift_share or smash_share:
            u = rng.random()
            if u < lift_share + smash_share:
                zone = "defensive_lift" if u < lift_share else "fast_smash"
                key = "get71_" + hand
        for replica in range(repeat):
            yield (key, seed, None if zone == "drill" else str(zone), level, win, replica)


def preset(args):
    if args.bundle:
        from .g1_cycle_bundle import check, resolve_assets

        manifest = check(args.bundle)
        config = resolve_assets(args.bundle, manifest, manifest["cases"][args.case]["config"])
    else:
        source = json.loads(args.preset.read_text())
        config = source["config"]
    if config["play"] != "duel" or config.get("duel_split"):
        raise ValueError("Train both sides with one competitive policy")
    if not config.get("test_goals"):
        raise ValueError("Need the overhead task descriptors for the drills")
    config.update(
        trials=args.points,
        workers=args.workers,
        out=None,
        opening=None,
        keys=["get71_left", "get71_right"],
        duration=args.duration,
    )
    return config


def train(args):
    if (
        min(args.epochs, args.iterations, args.workers, args.points) < 1
        or args.points < 4
        or not 0.0 < args.win <= 5.0
        or not 0.0 <= args.reply <= 5.0
        or not 0.0 <= args.agility <= 3.0
    ):
        raise ValueError("Invalid PPO dimensions")
    recovery = getattr(args, "recovery_bonus", 0.0)
    lift_share = getattr(args, "lift_share", 0.0)
    smash_share = getattr(args, "smash_share", 0.0)
    if not (0. <= recovery <= 4. and 0. <= lift_share <= 1. and 0. <= smash_share <= 1.
            and lift_share + smash_share <= 1.):
        raise ValueError("Invalid recovery bonus or defensive lift sampling share")
    started = monotonic()
    torch.set_num_threads(1)
    if not 1 <= args.repeat <= args.points // 2 or args.points % args.repeat:
        raise ValueError("Need at least two complete launch groups")
    ck = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    same_stream = ck is not None and args.seed is None
    if args.seed is None:
        args.seed = ck["seed_next"] if ck else 48171002
    if args.seed < 0 or not np.isfinite(args.lr) or args.lr <= 0.0 or not 1.0 <= args.duration <= 360.0:
        raise ValueError("Invalid training settings")
    torch.manual_seed(args.seed)
    config = preset(args)
    match._args = settings(config)
    match._args.reply_bonus = args.reply
    match._args.agility_bonus = args.agility
    match._args.recovery_bonus = recovery
    match._args.forward_bonus = getattr(args, "forward_bonus", 0.)
    if not 0. <= match._args.forward_bonus <= 5.:
        raise ValueError("Invalid forward jump credit")
    if match._args.forward_bonus and not getattr(match._args, "attack_offers", False):
        raise ValueError("Expected --attack-offers in the preset to measure approach direction")
    match._goals = json.loads(Path(config["test_goals"]).read_text())
    match._players, match._docs = match.make(match._args)
    from .g1_cycle_history import RallyMemory

    net = load_policy(args.resume or config.get("duel_policy"))
    if getattr(args, "rally_memory", False) and not isinstance(net, RallyMemory):
        if args.resume:
            raise ValueError("Warm start from a v1 preset, resume only the same network")
        net = RallyMemory(net)
    match._args.rally_memory = isinstance(net, RallyMemory)
    match._args.movement_return = getattr(args, "movement_return", False)
    match._args.court_return = getattr(args, "court_return", False)
    if match._args.court_return and not match._args.movement_return:
        raise ValueError("Court credit requires --movement-return")
    if (match._args.movement_return or recovery or match._args.forward_bonus) and not match._args.rally_memory:
        raise ValueError("Movement reward requires a memory policy")
    net = net.share_memory()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.008)
    runs = steps = offset = 0
    if args.resume:
        if same_stream and "rng" in ck:
            torch.set_rng_state(ck["rng"])
        opt.load_state_dict(ck["optimizer"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        runs, steps, offset = ck["points"], ck["actions"], ck["iteration"]
    for p in match._players:
        p.duel = Duel(net, config["duel_routes"], True)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(dict(settings=vars(args), preset=config), default=str, indent=2)
    )
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for it in range(args.iterations):
            j = offset + it + 1
            first = args.seed + it * (args.points // args.repeat)
            points = []
            samples = []
            group = games(args.points, first, args.win, args.repeat, lift_share=lift_share,
                          smash_share=smash_share)
            for summary, data in pool.map(sample, group):
                points.append(summary)
                samples.extend(data)
            batch = pack(samples)
            runs += len(points)
            steps += len(samples)
            a, b, c, d = batch
            advantages, changed = group_advantages(samples) if args.repeat > 1 else (None, 0)
            labels = (
                torch.as_tensor(np.stack([s["targets"] for s in samples]))
                if match._args.rally_memory
                else None
            )
            extra = {} if labels is None else {"outcomes": labels.numpy()}
            np.savez_compressed(
                args.out / f"batch_{j:04d}.npz",
                **extra,
                **logged_proposals(a.numpy(), b.numpy(), c.numpy(), getattr(args, "log_selected", False)),
                chosen=c.numpy(),
                values=d.numpy(),
                advantages=(advantages if advantages is not None else d[:, 2] - d[:, 1]).numpy(),
                replica=np.array([s["replica"] for s in samples]),
                opening=np.array([s["opening"] for s in samples]),
                seed=np.array([s["seed"] for s in samples]),
                side=np.array([s["side"] for s in samples]),
            )
            fit = update(net, opt, batch, args.epochs, advantages=advantages, labels=labels)
            if labels is not None:
                from .g1_cycle_history import LABELS

                fit["events"] = {
                    k: float(t[t >= 0].mean()) if (t >= 0).any() else None
                    for k, t in zip(LABELS, labels.T, strict=True)
                }
            torch.save(
                dict(
                    format=getattr(net, "checkpoint_format", "g1_duel_v1"),
                    network=net.state_dict(),
                    optimizer=opt.state_dict(),
                    points=runs,
                    actions=steps,
                    iteration=j,
                    seed_next=first + args.points // args.repeat,
                    rng=torch.get_rng_state(),
                ),
                args.out / f"policy_{j:04d}.pt",
            )
            with (args.out / "points.jsonl").open("a") as file:
                for point in points:
                    print(json.dumps(dict(iteration=j, **point), allow_nan=False), file=file)
            info = dict(
                iteration=j,
                points=runs,
                actions=steps,
                elapsed=monotonic() - started,
                nets=sum(s["nets"] for s in points),
                wins=[sum(s["winner"] == i for s in points) for i in (0, 1)],
                moves=sum(s["cycles"] for s in points),
                standing=sum(s["stable"] for s in points),
                unanswered=sum(not s["nets"] for s in points),
                groups_with_signal=changed,
                fit=fit,
            )
            if config.get("attack_offers", False):
                for key in ("front_offered", "front_chosen", "forward_jumps", "earned_jumps"):
                    info[key] = sum(s[key] for s in points)
            with (args.out / "metrics.jsonl").open("a") as file:
                print(json.dumps(info, allow_nan=False), file=file)
            print(
                j,
                runs,
                steps,
                info["nets"],
                info["moves"],
                info["standing"],
                round(info["elapsed"], 1),
                round(fit["kl"], 4),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", type=Path)
    src.add_argument("--bundle", type=Path)
    p.add_argument("--case", default="duelSingle01")
    p.add_argument(
        "--rally-memory", action="store_true", help="Learn with two prior actions and physical event labels"
    )
    p.add_argument(
        "--movement-return",
        action="store_true",
        help="Remove reply income from stationary exchanges after both players have opened",
    )
    p.add_argument(
        "--court-return",
        action="store_true",
        help="Reward measured span and penalize joint and contact excess",
    )
    p.add_argument(
        "--log-selected",
        action="store_true",
        help="Archive executed actions only, with full on-policy PPO before releasing the batch",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--points", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--iterations", type=int, default=32)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--seed", type=int, help="Default: next unseen seed on resume, otherwise 48171002")
    p.add_argument("--repeat", type=int, default=1, help="Independent on-policy draws per identical launch")
    p.add_argument("--duration", type=float, default=17.0)
    p.add_argument("--lr", type=float, default=0.00185)
    p.add_argument("--win", type=float, default=1.65)
    p.add_argument("--smash-share", type=float, default=0., help="Fraction of independent fast smash openings")
    p.add_argument("--lift-share", type=float, default=0.0, help="Fraction of extra defensive lifts")
    p.add_argument("--forward-bonus", type=float, default=0.,
                   help="Reward controlled forward jumps with two-foot push and recovery")
    p.add_argument("--recovery-bonus", type=float, default=0.0,
                   help="Bonus for a stable next contact after a jump or a run")
    p.add_argument("--reply", type=float, default=0.0, help="Additional reward for enabling a legal response")
    p.add_argument(
        "--agility",
        type=float,
        default=0.0,
        help="Reward actual stable running and bilateral jumping on each side",
    )
    train(p.parse_args())
