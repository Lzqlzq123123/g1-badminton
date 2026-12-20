"""PPO credit from actual G1 sole forces at the policy's 100 Hz control clock.

This batched training measure uses one force sample at the end of each 10 ms
control interval. Native acceptance is measured independently at 200 Hz. No
future force or flight boundary is an input to the deployed motor policy.
"""
from __future__ import annotations

import torch


def settlement_credit(touch, live, done, amount, share):
    """Move part of the contact-dependent success bonus to actual completion.

    The undiscounted total is unchanged for each world. PPO can then assign
    credit for the observed landing to actions taken after the strike. A
    terminal can be a fall. Callers include only bonuses earned by finishing
    successfully. Do not borrow a terminal or impact from padded samples.
    """
    if (not 0. <= share <= 1. or touch.ndim != 2 or not touch.shape[0]
            or live.shape != touch.shape or done.shape != touch.shape
            or amount.shape != (touch.shape[1],)
            or any(x.dtype != torch.bool for x in (live, done, touch))):
        raise ValueError("Expected paired contact, terminal and live masks and a valid share")
    steps = touch.shape[0]
    tick = torch.arange(steps, device=touch.device)[:, None]
    hit = torch.where(live & touch, tick, steps).amin(0)
    end = torch.where(live & done, tick, steps).amin(0)
    portion = amount * share * ((hit < end) & (end < steps))
    return (tick == end) * portion - (tick == hit) * portion


def propulsion_credit(samples, initial_xy, record, inside, stable, fell):
    """Only consider the contiguous airborne interval containing physical impact.

    Input columns are low-foot clearance, left and right load, new contact,
    horizontal root position and horizontal speed. Invalid or short windows
    receive no propulsion credit. All rows stay in the batch denominator.
    """
    if samples.ndim != 3 or samples.shape[2] != 7 or samples.shape[0] < 1:
        raise ValueError("Expected time, worlds and seven measured channels")
    t, n = samples.shape[:2]
    if (initial_xy.shape != (n, 2) or record.shape != (n, 9)
            or any(mask.shape != (n,) for mask in (inside, stable, fell))):
        raise ValueError("Inconsistent G1 launch and impact batch")
    world = torch.arange(n, device=samples.device)
    clock = torch.arange(t, device=samples.device)[:, None]
    impact = samples[:, :, 3] > .5
    hit = torch.where(impact, clock, t).amin(0)
    index = hit.clamp_max(t-1)
    ground = samples[:, :, 0] <= .001
    start = torch.where(ground & (clock < hit), clock, -1).amax(0) + 1
    land = torch.where(ground & (clock > hit), clock, t).amin(0)
    takeoff = start.clamp_max(t-1)
    valid = ((hit < t) & (record[:, 0] > .5) & (start >= 24) & (land < t)
             & (samples[index, world, 0] > .05) & (land-start >= 20))
    history = start[None] + torch.arange(-24, 0, device=samples.device)[:, None]
    pressure = samples[history.clamp(min=0, max=t-1), world, 1:3].clamp_min(0.)
    impulse = .01 * pressure.sum(0)
    load = pressure >= 45.
    overlap = load.all(2).sum(0)
    recent = load[-5:].any(0).all(1)
    ratio = impulse.amin(1) / impulse.sum(1).clamp_min(.001)
    both = valid & recent & (overlap >= 4) & (ratio >= .15)
    approach = (samples[takeoff, world, 4:6] - initial_xy).norm(dim=1)
    peak = torch.where(clock <= start, samples[:, :, 6], 0.).amax(0)
    smash = (valid & inside & stable & ~fell & (record[:, 3] > 1.42)
             & (record[:, 6] < -.30) & (record[:, 4:7].norm(dim=1) >= 25.))
    cycle = smash & both & (peak >= 2.) & (approach >= .8)
    # Partial credit is smooth in travel, pace, overlap and weaker-foot
    # impulse. Neither hopping in place nor simply standing can earn it.
    motion = (approach / .9).clamp_max(1.) * (peak / 2.5).clamp(0., 1.)
    support = (overlap / 6.).clamp_max(1.) * (ratio / .22).clamp_max(1.) * recent
    reward = .67 * cycle + smash * motion * (.12 + .43 * support)
    return dict(reward=reward, cycle=cycle, bilateral=both, smash=smash,
                overlap=overlap * .01, impulse=impulse, approach=approach)


def lunge_credit(samples, initial_xy, record, inside, stable, fell, end, excess):
    """Reward measured change of support, approach and braking on low returns.

    Rows use the same 100 Hz force and impact channels as propulsion_credit.
    End is exclusive and relative to the observation window. Each world
    stops independently. Never borrow a contact after the end of a rollout.
    """
    if samples.ndim != 3 or samples.shape[2] != 7 or samples.shape[0] < 1:
        raise ValueError("Expected a nonempty measured footwork segment")
    t, n = samples.shape[:2]
    if (initial_xy.shape != (n, 2) or record.shape != (n, 9)
            or any(x.shape != (n,) for x in (inside, stable, fell, end, excess))):
        raise ValueError("Inconsistent low interception batch")
    clock = torch.arange(t, device=samples.device)[:, None]
    world = torch.arange(n, device=samples.device)
    contact = (samples[..., 3] > .5) & (clock < end)
    hit = torch.where(contact, clock, t).amin(0)
    at = hit.clamp_max(t - 1)
    low = ((hit < t) & (record[:, 0] > .5) & (record[:, 3] > .12)
           & (record[:, 3] <= 1.36) & (end <= t) & (end - hit >= 20))
    advance = -initial_xy[:, 0].sign() * (samples[at, world, 4] - initial_xy[:, 0])
    before = clock <= hit
    peak = torch.where(before, samples[..., 6], 0.).amax(0)
    # Require both feet to bear load separately during the running phase.
    # Three consecutive ticks reject single contact spikes.
    load = samples[..., 1:3].clamp_min(0.)
    single = (load >= 80.) & (load.flip(2) < 25.) & before[..., None]
    switched = (single[2:] & single[1:-1] & single[:-2]).any(0).all(1)
    tail = (clock < end) & (clock >= end - 16)
    shared = (tail & (load >= 25.).all(2)).sum(0)
    speed = torch.where(tail, samples[..., 6], 0.).amax(0)
    stopped = (shared >= 8) & (speed <= .43)
    good = low & inside & stable & ~fell & (excess <= .10)
    complete = good & switched & stopped & (advance >= .80) & (peak >= 2.)
    reach = ((advance - .25) / .9).clamp(0., 1.) * ((peak - 1.) / 1.4).clamp(0., 1.)
    reward = good * reach * (.18 + .26 * switched + .24 * stopped) + .55 * complete
    return dict(low=low, good=good, switched=low & switched, stopped=good & stopped,
                complete=complete, reward=reward, advance=advance, peak=peak)
