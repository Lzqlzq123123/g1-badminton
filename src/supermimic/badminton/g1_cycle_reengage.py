"""Causal return to play after an overhead stroke.

A time limit never suffices to open the early window. Require 100 ms of
measured balance, in the physical court frame. Only a later *selected* run
can supersede the unused end of the previous motor plan. No state is reset.
"""

from __future__ import annotations

import numpy as np


def stable(p, now, home):
  history = p.motion_log.samples[-20:]
  if len(history) != 20:
    return False
  t, q, v, _, load, _ = zip(*history, strict=True)
  stamps = now * 0.01 - np.arange(20, 0, -1) * 0.005
  if not np.allclose(t, stamps, atol=1e-7, rtol=0.0):
    return False
  pose = np.stack(q)
  speed = np.linalg.norm(np.stack(v)[:, :3], axis=1)
  if p.frame is not None:
    home = p.frame.global_position(np.r_[home, 0.0])[:2]
  return bool(
    np.min(np.mean(load, axis=0)) > 20.0
    and speed.max() < 0.45
    and pose[:, 2].min() > 0.59
    and np.linalg.norm(pose[:, 4:6], axis=1).max() < np.sin(0.185)
    and np.linalg.norm(pose[-1, :2] - home) < 0.29
  )


def opportunity(p, now, cap, *, observe_only=False):
  """Return the next decision tick and earliest permitted new motor tick."""
  if not isinstance(cap, int) or not 0 <= cap <= 60:
    raise ValueError("Invalid recovery allowance")
  unchanged = now, max(now, p.free)
  if not cap or now >= p.free or not p.active or p.last_stroke < 0 or not p.latest:
    return unchanged
  doc = p.docs[p.last_stroke]
  if doc["point"][2] < 1.8 or doc["outgoing"][2] >= -0.3:
    return unchanged
  first = max(p.free - cap, round(p.latest["impact"] * 100) + 30)
  if now < first:
    return min(p.free, first), p.free
  home = np.asarray(doc["finish_home"]) + p.latest.get("displacement", 0.0)
  if not stable(p, now, home):
    return now + 1, p.free
  # Match the support-confirmation clock while optionally preserving
  # the entire prior movement. This isolates the observation effect.
  return now, p.free if observe_only else now


def reserve(p, entry, allowed, impact, index, step):
  """Leave the previous tail intact on a rejection or a late approach."""
  doc = p.docs[index]
  begin = impact - doc["lead"] - (0 if step is None else step.ticks)
  if begin < max(allowed, p.step):
    raise ValueError("Action before the measured recovery window")
  if begin < p.free:
    if impact + doc["follow"] < p.free:
      raise ValueError("Truncated action would leave old commands after the stroke")
    entry["recovered_ticks"] = int(p.free - begin)
    p.free = begin
