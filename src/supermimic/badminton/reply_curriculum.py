"""Measure receiver phases from actual on-court events before sampling an action."""

import torch

from .mixed_court import DUEL


def reply_weights(mode, court, legal_returns):
  """(courts, near/far) actor weights for this state. Returned tensors own their data."""
  crosses = legal_returns.sum(dim=1)
  strokes = court[:, 8]
  # An adjudicated legal crossing clears the pending-net flag. A later racket
  # hit sets it again, so the old crossing cannot credit the next incoming shot.
  live = (mode == DUEL) & (court[:, 1] < 0.5) & (court[:, 6] < 0.5)
  live &= (court[:, 12] == 0) & (strokes >= 1) & (crosses == strokes)
  receiver = court[:, :1] == torch.arange(2, device=court.device)
  importance = torch.where(crosses >= 2, 4.0, 2.0)
  return torch.where(live[:, None] & receiver, importance[:, None], 1.0)


class ReplyCounts:
  def __init__(self, device):
    self.hits = torch.zeros(3, device=device, dtype=torch.long)
    self.crosses = self.hits.clone()
    self.losses = torch.zeros(3, 2, device=device, dtype=torch.long)
    self.ordinal = torch.arange(1, 4, device=device)

  def finish(self, mode, metrics, done, invalid, winner):
    valid = (mode == DUEL) & done & ~invalid
    hits = metrics["hits"].sum(1)
    crosses = metrics["legal_returns"].sum(1)
    self.hits += (valid[:, None] & (hits[:, None] >= self.ordinal)).sum(0)
    self.crosses += (valid[:, None] & (crosses[:, None] >= self.ordinal)).sum(0)
    buckets = valid[:, None] & (crosses.clamp(max=2)[:, None] == self.ordinal - 1)
    losing = winner[:, None] == torch.tensor([1, 0], device=winner.device)
    self.losses += (buckets[:, :, None] & losing[:, None, :]).sum(0)

  def report(self, buffers):
    result = {}
    for name, batch in zip(("near", "far"), buffers, strict=True):
      weight = torch.stack([row[-1] for row in batch])
      raw = [int((weight == w).sum()) for w in (1, 2, 4)]
      result[name] = dict(
        raw_rows_by_weight=raw,
        total_live_rows=sum(raw),
        objective_weight_sum=raw[0] + 2 * raw[1] + 4 * raw[2],
      )
    return dict(
      live_ppo=result,
      completed_points_with_hit_1_2_3=self.hits.tolist(),
      completed_points_with_legal_cross_1_2_3=self.crosses.tolist(),
      near_far_losses_by_final_crosses_0_1_2plus=self.losses.tolist(),
    )
