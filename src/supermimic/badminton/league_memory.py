"""Replay verified winning stroke choices and their impact-time motor actions."""

import torch


class WinningStrokes:
  """Associate each side's decision and physical impact with its last legal crossing."""

  def __init__(self, inp, action, eligible, *, capacity=4096):
    self.capacity = capacity
    self.eligible = eligible
    n = len(inp[0])
    self.n = n
    self.device = action.device
    example = (*inp, action, inp[4], inp[5])
    self.decision = [torch.zeros_like(x) for x in example]
    self.impact = [torch.zeros_like(x) for x in example]
    self.crossed = [[torch.zeros_like(x) for x in example] for _ in range(2)]
    self.valid = torch.zeros_like(inp[3])
    self.seen = torch.zeros_like(inp[3])
    self.old_hits = torch.zeros(n, device=self.device)
    self.old_returns = torch.zeros_like(self.old_hits)
    self.pool = [
      [x.new_zeros((capacity, *x.shape[1:])) for x in example] for _ in range(2)
    ]
    self.size = 0
    self.insertions = 0

  def boundary(self):
    self.valid.zero_()
    self.seen.zero_()
    self.old_hits.zero_()
    self.old_returns.zero_()

  @staticmethod
  def copy_rows(target, source, mask):
    for dst, src in zip(target, source, strict=True):
      dst.copy_(torch.where(mask.reshape((-1,) + (1,) * (src.ndim - 1)), src, dst))

  def collect(self, inp, action, family, zone, hits, crosses, wins, done):
    # No generated option or intended target is interpreted as a successful stroke.
    sample = (*inp, action, family, zone)
    self.copy_rows(self.decision, sample, inp[3])
    contact = hits > self.old_hits
    self.copy_rows(self.impact, sample, contact)
    self.seen |= contact
    legal = (crosses > self.old_returns) & self.seen
    for target, src in zip(self.crossed, (self.decision, self.impact), strict=True):
      self.copy_rows(target, src, legal)
    self.valid |= legal
    selected = (self.valid & wins & done & self.eligible).nonzero().flatten()
    if selected.numel():
      slots = (
        torch.arange(len(selected), device=self.device) + self.insertions
      ) % self.capacity
      for pool, fields in zip(self.pool, self.crossed, strict=True):
        for dst, src in zip(pool, fields, strict=True):
          dst[slots] = src[selected]
      self.insertions += len(selected)
      self.size = min(self.insertions, self.capacity)
    self.valid &= ~done
    self.seen &= ~done
    self.old_hits = torch.where(done, 0.0, hits)
    self.old_returns = torch.where(done, 0.0, crosses)

  def learn(self, net, optimizer, weight):
    if self.size < 16:
      return 0
    draws = min(128, self.size)
    slots = torch.randint(self.size, (draws,), device=self.device)
    # An archived option was sampled at a genuine decision. A continuous action
    # at impact is separately conditioned on whichever family/zone was held then.
    loss = 0.0
    for pool in self.pool:
      x, fp, zp, decision, hf, hz, act, family, zone = [v[slots] for v in pool]
      _, _, _, logp, _, _ = net.decide(x, fp, zp, decision, hf, hz, (family, zone, act))
      loss -= logp.mean() / act.shape[-1]
    optimizer.zero_grad()
    (weight * loss).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7, error_if_nonfinite=True)
    optimizer.step()
    return draws

  def state_dict(self):
    return dict(
      size=self.size,
      insertions=self.insertions,
      rows=[[v[: self.size].cpu() for v in pool] for pool in self.pool],
    )

  def load_state_dict(self, saved):
    if saved["size"] > self.capacity:
      raise ValueError("Stored winning buffer exceeds the configured capacity")
    self.size, self.insertions = saved["size"], saved["insertions"]
    for dst, src in zip(self.pool, saved["rows"], strict=True):
      for d, s in zip(dst, src, strict=True):
        d[: self.size] = s.to(d.device)


class StrokeCredit:
  """Assign undiscounted physical reward to the option that initiated a receiving turn."""

  def __init__(self, inp, action, eligible):
    self.eligible = eligible
    self.active = torch.zeros_like(eligible)
    self.credit = action.new_zeros(len(action))
    example = (*inp, action, inp[4], inp[5], self.credit)
    self.pending = [torch.zeros_like(x) for x in example]
    self.complete = []

  def boundary(self):
    self.active.zero_()
    self.credit.zero_()

  def close(self, mask):
    ids = (self.active & mask).nonzero().flatten()
    if ids.numel():
      self.complete.append(tuple(x[ids] for x in (*self.pending, self.credit)))
    self.active &= ~mask
    self.credit = torch.where(mask, 0.0, self.credit)

  def step(self, inp, action, family, zone, oldlog, reward, done, invalid):
    starts = inp[3] & self.eligible
    self.close(starts)
    WinningStrokes.copy_rows(self.pending, (*inp, action, family, zone, oldlog), starts)
    self.active |= starts
    self.credit += torch.where(self.active, reward, 0.0)
    self.active &= ~invalid
    self.close(done)

  def learn(self, net, opt):
    if not self.complete:
      return 0
    x, fp, zp, de, hf, hz, act, f, z, oldlog, ret = map(
      torch.cat, zip(*self.complete, strict=True)
    )
    self.complete.clear()
    if len(ret) < 2:
      return 0
    *_, logp = net.decide(x, fp, zp, de, hf, hz, (f, z, act), option_logp=True)
    # Use a detached state baseline. The motor PPO update fits its value estimator.
    with torch.no_grad():
      advantage = ret - net.value(net.body(x)).squeeze(1)
      advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    ratio = (logp - oldlog).clamp(-10, 10).exp()
    gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    opt.zero_grad()
    (-gain.mean()).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7, error_if_nonfinite=True)
    opt.step()
    return len(ret)
