"""Distill the calibrated G1 ground teacher, with independent synthetic validation."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from supermimic.badminton.ground_motor import BatchedGroundStroke, _mat, _mv
from supermimic.badminton.ground_student import DEFAULT_STUDENT, GroundStudent


def sample(n, device):
  def uni(*dim):
    return torch.rand(n, *dim, device=device)

  def gauss(*dim):
    return torch.randn(n, *dim, device=device)

  hand = uni() < 0.5
  h = 1 - 2 * hand.float()
  sign = torch.where(uni() < 0.5, -1.0, 1.0)
  narrow = uni() < 0.48
  x = torch.where(narrow, torch.full_like(h, 2.45), 0.8 + 5.1 * uni())
  y = torch.where(narrow, 0.015 * gauss(), (uni() - 0.5) * 4.0)
  root = torch.stack(
    (-sign * x, y, 0.756 + gauss() * torch.where(narrow, 0.008, 0.047)), 1
  )
  perturb = torch.where(narrow, 0.015, 0.12)
  roll, pitch, yaw = (
    perturb * gauss(),
    perturb * gauss(),
    (1 - sign) * torch.pi / 2 + perturb * 1.8 * gauss(),
  )
  cr, cp, cy = (t.mul(0.5).cos() for t in (roll, pitch, yaw))
  sr, sp, sy = (t.mul(0.5).sin() for t in (roll, pitch, yaw))
  quat = torch.stack(
    (
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
    ),
    1,
  )
  q = gauss(29) * perturb[:, None]
  mirror = torch.stack(
    (torch.ones_like(h), h, h, torch.ones_like(h), h, torch.ones_like(h), h), 1
  )
  ready = q.new_tensor([-1.4, -0.2, 0, 0.9, 0, 0, 0])[None]
  active = (ready + gauss(7) * torch.where(narrow, 0.025, 0.22)[:, None]) * mirror
  q[:, 15:22] = torch.where(hand[:, None], active, q[:, 15:22])
  q[:, 22:] = torch.where(hand[:, None], q[:, 22:], active)
  hx = torch.where(narrow, 0.40 + 0.025 * gauss(), 0.05 + 0.75 * uni())
  hy = torch.where(narrow, 0.19 * gauss(), -0.40 + 1.0 * uni()) * h
  hz = torch.where(narrow, 0.49 + 0.12 * gauss(), 0.02 + 0.88 * uni())
  point = root + _mv(_mat(quat), torch.stack((hx, hy, hz), 1))
  incoming = torch.stack(
    (
      -sign * torch.where(narrow, 3.6 + 0.5 * gauss(), 2.0 + 4.8 * uni()),
      sign * torch.where(narrow, 0.25 * gauss(), (uni() - 0.5) * 5.0),
      torch.where(narrow, -2.0 + gauss(), -5 + 6.3 * uni()),
    ),
    1,
  )
  # All four combinations of destination depth and width are represented.
  receiver = torch.stack((sign * (0.7 + 5.6 * uni()), (uni() - 0.5) * 4.8), 1)
  receiver = torch.where(
    narrow[:, None], torch.stack((sign * 2.05, sign * 0.46), 1), receiver
  )
  outgoing = torch.stack(
    (
      sign * torch.where(narrow, 9.1 + 0.1 * gauss(), 6 + 7 * uni()),
      2 * (receiver[:, 1] - point[:, 1]).clamp(-2.5, 2.5),
      torch.where(narrow, 4.8 - 0.7 * (point[:, 2] - 1.26), 2.0 + 5.0 * uni()),
    ),
    1,
  )
  vel = gauss(3) * torch.where(narrow, 0.04, 0.85)[:, None]
  return (root, quat, q, point, incoming, outgoing, hand, vel, receiver, sign), mirror


@torch.inference_mode()
def generate(total, batch, teacher, dev):
  xs, ys = [], []
  for i in range(0, total, batch * 2):
    n = min(batch, (total - i) // 2)
    args, mirror = sample(n, dev)
    initial = teacher.plan(*args)
    arm = initial.prep + torch.randn_like(initial.prep) * 0.065
    q = args[2].clone()
    weight = 0.55 + 0.45 * torch.rand(n, 1, device=dev)
    h = args[6][:, None]
    for target, mask in ((slice(15, 22), h), (slice(22, 29), ~h)):
      q[:, target] = torch.where(
        mask, torch.lerp(q[:, target], arm, weight), q[:, target]
      )
    refargs = list(args)
    refargs[2] = q
    refargs[0] = args[0] + torch.randn_like(args[0]) * 0.012
    refargs[3] = args[3] + torch.randn_like(args[3]) * 0.015
    refined = teacher.plan(*refargs, hint=initial.ik)
    for arg, y, hint in ((args, initial, None), (refargs, refined, initial.ik)):
      x, *_ = GroundStudent.encode(*arg, hint=hint)
      xs.append(x)
      ys.append(torch.cat([a * mirror for a in (y.ik, y.prep, y.center, y.drive)], 1))
    if i % (batch * 8) == 0:
      print("generated", i + 2 * n, "/", total, flush=True)
  return torch.cat(xs), torch.cat(ys)


def kmeans(y):
  centers = y[torch.randperm(len(y), device=y.device)[:4]].clone()
  for _ in range(20):
    labels = torch.cdist(y, centers).argmin(1)
    centers = torch.stack([y[labels == i].mean(0) for i in range(4)])
  return centers


def train(args):
  start = time.monotonic()
  torch.manual_seed(args.seed)
  dev = args.device
  teacher = BatchedGroundStroke().to(dev)
  net = GroundStudent(checkpoint=None, device=dev)
  x, y = generate(args.samples, args.batch, teacher, dev)
  xv, yv = generate(args.validation, args.batch, teacher, dev)
  with torch.no_grad():
    net.input_offset.copy_(x.mean(0))
    net.input_scale.copy_(x.std(0).clamp_min(0.03))
    net.output_offset.copy_(y.mean(0))
    net.output_scale.copy_(y.std(0).clamp_min(0.1))
    net.clusters.copy_(kmeans(y[:, :7]))
  labels = torch.cdist(y[:, :7], net.clusters).argmin(1)
  opt = torch.optim.AdamW(net.net.parameters(), lr=0.0018)
  best = float("inf")
  for epoch in range(args.epochs):
    for g in opt.param_groups:
      g["lr"] = 0.00025 + 0.00155 * (1 - epoch / args.epochs) ** 1.1
    for batch in torch.randperm(len(x), device=dev).split(512):
      out, logits = net.all_outputs(x[batch])
      rows = torch.arange(len(batch), device=dev)
      actual = out[rows, labels[batch]]
      residual = (actual - y[batch]) / net.output_scale
      loss = (
        1.8
        * F.smooth_l1_loss(
          residual[:, :7], torch.zeros_like(residual[:, :7]), beta=0.25
        )
        + F.smooth_l1_loss(
          residual[:, 7:], torch.zeros_like(residual[:, 7:]), beta=0.25
        )
        + 0.35 * F.cross_entropy(logits, labels[batch])
      )
      opt.zero_grad()
      loss.backward()
      opt.step()
    if epoch % 10 == 0 or epoch == args.epochs - 1:
      with torch.no_grad():
        yp, logit = net.all_outputs(xv)
        yp = yp[torch.arange(len(xv), device=dev), logit.argmax(1)]
        err = (yp - yv).abs().reshape(-1, 4, 7).mean((0, 2))
        value = err[0].item()
        print(
          "epoch", epoch, "valid mae ik/prep/center/drive", err.tolist(), flush=True
        )
        if value < best:
          best = value
          metrics = dict(
            train_samples=len(x),
            validation_samples=len(xv),
            seed=args.seed,
            epoch=epoch,
            validation_mae_ik_prep_center_drive=err.tolist(),
            cluster_counts=labels.bincount(minlength=4).tolist(),
            elapsed_s=time.monotonic() - start,
          )
          args.out.parent.mkdir(parents=True, exist_ok=True)
          temp = args.out.with_suffix(".tmp")
          torch.save(dict(state_dict=net.state_dict(), metrics=metrics), temp)
          temp.replace(args.out)
          args.out.with_suffix(".training.json").write_text(
            json.dumps(metrics, indent=2) + "\n"
          )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--device", default="cuda")
  p.add_argument("--samples", type=int, default=24576)
  p.add_argument("--validation", type=int, default=2048)
  p.add_argument("--batch", type=int, default=384)
  p.add_argument("--epochs", type=int, default=110)
  p.add_argument("--seed", type=int, default=709631)
  p.add_argument("--out", type=Path, default=DEFAULT_STUDENT)
  train(p.parse_args())


if __name__ == "__main__":
  main()
