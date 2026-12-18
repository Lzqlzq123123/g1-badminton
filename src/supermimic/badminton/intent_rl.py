"""Per-athlete differentiable stroke, line, and receiving-stance policies."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.scripts.train_badminton_styles import (
  TEST_MATCHES,
  TRAIN_MATCHES,
  match_counts,
  match_payload,
)

from .additional_tactics import ARCHIVE, ATHLETES, REPOSITORY, SHOT_TYPES
from .athletes import CONTACTS, DIRECTIONS, FAMILIES
from .spatial_tactics import (
  LEVELS,
  MATCH_ROSTER,
  encode,
  observation_knots,
  rank_position,
  read_rows,
)

HANDS = {"lin_dan": "left", "lee_chong_wei": "right"}
PREVIOUS = (*FAMILIES, "service")
# Four centred position ranks, visibility indicator, eight incoming classes,
# three optional contact styles. A missing categorical field is all zeros.
INPUT_DIM = 16
WORLD_CHAMPIONSHIPS, ALL_ENGLAND_QF = TRAIN_MATCHES


def category_index(value, names):
  if value is None:
    return -1
  if isinstance(value, (int, np.integer)) and 0 <= value < len(names):
    return int(value)
  if value not in names:
    raise ValueError(f"Expected {names} or None; got {value!r}")
  return names.index(value)


def features(ranks=None, previous=None, contact=None):
  out = np.zeros(INPUT_DIM, np.float32)
  if ranks is not None:
    out[:4] = 2 * np.asarray(ranks) - 1
    out[4] = 1
  p = category_index("service" if previous == "serve" else previous, PREVIOUS)
  c = category_index(contact, CONTACTS)
  if p >= 0:
    out[5 + p] = 1
  if c >= 0:
    out[13 + c] = 1
  return out


class IntentPolicy(nn.Module):
  """Forward takes (...,16) features and returns logits (...,7), (...,7,9), (...,7,3)."""

  def __init__(self, athlete, court_knots, prior):
    super().__init__()
    if athlete not in HANDS:
      raise ValueError(f"Unknown athlete {athlete}")
    self.athlete = athlete
    self.register_buffer(
      "court_knots", torch.as_tensor(court_knots, dtype=torch.float32)
    )
    self.register_buffer("base_prior", torch.as_tensor(prior, dtype=torch.float32))
    self.encoder = nn.Sequential(nn.Linear(13, 24), nn.Tanh())
    self.family = nn.Linear(24, 7)
    self.zone = nn.Linear(24, 9)
    self.family_zone = nn.Parameter(torch.zeros(7, 9))
    self.line_family = nn.Parameter(torch.zeros(7, 3))
    self.line_contact = nn.Parameter(torch.zeros(3, 3))
    self.line_interaction = nn.Parameter(torch.zeros(3, 7, 3))
    self.contact_given_family = nn.Parameter(torch.zeros(3, 7))

  @property
  def family_prior(self):
    return self.base_prior.detach().cpu().numpy().astype(float)

  @classmethod
  def load(cls, path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["version"] != 1 or tuple(state["families"]) != FAMILIES:
      raise ValueError("Unsupported intent checkpoint")
    params = state["model"]
    model = cls(state["athlete"], params["court_knots"], params["base_prior"]).to(
      device
    )
    model.load_state_dict(params)
    return model.eval()

  def forward(self, context):
    h = self.encoder(context[..., :13])
    contact = context[..., 13:]
    # GGAB has family-dependent annotation coverage. P(hand | family) is
    # estimable for supported families and a missing hand adds zero log odds.
    fam = (
      self.family(h)
      + self.base_prior.log()
      + contact @ self.contact_given_family.log_softmax(0)
    )
    zone = self.zone(h)[..., None, :] + self.family_zone
    line = (
      self.line_family
      + (contact @ self.line_contact)[..., None, :]
      + (contact @ self.line_interaction.reshape(3, 21)).reshape(
        *contact.shape[:-1], 7, 3
      )
    )
    return fam, zone, line

  def context(self, own_xy_m, opponent_xy_m, previous=None, contact=None):
    """Each actor's +x is their right while facing the net, +y is depth from net."""
    ranks = None
    if (own_xy_m is None) != (opponent_xy_m is None):
      raise ValueError("Provide both metric positions, or neither")
    if own_xy_m is not None:
      knots = self.court_knots.detach().cpu().numpy()
      points = np.asarray([own_xy_m, opponent_xy_m], dtype=float)
      if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Expected two finite right/depth coordinates")
      ranks = rank_position(points[0], knots) + rank_position(points[1], knots)
    return features(ranks, previous, contact)

  def encode_batch(self, own_xy_m, opponent_xy_m, previous_index, contact_index):
    """Batched Torch encoding on the model device. Unknown=-1, service=7."""
    ranks = []
    levels = torch.linspace(
      0.05, 0.95, 10, device=self.court_knots.device, dtype=self.court_knots.dtype
    )
    for point in (own_xy_m, opponent_xy_m):
      for axis in (0, 1):
        knots = self.court_knots[:, axis].contiguous()
        value = point[..., axis].contiguous()
        hi = torch.searchsorted(knots, value).clamp(1, 9)
        rank = levels[hi - 1] + (levels[hi] - levels[hi - 1]) * (
          value - knots[hi - 1]
        ) / (knots[hi] - knots[hi - 1])
        ranks.append(
          torch.where(value < knots[0], 0.0, torch.where(value > knots[-1], 1.0, rank))
          * 2
          - 1
        )

    def categorical(indices, classes):
      return F.one_hot(indices.clamp_min(0).long(), classes) * (indices >= 0)[..., None]

    return torch.cat(
      [
        torch.stack(ranks, -1),
        torch.ones_like(ranks[0])[..., None],
        categorical(previous_index, 8),
        categorical(contact_index, 3),
      ],
      -1,
    )

  @torch.no_grad()
  def probabilities(self, own_xy_m, opponent_xy_m, previous=None, contact=None):
    x = self.context(own_xy_m, opponent_xy_m, previous, contact)
    family, zones, _ = self(torch.as_tensor(x, device=self.court_knots.device))
    return (
      family.double().softmax(-1).cpu().numpy(),
      zones.double().softmax(-1).reshape(7, 3, 3).cpu().numpy(),
    )

  @torch.no_grad()
  def direction_probabilities(self, contact, family):
    x = features(contact=contact)
    logits = self(torch.as_tensor(x, device=self.court_knots.device))[2]
    return logits[category_index(family, FAMILIES)].double().softmax(-1).cpu().numpy()

  def receiver_xy_m(self, lane, depth):
    return np.array(
      [
        np.interp((v + 0.5) / 3, LEVELS, self.court_knots[:, i].detach().cpu().numpy())
        for i, v in enumerate((lane, depth))
      ]
    )


def named_events(data_dir):
  """Join by exact original match, rally and event index. Never impute a position."""
  positions = {(r["match"], r["rally"], r["row"]): r for r in read_rows(data_dir)}
  by_name = {v: k for k, v in ATHLETES.items()}
  rows = []
  with ZipFile(data_dir / "source" / ARCHIVE) as archive:
    for match, names in MATCH_ROSTER.items():
      for path in sorted(
        p
        for p in archive.namelist()
        if p.startswith(f"stroke{match}/") and p.endswith(".csv")
      ):
        with archive.open(path) as raw:
          events = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))
        rally = Path(path).stem
        for i, e in enumerate(events):
          name = e["Player name"]
          if (
            e["Row"] != "Hit"
            or name not in names
            or int(e["Instance number"]) != i + 1
            or (
              i
              and (
                name == events[i - 1]["Player name"]
                or float(e["Start time"]) <= float(events[i - 1]["Start time"])
              )
            )
          ):
            raise ValueError(f"Inconsistent event {path} #{i + 1}")
          family = SHOT_TYPES.get(e["Stroke Type"])
          if name not in by_name or not family:
            continue
          before = events[i - 1]["Stroke Type"] if i else None
          previous = "service" if before == "Serve" else SHOT_TYPES.get(before)
          rows.append(
            dict(
              match=match,
              rally=rally,
              row=i + 1,
              athlete=by_name[name],
              family=family,
              previous=previous,
              position=positions.get((match, rally, i + 1)),
            )
          )
  return rows


def event_tensors(rows, knots):
  xs, ys, zs = [], [], []
  for r in rows:
    pos, zone = encode(r["position"], knots) if r["position"] else (None, None)
    xs.append(features(pos, r["previous"]))
    ys.append(FAMILIES.index(r["family"]))
    zs.append(-1 if zone is None else zone)
  return torch.tensor(np.stack(xs)), torch.tensor(ys), torch.tensor(zs)


def counts_by_match(data_dir, athlete):
  return {
    slug: torch.tensor(
      match_counts(
        match_payload((data_dir / "source" / f"{slug}.html").read_text()), athlete
      )[0],
      dtype=torch.float32,
    )
    for slug in (*TRAIN_MATCHES, *TEST_MATCHES)
  }


def fit(athlete, data, counts, court, fine=None):
  x, f, z = data
  prior = torch.bincount(f, minlength=7) + 1.0
  net = IntentPolicy(athlete, court, prior / prior.sum())
  freq_contact = counts.sum((1, 2)) + 1.0
  freq_contact /= freq_contact.sum()
  with torch.no_grad():
    net.contact_given_family.copy_(freq_contact.log()[:, None])
  optim = torch.optim.Adam(net.parameters(), lr=0.012)
  hand_context = torch.tensor(np.stack([features(contact=h) for h in CONTACTS]))
  for _ in range(140):
    fam, zone, _ = net(x)
    valid = z >= 0
    f_loss = F.cross_entropy(fam, f, label_smoothing=0.035)
    if fine is not None:
      fine_x, fine_labels, fine_ids = fine
      f_loss = f_loss + F.cross_entropy(
        net(fine_x)[0][:, fine_ids], fine_labels, label_smoothing=0.035
      )
    z_loss = F.cross_entropy(zone[valid, f[valid]], z[valid], label_smoothing=0.07)
    line = net(hand_context)[2]
    line_loss = -(counts * line.log_softmax(-1)).sum() / counts.sum()
    # Dirichlet pseudo-counts smooth contact proportions for omitted families.
    hand = counts.sum(-1) + 9 * freq_contact[:, None]
    hand_loss = -(hand * net.contact_given_family.log_softmax(0)).sum() / hand.sum()
    spatial_penalty = sum(
      p.square().sum()
      for layer in (net.encoder, net.family, net.zone)
      for p in layer.parameters()
    )
    regularizer = (
      0.0025 * spatial_penalty
      + 0.0025 * net.family_zone.square().sum()
      + 0.004 * net.line_interaction.square().sum()
      + 0.001 * (net.line_family.square().sum() + net.line_contact.square().sum())
    )
    loss = f_loss + z_loss + line_loss + hand_loss + regularizer
    optim.zero_grad()
    loss.backward()
    optim.step()
  return net.eval()


def scores(logits, observed):
  observed = observed.double()
  logp = logits.double().log_softmax(-1)
  total = observed.sum()
  return dict(
    n=int(total),
    accuracy=float(observed.gather(-1, logp.argmax(-1, keepdim=True)).sum() / total),
    nll=float(-(observed * logp).sum() / total),
  )


@torch.no_grad()
def evaluate(net, test, train, traincounts, match_counts_test):
  x, f, z = test
  fam, zone, _ = net(x)
  ft, zt = train[1:]
  valid = z >= 0
  c = torch.bincount(ft, minlength=7) + 1.0
  joint = (
    torch.bincount(ft[zt >= 0] * 9 + zt[zt >= 0], minlength=63).reshape(7, 9).float()
  )
  joint += 3 * (joint.sum(0) + 0.5) / (joint.sum() + 4.5)
  evals = {}
  for label, pred, base, actual in [
    ("family", fam, c.log().expand_as(fam), f),
    (
      "receiver_zone_given_true_family",
      zone[valid, f[valid]],
      joint[f[valid]].log(),
      z[valid],
    ),
  ]:
    labels = F.one_hot(actual, pred.shape[-1])
    evals[label] = {
      "network": scores(pred, labels),
      "train_prior": scores(base, labels),
    }
  mixture = (fam[valid].softmax(-1)[..., None] * zone[valid].softmax(-1)).sum(1)
  marginal = joint.sum(0).log().expand_as(mixture)
  evals["receiver_zone_end_to_end"] = {
    "network": scores(mixture.log(), F.one_hot(z[valid], 9)),
    "train_prior": scores(marginal, F.one_hot(z[valid], 9)),
  }
  hand_context = torch.tensor(np.stack([features(contact=h) for h in CONTACTS]))
  family_by_contact, _, lines = net(hand_context)
  direction_prior = traincounts.sum(0) + 1.0
  evals["line_by_whole_match"] = {}
  for match, observed in match_counts_test.items():
    if observed.sum():
      evals["line_by_whole_match"][match] = {
        "direction_given_hand_and_family": scores(lines, observed),
        "direction_given_family_prior": scores(
          direction_prior.log().expand_as(lines), observed
        ),
        "family_given_hand": scores(family_by_contact, observed.sum(-1)),
      }
  return evals


def train(data_dir, out, fine=None):
  torch.set_num_threads(1)
  out.mkdir(parents=True, exist_ok=True)
  rows = named_events(data_dir)
  footwork = json.loads((data_dir / "footwork_priors.json").read_text())
  court = np.mean(
    [v["position_quantiles_xy_m"] for v in footwork["train"].values()], axis=0
  )
  report = dict(
    seed=113,
    device="cpu",
    heldout_spatial="S1 = 2018 All England quarterfinal, excluded in both Ding and GGAB sources. Every test fixture is absent from this network training.",
    input_position="Each actor has an independent facing-net frame: rightward lateral and positive depth away from net. Whole-court side changes mirror both image axes; racket hand does not mirror the court.",
    target="Receiver ankle midpoint at next hit, 3 lateral by 3 depth training-quantile regions. True tagged outgoing line (straight, middle, cross) is a separate GGAB target. No measured landing XY.",
    handedness_source="https://www.getgoodatbadminton.com/matches/lin-dan-vs-lee-chong-wei-2018-03-16",
    stroke_source=REPOSITORY,
    court_calibration_matches=sorted(
      {s["match_id"] for s in footwork["sources"].values() if s["split"] == "train"}
    ),
    families=list(FAMILIES),
    directions=list(DIRECTIONS),
    contact_order=list(CONTACTS),
    athletes={},
  )
  for athlete in ATHLETES:
    torch.manual_seed(113)
    inside = [r for r in rows if r["athlete"] == athlete and r["match"] != 1]
    outside = [r for r in rows if r["athlete"] == athlete and r["match"] == 1]
    knots = observation_knots([r["position"] for r in inside if r["position"]])
    tr, te = event_tensors(inside, knots), event_tensors(outside, knots)
    observed = counts_by_match(data_dir, athlete)
    counts = observed[WORLD_CHAMPIONSHIPS]
    extra = (*fine[0][athlete], fine[1]) if fine is not None else None
    model = fit(athlete, tr, counts, court, extra)
    checkpoint = out / f"{athlete}.pt"
    torch.save(
      dict(
        version=1,
        athlete=athlete,
        hand=HANDS[athlete],
        families=list(FAMILIES),
        model=model.state_dict(),
      ),
      checkpoint,
    )

    def inventory(subset, arr):
      return dict(
        shot_events=len(subset),
        position_events=int(arr[0][:, 4].sum()),
        receiver_zone_labels=int((arr[2] >= 0).sum()),
        verified_incoming_service=int(arr[0][:, 12].sum()),
        matches={
          str(m): sum(r["match"] == m for r in subset)
          for m in sorted({r["match"] for r in subset})
        },
      )

    # Score the serialized deployment model, keeping the S1 results entirely external.
    metrics = evaluate(
      IntentPolicy.load(checkpoint),
      te,
      tr,
      counts,
      {k: v for k, v in observed.items() if k != WORLD_CHAMPIONSHIPS},
    )
    report["athletes"][athlete] = dict(
      hand=HANDS[athlete],
      checkpoint=checkpoint.name,
      train_ding=inventory(inside, tr),
      heldout_ding=inventory(outside, te),
      train_ggab_direction_counts={WORLD_CHAMPIONSHIPS: int(counts.sum())},
      metrics=metrics,
    )
  (out / "evaluation.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  return report


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  parser.add_argument(
    "--out", type=Path, default=Path("../checkpoints/athletes_intent")
  )
  args = parser.parse_args()
  print(json.dumps(train(args.data, args.out)["athletes"], indent=2))
