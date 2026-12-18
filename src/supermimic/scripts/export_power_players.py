"""Export individually loadable deterministic Lin and Lee TorchScript decision policies."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from supermimic.badminton.athletes import CONTACTS, DIRECTIONS, FAMILIES
from supermimic.badminton.footwork import JOINTS, WEIGHTS
from supermimic.badminton.intent_rl import IntentPolicy
from supermimic.badminton.power_rl import PlayerNetwork

PLAYERS = ("lin_dan", "lee_chong_wei")
# Exact order assembled by PlayerController.state before clipping to [-8,8].
OBSERVATION = (
  ("joint_q_minus_ready_rad", 29),
  ("joint_dq_rad_s_x0.055", 29),
  ("projected_gravity_body", 3),
  ("body_omega_rad_s_x0.25", 3),
  ("body_root_velocity_m_s_x0.5", 3),
  ("shuttle_minus_pelvis_xy_times_forward_x0.5", 2),
  ("shuttle_z_m_x0.5", 1),
  ("shuttle_vxy_times_forward_x0.1", 2),
  ("shuttle_vz_x0.1", 1),
  ("goal_minus_pelvis_xy_times_forward", 2),
  ("own_right_depth_xy_x0.3", 2),
  ("opponent_right_depth_xy_x0.3", 2),
  ("receiving", 1),
  ("left_handed", 1),
  ("time_to_contact_clamped_0_3_s", 1),
  ("jump_clock_s", 1),
  ("swing_clock_s", 1),
  ("skill_one_hot", 6),
  ("left_right_sole_clearance_m_x5", 2),
  ("previous_tanh_motor_residual", 32),
)
LEFT_INDEX = sum(width for _, width in OBSERVATION[:13])


class ExportedPlayer(nn.Module):
  """Per-athlete inference graph. State (including held options) belongs to the caller."""

  def __init__(self, controller: PlayerNetwork, intent: IntentPolicy, role: int):
    super().__init__()
    self.role_left = 1.0 if role == 0 else 0.0
    self.left_index = LEFT_INDEX
    self.body = controller.body
    self.tactics = controller.tactics
    self.role_tactics = controller.role_tactics[role]
    self.control = controller.control
    self.role_control = controller.role_control[role]
    self.stroke_options = controller.option_head
    self.intent_encoder = intent.encoder
    self.intent_family = intent.family
    self.intent_zone = intent.zone
    for name in (
      "court_knots",
      "base_prior",
      "family_zone",
      "contact_given_family",
      "line_family",
      "line_contact",
      "line_interaction",
    ):
      self.register_buffer(name, getattr(intent, name).detach().clone())
    self.register_buffer("levels", torch.linspace(0.05, 0.95, 10))
    self.register_buffer("lanes", torch.arange(9) // 3 - 1)
    self.register_buffer(
      "receiver_centres_m",
      torch.tensor(
        [intent.receiver_xy_m(k // 3, k % 3).tolist() for k in range(9)],
        dtype=torch.float32,
      ),
    )

  def _axis(self, x: Tensor, axis: int) -> Tensor:
    knots = self.court_knots[:, axis].contiguous()
    v = x[:, axis].contiguous()
    hi = torch.searchsorted(knots, v).clamp(1, 9)
    rank = self.levels[hi - 1] + (self.levels[hi] - self.levels[hi - 1]) * (
      v - knots[hi - 1]
    ) / (knots[hi] - knots[hi - 1])
    return (
      2
      * torch.where(
        v < knots[0],
        torch.zeros_like(v),
        torch.where(v > knots[-1], torch.ones_like(v), rank),
      )
      - 1
    )

  @torch.jit.export
  def priors(
    self, own_xy: Tensor, opponent_xy: Tensor, previous: Tensor, contact: Tensor
  ) -> tuple[Tensor, Tensor]:
    own = torch.nan_to_num(own_xy).clamp(-20, 20)
    opp = torch.nan_to_num(opponent_xy).clamp(-20, 20)
    positions = torch.stack(
      (
        self._axis(own, 0),
        self._axis(own, 1),
        self._axis(opp, 0),
        self._axis(opp, 1),
        torch.ones_like(own[:, 0]),
      ),
      1,
    )
    prev = F.one_hot(previous.clamp_min(0).long(), 8) * (previous >= 0)[:, None]
    hand = (F.one_hot(contact.clamp_min(0).long(), 3) * (contact >= 0)[:, None]).to(
      dtype=own.dtype
    )
    h = self.intent_encoder(torch.cat((positions, prev), 1))
    f = (
      self.intent_family(h)
      + self.base_prior.log()
      + hand @ self.contact_given_family.log_softmax(0)
    )
    zone = self.intent_zone(h)[:, None, :] + self.family_zone
    line = (
      self.line_family
      + (hand @ self.line_contact)[:, None, :]
      + (hand @ self.line_interaction.reshape(3, 21)).reshape(-1, 7, 3)
    )
    lateral = own[:, 0]
    alignment = lateral[:, None] * self.lanes
    labels = torch.where(self.lanes == 0, 1, torch.where(alignment < 0, 0, 2))
    mapped = line.log_softmax(2).gather(2, labels[:, None, :].expand(-1, 7, -1))
    return f, zone + 0.5 * (lateral.abs() / 0.65).clamp(0, 1)[:, None, None] * mapped

  @torch.jit.export
  def propose(
    self,
    obs: Tensor,
    own_xy: Tensor,
    opponent_xy: Tensor,
    previous: Tensor,
    contact: Tensor,
    decision: Tensor,
    held_family: Tensor,
    held_zone: Tensor,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """PPO deterministic means before option tanh/latch, matching PlayerNetwork.decide."""
    x = obs.clone()
    x[:, self.left_index] = self.role_left
    h = self.body(x)
    prior, zones = self.priors(own_xy, opponent_xy, previous, contact)
    correction = 1.25 * (self.tactics(h) + self.role_tactics(h)).tanh()
    family = torch.where(decision, (prior + correction[:, :7]).argmax(1), held_family)
    zone_prior = zones.gather(1, family[:, None, None].expand(-1, 1, 9)).squeeze(1)
    zone = torch.where(decision, (zone_prior + correction[:, 7:]).argmax(1), held_zone)
    condition = torch.cat((F.one_hot(family, 7), F.one_hot(zone, 9)), 1).to(
      dtype=x.dtype
    )
    context = torch.cat((h, condition), 1)
    return (
      self.control(context) + self.role_control(h),
      self.stroke_options(context),
      family,
      zone,
    )

  def forward(
    self,
    obs: Tensor,
    own_xy: Tensor,
    opponent_xy: Tensor,
    previous: Tensor,
    contact: Tensor,
    decision: Tensor,
    held_family: Tensor,
    held_zone: Tensor,
    held_options: Optional[Tensor] = None,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Bounded options update on a new receiving turn; zeros initialise an empty latch."""
    motor, raw, family, zone = self.propose(
      obs, own_xy, opponent_xy, previous, contact, decision, held_family, held_zone
    )
    old = torch.zeros_like(raw) if held_options is None else held_options
    return motor, torch.where(decision[:, None], raw.tanh(), old), family, zone


def reference_priors(intent, own, opponent, previous, contact):
  own = torch.nan_to_num(own).clamp(-20, 20)
  opponent = torch.nan_to_num(opponent).clamp(-20, 20)
  family, zones, line = intent(intent.encode_batch(own, opponent, previous, contact))
  lane = torch.arange(9) // 3 - 1
  labels = torch.where(lane == 0, 1, torch.where(own[:, :1] * lane < 0, 0, 2))
  mapped = line.log_softmax(2).gather(2, labels[:, None, :].expand(-1, 7, -1))
  return family, zones + 0.5 * (own[:, 0].abs() / 0.65).clamp(0, 1)[
    :, None, None
  ] * mapped


@torch.no_grad()
def verify(script, controller, intent, role, width):
  generator = torch.Generator().manual_seed(439 + role)
  errors = {
    k: 0.0
    for k in (
      "intent_family_logits",
      "intent_zone_logits",
      "motor",
      "option_proposal",
      "bounded_latched_option",
    )
  }
  decisions = holds = 0
  for n in (1, 2, 17, 64):
    obs = torch.randn(n, width, generator=generator)
    obs[:, LEFT_INDEX] = float(role == 0)
    own = torch.randn(n, 2, generator=generator) * 3
    opp = torch.randn(n, 2, generator=generator) * 3
    own[:, 1] = own[:, 1].abs()
    opp[:, 1] = opp[:, 1].abs()
    prev = (torch.arange(n) % 9) - 1
    contact = (torch.arange(n) % 4) - 1
    f = torch.arange(n) % 7
    z = torch.arange(n) % 9
    opt = torch.randn(n, 6, generator=generator).tanh()
    reference = reference_priors(intent, own, opp, prev, contact)
    script_prior = script.priors(own, opp, prev, contact)
    for key, actual, expected in zip(
      ("intent_family_logits", "intent_zone_logits"),
      script_prior,
      reference,
      strict=True,
    ):
      errors[key] = max(errors[key], float((actual - expected).abs().max()))
    for decision in (
      torch.ones(n, dtype=torch.bool),
      torch.zeros(n, dtype=torch.bool),
      torch.arange(n) % 2 == 0,
    ):
      args = (obs, own, opp, prev, contact, decision, f, z)
      ac, expected_f, expected_z, *_ = controller.decide(
        obs, *reference, decision, f, z, deterministic=True
      )
      raw, proposal, actual_f, actual_z = script.propose(*args)
      motor, option, new_f, new_z = script(*args, opt)
      expected_opt = torch.where(decision[:, None], ac[:, 32:].tanh(), opt)
      for key, actual, expected in [
        ("motor", motor, ac[:, :32]),
        ("option_proposal", proposal, ac[:, 32:]),
        ("bounded_latched_option", option, expected_opt),
      ]:
        errors[key] = max(errors[key], float((actual - expected).abs().max()))
      assert (
        torch.equal(raw, motor)
        and torch.equal(actual_f, expected_f)
        and torch.equal(actual_z, expected_z)
      )
      assert (
        torch.equal(new_f, expected_f)
        and torch.equal(new_z, expected_z)
        and torch.equal(option[~decision], opt[~decision])
      )
      assert torch.count_nonzero(script(*args)[1][~decision]) == 0
      obs = obs + 0.02 * torch.randn(n, width, generator=generator)
      obs[:, LEFT_INDEX] = float(role == 0)
      f, z, opt = new_f, new_z, option
      decisions += int(decision.sum())
      holds += int((~decision).sum())
  if max(errors.values()) > 3e-6:
    raise AssertionError(errors)
  return dict(
    batch_sizes=[1, 2, 17, 64],
    selected_rows=decisions,
    latched_rows=holds,
    max_abs_error=errors,
  )


def digest(raw):
  return hashlib.sha256(raw).hexdigest()


def export(checkpoint, out, profiles=None):
  torch.set_num_threads(1)
  raw = checkpoint.read_bytes()
  ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
  directory = profiles if profiles is not None else Path(ck["profiles"])
  controller = PlayerNetwork(ck["input_dim"]).eval()
  controller.load_state_dict(ck["network"])
  if sum(w for _, w in OBSERVATION) != ck["input_dim"]:
    raise ValueError("Unknown controller observation layout")
  out.mkdir(parents=True, exist_ok=True)
  start = 0
  schema = []
  for label, width in OBSERVATION:
    schema.append(dict(field=label, begin=start, end_exclusive=start + width))
    start += width
  manifest = dict(
    source_checkpoint=str(checkpoint.resolve()),
    source_sha256=digest(raw),
    iteration=ck["iteration"],
    player_steps=ck["player_steps"],
    profiles=str(directory.resolve()),
    shared_runtime=dict(
      ground_controller=ck.get("student"),
      physics_step_s=ck["physics_dt"],
      athletic=ck["athletic"],
      intent_reach=ck["intent_reach"],
    ),
    inputs={
      "obs": "[N,124] float32, PlayerController.state after nan_to_num and clipping to [-8,8]. Model fixes its own handedness at index 80.",
      "own_xy,opponent_xy": "each [N,2] float32 in metres; each actor faces net with lateral positive to their right and depth positive away from net. Supply unscaled XY.",
      "previous": "[N] long, -1 unknown, 0..6 family, 7 serve",
      "contact": "[N] long, -1 unknown (native PPO uses -1), 0..2 fh/bh/ath",
      "decision": "[N] bool: first tick entering a receiving turn or first receiving tick after reset",
      "held_family,held_zone": "[N] long, prior latched categorical values (both initial 4)",
      "held_options": "[N,6] float32 from previous forward, already tanh bounded. Zeros if omitted; clear on environment reset.",
    },
    outputs={
      "motor": "[N,32] raw mean: 0:29 G1 joint residuals, 29:31 forward/lateral velocity residuals, 31 swing timing residual. Shared motor applies its tanh and scale.",
      "options": "[N,6] tanh-bounded turn-level options. Locked across decision=False; order interception depth / lateral, jump-ground timing, elbow, wrist, outgoing horizontal speed.",
      "family": "[N] long selected or held incoming-turn intention",
      "zone": "[N] long, 3*opponent_left_middle_right+front_middle_back; receiver stance proxy",
    },
    observation=schema,
    joint_order=list(JOINTS),
    family_order=list(FAMILIES),
    line_order=list(DIRECTIONS),
    contact_order=list(CONTACTS),
    role_parameters="Each artifact includes one athlete intent model, its role-specific tactics/control residual heads, its own copy of the PPO body, shared tactics/control backbone and shared role-conditioned option head. The source trained one option head. No critic, exploration noise, other-player tensors or environment state.",
    usage="torch.jit.load(path).eval(); motor,options,family,zone = model(obs,own_xy,opp_xy,previous,contact,decision,held_family,held_zone,held_options). Pass updated family/zone/options into the next step. propose(...) exposes unbounded options for an existing runtime that already applies tanh and its own latch.",
    players={},
  )
  for role, player in enumerate(PLAYERS):
    path = directory / (player + ".pt")
    intent = IntentPolicy.load(path)
    model = ExportedPlayer(controller, intent, role).eval()
    module = torch.jit.script(model)
    artifact = out / (player + ".ts")
    tmp = artifact.with_suffix(".partial.ts")
    torch.jit.save(module, str(tmp))
    loaded = torch.jit.load(str(tmp)).eval()
    test = verify(loaded, controller, intent, role, ck["input_dim"])
    tmp.replace(artifact)
    manifest["players"][player] = dict(
      artifact=artifact.name,
      sha256=digest(artifact.read_bytes()),
      intent_sha256=digest(path.read_bytes()),
      racket_hand=("left", "right")[role],
      verification=test,
    )
  outfile = out / "manifest.json"
  tmp = out / "manifest.partial.json"
  tmp.write_text(json.dumps(manifest, indent=2) + "\n")
  tmp.replace(outfile)
  return manifest


if __name__ == "__main__":
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument(
    "--checkpoint",
    type=Path,
    default=WEIGHTS.parent / "power_athletes_final" / "players.pt",
  )
  cli.add_argument("--profiles", type=Path)
  cli.add_argument("--out", type=Path, default=WEIGHTS.parent / "power_export_dev")
  a = cli.parse_args()
  print(json.dumps(export(a.checkpoint, a.out, a.profiles)["players"], indent=2))
