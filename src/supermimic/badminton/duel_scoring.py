"""Physical point outcomes. A supplied opening feed has no scoring player."""

import torch

from .game import floor_winner
from .scene import SIDES

# These indices are also written by the Warp physics-step sensor in power_task.
REASONS = (
  "undecided",
  "landed_in",
  "out_or_short",
  "failed_crossing",
  "illegal_racket",
  "body_contact",
  "fall",
  "unplayed_feed",
  "unattributed_fault",
)


def power_winners(court):
  """Zero-coded absence or one-based side in the sensor -> -1, 0, or 1."""
  return court[:, 11].long() - 1


def power_reasons(court):
  return court[:, 12].long()


def point_rewards(winners):
  """Zero-sum, unscaled point outcome; caller pays once on termination."""
  near = (winners == 0).float() - (winners == 1).float()
  return torch.stack((near, -near), dim=-1)


def native_outcome(record):
  """Classify an observed terminal event conservatively, including older logs."""

  def outcome(winner, reason):
    return dict(
      scored=winner is not None,
      winner=winner,
      loser=None if winner is None else 1 - winner,
      reason=reason,
    )

  terminal = record.get("reason", record.get("terminal", ""))
  serve = record.get("initial_serve", {})
  physical_service = serve.get("type") == "native_racket_service"
  server = (
    SIDES.index(serve["server"])
    if physical_service and serve.get("server") in SIDES
    else None
  )
  if server is not None and terminal in {
    "service_too_high",
    "server_foot_position",
    "service_not_upward",
    "service_missed_or_body_contact",
    "no_racket_contact",
  }:
    return outcome(1 - server, "service_fault")
  if terminal in ("time_limit", "timeout", "viewer_closed", ""):
    return outcome(None, terminal or "undecided")
  strokes = record.get("strokes") or []
  if not strokes:
    return outcome(None, "unplayed_feed")
  if server is not None and (
    strokes[0].get("all_feet_supported_to_contact") is False
    or serve.get("feet_inside_diagonal_boxes") is False
    or strokes[0].get("whole_shuttle_top_m", 0) >= 1.15
  ):
    return outcome(1 - server, "service_fault")
  last = strokes[-1]
  if last.get("side") not in SIDES:
    return outcome(None, "unattributed_fault")
  hitter = SIDES.index(last["side"])
  if terminal == "fall":
    sides = record.get("fallen_sides") or []
    return (
      outcome(1 - SIDES.index(sides[0]), "fall")
      if len(sides) == 1 and sides[0] in SIDES
      else outcome(None, "unattributed_fault")
    )
  if terminal == "floor":
    point = record.get("terminal_floor_contact_xyz") or last.get("floor_contact_xyz")
    if point is None:
      point = record.get(
        "terminal_shuttle_xyz", record.get("terminal_shuttle_position")
      )
    if point is None or len(point) < 2:
      return outcome(None, "unattributed_fault")
    crossed = any(c["time"] >= last["time"] for c in record.get("crossings", []))
    winner = floor_winner(
      hitter,
      point[:2],
      crossed,
      service=server is not None and len(strokes) == 1,
      server_score=serve.get("server_score", 0),
    )
    return outcome(winner, "landed_in" if winner == hitter else "out_or_short")
  if terminal == "illegal_contact_or_crossing":
    geoms = record.get("terminal_contact_geoms", record.get("terminal_geoms", []))
    sides = [
      i for i, s in enumerate(SIDES) if any(g and g.startswith(s + "/") for g in geoms)
    ]
    if len(sides) == 1:
      bad = sides[0]
      return outcome(
        1 - bad,
        "illegal_racket" if SIDES[bad] + "/strings" in geoms else "body_contact",
      )
    if not sides and (
      record.get("terminal_failed_crossing")
      or any(
        g and (g == "net" or g.startswith("net_panel_") or g.startswith("post"))
        for g in geoms
      )
    ):
      return outcome(1 - hitter, "failed_crossing")
  return outcome(None, "unattributed_fault")
