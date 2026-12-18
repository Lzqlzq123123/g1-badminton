"""Use the learned wrist placement model to propose strokes in a moving two-G1 rally."""

import numpy as np

from .scene import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT
from .wrist_placement import apply_wrist, cost


def flight_features(paths, info, side):
  sign = 1 - 2 * side
  below = paths[:, :, 2] <= 0.013
  row = np.arange(len(paths))
  k = np.where(below.any(1), below.argmax(1), paths.shape[1] - 1)
  prev = paths[row, np.maximum(k - 1, 0)]
  last = paths[row, k]
  delta = last - prev
  alpha = np.clip((prev[:, 2] - 0.013) / np.maximum(-delta[:, 2], 1e-8), 0, 1)
  floor = sign * (prev[:, :2] + alpha[:, None] * delta[:, :2])
  # Extend a still-airborne last sample for ranking only. The match records
  # an independent full release-to-floor simulation for its reported landings.
  unresolved = ~below.any(1)
  if unresolved.any():
    v = delta[unresolved] / 0.02
    z = last[unresolved, 2] - 0.013
    dt = (v[:, 2] + np.sqrt(v[:, 2] ** 2 + 19.62 * np.maximum(z, 0))) / 9.81
    floor[unresolved] = sign * (
      last[unresolved, :2] + v[:, :2] * dt.clip(0, 0.6)[:, None]
    )
  legal = (
    (info[:, 9] > 0)
    & (info[:, 6] > NET_HEIGHT + 0.013)
    & (floor[:, 0] > 0)
    & (floor[:, 0] <= HALF_LENGTH)
    & (abs(floor[:, 1]) <= HALF_WIDTH)
  )
  return np.column_stack(
    (info[:, 0], legal, floor, info[:, 6] - NET_HEIGHT - 0.013, paths[:, :, 2].max(1))
  )


class LearnedWrist:
  """Mixin for PlacementPlanner. Candidate and executed drives use the same wrist profile."""

  wrist_actions = None
  wrist_side = None

  def start_turn(self, data, side, previous, rng):
    self.wrist_actions = None
    self.wrist_side = None
    super().start_turn(data, side, previous, rng)

  def controls(self, side, basis, params, time_to_hit):
    commands = super().controls(side, basis, params, time_to_hit)
    if self.wrist_actions is not None and self.wrist_side == side:
      apply_wrist(
        commands,
        self.arms[side],
        time_to_hit,
        self.wrist_actions,
        self.model.actuator_ctrlrange,
      )
    return commands

  def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
    self.wrist_actions = None
    basis, params, info, loss = super().repair_contact(
      data, side, basis, flight, params, info, loss, prior
    )
    _, baseinfo = self.predict(data, side, basis, params[None], flight)
    ref = flight_features(self.pool.path, baseinfo, side)[0]
    arm = self.arms[side]
    if self.wrist_reference == "plane":
      # The placement drill samples its observations at this nominal receive plane.
      previous_height = self.predicted_net_height
      _, point, incoming = self.intercept(data, side)
      self.predicted_net_height = previous_height
    else:
      point, incoming = self.selected_incoming
    sign = 1 - 2 * side
    x = np.r_[
      side,
      sign * arm.handed * point[1],
      point[2],
      sign * incoming[0],
      sign * arm.handed * incoming[1],
      incoming[2],
      data.qpos[arm.q] * arm.joint_mirror,
      data.qvel[arm.v] * arm.joint_mirror,
      data.xpos[self.court.pelves[side], 2],
      flight,
      params,
      basis[0] * arm.joint_mirror,
    ]
    target = (
      sign * np.asarray(self.floor_goal)
      if self.floor_goal is not None
      else np.r_[
        min(HALF_LENGTH - 0.3, abs(self.destination[0]) + 1.2),
        sign * self.destination[1],
      ]
    )
    high = self.intent.family in ("lift", "clear")
    pred = self.wrist_policy.values(x, ref, self.wrist_policy.actions)
    rank = np.argsort(cost(pred, target, high))
    # Include gentle versions of model-selected shots when there is little
    # time for the opponent to move, and retain the valid common stroke.
    candidates = self.wrist_policy.actions[rank[:6]]
    actor = getattr(self, "wrist_actor", None)
    proposal = (
      actor.choose(x, ref[None], target, "direct") if actor is not None else None
    )
    if proposal is not None:
      candidates = np.concatenate((proposal[None], candidates))
    scaled = np.concatenate(
      (
        np.zeros((1, 6)),
        0.18 * candidates,
        0.45 * candidates,
        0.80 * candidates,
        candidates,
      )
    )
    self.wrist_actions = scaled
    self.wrist_side = side
    try:
      losses, forecasts = self.predict(
        data, side, basis, np.repeat(params[None], len(scaled), axis=0), flight
      )
      actual = flight_features(self.pool.path, forecasts, side)
      can_return = forecasts[:, 9].astype(bool) & (actual[:, 1] > 0.5)
      quality = (
        losses
        + 0.12 * cost(actual, target, high)
        + 0.8 * np.maximum(forecasts[:, 8] - 0.60, 0) ** 2
      )
      if can_return[0]:
        can_return &= forecasts[:, 8] <= forecasts[0, 8] + 0.16
      best = (
        int(np.argmin(np.where(can_return, quality, np.inf))) if can_return.any() else 0
      )
      verifier = self.lookahead or getattr(self, "placement_verifier", None)
      if best and verifier is not None:
        self.wrist_actions = scaled[best : best + 1]
        _, returned = verifier.test(
          self, data, side, basis, params, flight, forecasts[best]
        )
        best = best if returned else 0
    finally:
      self.wrist_actions = None
    self.wrist_actions = scaled[best : best + 1]
    rec = self.continuations[-1]
    rec.update(
      wrist_action=self.wrist_actions[0].tolist(),
      wrist_floor_target_local=target.tolist(),
      wrist_forecast_before_after=actual[[0, best]].tolist(),
      wrist_candidate_count=len(scaled),
      wrist_changed=bool(best),
      wrist_actor_proposal=proposal.tolist() if proposal is not None else None,
      wrist_actor_selected=bool(
        proposal is not None and best and (best - 1) % len(candidates) == 0
      ),
      physical_forecast=bool(forecasts[best, 9]),
      intercept_cost=float(forecasts[best, 8]),
      next_window_xyz=forecasts[best, 11:14].tolist(),
    )
    return basis, params, forecasts[best], float(losses[best])
