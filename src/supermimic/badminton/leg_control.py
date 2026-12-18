"""Command-conditioned ground strides for both free-base G1 players."""

import json
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np

from .footwork import DEFAULT_ANGLES

DEFAULT_WEIGHTS = (
  Path(__file__).resolve().parents[4] / "checkpoints/g1_leg_stride_v2/policy.json"
)


@dataclass(frozen=True)
class StrideWeights:
  crouch: float = 0.0
  swing_flex: float = 0.045
  hip_separation: float = 0.085
  side_reach: float = 0.018
  lower_height: float = 0.035
  speed_boost: float = 0.27
  knee_contrast: float = 0.0
  legacy_flex: bool = False

  def __post_init__(self):
    # NumPy scalar promotion differs for weak Python scalars. Optimizer samples
    # and JSON-deployed gains must make bit-identical 50 Hz motor targets.
    for item in fields(self):
      if item.name != "legacy_flex":
        object.__setattr__(self, item.name, float(getattr(self, item.name)))

  @classmethod
  def load(cls, path):
    saved = json.loads(Path(path).read_text())["weights"]
    # Early policies had motor residuals only; adding the newer locomotion
    # input gains would silently change the behavior of those four gains.
    legacy = not any(
      k in saved for k in ("lower_height", "speed_boost", "knee_contrast")
    )
    return cls(
      **{"lower_height": 0.0, "speed_boost": 0.0, "legacy_flex": legacy, **saved}
    )


def residual(history, strength, weights):
  """Use the same 50 Hz measurements as the original stand/walk network."""
  obs = history[-1]
  forward, left = 0.5 * obs[:2]
  speed = np.hypot(forward, left)
  if speed < 0.06 or strength == 0:
    return None
  # Taper near the ready position and when the pelvis is tilted off vertical.
  movement = np.clip((speed - 0.06) / 0.65, 0, 1)
  upright = np.clip((-obs[12] - 0.79) / 0.15, 0, 1)
  gain = float(strength * movement * upright)
  if gain == 0:
    return None
  pose = (obs[13:25] + DEFAULT_ANGLES[:12]).reshape(2, 6)
  velocity = (obs[42:54] * 20).reshape(2, 6)
  # Knee flexion and its rate identify the leading swing limb. Mirror using
  # anatomical left/right joint indices rather than the racket hand.
  progression = pose[:, 3] + 0.07 * velocity[:, 3]
  swing = np.tanh(3.2 * (progression - progression[::-1]))
  fraction = (1.0 + swing) * 0.5
  bend = weights.crouch + weights.swing_flex * fraction
  if not weights.legacy_flex:
    bend *= np.clip((1.05 - pose[:, 3]) / 0.33, 0.0, 1.0)
  if weights.knee_contrast:
    # Retract the rising foot while extending the opposite support leg.
    # A knee near the extension limit cannot request further extension.
    phase_bend = weights.knee_contrast * swing
    bend += np.clip(
      phase_bend, -np.maximum(0, pose[:, 3] - 0.24), np.maximum(0, 1.15 - pose[:, 3])
    )
  delta = np.zeros((2, 6))
  delta[:, 3] = bend
  delta[:, 0] = -0.52 * bend
  delta[:, 4] = -0.48 * bend
  # Increase the native inter-hip stride phase while retaining sole pitch.
  separation = np.clip(pose[:, 0] - pose[::-1, 0], -0.7, 0.7)
  reach = weights.hip_separation * separation * min(1.0, abs(forward) / 0.45)
  delta[:, 0] += reach
  delta[:, 4] -= 0.38 * reach
  lateral = weights.side_reach * np.clip(left / 0.65, -1, 1) * fraction
  delta[:, 1] = lateral
  delta[:, 5] = -0.8 * lateral
  return gain * delta.ravel()


def swing_leg_weight(clearance):
  """Smoothly transfer extra joint motion from the loaded to the lifted foot."""
  u = np.clip((np.asarray(clearance) - 0.003) / (0.038 - 0.003), 0.0, 1.0)
  return u * u * (3 - 2 * u)


class GroundStrideCourt:
  """Apply motor targets after the court's planted-stance and gait mixing."""

  def drive(self, data, ctrl):
    weights, strength = self.leg_control
    settle = getattr(self, "settling", False)
    jump = getattr(self, "jump_side", None)
    gate = getattr(self, "leg_gain", None)
    protect = getattr(self, "protect_support", False)
    gains = []
    for side, walker in enumerate(self.walkers):
      gain = (
        0.0
        if settle or jump == side
        else (float(np.clip(gate(data, side), 0, 1)) if gate else 1.0)
      )
      walker.measure_soles = bool(protect)
      walker.stride_input = (strength * gain, weights.lower_height, weights.speed_boost)
      gains.append(gain)
    super().drive(data, ctrl)
    if settle:
      return
    for side, walker in enumerate(self.walkers):
      if getattr(self, "jump_side", None) == side:
        continue
      # action is replaced at every ONNX update. This cache contains no
      # temporal state. Preview history restoration changes the action object.
      # Recomputing from a restored observation gives the identical result.
      key = getattr(walker, "_stride_cache", None)
      if (
        key is None
        or key[0] is not walker.action
        or key[1] != self.leg_control
        or key[2] != protect
      ):
        delta = residual(walker.history, strength, weights)
        if protect and delta is not None:
          clearance = walker.last_sole_clearance
          if clearance is None:
            # Enabling during a held tick waits for a real 50 Hz measurement.
            delta = None
          else:
            delta = (delta.reshape(2, 6) * swing_leg_weight(clearance)[:, None]).ravel()
        walker._stride_cache = (walker.action, self.leg_control, protect, delta)
      else:
        delta = key[3]
      if delta is not None:
        gain = gains[side]
        if gain == 0:
          continue
        actuators = walker.actuators[:12]
        native = ctrl[actuators]
        target = np.clip(
          native + gain * delta, *self.model.actuator_ctrlrange[actuators].T
        )
        ctrl[actuators] = np.where(delta == 0, native, target) if protect else target


@lru_cache(maxsize=None)
def _court_type(base):
  return type("Striding" + base.__name__, (GroundStrideCourt, base), {})


def install_leg_control(court, strength=1.0, weights=None):
  """Enable on one court. Shallow-copied planning courts use their own walkers."""
  if not np.isfinite(strength) or not 0 <= strength <= 1.5:
    raise ValueError("stride strength must be in [0, 1.5]")
  if not strength and not isinstance(court, GroundStrideCourt):
    return None
  if weights is None:
    weights = (
      StrideWeights.load(DEFAULT_WEIGHTS)
      if DEFAULT_WEIGHTS.exists()
      else StrideWeights()
    )
  elif not isinstance(weights, StrideWeights):
    weights = StrideWeights.load(weights)
  if not isinstance(court, GroundStrideCourt):
    court.__class__ = _court_type(type(court))
  court.leg_control = (weights, float(strength))
  return {"strength": float(strength), "weights": asdict(weights)}
