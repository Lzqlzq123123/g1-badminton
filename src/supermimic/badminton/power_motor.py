"""Differentiable batched G1 joint references, in the named HOMIE joint order."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .footwork import DEFAULT_ANGLES, JOINTS, KD, KP, WEIGHTS

# Native CooperativeCourt gravity-compensated rally stance, one row per racket hand.
# These are reference motor angles, including the position servo's gravity bias.
_READY_LEFT = [
  -0.306896494,
  0.000683541,
  -0.000373267,
  0.656629997,
  -0.350705457,
  0.001408028,
  -0.306896494,
  0.001805299,
  -0.000944357,
  0.656629997,
  -0.350705457,
  0.001408028,
  0.0,
  -0.007358356,
  -0.029018111,
  -1.460326197,
  0.215103578,
  0.004213858,
  0.883627256,
  -0.002769235,
  -0.008940861,
  0.001952723,
  0.199205388,
  -0.212813533,
  -0.002616546,
  0.893150985,
  5.3294e-05,
  -0.005575428,
  -0.001119869,
]
_READY_RIGHT = [
  -0.306896494,
  -0.001842459,
  0.00096403,
  0.656629997,
  -0.350705457,
  -0.001450074,
  -0.306896494,
  -0.000720701,
  0.00039294,
  0.656629997,
  -0.350705457,
  -0.001450074,
  0.0,
  0.007574035,
  -0.029018111,
  0.199205388,
  0.212813533,
  0.002616546,
  0.893150985,
  -5.3294e-05,
  -0.005575428,
  0.001119869,
  -1.460326197,
  -0.215103578,
  -0.004213858,
  0.883627256,
  0.002769235,
  -0.008940861,
  -0.001952723,
]

# Left-arm IK and inverse-velocity reference from the successful seed-0 high feed
# of JumpSmashPlanner. These parameterize the motor stroke, not the shuttle flight.
_SWING = {
  "warm": [
    -1.0176335841,
    0.1669192198,
    0.362897367,
    0.666014293,
    -0.1737121509,
    -0.5730194633,
    0.0548364736,
  ],
  "impact": [
    -1.8411849259,
    0.2994290049,
    0.386227712,
    1.3725364528,
    -0.1918380213,
    0.4402135461,
    0.0594890228,
  ],
  "drive": [
    -10.3764474963,
    3.83793988,
    -0.0202974405,
    6.0341068064,
    -0.2784144838,
    12.6447945,
    -0.1055692858,
  ],
  "lead": [
    0.0306635467,
    0.0306635467,
    0.0306635467,
    0.0306635467,
    0.02743438,
    0.02743438,
    0.02743438,
  ],
  "low": [-3.1692, -1.6682, -2.698, -1.1272, -2.05222, -1.69443, -1.69443],
  "high": [2.7504, 2.3315, 2.698, 2.1744, 2.05222, 1.69443, 1.69443],
}
_DURATION = 1.21


def joint_order_indices(joint_names):
  """Indices to gather canonical JOINTS from simulator order: q[:,indices]."""
  names = [s.rsplit("/", 1)[-1].removesuffix("_joint") for s in joint_names]
  if len(names) != len(set(names)) or not set(JOINTS).issubset(names):
    raise ValueError("Expected one occurrence of each named G1 joint for one player")
  return [names.index(name) for name in JOINTS]


def _load_policy(path):
  """Load published graph initializers once on CPU; forward uses ordinary Torch ops."""
  import onnx
  from onnx import numpy_helper

  graph = onnx.load(str(path)).graph
  weights = {
    v.name: torch.from_numpy(numpy_helper.to_array(v).copy()) for v in graph.initializer
  }

  def layers(prefix, count):
    ops = []
    for layer in range(count):
      name = f"{prefix}.{2 * layer}"
      w, b = weights[name + ".weight"], weights[name + ".bias"]
      op = nn.Linear(w.shape[1], w.shape[0])
      op.weight = nn.Parameter(w, requires_grad=False)
      op.bias = nn.Parameter(b, requires_grad=False)
      ops.append(op)
      if layer + 1 < count:
        ops.append(nn.ELU())
    return nn.Sequential(*ops)

  return layers("estimator", 3), layers("actor", 4)


class HomiePolicy(nn.Module):
  def __init__(self, path):
    super().__init__()
    self.estimator, self.actor = _load_policy(path)

  def forward(self, history):
    # Source graph concatenates latest frame, estimated base velocity and unit latent.
    hidden = self.estimator(history.flatten(1))
    inputs = torch.cat(
      (
        history[:, -1],
        hidden[:, :3],
        F.normalize(hidden[:, 3:], p=2, dim=1, eps=1e-12),
      ),
      dim=1,
    )
    return self.actor(inputs)


def _ease(t):
  t = t.clamp(0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


class BatchedG1Motor(nn.Module):
  """A 50 Hz stateless step for N players. q,dq,ready,residual are [N,29].

  Use the simulator's own measured pelvis-local angular velocity and gravity.
  Two history tensors belong to each player, and must be cleared on its reset.
  Residual inputs are unconstrained policy logits. Output is absolute radians.
  """

  def __init__(self, weights_dir=WEIGHTS):
    super().__init__()
    self.stand = HomiePolicy(Path(weights_dir) / "stand.onnx")
    self.walk = HomiePolicy(Path(weights_dir) / "walk.onnx")

    def buffer(name, values):
      self.register_buffer(name, torch.as_tensor(values, dtype=torch.float32))

    buffer("default_angles", DEFAULT_ANGLES)
    buffer("ready_by_hand", [_READY_RIGHT, _READY_LEFT])
    buffer("mirror", [1, -1, -1, 1, -1, 1, -1])
    for name, v in _SWING.items():
      buffer("swing_" + name, v)
    buffer("jump_times", [0, 0.34, 0.40, 0.4757, 0.4947, 0.5747, 0.90, _DURATION])
    buffer("jump_knee", [0, 0.6509, 0.6509, -0.4578, -0.4578, 0.53, 0.53, 0])
    buffer("jump_axes", [-0.6576, 0, 0, 1, -0.2876, 0] * 2 + [0] * 3)
    arm_k = [105.0] * 4 + [32.0] * 3
    arm_d = [2.8] * 4 + [0.75] * 3
    buffer("gait_k", list(KP) + arm_k * 2)
    buffer("gait_d", list(KD) + arm_d * 2)
    buffer("jump_k", [640.0] * 12 + [245.0] * 3 + arm_k * 2)
    buffer("jump_d", [24.0] * 12 + [10.5] * 3 + arm_d * 2)
    buffer(
      "native_limits",
      [88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2,
    )
    buffer(
      "residual_scale",
      [0.23, 0.15, 0.16, 0.32, 0.17, 0.12] * 2
      + [0.26, 0.13, 0.16]
      + [0.65, 0.45, 0.45, 0.52, 0.38, 0.57, 0.38] * 2,
    )

  def initial_state(self, num_players):
    return self.default_angles.new_zeros(
      num_players, 6, 86
    ), self.default_angles.new_zeros(num_players, 15)

  def ready_targets(self, left_hand):
    return self.ready_by_hand[left_hand.reshape(-1).long()]

  @staticmethod
  def command_to(root_xy, yaw, goal_xy, heading, speed=1.0, lateral_speed=0.80):
    """World xy and heading in radians -> body-forward/left m/s, body yaw rad/s."""
    yaw = yaw.reshape(-1)
    delta = goal_xy - root_xy
    c, s = yaw.cos(), yaw.sin()
    local = torch.stack(
      (c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]), dim=1
    )
    fwd, left = 2 * local[:, 0], 2.6 * local[:, 1]
    speed = torch.as_tensor(speed, device=yaw.device, dtype=yaw.dtype).reshape(-1)
    lateral_speed = torch.as_tensor(
      lateral_speed, device=yaw.device, dtype=yaw.dtype
    ).reshape(-1)
    scale = torch.sqrt(
      (fwd / speed.clamp_min(1e-6)).square()
      + (left / lateral_speed.clamp_min(1e-6)).square()
    ).clamp_min(1.0)
    err = torch.as_tensor(heading, device=yaw.device, dtype=yaw.dtype).reshape(-1) - yaw
    turn = (2.5 * torch.atan2(err.sin(), err.cos())).clamp(-0.95, 0.95)
    cmd = torch.stack((fwd / scale, left / scale, turn), dim=1)
    quiet = (local.norm(dim=1) < 0.055) & (turn.abs() < 0.12)
    return torch.where(quiet[:, None], torch.zeros_like(cmd), cmd)

  def gait_step(
    self,
    q,
    dq,
    omega_b,
    gravity_b,
    command,
    history,
    previous_action,
    height=0.74,
    torso_rpy=None,
  ):
    """Equivalent to one active 20 ms native G1Footwork.apply update."""
    if torso_rpy is None:
      torso_rpy = torch.zeros_like(omega_b)
    h = (
      torch.as_tensor(height, device=q.device, dtype=q.dtype)
      .reshape(-1, 1)
      .expand(q.shape[0], 1)
    )
    obs = torch.cat(
      (
        2 * command[:, :2],
        0.5 * command[:, 2:3],
        h,
        torso_rpy,
        0.5 * omega_b,
        gravity_b,
        q - self.default_angles,
        0.05 * dq,
        previous_action,
      ),
      dim=1,
    )
    history = torch.cat((history[:, 1:], obs[:, None]), dim=1)
    action = torch.where(
      command.norm(dim=1, keepdim=True) >= 0.05, self.walk(history), self.stand(history)
    )
    return self.default_angles[:15] + 0.25 * action, history, action

  def jump_targets(self, ready, elapsed):
    """Native 5 ms sample-and-hold squat/extension/tuck/landing schedule."""
    t = elapsed.reshape(-1)
    # Snap to the native tick. Float32 clocks can be within 2e-5 ticks of an integer.
    tick = (t / 0.005 + 2e-5).floor() * 0.005
    i = torch.bucketize(tick.contiguous(), self.jump_times).clamp(
      1, len(self.jump_times) - 1
    )
    u = (
      (tick - self.jump_times[i - 1]) / (self.jump_times[i] - self.jump_times[i - 1])
    ).clamp(0.0, 1.0)
    knee = torch.lerp(self.jump_knee[i - 1], self.jump_knee[i], u)
    return ready[:, :15] + knee[:, None] * self.jump_axes

  def swing_targets(self, ready, left_hand, elapsed):
    """Mirrored, joint-space overhead reference; free forehand corrections use residuals."""
    t = elapsed.reshape(-1, 1)
    left = left_hand.reshape(-1, 1).bool()
    arm = torch.where(left, ready[:, 15:22], ready[:, 22:])
    sign = torch.where(left, torch.ones_like(self.mirror), self.mirror)
    # All seven axes are mirrored in anatomical joint coordinates before placing
    # the result on the noncanonical side. The offhand retains its own ready pose.
    canon = arm * sign
    warm = torch.lerp(canon, self.swing_warm, _ease((t - 0.03) / 0.25))
    motion = (
      self.swing_impact
      + (t - 0.648 + self.swing_lead).clamp(-0.115, 0.08) * self.swing_drive
    )
    motion = motion.clamp(self.swing_low, self.swing_high)
    hit = torch.lerp(warm, motion, ((t - 0.38) / 0.13).clamp(0.0, 1.0))
    hit = torch.lerp(hit, canon, _ease((t - 0.712) / 0.35)) * sign
    return torch.cat(
      (torch.where(left, hit, ready[:, 15:22]), torch.where(left, ready[:, 22:], hit)),
      dim=1,
    )

  def forward(
    self,
    q,
    dq,
    omega_b,
    gravity_b,
    command,
    ready,
    left_hand,
    jump_t,
    swing_t,
    residual,
    history,
    previous_action,
    height=0.74,
    torso_rpy=None,
  ):
    lower, history, action = self.gait_step(
      q, dq, omega_b, gravity_b, command, history, previous_action, height, torso_rpy
    )
    active = ((jump_t >= 0) & (jump_t <= _DURATION)).reshape(-1, 1)
    lower = torch.where(active, self.jump_targets(ready, jump_t), lower)
    upper = self.swing_targets(ready, left_hand, swing_t)
    reference = torch.cat((lower, upper), dim=1)
    return reference + residual.tanh() * self.residual_scale, history, action

  def torques(self, q, dq, targets, jump_t, torque_limit=None):
    """Torque in Nm in canonical order. Use with direct effort control."""
    active = ((jump_t >= 0) & (jump_t <= _DURATION)).reshape(-1, 1)
    k = torch.where(active, self.jump_k, self.gait_k)
    d = torch.where(active, self.jump_d, self.gait_d)
    bound = (
      self.native_limits
      if torque_limit is None
      else torch.minimum(
        self.native_limits,
        torch.as_tensor(torque_limit, device=q.device, dtype=q.dtype),
      )
    )
    return (k * (targets - q) - d * dq).clamp(-bound, bound)

  def equivalent_position_targets(
    self, q, dq, targets, jump_t, sim_k, sim_d, torque_limit=None
  ):
    """Position drive that realizes our limited torque under a fixed-gain servo.

    Recompute at the physics timestep when the simulator cannot change per-row
    gains. sim_k must be positive and follow the same named joint order.
    """
    torque = self.torques(q, dq, targets, jump_t, torque_limit)
    return q + (torque + sim_d * dq) / sim_k
