"""Check batched HOMIE parity, arm/leg references and physical high-ball contact."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.footwork import JOINTS, WEIGHTS, G1Footwork
from supermimic.badminton.jump import JumpPrimitive
from supermimic.badminton.jump_smash import JumpSmashPlanner
from supermimic.badminton.power_motor import BatchedG1Motor, joint_order_indices
from supermimic.badminton.scene import NET_HEIGHT, SIDES


def policy_check(motor, device):
  import onnxruntime as ort

  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  opts.inter_op_num_threads = 1
  generator = np.random.default_rng(85511)
  x = generator.normal(size=(16, 6, 86)).astype(np.float32)
  report = {}
  for name, network in (("stand", motor.stand), ("walk", motor.walk)):
    session = ort.InferenceSession(
      str(WEIGHTS / (name + ".onnx")), opts, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    expected = np.stack(
      [session.run(None, {input_name: r.reshape(1, -1)})[0][0] for r in x]
    )
    actual = network(torch.tensor(x, device=device)).detach().cpu().numpy()
    report[name + "_max_action_error"] = float(np.max(np.abs(actual - expected)))
  return report


def gait_check(motor, court):
  data = court.new_data()
  model = court.model
  walkers = [G1Footwork(model, s) for s in SIDES]
  h, p = motor.initial_state(2)
  err = cmd_err = 0.0
  actions = []
  for i in range(18):
    roots = data.xpos[court.pelves, :2]
    yaws = [np.arctan2(data.xmat[b, 3], data.xmat[b, 0]) for b in court.pelves]
    goals = roots + np.array([[0.14, 0.22], [-0.21, 0.18]]) * (i % 4 != 0)
    headings = np.array([0.0, np.pi])
    command = np.array(
      [w.command_to(data, goals[k], headings[k]) for k, w in enumerate(walkers)]
    )
    canonical_command = motor.command_to(
      *[torch.tensor(a, dtype=torch.float32) for a in (roots, yaws, goals, headings)]
    )
    cmd_err = max(
      cmd_err, float(abs(command - canonical_command.detach().numpy()).max())
    )

    def tensor(v):
      return torch.from_numpy(np.asarray(v).astype(np.float32))

    q = tensor([data.qpos[w.q] for w in walkers])
    dq = tensor([data.qvel[w.dq] for w in walkers])
    omega = tensor([data.qvel[w.angular : w.angular + 3] for w in walkers])
    gravity = tensor([-data.xmat[w.pelvis].reshape(3, 3)[2] for w in walkers])
    refs, h, p = motor.gait_step(q, dq, omega, gravity, tensor(command), h, p)
    native = np.stack(
      [w.apply(data, command[k], data.ctrl).copy() for k, w in enumerate(walkers)]
    )
    err = max(err, float(abs(refs.detach().numpy() - native).max()))
    actions.append(refs.numpy())
    mujoco.mj_step(model, data, nstep=40)
  return dict(
    command_max_error=cmd_err,
    native_history_max_error=float(
      np.abs(h.numpy() - np.stack([w.history for w in walkers])).max()
    ),
    native_gait_target_max_error_rad=err,
    physics_frames=18 * 40,
  )


def physical_check(motor, side):
  court = CooperativeCourt(hands=("left", "right"))
  model = court.model
  data = court.new_data()
  dt = model.opt.timestep
  hand = torch.tensor([side == 0])
  native = JumpPrimitive(court, side)
  all_a = np.array([model.actuator(f"{SIDES[side]}/{j}_joint").id for j in JOINTS])
  assert joint_order_indices([model.actuator(i).name for i in all_a]) == list(range(29))
  ready = motor.ready_targets(hand)
  stance_error = float(abs(ready[0].numpy() - court.ready[all_a]).max())
  times = np.arange(round(2.7 / dt)) * dt
  t = torch.from_numpy(times.copy()).float()
  lower = motor.jump_targets(ready, t).numpy()
  upper = motor.swing_targets(ready, hand, t).numpy()
  # Compare the six actual native takeoff/landing servos for the entire active phase.
  native_commands = native.controls(court.ready, times)
  select = times <= native.duration
  leg_a = all_a[[0, 3, 4, 6, 9, 10]]
  leg_error = float(
    abs(lower[select][:, [0, 3, 4, 6, 9, 10]] - native_commands[select][:, leg_a]).max()
  )
  mujoco.mj_step(model, data, nstep=1000)
  jump_plan = JumpSmashPlanner(court, side, 1)
  bq, bv = jump_plan.bq, jump_plan.bv
  position = np.array([0.65, 0.34, 2.18]) * jump_plan.frame
  velocity = np.array([-6.2, 0.07, 3.0]) * jump_plan.frame
  data.qpos[bq : bq + 3] = position
  mujoco.mju_quatZ2Vec(data.qpos[bq + 3 : bq + 7], -velocity / np.linalg.norm(velocity))
  data.qvel[bv : bv + 6] = np.r_[velocity, [0, 0, 0]]
  mujoco.mj_forward(model, data)
  arm_error = None
  if side == 0:
    jump_plan.aim(data)
    par = np.array(
      [
        0.12603143,
        -0.12091378,
        -0.06970784,
        0.05218599,
        0.03176385,
        0.8429863,
        0.00399688,
      ]
    )
    check = jump_plan.candidates(par[None])[0][:, jump_plan.arm.a]
    arm_error = float(abs(check - upper[: len(check), :7]).max())
  contact_sensor = jump_plan.touch
  jump_plan.close()
  cork = model.geom("shuttle/cork").id
  floor = model.sensor("floor_contact").adr[0]
  takeoff = landing = touch = cross = landed = out = None
  peak = 0.0
  last = False
  for i in range(len(times)):
    data.ctrl[all_a[:15]] = lower[i]
    data.ctrl[all_a[15:]] = upper[i]
    before = data.qpos[bq : bq + 3].copy()
    mujoco.mj_step(model, data)
    soles = native.sole_clearance(data)
    grounded = native.feet_on_floor(data)
    peak = max(peak, float(soles.min()))
    if takeoff is None and not grounded.any() and soles.min() > 0.01:
      takeoff = float(times[i])
    if takeoff is not None and landing is None and grounded.any():
      landing = float(times[i])
    hit = bool(data.sensordata[contact_sensor])
    if hit and touch is None:
      touch = dict(
        t=float(times[i]),
        position_m=data.qpos[bq : bq + 3].tolist(),
        foot_contacts=grounded.tolist(),
        foot_clearance_m=soles.tolist(),
      )
    if last and not hit and out is None:
      out = data.qvel[bv : bv + 3].copy()
    p = data.qpos[bq : bq + 3]
    if (
      touch
      and cross is None
      and before[0] * jump_plan.frame[0] < 0 <= p[0] * jump_plan.frame[0]
    ):
      frac = -before[0] / (p[0] - before[0])
      cross = before + frac * (p - before)
    if touch and landed is None and data.sensordata[floor] > 0:
      landed = p.copy()
    last = hit
  return dict(
    side=SIDES[side],
    native_ready_error_rad=stance_error,
    native_jump_max_error_rad=leg_error,
    native_left_arm_max_error_rad=arm_error,
    true_takeoff_s=takeoff,
    true_landing_s=landing,
    peak_bilateral_clearance_m=peak,
    racket_contact=touch,
    outgoing_velocity_mps=None if out is None else out.tolist(),
    net_crossing_xyz_m=None if cross is None else cross.tolist(),
    cork_bottom_margin_m=None
    if cross is None
    else float(cross[2] - model.geom_size[cork, 0] - NET_HEIGHT),
    opposing_floor_xyz_m=None if landed is None else landed.tolist(),
    final_both_feet_supported=bool(native.feet_on_floor(data).all()),
    final_pelvis_height_m=float(data.xpos[native.pelvis, 2]),
    final_upright_cos=float(data.xmat[native.pelvis, 8]),
  )


def gradient_check(motor):
  ready = motor.ready_targets(torch.tensor([True, False]))
  z = torch.zeros(2, 3)
  hist, prev = motor.initial_state(2)
  residual = torch.zeros(2, 29, requires_grad=True)
  ctrl, _, _ = motor(
    ready,
    torch.zeros_like(ready),
    z,
    z,
    torch.tensor([[0.5, 0.2, 0], [0.0, 0.0, 0]]),
    ready,
    torch.tensor([True, False]),
    torch.tensor([0.65, -1.0]),
    torch.tensor([0.65, -1.0]),
    residual,
    hist,
    prev,
  )
  ctrl.sum().backward()
  return dict(
    nonzero_residual_gradients_per_player=(residual.grad.abs() > 0).sum(1).tolist(),
    max_abs_residual_gradient=float(residual.grad.abs().max()),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--gpu-parity", action="store_true")
  a = p.parse_args()
  torch.set_num_threads(1)
  motor = BatchedG1Motor()
  r = dict(
    cpu_onnx=policy_check(motor, "cpu"),
    native_18_updates=gait_check(motor, CooperativeCourt(hands=("left", "right"))),
    gradient=gradient_check(motor),
    native_physics=[physical_check(motor, i) for i in (0, 1)],
  )
  if a.gpu_parity:
    r["cuda_onnx"] = policy_check(motor.to("cuda"), "cuda")
  a.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
  print(json.dumps(r, allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
