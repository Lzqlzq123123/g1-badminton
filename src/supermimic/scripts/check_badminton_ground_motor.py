"""Compare the Torch ground motor to native FK, then score physical court returns."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.footwork import JOINTS, WEIGHTS
from supermimic.badminton.ground_motor import BatchedGroundStroke
from supermimic.badminton.ground_student import GroundStudent
from supermimic.badminton.match import Match
from supermimic.badminton.scene import NET_HEIGHT, PHYSICS_DT, SIDES
from supermimic.badminton.stroke import StrokePlanner
from supermimic.scripts.train_mobile_badminton import MobilePrior


def trial(court, planner, motor, seed, device, control_period):
  env = Match(court, seed, 2, False)
  data, m = env.data, env.model
  side = SIDES.index(env.serve_state["receiver"])
  name, hand = SIDES[side], court.hands[side]
  h = torch.tensor([hand == "left"], device=device)

  def t(arr):
    return torch.as_tensor(
      np.asarray(arr).copy(), dtype=torch.float32, device=device
    ).reshape(1, -1)

  a = [m.actuator(name + "/" + joint + "_joint").id for joint in JOINTS]
  qidx = m.jnt_qposadr[m.actuator_trnid[a, 0]]
  root, body = m.joint(name + "/floating_base_joint"), court.pelves[side]
  v0 = root.dofadr[0]
  ready = t(court.ready[a])
  arm = planner.arms[side]

  def make_plan(p, v, prior=None):
    nonlocal state
    state = t(data.xpos[body]), t(data.xquat[body]), t(data.qpos[qidx])
    out = planner.outgoing(side, p)
    recv = [(1 - 2 * side) * 2.05, planner.receiver_y(side)]
    return motor.plan(
      *state,
      t(p),
      t(v),
      t(out),
      h,
      root_vel_w=t(data.qvel[v0 : v0 + 3]),
      receiver_xy_w=t(recv),
      hint=prior,
    )

  state = None
  f, p, v = planner.intercept(data, side)
  initial = make_plan(p, v)
  native_pos = data.site_xpos[arm.site]
  native_face = data.site_xmat[arm.site].reshape(3, 3)[:, 2]
  jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
  mujoco.mj_jacSite(m, data, jp, jr, arm.site)
  fk = motor.kinematics(*state, h)
  fkerror = [
    float(abs(val[0].cpu().numpy() - exp).max())
    for val, exp in zip(
      fk,
      (native_pos, native_face, jp[:, arm.v], np.cross(jr[:, arm.v].T, native_face).T),
      strict=True,
    )
  ]
  ctrl = court.ready.copy()
  ctrl[arm.a] = initial.prep[0].cpu().numpy()
  env.prepare(ctrl, max(0, round((f - 0.115) / PHYSICS_DT)))
  f, p, v = planner.intercept(data, side)
  plan = make_plan(p, v, initial.ik)
  q_ik = state[2].clone()
  q_ik[:, slice(15, 22) if hand == "left" else slice(22, 29)] = plan.ik
  ik_position, ik_face, *_ = motor.kinematics(state[0], state[1], q_ik, h)
  wanted_normal = torch.nn.functional.normalize(
    t(planner.outgoing(side, p) - v), dim=-1
  )
  face_error = torch.minimum(
    (ik_face - wanted_normal).norm(dim=-1), (ik_face + wanted_normal).norm(dim=-1)
  )
  times = np.arange(0, round((f + 1.5) / control_period)) * control_period

  def expand_plan(plan, n):
    return type(plan)(*(x.expand(n, -1) if x.ndim == 2 else x.expand(n) for x in plan))

  n = len(times)
  command = (
    motor.upper(
      expand_plan(plan, n),
      ready.expand(n, -1),
      h.expand(n),
      torch.tensor(f - times, dtype=ready.dtype, device=device),
    )
    .cpu()
    .numpy()
  )
  for upper in command:
    if env.reason:
      break
    ctrl = court.ready.copy()
    ctrl[np.asarray(a[-14:])] = upper
    env.prepare(ctrl, round(control_period / PHYSICS_DT))
  return dict(
    seed=seed,
    side=name,
    hand=hand,
    control_period_s=control_period,
    fk_max_abs_errors=fkerror,
    precontact_prediction_xyz=p.tolist(),
    precontact_eta=f,
    position_error_m=(ik_position - t(p)).norm().item(),
    normal_error=face_error.item(),
    params=plan.params.tolist()[0] if torch.isfinite(plan.params).all() else None,
    hits=env.strokes,
    crossings=env.crossings,
    net_cork_clearance_m=(env.crossings[0]["height"] - 0.013 - NET_HEIGHT)
    if env.crossings
    else None,
    reason=env.reason,
    minimum_pelvis_m=env.minimum_height,
  )


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--seeds", nargs="+", type=int, default=[19, 23, 41, 58, 72, 81])
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--student", type=Path, help="Use the distilled ground policy")
  ap.add_argument("--direct", action="store_true", help="Use only the MLP outputs")
  ap.add_argument("--period", type=float, default=0.005)
  ap.add_argument("--output", type=Path)
  args = ap.parse_args()
  torch.set_num_threads(1)
  court = CooperativeCourt(hands=("left", "right"))
  motor = (
    GroundStudent(args.student, args.device)
    if args.student
    else BatchedGroundStroke().to(args.device)
  )
  if args.direct:
    if args.student is None:
      ap.error("--direct requires --student")
    motor.plan = motor.direct
  model = MobilePrior.load(WEIGHTS.parent / "g1_moving_aligned.npz")
  with torch.inference_mode(), StrokePlanner(court, workers=1) as planner:
    features = np.random.default_rng(855).normal(size=(20, 21)).astype(np.float32)
    em = max(
      abs(
        np.stack([model.predict(row) for row in features])
        - motor.predict(torch.tensor(features, device=args.device)).cpu().numpy()
      ).flat
    )
    scores = [
      trial(court, planner, motor, s, args.device, args.period) for s in args.seeds
    ]
  result = dict(
    weight=str(args.student or "g1_moving_aligned.npz"),
    controller="mlp"
    if args.direct
    else "student_analytic"
    if args.student
    else "teacher",
    rbf_max_abs_error=float(em),
    trials=scores,
    hits=sum(bool(s["hits"]) for s in scores),
    returns=sum(bool(s["crossings"]) for s in scores),
  )
  print(json.dumps(result, indent=2, allow_nan=False))
  if args.output:
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
