"""Check the training reward sensor against native MuJoCo trajectories."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.curved_net import curved_model
from supermimic.badminton.jump import JumpPrimitive
from supermimic.badminton.jump_smash import JumpSmashPlanner
from supermimic.badminton.power_task import _COURT_SIZE, EVENTS, FIELDS, _measure
from supermimic.badminton.scene import (
  HALF_LENGTH,
  HALF_WIDTH,
  NET_HALF_WIDTH,
  NET_HEIGHT,
  POST_HEIGHT,
  SIDES,
)


class NativeMeasures:
  """Read actual CPU contacts/geom geometry into the GPU task's identical kernel."""

  def __init__(self, court, planner, position):
    m = court.model
    self.model = m
    self.feet = [JumpPrimitive(court, i) for i in range(2)]
    indices = []
    shapes = []
    for i, (side, jump) in enumerate(zip(SIDES, self.feet, strict=True)):
      j = m.joint(side + "/floating_base_joint")
      feet = jump.feet.ravel()
      indices.append(
        [
          int(j.qposadr[0]),
          int(j.dofadr[0]),
          m.site(side + "/sweet_spot").id,
          int(m.sensor(side + "_contact").adr[0]),
          m.nsensordata + 2 * i,
          m.nsensordata + 2 * i + 1,
          *feet.tolist(),
          -1 if court.hands[i] == "left" else 1,
          0,
        ]
      )
      shapes.append(m.geom_size[feet, :2])
    self.values = np.zeros((1, 2, len(FIELDS)), np.float32)
    shared = np.zeros((1, _COURT_SIZE), np.float32)
    shared[0, 0], shared[0, 6], shared[0, 9] = planner.side, 1, -1
    shared[0, 3:6] = position
    self.raw = [
      np.zeros((1, *size), np.float32)
      for size in (
        (m.nq,),
        (m.nv,),
        (m.nsensordata + 4,),
        (m.ngeom, 3),
        (m.ngeom, 3, 3),
        (m.nsite, 3),
      )
    ]
    self.args = [
      wp.array(a, dtype=t, device="cpu", copy=False)
      for a, t in zip(
        self.raw, (float, float, float, wp.vec3, wp.mat33, wp.vec3), strict=True
      )
    ] + [
      wp.array(np.asarray(indices, np.int32), dtype=int, device="cpu"),
      wp.array(np.asarray(shapes, np.float32), dtype=wp.vec2, device="cpu"),
      int(planner.bq),
      int(planner.bv),
      *[int(m.sensor(k + "_contact").adr[0]) for k in ("any", "net", "floor")],
      2,
      0,
      m.opt.timestep,
      NET_HEIGHT,
      POST_HEIGHT - NET_HEIGHT if curved_model(m) else 0.0,
      NET_HALF_WIDTH if curved_model(m) else HALF_WIDTH,
      HALF_WIDTH,
      HALF_LENGTH,
      wp.array(shared, dtype=float, device="cpu", copy=False),
      wp.array(self.values, dtype=float, device="cpu", copy=False),
    ]

  def step(self, data):
    qp, qv, signals, pos, rot, sites = self.raw
    qp[0], qv[0], pos[0], sites[0] = (
      data.qpos,
      data.qvel,
      data.geom_xpos,
      data.site_xpos,
    )
    rot[0] = data.geom_xmat.reshape(-1, 3, 3)
    n = self.model.nsensordata
    signals[0, :n] = data.sensordata
    for i, jump in enumerate(self.feet):
      signals[0, n + 2 * i : n + 2 * i + 2] = jump.feet_on_floor(data)
    wp.launch(_measure, dim=1, inputs=self.args, device="cpu")


def check(court, example):
  side = SIDES.index(example["side"])
  planner = JumpSmashPlanner(court, side, workers=1)
  try:
    data = court.new_data()
    m = court.model
    dt = m.opt.timestep
    mujoco.mj_step(m, data, nstep=1000)
    position = np.array(example["initial_ball"]["position"])
    velocity = np.array(example["initial_ball"]["velocity"])
    bq, bv = planner.bq, planner.bv
    data.qpos[bq : bq + 3] = position
    mujoco.mju_quatZ2Vec(
      data.qpos[bq + 3 : bq + 7], -velocity / np.linalg.norm(velocity)
    )
    data.qvel[bv : bv + 6] = np.r_[velocity, np.zeros(3)]
    mujoco.mj_forward(m, data)
    planner.aim(data)
    params = np.array([example["planning"]["selected_residual_params"]])
    drives = planner.candidates(params)[0]
    measure = NativeMeasures(court, planner, position)
    for i in range(round(2.7 / dt)):
      data.ctrl[:] = (
        drives[i] if i < len(drives) else planner.jump.controls(court.ready, i * dt)
      )
      mujoco.mj_step(m, data)
      measure.step(data)
    keys = (
      *EVENTS,
      "fallen",
      "peak_air_s",
      "max_clearance",
      "hit_clearance",
      "release_speed",
      "release_vz",
      "net_height",
      "net_speed",
      "net_vz",
    )
    metrics = {k: float(measure.values[0, side, FIELDS.index(k)]) for k in keys}
    return dict(seed=example["seed"], side=example["side"], metrics=metrics)
  finally:
    planner.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--inputs",
    type=Path,
    default=Path("../rally_results/jump_smash_heldout_4feeds.json"),
  )
  parser.add_argument(
    "--out",
    type=Path,
    default=Path("../rally_results/power_task_native_measurements.json"),
  )
  args = parser.parse_args()
  court = CooperativeCourt(hands=("left", "right"))
  trials = [
    check(court, trial) for trial in json.loads(args.inputs.read_text())["trials"]
  ]
  args.out.write_text(
    json.dumps(
      {
        "method": "Four previously fixed motor-parameter vectors rerun in native MuJoCo on their original independent feeds. The training kernel measures the physical state and actual bilateral sole/racket contacts every 0.5 ms.",
        "trials": trials,
      },
      indent=2,
    )
    + "\n"
  )
  print(
    [(t["side"], t["seed"], t["metrics"]["complete_smash_recoveries"]) for t in trials]
  )


if __name__ == "__main__":
  main()
