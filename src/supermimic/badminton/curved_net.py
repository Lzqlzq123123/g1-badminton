"""Optional rigid net with the centre and post heights of BWF Law 1.10."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import mujoco

from .scene import NET_DEPTH, NET_HALF_WIDTH, NET_HEIGHT, POST_HEIGHT

PANELS = 8
BODY = "regulation_net"
ENV = "SUPERMIMIC_BADMINTON_NET"
_selected = ContextVar("badminton_net_profile", default=None)


def curved_model(model):
  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BODY) >= 0


def net_top(y, curved):
  """Height of the eight physical secants; works with scalars, NumPy and Torch."""
  if not curved:
    return NET_HEIGHT
  u = abs(y) * (PANELS / 2 / NET_HALF_WIDTH)
  cell = u // 1
  return NET_HEIGHT + (POST_HEIGHT - NET_HEIGHT) / (PANELS / 2) ** 2 * (
    cell * cell + (u - cell) * (2 * cell + 1)
  )


def add_panels(spec):
  spec.delete(spec.geom("net"))
  body = spec.worldbody.add_body(name=BODY)
  faces = [
    0,
    2,
    1,
    0,
    3,
    2,
    4,
    5,
    6,
    4,
    6,
    7,
    0,
    1,
    5,
    0,
    5,
    4,
    1,
    2,
    6,
    1,
    6,
    5,
    2,
    3,
    7,
    2,
    7,
    6,
    3,
    0,
    4,
    3,
    4,
    7,
  ]
  for i in range(PANELS):
    a = NET_HALF_WIDTH * (-1 + 2 * i / PANELS)
    b = NET_HALF_WIDTH * (-1 + 2 * (i + 1) / PANELS)
    za, zb = net_top(a, True), net_top(b, True)
    # MuJoCo stores mesh vertices as float32 in each panel's own inertia frame.
    # A 10-micron internal overlap closes the round-off gap at shared boundaries.
    slope = (zb - za) / (b - a)
    if i:
      a -= 1e-5
      za -= slope * 1e-5
    if i < PANELS - 1:
      b += 1e-5
      zb += slope * 1e-5
    verts = [
      (x, y, z - offset)
      for offset in [NET_DEPTH, 0]
      for x, y, z in [(-0.005, a, za), (0.005, a, za), (0.005, b, zb), (-0.005, b, zb)]
    ]
    name = f"net_panel_{i}"
    spec.add_mesh(name=name, uservert=[v for p in verts for v in p], userface=faces)
    body.add_geom(
      name="net" if i == 0 else name,
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=name,
      rgba=[0.18, 0.24, 0.28, 0.10],
    )
  sensor = spec.sensor("net_contact")
  sensor.reftype = mujoco.mjtObj.mjOBJ_BODY
  sensor.refname = BODY


def _build(spec, original):
  original(spec)
  add_panels(spec)


def field_profile(cfg):
  profile = _selected.get() or os.environ.get(ENV, "flat")
  if profile not in ("flat", "bwf"):
    raise ValueError(f"{ENV} must be flat or bwf")
  if profile == "bwf":
    cfg.spec_fn = partial(_build, original=cfg.spec_fn)
  return cfg


@contextmanager
def select_net(profile):
  """Use an explicitly selected field for a CLI call, without changing its caller."""
  if profile is None:
    yield
    return
  token = _selected.set(profile)
  try:
    yield
  finally:
    _selected.reset(token)
