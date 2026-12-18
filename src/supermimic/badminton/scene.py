"""One MuJoCo model for native contact tests, viewing and batched training."""

from dataclasses import replace
from functools import partial
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path

import mujoco
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import EntityCfg
from mjlab.scene import SceneCfg

SIDES = ("near", "far")
READY_X = 2.45
HALF_LENGTH = 6.70
HALF_WIDTH = 2.59
NET_HALF_WIDTH = 3.05
NET_HEIGHT = 1.524  # Height of the uniform physical collision slab and central tape.
POST_HEIGHT = 1.550
NET_DEPTH = 0.760
LINE_WIDTH = 0.040
SHORT_SERVICE = 1.980  # Net to the near edge of each short service stripe.
DOUBLES_LONG_SERVICE = HALF_LENGTH - 0.760  # Net to its back edge.
PHYSICS_DT = 0.0005
CONTROL_DT = 0.02
GEOM = mujoco.mjtGeom
VISUAL = dict(contype=0, conaffinity=0, mass=0)


def _line(body, start, end, radius, color):
  # Rendered sites have no inertia, collisions or aerodynamic surface.
  body.add_site(
    type=GEOM.mjGEOM_CAPSULE, fromto=[*start, *end], size=[radius], rgba=color, group=1
  )


def shuttle_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(Path(__file__).with_name("shuttle.xml")))
  body = spec.body("shuttlecock")
  for i in range(16):
    angle = i * 2 * pi / 16
    x, y = cos(angle), sin(angle)
    body.add_geom(
      type=GEOM.mjGEOM_CAPSULE,
      size=[0.0023],
      fromto=[0.009 * x, 0.009 * y, 0.008, 0.032 * x, 0.032 * y, 0.073],
      rgba=[0.99, 0.99, 0.94, 1],
      **VISUAL,
    )
  return spec


def racket_g1_spec(hand: str = "right") -> mujoco.MjSpec:
  spec = g1.get_spec()
  racket = spec.body(f"{hand}_wrist_yaw_link").add_body(
    name="racket", pos=[0.075, 0, 0], quat=[sqrt(0.5), 0, -sqrt(0.5), 0]
  )
  racket.add_geom(
    name="shaft",
    type=GEOM.mjGEOM_CAPSULE,
    size=[0.009],
    fromto=[0, 0, 0, 0.395, 0, 0],
    mass=0.035,
    rgba=[0.12, 0.18, 0.24, 1],
  )
  # An effective compliant string bed. Its normal is the racket body's local z.
  racket.add_geom(
    name="strings",
    type=GEOM.mjGEOM_ELLIPSOID,
    pos=[0.525, 0, 0],
    size=[0.135, 0.101, 0.004],
    mass=0.050,
    priority=2,
    solref=[0.003, 0.18],
    solimp=[0.95, 0.95, 0.001, 0.5, 2],
    friction=[0.22, 0.001, 0.0001],
    rgba=[0.69, 0.88, 0.93, 0.10],
  )
  rim = [
    (0.525 + 0.135 * cos(i * pi / 12), 0.101 * sin(i * pi / 12), 0) for i in range(24)
  ]
  for i, point in enumerate(rim):
    _line(racket, point, rim[(i + 1) % len(rim)], 0.004, [0.10, 0.38, 0.52, 1])
  for i in range(-5, 6):
    t = i / 6
    span = sqrt(1 - t * t)
    y, dx = 0.101 * t, 0.135 * span
    _line(racket, (0.525 - dx, y, 0), (0.525 + dx, y, 0), 0.0008, [0.95, 0.95, 0.88, 1])
    x, dy = 0.525 + 0.135 * t, 0.101 * span
    _line(racket, (x, -dy, 0), (x, dy, 0), 0.0008, [0.95, 0.95, 0.88, 1])
  racket.add_site(name="sweet_spot", pos=[0.525, 0, 0], size=[0.006], group=5)
  return spec


def visible_net_height(y):
  # The laws set centre and endpoint heights, not the tension curve between.
  return NET_HEIGHT + (POST_HEIGHT - NET_HEIGHT) * (y / NET_HALF_WIDTH) ** 2


def _markings(world):
  half = LINE_WIDTH / 2
  paint = dict(type=GEOM.mjGEOM_BOX, rgba=[0.91, 0.93, 0.86, 1])

  def stripe(name, x, y, dx, dy, *, existing=False):
    # The original six painted geoms keep their indices. The remaining marks
    # are static sites, with no collision masks, mass or aerodynamic surface.
    attrs = dict(name=name, pos=[x, y, 0.001], size=[dx, dy, 0.001], **paint)
    if existing:
      world.add_geom(**attrs, **VISUAL)
    else:
      world.add_site(**attrs, group=1)

  for name, x in (
    ("near_back", -HALF_LENGTH + half),
    ("near_short_service", -SHORT_SERVICE - half),
    ("far_short_service", SHORT_SERVICE + half),
    ("far_back", HALF_LENGTH - half),
  ):
    stripe("mark/" + name, x, 0, half, NET_HALF_WIDTH, existing=True)
  for sign, name in ((-1, "negative"), (1, "positive")):
    stripe(
      "mark/singles_" + name,
      0,
      sign * (HALF_WIDTH - half),
      HALF_LENGTH,
      half,
      existing=True,
    )
    stripe("mark/doubles_" + name, 0, sign * (NET_HALF_WIDTH - half), HALF_LENGTH, half)
  for sign, name in ((-1, "near"), (1, "far")):
    stripe(
      "mark/" + name + "_long_doubles",
      sign * (DOUBLES_LONG_SERVICE - half),
      0,
      half,
      NET_HALF_WIDTH,
    )
    stripe(
      "mark/" + name + "_centre",
      sign * (HALF_LENGTH + SHORT_SERVICE) / 2,
      0,
      (HALF_LENGTH - SHORT_SERVICE) / 2,
      half,
    )


def _court(spec: mujoco.MjSpec) -> None:
  spec.option.timestep = PHYSICS_DT
  spec.option.density = 1.20
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  world = spec.worldbody
  spec.add_texture(
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    width=256,
    height=1536,
    rgb1=[0.16, 0.23, 0.30],
    rgb2=[0.44, 0.49, 0.53],
  )
  spec.visual.headlight.ambient = [0.32, 0.32, 0.32]
  world.add_light(pos=[1, -3, 6], dir=[-0.1, 0.35, -1], diffuse=[0.8, 0.8, 0.8])
  world.add_geom(
    name="floor",
    type=GEOM.mjGEOM_PLANE,
    size=[8, 4, 0.1],
    rgba=[0.08, 0.32, 0.26, 1],
    friction=[0.8, 0.005, 0.0001],
  )
  _markings(world)
  world.add_geom(
    name="net",
    type=GEOM.mjGEOM_BOX,
    pos=[0, 0, NET_HEIGHT - 0.38],
    size=[0.005, NET_HALF_WIDTH, 0.38],
    rgba=[0.18, 0.24, 0.28, 0.10],
  )
  for i in range(-30, 31):
    y = NET_HALF_WIDTH * i / 30
    z = visible_net_height(y)
    _line(world, (0, y, z - NET_DEPTH), (0, y, z), 0.0018, [0.3, 0.33, 0.35, 1])
  sections = 8
  for i in range(sections):
    y0 = NET_HALF_WIDTH * (-1 + 2 * i / sections)
    y1 = NET_HALF_WIDTH * (-1 + 2 * (i + 1) / sections)
    h0, h1 = visible_net_height(y0), visible_net_height(y1)
    dy, dz = y1 - y0, h1 - h0
    for row in range(8):
      depth = NET_DEPTH - row * 0.10
      _line(
        world, (0, y0, h0 - depth), (0, y1, h1 - depth), 0.0018, [0.3, 0.33, 0.35, 1]
      )
    # A white 75 mm tape folded across the cord gives 37.5 mm per face.
    angle = atan2(dz, dy)
    attrs = dict(
      name="net_tape_" + str(i),
      type=GEOM.mjGEOM_BOX,
      pos=[0, (y0 + y1) / 2, (h0 + h1) / 2 - 0.01875 / cos(angle)],
      size=[0.006, sqrt(dy * dy + dz * dz) / 2, 0.01875],
      quat=[cos(angle / 2), sin(angle / 2), 0, 0],
      rgba=[1, 1, 0.94, 1],
    )
    if i == 0:
      world.add_geom(**attrs, **VISUAL)
    else:
      world.add_site(**attrs, group=1)
  for y in (-NET_HALF_WIDTH, NET_HALF_WIDTH):
    world.add_geom(
      type=GEOM.mjGEOM_CAPSULE,
      size=[0.025],
      fromto=[0, y, 0.025, 0, y, 1.525],
      rgba=[0.25, 0.32, 0.42, 1],
    )

  targets = {"floor_contact": "floor", "any_contact": None, "net_contact": "net"}
  for i, side in enumerate(SIDES):
    if spec.geom(f"{side}/strings") is not None:
      # Warp allocates contacts from qpos0 before the first keyframe reset.
      pelvis = spec.body(f"{side}/pelvis")
      pelvis.pos[0] = (-1, 1)[i] * READY_X
      pelvis.quat = ((1, 0, 0, 0), (0, 0, 0, 1))[i]
      targets[f"{side}_contact"] = f"{side}/strings"
  for name, other in targets.items():
    target = (
      {} if other is None else dict(reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=other)
    )
    spec.add_sensor(
      name=name,
      type=mujoco.mjtSensor.mjSENS_CONTACT,
      objtype=mujoco.mjtObj.mjOBJ_GEOM,
      objname="shuttle/cork",
      intprm=[1, 0, 1],
      **target,
    )


def make_scene_cfg(players: int = 2, hands: tuple[str, ...] | None = None) -> SceneCfg:
  if players not in (1, 2):
    raise ValueError("A court supports one receiver or two rally players")
  hands = ("right",) * players if hands is None else hands
  if len(hands) != players or any(hand not in ("left", "right") for hand in hands):
    raise ValueError("Provide one racket hand per player")
  entities = {}
  for i, side in enumerate(SIDES[:players]):
    cfg = g1.get_g1_robot_cfg()
    cfg.spec_fn = partial(racket_g1_spec, hands[i])
    # The tracking task's whitelist would otherwise disable the new racket.
    cfg.collisions = (replace(g1.FULL_COLLISION, disable_other_geoms=False),)
    ready = dict(cfg.init_state.joint_pos or {})
    ready.update({".*_elbow_joint": 0.9, f"{hands[i]}_shoulder_pitch_joint": -1.4})
    cfg.init_state = replace(
      cfg.init_state,
      pos=((-1, 1)[i] * READY_X, 0, cfg.init_state.pos[2]),
      rot=((1, 0, 0, 0), (0, 0, 0, 1))[i],
      joint_pos=ready,
    )
    entities[side] = cfg
  entities["shuttle"] = EntityCfg(
    spec_fn=shuttle_spec, init_state=EntityCfg.InitialStateCfg(pos=(1, 0, 1.8))
  )
  return SceneCfg(entities=entities, spec_fn=_court, extent=6)
