"""Track a physical rally at solver frequency, including contacts between actions."""

from dataclasses import dataclass

import torch
from mjlab.sensor.sensor import Sensor, SensorCfg

from .curved_net import curved_model, net_top
from .scene import HALF_LENGTH, HALF_WIDTH, NET_HALF_WIDTH, SIDES


class Rally:
  def __init__(self, courts: int, device: str, curved: bool = False):
    self.curved = curved
    self.receiver = torch.zeros(courts, device=device, dtype=torch.long)
    self.hits = torch.zeros_like(self.receiver)
    self.returns = torch.zeros_like(self.receiver)
    self.landed_in = torch.zeros_like(self.receiver, dtype=torch.bool)
    self.done = torch.zeros_like(self.landed_in)
    self.need_cross = torch.ones_like(self.done)
    self.prev_faces = torch.zeros((courts, 2), dtype=torch.bool, device=device)
    self.prev_position = torch.zeros((courts, 3), device=device)

  def serve(self, ids, receiver, position):
    self.receiver[ids] = receiver
    self.hits[ids] = 0
    self.returns[ids] = 0
    self.landed_in[ids] = False
    self.done[ids] = False
    self.need_cross[ids] = position[:, 0] * (2 * receiver - 1) <= 0
    self.prev_faces[ids] = False
    self.prev_position[ids] = position

  def advance(self, position, faces, any_contact, floor, net):
    live = ~self.done
    # Receiver 0 lives at negative x, receiver 1 at positive x.
    side = 2 * self.receiver - 1
    old_x = self.prev_position[:, 0]
    new_x = position[:, 0]
    crossing = (old_x * side <= 0) & (new_x * side > 0) & self.need_cross & live
    delta = new_x - old_x
    frac = -old_x / torch.where(delta != 0, delta, 1.0)
    at_net = torch.lerp(self.prev_position[:, 1:], position[:, 1:], frac[:, None])
    height = net_top(at_net[:, 0], self.curved)
    clearance = at_net[:, 1] - (0.013 if self.curved else 0.0)
    clear = crossing & (clearance > height) & (at_net[:, 0].abs() <= NET_HALF_WIDTH)
    self.returns += (clear & (self.hits > 0)).long()
    self.need_cross &= ~clear

    new_contact = faces & ~self.prev_faces
    expected = new_contact.gather(1, self.receiver[:, None]).squeeze(1)
    body_or_shaft = any_contact & ~(faces.any(dim=1) | floor | net)
    valid = (
      expected & live & ~self.need_cross & (new_x * side > 0) & ~floor & ~body_or_shaft
    )
    in_bounds = (new_x.abs() <= HALF_LENGTH) & (position[:, 1].abs() <= HALF_WIDTH)
    self.landed_in |= (
      live & floor & ~self.need_cross & (self.hits > 0) & in_bounds & (new_x * side > 0)
    )
    self.done |= (
      floor | body_or_shaft | (crossing & ~clear) | (new_contact.any(dim=1) & ~valid)
    )
    self.hits += valid.long()
    self.receiver = torch.where(valid, 1 - self.receiver, self.receiver)
    self.need_cross |= valid
    self.prev_faces.copy_(faces)
    self.prev_position.copy_(position)


@dataclass
class RallySensorCfg(SensorCfg):
  def build(self):
    return RallySensor()


class RallySensor(Sensor[Rally]):
  def edit_spec(self, scene_spec, entities):
    pass  # The court registers the same native contact sensors for CPU and Warp.

  def initialize(self, mj_model, model, data, device):
    self.state = Rally(data.qpos.shape[0], device, curved_model(mj_model))
    addr = mj_model.joint("shuttle/root").qposadr[0]
    self.position = data.qpos[:, addr : addr + 3]
    self.signals = {
      sensor.name: data.sensordata[:, sensor.adr[0]]
      for i in range(mj_model.nsensor)
      if (sensor := mj_model.sensor(i)).name.endswith("_contact")
    }
    self.missing = torch.zeros_like(self.state.done)

  def update(self, dt):
    super().update(dt)
    faces = torch.stack(
      [self.signals.get(f"{side}_contact", self.missing) > 0 for side in SIDES], dim=1
    )
    self.state.advance(
      self.position,
      faces,
      self.signals["any_contact"] > 0,
      self.signals["floor_contact"] > 0,
      self.signals["net_contact"] > 0,
    )

  def _compute_data(self):
    return self.state
