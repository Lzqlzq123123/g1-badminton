import numpy as np
import pytest

from supermimic.badminton.gait_measurement import gait_report


def trace():
  t = np.arange(140) * 0.005
  contact = np.ones((len(t), 2, 2), dtype=bool)
  contact[:40, 0, 1] = False
  contact[40:44, 0] = False
  contact[44:80, 0, 0] = False
  contact[80:84, 0] = False
  contact[84:, 0, 1] = False
  yaw = np.zeros((len(t), 2))
  yaw[:, 1] = -np.pi + 0.02
  v = np.zeros((len(t), 2, 2))
  v[:, :, 0] = 1
  return dict(
    t=t,
    contact=contact,
    up=np.ones((len(t), 2)),
    pelvis=np.full((len(t), 2, 3), 0.72),
    clearance=(~contact) * 0.02,
    slip_mps=np.zeros_like(contact, dtype=float),
    yaw_rad=yaw,
    pelvis_vxy=v,
    geometric_only=np.array(False),
  )


def measured():
  return dict(
    bilateral_jumps=[],
    complete_swings=[],
    support_slip={"left": dict(contact_time_s=0.4, tangential_material_slip_m=0)},
    fall_observed=False,
    first_fall_s=None,
  )


def test_only_consecutive_moving_alternating_flights_are_running():
  a = trace()
  report = gait_report(a, 0, measured())
  assert report["observed_running_bouts"] == 1
  assert report["forward_running_bouts"] == 1
  assert report["alternating_flight_transfers"] == 2
  a["pelvis_vxy"][:, :, 0] = 0
  assert gait_report(a, 0, measured())["observed_running_bouts"] == 0
  a["pelvis_vxy"][:, :, 1] = 1
  side = gait_report(a, 0, measured())
  assert side["forward_running_bouts"] == 0 and side["sideways_travel_s"] > 0.5
  a["slip_mps"][:] = 0.8
  assert gait_report(a, 0, measured())["observed_running_bouts"] == 0


def test_bilateral_jumps_and_chattering_do_not_become_running():
  a = trace()
  a["clearance"][:] = 0.001
  assert gait_report(a, 0, measured())["alternating_flight_transfers"] == 0
  a = trace()
  source = measured()
  source["bilateral_jumps"] = [dict(takeoff_s=0.2, both_airborne_s=0.02)]
  report = gait_report(a, 0, source)
  assert report["bilateral_jump_count"] == 1 and report["observed_running_bouts"] == 0
  a = trace()
  a["contact"][40:44, 0] = True
  assert gait_report(a, 0, measured())["observed_running_bouts"] == 0


def test_far_facing_the_net_wraps_at_pi_and_geometry_is_insufficient():
  a = trace()
  report = gait_report(a, 1, measured())
  assert report["peak_yaw_from_net_deg"] == pytest.approx(np.rad2deg(0.02))
  assert report["over_45deg_s"] == 0
  a["geometric_only"] = np.array(True)
  with pytest.raises(ValueError):
    gait_report(a, 0, measured())
