"""Invariants of the independent full-cycle student and its benchmarks."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from supermimic.badminton.g1_cycle import decode, features, labels
from supermimic.badminton.g1_cycle_frame import Stance
from supermimic.badminton.g1_cycle_land import SIGMA, Skill, phases
from supermimic.badminton.g1_cycle_native import result, summary
from supermimic.badminton.g1_cycle_reach import residual
from supermimic.badminton.g1_cycle_reflex import Reflex, descriptor
from supermimic.badminton.g1_cycle_steer import choose
from supermimic.badminton.g1_cycle_transfer import configuration, operators
from supermimic.badminton.mimic_motor import build


def goal():
    return dict(
        hand="left", home=[-2.0, 0.25], finish_home=[-3.5, -0.5], point=[-4.8, -1.3, 2.5], lead=7, follow=8
    )


def test_policy_features_have_no_teacher_or_absolute_origin():
    a = goal()
    b = {**a, "filename": "missing", "reference": np.nan, "after_hit": [1.0, 2.0, 3.0]}
    for k in ("home", "finish_home", "point"):
        z = np.array(a[k])
        z[:2] += [2.0, 1.0]
        b[k] = z
    grid = np.arange(16)
    actual = features(a, grid)
    assert actual.shape == (16, 50)
    np.testing.assert_allclose(actual, features(b, grid))
    assert not np.allclose(actual, features(dict(a, hand="right"), grid))


def test_feedback_and_targets_survive_codec():
    rng = np.random.default_rng(717)
    plan = dict(
        q=rng.normal(size=(16, 36)),
        v=rng.normal(size=(16, 35)),
        ctrl=rng.normal(size=(15, 29)),
        K=rng.normal(size=(15, 29, 70)),
        rest_gain=rng.normal(size=(29, 70)),
        standing=rng.normal(size=29),
        steps=np.full(15, 20),
        t=np.arange(16) * 0.01,
    )
    plan["q"][:, 3:7] /= np.linalg.norm(plan["q"][:, 3:7], axis=1, keepdims=True)
    decoded = decode(labels(plan, goal()), goal())
    for name in plan:
        np.testing.assert_allclose(decoded[name], plan[name], atol=1.0e-12)
    bad = labels(plan, goal())
    bad[1, 3:7] = 0.0
    with pytest.raises(ArithmeticError):
        decode(bad, goal())


@pytest.mark.parametrize("hand", ["left", "right"])
def test_sensor_reads_do_not_move_physical_robot(hand):
    m, d, _ = build(hand)
    d.qpos[:3] = [-3.0, 1.0, 0.71]
    d.qpos[3:7] = [0.5, 0.5, -0.5, 0.5]
    d.qvel[:] = np.linspace(-0.32, 0.32, 35)
    p = SimpleNamespace(m=m, d=d)
    q, v = d.qpos.copy(), d.qvel.copy()
    s = Stance([-3.0, 1.0], [0.3, -0.72], -0.18)
    plant = s.start(p)
    np.testing.assert_allclose(plant.d.qpos[:3], [-2.7, 0.28, 0.71])
    assert plant.d is not p.d
    mujoco.mj_step(m, plant.d)
    last = plant.d.qpos.copy()
    s.read(p, plant)
    np.testing.assert_array_equal(last, plant.d.qpos)
    np.testing.assert_allclose(s.global_position(d.qpos[:3]), last[:3])
    assert not np.array_equal(d.qpos, q)
    np.testing.assert_allclose(d.qvel[3:], plant.d.qvel[3:])
    np.testing.assert_allclose(
        s.local_flight(np.r_[s.global_position(q[:3]), s.R @ v[:3]]), np.r_[q[:3], v[:3]], atol=1.0e-14
    )


def test_mirror_initialization_commutes_with_free_joint_dynamics_coordinates():
    m, d, _ = build("left")
    j, v, x = operators()
    np.testing.assert_array_equal(x @ x, np.eye(70))
    np.testing.assert_array_equal(j @ j, np.eye(29))
    velocity = np.random.default_rng(37).normal(size=35)
    q = d.qpos.copy()
    q[3:7] = [0.5, -0.5, 0.5, 0.5]
    q1 = configuration(q, j)
    np.testing.assert_allclose(configuration(q1, j), q)
    mujoco.mj_integratePos(m, q, velocity, 0.05)
    mujoco.mj_integratePos(m, q1, v @ velocity, 0.05)
    np.testing.assert_allclose(q1, configuration(q, j), atol=1.0e-13)


def test_shuttle_response_consistent_with_normal_restitution():
    flight = np.array([3.0, 1.0, 2.0, 11.0, 2.0, -4.0])
    desired = np.array([-37.0, 5.0, -1.0])
    end = np.array([2.0, 1.0, 1.0, 1.0, 0.0, 0.0, -21.0, 12.0])
    target = residual(end, flight, desired) + end[:7]
    n = target[3:6]
    after = flight[3:] + n * (target[6] - flight[3:] @ n) * 1.72 / (1.0 + 0.005 * end[7])
    np.testing.assert_allclose(after, desired, atol=1.0e-11)
    np.testing.assert_allclose(target[:3], flight[:3])


def test_finite_actor_and_bounded_stride():
    u = choose(np.eye(2), np.array([0.12, 0.05]), np.array([0.61, -0.30]))
    assert np.linalg.norm(u / [0.12, 0.05]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        choose(np.eye(2), np.array([0.1, 0.0]), np.ones(2))
    x = descriptor(torch.zeros(64, 70), torch.randn(64, 6), torch.randn(64, 3))
    m = Reflex(x.shape[1], 48, 0.82)
    m.initialize(x, torch.randn(64, 14))
    out = m(x)
    assert out.shape == (64, 14) and torch.isfinite(out).all()
    assert out.abs().max() <= 0.82


def test_poststrike_zero_change_recovers_exact_baseline():
    w = phases(np.arange(-50, 100))
    np.testing.assert_allclose(w.sum(1), 1.0)
    assert w.min() >= 0.0
    rng = np.random.default_rng(13)
    k = rng.normal(size=(170, 29, 70))
    bank = rng.normal(size=(2, 150, 29, 70))
    s = Skill("left", None, 4, 150, None, None, k, bank, w, None)
    np.testing.assert_array_equal(s.law(np.zeros((3, len(SIGMA)))), k)
    x = s.law(rng.normal(size=(3, len(SIGMA))))
    np.testing.assert_array_equal(x[-20:], k[-20:])
    assert not np.array_equal(x[:70], k[:70])


def simulated(both=True, high=True, land=True, legal=True, active=True, return_to_stance=True):
    t = np.arange(401) * 0.005
    q = np.zeros((len(t), 36))
    q[:, 3] = 1.0
    q[:, 2] = 0.72
    q[:, 0] = np.minimum(t * 2.25, 1.1) * active
    v = np.zeros((len(t), 35))
    v[t < 0.48, 0] = 2.25 * active
    if not return_to_stance:
        v[-5:, 0] = 0.55
    sole = np.zeros((len(t), 2))
    load = np.full_like(sole, 145.0)
    air = (t >= 0.6) & ((t < 1.15) if land else True)
    sole[air] = 0.28 if high else 0.02
    load[air] = 0.0
    if not both:
        load[t < 0.6, 1] = 0.0
    contact = dict(
        time=0.88,
        point=np.array([-4.0, 0.0, 2.0]),
        outgoing=np.array([40.0, 0.0, -4.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        offset=0.2,
        incoming=np.array([-4.0, 0.0, -5.0]),
    )
    return result(
        dict(scheduled=0.88),
        t,
        q,
        v,
        sole,
        load,
        contact,
        True,
        np.array([4.0, 0.0 if legal else 3.0, 0.013]),
        q[-1, :2],
        0.0,
        contact["outgoing"],
    )


def test_strict_cycle_cannot_be_earned_with_a_single_foot_or_only_an_arm():
    assert simulated()["bilateral_cycle"]
    one = simulated(both=False)
    assert one["complete_jump"] and not one["bilateral_cycle"]
    for k in ["high", "land", "legal", "active", "return_to_stance"]:
        assert not simulated(**{k: False})["complete_jump"]
    batch = summary([simulated(), one, dict(chosen=None), dict(chosen=None)])
    assert batch["bilateral_cycle"] == 0.25
    assert batch["complete_jump"] == 0.5


def test_air_observer_can_update_from_past_and_present_samples_alone():
    from supermimic.badminton.g1_cycle_reach import FlightObserver
    from supermimic.badminton.video_pair import DRAG, Air

    # Ground-truth drag is supplied only to the simulator.
    simulator = Air(0.0, np.array([3.0, 0.1, 1.0]), np.array([-18.0, 0.5, 17.0]), drag=1.034 * DRAG)
    sensor = FlightObserver()
    for i in range(70):
        sensor.update(i, simulator.state(0.01 * i))
    measured = simulator.state(0.69)
    estimate = sensor.forecast(measured, 20)
    assert sensor.drag / DRAG == pytest.approx(1.034, abs=0.001)
    np.testing.assert_allclose(estimate, simulator.state(0.89), atol=0.00025)


def test_capture_window_is_centered_on_predicted_tick():
    from supermimic.badminton.g1_cycle_surface import flight_at
    from supermimic.badminton.video_pair import Air

    sim = Air(0.0, np.array([-3.0, 0.0, 1.1]), np.array([35.0, 2.0, 11.0]))
    time = torch.arange(-19, 21, dtype=torch.float64) * 0.0005
    center = torch.as_tensor(sim.state(0.65))
    point, velocity = flight_at(center, time[:, None])
    estimate = torch.cat([point, velocity], dim=1)
    np.testing.assert_array_equal(estimate[19].numpy(), center.numpy())
    np.testing.assert_allclose(estimate.numpy(), sim.state(time.numpy() + 0.65), atol=0.0002)


def test_spatial_regression_has_zero_offset_and_never_writes_the_body(tmp_path):
    from supermimic.badminton.g1_cycle_field import Field, fit, polynomial

    rng = np.random.default_rng(952)
    x = rng.uniform(-1.0, 1.0, (32, 2))
    basis = polynomial(x)
    y = rng.normal(0.0, 0.002, (5, 308))
    np.testing.assert_allclose(fit(basis, basis @ y, 1.0e-14), y, atol=1.0e-12)
    np.savez(tmp_path / "s.npz", task_size=0.2, task_weights=y)
    field = Field(tmp_path / "s.npz")
    live = np.arange(36, dtype=float)
    p = SimpleNamespace(
        names=["task"],
        d=SimpleNamespace(qpos=live.copy()),
        book=[dict(ctrl=np.zeros((3, 29)))],
        nom=np.zeros((9, 36)),
        speed=np.zeros((9, 35)),
        u=np.zeros((9, 29)),
    )
    p.nom[:, 3] = 1.0
    before = p.nom.copy()
    np.testing.assert_array_equal(field.apply(p, 0, 2, np.zeros(2)), np.zeros(8))
    np.testing.assert_array_equal(p.nom, before)
    change = field.apply(p, 0, 2, np.array([0.6, 0.0]))
    np.testing.assert_allclose(change, (y[0] + y[2])[-8:])
    np.testing.assert_allclose(np.linalg.norm(p.nom[:, 3:7], axis=1), 1.0)
    np.testing.assert_array_equal(p.d.qpos, live)
    assert not p.u[:2].any() and not p.u[5:].any() and p.u[2:5].any()


def test_jump_handoff_preserves_prefix_timing_and_does_not_modify_the_source():
    from supermimic.badminton.g1_cycle_handoff import desired

    def branch(n, s):
        q = np.zeros((n + 1, 36))
        q[:, 0] = s
        q[:, 3] = s
        return dict(
            q=q,
            v=np.full((n + 1, 35), s),
            ctrl=np.full((n, 29), s),
            hits=np.zeros((n + 1, 8)),
            steps=np.full(n, 20),
        )

    a, b = branch(16, 1.0), branch(13, -1.0)
    blend = desired(a, 10, b, 7, -6, -2, 1.0)
    np.testing.assert_array_equal(a["q"][:, 0], 1.0)
    np.testing.assert_array_equal(b["q"][:, 0], -1.0)
    np.testing.assert_array_equal(blend["ctrl"][:5], 1.0)
    np.testing.assert_array_equal(blend["ctrl"][8:], -1.0)
    np.testing.assert_array_equal(blend["q"][:, 3], 1.0)
    with pytest.raises(ValueError):
        desired(a, 10, b, 8, -6, -2, 1.0)


def test_wrist_prediction_is_zero_at_zero_error_and_points_do_not_leak():
    from supermimic.badminton.g1_cycle_wrist import Wrist, split

    model = Wrist(112, 32, 0.22)
    x = torch.randn(128, 112)
    y = torch.randn(128, 14) * 0.18
    model.initialize(x, y)
    assert model(x).abs().max() <= 0.22
    x[:, :7] = 0.0
    torch.testing.assert_close(model(x), torch.zeros(128, 14))
    s = torch.arange(20000000, 20000100)
    np.testing.assert_array_equal(split(s.repeat(2)), split(s).repeat(2))
    assert 0 < split(s).sum() < len(s)


def test_random_court_frames_do_not_rewrite_physical_states_after_start():
    from supermimic.badminton.g1_cycle_match import WorldPlayer

    m, d, mot = build("left")
    initial = d.qpos.copy()
    initial[:3] = [-3.0, 0.5, 0.78]
    initial[3:7] = [1.0, 0.0, 0.0, 0.0]

    def begin():
        d.qpos[:] = initial

    def control(k):
        # Only the control outputs are allowed back into the physical body.
        d.qpos[0] += 50.0
        d.ctrl[:] = 0.4

    student = SimpleNamespace(
        m=m,
        d=d,
        dt=m.opt.timestep,
        hand="left",
        mot=mot,
        site=0,
        grip=0,
        starts=np.array([[-3.0, 0.5]]),
        points=np.array([[-4.0, -0.2, 1.2]]),
        index=np.arange(5) * 20,
        motion_log=SimpleNamespace(observe=lambda p, k: None),
        begin=begin,
        control=control,
    )
    f = Stance([-3.0, 0.5], np.array([0.1, -0.25]), 0.28)
    agent = WorldPlayer(student, f)
    agent.begin()
    np.testing.assert_allclose(agent.d.qpos[:2], [-2.9, 0.25])
    q = agent.d.qpos.copy()
    v = agent.d.qvel.copy()
    agent.control(0)
    np.testing.assert_array_equal(agent.d.qpos, q)
    np.testing.assert_array_equal(agent.d.qvel, v)
    np.testing.assert_allclose(agent.d.ctrl, 0.4)
    assert d.qpos[0] > 40.0


def test_handling_an_early_fall_cannot_earn_a_stable_jump():
    from supermimic.badminton.g1_cycle_grade import grade

    t = np.arange(150) * 0.005
    q = np.zeros((len(t), 36))
    q[:, 2] = 0.72
    q[:, 3] = 1.0
    q[-5:, 2] = 0.25
    v = np.zeros((len(t), 35))
    zeros = np.zeros((len(t), 2))
    log = SimpleNamespace(arrays=lambda: (t, q, v, zeros, zeros, np.zeros(len(t))))
    p = SimpleNamespace(motion_log=log, names=["a"], docs=[dict(finish_home=[0.0, 0.0])])
    shot = dict(time=0.45, point=[-1.0, 0.0, 2.0], outgoing=np.array([33.0, 0.0, -3.0]), side=0)
    aim = dict(shot="a", start=0.01, side=0, free=1.0, requested=shot["outgoing"])
    entry = dict(hits=[shot], aim=[aim], nets=[{}], fault="fall")
    trace = dict(ball=np.zeros((1, 6)))
    r = grade([p, p], entry, trace)[0]
    assert not (r["stable"] or r["legal"] or r["bilateral_cycle"])


@pytest.mark.parametrize("hand,arm", [("left", 22), ("right", 15)])
def test_free_arm_guard_only_changes_four_unoccupied_motors(tmp_path, hand, arm):
    from supermimic.badminton.g1_cycle_guard import Guard, action

    amps = np.full(8, 0.2)
    pulse = action(hand, np.ones(29), amps)
    assert pulse.shape == (12, 29)
    np.testing.assert_array_equal(np.flatnonzero((pulse != 0.0).any(0)), np.arange(arm, arm + 4))
    np.testing.assert_allclose(action(hand, np.ones(29), np.zeros(8)), 0.0)
    with pytest.raises(ValueError):
        action(hand, np.ones(29), np.full(8, 1.0))
    path = tmp_path / "sh.npz"
    np.savez(path, lead=5, shot=amps)
    u = np.zeros((60, 29))
    p = SimpleNamespace(
        names=["shot"],
        hand=hand,
        limit=np.ones(29),
        kp=np.ones(29),
        u=u,
        docs=[dict(lead=20)],
        book=[dict(ctrl=u)],
    )
    Guard(path).apply(p, 0, 20)
    np.testing.assert_array_equal(u[15:27], pulse)
    np.testing.assert_array_equal(np.delete(u, np.s_[15:27], axis=0), 0.0)


def test_pairs_require_equal_pose_and_handle_abstentions():
    from supermimic.badminton.g1_cycle_native import paired

    a = dict(
        key="a",
        seed=8,
        level=1.0,
        initial_ball=[2.0, 0.0, 2.0, 3.0, 4.0, 5.0],
        initial_xy=[-3.0, 0.0],
        lateral_m=-0.15,
        chosen="a",
        return_stable=True,
        bilateral_cycle=True,
        point=[-4.0, 0.3],
        takeoff_xy=[-4.0, 0.25],
        root_scheduled=[-4.0, 0.28],
    )
    b = dict(a, lateral_m=0.15, point=[-4.0, 0.6], takeoff_xy=[-4.0, 0.5])
    s = paired([a, b, a, dict(b, chosen=None)])["a"]
    assert s["total"] == 2 and s["skipped"] == 1 and s["both_strict"] == 1
    assert s["root_at_takeoff"]["median_m"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="position"):
        paired([a, dict(b, initial_xy=[-2.0, 0.0])])


@pytest.mark.parametrize("zone", ["deep", "middle", "front"])
def test_blind_server_has_no_input_for_receiver_plan_or_state(zone):
    from supermimic.badminton.g1_cycle_native import ZONES, court_feed
    from supermimic.badminton.video_pair import Air

    v = court_feed("left", 2287, zone)
    other = court_feed("right", 2287, zone)
    np.testing.assert_allclose(other, v * [-1, 1, 1, -1, 1, 1], atol=1.0e-6)
    shuttle = Air(0.0, v[:3], v[3:])
    end, why = shuttle.fault()
    assert why == "ground" and shuttle.net() < end
    x, y, z = shuttle.state(end)[:3]
    a, b = ZONES[zone]
    assert a <= -x <= b and abs(y) <= 2.59 and z == pytest.approx(0.013)


def test_routed_experts_are_disjoint_and_use_only_measured_goals():
    from supermimic.badminton.g1_cycle_library import Experts

    doc = goal()
    other = dict(doc, point=[-4.9, 0.0, 1.7])
    nets = [SimpleNamespace(generate=lambda task: 1), SimpleNamespace(generate=lambda task: 2)]
    ensemble = Experts([(nets[0], {"a": doc}), (nets[1], {"b": other})])
    assert ensemble.generate(dict(doc, unrelated=None)) == 1
    assert ensemble.generate(other) == 2
    with pytest.raises(ValueError):
        Experts([(nets[0], {"a": doc}), (nets[1], {"b": doc})])


def test_delayed_observation_requires_only_captured_positions():
    from supermimic.badminton.g1_cycle_sensor import Sensor
    from supermimic.badminton.video_flight import DRAG, flight

    sensor = Sensor(noise=0.002, delay=3)
    a, b = sensor.start(344), sensor.start(344)
    pos, vel = flight(np.array([-29.0, 2.0, 17.0]), np.arange(68) * 0.01, k=DRAG * 1.015)
    pos += [3.0, -0.6, 2.0]
    for j in range(68):
        x = a.read(j, pos[j])
        y = b.read(j, pos[j] if j < 65 else pos[j] + [2.0, 1.0, 3.0])
        if j < 4:
            assert x is None and y is None
        else:
            np.testing.assert_array_equal(x, y)
    assert np.linalg.norm(x[:3] - pos[67]) < 0.005
    assert np.linalg.norm(x[3:] - vel[67]) < 0.018
    assert abs(a.drag - 1.015 * DRAG) < 0.002
    assert a.n == 65
    with pytest.raises(ValueError, match="position"):
        a.read(68, np.r_[pos[-1], vel[-1]])
    with pytest.raises(ValueError, match="tick"):
        a.read(69, pos[-1])
    with pytest.raises(ValueError, match="Invalid"):
        Sensor(delay=-1)


def test_sensor_respects_period_and_loss_on_a_new_shot():
    from supermimic.badminton.g1_cycle_sensor import Sensor

    sensor = Sensor(delay=2, noise=0.003, period=2, loss=0.07)
    earlier = sensor.start(91, stroke=0)
    later = sensor.start(91, stroke=1)
    for i in range(16):
        a = earlier.read(i, np.array([1.0, 0.0, 2.0]) + i * np.array([0.1, 0.01, 0.12]))
        b = later.read(i + 311, np.array([1.0, 0.0, 2.0]) + i * np.array([0.1, 0.01, 0.12]))
        if i < 4:
            assert a is None and b is None
    assert 2 <= earlier.n <= 7 and 2 <= later.n <= 7
    assert np.isfinite(a).all() and not np.array_equal(a, b)


def test_support_policy_separates_points_and_excludes_nonstanding(tmp_path):
    from supermimic.badminton.g1_cycle_curriculum import SupportStarts

    q = np.zeros((5, 36))
    q[:, 0] = np.arange(5) * 0.01
    q[:, 2] = 0.75
    q[:, 3] = 1.0
    q[2, 2] = 0.42
    q[3, 7] = np.nan
    v = np.zeros((5, 35))
    v[4, 1] = 1.2
    np.savez(tmp_path / "init_01.npz", q=q, v=v, name=["strike"] * 5, seed=[7, 10, 13, 14, 15])
    bank = SimpleNamespace(names=["strike", "alt"], q=torch.zeros(2, 1, 36))
    starts = SupportStarts([tmp_path], bank, "cpu", 1.0)
    for train in (False, True):
        q0 = torch.ones(8, 36)
        v0 = torch.ones(8, 35)
        idx = torch.arange(8) % 2
        selected = starts.reset(q0, v0, idx, torch.Generator().manual_seed(663), train)
        assert torch.equal(selected, idx == 0)
        assert torch.allclose(q0[selected, 0], torch.full((4,), 0.01 if train else 0.0))
        assert torch.all(v0[selected] == 0)
        assert torch.all(q0[~selected] == 1) and torch.all(v0[~selected] == 1)


def test_warp_and_native_running_factors_agree_at_zero_and_at_limit():
    from supermimic.badminton.g1_cycle_curriculum import coefficients
    from supermimic.badminton.g1_cycle_field import polynomial

    x = np.array([[0.0, 0.0], [0.13, -0.065], [-0.47, 0.4]])
    factors = coefficients(torch.as_tensor(x), 0.19, 0.8).numpy()
    expected = [polynomial(r * min(0.8 / 0.19, 1.0 / max(np.linalg.norm(r), 1.0e-12))) for r in x]
    np.testing.assert_allclose(factors, np.array(expected), atol=1.0e-12)


def test_preparatory_step_writes_only_future_motor_references():
    from supermimic.badminton.g1_cycle_route import Step, before_stroke

    q = np.zeros((21, 36))
    q[:, :2] = [2.0, 3.0]
    p = SimpleNamespace(
        step=5,
        u=np.zeros((20, 29)),
        nom=q.copy(),
        speed=np.zeros((21, 35)),
        K=np.zeros((20, 29, 70)),
        d=SimpleNamespace(qpos=q[0].copy()),
        starts=np.array([[2.0, 3.0]]),
        translation=np.array([0.1, 0.2]),
        docs=[dict(lead=3, finish_home=[1.0, 2.0])],
        book=[dict(ctrl=np.zeros((6, 29)))],
        plan=dict(hits=np.zeros((21, 8))),
    )
    plan = dict(q=q[:5], v=np.ones((5, 35)), K=np.ones((4, 29, 70)), ctrl=np.ones((4, 29)))
    step = Step("step300", np.array([-0.3, 0.0]), plan, np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="Insufficient time"):
        before_stroke(p, 0, 8, step)
    assert before_stroke(p, 0, 9, step) == 5
    np.testing.assert_allclose(p.d.qpos, q[0])
    np.testing.assert_array_equal(p.nom[:5], q[:5])
    np.testing.assert_array_equal(p.u[:5], 0.0)
    np.testing.assert_array_equal(p.u[5:9], 1.0)
    np.testing.assert_allclose(p.nom[9, :2], [1.8, 3.2])
    np.testing.assert_allclose(p.nom[-1, :2], [0.8, 2.2])
    np.testing.assert_allclose(p.plan["hits"][12, 1:3], [-0.2, 0.2])


def test_recovery_is_causal_and_cannot_overlap_a_booked_run():
    from supermimic.badminton.g1_cycle_route import Ready

    recovery = Ready.__new__(Ready)
    recovery.name = "ready20"
    recovery.threshold = 0.075
    recovery.origin = np.zeros(2)
    recovery.b = dict(ctrl=np.ones((4, 29)), q=np.zeros((5, 36)), v=np.ones((5, 35)), K=np.ones((4, 29, 70)))
    q = np.zeros(36)
    q[2] = 0.74
    p = SimpleNamespace(
        free=6,
        step=4,
        u=np.zeros((12, 29)),
        nom=np.zeros((13, 36)),
        K=np.zeros((12, 29, 70)),
        speed=np.zeros((13, 35)),
        last_stroke=0,
        docs=[dict(lead=32)],
        d=SimpleNamespace(qpos=q, qvel=np.zeros(35)),
        stance=np.array([-3.65, -0.48]),
        translation=np.array([0.3, 0.15]),
    )
    entry = {}
    assert not recovery.book(p, 4, entry)
    p.free = 4
    assert not recovery.book(p, 4, entry)
    q[7] = 0.12
    original = q.copy()
    assert recovery.book(p, 4, entry)
    assert entry["ready"] == "ready20" and p.free == 8
    assert not recovery.book(p, 4, entry)
    np.testing.assert_array_equal(p.d.qpos, original)
    np.testing.assert_array_equal(p.u[:4], 0.0)
    np.testing.assert_array_equal(p.u[4:8], 1.0)
    np.testing.assert_array_equal(p.u[8:], 0.0)
    np.testing.assert_allclose(p.nom[5, :2], [-3.35, -0.33])


def test_specialized_arm_policy_overrides_transfer_only_at_same_instant():
    from supermimic.badminton.g1_cycle_reach import wrist_stages

    early = SimpleNamespace(window=12, keys=["central"], transfer=True)
    late = SimpleNamespace(window=6, keys=["central"], transfer=True)
    specialized = SimpleNamespace(window=6, keys=["lateral"])
    actors = [early, late, specialized]
    assert wrist_stages(actors, "lateral", "central") == [early, specialized]
    assert wrist_stages(actors, "central", "central") == [early, late]
    assert wrist_stages(actors, "other", "other") == []


def test_dynamic_aim_matches_full_contact_recalculation():
    from supermimic.badminton.g1_cycle_curriculum import vary_return

    rng = np.random.default_rng(238)
    end = rng.normal(size=(23, 8))
    end[:, 7] = rng.uniform(0.4, 7.0, size=len(end))
    forecast = rng.normal(size=(23, 6))
    desired = rng.normal(size=(23, 3)) * 11.0
    jitter = rng.normal(size=desired.shape)
    desired_copy = desired.copy()
    change = vary_return(
        *(torch.as_tensor(a) for a in (desired, forecast[:, 3:], end[:, 7], jitter)), margin=0.15
    )
    expected = residual(end, forecast, desired + jitter, 0.15) - residual(end, forecast, desired, 0.15)
    np.testing.assert_allclose(change.numpy(), expected, atol=1.0e-12)
    np.testing.assert_array_equal(desired, desired_copy)


def test_randomized_actuation_does_not_move_floating_base_and_has_zero_limit():
    from supermimic.badminton.g1_cycle_curriculum import randomize_start

    q = torch.zeros(256, 36)
    q[:, 3] = 1.0
    v = torch.zeros(256, 35)
    q0 = q.clone()
    for amplitude in (0.0, 0.8):
        bias, lag = randomize_start(q, v, torch.Generator().manual_seed(123), amplitude)
        assert q[:, 7:].abs().max() <= 0.0027 * amplitude
        assert v[:, 6:].abs().max() <= 0.05 * amplitude
        assert bias.abs().max() <= 0.0016 * amplitude
        assert 0.0 <= lag.min() and lag.max() <= 0.042 * amplitude
        torch.testing.assert_close(q[:, :7], q0[:, :7])
        torch.testing.assert_close(v[:, :3], torch.zeros_like(v[:, :3]))
    assert 0 < torch.sum(lag == 0.0) < len(q)
    with pytest.raises(ValueError):
        randomize_start(q, v, torch.Generator(), 2.5)


def test_generalization_pairs_record_changed_action_and_real_displacement():
    from supermimic.badminton.g1_cycle_native import paired

    a = dict(
        key="a",
        seed=24,
        level=1.0,
        initial_ball=[1.0, 0.0, 2.0, -14.0, -2.0, 4.0],
        initial_xy=[-3.0, 0.0],
        lateral_m=-0.50,
        chosen="a",
        return_stable=True,
        bilateral_cycle=True,
        point=[-4.0, 0.3],
        takeoff_xy=[-4.0, 0.25],
        root_scheduled=[-4.0, 0.28],
    )
    b = dict(
        a,
        lateral_m=0.50,
        chosen="b",
        initial_ball=[1.0, 0.0, 2.0, -14.0, 2.0, 4.0],
        point=[-4.0, 1.3],
        takeoff_xy=[-4.0, 1.14],
    )
    out = paired([a, b], include_switch=True)["a"]
    assert out["total"] == out["switched"] == out["both_strict"] == 1
    assert out["root_at_takeoff"]["median_m"] == pytest.approx(0.89)
    assert paired([a, b])["a"]["both_strict"] == 0
    c = dict(b, initial_ball=[2.0, 0.0, 2.0, -14.0, 2.0, 4.0])
    assert paired([a, c], include_switch=True)["a"]["origin_changed"] == 1


def test_placement_credit_requires_actual_rally_progress():
    from supermimic.badminton.g1_cycle_tactic import examples

    d = dict(shot="a", aim=dict(receiver="b"))
    entries = [d, d, dict(shot=None, aim=None)]
    assert list(examples(dict(decisions=entries, stable=True, nets=0))) == [("a", "b", 0.0)] * 2
    win = list(examples(dict(decisions=entries, stable=True, nets=4)))
    assert win[0][2] == pytest.approx(1.0)
    assert 0 < win[1][2] < win[0][2]


def test_picker_and_aim_are_independent_of_global_home():
    from supermimic.badminton.g1_cycle_aim import observation
    from supermimic.badminton.g1_cycle_picker import describe

    a = dict(goal(), incoming=[-6.0, 0.2, -7.0], outgoing=[38.0, 1.0, -3.0])
    b = a.copy()
    for k in ("home", "finish_home", "point"):
        b[k] = np.array(a[k])
        b[k][:2] += [1.1, -0.3]
    np.testing.assert_allclose(describe([a]), describe([b]))
    frame = Stance(a["home"], [0.4, 0.15], 0.153)
    s = np.r_[a["point"], a["incoming"]]
    world = np.r_[frame.global_position(s[:3]), s[3:] @ frame.R.T]
    target = a["outgoing"] @ frame.R.T
    np.testing.assert_allclose(observation(a, world, target, frame.R, frame.t), 0.0, atol=1.0e-10)


def test_braking_branch_is_sensitive_to_forward_elbow_speed_only():
    from supermimic.badminton.g1_cycle_probe import error, overshoot
    from supermimic.badminton.g1_cycle_wrist import Wrist

    y = np.zeros((2, 17))
    y[:, 15] = 1.92
    y[:, 16] = [-24.0, 24.0]
    np.testing.assert_allclose(overshoot(y), [0.0, 0.12])
    err = error(y, np.zeros(3))
    assert err.shape == (2, 7) and err[0, -1] == 0.0 and err[1, -1] > 0.0
    np.testing.assert_allclose(err[:, :-1], error(y[:, :15], np.zeros(3)))
    model = Wrist(114, 32, 0.24)
    x = torch.randn(256, 114)
    model.initialize(x, torch.randn(256, 14) * 0.11)
    x[:, :7] = x[:, 112] = 0.0
    torch.testing.assert_close(model(x), torch.zeros(len(x), 14))
    x[:, 112] = 0.21
    assert torch.isfinite(model(x)).all() and 0.0 < model(x).abs().max() <= 0.24


def test_check_sources_before_launch(tmp_path):
    from supermimic.badminton.g1_cycle_paths import validate

    args = SimpleNamespace(
        radius=0.18, workers=1, threads=1, loops=3, directions=[0, 1], skills=[tmp_path / "missing_left"]
    )
    with pytest.raises(FileNotFoundError):
        validate(args)


def test_all_stationary_reset_policies_have_unique_commands():
    from argparse import Namespace

    from supermimic.badminton.g1_cycle_step import examples

    args = Namespace(radius=0.0, workers=1, threads=1, loops=17, directions=12, ready=True)
    jobs = examples(args)
    assert len(jobs) == len({j[0] for j in jobs}) == 8
    for name, hand, displacement, opts in jobs:
        assert name == f"ready{opts.take}_{hand}"
        np.testing.assert_array_equal(displacement, 0.0)
    args.ready, args.take = False, 20
    assert len(examples(args)) == 2


def test_pressure_midcourt_without_random_spread(monkeypatch):
    from supermimic.badminton import g1_cycle_match as match

    p = SimpleNamespace(docs=[dict(outgoing=[8.0, 0.0, 10.0])], lift_width=0.25, scatter=0.0)
    other = SimpleNamespace(
        free=0,
        available=lambda: np.ones(1, dtype=bool),
        leads=np.array([0.7]),
        world_points=np.array([[4.0, 1.0, 1.2]]),
        world_starts=np.array([[2.0, 0.0]]),
        names=["receive"],
        docs=[dict(outgoing=[-8.0, 0.0, 10.0])],
    )
    monkeypatch.setattr(match, "shoot", lambda x, t, steps: np.tile([8.0, 0.0, 10.0], (len(t), 1)))
    _, target = match.request(p, other, 0, np.zeros(6), 0, "pressure")
    assert target["receiver"] == "receive"
    assert "offset" not in target


def test_fast_swing_teacher_can_trade_speed_for_a_braking_margin():
    from supermimic.badminton.g1_cycle_probe import error

    y = np.zeros((2, 17))
    goal = np.array([50.0, 0.0, 0.0])
    y[:, 3:6] = [[47.0, 0.0, 0.0], [50.0, 3.0, 0.0]]
    y[:, 15:17] = [1.98, 24.0]
    base = error(y, goal)
    revised = error(y, goal, brake_weight=3.0, speed_slack=3.0)
    np.testing.assert_allclose(revised[0, :3], base[0, :3] / 3.0)
    np.testing.assert_allclose(revised[1, :3], base[1, :3])
    np.testing.assert_allclose(revised[:, -1], base[:, -1] * 3.0)
    np.testing.assert_allclose(revised[:, 3:-1], base[:, 3:-1])
    with pytest.raises(ValueError):
        error(y, goal, speed_slack=0.0)


def test_mobile_stroke_rebases_the_goal_without_moving_the_robot():
    from supermimic.badminton.g1_cycle_route import align, refresh_points

    p = SimpleNamespace(
        relative_starts=True,
        stance=np.array([-2.15, -1.52]),
        translation=np.array([0.12, -0.05]),
        starts=np.array([[-2.15, 0.26], [-3.65, -0.48]]),
        points=np.array([[-1.6, 0.56, 1.0], [-4.84, -1.3, 2.5]]),
        frame=Stance([-2.15, 0.26], [-0.08, 0.25], 0.2),
        d=SimpleNamespace(qpos=np.array([-2.01, -1.59, 0.74]), qvel=np.array([0.1, 0.03, 0.02])),
    )
    before = p.stance + p.translation
    refresh_points(p)
    np.testing.assert_allclose(
        p.world_starts, np.tile(p.frame.global_position(np.r_[before, 0.0])[:2], (2, 1))
    )
    np.testing.assert_allclose(p.world_points[0], p.frame.global_position(np.r_[before + [0.55, 0.3], 1.0]))
    original = p.world_points.copy()
    align(p, 1)
    np.testing.assert_allclose(p.stance + p.translation, before)
    np.testing.assert_allclose(p.stance, p.starts[1])
    refresh_points(p)
    np.testing.assert_allclose(p.world_points, original)
    np.testing.assert_allclose(p.d.qpos, [-2.01, -1.59, 0.74])
    np.testing.assert_allclose(p.d.qvel, [0.1, 0.03, 0.02])


def test_gpu_course_matches_native_early_and_replacing_arms(tmp_path):
    from supermimic.badminton.g1_aim import basis
    from supermimic.badminton.g1_cycle_reflex import Reflex, descriptor
    from supermimic.badminton.g1_cycle_swing import SwingBank

    hand = "left"
    names = ["first_left", "second_left", "pass_left"]
    span = torch.linspace(0.13, 0.79, 29)
    actors, files = [], []
    for i in range(2):
        module = Reflex(83, 8 + i, 0.37).eval()
        output = tmp_path / (names[i] + ".pt")
        torch.save(
            dict(
                version=1,
                width=83,
                window=4 + i,
                models={names[i]: module.state_dict()},
                config=dict(hidden=8 + i, limit=0.37, residual=i == 0),
            ),
            output,
        )
        actors.append(module)
        files.append(output)
    bank = SimpleNamespace(names=names, docs={k: dict(point=[1.0, 0.0, 1.0]) for k in names})
    swings = SwingBank(files, None, bank, {}, hand, span)
    ix = torch.tensor([1, 0, 2, 0])
    lead = torch.tensor([8, 9, 9, 13])
    dx = torch.randn(4, 70) * 0.01
    forecasts = torch.randn(4, 6)
    desired = torch.randn(4, 3)
    swings.reset(ix, lead, forecasts, desired)
    base = torch.ones(4, 29) * 0.25
    guided = base + 0.11
    policy = base + 0.15
    for k in range(14):
        actual = swings.apply(k, dx, base, guided, policy)
        expected = policy.clone()
        for row, i in enumerate(ix.tolist()):
            if i == 2 or k >= lead[row] or k < lead[row] - (4 + i):
                continue
            x = descriptor(dx[row : row + 1], forecasts[row : row + 1], desired[row : row + 1])
            M = basis(hand, np.arange(5 + i), span.numpy())
            inc = actors[i](x)[0].detach().numpy() @ M[:, int(k - lead[row] + 4 + i), 15:22]
            expected[row, 15:22] = (guided if i == 0 else base)[row, 15:22] + torch.as_tensor(inc)
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(base, torch.full_like(base, 0.25))


def test_waiting_for_a_translated_motion_keeps_the_current_support_target():
    from supermimic.badminton.g1_cycle_native import Motor
    from supermimic.badminton.g1_cycle_route import align, before_stroke

    start = np.array([-3.65, -0.48])
    other = np.array([-2.15, 0.26])
    b = dict(
        ctrl=np.zeros((6, 29)),
        v=np.zeros((7, 35)),
        q=np.zeros((7, 36)),
        K=np.zeros((6, 29, 70)),
        rest_gain=np.zeros((29, 70)),
        hits=np.zeros((7, 8)),
    )
    b["q"][:, :2] = other
    p = SimpleNamespace(
        relative_starts=True,
        step=2,
        dt=0.0005,
        book=[b],
        starts=other[None, :],
        docs=[dict(home=other, finish_home=other, lead=3)],
        stance=start,
        translation=np.zeros(2),
        ready=lambda xy: (np.r_[xy, np.zeros(34)], np.zeros(29)),
    )
    Motor.reserve(p, 0, 12, 7, in_progress=True)
    align(p, 0)
    before_stroke(p, 0, 12, None)
    np.testing.assert_allclose(p.nom[:, :2], np.tile(start, (len(p.nom), 1)))


@pytest.mark.parametrize("transferred", [False, True])
def test_portable_course_can_resume_without_original_paths(tmp_path, transferred):
    import json
    import shutil

    from supermimic.badminton import g1_cycle_bundle as tools

    source = tmp_path / "input"
    course = source / "train01"
    support = source / "supports"
    course.mkdir(parents=True)
    support.mkdir()
    output = tmp_path / "bundle"
    prefix = "transfer" if transferred else "init"
    np.savez(support / f"{prefix}_0001.npz", v=np.ones(1))
    (source / "init.pt").write_bytes(b"model")
    (source / "actor.pt").write_bytes(b"reflex")
    config = dict(
        version=1,
        width=195,
        keys=["one_left", "two_right"],
        probe=False,
        worlds=4096,
        out=str(course),
        model=str(source / "init.pt"),
        resume=str(source / "init.pt"),
        support_data=[str(support)],
        transfer_support=transferred,
        reflex=[str(source / "actor.pt")],
        iterations=7,
    )
    (course / "config.json").write_text(json.dumps(config))
    tools.export(source, output, [], courses=["train01"])
    shutil.rmtree(source)
    index = tools.check(output)
    command = tools.course_arguments(output, index, "train01", iterations=2)
    assert not any(str(source) in arg for arg in command)
    assert "--no-probe" in command
    assert command[command.index("--iterations") + 1] == "2"
    assert command[command.index("--worlds") + 1] == "4096"
    assert command[command.index("--resume") + 1] == str(output / "init.pt")
    assert command[command.index("--support-data") + 1] == str(output / "supports")
    assert ("--transfer-support" in command) == transferred
    (output / "supports" / f"{prefix}_extra.npz").write_bytes(b"untracked")
    with pytest.raises(ValueError):
        tools.course_arguments(output, index, "train01")
    (output / "actor.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        tools.check(output)


def test_route_training_records_only_decision_features_and_real_step():
    from supermimic.badminton.g1_cycle_branches import Branches
    from supermimic.badminton.g1_cycle_picker import decide

    p = SimpleNamespace(
        translation=np.array([1.0, 0.1]),
        starts=np.array([[-3.65, -0.48], [-2.15, 0.26]]),
        points=np.array([[-3.2, -0.48, 1.0], [-1.7, 0.26, 1.0]]),
    )
    G = np.zeros((2, 14))
    G[:, 0] = 1.0
    ii = np.array([1, 0, 1])
    js = np.array([0, 1, 1])
    c = p.points[ii] + np.array([[-1.5, -0.74, 0.0], [0.3, 0, 0.0], [-1.2, -0.74, 0.0]])
    s = [None, SimpleNamespace(offset=np.array([0.3, 0.0]), ticks=64)]
    h = np.c_[c + [0.1, 0.05, 0.0], np.ones((3, 3))]
    x = decide(G, p, ii, js, h, c, s, None)
    np.testing.assert_allclose(x[:, 14:17], np.tile([0.1, 0.05, 0.0], (3, 1)))
    np.testing.assert_allclose(x[:, -3:-1], np.array([[-1.5, -0.74], [0.0, 0.0], [-1.5, -0.74]]), atol=1e-8)
    ranks = Branches(G, 111, 3)
    picked = []
    for j in range(3):
        ranks.at = j
        cost = ranks(p, ii, js, np.array([0.3, 0.1, 0.2]), h, c, s, np.array([0.3, 0.1, 0.2]), None)
        k = np.argmin(cost)
        np.testing.assert_allclose(ranks.x, x[k])
        picked.append(k)
    assert picked[0] == 1 and set(picked) == {0, 1, 2}


def test_two_hands_comparison_requires_same_checkpoint_and_complete_finish():
    from supermimic.badminton.g1_cycle_compare import opposite_end

    def take(hand):
        return SimpleNamespace(
            side=hand,
            hit=1.98,
            t1=2.30,
            trace=dict(t=np.array([0.0, 20.0])),
            info=dict(
                config=dict(keys=[str(hand)], policy="same", seed=hand),
                aim=[dict(side=hand, free=3.67, shot="ret"), dict(side=hand, start=4.15, shot="defend")],
            ),
        )

    a, b = take(0), take(1)
    assert opposite_end(a, b) == pytest.approx(4.15)
    b.info["config"]["policy"] = "different"
    with pytest.raises(ValueError):
        opposite_end(a, b)


def test_fresh_shuttle_uses_seed_without_recorded_opening_or_target():
    from supermimic.badminton import g1_cycle_bundle as tools

    entry = dict(
        kind="match",
        config=dict(keys=["get71_left"], seed=123, opening=[0.0] * 6, zone="front", trials=1),
        expected=dict(contacts=8),
    )
    opts = tools.fresh_config(entry, 31015, 31.0)
    assert opts["opening"] is None and opts["seed"] == 31015 and opts["zone"] == "front"
    assert "expected" not in opts and opts["trials"] == 1
    assert opts["duration"] == 31.0 and entry["config"]["opening"] == [0.0] * 6
    state = [3.0, 0.0, 1.7, -16.0, 0.0, 8.0]
    single = tools.fresh_config(entry, 317, 7.0, state)
    assert single["opening"] == state and single["zone"] is None
    for bad in ([1.0] * 5, [np.inf] * 6, [2.0, 0.0, 0.0, -12.0, 0.0, 8.0]):
        with pytest.raises(ValueError):
            tools.fresh_config(entry, 317, 7.0, bad)
    with pytest.raises(ValueError):
        tools.fresh_config(dict(entry, kind="trials"), 317, 7.0)
    with pytest.raises(ValueError):
        tools.fresh_config(dict(entry, config={"keys": ["a", "b"]}), 317, 7.0)
    with pytest.raises(ValueError):
        tools.fresh_config(entry, 0, float("nan"))


def test_new_play_relocates_assets_and_rejects_bundle_subdirectories(tmp_path):
    from supermimic.badminton import g1_cycle_bundle as tools

    refs = dict(files={"reflex/arm.pt": "a", "goal.pt": "b"})
    cfg = {"model": "goal.pt", "reflex": ["reflex/arm.pt"], "seed": 8191}
    new = tools.resolve_assets(tmp_path, refs, cfg)
    assert new == {
        "model": str(tmp_path / "goal.pt"),
        "reflex": [str(tmp_path / "reflex/arm.pt")],
        "seed": 8191,
    }
    assert cfg["reflex"] == ["reflex/arm.pt"]
    with pytest.raises(ValueError):
        tools.resolve_assets(tmp_path, refs, dict(cfg, policy="missing.pt"))
    for out in [tmp_path, tmp_path / "descendant"]:
        with pytest.raises(ValueError, match="outside"):
            tools.play(tmp_path, out, "x", 214, 6.0)
        with pytest.raises(ValueError, match="outside"):
            tools.run(tmp_path, out, ["x"])


def test_turn_prior_keeps_launch_and_rest_fixed_and_trunk_heading_at_contact():
    from supermimic.badminton.g1_cycle_paths import pivot

    q = np.zeros((4, 36))
    q[:, 3] = 1.0
    q[:, :2] = [[1.0, -2.0], [2.0, -2.0], [3.0, -2.0], [1.0, -2.0]]
    v = np.zeros((4, 35))
    v[1:3, 0] = 1.0
    old = q.copy()
    angle = 0.20
    pivot(q, v, np.array([[0.0, 0.0], [0.50, 1.0], [1.0, 0.0], [0.0, 0.0]]), angle)
    np.testing.assert_array_equal(q[[0, -1]], old[[0, -1]])
    np.testing.assert_allclose(q[2, :2], [1.0 + 2 * np.cos(angle), -2.0 + 2 * np.sin(angle)])
    np.testing.assert_allclose(np.square(q[:, 3:7]).sum(1), 1.0)
    np.testing.assert_allclose(2 * np.arctan2(q[:, 6], q[:, 3]) + q[:, 19], 0.0, atol=1.0e-9)
    assert v[1, 5] == pytest.approx(angle) and v[1, 18] == pytest.approx(-angle)
    assert v[1, 1] == pytest.approx(np.sin(angle * 0.5) + angle * np.cos(angle * 0.5))
    pivot(q, v, np.array([[0.0, 0.0], [0.50, 1.0], [1.0, 0.0], [0.0, 0.0]]), -angle)
    np.testing.assert_allclose(q, old, atol=1e-12)
    np.testing.assert_allclose(v[:, :2], [[0, 0], [1, 0], [1, 0], [0, 0]], atol=1.0e-12)


def test_routing_never_uses_low_margin_shots_to_pad_contacts():
    from supermimic.badminton.g1_cycle_picker import rank_cost

    p = np.array([[0.99, 0.25, 0.0, 0.72, 0.1], [0.8, 0.63, 0.25, 0.04, 0.09], [0.4, 0.4, 0.0, 0.01, 0.3]])
    costs = np.array([0.01, 0.07, 0.17])
    old = costs - 0.25 * (p @ np.array([0.12, 1.0, 0.65, -0.82, -0.23]))
    np.testing.assert_allclose(rank_cost(p, costs, 0.25), old)
    safe = rank_cost(p, costs, 0.25, 1.5, -0.08)
    assert np.isinf(safe[0]) and np.argmin(safe) == 1
    assert np.isinf(rank_cost(p, costs, 0.25, 1.5, 0.85)).all()
    np.testing.assert_array_equal(costs, [0.01, 0.07, 0.17])
    with pytest.raises(ValueError):
        rank_cost(p, costs, 0.25, -1.0, None)
    with pytest.raises(ValueError):
        rank_cost(p, costs, 0.25, 1.0, np.nan)


def test_half_recovery_ends_at_shifted_stance_without_timing_or_racket_leak():
    from supermimic.badminton.g1_cycle_paths import displace

    z = np.array([[0.0, 0.0], [0.5, 2.0], [1.0, 0.0], [0.5, -2.0], [0.0, 0.0]])
    q, v = np.zeros((6, 36)), np.zeros((6, 35))
    q[:, 2] = 0.74
    d = np.array([0.2, -0.3])
    displace(q, v, z, 2, d, 0.5)
    np.testing.assert_allclose(q[0, :2], 0.0)
    np.testing.assert_allclose(q[2, :2], d)
    np.testing.assert_allclose(q[-2:, :2], np.tile(0.5 * d, (2, 1)))
    np.testing.assert_allclose(v[:, :2], np.outer([0.0, 2.0, 0.0, -1.0, 0.0, 0.0], d))
    np.testing.assert_allclose(q[:, 2], 0.74)
    np.testing.assert_allclose(q[:, 3:], 0.0)
    with pytest.raises(ValueError):
        displace(q, v, z, 2, d, 2.0)


def test_gpu_training_sensor_only_consumes_delivered_positions():
    from supermimic.badminton.g1_cycle_sight import Positions
    from supermimic.badminton.video_flight import flight

    rng = np.random.default_rng(5)
    xyz = rng.uniform([1.0, -1.0, 1.4], [4.0, 1.0, 2.1], (40, 3))
    v = rng.uniform([-28.0, -3.0, 4.0], [-8.0, 3.0, 15.0], (40, 3))

    def frame(i):
        delta, speed = flight(v, i * 0.01, steps=max(16, i * 2))
        return torch.tensor(xyz + delta, dtype=torch.float32), torch.tensor(speed, dtype=torch.float32)

    ref = frame(0)[0]
    a = Positions(ref, 50, seed=13, noise=0.0, delay=2, loss=0.0)
    b = Positions(ref, 50, seed=13, noise=0.0, delay=2, loss=0.0)
    for k in range(34):
        p, s = frame(k)
        x = a.read(k, p)
        y = b.read(k, p + float(k == 7) * 0.01)
        if k < 9:
            torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)
        if k == 9:
            assert not torch.equal(x, y)
        if k < 3:
            assert not a.ready.any()
        elif k > 8:
            assert a.ready.all()
            assert torch.max(torch.abs(x[:, 3:] - s)) < 0.07
            assert torch.max(torch.abs(x[:, :3] - p)) < 0.004
    with pytest.raises(ValueError):
        a.read(34, torch.cat((p, s), 1))
    with pytest.raises(ValueError):
        a.read(35, p)


def test_estimated_flight_sets_timing_without_a_secret_serve_timestamp():
    from supermimic.badminton.g1_cycle_sight import live_residual, rendezvous
    from supermimic.badminton.video_flight import flight

    raw = np.array([[-17.0, -1.0, 12.0], [-15.0, 1.0, 8.0]], dtype="f")
    pos = np.array([[2.0, 0.0, 1.8], [1.7, 0.2, 1.9]], dtype="f")
    target, speed = flight(raw, np.array([1.43, 1.11]), steps=128)
    state = torch.tensor(np.c_[pos, raw])
    lead = torch.tensor([125, 105])
    delay, pred = rendezvous(state, torch.Tensor(pos + target), lead, 8, 147)
    assert delay.tolist() == [26, 14]
    np.testing.assert_allclose(pred.numpy(), np.c_[pos + target, speed], atol=0.0015)
    ep = torch.rand((2, 8))
    desired = torch.tensor([[31.0, 2.0, -2.0], [14.0, -1.0, 8.0]])
    margin = torch.tensor([0.0, 0.2])
    compare = residual(ep.numpy(), pred.numpy(), desired.numpy(), margin.numpy())
    np.testing.assert_allclose(live_residual(ep, pred, desired, margin).numpy(), compare, atol=0.0001)
    # A target on the wrong side of the timing window cannot move the body early.
    delay, _ = rendezvous(state, state[:, :3], lead, 8, 147)
    assert (delay >= 8).all() and (delay <= 147).all()


def test_predecision_control_holds_support_before_any_aim_is_available():
    from supermimic.badminton.g1_cycle_rl import Course

    task = Course.__new__(Course)
    task.holding = True
    task.args = SimpleNamespace(motor_noise=0.0)
    task.bank = SimpleNamespace(prefix=4, K=torch.zeros(1, 5, 29, 70), ctrl=torch.randn(1, 5, 29))
    task.idx = torch.zeros(2, dtype=torch.long)
    task.delay = torch.full((2,), 4)
    task.end = torch.full((2,), 9)
    task.scale = task.span = torch.ones(29)
    cmd = task.command(0, torch.randn(2, 70), torch.randn(2, 29))
    torch.testing.assert_close(cmd, task.bank.ctrl[0, 0].expand_as(cmd))


def test_training_plan_does_not_use_supervised_arrival_or_true_shuttle_velocity():
    from supermimic.badminton.g1_cycle_sight import SensedPlan
    from supermimic.badminton.video_flight import flight

    a = np.array([[2.55, 0.0, 1.7]])
    v = np.array([[-17.0, -0.85, 12.0]])

    def point(t):
        return torch.Tensor(a + flight(v, t * 0.01)[0])

    def plan(secret):
        cfg = SimpleNamespace(
            sight_watch=8, sight_noise=0.003, sight_delay=2, sight_loss=0.0, tail=50, request_noise=0.0
        )
        bank = SimpleNamespace(
            lead=torch.tensor([126]),
            prefix=147,
            follow=torch.tensor([120]),
            q=torch.zeros(1, 1, 36),
            goal=point(153),
        )
        context = SimpleNamespace(
            args=cfg,
            bank=bank,
            ball=torch.cat((point(0), torch.full((1, 3), secret)), dim=1),
            steps=400,
            job=torch.full((1, 13), secret),
            delay=torch.zeros(1, dtype=torch.long),
            idx=torch.zeros(1, dtype=torch.long),
            field=None,
            swing_bank=None,
            desired=torch.tensor([[42.0, -3.0, -1.0]]),
            last=torch.zeros((1, 29)),
            q=torch.zeros(1, 36),
            shifts=torch.zeros(1),
            inverse=None,
            endpoints=torch.zeros(1, 8),
            maps=torch.eye(7, 8)[None],
            base_margin=torch.zeros(1),
            lengths=torch.tensor([22]),
        )
        context.observe = lambda k: (None, None)

        def advance(k, dx, u):
            assert context.holding and torch.count_nonzero(u) == 0
            context.ball[:, :3].copy_(point(k + 1))

        context.advance = advance
        run = SensedPlan(context, 542, 1.0)
        return context, run

    m, x = plan(200.0)
    n, y = plan(-51.0)
    assert x.speed_error.item() != y.speed_error.item()
    assert m.delay.item() > 8
    torch.testing.assert_close(x.sensor.state, y.sensor.state)
    for key in ("job", "aim", "start", "arrival", "delay", "lead", "end"):
        torch.testing.assert_close(getattr(m, key), getattr(n, key))


def test_loft_evaluation_needs_no_interception_or_player_goal():
    from scipy.optimize import brentq

    from supermimic.badminton.g1_cycle_native import court_feed
    from supermimic.badminton.g1_rally import Air

    yz = []
    for seed in range(18):
        left = court_feed("left", 1999420 + seed, "loft")
        right = court_feed("right", 1999420 + seed, "loft")
        np.testing.assert_allclose(right, left * [-1, 1, 1, -1, 1, 1])
        state = Air(0.0, left[:3], left[3:])
        stop, fault = state.fault()
        assert fault == "ground" and 0.0 < state.net() < stop
        landed = state.state(stop)
        assert abs(landed[0]) <= 6.70 and abs(landed[1]) <= 2.59
        hit = brentq(lambda t, state=state: state.state(t)[2] - 2.45, 1.15, stop)
        high = state.state(hit)
        assert -5.56 < high[0] < -4.04 and abs(high[1]) < 2.38 and high[5] < 0.0
        yz.append(high[1])
    assert min(yz) < -1.5 and max(yz) > 1.5


def test_braking_teacher_penalizes_hyperextension_and_prefers_idle_at_rest():
    from supermimic.badminton.g1_cycle_follow import LIMITS, STEPS, candidates, score

    rest = np.zeros((len(LIMITS), STEPS + 1, 71))
    gains = np.ones(29)
    original = np.zeros((STEPS, 29))
    for hand, elbow in [("left", 18), ("right", 25)]:
        action = candidates(hand, gains, original)
        assert action.shape == (len(LIMITS), STEPS, 29)
        assert np.all(action[:, :, elbow] <= 0.0)
        np.testing.assert_array_equal(action[0], original)
        assert not np.delete(action, elbow, axis=2).any()
        lim = np.tile([-2.0, 2.1], (29, 1))
        before = score(rest, lim, hand)
        assert np.argmin(before) == 0
        branch = rest.copy()
        branch[0, 1, 7 + elbow] = 2.22
        assert np.argmin(score(branch, lim, hand)) != 0
        assert not original.any()


def test_ready_position_is_fixed_before_a_feed_and_mirrors_depth():
    from supermimic.badminton.g1_cycle_frame import Stance

    for sign in (-1, 1):
        home = np.array([sign * 3.65, -0.48])
        trial = Stance.sample(home, 713, 0.0, 0.0, depth=3.25, lateral=0.05)
        np.testing.assert_allclose(trial.global_position([*home, 0.74]), [sign * 3.25, 0.05, 0.74])
        jitter = Stance.sample(home, 981, 0.33, 8.0)
        changed = Stance.sample(home, 981, 0.33, 8.0, depth=3.25, lateral=0.05)
        np.testing.assert_allclose(changed.offset - jitter.offset, [-sign * 0.4, 0.53])
        assert changed.yaw == jitter.yaw


def test_court_intent_keeps_smash_in_play_without_setting_the_flight():
    from supermimic.badminton.g1_cycle_intent import aim
    from supermimic.badminton.g1_rally import Air
    from supermimic.badminton.video_flight import DRAG

    ball = np.array([-5.5, 1.72, 2.32, -1.0, 0.0, -6.2])
    wish = np.array([51.9, 8.5, -6.4])
    assert Air(0.0, ball[:3], wish).fault()[1] == "net"
    chosen = aim(ball, wish, DRAG, 1.0)
    free = Air(0.0, ball[:3], chosen)
    t, reason = free.fault()
    assert free.net() < t and reason == "ground"
    finish = free.state(t)
    assert 0.0 < finish[0] < 6.70 and abs(finish[1]) < 2.59 and chosen[2] < -0.30
    np.testing.assert_allclose(aim(ball, wish, DRAG, 0.0), wish)
    np.testing.assert_allclose(
        aim(ball * np.array([-1, 1, 1, -1, 1, 1]), wish * [-1, 1, 1], DRAG, 1.0), chosen * [-1, 1, 1]
    )
    np.testing.assert_array_equal(wish, [51.9, 8.5, -6.4])


def test_intent_can_keep_a_soft_return_and_is_bounded_on_bad_estimates():
    from supermimic.badminton.g1_cycle_intent import aim
    from supermimic.badminton.video_flight import DRAG

    wish = np.array([15.0, 0.5, 9.7])
    np.testing.assert_allclose(aim([-1.4, -0.39, 1.19, -6.0, 1.0, 2.0], wish, DRAG, 1.0), wish, atol=1.0e-7)
    for bad in (np.zeros(3), -wish):
        np.testing.assert_allclose(aim([-1.0, 1.0, 0.90], bad, DRAG, 1.0), bad)


def test_free_serve_uses_neither_goal_nor_contact_time_and_lands_in_court():
    import torch

    from supermimic.badminton.g1_cycle_choice import free_launch
    from supermimic.badminton.g1_rally import Air

    a = free_launch(110, "left", "cpu", 103298)
    b = free_launch(110, "right", "cpu", 103298)
    assert a.shape == (110, 6)
    torch.testing.assert_close(a, b * torch.tensor([-1, 1, 1, -1, 1, 1]))
    ends = []
    for row in a.numpy():
        air = Air(0.0, row[:3], row[3:])
        stop, fault = air.fault()
        assert fault == "ground" and air.net() < stop
        end = air.state(stop)
        assert -6.70 <= end[0] <= -0.10 and abs(end[1]) <= 2.59
        ends.append(end[:2])
    assert np.min(ends, axis=0)[0] < -4.6 and np.max(ends, axis=0)[0] > -2.0
    assert np.ptp(np.asarray(ends)[:, 1]) > 4.0


def test_batched_course_picks_from_observed_flight_and_support_only():
    import torch

    from supermimic.badminton.g1_cycle_choice import select
    from supermimic.badminton.g1_cycle_sight import predict

    states = torch.tensor([[2.0, 0.1, 1.8, -12.0, y, 6.4] for y in (-3.0, 3.0, -3.0)])
    goals = predict(states, torch.full((3,), 81), steps=81)[:, :3]
    goals = torch.cat([goals[:2], goals[:1] + 0.02])
    starts = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    ids, times, impact, gap = select(states, starts, goals, starts, torch.tensor([55, 55, 55]), 8, 47, 60)
    assert ids.tolist() == [0, 1, 2]
    assert times[:2].tolist() == [34, 34]
    torch.testing.assert_close(impact[:2, :3], goals[:2], atol=3e-4, rtol=1e-4)
    assert gap[2] > gap[0] and torch.all(times >= 8)
    ids2, *_ = select(states.flip(0), starts.flip(0), goals, starts, torch.tensor([55, 55, 55]), 8, 47, 60)
    assert torch.equal(ids2, ids.flip(0))


def test_translated_choice_uses_same_plant_and_no_serve_template():
    import torch

    from supermimic.badminton.g1_cycle_choice import select
    from supermimic.badminton.g1_cycle_sight import predict

    state = torch.tensor([[2.0, 0.1, 1.8, -12.0, -3.0, 6.4]])
    stance = torch.tensor([[-3.6, 0.0]])
    homes = torch.tensor([[-3.6, 0.0], [-2.1, -0.4]])
    first = predict(state, torch.tensor([80]), steps=80)[0, :3]
    goals = torch.stack([first + torch.tensor([0.25, 0.0, 0.0]), first + torch.tensor([1.5, -0.4, 0.0])])
    before = state.clone(), goals.clone(), stance.clone()
    lead = torch.tensor([62, 56])
    fixed = select(state, stance, goals, homes, lead, 8, 47, 62)
    portable = select(state, stance, goals, homes, lead, 8, 47, 62, portable=True)
    assert fixed[0].item() == 0
    assert portable[0].item() == 1 and portable[1].item() == 32
    assert portable[3].item() < 0.001
    for actual, original in zip((state, goals, stance), before, strict=True):
        torch.testing.assert_close(original, actual)


def test_extra_routing_choices_are_not_used_as_drill_origins():
    from types import SimpleNamespace

    import torch

    from supermimic.badminton.g1_cycle_rl import Course

    fake = SimpleNamespace(
        n=4000,
        bank=SimpleNamespace(drill_prior=torch.tensor([1.0, 0.0, 0.0, 1.0])),
        focus=True,
        probs=torch.tensor([8.0, 0.1, 17.0, 1.0]),
    )
    for flag in (False, True):
        fake.focus = flag
        ids = Course.sample_indices(fake, torch.Generator().manual_seed(21))
        assert set(ids.tolist()) == {0, 3}
        freq = float((ids == 0).float().mean())
        assert abs(freq - (8.0 / 9.0 if flag else 0.5)) < 0.04


def test_placement_critic_uses_only_pre_contact_data_for_its_features():
    from supermimic.badminton.g1_cycle_sequence import describe, examples, features

    docs = {
        "run": {
            "hand": "left",
            "lead": 140,
            "follow": 157,
            "point": [-4.61, 1.0, 2.32],
            "home": [-3.6, 0.0],
            "incoming": [-1.1, 0.0, -5.6],
            "outgoing": [48.0, -4.0, -4.2],
        },
        "block": {
            "hand": "right",
            "lead": 29,
            "follow": 57,
            "point": [3.1, 0.4, 1.1],
            "home": [3.6, 0.0],
            "incoming": [11.0, 0.0, -3.0],
            "outgoing": [-12.0, 4.0, 14.0],
        },
    }
    decision = dict(
        shot="run",
        side=0,
        impact=1.7,
        free=3.27,
        predicted=[-4.57, 0.95, 2.33, -1.4, 1.1, -5.0],
        nominal_request=[46.0, -3.0, -4.1],
        requested=[47.0, -5.0, -4.08],
        aim=dict(receiver="block", flight=0.45),
    )
    row = dict(seed=104, nets=0, stable=False, decisions=[decision], cycles=[])
    metadata = {k: describe(d) for k, d in docs.items()}
    seed, x, y = next(examples(row, metadata))
    decision.update(state=[1.0e5] * 6, requested=[9.0e9] * 3)
    _, changed, strong = next(examples(dict(row, nets=6, stable=True), metadata))
    np.testing.assert_array_equal(x, changed)
    np.testing.assert_allclose(
        x,
        features(
            metadata["run"],
            np.array([metadata["block"]]),
            decision["predicted"],
            [decision["nominal_request"]],
            [0.45],
            0.0,
        )[0],
    )
    assert seed == 104 and strong.sum() > y.sum()


def test_placement_training_counts_missed_targets_and_skips_unplanned_shots():
    from supermimic.badminton.g1_cycle_sequence import examples

    assert not list(examples({"decisions": [dict(shot=None, side=0)]}, {}))


def test_batched_steps_consume_time_and_have_no_initial_teleport():
    import torch

    from supermimic.badminton.g1_cycle_footwork import Approach, shortlist
    from supermimic.badminton.g1_cycle_route import Step

    times = torch.arange(121, dtype=torch.float32)
    flights = torch.zeros(2, 121, 6)
    flights[:, :, 0] = 1.4 - 0.055 * times
    flights[:, :, 1] = 0.60
    flights[:, :, 2] = 1.7
    flights[:, :, 3] = -5.5
    origin = torch.tensor([[-3.0, 0.0]])
    goals = torch.tensor([[-3.0, 0.0, 1.7]])
    stance = origin.expand(2, -1)
    shifts = torch.tensor([[0.0, 0.0], [0.0, 0.6]])
    ticks = torch.tensor([0, 25])
    k, j, stamp, gap, cost = shortlist(
        flights, stance, goals, origin, torch.tensor([54]), origin, shifts, ticks, 58, 8, 0.27, 2
    )
    assert j[:, 0].tolist() == [1, 1] and stamp[:, 0].tolist() == [88, 88]
    assert gap[:, 0].max().item() < 0.001 and torch.isinf(cost[:, 1]).all()
    blocked = shortlist(
        flights, stance, goals, origin, torch.tensor([62]), origin, shifts, ticks, 58, 8, 0.27, 2
    )
    assert torch.isinf(blocked[-1]).all()
    pose = np.zeros((26, 36))
    pose[:, 3] = 1.0
    pose[:, 0] = -3.0
    pose[:, 1] = np.linspace(0.0, 0.6, 26)
    commands = dict(q=pose, v=np.zeros((26, 35)), ctrl=np.ones((25, 29)), K=np.ones((25, 29, 70)) * 2)
    step = Step("step", np.array([0.0, 0.6]), commands, np.array([-3.0, 0.0]))
    guide = Approach([step], origin)
    guide.assign(torch.tensor([1, 0]), stance)
    # Reference coordinates are local to the later stroke. Add the
    # translation once as the PPO course does when building its input.
    q = torch.zeros(2, 36)
    q[:, 0] = -3.0
    x, _ = guide.reference(torch.tensor([-31, -31]), q, None)
    torch.testing.assert_close(x[:, :2] + guide.shift, stance)
    x, v = guide.reference(torch.tensor([-10, -10]), q, torch.zeros(2, 35))
    torch.testing.assert_close(x[:, 1] + guide.shift[:, 1], torch.tensor([0.36, 0.0]))
    u, K = guide.control(torch.tensor([-10, -10]), torch.zeros(2, 29), torch.zeros(2, 29, 70))
    assert u[0].min() == 1.0 and K[0].min() == 2.0 and u[1].max() == 0
    x, _ = guide.reference(torch.tensor([0, 0]), q, None)
    torch.testing.assert_close(x, q)
    assert (q[:, 1] == 0.0).all()


def test_gpu_placement_features_match_court_during_a_step():
    from types import SimpleNamespace

    import torch

    from supermimic.badminton.g1_cycle_footwork import route_features
    from supermimic.badminton.g1_cycle_picker import decide

    rng = np.random.default_rng(433718)
    meta = rng.normal(size=(2, 14))
    centres = rng.normal(size=(3, 3))
    flights = rng.normal(size=(3, 6))
    steps = [None, SimpleNamespace(offset=np.array([0.21, -0.12]), ticks=45)]
    origin = SimpleNamespace(points=rng.normal(size=(2, 3)))
    ii = np.array([0, 1, 0])
    jj = np.array([1, 0, 0])
    expected = decide(meta, origin, ii, jj, flights, centres, steps, None)
    actual = route_features(
        torch.tensor(meta[ii]),
        torch.tensor(centres),
        torch.tensor(flights),
        torch.tensor([[0.21, -0.12], [0.0, 0.0], [0.0, 0.0]], dtype=torch.double),
        torch.tensor([45, 0, 0]),
        torch.tensor(origin.points[ii]),
    )
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-7)


def test_single_episode_loads_only_selected_student_outputs_and_preserves_live_state(monkeypatch):
    from supermimic.badminton import g1_cycle_native as native

    calls = []

    def generate(net, doc, model, data):
        data.qpos[0] = -1000.0
        calls.append(doc["lead"])
        return {"index": doc["lead"]}

    monkeypatch.setattr(native, "synthesize", generate)
    motor = native.Motor(None, {str(i): dict(goal(), lead=i) for i in range(3)}, "left", lazy=True)
    motor.d.qpos[0] = 3.5
    assert len(motor.book) == 3
    assert not calls
    assert motor.book[np.int64(2)]["index"] == 2
    assert motor.book[2] is motor.book[-1]
    assert calls == [2]
    assert [r["index"] for r in motor.book] == [0, 1, 2]
    assert calls == [2, 0, 1]
    assert motor.d.qpos[0] == 3.5
    with pytest.raises(IndexError):
        _ = motor.book[-4]


def test_future_measurements_only_delay_uncommitted_strokes():
    from supermimic.badminton.g1_cycle_sensor import Sensor

    with pytest.raises(ValueError):
        Sensor(refresh=81)
    camera = Sensor(refresh=27)
    assert camera.reconsider(9, 21, 10) == 9
    assert camera.reconsider(9, 21, 4) == 15
    assert camera.reconsider(9, 112, 56) == 36
    assert camera.reconsider(343, None) == 370
    assert Sensor().reconsider(343, None) == 343
    assert Sensor().reconsider(41, 172) == 41


def test_route_actor_rejects_invalid_actions_and_matches_court_cost_before_learning():
    from supermimic.badminton.g1_cycle_options import RoutePPO, encode, safe_logits

    prior = torch.tensor([[0.01, -0.21, float("inf")], [float("inf")] * 3])
    x = torch.randn(2, 3, 38)
    members = torch.rand(5, 2, 3, 5)
    scaled = encode(x, members, torch.zeros(38), torch.ones(38))
    assert scaled.shape == (2, 3, 48)
    assert torch.isfinite(scaled).all()
    actor = RoutePPO("cpu")
    index, stash = actor.select(scaled, prior, False)
    assert stash is None and index[0] == 1
    logits = safe_logits(-prior, prior)
    assert logits[0].softmax(0)[2] == 0
    assert torch.isfinite(logits.log_softmax(1)).all()
    _, stash = actor.select(scaled, prior, True)
    assert not stash[-1].requires_grad
    stats = actor.update([actor.finish(stash, torch.tensor([True, False]), torch.tensor([0.6, 0.0]))])
    assert stats["selected"] == 1 and np.isfinite(stats["loss"])


def test_route_head_learns_from_executed_choices_and_reloads_exactly():
    from supermimic.badminton.g1_cycle_options import RoutePPO

    torch.manual_seed(372)
    x = torch.zeros(512, 2, 48)
    x[:, 1, 7] = 2.0
    cost = torch.zeros(512, 2)
    net = RoutePPO("cpu")
    assert (net.select(x, cost, False)[0] == 0).all()
    for _ in range(3):
        ids, saved = net.select(x, cost, True)
        net.update([net.finish(saved, torch.ones_like(ids, dtype=torch.bool), ids.float() * 2 - 1)])
    assert (net.select(x, cost, False)[0] == 1).all()
    fresh = RoutePPO("cpu", state=net.state())
    assert (fresh.select(x, cost, False)[0] == 1).all()
    assert torch.equal(net.model(x)[0], fresh.model(x)[0])


def test_router_cannot_get_a_jump_bonus_on_fall_or_missed_return():
    from supermimic.badminton.g1_cycle_options import credit

    hit = torch.tensor([True, False, True, True])
    legal = torch.tensor([True, False, True, False])
    finished = torch.tensor([True, True, False, True])
    fallen = ~finished
    reward = credit(hit, legal, finished, fallen, torch.ones(4), torch.zeros(4))
    flat = credit(hit, legal, finished, fallen, torch.zeros(4), torch.zeros(4))
    assert reward[0] > flat[0] > reward[3] > reward[2]
    assert torch.equal(reward[1:], flat[1:])


def test_training_can_try_attacking_alternatives_without_using_future_outcomes():
    from supermimic.badminton.g1_cycle_branches import candidates

    cost = np.array([0.0, 0.01, 0.026, 0.30])
    goals = np.zeros((4, 14))
    goals[3, [5, 11, 13]] = [2.2, 31.1, -1.8]
    picks = candidates(cost, goals, 57991, 2, 1)
    assert picks == [0, 3]
    all_picks = candidates(cost, goals, 57991, 9, 2)
    assert len(set(all_picks)) == len(all_picks) == 4
    assert candidates(cost, goals, 57991, 1, 0) == [0]


def test_attack_priority_changes_plan_but_cannot_override_the_safety_screen():
    from supermimic.badminton.g1_cycle_picker import rank_cost

    p = np.array([[0.9, 0.8, 0.05, 0.01, 0.0], [0.7, 0.55, 0.29, 0.04, 0.0], [1, 0.6, 0.59, 0.4, 0.1]])
    base = np.array([0.05, 0.12, 0.08])
    assert rank_cost(p, base, 0.65, floor=0.4).argmin() == 0
    costs = rank_cost(p, base, 0.65, floor=0.4, jump=2.5)
    assert costs.argmin() == 1 and np.isinf(costs[-1])
    with pytest.raises(ValueError):
        rank_cost(p, base, 0.65, jump=-1.0)


def test_lazy_weight_loading_preserves_dtype_and_does_not_draw_new_random_weights(tmp_path):
    from supermimic.badminton.g1_cycle import Cycle

    model = Cycle(4).double()
    sample = torch.randn(8, 50, dtype=torch.float64)
    checkpoint = tmp_path / "policy.pt"
    torch.save({"version": 1, "width": 4, "model": model.state_dict(), "goals": {"a": goal()}}, checkpoint)
    rng = torch.random.get_rng_state()
    loaded, goals = Cycle.load(checkpoint)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not loaded.training and goals["a"] == goal()
    assert torch.equal(model(sample), loaded(sample))


def test_forearm_release_brakes_only_at_risk_axes_without_changing_the_input():
    from supermimic.badminton.g1_cycle_follow import (
        ARM,
        STEPS,
        arm_candidates,
        direction,
    )

    limits = np.tile([-2.0, 2.0], (4, 1))
    q = np.array([1.91, -1.98, 0.0, 0.5])
    v = np.array([4.0, -1.0, 0.0, 56.0])
    d = direction(q, v, limits)
    np.testing.assert_array_equal(d, [-1.0, 1.0, 0.0, -1.0])
    u = np.zeros((STEPS, 29))
    result = arm_candidates("right", np.ones(29), u, d)
    assert result.shape == (len(ARM), STEPS, 29)
    np.testing.assert_array_equal(result[0], u)
    assert (result[:, :, :25] == 0.0).all() and (result[:, :, 27] == 0.0).all()
    assert result[:, :, 25].min() < 0 and result[:, :, 26].max() > 0
    assert not u.any() and not result[:, -1].any()


def test_forearm_release_penalizes_actual_wrist_limit_violations():
    from supermimic.badminton.g1_cycle_follow import ARM, STEPS, arm_score

    x = np.zeros((len(ARM), STEPS + 1, 71))
    limits = np.tile([-2.0, 2.0], (29, 1))
    values = arm_score(x, limits, "left")
    assert values[0] == 0 and values.min() == 0
    x[0, 2, 7 + 20] = -2.14
    assert arm_score(x, limits, "left")[0] > 1.0
    assert arm_score(x, limits, "right")[0] == 0


def test_fallen_point_is_reproducible_without_a_post_rally_stance(tmp_path):
    import json

    from supermimic.badminton.g1_cycle_bundle import point_summary

    roll = tmp_path / "play"
    audit = tmp_path / "play_audit"
    roll.mkdir()
    audit.mkdir()
    np.savez(roll / "pair.npz", q=np.zeros((2, 36)), ball=np.ones((2, 6)))
    info = dict(contacts=0, net_crossings=0, fault="fall", duration=1.2, cycles=[])
    report = dict(
        same_grid=True,
        max_motor_q_error=0.0,
        max_ball_error=0.0,
        fault="fall",
        during_falls=[True, False],
        contacts=0,
        net_crossings=0,
    )
    (roll / "metrics.json").write_text(json.dumps(info))
    (audit / "metrics.json").write_text(json.dumps(report))
    assert point_summary(roll)["fault"] == "fall"
    report["max_ball_error"] = 0.001
    (audit / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        point_summary(roll)
    info["fault"] = report["fault"] = "ground"
    report["max_ball_error"] = 0.0
    (roll / "metrics.json").write_text(json.dumps(info))
    (audit / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        point_summary(roll)


def test_shared_wrist_only_fills_a_missing_control_tick():
    from supermimic.badminton.g1_cycle_reach import wrist_stages
    from supermimic.badminton.g1_cycle_wrist import pool_hands

    assert pool_hands({"a_left": [1, 2], "b_left": [3], "c_right": [4]}) == {
        "@left": [1, 2, 3],
        "@right": [4],
    }
    with pytest.raises(ValueError):
        pool_hands({"unknown": [0]})
    standard = SimpleNamespace(keys={"f_left"}, window=4, transfer=True)
    earlier = SimpleNamespace(keys={"f_left"}, window=6, transfer=True)
    pooled = SimpleNamespace(keys={"@left"}, window=4, transfer=False)
    all_stages = [pooled, standard, earlier]
    assert wrist_stages(all_stages, "other_right", "b_right") == []
    assert wrist_stages(all_stages, "other_left", "b_left") == [pooled]
    assert wrist_stages(all_stages, "other_left", "f_left") == [standard, earlier]
    assert wrist_stages(all_stages, "f_left", "b_left") == [standard, earlier]


def test_independent_training_serves_do_not_reuse_seeds():
    from supermimic.badminton.g1_cycle_coverage import jobs

    cfg = SimpleNamespace(seed=5999, zones=["front", "middle", "deep", "loft"], trials=17)
    pairs = jobs(cfg)
    assert set((side, zone) for side, zone, _ in pairs) == {
        (side, zone) for side in (0, 1) for zone in cfg.zones
    }
    assert [seed for _, _, seed in pairs] == list(range(cfg.seed, cfg.seed + cfg.trials))


def test_clustered_comparison_keeps_rejections_and_paired_levels():
    from supermimic.badminton.g1_cycle_evidence import paired

    reference = [
        dict(seed=s, key="k", level=level, initial_ball=[3.0, 1.0, 0.0])
        for s in (5, 6)
        for level in (1.0, 1.6)
    ]
    win = dict(
        chosen="x",
        contact=True,
        return_stable=True,
        bilateral_cycle=True,
        max_joint_excess_rad=0.05,
        fall=False,
    )
    candidate = [dict(r, **win) if r["level"] == 1.0 else r for r in reversed(reference)]
    summary = paired(reference, candidate, samples=22)
    assert (summary["attempts"], summary["seeds"]) == (4, 2)
    assert summary["metrics"]["cycle_01"]["ci95"] == [0.5, 0.5]
    with pytest.raises(ValueError):
        paired(reference, candidate[:-1])
    with pytest.raises(ValueError):
        paired(reference, [*candidate[:-1], candidate[0]])
    with pytest.raises(ValueError):
        paired(reference, [dict(candidate[0], initial_ball=[3.0, 0.0, 0.0]), *candidate[1:]])


def test_both_players_must_land_in_a_stable_match():
    from supermimic.badminton.g1_cycle_evidence import paired

    cycles = [dict(side=i, bilateral_cycle=True) for i in (0, 1)]
    a = dict(key="k", seed=0, opening=[1.0, 0.0], nets=12, cycles=cycles, stable=True)
    result = paired([a], [dict(a, stable=False)], samples=9)
    assert result["metrics"]["both"]["mean_change"] == -1.0
    assert result["metrics"]["stable8"]["mean_change"] == -1.0


def test_joint_shot_selection_couples_approach_and_reply_without_using_future(monkeypatch):
    from supermimic.badminton import g1_cycle_match as match

    player = SimpleNamespace(
        names=["a", "b", "c"],
        joint_choices=3,
        continuation_route_gain=0.42,
        random_target=np.random.default_rng(45),
    )
    calls = []

    def fake(p, other, idx, forecast, at, play, settle, reaction):
        noise = p.random_target.normal()
        calls.append((idx, noise))
        return forecast + noise, dict(continuation=(0.2, 0.9, 0.1)[idx])

    monkeypatch.setattr(match, "request", fake)
    options = [
        (0.04, 120, k, np.full(3, k), None, cost) for k, cost in [(0, 0.0), (0, 0.01), (1, 0.12), (2, 1.25)]
    ]
    chosen, desired, goal, audit = match.choose_request(player, None, options, "pressure", 0.0, 0.1)
    assert [a[0] for a in calls] == [0, 1]
    assert calls[0][1] == calls[1][1]
    assert chosen[2] == 1 and audit["selected_rank"] == 2 and audit["routes_compared"] == 2
    assert goal["continuation"] == 0.9
    gen = np.random.default_rng(45)
    np.testing.assert_array_equal(desired, np.ones(3) + gen.normal())
    assert player.random_target.normal() == gen.normal()


def test_zero_continuation_weight_preserves_intercept_only_policy(monkeypatch):
    from supermimic.badminton import g1_cycle_match as match

    player = SimpleNamespace(joint_choices=3, continuation_route_gain=0.0)
    options = [(0.0, 80, 0, np.ones(3), None, 0.0), (0.0, 80, 1, np.zeros(3), None, 0.1)]
    monkeypatch.setattr(match, "request", lambda p, other, idx, *args: (idx, None))
    choice, command, _, diagnostics = match.choose_request(player, None, options, "pressure", 0.0, 0.1)
    assert choice is options[0] and command == 0 and diagnostics == {}


def test_interpolation_is_bounded_and_applies_only_to_future_servo_references():
    from supermimic.badminton.g1_cycle_field import SupportBlend

    def plan(value):
        q = np.zeros((4, 36))
        q[:, 3] = 1.0 if not value else -1.0
        q[:, 2] = 0.72
        q[:, 8] = value
        return dict(q=q, ctrl=np.full((3, 29), value), v=np.zeros((4, 35)), K=np.zeros((3, 29, 70)))

    base = plan(0.0)
    alternate = plan(0.3)
    p = SimpleNamespace(
        names=["a", "b", "c"],
        docs=[goal(), goal(), dict(goal(), lead=6)],
        points=np.array([[0.0, 0.0, 1.0], [0.16, 0.0, 1.0], [0.18, 0.0, 1.0]]),
        nom=np.tile(base["q"][0], (8, 1)),
        speed=np.zeros((8, 35)),
        K=np.zeros((7, 29, 70)),
        u=np.zeros((7, 29)),
        d=SimpleNamespace(qpos=np.ones(36)),
        step=1,
        book=[base, alternate, plan(0.25)],
    )
    p.nom[:, 0] = 2.0
    law = dict(
        a_endpoint=np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 0.22]),
        b_endpoint=np.array([0.16, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 0.22]),
        b_parent="a",
        c_parent="a",
    )
    blend = SupportBlend(law, 0.8)
    assert blend.apply(p, 0, 2, np.array([-0.3, 0.0, 0.0])) is None
    name, weight, change = blend.apply(p, 0, 2, np.array([0.20, 0.0, 0.0]))
    assert name == "b" and weight == pytest.approx(0.4) and change[0] == pytest.approx(0.064)
    np.testing.assert_array_equal(p.d.qpos, np.ones(36))
    np.testing.assert_allclose(p.u[:, 0], [0.0, 0.0, 0.12, 0.12, 0.12, 0.0, 0.0])
    np.testing.assert_allclose(p.nom[:, 3], 1.0)
    np.testing.assert_allclose(p.nom[:, 0], 2.0)
    np.testing.assert_allclose(alternate["q"][:, 3], -1.0)
    with pytest.raises(ValueError):
        blend.apply(p, 0, 0, np.array([0.1, 0.0, 0.0]))


def test_nearby_contact_ticks_only_use_valid_preparation_and_forecast():
    from supermimic.badminton.g1_cycle_route import arrivals

    grid = np.arange(31, 37)
    path = np.zeros((6, 6))
    path[:, 0] = [0, 0.08, 0.16, 0.24, 0.32, 0.4]
    centres = np.array([[0.24, 0, 0], [0.4, 0, 0], [0.8, 0, 0]])
    first = np.array([33, 34, 31])
    ii, jj, d = arrivals(path, grid, centres, first, 0.2, window=3)
    assert set(zip(ii, jj, strict=True)) == {(0, 2), (0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5)}
    assert len(ii) == len(set(zip(ii, jj, strict=True)))
    np.testing.assert_allclose(d, np.linalg.norm(path[jj, :3] - centres[ii], axis=-1), atol=1.0e-7)
    for a, b in zip(
        arrivals(path, grid, centres, first, 0.2),
        arrivals(path, grid, centres, first, 0.2, window=0),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        arrivals(path, grid, centres, first, 0.2, window=-1)


def test_guided_branches_keep_nearest_and_policy_and_never_execute_invalid():
    from supermimic.badminton.g1_cycle_branches import candidates

    cost = np.array([0.1, 0.22, 0.12, 0.33, 0.44])
    guide = np.array([np.inf, -0.9, 0.5, -0.2, -1.0])
    goals = np.zeros((5, 14))
    for seed in range(10):
        ranks = candidates(cost, goals, seed, 3, guidance=guide)
        assert ranks[:2] == [4, 0] and len(set(ranks)) == 3 and set(ranks) <= set(range(5))
        assert candidates(cost, goals, seed, 1, guidance=guide) == [4]
        assert candidates(cost, goals, seed, 4, guidance=cost)[0] == 0
        assert candidates(cost, goals, seed, 5, guidance=np.full_like(guide, np.inf))[0] == 0
    assert candidates(cost[:1], goals[:1], 777, 2, guidance=guide[:1]) == [0]


def test_retime_approach_preserves_delivered_impulse_and_recovers_on_original_clock():
    from supermimic.badminton.g1_cycle_paths import quicker

    n = 142
    k = 80
    t = np.arange(n + 1) * 0.01
    q = np.zeros((n + 1, 36))
    q[:, 0] = t
    q[:, 3] = np.cos(0.2 * t)
    q[:, 6] = np.sin(0.2 * t)
    v = np.zeros((n + 1, 35))
    v[:, 0] = 1.0
    hits = np.zeros((n + 1, 8))
    hits[k, 0] = 1.0
    recoil = np.zeros((n, 35))
    recoil[k, 7] = 0.8
    source = dict(
        t=t,
        q=q,
        v=v,
        ctrl=t[:-1, None],
        K=np.zeros((n, 2, 3)),
        steps=np.full(n, 20),
        warm=v,
        recoil=recoil,
        hits=hits,
    )
    trial = quicker(source, k, 7)
    np.testing.assert_array_equal(trial["hits"][k - 7], hits[k])
    np.testing.assert_array_equal(trial["recoil"][k - 7], recoil[k])
    np.testing.assert_allclose(trial["q"][k - 7 - 10 :], q[k - 10 :])
    np.testing.assert_allclose(trial["v"][k - 7 - 10 :], v[k - 10 :])
    np.testing.assert_allclose(trial["ctrl"][k - 7 - 10 :], t[k - 10 : -1, None])
    np.testing.assert_allclose(np.linalg.norm(trial["q"][:, 3:7], axis=1), 1.0)
    np.testing.assert_allclose(trial["t"], t[:-7])
    assert trial["v"][:, 0].max() > 1.05
    assert len(trial["K"]) == n - 7 and len(trial["warm"]) == n - 6
    assert np.count_nonzero(trial["recoil"]) == 1 and np.count_nonzero(trial["hits"]) == 1
    assert source["q"].shape == q.shape
    with pytest.raises(ValueError):
        quicker(source, k, 79)

    from supermimic.badminton.g1_cycle_paths import retime_run

    longer = retime_run(source, k, 5)
    np.testing.assert_allclose(longer["t"], np.arange(n + 6) * 0.01)
    np.testing.assert_array_equal(longer["steps"], np.full(n + 5, 20))
    np.testing.assert_array_equal(longer["hits"][k + 5 :], hits[k:])
    np.testing.assert_array_equal(longer["recoil"][k + 5 :], recoil[k:])
    np.testing.assert_allclose(longer["q"][k + 5 - 10 :], q[k - 10 :])
    np.testing.assert_allclose(longer["ctrl"][k + 5 - 10 :], t[k - 10 : -1, None])
    assert np.count_nonzero(longer["recoil"]) == np.count_nonzero(longer["hits"]) == 1
    assert longer["v"][:, 0].min() < 0.95 and np.all(np.diff(longer["q"][:, 0]) > 0.0)
    with pytest.raises(ValueError):
        retime_run(source, k, 0)
    with pytest.raises(ValueError):
        quicker(source, k, -5)


def test_only_train_actions_after_the_swing_and_leave_other_keys_untouched():
    from supermimic.badminton.g1_cycle_rl import Landing, gated_command

    strike = torch.tensor([4, 20, 10, 4])
    active = torch.tensor([True, True, True, False])
    learned = torch.ones(4, 29)
    frozen = torch.full((4, 29), -0.2)
    applied, mask = gated_command(16, strike, 9, frozen, learned, active)
    assert mask.tolist() == [True, False, False, False]
    torch.testing.assert_close(applied[0], learned[0])
    torch.testing.assert_close(applied[1:3], frozen[1:3])
    torch.testing.assert_close(applied[3], learned[3])
    assert Landing.due("ret62_left", 109, 100, 9, {"ret62_left"})
    assert not Landing.due("ret62_left", 108, 100, 9, {"ret62_left"})
    assert not Landing.due("get71_left", 149, 100, 9, {"ret62_left"})


def test_landing_checkpoint_requires_same_policy_timing_and_a_frozen_prefix(tmp_path):
    from supermimic.badminton.g1_cycle_rl import Actor, Landing

    cfg = dict(
        width=195,
        hidden=32,
        std=0.12,
        repeat=4,
        strength=1.28,
        keys=["left"],
        landing_lag=9,
        frozen_prefix="base.pt",
    )
    net = Actor(195, 32, 0.12)
    path = tmp_path / "suffix.pt"
    torch.save(dict(config=cfg, actor=net.state_dict()), path)
    with pytest.raises(ValueError):
        Landing(path, 4, 1.0)
    with pytest.raises(ValueError):
        Landing(path, 2, 1.28)
    obj = Landing(path, 4, 1.28)
    inp = torch.randn(195)
    torch.testing.assert_close(obj.policy.actor(inp), net.actor(inp))
    assert obj.keys == {"left"} and obj.lag == 9
    cfg.update(frozen_prefix=None)
    torch.save(dict(config=cfg, actor=net.state_dict()), path)
    with pytest.raises(ValueError):
        Landing(path, 4, 1.28)


def test_longer_rally_must_preserve_initial_state_and_every_earlier_return():
    from supermimic.badminton.g1_cycle_long import verify

    old = dict(
        key="a",
        seed=1,
        opening=[1, 2, 3],
        stances=[[2, 1]],
        fault="end",
        contacts=1,
        nets=1,
        velocities=[[12, -1, 8]],
        duration=2.0,
        decisions=[dict(side=0, shot="one", impact=0.8)],
    )
    new = dict(
        old,
        fault="ground",
        duration=3.0,
        velocities=old["velocities"] + [[6, 2, 0]],
        contacts=2,
        nets=2,
        decisions=old["decisions"] + [dict(side=1, shot="two", impact=2.3)],
    )
    verify(old, new)
    for other in (
        dict(new, velocities=[[11, -1, 8], [6, 2, 0]]),
        dict(new, duration=1.9),
        dict(new, seed=2),
        dict(new, opening=[2, 2, 3]),
        dict(new, decisions=[]),
        dict(new, nets=0),
    ):
        with pytest.raises(ValueError):
            verify(old, other)
    with pytest.raises(ValueError):
        verify(dict(old, fault="ground"), new)


def test_dont_count_a_timed_stop_as_completed_or_missing_serve_as_success():
    from supermimic.badminton.g1_cycle_evidence import paired

    jumps = [dict(side=i, bilateral_cycle=True) for i in (0, 1)]
    row = dict(
        seed=22,
        key="receive",
        opening=[2.0, 0.0, 2.4, -4.0, 0.0, 9.0],
        nets=22,
        stable=True,
        cycles=jumps,
        fault="end",
    )
    old = [row, dict(row, seed=23, nets=0, cycles=[], fault="ground")]
    new = [dict(row, nets=24, fault="ground"), dict(row, seed=23, nets=12, stable=False, fault="fall")]
    metrics = paired(old, new, samples=16)["metrics"]
    assert metrics["timeout"]["reference"] == 1
    assert metrics["stable8"]["reference"] == 1
    assert metrics["finished8"]["reference"] == 0 and metrics["finished8"]["candidate"] == 1
    assert metrics["finished20"]["candidate"] == 1
    assert metrics["finished_both"]["reference"] == 0 and metrics["finished_both"]["candidate"] == 1
    assert metrics["unreturned"]["reference"] == 1


def test_joint_brake_predicts_outward_overshoot_without_editing_state_or_weakening_stronger_braking():
    from supermimic.badminton.g1_cycle_brake import JointBrake

    low, high = np.full(6, -1.0), np.ones(6)
    q = np.array([0.96, -0.96, 0.96, 0.1, 1.14, 0.995])
    v = np.array([21.0, -21.0, -3.0, 20.0, -10.0, 22.0])
    u = np.array([3.0, -3.0, 2.0, 4.0, -2.0, -8.0])
    original = np.stack([q, v, u])
    damper = JointBrake(low, high, np.ones(6) * 0.02, np.ones(6) * 1.5, 0.7, 0.009)
    updated = damper(q, v, u)
    assert updated[0] < q[0] + 0.02 * v[0]
    assert updated[0] == -updated[1]
    np.testing.assert_array_equal(updated[2:], u[2:])
    np.testing.assert_array_equal(np.stack([q, v, u]), original)


def test_joint_brake_disabled_passthrough_and_limits():
    from supermimic.badminton.g1_cycle_brake import JointBrake

    m = np.ones(3)
    d = JointBrake(-m, m, m, m, 0.0, 0.009)
    np.testing.assert_array_equal(d(m, m * 12, m * 3), m * 3)
    for gain, lead in [(-0.2, 0.01), (1.1, 0.01), (0.6, 0.023), (0.2, 0.0)]:
        with pytest.raises(ValueError):
            JointBrake(-m, m, m, m, gain, lead)


def test_transition_credit_stops_at_a_time_limit_and_keeps_a_failed_attempt():
    from supermimic.badminton.g1_cycle_transition import examples

    meta = {"one": np.arange(12) + 1.0, "two": np.arange(12) + 1.0}
    event = dict(
        shot="one",
        side=0,
        decision_s=0.1,
        impact=1.2,
        start=0.5,
        free=1.7,
        predicted=[1, 2, 3, 4, 5, 6],
        gap=0.1,
        requested=[6.0, 0.0, 4.0],
    )
    second = dict(event, shot="two", side=1, decision_s=1.29, impact=2.4, start=1.7, free=2.9)
    miss = dict(event, side=0, decision_s=2.47, start=2.8, impact=3.4, free=3.9)
    hit = dict(planned=True, stable=True, legal=True, bilateral_cycle=True)
    r = dict(seed=7, decisions=[event, second, miss], cycles=[hit, hit], nets=2, stable=False, fault="fall")
    rows = list(examples(r, meta))
    assert [r[0] for r in rows] == [7, 7, 7]
    assert rows[0][2].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert rows[2][2].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    earlier = list(examples(dict(r, fault="end"), meta))
    assert len(earlier) == 1
    assert np.array_equal(earlier[0][1], rows[0][1])


def test_transition_features_exclude_unseen_flight_and_post_action_measurements():
    from supermimic.badminton.g1_cycle_transition import encode

    meta = {"one": np.arange(12) + 1.0, "two": np.arange(12) + 1.0}
    event = dict(
        shot="one",
        decision_s=0.1,
        impact=1.2,
        start=0.5,
        approach=0.2,
        free=1.7,
        predicted=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        gap=0.1,
        requested=[6.0, 0.0, 4.0],
    )
    x = encode(event, None, None, meta)
    extra = dict(event, state=[222.0] * 6, hit=1.0, outgoing=[30.0, 1.0, 0.5], free=1e3)
    assert np.array_equal(x, encode(extra, None, None, meta))
    assert not np.array_equal(x, encode(dict(event, gap=0.15), None, None, meta))
    assert not np.array_equal(x, encode(event, None, dict(event, shot="two"), meta))


def test_variety_prior_counts_visited_xyz_not_aliases_or_hidden_positions():
    from supermimic.badminton.g1_cycle_diversity import repetition

    history = [np.array([3.0, 0.5, 1.6, 1.0, 2.0, 3.0])]
    options = np.array([[3.0, 0.5, 1.6], [3.0, 0.5, 1.6], [5.0, -2.0, 1.6], [3.0, 0.5, 2.5]])
    base = repetition(options, [])
    assert np.array_equal(base, np.zeros(4))
    score = repetition(options, history)
    assert score[0] == score[1] > score[3] > score[2] >= 0.0
    assert repetition(options, history * 3)[0] > score[0]
    assert np.array_equal(repetition(options, history * 40), repetition(options, history * 9))
    assert np.array_equal(repetition(options, [np.r_[history[0][:3], -9.0, 50.0, 9.0]]), score)


def test_diversity_uses_actual_launches_and_keeps_short_unsuccessful_rallies():
    from supermimic.badminton.g1_cycle_diversity import metrics

    c = dict(
        side=0,
        planned=True,
        shot="long_a",
        approach_m=1.0,
        root_at_launch=[3.0, 0.8, 0.87],
        legal=True,
        bilateral_cycle=True,
    )
    q = dict(c, side=1, shot="wide_b", root_at_launch=[-3.0, -0.4, 0.85])
    t = dict(c, shot="tiny", approach_m=0.3, root_at_launch=[4.0, -1.1, 0.7])
    row = dict(stable=True, nets=9, fault="ground", cycles=[c, q, c, q, c, q, t, q, c])
    assert metrics(row)["large"] == 8
    assert metrics(row)["both_wide"] == 0
    t["approach_m"] = 1.5
    assert metrics(row)["both_wide"] == 0
    row["cycles"][1] = dict(q, root_at_launch=[-2.0, 1.0, 0.7])
    assert metrics(row)["both_wide"] == 1
    assert metrics(dict(row, fault="end"))["both_wide"] == 0
    assert metrics(dict(row, cycles=[], nets=0))["large"] == 0


def test_duel_scores_legal_ground_net_out_and_fall_and_no_winner_on_timeout():
    from supermimic.badminton.g1_cycle_duel import adjudicate

    q = np.zeros((2, 36))
    q[:, 2] = 0.76
    row = dict(fault="ground", hits=[dict(side=0)], net_crossings=1)
    assert adjudicate(row, q, [6.70, 2.59, 0.012], 1) == (0, "inside")
    assert adjudicate(row, q, [0.1, 2.61, 0.012], 1) == (1, "outside")
    assert adjudicate(dict(row, net_crossings=0), q, [2.0, 1.0, 0.012], 1)[0] == 1
    assert adjudicate(dict(row, fault="double_hit"), q, [1.0, 0.0, 2.0], 1)[0] == 1
    assert adjudicate(dict(row, fault="net"), q, [0.0, 1.0, 0.7], 1)[0] == 1
    assert adjudicate(dict(row, fault="end"), q, [2.0, 1.0, 2.0], 1)[0] is None
    assert adjudicate(dict(row, hits=[], net_crossings=0), q, [2.5, -1.0, 0.012], 1) == (0, "feed_miss")
    assert adjudicate(dict(row, hits=[], net_crossings=0), q, [7.0, -1.0, 0.012], 1)[0] is None
    q[1, 2] = 0.12
    assert adjudicate(dict(row, fault="fall"), q, [2.0, 1.0, 2.0], 1) == (0, "fall")


def test_duel_candidate_prediction_and_side_symmetry_use_only_a_requested_velocity():
    from supermimic.badminton.g1_cycle_duel import project
    from supermimic.badminton.g1_rally import Air
    from supermimic.badminton.video_flight import DRAG

    starts = np.array([[-4.7, 0.3, 2.5], [-2.9, -0.7, 1.1]])
    speed = np.array([[42.0, -4.4, -2.1], [10.2, 0.9, 12.2]])
    result = project(starts, speed, DRAG)
    for i in range(2):
        flight = Air(0.0, starts[i], speed[i])
        end, why = flight.fault()
        assert why == "ground"
        np.testing.assert_allclose(result[i, :2], flight.state(end)[:2], atol=0.035)
        assert abs(result[i, 2] - end) < 0.008
        assert abs(result[i, 3] - flight.state(flight.net())[2]) < 0.02
    reflected = project(starts * [-1.0, 1.0, 1.0], speed * [-1.0, 1.0, 1.0], DRAG)
    np.testing.assert_allclose(reflected, result * [-1.0, 1.0, 1.0, 1.0])


def test_duel_credit_is_side_specific_and_a_terminal_failure_counts():
    from supermimic.badminton.g1_cycle_duel import credit

    row = dict(
        winner=1,
        fault="ground",
        nets=1,
        side_ok=[False, True],
        cycles=[dict(legal=True, stable=False, bilateral_cycle=False, approach_m=0.35)],
        decisions=[dict(side=1, shot="a"), dict(side=0, shot="b")],
    )
    values = credit(row, win=1.5)
    assert values[0] > 1.5 and values[1] < -1.5
    longer = dict(
        row,
        cycles=row["cycles"] + [dict(legal=True, stable=True, bilateral_cycle=True, approach_m=1.3)],
        winner=0,
        nets=2,
        side_ok=[True, True],
    )
    assert credit(longer, win=1.5)[1] > values[0]


def test_duel_offers_have_no_input_from_opponents_plans_and_scatter_is_not_a_ball_command():
    from supermimic.badminton.g1_cycle_duel import DIRECTIONS, WIDTH, Duel, DuelNet
    from supermimic.badminton.video_flight import DRAG

    p = SimpleNamespace(
        hand="left",
        d=SimpleNamespace(qpos=np.array([-3.8, 0.15, 0.74])),
        docs=[
            dict(
                lead=110, follow=72, point=[-4.9, -0.92, 2.45], home=[-3.65, -0.5], outgoing=[42.0, 2.0, -2.0]
            )
        ],
        step=8,
    )
    choices = [(0.18, 172, 0, np.array([-4.84, -1.0, 2.42, -2.0, 2.0, -4.0]), None, -0.5)]
    pos = np.array([3.5, 0.1])
    player = Duel(DuelNet(), routes=3, collect=True)
    player.reset(82)
    picked, command, aim, audit = player.choose(p, pos, choices, DRAG)
    assert picked is choices[0]
    assert command.shape == (3,) and "receiver" not in aim
    assert audit["duel_alternatives"] == len(DIRECTIONS)
    batch = player.rollout[0]
    assert batch["state"].shape == (len(DIRECTIONS), WIDTH)
    assert np.isfinite(batch["state"]).all()
    assert abs(batch["logp"] - torch.tensor(batch["prior"]).log_softmax(0)[batch["choice"]].item()) < 1.0e-5
    player.reset(82)
    assert len(player.rollout) == 0
    np.testing.assert_allclose(command, player.choose(p, pos, choices, DRAG)[1])


def test_arena_ppo_checks_behavior_probabilities_and_masks_padded_actions():
    from supermimic.badminton.g1_cycle_arena import pack, update
    from supermimic.badminton.g1_cycle_duel import WIDTH, DuelNet

    torch.manual_seed(762)
    net = DuelNet()
    samples = []
    for j in range(36):
        c = 3 if j % 2 else 5
        x = torch.randn(c, WIDTH)
        prior = torch.randn(c)
        choice = j % c
        with torch.no_grad():
            vals, value = net(x, prior)
        samples.append(
            dict(
                state=x.numpy(),
                prior=prior.numpy(),
                choice=choice,
                logp=vals.log_softmax(0)[choice].item(),
                value=value.item(),
                target=np.float64(j % 4),
            )
        )
    batch = pack(samples)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00086)
    before = net.actor[-1].weight.clone()
    report = update(net, opt, batch, epochs=4)
    assert report["count"] == 36 and np.isfinite(report["kl"])
    assert not torch.equal(before, net.actor[-1].weight)
    samples[2]["logp"] -= 0.2
    with pytest.raises(ValueError, match="behavior"):
        update(net, opt, pack(samples), epochs=1)
    samples[3]["choice"] = 3
    with pytest.raises(ValueError, match="action"):
        pack(samples)


def test_duel_side_swap_does_not_credit_easy_feeds_or_expired_games_as_decisive():
    from supermimic.badminton.g1_cycle_contest import compare

    def make(k, w):
        return dict(
            key="get",
            seed=k,
            winner=w,
            decision="inside" if w is not None else "end",
            opening=[3.0, 0.2, 1.5, -16.0, 1.0, 8.0],
            stances=None,
            side_ok=[True, True],
            cycles=[],
            nets=1,
        )

    near = [make(5, 0), make(10, 0), make(11, None)]
    far = [make(5, 0), make(10, 1), make(11, None)]
    result = compare(near, far, draws=12)
    assert result["pairs"] == 3 and result["timeouts"] == 2
    assert result["wins"] == [3, 1]
    assert result["sweeps"] == [1, 0]
    assert result["split"] == 1
    assert result["games"] == 6
    with pytest.raises(ValueError):
        compare(near, far[1:], draws=12)
    with pytest.raises(ValueError):
        compare(near, far[:-1] + [dict(far[-1], opening=[2.0] * 6)], draws=12)


def test_wrist_ranges_are_on_racket_side_and_end_at_contact():
    from supermimic.badminton.g1_cycle_measure import wrist_range

    q = np.zeros((5, 36))
    t = np.arange(5) * 0.1
    q[:, 7 + 19] = [0.0, 1.2, 0.3, 0.9, 1.7]
    q[:, 7 + 27] = [-1.0, 1.0, -0.3, 0.2, 0.4]
    left = wrist_range(t, q, 0.301, "left", 0.2)
    right = wrist_range(t, q, 0.301, "right", 0.2)
    np.testing.assert_allclose(left, [0.6, 0.0, 0.0])
    np.testing.assert_allclose(right, [0.0, 0.5, 0.0])
    with pytest.raises(ValueError):
        wrist_range(t, q, 0.3, "unknown", 0.2)


def test_checked_strokes_require_a_landing_after_the_same_contact_and_the_same_grid():
    from supermimic.badminton.g1_cycle_measure import check

    info = {"hits": [dict(side=0, time=1.0)], "cycles": [dict(side=0, time=1.0, bilateral_cycle=True)]}
    obj = dict(
        same_grid=True,
        max_ball_error=0.0,
        max_motor_q_error=0.0,
        recovery_error=0.0,
        strokes=[dict(side=0, time=1.0, jump=dict(takeoff_s=0.8, landing_s=1.1))],
    )
    check(info, obj)
    for bad in [
        dict(obj, same_grid=False),
        dict(obj, strokes=[]),
        dict(obj, max_ball_error=0.01),
        dict(obj, strokes=[dict(side=0, time=1.0, jump=dict(takeoff_s=0.9, landing_s=0.99))]),
    ]:
        with pytest.raises(ValueError):
            check(info, bad)


def test_access_report_keeps_timing_separate_from_spatial_gaps_and_filtering():
    from supermimic.badminton.g1_cycle_access import classify

    path = np.c_[np.arange(5), np.zeros((5, 5))]
    centre = np.array([[2.1, 0.0, 0.0]])
    assert classify(path, centre, np.array([2]), 0.3) == "risk_filter"
    assert classify(path, centre, np.array([14]), 0.3) == "short_12"
    assert classify(path, centre, np.array([15]), 0.3) == "short_more"
    assert classify(path, centre + 1.0, np.array([2]), 0.3) == "coverage"
    assert classify(path[:0], centre, np.array([0]), 0.3) == "no_time"
    assert classify(path, centre[:0], np.empty(0, int), 0.3) == "coverage"


def test_access_matches_reported_measurement_under_delayed_sensor_and_rejects_changed_data():
    from supermimic.badminton.g1_cycle_access import observation
    from supermimic.badminton.g1_cycle_sensor import Sensor
    from supermimic.badminton.g1_rally import Air

    sensor = Sensor(0.002, 2, 1, 0.0, 0.012, 8)
    ball = np.array([2.0, 0.1, 1.4, -9.0, 1.2, 6.0])
    air = Air(0.0, ball[:3], ball[3:], drag=0.213)
    history = sensor.start(614)
    for k, p in enumerate(air.state(np.arange(12) * 0.01)):
        state = history.read(k, p[:3])
    row = dict(initial_ball=ball, seed=614, physical_drag=0.213, samples=history.n, estimated_state=state)
    tick, drag = observation(row, sensor, 7)
    assert tick == 11 and np.isclose(drag, history.drag)
    with pytest.raises(ValueError, match="sensor"):
        observation(dict(row, estimated_state=state + 0.01), sensor, 7)


def test_grouped_opening_training_controls_for_the_same_start_only():
    from supermimic.badminton.g1_cycle_arena import games, group_advantages
    from supermimic.badminton.g1_cycle_duel import Duel

    items = list(games(8, 684, 1.65, 4))
    assert len(items) == 8 and len(set(items)) == 8
    assert len({s[:-1] for s in items[:4]}) == 1
    assert [s[-1] for s in items[:4]] == [0, 1, 2, 3]
    assert items[0][1] + 1 == items[4][1]
    with pytest.raises(ValueError):
        list(games(7, 684, 1.65, 4))
    sampler = Duel(None, collect=True)

    def draw(i):
        sampler.replica = i
        sampler.reset(5321)
        return sampler.random.uniform()

    assert draw(0) == np.random.default_rng(5321).uniform()
    assert draw(1) != draw(0) and draw(1) == draw(1)
    point = dict(seed=5, opening=True, side=0, state=np.zeros((2, 40)), prior=np.zeros(2), value=0.25)
    batch = [dict(point, replica=i, target=t) for i, t in enumerate([3.0, 2.0, 1.0])]
    late = dict(batch[-1], opening=False, target=2.25)
    adv, n = group_advantages(batch + [late])
    assert n == 1
    np.testing.assert_allclose(adv.numpy(), [1.5, 0.0, -1.5, 2.0])
    assert batch[1]["target"] == 2.0
    with pytest.raises(ValueError, match="Repeated"):
        group_advantages(batch + [batch[-1]])
    with pytest.raises(ValueError, match="Inconsistent"):
        group_advantages([batch[0], dict(batch[1], side=1)])


def test_competition_summary_keeps_timeouts_and_a_winner_of_zero():
    from supermimic.badminton.g1_cycle_bundle import batch_summary

    row = dict(cycles=[], stable=True, nets=1)
    got = batch_summary(dict(matches=[dict(row, winner=s) for s in (0, 1, 0, None)]))
    assert got["wins"] == [2, 1] and got["undecided"] == 1 and got["count"] == 4
    assert "wins" not in batch_summary(dict(matches=[row]))
    with pytest.raises(ValueError):
        batch_summary(dict(matches=[dict(row, winner=-1)]))


def test_rally_credit_needs_a_legal_opposite_reply_and_never_replaces_the_point():
    from supermimic.badminton.g1_cycle_duel import credit

    def row(side=1, legal=True):
        hit = dict(side=0, legal=True, bilateral_cycle=False, stable=True, approach_m=1.0)
        return dict(
            decisions=[dict(side=0, shot="left"), dict(side=side, shot="next")],
            cycles=[hit, dict(hit, side=side, legal=legal, bilateral_cycle=True)],
            winner=1,
            side_ok=[True, True],
        )

    for a in (row(0), row(1, False)):
        assert credit(a, reply=1.0) == credit(a)
    a = row()
    assert credit(a, reply=2.0)[0] == pytest.approx(credit(a)[0] + 2.7)
    assert credit(a, reply=2.0)[1] == credit(a)[1]
    assert credit(a, reply=2.0)[0] < credit(dict(a, winner=0), reply=2.0)[0]


@pytest.mark.parametrize("side", [0, 1])
def test_partner_aim_does_not_read_teachers_and_decodes_a_physical_request(side):
    from supermimic.badminton.g1_cycle_partner import (
        Partner,
        axes,
        cluster,
        encode,
        intended_position,
    )
    from supermimic.badminton.video_flight import shoot

    pose = np.array([(1.0 - 2 * side) * 3.8, -0.34, -0.056])
    y = np.array([0.19, 0.21, 1.2, 1.14])
    target = intended_position(side, pose, y)
    np.testing.assert_allclose(axes(side, pose[2]) @ (target[:2] - pose[:2]), y[:2])
    data = np.vstack([y, y, y + 1.0, y + 1.0])
    centroids = cluster(data, 4, np.random.default_rng(43))
    assert len(centroids) == 2
    np.testing.assert_allclose(centroids.mean(0), y + 0.5)
    forecast = np.array([(2 * side - 1.0) * 4.2, 0.18, 1.9, 1.0, 0.0, -2.0])
    v = shoot(target - forecast[:3], y[3], steps=32)
    doc = dict(goal(), outgoing=v)
    p = Partner.__new__(Partner)
    p.limit = 2
    p.predict = lambda x: (np.array([[0.6, 0.4]]), np.array([[y * [1, 1, 1, 0], y]]))
    before = encode(side, forecast, doc, pose, 0.7, 0.06)
    after = encode(side, forecast, dict(doc, receiver="hidden", busy=float("nan")), pose, 0.7, 0.06)
    assert before.shape == (29,)
    np.testing.assert_array_equal(before, after)
    actual, info = p.choose(side, doc, pose, forecast, 0.7, 0.06)
    np.testing.assert_allclose(actual, v)
    assert info["rank"] == 1 and "receiver" not in info
    p.limit = 1
    assert p.choose(side, doc, pose, forecast, 0.7, 0.06)[1] is None


def test_nonprivileged_rally_value_uses_nominal_request_not_contact_or_future():
    from supermimic.badminton.g1_cycle_rally import sample, unique_examples
    from supermimic.badminton.g1_cycle_sequence import describe

    doc = dict(goal(), incoming=[-12.0, 2.0, 1.0], outgoing=[13.0, 0.0, 6.0])
    meta = dict(own=describe(doc))
    event = dict(
        side=0,
        shot="own",
        gap=0.08,
        decision_s=0.13,
        time=0.0,
        impact=0.87,
        predicted=[-3.0, 0.4, 2.0, 1.0, 0.0, -3.0],
        nominal_request=[14.0, -1.0, 7.0],
        requested=[10.0, 1.0, 4.0],
        aim=dict(flight=1.45, receiver="private"),
    )
    row = dict(
        seed=9,
        decisions=[event],
        stances=[{}, dict(start=[4.0, 0.7], yaw=0.086)],
        nets=0,
        cycles=[],
        stable=False,
    )
    other = dict(
        row,
        decisions=[dict(event, requested=[0.0, 0.0, 0.0], aim=dict(flight=1.45))],
        nets=4,
        cycles=[dict(bilateral_cycle=True)],
        stable=True,
    )
    a, b = [next(sample(r, meta)) for r in (row, other)]
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[2], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(b[2], [1, 1, 1, 0, 1, 0])
    unique = unique_examples()
    assert len(list(unique(row, meta))) == 1
    assert not list(unique(row, meta))
    replied = dict(
        other, cycles=[{"side": 0, "bilateral_cycle": False}, {"side": 1, "bilateral_cycle": True}]
    )
    assert not list(sample(dict(replied, fault="end"), meta, reply=True))
    _, x, labels = next(sample(replied, meta, reply=True))
    np.testing.assert_array_equal(x, a[1])
    np.testing.assert_array_equal(labels, [1, 1, 1, 0, 1, 0])
    assert next(sample(other, meta, reply=True))[2][4] == 0
    assert next(sample(dict(replied, nets=5, fault="end"), meta, reply=True))[2][3] == 1
    assert len(list(unique(other, meta))) == 1


def test_recovery_snapshot_preserves_lag_and_controls_and_holds_out_whole_serves(tmp_path):
    from supermimic.badminton.g1_cycle_recovery import WIDTHS, Recovery, split

    seeds = np.arange(5, 11)
    hard = seeds <= 6
    train, valid = split(seeds, hard, 0.55)
    assert not (train * valid).any() and train[1] > 0.55 and valid[0] == 0.5
    assert np.all(split(seeds + 10000, hard, 0.55)[1] == valid)
    with pytest.raises(ValueError, match="Duplicate"):
        split(seeds % 2, hard, 0.5)
    bank = SimpleNamespace(names=["alone"], docs=dict(alone=dict(goal(), follow=40)))
    data = {k: np.zeros((6, v)) for k, v in WIDTHS.items()}
    lag = 9 + seeds % 4
    data.update(
        seed=seeds,
        fell=hard,
        stable=~hard,
        lag=lag,
        age=lag + 7,
        response=np.ones(6),
        name=np.repeat("alone", 6),
    )
    data["q"][:, 3] = 1.0
    data["goal"][:] = goal()["point"]
    data["finish"][:] = goal()["finish_home"]
    data["previous"][:, 0] = seeds
    path = tmp_path / "starts.npz"
    np.savez(path, **data)
    r = Recovery([path], bank, "cpu", 9, 4, 0.4)
    val = r.sample(False, 4, 122)
    assert val["seed"].tolist() == [5, 10, 5, 10]
    assert val["previous"][:, 0].tolist() == val["seed"].tolist()
    assert (val["age"] == val["lag"] + 7).all()
    assert set(r.sample(True, 400, 121)["seed"].tolist()) == {6, 7, 8, 9}
    np.savez(path, **dict(data, lag=lag + 1))
    with pytest.raises(ValueError, match="clock"):
        Recovery([path], bank, "cpu", 9, 4, 0.4)


def test_scan_is_bounded_even_if_observations_drop_and_never_spends_prep_time_twice():
    from supermimic.badminton.g1_cycle_sensor import Sensor

    old = Sensor(refresh=12)
    new = Sensor(refresh=12, scan_gap=3)
    assert old.recheck(7, 7, None) == 19 and old.recheck(7, 10, None) == 10
    assert new.recheck(7, 7, None) == 10
    assert new.recheck(7, 10, 18, 4) == 12
    assert new.recheck(7, 12, 18, 4) == 12
    assert new.recheck(7, 10, 100) == 19
    tick = 7
    for _ in range(9):
        tick = new.recheck(7, tick, None)
    assert tick == 19
    assert new.recheck(98, 101, None) == 104
    assert new.recheck(98, 109, None) == 110
    with pytest.raises(ValueError):
        Sensor(refresh=0, scan_gap=1)


def test_fall_example_can_end_without_a_recovery_only_after_independent_confirmation():
    from supermimic.badminton.g1_cycle_measure import check

    row = dict(fault="fall", hits=[], cycles=[])
    report = dict(
        fault="fall",
        strokes=[],
        during_falls=[False, True],
        same_grid=True,
        max_motor_q_error=0.0,
        max_ball_error=0.0,
    )
    check(row, report)
    for other in (
        dict(report, fault="ground"),
        dict(report, during_falls=[False, False]),
        dict(report, recovery_error=0.0),
    ):
        with pytest.raises(ValueError):
            check(row, other)
    with pytest.raises(ValueError):
        check(dict(row, fault="ground"), report)


def test_mixed_snapshot_keeps_tracking_error_and_uses_the_executed_motions_clock(tmp_path):
    from supermimic.badminton.g1_cycle_recovery import WIDTHS, Recovery
    from supermimic.badminton.g1_cycle_snapshots import local_snapshot

    common = np.array([0.75, -0.31])
    a = dict(goal(), follow=34)
    b = dict(goal(), lead=25, follow=83, point=[-2.3, 0.15, 1.14])
    src = {k: np.zeros(v) for k, v in WIDTHS.items()}
    src["q"][3] = 1.0
    src["q"][:3] = [-2.32, 0.15, 0.71]
    src["goal"][:] = b["point"]
    src["finish"][:] = b["finish_home"]
    src["offset"][:] = [0.01, -0.009]
    src["forecast"][:] = [*b["point"], -0.38, -0.22, -0.14]
    ref = local_snapshot(src, common)
    for key in ("q", "goal", "finish", "offset", "forecast"):
        np.testing.assert_allclose(src[key][:2] - ref[key][:2], common)
        np.testing.assert_array_equal(src[key][2:], ref[key][2:])
    assert np.isclose(src["q"][0] - src["goal"][0], -0.02)
    assert np.isclose(ref["q"][0] - ref["goal"][0], -0.02)
    bank = SimpleNamespace(names=["b", "a"], docs=dict(b=b, a=a))
    data = {key: np.stack([src[key]] * 4) for key in WIDTHS}
    data["goal"][0] = a["point"]
    data.update(
        name=["a", "b", "b", "other"],
        seed=[5, 10, 11, 12],
        age=[16, 35, 36, 8],
        lag=[9, 10, 11, 9],
        response=np.zeros(4),
        stable=np.ones(4, dtype=bool),
        fell=np.zeros(4, dtype=bool),
    )
    p = tmp_path / "starts.npz"
    np.savez(p, **data)
    recovery = Recovery([p], bank, "cpu", 9, 4, 0.4)
    assert recovery.steps == 74
    assert list(recovery.sample(False, 2, 0)["motion"]) == [1, 0]
    assert recovery.sample(True, 8, 0)["motion"].sum() == 0
    with pytest.raises(ValueError, match="movement mismatch"):
        np.savez(p, **dict(data, name=["b", "a", "b", "other"]))
        Recovery([p], bank, "cpu", 9, 4, 0.4)


def test_training_dataset_checks_labels_and_holds_out_whole_points(tmp_path):
    from supermimic.badminton.g1_cycle_rally import LABELS, REPLY_LABELS
    from supermimic.badminton.g1_cycle_sequence import load_dataset, split_groups

    seeds = np.repeat(np.arange(219, dtype=np.int64), 2)
    x = np.arange(3 * len(seeds), dtype=np.float32).reshape(-1, 3)
    y = (x[:, [0, 1, 2, 1, 2, 0]] % 2).astype("f")
    _, _, valid, counts = split_groups(seeds, x, y, 460)
    assert np.array_equal(valid[::2], valid[1::2]) and counts["seeds"] == 219
    path = tmp_path / "rows.npz"
    data = dict(seed=seeds, inputs=x, targets=y, points=460, labels=LABELS)
    np.savez(path, **data, valid=valid.numpy())
    a, b, c, d = load_dataset(path, LABELS)
    assert np.array_equal(a, x) and np.array_equal(b, y)
    assert torch.equal(valid, c) and counts == d
    with pytest.raises(ValueError, match="labels"):
        load_dataset(path, REPLY_LABELS)
    np.savez(path, **data, valid=~valid.numpy())
    with pytest.raises(ValueError, match="groups"):
        load_dataset(path, LABELS)


def test_overhead_incentive_requires_a_high_lift_and_long_enough_flight():
    from supermimic.badminton.g1_cycle_rally import overhead

    v = np.array([12.0, 1.0, 15.8])
    t = dict(predicted_intercept=np.array([4.2, -0.5, 2.5]), flight=1.55)
    assert overhead(v, t) == pytest.approx(1.0)
    assert overhead(v, dict(t, flight=0.7)) == 0.0
    assert overhead(v, dict(t, predicted_intercept=[4.2, -0.5, 1.8])) == 0.0
    assert overhead(v - [0.0, 0.0, 6.0], t) == 0.0


def test_demonstration_bonus_requires_an_observed_legal_jump_in_window():
    from supermimic.badminton.g1_cycle_partner import jump_credit

    miss = dict(legal=False, bilateral_cycle=False)
    done = dict(legal=True, bilateral_cycle=True)
    game = dict(nets=5, cycles=[miss, miss, done, done, miss])
    assert jump_credit(game, 0) == pytest.approx(0.35)
    assert jump_credit(game, 1) == pytest.approx(1.0)
    assert jump_credit(game, 3) == 0.0
    assert jump_credit(dict(game, nets=2), 1) == 0.0
    assert jump_credit(dict(game, cycles=[miss, dict(done, legal=False)]), 0) == 0.0


def test_duel_can_steer_ranked_student_intents_without_requerying_a_teacher():
    from supermimic.badminton.g1_cycle_duel import DIRECTIONS, Duel, DuelNet
    from supermimic.badminton.video_flight import DRAG

    step = (0.1, 150, 0, np.array([-2.65, -0.1, 1.2, -6.0, 2.0, -5.0]), None, -0.2)
    v = np.array([13.0, -0.1, 16.5])
    doc = dict(lead=51, follow=115, point=step[3][:3], home=[-3.6, -0.5], outgoing=[12.5, 0.0, 16.0])

    def ranked(actor, side, choices, now, elapsed):
        assert choices[0] is step and now == 1.09 and elapsed == 0.09 and side == 0
        return [
            (step, v, dict(cluster=7), dict(rally_value=0.89), -0.8),
            (step, v * 1.08, dict(cluster=8), dict(rally_value=0.62), 0.5),
        ]

    p = SimpleNamespace(
        hand="left",
        d=SimpleNamespace(qpos=np.array([-3.6, -0.5, 0.74])),
        docs=[doc],
        step=109,
        partner=object(),
        rally=SimpleNamespace(ranked=ranked),
    )
    player = Duel(DuelNet(), routes=2)
    choice, requested, goal, audit = player.choose(
        p, np.array([3.7, 0.1]), [step], DRAG, now=1.09, elapsed=0.09
    )
    assert choice is step and goal["student_cluster"] == 7
    assert audit["rally_value"] == 0.89 and audit["duel_alternatives"] == 2 * len(DIRECTIONS)
    assert audit["duel_steer"] == 0
    np.testing.assert_allclose(requested, v)


def test_incoming_intent_context_uses_observations_and_respects_mirrored_axes():
    from supermimic.badminton.g1_cycle_partner import arrival_context

    state = np.array([1.91, 0.52, 2.64, -11.5, 0.52, 1.7])
    pose = np.array([3.6, -0.2, 0.14])
    a = arrival_context(0, pose, state, 0.16, 0.219, False)
    b = arrival_context(1, pose * [-1, 1, -1], state * [-1, 1, 1, -1, 1, 1], 0.16, 0.219, False)
    assert a.shape == (11,) and a.dtype == np.float32
    np.testing.assert_allclose(a, b)
    assert not np.array_equal(a, arrival_context(0, pose, state, 0.16, 0.219, True))
    with pytest.raises(ValueError):
        arrival_context(0, pose, state, -0.04, 0.219, False)


def test_competitive_movement_credit_needs_the_measured_stable_recovery():
    from supermimic.badminton.g1_cycle_duel import athletic, credit

    move = dict(side=0, legal=True, stable=True, approach_m=3, bilateral_cycle=True)
    assert athletic(move) == pytest.approx(1.0)
    assert athletic(dict(move, stable=False)) == 0
    assert athletic(dict(move, legal=False)) == 0
    assert athletic(dict(move, bilateral_cycle=False, approach_m=0.05)) == 0
    row = dict(
        decisions=[dict(side=0, shot="lift"), dict(side=1, shot="smash")],
        cycles=[dict(move, approach_m=0.1, bilateral_cycle=False), dict(move, side=1)],
        winner=1,
        side_ok=[True, True],
    )
    a = credit(row)
    b = credit(row, agility=1)
    assert b[0] - a[0] == pytest.approx(0.65)
    assert b[1] - a[1] == pytest.approx(1)
    row["cycles"][1]["stable"] = False
    assert credit(row, agility=1) == credit(row)


def test_preference_cost_applies_only_after_repeated_targets_of_this_player():
    from supermimic.badminton.g1_cycle_rally import repetition_cost

    low = np.array([3.5, -0.15, 1.08])
    high = np.array([4.85, -1.3, 2.5])
    targets = np.array([low, high])
    assert not repetition_cost([], targets).any()
    assert not repetition_cost([low], targets).any()
    near, far = repetition_cost([low, low], targets)
    assert near > 0.2 and far == 0
    assert repetition_cost([low] * 5, targets)[0] > near
    assert repetition_cost([low] * 5 + [high] * 9, targets)[0] == 0


def test_landing_intervention_audit_rejects_changed_prefix_or_trajectory():
    from supermimic.badminton.g1_cycle_ab import verify

    doc = dict(
        seed=5,
        key="A",
        level=1.0,
        initial_ball=[2.0],
        chosen="B",
        scheduled=1.0,
        strike_s=1.002,
        contact=True,
        outgoing=[2.0, 0.0, 5.0],
        landing=[3.0, 2.0],
    )
    a = dict(
        t=np.arange(200) * 0.01,
        ball=np.zeros((200, 6)),
        arc=np.zeros(200),
        ctrl=np.zeros((200, 29)),
        q=np.zeros((200, 36)),
        v=np.zeros((200, 35)),
        sole=np.zeros((200, 2)),
        load=np.zeros((200, 2)),
    )
    b = {k: v.copy() for k, v in a.items()}
    b["ctrl"][112:, 0] = 0.21
    b["q"][113:, 1] = 0.08
    assert verify([doc, doc], [a, b])["first_command_change"] == pytest.approx(1.12)
    b["q"][112, 0] = 0.4
    with pytest.raises(ValueError, match="state"):
        verify([doc, doc], [a, b])
    b["q"][112, 0] = 0.0
    b["ctrl"][102, 0] = 0.03
    with pytest.raises(ValueError, match="command"):
        verify([doc, doc], [a, b])
    b["ball"][160, 1] = 0.1
    with pytest.raises(ValueError, match="trajectory"):
        verify([doc, doc], [a, b])


def test_exploration_change_preserves_control_mean_and_value():
    from supermimic.badminton.g1_cycle_rl import Actor, scale_exploration

    net = Actor(195, 24, 0.14)
    x = torch.randn(7, 195)
    before, noise, value = net(x)
    scale_exploration(net, 0.56)
    after, changed, estimate = net(x)
    assert torch.equal(before, after) and torch.equal(value, estimate)
    torch.testing.assert_close(changed, noise * 0.56)
    with pytest.raises(ValueError):
        scale_exploration(net, 0.0)


def test_gating_an_extra_wrist_stage_is_based_on_planned_height_only():
    from supermimic.badminton.g1_cycle_reach import wrist_stages

    early = SimpleNamespace(window=10, keys={"@left": True})
    high = SimpleNamespace(window=7, keys={"@left": True}, min_height=1.75)
    later = SimpleNamespace(window=4, keys={"@left": True})
    models = [early, high, later]
    assert wrist_stages(models, "serve_left", "serve_left", 1.74) == [early, later]
    assert wrist_stages(models, "serve_left", "serve_left", 1.75) == models
    assert wrist_stages(models, "serve_right", "serve_right", 2.6) == []


def test_long_rally_quality_requires_both_players_and_a_natural_end():
    from supermimic.badminton.g1_cycle_evidence import paired

    cycles = [
        dict(
            side=s,
            planned=True,
            legal=True,
            shot=f"{s}_{i}",
            root_at_launch=[1.25 * i, 0, 1.1],
            approach_m=1.08,
            bilateral_cycle=True,
        )
        for i in range(2)
        for s in (0, 1)
    ]
    a = dict(
        key="match",
        seed=7,
        opening=[1.0],
        nets=9,
        fault="ground",
        stable=True,
        cycles=cycles,
        motor_audit=[dict(joint_excess_rad=0.08)] * 2,
    )
    for b in (dict(a, fault="end"), dict(a, stable=False), dict(a, nets=7)):
        scores = paired([a], [b], samples=5)["metrics"]
        for name in (
            "finished8_both_jumps",
            "finished8_both_move",
            "finished8_both_wide",
            "finished8_both_jump_01",
        ):
            assert scores[name]["mean_change"] == -1
    b = dict(a, motor_audit=[a["motor_audit"][0], dict(joint_excess_rad=0.11)])
    scores = paired([a], [b], samples=5)["metrics"]
    assert scores["finished8_both_jumps"]["candidate"] == 1
    assert scores["finished8_both_jump_01"]["candidate"] == 0


def test_preference_pairs_are_one_observed_launch_and_one_split():
    from supermimic.badminton.g1_cycle_rank import held_out, pairs

    seq = np.array([4, 6, 4, 8, 4, 8])
    a, b = pairs(seq)
    assert sorted(zip(a.tolist(), b.tolist(), strict=True)) == [(0, 2), (0, 4), (2, 4), (3, 5)]
    np.testing.assert_array_equal(seq[a], seq[b])
    np.testing.assert_array_equal(held_out(seq)[a], held_out(seq)[b])
    np.testing.assert_array_equal(held_out(seq), (seq * 421 + 347) % 7 == 0)
    assert pairs(np.arange(7)).shape == (2, 0)


def test_preference_plane_depends_on_anticipated_motion_only():
    from supermimic.badminton.g1_cycle_rank import geometry

    x = torch.zeros(4, 38)
    x[:, 8], x[:, 11], x[:, 22] = -9, 20, -8
    x[:, 14:17] = torch.tensor([[0.2, 0, 0], [0, 0.2, 0], [0, 0, -0.1], [0, 0, 0]])
    y = geometry(x)
    torch.testing.assert_close(y[:, :38], x)
    torch.testing.assert_close(y[:, 38], x[:, 14])
    torch.testing.assert_close(y[:, 39], x[:, 15])
    torch.testing.assert_close(y[:, 40], x[:, 16])
    assert torch.isfinite(geometry(torch.zeros_like(x))).all()
    with pytest.raises(ValueError):
        geometry(torch.zeros(4, 39))


def test_preference_ranking_cannot_trade_future_labels_for_inputs():
    from supermimic.badminton.g1_cycle_rank import blend, encode_row

    item = dict(
        chosen="arc_right",
        decision_x=list(range(38)),
        contact=True,
        return_stable=True,
        bilateral_cycle=True,
        fall=False,
        self_penetration_m=0.006,
        max_joint_excess_rad=0.057,
        seed=315,
    )
    a = encode_row(item)
    b = encode_row(
        dict(item, max_joint_excess_rad=0.23, fall=True, bilateral_cycle=False, return_stable=False)
    )
    assert a[:2] == b[:2]
    np.testing.assert_array_equal(a[2], b[2])
    assert a[3][-1] == 1 and b[3][-1] == 0
    assert b[3][5] == b[3][6] == 1
    prior = np.array([[0.3, 0.2, 0.17, 0.09, 0.1]])
    pred = np.array([[0.9, 0.8, 0.4, 0.18, 0.1, 0.3, 0.1, 0.27]])
    xx, penalty = blend(prior, pred, 0.5, 0.2)
    np.testing.assert_allclose(xx, 0.5 * (prior + pred[:, :5]))
    assert penalty.shape == (1,) and penalty[0] > 0
    for share, cost in [(-0.1, 0.0), (1.2, 0.02), (0.5, -0.01), (0.1, np.nan)]:
        with pytest.raises(ValueError):
            blend(prior, pred, share, cost)


def test_preference_loss_rewards_matched_order_and_ignores_ties():
    from supermimic.badminton.g1_cycle_rank import compare

    y = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    a = torch.tensor([[0.15, -0.50, 0.0], [-0.10, 0.90, 0.4]])
    pair = torch.tensor([[0], [1]])
    assert compare(a, y, pair) < compare(-a, y, pair)
    assert compare(a, y, pair).item() == compare(a[:, :2], y[:, :2], pair).item()
    assert compare(a, torch.zeros_like(y), pair).item() == 0.0
    assert compare(a, y, pair).item() == compare(a, y, pair.flip(0)).item()


def test_preference_load_new_goals_and_preserve_existing_prior(tmp_path):
    from supermimic.badminton.g1_cycle_rank import (
        FORMAT,
        TARGETS,
        Preference,
        RankNet,
        geometry,
    )

    path = tmp_path / "pref.pt"
    x = torch.randn(2, 38)
    width = geometry(x).shape[-1]
    net = RankNet(2, width, 24).eval()
    torch.save(
        dict(
            version=FORMAT,
            labels=TARGETS,
            names=["a", "b"],
            width=width,
            hidden=24,
            states=[net.state_dict()],
        ),
        path,
    )
    prior = np.full((2, 5), 0.3)
    unchanged, cost = Preference(path, ["a", "new"], 0.0, 0.0).apply(prior, x, np.arange(2))
    np.testing.assert_array_equal(unchanged, prior)
    np.testing.assert_array_equal(cost, np.zeros(2))
    projected, _ = Preference(path, ["new", "a"], 1.0, 0.12).apply(prior, x, np.arange(2))
    expected = net(geometry(x), torch.tensor([2, 0])).sigmoid().detach().numpy()
    np.testing.assert_allclose(projected, expected[:, :5], rtol=1e-6)


def test_shuttle_memory_uses_only_measured_ball_and_own_last_request():
    from supermimic.badminton.g1_cycle_partner import last_plan, memory
    from supermimic.badminton.video_flight import DRAG, flight

    z = np.array([3.25, -0.24, 2.4])
    v = np.array([-42.0, 3.1, -1.4])
    shift, speed = flight(v, 0.19, steps=36)
    state = np.r_[z + shift, speed]
    pose = np.array([3.65, -0.48, 0.0])
    prev = dict(predicted=[-3.50, -0.15, 0.9, -11.0, 1.0, -3.0], requested=[14.0, 0.54, 16.8], impact=0.95)
    trace = last_plan(prev)
    expected = memory(0, pose, state, 0.19, DRAG, False, 2.4, trace)
    assert expected.shape == (28,)
    np.testing.assert_allclose(expected[8:11], z - np.r_[pose[:2], 0.0], atol=2e-4)
    np.testing.assert_allclose(expected[11:14], v, atol=0.002)
    # Private or after-the-fact fields must never leak into the student.
    corrupt = dict(
        prev,
        state=[100.0] * 6,
        free=91.0,
        shot="any",
        forecast="unknown",
        aim={"receiver": "secret"},
        outgoing=[-9.0] * 3,
    )
    np.testing.assert_array_equal(
        expected, memory(0, pose, state, 0.19, DRAG, False, 2.4, last_plan(corrupt))
    )
    assert not np.array_equal(expected, memory(0, pose, state, 0.19, DRAG, False, 2.4, None))
    with pytest.raises(ValueError):
        memory(0, pose, state, 0.19, DRAG, False, 0.70, trace)
    with pytest.raises(ValueError):
        memory(0, pose, state, 0.19, DRAG, True, 2.4, trace)


def test_shuttle_memory_mirror_and_large_velocity():
    from supermimic.badminton.g1_cycle_partner import memory

    state = np.array([2.7, 0.2, 1.6, -31.0, 5.0, 2.0])
    pose = np.array([3.65, -0.48, 0.14])
    a = memory(0, pose, state, 0.31, 0.22, True, 0.0, None)
    b = memory(1, pose * [-1, 1, -1], state * [-1, 1, 1, -1, 1, 1], 0.31, 0.22, True, 0.0, None)
    np.testing.assert_allclose(a, b)
    assert np.isfinite(a).all() and np.linalg.norm(a[11:14]) <= 96.001
    np.testing.assert_array_equal(a[14:], np.zeros(14))


def test_training_teacher_uses_only_preceding_publication_time():
    from supermimic.badminton.g1_cycle_dagger import support

    start = np.array([3.65, -0.48])
    docs = dict(tip_right=dict(finish_home=[2.4, -0.20]))
    previous = dict(side=1, shot="tip_right", displacement=[0.4, 0.6], ready_start=3.10, free=3.60)
    a, t = support(docs, start, previous, 2.87)
    np.testing.assert_allclose(a, [2.80, 0.40])
    assert t == 310
    assert support(docs, start, dict(previous, free=4.2), 2.87)[1] == t
    assert support(docs, start, previous, 3.27)[1] == 360
    # Neither reading the receiver nor reconstructing its stance can mutate data.
    q, t = support(docs, start, None, 1.1)
    q[0] = 100.0
    assert start[0] == 3.65 and t == 0
    with pytest.raises(ValueError):
        support(docs, start, dict(previous, shot="other"), 2.88)


def test_training_teacher_respects_rotation_and_physical_step():
    from supermimic.badminton.g1_cycle_dagger import Receiver

    doc = dict(hand="right", point=[2.0, 0.8, 1.2], home=[3.0, 0.3], finish_home=[2.8, 0.2], lead=40)
    body = Receiver({"run_right": doc}, "right", set())
    start = np.array([3.0, 0.3])
    pose = dict(start=[3.3, -0.45], yaw=np.pi / 2)
    prev = dict(shot="run_right", displacement=[0.2, 0.6], free=3.19)
    body.locate(start, pose, prev, 2.5)
    np.testing.assert_allclose(body.world_starts, [[2.8, -0.45]])
    np.testing.assert_allclose(body.world_points, [[2.3, -1.45, 1.2]])
    assert body.free == 319 and body.available().all()
    body.locate(start, pose, None, 0.4)
    np.testing.assert_allclose(body.world_starts, [[3.3, -0.45]])
    assert body.free == 0


def test_route_comparison_gate_uses_feasible_forecasts_not_landing_zone():
    from supermimic.badminton.g1_cycle_rank import eligible

    projected = np.array([[2.0, 1.2, 1.21, -7.0, 0.1, -1.8], [1.0, 0.9, 2.19, -6.0, 0.0, -0.3]])
    assert not eligible(projected, 2.20)
    assert eligible(projected, 0.0)
    projected[1, 2] = 2.20
    assert eligible(projected, 2.20)
    assert eligible(projected[::-1], 2.20)
    assert not eligible(projected[:0], 2.20)
    for floor in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            eligible(projected, floor)


def test_recovery_kicks_do_not_change_split_states_or_validation():
    from supermimic.badminton.g1_cycle_recovery import perturb

    seed = 52018
    s = {
        "v": torch.ones(100, 35),
        "bias": torch.zeros(100, 29),
        "response": torch.zeros(100),
        "q": torch.randn(100, 36),
        "motion": torch.arange(100),
    }
    original = {k: v.clone() for k, v in s.items()}
    global_rng = torch.random.get_rng_state()
    assert perturb(s, 0.0, seed, training=True) is s
    assert perturb(s, 1.0, seed, training=False) is s
    a = perturb(s, 1.0, seed, training=True)
    b = perturb(s, 1.0, seed, training=True)
    c = perturb(s, 1.0, seed + 1, training=True)
    for k in original:
        assert torch.equal(a[k], b[k])
        assert torch.equal(s[k], original[k])
        if k in {"q", "motion"}:
            assert torch.equal(s[k], a[k])
        else:
            assert not torch.equal(a[k], c[k])
    assert torch.equal(global_rng, torch.random.get_rng_state())
    assert torch.max(torch.abs(a["v"][:, :3] - 1)) < 0.05501
    assert torch.max(torch.abs(a["v"][:, 3:6] - 1)) < 0.08001
    assert torch.max(torch.abs(a["v"][:, 6:] - 1)) < 0.04501
    assert a["bias"].abs().max() <= 0.0004
    assert a["response"].min() >= 0 and a["response"].max() <= 0.008
    for scale in (-0.1, 2.1, np.nan):
        with pytest.raises(ValueError):
            perturb(s, scale, seed, training=True)


def test_aggregate_observed_student_and_teacher_points(tmp_path):
    from supermimic.badminton.g1_cycle_partner import aggregate

    def save(name, seeds, width=57, bad=False):
        seed = np.array(seeds, np.int64)
        n = len(seeds)
        p = tmp_path / name
        np.savez(
            p,
            inputs=np.ones((n, width), np.float32),
            labels=np.ones((n, 4), np.float32),
            weight=np.linspace(0.25, 1.25, n, dtype=np.float32),
            valid=(seed % 7 == 3) ^ bad,
            seed=seed,
            games=len(set(seeds)),
        )
        return p

    a = save("teacher.npz", [1, 1, 3, 4])
    b = save("student.npz", [10, 12, 12])
    x, y, s, w, g = aggregate([a, b])
    np.testing.assert_array_equal(s, [1, 1, 3, 4, 10, 12, 12])
    assert x.shape == (7, 57) and y.shape == (7, 4) and w[4] == 0.25 and g == 5
    for mixed in ([a, a], [a, save("corrupt.npz", [15, 17], bad=True)], [a, save("bad.npz", [3, 16], 29)]):
        with pytest.raises(ValueError):
            aggregate(mixed)


@pytest.mark.parametrize("side", [0, 1])
def test_receiver_recentring_matches_camera_transform_and_preserves_measured_history(side):
    from supermimic.badminton.g1_cycle_observer import recenter
    from supermimic.badminton.g1_cycle_partner import (
        axes,
        encode,
        intended_position,
        memory,
    )

    pose = np.array([(-1) ** side * 3.0, 0.28, 0.23])
    delta = np.array([0.47, -0.35])
    moving = pose.copy()
    moving[:2] += axes(side, pose[2]).T @ delta
    sample = np.array([2.0, 0.4, 1.8, -7.0, 0.4, -1.5])
    f = np.array([-3.6, 0.8, 1.5, -3.1, 0.0, -4.6])
    last = (np.array([-3.7, 0.1, 1.5]), np.array([21.0, 4.0, 14.0]), 1.1)

    def make(origin):
        return np.r_[
            encode(side, f, {**goal(), "outgoing": [19.0, 1.0, 13.0]}, origin, 0.76, 0.01),
            memory(side, origin, sample, 0.18, 0.13, False, 2.5, last),
        ]

    x = make(pose)
    original = x.copy()
    adjusted = recenter(x[None], delta[None])
    np.testing.assert_allclose(adjusted[0], make(moving), atol=2e-6)
    np.testing.assert_array_equal(x, original)
    t = np.array([0.74, 0.21, 1.5, 1.2])
    np.testing.assert_allclose(
        intended_position(side, moving, t), intended_position(side, pose, t + np.r_[delta, 0.0, 0.0])
    )
    x[43:] = 0.0
    assert not recenter(x[None], delta[None])[0, 43:].any()
    with pytest.raises(ValueError):
        recenter(x[None, :29], delta[None])


def test_receiver_offset_label_obeys_previous_support_and_clock():
    from supermimic.badminton.g1_cycle_observer import target

    goal_a = {"finish_home": [-3.1, 0.6]}
    prev = dict(shot="run", displacement=[0.5, -0.4], ready_start=2.6, free=3.7)
    # At the current decision an additional recovery action has not begun.
    expected = target({"run": goal_a}, np.array([-3.0, 0]), prev, 2.26, 1)
    np.testing.assert_allclose(expected, [-0.4, 0.2, 0.34], atol=2e-7)
    np.testing.assert_allclose(target({}, np.array([3.0, 1.0]), None, 2.0, 0), 0)


def test_sole_domain_changes_only_selected_contact_parameters():
    from supermimic.badminton.g1_cycle_native import configure_ground

    m = SimpleNamespace(
        geom_solref=np.tile([0.02, 1.0], (20, 1)), geom_friction=np.tile([0.6, 0.005, 0.0001], (20, 1))
    )
    player = SimpleNamespace(
        m=m,
        mot=SimpleNamespace(foot_capsules=np.arange(1, 15).reshape(2, 7)),
        _stance_cache={"old": "nominal"},
    )
    configure_ground(player, None, None)
    assert "old" in player._stance_cache
    for t, mu in [(0.0001, None), (-0.1, 0.5), (0.1, np.nan), (None, 0.0), (np.nan, 0.5)]:
        with pytest.raises(ValueError):
            configure_ground(player, t, mu)
    np.testing.assert_allclose(m.geom_solref[:, 0], 0.02)
    configure_ground(player, 0.012, 0.66)
    assert not player._stance_cache
    np.testing.assert_allclose(m.geom_solref[1:15, 0], 0.012)
    np.testing.assert_allclose(m.geom_friction[1:15, 0], 0.66)
    np.testing.assert_allclose(m.geom_solref[[0, 15], 0], 0.02)
    np.testing.assert_allclose(m.geom_friction[[0, 15], 0], 0.6)
    np.testing.assert_allclose(m.geom_solref[:, 1], 1.0)
    np.testing.assert_allclose(m.geom_friction[:, 1], 0.005)


def test_surface_domains_keep_unrelated_geometries_and_one_control_group():
    from supermimic.badminton.g1_cycle_ground import domains, material

    profiles = domains(1.0)
    assert profiles.shape == (8, 2)
    np.testing.assert_allclose(profiles[0], [0.020, 0.60])
    assert len(np.unique(profiles, axis=0)) == 8
    source = torch.tensor([[[0.02, 1.0]] * 17])
    out = material(source, [1, 2, 3], profiles[:, 0])
    assert out.shape == (8, 17, 2)
    assert torch.all(out[:, :, 1] == 1)
    torch.testing.assert_close(out[0], source[0])
    torch.testing.assert_close(out[:, 0], source[0, 0].expand(8, 2))
    np.testing.assert_allclose(out[:, 2, 0], profiles[:, 0])
    np.testing.assert_allclose(source[:, :, 0], 0.02)
    for x in (-0.1, np.nan, 1.6):
        with pytest.raises(ValueError):
            domains(x)


def test_ground_residual_transforms_feedback_reference_without_replacing_plant_state():
    from supermimic.badminton.g1_cycle import features, labels
    from supermimic.badminton.g1_cycle_floor import adapt, fit

    d = {**goal(), "incoming": [-11.0, 0.3, -3.0], "outgoing": [26.0, 4.0, -2.0]}
    n = d["lead"] + d["follow"]
    q = np.zeros((n + 1, 36))
    q[:, 3] = 1.0
    nominal = dict(
        q=q,
        v=np.zeros((n + 1, 35)),
        K=np.zeros((n, 29, 70)),
        rest_gain=np.ones((29, 70)),
        ctrl=np.zeros((n, 29)),
        standing=np.zeros(29),
        steps=np.full(n, 20),
        t=np.arange(n + 1) * 0.01,
        hits=np.zeros((n + 1, 8)),
        recoil=np.zeros((n, 35)),
    )
    new = {k: x.copy() for k, x in nominal.items()}
    new["q"][3:7, 0] = 0.008
    new["ctrl"][2, 5] = 0.048
    new["K"][4, 6, 2] = 0.23
    x = features(d, np.arange(n + 1))
    y = labels(new, d) - labels(nominal, d)
    net, report = fit(x, y, 40, 518, 1e-9)
    assert report["action"] < 1e-5
    updated = adapt(net, nominal, d)
    for key in nominal:
        np.testing.assert_allclose(updated[key], new[key], atol=2e-5)
    assert nominal["ctrl"][2, 5] == 0.0
    assert not nominal["K"].any()
    with pytest.raises(ValueError):
        adapt(net, nominal, d, 1.25)


def test_contact_bank_can_only_select_from_past_measured_transitions(monkeypatch):
    from supermimic.badminton import g1_cycle_material as surface

    base = ["ready", "first", "second"]
    books = surface.Books(base, [{1: "lower grip"}, {2: "short response"}])
    monkeypatch.setattr(surface, "build", lambda hand: (None, None, None))
    a = surface.Observer("left", books, [surface.DEFAULT, (0.020, 0.55), (0.012, 0.6)], 0.0)
    with pytest.raises(ValueError):
        a.decide()
    ctrl = np.full(29, 0.13)
    q = np.zeros(36)
    q[3] = 1.0
    v = np.zeros(35)
    with pytest.raises(ValueError):
        a.command(ctrl)
    a.measure(q, v)
    a.command(ctrl)
    with pytest.raises(ValueError):
        a.decide()
    v[4] += 0.2
    ctrl[0] = 0.8
    q[4] += 0.02
    a.measure(q, v)
    assert a.states[0][0][4] == a.states[0][1][4] == 0.0 and a.targets[0][0] == 0.13
    a.residual = lambda profile: np.array([[abs(profile[1] - 0.551)]])
    meta = a.decide()
    assert meta["material_choice"] == 1 and meta["material_samples"] == 1
    assert books[1] == "lower grip" and books[-1] == "second"
    assert base == ["ready", "first", "second"]
    a.reset(231)
    assert not a.targets and not a.states and books[1] == "first"
    for bad in (None, (np.nan, 0.6), (0.012, 0.0), (0.012, 2.0), (0.012,)):
        with pytest.raises(ValueError):
            surface.material_pair(bad)
    with pytest.raises(ValueError):
        surface.Observer("right", books, [surface.DEFAULT, surface.DEFAULT, (0.012, 0.6)], 0.0)


def test_ground_prediction_uses_a_private_plant_and_handles_motor_inputs():
    from supermimic.badminton.g1_cycle_material import DEFAULT, Books, Observer
    from supermimic.badminton.g1_skills import equilibrium

    m, d, w = build("left")
    observer = Observer("left", Books(["baseline"], [{0: "firm"}]), [DEFAULT, (0.012, 0.60)], 0.0)
    assert observer.m is not m
    q, u = equilibrium(m, w, "left", (-3.5, 0.0))
    d.qpos[:] = q
    d.qvel[:] = 0.0
    d.qvel[2] = -0.08
    d.ctrl[w.a] = u
    m.geom_solref[w.foot_capsules.ravel(), 0] = 0.012
    observer.measure(d.qpos, d.qvel)
    for _ in range(4):
        observer.command(d.ctrl[w.a])
        mujoco.mj_step(m, d, nstep=20)
        observer.measure(d.qpos, d.qvel)
    snapshot = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), float(d.time)
    report = observer.decide()
    assert report["material_choice"] == 1
    assert report["material_scores"][0] > report["material_scores"][1] + 1.0e-5
    np.testing.assert_array_equal(d.qpos, snapshot[0])
    np.testing.assert_array_equal(d.qvel, snapshot[1])
    np.testing.assert_array_equal(d.ctrl, snapshot[2])
    assert d.time == snapshot[3]


def test_sole_identification_starts_with_material_independent_standing_commands(monkeypatch):
    from supermimic.badminton import g1_cycle_native as native

    m, d, w = build("right")
    player = SimpleNamespace(m=m, d=d, mot=w, hand="right", _stance_cache={})
    native.apply_material([player], SimpleNamespace(sole_time=0.012, sole_friction=0.55, blind_sole=True))
    assert player.support_model[0] is not player.m
    np.testing.assert_allclose(player.m.geom_solref[w.foot_capsules, 0], 0.012)
    np.testing.assert_allclose(player.support_model[0].geom_solref[w.foot_capsules, 0], 0.02)
    np.testing.assert_allclose(player.support_model[0].geom_friction[w.foot_capsules, 0], 0.60)
    monkeypatch.setattr(native, "equilibrium", lambda model, act, hand, home: (model, act))
    model, motors = native.Motor.ready(player, (3.1, 0.20))
    assert model is player.support_model[0] and motors is player.support_model[1]


def test_floor_signature_only_sees_the_first_six_intervals():
    from supermimic.badminton.g1_cycle_proprio import support_features

    rng = np.random.default_rng(752)
    states = [(rng.normal(size=36), rng.normal(size=35)) for _ in range(9)]
    commands = rng.normal(size=(8, 29))
    expected = support_features(states[:7], commands[:6])
    assert expected.shape == (186,)
    for k, (q, v) in enumerate(states):
        q[:] = np.nan
        v[18 if k <= 6 else 0 :] = np.nan
    commands[:, 12:] = np.nan
    commands[6:] = np.nan
    commands[:6, :12] += 4.5
    np.testing.assert_array_equal(expected, support_features(states, commands))
    with pytest.raises(ValueError):
        support_features(states[:6], commands[:5])
    commands[1, 3] = np.nan
    with pytest.raises(ValueError):
        support_features(states, commands)


def test_leg_excitation_search_preserves_support_and_never_targets_an_arm(tmp_path):
    from supermimic.badminton.g1_cycle_excitation import pulses
    from supermimic.badminton.g1_cycle_proprio import excitation, probe

    path = tmp_path / "probe.npz"
    for x in pulses(12, 48):
        np.savez(path, selected=x)
        np.testing.assert_array_equal(probe(path), x)
    for j, offset in [(15, 0.01), (1, 0.2), (0, np.nan)]:
        x = excitation(0.0)
        x[0, j], x[1, j] = offset, -offset
        np.savez(path, selected=x)
        with pytest.raises(ValueError):
            probe(path)
    x = excitation(0.1)
    x[1, 4] = 0.0
    np.savez(path, selected=x)
    with pytest.raises(ValueError):
        probe(path)


def test_floor_observer_split_groups_duplicates_and_normalizes_training_only(tmp_path):
    from supermimic.badminton.g1_cycle_proprio import Detector, model, prepare

    file = tmp_path / "paired.npz"
    profiles = [(0.020, 0.6), (0.012, 0.6), (0.020, 0.55)]
    x = np.zeros((4, 3, 186))
    x[-1] = 1000.0
    x[:, 2] = -3.0
    np.savez(file, x=x, profiles=profiles, seed=[1, 2, 3, 5])
    used, mean, std, train, valid, pulse = prepare(file, 2)
    assert tuple(train.shape) == (3, 2, 186) and tuple(valid.shape) == (1, 2, 186)
    assert mean.abs().max() == 0 and valid.min() == 7
    path = tmp_path / "model.pt"
    torch.save(
        dict(
            version=1,
            pulse=pulse,
            profiles=used,
            mean=mean,
            std=std,
            width=12,
            states=[model(12, 2).state_dict()],
        ),
        path,
    )
    det = Detector(path, used)
    pr = det([(np.zeros(36), np.ones(35))] * 7, [np.zeros(29)] * 6)
    np.testing.assert_allclose(pr.sum(), 1.0, atol=1.0e-6)
    with pytest.raises(ValueError):
        Detector(path, used[::-1])
    with pytest.raises(ValueError):
        Detector(path, used, 0.01)
    np.savez(file, x=x, profiles=profiles, seed=[1, 1, 2, 5])
    with pytest.raises(ValueError):
        prepare(file, 2)


def test_warp_save_every_keeps_final_and_probe_checkpoints():
    from supermimic.badminton.g1_cycle_rl import save_due

    assert save_due(17, 8, True) and save_due(32, 8, False)
    assert not save_due(30, 8, False)
    with pytest.raises(ValueError):
        save_due(1, 0, True)


def test_idle_support_corrector_ignores_balanced_landings_and_rejects_unstable_alternatives():
    from supermimic.badminton.g1_cycle_replant import offsets, select

    q = np.r_[0.0, 0.0, 0.74, 1.0, np.zeros(32)]
    v = np.zeros(35)
    dx = offsets(q, v, q, np.array([-0.45, 0.2]))
    assert np.linalg.norm(dx, axis=1).max() <= 0.2450001
    x = np.tile(np.r_[q, v], (len(dx), 106, 1))
    x[:, :, :2] += dx[:, None]
    assert select(x, q, dx) == 0
    x[:-1, -1, 2] = 0.35
    assert select(x, q, dx) == len(dx) - 1
    x[-1, -1, 36] = 0.8
    assert select(x, q, dx) == 0
    x[4, -1, 1] = np.inf
    with pytest.raises(ValueError):
        select(x, q, dx)


def test_rally_context_warm_start_and_independent_own_memory():
    from supermimic.badminton.g1_cycle_duel import WIDTH, DuelNet
    from supermimic.badminton.g1_cycle_history import RallyMemory, expand

    x = np.random.default_rng(71).normal(size=(9, WIDTH)).astype("f")
    x[:, 0] = 1.0
    y = expand(x, [])
    np.testing.assert_array_equal(x, y[:, :WIDTH])
    assert not y[:, WIDTH + 8 :].any()
    z = expand(x, [x[0], x[1]])
    assert z[1, WIDTH + 13] == 0 and z[0, WIDTH + 21] == 0 and z[0, WIDTH + 13] > 0
    rival = x[0].copy()
    rival[0] = -1.0
    with pytest.raises(ValueError):
        expand(x, [rival])
    base = DuelNet()
    net = RallyMemory(base)
    prior = torch.randn(9)
    old, _ = base(torch.tensor(x), prior)
    new, _ = net(torch.tensor(z), prior)
    torch.testing.assert_close(new, old)
    assert not any(q.requires_grad for q in net.base.parameters())


def test_rally_targets_use_physical_motion_and_mask_censored_replies():
    from supermimic.badminton.g1_cycle_history import events, rewards

    row = dict(
        decisions=[dict(side=0, shot="a"), dict(side=1, shot="b"), dict(side=0, shot="a")],
        side_ok=[True, True],
        stable=True,
        fault="end",
        winner=None,
        cycles=[
            dict(
                side=i % 2,
                root_at_hit=[2.0, 0.1, 0.8],
                legal=True,
                stable=True,
                approach_m=0.5,
                bilateral_cycle=False,
            )
            for i in range(3)
        ],
    )
    slow, _ = rewards(row, 1.0, 1.0, 1.0)
    y = events(row, 2)
    assert y[4] == 0.0 and (y[5:9] == -1.0).all() and y[10] == -1.0
    row["cycles"][2].update(root_at_hit=[2.0, 1.9, 1.14], approach_m=1.7, bilateral_cycle=True)
    fast, data = rewards(row, 1.0, 1.0, 1.0)
    assert fast[2] > slow[2] and fast[1] > slow[1] and fast[0] > slow[0]
    assert (data[2][2:5] == 1.0).all()
    assert data[1][6] == 1.0
    row.update(winner=1, fault="ground")
    assert events(row, 2)[10] == 0.0 and events(row, 1)[10] == 1.0


def test_rally_context_parameters_update_on_policy_and_reload(tmp_path):
    from supermimic.badminton.g1_cycle_arena import pack, update
    from supermimic.badminton.g1_cycle_duel import load_policy
    from supermimic.badminton.g1_cycle_history import LABELS, RallyMemory

    net = RallyMemory()
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3)
    samples = []
    with torch.no_grad():
        for i in range(8):
            x = torch.randn(i + 2, net.width)
            prior = torch.randn(len(x))
            logits, v = net(x, prior)
            samples.append(
                dict(
                    prior=prior,
                    state=x,
                    choice=0,
                    value=float(v),
                    logp=float(logits.log_softmax(-1)[0]),
                    target=0.5 * i,
                )
            )
    labels = torch.zeros((8, len(LABELS)))
    before = net.actor[-1].weight.detach().clone()
    update(net, opt, pack(samples), 2, labels=labels)
    assert not torch.equal(before, net.actor[-1].weight)
    path = tmp_path / "context.pt"
    torch.save(dict(format=net.checkpoint_format, network=net.state_dict()), path)
    restored = load_policy(path)
    torch.testing.assert_close(net(x, prior), restored(x, prior))


def test_replant_only_changes_future_reference_not_the_floating_robot():
    from supermimic.badminton.g1_cycle_replant import Replant

    hold = Replant.__new__(Replant)
    ref = np.array([0.0, 0.1, 0.742, 1.0, *np.zeros(32)])
    d = SimpleNamespace(qpos=ref.copy(), qvel=np.zeros(35), ctrl=np.ones(29))
    d.qpos[0] = -0.12
    p = SimpleNamespace(
        free=4,
        step=4,
        d=d,
        nom=np.tile(ref, (51, 1)),
        translation=np.zeros(2),
        u=np.ones((50, 29)),
        K=np.ones((50, 29, 70)),
        cap=0.6,
        points=np.array([[1.0, 2.0, 1.2]]),
        starts=np.array([[0.0, 0.1]]),
        frame=None,
    )
    hold.soles = lambda q: np.tile(q[:3], (2, 1))

    def project(q, w, targets, *args, **kw):
        x = targets.copy()
        x[:, -1, 2] = 0.10
        x[1, -1, 2] = 0.742
        return x, None, None

    hold.sim = SimpleNamespace(shoot=project)
    before = [q.copy() for q in (d.qpos, d.qvel, d.ctrl, p.u, p.K, p.nom)]
    with pytest.raises(ValueError):
        hold.apply(p, 3)
    report = hold.apply(p, 4)
    np.testing.assert_allclose(report["offset"], [-0.12, 0.0])
    for observed, expected in zip((d.qpos, d.qvel, d.ctrl, p.u, p.K), before[:5], strict=True):
        np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(p.nom[:4], before[-1][:4])
    np.testing.assert_allclose(p.nom[4:, 0], -0.12)
    np.testing.assert_allclose(p.world_points[0], [0.88, 2.0, 1.2])


def test_terminal_correction_is_only_a_bounded_command_before_contact():
    from supermimic.badminton.g1_cycle_rescue import (
        apply,
        available,
        improves,
        search,
        verify,
    )

    d = SimpleNamespace(qpos=np.arange(36.0), qvel=np.arange(35.0))
    p = SimpleNamespace(d=d, u=np.zeros((24, 29)))
    start = np.zeros(17)
    start[1] = 0.16
    start[3] = 21.0
    start[13] = 6.0
    assert available(start)

    def run(a):
        y = np.tile(start, (len(a), 1))
        y[:, 1] += 0.33 * a[:, 0]
        return y

    modes = np.zeros((14, 8, 29))
    modes[0, :7, 21] = 0.02
    probe = SimpleNamespace(run=run, modes=modes, goal=start[3:6])
    r = search(probe, start)
    assert improves(start, r["end"], r["loss"])
    assert verify(probe, start, np.zeros((2, 14))) is None
    delta = verify(probe, start, r["teacher"][None])
    apply(p, 8, 15, probe, delta)
    assert p.u[8:15, 21].max() < 0
    assert np.count_nonzero(p.u) == 7
    np.testing.assert_array_equal(p.d.qpos, np.arange(36.0))
    np.testing.assert_array_equal(p.d.qvel, np.arange(35.0))
    with pytest.raises(ValueError):
        apply(p, 8, 15, probe, np.ones(14))


def test_terminal_examples_validate_seed_ownership_before_training(tmp_path):
    import json

    from supermimic.badminton.g1_cycle_rescue import examples

    cfg = dict(chunk=10, trials=10, window=7, seed=120)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    path = tmp_path / "samples_000000.npz"
    data = dict(
        start=np.zeros((3, 17)),
        end=np.zeros((3, 17)),
        loss=np.zeros((3, 2)),
        teacher=np.zeros((3, 14)),
        features=np.zeros((3, 139)),
        sensitivity=np.zeros((3, 8, 14)),
    )
    np.savez(path, seed=[120, 121, 122], **data)
    _, window, n, mask, val = examples([tmp_path])
    assert (window, n, mask.sum()) == (7, 10, 0)
    assert val.tolist() == [True, False, False]
    with pytest.raises(ValueError):
        examples([tmp_path, tmp_path])
    np.savez(path, seed=[120, 121, 130], **data)
    with pytest.raises(ValueError):
        examples([tmp_path])


def test_landing_slots_follow_portable_contact_names_and_reject_silent_crossovers():
    from supermimic.badminton.g1_cycle_material import associate

    actors = [SimpleNamespace(calibration="/teacher/grip/controller.pt")]
    assert associate(["bank/firm/controller.pt", "bank/grip/controller.pt"], actors) == {2: actors[0]}
    with pytest.raises(ValueError, match="Missing"):
        associate(["bank/firm/controller.pt"], actors)
    with pytest.raises(ValueError, match="Duplicate"):
        associate(["bank/grip/controller.pt"], actors * 2)
    with pytest.raises(ValueError, match="Ambiguous"):
        associate(["bank/grip/controller.pt", "export/grip/controller.pt"], actors)


def test_native_foot_perturbation_cannot_reach_blind_preview_model():
    from supermimic.badminton.g1_cycle_native import apply_material

    m, d, w = build("left")
    original = m.geom_friction[w.foot_capsules.ravel(), 0].copy()
    p = SimpleNamespace(m=m, d=d, mot=w, hand="left", _stance_cache={})
    args = SimpleNamespace(sole_friction=0.55, nominal_probe=True)
    apply_material([p], args)
    assert p.preview_model is not m
    assert np.allclose(m.geom_friction[w.foot_capsules.ravel(), 0], 0.55)
    assert np.array_equal(
        p.preview_model.geom_friction[p.support_model[1].foot_capsules.ravel(), 0], original
    )


def test_tread_fit_modifies_targets_only_and_keeps_feedback():
    from supermimic.badminton.g1_cycle_tread import adapt, fit, signature

    rng = np.random.default_rng(992)
    n = 151
    b = dict(
        q=rng.normal(0, 0.01, (n + 1, 36)),
        v=rng.normal(0, 0.05, (n + 1, 35)),
        ctrl=rng.normal(size=(n, 29)),
        K=rng.normal(size=(n, 29, 70)),
    )
    before = b["ctrl"].copy()
    u = rng.normal(0, 0.015, b["ctrl"].shape)
    w = fit(b, u)
    corrected = adapt(b, w)
    assert np.max(abs(corrected["ctrl"] - before - u)) < 1.0e-4
    assert np.array_equal(b["ctrl"], before)
    for k in ["K", "q", "v"]:
        assert corrected[k] is b[k]
    assert signature(b) == signature(dict(b, q=b["q"].copy()))
    assert signature(corrected) != signature(b)
    with pytest.raises(ValueError):
        adapt(b, np.full(w.shape, np.nan))
    with pytest.raises(ValueError):
        adapt(b, w[:-1])


def test_extra_contact_layer_engages_only_the_inferred_surface(tmp_path):
    from supermimic.badminton.g1_cycle_material import Books
    from supermimic.badminton.g1_cycle_tread import approach, fit, install, signature

    b = dict(q=np.zeros((4, 36)), v=np.zeros((4, 35)), ctrl=np.zeros((3, 29)), K=np.zeros((3, 29, 70)))
    step = SimpleNamespace(name="step_short", commands=b)
    surface = SimpleNamespace(profiles=[(0.020, 0.6), (0.020, 0.55), (0.012, 0.6)])
    motor = SimpleNamespace(
        hand="left", book=Books([b], [{}, {}]), names=["run"], steps=[step], surface_observer=surface
    )
    path = tmp_path / "heads.pt"
    w = fit(b, np.ones_like(b["ctrl"]) * 0.08)
    heads = {
        key: dict(signature=signature(b), weights=torch.from_numpy(w), hand="left", step=key == step.name)
        for key in ["run", step.name]
    }
    torch.save(dict(version="g1_tread_v1", calibration=(0.020, 0.55), heads=heads), path)
    with pytest.raises(ValueError, match="duplicate"):
        install([motor], [path, path])
    assert not motor.book.layers[1]
    install([motor], [path])
    for j in (0, 1, 2, 0):
        motor.book.selected = j
        for ref in [motor.book[0], approach(motor, step)]:
            assert np.allclose(ref["ctrl"], 0.08 if j == 1 else 0.0, atol=1.0e-5)
            assert ref["K"] is b["K"]
    assert not b["ctrl"].any()


def test_duel_sampling_is_seeded_temperature_zero_replays_argmax_and_is_not_used_in_ppo():
    from supermimic.badminton.g1_cycle_duel import Duel, DuelNet

    logits = torch.tensor([0.35, 0.45, 0.20])
    player = Duel(DuelNet(), temperature=0.56)

    def sequence(seed):
        player.reset(seed)
        return [player.draw(logits) for _ in range(40)]

    assert sequence(188) == sequence(188)
    assert sequence(189) != sequence(188)
    assert len(set(sequence(188))) == 3
    player.temperature = 0.0
    assert sequence(188) == [1] * 40
    with pytest.raises(ValueError):
        Duel(DuelNet(), temperature=-1.0)
    with pytest.raises(ValueError):
        Duel(DuelNet(), collect=True, temperature=0.56)


def test_lunge_support_target_uses_completed_braking_not_free_base_relocation():
    from supermimic.badminton.g1_cycle_settle import anchors

    q = np.zeros(36)
    q[:3] = [1.60, -0.46, 0.755]
    v = np.zeros(35)
    v[:2] = [0.2, -0.05]
    rest = np.array([1.80, -0.42])
    soles = np.array([[-0.21, -0.05], [-0.18, -0.04]])
    copy = q.copy()
    variants = anchors(q, v, rest, soles)
    assert np.allclose(variants[0], 0.0)
    assert np.linalg.norm(variants, axis=1).max() <= 0.270001
    assert np.min(np.linalg.norm(variants - soles.mean(0), axis=1)) < 0.001
    assert np.array_equal(q, copy)
    assert not anchors(q, np.zeros_like(v), q[:2], soles * 0.0).any()
    with pytest.raises(ValueError):
        anchors(q, np.ones_like(v) * np.nan, rest, soles)


def test_running_continuation_needs_a_complete_integrated_prefix(monkeypatch):
    from supermimic.badminton import g1_cycle_paths as paths
    from supermimic.badminton import g1_ddp

    n = 105
    original = np.zeros((n + 1, 71))
    feedback = np.zeros((n, 29, 70))
    commands = np.zeros((n, 29))
    seed = SimpleNamespace(X=original, U=commands, model=object(), d=object(), t=np.arange(n + 1) * 0.01)
    data = dict(q=np.ones((n + 1, 36)), v=np.full((n + 1, 35), 0.2), ctrl=np.ones((n, 29)), K=feedback + 1.0)

    def solve(obj, **kwargs):
        assert kwargs["carry"] and kwargs["use_bridge"]
        assert kwargs["commit"] < kwargs["horizon"]
        assert np.allclose(obj.X[0], initial)
        return data, [{"cost": 1}]

    initial = np.ones(71)
    monkeypatch.setattr(g1_ddp, "run", solve)
    revised, gain, details = paths.continue_run(seed, feedback, initial, np.zeros((n + 1, 8)), 58, 3)
    assert not np.any(seed.X) and not np.any(seed.U)
    assert gain is data["K"] and np.allclose(revised.X[1:, 36:], 0.2)
    assert revised.U is data["ctrl"] and details["complete"]
    data["ctrl"] = data["ctrl"][:-1]
    revised, gain, details = paths.continue_run(seed, feedback, initial, np.zeros((n + 1, 8)), 58, 3)
    assert revised is seed and gain is feedback and not details["complete"]
    with pytest.raises(ValueError):
        paths.continue_run(seed, feedback, initial, np.zeros((n + 1, 8)), 5, 3)


def test_action_outcome_scorer_is_causal_and_can_be_restored(tmp_path):
    from supermimic.badminton.g1_cycle_duel import load_policy
    from supermimic.badminton.g1_cycle_forecast import (
        ActionForecast,
        geometry,
        history_cost,
    )
    from supermimic.badminton.g1_cycle_history import LABELS, RallyMemory, expand

    v = np.zeros((6, 40), dtype=np.float32)
    v[:, 0] = 1.0
    v[:, 1] = -1.0
    v[:, 3] = 0.84
    v[:, 5] = -0.6
    v[:, 7] = 0.86
    v[:, 12] = 0.4
    v[:, 21] = 0.46
    v[:, 22] = np.linspace(0.5, 0.84, len(v))
    v[:, 24] = 1.1
    no_past = torch.from_numpy(expand(v, []))
    old = torch.from_numpy(expand(v, [v[0], v[0]]))
    assert history_cost(no_past).eq(0).all()
    assert history_cost(old)[0] > history_cost(old)[-1]
    assert torch.isfinite(geometry(old)).all()
    model = ActionForecast().eval()
    assert isinstance(model, RallyMemory)
    prior = torch.randn(6)
    probs = model.probabilities(old)
    assert probs.shape == (6, len(LABELS)) and torch.all((probs >= 0) & (probs <= 1))
    a = model(old, prior)[0]
    b = model(old[None], prior[None])[0]
    torch.testing.assert_close(a, b[0])
    assert all(not p.requires_grad for p in model.estimators.parameters())
    assert any(p.requires_grad for p in model.actor.parameters())
    padded = model(old, torch.tensor([0.0, 1.0, -torch.inf, 2.0, 0.0, 0.0]))[0]
    assert padded[2].isneginf() and torch.isfinite(padded.softmax(-1)).all()
    ck = tmp_path / "student.pt"
    torch.save(dict(format=model.checkpoint_format, network=model.state_dict()), ck)
    torch.testing.assert_close(a, load_policy(ck)(old, prior)[0])


def test_action_outcome_targets_ignore_missing_labels_and_group_identical_launches():
    from supermimic.badminton.g1_cycle_forecast import masked_loss, partition

    x = torch.tensor([[0.5, -0.7, 3.0], [0.2, 0.9, -1.0]], requires_grad=True)
    y = torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.7, 1.0]])
    masked_loss(x, y).backward()
    assert x.grad[0, 2] == 0 and (x.grad[1].abs() > 0).all()
    ids = np.repeat(np.arange(160), 4)
    sample = partition(ids, 17)
    assert set(sample) == {0, 1, 2}
    assert np.all(sample.reshape(-1, 4) == sample.reshape(-1, 4)[:, :1])


def test_movement_return_breaks_reward_loop_and_rewards_natural_bilateral_jumps():
    from supermimic.badminton.g1_cycle_history import rewards

    row = dict(
        decisions=[dict(side=i % 2, shot=f"same-motion-alias-{i}") for i in range(12)],
        cycles=[
            dict(
                side=i % 2,
                legal=True,
                root_at_hit=[-3.0 + 6 * (i % 2), 0.0, 0.8],
                stable=True,
                approach_m=0.18,
                bilateral_cycle=False,
            )
            for i in range(12)
        ],
        winner=None,
        stable=True,
        side_ok=[True, True],
        fault="end",
    )
    before, _ = rewards(row, 1.5, 1.45, 1.0)
    after, labels = rewards(row, 1.5, 1.45, 1.0, movement_return=True)
    assert 0 <= after[4] < 0.25 and before[4] > 3.0
    assert (labels[11][5:9] == -1).all()
    row["cycles"][10].update(approach_m=1.4, bilateral_cycle=True)
    row["cycles"][11].update(approach_m=1.0, bilateral_cycle=True)
    active, _ = rewards(row, 1.5, 1.45, 1.0, movement_return=True)
    assert active[9] > after[9] + 1 and active[10] > after[10] + 2
    row.update(winner=0, fault="ground")
    good, _ = rewards(row, 1.5, 1.45, 1.0, movement_return=True)
    row.update(stable=False, side_ok=[True, False])
    fall, _ = rewards(row, 1.5, 1.45, 1.0, movement_return=True)
    assert good[10] > fall[10] > active[10]
    assert good[11] > fall[11] + 1.8


def test_flight_samples_match_scalar_resolve_and_invalidate_at_each_hit():
    from supermimic.badminton.g1_cycle_ball import FlightSamples
    from supermimic.badminton.video_pair import Air

    dt = 0.0005
    sampler = FlightSamples(dt, chunk=59)
    first = Air(0.0, [-4.0, 1.0, 1.5], [16.0, -0.1, 10.0])
    second = Air(0.07845, first.state(0.07845)[:3], [-24.0, 2.0, 3.0])
    for k in range(320):
        arc = first if k < 157 else second
        t = k * dt
        np.testing.assert_array_equal(sampler.at(arc, k, t), arc.state(t))
    time = 319 * dt - 1.8e-4
    np.testing.assert_array_equal(sampler.at(second, 319, time), second.state(time))
    k = round(second.end / dt)
    if k * dt > second.end:
        k -= 1
    np.testing.assert_array_equal(sampler.at(second, k, k * dt), second.state(k * dt))
    np.testing.assert_array_equal(sampler.at(first, 1, dt), first.state(dt))


def test_contact_audit_matches_slow_reference_without_writing_physics():
    from types import SimpleNamespace

    import mujoco

    from supermimic.badminton.g1_cycle_contacts import ContactAudit
    from supermimic.badminton.g1_rally import nonfoot_floor
    from supermimic.badminton.mimic_motor import MotorMap

    xml = (
        '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>'
        + "".join(
            f'<body pos="{x} 0 {h}"><freejoint/><geom name="part{i}" size=".1" type="sphere"/></body>'
            for i, (x, h) in enumerate([(-0.4, 0.095), (0, 0.08), (0.4, 0.09), (0.58, 0.14)])
        )
        + "</worldbody></mujoco>"
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    feet = np.array([[1], [2]])
    mot = SimpleNamespace(foot_capsules=feet, model=m)
    meter = ContactAudit(m, feet)
    for i in range(35):
        mujoco.mj_step(m, d)
        before = [v.copy() for v in (d.qpos, d.qvel, d.qacc, d.efc_force)]
        expected = MotorMap.loads(mot, d)
        name, gap = nonfoot_floor(m, d, 0, {1, 2})
        depth, e = max([(-c.dist, tuple(c.geom)) for c in d.contact if 0 not in c.geom] + [(0.0, None)])
        loads, observed, penetration, pair = meter.measure(d)
        np.testing.assert_array_equal(loads, expected)
        assert observed == gap and penetration == depth
        assert meter.floor_contact(d) == (name, gap)
        assert pair == e
        if i == 0:
            assert expected.sum() > 0 and gap > 0 and depth > 0
        for v, w in zip(before, (d.qpos, d.qvel, d.qacc, d.efc_force), strict=True):
            np.testing.assert_array_equal(v, w)


def test_landing_exploration_pairs_share_initial_measurements_not_trajectories():
    from supermimic.badminton.g1_cycle_recovery import explore, initial_states

    class Pool:
        calls = []

        def sample(self, training, n, seed):
            self.calls.append((training, n, seed))
            return {
                "seed": torch.arange(n),
                "v": torch.ones(n, 35),
                "bias": torch.zeros(n, 29),
                "response": torch.full((n,), 0.01),
            }

    pool = Pool()
    sample = initial_states(pool, True, 12, 17, 0.61, True)
    assert pool.calls[-1] == (True, 6, 17)
    for arr in sample.values():
        torch.testing.assert_close(arr[:6], arr[6:])
    sample["v"][0, 1] += 2
    assert sample["v"][6, 1] != sample["v"][0, 1]
    mu = torch.randn(12, 29)
    sigma = torch.rand(29) * 0.19
    raw = explore(mu, sigma, True)
    torch.testing.assert_close((raw - mu)[:6], -(raw - mu)[6:])
    assert torch.std(raw - mu) > 0.001
    valid = initial_states(pool, False, 11, 16, 0.61, True)
    assert pool.calls[-1] == (False, 11, 16) and valid["seed"].unique().numel() == 11
    assert torch.all(valid["v"] == 1.0)
    with pytest.raises(ValueError):
        initial_states(pool, True, 11, 17, 0.61, True)
    with pytest.raises(ValueError):
        explore(mu[:11], sigma, True)


def test_braking_reward_is_relative_to_reference_and_prioritizes_converging_landings():
    from supermimic.badminton.g1_cycle_recovery import braking_score

    q = torch.zeros(4, 36)
    q[:, 2] = 0.75
    q[:, 3] = 1.0
    ref = q.clone()
    q[:, 0] += 1.7
    ref[:, 0] += 1.7
    q[1:, 0] += 0.105
    v = torch.zeros(4, 35)
    vref = v.clone()
    v[:, 0] += 2.0
    vref[:, 0] += 2.0
    v[1, 0] -= 0.36
    v[2, 0] += 0.36
    q[3, 4] = 0.3
    out = braking_score(q, v, ref, vref)
    assert out.shape == (4,) and torch.isfinite(out).all()
    assert out[0] == 1.0 and out[0] > out[1] > out[2] > out[3] >= 0.0
    for val in (v, vref):
        val[:, 0] *= 0
    q[1, 0] = ref[1, 0]
    assert braking_score(q, v, ref, vref)[1] == 1.0


def test_stride_features_use_relative_motion_of_both_phases_without_court_displacement():
    from supermimic.badminton.g1_cycle_stride import descriptor, inputs

    q = np.zeros((7, 36))
    q[:, 0] = np.array([0, 0.4, 0.71, 0.81, 0.93, 1.0, 1.1]) + 6.0
    q[:, 2] = 0.78
    v = np.zeros((7, 35))
    v[:, 0] = [1.0, 2.16, 1.3, 2.5, 2.9, 2.6, 2.3]
    v[:, 2] = [0.0, 0.0, 1.68, 0.5, 0.1, -1.0, 0.0]
    soles = np.array(
        [[0.0, 0.0], [0.08, 0.0], [0.13, 0.15], [0.21, 0.19], [0.1, 0.08], [0.05, 0.0], [0.0, 0.0]]
    )
    meta = descriptor(q, v, soles, 3)
    np.testing.assert_allclose(meta[:3], [0.71, 0.0, 2.16], atol=1e-6)
    np.testing.assert_allclose(meta, descriptor(q - np.r_[3.0, 7.0, np.zeros(34)], v, soles, 3), atol=1e-6)
    table = {
        "body": torch.tensor(np.stack([meta, np.zeros_like(meta)]), dtype=torch.float32),
        "steps": torch.tensor(
            [[1.0, 0.35, 0.0, 0.4, 2.25], [1.0, -0.35, 0.0, 0.4, 1.25], [-1.0, 0.35, 0.0, 0.4, 2.8]]
        ),
    }
    x = torch.zeros(5, 38)
    x[:, 0] = 1.0
    x[0, 29], x[1, 29], x[2, 29], x[3, 29] = 0.35, -0.35, 0.35, 0.40
    x[2, 0] = -1.0
    x[:4, 37] = 0.4
    z = inputs(x, torch.zeros(5, dtype=torch.long), table)
    torch.testing.assert_close(z[:, 0], torch.tensor([1.06, 0.36, 1.06, 1.11, 0.71]))
    torch.testing.assert_close(z[:, 1], torch.tensor([2.25, 2.16, 2.8, 2.16, 2.16]))
    sent = inputs(x, torch.ones(5, dtype=torch.long), table)
    assert torch.isfinite(sent).all()
    x[:, 32:37] += 3
    torch.testing.assert_close(z, inputs(x, torch.zeros(5, dtype=torch.long), table))


def test_stride_descriptor_handles_grounded_impact_and_labels_only_prior_motion():
    from supermimic.badminton.g1_cycle_stride import descriptor

    q = np.zeros((5, 36))
    q[:, 0] = np.arange(5) * 0.021
    v = np.zeros((5, 35))
    v[:, 0] = [0.24, 0.3, 0.4, 0.72, 4.0]
    grounded = np.zeros((5, 2))
    a = descriptor(q, v, grounded, 3)
    assert a[0] == pytest.approx(0.063) and a[2] == pytest.approx(0.72)
    assert np.isfinite(a).all()
    with pytest.raises(ValueError):
        descriptor(q, v, grounded, 5)


def test_rank_loads_compressed_branches_without_changing_training_labels(tmp_path):
    import gzip
    import json

    from supermimic.badminton.g1_cycle_rank import TARGETS, read_samples

    row = dict(
        seed=613751,
        chosen="smash_left",
        decision_x=list(np.arange(38, dtype=float)),
        self_penetration_m=0.003,
        max_joint_excess_rad=0.1,
    )
    row.update(dict.fromkeys(TARGETS[:4], True))
    with gzip.open(tmp_path / "outcomes_000000.jsonl.gz", "wt") as h:
        h.write(json.dumps(row) + "\n")
    (tmp_path / "outcomes_000001.jsonl").write_text(json.dumps(dict(row, seed=613752)) + "\n")
    s, k, x, y = read_samples([tmp_path])
    assert list(s) == [613751, 613752]
    assert list(k) == ["smash_left"] * 2
    np.testing.assert_array_equal(x[0], x[1])
    np.testing.assert_array_equal(y[0], y[1])
    np.testing.assert_array_equal(y[0][-4:], [0, 0, 0, 1])


def test_chain_labels_do_not_cross_a_launch_or_repeated_replica_and_mask_short_trials():
    from supermimic.badminton.g1_cycle_forecast import extended_labels

    # Same launch, two independent executions followed by a censored game.
    outcomes = np.zeros((8, 11), dtype="f")
    outcomes[:, 0:2] = 1.0
    outcomes[[0, 1, 2, 4, 6], 5] = 1.0
    outcomes[[1, 3, 4, 5, 7], 2:4] = 1.0
    outcomes[6:, 10] = -1.0
    seeds = np.array([11] * 6 + [20] * 2)
    replicas = np.array([0] * 4 + [1] * 2 + [0] * 2)
    side = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y = extended_labels(outcomes, seeds, replicas, side)
    np.testing.assert_array_equal(y[:, :11], outcomes)
    assert y.shape == (8, 16)
    # Reply to a jump, two runners, two jumpers, moving return, consecutive legal strokes.
    np.testing.assert_array_equal(y[0, 11:], [1.0, 0.0, 0.0, 1.0, 1.0])
    np.testing.assert_array_equal(y[3, 11:], [0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(y[4, 11:], [1.0, 1.0, 1.0, 1.0, 0.0])
    assert y[6, 14] == 1.0 and y[6, 11] == y[6, 12] == y[6, 13] == y[6, 15] == -1.0
    assert np.all(y[-1, 11:] == -1.0)
    with pytest.raises(ValueError):
        extended_labels(outcomes, seeds, replicas, side * 0)


def test_chain_outcome_actor_zero_bias_load_priors_and_multiaction_mask(tmp_path):
    from supermimic.badminton.g1_cycle_duel import load_policy
    from supermimic.badminton.g1_cycle_forecast import ChainForecast

    net = ChainForecast().eval()
    net.gain.zero_()
    net.repeat_cost.zero_()
    x = torch.randn(3, 8, 64)
    p = torch.randn(3, 8)
    p[:, 6:] = -torch.inf
    with torch.no_grad():
        torch.testing.assert_close(net(x, p)[0], net.base(x[..., :40], p)[0])
        net.gain.fill_(1.35)
        out = net(x, p)[0]
        assert out.shape == (3, 8) and torch.isfinite(out[:, :6]).all() and (-out[:, 6:]).isposinf().all()
        assert net.probabilities(x).shape == (3, 8, 16)
        file = tmp_path / "chain.pt"
        torch.save(dict(format=net.checkpoint_format, network=net.state_dict()), file)
        restored = load_policy(file)
        torch.testing.assert_close(restored(x, p)[0], out)


def test_shared_response_banks_resolve_relative_parentage_without_copying_parameters(tmp_path):
    import json

    from supermimic.badminton.g1_cycle_banks import compose, read_laws
    from supermimic.badminton.g1_cycle_reach import Response

    root = tmp_path / "family"
    first = root / "base"
    second = root / "child"
    third = root / "extra"
    for f in (first, second, third):
        f.mkdir(parents=True)
    files = [d / "response.npz" for d in (first, second, third)]
    for i, f in enumerate(files):
        np.savez(
            f,
            combined=False,
            config="measurement",
            **{f"shot{i}_left_law": np.arange(7) + i, f"shot{i}_left_endpoint": np.arange(3)},
        )
    b = second / "response.json"
    c = third / "response.json"
    compose(b, files[:2], {"shot1_left": "shot0_left"})
    compose(c, [b, files[2]], {"shot2_left": "shot1_left"})
    assert c.stat().st_size < 512
    assert not any(str(tmp_path) in s for s in json.loads(c.read_text())["banks"])
    relocated = tmp_path / "moved"
    root.rename(relocated)
    c = relocated / "extra" / "response.json"
    out = Response(c, 1.0).law
    assert not out["combined"] and out["shot1_left_parent"] == "shot0_left"
    for i in range(3):
        np.testing.assert_array_equal(out[f"shot{i}_left_law"], np.arange(7) + i)
    with read_laws(c) as d:
        assert d["shot2_left_parent"] == "shot1_left" and "config" not in d
    with read_laws(relocated / "base" / "response.npz") as d:
        assert d["config"] == "measurement"


def test_reject_duplicate_incompatible_or_external_response_parameters(tmp_path):
    import json

    from supermimic.badminton.g1_cycle_banks import compose, read_laws
    from supermimic.badminton.g1_cycle_bundle import VERSION, check, digest

    p = tmp_path / "first.npz"
    q = tmp_path / "other.npz"
    np.savez(p, a_left_law=np.zeros(4), combined=False)
    np.savez(q, a_left_law=np.zeros(4), combined=False)
    out = tmp_path / "response.json"
    with pytest.raises(ValueError):
        compose(out, [p, q])
    with pytest.raises(ValueError):
        compose(out, [p], {"a_left": "b_left"})
    np.savez(q, b_left_law=np.zeros(4), combined=True)
    with pytest.raises(ValueError):
        compose(out, [p, q])
    compose(out, [p])
    root = tmp_path / "detached"
    root.mkdir()
    z = root / "response.json"
    cfg = json.loads(out.read_text())
    cfg["banks"] = ["../first.npz"]
    z.write_text(json.dumps(cfg))
    (root / "bundle.json").write_text(json.dumps(dict(format=VERSION, files={"response.json": digest(z)})))
    with pytest.raises(ValueError):
        check(root)
    cfg["banks"] = [str(p)]
    z.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        with read_laws(z):
            pass


@pytest.mark.parametrize("steps", [1, 7, 14, 32, 40])
def test_batched_inverse_flight_keeps_the_same_numerical_integrator(steps):
    from supermimic.badminton import g1_cycle_rk as fast
    from supermimic.badminton import video_flight as ref

    rng = np.random.default_rng(612)
    v = rng.uniform(-15.0, 15.0, (9, 5, 3))[::2, ::-1]
    t = rng.uniform(0.002, 0.17, (5, 1))
    k = rng.uniform(0.15, 0.28, (5, 1))
    assert fast.kernel() is not None
    for args in ((v, t, k), (v[0], 0.07, k[:, 0]), (v[0, 0], 0.042, 0.23), (v[0, 0], t, k), (v[0], t, 0.22)):
        got = fast.flight(*args, steps=steps)
        want = ref.flight(*args, steps=steps)
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b)


def test_inverse_flight_root_search_is_unchanged_and_has_a_reference_fallback(monkeypatch):
    from supermimic.badminton import g1_cycle_rk as fast
    from supermimic.badminton import video_flight as ref

    delta = np.array([[7.0, 0.72, -0.18], [-5.9, -0.21, 1.66], [7.65, 0.37, 0.59]])
    t = np.array([0.68, 1.95, 1.02])
    goal = ref.shoot(delta, t, steps=32)
    np.testing.assert_array_equal(fast.shoot(delta, t, steps=32), goal)
    np.testing.assert_array_equal(fast.shoot(delta[0], t[0], steps=32), ref.shoot(delta[0], t[0], steps=32))
    monkeypatch.setattr(fast, "kernel", lambda: None)
    np.testing.assert_array_equal(fast.shoot(delta, t, steps=32), goal)
    with pytest.raises(ValueError):
        fast.shoot(delta, -0.1)


def test_material_margin_changes_choice_only_for_recognized_floor_and_includes_steps():
    from supermimic.badminton.g1_cycle_tread import confidence, route_margin

    report = dict(stand=3, success=3, drift=0.02, joint=0.06)
    high = confidence(report, 3)
    low = confidence(dict(report, stand=0, success=0, drift=1.3), 3)
    assert low < high and 0 <= low <= high <= 1
    agent = SimpleNamespace(
        names=["bad", "good"],
        book=SimpleNamespace(selected=0),
        tread_risk=0.65,
        tread_reliability={1: {"bad": low, "good": high, "slips": low, "stable": high}},
    )
    ii = np.array([0, 1, 1, 1])
    js = np.array([0, 0, 1, 2])
    steps = [None, SimpleNamespace(name="slips"), SimpleNamespace(name="stable")]
    for k in (0, 2):
        agent.book.selected = k
        assert not np.any(route_margin(agent, ii, js, steps))
    agent.book.selected = 1
    a = route_margin(agent, ii, js, steps)
    assert a.shape == (4,) and a[0] > a[1] and a[2] > a[3] >= a[1]
    assert (a >= 0.0).all() and a.max() <= 0.65
    agent.tread_risk = 0.0
    assert not np.any(route_margin(agent, ii, js, steps))
    with pytest.raises(ValueError):
        confidence(dict(report, success=4), 3)


def test_early_recovery_books_only_new_commands_after_assessed_landing_and_respects_side():
    from supermimic.badminton.g1_cycle_cover import apply, plan
    from supermimic.badminton.g1_cycle_route import Step

    n = 165
    current = np.array([-3.50, -0.84])

    def foot(name, duration, offset):
        q = np.zeros((duration + 1, 36))
        q[:, :2] = np.linspace([0.0, 0.0], offset, duration + 1)
        ctrl = np.full((duration, 29), 0.08)
        b = dict(q=q, v=np.zeros((duration + 1, 35)), ctrl=ctrl, K=np.zeros((duration, 29, 70)))
        return Step(name, np.array(offset), b, np.zeros(2))

    steps = [foot("out", 30, [0.0, -0.40]), foot("in", 30, [0.0, 0.42]), foot("late", 65, [0.0, 0.75])]
    choice = plan(current, np.array([-3.5, 0.0]), steps, 0.47)
    assert choice.name == "in"
    assert plan(current, current, steps, 0.55) is None
    assert plan(current, np.array([-3.5, 0.5]), steps, 0.28) is None
    nom = np.zeros((n + 1, 36))
    nom[:, :2] = current
    d = SimpleNamespace(qpos=nom[0].copy(), qvel=np.zeros(35))
    p = SimpleNamespace(
        active=True,
        step=97,
        free=47,
        in_play=True,
        stance=current.copy(),
        latest={"shot": "lob", "free": 0.47, "displacement": np.zeros(2)},
        translation=np.zeros(2),
        frame=None,
        nom=nom,
        speed=np.zeros((n + 1, 35)),
        K=np.zeros((n, 29, 70)),
        u=np.zeros((n, 29)),
        d=d,
        starts=np.array([current]),
        points=np.array([[-3.2, 0.1, 0.75]]),
        relative_starts=True,
    )
    initial = p.d.qpos.copy()
    apply(p, choice)
    assert p.free == 127 and p.step == 97 and p.latest["free"] == 0.47 and not p.active
    assert not p.u[:97].any() and not p.u[127:].any() and np.allclose(p.u[97:127], 0.08)
    np.testing.assert_array_equal(p.d.qpos, initial)
    np.testing.assert_array_equal(p.latest["displacement"], np.zeros(2))
    np.testing.assert_array_equal(p.nom[:97, :2], np.broadcast_to(current, (97, 2)))
    np.testing.assert_allclose(p.translation, choice.offset)
    np.testing.assert_allclose(p.nom[-1, :2], current + choice.offset)
    np.testing.assert_allclose(p.world_starts[0], current + choice.offset)
    with pytest.raises(ValueError):
        apply(p, choice)


def test_early_recovery_never_acts_on_receivers_or_after_end_of_rally():
    from supermimic.badminton.g1_cycle_cover import consider

    p = SimpleNamespace(cover_gain=1.0, in_play=False)
    assert not consider(p, 103)
    p.in_play = True
    p.step = 103
    p.free = 54
    p.latest = dict(free=0.54)
    assert not consider(p, 103)
    p.free = 53
    p.latest = {"free": 0.53, "cover": {}}
    assert not consider(p, 103)


def test_court_credit_counts_measured_lateral_progress_once_and_debits_each_motor():
    from supermimic.badminton.g1_cycle_history import court_credit

    def hit(side, y, *, run=0.9, stable=True):
        return dict(
            side=side,
            planned=True,
            legal=True,
            stable=stable,
            approach_m=run,
            root_at_launch=[3.0, y, 0.65],
            root_at_hit=[0.0, 0.0, 0.0],
        )

    audit = dict(joint_excess_rad=0.01, self_depth_m=0.0, ground_depth_m=0.01)
    row = dict(
        cycles=[
            hit(0, 0.0),
            hit(1, 0.0),
            hit(0, 1.2),
            hit(1, 1.0),
            hit(0, 1.2),
            hit(1, 4.0, run=0.5),
            hit(0, -2.0, stable=False),
            hit(1, -3.0),
        ],
        motor_audit=[audit, dict(audit, joint_excess_rad=0.189)],
    )
    g, cost = court_credit(row)
    assert np.allclose([g[2], g[3], g[4], g[7]], [2.16, 3.3, 0.0, 1.38])
    assert 5 not in g and 6 not in g
    assert np.allclose(cost, [0.0, 0.7])
    row["motor_audit"][0]["self_depth_m"] = np.nan
    with pytest.raises(ValueError):
        court_credit(row)


def test_ppo_compact_log_uses_only_executed_features_and_keeps_action_ids(tmp_path):
    from supermimic.badminton.g1_cycle_arena import logged_proposals
    from supermimic.badminton.g1_cycle_forecast import dataset
    from supermimic.badminton.g1_cycle_history import LABELS, RallyMemory

    rng = np.random.default_rng(42)
    state = rng.normal(size=(3, 4, RallyMemory.width)).astype("f")
    prior = np.zeros(state.shape[:2], dtype="f")
    prior[0, 2:] = -np.inf
    action = np.array([1, 0, 3])
    files = []
    for small in [False, True]:
        payload = logged_proposals(state, prior, action, small)
        path = tmp_path / f"batch_{int(small)}.npz"
        np.savez_compressed(
            path,
            **payload,
            chosen=action,
            seed=np.array([1, 1, 2]),
            outcomes=np.zeros((3, len(LABELS))),
            replica=np.zeros(3),
            side=np.array([0, 1, 0]),
        )
        files.append(path)
    for full, small in zip(dataset(files[:1], chain=True), dataset(files[1:], chain=True), strict=True):
        np.testing.assert_array_equal(full, small)
    with np.load(files[1]) as data:
        broken = dict(data)
    broken["chosen"][0] = 2
    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, **broken)
    with pytest.raises(ValueError):
        dataset([bad])


def test_error_gated_landing_is_bit_identical_at_rest_and_uses_only_current_sensors():
    from supermimic.badminton.g1_cycle_recovery import correction_weight, overlay
    from supermimic.badminton.g1_cycle_rl import LandingCourse

    x = torch.zeros(5, 195)
    anchor, raw = torch.randn(5, 29), torch.full((5, 29), 20.0)
    x[0, 41:] = 4.0
    x[1, 0], x[1, 35] = 1.8, -0.9
    x[2, 0] = 4.3
    x[3, 4] = 3.0
    x[4, 38] = 3.1
    gain = 3.2
    a = overlay(x, anchor, raw, gain)
    assert torch.equal(a[:2], anchor[:2].tanh())
    assert torch.equal(correction_weight(x).flatten(), torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]))
    scale = torch.tensor([gain] * 12 + [gain * 0.68] * 3 + [gain * 0.22] * 14)
    torch.testing.assert_close(a[2:] - anchor[2:].tanh(), scale.expand(3, -1))
    # The same sampled raw action is used for log probability before and after motor projection.
    course = LandingCourse.__new__(LandingCourse)
    course.correction = None
    assert torch.equal(course.motor_action(raw), raw.tanh())
    course.correction = a
    assert torch.equal(course.motor_action(raw), a)
    with pytest.raises(ValueError):
        overlay(x, anchor, raw, 4.1)


def test_landing_overlay_validates_anchor_and_preserves_it_on_initialization(tmp_path):
    from supermimic.badminton.g1_cycle_recovery import (
        initialize_correction,
        overlay,
        policy_id,
    )
    from supermimic.badminton.g1_cycle_rl import Actor, Landing

    policy, control = Actor(195, 32, 0.1), Actor(195, 32, 0.1)
    optimizer = torch.optim.AdamW(policy.parameters())
    x = torch.randn(5, 195)
    policy.actor(x).sum().backward()
    optimizer.step()
    assert policy.actor[-1].weight in optimizer.state
    initialize_correction(policy, optimizer)
    assert policy.actor[-1].weight not in optimizer.state and policy.actor[0].weight in optimizer.state
    expected = control.actor(x)
    assert torch.equal(overlay(x, expected, policy.actor(x), 3.2), expected.tanh())
    cfg = dict(
        keys=["trial_left"],
        frozen_prefix="anchor.pt",
        landing_lag=9,
        repeat=4,
        strength=1.28,
        width=195,
        hidden=32,
        std=0.1,
        correction_gain=3.2,
    )
    path = tmp_path / "policy.pt"
    torch.save(dict(actor=policy.state_dict(), prefix_actor_id=policy_id(control.actor), config=cfg), path)
    lnd = Landing(path, 4, 1.28, base=control)
    assert torch.equal(lnd.policy.actor(x), policy.actor(x))
    with pytest.raises(ValueError):
        Landing(path, 4, 1.28, base=policy)
    with pytest.raises(ValueError):
        Landing(path, 4, 1.28)


def test_off_ball_features_ignore_future_receive_and_report_only_pre_action_quantities():
    from supermimic.badminton.g1_cycle_cover_fit import features, rotation

    prev = dict(
        free=1.8, impact=1.3, predicted=[-2.0, 0.3, 1.7, -1.0, 0.0, -4.0], requested=[11.0, -1.0, 12.0]
    )
    steps = np.array([[0.0, 0.0], [0.21, 0.21]])
    xy = np.array([-3.7, 0.4])
    projection = np.array([5.4, 0.2, 2.2, 3.1])
    times = np.array([0.0, 0.43])
    x = features(prev, projection, xy, 0, 0.04, steps, times)
    z = features(
        dict(
            prev,
            state=np.full(6, np.nan),
            cover={"estimated_gain": np.nan},
            recovery="bad",
            opponent_action=76,
        ),
        projection,
        xy,
        0,
        0.04,
        steps,
        times,
    )
    assert np.array_equal(x, z) and len(x) == 2
    assert not np.array_equal(x[0], x[1])
    assert np.allclose(rotation(np.pi / 2) @ np.array([1.0, 0.0]), [0.0, 1.0])
    with pytest.raises(ValueError):
        features(prev, projection, xy, 0, 0.04, steps, -times)


def test_cover_step_decision_changes_only_scheduled_motor_targets(monkeypatch):
    from supermimic.badminton import g1_cycle_cover as cover

    q = np.array([3.83, 0.23, 0.73, 1.0, 0.0, 0.0, 0.0])
    physical = SimpleNamespace(qpos=q, qvel=np.zeros(35))
    step = SimpleNamespace(ticks=40, name="test")
    prev = dict(
        shot="smart",
        free=1.8,
        impact=1.3,
        predicted=[2.0, 0.3, 1.7, 1.0, 0.0, -4.0],
        requested=[-11.0, -1.0, 18.0],
    )
    actions = []

    def apply(p, s):
        p.latest["cover"] = {"name": s.name}
        actions.append(s)

    monkeypatch.setattr(cover, "apply", apply)
    p = SimpleNamespace(
        d=physical,
        frame=None,
        free=180,
        step=230,
        latest=prev,
        steps=[step],
        in_play=True,
        cover_policy=SimpleNamespace(choose=lambda *args: (step, 0.13)),
        cover_min=0.01,
        u=np.zeros((500, 29)),
    )
    start = q.copy()
    assert cover.consider(p, 230)
    assert not cover.consider(p, 230)
    assert actions == [step] and p.latest["cover"]["estimated_gain"] == 0.13
    np.testing.assert_array_equal(q, start)
    p.latest.pop("cover")
    p.d.qvel[0] = 0.38
    assert not cover.consider(p, 230)


def test_cover_teacher_counts_time_for_both_preparatory_steps():
    from supermimic.badminton.g1_cycle_cover_fit import Reach

    reach = Reach(
        [dict(home=[0.0, 0.0], point=[0.3, -0.5, 1.8], lead=41)], {"side": (0.5, np.array([0.4, 0.1]))}
    )
    assert 8 not in reach.trees and 9 in reach.trees
    assert reach.trees[18].n == 1 and reach.trees[19].n == 2
    assert reach.trees[19].query([0.7, -0.4, 1.8])[0] < 1e-7


@pytest.mark.parametrize("hand,x", [("left", -3.5), ("right", 3.5)])
def test_arm_envelope_has_same_dynamics_as_the_original_probe_and_is_private(hand, x):
    from supermimic.badminton.g1_cycle_envelope import margins
    from supermimic.badminton.g1_cycle_probe import Projection
    from supermimic.badminton.g1_skills import equilibrium

    m, d, w = build(hand)
    q, u = equilibrium(m, w, hand, (x, 0.0))
    d.qpos[:] = q
    d.qvel[:] = 0.0
    d.ctrl[w.a] = u
    mujoco.mj_forward(m, d)
    site = m.site("near/sweet_spot").id
    direction = d.site_xmat[site].reshape(3, 3)[:, 2]
    flight = np.r_[d.site_xpos[site] + 0.62 * direction, -10.0 * direction]
    p = SimpleNamespace(
        m=m,
        d=d,
        mot=w,
        hand=hand,
        dt=0.0005,
        names=["a"],
        book=[dict(hits=np.ones((7, 8)))],
        docs=[dict(lead=6)],
        site=site,
        K=np.zeros((7, 29, 70)),
        nom=np.tile(q, (7, 1)),
        speed=np.zeros((7, 35)),
        u=np.tile(u, (7, 1)),
        kp=m.actuator_gainprm[w.a, 0],
        limit=m.actuator_forcerange[w.a, 1],
    )
    a = SimpleNamespace(
        name="a",
        stop=6,
        combined=False,
        desired=np.array([12.0, 1.0, 7.0]),
        tracker=SimpleNamespace(drag=0.219),
    )
    probe = Projection(p, a, 0, flight, braking=True)
    batch = np.random.default_rng(671).uniform(-0.062, 0.062, (8, 14))
    old = probe.run(batch)
    new, arm = probe.arm(batch)
    np.testing.assert_array_equal(old, new)
    assert arm.shape == (8, 4, 7)
    np.testing.assert_array_equal(new[:, 15:17], arm[:, :2, 3])
    assert np.all(arm[:, 0] >= arm[:, 2] - 1.0e-8) and np.all(arm[:, 0] <= arm[:, 3] + 1.0e-8)
    limits = m.jnt_range[probe.dof + 1 : probe.dof + 8]
    assert np.all(margins(arm, limits) >= margins(arm, limits, brake_time=0.0))
    np.testing.assert_array_equal(q, d.qpos)
    assert not np.any(d.qvel) and d.time == 0.0
    np.testing.assert_array_equal(d.ctrl[w.a], u)
    np.testing.assert_array_equal(p.u, np.tile(u, (7, 1)))


def test_arm_guard_corrects_a_predicted_crossing_without_worsening_legal_contact():
    from supermimic.badminton.g1_cycle_envelope import margins, solve

    class Predictor:
        model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
        dof = 22
        peak = 1.18

        def arm(self, a):
            y = np.zeros((len(a), 17))
            y[:, 3] = 30.0
            y[:, 13] = 10.0
            envelope = np.zeros((len(a), 4, 7))
            envelope[:, 3, 4] = self.peak + 0.5 * a[:, 4]
            return y, envelope

    model = Predictor()
    delta, info = solve(model, 0.08)
    assert info["after"] <= 0.08 and info["before"] > 0.17 and np.linalg.norm(delta) < 0.46
    model.peak = 1.04
    assert solve(model, 0.08) is None
    with pytest.raises(ValueError):
        margins(np.zeros((2, 4, 7)), np.zeros((7, 2)))


def test_online_reception_inputs_precede_calibration_and_never_read_outcomes():
    from supermimic.badminton.g1_cycle_reception import (
        assemble,
        describe,
        recorded,
        rotation,
    )

    yaw = 0.056
    home = np.array([-3.25, 0.15])
    other = np.array([3.23, 0.19])
    step = (0.42, np.array([-0.1, 0.3]))
    d = dict(
        home=[-3.65, 0.0],
        point=[-3.1, 0.88, 1.32],
        finish_home=[-3.35, 0.0],
        incoming=[-4.0, 0.3, -1.0],
        outgoing=[12.0, 0.1, 5.0],
        lead=39,
        follow=48,
    )
    e = dict(
        side=0,
        shot="a",
        impact=1.42,
        start=1.03,
        free=1.90,
        decision_s=0.1,
        decision_drag=0.22,
        predicted=[-3.1, 0.44, 1.31, -3.9, 0.4, -0.93],
        nominal_request=[12.0, 0.2, 6.0],
        requested=[888.0, 999.0, 500.0],
        step="s",
    )
    row = dict(
        stances=[dict(start=home, yaw=yaw), dict(start=other, yaw=-0.025)],
        decisions=[e, dict(e, side=1, step=None), dict(e, step=None)],
        winner=1,
    )
    samples = list(recorded(row, {"a": d}, {"s": step}))
    _, feat, request, _, _ = samples[0]
    expected = describe(0, home, yaw, other, d, step, e["predicted"], 1.32, 0.22)
    np.testing.assert_allclose(expected, feat)
    np.testing.assert_array_equal(request, e["nominal_request"])
    actual = assemble(feat[None], request[None], np.array([[4.0, -0.3, 1.8, 2.5]]))
    assert actual.shape == (1, 66) and actual.dtype == np.float32
    np.testing.assert_allclose(samples[-1][1][1:3], home + rotation(yaw) @ (step[1] + np.array([0.3, 0.0])))
    e.update(requested=[1.0, 2.0, 3.0], outgoing=[np.nan], future=[np.nan])
    row.update(winner=0, cycles=[{}])
    revised = list(recorded(row, {"a": d}, {"s": step}))
    for before, after in zip(samples, revised, strict=True):
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)


def test_outcome_prior_is_bounded_and_preserves_ties_and_ppo_float_precision():
    from supermimic.badminton.g1_cycle_duel import adjust_prior

    prior = np.array([0.02, -1.0, 0.02], dtype="f")
    score = np.array([300.0, -0.3, -500.0])
    np.testing.assert_array_equal(prior, adjust_prior(prior, score, 0.0))
    np.testing.assert_array_equal(prior, adjust_prior(prior, np.ones(3), 2.0))
    new = adjust_prior(prior, score, 1.3)
    assert new.dtype == prior.dtype and abs(new - prior).max() <= 3.25
    assert new[0] > new[2]
    with pytest.raises(ValueError):
        adjust_prior(prior, np.array([1.0, np.nan, 0.4]), 1.0)


def test_stance_policy_uses_only_measured_support_and_candidate_geometry():
    from supermimic.badminton.g1_cycle_duel import DIRECTIONS, WIDTH
    from supermimic.badminton.g1_cycle_readiness import inputs, stance

    q = np.zeros(36)
    q[:4] = [-3.3, 0.4, 0.75, 1.0]
    v = np.zeros(35)
    v[:2] = [0.65, -0.31]
    samples = [(0.035, q.copy(), v.copy(), [0.01, 0.02], [230.0, 65.0], 0.0)]
    p = SimpleNamespace(
        hand="left", latest={"shot": "d"}, free=8, frame=None,
        stance=q[:2].copy(), translation=np.zeros(2),
        nom=np.tile(q, (12, 1)), speed=np.zeros((12, 35)),
        motion_log=SimpleNamespace(samples=samples),
        docs=[dict(home=q[:2].copy(), point=[-2.8, 0.5, 2.02],
                   incoming=[-4.0, 0.0, -1.0], finish_home=[-3.0, 0.2], lead=31)],
    )
    shot = np.r_[p.docs[0]["point"], p.docs[0]["incoming"]]
    opts = [(0.0, 52, 0, shot, None, 0.1)]
    phys = np.zeros((len(DIRECTIONS), WIDTH), dtype=np.float32)
    x = inputs(p, 0.04, opts, phys)
    assert x.shape == (len(DIRECTIONS), 98)
    assert x[0, 0] == 1.0 and x[0, 6] == pytest.approx(0.65)
    p.nom[5:] = 12
    p.speed[5:] = 13
    p.latest["irrelevant_future"] = 9.2
    np.testing.assert_array_equal(inputs(p, 0.04, opts, phys), x)
    frame = Stance(q[:2], [0.087, 0.029], 0.12)
    p.frame = frame
    q_w, v_w = q.copy(), v.copy()
    q_w[:3] = frame.global_position(q[:3])
    v_w[:3] = frame.R @ v[:3]
    samples[0] = (0.035, q_w, v_w, *samples[0][3:])
    world = np.r_[frame.global_position(shot[:3]), frame.R @ shot[3:]]
    rotated = inputs(p, 0.04, [(0.0, 52, 0, world, None, 0.1)], phys)
    np.testing.assert_allclose(rotated, x, atol=1e-6)
    samples[0][4][1] = 0.0
    assert not np.array_equal(inputs(p, 0.04, opts, phys), x)
    with pytest.raises(ValueError, match="causal"):
        stance(p, 0.03)
    with pytest.raises(ValueError, match="causal"):
        stance(p, 0.21)


def test_support_labels_penalize_a_missed_recovery_only_on_the_affected_side():
    from supermimic.badminton.g1_cycle_readiness import outcome, utility

    e = dict(side=0, legal=True, stable=True, approach_m=1.02, bilateral_cycle=True)
    row = dict(
        cycles=[e, dict(e, side=1)], contacts=2, nets=2, stable=False, fault="ground",
        decisions=[dict(side=i, shot="drive") for i in [0, 1, 0]], side_ok=[False, True],
    )
    np.testing.assert_array_equal(outcome(row, 0), [0, 0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(outcome(row, 2), [1, 1, 0, 0, 0, 0, 0])
    row["fault"] = "timeout"
    assert outcome(row, 2) is None
    row["fault"] = "end"
    assert outcome(row, 2) is None
    assert outcome(row, 0)[-1] == -1.0
    row["fault"] = "fall"
    row["side_ok"] = [True, False]
    assert outcome(row, 2) is None
    assert outcome(row, 1)[0] == 1
    y = torch.zeros((2, 7))
    y[:, 0] = torch.tensor([0.24, 0.05])
    assert utility(y)[0] < utility(y)[1]


def test_readiness_checkpoint_is_optional_and_changes_only_the_action_prior(tmp_path):
    from supermimic.badminton.g1_cycle_duel import adjust_prior
    from supermimic.badminton.g1_cycle_readiness import TASKS, configure, loss, network

    x = np.zeros((3, 98), dtype=np.float32)
    opts = SimpleNamespace(readiness_policy=tmp_path / "risk.pt", readiness_gain=0.4,
                           relative_starts=True, play="duel")
    model = network(98)
    torch.save(dict(version="g1_stance_1", tasks=TASKS, members=[model.state_dict()],
                    mean=torch.zeros(98), std=torch.ones(98)), opts.readiness_policy)
    a, b = SimpleNamespace(), SimpleNamespace()
    configure([a, b], opts)
    z, risk = a.readiness_model.score(x)
    assert a.readiness_model is b.readiness_model and np.all((risk > 0) & (risk < 1))
    np.testing.assert_allclose(adjust_prior(np.zeros(3), z, opts.readiness_gain), 0, atol=1e-6)
    opts.readiness_gain = 0.0
    configure([a, b], opts)
    assert a.readiness_model is b.readiness_model is None
    y = torch.ones((1, 7))
    y[0, 0] = -1
    logits = torch.zeros_like(y, requires_grad=True)
    loss(logits, y).backward()
    assert logits.grad[0, 0] == 0 and logits.grad[0, 1] < 0
    opts.readiness_gain = 1.0
    opts.play = "return"
    with pytest.raises(ValueError, match="competitive"):
        configure([a], opts)



def test_movement_reward_requires_launch_before_impact_then_recovery():
    from supermimic.badminton.g1_cycle_options import movement_credit

    n = 9
    trajectory = torch.zeros(90, n, 7)
    trajectory[:, :, 5] = 1
    trajectory[28:62, :, 3:5] = 0.15
    trajectory[45, :, 6] = 1.0
    trajectory[28:, :, 0] = 1.15
    trajectory[10:28, :, 2] = 2.5
    # No run before takeoff. Drifting during flight does not count.
    trajectory[:40, 1, 0] = 0.0
    trajectory[45, 2, 6] = 0.0
    trajectory[:28, 3, 4] = 0.13  # only one foot was planted
    trajectory[62:, 4, 3:5] = 0.08  # no touchdown
    trajectory[62:, 5, 2] = 0.65  # still running
    trajectory[30:, 6, 5] = 0  # hit after deactivation
    strike = torch.zeros(n, 8)
    strike[:, 3:7] = torch.tensor([2.4, 35.0, 4.0, -4.0])
    good = torch.ones(n, dtype=torch.bool)
    fallen = ~good
    fallen[7] = True
    excess = torch.zeros(n)
    excess[8] = 0.175
    val = movement_credit(trajectory, torch.zeros(n, 2), strike, good, good, fallen, excess)
    assert val[0] == pytest.approx(1.0)
    assert torch.all(val[[1, 2, 6, 7]] == 0)
    assert torch.all(val[3:6] <= 0.211)
    assert val[8] < val[0] * 0.20
    assert not movement_credit(trajectory, torch.zeros(n, 2), strike, ~good, good, fallen, excess).any()
    assert not movement_credit(trajectory, torch.zeros(n, 2), strike, good, ~good, fallen, excess).any()



def test_swept_release_checks_subtick_clearance_and_never_changes_a_live_pose():
    from supermimic.badminton.g1_cycle_release import swept_arms

    x = np.zeros((2, 4, 71))
    x[:, :, :3] = [0.5, 2.1, 0.7]
    x[:, :, 3] = 1
    x[:, :, 8] = np.arange(4)
    x[:, :, 43] = 100.0
    x[1, 0, 42], x[1, 1, 42] = 22.0, -22.0
    before = x.copy()
    q = swept_arms(x)
    assert q.shape == (2, 12, 36)
    np.testing.assert_allclose(q[:, 3::4, 7:], x[:, 1:, 7:36], atol=1e-12)
    np.testing.assert_allclose(q[0, :, 8], np.arange(1, 13) / 4)
    assert q[1, 1, 7] == pytest.approx(0.055)
    np.testing.assert_array_equal(x, before)
    with pytest.raises(ValueError):
        swept_arms(x, 0)


def test_window_deadlines_keep_each_contact_clock_and_hand():
    from supermimic.badminton.g1_cycle_window import ReachSet

    # Same point in world coordinates, two preparations. Only the quicker
    # one can make the 1.01 m ball before tick 6. No accepted contact here.
    docs = [dict(point=[-2., .1, 1.], home=[-3., .1], finish_home=[-2.99, .1], lead=4)]
    bank = ReachSet(docs, [([0., .50], 3)])
    trajectory = np.array([[-2., .5, h] for h in [2., 1.8, 1.6, 1.35, 1.01, .96, .81]])
    assert bank.margin(trajectory, [-3., 0.], 0., -1., .10) == -2
    assert bank.margin(trajectory[:, :] + [0., -.5, 0.], [-3., 0.], 0., -1., .10) == 1
    assert bank.margin(trajectory, [-3., 0.], 0., 1., .10) is None
    assert bank.margin(trajectory, [-3., -1.], 0., -1., .10) is None


def test_window_rotation_and_court_filter():
    from supermimic.badminton.g1_cycle_window import ReachSet, classify

    doc = dict(point=[2.4, .2, .8], home=[1.4, .2], finish_home=[1.4, .2], lead=1)
    rotated = ReachSet([doc], [])
    path = np.array([[2.1, 1.0, .8], [2., 1., .8]])
    assert rotated.margin(path, [2., 0.], np.pi / 2, 1., .09) == 0
    assert classify(0) == "filtered"
    assert classify(-11) == "late_11_30"
    assert classify(-31) == "late_31_plus"
    assert classify(-1) == "late_1_10"
    assert classify(None) == "geometry"
    assert rotated.margin(path, [2., 0.], 0., 1., .09) is None
    off = ReachSet([dict(doc, finish_home=[1.4, 4.])], [])
    assert off.margin(path, [2., 0.], np.pi / 2, 1., .09) is None


def test_branch_clock_freezes_only_the_decision_and_keeps_delayed_observations():
    from supermimic.badminton.g1_cycle_branches import branch_clock
    from supermimic.badminton.g1_cycle_sensor import Sensor

    sensor = Sensor(delay=3, noise=.004, period=1, loss=.08, refresh=12, scan_gap=3)
    assert branch_clock(sensor, 7, []) == (7, sensor)
    tick, same = branch_clock(sensor, 7, [{"decision_s": .14}])
    assert tick == 14 and same.refresh == same.scan_gap == 0
    assert sensor.refresh == 12 and sensor.scan_gap == 3
    a, b = sensor.start(420), same.start(420)
    for j in range(tick + 1):
        p = np.array([.03 * j, .01 * j, 2.0 - .001 * j**2])
        left, right = a.read(j, p), b.read(j, p)
        if left is None:
            assert right is None
        else:
            np.testing.assert_array_equal(left, right)
    assert a.n == b.n and a.drag == b.drag
    with pytest.raises(ValueError):
        branch_clock(sensor, 7, [{"decision_s": .2}])


def test_branch_clock_rejects_unmatched_trajectories_before_labeling():
    from supermimic.badminton.g1_cycle_branches import same_observation

    row = dict(decision_s=.1, decision_drag=.21, estimated_state=[2, 4, 3, -8, .5, -2], samples=6)
    assert same_observation(row, dict(row, chosen="independent"))
    assert not same_observation(row, dict(row, samples=5))
    assert not same_observation(row, dict(row, decision_s=.11))
    assert not same_observation(row, dict(row, estimated_state=[2, 4, 3, -8.5, .5, -2]))


def test_deferred_handoff_samples_flight_while_prior_motion_finishes(monkeypatch):
    from supermimic.badminton import g1_cycle_match as game

    p = SimpleNamespace(
        free=14, latest={"shot": "previous"}, frame=None, steps=[True], measured=None,
        available=lambda: np.ones(1, bool)
    )
    seen = []
    def decisions(player, now, *args, **kwargs):
        seen.append((now, player.latest["shot"]))
        return []

    monkeypatch.setattr(game.route, "options", decisions)
    monkeypatch.setattr(game.cover, "enabled", lambda *_: False)
    flight = SimpleNamespace(state=lambda t: np.array([1. - 4 * t, 0., 2., -4., 0., -.5]))
    engine = game.Exchange([p, SimpleNamespace()], "student", .5, watch=7, handoff_delay=20)
    for j in range(15):
        engine.observe(j * 20, flight, 1)
        if 7 <= j < 14:
            assert p.measured is None
    assert seen == [(.07, "previous"), (.14, "previous")]
    assert engine.log[0]["deferred_ticks"] == 7
    assert engine.log[0]["decision_s"] == .14
    assert p.free == 14 and p.measured is not None


def test_handoff_delay_is_one_bounded_wait_with_zero_preserving_legacy_timing():
    from supermimic.badminton.g1_cycle_match import handoff_ticks

    assert handoff_ticks(17, 50, 0, {}) == 0
    assert handoff_ticks(17, 50, 10, {}) == 10
    assert handoff_ticks(17, 15, 10, {}) == 0
    assert handoff_ticks(17, 22, 30, {}) == 5
    assert handoff_ticks(17, 20, 30, {"deferred_ticks": 4}) == 0
    with pytest.raises(ValueError):
        handoff_ticks(0, 20, -2, {})


def test_relay_start_in_local_coordinates_preserves_translation_error_and_velocity():
    from supermimic.badminton.g1_cycle_starts import relative_state

    f = Stance(np.array([2.5, 0.3]), np.array([-.2, .45]), .5)
    origin = np.array([1.9, -.12])
    q = np.zeros(36)
    v = np.arange(35.) * .01
    q[:3] = f.global_position(np.r_[origin + [.12, -.07], .76])
    q[3:7] = f.quaternion
    q[7:] = np.linspace(-.2, .3, 29)
    v[:3] = f.R @ [.2, -.1, .01]
    saved = (q.copy(), v.copy())
    out, speed = relative_state(q, v, f, origin)
    np.testing.assert_allclose(out[:7], [.12, -.07, .76, 1., 0., 0., 0.], atol=1e-12)
    np.testing.assert_allclose(speed[:3], [.2, -.1, .01])
    np.testing.assert_array_equal(out[7:], saved[0][7:])
    np.testing.assert_array_equal(speed[3:], saved[1][3:])
    np.testing.assert_array_equal(q, saved[0])
    np.testing.assert_array_equal(v, saved[1])


def test_relay_start_pool_keeps_side_and_split_without_allocation_per_motion(tmp_path):
    from supermimic.badminton.g1_cycle_starts import TransferStarts

    q = np.zeros((4, 36))
    q[:, :4] = [.1, -.02, .76, 1.]
    q[:, 7] = [.12, -.18, .23, -.4]
    q[3, 2] = .28  # already falling
    np.savez_compressed(
        tmp_path / "transfer_0.npz", q=q, v=np.zeros((4, 35)), side=[1, 1, 0, 1], seed=[14, 15, 16, 17],
    )
    bank = SimpleNamespace(names=["a_right", "b_right"])
    starts = TransferStarts([tmp_path], bank, "cpu", 1.0)
    for train, value in ((False, .12), (True, -.18)):
        pos, vel = torch.zeros(3, 36), torch.zeros(3, 35)
        pos[:, 0] = torch.tensor([2., 4., 5.])
        applied = starts.reset(pos, vel, torch.tensor([0, 1, 1]), torch.Generator(), train)
        assert applied.all()
        torch.testing.assert_close(pos[:, 0], torch.tensor([2.1, 4.1, 5.1]))
        torch.testing.assert_close(pos[:, 7], torch.full((3,), value))
    with pytest.raises(ValueError):
        TransferStarts([tmp_path], SimpleNamespace(names=["a_left", "b_right"]), "cpu", .5)


def test_relay_sampler_keeps_only_starts_after_a_previous_stroke_and_before_timeout():
    from supermimic.badminton.g1_cycle_starts import collect_starts

    samples = [(i * .005, np.r_[1.8, .3, .75, 1., np.zeros(32)], np.zeros(35)) for i in range(24)]
    player = SimpleNamespace(
        frame=None, nom=np.tile([1.74, .32], (12, 1)), motion_log=SimpleNamespace(samples=samples)
    )
    opening = dict(side=0, shot="one_left", start=.0)
    later = dict(side=0, shot="two_left", approach=.07, start=.11, step="side", decision_s=.05)
    row = dict(seed=77, duration=.10, decisions=[opening, later])
    items = collect_starts(row, [player])
    assert len(items) == 1 and items[0]["tick"] == 7 and items[0]["side"] == 0
    np.testing.assert_allclose(items[0]["q"][:2], [.06, -.02])
    row["duration"] = .12
    assert [z["tick"] for z in collect_starts(row, [player])] == [7, 11]

@pytest.mark.parametrize("seed", range(9))
def test_twin_feeds_are_legal_opposite_depths_from_the_same_location(seed):
    from supermimic.badminton.g1_cycle_native import court_feed
    from supermimic.badminton.g1_rally import Air

    shots = []
    for kind, limits in (("twin_drop", (.75, 2.2)), ("twin_clear", (5.35, 6.62))):
        a = court_feed("left", 83482 + seed, kind)
        b = court_feed("right", 83482 + seed, kind)
        np.testing.assert_allclose(b, a * [-1, 1, 1, -1, 1, 1], atol=1e-9)
        flight = Air(0., a[:3], a[3:])
        t, fault = flight.fault()
        assert fault == "ground" and flight.net() is not None
        position = flight.state(t)
        assert limits[0] <= -position[0] <= limits[1] and abs(position[1]) <= 2.59
        shots.append((a, position))
    np.testing.assert_array_equal(shots[0][0][:3], shots[1][0][:3])
    assert abs(shots[0][1][1] - shots[1][1][1]) < .005
    assert np.linalg.norm(shots[0][0][3:] - shots[1][0][3:]) > 1.


@pytest.mark.parametrize("side", [0, 1])
def test_twin_results_use_measured_positions_and_include_misses(side):
    from supermimic.badminton.g1_cycle_twins import compare

    sign = 1 - 2 * side
    stances = [{"start": [-3., .1]}, {"start": [3., .4]}]

    def example(seed, dist, velocity, shot):
        state = [sign, .4, 2., -sign * velocity, 0., 3.]
        cycle = dict(
            side=side, shot=shot, planned=True, legal=True, stable=True,
            bilateral_cycle=velocity > 11., root_at_hit=[sign * (dist - 3.), 1., 1.],
        )
        return dict(
            key="start", seed=seed, stances=stances, opening=state, fault="ground", nets=int(bool(shot)),
            stable=True, decisions=[dict(shot=shot, state=state, side=side)], cycles=[cycle] if shot else [],
        )

    short = [example(6, 1.4, 6, "near"), example(9, 1.4, 6, None)]
    deep = [example(9, -1.1, 21, "far"), example(6, -1.1, 21, "far")]
    result = compare(short, deep)
    assert result["pairs"] == 2 and result["counts"]["deep_jump"] == 2
    assert result["counts"]["with_jump"] == result["counts"]["opposite"] == 1
    assert result["rows"][0]["deep"]["toward_net_m"] == pytest.approx(-1.1)
    assert result["rows"][1]["short"]["toward_net_m"] is None
    deep[1]["cycles"][0]["root_at_hit"][0] = -2. * sign
    assert compare(short, deep)["counts"]["opposite"] == 0
    with pytest.raises(ValueError, match="unmatched"):
        compare(short, deep[:1])
    with pytest.raises(ValueError, match="unique"):
        compare(short, deep + [deep[1]])
    deep[1]["opening"][0] *= 1.01
    with pytest.raises(ValueError, match="velocity"):
        compare(short, deep)


def test_velocity_contrast_rejects_different_controllers_and_early_motor_changes():
    from copy import deepcopy

    from supermimic.badminton.g1_cycle_twinfilm import validate

    a = dict(
        seed=78, stances=[1, 2], handedness=["left", "right"], opening=[1., 0., 2., -4., 0., 5.],
        config=dict(zone="twin_drop", out="a", noise=.01), aim=[{"decision_s": .03}], assisted=False,
    )
    b = deepcopy(a)
    b["opening"][3] = -16.
    b["config"].update(zone="twin_clear", out="b")
    trace = dict(
        initial_0=np.ones(71), initial_1=np.ones(71), motor_ticks_0=np.arange(0, 100, 20),
        motor_0=np.zeros((5, 29)), serve=a["opening"],
    )
    other = deepcopy(trace)
    other["serve"] = b["opening"]
    other["motor_0"][4, 1] = .1
    assert validate(a, b, trace, other) == pytest.approx(.04)
    other["motor_0"][1, 1] = .1
    with pytest.raises(ValueError, match="Early"):
        validate(a, b, trace, other)
    other["initial_1"][5] += .01
    with pytest.raises(ValueError, match="state"):
        validate(a, b, trace, other)
    b["config"]["noise"] = .0
    with pytest.raises(ValueError, match="controllers"):
        validate(a, b, trace, other)


def test_intercept_residual_changes_controls_only_and_respects_trust():
    from supermimic.badminton.g1_cycle_adapt import apply, displacement

    table = {"shot_adjust": np.ones((4, 29, 3)), "shot_trust": np.array([.25, .23, .12]), "deadzone": .06}
    u = np.full((11, 29), .17)
    before = u.copy()
    apply(table, "shot", u[2:6], [.01, 0., 0.], 1.)
    np.testing.assert_array_equal(u, before)
    d = apply(table, "shot", u[2:6], [.4, .2, -.1], 1.)
    assert np.linalg.norm(d / table["shot_trust"]) == pytest.approx(1.)
    np.testing.assert_allclose(d / d[0], [1., .5, -.25])
    np.testing.assert_array_equal(u[:2], before[:2])
    np.testing.assert_array_equal(u[6:], before[6:])
    np.testing.assert_allclose(u[2:6] - before[2:6], d.sum())
    with pytest.raises(ValueError):
        displacement(np.ones(3), np.zeros(3), 1.)
    with pytest.raises(ValueError):
        apply(table, "shot", u, np.ones(3), 1.)


def test_intercept_residual_is_equivalent_to_recentring_feedback():
    from supermimic.badminton.g1_cycle_adapt import residual_commands

    rnd = np.random.default_rng(7405)
    n, lead = 14, 8
    dx = rnd.normal(size=(n + 1, 70, 3))
    dx[0] = 0.
    du = rnd.normal(size=(n, 29, 3))
    K = rnd.normal(size=(n, 29, 70))
    law = rnd.normal(size=(5, 29, 77))
    end = rnd.normal(size=(7, 3))
    z = rnd.normal(size=3)
    err, target = rnd.normal(size=(n, 70, 1)), rnd.normal(size=(7, 1))
    span = slice(lead - len(law), lead)
    weights = residual_commands(dx, du, K, law, lead, end)
    actual = (weights @ z)[:, :, None] + K @ err
    actual[span] += law[:, :, :70] @ err[span] + law[:, :, 70:] @ target
    e = err - (dx[:-1] @ z)[:, :, None]
    recentered = (du @ z)[:, :, None] + K @ e
    recentered[span] += law[:, :, :70] @ e[span] + law[:, :, 70:] @ (target - (end @ z)[:, None])
    np.testing.assert_allclose(actual, recentered, atol=1.e-10)
    dx[0, 1] = .1
    with pytest.raises(ValueError, match="initial"):
        residual_commands(dx, du, K, law, lead, end)


def test_single_robot_twins_retain_physical_noise_and_never_credit_omitted_shots():
    from supermimic.badminton.g1_cycle_twins import trials

    base = dict(key="test_left", level=1., seed=19, initial_xy=[-3., 0.], response_lag=2, fall=False,
                return_stable=True, contact=True, max_joint_excess_rad=.09)
    a = dict(base, zone="twin_drop", initial_ball=[1., 0., 2., -5., 0., 5.], root_at_impact=[-1.5, 0., .7])
    b = dict(base, zone="twin_clear", initial_ball=[1., 0., 2., -18., 0., 20.], root_at_impact=[-5., 0., 1.],
             bilateral_cycle=True)
    assert trials([a, b])["counts"]["with_joint_limit"] == 1
    b["max_joint_excess_rad"] = .11
    assert trials([a, b])["counts"]["with_joint_limit"] == 0
    a.update(contact=False, return_stable=False)
    assert trials([a, b])["counts"]["responsive"] == 0
    a["response_lag"] = 3
    with pytest.raises(ValueError, match="perturbations"):
        trials([a, b])


def test_transfer_priority_is_training_only_and_has_no_post_swing_input(tmp_path):
    from supermimic.badminton.g1_cycle_starts import TransferStarts

    pose = np.zeros((6, 36))
    pose[:, 2:4] = [.75, 1.]
    pose[:, 0] = [.02, .025, .035, .16, .03, .23]
    np.savez_compressed(tmp_path / "transfer_01.npz", q=pose, v=np.zeros((6, 35)),
                        side=np.zeros(6), seed=[1, 2, 3, 4, 7, 14])
    bank = SimpleNamespace(names=["a_left"])
    biased = TransferStarts([tmp_path], bank, "cpu", 1., priority=1.)
    basic = TransferStarts([tmp_path], bank, "cpu", 1.)

    def reset(sampler, training):
        q, v = torch.zeros(64, 36), torch.zeros(64, 35)
        sampler.reset(q, v, torch.zeros(64), torch.Generator().manual_seed(104), training)
        return q[:, 0]

    torch.testing.assert_close(reset(biased, False), reset(basic, False))
    torch.testing.assert_close(reset(biased, True), torch.full((64,), .16))
    with pytest.raises(ValueError, match="probability"):
        TransferStarts([tmp_path], bank, "cpu", 1., priority=1.1)


def test_matched_choice_has_a_physical_alternative_and_shift_invariant_features():
    from supermimic.badminton.g1_cycle_contrast import alternate, observations

    logits = np.array([-.7, .9, -5.])
    x = np.ones((3, 7))
    v = np.array([[.1, 1., 0.], [0., 1., 0.], [0., 1., .9]])
    rng = np.random.default_rng(8264)
    assert alternate(logits, v, ["b", "a", "a"], rng) == 0
    assert alternate(logits, v, ["a", "a", "a"], rng) == 2
    assert alternate(logits, v * 0, ["a"] * 3, rng) is None
    np.testing.assert_allclose(observations(x, logits, logits), observations(x, logits + 4, logits - 2))


def test_paired_order_loss_ignores_censored_outcomes_and_is_symmetric():
    from supermimic.badminton.g1_cycle_rerank import LABELS, objectives

    z = torch.randn((4, 2, len(LABELS)), requires_grad=True)
    y = torch.zeros_like(z)
    y[:, 0, 3] = 1
    y[:, :, 0] = -1
    y[0, 1, :] = -1
    a, b = objectives(z, y)
    torch.testing.assert_close((a, b), objectives(z.flip(1), y.flip(1)))
    (a + b).backward()
    assert not z.grad[0, 1].any() and not z.grad[:, :, 0].any()
    assert (z.grad[1:, 0, 3] < 0).all() and (z.grad[1:, 1, 3] > 0).all()
    assert objectives(z, y.new_full(y.shape, -1)) == (0., 0.)


def test_paired_policy_does_not_leak_or_reuse_validation_seeds(tmp_path):
    from supermimic.badminton.g1_cycle_rerank import (
        LABELS,
        Rerank,
        configure,
        load_pairs,
        train,
    )

    rng = np.random.default_rng(20)
    x = rng.normal(size=(84, 2, 15)).astype("f")
    x[::7] = 456.
    y = rng.integers(0, 2, size=(84, 2, len(LABELS))).astype("f")
    seeds = np.arange(84)
    np.savez_compressed(tmp_path / "pair_0.npz", x=x, y=y, seed=seeds, index=seeds % 5, changed=seeds % 3 == 0)
    with pytest.raises(ValueError, match="duplicated"):
        load_pairs([tmp_path, tmp_path])
    args = SimpleNamespace(members=2, data=[tmp_path], out=tmp_path / "trained", epochs=2, limit=0, seed=1)
    train(args)
    path = args.out / "policy.pt"
    policy = Rerank(path)
    torch.testing.assert_close(policy.mean, torch.from_numpy(x[seeds % 7 != 0]).mean((0, 1)))
    logits = torch.tensor([0., -.1, -3.1])
    proposals = x[1:4, 0, :-2]
    a, estimate = policy.score(proposals, logits, logits.numpy(), 9.)
    assert estimate[0] == 0 and torch.isfinite(a).all()
    assert a[2] < a[0]
    torch.testing.assert_close(policy.score(proposals, logits, logits.numpy(), 0.)[0], logits)
    with pytest.raises(ValueError, match="relative"):
        configure([], SimpleNamespace(decision_scale=1., decision_policy=path, play="duel", relative_starts=False))



def test_player_consumes_tracking_estimate_once_if_flight_ends_between_ticks():
    from supermimic.badminton.g1_cycle_match import AthleteStudent
    from supermimic.badminton.g1_cycle_reach import Response
    from supermimic.badminton.g1_cycle_sensor import Sensor

    p = AthleteStudent.__new__(AthleteStudent)
    p.m, p.d, p.mot = build("left")
    p.frame, p.active, p.in_play = object(), True, True
    p.free, p.step, p.index = 28, 1, np.arange(3) * 20
    p.nom = np.tile(p.d.qpos, (3, 1))
    p.speed, p.delta = np.zeros((3, 35)), np.zeros(70)
    p.ddp, p.scale, p.cap = True, 1., 0.
    p.u, p.K = np.zeros((3, 29)), np.zeros((3, 29, 70))
    p.u[2] = .05
    adapter = p.adapter = Response.__new__(Response)
    adapter.first, adapter.stop, adapter.live = 5, 27, True
    adapter.combined, adapter.swing, adapter.wrists = False, None, []
    tracker = adapter.tracker = Sensor(delay=0, loss=0.).start(872, 1)
    tracker.read(0, [.25, .1, 1.54])
    p.measured = tracker.read(1, [.13, .1, 1.53])
    assert p.measured is not None
    p.control(20)
    # A net fault ends the flight before the next sensor sample. Motors
    # must still accept the next support command with no extrapolated hit.
    p.control(40)
    assert tracker.clock == 1 and tracker.n == 2 and p.step == 3
    np.testing.assert_allclose(p.d.ctrl[p.mot.a], .05)
    with pytest.raises(ValueError, match="Stale"):
        tracker.update(2, np.zeros(6))



def test_reranker_transfers_only_training_seeds_and_observed_columns(tmp_path):
    from supermimic.badminton.g1_cycle_forecast import partition
    from supermimic.badminton.g1_cycle_rerank import warm_examples

    seeds = np.arange(20, 60)
    x = np.arange(len(seeds), dtype=np.float32).reshape(-1, 1) / 10
    y = np.zeros((len(seeds), 7), dtype=np.float32)
    y[::2, 3] = -1
    np.savez_compressed(tmp_path / "game_01.npz", seed=seeds, index=seeds * 0, x=x, y=y)
    mean, std = torch.tensor([.5, .3, -.4]), torch.tensor([2., .4, 1.])
    train = partition(seeds, 470) == 0
    z, targets = warm_examples([tmp_path], np.array([101]), mean, std, 470)
    np.testing.assert_allclose(z[:, 0].numpy(), (x[train, 0] - .5) / 2)
    assert not z[:, -2:].any()
    np.testing.assert_array_equal(targets.numpy(), y[train])
    with pytest.raises(ValueError, match="overlap"):
        warm_examples([tmp_path], seeds[train][:1], mean, std, 470)
    with pytest.raises(ValueError, match="columns"):
        warm_examples([tmp_path], np.array([101]), mean[:2], std[:2], 470)


def test_path_intervention_requires_a_different_approach_within_actor_support():
    from supermimic.badminton.g1_cycle_contrast import alternate

    first = (3, 80, "recovery")
    routes = [first, first, (3, 81, "recovery"), (3, 80, "cross_step"), (7, 80, "recovery")]
    x = np.arange(15, dtype=float).reshape(5, 3)
    logits = np.array([1., .94, .78, -1.25, -4.0])
    rng = np.random.default_rng(2278)
    for _ in range(8):
        assert alternate(logits, x, routes, rng, path_only=True) == 3
    routes[3] = first
    assert alternate(logits, x, routes, rng, path_only=True) is None
    logits[4] = -.45
    assert alternate(logits, x, routes, rng, path_only=True) == 4


def test_jump_handoff_counts_a_legal_reply_even_when_the_receiver_stands_still():
    from supermimic.badminton.g1_cycle_chains import count

    a = dict(side=0, planned=True, stable=True, legal=True, bilateral_cycle=True, approach_m=1.10)
    b = dict(a, side=1, bilateral_cycle=False)
    row = dict(cycles=[a, b], nets=2, decisions=[
        dict(side=0, shot="approach"), dict(side=1, shot="clear"), dict(side=0, shot=None)
    ])
    stats = count([row])["after_jump"]
    assert stats["completed"] == stats["opportunity"] == 1
    assert stats["planned"] == stats["contact"] == stats["returned"] == 0
    row["cycles"].append(dict(side=0, planned=False, bilateral_cycle=False))
    assert count([row])["after_jump"] == stats
    row["cycles"][-1] = dict(a, stable=False, bilateral_cycle=False)
    row["decisions"][-1]["shot"] = "rush"
    row["nets"] = 3
    hit = count([row])["after_jump"]
    assert hit["planned"] == hit["contact"] == 1 and hit["returned"] == 0
    row["cycles"][-1] = a
    done = count([row])["after_jump"]
    assert done["completed"] == 2 and done["opportunity"] == 1
    assert done["returned"] == done["jump_again"] == 1
    row["cycles"][1] = dict(b, legal=False)
    assert count([row])["after_jump"]["opportunity"] == 0


def test_handoff_rejects_duplicate_side_return_and_distinguishes_run_from_jump():
    from supermimic.badminton.g1_cycle_chains import count

    a = dict(side=1, planned=True, stable=True, legal=True, bilateral_cycle=False, approach_m=.86)
    b = dict(a, side=0, approach_m=.2)
    row = dict(cycles=[a, b], nets=2, decisions=[dict(side=1, shot="dash"), dict(side=0, shot="lift")])
    stats = count([row])
    assert stats["after_jump"]["completed"] == 0
    assert stats["after_run"]["opportunity"] == 1
    assert stats["after_return"]["completed"] == 2
    row["cycles"][1] = dict(b, side=1)
    with pytest.raises(ValueError, match="alternating"):
        count([row])


def test_return_examples_keep_all_distinct_strokes_in_their_own_game(tmp_path):
    import json

    from supermimic.badminton.g1_cycle_rescue import examples

    cfg = dict(chunk=10, trials=10, window=7, seed=120)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    path = tmp_path / "samples_000000.npz"
    data = dict(
        seed=[120, 121, 120],
        start=np.zeros((3, 17)),
        end=np.zeros((3, 17)),
        loss=np.zeros((3, 2)),
        teacher=np.zeros((3, 14)),
        features=np.zeros((3, 139)),
        sensitivity=np.zeros((3, 8, 14)),
    )
    np.savez(path, turn=[0, 0, 3], **data)
    d, _, n, _, val = examples([tmp_path])
    assert n == 10 and val.tolist() == [True, False, True]
    assert d["turn"].tolist() == [0, 0, 3]
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps(cfg))
    np.savez(other / path.name, turn=[1, 1, 2], **data)
    with pytest.raises(ValueError):
        examples([tmp_path, other])
    (other / "config.json").write_text(json.dumps(dict(cfg, seed=130)))
    np.savez(other / path.name, **dict(data, seed=[130, 131, 132]))
    assert examples([other, tmp_path])[0]["turn"].tolist() == [-1, -1, -1, 0, 0, 3]
    for turns in [[0, 0, 0], [0, 0, 0.1], [-1, 0, 3]]:
        np.savez(path, turn=turns, **data)
        with pytest.raises(ValueError):
            examples([tmp_path])


def test_duel_label_requires_a_matching_servo_tick_and_actor():
    from supermimic.badminton.g1_cycle_recontact import identify

    moves = [
        dict(impact=1.11, side=1, shot="def"),
        dict(impact=2.21, side=0, shot="off"),
        dict(impact=3.35, side=1, shot="def"),
    ]
    assert identify(moves, 1, 335, "def") == 2
    for key in [(0, 335, "def"), (1, 335, "off"), (1, 337, "def")]:
        with pytest.raises(ValueError):
            identify(moves, *key)
    with pytest.raises(ValueError):
        identify(moves + moves, 0, 221, "off")


def test_reengagement_waits_for_two_loaded_feet_and_recent_stable_measurements():
    from supermimic.badminton.g1_cycle_reengage import opportunity

    q = np.r_[1.0, 0.0, 0.72, 1.0, np.zeros(32)]
    samples = [
        (0.005 * i, q.copy(), np.zeros(35), [0.0, 0.0], [95.0, 94.0], 0.0)
        for i in range(380, 400)
    ]
    p = SimpleNamespace(
        docs=[dict(point=[0, 0, 2.2], outgoing=[35, 0, -1], finish_home=[1, 0])],
        latest={"impact": 1.0}, active=True, last_stroke=0, free=230, frame=None,
        motion_log=SimpleNamespace(samples=samples),
    )
    assert opportunity(p, 160, 0) == (160, 230)
    assert opportunity(p, 160, 40) == (190, 230)
    assert opportunity(p, 200, 40) == (200, 200)
    assert opportunity(p, 200, 40, observe_only=True) == (200, 230)
    assert opportunity(p, 160, 40, observe_only=True) == (190, 230)
    assert opportunity(p, 201, 40) == (202, 230)  # stale pre-step packet
    assert opportunity(p, 231, 40) == (231, 231)
    samples[3][2][1] = 0.49
    assert opportunity(p, 200, 40) == (201, 230)
    samples[3][2][1] = 0.1
    for s in samples:
        s[4][0] = 0.0
    assert opportunity(p, 200, 40) == (201, 230)
    p.docs[0]["point"][2] = 1.12
    assert opportunity(p, 200, 40) == (200, 230)
    assert p.free == 230
    with pytest.raises(ValueError):
        opportunity(p, 200, -5)


def test_reengagement_releases_only_a_confirmed_future_motor_interval():
    from supermimic.badminton.g1_cycle_reengage import reserve

    p = SimpleNamespace(step=230, free=260, docs=[dict(lead=60, follow=65)])
    entry = {}
    with pytest.raises(ValueError):
        reserve(p, entry, 260, 300, 0, None)
    with pytest.raises(ValueError):
        reserve(p, entry, 230, 300, 0, SimpleNamespace(ticks=11))
    assert p.free == 260 and not entry
    reserve(p, entry, 230, 340, 0, None)
    assert p.free == 260 and not entry
    reserve(p, entry, 230, 307, 0, SimpleNamespace(ticks=12))
    assert p.free == 235 and entry["recovered_ticks"] == 25


def test_repeat_view_attaches_only_measured_recovery_and_return_to_the_same_player():
    from supermimic.badminton.g1_cycle_film import sequence_cues

    hit = {"side": 0, "time": 1.55, "jump": {"takeoff_s": 1.24, "landing_s": 1.84}}
    audit = {"strokes": [hit, {"side": 1, "time": 2.11}, {"side": 0, "time": 3.8}]}
    event = dict(side=0, start=3.34, approach=3.14, support_confirmed=3.0, reserved_until=3.31, recovered_ticks=17)
    data = dict(
        cycles=[dict(bilateral_cycle=True), dict(legal=True), dict(legal=True, stable=True)],
        aim=[dict(side=0, start=0.2, free=3.31), dict(side=1), event],
    )
    camera, times, saved = sequence_cues(data, audit, 1)
    assert (camera, saved) == (0, 170)
    np.testing.assert_allclose(times, [0.2, 1.24, 1.55, 1.84, 3.0, 3.14, 3.8])
    for i in [0, 2, 3, 4]:
        with pytest.raises(ValueError):
            sequence_cues(data, audit, i)
    for update in [dict(recovered_ticks=16), dict(side=1), dict(support_confirmed=3.2)]:
        invalid = dict(data, aim=[*data["aim"][:2], dict(event, **update)])
        with pytest.raises(ValueError):
            sequence_cues(invalid, audit, 1)
    data["cycles"][2]["stable"] = False
    with pytest.raises(ValueError):
        sequence_cues(data, audit, 1)


def test_timing_actor_commits_only_once_and_receives_no_oracle(monkeypatch):
    from supermimic.badminton import g1_cycle_timing as timing

    seen = []
    p = SimpleNamespace(
        last_stroke=0, docs=[dict(point=[0, 0, 2.1], outgoing=[34, 1, -3])],
        latest={"impact": 0.9}, free=230, active=True,
    )

    def observe(player, tick, state, drag):
        assert player is p
        seen.append((tick, *state, drag))
        return np.zeros(3)

    def policy(player, tick, index, z):
        assert player is p and index == 2 and tick == 120 and len(z) == 3
        return 35, 0.1

    monkeypatch.setattr(timing, "features", observe)
    p.timing = policy
    entry = dict(state=[999.0] * 6)
    assert timing.decide(p, 120, 2, entry, np.ones(6), 0.22) == 35
    assert timing.decide(p, 201, 2, entry, np.ones(6) * 5, 0.21) == 35
    assert seen == [(120, 1, 1, 1, 1, 1, 1, 0.22)]
    p.docs[0]["outgoing"][2] = 1.0
    assert timing.decide(p, 200, 4, {}, np.ones(6), 0.22) == 0
    assert len(seen) == 1


def test_timing_reward_penalizes_unstable_points_and_unplayed_shots():
    from supermimic.badminton.g1_cycle_timing import scores, targets

    prior = dict(stable=True, legal=True, planned=True, bilateral_cycle=True, side=0)
    other = dict(stable=True, legal=True, planned=True, bilateral_cycle=False, side=1)
    row = dict(
        cycles=[prior, other, prior], decisions=[{}, {}, dict(side=0, shot="clear")],
        stable=True, winner=0, nets=3, fault="ground",
    )
    complete = targets(row, 2)
    fallen = targets(dict(row, stable=False, fault="fall", winner=1), 2)
    miss = targets(dict(row, cycles=[prior, other], nets=2, winner=1), 2)
    unsteady = targets(dict(row, cycles=[dict(prior, stable=False), other, prior]), 2)
    v = scores(np.stack([complete, fallen, miss, unsteady]))
    assert v[0] > max(v[1:]) and v[1] < v[3] and v[2] < v[3]


def test_preparation_reward_uses_the_motor_release_not_the_post_rollout_tail():
    from supermimic.badminton.g1_cycle_rl import preparation_credit

    q = torch.zeros((6, 36))
    v = torch.zeros((6, 35))
    q[:, 2] = 0.77
    q[:, 3] = 1.0
    sole = torch.zeros(6, 2)
    target = torch.zeros(6, 2)
    lead = torch.full((6,), 100)
    release = torch.full((6,), 260)
    q[1, 0] = 0.30
    v[2, 0] = 0.67
    sole[3, 0] = 0.08
    q[4, 4] = 0.35
    q[5, 2] = 0.48
    good = preparation_credit(231, lead, release, q, v, sole, target)
    assert good[0] > 0.9 and good[1:].max() < 0.25
    assert not preparation_credit(284, lead, release, q, v, sole, target).any()
    assert not preparation_credit(149, lead, release, q, v, sole, target).any()
    assert preparation_credit(259, lead, release, q, v, sole, target)[0] > 0.9
    target[1, 0] = 0.30
    assert preparation_credit(235, lead, release, q, v, sole, target)[1] == good[0]


def test_timing_fit_never_consumes_wrong_turns_or_leaks_across_launches(tmp_path):
    import json

    from supermimic.badminton.g1_cycle_timing import LABELS, WIDTH, load

    cfg = dict(seed=100, chunk=4, trials=8, cap=36, labels=LABELS)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    path = tmp_path / "timing_000000.npz"
    data = dict(seed=[100, 102], turn=[2, 5], x=np.zeros((2, WIDTH)), y=np.zeros((2, 2, len(LABELS))))
    np.savez(path, **data)
    x, y, valid, cap, starts = load(tmp_path, 4)
    assert starts == 4 and cap == 36 and len(x) == len(y) == 2
    assert valid.tolist() == [True, False]
    with pytest.raises(ValueError):
        load(tmp_path, 3)
    for invalid in (dict(seed=[100, 100]), dict(seed=[100, 104]), dict(turn=[0, 2]), dict(y=data["y"] + 2)):
        np.savez(path, **dict(data, **invalid))
        with pytest.raises(ValueError):
            load(tmp_path, 4)


def test_timing_network_score_is_paired_and_thresholded(tmp_path):
    from supermimic.badminton.g1_cycle_timing import LABELS, WIDTH, Policy, network

    model = network()
    with torch.no_grad():
        for w in model.parameters():
            w.zero_()
        model[-1].bias[len(LABELS) + LABELS.index("returned")] = 1.0
    path = tmp_path / "timing.pt"
    torch.save(dict(version="g1_timing_1", cap=29, labels=LABELS, members=[model.state_dict()],
                    mean=torch.zeros(WIDTH), std=torch.ones(WIDTH)), path)
    x = np.zeros(WIDTH)
    k, margin = Policy(path, 0.10)(None, 27, 3, x)
    assert k == 29 and margin > 0.10
    assert Policy(path, margin + 0.03)(None, 27, 3, x)[0] == 0
    with pytest.raises(ValueError):
        Policy(path, 0.1)(None, 27, 3, np.full(WIDTH, np.nan))


def test_followup_wrist_keeps_first_contact_and_window():
    from types import SimpleNamespace

    from supermimic.badminton.g1_cycle_rescue import Followup

    calls = []
    first = SimpleNamespace(window=6, observe=lambda *xs: calls.append(("first", *xs)))
    next_arm = SimpleNamespace(window=6, observe=lambda *xs: calls.append(("again", *xs)))
    observer = Followup(first, next_arm)
    p = SimpleNamespace()
    response = SimpleNamespace(end=56)
    now = np.ones(6)
    observer.observe(p, response, 50, now)
    p.has_prior_reply = True
    observer.observe(p, response, 50, now)
    p.has_prior_reply = False
    observer.observe(p, response, 50, now)
    assert observer.window == 6
    assert [a[0] for a in calls] == ["first", "again", "first"]
    assert all(a[1] is p and a[2] is response and a[3] == 50 and a[4] is now for a in calls)
    next_arm.window = 7
    with pytest.raises(ValueError):
        Followup(first, next_arm)


def test_paired_sequences_use_all_launches_and_same_player():
    from supermimic.badminton.g1_cycle_evidence import paired

    x = dict(side=0, planned=True, legal=True, stable=True, approach_m=1.40, bilateral_cycle=True, shot="jump",
             root_at_launch=[-4.0, 0.5, 0.70], root_at_hit=[-4.1, 0.6, 1.34])
    y = dict(x, side=1, approach_m=0.24, bilateral_cycle=False)
    r = dict(key="loft", seed=31, opening=[-3.1, 1.4], nets=0, stable=True, fault="ground",
             cycles=[], decisions=[])
    s = dict(r, seed=32)
    shots = [dict(side=i % 2, shot="move") for i in range(5)]
    c = dict(s, nets=5, cycles=[x, y, x, y, x], decisions=shots)
    p = paired([r, s], [c, r], samples=25, sequences=True)["metrics"]
    assert p["games_after_jump"]["mean_change"] == 0.5
    assert p["games_after_run"]["candidate"] == 1
    assert p["games_repeat_jump"]["candidate"] == 1
    assert p["games_after_jump_stable"]["candidate"] == 1
    p = paired([c], [dict(c, stable=False)], samples=25, sequences=True)["metrics"]
    assert p["games_after_jump_stable"]["mean_change"] == -1
    assert p["games_after_jump"]["mean_change"] == 0
    with pytest.raises(ValueError):
        paired([r], [dict(r, opening=[-2.1, 1.4])], sequences=True)
    with pytest.raises(ValueError):
        paired([dict(key="a", seed=0)], [dict(key="a", seed=0)], sequences=True)


def test_sampled_defensive_lifts_are_free_flights_and_mirror_exactly():
    from supermimic.badminton.g1_cycle_native import SERVES, court_feed
    from supermimic.badminton.g1_rally import Air

    assert "defensive_lift" in SERVES
    marks = []
    for seed in range(8173, 8197):
        x = court_feed("left", seed, "defensive_lift")
        y = court_feed("right", seed, "defensive_lift")
        assert np.array_equal(x, court_feed("left", seed, "defensive_lift"))
        assert np.array_equal(x * [-1, 1, 1, -1, 1, 1], y)
        assert 0.75 < x[2] < 1.6 and -14.0 < x[3] < -9.0 and 11.0 < x[5] < 20.0
        a = Air(0, x[:3], x[3:])
        t, fault = a.fault()
        pos = a.state(t)
        assert fault == "ground" and a.net() is not None
        assert -6.70 <= pos[0] < 0 and abs(pos[1]) <= 2.59
        marks.append(pos[:2])
    assert np.min(np.ptp(marks, axis=0)) > 1.0
    with pytest.raises(ValueError):
        court_feed("wrong", 8173, "defensive_lift")


def test_adaptive_running_step_respects_available_stance_after_compression():
    from supermimic.badminton.g1_cycle_paths import bounded_offset

    dx = np.array([0.12, -0.16])
    assert np.array_equal(bounded_offset(dx, 0.3, False), dx)
    with pytest.raises(ValueError):
        bounded_offset(dx, 0.09, False)
    for r in (0.0, -0.17, np.nan):
        with pytest.raises(ValueError):
            bounded_offset(dx, r, True)
    out = bounded_offset(dx, 0.09, True)
    assert np.linalg.norm(out) <= 0.09 + 1e-10
    assert np.allclose(out, [0.054, -0.072])
    assert np.allclose(dx, [0.12, -0.16])


def test_new_jump_uses_generated_strides_but_no_trained_identity_or_live_pose(tmp_path):
    from types import SimpleNamespace

    from supermimic.badminton.g1_cycle_rank import FORMAT, TARGETS, Preference, RankNet, geometry
    from supermimic.badminton.g1_cycle_stride import inputs
    from supermimic.badminton.mimic_motor import build

    model, data, mot = build("left")
    data.qpos[:3] = [-3.6, .07, .75]
    data.qvel[:3] = [-.7, .8, 1.]
    before = data.qpos.copy(), data.qvel.copy()
    docs = [{"lead": 15} for _ in range(3)]
    book = [None]
    for speed in (1.7, 2.3):
        q = np.tile(data.qpos.copy(), (28, 1))
        q[:, 0] += np.arange(28) * speed * 0.01
        v = np.zeros((28, model.nv))
        v[:, 0] = speed
        book.append(dict(q=q, v=v))
    p = SimpleNamespace(m=model, d=data, mot=mot, docs=docs, book=book)
    x = torch.zeros(3, 38)
    table = dict(body=torch.zeros(2, 14), steps=torch.zeros(0, 5))
    table["body"][0, 2] = 2.15
    width = geometry(x).shape[1] + inputs(x, torch.zeros(3, dtype=torch.long), table).shape[1]
    net = RankNet(1, width, 32)
    path = tmp_path / "known.pt"
    torch.save(dict(version=FORMAT, labels=TARGETS, names=["a"], stride=table,
                    width=width, hidden=32, states=[net.state_dict()]), path)
    policy = Preference(path, ["a", "new1", "new2"], 1.0, 0.0)
    ids = np.arange(3)
    prior = np.full((3, 5), 0.5)
    original = policy.apply(prior, x, ids)[0]
    np.testing.assert_array_equal(original[1], original[2])
    policy.infer_strides(p)
    np.testing.assert_array_equal(policy.index, [0, 1, 1])
    u = inputs(x, torch.as_tensor(policy.stride_index), policy.stride)
    torch.testing.assert_close(u[:, 1], torch.tensor([2.15, 1.7, 2.3]))
    expected = net.eval()(torch.cat([geometry(x), u], 1), torch.tensor([0, 1, 1])).sigmoid()
    actual = policy.apply(prior, x, ids)[0]
    np.testing.assert_allclose(actual, expected[:, :5].detach().numpy(), atol=1e-6)
    np.testing.assert_array_equal(original[0], actual[0])
    np.testing.assert_array_equal(data.qpos, before[0])
    np.testing.assert_array_equal(data.qvel, before[1])


def test_wrist_comparison_checks_first_real_change_and_both_players():
    from copy import deepcopy

    from supermimic.badminton.g1_cycle_wristfilm import validate

    a = dict(config=dict(seed=5, trials=1, keys=["x"]), opening=[1., 0., 2., -5., 0., 4.],
             seed=5, handedness=["left", "right"], stances=[0, 1], assisted=False,
             aim=[{}, {}, dict(rescue=dict(at=.03, radius=1.0), requested=[1, 2, 3])],
             hits=[{}, {}, dict(side=1, time=.05, normal=[1., 0., 0.]), dict(time=.08)],
             nets=[{}, {}, dict(time=.065, point=[0., .34, 1.8])])
    b = deepcopy(a)
    b["config"]["followup_rescue"] = "different.pt"
    b["hits"][2]["normal"] = [0., 1., 0.]
    b["nets"][2]["point"][1] = .18
    t = dict(serve=np.array(a["opening"]))
    for i in (0, 1):
        t[f"initial_{i}"] = np.zeros(71)
        t[f"motor_{i}"] = np.zeros((9, 29))
        t[f"motor_ticks_{i}"] = np.arange(9) * 20
    u = deepcopy(t)
    u["motor_1"][3, 25] = 0.008
    first, angle, gap = validate(a, b, t, u, 2)
    assert first == pytest.approx(.03)
    assert angle == pytest.approx(90.) and gap == pytest.approx(.16)
    for k, ij in (("initial_1", 4), ("motor_0", (1, 21)), ("motor_1", (3, 4)), ("motor_ticks_0", 2)):
        bad = deepcopy(u)
        bad[k][ij] += 1
        with pytest.raises(ValueError):
            validate(a, b, t, bad, 2)
    for key in ("seed", "trials"):
        bad = deepcopy(b)
        bad["config"][key] += 1
        with pytest.raises(ValueError):
            validate(a, bad, t, u, 2)


def test_opposite_seed_reflects_local_tangent_and_feedback_without_changing_source():
    import numpy as np
    import mujoco
    from supermimic.badminton.g1_cycle_paths import opposite_seed

    rng = np.random.default_rng(83)
    doc = dict(hand="right", side="far", home=[3.65, -.48], point=[2.2, .24, 2.15],
               finish_home=[2.7, -.4], incoming=[4., 2., 2.], outgoing=[-34., 4., -3.], lead=1, follow=1)
    data = {
        k: rng.normal(size=shape)
        for k, shape in dict(q=(3, 36), v=(3, 35), ctrl=(2, 29), hits=(3, 8), warm=(3, 35),
                             recoil=(2, 35), standing=(29,), K=(2, 29, 70), rest_gain=(29, 70)).items()
    }
    data["q"][:, 3:7] /= np.linalg.norm(data["q"][:, 3:7], axis=1, keepdims=True)
    data["ctrl"] = np.einsum("kij,kj->ki", data["K"], np.column_stack((data["v"][:2], data["warm"][:2])))
    original = {k: v.copy() for k, v in data.items()}
    left, b = opposite_seed(doc, data)
    assert left["home"] == [-3.65, -.48] and left["hand"] == "left"
    np.testing.assert_allclose(b["ctrl"], np.einsum("kij,kj->ki", b["K"], np.c_[b["v"][:2], b["warm"][:2]]))
    for old, new in zip(data["q"], b["q"], strict=True):
        a, c = np.zeros(9), np.zeros(9)
        mujoco.mju_quat2Mat(a, old[3:7])
        mujoco.mju_quat2Mat(c, new[3:7])
        np.testing.assert_allclose(c.reshape(3, 3), np.diag([-1, 1, 1]) @ a.reshape(3, 3) @ np.diag([1, -1, 1]))
    right, back = opposite_seed(left, b)
    assert right == doc
    for k, v in original.items():
        np.testing.assert_array_equal(back[k], v)
        np.testing.assert_array_equal(data[k], v)


def test_short_step_adjusts_future_origin_without_moving_any_command():
    from supermimic.badminton.g1_cycle_route import step_span
    import numpy as np
    import pytest

    planned = np.array([0., .432])
    q = np.zeros((57, 36))
    q[:, :2] = [3.65, -.48]
    q[-1, :2] += [.008, .386]
    motion = dict(q=q, ctrl=np.zeros((56, 29)))
    snapshot = q.copy()
    assert step_span(planned, motion, 0.) is planned
    np.testing.assert_allclose(step_span(planned, motion, .5), [.004, .409])
    np.testing.assert_allclose(step_span(planned, motion, 1.), [.008, .386])
    np.testing.assert_array_equal(snapshot, q)
    np.testing.assert_array_equal(motion["ctrl"], 0.)
    with pytest.raises(ValueError):
        step_span(planned, motion, 1.01)
    with pytest.raises(ValueError):
        step_span(-planned, motion, .9)
    with pytest.raises(ValueError):
        step_span(planned, dict(motion, q=q[:-1]), .5)


def test_wrist_reserve_derivatives_include_braking_and_ignore_opposite_arm():
    from supermimic.badminton.g1_cycle_paths import WristReserve
    import numpy as np

    limits = np.tile([-2., 2.], (29, 1))
    penalty = WristReserve("right", limits, .4)
    x = np.zeros((3, 71))
    x[0, 33], x[0, 68] = 1.40, 24.
    x[1, 33], x[1, 68] = -1.78, -7.
    x[2, 26], x[2, 61] = -1.89, -32.
    H, g = np.zeros((3, 99, 99)), np.zeros((3, 99))
    val = penalty(x, H, g)
    assert val[0] > 0 and val[1] > 0 and val[2] == 0.
    np.testing.assert_allclose(penalty(np.stack([x, x])), np.stack([val, val]))
    assert H[0, 32, 67] == H[0, 67, 32] > 0.
    for i in (32, 67):
        dx = np.zeros_like(x)
        dx[:, i + 1] = 1.e-5
        gp, gm = np.zeros_like(g), np.zeros_like(g)
        left = penalty(x + dx, np.zeros_like(H), gp)
        right = penalty(x - dx, np.zeros_like(H), gm)
        np.testing.assert_allclose((left - right) / 4.e-5, g[:, i], atol=1.e-7)
        np.testing.assert_allclose((gp - gm) / 2.e-5, H[:, i], atol=1.e-7)


def test_step_finish_score_counts_error_before_and_after_recovery():
    from supermimic.badminton.g1_cycle_stepfinish import rate_stop
    import pytest
    import numpy as np

    x = np.zeros((2, 6))
    for j in range(6):
        y = x.copy()
        y[1, j] = .01
        assert rate_stop(y) > rate_stop(x)
    with pytest.raises(ValueError):
        rate_stop(x[0])


def test_duel_preserves_top_intents_and_adds_distinct_motor_choices_only_once():
    import pytest
    from supermimic.badminton.g1_cycle_duel import motion_offers

    plans = [((.07, 118, k), i) for i, k in enumerate([2, 2, 3, 2, 7, 3, 7, 9, 4])]
    assert motion_offers(plans, 3) == plans[:3]
    assert motion_offers(plans, 3, 2) == plans[:3] + [plans[4], plans[7]]
    assert motion_offers(plans, 3, 16)[-1] == plans[-1]
    assert motion_offers([], 3, 1) == []
    assert len(plans) == 9
    with pytest.raises(ValueError):
        motion_offers(plans, 3, -1)


def test_teacher_approach_cost_does_not_clamp_progress_or_overwrite_capture():
    from supermimic.badminton.g1_cycle_paths import ApproachCost
    import numpy as np

    q = np.zeros((42, 36))
    q[:, :2] = [-3.65, -.48]
    q[21, :2] += [.6, .8]
    loss = ApproachCost(lambda i, x, h, g: np.ones(x.shape[:-1]), q, 21, .84, .1)
    X = np.zeros((6, 71))
    X[:, :2] = q[0, :2] + [.42, .56]
    H, g = np.zeros((6, 99, 99)), np.zeros((6, 99))
    actual = loss(19, X, H, g)
    np.testing.assert_allclose(actual, [1, 1, 2.96, 1, 1, 1])
    np.testing.assert_allclose(g[2, :2], [-8.4, -11.2])
    np.testing.assert_allclose(H[2, :2, :2], [[36, 48], [48, 64]])
    np.testing.assert_allclose(loss(22, X), 1.)
    Y = np.stack([X, X])
    Y[1, 2, :2] = q[21, :2]
    np.testing.assert_allclose(loss(19, Y)[:, 2], [2.96, 1.])


def test_warp_joint_brake_matches_native_all_motors_and_preserves_state():
    from supermimic.badminton.g1_cycle_brake import JointBrake

    rng = np.random.default_rng(194273)
    axes = np.arange(2, 31)
    kp, kd, limit = rng.uniform(25.0, 200.0, 31), rng.uniform(1.1, 4.6, 31), rng.uniform(12.0, 58.0, 31)
    m = SimpleNamespace(
        actuator_trnid=np.column_stack([np.arange(31) - 1, np.zeros(31, dtype=int)]),
        actuator_gainprm=kp[:, None],
        actuator_biasprm=np.column_stack([np.zeros(31), -kp, -kd]),
        actuator_forcerange=np.column_stack([-limit, limit]),
        jnt_range=np.tile([-1.0, 1.0], (30, 1)),
    )
    x = rng.normal(size=(3, 137, 29)).astype(np.float32)
    x[1] *= 22.
    x[1, :5] = 0.
    q, v, u = torch.from_numpy(x.copy())
    for strength in (0.0, 0.62, 1.0):
        brake = JointBrake.parallel(m, torch.tensor(axes), strength, 0.019)
        expected = JointBrake(*m.jnt_range[1:].T, kd[axes] / kp[axes], limit[axes] / kp[axes], strength, 0.019)
        np.testing.assert_allclose(brake.batch(q, v, u), expected(*x), atol=3e-6, rtol=2e-5)
    np.testing.assert_array_equal(torch.stack([q, v, u]), x)
    with pytest.raises(ValueError):
        JointBrake.parallel(m, torch.tensor(axes[::-1].copy()), 1.0, 0.019)


def test_ppo_joint_brake_acts_before_motor_bias_and_lag():
    from supermimic.badminton.g1_cycle_rl import Course

    task = Course.__new__(Course)
    task.args = SimpleNamespace(motor_noise=1.0)
    task.q = torch.ones(4, 36)
    task.v = torch.ones(4, 35) * 5
    task.act = torch.arange(29)
    task.ctrl = torch.zeros(4, 29)
    task.bias = torch.full_like(task.ctrl, 0.25)
    task.lag = 0.5
    task.brake = SimpleNamespace(batch=lambda q, v, u: q - v + u * 2)
    torch.testing.assert_close(task.motor_command(torch.ones_like(task.ctrl)), torch.full_like(task.ctrl, -0.875))


def test_runup_teacher_uses_one_clock_and_moves_only_the_task_frame():
    from supermimic.badminton.g1_cycle_runup import join_prior

    def skill(n):
        q = np.zeros((n + 1, 36))
        q[:, 3] = 1.0
        return dict(t=np.arange(n + 1) * .01, q=q, v=np.zeros((n + 1, 35)), steps=np.full(n, 20),
                    K=np.zeros((n, 29, 70)), ctrl=np.zeros((n, 29)))

    leg, body = skill(56), skill(136)
    leg["q"][-1, 0] = 0.37
    leg["ctrl"][:] = 1
    body["q"][:, 0] = -3
    body["ctrl"][:] = 2
    body["recoil"] = np.zeros((136, 35))
    body["recoil"][67, 3] = .05
    body["hits"] = np.zeros((137, 8))
    body["hits"][67, :4] = [1, -2.2, 0.5, 1.9]
    a = dict(hand="left", home=[0, 0], finish_home=[0.43, 0], motion="step")
    b = dict(hand="left", home=[-3, 0], finish_home=[-2.01, -.2], lead=67, follow=69, point=[-2.2, .5, 1.9])
    r, meta = join_prior(leg, a, body, b)
    assert len(r["q"]) == 193 and len(r["K"]) == 192 and meta["lead"] == 123
    np.testing.assert_allclose(np.diff(r["t"]), 0.01)
    np.testing.assert_allclose(r["q"][56, :2], [.43, 0.])
    np.testing.assert_allclose(meta["finish_home"], [1.42, -.2])
    np.testing.assert_allclose(r["hits"][123, 1:4], meta["point"])
    assert not r["hits"][:123].any() and r["recoil"][123, 3] == .05
    np.testing.assert_array_equal(r["ctrl"][:56], leg["ctrl"])
    np.testing.assert_array_equal(r["ctrl"][56:], body["ctrl"])
    assert body["q"][0, 0] == -3 and body["hits"][67, 1] == -2.2
    with pytest.raises(ValueError):
        join_prior(leg, a, body, dict(b, hand="right"))
    with pytest.raises(ValueError):
        join_prior(dict(leg, steps=np.full(56, 10)), a, body, b)


def test_runup_head_only_adjusts_upcoming_servos_and_leaves_contact_independent(tmp_path):
    from supermimic.badminton.g1_cycle_runup import RunUp
    from supermimic.badminton.g1_cycle_tread import fit

    path = tmp_path / "runup.npz"
    p = SimpleNamespace(step=9, names=["smash_left", "lift_left"], nom=np.ones((142, 36)),
                        speed=np.ones((142, 35)), u=np.zeros((141, 29)),
                        docs=[{"lead": 78}, {"lead": 64}])
    step = SimpleNamespace(ticks=56, name="step432d04_left")
    target = np.ones((64, 29)) * .085
    w = fit(dict(q=p.nom[:65], v=p.speed[:65], ctrl=p.u[:64]), target)
    np.savez(path, version="g1_runup_v1", pairs=[[step.name, p.names[0]]], steps=[56], w0=w)
    head = RunUp(path, 0.65)
    assert not head.apply(p, step, 1, 11)
    assert not p.u.any()
    assert head.apply(p, step, 0, 11)
    np.testing.assert_allclose(p.u[11:75], target * .65, atol=1.e-6)
    assert not p.u[:11].any() and not p.u[75:].any()
    assert np.all(p.nom == 1) and np.all(p.speed == 1)
    with pytest.raises(ValueError):
        head.apply(p, step, 0, 8)
    with pytest.raises(ValueError):
        head.apply(p, SimpleNamespace(name=step.name, ticks=52), 0, 11)
    with pytest.raises(ValueError):
        RunUp(path, float("nan"))
    p.docs[0]["lead"] = 30
    with pytest.raises(ValueError):
        head.apply(p, step, 0, 11)


def test_arena_lift_curriculum_keeps_seed_pairs_and_preserves_original_schedule():
    from supermimic.badminton.g1_cycle_arena import games

    base = list(games(256, 472987, 1.8, 4))
    assert list(games(256, 472987, 1.8, 4, lift_share=0.0)) == base
    mixed = list(games(256, 472987, 1.8, 4, lift_share=.55))
    assert 64 < sum(item[2] == "defensive_lift" for item in mixed) < 192
    for i in range(0, 256, 4):
        assert len({x[:5] for x in mixed[i:i + 4]}) == 1
        assert mixed[i][1] == base[i][1] and mixed[i][3:] == base[i][3:]
    with pytest.raises(ValueError):
        list(games(4, 71033, 1.0, lift_share=1.01))


def test_arena_credits_completed_jump_reception_only_through_a_real_reply():
    from supermimic.badminton.g1_cycle_history import rewards

    r = dict(decisions=[dict(side=i % 2, shot="test") for i in range(3)],
             cycles=[dict(side=i % 2, stable=True, legal=True, planned=True, root_at_hit=[2., 0.],
                          bilateral_cycle=i == 0) for i in range(3)],
             stable=True, side_ok=[True, True], winner=0, fault="ground")

    def difference():
        ordinary, _ = rewards(r, 1.6, .4, .6)
        linked, _ = rewards(r, 1.6, .4, .6, recovery_bonus=1.25)
        return np.array([linked[i] - ordinary[i] for i in range(3)])

    np.testing.assert_allclose(difference(), [1.25, 0, 0])
    for j, name in [(0, "stable"), (1, "legal"), (2, "legal"), (2, "stable"), (2, "planned")]:
        r["cycles"][j][name] = False
        np.testing.assert_allclose(difference(), 0)
        r["cycles"][j][name] = True
    r["cycles"].pop()
    r.update(fault="end", winner=None)
    np.testing.assert_allclose(difference(), 0)


def test_timing_comparison_requires_delayed_decision_and_same_approach():
    from copy import deepcopy
    from supermimic.badminton.g1_cycle_wristfilm import validate

    a = dict(config=dict(seed=8), opening=[1., 0., 2., -5., 0., 4.], seed=8,
             handedness=["left", "right"], stances=[0, 1], assisted=False,
             aim=[{}, {}, dict(time=.015, side=0, shot="flat", decision_s=.03, samples=2,
                               approach=.07, start=.07)],
             hits=[{}, dict(time=.012), dict(side=0, time=.08, normal=[1., 0., 0.]),
                   dict(side=1, time=.13, point=[2., .35, 1.6])],
             nets=[{}, {}, dict(time=.10, point=[0., .34, 1.8])])
    b = deepcopy(a)
    b["config"]["timing_policy"] = "later.pt"
    b["aim"][2].update(await_support=.02, support_confirmed=.06, decision_s=.06,
                       reserved_until=.075, samples=5)
    b["hits"][3]["point"][1] = -.12
    b["nets"][2]["point"][1] = .18
    t = dict(serve=np.array(a["opening"]))
    for i in (0, 1):
        t[f"initial_{i}"] = np.zeros(71)
        t[f"motor_{i}"] = np.zeros((15, 29))
        t[f"motor_ticks_{i}"] = np.arange(15) * 20
    u = deepcopy(t)
    u["motor_0"][3, 2] = .005
    u["motor_1"][9, 5] = .001
    assert validate(a, b, t, u, 2, timing=True) == pytest.approx((.03, 0., .16))
    for field in ("decision_s", "start", "approach", "samples", "support_confirmed", "shot"):
        bad = deepcopy(b)
        bad["aim"][2][field] = 0
        with pytest.raises(ValueError):
            validate(a, bad, t, u, 2, timing=True)
    for side in (0, 1):
        bad = deepcopy(u)
        bad[f"motor_{side}"][2, 14] = .03
        with pytest.raises(ValueError):
            validate(a, b, t, bad, 2, timing=True)
    bad = deepcopy(b)
    bad["config"]["rally_gain"] = 2.
    with pytest.raises(ValueError):
        validate(a, bad, t, u, 2, timing=True)


def test_push_support_cost_uses_two_soles_on_the_optimizer_clock():
    import mujoco
    from supermimic.badminton.g1_cycle_propulsion import PushSupport
    from supermimic.badminton.mimic_motor import build

    model, d, motor = build("right")
    q = model.qpos0.copy()
    q[2] += .25
    q[10] = .14
    q[11] = -.32
    q[17] = .18
    d.qpos[:] = q
    mujoco.mj_fwdPosition(model, d)
    clearance = motor.sole_clearance(d)
    assert np.min(clearance) > .02
    x = np.tile(np.r_[q, np.zeros(35)], (8, 1))
    cost = PushSupport(model, motor, 51, scale=.01)
    np.testing.assert_allclose(cost(30, x), 0.)
    values = cost(42, x)
    assert values[0] == values[-1] == 0.
    np.testing.assert_allclose(values[1:-1], np.sum((clearance / .01)**2))
    np.testing.assert_allclose(cost(42, np.stack([x, x])), np.stack([values, values]))
    H, g = np.zeros((8, 99, 99)), np.zeros((8, 99))
    np.testing.assert_allclose(cost(42, x, H, g), values)
    assert H[1, 2, 2] == pytest.approx(2. / .01**2)
    assert not np.any(g[:, 35:])
    for axis in (2, 4, 9, 10, 15, 16):
        offset = np.eye(35)[axis]
        def trial(s):
            arg = x.copy()
            mujoco.mj_integratePos(model, arg[1, :36], offset, s)
            return cost(42, arg)[1]
        diff = (trial(1.e-6)-trial(-1.e-6)) / 4.e-6
        assert diff == pytest.approx(g[1, axis], abs=.002, rel=1.e-5)
    np.testing.assert_array_equal(x[1, :36], q)
    with pytest.raises(ValueError):
        PushSupport(model, motor, 6, scale=.01)
    with pytest.raises(ValueError):
        PushSupport(model, motor, 60, scale=0.)


def test_release_student_observes_only_encoders_and_own_remaining_commands():
    from copy import deepcopy
    from types import SimpleNamespace
    from supermimic.badminton.g1_cycle_clearance import observe, WIDTH

    p = SimpleNamespace(hand="right", d=SimpleNamespace(qpos=np.arange(36) * .01, qvel=np.arange(35) * .02),
                        nom=np.ones((27, 36)), speed=np.ones((27, 35)), u=np.ones((26, 29)),
                        limit=np.ones(29) * 50., kp=np.ones(29) * 35.)
    x = observe(p, 3)
    assert x.shape == (WIDTH,) and np.isfinite(x).all()
    assert observe(p, 12) is None
    q = deepcopy(p)
    q.latest = {"actual_hit": True}
    q.d.qpos[:3] = 20.
    q.nom[19:] = 4.
    q.speed[19:] = 5.
    q.u[18:] = -6.
    np.testing.assert_array_equal(x, observe(q, 3))
    q.d.qvel[28] += 1.
    assert not np.array_equal(x, observe(q, 3))
    q.d.qvel[28] -= 1.
    q.u[3, 17] += .1
    assert not np.array_equal(x, observe(q, 3))
    np.testing.assert_array_equal(x, observe(p, 3))


def test_release_labels_distinguish_no_intervention_from_successful_search():
    from supermimic.badminton.g1_cycle_clearance import target

    diagnostics = dict(excess=.109, gap=-.031)
    missed = target(None, diagnostics)
    assert np.allclose(missed[:3], [0., .109, -.031])
    assert np.all(missed[3:] == 0.)
    accepted = target(dict(option=2, loss=[25., 4.], act=[.13] * 28), diagnostics)
    assert accepted.shape == (32,)
    assert np.allclose(accepted[:4], [1., .109, -.031, 21.])
    assert np.allclose(accepted[4:], .13)
    with pytest.raises(ValueError):
        target(dict(option=2, loss=[4., 4.], act=[.13] * 28), diagnostics)
    with pytest.raises(ValueError):
        target(dict(option=2, loss=[2., 1.], act=[np.inf] * 28), diagnostics)


def test_follow_through_data_and_policy_keep_games_separate(tmp_path):
    import json
    from supermimic.badminton.g1_cycle_clearance import load, partitions, VERSION, WIDTH

    config = dict(schema=VERSION, width=WIDTH, seed=3, trials=60, chunk=30)
    (tmp_path/"config.json").write_text(json.dumps(config))
    seed = np.repeat(np.arange(3, 33), 3)
    x, y = np.zeros((90, WIDTH), np.float32), np.zeros((90, 32), np.float32)
    file = tmp_path/"arms_000000.npz"
    np.savez(file, seed=seed, x=x, y=y, nets=np.ones(30, int))
    a, b, c, n = load(tmp_path, 30)
    assert n == 30 and np.array_equal(a, seed) and b.shape == x.shape and c.shape == y.shape
    sets = partitions(a)
    assert np.all(np.stack(sets).sum(0) == 1)
    assert all(mask.any() and (mask[::3] == mask[1::3]).all() for mask in sets)
    with pytest.raises(ValueError):
        load(tmp_path, 60)
    with pytest.raises(ValueError):
        load(tmp_path, 12)
    np.savez(file, seed=seed + 1, x=x, y=y, nets=np.ones(30, int))
    with pytest.raises(ValueError):
        load(tmp_path, 30)


def test_clearance_policy_never_modifies_legs_or_reference(tmp_path):
    from types import SimpleNamespace
    import torch
    from supermimic.badminton.g1_cycle_clearance import Policy, network, VERSION, WIDTH

    net = network(32)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net[-1].bias[0] = 12.
        net[-1].bias[3:] = .24
    state = dict(version=VERSION, hidden=32, models=[net.state_dict()],
                 mean=torch.zeros(WIDTH), scale=torch.ones(WIDTH))
    weights = tmp_path/"arms.pt"
    torch.save(state, weights)
    p = SimpleNamespace(hand="left", d=SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35)),
                        u=np.zeros((22, 29)), nom=np.zeros((23, 36)), speed=np.zeros((23, 35)),
                        limit=np.ones(29) * 50., kp=np.ones(29) * 35.)
    assert Policy(weights, .5, 1.).apply(p, 3)["active"]
    assert p.u[3:18, 15:].any() and not p.u[:, :15].any()
    assert not p.u[:3].any() and not p.u[18:].any()
    assert not p.nom.any() and not p.d.qpos.any()
    p.u[:] = 0.
    with torch.no_grad():
        net[-1].bias[0] = -10.
    torch.save(state, weights)
    assert not Policy(weights, .5, 1.).apply(p, 3)["active"]
    assert not p.u.any()
    with pytest.raises(ValueError):
        Policy(weights, -1., 1.)
    with pytest.raises(ValueError):
        Policy(weights, .5, 3.)


def test_gpu_push_credit_requires_recent_force_on_both_feet_in_the_same_jump():
    import torch
    from supermimic.badminton.g1_cycle_push import propulsion_credit

    # 100 Hz through the takeoff at t=.30 s, hit at t=.40 and landing at t=.56.
    samples = torch.zeros(80, 10, 7)
    samples[30:56, :, 0] = .12
    samples[8:30, :, 1:3] = 220.
    samples[40, :, 3] = 1.
    samples[:, :, 4] = torch.arange(80)[:, None] * .03
    samples[8:30, :, 6] = 2.5
    samples[:, 1, 1] = 0.                          # no simultaneous push
    samples[25:30, 2, 2] = 0.                     # stale second-foot support
    samples[:27, 3, 1] = 0.                       # only 30 ms overlap
    samples[30:39, 4, 0] = 0.                     # different airborne phase
    samples[40, 5, 0] = .01                       # low feet at contact
    samples[56:, 6, 0] = .05                      # no landing
    samples[:, 7, 4] = 0.                         # no approach
    samples[40, 8, 3] = 0.                        # no hit
    records = torch.zeros(10, 9)
    records[:, 0] = 1.
    records[:, 3:7] = torch.tensor([2.1, 41., .1, -1.5])
    inside = torch.ones(10, dtype=torch.bool)
    inside[9] = False
    ok = torch.ones_like(inside)
    out = propulsion_credit(samples, torch.zeros(10, 2), records, inside, ok, ~ok)
    assert out["cycle"].tolist() == [True] + [False]*9
    assert out["overlap"][0] == pytest.approx(.22)
    assert out["bilateral"][:5].tolist() == [True, False, False, False, False]
    assert out["reward"][0] > out["reward"][1]
    assert out["reward"][[5, 6, 8, 9]].eq(0.).all()
    assert not propulsion_credit(samples, torch.zeros(10, 2), records, inside, ~ok, ok)["reward"].any()


def test_push_credit_excludes_a_partial_launch_history_and_weak_contact():
    import torch
    from supermimic.badminton.g1_cycle_push import propulsion_credit

    samples = torch.zeros(66, 3, 7)
    samples[:25, :, 1:3] = 150.
    samples[25:47, :, 0] = .1
    samples[34, :, 3] = 1.
    samples[1:, :, 4] = 1.2
    samples[:24, :, 6] = 2.
    samples[:25, 1, 1:3] = torch.tensor([55., 800.])
    samples[20:25, 2, 0] = .1
    records = torch.zeros(3, 9)
    records[:, 0] = 1.
    records[:, 3:7] = torch.tensor([1.6, 35., 0., -1.])
    live = torch.ones(3, dtype=torch.bool)
    x = propulsion_credit(samples, torch.zeros(3, 2), records, live, live, ~live)
    assert x["cycle"].tolist() == [True, False, False]
    assert x["impulse"][0].tolist() == pytest.approx([36., 36.])
    with pytest.raises(ValueError):
        propulsion_credit(samples[..., :4], torch.zeros(3, 2), records, live, live, ~live)


def test_push_reward_blocks_post_impact_only_training():
    from types import SimpleNamespace

    import pytest
    from supermimic.badminton.g1_cycle_rl import train

    # Starting after impact makes the window around takeoff unobservable.
    for agility, starts in [(1., "post_hit"), (0., None)]:
        with pytest.raises(ValueError, match="propulsion reward"):
            train(SimpleNamespace(every=1, agility=agility, propulsion=2., impact_states=starts))


def test_pairing_includes_full_motor_limits_and_does_not_condition_on_success():
    import pytest
    from supermimic.badminton.g1_cycle_evidence import LIMITS, limit_values

    a = dict(joint_excess_rad=.10, self_depth_m=.02, ground_depth_m=.04, hz=200)
    b = dict(joint_excess_rad=.01, self_depth_m=.01, ground_depth_m=.02, hz=200)
    game = dict(motor_audit=[a, b], stable=True, fault="ground", nets=9,
                cycles=[dict(bilateral_cycle=True, side=side) for side in range(2)])

    def checked():
        return dict(zip(LIMITS, limit_values(game), strict=True))

    assert checked()["bounded_both8"]
    b["self_depth_m"] = .0201
    assert checked()["self_02"] and not checked()["bounded8"]
    b.update(self_depth_m=.01, joint_excess_rad=.12)
    assert checked()["joint_10"] and not checked()["bounded"]
    b.update(joint_excess_rad=.03, ground_depth_m=.05)
    assert checked()["ground_04"] and not checked()["bounded8"]
    b.update(ground_depth_m=.04)
    game["fault"] = "end"
    assert checked()["bounded"] and not checked()["bounded8"]
    game.update(nets=0, cycles=[], fault="ground")
    assert not checked()["bounded_both8"]
    for invalid in [float("nan"), -0.1, float("inf")]:
        with pytest.raises(ValueError):
            limit_values(dict(game, motor_audit=[a, dict(b, self_depth_m=invalid)]))
    for audit in ([], [a], [a, dict(b, hz=100)], [a, {}]):
        with pytest.raises(ValueError):
            limit_values(dict(game, motor_audit=audit))


def test_nominal_takeoff_separates_flight_from_forward_impulse():
    import numpy as np
    import pytest
    from supermimic.badminton.g1_cycle_pushprior import describe, COLUMNS

    t = np.arange(120) * .005
    q = np.zeros((len(t), 36))
    q[:, 0] = 3 * t
    q[:, 2] = .8
    v = np.zeros((len(t), 35))
    v[:, 0] = 3.
    sole = np.full((len(t), 2), -.002)
    sole[60:106] = .11
    force = np.full_like(sole, 280.)
    force[60:106] = 0.
    pos, goal = np.zeros(3), np.full(3, .02)

    def measure():
        return dict(zip(COLUMNS, describe(t, q, v, sole, force, .40, pos, goal), strict=True))

    a = measure()
    assert a['bilateral'] and a['opportunity']
    assert a['travel'] == pytest.approx(.90)
    assert a['face_error'] == pytest.approx(np.sqrt(3) * .02)
    force[:, 1] = 0.
    assert not measure()['bilateral'] and not measure()['opportunity']
    force[:, 1] = force[:, 0]
    q[:, 0] *= .25
    assert measure()['bilateral'] and not measure()['opportunity']
    sole[:] = 0.
    assert not measure()['air']
    with pytest.raises(ValueError):
        describe(t, q, v, sole, force, .72, pos, goal)


def test_prior_lookup_rejects_missing_strokes_and_unmatched_step_geometry():
    import torch
    from supermimic.badminton.g1_cycle_pushprior import lookup

    table = torch.zeros(3, 3, 4)
    table[0, 0] = 2.
    table[0, 1] = 3.
    table[1, 2] = 4.
    idx = torch.tensor([0, 0, 1, 0, 0, 2, 3])
    step = torch.tensor([0, 0, 1, 0, 1, 0, 0])
    matched = torch.tensor([False, True, True, False, True, True, True])
    raw = torch.zeros(len(idx), 38)
    raw[1:, 37] = .52
    out = lookup(table, raw, idx, step, matched)
    torch.testing.assert_close(out[:, 0], torch.tensor([2., 3., 4., 0., 0., 0., 0.]))


def test_independent_prior_maps_signed_steps_and_rejects_incomplete_study(tmp_path):
    import json
    import pytest
    import torch
    from supermimic.badminton.g1_cycle_pushprior import COLUMNS, VERSION, index_table
    from supermimic.badminton.g1_cycle_stride import inputs

    steps = torch.tensor([[1., .3, -.4, .50, 2.3], [-1., .3, -.4, .50, 2.4]])
    info = dict(version=VERSION, columns=COLUMNS, pairs=2, geometry={"s": [1., .3, -.4, .5]})
    (tmp_path / "index.json").write_text(json.dumps(info))
    a, b = [1.] * len(COLUMNS), [1.] + [0.] * (len(COLUMNS) - 1)
    path = tmp_path / "probes.jsonl"
    path.write_text(json.dumps(["a", "", [b]]) + "\n")
    with pytest.raises(ValueError, match="Missing mechanical probes"):
        index_table(tmp_path, ["a", "b"], steps)
    with path.open("a") as stream:
        print(json.dumps(["a", "s", [a, b]]), file=stream)
    probe = index_table(tmp_path, ["b", "a"], steps)
    x = torch.zeros(4, 38)
    x[:, 0] = torch.tensor([1., -1., 1., 1.])
    x[:3, [29, 30, 37]] = torch.tensor([.3, -.4, .50])
    ids = torch.tensor([1, 1, 3, 1])
    table = dict(body=torch.zeros(4, 14), steps=steps)
    base = inputs(x, ids, table)
    out = inputs(x, ids, dict(table, pressure=probe))
    torch.testing.assert_close(out[:, :-len(COLUMNS)], base)
    torch.testing.assert_close(out[:, -len(COLUMNS)], torch.tensor([1., 0., 0., 1.]))
    torch.testing.assert_close(out[:, -1], torch.tensor([.5, 0., 0., 0.]))
    with pytest.raises(ValueError, match="ambiguous"):
        index_table(tmp_path, ["a"], torch.cat([steps, steps[:1]]))


def test_force_overlay_only_shows_measured_bilateral_approach():
    import numpy as np
    import pytest
    from supermimic.badminton.g1_cycle_film import LoadStrip

    t = np.arange(550) * .002
    sole = np.full((len(t), 2), -.002)
    sole[230:415] = .15
    force = np.full_like(sole, 240.)
    force[230:415] = 0.
    example = dict(side=0, time=.70, jump={"takeoff_s": .46, "landing_s": .83},
                   push=dict(bilateral=True, support_s=.24))
    report = dict(strokes=[example])
    plan = dict(side=0, step="step1", approach=.05, start=.25)
    meta = dict(assisted=False, aim=[plan], cycles=[dict(side=0, bilateral_cycle=True, stable=True)])
    data = dict(t_0=np.r_[t, 1.1], load_0=force, sole_0=np.vstack([sole, sole[0]]))
    result = LoadStrip(meta, report, data, 1)
    assert result.side == 0 and result.read(.66).tolist() == [0., 0.]
    assert result.read(1.12) is None
    assert result.read(.20).tolist() == [240., 240.]
    bad = np.copy(force)
    bad[:, 1] = 0.
    with pytest.raises(ValueError):
        LoadStrip(meta, report, dict(data, load_0=bad), 1)
    with pytest.raises(ValueError):
        LoadStrip(dict(meta, assisted=True), report, data, 1)
    with pytest.raises(ValueError):
        LoadStrip(meta, report, data, 2)
    plan["step"] = None
    with pytest.raises(ValueError):
        LoadStrip(meta, report, data, 1)


def test_evidence_package_verifies_all_trials_and_detects_tampering(tmp_path):
    import json
    import zipfile
    import pytest
    from supermimic.badminton.g1_cycle_bundle import VERSION, batch_summary
    from supermimic.badminton.g1_cycle_records import export, verify

    root, bundle = tmp_path / "src", tmp_path / "models"
    root.mkdir()
    bundle.mkdir()
    path = root / "trial1.json"
    data = dict(config={}, rows=[dict(chosen="motion", contact=True, bilateral_cycle=False), dict(chosen=None)])
    path.write_text(json.dumps(data))
    cases = dict(trial1=dict(kind="trials", expected=batch_summary(data), config={}))
    (bundle / "bundle.json").write_text(json.dumps(dict(cases=cases, format=VERSION, files={})))
    result = tmp_path / "results.zip"
    export(root, bundle, result)
    counts = verify(result)
    assert counts["cases"] == 1 and counts["attempts"] == 2
    with zipfile.ZipFile(result) as z:
        assert z.read("cases/trial1.json") == path.read_bytes()
    with pytest.raises(FileExistsError):
        export(root, bundle, result)
    with zipfile.ZipFile(result, "a") as z:
        z.writestr("extra.bin", b"unexpected")
    with pytest.raises(ValueError):
        verify(result)
    data["rows"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Disagree"):
        export(root, bundle, tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()



def _six_tick_plan(hand="left"):
    from types import SimpleNamespace as NS
    p = NS(hand=hand, d=NS(qpos=np.zeros(36), qvel=np.zeros(35)),
           u=np.zeros((15, 29)), nom=np.zeros((15, 36)), speed=np.zeros((15, 35)),
           limit=np.arange(1, 30)*2., kp=np.arange(1, 30)*1.5)
    response = NS(goal=np.ones(3), desired=np.arange(3), end=9, stop=9, combined=False)
    return p, response, np.arange(6, dtype=float)


@pytest.mark.parametrize("hand,first", [("left", 15), ("right", 22)])
def test_windup_inputs_do_not_see_future_physics_or_contact(hand, first):
    from supermimic.badminton.g1_cycle_windup import observe, WIDTH

    p, response, sensor = _six_tick_plan(hand)
    x = observe(p, response, 3, sensor)
    assert x.shape == (WIDTH,) and x.dtype == np.float32
    assert np.array_equal(x[:10], np.r_[hand == "left", sensor[:3]-1., sensor[3:], np.arange(3)])
    p.u[10:] = np.nan
    p.speed[10:] = np.nan
    p.nom[10:] = np.nan
    p.d.qpos[7+(22 if first == 15 else 15)] = np.nan
    assert np.array_equal(x, observe(p, response, 3, sensor))
    p.u[9, first+6] = .6
    assert observe(p, response, 3, sensor)[-1] == pytest.approx(.45)
    with pytest.raises(ValueError):
        observe(p, response, 2, sensor)
    sensor[2] = np.nan
    with pytest.raises(ValueError):
        observe(p, response, 3, sensor)


@pytest.mark.parametrize("hand,start", [("left", 15), ("right", 22)])
def test_windup_student_uses_teachers_modes_without_a_dynamics_preview(tmp_path, hand, start):
    import torch
    from types import SimpleNamespace
    from supermimic.badminton.g1_aim import basis
    from supermimic.badminton.g1_cycle_clearance import network, Policy as Follow
    from supermimic.badminton.g1_cycle_windup import Policy, WIDTH, ACTIONS, VERSION
    from supermimic.badminton.g1_cycle_rescue import apply

    p, response, sensor = _six_tick_plan(hand)
    net = network(32, WIDTH, ACTIONS)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net[-1].bias[0] = 12.
        net[-1].bias[3:] = torch.linspace(-.35, .6, ACTIONS)
    path = tmp_path/"windup.pt"
    torch.save(dict(version=VERSION, hidden=32, models=[net.state_dict()],
                    mean=torch.zeros(WIDTH), scale=torch.ones(WIDTH)), path)
    with pytest.raises(ValueError):
        Follow(path, .1, 1.)
    assert not Policy(path, .1, 0.).apply(p, response, 3, sensor)["active"]
    assert not np.any(p.u)
    assert Policy(path, .1, 1.).apply(p, response, 3, sensor)["active"]
    assert np.all(np.not_equal(p.u[3:9, start:start+7], 0.))
    assert np.count_nonzero(p.u) == 6*7
    assert not p.nom.any() and not p.d.qpos.any() and not p.speed.any()
    teacher = SimpleNamespace(u=np.zeros_like(p.u))
    modes = np.pad(basis(hand, np.arange(7), p.limit/p.kp), ((0, 0), (0, 1), (0, 0)))
    amplitude = (.46*1.05*torch.tanh(net[-1].bias[3:])).detach().numpy()
    apply(teacher, 3, 9, SimpleNamespace(modes=modes), amplitude)
    np.testing.assert_allclose(teacher.u, p.u, atol=1e-7)


def test_windup_target_and_dataset_keep_non_actions(tmp_path):
    import json
    from supermimic.badminton.g1_cycle_clearance import load
    from supermimic.badminton.g1_cycle_windup import target, WIDTH, VERSION

    diagnostics = dict(peak=.12)
    keep = target(None, diagnostics)
    np.testing.assert_allclose(keep[:4], [0., .12, .12, 0.])
    assert not keep[4:].any()
    change = target((np.ones(14)*.23, dict(after=.03)), diagnostics)
    np.testing.assert_allclose(change[:4], [1., .12, .03, 9.])
    np.testing.assert_allclose(change[4:], .5)
    for amp, after in ((.11, .13), (.48, .05)):
        with pytest.raises(ValueError):
            target((np.ones(14)*amp, dict(after=after)), diagnostics)
    manifest = dict(schema=VERSION, width=WIDTH, seed=17, trials=1, chunk=1)
    (tmp_path/"config.json").write_text(json.dumps(manifest))
    np.savez(tmp_path/"arms_000000.npz", x=np.zeros((2, WIDTH)), y=np.stack([keep, change]),
             seed=np.full(2, 17), nets=[2])
    with pytest.raises(ValueError):
        load(tmp_path)
    assert load(tmp_path, windup=True)[2].shape == (2, 18)




def test_pitch_diagnostics_use_only_current_preview_and_drag():
    from types import SimpleNamespace
    from supermimic.badminton.g1_cycle_pitch import corridors, heights, needs_adjustment
    from supermimic.badminton.g1_cycle_rk import flight
    from supermimic.badminton.video_flight import DRAG
    from supermimic.badminton.g1_cycle_frame import Stance

    v = np.array([[44., -.1, -1.], [-38., .8, -2.1], [-51., -1.3, -3.7]])
    t = np.array([.10, .31, .60])
    dx, _ = flight(v[:, None, :], t, DRAG, steps=120)
    pred = heights(2., v, np.linalg.norm(dx[:, :, :2], axis=2), DRAG)
    np.testing.assert_allclose(pred, 2. + dx[:, :, 2], atol=.022)
    with pytest.raises(ValueError):
        heights(2., v, -np.ones((3, 2)), DRAG)
    with pytest.raises(ValueError):
        heights(2., v, np.ones((3, 2)), np.nan)
    probe = SimpleNamespace(window=4, ball=np.tile([-2.6, .4, 2., 0., 0., 0.], (101, 1)))
    y = np.zeros((1, 17))
    y[0, 3:6] = v[0]
    y[0, 13] = 28.
    room = corridors(probe, y, DRAG)
    frame = Stance(np.zeros(2), np.array([.33, -.19]), .06)
    probe.ball = frame.local_flight(probe.ball)
    y[0, 3:6] = v[0] @ frame.R
    np.testing.assert_allclose(corridors(probe, y, DRAG, frame), room, atol=1.e-8)
    assert needs_adjustment(y[0], [.11, .18, 0., 2.6], v[0])
    assert not needs_adjustment(y[0], [.11, -.1, 0., 2.6], v[0])
    assert not needs_adjustment(y[0], [.03, .34, 0., 4.8], v[0])
    y[0, 13] = -1.
    assert not needs_adjustment(y[0], [.03, .34, 0., 2.6], v[0])


def test_pitch_teacher_sacrifices_some_speed_to_avoid_an_overlong_smash():
    from types import SimpleNamespace
    from supermimic.badminton.g1_cycle_pitch import solve
    from supermimic.badminton.video_flight import DRAG

    class Probe:
        dof, window = 15, 4
        goal = np.array([49., 0., -1.5])
        ball = np.tile([-2.6, 0., 2.05, 0., 0., 0.], (101, 1))
        model = SimpleNamespace(jnt_range=np.tile([-1., 1.], (30, 1)))

        def arm(self, a):
            y = np.zeros((len(a), 17))
            y[:, 3] = 49. + 25.*a[:, 0]
            y[:, 5] = -1.5 + 18.*a[:, 1]
            y[:, 13] = 26.
            return y, np.zeros((len(a), 4, 7))
    stats = {}
    amp, detail = solve(Probe(), DRAG, diagnostics=stats)
    assert amp[0] < 0. and amp[1] < 0. and np.max(np.abs(amp)) <= .30
    assert detail["after"][1] < detail["before"][1] and detail["after"][0] > .065
    assert stats["jac"].shape == (19, 14)
    assert np.count_nonzero(amp[2:]) == 0
    with pytest.raises(ValueError):
        solve(Probe(), DRAG, rounds=0)


def test_pitch_training_groups_are_complete_and_record_physical_effects(tmp_path):
    import json
    import torch
    from supermimic.badminton.g1_cycle_pitch import VERSION, WIDTH
    from supermimic.badminton.g1_cycle_pitchlearn import load, objective

    config = dict(version=VERSION, width=WIDTH, window=4, chunk=2, attempts=2)
    (tmp_path/"config.json").write_text(json.dumps(config))
    batch = dict(seed=[0, 0], rank=[1, 2], x=np.zeros((2, WIDTH)), teacher=np.zeros((2, 14)),
                 active=[True, False], jac=np.zeros((2, 19, 14)), loss=np.zeros((2, 2)),
                 baseline=np.zeros((2, 5)), adjusted=np.zeros((2, 5)))
    np.savez(tmp_path/"batch_000000.npz", **batch)
    values, window = load(tmp_path)
    assert window == 4 and values["seed"].shape == (2,)
    for field, value in [("rank", [2, 2]), ("teacher", np.ones((2, 14))), ("adjusted", np.ones((2, 5)))]:
        np.savez(tmp_path/"batch_000000.npz", **{**batch, field:value})
        with pytest.raises(ValueError):
            load(tmp_path)
    pred = torch.zeros((2, 15), requires_grad=True)
    active = torch.tensor([1., 0.])
    teacher = torch.full((2, 14), .2)
    jac = torch.randn(2, 19, 14)
    weight = torch.ones(2)
    a = objective(pred, active, teacher, jac, weight, 0.)
    b = objective(pred, active, teacher, jac, weight, .45)
    assert b > a
    b.backward()
    assert pred.grad.isfinite().all()
    assert pred.grad[0, 1:].any() and not pred.grad[1, 1:].any()


def test_pitch_checkpoint_discards_training_derivatives(tmp_path):
    import torch
    from supermimic.badminton.g1_cycle_pitch import WIDTH, VERSION, Policy, Teacher, network

    net = network(32)
    for p in net.parameters():
        p.data.zero_()
    net[-1].bias.data[1:] = 6.
    path = tmp_path/"pitch.pt"
    data = dict(version=VERSION, hidden=32, window=4, models=[net.state_dict()],
                mean=torch.zeros(WIDTH), scale=torch.ones(WIDTH))
    torch.save(data, path)
    controller = Policy(path, .4, 1.4)
    confidence, amplitude = controller.action(np.zeros(WIDTH, np.float32))
    assert confidence == pytest.approx(.5) and amplitude.shape == (14,)
    assert np.max(np.abs(amplitude)) < .421
    assert controller.window == 4
    with pytest.raises(ValueError):
        Teacher(1)
    with pytest.raises(ValueError):
        Policy(path, .2, 6.)
    torch.save({**data, "version":"unknown"}, path)
    with pytest.raises(ValueError):
        Policy(path)




def test_added_attack_is_optional_physical_and_mirrored():
    from supermimic.badminton.g1_cycle_attack import propose
    from supermimic.badminton.g1_cycle_rk import flight
    from supermimic.badminton.video_flight import DRAG

    incoming = np.array([-2.65, .11, 2.11, -3.76, .1, -6.])
    expected = np.array([46., 0., -1.5])
    a = list(propose(incoming, expected, DRAG))
    assert len(a) == 1
    velocity, target = a[0]
    assert target["style"] == "attack" and 0. < target["confidence"] < 1.
    actual = incoming[:3] + flight(velocity, target["flight"], k=DRAG, steps=32)[0]
    np.testing.assert_allclose(target["predicted_intercept"], actual)
    assert actual[0] > 0. and velocity[2] < 0.
    right = incoming * [-1, 1, 1, -1, 1, 1]
    mirror, _ = next(propose(right, expected * [-1, 1, 1], DRAG))
    np.testing.assert_allclose(mirror, velocity * [-1, 1, 1])
    assert not list(propose(right, expected, DRAG))
    incoming[0] = -4.9
    assert not list(propose(incoming, expected, DRAG))
    with pytest.raises(ValueError):
        list(propose(incoming, expected, float("nan")))


def test_forward_jump_requires_real_progress_and_recovery_without_limit_violation():
    from supermimic.badminton.g1_cycle_attack import distance, movement_credit, forward_jump

    assert distance(0, -3., -2.) == distance(1, 3., 2.) == 1.
    assert distance(0, -3., -4.) == distance(1, 3., 4.) == -1.
    with pytest.raises(ValueError):
        distance(2, 1., 2.)
    strike = dict(planned=True, legal=True, stable=True, bilateral_cycle=True, side=0, advance_m=.72)
    assert forward_jump(strike)
    for key in ("planned", "stable", "legal", "bilateral_cycle", "advance_m"):
        assert not forward_jump({**strike, key:False})
    audit = dict(joint_excess_rad=.03, self_depth_m=.014, ground_depth_m=.031)
    opponent = dict(strike, side=1)
    row = dict(cycles=[strike, opponent, dict(strike, advance_m=.2)],
               side_ok=[True, True], motor_audit=[audit, dict(audit)])
    assert movement_credit(row, 0) == pytest.approx(1.95)
    assert movement_credit(row, 1) == pytest.approx(1.)
    assert movement_credit(row, 2) == 0. and movement_credit(row, 3) == 0.
    opponent["legal"] = False
    assert movement_credit(row, 0) == 1.
    audit["joint_excess_rad"] = .101
    assert movement_credit(row, 0) == 0.



def test_arm_ab_requires_identical_late_prefix_and_observed_landings():
    from supermimic.badminton.g1_cycle_ab import verify_pitch

    r = dict(seed=5, key="A", level=1., initial_ball=[1.], zone="loft", physical_drag=.2,
             initial_velocity=0., initial_joint_noise=.002, motor_amplitude=.03, response_lag=.02,
             start_xy=[3., 0.], start_yaw=.05, chosen="jump_right", step=None,
             scheduled=1., decision_s=.08, takeoff_s=.78, takeoff_xy=[2., 0.],
             strike_s=1., contact=True, outgoing=[-30., 0., -1.], landing=[-6.8, 0., .013])
    s = dict(r, outgoing=[-29., 0., -2.], landing=[-6.5, 0., .013])
    t = np.arange(400)*.005
    a = dict(t=t, ball=np.zeros((400, 6)), arc=t>=1., ctrl=np.zeros((400, 29)),
             q=np.zeros((400, 36)), v=np.zeros((400, 35)), sole=np.zeros((400, 2)))
    b = {k: v.copy() for k, v in a.items()}
    for trace, row in ((a, r), (b, s)):
        trace["ball"][-1, :3] = row["landing"]
    b["ctrl"][192:, 23] = .11
    b["q"][193:, 26] = .07
    assert verify_pitch((r, s), (a, b))["first_command_change"] == pytest.approx(.96)
    for k, i, j in (("ctrl", 192, 3), ("ctrl", 191, 23), ("q", 192, 3),
                    ("ball", 199, 1), ("ball", -1, 0)):
        test = dict(b)
        test[k] = test[k].copy()
        test[k][i, j] += .2
        with pytest.raises(ValueError):
            verify_pitch((r, s), (a, test))
    with pytest.raises(ValueError):
        verify_pitch((r, dict(s, step="easier")), (a, b))


def test_windup_preview_is_one_zero_action_forecast_and_uses_a_separate_schema(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace as NS
    from supermimic.badminton import g1_cycle_windup as wind
    from supermimic.badminton.g1_cycle_clearance import network, schema, Policy as Follow

    p, response, sensor = _six_tick_plan("right")
    model = NS(jnt_range=np.tile([-1., 1.], (30, 1)))
    model.jnt_range[23] = [-.1, .1]
    calls = []
    arms = np.zeros((4, 7))
    arms[1, 0] = 10.
    arms[3, 0] = .22

    class Probe:
        def __init__(self, player, job, tick, state, *, braking):
            assert player is p and job is response and tick == 3 and state is sensor and braking
            self.dof, self.model = 22, model

        def arm(self, a):
            calls.append(a.copy())
            return np.zeros((1, 17)), arms[None, ...]

    monkeypatch.setattr(wind, "Projection", Probe)
    x = wind.observe(p, response, 3, sensor)
    z = wind.augmented(x, Probe(p, response, 3, sensor, braking=True), np.zeros(17), arms)
    assert z.shape == (wind.PREVIEW_WIDTH,) and np.array_equal(z[:wind.WIDTH], x)
    assert z[-7] == 10.
    assert z[-42] == pytest.approx(.12)
    assert z[-14] == pytest.approx(-.03)
    assert z[-13] == pytest.approx(-.32)
    assert schema("preview") == (wind.PREVIEW_VERSION, len(z), 14, "windup")
    with pytest.raises(ValueError):
        wind.augmented(x, Probe(p, response, 3, sensor, braking=True), np.full(17, np.nan), arms)
    path = tmp_path/"pre.pt"
    net = network(32, len(z), wind.ACTIONS)
    torch.save(dict(version=wind.PREVIEW_VERSION, hidden=32, models=[net.state_dict()],
                    mean=torch.zeros(len(z)), scale=torch.ones(len(z))), path)
    with pytest.raises(ValueError):
        Follow(path, .3, 1.)
    test = wind.Policy(path, .3, 0.)
    assert not test.apply(p, response, 3, sensor)["active"]
    assert len(calls) == 1 and np.array_equal(calls[0], np.zeros((1, 14)))
    assert not p.u.any() and not p.d.qpos.any()


def test_lunge_needs_mirrored_advance_load_transfer_and_real_recovery():
    import torch
    from supermimic.badminton.g1_cycle_push import lunge_credit

    n = 13
    t = torch.zeros((81, n, 7))
    start = torch.zeros((n, 2))
    start[:, 0] = -3.
    start[1, 0] = 3.
    t[:40, :, 6] = 2.1
    t[10:20, :, 1] = 285.
    t[25:36, :, 2] = 280.
    t[40, :, 3] = 1.
    t[40, :, 4] = -2.
    t[40, 1, 4] = 2.
    t[45:, :, 1:3] = 150.
    t[77:, :, 6] = 8.  # Padding must not affect earlier episode endings.
    t[40, 2, 4] = -4.
    t[:40, 3, 6] = 1.5
    t[:33, 4, 2] = 0.
    t[33:36, 4, 2] = torch.tensor([280., 0., 280.])
    t[71, 5, 6] = .48
    t[60:, 6, 2] = 0.
    rec = torch.zeros((n, 9))
    rec[:, 0], rec[:, 3] = 1., .87
    rec[7, 3] = 1.75
    valid = torch.ones(n, dtype=torch.bool)
    inside, stable, fallen = valid.clone(), valid.clone(), ~valid
    inside[8], stable[9], fallen[10] = False, False, True
    excess, end = torch.zeros(n), torch.full((n,), 76)
    excess[11], end[12] = .102, 40
    z = lunge_credit(t, start, rec, inside, stable, fallen, end, excess)
    assert z["complete"].tolist() == [True, True] + [False] * 11
    assert torch.equal(z["advance"][:2], torch.ones(2))
    assert z["reward"][0].item() == pytest.approx(.55 + .68 * (.75 / .9) * (1.1 / 1.4))
    assert not z["reward"][2] and not z["reward"][7:].any()
    with pytest.raises(ValueError):
        lunge_credit(t[..., :6], start, rec, inside, stable, fallen, end, excess)

def _fast_duel_candidates():
    from supermimic.badminton.g1_cycle_duel import WIDTH

    x = np.zeros((3, WIDTH), dtype=np.float32)
    x[:, [5, 7, 11, 13, 22, 23, 25]] = [-.55, .8, 1.44, -.15, .82, .1, .88]
    x[1, 22] = 1.03
    x[2, 13] = .01
    return x


def test_attack_pair_must_switch_between_two_reachable_actions():
    from supermimic.badminton.g1_cycle_attack import eligible
    from supermimic.badminton.g1_cycle_contrast import attack_alternative

    x = _fast_duel_candidates()
    np.testing.assert_array_equal(eligible(x), [True, False, False])
    rng = np.random.default_rng(111)
    for _ in range(25):
        assert attack_alternative(x, np.array([1., 2., 0.]), rng) == 0
        assert attack_alternative(x, np.array([2., 1., 0.]), rng) in (1, 2)
    assert attack_alternative(x[1:], np.ones(2), rng) is None
    assert attack_alternative(x[:1], np.ones(1), rng) is None
    with pytest.raises(ValueError):
        attack_alternative(x, np.ones(1), rng)
    with pytest.raises(ValueError):
        eligible(x[:, :12])
    x[-1, -1] = np.nan
    with pytest.raises(ValueError):
        eligible(x)


def test_attack_pair_keeps_misses_and_separates_landing_limits():
    from supermimic.badminton.g1_cycle_contrast import movement

    r = dict(decisions=[dict(side=0)], cycles=[], side_ok=[True, True],
             motor_audit=[dict(joint_excess_rad=.1, self_depth_m=.02, ground_depth_m=.04)])
    np.testing.assert_array_equal(movement(r, 0), [0, 1, 0, 0])
    r["cycles"].append(dict(side=0, planned=True, legal=True, stable=True,
                            bilateral_cycle=True, advance_m=.46))
    np.testing.assert_array_equal(movement(r, 0), [1, 1, 1, 1])
    r["motor_audit"][0]["joint_excess_rad"] += .0001
    np.testing.assert_array_equal(movement(r, 0), [1, 0, 0, 1])
    r["cycles"][0]["stable"] = False
    np.testing.assert_array_equal(movement(r, 0), [0, 0, 0, 1])


def test_forward_label_respects_court_orientation_and_grouped_split():
    from supermimic.badminton.g1_cycle_forward import label, split

    r = dict(chosen="test_left", initial_xy=[-3.7, 0.], takeoff_xy=[-3.1, -.2],
             max_joint_excess_rad=.1, self_penetration_m=.02, max_sole_penetration_m=.04,
             contact=True, return_stable=True, bilateral_cycle=True, fall=False)
    np.testing.assert_array_equal(label(r), [1, 1, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(label(dict(r, chosen="a_right")), [1, 1, 0, 1, 0, 1, 0, 0])
    other = dict(r, chosen="b_right", initial_xy=[3.7, 0.], takeoff_xy=[3.1, .2])
    np.testing.assert_array_equal(label(other), label(r))
    assert label(dict(r, max_sole_penetration_m=.042))[-1] == 0
    assert label(dict(r, takeoff_xy=None, bilateral_cycle=False))[-1] == 0
    with pytest.raises(ValueError):
        label(dict(r, return_stable=False))
    with pytest.raises(ValueError):
        label(dict(r, chosen="side"))
    groups = np.stack(split(np.repeat(np.arange(200), 5)))
    assert (groups.sum(0) == 1).all() and groups.any(1).all()
    assert np.array_equal(groups, groups[:, ::5].repeat(5, axis=1))


def test_forward_picker_uses_origin_and_step_before_any_contact(tmp_path):
    from supermimic.badminton.g1_cycle_duel import DIRECTIONS
    from supermimic.badminton.g1_cycle_forward import (
        LABELS, VERSION, Policy, advantage, configure, decisions, inputs, loss,
    )
    from supermimic.badminton.g1_cycle_picker import describe
    from supermimic.badminton.g1_cycle_rank import RankNet

    md = dict(goal(), incoming=[-3., .05, -7.], outgoing=[41., .1, -4.])
    p = SimpleNamespace(router=SimpleNamespace(docs=describe([md])), names=["smash_left"],
                        points=np.asarray([md["point"]]), frame=None, starts=np.array([md["home"]]),
                        relative_starts=True, stance=np.array([-2., .25]), translation=np.array([.3, .01]))
    step = SimpleNamespace(offset=np.array([.23, -.08]), ticks=11)
    point = p.points[0] + np.r_[p.translation + step.offset, 0.]
    plan = (.04, 90, 0, np.r_[point + [0., 0., .04], md["incoming"]], step)
    x, indices = decisions(p, [plan])
    assert x.shape == (1, 38) and indices.tolist() == [0]
    np.testing.assert_allclose(x[0, 29:31].numpy(), step.offset)
    np.testing.assert_allclose(x[0, 35:37].numpy(), p.translation)
    assert x[0, 37].item() == pytest.approx(.11)
    with pytest.raises(ValueError):
        decisions(p, [(0., *plan[1:])])
    table = dict(body=torch.zeros(2, 5), steps=torch.zeros(0, 5), pressure=torch.zeros(2, 1, 14))
    table["body"][0, 0] = .31
    z = inputs(x, torch.tensor(indices), table)
    assert z[0, -4].item() == pytest.approx(.54)
    net = RankNet(1, z.shape[1], 24)
    for w in net.parameters():
        torch.nn.init.zeros_(w)
    path = tmp_path / "forward.pt"
    torch.save(dict(names=p.names, version=VERSION, labels=LABELS, stride=table,
                    states=[net.state_dict()], hidden=24, width=z.shape[1]), path)
    model = Policy(path, p.names)
    actions = np.repeat(_fast_duel_candidates()[:1], len(DIRECTIONS), axis=0)
    actions[-1, 13] = 1.
    scores, estimates = model.score(p, [plan], actions)
    assert (estimates == .5).all()
    assert (scores[:-1] > 0.).all() and scores[-1] == 0.
    with pytest.raises(ValueError):
        model.score(p, [plan], actions[:-1])
    with pytest.raises(ValueError):
        advantage(np.ones((1, 2, 8)) * 1.2)
    with pytest.raises(ValueError):
        configure([p], SimpleNamespace(forward_gain=5.))
    with pytest.raises(ValueError):
        loss(torch.zeros(2, 5), torch.ones(2, 5))
    pred = torch.zeros(2, len(LABELS), requires_grad=True)
    loss(pred, torch.ones_like(pred)).backward()
    assert (pred.grad < 0.).all()



def test_central_smash_feed_is_mirrored_and_varies_real_initial_conditions():
    from supermimic.badminton.g1_cycle_native import Air, SERVES, court_feed

    assert "fast_smash" in SERVES
    samples = []
    for seed in range(54):
        x = court_feed("left", seed, "fast_smash")
        right = court_feed("right", seed, "fast_smash")
        np.testing.assert_allclose(x * [-1., 1., 1., -1., 1., 1.], right)
        assert x[0] > 0. and x[3] <= -32. and x[5] < 0.
        air = Air(0., x[:3], x[3:])
        t, fault = air.fault()
        landing = air.state(t)
        assert fault == "ground" and air.net() is not None
        assert -6.70 <= landing[0] < 0. and abs(landing[1]) <= 2.59
        samples.append(landing[:2])
    assert np.ptp(np.stack(samples), axis=0).min() > 1.
    with pytest.raises(ValueError):
        court_feed("unknown", 0, "fast_smash")


def test_arena_fast_smash_preserves_replica_pairs_and_zero_share_curriculum():
    from supermimic.badminton.g1_cycle_arena import games

    old = list(games(256, 124587, 1.5, 2, lift_share=.45))
    assert old == list(games(256, 124587, 1.5, 2, lift_share=.45, smash_share=0.))
    dual = list(games(256, 124587, 1.5, 2, lift_share=.45, smash_share=.43))
    assert [j for j, g in enumerate(old) if g[2] == "defensive_lift"] == [
        j for j, g in enumerate(dual) if g[2] == "defensive_lift"
    ]
    assert sum(g[2] == "fast_smash" for g in dual) >= 40
    for one, two in zip(dual[::2], dual[1::2], strict=True):
        assert one[:-1] == two[:-1] and one[-1] == 0 and two[-1] == 1
    for g in games(66, 215, 1., 2, smash_share=1.):
        assert g[2] == "fast_smash" and g[0].startswith("get71_")
    for invalid in (-.1, .71, np.nan):
        with pytest.raises(ValueError):
            list(games(6, 1, 1., 2, lift_share=.3, smash_share=invalid))

def test_short_parry_rejects_lifts_and_step_chains_without_affecting_rallies():
    from supermimic.badminton.g1_cycle_route import feasible_parry

    special = np.array([False, True, True, True, True, True, True, True])
    steps = np.array([2, 0, 0, 0, 0, 1, 0, 0])
    state = np.array([3., -1., 1.1, 12., .4, -3.1])
    incoming = np.tile(state, (len(steps), 1))
    incoming[2, 3] = -10.6
    incoming[3, 3] = 3.8
    incoming[4, 5] = 2.2
    incoming[7, 2] = .24
    gap = np.array([1., .08, .04, .02, .01, .1, .3, .08])
    mask = feasible_parry(special, steps, incoming, gap, .18)
    np.testing.assert_array_equal(mask, [True, True, True, False, False, False, False, False])
    with pytest.raises(ValueError):
        feasible_parry(special, steps, incoming, gap, -.18)



def test_short_parry_only_discards_idle_frames_before_solving_the_teacher():
    from supermimic.badminton.g1_fit import Target
    from supermimic.badminton.g1_cycle_parry import trim_idle, pair

    stance = np.arange(36, dtype=float)
    source = Target.constant(stance, 79)
    source.hits[20, 0] = -1.
    source.v[7, 1] = .1
    reduced = trim_idle(source, 16)
    assert reduced.t[0] == 0. and reduced.t[16] == pytest.approx(.16)
    assert len(reduced.q) == 75 and len(source.q) == 79
    assert np.flatnonzero(reduced.hits[:, 0]).tolist() == [16]
    assert reduced.v[3, 1] == .1 and source.hits[20, 0] == -1.
    source.q[3, 10] += .005
    with pytest.raises(ValueError):
        trim_idle(source, 16)
    with pytest.raises(ValueError):
        trim_idle(source, 12)
    for i in range(1, 13):
        spec = pair(i, "left")
        opposite = pair(i, "right")
        assert spec["lead"] == opposite["lead"]
        for key in ("point", "incoming", "outgoing", "home"):
            x = np.array(spec[key])
            x[0] *= -1.
            np.testing.assert_allclose(x, opposite[key])
    with pytest.raises(ValueError):
        pair(0, "right")

def test_matched_attack_model_checks_pairs_and_blocks_outcome_leakage(tmp_path):
    from supermimic.badminton.g1_cycle_offense import read, features, loss, LABELS

    n = 6
    option = np.tile(_fast_duel_candidates()[None, :2], (n, 1, 1))
    option[..., 0] = 1.
    x = np.zeros((n, 2, 100), "f")
    x[..., 58:98] = option
    x[..., 41:43] = (.2, .11)
    names = np.full((n, 2), "test_left")
    a = dict(x=x, y=np.zeros((n, 2, 11)), movement=np.zeros((n, 2, 4)), shot=names,
             option=option, seed=np.arange(n), index=np.zeros(n, int), gap=np.ones(n))
    path = tmp_path / "pair_000000.npz"
    np.savez(path, **a)
    data = read([tmp_path])
    assert data["y"].shape == (n, 2, len(LABELS))
    table = dict(test_left=np.array([.31, .12, 2.5]))
    z = features(data["x"], data["shot"], table)
    assert z[0, 0, -4] == pytest.approx(.51)
    a["movement"][0, 0] = [1., 1., 1., 1.]
    a["y"][0, 0] = 1.
    np.savez(path, **a)
    again = read([tmp_path])
    assert np.array_equal(z, features(again["x"], again["shot"], table))
    with pytest.raises(ValueError):
        read([tmp_path, tmp_path])
    option[:, 1] = option[:, 0]
    x[..., 58:98] = option
    np.savez(path, **a)
    with pytest.raises(ValueError):
        read([tmp_path])
    y = torch.ones((5, 2, len(LABELS)))
    y[:, 1, :-1] = 0.
    y[..., -1] = -1.
    logits = torch.zeros_like(y, requires_grad=True)
    loss(logits, y).backward()
    assert not logits.grad[..., -1].any()
    assert (logits.grad[:, 0, :-1] < 0).all() and (logits.grad[:, 1, :-1] > 0).all()


def test_matched_attack_only_changes_ranking_for_verified_candidates():
    from supermimic.badminton.g1_cycle_offense import advantage, LABELS

    p = torch.zeros(3, 5, len(LABELS))
    idx = lambda name: LABELS.index(name)
    for name in ("safe_legal", "won", "valid", "side_stable", "contact"):
        p[..., idx(name)] = 1.
    p[:, 0, idx("clean")] = 1.
    p[:, 1, idx("safe_legal")] = .1
    p[:, 1, idx("miss")] = .95
    p[:, 2, idx("valid")] = .1
    p[:, 2, idx("falls_or_unsteady")] = .9
    p[:, 3, idx("clean")] = torch.tensor([0., .5, 1.])
    scores = advantage(p)
    assert scores[0] > scores[3] > scores[4] > scores[1] and scores[4] > scores[2]
    with pytest.raises(ValueError):
        advantage(torch.ones(2, 2, 4))



def test_per_stroke_limits_stop_at_next_same_side_approach_and_grade_misses():
    from supermimic.badminton.g1_cycle_windows import assess

    t = np.arange(500) * .005
    q = np.zeros((len(t), 36))
    q[200, 7] = 1.11
    q[320, 12] = -1.54
    soles = np.zeros((len(t), 2))
    soles[250, 1] = -.041
    depth = np.zeros(len(t))
    depth[[100, 182, 284]] = [.009, .017, .024]
    d = [
        dict(shot="a", side=0, start=.8, approach=.4, impact=.95, free=1.44),
        dict(shot="b", side=1, start=1., impact=1.2, free=1.56),
        dict(shot="c", side=0, start=1.55, approach=1.42, impact=1.67, free=2.),
        dict(shot=None, side=1),
    ]
    joint = lambda k: SimpleNamespace(name=f"test{k}")
    model = SimpleNamespace(jnt_range=np.tile([-1., 1.], (30, 1)), joint=joint)
    log = SimpleNamespace(samples=[True], arrays=lambda: (t, q, None, soles, None, None), self_depth=depth)
    player = SimpleNamespace(motion_log=log, m=model)
    a = assess([player, player], d, [dict(time=.99, side=0), dict(time=1.25, side=1)])
    assert len(a) == len(d) and a[3] is None
    assert a[0]["end_s"] == a[2]["start_s"] == 1.42
    assert a[0]["self_depth_m"] == .017 and a[2]["self_depth_m"] == .024
    assert a[0]["observed"] and not a[2]["observed"]
    assert a[0]["joint_excess_rad"] == pytest.approx(.11) and a[0]["joint"] == "test1"
    assert a[0]["relative_s"]["joint"] == pytest.approx(.01)
    assert a[2]["relative_s"]["joint"] == pytest.approx(-.07)
    assert a[2]["joint_excess_rad"] == pytest.approx(.54)
    assert a[0]["ground_depth_m"] == .041
    assert not a[0]["within"] and not a[2]["within"]
    log.self_depth = depth[1:]
    with pytest.raises(ValueError):
        assess([player, player], d, [])


def test_followthrough_screen_requires_net_improvement_across_wrist_and_clearance():
    from supermimic.badminton.g1_cycle_recheck import select

    states = np.zeros((5, 16, 71))
    peak = np.zeros((5, 14))
    efforts = np.zeros(5)
    gap = np.array([-.011, -.007, .015, .013, -.008])
    assert select(states, peak, gap, efforts) == 0
    gap[0] = -.024
    peak[2, 6] = .11
    assert select(states, peak, gap, efforts) == 3
    states[3, -1, 0] = .05
    assert select(states, peak, gap, efforts) == 1
    gap[1] = gap[4] = -.024
    assert select(states, peak, gap, efforts) == 0
    gap.fill(.01)
    peak[0, 5] = .13
    peak[4, 5] = .12
    assert select(states, peak, gap, efforts) == 1
    states[3, 5, 22] = np.nan
    with pytest.raises(ArithmeticError):
        select(states, peak, gap, efforts)


def test_learned_followthrough_preview_keeps_zero_and_never_writes_future_observations(tmp_path):
    from types import SimpleNamespace
    import torch
    from supermimic.badminton.g1_cycle_clearance import network, VERSION, WIDTH
    from supermimic.badminton.g1_cycle_recheck import Screened

    net = network(32)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net[-1].bias[0] = 8.
        net[-1].bias[3:] = .12
    weights = tmp_path / "screen.pt"
    torch.save(dict(version=VERSION, hidden=32, models=[net.state_dict()],
                    mean=torch.zeros(WIDTH), scale=torch.ones(WIDTH)), weights)
    p = SimpleNamespace(hand="right", d=SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35)),
                        u=np.zeros((18, 29)), nom=np.zeros((19, 36)), speed=np.zeros((19, 35)),
                        limit=np.ones(29) * 40., kp=np.ones(29) * 50.)
    policy = Screened(weights, .5, 1.)
    assert policy.apply(p, 4) is None
    assert not policy.engines
    def rollout(u):
        assert u.shape == (5, 15, 29)
        assert not u[0].any() and not u[:, :, :15].any()
        assert u[1:, :, 15:].any() and not p.u.any()
        return np.zeros((5, 16, 71)), np.zeros((5, 14)), None, np.array([-.06, -.03, .005, -.08, -.03])

    policy.engines[p.hand] = SimpleNamespace(preview=lambda robot, tick: rollout)
    result = policy.apply(p, 3)
    assert result["active"] and result["option"] == 2
    assert result["gap"] == [-.06, .005]
    assert p.u[3:18, 15:].any() and not p.u[:, :15].any()
    assert not p.u[:3].any() and not p.nom.any() and not p.speed.any()
    assert not p.d.qpos.any() and not p.d.qvel.any()
    policy.threshold = 1.
    assert not policy.apply(p, 2)["active"]


def test_split_credit_preserves_the_contact_return_and_handles_asynchronous_terminals():
    import torch
    from supermimic.badminton.g1_cycle_push import settlement_credit

    tick = torch.arange(6)[:, None]
    end = torch.tensor([6, 3, 5, 4, 3])
    live = tick < end
    done = tick >= end - 1
    touch = tick == torch.tensor([1, 1, 4, 7, 5])
    amount = torch.tensor([8., 4., 12., 7., 2.])
    adjustment = settlement_credit(touch, live, done, amount, .75)
    want = torch.zeros((6, 5))
    want[1, :2] = torch.tensor([-6., -3.])
    want[5, 0], want[2, 1] = 6., 3.
    torch.testing.assert_close(adjustment, want)
    torch.testing.assert_close(adjustment.sum(0), torch.zeros(5))
    assert not adjustment[~live].any()
    assert not settlement_credit(touch, live, done, amount, 0.).any()
    # A truncated rollout without a terminal keeps the original credit.
    assert not settlement_credit(touch, live, torch.zeros_like(done), amount, 1.).any()
    with pytest.raises(ValueError):
        settlement_credit(touch, live, done, amount, 1.2)
    with pytest.raises(ValueError):
        settlement_credit(touch, live, done[:-1], amount, .5)


def test_split_credit_never_duplicates_reward_across_padded_terminal_or_multiple_hits():
    import torch
    from supermimic.badminton.g1_cycle_push import settlement_credit

    live = torch.ones((6, 2), dtype=torch.bool)
    done = torch.arange(6)[:, None] >= torch.tensor([3, 1])
    touch = torch.zeros_like(done)
    touch[1, 0] = touch[2, 0] = touch[2, 1] = True
    expected = torch.zeros((6, 2))
    expected[1, 0], expected[3, 0] = -2., 2.
    actual = settlement_credit(touch, live, done, torch.tensor([2., 8.]), 1.)
    torch.testing.assert_close(actual, expected)


def test_pair_shortlist_considers_only_the_best_offer_of_each_class():
    from supermimic.badminton.g1_cycle_offense import shortlist

    x = _fast_duel_candidates()
    assert shortlist(x, np.array([.4, .3, .35])) == [0, 2]
    assert shortlist(x, np.array([.1, .3, .5])) == [2, 0]
    assert shortlist(x[1:], np.array([.1, .3])) == [1]
    with pytest.raises(ValueError):
        shortlist(x, np.array([.1, np.nan, .3]))


def test_paired_offense_uses_training_features_and_requires_enough_gain(tmp_path):
    import torch
    from supermimic.badminton.g1_cycle_offense import PairChoice, make, VERSION, LABELS

    path = tmp_path / "offense.pt"
    model = make(116)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Feature 100 is the fast-attack flag in features(). Connect it
        # directly to the prediction of a completed, clean attack.
        model[0].weight[0, 100] = 2.
        model[3].weight[0, 0] = 2.
        model[-1].weight[-2, 0] = 1.
    pack = dict(version=VERSION, states=[model.state_dict()], table={}, labels=LABELS,
                mean=torch.zeros(116), scale=torch.ones(116))
    torch.save(pack, path)
    policy = PairChoice(path)
    support = np.column_stack((np.zeros((3, 58)), _fast_duel_candidates()))
    prior = np.zeros(3, np.float32)
    logits = np.array([.1, .8, .9], np.float32)
    names = ["one", "two", "three"]
    k, d = policy.choose(support, logits, prior, names)
    assert k == 0 and d["offense_switch"] and d["offense_delta"] > 0.
    policy.threshold = d["offense_delta"]
    k, d = policy.choose(support, logits, prior, names)
    assert k == 2 and not d["offense_switch"]
    k, d = policy.choose(support[1:], logits[1:], prior[1:], names[1:])
    assert k == 1 and not d["offense_pair"]
    with pytest.raises(ValueError):
        policy.choose(support, logits, prior, names[1:])
    with pytest.raises(ValueError):
        PairChoice(path, -.01)
    pack["scale"][0] = 0.
    torch.save(pack, path)
    with pytest.raises(ValueError):
        PairChoice(path)
