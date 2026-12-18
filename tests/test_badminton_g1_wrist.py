import numpy as np
import pytest


def test_group_normal_velocities_are_signed_and_account_for_all_joints():
    from supermimic.badminton.g1_wrist import groups
    # Jacobian-projected contributions, already in m/s.
    v=np.zeros(35)
    v[[0,18,21,24,25,27]]=[1.,2.,3.,4.,5.,-6.]
    d=groups(v,'left')
    assert d['root']==1 and d['waist']==2 and d['shoulder']==3
    assert d['elbow']==4 and d['wrist']==-1
    assert sum(d.values())==v.sum()
    assert groups(v,'right')['wrist']==0.
    with pytest.raises(ValueError):
        groups(v,'unknown')


def test_intervention_window_cannot_cross_a_previous_hit():
    from supermimic.badminton.g1_wrist import windows
    rows=[dict(time=t,side=j%2) for j,t in enumerate([.13,.2451,.745])]
    win=windows(rows,.0005,.14)
    assert win[0] is None and win[1] is None
    assert win[2]==(1210,1490)
    with pytest.raises(ValueError):
        windows(rows,.0005,.14025)


def test_face_angle_uses_the_outgoing_normal_and_preserves_downwards_sign():
    from supermimic.badminton.g1_wrist import outcome
    assert outcome(None)['hit'] is False
    shot=dict(time=.3,point=np.array([-3.,0.,2.1]),normal=np.array([.8,0.,-.6]),
              outgoing=np.array([24.,0.,-4.9]))
    assert outcome(shot)['angle_deg']==pytest.approx(-36.8699,abs=.001)
    assert not outcome(shot)['cross']
    shot['outgoing']=np.array([21.,0.,3.])
    assert outcome(shot)['cross']

def test_report_preserves_misses_and_checks_the_original_contact():
    from supermimic.badminton.g1_wrist import joined
    raw=dict(hit=True,time=1.27,angle_deg=-8.,speed_kph=130.,cross=True)
    probe=dict(lead_s=.14,grace_s=.03,rows=[
        dict(number=1,side=1,normal_mps=groups_for_test(),original=raw,
             held={'hit':False,'cross':False})])
    base=[dict(number=1,time=1.27,speed=130.,side=1)]
    row=joined(base,probe)[0]
    assert row['held_hit'] is False and row['held_kph'] is None
    assert row['wrist_mps']==-1.
    probe['rows'][0]['held']=None
    assert joined(base,probe)[0]['held_hit'] is None
    with pytest.raises(ValueError):
        joined([dict(base[0],side=0)],probe)


def groups_for_test():
    return dict(root=2.,waist=.14,shoulder=6.,elbow=10.,wrist=-1.,other=0.)
