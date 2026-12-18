import numpy as np
import pytest


def test_contact_risk_uses_predicted_poses_no_correction_or_root_edit():
    from supermimic.badminton.g1_aim import contact_risk
    batch=np.zeros((2,8,71))
    # Probe returns the sum of squared excess terms in 3.5 mm units.
    batch[0,4,19]=3.
    batch[1,3,19]=.5
    initial=batch.copy()
    probe=lambda x:x[...,19]**2
    a=contact_risk(probe,batch)
    assert a.shape==(2,8)
    assert a[0,4]==pytest.approx(.0105)
    assert a[1,3]==pytest.approx(.00175)
    assert np.count_nonzero(a)==2
    assert np.array_equal(batch,initial)
    assert np.all(contact_risk(None,batch)==0.)


def test_body_correction_protects_task_and_wrist_when_freeing_other_hand():
    from supermimic.badminton.g1_aim import accept_clearance
    ok=np.zeros(10)
    assert accept_clearance(.006,.010,.048,.013,ok,ok)
    assert not accept_clearance(.006,.064,.048,.013,ok,ok)
    assert not accept_clearance(.006,.010,.048,.013,ok,ok+.05)
    assert not accept_clearance(.006,.006,.048,.048,ok,ok)
    assert not accept_clearance(.13,.085,.008,.032,ok,ok)
    assert accept_clearance(.13,.085,.008,.008,ok,ok)


def test_both_drivers_expose_an_opt_in_collision_penalty():
    from supermimic.badminton import g1_exchange,g1_rally
    for module,options in [(g1_rally,['--plans','a','b','--source','s']),
                           (g1_exchange,['--near','a','--far','b'])]:
        parser=module.parser()
        args=options+['--out','tmp']
        assert parser.parse_args(args).self_avoid==0.
        assert parser.parse_args(args+['--self-avoid','1.45']).self_avoid==1.45
