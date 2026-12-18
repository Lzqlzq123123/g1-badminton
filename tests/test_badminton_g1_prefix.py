"""Only a prefix of the same observed stroke sequence can be reused."""
import numpy as np
import pytest

from supermimic.badminton.g1_ddp import inherit_impulses,prefix_index


def prior():
    t=np.arange(8)*.01
    h=np.zeros((8,8))
    h[[1,5],0]=1.
    r=np.zeros((7,35))
    r[[1,5],6]=.24
    return dict(t=t,hits=h,recoil=r,steps=np.full(7,20))


def test_preserve_executed_strokes_only():
    old=prior()
    r=old['recoil']*1.1
    t=old['t']
    combined=inherit_impulses(t,old['steps'],old['hits'],r,old,.05)
    assert prefix_index(t,combined,old,.05)==5
    assert combined[1,6]==.24 and combined[5,6]==r[5,6]
    assert r[1,6]>.24


@pytest.mark.parametrize('field,index', [('t',3),('steps',2),('hits',(1,1)),('recoil',(2,3))])
def test_reject_changed_prefix_and_unexplained_forces(field,index):
    old=prior()
    new=prior()
    old[field][index]+=1
    with pytest.raises(ValueError):
        inherit_impulses(new['t'],new['steps'],new['hits'],new['recoil'],old,.04)


def test_old_racket_speed_stays_with_its_old_recoil_model():
    from supermimic.badminton.g1_ddp import contact_prefix
    old=prior()
    new=prior()
    old['hits'][1,-1]=9.
    old['hits'][5,-1]=13.
    new['hits'][1,-1]=10.
    new['hits'][5,-1]=15.
    a=contact_prefix(new['t'],new['hits'],old,.04,'A','A')
    assert a[1,-1]==9. and a[5,-1]==15. and new['hits'][1,-1]==10.
    with pytest.raises(ValueError):
        contact_prefix(new['t'],new['hits'],old,.04,'A','B')
    old['hits'][1,4]=.5
    with pytest.raises(ValueError):
        contact_prefix(new['t'],new['hits'],old,.04,'A','A')
