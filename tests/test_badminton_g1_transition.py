import numpy as np
import torch
import pytest


def test_compatibility_requires_nearby_reference_endpoints_and_unblocked_swings():
    from supermimic.badminton.g1_transition import overlap_table
    q=np.zeros((170,36))
    q[:,2]=.75
    q[:,3]=1.
    v=np.zeros((170,35))
    short=dict(q=q,v=v,hits=np.zeros((170,8)))
    short['hits'][31,0]=1.
    long=dict(short,hits=np.zeros((170,8)))
    long['hits'][100,0]=-1.
    other=dict(long,q=q.copy())
    other['q'][:,1]+=1.
    m=overlap_table([long,short,other],17,44)
    assert m.shape==(4,3) and m[0,0]==44 and 0<m[0,1]<=14
    assert m[0,2]==0 and np.max(m[-1])==0
    assert not overlap_table([long],17,0).any()
    with pytest.raises(ValueError):
        overlap_table([long],17,100)


def test_reference_blend_does_not_change_orientation_sign_or_boundary_velocities():
    from supermimic.badminton.g1_transition import blend
    t=31
    q=np.zeros((t,36));q[:,3]=1.
    v=np.zeros((t,35));u=np.zeros((t,29));k=np.zeros((t,29,70))
    a=(q,v,u,k)
    destination=q.copy()
    destination[:,0]=.06
    destination[:,3]=-1.
    destination[:,10]=.2
    b=(destination,v.copy(),u+1,k-3)
    x,s,c,h=blend(a,b)
    assert np.allclose(x[:,3],1.) and np.isfinite(x).all()
    np.testing.assert_allclose(x[[0,-1],0],[0.,.06])
    np.testing.assert_allclose(x[[0,-1],10],[0.,.2])
    assert .29<s[t//2,0]<.39 and .95<s[t//2,9]<1.30
    assert np.max(abs(s[[0,-1]]))<1e-8
    assert np.isclose(c[t//2].mean(),.5) and np.isclose(h[t//2].mean(),-1.5)
    assert not v.any() and q[:,0].max()==0. and not k.any()


def test_actual_reception_depends_on_each_pair_of_steps():
    from supermimic.badminton.g1_exchange import contact_grid
    from supermimic.badminton.video_flight import shoot
    from supermimic.badminton.g1_arcs import arcs
    origin=np.array([3.1,0.,1.4])
    end=np.array([-3.1,0.,1.05])
    state=np.r_[origin,shoot(end-origin,1.16,steps=60)]
    leads=[.89,.91]
    windows=[53,19]
    options=contact_grid(.0,state,np.tile(end,(2,1)),leads,windows,reach=.12)
    assert len(options)==1 and options[0][2]==1
    result=arcs(torch.tensor(np.stack([state]*2),dtype=torch.float32),torch.ones(2,dtype=torch.long),
                torch.tensor(np.array([[end,end],[origin,origin]]),dtype=torch.float32),
                torch.tensor([leads]*2),torch.tensor([[.53,.19],[.37,.53]]),.12)
    assert result[:,0].tolist()==[1.,-1.]


def test_approach_requires_velocity_compensation_even_if_root_positions_coincide():
    from supermimic.badminton.g1_transition import overlap_table
    q=np.zeros((191,36))
    q[:,2]=.75
    q[:,3]=1.
    v=np.zeros((len(q),35))
    hits=np.zeros((len(q),8))
    hits[100,0]=1.
    a=dict(q=q,v=v.copy(),hits=hits)
    b=dict(q=q,v=v.copy(),hits=hits)
    b['v'][7:,1]=1.12
    m=overlap_table([a,b],17,42,projection_limit=.17)
    assert m[0,0]==42 and 4<=m[0,1]<12
    assert overlap_table([a,b],17,42)[0,1]==42
    with pytest.raises(ValueError):
        overlap_table([a],17,42,projection_limit=-1.)
