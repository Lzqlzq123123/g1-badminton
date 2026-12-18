import numpy as np
import pytest


def test_horizontal_solve_preserves_a_fast_cruise_and_camera_orientation():
    from supermimic.badminton.motor_path import correct
    n=111
    p=np.arange(n)[:,None]*np.array([3.8,-1.1])[None,:]*.02
    sole=np.ones((n,2))*.24
    feet=np.zeros((n,2,2))
    np.testing.assert_allclose(correct(p,feet,sole,np.zeros(n)),0.,atol=1.e-10)
    noisy=p.copy()
    noisy[37:42,0]+=[.07,.16,.25,.13,.05]
    delta=correct(noisy,feet,sole,np.zeros(n))
    assert np.linalg.norm(noisy+delta-p,axis=1).max()<.07
    vel=np.gradient(p+delta+(noisy-p),axis=0)*50.
    assert np.min(vel[:,0])>3.2
    R=np.array([[.8,-.6],[.6,.8]])
    shift=[4.5,1.]
    transformed=correct(noisy@R+shift,feet@R+shift,sole,np.zeros(n))
    np.testing.assert_allclose(transformed,delta@R,atol=1.e-8)


def test_foot_support_reduces_drift_and_does_not_anchor_airborne_foot():
    from supermimic.badminton.motor_path import correct
    t=np.arange(180)*.02
    p=np.column_stack([.8*t,.03*np.cos(33.*t)])
    feet=np.zeros((len(p),2,2))
    feet[:,0,1]=p[:,1]
    sole=np.zeros((len(p),2))
    sole[:,1]=.21
    x=correct(p,feet,sole,np.zeros(len(p)))
    feet[:,1,0]=2.1*np.sin(15*t)
    y=correct(p,feet,sole,np.zeros(len(p)))
    np.testing.assert_allclose(x,y)
    assert np.std(np.diff((p+x)[:,1]))<.28*np.std(np.diff(p[:,1]))
    assert np.max(abs(x[:,0]))<1.e-9
    with pytest.raises(ValueError):
        correct(p,feet[:-1],sole,np.zeros(len(p)))
    with pytest.raises(ValueError):
        correct(p,feet,sole,np.full(len(p),np.nan))


def test_motion_only_copy_preserves_contact_clock_and_excludes_test(tmp_path):
    from supermimic.badminton.motor_path import export
    from supermimic.badminton.mimic_motor import build
    import json
    root=tmp_path/'raw'
    root.mkdir()
    meta=dict(index=1,single_hand='left',near='lin_dan',far='other',split='train',
              side='near',use='motion_only')
    (root/'point_001.json').write_text(json.dumps(meta))
    (root/'point_002.json').write_text(json.dumps(dict(meta,index=2,split='test')))
    m,d,_=build('left')
    x=np.tile(np.r_[d.qpos[:3],0.,0.,0.,d.qpos[7:]],(50,1))
    x[24,0]-=.19
    impact=np.zeros(50)
    impact[12]=1.
    np.savez(root/'point_001_near.npz',x=x,impact=impact)
    dest=tmp_path/'adjusted'
    report=export(root,dest)
    assert not (dest/'point_002.json').exists() and report['train']['poses']==50
    y=np.load(dest/'point_001_near.npz')
    np.testing.assert_array_equal(x[:,2:],y['x'][:,2:])
    np.testing.assert_array_equal(impact,y['impact'])
    assert y['x'][24,0]>x[24,0]+.12
    np.testing.assert_array_equal(np.load(root/'point_001_near.npz')['x'],x)
    assert (dest/'point_001.json').read_bytes()==(root/'point_001.json').read_bytes()
