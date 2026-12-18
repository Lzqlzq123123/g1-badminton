import numpy as np
import pytest


def sample(speed=2.,turn=0.,seconds=2.):
    t=np.linspace(0.,seconds,round(seconds/.004)+1)
    q=np.zeros((len(t),36))
    q[:,1]=speed*t
    q[:,3]=np.cos((3.+turn*t)/2)
    q[:,6]=np.sin((3.+turn*t)/2)
    return t,q


def test_continuous_motion_and_a_turn_are_measured_per_second():
    from supermimic.badminton.g1_activity import motion
    t,q=sample(2.5,1.5)
    row=motion(t,q,[1.,1.8])
    assert row['fast_s']==pytest.approx(2.)
    assert row['active_s']==pytest.approx(2.)
    assert row['peak_mps']==pytest.approx(2.5)
    assert row['travel_m']==pytest.approx(5.)
    assert row['turn_degrees']==pytest.approx(np.rad2deg(3.))
    assert row['run_ins']==2 and row['contacts']==2
    # Additional simulator output at collisions must not reweight the clock.
    u=np.sort(np.r_[t,.8741,.8742,.8745])
    noisy=motion(u,np.column_stack([np.interp(u,t,v) for v in q.T]),[1.,1.8])
    assert noisy==pytest.approx(row)


def test_shaking_and_a_quaternion_sign_change_do_not_count_as_running():
    from supermimic.badminton.g1_activity import motion
    t,q=sample(0.)
    q[:,0]=.03*np.cos(50*np.pi*t)
    q[24::2,3:7]*=-1.
    row=motion(t,q,[1.,1.8])
    assert row['fast_s']==row['active_s']==row['run_ins']==0
    assert row['turn_degrees']<1.e-6
    with pytest.raises(ValueError):
        motion(t[::-1],q,[])
    with pytest.raises(ValueError):
        motion(t,q,[2.1])


def test_run_in_counts_an_approach_before_contact_even_when_it_reverses():
    from supermimic.badminton.g1_activity import motion
    t,q=sample(0.)
    q[:,1]=np.maximum(0.,.74-abs(t-1.25)*2.7)
    row=motion(t,q,[.15,1.52,1.97])
    assert row['run_ins']==1 and row['contacts']==3


def test_paired_comparison_requires_exact_feeds_and_includes_short_points():
    from supermimic.badminton.g1_activity import paired
    def point(seed,time,hits,active):
        return dict(seed=seed,serve=[seed]*6,slot=1,receiver=0,seconds=time,
                    hits=hits,posts=0,falls=0,crossings=hits,timeout=0,
                    active_s=active,fast_s=active/2,run_ins=hits,
                    contacts=hits,turn_degrees=0.,travel_m=0.,peak_mps=2.)
    a=point(11,10.,9,2.)
    b=point(12,1.,0,0.)
    report=paired([a,b],[b,dict(a,active_s=4.)])
    assert report['points']==2
    assert report['first']['active_fraction']==pytest.approx(2./22.)
    assert report['deltas']['active_fraction']==pytest.approx(.05)
    assert report['first']['hits_per_point']==4.5
    assert report['deltas']['hits_per_point']==0.
    for other in [[a,a],[a],[b,dict(a,serve=[0]*6)],[b,dict(a,receiver=1)]]:
        with pytest.raises(ValueError):
            paired([a,b],other)


def test_game_journal_checks_server_and_excludes_void_play(tmp_path,monkeypatch):
    import json
    from supermimic.badminton import g1_activity as g
    rows=[dict(n=i,seed=100+i,server=1-i,hits=3,cross=3,
               valid_serve=not i,opening_receiver=i) for i in (0,1)]
    src=tmp_path/'points.jsonl'
    src.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def point(path):
        i=int(path.name[1:])
        return dict(seed=100+i,slot=0,hits=3,crossings=3,receiver=i,
                    valid_serve=not i,server=1-i)
    monkeypatch.setattr(g,'point',point)
    assert [r['seed'] for r in g.group(tmp_path)]==[100]
    rows[1]['server']=1
    src.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):
        g.group(tmp_path)


def test_invalid_batch_keeps_feed_checks(tmp_path,monkeypatch):
    from supermimic.badminton import g1_activity as g
    (tmp_path/'points.jsonl').write_text('{"n":0,"seed":100,"hits":1,"cross":1}\n')
    monkeypatch.setattr(g,'point',lambda _:dict(seed=100,slot=0,hits=1,crossings=1))
    with pytest.raises(ValueError):
        g.group(tmp_path)
