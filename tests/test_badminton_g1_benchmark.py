import numpy as np
import pytest


def test_leave_diagnosis_uses_outcome_and_respects_stance_and_recovery():
    from supermimic.badminton.g1_benchmark import why_leave
    from supermimic.badminton.video_pair import Air
    state=[3.,0.,1.65,-10.,0.,7.]
    pos=Air(0.,np.array(state[:3]),np.array(state[3:])).state(.97)[:3]
    assert pos[0]<0.
    miss=dict(side=0,state=state,observed=0.,decision='leave')
    other=pos+np.array([0.,1.,0.])
    own=dict(point=pos,lead=40,home=[-3.,.2])
    elsewhere=dict(point=other,lead=40,home=[-1.,.4])
    def run(first=own,ready=0,stance=own['home']):
        return why_leave(miss,[first,elsewhere],stance,ready,.06)
    with pytest.raises(ValueError):
        run()
    assert run(ready=95)['reason']=='recovery'
    assert run(stance=elsewhere['home'])['reason']=='stance'
    assert run(ready=95,stance=elsewhere['home'])['reason']=='stance_and_recovery'
    assert run(first=dict(own,lead=123))['reason']=='lead'
    assert run(first=dict(own,point=other))['reason']=='uncovered'


def test_series_does_not_turn_incomplete_points_into_decided_wins():
    from supermimic.badminton.g1_benchmark import aggregate
    def row(i,n,who,end):
        return dict(trial='p%03d'%i,seed=40+i,hits=n,cross=n-1,winner=who,fault=end,
                    seconds=n*1.3,reason=end,post_fall=False,wall_s=n*10.,jump_smashes=0,
                    alternatives=1,requests=n)
    data=[row(0,3,0,'ground'),row(1,11,1,'fall'),row(2,52,None,'end')]
    a=aggregate(data)
    assert a['attempted']==3 and a['decided']==2 and a['capped']==1
    assert a['wins']==[1,1] and a['falls']==1 and a['contacts']==66 and a['crossings']==63
    assert a['decided_mean']==7. and a['decided_max']==11
    assert a['all_median']==11 and a['all_max']==52 and a['alternatives']==3
    assert aggregate(data[-1:])['decided_mean'] is None
    with pytest.raises(ValueError):
        aggregate(data+[dict(data[-1],trial='repeated')])
    with pytest.raises(ValueError):
        aggregate([dict(data[-1],winner=0)])


def test_strict_jump_smash_requires_airtime_both_feet_and_downward_speed():
    from supermimic.badminton.g1_benchmark import jump_smash
    h=dict(point=[-4.,1.,1.9],outgoing=[40.,4.,-2.])
    j=dict(both_feet_airborne=True,flight_s=.38,left_m=.14,right_m=.12)
    assert jump_smash(h,j)
    for changes in (dict(both_feet_airborne=False),dict(flight_s=.04),dict(left_m=.003)):
        assert not jump_smash(h,dict(j,**changes))
    for v in ([60.,1.,.02],[19.,0.,-6.]):
        assert not jump_smash(dict(h,outgoing=v),j)


def test_why_leave_uses_skill_specific_overlap_to_measure_remaining_recovery():
    from supermimic.badminton.g1_benchmark import why_leave
    from supermimic.badminton.video_pair import Air
    state=np.array([3.,0.,1.65,-10.,0.,7.])
    pos=Air(0.,state[:3],state[3:]).state(.97)[:3]
    miss=dict(side=0,state=state,observed=0.,decision='leave')
    skills=[dict(point=pos+[0.,1.,0.],lead=40,home=[-3.,.1]),dict(point=pos,lead=40,home=[-3.,.1])]
    def result(savings):
        return why_leave(miss,skills,[-3.,.1],83,.055,savings)
    row=result([31,12])
    assert row['reason']=='recovery' and row['busy_s']==.71
    assert row['required_earlier_s']==pytest.approx(.14)
    with pytest.raises(ValueError,match='playable'):
        result([0,30])
    with pytest.raises(ValueError):
        result([0,-1])


def test_unplanned_collision_after_leave_does_not_steal_next_shot_request():
    from supermimic.badminton.g1_benchmark import attribution
    info=dict(decisions=[dict(observed=0.,side=1,decision='front',opportunity=1.2),
                         dict(observed=1.21,side=0,decision='leave'),
                         dict(observed=2.22,side=1,decision='jump',opportunity=3.4)],
              requests=[dict(who=1,option=0),dict(who=1,option=2)],
              aim=[dict(first=103,last=120,side=1),dict(first=323,last=340,side=1)],
              hits=[dict(time=1.19992,side=1),dict(time=2.21,side=0),dict(time=3.401,side=1)])
    assert attribution(info)==[('front',0),('leave',None),('jump',1)]
    info['hits'][2]['time']=3.14
    assert attribution(info)[-1]==('jump',None)
    info['requests'][0]['who']=0
    with pytest.raises(ValueError,match='request'):
        attribution(info)

def test_diagnosis_reserves_the_selected_variant_recovery_not_the_base(monkeypatch):
    from supermimic.badminton import g1_benchmark as bm
    def skill(name):
        return dict(home=[-3.65,-.48],follow=86 if name=='/v/slide_left' else 57)
    monkeypatch.setattr(bm,'skill',skill)
    monkeypatch.setattr(bm,'why_leave',lambda miss,docs,stance,free,reach,savings:
                        (free,len(docs),np.shape(savings)))
    monkeypatch.setattr(bm,'switches',lambda paths,*args:np.zeros((len(paths)+1,len(paths))))
    info=dict(point=dict(fault='ground',winner=1,last=1),hits=[{}],
              decisions=[dict(side=0,opportunity=1.12,decision='slide_left'),
                         dict(side=0,observed=1.9,decision='leave')],
              config=dict(near=['/v/wing_left'],lead=17,overlap=42,reach=.24,variants=['/v/slide']))
    assert bm.diagnosis(info)==(198,1,(1,))
    assert info['config']['near']==['/v/wing_left']
