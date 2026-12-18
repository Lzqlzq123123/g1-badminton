import copy
import pytest
import numpy as np


def sample(n=0,server=1,before=(0,0),winner=0):
    h=[dict(side=server,time=.151,point=[1.,1.,1.],incoming=[0.,0.,-1.4],
            outgoing=[-5.,0.,2.])]
    feet=[dict(without_both_feet=0,frames=39,max_foot_shift_m=.0015,min_margin_m=.025)]*2
    ball=[-3.6,3.,.013]
    service=dict(server=server,score=before[server],valid=True,feet=feet,fault=None,
                 release=[0.,1.,1.2,0.,0.,0.])
    point=dict(opening_receiver=1-server,last=server,winner=winner,fault='ground',
               final_position=ball,during_falls=None,post_falls=[False,False])
    config=dict(first=1-server,seed=70000+n,service_score=before[server])
    run=dict(mode='closed_loop_rally',assisted=False,config=config,point=point,service=service,
             contacts=1,net_crossings=1,duration=1.32,hits=h,fault='ground')
    check=dict(same_grid=True,max_ball_error=0.,max_motor_q_error=0.,recovery_error=0.,
               recovery=[dict(fell=False)]*2,service=copy.deepcopy(service),contacts=1,
               net_crossings=1,duration=1.32,fault='ground',final_position=ball,
               strokes=[dict(index=1,time=.151,side=server,position=h[0]['point'],
                outgoing_mps=np.linalg.norm(h[0]['outgoing']),push=dict(bilateral=False),
                jump=dict(left_m=.0,right_m=.0,flight_s=0.,both_feet_airborne=False))])
    after=list(before)
    after[winner]+=1
    row=dict(n=n,server=server,before=list(before),after=after,seed=70000+n,
             valid_serve=True,hits=1,cross=1,duration=1.32,**point)
    return run,check,row


def test_live_drop_is_a_serve_even_though_it_has_vertical_velocity():
    from supermimic.badminton.g1_broadcast import annotated
    run,check,row=sample()
    run['opening']=run['service']['release']
    assert annotated(run,check)['hits'][0]['category']=='Serve'
    assert 'category' not in run['hits'][0]


def test_score_and_service_are_derived_from_audited_play():
    from supermimic.badminton.g1_scorecard import check_point
    run,check,row=sample()
    entry=check_point(run,check,row,0,(0,0),1,7)
    assert entry['after']==[1,0] and not entry['finished']
    assert entry['feet']['min_margin_m']==pytest.approx(.025)
    for change in [dict(n=1),dict(server=0),dict(before=[0,1]),dict(winner=1),
                   dict(after=[1,1]),dict(valid_serve=False),dict(seed=3)]:
        with pytest.raises(ValueError):
            check_point(run,check,dict(row,**change),0,(0,0),1,7)
    for change in [dict(final_position=[-3.,0.,.013]),dict(fault='net'),
                   dict(service=dict(check['service'],valid=False)),dict(recovery_error=.1)]:
        with pytest.raises(ValueError):
            check_point(run,dict(check,**change),row,0,(0,0),1,7)
    run['point']['winner']=1
    with pytest.raises(ValueError):
        check_point(run,check,dict(row,winner=1,after=[0,1]),0,(0,0),1,7)


def test_no_point_awarded_for_a_time_limit():
    from supermimic.badminton.g1_scorecard import check_point
    run,check,row=sample()
    for d in (run,check,run['point'],row):
        d.update(fault='end')
    run['point']['winner']=None
    row.update(winner=None,after=[0,0])
    entry=check_point(run,check,row,0,(0,0),1,7)
    assert entry['winner'] is None and entry['after']==[0,0]
    assert not entry['finished']
    with pytest.raises(ValueError):
        check_point(run,check,dict(row,after=[1,0]),0,(0,0),1,7)


def test_service_fault_precedes_normal_landing():
    from supermimic.badminton.g1_scorecard import check_point
    run,check,row=sample(40,1,(20,20))
    for data in (run,check):
        data['service'].update(valid=False,fault='diagonal')
        data['final_position']=[-4.6,1.,.013]
    row.update(valid_serve=False)
    for d in (run['point'],row):
        d.update(fault='service_diagonal',final_position=run['final_position'])
    entry=check_point(run,check,row,40,(20,20),1,7)
    assert entry['after']==[21,20] and not entry['finished']
    assert entry['fault']=='service_diagonal'

def test_a_full_movie_uses_every_point_and_marks_freezes():
    from supermimic.badminton.g1_scorefilm import layout,point_label
    a=sample()[2]
    b=dict(sample(1,0,(1,0),1)[2],duration=2.,fault='net')
    card=dict(points=[a,b],completed=True,winner=1)
    grid=layout(card,60,.85)
    assert [v['start'] for v in grid]==[0,80+51]
    assert [v['decided'] for v in grid]==[80,80+51+120]
    assert grid[-1]['end']==302
    assert point_label(b,False).endswith('红方得分')
    assert '触网' in point_label(b,False)
    assert '未决' in point_label(dict(b,winner=None,fault='end'),False)
    with pytest.raises(ValueError):
        layout(dict(card,points=[a,dict(b,n=2)]),60,.85)
    with pytest.raises(ValueError):
        layout(dict(card,points=[a,dict(b,before=[0,1])]),60,.85)
