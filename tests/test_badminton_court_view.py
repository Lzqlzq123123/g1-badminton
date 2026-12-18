import numpy as np
import pytest


def test_camera_projects_metric_geometry_consistently():
    from supermimic.badminton.court_view import lens, project
    m=lens(np.array([0.,-10.,1.]),np.array([0.,0.,1.]),50.,16/9)
    pts=np.array([[0.,0.,1.],[2.,0.,1.],[0.,0.,2.]])
    px=project(m,pts,1600,900)
    np.testing.assert_allclose(px[0],[800,450],atol=1e-5)
    assert px[1,0]>px[0,0] and px[2,1]<px[0,1]
    np.testing.assert_allclose(px[1,0]-800,2*(450-px[2,1]))


def test_shuttle_trail_follows_measured_history_only():
    from supermimic.badminton.court_view import plume
    t=np.arange(100)/100.
    v=np.column_stack([np.arange(100),np.zeros((100,2))])
    a=plume(t,v,.56)
    v[57:]+=1000
    b=plume(t,v,.56)
    np.testing.assert_array_equal(a,b)
    assert a[-1,0]==56 and len(a)>2


def test_film_keeps_full_speed_and_measured_ball_within_view():
    from supermimic.badminton.court_film import timeline, Rig
    from supermimic.badminton.court_view import lens, project
    t=np.linspace(0.,4.26,853)
    ball=np.array([5.9*np.sin(t*4.),np.cos(t*4.),2.7+1.8*np.cos(t*4.)]).T
    x=np.zeros((len(t),2,35))
    x[:,0,0]=-3.-3.2*np.cos(t*2.)
    x[:,1,0]=3.+3.2*np.sin(t*2.)
    x[:,:,2]=.8
    rig=Rig(dict(t=t,ball=ball,x=x))
    stamps=timeline(t[-1],60)
    assert len(stamps)==256
    np.testing.assert_allclose(np.diff(stamps),1./60)
    for i in range(0,len(t),7):
        mat=lens(*rig.camera(t[i]),16/9)
        uv=project(mat,np.vstack([ball[i],x[i,:,:3]]),1,1)
        assert uv.min()>.05 and uv.max()<.95


def test_shuttle_does_not_turn_around_early_during_frame_interpolation():
    from supermimic.badminton.court_view import sample
    x=np.zeros((3,2,35))
    t=np.array([0.,.1,.2])
    b=np.zeros((3,6))
    b[:,3]=[-1.,5.,4.]
    q,ball=sample(dict(t=t,x=x,ball=b,arc=np.array([0,1,1])),.099)
    assert ball[3]<0.

def test_short_highlights_follow_the_second_points_jumps_and_never_freeze_the_end():
    from supermimic.badminton.court_film import highlight_segments
    info={'hits':[{'category':''} for _ in range(15)]}
    info['hits'][13]={'category':'Jump Smash','time':11.7545}
    parts=highlight_segments(info,12.628)
    assert all(0<=a<b<=12.628 and 0<r<=1. for a,b,r,_,_ in parts)
    assert any(a<11.42 and b>12.006 and cam=='jump' for a,b,r,cam,txt in parts)
    assert any(a<11.75<b and cam=='impact' for a,b,r,cam,txt in parts)

def test_metric_match_camera_preserves_pixel_geometry_across_the_court():
    from supermimic.badminton.court_view import calibrated_view,project
    from supermimic.badminton.video_flight import court_pixel
    p=np.array([[54.74,12.24,-3.,320.55],[0.,-6.21,-54.85,213.64],[0.,.0382,-.0094,1.]])
    pts=np.array([[-6.7,-3.05,0.],[6.7,3.05,.0],[0.,0.,1.524],[-2.62,.55,4.38]])
    eye,clip=calibrated_view(p)
    np.testing.assert_allclose(project(clip,pts,1920,1080)/3.,court_pixel(p,pts),atol=.00001)
    assert eye[0]<-20. and eye[2]>5.
    projected=pts@clip[:,:3].T+clip[:,3]
    assert (np.abs(projected[:,2]/projected[:,3])<1.).all()
    wall=clip@np.array([-18.,0.,6.,1.])
    assert wall[2]/wall[3]<-1.


def test_edit_distinguishes_the_two_airborne_strokes():
    from supermimic.badminton.court_film import highlight_segments
    hits=[dict(time=.1+i,category='Lift',side=i%2) for i in range(14)]
    hits[8].update(time=9.096,category='Jump Smash')
    hits[12].update(time=12.56,category='Drive')
    cuts=highlight_segments(dict(hits=hits,opening=[0.]*6),13.525)
    assert all(0.<=a<b<=13.525 for a,b,*_ in cuts)
    assert any(a<9.096<b and '跳杀' in label for a,b,_,_,label in cuts)
    assert any(a<12.56<b and '平抽' in label for a,b,_,_,label in cuts)
    assert not any(a<12.56<b and '跳杀' in label for a,b,_,_,label in cuts)


def test_closed_loop_highlights_use_measured_hits_even_when_count_matches_guided_example():
    from supermimic.badminton.court_film import highlight_segments
    hits=[dict(time=1.2+i,category='Lift',side=i%2) for i in range(28)]
    hits[2]['category']=hits[17]['category']='Jump Smash'
    hits[5]['category']='Net Shot'
    info=dict(hits=hits,mode='closed_loop_rally',handedness=['left','right'])
    cuts=highlight_segments(info,28.85)
    assert all(0.<=a<b<=28.85 for a,b,*_ in cuts)
    for i,hand in [(2,'左'),(17,'右')]:
        assert any(a<hits[i]['time']<b and c==f'follow{i%2}' and hand in title
                   for a,b,_,c,title in cuts)
    assert any(a<6.2<b and '网' in title for a,b,_,_,title in cuts)


def test_render_labels_reject_failed_physics_check_even_if_contacts_agree():
    import pytest
    from supermimic.badminton.court_film import apply_audit
    ok=dict(same_grid=True,max_ball_error=0.,max_motor_q_error=0.,strokes=[])
    info=dict(mode='closed_loop_rally',hits=[])
    apply_audit(info,ok)
    for change in [dict(same_grid=False),dict(max_ball_error=1.),dict(max_motor_q_error=.2)]:
        with pytest.raises(ValueError):
            apply_audit(info,{**ok,**change})
    with pytest.raises(ValueError):
        apply_audit(dict(hits=[]),ok)


def test_fast_rally_detail_marks_net_kills_without_calling_them_jumps():
    from supermimic.badminton.court_film import highlight_segments,SHOTS
    hits=[dict(time=t,side=i%2,category='Lift') for i,t in enumerate(
        [.23,1.35,2.,3.02,4.1,4.39,5.04,5.83,6.56,6.87,7.35,7.59])]
    hits[0]['category']='High Serve'
    hits[4]['category']='Smash(Full-length)'
    hits[8]['category']=hits[10]['category']='Net Kill'
    clips=highlight_segments({'hits':hits},7.995)
    assert all(0.<=a<b<=7.995 and '跳杀' not in label for a,b,r,cam,label in clips)
    assert any(a<4.1<b and cam=='impact' for a,b,r,cam,label in clips)
    assert '高远' in SHOTS['High Serve'] and '扑' in SHOTS['Net Kill']
    for t in (6.56,7.35):
        assert any(a<t<b and '扑' in label for a,b,r,cam,label in clips)


def test_ground_finish_shows_second_robot_jump_and_follows_the_whole_last_flight():
    from supermimic.badminton.court_film import highlight_segments,SHOTS
    labels=['Short Serve','Lift Return of Serve','Smash(Full-length)','Drop Shot Return of Smash',
            'Soft Net Shot','Lift','High Clear','Jump Smash','Lift Return of Smash',
            'Overhead Cross-court Net Shot','Drive','Drive']
    hits=[dict(time=t,category=c,side=i%2) for i,(t,c) in enumerate(zip(
        [.03,.825,1.935,2.33,3.19,4.03,5.52,6.828,7.26,8.24,8.83,9.17],labels))]
    clips=highlight_segments(dict(hits=hits,fault='ground'),10.25)
    assert set(labels)<=set(SHOTS)
    assert all(0.<=a<b<=10.25 for a,b,*_ in clips)
    assert any(a<6.4 and b>7.12 and cam=='follow1' and '跳杀' in label for a,b,r,cam,label in clips)
    assert any(a<6.828<b and cam=='impact' for a,b,r,cam,label in clips)
    assert clips[-1][1]==10.25 and clips[-1][0]<9.17

def test_short_points_have_clipped_jump_views_for_both_grips():
    from supermimic.badminton.court_film import highlight_segments
    for j in (0,1):
        shots=['Short Serve','Cross-court Net Return of Serve','Lift','Flat Clear','Jump Smash']
        if j:
            shots=['Lift Return of Serve','Drop Shot','Overhead Cross-court Net Shot','Lift','Jump Smash']
        hits=[dict(time=.13+i*.84,side=(i+j)%2,category=c) for i,c in enumerate(shots)]
        cuts=highlight_segments(dict(hits=hits,fault='ground'),4.1)
        assert all(0.<=a<b<=4.1 for a,b,*_ in cuts)
        assert any(cam==f'follow{j}' and a<hits[-1]['time']<b and r<=.4 for a,b,r,cam,_ in cuts)
        assert any(cam=='impact' and a<hits[-1]['time']<b for a,b,r,cam,_ in cuts)
        assert cuts[-1][1]==4.1


def test_thirteen_shot_guide_includes_clear_kill_and_jump_as_separate_segments():
    from supermimic.badminton.court_film import highlight_segments
    labels=['Net Shot','Lift','Drop Shot','Net Shot','Lift','Jump Smash',
            'Drive Return of Smash','Drop Shot','Lift','Net Kill','Lift','Flat Clear','High Clear']
    hits=[dict(time=.75+.7*i,side=i%2,category=c) for i,c in enumerate(labels)]
    cuts=highlight_segments(dict(hits=hits,fault='ground'),10.)
    for j in (5,9,12):
        assert any(a<hits[j]['time']<b for a,b,*_ in cuts)
    assert any('高远球' in label for *_,label in cuts)


def test_event_cuts_handle_midflight_opening_and_long_rallies_on_both_sides():
    from supermimic.badminton.court_film import highlight_segments
    for count in (10,14,35):
        shots=['Drive']*count
        shots[2 if count==10 else 0]='Jump Smash'
        shots[5]='Short Smash'
        shots[-3]='Soft Net Shot'
        shots[-1]='Net Kill'
        hits=[dict(time=.92+i*.7,side=i%2,category=c) for i,c in enumerate(shots)]
        end=hits[-1]['time']+.4
        cuts=highlight_segments(dict(hits=hits,handedness=['right','left']),end)
        assert all(0.<=a<b<=end for a,b,*_ in cuts)
        t=hits[shots.index('Jump Smash')]['time']
        assert any('右手' in message and view=='follow0' and a<t<b
                   for a,b,_,view,message in cuts)
        assert any(view=='impact' and a<t<b for a,b,_,view,_ in cuts)
        assert any('网前' in m for *_,m in cuts)
        assert any('扑球' in m for *_,m in cuts)
        assert cuts[-1][1]==end


def test_blended_close_shot_stays_smooth_and_follows_the_selected_side():
    from supermimic.badminton.court_film import Rig
    t=np.arange(101)/100
    x=np.zeros((101,2,3))
    x[:,0,0]=t-3
    x[:,1,0]=3-t
    x[:,:,2]=.73
    rig=Rig(dict(x=x,ball=np.zeros((101,3)),t=t))
    for i in range(2):
        eye,target,fov=rig.camera(.5,f'tracking{i}')
        assert 32<=fov<=36 and abs(target[0]-x[50,i,0])<.32
        assert 4<np.linalg.norm(eye-target)<6
        assert abs(rig.camera(.507,f'tracking{i}')[1][0]-target[0])==pytest.approx(.007,abs=.0002)
