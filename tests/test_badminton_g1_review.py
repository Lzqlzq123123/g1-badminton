import numpy as np
import pytest


def test_report_only_uses_audited_contacts_and_no_imaginary_final_landing():
    from supermimic.badminton.g1_review import contacts
    a=dict(time=.9,side=0,category='Drive',outgoing=[30.,0.,-2.],point=[-4.7,1.1,2.2],
           normal=[1.,0.,0.],face=[18.,1.,0.],incoming=[-2.,.2,-5.],offset=.5)
    info=dict(mode='actuated_guided',hits=[a],nets=[],handedness=['left','right'],fault='end')
    j=dict(both_feet_airborne=True,left_m=.1,right_m=.2,flight_s=.39,peak_low_foot_m=.22)
    audit=dict(same_grid=True,max_ball_error=0.,max_motor_q_error=0.,
               strokes=[dict(index=1,side=0,time=.9,jump=j)])
    row,=contacts(info,audit)
    assert row['net_m'] is None and row['shot']=='平抽球' and row['hand']=='左'
    assert row['air_s']==.39 and row['left_m']==.1
    assert row['face_speed']>18.
    audit['max_motor_q_error']=.0005
    with pytest.raises(ValueError):
        contacts(info,audit)


def test_frame_samples_preserve_all_actual_impact_positions_and_terminal_state():
    from supermimic.badminton.g1_review import trajectory
    t=np.arange(1201)*.001
    b=np.column_stack([np.sin(t),np.cos(t),1.8-t])
    q=np.zeros((len(t),2,36))
    s=np.array(trajectory(dict(q=q,t=t,ball=b),[.422,.843]))
    for f in (.422,.843,1.2):
        ix=np.argmin(abs(s[:,0]-f))
        np.testing.assert_allclose(s[ix,0],f,atol=1.e-5)
        np.testing.assert_allclose(s[ix,5:8],b[round(f*1000)],atol=.001)
    assert np.all(np.diff(s[:,0])>0.)

def test_footwork_statistics_are_per_receiver_since_last_hit_and_wrap_heading():
    from supermimic.badminton.g1_review import footwork
    t=np.arange(7)*.1
    q=np.zeros((7,36))
    q[:,0]=t*2.
    yaw=np.radians([176,179,181,184,186,194,199])
    q[:,3]=np.cos(yaw*.5)
    q[:,6]=np.sin(yaw*.5)
    q[2,3:7]*=-1.
    feet=np.zeros((7,2,3))
    feet[:,0,0]=[.21,.3,.42,.52,.65,.69,.9]
    feet[:,0,2]=1.
    v=np.zeros((7,35))
    v[:,0]=[.1,.8,1.,1.2,1.3,2.,3.]
    samples={}
    for j in (0,1):
        samples.update({f't_{j}':t,f'q_{j}':q,f'v_{j}':v*(j+1),f'feet_{j}':feet})
    src=[dict(number=1,time=.30,side=0),dict(number=2,time=.51,side=1)]
    a,b=footwork(src,samples)
    assert a['run_peak_mps']==pytest.approx(1.2)
    assert a['run_m']==pytest.approx(.6)
    assert b['run_peak_mps']==pytest.approx(4.)
    assert b['run_m']==pytest.approx(.42)
    assert b['stance_width_m']==pytest.approx(.69)
    assert a['heading_span_deg']==pytest.approx(8.)
    assert 'run_m' not in src[0]


def test_image_reference_must_match_actual_contact_time_side_and_position():
    from supermimic.badminton.g1_review import align_reference
    track=[dict(number=1,side=0,time=.88,x=-3.2,y=1.,height=1.77)]
    src=dict(number='1',side='near',time_s='.880000173',x='-3.20001',y='1',z='1.77',
             reference_x='-3.4',reference_y='1.02',reference_z='2.08',
             point_error_m='.37',observed_frames='15',median_shuttle_error_px='12.9')
    result,=align_reference(track,[src])
    assert result['estimated_z_m']==2.08
    assert result['height_difference_m']==pytest.approx(-.31)
    assert result['shuttle_error_px']==pytest.approx(12.9)
    assert result['point_error_m']==pytest.approx(.37)
    for change in (dict(side='far'),dict(time_s='.91'),dict(z='2.2')):
        with pytest.raises(ValueError):
            align_reference(track,[dict(src,**change)])
    with pytest.raises(ValueError):
        align_reference(track,[])

def test_verified_review_keeps_reference_separate_from_observed_shot():
    from supermimic.badminton.g1_review import measured_rows
    h=dict(time=.9,side=0,category='Net Kill',outgoing=[40.,0.,-3.],point=[-1.8,1.1,2.2],
           normal=[1.,0.,0.],face=[20.,1.,0.],incoming=[-2.,.2,-5.],offset=.5)
    fields=dict(contacts=1,net_crossings=0,fault='ground',duration=1.3)
    info=dict(**fields,mode='actuated_guided',hits=[h],nets=[],handedness=['left','right'])
    j=dict(both_feet_airborne=True,left_m=.1,right_m=.2,flight_s=.39,peak_low_foot_m=.22)
    s=dict(index=1,side=0,time=.9,jump=j,position=h['point'],outgoing_mps=np.linalg.norm(h['outgoing']),
           push=dict(bilateral=True))
    audit=dict(**fields,same_grid=True,max_ball_error=0.,max_motor_q_error=0.,strokes=[s])
    row,=measured_rows(info,audit)
    assert row['reference_shot']=='网前扑球'
    assert row['shot']=='双脚跳杀'
    assert h['category']=='Net Kill'


def test_curated_review_has_no_unrelated_legacy_videos(tmp_path,monkeypatch):
    from supermimic.badminton import g1_review
    def one(root,folder,name):
        return dict(name=name,rows=[])
    monkeypatch.setattr(g1_review,'load_trial',one)
    g1_review.build(None,tmp_path,[('validation',)],curated=True)
    html=(tmp_path/'G1回合分析.html').read_text()
    assert '"name":"validation"' in html and 'pupilMix01' not in html
    with pytest.raises(ValueError):
        g1_review.build(None,tmp_path,[],curated=True)


def test_adding_views_rejects_even_one_frame_gap(tmp_path,monkeypatch):
    from supermimic.badminton import g1_review as g
    import json
    files=tmp_path/'机位'
    files.mkdir()
    wide=tmp_path/'04_全场.mp4'
    for name in ['04_蓝方.mp4','05_蓝方.mp4','04_红方.mp4']:
        (files/name).touch()
    wide.touch()
    frames={'04_红方.mp4':360}
    def ff(args):
        from pathlib import Path
        n=frames.get(Path(args[-1]).name,360)
        return json.dumps(dict(streams=[dict(duration=n/60,nb_frames=n,avg_frame_rate='60/1')]))
    monkeypatch.setattr(g.subprocess,'check_output',ff)
    assert g.camera_views(wide,4,6.)=={'蓝方':'机位/04_蓝方.mp4','红方':'机位/04_红方.mp4'}
    frames['04_红方.mp4']=359
    with pytest.raises(ValueError):
        g.camera_views(wide,4,6.)
    with pytest.raises(ValueError):
        g.camera_views(wide,2,4.)
    assert g.camera_views(wide,2,6.)=={}


def test_speed_trace_uses_horizontal_chord_and_gaps_for_missing_camera_windows():
    from supermimic.badminton.g1_review import speed_trace
    t=np.arange(0, .521, .01)
    pos=np.zeros((len(t),2,3))
    pos[:,0,0]=3.*t
    pos[:,1,1]=-2.*t
    pos[:,:,2]=10.*t[:,None]
    reference=[dict(side='0',start_s='0',end_s='.24',robot_mps='3',ref_mps='3.9',along_mps='2.5'),
               dict(side='0',start_s='.08',end_s='.32',robot_mps='3',ref_mps='4.1',along_mps='-2'),
               dict(side='1',start_s='.04',end_s='.28',robot_mps='2',ref_mps='2.4',along_mps='2')]
    table=speed_trace(t,pos,reference)
    assert table[0]==[.12,3.,2.,3.9,None,2.5,None]
    assert table[1]==[.16,3.,2.,None,2.4,None,2.]
    assert table[2]==[.2,3.,2.,4.1,None,-2.,None]
    assert table[-1]==[.4,3.,2.,None,None,None,None]
    assert speed_trace(t[:20],pos[:20])==[]
    assert speed_trace(t,pos)[0]==[.12,3.,2.,None,None,None,None]
    for row in [dict(start_s=.01,end_s=.25),dict(side='2'),dict(robot_mps=2.1),
                dict(ref_mps='nan'),dict(end_s=.27),dict(along_mps=3.2)]:
        with pytest.raises(ValueError):
            speed_trace(t,pos,[dict(reference[0],**row)])
    with pytest.raises(ValueError):
        speed_trace(t,pos,reference+reference[:1])


def test_review_controls_have_unique_ids_and_separate_running_and_shuttle_speeds():
    from html.parser import HTMLParser
    from pathlib import Path
    from supermimic.badminton import g1_review
    ids=[]
    class Controls(HTMLParser):
        def handle_starttag(self,tag,attrs):
            ids.extend(v for k,v in attrs if k=='id')
    Controls().feed(Path(g1_review.__file__).with_name('court_review.html').read_text())
    assert {'pace','paceChart','paceViews','refKey'}<=set(ids)
    assert len(ids)==len(set(ids))


def test_optional_game_review_link_exists_only_beside_the_index(tmp_path,monkeypatch):
    from supermimic.badminton import g1_review
    monkeypatch.setattr(g1_review,'load_trial',lambda *args:dict(rows=[]))
    review=tmp_path/'G1回合分析.html'
    page='G1计分对局.html'
    g1_review.build(tmp_path,tmp_path,[()],curated=True)
    assert page not in review.read_text()
    (tmp_path/page).touch()
    g1_review.build(tmp_path,tmp_path,[()],curated=True)
    assert review.read_text().count('href="'+page+'"')==1


def test_review_per_side_motion_and_audit_disclosure():
    from supermimic.badminton.g1_review import robot_stats
    t=np.arange(201)*.005
    q=np.zeros((len(t),2,36))
    q[:,:,3]=1.
    q[:,1,0]=2*t
    audit=dict(path_m=2.,horizontal_peak_mps=2.,max_feet_separation_m=.9,
               max_joint_excess_rad=.02,loaded_slip_mps=.05,
               self_penetration_m=.01678,worst_self=dict(time_s=.781,geoms=['hand','knee']),
               nonfoot_floor=dict(depth_m=.004))
    plain=dict(audit,worst_self=None,self_penetration_m=0.)
    rows=[dict(time=.15,side=1),dict(time=.55,side=0),dict(time=.8,side=1)]
    a,b=robot_stats(t,q,rows,[plain,audit])
    assert (a['contacts'],a['fast'],a['run_ins'])==(1,0,0)
    assert (b['contacts'],b['fast'],b['run_ins'])==(2,100.,1)
    assert b['self_mm']==16.8 and b['self_time']==.781 and b['floor_mm']==4.
    assert a['self_time'] is None and b['geoms']==['hand','knee']
