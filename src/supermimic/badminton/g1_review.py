"""Build an offline, video-synchronized inspection page for audited trials."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np


def contacts(info,audit,*,classified=False):
    from .court_film import SHOTS
    if not audit['same_grid'] or audit['max_motor_q_error']!=0 or audit['max_ball_error']!=0:
        raise ValueError('Motor and shuttle replay must match exactly')
    if info['mode']=='closed_loop_rally' and not classified:
        from .g1_exchange import label_contacts
        label_contacts(info,audit['strokes'])
    rows=[]
    for i,(h,s) in enumerate(zip(info['hits'],audit['strokes'],strict=True)):
        if abs(h['time']-s['time'])>.0005 or h['side']!=s['side']:
            raise ValueError('Unmatched hit')
        side=h['side']
        j=s['jump']
        p=h['point']
        t=h['time']
        limit=info['hits'][i+1]['time'] if i+1<len(info['hits']) else np.inf
        crossing=next((a for a in info['nets'] if t<a['time']<limit),None)
        gap=None
        if crossing:
            _,y,z=crossing['point']
            gap=z-.013-1.524-.026*(y/3.05)**2
        rows.append(dict(number=i+1,time=round(t,6),side=side,
            hand='左' if info['handedness'][side]=='left' else '右',
            shot=SHOTS.get(h['category'],'回球'),
            speed=round(float(np.linalg.norm(h['outgoing']))*3.6,2),
            incoming=round(float(np.linalg.norm(h['incoming']))*3.6,2),
            face_speed=round(float(np.linalg.norm(h['face'])),3),
            normal_x=round(h['normal'][0],5),normal_y=round(h['normal'][1],5),
            normal_z=round(h['normal'][2],5),offset=round(h['offset'],4),
            x=round(p[0],4),y=round(p[1],4),height=round(p[2],4),
            vertical_speed=round(h['outgoing'][2],4),airborne=j['both_feet_airborne'],
            left_m=round(j['left_m'],4),right_m=round(j['right_m'],4),
            air_s=round(j['flight_s'],4),peak=round(j['peak_low_foot_m'],4),
            net_m=None if gap is None else round(gap,4)))
    return rows


def measured_rows(info,audit):
    """Share impact classification with the film while retaining source tags."""
    from .court_film import SHOTS
    from .g1_broadcast import annotated
    rows=contacts(annotated(info,audit),audit,classified=True)
    if info['mode']=='actuated_guided':
        for row,expected in zip(rows,info['hits'],strict=True):
            row['reference_shot']=SHOTS.get(expected['category'],'未标注')
    return rows


def takeoffs(rows,audit,samples):
    from .g1_audit import propulsion
    steps=[[samples[f't_{i}'],samples[f'load_{i}']] for i in range(2)]
    return [dict(r,**propulsion(*steps[r['side']],s['jump']))
            for r,s in zip(rows,audit['strokes'],strict=True)]


def footwork(rows,samples):
    """Receiver motion from the last contact to this one, on the native audit grid."""
    series=[]
    for side in range(2):
        t,q,v,feet=[samples[f'{k}_{side}'] for k in ('t','q','v','feet')]
        if len(t)<2 or not np.all(np.diff(t)>0.):
            raise ValueError('Invalid motor observation clock')
        w,x,y,z=q[:,3:7].T
        yaw=np.unwrap(np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z)))
        path=np.r_[0.,np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).cumsum()]
        width=np.linalg.norm(feet[:,0,:2]-feet[:,1,:2],axis=1)
        series.append((t,path,np.linalg.norm(v[:,:2],axis=1),width,np.degrees(yaw)))
    start=0.
    result=[]
    for r in rows:
        t,path,speed,width,yaw=series[r['side']]
        end=r['time']
        if end<=start or end>t[-1]+max(.005,t[-1]-t[-2]):
            raise ValueError('Contact outside motor observation clock')
        i=np.searchsorted(t,start-1.e-8)
        j=np.searchsorted(t,end+1.e-8,side='right')
        if i>=j:
            raise ValueError('No motor observations between contacts')
        dist=np.interp(end,t,path)-np.interp(start,t,path)
        result.append(dict(r,run_m=round(float(dist),4),
            run_peak_mps=round(float(speed[i:j].max()),4),
            stance_width_m=round(float(width[i:j].max()),4),
            heading_span_deg=round(float(np.ptp(yaw[i:j])),2)))
        start=end
    return result


def align_reference(rows,reference):
    """Join single-camera estimates only if they describe this exact trial."""
    result=[]
    for r,x in zip(rows,reference,strict=True):
        point=[float(x[k]) for k in 'xyz']
        if (int(x['number'])!=r['number'] or x['side']!=('near','far')[r['side']] or
                abs(float(x['time_s'])-r['time'])>1.e-6 or
                not np.allclose(point,[r['x'],r['y'],r['height']],rtol=0.,atol=.000051)):
            raise ValueError('Mismatched comparison data')
        z=float(x['reference_z'])
        result.append(dict(r,estimated_x_m=round(float(x['reference_x']),4),
            estimated_y_m=round(float(x['reference_y']),4),estimated_z_m=round(z,4),
            height_difference_m=round(point[2]-z,4),point_error_m=round(float(x['point_error_m']),4),
            frames=int(x['observed_frames']),shuttle_error_px=(
               round(float(x['median_shuttle_error_px']),2) if x['median_shuttle_error_px'] else None)))
    return result


def trajectory(data,times,hz=25):
    t=data['t']
    grid=np.unique(np.r_[np.arange(0.,t[-1],1./hz),times,t[-1]].round(6))
    pos=data['q'][:,:,:2].reshape(-1,4)
    a=np.column_stack([pos,data['ball'][:,:3]])
    return np.column_stack([grid,*[np.interp(grid,t,x).round(4) for x in a.T]]).tolist()


TRIALS=[
    ('pupilMix01',29,30,'合作对拉','跨区对拉','网络生成关节控制和平衡反馈，在线求解拍面。双方预留回位时间。'),
    ('aim48',15,16,'引导模仿','全场跑动','视频提供动作参考、击球时间和目标区域。球路由接触仿真产生。'),
    ('aim57e',13,14,'引导模仿','腾空扣杀','视频提供动作参考和时序。留意蓝色机器人上步、起跳、击球和落地。'),
    ('aim13t',19,20,'引导模仿','后场腾空','从空中的来球开始。蓝色机器人为右手持拍，分别完成跳杀和腾空平抽。'),
    ('pupilJump01',27,None,'合作对拉','后撤跳杀','网络控制动作。仅开放中场、后场两类接球区，回球根据当前球路决定。'),
    ('liveMove04',24,None,'合作对拉','上网步伐','前场移动测试。动作取自视频，经动力学求解后按来球启动。'),
    ('live05',23,None,'合作对拉','定区耐力','双方站在中场，通过改变回球间隔和小幅位置偏差测试连续性。'),
    ('liveMix06',28,None,'失误样本','跨区失误','最后一次扣杀触网。画面结束后的恢复检查记录了右侧机器人摔倒。'),
]
FAULT={'end':'到达时限','net':'触网','ground':'落地','fall':'失衡','double_hit':'连击'}


def video(folder,number):
    files=sorted(folder.glob(f'{number:02d}_*.mp4'))
    if len(files)!=1:
        raise ValueError(f'Need exactly one video numbered {number}')
    return files[0]


def camera_views(clip, number, duration):
    """Only offer angles on exactly the same decoded frame clock as the main clip."""
    def clock(path):
        result=json.loads(subprocess.check_output([
            'ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=duration,nb_frames,avg_frame_rate','-of','json',str(path)]))
        stream,=result['streams']
        seconds=float(stream['duration'])
        if not np.isfinite(seconds) or abs(seconds-duration)>.025:
            raise ValueError(f'{path} is not the original speed sequence')
        return int(stream['nb_frames']),stream['avg_frame_rate']
    main=clock(clip)
    views={}
    for side in ('蓝方','红方'):
        alt=clip.parent/'机位'/f'{number:02d}_{side}.mp4'
        if alt.exists():
            if clock(alt)!=main:
                raise ValueError(f'{alt} has a different frame count or frame rate')
            views[side]=alt.relative_to(clip.parent).as_posix()
    return views


def speed_trace(t,positions,reference=()):
    """Horizontal hip speeds over 240 ms, with blanks for incomplete camera tracks."""
    from .g1_running import TICKS
    from .g1_similarity import sample
    if (positions.ndim!=3 or positions.shape[1]!=2 or positions.shape[2]<2
            or not np.isfinite(positions[:,:,:2]).all() or not np.isfinite(t).all()
            or not len(t) or abs(t[0])>1.e-8):
        raise ValueError('Invalid two-player hip trajectories')
    grid=np.arange(int(np.floor(t[-1]*25.+1.e-8))+1)/25.
    xy=sample(t,positions[:,:,:2],grid)
    speed=np.linalg.norm(xy[TICKS:]-xy[:-TICKS],axis=2)*(25./TICKS)
    table=[[round(float(grid[k]+TICKS/50.),4),*row,None,None,None,None]
           for k,row in enumerate(speed.round(4).tolist())]
    for window in reference:
        side=int(window['side'])
        start,end,actual,target,along=(float(window[key]) for key in
                    ('start_s','end_s','robot_mps','ref_mps','along_mps'))
        if not np.isfinite([start,end,actual,target,along]).all():
            raise ValueError('Invalid running comparison')
        k=round(start*25.)
        if (side not in (0,1) or not 0<=k<len(table) or abs(start-grid[k])>1.e-7
                or abs(end-grid[k+TICKS])>1.e-7 or table[k][3+side] is not None
                or abs(speed[k,side]-actual)>1.e-5 or target<0. or abs(along)>actual+1.e-6):
            raise ValueError('Running comparison differs from the measured trajectory')
        table[k][3+side]=round(target,4)
        table[k][5+side]=round(along,4)
    return table


def robot_stats(t,q,rows,robots):
    """Time-based activity on the whole recording and contact checks for each side."""
    from .g1_activity import motion
    table=[]
    for j,r in enumerate(robots):
        activity=motion(t,q[:,j],[h['time'] for h in rows if h['side']==j])
        worst=r.get('worst_self') or {}
        table.append(dict(path=round(r['path_m'],2),peak=round(r['horizontal_peak_mps'],2),
                          step=round(r['max_feet_separation_m'],2),
                          over=round(float(np.degrees(r['max_joint_excess_rad'])),2),
                          slip=round(r['loaded_slip_mps'],3),
                          fast=round(100*activity['fast_s']/float(t[-1]-t[0]),1),
                          run_ins=activity['run_ins'],contacts=activity['contacts'],
                          self_mm=round(1000*r['self_penetration_m'],1),
                          self_time=worst.get('time_s'),geoms=worst.get('geoms',[]),
                          floor_mm=round(1000*r['nonfoot_floor']['depth_m'],1)))
    return table


def load_trial(root,folder,name,number,detail,phase,title,note,measured=False):
    src=root/name
    info=json.loads((src/'metrics.json').read_text())
    audit=json.loads((root/(name+'_audit')/'metrics.json').read_text())
    rows=measured_rows(info,audit) if measured else contacts(info,audit)
    with np.load(root/(name+'_audit')/'samples.npz') as data:
        rows=takeoffs(footwork(rows,data),audit,data)
    wrist=root/(name+'_wrist.json')
    if wrist.is_file():
        from .g1_wrist import joined
        report=json.loads(wrist.read_text())
        if Path(report['source']).resolve()!=src.resolve():
            raise ValueError('Wrong wrist report')
        rows=joined(rows,report)
    comparison=root/(name+'_similarity')/'contacts.csv'
    if comparison.exists():
        with comparison.open(encoding='utf-8-sig',newline='') as f:
            rows=align_reference(rows,csv.DictReader(f))
    movement=root/(name+'_running')/'metrics.json'
    windows=[]
    if movement.exists():
        from .g1_running import join
        report=json.loads(movement.read_text())
        if report['trial']!=src.name or report['window_s']!=.24:
            raise ValueError('Wrong running comparison')
        rows=join(rows,report['shots'])
        with movement.with_name('windows.csv').open(encoding='utf-8-sig',newline='') as f:
            windows=list(csv.DictReader(f))
        if len(windows)!=report['combined']['windows']:
            raise ValueError('Incomplete running table')
    clip=video(folder,number)
    angles=camera_views(clip,number,info['duration'])
    if sum(r['net_m'] is not None for r in rows)!=info['net_crossings']:
        raise ValueError('Net count mismatch')
    with np.load(src/'pair.npz') as data:
        path=trajectory(data,[h['time'] for h in rows])
        running=speed_trace(data['t'],data['x'],windows)
        robots=robot_stats(data['t'],data['q'],rows,audit['robots'])
        landing=data['ball'][-1,:2].tolist() if info['fault']=='ground' else None
    csvfile=folder/'逐拍数据'/(name.replace('/','_')+'.csv')
    csvfile.parent.mkdir(exist_ok=True)
    with csvfile.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return dict(name=name,clip=clip.name,slow=video(folder,detail).name if detail else None,
                phase=phase,title=title,note=note,angles=angles,fault=FAULT.get(info['fault'],info['fault']),
                duration=info['duration'],cross=info['net_crossings'],rows=rows,path=path,
                robots=robots,landing=landing,running=running,csv=str(csvfile.relative_to(folder)),
                informed=info['mode']=='actuated_guided',measured=measured,
                distilled=bool(info.get('config',{}).get('pupils')),
                winner=info.get('point',{}).get('winner'))


def build(root,folder,extra=(),*,curated=False):
    trials=list(extra) if curated else [*extra,*TRIALS]
    if not trials:
        raise ValueError('A selection needs at least one verified trial')
    data=[load_trial(root,folder,*trial) for trial in trials]
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    source=Path(__file__).with_name('court_review.html').read_text()
    if source.count('/*MEASUREMENTS*/')!=1:
        raise ValueError('Expected one inline data slot')
    out=folder/'G1回合分析.html'
    link='<a href="G1计分对局.html">计分对局 ↗</a>' if (folder/'G1计分对局.html').is_file() else ''
    if (folder/'复核资料/复算说明.md').is_file():
        link+='<a href="复核资料/复算说明.md">复算说明 ↗</a>'
    source=source.replace('<!--GAME_REVIEW-->',link)
    temp=out.with_suffix('.tmp')
    temp.write_text(source.replace('/*MEASUREMENTS*/',payload))
    temp.replace(out)
    print(out,len(data),sum(len(c['rows']) for c in data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--extra',type=Path,help='Additional render metadata as a JSON list')
    p.add_argument('--curated',action='store_true',help='Include only the listed films')
    args=p.parse_args()
    build(args.root,args.folder,json.loads(args.extra.read_text()) if args.extra else (),
          curated=args.curated)
