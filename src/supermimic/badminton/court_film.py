"""Render measured G1 traces with a continuous main camera and timed impact sound."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from .court_view import Render, lens, norm, project, sample, shot_camera


def timeline(duration, fps, rate=1.):
    if min(duration,fps,rate)<=0.:
        raise ValueError('Duration, frame rate and speed must be positive')
    return np.arange(int(np.ceil(duration*fps/rate)))*(rate/fps)


class Rig:
    """Smooth dolly and zoom with room for two athletic robots and a clear."""
    def __init__(self,trace):
        self.t=t=np.arange(0.,trace['t'][-1]+.01,.01)
        def regular(a):
            return np.stack([np.interp(t,trace['t'],v) for v in a.T],1)
        q=np.stack([regular(trace['x'][:,i,:3]) for i in range(2)],axis=1)
        b=regular(trace['ball'][:,:3])
        def smooth(x,width):
            return gaussian_filter1d(x,width*100.,axis=0,mode='nearest')
        center=smooth(.78*q.mean(axis=1)[:,:2]+.22*b[:,:2],.72)
        self.target=np.column_stack([center[:,0]*.84,center[:,1]*.45,
                                      1.13+.29*smooth(np.maximum(0.,b[:,2]-1.4),.68)])
        self.eye=np.stack([1.47+.38*self.target[:,0],np.full(len(t),-13.49),
                           4.47+.33*self.target[:,2]],axis=-1)
        # Pin the framing envelope to real metric positions, not a canned pan.
        z=norm(self.eye-self.target)
        u=norm(np.cross([0.,0.,1.],z))
        v=np.cross(z,u)
        points=np.concatenate([q+[.79,0.,1.41],q+[-.79,0.,1.41],
                               q+[.8,0.,-.92],q+[-.8,0.,-.92],b[:,None]],axis=1)
        rel=points-self.eye[:,None]
        def dot(vec):
            return np.sum(vec[:,None]*rel,axis=-1)
        d=np.maximum(.1,-dot(z))
        need=np.maximum(abs(dot(u))*(9./16.)/.914,abs(dot(v))/.755)/d
        req=2.*np.degrees(np.arctan(np.max(need,axis=1)))
        lower=24.7
        self.fov=np.maximum(req,smooth(maximum_filter1d(np.maximum(lower,req),161),.52))
        self.focus=smooth(q,.18)
        self.focus[:,:,2]=.986+.63*(self.focus[:,:,2]-.73)

    def camera(self,t,view='auto'):
        i=min(max(int(round(t*100.)),0),len(self.t)-1)
        if view in ('auto','tracking0','tracking1'):
            # Sub-grid interpolation avoids small velocity discontinuities at 60 fps.
            i=max(0,min(int(t*100.),len(self.t)-2))
            w=np.clip(t*100.-i,0.,1.)
            if view!='auto':
                j=int(view[-1])
                direction=1-2*j
                target=(1.-w)*self.focus[i,j]+w*self.focus[i+1,j]
                target+=np.array([.18*direction,0.,.13])
                return target+np.array([2.77*direction,-4.34,.49]),target,34.
            return tuple(a[i]+w*(a[i+1]-a[i]) for a in (self.eye,self.target,self.fov))
        if view.startswith('follow'):
            j=int(view[-1])
            target=self.focus[i,j].copy()
            target[0]+=.18*(1-2*j)
            target[2]+=.12
            return target+np.array([(1-2*j)*2.77,-4.34,.49]),target,31.
        return shot_camera(self.focus[i],view)


SHOTS = {
    'Serve':'发球', 'Bilateral Smash':'双脚跳杀',
    'Drive':'平抽球', 'Flat Clear':'平高球', 'Long Serve':'发高远球',
    'High Serve':'发高远球', 'Net Kill':'网前扑球',
    'Drop Shot Return of Serve':'接发放网', 'Drive Return of Smash':'接杀平抽',
    'Short Serve':'发网前球', 'Lift Return of Serve':'接发挑球', 'Drop Shot':'吊球',
    'Net Shot':'放网', 'Soft Net Shot':'搓网', 'Underhead Cross-court Net Shot':'网前勾对角',
    'Lift':'挑球', 'High Clear':'高远球', 'Short Smash':'点杀',
    'Overhead Cross-court Net Shot':'网前勾对角', 'Lift Return of Smash':'接杀挑后场',
    'Smash(Full-length)':'大力扣杀', 'Drop Shot Return of Smash':'接杀挡网',
    'Jump Smash':'腾空扣杀', 'Defensive Lift':'防守挑球','unlabelled attempt':'回球触网'
}
ICE=(238,247,255)
SLATE=(159,187,211)
ACCENT=[(37,222,251),(255,110,64)]
PANEL=(5,19,33,216)
LIME=(228,255,115)


@lru_cache(maxsize=64)
def font(size,style):
    if style=='digits':
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',size)
    file='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if style=='bold' else 'Regular')+'.ttc'
    return ImageFont.truetype(file,size,index=2)


class Overlay:
    def __init__(self,w,h,trace,info,mode='guided',motion=None):
        self.w,self.h=w,h
        self.s=w/1920.
        self.trace=trace
        self.hits=info.get('hits',[])
        self.in_flight='opening' in info and 'service' not in info
        self.times=np.array([e['time'] for e in self.hits])
        self.mode=mode
        self.motion=motion
        self.hands=info.get('handedness',[])

    def shuttle(self,im,mat,t,b):
        if self.mode=='motor':
            return
        grid=self.trace['t']
        k=np.searchsorted(grid,t,side='right')
        j=np.searchsorted(grid,t-.072)
        tail=np.vstack([self.trace['ball'][j:k,:3],b[:3]])
        hidden=np.flatnonzero(tail@mat[3,:3]+mat[3,3]<.1)
        if len(hidden):
            tail=tail[hidden[-1]+1:]
        if not len(tail):
            return
        path=project(mat,tail,self.w,self.h)
        s=self.s
        p=path[-1]
        if np.any(p<0) or p[0]>self.w or p[1]>self.h:
            return
        # Local supersampling keeps a faint high-speed trace visible without
        # obscuring the hand, net cord, or the precise centre of contact.
        origin=np.maximum(0,np.floor(path.min(axis=0)-16.*s)).astype(int)
        hi=np.minimum([self.w,self.h],np.ceil(path.max(axis=0)+16.*s)).astype(int)
        size=tuple(hi-origin)
        scale=3
        layer=Image.new('RGBA',tuple((hi-origin)*scale))
        draw=ImageDraw.Draw(layer)
        px=(path-origin)*scale
        x,y=px[-1]
        for a,c,w in zip(px,px[1:],np.linspace(.0,1.,len(path)-1)):
            draw.line([tuple(a),tuple(c)],fill=(*LIME,int(165*w)),width=max(1,round((.7+2.9*w)*s*scale)))
        def dot(r,color):
            r=r*s*scale
            draw.ellipse((x-r,y-r,x+r,y+r),fill=color)
        dot(11,(*LIME,23))
        dot(7.5,(*LIME,60))
        dot(5.1,(219,255,107,237))
        dot(3.2,(255,255,243,255))
        layer=layer.resize(size,Image.Resampling.LANCZOS)
        im.paste(layer,tuple(origin),layer)

    def apply(self,frame,mat,t,b,rate=1.,caption='',*,score=None,decided=False):
        im=Image.fromarray(frame)
        self.shuttle(im,mat,t,b)
        s=self.s
        draw=ImageDraw.Draw(im,'RGBA')
        def pos(*v):
            return tuple(round(a*s) for a in v)
        def text(x,y,msg,size,color=ICE,style='bold',anchor='lm'):
            draw.text(pos(x,y),msg,fill=color,font=font(max(7,round(size*s)),style),anchor=anchor,
                      stroke_width=0)
        def rect(x,y,dx,dy,col,radius=0):
            draw.rounded_rectangle(pos(x,y,x+dx,y+dy),radius=round(radius*s),fill=col)
        def slash(x,y,col):
            draw.polygon([pos(x,y+24),pos(x+10,y+24),pos(x+22,y),pos(x+12,y)],fill=col)
        label={'guided':'视频引导模仿','motor':'全身电机实测  ·  无球','physical':'电机控制  ·  碰撞仿真'}[self.mode]
        if self.motion:
            # Keep both readouts outside the central court. Values come from
            # the independently stepped simulator, never from source labels.
            for side,x in enumerate((53,1641)):
                v,z=self.motion.at(t,side)
                hand='左手' if self.hands[side]=='left' else '右手'
                color=ACCENT[side]
                rect(x,409,226,244,(5,19,33,189),12)
                rect(x+20,431,7,26,color,3)
                text(x+42,443,('蓝方','红方')[side],24,color)
                text(x+202,443,hand,21,ICE,'bold','rm')
                rect(x+21,470,184,1,(96,132,153,157))
                text(x+21,497,'水平速度',19,SLATE,'regular')
                text(x+20,539,f'{v:.2f}',38,ICE,'digits')
                text(x+204,544,'m/s',20,SLATE,'regular','rm')
                text(x+21,581,'双脚离地',19,SLATE,'regular')
                text(x+20,618,f'{z*100:.0f}',33,LIME if z>.01 else ICE,'digits')
                text(x+204,621,'cm',20,SLATE,'regular','rm')
        rect(53,40,436,68,PANEL,9)
        slash(77,62,ACCENT[0])
        slash(93,62,ACCENT[1])
        text(135,72,'G1',34)
        rect(202,57,2,34,(67,94,118))
        text(231,72,label,25,ICE)
        if score is not None:
            current=score['after' if decided else 'before']
            rect(53,120,270,158,PANEL,10)
            text(76,147,f"第 {score['n']+1:02d} 回合",23,ICE)
            text(300,147,'21 分制',19,SLATE,'regular','rm')
            rect(76,172,224,1,(96,132,153,157))
            for side,cy in enumerate((201,246)):
                text(76,cy,('蓝方','红方')[side],26,ACCENT[side])
                if decided and score['winner']==side:
                    text(157,cy,'+1',24,LIME,'digits')
                elif not decided and score['server']==side:
                    text(157,cy,'发球',20,LIME)
                text(299,cy,str(current[side]),33,ICE,'digits','rm')
        speed='定格' if decided else ('原速  1×' if rate==1. else f'慢放  {rate:g}×')
        rect(1573,40,294,68,PANEL,9)
        text(1596,72,speed,23,LIME)
        text(1843,75,f'{t:05.2f} s',25,ICE,'digits','rm')
        j=int(np.searchsorted(self.times,t,side='right'))
        if self.mode!='motor':
            e=self.hits[j-1] if j else None
            txt=SHOTS.get(e['category'],'回球') if e else ('接来球' if self.in_flight else '准备发球')
            velocity=np.linalg.norm(e['outgoing'])*3.6 if j else 0.
            col=ACCENT[e['side']] if j else SLATE
            rect(53,934,486,94,PANEL,9)
            rect(54,945,6,72,col,3)
            text(81,981,f'{j:02d}',44,col,'digits')
            text(155,978,txt,31)
            rect(333,952,2,58,(61,90,111))
            text(360,960,'仿真出球速度',17,SLATE,'regular')
            text(357,997,f'{velocity:3.0f}',29,ICE,'digits')
            text(422,998,'km/h',20,SLATE,'regular')
        if caption:
            rect(1867-420,956,420,72,PANEL,9)
            text(1839,989,caption,25,ICE,'bold','rm')
        rect(54,1045,1812,3,(180,214,231,76))
        rect(54,1045,1812*t/self.trace['t'][-1],3,(203,238,244,204))
        return im


def soundtrack(info,pieces,total_s,sample_rate=48000):
    """Synthesize string transients and room reflections from actual contacts."""
    rng=np.random.default_rng(261216)
    audio=np.zeros((round(sample_rate*total_s),2),float)
    def noise(size,lo,hi):
        wav=sosfilt(butter(2,(lo,hi),fs=sample_rate,btype='bandpass',output='sos'),rng.normal(size=size))
        return wav/max(1.e-8,wav.std())
    for ch in range(2):
        audio[:,ch]+=.0024*noise(len(audio),85.,850.)
    def add(t,signal,gain,pan):
        a=round(t*sample_rate)
        if a<0 or a>=len(audio):
            return
        b=min(len(audio),a+len(signal))
        audio[a:b]+=signal[:b-a,None]*gain*np.sqrt(np.array([1.-pan,1.+pan]))
    for start,end,rate,offset in pieces:
        for e in info.get('hits',[]):
            if not start<=e['time']<end:
                continue
            t=offset+(e['time']-start)/rate
            approach=e.get('approach')
            if approach is None:
                approach=np.subtract(e['face'],e['incoming'])@e['normal']
            power=np.clip(approach/37.,0.,1.2)
            n=int(sample_rate*.38)
            a=np.arange(n)/sample_rate
            phase=2.*np.pi*a*(.72+.28*rate)*rng.uniform(.89,1.11)
            click=noise(n,1200.,11000.)*np.exp(-a/.005)
            air=noise(n,460.,2300.)*np.exp(-a/.014)
            ring=sum(np.sin(phase*f)*v for f,v in [(868.,.43),(1328.,.32),(246.,.78),(306.,.46)])
            snap=(.64*click+.32*air+ring*np.exp(-a/.015))*np.minimum(a*6600.,1.)
            intensity=.108+.135*power
            pan=e['point'][0]/10.
            add(t,snap,intensity,pan)
            for j in range(9):
                delay=.017+.018*j+rng.uniform(0.,.01)
                add(t+delay,snap,intensity*.125*np.exp(-j/3.2),rng.uniform(-.86,.86))
            a=np.arange(int(sample_rate*.13))/sample_rate
            add(t-.125,noise(len(a),150.,2100.)*np.exp(-((a-.092)/.034)**2),.017*power,pan)
    fade=min(len(audio)//2,round(.042*sample_rate))
    audio[:fade]*=np.linspace(0.,1.,fade)[:,None]
    audio[-fade:]*=np.linspace(1.,0.,fade)[:,None]
    return (np.clip(audio,-.97,.97)*32766.).astype(np.int16)


def apply_audit(info,audit):
    """Infer shot types after independently reproducing the motor trace."""
    from .g1_exchange import label_contacts
    if (info.get('mode')!='closed_loop_rally' or not audit['same_grid']
            or audit['max_motor_q_error']!=0. or audit['max_ball_error']!=0.):
        raise ValueError('Need an exactly reproduced closed-loop rally')
    label_contacts(info,audit['strokes'])


def live_cuts(info,end):
    hits=info['hits']
    if not hits:
        raise ValueError('No verified contacts to show')
    seen=set()
    cuts=[]
    for e in hits:
        j=e['side']
        cat=e['category']
        t=e['time']
        if (j,cat) in seen:
            continue
        if cat=='Jump Smash':
            hand={'left':'左手','right':'右手'}[info['handedness'][j]]
            cuts.extend([(t-1.45,t+.52,.36,f'follow{j}',hand+'跳杀  /  双脚离地'),
                         (t-.185,t+.142,.14,'impact','拍面  /  触球瞬间'),
                         (t-.12,t+1.32,.63,'auto','扣杀  /  球路')])
        elif cat in ('High Clear','Net Shot','Soft Net Shot','Short Smash','Drop Shot'):
            cuts.append((t-1.13,t+.54,.50,f'follow{j}','移动接球  /  '+SHOTS[cat]))
        seen.add((j,cat))
    cuts.append((max(0.,end-3.2),end,.78,'end','全场视角'))
    return cuts


def reference_cuts(info,end):
    """Select a bounded slow-motion edit from this rally's measured hit times."""
    hits=info['hits']
    if not hits:
        raise ValueError('No contacts in this rally')
    labels={'Short Smash':'点杀','Smash(Full-length)':'大力扣杀',
            'Soft Net Shot':'网前搓球','Net Shot':'网前放短',
            'High Clear':'后场高远球','Net Kill':'网前扑球'}
    cuts=[]
    seen=set()
    for h in hits:
        j,t,cat=h['side'],h['time'],h['category']
        if cat=='Jump Smash' and (cat,j) not in seen:
            hand={'left':'左手','right':'右手'}[info['handedness'][j]]
            cuts.extend([(t-1.31,t+.52,.34,f'follow{j}',hand+'跳杀  /  起跳和落地'),
                         (t-.18,t+.15,.13,'impact','转腕  /  触球瞬间'),
                         (t-.08,t+.81,.58,'auto','扣杀  /  回防')])
            seen.add((cat,j))
        if cat in labels and cat not in seen:
            cuts.append((t-.91,t+.41,.42,f'follow{j}',labels[cat]))
            seen.add(cat)
    cuts.append((max(0.,end-3.33),end,.69,'end','全场视角  /  最后几拍'))
    return cuts


def highlight_segments(info, end):
    """Edited camera cuts only in the slow version, bounded by measured time."""
    hits=info.get('hits',[])
    if info.get('mode')=='closed_loop_rally':
        cuts=live_cuts(info,end)
    elif len(hits)==5 and hits[-1]['category']=='Jump Smash':
        a,b,c,d,t=(h['time'] for h in hits)
        j=hits[-1]['side']
        cuts=[(0.,c+.23,.73,'end','接发球  /  前场调动'),
              (b-.65,b+.26,.45,f"follow{hits[1]['side']}",'对角接发' if
               'Cross-court' in hits[1]['category'] else '后场吊球'),
              (c-.38,d+.38,.63,'auto','转身  /  回位'),
              (t-1.13,t+.54,.29,f'follow{j}','双脚腾空  /  跳杀'),
              (t-.19,t+.155,.13,'impact','转腕  /  触球瞬间'),
              (d-.12,end,.54,'end','扣杀  /  末球落点')]
    elif (len(hits)==13 and hits[5]['category']=='Jump Smash'
          and hits[9]['category']=='Net Kill' and hits[-1]['category']=='High Clear'):
        a,t,b,c=(hits[k]['time'] for k in (2,5,9,12))
        cuts=[(0.,a+.48,.82,'end','网前挑球  /  后场吊球'),
              (t-1.31,t+.61,.35,f"follow{hits[5]['side']}",'起跳  /  扣杀与落地'),
              (t-.19,t+.165,.14,'impact','拍面  /  击球瞬间'),
              (t-.13,hits[7]['time']+.43,.53,'auto','接杀平抽  /  吊球'),
              (b-.97,b+.36,.33,f"follow{hits[9]['side']}",'抢网  /  扑球'),
              (b-.21,c+.26,.68,'auto','回防  /  平高球'),
              (c-.59,end,.61,'end','高远球  /  末球落点')]
    elif (len(hits)==12 and info.get('fault')=='ground' and hits[7]['category']=='Jump Smash'
          and hits[6]['category']=='High Clear' and hits[4]['category']=='Soft Net Shot'):
        t,a,b,j,c=(hits[i]['time'] for i in (2,4,6,7,9))
        cuts=[(0.,t+.64,.76,'end','接发挑球  /  后场扣杀'),
              (t-.92,t+.29,.37,'follow0','转体挥拍  /  大力扣杀'),
              (a-.66,a+.49,.42,'follow0','上网  /  搓球'),
              (b-.74,j+.16,.66,'end','高远球  /  后撤起跳'),
              (j-1.14,j+.49,.30,f"follow{hits[7]['side']}",'双脚腾空  /  跳杀'),
              (j-.19,j+.15,.14,'impact','拍面  /  击球瞬间'),
              (j-.17,c+.45,.55,'auto','接杀挑球  /  勾对角'),
              (c-.17,end,.66,'end','平抽  /  末拍落地')]
    elif (len(hits)==12 and hits[4]['category']=='Smash(Full-length)'
          and hits[8]['category']==hits[10]['category']=='Net Kill'):
        t,a,b=(hits[i]['time'] for i in (4,8,10))
        cuts=[(.0,hits[2]['time']+.28,.73,'end','发高远球  /  后场接发'),
              (t-1.08,t+.44,.36,'follow0','调整拍面  /  大力扣杀'),
              (t-.156,t+.18,.14,'impact','触球瞬间  /  拍面'),
              (t-.08,hits[6]['time']+.26,.34,'auto','接杀挡网  /  勾对角'),
              (a-1.04,a+.32,.36,'follow0','上网  /  第一次扑球'),
              (b-.64,b+.24,.31,'follow0','第二次扑球  /  抢高点'),
              (a-.18,end,.51,'end','两次网前扑球  /  末拍触网')]
    elif (len(hits)==14 and 'opening' in info and hits[8]['category']=='Jump Smash'
            and hits[12]['category']=='Drive'):
        first,second=hits[8]['time'],hits[12]['time']
        cuts=[(.05,1.96,.68,'end','接来球  /  网前勾对角'),
              (3.36,5.74,.58,'auto','勾对角  /  搓网'),
              (first-1.48,first+.47,.34,'follow0','右手跳杀  /  双脚离地'),
              (first-.22,first+.16,.13,'impact','扣杀  /  拍面'),
              (first-.08,second-.62,.67,'auto','接杀  /  挑球和高远球'),
              (second-1.10,second+.43,.31,'follow0','后场腾空平抽'),
              (second-.14,end,.52,'end','接球触网')]
    elif len(hits)==15 and hits[13]['category']=='Jump Smash':
        t=hits[13]['time']
        cuts=[(2.35,3.63,.64,'follow0','后场高远球'),
              (3.64,4.74,.36,'follow1','后场大力扣杀'),
              (4.38,6.92,.60,'auto','接杀  /  网前勾对角'),
              (7.20,9.34,.68,'end','高远球  /  吊球'),
              (t-1.17,t+.48,.28,'jump','双脚腾空  /  跳杀'),
              (t-.25,t+.18,.12,'impact','击球瞬间  /  拍面'),
              (t-.71,end,.51,'end','接杀触网')]
    elif len(hits)==28:
        cuts=[(3.47,5.65,.62,'follow0','网前勾对角'),
              (10.25,12.35,.56,'end','后场高远球  /  点杀'),
              (13.68,15.15,.39,'follow0','侧身大力扣杀'),
              (21.49,23.13,.25,'jump','双脚腾空  /  跳杀'),
              (22.30,22.74,.16,'hands','击球瞬间  /  拍面'),
              (22.30,24.52,.67,'end','后场追身  /  上网回球')]
    else:
        cuts=reference_cuts(info,end)
    return [(max(0.,a),min(end,b),r,cam,text)
            for a,b,r,cam,text in cuts if max(0.,a)<min(b,end)]


def scene(args,engine=None,score=None):
    source=args.source
    trace=dict(np.load(source/'pair.npz'))
    info=json.loads((source/'metrics.json').read_text())
    if args.labels:
        apply_audit(info,json.loads(args.labels.read_text()))
    motion=None
    if getattr(args,'telemetry',None):
        from .g1_broadcast import annotated,Motion
        if args.labels:
            raise ValueError('Select either basic labels or verified telemetry')
        info=annotated(info,json.loads((args.telemetry/'metrics.json').read_text()))
        if (info['mode']=='actuated_guided')!=(args.mode=='guided'):
            raise ValueError('The displayed policy mode must match the simulation')
        with np.load(args.telemetry/'samples.npz') as samples:
            motion=Motion(samples)
    end=float(trace['t'][-1])
    w,h=args.width,args.width*9//16
    if engine is None:
        engine=Render(w,h,info['handedness'],args.aa)
    hud=Overlay(w,h,trace,info,args.mode,motion)
    rig=Rig(trace)
    calibration=None
    tracking=None
    if args.camera and args.view in ('court','broadcast','pair'):
        from .court_view import calibrated_view
        with np.load(args.camera) as data:
            calibration=calibrated_view(data['camera'],close=args.view=='pair')
        if args.view=='pair':
            from .g1_broadcast import PairLens,view_points
            tracking=PairLens(calibration,trace['t'],view_points(engine,trace,info['handedness']))
        if args.view=='court':
            from .g1_broadcast import TrackingLens
            tracking=TrackingLens(calibration,trace['t'],trace['ball'][:,:3])
    def draw(t,cam,rate=1.,caption='',*,decided=False):
        q,b=sample(trace,t)
        if cam in ('court','pair'):
            if tracking is None:
                raise ValueError('Camera tracking needs the source projection')
            camera=tracking.camera(t)
        elif cam=='broadcast':
            if calibration is None:
                raise ValueError('Broadcast view requires --camera')
            camera=calibration
        elif cam=='impact':
            # Place the close-up relative to actual impact coordinates.
            h=min(info['hits'],key=lambda r:abs(r['time']-t))
            direction=1-2*h['side']
            target=np.asarray(h['point'])-np.array([.21*direction,0.,.29])
            camera=(target+np.array([2.43*direction,-2.79,-.26]),target,21.)
        else:
            camera=rig.camera(t,cam)
        frame,mat=engine.render(q,b,camera)
        return hud.apply(frame,mat,t,b,rate,caption,score=score,decided=decided)
    return draw,info,end


def encoder(w,h,fps,wav,out):
    return ['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{w}x{h}','-r',str(fps),'-i','-','-i',str(wav),
            '-c:v','libx264','-preset','fast','-crf','16','-threads','9',
            '-vf','scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p',
            '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
            '-c:a','aac','-b:a','192k','-movflags','+faststart',str(out)]


def render(args):
    draw,info,end=scene(args)
    w,h=args.width,args.width*9//16
    if args.preview:
        args.out.mkdir(parents=True,exist_ok=True)
        for t in args.preview:
            image=draw(t,args.view,args.rate,args.caption)
            image.save(args.out/f'{t:.3f}.png')
        return
    end=end if args.end is None else min(end,args.end)
    segments=[(args.start,end,args.rate,args.view,args.caption)]
    if args.highlights:
        segments=highlight_segments(info,end)
    frames=[]
    pieces=[]
    for a,b,r,cam,label in segments:
        pieces.append((a,b,r,len(frames)/args.fps))
        frames.extend((t+a,cam,r,label) for t in timeline(b-a,args.fps,r))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav=Path(tmp)/'impact.wav'
        wavfile.write(wav,48000,soundtrack(info,pieces,len(frames)/args.fps))
        command=encoder(w,h,args.fps,wav,args.out)
        with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
            for i,(t,cam,rate,caption) in enumerate(frames):
                im=draw(t,cam,rate,caption)
                proc.stdin.write(im.tobytes())
                if i%240==0:
                    print(f'{i}/{len(frames)}',flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Movie encoding failed')
    print(f'Wrote {len(frames)} frames at {args.fps} fps',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('guided','motor','physical'),default='guided')
    p.add_argument('--fps',type=int,default=60)
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--aa',type=int,default=4)
    p.add_argument('--preview',nargs='+',type=float)
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--end',type=float)
    p.add_argument('--rate',type=float,default=1.)
    p.add_argument('--view',default='auto')
    p.add_argument('--camera',type=Path,help='Court calibration NPZ for the broadcast view')
    p.add_argument('--caption',default='')
    p.add_argument('--labels',type=Path,help='Physics audit for classifying measured returns')
    p.add_argument('--telemetry',type=Path,help='Verified audit folder for motion and impact readouts')
    p.add_argument('--highlights',action='store_true')
    render(p.parse_args())


if __name__=='__main__':
    main()
