"""OpenGL broadcast camera for G1 simulation and tracking traces.

The court and robots are in metres. All articulated geometry comes from the
same G1 MJCF, using a display-only palette for the two machines. Install the
optional moderngl and glcontext packages for off-screen EGL rendering.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CYAN=(.03,.71,.93)
RED=(1.,.273,.094)
NEON=(.96,1.,.44)
NAVY=(.048,.091,.151)
WHITE=(.865,.916,.966)
BLACK=(.075,.108,.15)


def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-11)


def axes(direction):
    z=norm(np.asarray(direction))
    up=[0.,0.,1.] if abs(z[2])<.93 else [0.,1.,0.]
    x=norm(np.cross(up,z))
    return np.column_stack([x,np.cross(z,x),z])


def lens(eye,target,degrees,aspect,ortho=0.):
    z=norm(eye-target)
    x=norm(np.cross([0.,0.,1.],z))
    y=np.cross(z,x)
    view=np.eye(4)
    view[:3,:3]=np.stack([x,y,z])
    view[:3,3]=-view[:3,:3]@eye
    a,b=.05,95.
    if ortho:
        vp=np.diag([1./ortho/aspect,1./ortho,-2./(b-a),1.])
        vp[2,3]=-(b+a)/(b-a)
    else:
        f=1./np.tan(np.radians(degrees)*.5)
        vp=np.array([[f/aspect,0,0,0],[0,f,0,0],[0,0,-(a+b)/(b-a),-2.*a*b/(b-a)],[0,0,-1.,0]])
    return vp@view


def calibrated_view(matrix,*,close=False):
    """Use the measured 640x360 court projection directly as a pinhole lens.

    The input uses (court-right, depth, height). The G1 scene instead uses
    (depth, court-left, height). Clip the rear stands behind the baseline.
    """
    p=np.asarray(matrix,float)
    if p.shape!=(3,4) or not np.isfinite(p).all():
        raise ValueError('Expected a finite 3 by 4 camera matrix')
    p=p[:,[1,0,2,3]].copy()
    p[:,1]*=-1.
    eye=-np.linalg.solve(p[:,:3],p[:,3])
    x,y,w=p/np.linalg.norm(p[2,:3])
    near=float(w[3]-11.)
    if close and w[3]>8.:
        near=max(.085,near)
    far=float(w[3]+31.)
    if near<.04:
        raise ValueError('Camera is too close to the net')
    z=(near+far)/(far-near)*w
    z[3]-=2.*near*far/(far-near)
    return eye,np.stack([x/320.-w,w-y/180.,z,w])


def project(mat,pts,w,h):
    v=pts@mat[:,:3].T+mat[:,3]
    return (.5+v[...,:2]/v[...,3:]*np.array([.5,-.5]))*np.array([w,h])


def plume(t,ball,now,duration=.078):
    return ball[(t<=now)&(t>=now-duration),:3]


class Model:
    def __init__(self):
        self.parts=[]
        self.tris=[]
        self.count=0

    def add(self,vert,normal,face,color,bone=0,kind=0):
        length=len(vert)
        self.parts.append(np.column_stack([vert,normal,np.tile(color,(length,1)),np.full(length,bone),np.full(length,kind)]).astype('f4'))
        self.tris.append(np.asarray(face,dtype=np.int32)+self.count)
        self.count+=length

    def box(self,c,s,col,bone=0,kind=0):
        pos=[]
        normal=[]
        tri=[]
        for i in range(3):
            for side in (-1.,1.):
                n=np.roll([side,0.,0.],i)
                bi=len(pos)
                for a,b in [(-1.,-1.),(1.,-1.),(1.,1.),(-1.,1.)]:
                    pos.append(c+np.roll([side,a,side*b],i)*s)
                    normal.append(n)
                tri.extend([[bi,bi+1,bi+2],[bi,bi+2,bi+3]])
        self.add(pos,normal,tri,col,bone,kind)

    def tube(self,a,b,r,col,bone=0,kind=0,n=10,end_radius=None):
        a,b=np.array(a),np.array(b)
        phi=np.arange(n)*np.pi*2/n
        basis=axes(b-a)
        circle=np.column_stack([np.cos(phi),np.sin(phi)])@basis[:,:2].T
        j=np.arange(n)
        k=(j+1)%n
        f=np.vstack([np.column_stack([j,k,j+n]),np.column_stack([j+n,k,k+n])])
        tip=r if end_radius is None else end_radius
        nn=norm(circle+basis[:,2]*(r-tip)/np.linalg.norm(a-b))
        self.add(np.vstack([a+circle*r,b+circle*tip]),np.vstack([nn,nn]),f,col,bone,kind)

    def ellipsoid(self,c,radii,col,bone=0,kind=0,n=18):
        lon,lat=np.meshgrid(np.arange(n)*np.pi*2/n,np.linspace(-np.pi/2,np.pi/2,n//2+1))
        d=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],-1).reshape(-1,3)
        i=np.arange(n*(n//2))
        j=i//n*n+(i+1)%n
        f=np.vstack([np.column_stack([i,j,i+n]),np.column_stack([i+n,j,j+n])])
        self.add(c+d*radii,norm(d/radii),f,col,bone,kind)

    def racket(self,bone,col):
        def loc(y,z):
            return [.075,y,.525+z]
        self.tube([.075,0.,-.119],[.075,0.,.10],.015,BLACK,bone)
        self.tube([.075,0.,.08],[.075,0.,.393],.0075,WHITE,bone)
        self.tube([.075,0.,.10],[.075,0.,.176],.0081,col,bone)
        for j in range(48):
            def rim(k):
                a=k*2.*np.pi/48
                return loc(.101*np.cos(a),.135*np.sin(a))
            self.tube(rim(j),rim(j+1),.0054,col if 8<j<35 else WHITE,bone,kind=3)
        for k in range(-8,9):
            u=k/9
            v=np.sqrt(1-u*u)
            self.tube(loc(-v*.101,u*.135),loc(v*.101,u*.135),.00074,WHITE,bone,n=4)
            self.tube(loc(u*.101,-v*.135),loc(u*.101,v*.135),.00074,WHITE,bone,n=4)

    def robots(self,m,hands):
        for j,col in enumerate((CYAN,RED)):
            for g in range(m.ngeom):
                i=m.geom_dataid[g]
                if m.geom_group[g]!=2 or i<0:
                    continue
                name=m.mesh(i).name
                bone=m.geom_bodyid[g]+30*j
                a,b=m.mesh_vertadr[i],m.mesh_normaladr[i]
                c=m.mesh_faceadr[i]
                faces=m.mesh_face[c:c+m.mesh_facenum[i]]
                rot=Rotation.from_quat(m.geom_quat[g],scalar_first=True).as_matrix()
                vert=m.mesh_vert[a:a+m.mesh_vertnum[i]]@rot.T+m.geom_pos[g]
                normal=m.mesh_normal[b:b+m.mesh_normalnum[i]]@rot.T
                if len(normal)!=len(vert) or not np.array_equal(faces,m.mesh_facenormal[c:c+len(faces)]):
                    pair=np.stack([faces,m.mesh_facenormal[c:c+len(faces)]],-1).reshape(-1,2)
                    vert=vert[pair[:,0]]
                    normal=normal[pair[:,1]]
                    faces=np.arange(len(vert)).reshape(-1,3)
                dark='black' in m.mat(m.geom_matid[g]).name
                color=BLACK if dark else WHITE
                material=2 if dark else 0
                if any(k in name for k in ['shoulder_pitch','shoulder_roll','torso_link','hip_roll','elbow','hip_yaw']):
                    color=col
                    material=0
                elif 'wrist_pitch' in name or 'waist_roll' in name:
                    color=BLACK
                    material=2
                elif 'logo' in name:
                    color=WHITE
                self.add(vert,normal,faces,color,bone,material)
            self.racket(30*j+(23 if hands[j]=='left' else 30),col)
        self.ellipsoid([0.,0.,0.],[.013,.013,.014],NEON,61,kind=3)
        self.tube([0.,0.,.004],[0.,0.,.013],.0128,(.02,.08,.13),61)
        self.tube([0.,0.,.013],[0.,0.,.071],.0112,(.95,1.,.78),61,3,n=16,end_radius=.032)
        for j in range(16):
            a=j*np.pi/8
            pt=np.array([np.cos(a),np.sin(a),0.])
            self.tube([0.,0.,.011]+pt*.01,[0.,0.,.072]+pt*.032,.0019,WHITE,61,3,n=5)

    def hall(self):
        self.box([0.,0.,-.031],[28.,23.,.031],WHITE,kind=1)
        for y in (-6.7,6.7):
            s=np.sign(y)
            self.box([0.,y,.412],[10.5,.077,.412],NAVY,kind=5)
            self.box([0.,y,.852],[10.46,.08,.028],BLACK)
            self.box([0.,y-s*.082,.81],[10.42,.012,.006],(.20,.54,.68),kind=3)
        for x in (-10.48,10.48):
            self.box([x,0.,.412],[.08,6.68,.412],NAVY,kind=5)
            self.box([x,0.,.852],[.084,6.69,.028],BLACK)
        # Recessed dark tiers and indirect light within a high-ceiling arena.
        for j in range(9):
            color=(.076,.129,.185) if j%2==0 else (.062,.105,.144)
            for s in (-1.,1.):
                h=.51+j*.43
                self.box([0.,s*(7.32+j*.72),h],[16.,.36,.23],color,kind=6)
                self.box([s*(11.1+j*.72),0.,h],[.36,7.18+j*.72,.23],color,kind=6)
                if j in (1,4,7):
                    self.box([0.,s*(6.93+j*.72),h+.22],[16.,.025,.009],(.06,.435,.572),kind=3)
                    self.box([s*(10.70+j*.72),0.,h+.22],[.025,7.18+j*.72,.009],(.06,.435,.572),kind=3)
        for s in (-1.,1.):
            self.box([0.,s*14.,6.],[20.,.12,8.],NAVY,kind=6)
            self.box([s*18.,0.,6.],[.12,14.,8.],NAVY,kind=6)
        for s in (-1.,1.):
            self.box([0.,s*3.185,.098],[.104,.195,.098],BLACK)
            self.tube([0.,s*3.05,0.],[0.,s*3.05,1.554],.025,(.116,.232,.35),n=18)
            self.tube([0.,s*3.05,1.48],[0.,s*3.05,1.559],.028,WHITE,n=18)
            self.tube([0.,s*3.05,.025],[0.,s*3.05,.21],.044,NAVY)
        for j in range(24):
            a,b=-3.05+6.1*j/24,-3.05+6.1*(j+1)/24
            y=.5*(a+b)
            z=1.524+.026*(y/3.05)**2
            self.box([0.,y,z-.01875],[.006,(b-a)*.5,.01875],WHITE,kind=3)
        self.box([0.,0.,1.15],[.0025,3.05,.401],(.07,.108,.136),kind=4)


VS="""#version 430
layout(location=0) in vec3 vertex;
layout(location=1) in vec3 norm;
layout(location=2) in vec3 albedo;
layout(location=3) in float bone;
layout(location=4) in float matid;
layout(std140,binding=0) uniform Transform { mat4 bones[64]; };
uniform mat4 vp;
out vec3 P;
out vec3 N;
out vec3 palette;
flat out int mat;
void main(){
    mat4 transform=bones[int(bone)];
    vec4 global=transform*vec4(vertex,1.);
    P=global.xyz; N=mat3(transform)*norm; palette=albedo; mat=int(matid);
    gl_Position=vp*global;
}
"""
FS="""#version 430
in vec3 P;
in vec3 N;
in vec3 palette;
flat in int mat;
out vec4 frag;
uniform vec3 eye;
uniform mat4 shadows[2];
uniform sampler2DShadow shade0;
uniform sampler2DShadow shade1;
uniform sampler2D signage;
uniform vec3 feet[4];
uniform vec3 body[2];

float smoothline(float x,float halfwidth){
    float aa=max(fwidth(x)*.62,.0005);
    return 1.-smoothstep(halfwidth-aa,halfwidth+aa,abs(x));
}
float speckle(vec2 x){
    vec3 p=fract(x.xyx*.1031); p+=dot(p,p.yzx+33.33); return fract((p.x+p.y)*p.z);
}
float illumination(int i,vec3 x){
    vec3 c=(shadows[i]*vec4(x,1.)).xyz*.5+.5;
    if(max(abs(c.x-.5),abs(c.y-.5))>.496) return 1.;
    c.z-=.000032;
    float s=0.;
    float d=(.75+1.32*max(x.z,.12))/2048.;
    for(int j=0;j<9;j++){
        float a=2.399963*float(j);
        vec3 uv=c+vec3(cos(a),sin(a),0.)*sqrt(float(j))*d;
        s+=i==0?texture(shade0,uv):texture(shade1,uv);
    }
    return s/9.;
}
vec3 floor_map(vec2 uv){
    vec2 xy=abs(uv);
    float bound=max(xy.x-6.7,xy.y-3.05);
    float field=max(xy.x-8.48,xy.y-4.53);
    vec3 paint=vec3(.049,.16,.218);
    vec3 inside=mix(vec3(.039,.389,.321),vec3(.035,.484,.383),1.-.66*length(uv/vec2(8.8,5.5)));
    float lines=max(smoothline(bound+.02,.02),max(smoothline(xy.x-5.92,.02),
       max(smoothline(xy.x-2.,.02),smoothline(xy.y-2.57,.02))));
    lines=max(lines,smoothline(uv.y,.02)*smoothstep(1.98,2.,xy.x));
    lines*=1.-smoothstep(-.005,.005,bound);
    inside=mix(inside,vec3(.929,.964,.909),lines*.95);
    float fabric=(sin(uv.x*168.)+sin(uv.y*196.))*.003+(.5-speckle(floor(uv*230.)))*.016;
    vec3 result=mix(inside,paint,smoothstep(-.015,.015,field));
    result+=vec3(.02)*smoothline(mod(uv.x+.67,1.34)-.67,.002);
    return result+fabric;
}
void main(){
    vec3 n=normalize(N);
    if(!gl_FrontFacing) n=-n;
    vec3 view=normalize(eye-P);
    if(mat==4){
        vec2 u=P.yz*42.;
        vec2 a=abs(fract(u)-.5);
        vec2 w=clamp(fwidth(u)*.52,vec2(.005),vec2(.45));
        vec2 g=1.-smoothstep(vec2(.030)-w,vec2(.030)+w,a);
        float line=mix(max(g.x,g.y),.16,smoothstep(.15,.29,max(w.x,w.y)));
        if(P.z>1.49+.026*(P.y/3.05)*(P.y/3.05)||P.z<.764+.026*(P.y/3.05)*(P.y/3.05)) discard;
        frag=vec4(palette, .044+.83*line);return;
    }
    if(mat==3){frag=vec4(palette*1.06,1.);return;}
    if(mat==5){
        float u=abs(n.x)>.5?-sign(P.x)*P.y:sign(P.y)*P.x;
        vec3 rgb=texture(signage,vec2(u/13.03+.5,P.z/.812)).rgb;
        frag=vec4(rgb,1.);return;
    }
    if(mat==6){
        if((P.y*eye.y>0. && abs(eye.y)>13.8 && abs(P.y)>13.81)||
           (P.x*eye.x>0. && abs(eye.x)>17.8 && abs(P.x)>17.81)) discard;
        float f=abs(n.z)>.5?1.06:.68;
        float u=abs(n.x)>.5?P.y:P.x;
        f*=.86+.14*smoothstep(.01,.045,abs(fract(u*1.84)-.5));
        frag=vec4(palette*f,1.);return;
    }
    vec3 color=mat==1?floor_map(P.xy):palette;
    vec3 base=pow(max(color,vec3(.001)),vec3(2.2));
    vec3 amb=mix(vec3(.127,.136,.145),vec3(.47,.529,.638),n.z*.5+.5);
    vec3 lit=base*amb*.73;
    vec3 spec=vec3(0.);
    float fres=pow(1.-max(dot(view,n),0.),4.);
    float v=mat==1?.37:1.;
    for(int i=0;i<2;i++){
        vec3 l=normalize(i==0?vec3(3.,-4.,11.):vec3(-5.,4.,9.));
        vec3 lamp=i==0?vec3(1.,.953,.898):vec3(.802,.925,1.);
        float shadow=illumination(i,P+n*.002);
        float nL=max(dot(n,l),0.);
        vec3 halfv=normalize(view+l);
        float glossy=pow(max(dot(n,halfv),0.),mat==2?90.:45.);
        lit+=base*(i==0?.79:.46)*lamp*nL*shadow;
        spec+=lamp*(.26+fres)*glossy*nL*shadow;
    }
    if(mat==1){
        float ao=1.;
        for(int j=0;j<4;j++){
            vec3 d=P-feet[j];
            ao*=1.-.44*exp(-dot(d.xy,d.xy)/.018-9.*abs(d.z+.03));
        }
        for(int j=0;j<2;j++){
            vec3 d=P-body[j];
            ao*=1.-.28*exp(-dot(d.xy,d.xy)/.38-2.*abs(d.z+.72));
        }
        vec2 uv=P.xy;
        float vignette=clamp(1.1-.245*length(uv/vec2(7.95,4.1)),.47,1.);
        vec3 r=reflect(-view,n); vec2 ceiling=uv+r.xy*(8./max(r.z,.14));
        float panel=exp(-pow(abs(sin(ceiling.x*.19))*5.,2.))*.012;
        lit=lit*ao*vignette+vec3(.51,.72,.84)*panel*fres;
        spec*=.23;
    } else {
        vec3 refl=reflect(-view,n);
        float ribbon=smoothstep(.90,1.,cos(refl.z*7.2-3.));
        spec+=vec3(.82,.92,1.)*(.025+.19*fres)*(.24+.76*ribbon);
        spec+=vec3(.5,.76,1.)*.19*pow(1.-clamp(dot(n,view),0.,1.),3.);
    }
    vec3 film=lit+spec*v;
    film=film/(1.+film*.29);
    frag=vec4(pow(max(film,vec3(0.)),vec3(1./2.2)),1.);
}
"""


def sign_texture():
    from PIL import Image,ImageDraw,ImageFont
    board=Image.new('RGB',(4096,256),(10,28,47))
    draw=ImageDraw.Draw(board)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def txt(x,y,text,size,color):
        draw.text((x,y),text,font=ImageFont.truetype(font,size),fill=color,anchor='mm')
    for i in range(2):
        x=1024+i*2048
        c=(0,204,233) if i==0 else (251,108,61)
        for j in range(5):
            pos=x-710+45*j
            draw.polygon([(pos,165),(pos+31,165),(pos+83,86),(pos+52,86)],fill=c)
        txt(x-305,124,'G1',120,(222,237,250))
        txt(x+257,124,'B A D M I N T O N',78,(214,226,242))
        draw.line([(x+1018,47),(x+1018,208)],fill=(50,74,94),width=4)
    return board.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


class Render:
    def __init__(self,width,height,hands,aa=4):
        import moderngl as gl
        from .mimic_motor import build
        self.m,self.d,_=build('right')
        self.width,self.height=width,height
        self.ctx=ctx=gl.create_context(standalone=True,backend='egl',require=430)
        ctx.enable(gl.DEPTH_TEST|gl.BLEND)
        ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        model=Model()
        model.robots(self.m,hands)
        self.dynamic=sum(len(f)*3 for f in model.tris)
        model.hall()
        self.vertex=ctx.buffer(np.concatenate(model.parts).tobytes())
        self.index=ctx.buffer(np.concatenate(model.tris).tobytes())
        self.ubo=ctx.buffer(reserve=64*16*4)
        self.ubo.bind_to_uniform_block(0)
        self.p=ctx.program(vertex_shader=VS,fragment_shader=FS)
        self.shadow=ctx.program(vertex_shader=VS,fragment_shader='#version 430\nvoid main() {}')
        fields='vertex','norm','albedo','bone','matid'
        self.draw=ctx.vertex_array(self.p,[(self.vertex,'3f 3f 3f 1f 1f',*fields)],index_buffer=self.index)
        self.dep=ctx.vertex_array(self.shadow,[(self.vertex,'3f 24x 1f 4x','vertex','bone')],index_buffer=self.index)
        self.canvas=ctx.simple_framebuffer((width,height),components=4,samples=aa)
        self.resolved=ctx.simple_framebuffer((width,height),components=4)
        self.shadow_maps=[]
        self.sun=[]
        for i,pt in enumerate(([3.,-4.,11.],[-5.,4.,9.])):
            mat=lens(np.array(pt)*2.,np.zeros(3),45.,1.,8.3)
            self.sun.append(mat.T.astype('f4'))
            data=ctx.depth_texture((2048,2048))
            data.repeat_x=data.repeat_y=False
            data.filter=(gl.LINEAR,gl.LINEAR)
            data.compare_func='<='
            self.shadow_maps.append(ctx.framebuffer(depth_attachment=data))
            data.use(location=i)
            self.p['shade'+str(i)].value=i
        self.p['shadows'].write(np.stack(self.sun).tobytes())
        sign=sign_texture()
        self.banner=ctx.texture(sign.size,3,sign.tobytes())
        self.banner.build_mipmaps()
        self.banner.use(location=2)
        self.p['signage'].value=2

    def render(self,poses,ball,camera):
        import mujoco
        from .video_grip import cartesian
        if len(camera)==2:
            eye,mat=camera
        else:
            eye,look,fovy=camera
            mat=lens(eye,look,fovy,self.width/self.height)
        m,d=self.m,self.d
        transforms=np.tile(np.eye(4,dtype='f4'),(64,1,1))
        for j,x in enumerate(poses):
            d.qpos[:]=cartesian(x)
            mujoco.mj_kinematics(m,d)
            sl=slice(1+30*j,31+30*j)
            transforms[sl,:3,:3]=d.xmat[1:31].reshape(-1,3,3)
            transforms[sl,:3,3]=d.xpos[1:31]
        transforms[61,:3,3]=ball[:3]
        transforms[61,:3,:3]=axes(-ball[3:]) if np.linalg.norm(ball[3:])>.1 else np.eye(3)
        self.ubo.write(transforms.transpose(0,2,1).tobytes())
        self.p['feet'].write(transforms[[7,13,37,43],:3,3].tobytes())
        self.p['body'].write(transforms[[1,31],:3,3].tobytes())
        self.p['vp'].write(mat.T.astype('f4').tobytes())
        self.p['eye'].value=tuple(eye)
        for i,fb in enumerate(self.shadow_maps):
            fb.use()
            fb.clear(depth=1.)
            self.shadow['vp'].write(self.sun[i].tobytes())
            self.dep.render(vertices=self.dynamic)
        self.canvas.use()
        self.canvas.clear(.03,.062,.092,1.,depth=1.)
        self.draw.render()
        self.ctx.copy_framebuffer(self.resolved,self.canvas)
        rgb=self.resolved.read(components=3,alignment=1)
        frame=np.frombuffer(rgb,np.uint8).reshape(self.height,self.width,3)[::-1]
        return frame,mat


def shot_camera(poses,view):
    if view=='wide':
        return np.array([2.6,-18.,6.8]),np.array([0.,0.,1.37]),30.5
    if view=='end':
        return np.array([-17.38,-.32,6.63]),np.array([-.55,0.,.66]),33.5
    if view=='jump':
        return np.array([-1.39,-4.5,1.55]),np.array([-5.0,.81,1.09]),27.
    if view=='hands':
        return np.array([-2.1,-1.95,1.23]),np.array([-5.18,1.02,1.74]),21.
    if view=='side':
        return np.array([1.2,-12.8,4.7]),np.array([-.14,0.,1.12]),32.5
    raise ValueError(view)


def sample(trace,t):
    grid=trace['t']
    k=int(np.searchsorted(grid,t,side='right'))
    k=np.clip(k,1,len(grid)-1)
    w=np.clip((t-grid[k-1])/(grid[k]-grid[k-1]),0.,1.)
    x=trace['x'][k-1]*(1.-w)+trace['x'][k]*w
    b=trace['ball'][k-1]*(1.-w)+trace['ball'][k]*w
    if 'arc' in trace and trace['arc'][k-1]!=trace['arc'][k] and w<1.:
        b[3:]=trace['ball'][k-1,3:]
    return x,b


def main():
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--width',type=int,default=1600)
    p.add_argument('--height',type=int,default=900)
    p.add_argument('--aa',type=int,default=4)
    p.add_argument('--time',type=float,default=22.5445)
    p.add_argument('--views',nargs='+',default=['wide','side','end','jump','hands'])
    args=p.parse_args()
    trace=dict(np.load(args.source/'pair.npz'))
    meta=json.loads((args.source/'metrics.json').read_text())
    engine=Render(args.width,args.height,meta['handedness'],args.aa)
    args.out.mkdir(parents=True,exist_ok=True)
    q,b=sample(trace,args.time)
    for v in args.views:
        f,_=engine.render(q,b,shot_camera(q,v))
        Image.fromarray(f).save(args.out/f'{v}.png')
        print('wrote',v,flush=True)


if __name__=='__main__':
    main()
