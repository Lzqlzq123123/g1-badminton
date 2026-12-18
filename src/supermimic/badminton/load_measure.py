"""Normal load and material-point slip of G1 soles on a MuJoCo Warp floor."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5


@wp.kernel
def _loads(count:wp.array[int],geom:wp.array[wp.vec2i],world:wp.array[int],
    pos:wp.array[wp.vec3],foot:wp.array[int],floor:int,bodies:wp.array[int],
    root:wp.array[int],frames:wp.array[wp.mat33],friction:wp.array[vec5],
    dim:wp.array[int],adr:wp.array2d[int],adhesion:wp.array[float],
    constraint:wp.array2d[float],njmax:int,cone:int,
    cvel:wp.array2d[wp.spatial_vector],com:wp.array2d[wp.vec3],
    load:wp.array2d[float],slide:wp.array2d[float]):
    i=wp.tid()
    if i>=count[0]:
        return
    g=geom[i]
    other=-1
    if g[0]==floor:
        other=g[1]
    elif g[1]==floor:
        other=g[0]
    if other<0:
        return
    slot=foot[other]
    if slot<0 or adr[i,0]<0:
        return
    w=world[i]
    solved=contact_force_fn(cone,frames,friction,dim,adr,adhesion,constraint,njmax,count,w,i,False)
    weight=wp.max(0.,wp.spatial_top(solved)[0])
    body=bodies[other]
    motion=cvel[w,body]
    v=wp.spatial_bottom(motion)+wp.cross(wp.spatial_top(motion),pos[i]-com[w,root[body]])
    wp.atomic_add(load,w,slot,weight)
    wp.atomic_add(slide,w,slot,weight*wp.length(wp.vec2(v[0],v[1])))


class SoleLoad:
    def __init__(self,m,n,capsules,stream):
        self.stream=stream
        self.floor=m.geom("floor").id
        self.cone=int(m.opt.cone)
        index=np.full(m.ngeom,-1,np.int32)
        index[capsules]=np.arange(len(capsules))[:,None]
        with wp.ScopedStream(stream):
            self.index=wp.array(index,dtype=int)
            self.bodies=wp.array(m.geom_bodyid.astype(np.int32),dtype=int)
            self.root=wp.array(m.body_rootid.astype(np.int32),dtype=int)
            self.weight=wp.zeros((n,len(capsules)),dtype=float)
            self.slide=wp.zeros_like(self.weight)

    def read(self,d):
        c=d.contact
        with wp.ScopedStream(self.stream):
            self.weight.zero_()
            self.slide.zero_()
            wp.launch(_loads,d.naconmax,inputs=[d.nacon,c.geom,c.worldid,c.pos,
                self.index,self.floor,self.bodies,self.root,c.frame,c.friction,c.dim,
                c.efc_address,c.adhesion,d.efc.force,d.njmax,self.cone,d.cvel,d.subtree_com],
                outputs=[self.weight,self.slide])
        load=wp.to_torch(self.weight).clone()
        slip=wp.to_torch(self.slide).sum(1)/load.sum(1).clamp_min(1.)
        return load,slip
