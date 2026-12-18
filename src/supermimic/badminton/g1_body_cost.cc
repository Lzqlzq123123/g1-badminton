// Local costs for compliant contacts on a free-base G1. No state changes in
// the simulation, all contacts are computed in private scratch data.
#include <algorithm>
#include <cmath>
#include <memory>
#include <mujoco/mujoco.h>
#include <omp.h>

namespace {
constexpr int NV=35, NQ=36, NX=70, NU=29, NZ=99;
using Data=std::unique_ptr<mjData,decltype(&mj_deleteData)>;

// Derivatives use the half squared error convention of g1_ddp. A contact
// feature (material point, active set, normal) is held fixed for one local
// model. We recompute exact geometry and velocity on every candidate.
struct Penalty {
    double value;
    double* H;
    double* g;

    void bound(int j,double x,double lo,double hi,double scale) {
        const double e=x-std::clamp(x,lo,hi);
        if(e==0.) return;
        const double w=scale*scale;
        value+=e*e*w;
        if(H) {g[j]+=e*w; H[j*NZ+j]+=w;}
    }
    void contact(int start,const double* jac,double e,double scale) {
        const double w=scale*scale;
        value+=w*e*e;
        if(!H) return;
        for(int k=0;k<NV;k++) {
            if(jac[k]==0.) continue;
            const double a=jac[k]*w;
            g[start+k]+=a*e;
            double* row=H+NZ*(start+k)+start;
            for(int j=0;j<NV;j++) row[j]+=a*jac[j];
        }
    }
};

struct ShaftClearance {
    int shaft,targets[8];

    bool init(const mjModel* m) {
        shaft=mj_name2id(m,mjOBJ_GEOM,"near/shaft");
        if(shaft<0) return false;
        const char* names[]={"near/pelvis_collision","near/torso_collision",
            "near/left_hip_collision","near/left_thigh_collision","near/left_shin_collision",
            "near/right_hip_collision","near/right_thigh_collision","near/right_shin_collision"};
        for(int j=0;j<8;j++) {
            targets[j]=mj_name2id(m,mjOBJ_GEOM,names[j]);
            if(targets[j]<0) return false;
        }
        return true;
    }

    // The interpolated tests only need nine geoms. Broadphase, ground
    // constraints, inertia factorization and actuator forces are irrelevant.
    void update(const mjModel* m,mjData* d,bool diff) const {
        mj_kinematics(m,d);
        if(diff) mj_comPos(m,d);
        auto place=[&](int id) {
            mj_local2Global(d,d->geom_xpos+3*id,d->geom_xmat+9*id,
                            m->geom_pos+3*id,m->geom_quat+4*id,
                            m->geom_bodyid[id],m->geom_sameframe[id]);
        };
        place(shaft);
        for(int id:targets) place(id);
    }

    void apply(const mjModel* m,mjData* d,Penalty& p,double scale,
               Penalty* next=nullptr,double mix=0.) const {
        constexpr double margin=.038;
        for(int id:targets) {
            double points[6],normal[NV];
            const double dist=mj_geomDistance(m,d,shaft,id,margin,points);
            if(dist>=margin) continue;
            if(p.H) {
                double axis[3],jac[3*NV],jac2[3*NV];
                mju_sub3(axis,points+3,points);
                const double length=mju_normalize3(axis);
                if(length<1.e-12) mju_zero3(axis);
                if(dist<0.) mju_scl3(axis,axis,-1.);
                mj_jac(m,d,jac,nullptr,points,m->geom_bodyid[shaft]);
                mj_jac(m,d,jac2,nullptr,points+3,m->geom_bodyid[id]);
                mju_subFrom(jac2,jac,3*NV);
                mju_mulMatTVec(normal,jac2,axis,3,NV);
                mju_zero(normal,6);
            }
            // Jensen's inequality bounds the coupled normal equations
            // by a block diagonal majorizer with the same first derivative.
            p.contact(0,normal,dist-margin,scale*std::sqrt(1.-mix)/.008);
            if(next) next->contact(0,normal,dist-margin,scale*std::sqrt(mix)/.008);
        }
    }
};
}

static int evaluate_body(const mjModel* m,int n,int threads,int floor,
    const double* weights,const double* x,double* value,double* H,double* grad,
    const double* margins,double shaft_scale=0.) {
    if(m->nq!=NQ || m->nv!=NV || m->njnt!=30 || floor<0 || n<1) return 1;
    const double joint=weights[0],ground=weights[1],self=weights[2],slip=weights[3];
    const double clearance=weights[4];
    const int rim=clearance>0. ? mj_name2id(m,mjOBJ_GEOM,"near/strings") : -1;
    if(clearance>0. && (rim<0 || m->geom_type[rim]!=mjGEOM_ELLIPSOID)) return 2;
    const bool contacts=ground>0. || self>0. || slip>0. || rim>=0 || margins || shaft_scale>0.;
    ShaftClearance shaft;
    if(shaft_scale>0. && !shaft.init(m)) return 3;
    #pragma omp parallel num_threads(threads)
    {
        Data d(contacts ? mj_makeData(m) : nullptr,mj_deleteData);
        double jac[3*NV],jac2[3*NV],normal[NV];
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++) {
            Penalty p{0.,H?H+NZ*NZ*i:nullptr,grad?grad+NZ*i:nullptr};
            const double* q=x+(NQ+NV)*i;
            const double* v=q+NQ;
            if(joint>0.) for(int j=0;j<NU;j++) {
                const double* lim=m->jnt_range+2*(1+j);
                p.bound(6+j,q[7+j],lim[0]+.016,lim[1]-.016,joint/.016);
                p.bound(NV+6+j,v[6+j],-27.,27.,joint/4.);
            }
            if(contacts) {
                mju_copy(d->qpos,q,NQ);
                mju_copy(d->qvel,v,NV);
                mj_fwdPosition(m,d.get());
                if(shaft_scale>0.) shaft.apply(m,d.get(),p,shaft_scale);
                if(margins) for(int id=0;id<m->ngeom;id++) {
                    if(margins[id]<=0.) continue;
                    // The height of a capsule is the lower endpoint of its
                    // axis minus its radius. The sphere has zero axis length.
                    const bool capsule=m->geom_type[id]==mjGEOM_CAPSULE;
                    const double* R=d->geom_xmat+9*id;
                    const double* pos=d->geom_xpos+3*id;
                    const double half=capsule ? m->geom_size[3*id+1] : 0.;
                    const double shift=R[8]>0. ? -half : half;
                    double gap=pos[2]+shift*R[8]-m->geom_size[3*id]
                              -d->geom_xpos[3*floor+2]-margins[id];
                    if(gap>=0.) continue;
                    if(H) {
                        double end[3];
                        for(int k=0;k<3;k++) end[k]=pos[k]+shift*R[3*k+2];
                        mj_jac(m,d.get(),jac,nullptr,end,m->geom_bodyid[id]);
                    }
                    p.contact(0,jac+2*NV,gap,1./.003);
                }
                if(rim>=0) {
                    // Lowest point of the oriented ellipsoid. Penalize the
                    // approach even when there is no active contact yet.
                    const double *R=d->geom_xmat+9*rim, *r=m->geom_size+3*rim;
                    const double *center=d->geom_xpos+3*rim;
                    double y[3],local[3],world[3];
                    for(int k=0;k<3;k++) y[k]=R[6+k]*r[k];
                    double h=mju_norm3(y);
                    double gap=center[2]-h-d->geom_xpos[3*floor+2]-clearance;
                    if(gap<0.) {
                        for(int k=0;k<3;k++) local[k]=-r[k]*y[k]/h;
                        mju_mulMatVec3(world,R,local);
                        mju_addTo3(world,center);
                        mj_jac(m,d.get(),jac,nullptr,world,m->geom_bodyid[rim]);
                        p.contact(0,jac+2*NV,gap,1./.004);
                    }
                }
                for(int c=0;c<d->ncon;c++) {
                    const auto& con=d->contact[c];
                    if(con.geom[0]<0 || con.geom[1]<0 || con.dist>=0.) continue;
                    bool on_ground=(con.geom[0]==floor || con.geom[1]==floor);
                    int other=con.geom[0]==floor ? con.geom[1] : con.geom[0];
                    bool foot=on_ground && !(margins && (margins[other]>0. || other==rim));
                    double depth=con.dist+(on_ground?.004:.002);
                    double weight=on_ground ? ground/.005 : self/.0035;
                    if((depth>=0. || weight==0.) && (!foot || slip==0.)) continue;
                    int a=m->geom_bodyid[con.geom[0]], b=m->geom_bodyid[con.geom[1]];
                    mj_jac(m,d.get(),jac,nullptr,con.pos,b);
                    if(a!=0) {
                        mj_jac(m,d.get(),jac2,nullptr,con.pos,a);
                        mju_subFrom(jac,jac2,NV*3);
                    }
                    if(depth<0. && weight>0.) {
                        mju_mulMatTVec(normal,jac,con.frame,3,NV);
                        p.contact(0,normal,depth,weight);
                    }
                    if(foot && slip>0.) {
                        // On a horizontal court the two tangents are world x,y.
                        // Taper the slip loss continuously as a foot unloads.
                        double scale=slip*std::min(1.,-con.dist/.002)/.72;
                        for(int k=0;k<2;k++)
                            p.contact(NV,jac+k*NV,mju_dot(jac+k*NV,v,NV),scale);
                    }
                }
            }
            value[i]=p.value;
        }
    }
    return 0;
}

extern "C" int g1_body_cost(const mjModel* m,int n,int threads,int floor,
    const double* weights,const double* x,double* value,double* H,double* grad) {
    return evaluate_body(m,n,threads,floor,weights,x,value,H,grad,nullptr);
}

extern "C" int g1_body_clearance(const mjModel* m,int n,int threads,int floor,
    const double* weights,const double* x,double* value,double* H,double* grad,
    const double* margins) {
    return evaluate_body(m,n,threads,floor,weights,x,value,H,grad,margins);
}

extern "C" int g1_body_shaft(const mjModel* m,int n,int threads,int floor,
    const double* weights,const double* x,double* value,double* H,double* grad,
    const double* margins,double shaft) {
    return evaluate_body(m,n,threads,floor,weights,x,value,H,grad,margins,shaft);
}

// Sample seven intermediate joint configurations per control interval.
// Root translation and orientation cancel for all robot self distances.
// This is a differentiable approximation only. The audit uses every
// original physics tick of the real forward integration.
extern "C" int g1_body_sweep(const mjModel* m,int n,int length,int threads,
    const double* x,double scale,double* value,double* H,double* grad) {
    ShaftClearance shaft;
    if(m->nq!=NQ || m->nv!=NV || m->njnt!=30 || length<1 || n%length!=0 ||
       !(scale>0.) || !shaft.init(m)) return 1;
    if(length==1) return 0;
    #pragma omp parallel num_threads(threads)
    {
        Data d(mj_makeData(m),mj_deleteData);
        mju_zero(d->qpos,7);
        d->qpos[3]=1.;
        // Disjoint pairs per pass guarantee deterministic gradient writes.
        for(int parity=0;parity<2;parity++) {
            #pragma omp for schedule(static)
            for(int i=parity;i<n-1;i+=2) {
                if((i+1)%length==0) continue;
                const double* a=x+i*(NQ+NV);
                const double* b=a+NQ+NV;
                Penalty p{0.,H?H+NZ*NZ*i:nullptr,grad?grad+NZ*i:nullptr};
                Penalty q{0.,H?H+NZ*NZ*(i+1):nullptr,grad?grad+NZ*(i+1):nullptr};
                for(int k=1;k<8;k++) {
                    const double t=k/8.;
                    for(int j=7;j<NQ;j++) d->qpos[j]=(1.-t)*a[j]+t*b[j];
                    shaft.update(m,d.get(),H!=nullptr);
                    shaft.apply(m,d.get(),p,scale/std::sqrt(7.),&q,t);
                }
                value[i]+=p.value+q.value;
            }
        }
    }
    return 0;
}
