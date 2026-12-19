// Short, causal prediction of a motor command around the moving string plane.
// The caller passes an independent mjData. This never steps the live plant.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr int NQ=36,NV=35,NU=29,NS=20;
constexpr double plane=.017,cork=.013;
inline void surface(const mjModel* m,mjData* d,int site,double sign,
                    const double* b,double* offset,double* normal) {
    const double* R=d->site_xmat+9*site;
    double y[3];
    mju_sub3(y,b,d->site_xpos+3*site);
    mju_mulMatTVec3(offset,R,y);
    for(int a=0;a<3;a++) normal[a]=sign*R[3*a+2];
    offset[2]=sign*offset[2]-plane;
}
inline void write_estimate(const mjModel* m,mjData* d,int site,double sign,
                           const double* b,double stamp,double* dst) {
    mj_fwdPosition(m,d);
    double off[3],n[3],contact[3],jac[3*NV],face[3],row[NV],inv[NV];
    surface(m,d,site,sign,b,off,n);
    for(int i=0;i<3;i++) contact[i]=b[i]-cork*n[i];
    mj_jac(m,d,jac,nullptr,contact,m->site_bodyid[site]);
    mju_mulMatVec(face,jac,d->qvel,3,NV);
    mju_mulMatTVec(row,jac,n,3,NV);
    mj_solveM(m,d,inv,row,1);
    double inverse=mju_dot(row,inv,NV);
    double speed=mju_dot3(n,face)-mju_dot3(n,b+3);
    // Even for an off-centre prediction, provide a *virtual* exit vector
    // for the learning signal. Physical contacts are checked elsewhere.
    dst[0]=off[2]; dst[1]=off[0]; dst[2]=off[1];
    for(int i=0;i<3;i++) {
        dst[3+i]=b[3+i]+1.72*speed*n[i]/(1.+.005*inverse);
        dst[6+i]=n[i]; dst[9+i]=face[i];
    }
    dst[12]=stamp; dst[13]=speed; dst[14]=inverse;
}
}

// Evaluate short candidate commands for one measured initial state. No
// position or velocity after this state is supplied by the simulator.
static int simulate_probe(const mjModel* m,mjData* d,int site,double sign,
    int count,int ticks,const double* act,const double* x,const double* q,
    const double* v,const double* K,const double* u,const double* cap,
    const double* flight,double* out,int elbow,double* arm) {
    if(arm && (elbow<3 || elbow+3>=NU)) return -3;
    if(elbow<0 || elbow>=NU || m->nq!=NQ || m->nv!=NV || m->nu!=NU || m->na || count<=0 ||
       ticks<=0 || site<0 || site>=m->nsite) return -1;
    for(int j=0;j<NU;j++) if(!(act[j]>=0. && act[j]<NU)) return -2;
    for(int a=0;a<count;a++) {
        mj_resetData(m,d);
        mju_copy(d->qpos,x,NQ);
        mju_copy(d->qvel,x+NQ,NV);
        double best=std::numeric_limits<double>::infinity(),previous=0.;
        double oldq[NQ],oldv[NV],dx[2*NV],du[NU],bestq[NQ],bestv[NV];
        int nearest=-1;
        double* dst=out+a*17;
        // Optional measured peak across the remaining seven arm joints.
        double* report=arm ? arm+a*28 : nullptr;
        if(report) {
            for(int i=0;i<7;i++) report[14+i]=report[21+i]=d->qpos[7+elbow-3+i];
        }
        // Ignore early passes. The very last tick is after nominal impact.
        for(int h=0;h<=ticks*NS;h++) {
            if(report) {
                for(int i=0;i<7;i++) {
                    const double angle=d->qpos[7+elbow-3+i];
                    report[14+i]=std::min(report[14+i],angle);
                    report[21+i]=std::max(report[21+i],angle);
                }
            }
            if(h>=std::max(0,(ticks-3)*NS)) {
                const double* b=flight+h*6;
                mj_kinematics(m,d);
                // mj_kinematics refreshes body transforms, not the sites.
                int body=m->site_bodyid[site];
                double p[3],rel[3];
                const double* r=d->xmat+body*9;
                mju_mulMatVec3(p,r,m->site_pos+3*site);
                mju_addTo3(p,d->xpos+body*3);
                mju_sub3(rel,b,p);
                double along=sign*(rel[0]*r[2]+rel[1]*r[5]+rel[2]*r[8])-plane;
                if(previous>0. && along<=0.) {
                    const double w=previous/(previous-along);
                    double ball[6];
                    for(int j=0;j<NQ;j++) d->qpos[j]=oldq[j]+w*(d->qpos[j]-oldq[j]);
                    mju_normalize4(d->qpos+3);
                    for(int j=0;j<NV;j++) d->qvel[j]=oldv[j]+w*(d->qvel[j]-oldv[j]);
                    for(int j=0;j<6;j++) ball[j]=b[j-6]+w*(b[j]-b[j-6]);
                    write_estimate(m,d,site,sign,ball,h-1.+w-(ticks-1)*NS,dst);
                    nearest=-1;
                    break;
                }
                if(std::abs(along)<best) {
                    best=std::abs(along);
                    nearest=h;
                    mju_copy(bestq,d->qpos,NQ);
                    mju_copy(bestv,d->qvel,NV);
                }
                if(h==ticks*NS) break;
                previous=along;
                mju_copy(oldq,d->qpos,NQ);
                mju_copy(oldv,d->qvel,NV);
            }
            if(h%NS==0) {
                int i=h/NS;
                mj_differentiatePos(m,dx,1.,q+i*NQ,d->qpos);
                mju_sub(dx+NV,d->qvel,v+i*NV,NV);
                mju_mulMatVec(du,K+i*NU*2*NV,dx,NU,2*NV);
                for(int j=0;j<NU;j++)
                    d->ctrl[int(act[j])]=u[(a*ticks+i)*NU+j]+std::clamp(du[j],-cap[j],cap[j]);
            }
            mj_step(m,d);
        }
        if(nearest>=0) {
            mju_copy(d->qpos,bestq,NQ);
            mju_copy(d->qvel,bestv,NV);
            write_estimate(m,d,site,sign,flight+6*nearest,nearest-(ticks-1)*NS,dst);
        }
        // At the actual estimated plane crossing, before contact recoil.
        // The elbow position and rate expose the remaining braking distance.
        if(report) {
            mju_copy(report,d->qpos+7+elbow-3,7);
            mju_copy(report+7,d->qvel+6+elbow-3,7);
        }
        dst[15]=d->qpos[7+elbow];
        dst[16]=d->qvel[6+elbow];
        if(d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number ||
           d->warning[mjWARN_BADQACC].number) return a+1;
    }
    return 0;
}

extern "C" int cycle_probe(const mjModel* m,mjData* d,int site,double sign,
    int count,int ticks,const double* act,const double* x,const double* q,
    const double* v,const double* K,const double* u,const double* cap,
    const double* flight,double* out,int elbow) {
    return simulate_probe(m,d,site,sign,count,ticks,act,x,q,v,K,u,cap,flight,out,elbow,nullptr);
}

extern "C" int cycle_probe_arm(const mjModel* m,mjData* d,int site,double sign,
    int count,int ticks,const double* act,const double* x,const double* q,
    const double* v,const double* K,const double* u,const double* cap,
    const double* flight,double* out,int elbow,double* report) {
    if(!report) return -4;
    return simulate_probe(m,d,site,sign,count,ticks,act,x,q,v,K,u,cap,flight,out,elbow,report);
}
