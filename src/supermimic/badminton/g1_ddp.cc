// Short horizon multiple shooting on the actual MuJoCo G1.
// No external forces, no welded feet and no floating-base control.
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <omp.h>
#include <memory>
#include <vector>

namespace {
constexpr int NQ=36,NV=35,NX=2*NV,NU=29,NZ=NX+NU,NR=NQ+NV;
using Arr=Eigen::MatrixXd;
using Row=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
using Vec=Eigen::VectorXd;
using Eigen::Map;
using Data=std::unique_ptr<mjData,decltype(&mj_deleteData)>;

void tangent(const mjModel* m,double* dest,const double* q,const double* v,
             const double* otherQ,const double* otherV) {
    mj_differentiatePos(m,dest,1.,q,otherQ);
    mju_sub(dest+NV,otherV,v,NV);
}

void power(Arr& dest,Arr base,int n) {
    dest.setIdentity();
    while(n) {
        if(n&1) dest=base*dest;
        n>>=1;
        if(n) base=base*base;
    }
}
}

extern "C" void g1_diff(const mjModel* m,int n,const double* x,const double* y,double* dx) {
    for(int i=0;i<n;i++)
        tangent(m,dx+i*NX,x+i*NR,x+i*NR+NQ,y+i*NR,y+i*NR+NQ);
}

// Linearize a held command on one or more subintervals. The endpoint
// always uses all of the actual physics substeps. This approximation
// affects the search direction only, never the value of a rollout.
// Negative pieces additionally subdivide at contact-set transitions.
extern "C" int g1_dynamics(const mjModel* m,int n,int threads,int pieces,
    const double* actuator,const double* q,const double* v,const double* u,
    const double* steps,double eps,double* F,double* end) {
    int failure=0;
    #pragma omp parallel num_threads(threads) reduction(max:failure)
    {
        Data d(mj_makeData(m),mj_deleteData);
        Row A(NX,NX),B(NX,NU);
        Arr block(NZ,NZ),accum(NZ,NZ),part(NZ,NZ);
        std::vector<int> boundaries;
        std::vector<std::pair<int,int>> active,previous;
        std::vector<double> trace;
        constexpr int width=NR+NV;
        #pragma omp for schedule(dynamic,2)
        for(int i=0;i<n;i++) {
            int h=static_cast<int>(steps[i]);
            int sections=std::min(std::abs(pieces),h);
            mj_resetData(m,d.get());
            mju_copy(d->qpos,q+i*NQ,NQ);
            mju_copy(d->qvel,v+i*NV,NV);
            for(int j=0;j<NU;j++) d->ctrl[int(actuator[j])]=u[i*NU+j];
            if(pieces<0) {
                // Sample FD from the middle of each *actual* contact mode.
                // A midpoint taken over an entire step can apply a landing
                // impulse for all 20 substeps, or miss it completely.
                trace.resize(h*width);
                boundaries.clear();
                boundaries.push_back(0);
                int next=1;
                for(int tick=0;tick<h;tick++) {
                    double* row=trace.data()+tick*width;
                    mju_copy(row,d->qpos,NQ);
                    mju_copy(row+NQ,d->qvel,NV);
                    mju_copy(row+NR,d->qacc_warmstart,NV);
                    mj_step(m,d.get());
                    // mj_step retained the contacts used in the step.
                    active.clear();
                    for(int c=0;c<d->ncon;c++) {
                        const auto& con=d->contact[c];
                        if(con.efc_address>=0)
                            active.emplace_back(con.geom[0],con.geom[1]);
                    }
                    const bool edge=tick==h*next/sections;
                    if(edge || (tick && active!=previous)) boundaries.push_back(tick);
                    if(edge) ++next;
                    active.swap(previous);
                }
                mju_copy(end+i*NR,d->qpos,NQ);
                mju_copy(end+i*NR+NQ,d->qvel,NV);
                boundaries.push_back(h);
                sections=int(boundaries.size())-1;
            }
            accum.setIdentity();
            int tick=0;
            for(int j=0;j<sections;j++) {
                int lo=pieces<0 ? boundaries[j] : h*j/sections;
                int hi=pieces<0 ? boundaries[j+1] : h*(j+1)/sections;
                int mid=(lo+hi)/2;
                if(pieces<0) {
                    const double* row=trace.data()+mid*width;
                    mju_copy(d->qpos,row,NQ);
                    mju_copy(d->qvel,row+NQ,NV);
                    mju_copy(d->qacc_warmstart,row+NR,NV);
                    d->time=mid*m->opt.timestep;
                } else while(tick<mid) {mj_step(m,d.get());tick++;}
                // Use the independent FD state. mjd_transitionFD changes
                // intermediate pipeline data in addition to the integration state.
                double warm[NV];
                mju_copy(warm,d->qacc_warmstart,NV);
                mjd_transitionFD(m,d.get(),eps,false,A.data(),B.data(),nullptr,nullptr);
                mju_copy(d->qacc_warmstart,warm,NV);
                block.setIdentity();
                block.topLeftCorner(NX,NX)=A;
                for(int k=0;k<NU;k++) block.col(NX+k).head(NX)=B.col(int(actuator[k]));
                power(part,block,hi-lo);
                accum=part*accum;
            }
            if(pieces>=0) {
                while(tick<h) {mj_step(m,d.get());tick++;}
                mju_copy(end+i*NR,d->qpos,NQ);
                mju_copy(end+i*NR+NQ,d->qvel,NV);
            }
            if(!accum.allFinite()) failure=i+1;
            Map<Row>(F+i*NX*NZ,NX,NZ)=accum.topRows(NX);
        }
    }
    return failure;
}

extern "C" int g1_riccati(int n,int nx,int nu,const double* F,const double* g,
    const double* H,const double* c,double* gain,double* shift) {
    const int nz=nx+nu;
    Arr P=Map<const Row>(H+n*nz*nz,nz,nz).topLeftCorner(nx,nx);
    Vec p=Map<const Vec>(c+n*nz,nx);
    Arr Q(nz,nz);
    Vec grad(nz);
    for(int i=n-1;i>=0;i--) {
        Map<const Row> A(F+i*nx*nz,nx,nz);
        Map<const Vec> b(g+i*nx,nx);
        Q=Map<const Row>(H+i*nz*nz,nz,nz);
        Q.noalias()+=A.transpose()*P*A;
        grad=Map<const Vec>(c+i*nz,nz);
        grad.noalias()+=A.transpose()*(P*b+p);
        Eigen::LLT<Arr> solve(Q.bottomRightCorner(nu,nu));
        if(solve.info()!=Eigen::Success) return i+1;
        Map<Row> K(gain+i*nu*nx,nu,nx);
        Map<Vec> k(shift+i*nu,nu);
        K=solve.solve(-Q.bottomLeftCorner(nu,nx));
        k=solve.solve(-grad.tail(nu));
        p=grad.head(nx)+Q.topRightCorner(nx,nu)*k;
        P=Q.topLeftCorner(nx,nx)+Q.topRightCorner(nx,nu)*K;
        P=(.5*(P+P.transpose())).eval();
    }
    return 0;
}

extern "C" int g1_shoot(const mjModel* m,int n,int batch,int threads,int separate,
    const double* actuator,const double* state,const double* initial_warm,
    const double* X,const double* U,const double* steps,const double* K,
    const double* shift,const double* alpha,const double* cap,const double* recoil,
    double* xo,double* uo,double* wo) {
    int failure=0;
    #pragma omp parallel num_threads(threads) reduction(max:failure)
    {
        Data d(mj_makeData(m),mj_deleteData);
        Vec dx(NX),du(NU);
        #pragma omp for schedule(dynamic,1)
        for(int b=0;b<batch;b++) {
            // Bit one gives each candidate a different nominal gait.
            // Initial position, velocity and all joint limits stay common.
            const double* ref=X+((separate&2)?b*(n+1)*NR:0);
            auto* x=xo+b*(n+1)*NR;
            auto* u=uo+b*n*NU;
            auto* warm=wo+b*(n+1)*NV;
            mj_resetData(m,d.get());
            mju_copy(d->qpos,state,NQ);
            mju_copy(d->qvel,state+NQ,NV);
            mju_copy(d->qacc_warmstart,initial_warm,NV);
            mju_copy(x,state,NR);
            mju_copy(warm,initial_warm,NV);
            for(int i=0;i<n;i++) {
                tangent(m,dx.data(),ref+i*NR,ref+i*NR+NQ,d->qpos,d->qvel);
                du.noalias()=Map<const Row>(K+i*NU*NX,NU,NX)*dx;
                du+=alpha[b]*Map<const Vec>(shift+i*NU,NU);
                for(int j=0;j<NU;j++) {
                    double value=U[((separate&1)?b*n*NU:0)+i*NU+j]+std::clamp(du[j],-cap[j],cap[j]);
                    u[i*NU+j]=value;
                    d->ctrl[int(actuator[j])]=value;
                }
                // Optional nominal recoil in the optimizer only. The duel
                // applies the impulse from the actual contact, if any.
                mju_addTo(d->qvel,recoil+i*NV,NV);
                for(int j=0;j<int(steps[i]);j++) mj_step(m,d.get());
                mju_copy(x+(i+1)*NR,d->qpos,NQ);
                mju_copy(x+(i+1)*NR+NQ,d->qvel,NV);
                mju_copy(warm+(i+1)*NV,d->qacc_warmstart,NV);
                if(d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number ||
                   d->warning[mjWARN_BADQACC].number) failure=b+1;
            }
        }
    }
    return failure;
}
