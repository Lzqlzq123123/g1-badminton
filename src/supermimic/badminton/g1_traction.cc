// Contact tracking at pressure centres selected by an earlier native rollout.
// Neither loads nor the measured contact coordinates enter the physical step.
#include <mujoco/mujoco.h>
#include <memory>
#include <cmath>
#include <omp.h>

namespace {
constexpr int Q=36,V=35,N=Q+V,NX=2*V,NZ=NX+29;
using Data=std::unique_ptr<mjData,decltype(&mj_deleteData)>;

// As in the other shooting terms, g and H model half the cost. Use a
// positive Gauss-Newton approximation to the pseudo-Huber curvature.
void accumulate(double* H,double* g,const double* row,double error,double weight) {
    for(int i=0;i<NX;i++) {
        if(row[i]==0.) continue;
        const double d=row[i]*weight;
        g[i]+=d*error;
        for(int j=0;j<NX;j++) H[NZ*i+j]+=d*row[j];
    }
}
}

extern "C" int g1_traction(const mjModel* m,int n,int steps,int threads,
                           const double* settings,const double* support,
                           const double* states,double* value,double* H,double* grad) {
    if(m->nq!=Q || m->nv!=V || steps<=0 || n%steps || (H && !grad)) return 1;
    const double speed=settings[0],height=settings[1],landing=settings[4];
    const double width=.75;
    #pragma omp parallel num_threads(threads)
    {
        Data d(mj_makeData(m),mj_deleteData);
        double point[3],J[3*V],Jdot[3*V],row[NX];
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++) {
            auto* feet=support+10*(i%steps);
            value[i]=0.;
            if(feet[0]==0. && feet[5]==0.) continue;
            auto* q=states+N*i;
            auto* v=q+Q;
            mju_copy(d->qpos,q,Q);
            mju_copy(d->qvel,v,V);
            mj_kinematics(m,d.get());
            mj_comPos(m,d.get());
            if(H) mj_comVel(m,d.get());
            for(int k=0;k<2;k++) {
                const double* a=feet+5*k;
                if(a[0]==0.) continue;
                int body=int(settings[k+2]);
                mju_mulMatVec3(point,d->xmat+9*body,a+1);
                mju_addTo3(point,d->xpos+3*body);
                mj_jac(m,d.get(),J,nullptr,point,body);
                double dz=point[2]-a[4];
                // Soft weights stop a brief impact from dominating the entire step.
                double wz=a[0]*height*height/(.012*.012);
                double hz=std::sqrt(1.+dz*dz/(.024*.024));
                value[i]+=2.*wz*dz*dz/(1.+hz);
                if(H) {
                    mju_copy(row,J+2*V,V);
                    mju_zero(row+V,V);
                    accumulate(H+NZ*NZ*i,grad+NZ*i,row,dz,wz/hz);
                    mj_jacDot(m,d.get(),Jdot,nullptr,point,body);
                }
                // Only slow a descending foot at a loaded or imminent
                // contact. The one-sided residual leaves toe-off unopposed.
                for(int axis=0;axis<(landing>0.?3:2);axis++) {
                    auto* j=J+V*axis;
                    double slip=mju_dot(j,v,V);
                    double w=a[0]*speed*speed/(.34*.34);
                    if(axis==2) {
                        slip+=.62;
                        if(slip>=0.) continue;
                        w=a[0]*landing*landing/(.46*.46);
                    }
                    double h=std::sqrt(1.+slip*slip/(width*width));
                    value[i]+=2.*w*slip*slip/(1.+h);
                    if(!H) continue;
                    mju_copy(row,Jdot+V*axis,V);
                    // Free-joint angular velocities are body-fixed. For
                    // d(Jv)/dq a rotating basis contributes -Jr [omega]x.
                    double delta[3];
                    mju_cross(delta,j+3,v+3);
                    mju_subFrom3(row+3,delta);
                    mju_copy(row+V,j,V);
                    accumulate(H+NZ*NZ*i,grad+NZ*i,row,slip,w/h);
                }
            }
        }
    }
    return 0;
}

// A one-sided swing-foot cost. The seven sole capsules move rigidly with
// each ankle. Differentiate the lower endpoint of the lowest capsule in
// the current trial, without treating its radius as a moment arm.
extern "C" int g1_sole_lift(const mjModel* m,int n,int steps,int threads,
                            const double* settings,const double* target,
                            const double* states,double* value,double* H,double* grad) {
    if(m->nq!=Q || m->nv!=V || steps<=0 || n%steps || (H && !grad)) return 1;
    const double weight=settings[0]*settings[0]/(.014*.014);
    for(int j=1;j<=14;j++) {
        const int g=int(settings[j]);
        if(g<0 || g>=m->ngeom || m->geom_type[g]!=mjGEOM_CAPSULE) return 2;
    }
    #pragma omp parallel num_threads(threads)
    {
        Data d(mj_makeData(m),mj_deleteData);
        double where[3],rotation[9],best[3],J[3*V],row[NX]={};
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++) {
            value[i]=0.;
            const double* z=target+2*(i%steps);
            if(z[0]<=0. && z[1]<=0.) continue;
            mju_copy(d->qpos,states+N*i,Q);
            mj_kinematics(m,d.get());
            if(H) mj_comPos(m,d.get());
            for(int foot=0;foot<2;foot++) {
                if(z[foot]<=0.) continue;
                double gap=0.;
                int body=-1;
                for(int k=0;k<7;k++) {
                    const int g=int(settings[1+7*foot+k]);
                    const int b=m->geom_bodyid[g];
                    mj_local2Global(d.get(),where,rotation,m->geom_pos+3*g,m->geom_quat+4*g,
                                    b,0);
                    const double a=-std::copysign(m->geom_size[3*g+1],rotation[8]);
                    const double delta=where[2]+a*rotation[8]-m->geom_size[3*g]-z[foot];
                    if(delta>=gap) continue;
                    gap=delta;
                    body=b;
                    for(int j=0;j<3;j++) best[j]=where[j]+a*rotation[3*j+2];
                }
                if(body<0) continue;
                value[i]+=weight*gap*gap;
                if(H) {
                    mj_jac(m,d.get(),J,nullptr,best,body);
                    mju_copy(row,J+2*V,V);
                    accumulate(H+NZ*NZ*i,grad+NZ*i,row,gap,weight);
                }
            }
        }
    }
    return 0;
}
