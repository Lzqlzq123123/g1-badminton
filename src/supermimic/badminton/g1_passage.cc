// A directional gap term for a swinging foot passing its support leg.
// Accumulate derivatives only. The actual feet are driven by the 29 motors.
#include <algorithm>
#include <cmath>
#include <memory>
#include <mujoco/mujoco.h>
#include <omp.h>

extern "C" int g1_passage(const mjModel* m,int n,int threads,const double* feet,
                           double gain,const double* x,double* out,double* H,double* grad) {
    if(m->nq!=36 || m->nv!=35 || n<=0 || threads<=0) return 1;
    int body[2]={-1,-1};
    for(int k=0;k<14;k++) {
        int g=static_cast<int>(feet[k]);
        if(g<0 || g>=m->ngeom) return 2;
        if(k%7==0) body[k/7]=m->geom_bodyid[g];
        if(m->geom_bodyid[g]!=body[k/7]) return 3;
    }
    #pragma omp parallel num_threads(threads)
    {
        std::unique_ptr<mjData,decltype(&mj_deleteData)> d(mj_makeData(m),mj_deleteData);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++) {
            const double* q=x+71*i;
            mju_copy(d->qpos,q,36);
            mj_fwdPosition(m,d.get());
            double centers[6]={};
            for(int k=0;k<14;k++) {
                const int g=static_cast<int>(feet[k]);
                mju_addToScl3(centers+3*(k/7),d->geom_xpos+3*g,1./7.);
            }
            double world[3],local[3],R[9];
            mju_sub3(world,centers,centers+3);
            mju_quat2Mat(R,q+3);
            mju_mulMatTVec3(local,R,world);
            // Pay for crossing primarily when both feet pass the same station.
            // Wider fore-aft and vertical offsets allow cross-court lunges.
            double e=std::min(0.,local[1]-.164+.76*local[0]*local[0]+.62*local[2]*local[2]);
            out[i]=e*e*gain*gain;
            if(!H || e==0.) continue;
            double a[105],b[105],jac[35],normal[3];
            const double slope[3]={1.52*local[0],1.,1.24*local[2]};
            mju_mulMatVec3(normal,R,slope);
            mj_jac(m,d.get(),a,nullptr,centers,body[0]);
            mj_jac(m,d.get(),b,nullptr,centers+3,body[1]);
            mju_subFrom(a,b,105);
            mju_mulMatTVec(jac,a,normal,3,35);
            // The free pelvis and the two centres transform together.
            for(int j=6;j<18;j++) {
                double w=jac[j]*gain*gain;
                grad[99*i+j]+=e*w;
                for(int k=6;k<18;k++) H[(99*i+j)*99+k]+=w*jac[k];
            }
        }
    }
    return 0;
}
