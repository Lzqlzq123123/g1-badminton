// Distance loss for offline free-arm training, using private kinematics only.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <memory>
#include <omp.h>

extern "C" int guard_gap(const mjModel* m, int batch, int ticks, int count, int threads,
                         const double* pairs, const double* q, double* out) {
    if (!m || m->nq!=36 || batch<1 || ticks<1 || count<1 || threads<1) return 1;
    for (int i=0; i<count*2; i++)
        if (pairs[i]<0 || pairs[i]>=m->ngeom) return 2;
    #pragma omp parallel num_threads(threads)
    {
        std::unique_ptr<mjData,decltype(&mj_deleteData)> d(mj_makeData(m),mj_deleteData);
        #pragma omp for schedule(static)
        for (int i=0; i<batch; i++) {
            double best=.09;
            for (int j=0; j<ticks; j++) {
                mju_copy(d->qpos,q+(i*ticks+j)*36,36);
                mj_kinematics(m,d.get());
                for (int k=0; k<2*count; k++) {
                    const int g=pairs[k];
                    mj_local2Global(d.get(),d->geom_xpos+3*g,d->geom_xmat+9*g,
                                   m->geom_pos+3*g,m->geom_quat+4*g,
                                   m->geom_bodyid[g],m->geom_sameframe[g]);
                }
                for (int k=0; k<count; k++) {
                    best=std::min(best,mj_geomDistance(m,d.get(),pairs[2*k],pairs[2*k+1],.09,nullptr));
                }
            }
            out[i]=best;
        }
    }
    return 0;
}
