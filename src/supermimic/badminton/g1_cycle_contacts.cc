// Read only the last MuJoCo collision solution. Never integrate or change forces.
#include <mujoco/mujoco.h>
#include <algorithm>

extern "C" int measure_contacts(const mjModel* m, const mjData* d,
                                 int floor, const int* feet, double* out) {
    if (floor < 0 || floor >= m->ngeom) return 1;
    // Left and right force, deepest ground penetration, deepest self penetration,
    // nonfoot geom, self contact pair.
    std::fill_n(out, 4, 0.);
    out[4] = out[5] = out[6] = -1;
    for (int j = 0; j < d->ncon; ++j) {
        const mjContact& c = d->contact[j];
        const int a = c.geom[0], b = c.geom[1];
        if (a != floor && b != floor) {
            if (-c.dist > out[3]) {
                out[3] = -c.dist;
                out[5] = a;
                out[6] = b;
            }
            continue;
        }
        const int part = (a == floor ? b : a);
        if (part < 0 || part >= m->ngeom) continue;
        if (feet[part] < 0) {
            if (-c.dist > out[2]) {
                out[2] = -c.dist;
                out[4] = part;
            }
        } else if (c.efc_address >= 0) {
            mjtNum force[6] = {};
            mj_contactForce(m, d, j, force);
            out[feet[part]] += std::max(0., force[0]);
        }
    }
    return 0;
}

extern "C" int deepest_floor(const mjData* d, int floor, const int* feet, int n, double* depth) {
    int geom = -1;
    *depth = 0.;
    for (int j = 0; j < d->ncon; ++j) {
        const mjContact& c = d->contact[j];
        if (-c.dist <= *depth) continue;
        const int a = c.geom[0], b = c.geom[1];
        const int part = a == floor ? b : (b == floor ? a : -1);
        if (part >= 0 && part < n && feet[part] < 0) {
            geom = part;
            *depth = -c.dist;
        }
    }
    return geom;
}

