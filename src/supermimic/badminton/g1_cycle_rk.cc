// Integrate candidate free flights with the original nonuniform RK4 time grid.
// Matching NumPy's operation order is important near a contact threshold.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#include <cmath>
#include <cstddef>

static inline void acceleration(const double* w, double k, double* a) {
    const double drag = k * std::sqrt((w[0]*w[0] + w[1]*w[1]) + w[2]*w[2]);
    a[0] = 0. - drag*w[0];
    a[1] = 0. - drag*w[1];
    a[2] = -9.81 - drag*w[2];
}

extern "C" void predict_flights(std::size_t n, int steps, const double* initial,
                                const double* time, const double* coef, double* offset, double* final) {
    const double denom = static_cast<double>(steps)*steps;
    for (std::size_t i=0; i<n; ++i) {
        double p[3] = {};
        double v[3] = {initial[i*3], initial[i*3+1], initial[i*3+2]};
        const double k = coef[i];
        for (int j=0; j<steps; ++j) {
            double a[3], b[3], c[3], d[3], u[3], w[3], z[3];
            const double dt = time[i]*((2.*j+1.)/denom);
            acceleration(v, k, a);
            for (int s=0;s<3;++s) u[s] = v[s] + (.5*dt)*a[s];
            acceleration(u, k, b);
            for (int s=0;s<3;++s) w[s] = v[s] + (.5*dt)*b[s];
            acceleration(w, k, c);
            for (int s=0;s<3;++s) z[s] = v[s] + dt*c[s];
            acceleration(z, k, d);
            for (int s=0;s<3;++s) {
                p[s] += (dt/6.)*((v[s]+2.*(u[s]+w[s]))+z[s]);
                v[s] += (dt/6.)*((a[s]+2.*(b[s]+c[s]))+d[s]);
            }
        }
        for (int s=0;s<3;++s) {
            offset[3*i+s] = p[s];
            final[3*i+s] = v[s];
        }
    }
}
