#pragma once
#include <algorithm>
#include <cmath>
// Optional interoperability check only. Only the oracle branch is passed an archive anchor.
// Clamp the winner-vs-i log-odds change strictly inside both budget limits.
extern "C" void guarded(const double *p, const double *y, double eps, double *out,
                        const double *anchor) {
    int j = std::max_element(p, p + 4) - p;
    const double k = std::log(y[j] / p[j]);
    double total = 0., tmp[4], old[4];
    for (int i = 0; i < 4; i++) {
        double v = k - std::log(y[i] / p[i]);
        double lo = eps, hi = std::log(4.) - eps;
        if (anchor) {
            double mismatch = std::log(p[j] / anchor[j]) - std::log(p[i] / anchor[i]);
            lo = std::max(lo, -mismatch);
            hi = std::min(hi, std::log(4.) - mismatch);
            if (lo > hi) {
                out[4] = 1.;
                return;
            }
        }
        double delta = i == j ? 0. : std::clamp(v, lo, hi);
        tmp[i] = p[i] * std::exp(-delta);
        total += tmp[i];
        old[i] = p[i];
    }
    for (double &x : tmp)
        x /= total;
    double alpha = 2. / (2. + tmp[j] / p[j]), maxsend = 0.;
    for (int l = 0; l < 2; l++) {
        double sent[4], receive[4], s = 0., r = 0.;
        for (int i = 0; i < 4; i++) {
            double x = l ? tmp[i] : p[i] + alpha * (tmp[i] - p[i]);
            sent[i] = std::max(old[i] - x, 0.);
            receive[i] = std::max(x - old[i], 0.);
            s += sent[i];
            r += receive[i];
            maxsend = std::max(maxsend, sent[i] / old[i]);
        }
        // The two totals agree analytically but summation noise can dwarf
        // tiny recipients. Reconcile the residual by recipient proportion.
        if (std::abs(s - r) > 1.e-12) {
            out[4] = 1.;
            return;
        }
        for (int i = 0; i < 4; i++) {
            double share = r > 0. ? receive[i] / r : 0.;
            double got = s * share;
            got += receive[i] - got;
            old[i] = (old[i] - sent[i]) + got;
        }
    }
    std::copy(old, old + 4, out);
    out[4] = maxsend;
}
