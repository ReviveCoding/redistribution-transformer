#pragma once
#include <cmath>
#include <algorithm>
#include <array>
namespace shared {
using A = std::array<double, 4>;
using std::max;
using std::min;
inline double logp(double p) { return std::log(max(1.e-30, p)); }
inline double sum(A a) { return a[0] + a[1] + a[2] + a[3]; }
inline A sm(A a) {
    double m = *std::max_element(a.begin(), a.end());
    for (auto &x : a)
        x = std::exp(x - m);
    double s = sum(a);
    for (auto &x : a)
        x /= s;
    return a;
}
inline A read4(const double *x) { return {x[0], x[1], x[2], x[3]}; }
using V = A;
inline V mixture(V a, V b, double f) {
    for (int k = 0; k < 4; k++)
        a[k] = (1. - f) * a[k] + f * b[k];
    return a;
}
inline V average(const double *E, const double *w) {
    V v{};
    for (int i = 0; i < 6; i++)
        for (int k = 0; k < 4; k++)
            v[k] += w[i] * E[4 * i + k];
    return v;
}

// The v0.1a estimate and the residual expert use the same feature order as basis().
struct Features {
    const double *X;
    int d;
    A q, t, z;
    A log_t{}, log_q{}, log_z{};
    Features() : X(nullptr), d(0), q{}, t{}, z{} {}
    Features(const double *x, int n, const double *z0, const double *q0, const double *t0)
        : X(x), d(n), q(read4(q0)), t(read4(t0)), z(sm(read4(z0))) {
        for (int i = 0; i < 4; i++) {
            log_q[i] = logp(q[i]);
            log_t[i] = logp(t[i]);
            log_z[i] = logp(z[i]);
        }
    }
    A estimate(const double *w) const {
        A logits{};
        auto add = [&](double a) {
            for (int i = 0; i < 4; i++)
                logits[i] += w[i] * a;
            w += 4;
        };
        add(1.);
        for (int k = 0; k < 3; k++)
            for (int i = 0; i < d; i++) {
                double u = static_cast<float>(X[i]);
                add(k == 0 ? u : k == 1 ? std::abs(u) : max(0., std::abs(u) - 1.));
            }
        for (A a : {q, t, z})
            for (double u : a)
                add(u);
        for (A a : {log_t, log_q})
            for (double u : a)
                add(.35 * (u - sum(a) * .25));
        for (double u : log_z)
            add(.12 * max(-6., min(6., u - sum(log_z) * .25)));
        for (int i = 0; i < 4; i++)
            add(q[i] - t[i]);
        for (int i = 0; i < 4; i++)
            logits[i] += log_t[i];
        return sm(logits);
    }
};
// The direct control includes equality at each bound and uses its own bisection tolerance.
template <bool Control = false> inline A solve(A p, A c, int j) {
    A y{};
    double h = 1.;
    for (int step = 0; step < 4; step++) {
        double slope = p[j], constant = 0.;
        for (int i = 0; i < 4; i++)
            if (i != j) {
                if (Control ? c[i] >= p[i] * h : c[i] > p[i] * h)
                    slope += p[i];
                else if (Control ? c[i] <= p[i] * h * .25 : c[i] < p[i] * h * .25)
                    slope += p[i] * .25;
                else
                    constant += c[i];
            }
        h = max(1., min(4., (1. - constant) / slope));
    }
    auto at = [&](double scale) {
        for (int i = 0; i < 4; i++)
            y[i] = i == j ? p[i] * scale : max(.25 * scale * p[i], min(p[i] * scale, c[i]));
        return sum(y);
    };
    if (std::abs(at(h) - 1.) > (Control ? 1.e-13 : 2.e-13)) {
        double lo = 1., hi = 4.;
        for (int k = 0; k < (Control ? 54 : 55); k++) {
            double mid = (lo + hi) * .5;
            double total = at(mid);
            if (Control ? total <= 1. : total < 1.)
                lo = mid;
            else
                hi = mid;
        }
        at((lo + hi) * .5);
    }
    return y;
}

inline A locked(A p, A pred, int j, bool keep_tiny = true) {
    double top_mass = pred[j], ratio[4];
    for (int k = 0; k < 4; k++)
        ratio[k] = keep_tiny ? max(std::exp(-1.e-6), p[k] / p[j]) : std::exp(-1.e-6);
    for (int it = 0; it < 3; it++) {
        double denominator = 1., numerator = pred[j];
        for (int k = 0; k < 4; k++)
            if (k != j && pred[k] > top_mass * ratio[k]) {
                denominator += ratio[k];
                numerator += pred[k];
            }
        top_mass = numerator / denominator;
    }
    for (int k = 0; k < 4; k++)
        pred[k] = k == j ? top_mass : min(pred[k], top_mass * ratio[k]);
    return pred;
}
} // namespace shared
