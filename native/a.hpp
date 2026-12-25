#pragma once
#include "../common/native/math.hpp"
namespace rd26 {
using namespace shared;
inline A robust(A p, A a, A b, int j, double &fraction) {
    A x = solve(p, a, j);
    auto grad = [&](A r) {
        double g = 0.;
        for (int i = 0; i < 4; i++)
            g += (b[i] - a[i]) * (-std::log(r[i] / p[i]));
        return g;
    };
    fraction = 0.;
    if (grad(x) > 1.e-14) {
        A y = solve(p, b, j);
        if (grad(y) >= -1.e-14) {
            x = y;
            fraction = 1.;
        } else {
            double l = 0., r = 1.;
            A c{}, left = x, right = y;
            for (int k = 0; k < 22; k++) {
                fraction = (l + r) * .5;
                for (int i = 0; i < 4; i++)
                    c[i] = (1. - fraction) * a[i] + fraction * b[i];
                x = solve(p, c, j);
                if (grad(x) > 0.) {
                    l = fraction;
                    left = x;
                } else {
                    r = fraction;
                    right = x;
                }
            }
            double gl = -grad(left), gr = -grad(right),
                   k = max(0., min(1., -gl / max(1.e-300, gr - gl)));
            fraction = (1. - k) * l + k * r;
            for (int i = 0; i < 4; i++) {
                double a0 = std::log(left[i] / p[i]);
                x[i] = p[i] * std::exp(a0 + k * (std::log(right[i] / p[i]) - a0));
            }
            double denom = sum(x);
            for (auto &u : x)
                u /= denom;
        }
    }
    double U = 0., V = 0.;
    for (int i = 0; i < 4; i++) {
        double t = std::log(x[i] / p[i]);
        U += a[i] * t;
        V += b[i] * t;
    }
    return min(U, V) > 1.e-12 ? x : p;
}

// Keeping the full trace is optional. Inference exposes only the four probabilities.
template <bool Audit>
inline int transport(const Features &f, const double *s, const double *w, double *out,
                     double pad = 0.) {
    const auto &t = f.t;
    A p = read4(s), v{}, u = t, newp{};
    if constexpr (Audit) {
        std::fill(out, out + 128, 0.);
        std::copy(s, s + 4, out + 8);
    }
    int j = int(std::max_element(s, s + 4) - s);
    p = sm(p);
    A m = p, ret = p;
    if (w[1] > 0.) {
        A a = f.estimate(w + 2), b{};
        for (int i = 0; i < 4; i++) {
            b[i] = (1. - w[0]) * a[i] + w[0] * t[i];
            if constexpr (Audit) {
                double l = t[i] - f.q[i], r = t[i] - f.z[i];
                v[i] = t[i] * t[i] + .25 * (l * l + r * r);
            }
        }
        double fraction;
        A goal = robust(p, a, b, j, fraction);
        double alpha = 2. / (2. + goal[j] / p[j]);
        if constexpr (Audit) {
            out[105] = fraction;
            out[106] = alpha;
        }
        for (int layer = 0; layer < 2; layer++) {
            A sent{}, share{};
            double su = 0., sv = 0.;
            for (int i = 0; i < 4; i++) {
                if constexpr (Audit) {
                    auto ptr = out + 29 + 32 * layer;
                    ptr[i] = m[i];
                    ptr[i + 4] = u[i];
                    ptr[i + 8] = v[i];
                    ptr[i + 12] = ret[i];
                }
                double g = layer ? goal[i] : p[i] + alpha * (goal[i] - p[i]);
                sent[i] = max(m[i] - g, 0.);
                share[i] = max(g - m[i], 0.);
                if constexpr (Audit) {
                    su += sent[i] * u[i];
                    sv += sent[i] * v[i];
                }
            }
            double total = sum(sent), D = sum(share);
            if (min(total, D) <= 1.e-15)
                continue;
            for (auto &x : share)
                x /= D;
            for (int i = 0; i < 4; i++) {
                double left = m[i] - sent[i];
                if constexpr (Audit) {
                    for (int k = 0; k < 4; k++)
                        out[29 + 32 * layer + 16 + 4 * i + k] = sent[i] * share[k];
                    ret[i] *= 1. - sent[i] / m[i];
                }
                m[i] = left + total * share[i];
                if constexpr (Audit) {
                    u[i] = (left * u[i] + su * share[i]) / m[i];
                    v[i] = (left * v[i] + sv * share[i]) / m[i];
                }
            }
        }
    }
    A d{}, neg{}, pos{};
    double avg = 0., mass = 0.;
    for (int i = 0; i < 4; i++) {
        if constexpr (Audit) {
            out[93 + i] = m[i];
            out[97 + i] = u[i];
            out[101 + i] = v[i];
        }
        newp[i] = p[i] + w[1] * (m[i] - p[i]);
        if (!(newp[i] > 0.))
            return -26;
        avg += .25 * (d[i] = std::log(newp[i]) - s[i] + (i == j ? pad : 0.));
    }
    A logits{};

    for (int i = 0; i < 4; i++) {
        double l = d[i] - avg;
        logits[i] = s[i] + l;
        if constexpr (Audit) {
            out[i] = logits[i];
            double a = std::sqrt(.75) * l;
            mass = max(mass, 2 * std::abs(a));
            pos[i] = max(a, 0.);
            neg[i] = max(-a, 0.);
        }
    }
    newp = sm(logits);
    if constexpr (Audit) {
        out[28] = mass;
        double denom = max(1.e-30, sum(pos));
        for (int i = 0; i < 4; i++) {
            out[4 + i] = newp[i];
            for (int k = 0; k < 4; k++)
                out[12 + 4 * i + k] = pos[i] * neg[k] / denom;
        }
    } else
        std::copy(newp.begin(), newp.end(), out);
    return 0;
}
} // namespace rd26
inline int head26(const double *X, int width, const double *z0, const double *q0, const double *t0,
                  const double *s, const double *w, double *out, double pad) {
    return rd26::transport<true>(shared::Features(X, width, z0, q0, t0), s, w, out, pad);
}
