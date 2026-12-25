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
            double lo = 0., hi = 1.;
            A c{}, left = x, right = y;
            // Bracket the interior optimum, then interpolate in log space.
            for (int k = 0; k < 22; k++) {
                fraction = (lo + hi) * .5;
                for (int i = 0; i < 4; i++)
                    c[i] = (1. - fraction) * a[i] + fraction * b[i];
                x = solve(p, c, j);
                if (grad(x) > 0.) {
                    lo = fraction;
                    left = x;
                } else {
                    hi = fraction;
                    right = x;
                }
            }
            const double left_gain = -grad(left), right_gain = -grad(right);
            const double blend = max(0., min(1., -left_gain / max(1.e-300, right_gain - left_gain)));
            fraction = (1. - blend) * lo + blend * hi;
            for (int i = 0; i < 4; i++) {
                double log_left = std::log(left[i] / p[i]);
                x[i] = p[i] * std::exp(log_left + blend * (std::log(right[i] / p[i]) - log_left));
            }
            double denom = sum(x);
            for (auto &u : x)
                u /= denom;
        }
    }
    double gain_a = 0., gain_b = 0.;
    for (int i = 0; i < 4; i++) {
        double t = std::log(x[i] / p[i]);
        gain_a += a[i] * t;
        gain_b += b[i] * t;
    }
    return min(gain_a, gain_b) > 1.e-12 ? x : p;
}

// The audit buffer includes intermediate moments and transfer matrices.
// Inference writes just the four final probabilities.
template <bool Audit>
inline int transport(const Features &f, const double *s, const double *w, double *out,
                     double pad = 0.) {
    const auto &t = f.t;
    A p = read4(s), v{}, u = t, prediction{};
    if constexpr (Audit) {
        std::fill(out, out + 128, 0.);
        std::copy(s, s + 4, out + 8);
    }
    int j = int(std::max_element(s, s + 4) - s);
    p = sm(p);
    A m = p, retained = p;
    if (w[1] > 0.) {
        A a = f.estimate(w + 2), b{};
        for (int i = 0; i < 4; i++) {
            b[i] = (1. - w[0]) * a[i] + w[0] * t[i];
            if constexpr (Audit) {
                double dq = t[i] - f.q[i], dz = t[i] - f.z[i];
                v[i] = t[i] * t[i] + .25 * (dq * dq + dz * dz);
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
            double sent_mean = 0., sent_second = 0.;
            for (int i = 0; i < 4; i++) {
                if constexpr (Audit) {
                    auto ptr = out + 29 + 32 * layer;
                    ptr[i] = m[i];
                    ptr[i + 4] = u[i];
                    ptr[i + 8] = v[i];
                    ptr[i + 12] = retained[i];
                }
                double g = layer ? goal[i] : p[i] + alpha * (goal[i] - p[i]);
                sent[i] = max(m[i] - g, 0.);
                share[i] = max(g - m[i], 0.);
                if constexpr (Audit) {
                    sent_mean += sent[i] * u[i];
                    sent_second += sent[i] * v[i];
                }
            }
            double total = sum(sent), demand = sum(share);
            if (min(total, demand) <= 1.e-15)
                continue;
            for (auto &x : share)
                x /= demand;
            for (int i = 0; i < 4; i++) {
                double left = m[i] - sent[i];
                if constexpr (Audit) {
                    for (int k = 0; k < 4; k++)
                        out[29 + 32 * layer + 16 + 4 * i + k] = sent[i] * share[k];
                    retained[i] *= 1. - sent[i] / m[i];
                }
                m[i] = left + total * share[i];
                if constexpr (Audit) {
                    u[i] = (left * u[i] + sent_mean * share[i]) / m[i];
                    v[i] = (left * v[i] + sent_second * share[i]) / m[i];
                }
            }
        }
    }
    A d{}, neg{}, pos{};
    double mean_shift = 0., mass = 0.;
    for (int i = 0; i < 4; i++) {
        if constexpr (Audit) {
            out[93 + i] = m[i];
            out[97 + i] = u[i];
            out[101 + i] = v[i];
        }
        prediction[i] = p[i] + w[1] * (m[i] - p[i]);
        if (!(prediction[i] > 0.))
            return -26;
        mean_shift += .25 * (d[i] = std::log(prediction[i]) - s[i] + (i == j ? pad : 0.));
    }
    A logits{};

    for (int i = 0; i < 4; i++) {
        double shift = d[i] - mean_shift;
        logits[i] = s[i] + shift;
        if constexpr (Audit) {
            out[i] = logits[i];
            double a = std::sqrt(.75) * shift;
            mass = max(mass, 2 * std::abs(a));
            pos[i] = max(a, 0.);
            neg[i] = max(-a, 0.);
        }
    }
    prediction = sm(logits);
    if constexpr (Audit) {
        out[28] = mass;
        double denom = max(1.e-30, sum(pos));
        for (int i = 0; i < 4; i++) {
            out[4 + i] = prediction[i];
            for (int k = 0; k < 4; k++)
                out[12 + 4 * i + k] = pos[i] * neg[k] / denom;
        }
    } else
        std::copy(prediction.begin(), prediction.end(), out);
    return 0;
}
} // namespace rd26
inline int head26(const double *X, int width, const double *z0, const double *q0, const double *t0,
                  const double *s, const double *w, double *out, double pad) {
    return rd26::transport<true>(shared::Features(X, width, z0, q0, t0), s, w, out, pad);
}
