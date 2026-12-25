#pragma once
#include "../common/native/guard.hpp"
#include "../common/native/experts.hpp"
namespace replay28 {
using namespace shared;
inline V levy(V p, V c, V alt, int lock, double cap, int power, double cost) {
    double weight = power == 1 ? cost : cost * cost * cost, gross = 0.;
    V charge{};
    // Enumerate only non-empty subsets of unlocked classes in ascending order.
    const unsigned allowed = 15u & ~static_cast<unsigned>(lock);
    for (unsigned mask = (-allowed) & allowed; mask; mask = (mask - allowed) & allowed) {
        double u = 0., v = 0., r = 0.;
        for (unsigned left = mask; left; left &= left - 1) {
            const int i = __builtin_ctz(left);
            u += p[i];
            v += c[i];
            r += alt[i];
        }
        v = std::max(v, r);
        if (v >= u)
            continue;
        double d = std::min(cap, (u - v) / (u * (1 - v)));
        double gain = std::max(0., -std::log1p(-d * u) + std::log1p(-d) * v);
        double w = power == 1 ? gain : gain * gain * gain;
        double step = d * w / (1. - d * u);
        weight += w;
        gross += u * step;
        for (unsigned left = mask; left; left &= left - 1)
            charge[__builtin_ctz(left)] += step;
    }
    for (int k = 0; k < 4; k++)
        p[k] *= 1. + gross / weight - charge[k] / weight;
    return p;
}
// A first transfer has two candidate feedback strengths. Its support and
// six messages are shared by both evaluations.
struct Feedback {
    V mid;
    int lock;
    double size;
    double message[6];
};

inline Feedback feedback(V p, V mid, int j, const double *E, int mode) {
    V a{}, b{};
    int send[4], receive[4], ns = 0, nr = 0, lock = 1 << j;
    for (int i = 0; i < 4; i++) {
        if (p[i] > mid[i]) {
            a[i] = p[i] - mid[i];
            send[ns++] = i;
        }
        if (p[i] < mid[i]) {
            b[i] = mid[i] - p[i];
            receive[nr++] = i;
            lock |= 1 << i;
        }
    }
    double sa = sum(a), sb = sum(b), size = std::min(sa, sb);
    Feedback info{mid, lock, size, {}};
    if (size > 0. && mode != 3) {
        for (int i = 0; i < 4; i++) {
            a[i] /= sa;
            b[i] /= sb;
        }
        // There are at most three nonzero transfers between disjoint
        // sender and receiver supports on four nodes. Keep lexicographic order.
        struct Edge {
            int from, to;
            double mass;
        };
        Edge edges[4];
        int count = 0;
        if (mode == 0) {
            V A = a, B = b;
            for (int u = 0; u < ns; u++)
                for (int v = 0; v < nr; v++) {
                    int i = send[u], k = receive[v];
                    double amount = std::min(A[i], B[k]);
                    if (amount > 0)
                        edges[count++] = {i, k, amount};
                    A[i] -= amount;
                    B[k] -= amount;
                }
        }
        for (int e = 0; e < 6; e++) {
            V l{}, r{};
            for (int i = 0; i < 4; i++) {
                double v = E[4 * e + i], s = (v - p[i]) / (v + p[i]);
                l[i] = std::max(0., -s);
                r[i] = std::max(0., s);
            }
            double msg = 0.;
            if (mode == 0) {
                for (int h = 0; h < count; h++) {
                    const auto &edge = edges[h];
                    msg += l[edge.from] * edge.mass * r[edge.to];
                }
            } else {
                double u = 0., v = 0.;
                for (int i = 0; i < 4; i++) {
                    u += a[i] * l[i];
                    v += b[i] * r[i];
                }
                msg = u * v;
                if (mode == 1 && ns == 2 && nr == 2) {
                    double A = a[send[0]], B = b[receive[0]];
                    msg += (std::min(A, B) - A * B) * (l[send[0]] - l[send[1]]) *
                           (r[receive[0]] - r[receive[1]]);
                }
            }
            info.message[e] = msg;
        }
    }
    return info;
}

inline V second(const Feedback &info, V c, const double *E, const double *prior, double cap, int power,
                double beta, double eta, int mode) {
    V h = c;
    const auto &mid = info.mid;
    if (info.size > 0. && mode != 3) {
        double total = 0., w[6];
        for (int e = 0; e < 6; e++) {
            w[e] = prior[e] * std::exp(eta * info.message[e] * info.size / (info.size + .005));
            total += w[e];
        }
        for (int i = 0; i < 6; i++)
            w[i] /= total;
        h = average(E, w);
    }
    return mixture(mid, levy(mid, h, c, info.lock, cap, power, mode == 3 && eta == 8. ? .003 : .001),
                   beta);
}
inline V relay(V p, V c, int j, const double *E, const double *w, const double *theta, int mode) {
    const double cap = theta[1], beta = theta[3];
    const int power = static_cast<int>(theta[2]);
    const V mid = mixture(p, levy(p, c, c, 1 << j, cap, power, .001), beta);
    return second(feedback(p, mid, j, E, mode), c, E, w, cap, power, beta, theta[4], mode);
}
inline V projected(V p, V c, int j, const double *theta, int mode) {
    double e = theta[1] == .25  ? .8
               : theta[1] == .5 ? 1.
                                : 1.2,
           f = theta[2] > 0 ? .04 : 0., b = theta[4];
    for (auto &v : c)
        v = e * std::log((1. - f) * v + f * .25) + (theta[3] == 1 ? 0. : .11) * (v - .25);
    c = sm(c);
    if (mode == 4)
        return mixture(p, solve<true>(p, c, j), b);
    if (mode == 6)
        return mixture(p, c, b);

    V x = locked(p, c, j, false);
    for (int i = 0; i < 4; i++)
        x[i] = std::log(x[i] / p[i]);
    double mean = .25 * sum(x), norm = 0.;
    for (double &v : x) {
        v -= mean;
        norm += v * v;
    }
    double t = b / std::max(1., std::sqrt(norm) / std::log(4.));
    for (int i = 0; i < 4; i++)
        x[i] = std::log(p[i]) + t * x[i];
    return sm(x);
}

inline void from_experts(V p, int j, const double *E, const double *mix, const double *theta, int mode,
                         double *out) {
    V y = p;
    double beta = theta[mode <= 3 ? 3 : 4];
    if (beta > 0.) {
        double w[6];
        for (int i = 0; i < 6; i++)
            w[i] = (i == 5 ? 0. : .2);
        if (theta[0] > 0.)
            for (int i = 0; i < 6; i++)
                w[i] = .5 * (w[i] + mix[i]);
        auto c = average(E, w);
        y = mode <= 3 ? relay(p, c, j, E, w, theta, mode) : projected(p, c, j, theta, mode);
    }
    std::copy(y.begin(), y.end(), out + 5);
#ifdef DIRECT_CONTROL
    if (mode >= 1 && mode <= 4) {
        // No transport in the direct controls. Apply the identical deployment intervals.
        double base = std::log(y[j] / p[j]), z = 0.;
        for (int i = 0; i < 4; i++) {
            double g =
                i == j ? 0. : std::clamp(base - std::log(y[i] / p[i]), 1.e-5, std::log(4.) - 1.e-5);
            out[i] = p[i] * std::exp(-g);
            z += out[i];
        }
        for (int i = 0; i < 4; i++)
            out[i] /= z;
        out[4] = 0.;
        return;
    }
#endif
    if (mode <= 4)
        guarded(p.data(), y.data(), 1.e-5, out, nullptr);
    else {
        std::copy(y.begin(), y.end(), out);
        out[4] = 0.;
    }
}

} // namespace replay28
// Retain the stand-alone entry point for the original control experiments.
extern "C" void predict28full(const double *X, int n, const double *b, const double *p0,
                              const double *params, const double *mix, const double *theta, int mode,
                              double *out) {
    double E[24] = {};
    if (theta[mode <= 3 ? 3 : 4] > 0.)
        expert28(X, n, b + 128, b + 132, b + 136, params, E);
    replay28::from_experts(shared::read4(p0), std::max_element(p0, p0 + 4) - p0, E, mix, theta, mode,
                           out);
}
