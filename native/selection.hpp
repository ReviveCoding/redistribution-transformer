#pragma once
#include "c.hpp"

namespace rdt_selection {
using namespace shared;
// The projected cumulative policy uses log margins relative to the original reference.
inline double probability(V v, int target, const double *ceiling) {
    if (!ceiling)
        return v[target];
    const double top = *std::max_element(v.begin(), v.end());
    for (int i = 0; i < 4; i++)
        v[i] = -std::min(std::log(top / v[i]), ceiling[i]);
    return sm(v)[target];
}
} // namespace rdt_selection

// Score all candidates with the same primitive operations as inference. The Python
// caller supplies the grid and computes paired risk, in its original tie order.
extern "C" int score_pairs(int rows, int profiles, int blends, int rates, const double *p,
                           const double *E, const double *theta, const double *beta, const double *eta,
                           const int *labels, const double *ceiling, double *out) {
    using namespace replay28;
    if (rows != 300 || profiles < 1 || blends < 1 || rates < 1)
        return -1;
    for (int i = 0; i < rows; i++) {
        const int target = labels[i];
        if (target < 0 || target >= 4)
            return -2;
        const V ref = read4(p + 4 * i);
        const int j = std::max_element(ref.begin(), ref.end()) - ref.begin();
        const double *edge = E + 24 * i;
        const double *upper = ceiling ? ceiling + 4 * i : nullptr;
        auto *dest = out + i;
        *dest = rdt_selection::probability(ref, target, upper);
        for (int a = 0; a < profiles; a++) {
            const double *u = theta + 8 * a;
            const double cap = u[6];
            const int power = static_cast<int>(u[7]);
            V c = average(edge, u);
            V first = levy(ref, c, c, 1 << j, cap, power, .001);
            for (int m = 0; m < blends; m++) {
                const V mid = mixture(ref, first, beta[m]);
                auto info = feedback(ref, mid, j, edge, 0);
                for (int r = 0; r < rates; r++) {
                    auto z = second(info, c, edge, u, cap, power, beta[m], eta[r], 0);
                    dest += rows;
                    *dest = rdt_selection::probability(z, target, upper);
                }
            }
        }
    }
    return 0;
}
