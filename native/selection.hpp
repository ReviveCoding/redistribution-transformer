#pragma once
#include "c.hpp"

namespace rdt_selection {
using namespace shared;
// For cumulative policies, cap log margins before reading the true-class probability.
inline double probability(V v, int target, const double *ceiling) {
    if (!ceiling)
        return v[target];
    const double top = *std::max_element(v.begin(), v.end());
    for (int i = 0; i < 4; i++)
        v[i] = -std::min(std::log(top / v[i]), ceiling[i]);
    return sm(v)[target];
}
} // namespace rdt_selection

// Write one row per candidate, starting with the unmodified reference. Python
// computes paired risk in this order to break ties consistently.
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
        const double *expert_probs = E + 24 * i;
        const double *upper = ceiling ? ceiling + 4 * i : nullptr;
        auto *output = out + i;
        *output = rdt_selection::probability(ref, target, upper);
        for (int a = 0; a < profiles; a++) {
            const double *profile = theta + 8 * a;
            const double cap = profile[6];
            const int power = static_cast<int>(profile[7]);
            V prior_mix = average(expert_probs, profile);
            V first = levy(ref, prior_mix, prior_mix, 1 << j, cap, power, .001);
            for (int m = 0; m < blends; m++) {
                const V mid = mixture(ref, first, beta[m]);
                auto info = feedback(ref, mid, j, expert_probs, 0);
                for (int r = 0; r < rates; r++) {
                    auto prediction = second(
                        info, prior_mix, expert_probs, profile, cap, power, beta[m], eta[r], 0);
                    output += rows;
                    *output = rdt_selection::probability(prediction, target, upper);
                }
            }
        }
    }
    return 0;
}
