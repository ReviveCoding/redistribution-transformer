#include "a.hpp"
#include "selection.hpp"
#include <limits>
#include <cstdint>

namespace {
using namespace shared;
enum Slot : unsigned {
    Flow = 1u,
    Free = 2u,
    Winner = 4u,
    Relay = 8u,
    Guard = 16u,
    Strict = 32u,
    All = 63u
};

// Active outputs are written in ABI order, four numbers for each set bit.
inline int heads(unsigned mask, const Features &f, A p, int j, const double *flow, const double *E,
                 A free_probs, const double *mix, const double *theta, double strict, double *out) {
    auto write = [&](const A &x) {
        std::copy(x.begin(), x.end(), out);
        out += 4;
    };
    if (mask & Flow) {
        // Even a zero blend passes through log and softmax to match the archived rounding.
        A log_anchor{};
        for (int k = 0; k < 4; k++)
            log_anchor[k] = std::log(p[k]);
        int status = rd26::transport<false>(f, log_anchor.data(), flow, out);
        if (status)
            return status;
        out += 4;
    }
    if (mask & Free)
        write(free_probs);
    if (mask & Winner)
        write(locked(p, free_probs, j));
    if (mask & (Relay | Guard)) {
        if (theta[3] == 0. && !(mask & Guard)) {
            write(p);
        } else {
            double relay_result[9];
            replay28::from_experts(p, j, E, mix, theta, 0, relay_result);
            if (relay_result[4] > .500000001)
                return -28;
            if (mask & Relay)
                write(read4(relay_result + 5));
            if (mask & Guard)
                write(read4(relay_result));
        }
    }
    if (mask & Strict)
        write(strict > 0. ? mixture(p, solve(p, free_probs, j), strict) : p);
    return 0;
}

inline bool valid_probabilities(const double *v) {
    double total = 0;
    for (int k = 0; k < 4; k++) {
        if (!(v[k] > 0.))
            return false;
        total += v[k];
    }
    return std::abs(total - 1.) <= 1e-9;
}

// Frozen.prepare validates the model once. run_selected checks inputs on each call,
// including inputs shared by inactive heads.
template <bool Checked>
int evaluate(int rows, int n, int seeds, unsigned mask, const double *X, const double *z,
             const double *q, const double *t, const double *p, const double *flow,
             const double *params, const double *mix, const double *theta, const double *strict,
             double *out, double *E_out) {
    if (rows < 0 || n < 1 || n > 1000000 || seeds < 1 || seeds > 1000 || !mask || mask > All ||
        !shared::is_index(params[0], 4096))
        return -1;
    if constexpr (Checked) {
        for (std::size_t i = 0; i < std::size_t(rows) * n; i++)
            if (!std::isfinite(X[i]))
                return -2;
        for (std::size_t i = 0; i < std::size_t(rows) * 4; i++)
            if (!std::isfinite(z[i]))
                return -2;
        for (int i = 0; i < rows; i++)
            if (!valid_probabilities(t + 4 * i) || !valid_probabilities(q + 4 * i))
                return -2;
        for (std::size_t i = 0; i < std::size_t(rows) * seeds; i++)
            if (!valid_probabilities(p + 4 * i))
                return -2;
    }
    const int stride = 4 * __builtin_popcount(mask);
    const std::size_t flow_width = 2 + 4 * (3 * n + 29);
    bool need_mix = mask & (Free | Winner);
    bool need_relay = false, need_flow = false;
    for (int k = 0; k < seeds; k++) {
        need_mix |= (mask & Strict) && strict[k] > 0.;
        need_relay |= (mask & (Relay | Guard)) && theta[5 * k + 3] > 0.;
        need_flow |= (mask & Flow) && flow[k * flow_width + 1] > 0.;
    }
    const bool need_experts = E_out || need_mix || need_relay;
    const auto *trees = splits(params, n);
    const int split_count = need_experts ? int(params[0]) : 0;
    bool near_tie = false;
    auto row = [&](int i, const TreeScores &scores) {
        const Features f = (need_experts || need_flow)
                               ? Features(X + std::size_t(i) * n, n, z + 4 * i, q + 4 * i, t + 4 * i)
                               : Features{};
        double E[24];
        if (need_experts) {
            decode(f, params, scores, E);
            if (E_out)
                std::copy(E, E + 24, E_out + 24 * std::size_t(i));
        }
        const A free_probs = need_mix ? average(E, mix) : A{};
        if constexpr (Checked) {
            if ((mask & Free) && !near_tie) {
                const double v = *std::max_element(free_probs.begin(), free_probs.end());
                int count = 0;
                for (double a : free_probs)
                    count += v - a <= 8 * std::numeric_limits<double>::epsilon();
                near_tie = count > 1;
            }
        }
        for (int k = 0; k < seeds; k++) {
            const std::size_t offset = std::size_t(k) * rows + i;
            const auto ref = read4(p + 4 * offset);
            const int j = std::max_element(ref.begin(), ref.end()) - ref.begin();
            int status = heads(mask, f, ref, j, flow + k * flow_width, E, free_probs, mix, theta + 5 * k,
                               strict[k], out + stride * offset);
            if (status)
                return status;
        }
        return 0;
    };
    constexpr int tile = 32;
    int i = 0;
    if (split_count) {
        for (; i <= rows - tile; i += tile) {
            TreeScores scores[tile]{};
            forest<tile>(X + std::size_t(i) * n, n, trees, split_count, scores);
            for (int r = 0; r < tile; r++) {
                int status = row(i + r, scores[r]);
                if (status)
                    return status;
            }
        }
    }
    for (; i < rows; i++) {
        TreeScores score{};
        if (split_count)
            forest<1>(X + std::size_t(i) * n, n, trees, split_count, &score);
        int status = row(i, score);
        if (status)
            return status;
    }
    return near_tie ? 1 : 0;
}
} // namespace

// Single-row ABI. The z, q and t blocks occupy offsets 128 through 139 of b.
extern "C" int run_abc(const double *X, int n, const double *b, const double *p, const double *flow,
                       const double *params, const double *mix, const double *theta, double *out) {
    if (n < 1 || !shared::is_index(params[0], 4096))
        return -1;
    const shared::Features f(X, n, b + 128, b + 132, b + 136);
    double E[24];
    shared::experts(f, params, E);
    return heads(All ^ Strict, f, shared::read4(p), int(std::max_element(p, p + 4) - p), flow, E,
                 shared::average(E, mix), mix, theta, 0., out);
}

// Packed ABI for prevalidated inputs.
extern "C" int run_rows(int rows, int n, int seeds, const double *X, const double *z, const double *q,
                        const double *t, const double *p, const double *flow, const double *params,
                        const double *mix, const double *theta, const double *strict, double *out,
                        double *E_out) {
    return evaluate<false>(rows, n, seeds, All, X, z, q, t, p, flow, params, mix, theta, strict, out,
                           E_out);
}

// Status 1 asks the caller to resolve a near tie in b_free using NumPy reduction order.
extern "C" int run_selected(int rows, int n, unsigned mask, const double *X, const double *z,
                            const double *q, const double *t, const double *p, const double *flow,
                            const double *params, const double *mix, const double *theta,
                            const double *strict, double *out, double *E_out) {
    if (rows < 1 || std::int64_t(rows) * std::max(n, 72) > std::numeric_limits<int>::max())
        return -1;
    return evaluate<true>(rows, n, 3, mask, X, z, q, t, p, flow, params, mix, theta, strict, out,
                          E_out);
}

extern "C" int validate_forest(const double *params, std::size_t length, int n) {
    return shared::valid_forest(params, length, n) ? 0 : -1;
}
