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

// Keep the ordinary expert mixture for the protected heads. For b_free,
// resolve near ties with a fixed six-term reduction on every native ABI.
// The last two terms must be added together before the final addition.
inline A free_output(const double *E, const double *mix, A value) {
    const double high = *std::max_element(value.begin(), value.end());
    int tied = 0;
    for (double v : value)
        tied += high - v <= 8 * std::numeric_limits<double>::epsilon();
    if (tied > 1) {
        for (int k = 0; k < 4; ++k) {
            auto term = [&](int e) { return E[4 * e + k] * mix[e]; };
            value[k] = ((term(0) + term(2)) + (term(1) + term(3))) + (term(4) + term(5));
        }
    }
    return value;
}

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
        write(free_output(E, mix, free_probs));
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
    return 0;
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

// A successful call returns final b_free values, including near ties.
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

// Independent native replay of the sixth study output. The fifth raw ABI slot
// is the guarded control. The cumulative rule needs three earlier forecasts.
// The caller supplies one seed, validated by Frozen.prepare, and contiguous
// (rows, 4) probabilities plus the (rows, 6, 4) expert block from run_selected.
extern "C" int run_cumulative(int rows, const double *anchor, const double *first,
                              const double *strict, const double *p22, const double *p23,
                              const double *p24, const double *experts, const double *mix,
                              const double *policy, double *out) {
    if (rows < 1 || !anchor || !first || !strict || !p22 || !p23 || !p24 ||
        !experts || !mix || !policy || !out)
        return -1;
    auto margins = [](const double *v) {
        const double top = *std::max_element(v, v + 4);
        shared::A result;
        for (int k = 0; k < 4; ++k)
            result[k] = std::log(top / v[k]);
        return result;
    };
    for (int i = 0; i < rows; ++i) {
        const std::size_t offset = std::size_t(i) * 4;
        if (!valid_probabilities(anchor + offset))
            return -2;
        const auto base = margins(anchor + offset);
        auto floor = base;
        for (auto block : {first, strict, p22, p23, p24}) {
            if (!valid_probabilities(block + offset))
                return -2;
            const auto m = margins(block + offset);
            for (int k = 0; k < 4; ++k)
                floor[k] = std::max(floor[k], m[k]);
        }
        for (double &v : floor)
            v = -v;
        const auto p = shared::sm(floor);
        const int winner = std::max_element(p.begin(), p.end()) - p.begin();
        double prediction[9];
        replay28::from_experts(p, winner, experts + 6 * offset, mix, policy, 0, prediction);
        auto capped = margins(prediction + 5);
        for (int k = 0; k < 4; ++k)
            capped[k] = -std::min(capped[k], base[k] + std::log(4.));
        const auto result = shared::sm(capped);
        std::copy(result.begin(), result.end(), out + offset);
    }
    return 0;
}
