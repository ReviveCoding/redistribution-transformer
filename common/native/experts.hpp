#pragma once
#include "math.hpp"
#include <cstddef>
namespace shared {

// A tile reuses split tests across rows. Tree order fixes the rounding of each sum.
struct TreeScores {
    A multi[2];
    double binary[3];
};

template <int Rows, int Channels>
inline void accumulate(const double *&w, const unsigned char (&bits)[4096][Rows], TreeScores *scores,
                       int family) {
    const int count = int(*w++);
    constexpr int stride = 4 + 16 * Channels;
    for (int t = 0; t < count; t++, w += stride) {
        const auto &a = bits[int(w[0])], &b = bits[int(w[1])], &c = bits[int(w[2])],
                   &d = bits[int(w[3])];
        for (int i = 0; i < Rows; i++) {
            const int leaf = a[i] | (b[i] << 1) | (c[i] << 2) | (d[i] << 3);
            const double *value = w + 4 + Channels * leaf;
            if constexpr (Channels == 1)
                scores[i].binary[family] += value[0];
            else
                for (int k = 0; k < 4; k++)
                    scores[i].multi[family][k] += value[k];
        }
    }
}

template <int Rows>
inline void forest(const double *X, int n, const double *w, int tests, TreeScores *scores) {
    unsigned char bits[4096][Rows];
    std::fill_n(bits[0], Rows, 0);
    for (int i = 1; i <= tests; i++, w += 2) {
        const int feature = int(w[0]);
        const float threshold = static_cast<float>(w[1]);
        for (int j = 0; j < Rows; j++)
            bits[i][j] = static_cast<float>(X[j * n + feature]) > threshold;
    }
    for (int i = 0; i < 2; i++)
        accumulate<Rows, 4>(w, bits, scores, i);
    for (int i = 0; i < 3; i++)
        accumulate<Rows, 1>(w, bits, scores, i);
}

inline void decode(const Features &f, const double *params, const TreeScores &scores, double *E) {
    for (int j = 0; j < 4; j++) {
        E[j] = f.t[j];
        E[20 + j] = .25;
    }
    auto residual = f.estimate(params + 1);
    std::copy(residual.begin(), residual.end(), E + 16);
    if (params[0] == 0.) {
        for (int j = 4; j < 16; j++)
            E[j] = f.t[j % 4];
        return;
    }
    for (int j = 0; j < 2; j++) {
        A x = scores.multi[j];
        if (j)
            for (int i = 0; i < 4; i++)
                x[i] += f.log_t[i];
        auto prob = sm(x);
        std::copy(prob.begin(), prob.end(), E + 4 + 4 * j);
    }
    // Sorted exceedance probabilities give four nonnegative ordinal class masses.
    double survival[3];
    for (int j = 0; j < 3; j++)
        survival[j] = 1. / (1. + std::exp(-scores.binary[j]));
    if (survival[0] < survival[1])
        std::swap(survival[0], survival[1]);
    if (survival[1] < survival[2])
        std::swap(survival[1], survival[2]);
    if (survival[0] < survival[1])
        std::swap(survival[0], survival[1]);
    double ordinal[4] = {1. - survival[0], survival[0] - survival[1],
                         survival[1] - survival[2], survival[2]};
    double total = 0.;
    for (int k = 0; k < 4; k++) {
        ordinal[k] = std::max(.0005, ordinal[k]);
        total += ordinal[k];
    }
    for (int k = 0; k < 4; ++k)
        E[12 + k] = ordinal[k] / total;
}

inline const double *splits(const double *params, int width) {
    return params + 1 + 4 * (3 * width + 29);
}

inline void experts(const Features &f, const double *params, double *E) {
    TreeScores scores{};
    if (params[0] > 0)
        forest<1>(f.X, f.d, splits(params, f.d), int(params[0]), &scores);
    decode(f, params, scores, E);
}

// The upper bound is exclusive. Split index zero selects the padding bit.
inline bool is_index(double x, int upper) { return x >= 0. && x < upper && x == int(x); }

// Validate every offset before evaluating a packed forest. run_abc assumes a checked pack.
inline bool valid_forest(const double *params, std::size_t length, int width) {
    if (!params || width < 1 || width > 1000000)
        return false;
    const std::size_t header = 1 + 4 * (3 * width + 29);
    if (length < header || !is_index(params[0], 4096))
        return false;
    const int split_count = int(params[0]);
    if (!split_count)
        return length == header;
    std::size_t i = header;
    if (length - i < 2u * split_count)
        return false;
    for (int j = 0; j < split_count; j++, i += 2)
        if (!is_index(params[i], width) || !std::isfinite(params[i + 1]))
            return false;
    for (int channels : {4, 4, 1, 1, 1}) {
        if (i >= length || !is_index(params[i], 1000000))
            return false;
        const int trees = int(params[i++]);
        const std::size_t stride = 4 + 16 * channels;
        if (length - i < stride * trees)
            return false;
        for (int j = 0; j < trees; j++, i += stride)
            for (int k = 0; k < 4; k++)
                if (!is_index(params[i + k], split_count + 1))
                    return false;
    }
    return i == length;
}
} // namespace shared
inline void expert28(const double *X, int n, const double *z, const double *q, const double *t,
                     const double *weights, double *E) {
    shared::experts(shared::Features(X, n, z, q, t), weights, E);
}
