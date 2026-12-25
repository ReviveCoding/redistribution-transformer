#pragma once
#include <algorithm>
#include <cmath>
// Clamp the increase in each log margin before splitting the move into two steps.
// The archive comparison also checks the bounds relative to its supplied anchor.
extern "C" void guarded(const double *p, const double *y, double eps, double *out,
                        const double *anchor) {
    int j = std::max_element(p, p + 4) - p;
    const double winner_shift = std::log(y[j] / p[j]);
    double total = 0., target[4], current[4];
    for (int i = 0; i < 4; i++) {
        double v = winner_shift - std::log(y[i] / p[i]);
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
        target[i] = p[i] * std::exp(-delta);
        total += target[i];
        current[i] = p[i];
    }
    for (double &x : target)
        x /= total;
    double alpha = 2. / (2. + target[j] / p[j]), max_fraction = 0.;
    for (int step = 0; step < 2; step++) {
        double sent[4], receive[4], outgoing = 0., incoming = 0.;
        for (int i = 0; i < 4; i++) {
            double x = step ? target[i] : p[i] + alpha * (target[i] - p[i]);
            sent[i] = std::max(current[i] - x, 0.);
            receive[i] = std::max(x - current[i], 0.);
            outgoing += sent[i];
            incoming += receive[i];
            max_fraction = std::max(max_fraction, sent[i] / current[i]);
        }
        // Check conservation before correcting the rounding residual for each recipient.
        if (std::abs(outgoing - incoming) > 1.e-12) {
            out[4] = 1.;
            return;
        }
        for (int i = 0; i < 4; i++) {
            double share = incoming > 0. ? receive[i] / incoming : 0.;
            double received = outgoing * share;
            received += receive[i] - received;
            current[i] = (current[i] - sent[i]) + received;
        }
    }
    std::copy(current, current + 4, out);
    out[4] = max_fraction;
}
