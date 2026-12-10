#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// Balanced transport: equal total mass, positive potentials (original solver).
extern "C" int balance(int n, int m, const double* c, const double* a,
                       const double* b, double eps, int limit, double tol,
                       double* p, double* f, double* g, double* residual) {
    if (n < 1 || m < 1 || !std::isfinite(eps) || eps <= 0 || limit < 1 || tol <= 0) return -1;
    double sa = 0, sb = 0;
    for (int i = 0; i < n; ++i) { if (!std::isfinite(a[i]) || a[i] <= 0) return -1; sa += a[i]; }
    for (int j = 0; j < m; ++j) { if (!std::isfinite(b[j]) || b[j] <= 0) return -1; sb += b[j]; }
    if (!std::isfinite(sa) || !std::isfinite(sb) || std::abs(sa - sb) > 1e-12 * std::max(sa, sb)) return -1;
    for (int k = 0; k < n * m; ++k) if (!std::isfinite(c[k])) return -1;
    std::fill(f, f + n, 0); std::fill(g, g + m, 0);
    auto lse = [&](bool row, int index) {
        double peak = -std::numeric_limits<double>::infinity();
        int count = row ? m : n;
        for (int k = 0; k < count; ++k) {
            double v = row ? (g[k] - c[index * m + k]) / eps : (f[k] - c[k * m + index]) / eps;
            peak = std::max(peak, v);
        }
        double mass = 0;
        for (int k = 0; k < count; ++k) {
            double v = row ? (g[k] - c[index * m + k]) / eps : (f[k] - c[k * m + index]) / eps;
            mass += std::exp(v - peak);
        }
        return peak + std::log(mass);
    };
    for (int it = 1; it <= limit; ++it) {
        for (int i = 0; i < n; ++i) f[i] = eps * (std::log(a[i]) - lse(true, i));
        for (int j = 0; j < m; ++j) g[j] = eps * (std::log(b[j]) - lse(false, j));
        for (int i = 0; i < n; ++i) if (!std::isfinite(f[i])) return -2;
        for (int j = 0; j < m; ++j) if (!std::isfinite(g[j])) return -2;
        double shift = f[0];
        for (int i = 0; i < n; ++i) f[i] -= shift;
        for (int j = 0; j < m; ++j) g[j] += shift;
        std::vector<double> rows(n), cols(m);
        for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) {
            double v = std::exp((f[i] + g[j] - c[i * m + j]) / eps);
            if (!std::isfinite(v)) return -2;
            p[i * m + j] = v; rows[i] += v; cols[j] += v;
        }
        *residual = 0;
        for (int i = 0; i < n; ++i) *residual = std::max(*residual, std::abs(rows[i] - a[i]));
        for (int j = 0; j < m; ++j) *residual = std::max(*residual, std::abs(cols[j] - b[j]));
        if (!std::isfinite(*residual)) return -2;
        if (*residual <= tol) return it;
    }
    return 0;
}

// Partial transport with a prescribed matched mass and per-point capacities.
//
// Maximises  sum(c_ij p_ij) + eps sum(p_ij (log p_ij - 1))
// subject to  p >= 0,  rowsum_i <= a_i,  colsum_j <= b_j,
//             sum_ij p_ij = mass <= min(sum a, sum b).
//
// a and b are hard upper bounds; a point that is not saturated keeps its
// original identity as unmatched mass and is never renormalised. The matched
// edges are exp((f_i + g_j + beta - c_ij)/eps) with f_i <= 0, g_j <= 0 and one
// aggregate multiplier beta pinning sum(p) = mass. No virtual point is
// introduced, so the entropy of unmatched mass never enters the objective.
//
// The inner capped Sinkhorn stops once all caps are honoured; the outer loop
// bisects beta because sum(p) is monotone increasing in beta. A plan that
// already honours both sides and the mass target is accepted directly.
//
// Return: -1 invalid input, -2 numerical failure, 0 unconverged within limit,
// otherwise the number of inner runs used. saturated receives the number of
// side capacities that are exactly filled.

extern "C" int partial_transport(int n, int m, const double* c, const double* a,
                                 const double* b, double mass, double eps,
                                 int limit, double tol, double* p, double* f,
                                 double* g, double* mass_out, int* saturated,
                                 double* residual) {
    if (n < 1 || m < 1 || !std::isfinite(eps) || eps <= 0 || limit < 1 ||
        tol <= 0 || !std::isfinite(mass))
        return -1;
    if (mass <= 0) return -1;
    double sa = 0, sb = 0;
    for (int i = 0; i < n; ++i) { if (!std::isfinite(a[i]) || a[i] <= 0) return -1; sa += a[i]; }
    for (int j = 0; j < m; ++j) { if (!std::isfinite(b[j]) || b[j] <= 0) return -1; sb += b[j]; }
    if (!std::isfinite(sa) || !std::isfinite(sb)) return -1;
    double top = std::min(sa, sb);
    if (mass > top * (1 + 1e-12)) return -1;
    for (int k = 0; k < n * m; ++k) if (!std::isfinite(c[k])) return -1;

    std::fill(f, f + n, 0.0);
    std::fill(g, g + m, 0.0);
    int runs = 0;
    // Fully matched with equal totals: both sides saturate and the balanced
    // Sinkhorn path applies directly. Unequal totals still use the capped
    // path below because only the smaller side saturates.
    double spread = std::abs(sa - sb);
    if (spread <= 1e-12 * std::max(sa, sb) &&
        std::abs(mass - top) <= 1e-12 * std::max(top, 1.0)) {
        int status = balance(n, m, c, a, b, eps, limit, tol, p, f, g, residual);
        if (status < 0) return status;
        *mass_out = 0.0;
        *saturated = 0;
        if (status > 0) {
            double sum = 0;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < m; ++j) sum += p[i * m + j];
            *mass_out = sum;
            *saturated = n + m;
            return 1;
        }
        return 0;
    }
    std::vector<double> rows(n), cols(m);

    auto fill = [&](double scale) {
        for (int i = 0; i < n; ++i) rows[i] = 0;
        for (int j = 0; j < m; ++j) cols[j] = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) {
                double v = std::exp((f[i] + g[j] + scale - c[i * m + j]) / eps);
                if (!std::isfinite(v)) return false;
                p[i * m + j] = v;
                rows[i] += v;
                cols[j] += v;
            }
        return true;
    };
    auto total = [&]() {
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += rows[i];
        return sum;
    };
    auto honoured = [&]() {
        for (int i = 0; i < n; ++i) if (rows[i] > a[i] + tol) return false;
        for (int j = 0; j < m; ++j) if (cols[j] > b[j] + tol) return false;
        return true;
    };
    // One capped Sinkhorn run at scale beta; leaves f, g, rows, cols filled.
    auto run = [&](double beta) -> int {
        ++runs;
        for (int it = 1; it <= limit; ++it) {
            double change = 0;
            for (int i = 0; i < n; ++i) {
                double peak = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < m; ++j)
                    peak = std::max(peak, (g[j] + beta - c[i * m + j]) / eps);
                double nf = 0;
                if (std::isfinite(peak)) {
                    double sum = 0;
                    for (int j = 0; j < m; ++j)
                        sum += std::exp((g[j] + beta - c[i * m + j]) / eps - peak);
                    double line = eps * (std::log(a[i]) - (peak + std::log(sum)));
                    if (line < 0) nf = line;
                }
                change = std::max(change, std::abs(nf - f[i]));
                f[i] = nf;
            }
            for (int j = 0; j < m; ++j) {
                double peak = -std::numeric_limits<double>::infinity();
                for (int i = 0; i < n; ++i)
                    peak = std::max(peak, (f[i] + beta - c[i * m + j]) / eps);
                double ng = 0;
                if (std::isfinite(peak)) {
                    double sum = 0;
                    for (int i = 0; i < n; ++i)
                        sum += std::exp((f[i] + beta - c[i * m + j]) / eps - peak);
                    double line = eps * (std::log(b[j]) - (peak + std::log(sum)));
                    if (line < 0) ng = line;
                }
                change = std::max(change, std::abs(ng - g[j]));
                g[j] = ng;
            }
            for (int i = 0; i < n; ++i) if (!std::isfinite(f[i])) return -2;
            for (int j = 0; j < m; ++j) if (!std::isfinite(g[j])) return -2;
            if (!fill(beta)) return -2;
            if (!std::isfinite(total())) return -2;
            if (honoured() && change <= tol * 1e-3) return it;
        }
        return 0;
    };

    auto finish = [&](double scale) -> int {
        if (!fill(scale)) return -2;
        double sum = total();
        *mass_out = sum;
        *residual = std::abs(sum - mass);
        if (*residual > tol * mass) return 0;
        int filled = 0;
        for (int i = 0; i < n; ++i) {
            if (rows[i] > a[i] + tol) return 0;
            if (rows[i] >= a[i] - tol) ++filled;
        }
        for (int j = 0; j < m; ++j) {
            if (cols[j] > b[j] + tol) return 0;
            if (cols[j] >= b[j] - tol) ++filled;
        }
        *saturated = filled;
        if (!std::isfinite(*residual) || !std::isfinite(*mass_out)) return -2;
        return runs;
    };

    double beta = 0;
    int status = run(beta);
    if (status < 0) return status;
    if (status == 0) return 0;
    if (honoured() && std::abs(total() - mass) <= tol * mass)
        return finish(beta);
    // sum(p) is increasing in beta. Bracket the requested mass.
    double lo = 0, hi = 0;
    if (total() > mass) {
        double step = eps;
        for (;;) {
            lo = -step;
            status = run(lo);
            if (status < 0) return status;
            if (status == 0) return 0;
            if (total() <= mass) break;
            step *= 2;
            if (step > 1e12 * eps) return -2;
        }
    } else {
        double step = eps;
        for (;;) {
            hi = step;
            status = run(hi);
            if (status < 0) return status;
            if (status == 0) return 0;
            if (total() >= mass) break;
            step *= 2;
            if (step > 1e12 * eps) return -2;
        }
    }
    for (int round = 0; round < 200; ++round) {
        double mid = 0.5 * (lo + hi);
        status = run(mid);
        if (status < 0) return status;
        if (status == 0) return 0;
        if (total() > mass) hi = mid; else lo = mid;
        if (std::abs(total() - mass) <= tol * 1e-2 * mass) break;
        if (hi - lo <= 1e-15 * std::max(1.0, std::abs(lo) + std::abs(hi))) break;
    }
    beta = 0.5 * (lo + hi);
    status = run(beta);
    if (status < 0) return status;
    if (status == 0) return 0;
    return finish(beta);
}
