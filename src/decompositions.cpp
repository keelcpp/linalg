#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"
#include "solve_internal.h"

namespace keel::linalg {

namespace {

using solve_detail::abs_mod;
using solve_detail::abs_sq;
using solve_detail::conj_val;
using solve_detail::dot_contig;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::real_part;
using solve_detail::zero_val;

// ============================================================================
// One-Sided Jacobi Thin SVD (m >= n, A = U * diag(S) * V^H) across f32/f64/c32/c64
// ============================================================================

template <typename T>
void svd_jacobi_impl(T* A, usize m, usize n, T* V, RealOf<T>* S, Allocator* alloc,
                     bool complete_zero_cols = true) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) return;

    for (usize i = 0; i < n * n; ++i) V[i] = zero_val<T>();
    for (usize i = 0; i < n; ++i) V[i + i * n] = one_val<T>();

    auto col_dot = [&](usize p, usize q) noexcept -> T {
        return dot_contig(m, A + p * m, A + q * m, true);
    };

    auto rotate_cols = [](T* M, usize ld, usize nrows, usize p, usize q, R c, const T& s) noexcept {
        T* mp = M + p * ld;
        T* mq = M + q * ld;
        if constexpr (kIsComplex<T>) {
            rot(nrows, mp, mq, c, -conj_val(s));
        } else {
            rot(nrows, mp, mq, c, -s);
        }
    };

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> col_norm_sq(n, R(0), scratch.allocator());
    R max_norm_sq = R(0);
    for (usize j = 0; j < n; ++j) {
        const R nsq = real_part(col_dot(j, j));
        col_norm_sq[j] = nsq;
        if (nsq > max_norm_sq) max_norm_sq = nsq;
    }

    constexpr usize kMaxSweeps = 60;
    const R kTol = R(8) * Limits<R>::kEpsilon;
    const R zero_norm_sq = (max_norm_sq > R(0)) ? (Limits<R>::kEpsilon * Limits<R>::kEpsilon * max_norm_sq) : R(0);

    if (max_norm_sq > R(0)) {
        for (usize sweep = 0; sweep < kMaxSweeps; ++sweep) {
            R off = R(0);
            for (usize p = 0; p + 1 < n; ++p) {
                if (col_norm_sq[p] <= zero_norm_sq) continue;
                for (usize q = p + 1; q < n; ++q) {
                    const R alpha = col_norm_sq[p];
                    const R beta = col_norm_sq[q];
                    if (alpha <= zero_norm_sq) break;
                    if (beta <= zero_norm_sq) continue;

                    const T gamma_val = col_dot(p, q);
                    const R abs_gamma = abs_mod(gamma_val);

                    const R scale = keel::sqrt(alpha * beta);
                    if (abs_gamma <= kTol * scale) continue;
                    off += abs_gamma * abs_gamma;

                    R c = R(0);
                    R s_real = R(0);
                    if (alpha == beta) {
                        c = R(0.7071067811865475244);
                        s_real = c;
                    } else {
                        const R tau = (beta - alpha) / (R(2) * abs_gamma);
                        const R t = (tau >= R(0)) ? (R(1) / (tau + keel::sqrt(R(1) + tau * tau)))
                                                  : (R(1) / (tau - keel::sqrt(R(1) + tau * tau)));
                        c = R(1) / keel::sqrt(R(1) + t * t);
                        s_real = t * c;
                    }

                    T s = zero_val<T>();
                    if constexpr (kIsComplex<T>) {
                        const T phase = (abs_gamma > R(0)) ? (gamma_val / abs_gamma) : one_val<T>();
                        s = phase * s_real;
                    } else {
                        s = s_real * ((gamma_val >= R(0)) ? R(1) : R(-1));
                    }

                    rotate_cols(A, m, m, p, q, c, s);
                    rotate_cols(V, n, n, p, q, c, s);
                    col_norm_sq[p] = real_part(col_dot(p, p));
                    col_norm_sq[q] = real_part(col_dot(q, q));
                }
            }
            if (off <= kTol * kTol * max_norm_sq * max_norm_sq) break;
        }
    }

    Array<usize> order(n, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        S[j] = keel::sqrt(col_norm_sq[j] > R(0) ? col_norm_sq[j] : R(0));
        order[j] = j;
    }

    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (S[order[j]] > S[order[best]]) best = j;
        }
        if (best != i) keel::swap(order[i], order[best]);
    }

    Array<T> U_sorted(m * n, zero_val<T>(), scratch.allocator());
    Array<T> V_sorted(n * n, zero_val<T>(), scratch.allocator());
    Array<R> S_sorted(n, R(0), scratch.allocator());

    const R s_max = (n > 0) ? S[order[0]] : R(0);
    const R zero_tol = R(32) * Limits<R>::kEpsilon * s_max;

    for (usize j = 0; j < n; ++j) {
        const usize src = order[j];
        S_sorted[j] = S[src];
        keel::mem_copy(V_sorted.data() + j * n, V + src * n, n * sizeof(T));
        if (S_sorted[j] > zero_tol) {
            const R inv_s = R(1) / S_sorted[j];
            for (usize i = 0; i < m; ++i) {
                U_sorted[i + j * m] = A[i + src * m] * inv_s;
            }
        }
    }

    if (complete_zero_cols) {
        usize next_r = 0;
        for (usize j = 0; j < n; ++j) {
            if (S_sorted[j] > zero_tol) continue;
            for (usize attempt = 0; attempt < m; ++attempt) {
                const usize r = (next_r + attempt) % m;
                for (usize i = 0; i < m; ++i) U_sorted[i + j * m] = (i == r) ? one_val<T>() : zero_val<T>();
                for (usize prev = 0; prev < j; ++prev) {
                    const T dp = dot_contig(m, U_sorted.data() + prev * m, U_sorted.data() + j * m, true);
                    axpy(m, -dp, U_sorted.data() + prev * m, U_sorted.data() + j * m);
                }
                const R nrm = nrm2(m, U_sorted.data() + j * m);
                if (nrm > R(1e-6)) {
                    scal(m, R(1) / nrm, U_sorted.data() + j * m);
                    next_r = (r + 1) % m;
                    break;
                }
            }
        }
    }

    keel::mem_copy(A, U_sorted.data(), m * n * sizeof(T));
    keel::mem_copy(V, V_sorted.data(), n * n * sizeof(T));
    keel::mem_copy(S, S_sorted.data(), n * sizeof(R));
}

template <typename T>
void svd_full_impl(const T* A, usize m_in, usize n_in, T* U, RealOf<T>* S, T* V, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m_in == 0 || n_in == 0) {
        for (usize i = 0; i < m_in * m_in; ++i) U[i] = zero_val<T>();
        for (usize i = 0; i < m_in; ++i) U[i + i * m_in] = one_val<T>();
        for (usize i = 0; i < n_in * n_in; ++i) V[i] = zero_val<T>();
        for (usize i = 0; i < n_in; ++i) V[i + i * n_in] = one_val<T>();
        return;
    }

    const bool transposed = (m_in < n_in);
    const usize m = transposed ? n_in : m_in;
    const usize n = transposed ? m_in : n_in;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> A_work(m * n, zero_val<T>(), scratch.allocator());
    T* U_tall = transposed ? V : U;
    T* V_short = transposed ? U : V;

    if (!transposed) {
        keel::mem_copy(A_work.data(), A, m * n * sizeof(T));
    } else {
        for (usize j = 0; j < n_in; ++j) {
            for (usize i = 0; i < m_in; ++i) {
                A_work[j + i * n_in] = conj_val(A[i + j * m_in]);
            }
        }
    }

    svd_jacobi_impl(A_work.data(), m, n, V_short, S, scratch.allocator(), false);

    for (usize i = 0; i < m * m; ++i) U_tall[i] = zero_val<T>();
    const R zero_tol = (n > 0) ? (R(32) * Limits<R>::kEpsilon * S[0]) : R(0);
    usize r_nz = 0;
    for (usize k = 0; k < n; ++k) {
        if (S[k] > zero_tol) {
            keel::mem_copy(U_tall + k * m, A_work.data() + k * m, m * sizeof(T));
            r_nz = k + 1;
        }
    }

    if (r_nz == 0) {
        for (usize i = 0; i < m; ++i) U_tall[i + i * m] = one_val<T>();
    } else if (r_nz < m) {
        Array<T> Q_full(m * m, zero_val<T>(), scratch.allocator());
        Array<T> tau(r_nz, zero_val<T>(), scratch.allocator());
        keel::mem_copy(Q_full.data(), U_tall, m * r_nz * sizeof(T));
        qr_factor(m, r_nz, Q_full.data(), m, tau.data(), scratch.allocator());
        qr_generate(m, m, r_nz, Q_full.data(), m, tau.data(), scratch.allocator());
        keel::mem_copy(U_tall + r_nz * m, Q_full.data() + r_nz * m, m * (m - r_nz) * sizeof(T));
    }
}

} // namespace

#define KEEL_LINALG_DEFINE_SVD(T, R)                                                                                   \
    void svd_jacobi_inplace(T* A, usize m, usize n, T* V, R* S, Allocator* alloc) noexcept {                           \
        svd_jacobi_impl(A, m, n, V, S, alloc);                                                                         \
    }                                                                                                                  \
    void svd_full(const T* A, usize m, usize n, T* U, R* S, T* V, Allocator* alloc) noexcept {                         \
        svd_full_impl(A, m, n, U, S, V, alloc);                                                                        \
    }

KEEL_LINALG_DEFINE_SVD(f32, f32)
KEEL_LINALG_DEFINE_SVD(f64, f64)
KEEL_LINALG_DEFINE_SVD(c32, f32)
KEEL_LINALG_DEFINE_SVD(c64, f64)

#undef KEEL_LINALG_DEFINE_SVD

} // namespace keel::linalg
