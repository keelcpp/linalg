#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

template <typename T>
[[nodiscard]] RealOf<T> matrix_inf_norm(const T* A, usize m, usize n, usize lda) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) return R(0);
    R maxv = R(0);
    for (usize i = 0; i < m; ++i) {
        R s = R(0);
        for (usize j = 0; j < n; ++j) s += keel::abs(A[i + j * lda]);
        if (s > maxv) maxv = s;
    }
    return maxv;
}

template <typename R>
[[nodiscard]] inline R ulp_positive(R x) noexcept {
    if (x <= R(0) || !keel::is_finite(x)) return Limits<R>::kEpsilon;
    if constexpr (IsSame<R, f32>) {
        const u32 bits = __builtin_bit_cast(u32, x);
        return __builtin_bit_cast(f32, bits + 1U) - x;
    } else {
        const u64 bits = __builtin_bit_cast(u64, x);
        return __builtin_bit_cast(f64, bits + 1ULL) - x;
    }
}

template <typename T>
usize rref_impl(T* B, usize m, usize n, usize ldb, RealOf<T> tol_in, usize* pivot_cols) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) return 0;

    R tol = tol_in;
    if (tol < R(0)) {
        const R anorm = matrix_inf_norm(B, m, n, ldb);
        const R eps_anorm = (anorm == R(0)) ? Limits<R>::kEpsilon : ulp_positive(anorm);
        tol = as<R>(linalg_detail::linalg_max(m, n)) * eps_anorm;
    }

    usize row = 0;
    for (usize col = 0; col < n && row < m; ++col) {
        usize piv_row = row;
        R piv_val = keel::abs(B[row + col * ldb]);
        for (usize k = row + 1; k < m; ++k) {
            const R v = keel::abs(B[k + col * ldb]);
            if (v > piv_val) {
                piv_val = v;
                piv_row = k;
            }
        }

        if (piv_val <= tol) {
            for (usize k = row; k < m; ++k) B[k + col * ldb] = T(0);
            continue;
        }

        if (piv_row != row) {
            for (usize jj = 0; jj < n; ++jj) {
                keel::swap(B[row + jj * ldb], B[piv_row + jj * ldb]);
            }
        }

        const T piv = B[row + col * ldb];
        for (usize jj = 0; jj < n; ++jj) B[row + jj * ldb] /= piv;
        B[row + col * ldb] = T(1);

        for (usize k = 0; k < m; ++k) {
            if (k == row) continue;
            const T f = B[k + col * ldb];
            if (f == T(0)) continue;
            for (usize jj = 0; jj < n; ++jj) B[k + jj * ldb] -= f * B[row + jj * ldb];
            B[k + col * ldb] = T(0);
        }

        if (pivot_cols != nullptr) pivot_cols[row] = col;
        ++row;
    }
    return row;
}

template <typename T>
bool gsvd_values_impl(const T* A, usize m, const T* B, usize p, usize n, RealOf<T>* sigmas, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0 || p == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    const usize mp = m + p;
    Array<T> K(mp * n, T(0), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        keel::mem_copy(K.data() + j * mp, A + j * m, m * sizeof(T));
        keel::mem_copy(K.data() + m + j * mp, B + j * p, p * sizeof(T));
    }

    Array<T> tau(n < mp ? n : mp, T(0), scratch.allocator());
    qr_factor(mp, n, K.data(), mp, tau.data(), scratch.allocator());
    Array<T> Qk(mp * n, T(0), scratch.allocator());
    keel::mem_copy(Qk.data(), K.data(), mp * n * sizeof(T));
    qr_generate(mp, n, (n < mp ? n : mp), Qk.data(), mp, tau.data(), scratch.allocator());

    Array<T> Q1(m * n, T(0), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        keel::mem_copy(Q1.data() + j * m, Qk.data() + j * mp, m * sizeof(T));
    }

    const usize num_vals = linalg_detail::linalg_min(m, n);
    Array<R> c_vals(num_vals, R(0), scratch.allocator());
    if (!svd(SvdJob::None, m, n, Q1.data(), m, c_vals.data(), static_cast<T*>(nullptr), m,
             static_cast<T*>(nullptr), n, scratch.allocator())) {
        return false;
    }

    const R s_zero = R(64) * Limits<R>::kEpsilon;
    for (usize i = 0; i < num_vals; ++i) {
        R c = c_vals[i];
        if (c > R(1)) c = R(1);
        if (c < R(0)) c = R(0);
        const R s = keel::sqrt(linalg_detail::linalg_max(R(0), R(1) - c * c));
        sigmas[i] = (s < s_zero) ? Limits<R>::infinity() : (c / s);
    }

    for (usize i = 0; i + 1 < num_vals; ++i) {
        usize best = i;
        for (usize j = i + 1; j < num_vals; ++j) {
            if (sigmas[j] < sigmas[best]) best = j;
        }
        if (best != i) keel::swap(sigmas[i], sigmas[best]);
    }
    return true;
}

template <typename T>
constexpr T gsvd_conj(T x) noexcept {
    if constexpr (IsSame<T, f32> || IsSame<T, f64>) {
        return x;
    } else {
        return keel::conj(x);
    }
}

template <typename T>
bool gsvd_full_impl(const T* A, usize m, const T* B, usize p, usize n, T* U, T* V, T* X, RealOf<T>* C, RealOf<T>* S,
                    Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0 || p == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    const usize mp = m + p;
    Array<T> K(mp * n, T(0), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        keel::mem_copy(K.data() + j * mp, A + j * m, m * sizeof(T));
        keel::mem_copy(K.data() + m + j * mp, B + j * p, p * sizeof(T));
    }

    Array<T> Qk(mp * mp, T(0), scratch.allocator());
    Array<T> Rk_full(mp * n, T(0), scratch.allocator());
    detail::qr_householder(K.data(), mp, n, Qk.data(), Rk_full.data(), scratch.allocator());

    Array<T> Rk(n * n, T(0), scratch.allocator());
    const usize r_rows = linalg_detail::linalg_min(mp, n);
    for (usize j = 0; j < n; ++j) {
        keel::mem_copy(Rk.data() + j * n, Rk_full.data() + j * mp, r_rows * sizeof(T));
    }

    Array<T> Q1(m * n, T(0), scratch.allocator());
    Array<T> Q2(p * n, T(0), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        keel::mem_copy(Q1.data() + j * m, Qk.data() + j * mp, m * sizeof(T));
        keel::mem_copy(Q2.data() + j * p, Qk.data() + m + j * mp, p * sizeof(T));
    }

    const usize min_mn = linalg_detail::linalg_min(m, n);
    Array<R> c_diag(min_mn, R(0), scratch.allocator());
    Array<T> W(n * n, T(0), scratch.allocator());
    if (!lapack::svd(SvdJob::All, m, n, Q1.data(), m, c_diag.data(), U, m, W.data(), n, scratch.allocator())) {
        return false;
    }

    for (usize i = 0; i < m * n; ++i) C[i] = R(0);
    for (usize j = 0; j < min_mn; ++j) C[j + j * m] = c_diag[j];

    Array<T> Q2_W(p * n, T(0), scratch.allocator());
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, p, n, n, T(1), Q2.data(), p, W.data(), n, T(0),
         Q2_W.data(), p);

    for (usize i = 0; i < p * p; ++i) V[i] = T(0);
    for (usize i = 0; i < p * n; ++i) S[i] = R(0);
    Array<u8> v_filled(p, u8(0), scratch.allocator());
    const usize s_col_offset = (p < n) ? (n - p) : 0;
    const R s_zero = R(16) * Limits<R>::kEpsilon;
    for (usize j = 0; j < n; ++j) {
        const R cj = (j < min_mn) ? keel::abs(c_diag[j]) : R(0);
        const R sj = keel::sqrt(linalg_detail::linalg_max(R(0), R(1) - cj * cj));
        if (j >= s_col_offset) {
            const usize v_col = j - s_col_offset;
            S[v_col + j * p] = sj;
            if (sj > s_zero) {
                for (usize i = 0; i < p; ++i) {
                    V[i + v_col * p] = Q2_W[i + j * p] / sj;
                }
                v_filled[v_col] = u8(1);
            }
        }
    }

    // Complete remaining columns of V (p x p) to an orthonormal basis via two-pass MGS.
    Array<T> cand(p, T(0), scratch.allocator());
    Array<T> best_vec(p, T(0), scratch.allocator());
    for (usize col = 0; col < p; ++col) {
        if (v_filled[col] != 0) continue;
        R best_norm2 = R(-1);
        for (usize k = 0; k < p; ++k) {
            for (usize i = 0; i < p; ++i) cand[i] = (i == k) ? T(1) : T(0);
            for (i32 pass = 0; pass < 2; ++pass) {
                for (usize q = 0; q < p; ++q) {
                    if (v_filled[q] == 0) continue;
                    T dot(0);
                    for (usize i = 0; i < p; ++i) dot += gsvd_conj(V[i + q * p]) * cand[i];
                    for (usize i = 0; i < p; ++i) cand[i] -= dot * V[i + q * p];
                }
            }
            R nrm2(0);
            for (usize i = 0; i < p; ++i) {
                const R a_abs = keel::abs(cand[i]);
                nrm2 += a_abs * a_abs;
            }
            if (nrm2 > best_norm2) {
                best_norm2 = nrm2;
                for (usize i = 0; i < p; ++i) best_vec[i] = cand[i];
            }
            if (nrm2 > R(0.25)) break;
        }
        const R nrm = keel::sqrt(linalg_detail::linalg_max(best_norm2, R(0)));
        if (nrm > R(0)) {
            for (usize i = 0; i < p; ++i) V[i + col * p] = best_vec[i] / nrm;
        } else {
            for (usize i = 0; i < p; ++i) V[i + col * p] = (i == col) ? T(1) : T(0);
        }
        v_filled[col] = u8(1);
    }

    gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, T(1), Rk.data(), n, W.data(), n, T(0), X, n);
    return true;
}

} // namespace

template <typename R>
NnlsStats lsqnonneg_impl(const R* C, usize m, usize n, const R* d, R* x, R* residual_out, Allocator* alloc) noexcept {
    NnlsStats stats{0.0, 0, true};

    for (usize j = 0; j < n; ++j) x[j] = R(0);

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> res_buf(m, R(0), scratch.allocator());
    R* rd = (residual_out != nullptr) ? residual_out : res_buf.data();
    for (usize i = 0; i < m; ++i) rd[i] = d[i];

    f64 resnorm = 0.0;
    for (usize i = 0; i < m; ++i) resnorm += as<f64>(rd[i]) * as<f64>(rd[i]);
    stats.resnorm = resnorm;
    if (n == 0) return stats;

    R cnorm = R(0);
    for (usize k = 0; k < m * n; ++k) cnorm = linalg_detail::linalg_max(cnorm, keel::abs(C[k]));
    const R tol = R(10) * Limits<R>::kEpsilon * linalg_detail::linalg_max(cnorm, R(1)) *
                  as<R>(linalg_detail::linalg_max(m, n));

    Array<u8> in_z(n, u8{1}, scratch.allocator());
    Array<R> w(n, R(0), scratch.allocator());
    Array<R> s(n, R(0), scratch.allocator());
    Array<usize> p_idx(scratch.allocator());
    Array<R> cp_buf(scratch.allocator());
    Array<R> ctc(scratch.allocator());
    Array<R> ctd(scratch.allocator());
    Array<R> sp(scratch.allocator());

    const usize max_outer = 3 * n;
    usize outer_iter = 0;
    bool converged = false;

    auto recompute_residual = [&]() noexcept {
        for (usize i = 0; i < m; ++i) rd[i] = d[i];
        gemv(MatrixTranspose::NoTrans, m, n, R(-1), C, m, x, 1, R(1), rd, 1);
        f64 rn = 0.0;
        for (usize i = 0; i < m; ++i) rn += as<f64>(rd[i]) * as<f64>(rd[i]);
        stats.resnorm = rn;
    };

    while (outer_iter < max_outer) {
        gemv(MatrixTranspose::Trans, m, n, R(1), C, m, rd, 1, R(0), w.data(), 1);

        usize t = n;
        R max_w = tol;
        for (usize j = 0; j < n; ++j) {
            if (in_z[j] != 0 && w[j] > max_w) {
                max_w = w[j];
                t = j;
            }
        }
        if (t == n) {
            converged = true;
            break;
        }
        ++outer_iter;
        in_z[t] = 0;

        for (usize inner = 0; inner < max_outer; ++inner) {
            p_idx.clear();
            for (usize j = 0; j < n; ++j) {
                if (in_z[j] == 0) p_idx.push_back(j);
            }
            const usize p = p_idx.size();
            cp_buf.resize(m * p);
            for (usize k = 0; k < p; ++k) {
                keel::mem_copy(cp_buf.data() + k * m, C + p_idx[k] * m, m * sizeof(R));
            }

            ctc.resize(p * p);
            ctd.resize(p);
            sp.resize(p);
            gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, p, p, m, R(1), cp_buf.data(), m, cp_buf.data(), m,
                 R(0), ctc.data(), p);
            gemv(MatrixTranspose::Trans, m, p, R(1), cp_buf.data(), m, d, 1, R(0), ctd.data(), 1);

            if (!lapack::la_solve(p, p, 1, ctc.data(), p, ctd.data(), p, sp.data(), p, scratch.allocator())) {
                break;
            }

            for (usize j = 0; j < n; ++j) s[j] = R(0);
            for (usize k = 0; k < p; ++k) s[p_idx[k]] = sp[k];

            bool all_pos = true;
            for (usize k = 0; k < p; ++k) {
                if (sp[k] <= R(0)) {
                    all_pos = false;
                    break;
                }
            }
            if (all_pos) {
                keel::mem_copy(x, s.data(), n * sizeof(R));
                break;
            }

            R alpha = Limits<R>::infinity();
            for (usize k = 0; k < p; ++k) {
                const usize j = p_idx[k];
                if (sp[k] <= R(0)) {
                    const R denom = x[j] - sp[k];
                    if (denom > R(0)) {
                        const R a = x[j] / denom;
                        if (a < alpha) alpha = a;
                    }
                }
            }
            if (!keel::is_finite(alpha)) break;
            for (usize j = 0; j < n; ++j) x[j] += alpha * (s[j] - x[j]);
            for (usize k = 0; k < p; ++k) {
                const usize j = p_idx[k];
                if (keel::abs(x[j]) < tol) {
                    x[j] = R(0);
                    in_z[j] = 1;
                }
            }
        }
        recompute_residual();
    }

    stats.iterations = outer_iter;
    stats.converged = converged;
    return stats;
}

namespace lapack {

template <LinalgScalar T>
usize rref(usize m, usize n, T* a, usize lda, RealOf<T> tol, usize* pivot_cols) noexcept {
    return rref_impl(a, m, n, lda, tol, pivot_cols);
}

template usize rref<f32>(usize, usize, f32*, usize, f32, usize*) noexcept;
template usize rref<f64>(usize, usize, f64*, usize, f64, usize*) noexcept;
template usize rref<c32>(usize, usize, c32*, usize, f32, usize*) noexcept;
template usize rref<c64>(usize, usize, c64*, usize, f64, usize*) noexcept;

} // namespace lapack

namespace detail {

template <RealScalar R>
NnlsStats lsqnonneg(const R* c, usize m, usize n, const R* d, R* x, R* residual, Allocator* alloc) {
    return lsqnonneg_impl(c, m, n, d, x, residual, alloc);
}

template <LinalgScalar T>
usize rref(T* a, usize m, usize n, RealOf<T> tol, usize* pivot_cols) noexcept {
    return rref_impl(a, m, n, m, tol, pivot_cols);
}

template <LinalgScalar T>
bool gsvd_values(const T* a, usize m, const T* b, usize p, usize n, RealOf<T>* sigmas, Allocator* alloc) {
    return gsvd_values_impl(a, m, b, p, n, sigmas, alloc);
}

template <LinalgScalar T>
bool gsvd_full(
    const T* a,
    usize m,
    const T* b,
    usize p,
    usize n,
    T* u,
    T* v,
    T* x,
    RealOf<T>* c,
    RealOf<T>* s,
    Allocator* alloc
) {
    return gsvd_full_impl(a, m, b, p, n, u, v, x, c, s, alloc);
}

template NnlsStats lsqnonneg<f32>(const f32*, usize, usize, const f32*, f32*, f32*, Allocator*);
template NnlsStats lsqnonneg<f64>(const f64*, usize, usize, const f64*, f64*, f64*, Allocator*);

template usize rref<f32>(f32*, usize, usize, f32, usize*) noexcept;
template usize rref<f64>(f64*, usize, usize, f64, usize*) noexcept;
template usize rref<c32>(c32*, usize, usize, f32, usize*) noexcept;
template usize rref<c64>(c64*, usize, usize, f64, usize*) noexcept;

template bool gsvd_values<f32>(const f32*, usize, const f32*, usize, usize, f32*, Allocator*);
template bool gsvd_values<f64>(const f64*, usize, const f64*, usize, usize, f64*, Allocator*);
template bool gsvd_values<c32>(const c32*, usize, const c32*, usize, usize, f32*, Allocator*);
template bool gsvd_values<c64>(const c64*, usize, const c64*, usize, usize, f64*, Allocator*);

template bool gsvd_full<f32>(const f32*, usize, const f32*, usize, usize, f32*, f32*, f32*, f32*, f32*, Allocator*);
template bool gsvd_full<f64>(const f64*, usize, const f64*, usize, usize, f64*, f64*, f64*, f64*, f64*, Allocator*);
template bool gsvd_full<c32>(const c32*, usize, const c32*, usize, usize, c32*, c32*, c32*, f32*, f32*, Allocator*);
template bool gsvd_full<c64>(const c64*, usize, const c64*, usize, usize, c64*, c64*, c64*, f64*, f64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
