#include "solve_internal.h"

namespace keel::linalg {

namespace {

using solve_detail::abs_mod;
using solve_detail::abs_sq;
using solve_detail::cabs1;
using solve_detail::conj_val;
using solve_detail::is_zero_val;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::real_part;
using solve_detail::update_elem_ssq;
using solve_detail::update_sum_sq;
using solve_detail::zero_val;

// ============================================================================
// Matrix Norms (lange, lansy, lanhe, lantr) across f32, f64, c32, c64
// ============================================================================

template <typename T>
RealOf<T> matrix_norm_impl(MatrixNorm norm, usize m, usize n, const T* A, usize lda, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) return R(0);

    switch (norm) {
        case MatrixNorm::MaxAbs: {
            R best = R(0);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < m; ++i) {
                    const R v = abs_mod(A[i + j * lda]);
                    if (!keel::is_finite(v)) return v;
                    if (v > best) best = v;
                }
            }
            return best;
        }
        case MatrixNorm::One: {
            R best = R(0);
            for (usize j = 0; j < n; ++j) {
                R csum = R(0);
                for (usize i = 0; i < m; ++i) csum += abs_mod(A[i + j * lda]);
                if (!keel::is_finite(csum)) return csum;
                if (csum > best) best = csum;
            }
            return best;
        }
        case MatrixNorm::Inf: {
            ArenaTemp scratch = get_scratch(alloc);
            Array<R> row_sums(m, R(0), scratch.allocator());
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < m; ++i) {
                    row_sums[i] += abs_mod(A[i + j * lda]);
                }
            }
            R best = R(0);
            for (usize i = 0; i < m; ++i) {
                if (!keel::is_finite(row_sums[i])) return row_sums[i];
                if (row_sums[i] > best) best = row_sums[i];
            }
            return best;
        }
        case MatrixNorm::Frobenius: {
            R scale = R(0);
            R sumsq = R(1);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < m; ++i) {
                    update_elem_ssq<T>(scale, sumsq, A[i + j * lda]);
                }
            }
            return scale * keel::sqrt(sumsq);
        }
    }
    return R(0);
}

template <typename T>
RealOf<T> sym_or_herm_norm_impl(MatrixNorm norm, MatrixUplo uplo, bool herm, usize n, const T* A, usize lda,
                                Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);

    const auto diag_abs = [&](usize i) noexcept -> R {
        const T d = A[i + i * lda];
        if constexpr (kIsComplex<T>) {
            return herm ? keel::abs(d.real()) : abs_mod(d);
        } else {
            (void)herm;
            return keel::abs(d);
        }
    };

    switch (norm) {
        case MatrixNorm::MaxAbs: {
            R best = R(0);
            for (usize j = 0; j < n; ++j) {
                if (uplo == MatrixUplo::Upper) {
                    for (usize i = 0; i < j; ++i) {
                        const R v = abs_mod(A[i + j * lda]);
                        if (!keel::is_finite(v)) return v;
                        if (v > best) best = v;
                    }
                } else {
                    for (usize i = j + 1; i < n; ++i) {
                        const R v = abs_mod(A[i + j * lda]);
                        if (!keel::is_finite(v)) return v;
                        if (v > best) best = v;
                    }
                }
                const R vd = diag_abs(j);
                if (!keel::is_finite(vd)) return vd;
                if (vd > best) best = vd;
            }
            return best;
        }
        case MatrixNorm::One:
        case MatrixNorm::Inf: {
            ArenaTemp scratch = get_scratch(alloc);
            Array<R> col_sums(n, R(0), scratch.allocator());
            if (uplo == MatrixUplo::Upper) {
                for (usize j = 0; j < n; ++j) {
                    R s = R(0);
                    for (usize i = 0; i < j; ++i) {
                        const R v = abs_mod(A[i + j * lda]);
                        s += v;
                        col_sums[i] += v;
                    }
                    col_sums[j] += s + diag_abs(j);
                }
            } else {
                for (usize j = 0; j < n; ++j) {
                    R s = diag_abs(j);
                    for (usize i = j + 1; i < n; ++i) {
                        const R v = abs_mod(A[i + j * lda]);
                        s += v;
                        col_sums[i] += v;
                    }
                    col_sums[j] += s;
                }
            }
            R best = R(0);
            for (usize i = 0; i < n; ++i) {
                if (!keel::is_finite(col_sums[i])) return col_sums[i];
                if (col_sums[i] > best) best = col_sums[i];
            }
            return best;
        }
        case MatrixNorm::Frobenius: {
            R scale = R(0);
            R sumsq = R(1);
            for (usize j = 0; j < n; ++j) {
                if (uplo == MatrixUplo::Upper) {
                    for (usize i = 0; i < j; ++i) update_elem_ssq<T>(scale, sumsq, A[i + j * lda]);
                } else {
                    for (usize i = j + 1; i < n; ++i) update_elem_ssq<T>(scale, sumsq, A[i + j * lda]);
                }
            }
            // Off-diagonals are counted twice; scale contribution first, then add diagonal squares.
            sumsq *= R(2);
            for (usize j = 0; j < n; ++j) {
                if constexpr (kIsComplex<T>) {
                    if (herm) {
                        update_sum_sq<T>(scale, sumsq, keel::abs(A[j + j * lda].real()));
                    } else {
                        update_elem_ssq<T>(scale, sumsq, A[j + j * lda]);
                    }
                } else {
                    update_sum_sq<T>(scale, sumsq, keel::abs(A[j + j * lda]));
                }
            }
            return scale * keel::sqrt(sumsq);
        }
    }
    return R(0);
}

template <typename T>
RealOf<T> tri_norm_impl(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda,
                        Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    switch (norm) {
        case MatrixNorm::MaxAbs: {
            R best = is_unit ? R(1) : R(0);
            for (usize j = 0; j < n; ++j) {
                if (is_upper) {
                    for (usize i = 0; i < j; ++i) {
                        const R v = abs_mod(A[i + j * lda]);
                        if (!keel::is_finite(v)) return v;
                        if (v > best) best = v;
                    }
                } else {
                    for (usize i = j + 1; i < n; ++i) {
                        const R v = abs_mod(A[i + j * lda]);
                        if (!keel::is_finite(v)) return v;
                        if (v > best) best = v;
                    }
                }
                if (!is_unit) {
                    const R v = abs_mod(A[j + j * lda]);
                    if (!keel::is_finite(v)) return v;
                    if (v > best) best = v;
                }
            }
            return best;
        }
        case MatrixNorm::One: {
            R best = R(0);
            for (usize j = 0; j < n; ++j) {
                R s = is_unit ? R(1) : abs_mod(A[j + j * lda]);
                if (is_upper) {
                    for (usize i = 0; i < j; ++i) s += abs_mod(A[i + j * lda]);
                } else {
                    for (usize i = j + 1; i < n; ++i) s += abs_mod(A[i + j * lda]);
                }
                if (!keel::is_finite(s)) return s;
                if (s > best) best = s;
            }
            return best;
        }
        case MatrixNorm::Inf: {
            ArenaTemp scratch = get_scratch(alloc);
            Array<R> row_sums(n, is_unit ? R(1) : R(0), scratch.allocator());
            for (usize j = 0; j < n; ++j) {
                if (!is_unit) row_sums[j] += abs_mod(A[j + j * lda]);
                if (is_upper) {
                    for (usize i = 0; i < j; ++i) row_sums[i] += abs_mod(A[i + j * lda]);
                } else {
                    for (usize i = j + 1; i < n; ++i) row_sums[i] += abs_mod(A[i + j * lda]);
                }
            }
            R best = R(0);
            for (usize i = 0; i < n; ++i) {
                if (!keel::is_finite(row_sums[i])) return row_sums[i];
                if (row_sums[i] > best) best = row_sums[i];
            }
            return best;
        }
        case MatrixNorm::Frobenius: {
            R scale = is_unit ? R(1) : R(0);
            R sumsq = is_unit ? as<R>(n) : R(1);
            if (!is_unit) {
                for (usize j = 0; j < n; ++j) update_elem_ssq<T>(scale, sumsq, A[j + j * lda]);
            }
            for (usize j = 0; j < n; ++j) {
                if (is_upper) {
                    for (usize i = 0; i < j; ++i) update_elem_ssq<T>(scale, sumsq, A[i + j * lda]);
                } else {
                    for (usize i = j + 1; i < n; ++i) update_elem_ssq<T>(scale, sumsq, A[i + j * lda]);
                }
            }
            return scale * keel::sqrt(sumsq);
        }
    }
    return R(0);
}

// ============================================================================
// Householder QR Solve for Tall Systems (m >= n) across all 4 types
// ============================================================================

template <typename T>
bool qr_solve_house(T* A, usize m, usize n, T* B, usize nrhs, T* X, Allocator* mr) noexcept {
    using R = RealOf<T>;
    Array<T> v(m, mr);

    for (usize k = 0; k < n; ++k) {
        R norm_sq = R(0);
        for (usize i = k; i < m; ++i) norm_sq += abs_sq(A[i + k * m]);
        if (norm_sq == R(0)) return false;

        const T xk = A[k + k * m];
        const R norm = keel::sqrt(norm_sq);

        T alpha;
        if constexpr (kIsComplex<T>) {
            const R ax = keel::abs(xk);
            const T phase = (ax > R(0)) ? (xk / ax) : one_val<T>();
            alpha = -phase * norm;
        } else {
            alpha = (xk >= R(0)) ? -norm : norm;
        }

        v[k] = xk - alpha;
        for (usize i = k + 1; i < m; ++i) v[i] = A[i + k * m];

        R v_norm_sq = abs_sq(v[k]);
        for (usize i = k + 1; i < m; ++i) v_norm_sq += abs_sq(v[i]);
        if (v_norm_sq == R(0)) {
            A[k + k * m] = alpha;
            continue;
        }
        const R tau = R(2) / v_norm_sq;

        for (usize j = k + 1; j < n; ++j) {
            T dot_v = zero_val<T>();
            for (usize i = k; i < m; ++i) dot_v += conj_val(v[i]) * A[i + j * m];
            const T s = T(tau) * dot_v;
            for (usize i = k; i < m; ++i) A[i + j * m] -= s * v[i];
        }
        for (usize j = 0; j < nrhs; ++j) {
            T dot_v = zero_val<T>();
            for (usize i = k; i < m; ++i) dot_v += conj_val(v[i]) * B[i + j * m];
            const T s = T(tau) * dot_v;
            for (usize i = k; i < m; ++i) B[i + j * m] -= s * v[i];
        }

        A[k + k * m] = alpha;
    }

    for (usize j = 0; j < nrhs; ++j) {
        for (usize i = n; i-- > 0;) {
            T s = B[i + j * m];
            for (usize k = i + 1; k < n; ++k) s -= A[i + k * m] * X[k + j * n];
            const T r_ii = A[i + i * m];
            if (is_zero_val(r_ii)) return false;
            X[i + j * n] = s / r_ii;
        }
    }
    return true;
}

// ============================================================================
// Tiny & Small LU Solvers (4 types)
// ============================================================================

template <typename T>
bool la_solve_tiny(const T* A, usize lda, const T* B, usize ldb, T* X, usize ldx, usize n, usize nrhs) noexcept {
    using R = RealOf<T>;
    alignas(64) T LU[64];
    T inv_diag[8];
    usize perm[8];

    const R safe_hi = IsSame<R, f32> ? R(1e18) : R(1e140);
    const R safe_lo = R(1) / safe_hi;

    for (usize i = 0; i < n; ++i) perm[i] = i;
    for (usize col = 0; col < n; ++col) {
        for (usize row = 0; row < n; ++row) LU[row + col * n] = A[row + col * lda];
    }

    bool all_safe_inv = true;
    for (usize k = 0; k < n; ++k) {
        usize pivot = k;
        R pmax = cabs1(LU[k + k * n]);
        for (usize i = k + 1; i < n; ++i) {
            const R v = cabs1(LU[i + k * n]);
            if (v > pmax) {
                pmax = v;
                pivot = i;
            }
        }
        if (pmax == R(0)) return false;
        if (pivot != k) {
            keel::swap(perm[k], perm[pivot]);
            for (usize c = 0; c < n; ++c) keel::swap(LU[k + c * n], LU[pivot + c * n]);
        }

        const T diag = LU[k + k * n];
        const R ad = cabs1(diag);
        if (ad > safe_lo && ad < safe_hi) {
            const T inv_p = one_val<T>() / diag;
            inv_diag[k] = inv_p;
            for (usize i = k + 1; i < n; ++i) {
                const T lik = LU[i + k * n] * inv_p;
                LU[i + k * n] = lik;
                for (usize c = k + 1; c < n; ++c) LU[i + c * n] -= lik * LU[k + c * n];
            }
        } else {
            all_safe_inv = false;
            inv_diag[k] = zero_val<T>();
            for (usize i = k + 1; i < n; ++i) {
                const T lik = LU[i + k * n] / diag;
                LU[i + k * n] = lik;
                for (usize c = k + 1; c < n; ++c) LU[i + c * n] -= lik * LU[k + c * n];
            }
        }
    }

    if constexpr (IsSame<T, c64>) {
        if (all_safe_inv) {
            linalg_detail::solve_lu_tiny_complex(n, nrhs, LU, inv_diag, perm, B, ldb, X, ldx);
            return true;
        }
    }

    usize j = 0;
    if constexpr (!kIsComplex<T>) {
        if (all_safe_inv) {
            for (; j + 3 < nrhs; j += 4) {
                T c0[8], c1[8], c2[8], c3[8];
                const T* b0 = B + (j + 0) * ldb;
                const T* b1 = B + (j + 1) * ldb;
                const T* b2 = B + (j + 2) * ldb;
                const T* b3 = B + (j + 3) * ldb;
                for (usize r = 0; r < n; ++r) {
                    const usize pr = perm[r];
                    c0[r] = b0[pr];
                    c1[r] = b1[pr];
                    c2[r] = b2[pr];
                    c3[r] = b3[pr];
                }
                for (usize k = 0; k < n; ++k) {
                    const T x0 = c0[k], x1 = c1[k], x2 = c2[k], x3 = c3[k];
                    const T* l_col = LU + k * n;
                    for (usize i = k + 1; i < n; ++i) {
                        const T lik = l_col[i];
                        c0[i] -= lik * x0;
                        c1[i] -= lik * x1;
                        c2[i] -= lik * x2;
                        c3[i] -= lik * x3;
                    }
                }
                for (usize k = n; k-- > 0;) {
                    const T inv_d = inv_diag[k];
                    const T x0 = c0[k] * inv_d, x1 = c1[k] * inv_d, x2 = c2[k] * inv_d, x3 = c3[k] * inv_d;
                    c0[k] = x0;
                    c1[k] = x1;
                    c2[k] = x2;
                    c3[k] = x3;
                    const T* u_col = LU + k * n;
                    for (usize i = 0; i < k; ++i) {
                        const T uik = u_col[i];
                        c0[i] -= uik * x0;
                        c1[i] -= uik * x1;
                        c2[i] -= uik * x2;
                        c3[i] -= uik * x3;
                    }
                }
                T* x0p = X + (j + 0) * ldx;
                T* x1p = X + (j + 1) * ldx;
                T* x2p = X + (j + 2) * ldx;
                T* x3p = X + (j + 3) * ldx;
                for (usize r = 0; r < n; ++r) {
                    x0p[r] = c0[r];
                    x1p[r] = c1[r];
                    x2p[r] = c2[r];
                    x3p[r] = c3[r];
                }
            }
        }
    }

    T col_buf[8];
    for (; j < nrhs; ++j) {
        const T* bcol = B + j * ldb;
        for (usize r = 0; r < n; ++r) col_buf[r] = bcol[perm[r]];
        for (usize k = 0; k < n; ++k) {
            const T xk = col_buf[k];
            for (usize i = k + 1; i < n; ++i) col_buf[i] -= LU[i + k * n] * xk;
        }
        for (usize k = n; k-- > 0;) {
            const T xk = all_safe_inv ? (col_buf[k] * inv_diag[k]) : (col_buf[k] / LU[k + k * n]);
            col_buf[k] = xk;
            for (usize i = 0; i < k; ++i) col_buf[i] -= LU[i + k * n] * xk;
        }
        T* xcol = X + j * ldx;
        for (usize r = 0; r < n; ++r) xcol[r] = col_buf[r];
    }
    return true;
}

template <typename T>
bool la_solve_small_fastpath(const T* A, usize lda, const T* B, usize ldb, T* X, usize ldx, usize n,
                             usize nrhs) noexcept {
    using R = RealOf<T>;
    alignas(64) T LU_stack[96 * 96];
    alignas(64) i32 piv_stack[96];

    const R safe_hi = IsSame<R, f32> ? R(1e18) : R(1e140);
    const R safe_lo = R(1) / safe_hi;

    for (usize col = 0; col < n; ++col) keel::mem_copy(LU_stack + col * n, A + col * lda, n * sizeof(T));
    for (usize col = 0; col < nrhs; ++col) keel::mem_copy(X + col * ldx, B + col * ldb, n * sizeof(T));

    if (!lu_panel(LU_stack, n, piv_stack, n, n, 0)) return false;

    row_permute(nrhs, X, ldx, 0, n, piv_stack, 1);

    T inv_diag[96];
    bool safe_inv[96];
    for (usize k = 0; k < n; ++k) {
        const T diag = LU_stack[k + k * n];
        const R ad = cabs1(diag);
        safe_inv[k] = (ad > safe_lo && ad < safe_hi);
        inv_diag[k] = safe_inv[k] ? (one_val<T>() / diag) : zero_val<T>();
    }

    usize j = 0;
    for (; j + 3 < nrhs; j += 4) {
        T* x_col0 = X + (j + 0) * ldx;
        T* x_col1 = X + (j + 1) * ldx;
        T* x_col2 = X + (j + 2) * ldx;
        T* x_col3 = X + (j + 3) * ldx;

        for (usize k = 0; k < n; ++k) {
            const T x0 = x_col0[k], x1 = x_col1[k], x2 = x_col2[k], x3 = x_col3[k];
            const T* l_col = LU_stack + k * n;
            for (usize i = k + 1; i < n; ++i) {
                const T lik = l_col[i];
                x_col0[i] -= lik * x0;
                x_col1[i] -= lik * x1;
                x_col2[i] -= lik * x2;
                x_col3[i] -= lik * x3;
            }
        }
        for (usize k = n; k-- > 0;) {
            if (safe_inv[k]) {
                const T inv_d = inv_diag[k];
                x_col0[k] *= inv_d;
                x_col1[k] *= inv_d;
                x_col2[k] *= inv_d;
                x_col3[k] *= inv_d;
            } else {
                const T diag = LU_stack[k + k * n];
                x_col0[k] /= diag;
                x_col1[k] /= diag;
                x_col2[k] /= diag;
                x_col3[k] /= diag;
            }
            const T x0 = x_col0[k], x1 = x_col1[k], x2 = x_col2[k], x3 = x_col3[k];
            const T* u_col = LU_stack + k * n;
            for (usize i = 0; i < k; ++i) {
                const T uik = u_col[i];
                x_col0[i] -= uik * x0;
                x_col1[i] -= uik * x1;
                x_col2[i] -= uik * x2;
                x_col3[i] -= uik * x3;
            }
        }
    }

    for (; j < nrhs; ++j) {
        T* x_col = X + j * ldx;
        for (usize k = 0; k < n; ++k) {
            const T xkj = x_col[k];
            if (is_zero_val(xkj)) continue;
            if (k + 1 < n) axpy(n - k - 1, -xkj, LU_stack + k + 1 + k * n, x_col + k + 1);
        }
        for (usize k = n; k-- > 0;) {
            x_col[k] = safe_inv[k] ? (x_col[k] * inv_diag[k]) : (x_col[k] / LU_stack[k + k * n]);
            const T xkj = x_col[k];
            if (!is_zero_val(xkj) && k > 0) axpy(k, -xkj, LU_stack + k * n, x_col);
        }
    }
    return true;
}

template <typename T>
bool la_solve_impl(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, Allocator* mr) noexcept {
    if (m < n || m == 0 || n == 0 || nrhs == 0) return false;

    if (m == n) {
        if (n <= 8) return la_solve_tiny(A, m, B, m, X, m, n, nrhs);
        constexpr usize kSmallFastWork = 262144;
        if (n <= 96 && (nrhs <= 96 || nrhs <= kSmallFastWork / (n * n))) {
            return la_solve_small_fastpath(A, m, B, m, X, m, n, nrhs);
        }
    }

    ArenaTemp arena = get_scratch(mr);

    if (m == n) {
        Array<T> A_lu(n * n, arena.allocator());
        keel::mem_copy(A_lu.data(), A, n * n * sizeof(T));
        Array<i32> piv(n, arena.allocator());
        if (!lu_factor(A_lu.data(), n, piv.data(), n, n)) return false;
        keel::mem_copy(X, B, n * nrhs * sizeof(T));
        return lu_solve(MatrixTranspose::NoTrans, n, nrhs, A_lu.data(), n, piv.data(), X, n);
    }

    Array<T> A_qr(m * n, arena.allocator());
    Array<T> B_qr(m * nrhs, arena.allocator());
    keel::mem_copy(A_qr.data(), A, m * n * sizeof(T));
    keel::mem_copy(B_qr.data(), B, m * nrhs * sizeof(T));
    return qr_solve_house(A_qr.data(), m, n, B_qr.data(), nrhs, X, arena.allocator());
}

template <typename T>
bool matrix_inv_impl(const T* A, usize n, T* A_inv, Allocator* alloc) noexcept {
    if (n == 0) return true;
    if (A != A_inv) keel::mem_copy(A_inv, A, n * n * sizeof(T));
    ArenaTemp scratch = get_scratch(alloc);
    Array<i32> piv(n, scratch.allocator());
    if (!lu_factor(A_inv, n, piv.data(), n, n)) return false;
    return lu_inv(n, A_inv, n, piv.data(), scratch.allocator());
}

} // namespace

#define KEEL_LINALG_DEFINE_SOLVE_FRONT(T, R)                                                                           \
    R matrix_norm(MatrixNorm norm, usize m, usize n, const T* A, usize lda, Allocator* alloc) noexcept {               \
        return matrix_norm_impl(norm, m, n, A, lda, alloc);                                                            \
    }                                                                                                                  \
    R sym_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* A, usize lda, Allocator* alloc) noexcept {          \
        return sym_or_herm_norm_impl(norm, uplo, false, n, A, lda, alloc);                                             \
    }                                                                                                                  \
    R herm_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* A, usize lda, Allocator* alloc) noexcept {         \
        return sym_or_herm_norm_impl(norm, uplo, kIsComplex<T>, n, A, lda, alloc);                                     \
    }                                                                                                                  \
    R tri_norm(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda,                      \
               Allocator* alloc) noexcept {                                                                            \
        return tri_norm_impl(norm, uplo, diag, n, A, lda, alloc);                                                      \
    }                                                                                                                  \
    bool la_solve(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, Allocator* alloc) noexcept {             \
        return la_solve_impl(A, m, n, B, nrhs, X, alloc);                                                              \
    }                                                                                                                  \
    bool matrix_inv(const T* A, usize n, T* A_inv, Allocator* alloc) noexcept {                                        \
        return matrix_inv_impl(A, n, A_inv, alloc);                                                                    \
    }

KEEL_LINALG_DEFINE_SOLVE_FRONT(f32, f32)
KEEL_LINALG_DEFINE_SOLVE_FRONT(f64, f64)
KEEL_LINALG_DEFINE_SOLVE_FRONT(c32, f32)
KEEL_LINALG_DEFINE_SOLVE_FRONT(c64, f64)

#undef KEEL_LINALG_DEFINE_SOLVE_FRONT

} // namespace keel::linalg
