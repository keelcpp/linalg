#include "solve_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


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
            keel::unused(herm);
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

    if (!lapack::lu_panel(n, n, LU_stack, n, piv_stack, 0)) return false;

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
bool la_solve_square_common(
    const T* A,
    usize lda,
    const T* B,
    usize ldb,
    T* X,
    usize ldx,
    usize n,
    usize nrhs,
    bool allow_singular_ieee,
    Allocator* mr
) noexcept {
    if (n == 0 || nrhs == 0) return true;

    if (n <= 8) {
        if (la_solve_tiny(A, lda, B, ldb, X, ldx, n, nrhs)) return true;
        if (!allow_singular_ieee) return false;
    }
    constexpr usize kSmallFastWork = 262144;
    if (n > 8 && n <= 96 && (nrhs <= 96 || nrhs <= kSmallFastWork / (n * n))) {
        if (la_solve_small_fastpath(A, lda, B, ldb, X, ldx, n, nrhs)) return true;
        if (!allow_singular_ieee) return false;
    }

    ArenaTemp arena = get_scratch(mr);

    if (n >= 16) {
        bool all_diag_nz = true;
        for (usize i = 0; i < n; ++i) {
            if (is_zero_val(A[i + i * lda])) {
                all_diag_nz = false;
                break;
            }
        }
        if (all_diag_nz) {
            bool is_upper = true;
            for (usize j = 0; j < n && is_upper; ++j) {
                const T* col = A + j * lda;
                for (usize i = j + 1; i < n; ++i) {
                    if (!is_zero_val(col[i])) {
                        is_upper = false;
                        break;
                    }
                }
            }
            bool is_lower = true;
            for (usize j = 1; j < n && is_lower; ++j) {
                const T* col = A + j * lda;
                for (usize i = 0; i < j; ++i) {
                    if (!is_zero_val(col[i])) {
                        is_lower = false;
                        break;
                    }
                }
            }
            if (is_upper || is_lower) {
                if (X != B || ldx != ldb) {
                    for (usize col = 0; col < nrhs; ++col) {
                        keel::mem_copy(X + col * ldx, B + col * ldb, n * sizeof(T));
                    }
                }
                if (is_upper && is_lower) {
                    for (usize i = 0; i < n; ++i) {
                        const T inv_d = one_val<T>() / A[i + i * lda];
                        for (usize col = 0; col < nrhs; ++col) {
                            X[i + col * ldx] *= inv_d;
                        }
                    }
                    return true;
                }
                trsm(MatrixSide::Left, is_upper ? MatrixUplo::Upper : MatrixUplo::Lower,
                     MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, nrhs, one_val<T>(), A, lda, X, ldx);
                return true;
            }
        }
    }

    Array<T> A_lu(n * n, arena.allocator());
    for (usize col = 0; col < n; ++col) {
        keel::mem_copy(A_lu.data() + col * n, A + col * lda, n * sizeof(T));
    }

    if (n >= 32) {
        bool herm_pos_diag = true;
        for (usize i = 0; i < n; ++i) {
            const T d = A[i + i * lda];
            const RealOf<T> dr = real_part(d);
            if (dr <= RealOf<T>(0) || !keel::is_finite(dr)) {
                herm_pos_diag = false;
                break;
            }
            if constexpr (kIsComplex<T>) {
                if (d.imag() != RealOf<T>(0)) {
                    herm_pos_diag = false;
                    break;
                }
            }
        }
        for (usize j = 1; j < n && herm_pos_diag; ++j) {
            const T* col_j = A + j * lda;
            for (usize i = 0; i < j; ++i) {
                if (!(col_j[i] == conj_val(A[j + i * lda]))) {
                    herm_pos_diag = false;
                    break;
                }
            }
        }
        if (herm_pos_diag) {
            if (cholesky_factor(MatrixUplo::Upper, n, A_lu.data(), n) == 0) {
                if (X != B || ldx != ldb) {
                    for (usize col = 0; col < nrhs; ++col) {
                        keel::mem_copy(X + col * ldx, B + col * ldb, n * sizeof(T));
                    }
                }
                return cholesky_solve(MatrixUplo::Upper, n, nrhs, A_lu.data(), n, X, ldx);
            }
            for (usize col = 0; col < n; ++col) {
                keel::mem_copy(A_lu.data() + col * n, A + col * lda, col + 1 <= n ? (col + 1) * sizeof(T) : n * sizeof(T));
            }
        }
    }

    Array<i32> piv(n, arena.allocator());
    if (lu_factor(n, n, A_lu.data(), n, piv.data())) {
        if (X != B || ldx != ldb) {
            for (usize col = 0; col < nrhs; ++col) {
                keel::mem_copy(X + col * ldx, B + col * ldb, n * sizeof(T));
            }
        }
        return lu_solve(MatrixTranspose::NoTrans, n, nrhs, A_lu.data(), n, piv.data(), X, ldx);
    }

    if (!allow_singular_ieee) return false;

    // Singular square solve: recompute LU with partial pivoting (which succeeds with zero U(j,j))
    // and apply IEEE-754 division by zero pivots during backward substitution.
    for (usize col = 0; col < n; ++col) {
        keel::mem_copy(A_lu.data() + col * n, A + col * lda, n * sizeof(T));
    }
    if (X != B || ldx != ldb) {
        for (usize col = 0; col < nrhs; ++col) {
            keel::mem_copy(X + col * ldx, B + col * ldb, n * sizeof(T));
        }
    }
    keel::unused(lu_factor_general(n, n, A_lu.data(), n, piv.data()));
    row_permute(nrhs, X, ldx, 0, n, piv.data(), 1);
    trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit,
         n, nrhs, one_val<T>(), A_lu.data(), n, X, ldx);
    for (usize col = 0; col < nrhs; ++col) {
        solve_singular_upper_tri(A_lu.data(), X + col * ldx, n, 1);
    }
    return true;
}

template <typename T>
bool la_solve_impl(
    usize m,
    usize n,
    usize nrhs,
    const T* A,
    usize lda,
    const T* B,
    usize ldb,
    T* X,
    usize ldx,
    Allocator* mr
) noexcept {
    if (m == 0 || n == 0 || nrhs == 0) return false;
    if (lda < m || ldb < m || ldx < n) return false;

    if (m == n) {
        return la_solve_square_common(A, lda, B, ldb, X, ldx, n, nrhs, false, mr);
    }

    ArenaTemp arena = get_scratch(mr);

    if (m < n) {
        Allocator* salloc = arena.allocator();
        Array<T> A_work(m * n, zero_val<T>(), salloc);
        for (usize col = 0; col < n; ++col) {
            keel::mem_copy(A_work.data() + col * m, A + col * lda, m * sizeof(T));
        }
        Array<T> Q(m * m, zero_val<T>(), salloc);
        Array<T> R(m * n, zero_val<T>(), salloc);
        Array<usize> perm(n, usize(0), salloc);
        detail::qr_pivoted(A_work.data(), m, n, Q.data(), R.data(), perm.data(), salloc);

        for (usize col = 0; col < nrhs; ++col) {
            for (usize i = 0; i < n; ++i) {
                X[i + col * ldx] = zero_val<T>();
            }
        }

        const RealOf<T> r00 = abs_mod(R[0]);
        const RealOf<T> tol = as<RealOf<T>>(n) * Limits<RealOf<T>>::kEpsilon * r00;
        usize rank = 0;
        while (rank < m && abs_mod(R[rank + rank * m]) > tol) {
            ++rank;
        }
        if (rank == 0) return true;

        Array<T> Qb(m * nrhs, zero_val<T>(), salloc);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
             m, nrhs, m, one_val<T>(), Q.data(), m, B, ldb, zero_val<T>(), Qb.data(), m);

        for (usize col = 0; col < nrhs; ++col) {
            for (usize ii = rank; ii-- > 0;) {
                T rhs = Qb[ii + col * m];
                for (usize j = ii + 1; j < rank; ++j) {
                    rhs -= R[ii + j * m] * Qb[j + col * m];
                }
                Qb[ii + col * m] = rhs / R[ii + ii * m];
            }
            for (usize i = 0; i < rank; ++i) {
                X[perm[i] + col * ldx] = Qb[i + col * m];
            }
        }
        return true;
    }

    Array<T> A_work(m * n, zero_val<T>(), arena.allocator());
    Array<T> B_work(m * nrhs, zero_val<T>(), arena.allocator());
    for (usize col = 0; col < n; ++col) {
        keel::mem_copy(A_work.data() + col * m, A + col * lda, m * sizeof(T));
    }
    for (usize col = 0; col < nrhs; ++col) {
        keel::mem_copy(B_work.data() + col * m, B + col * ldb, m * sizeof(T));
    }
    if (!lapack::lstsq(MatrixTranspose::NoTrans, m, n, nrhs, A_work.data(), m, B_work.data(), m, arena.allocator())) {
        return false;
    }
    for (usize col = 0; col < nrhs; ++col) {
        keel::mem_copy(X + col * ldx, B_work.data() + col * m, n * sizeof(T));
    }
    return true;
}

template <typename T>
bool matrix_inv_impl(const T* A, usize n, T* A_inv, Allocator* alloc) noexcept {
    if (n == 0) return true;
    if (A != A_inv) keel::mem_copy(A_inv, A, n * n * sizeof(T));
    ArenaTemp scratch = get_scratch(alloc);
    Array<i32> piv(n, scratch.allocator());
    if (!lu_factor(n, n, A_inv, n, piv.data())) return false;
    return lu_inv(n, A_inv, n, piv.data(), scratch.allocator());
}

} // namespace

namespace lapack {

template <LinalgScalar T>
RealOf<T> matrix_norm(MatrixNorm norm, usize m, usize n, const T* a, usize lda, Allocator* alloc) {
    return matrix_norm_impl(norm, m, n, a, lda, alloc);
}

template <LinalgScalar T>
RealOf<T> sym_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* a, usize lda, Allocator* alloc) {
    return sym_or_herm_norm_impl(norm, uplo, false, n, a, lda, alloc);
}

template <LinalgScalar T>
RealOf<T> herm_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* a, usize lda, Allocator* alloc) {
    return sym_or_herm_norm_impl(norm, uplo, kIsComplex<T>, n, a, lda, alloc);
}

template <LinalgScalar T>
RealOf<T> tri_norm(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* a, usize lda, Allocator* alloc) {
    return tri_norm_impl(norm, uplo, diag, n, a, lda, alloc);
}

template <LinalgScalar T>
bool la_solve(
    usize m,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    T* x,
    usize ldx,
    Allocator* alloc
) {
    return la_solve_impl(m, n, nrhs, a, lda, b, ldb, x, ldx, alloc);
}

template <LinalgScalar T>
void la_solve_square_ieee(
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    T* x,
    usize ldx,
    usize n,
    usize nrhs,
    Allocator* alloc
) noexcept {
    keel::unused(la_solve_square_common(a, lda, b, ldb, x, ldx, n, nrhs, true, alloc));
}

template f32 matrix_norm<f32>(MatrixNorm, usize, usize, const f32*, usize, Allocator*);
template f64 matrix_norm<f64>(MatrixNorm, usize, usize, const f64*, usize, Allocator*);
template f32 matrix_norm<c32>(MatrixNorm, usize, usize, const c32*, usize, Allocator*);
template f64 matrix_norm<c64>(MatrixNorm, usize, usize, const c64*, usize, Allocator*);

template f32 sym_norm<f32>(MatrixNorm, MatrixUplo, usize, const f32*, usize, Allocator*);
template f64 sym_norm<f64>(MatrixNorm, MatrixUplo, usize, const f64*, usize, Allocator*);
template f32 sym_norm<c32>(MatrixNorm, MatrixUplo, usize, const c32*, usize, Allocator*);
template f64 sym_norm<c64>(MatrixNorm, MatrixUplo, usize, const c64*, usize, Allocator*);

template f32 herm_norm<f32>(MatrixNorm, MatrixUplo, usize, const f32*, usize, Allocator*);
template f64 herm_norm<f64>(MatrixNorm, MatrixUplo, usize, const f64*, usize, Allocator*);
template f32 herm_norm<c32>(MatrixNorm, MatrixUplo, usize, const c32*, usize, Allocator*);
template f64 herm_norm<c64>(MatrixNorm, MatrixUplo, usize, const c64*, usize, Allocator*);

template f32 tri_norm<f32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f32*, usize, Allocator*);
template f64 tri_norm<f64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f64*, usize, Allocator*);
template f32 tri_norm<c32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c32*, usize, Allocator*);
template f64 tri_norm<c64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c64*, usize, Allocator*);

template bool la_solve<f32>(usize, usize, usize, const f32*, usize, const f32*, usize, f32*, usize, Allocator*);
template bool la_solve<f64>(usize, usize, usize, const f64*, usize, const f64*, usize, f64*, usize, Allocator*);
template bool la_solve<c32>(usize, usize, usize, const c32*, usize, const c32*, usize, c32*, usize, Allocator*);
template bool la_solve<c64>(usize, usize, usize, const c64*, usize, const c64*, usize, c64*, usize, Allocator*);

template void la_solve_square_ieee<f32>(const f32*, usize, const f32*, usize, f32*, usize, usize, usize, Allocator*) noexcept;
template void la_solve_square_ieee<f64>(const f64*, usize, const f64*, usize, f64*, usize, usize, usize, Allocator*) noexcept;
template void la_solve_square_ieee<c32>(const c32*, usize, const c32*, usize, c32*, usize, usize, usize, Allocator*) noexcept;
template void la_solve_square_ieee<c64>(const c64*, usize, const c64*, usize, c64*, usize, usize, usize, Allocator*) noexcept;

} // namespace lapack

namespace detail {

template <LinalgScalar T>
bool matrix_inv(const T* a, usize n, T* a_inv, Allocator* alloc) {
    return matrix_inv_impl(a, n, a_inv, alloc);
}

template bool matrix_inv<f32>(const f32*, usize, f32*, Allocator*);
template bool matrix_inv<f64>(const f64*, usize, f64*, Allocator*);
template bool matrix_inv<c32>(const c32*, usize, c32*, Allocator*);
template bool matrix_inv<c64>(const c64*, usize, c64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
