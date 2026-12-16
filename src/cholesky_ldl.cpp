#include "solve_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using solve_detail::abs_mod;
using solve_detail::abs_sq;
using solve_detail::conj_val;
using solve_detail::dot_contig;
using solve_detail::estimate_inv_1norm;
using solve_detail::is_zero_val;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::real_part;
using solve_detail::safe_trsv;
using solve_detail::zero_val;

template <typename T>
[[nodiscard]] inline T sym_diag_val(const T& x, bool herm_conj) noexcept {
    if constexpr (kIsComplex<T>) {
        return herm_conj ? T(x.real(), RealOf<T>(0)) : x;
    } else {
        keel::unused(herm_conj);
        return x;
    }
}

template <typename T>
[[nodiscard]] inline T sym_conj_val(const T& x, bool herm_conj) noexcept {
    if constexpr (kIsComplex<T>) {
        return herm_conj ? keel::conj(x) : x;
    } else {
        keel::unused(herm_conj);
        return x;
    }
}

// ============================================================================
// Blocked / Recursive Cholesky Factorization (potrf, potrs, potri, pocon, pstrf)
// ============================================================================

template <typename T>
usize cholesky_unblocked(MatrixUplo uplo, usize n, T* A, usize lda) noexcept {
    using R = RealOf<T>;
#if defined(KEEL_LINALG_WITH_HIGHWAY)
    if (n <= 64) {
        if constexpr (SameAs<T, f32>) {
            return linalg_detail::potf2_highway_f32(uplo, n, A, lda);
        } else if constexpr (SameAs<T, f64>) {
            return linalg_detail::potf2_highway_f64(uplo, n, A, lda);
        }
    }
#endif
    if (uplo == MatrixUplo::Upper) {
        R inv_diag[64];
        for (usize j = 0; j < n; ++j) {
            T* col = A + j * lda;
            R sum_off = R(0);
            for (usize i = 0; i < j; ++i) {
                const T* coli = A + i * lda;
                T acc = zero_val<T>();
                for (usize k = 0; k < i; ++k) {
                    acc += sym_conj_val(coli[k], kIsComplex<T>) * col[k];
                }
                T s = (col[i] - acc) * inv_diag[i];
                col[i] = s;
                sum_off += abs_sq(s);
            }
            const R d_val = real_part(col[j]) - sum_off;
            if (d_val <= R(0) || !keel::is_finite(d_val)) return j + 1;
            const R diag = keel::sqrt(d_val);
            col[j] = T(diag);
            inv_diag[j] = R(1) / diag;
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            T* col_j = A + j * lda + j;
            const usize len = n - j;
            for (usize k = 0; k < j; ++k) {
                const T* col_k = A + k * lda + j;
                const T alpha_k = sym_conj_val(col_k[0], kIsComplex<T>);
                for (usize i = 0; i < len; ++i) {
                    col_j[i] -= alpha_k * col_k[i];
                }
            }
            const R d_val = real_part(col_j[0]);
            if (d_val <= R(0) || !keel::is_finite(d_val)) return j + 1;
            const R diag = keel::sqrt(d_val);
            col_j[0] = T(diag);
            const R inv_d = R(1) / diag;
            for (usize i = 1; i < len; ++i) {
                col_j[i] *= inv_d;
            }
        }
    }
    return 0;
}

template <typename T>
usize cholesky_factor_rec(MatrixUplo uplo, usize n, T* A, usize lda) noexcept {
    using R = RealOf<T>;
    if (n == 0) return 0;
#if defined(KEEL_LINALG_WITH_HIGHWAY)
    constexpr usize kUnblockedMax = (SameAs<T, f32> || SameAs<T, f64>) ? usize{64} : usize{32};
#else
    constexpr usize kUnblockedMax = usize{32};
#endif
    if (n <= kUnblockedMax) {
        return cholesky_unblocked(uplo, n, A, lda);
    }

    constexpr usize kSplitAlign = IsSame<T, f32> ? 16 : 8;
    const usize n1 = (n >= 64) ? (((n / 2) + (kSplitAlign - 1)) & ~(kSplitAlign - 1)) : (n / 2);
    const usize n2 = n - n1;

    const usize fail1 = cholesky_factor_rec(uplo, n1, A, lda);
    if (fail1 != 0) return fail1;

    if (uplo == MatrixUplo::Upper) {
        T* A12 = A + n1 * lda;
        T* A22 = A + n1 + n1 * lda;
        trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n1, n2, one_val<T>(),
             A, lda, A12, lda);
        if constexpr (kIsComplex<T>) {
            herk(MatrixUplo::Upper, MatrixTranspose::ConjTrans, n2, n1, R(-1), A12, lda, R(1), A22, lda);
        } else {
            syrk(MatrixUplo::Upper, MatrixTranspose::Trans, n2, n1, R(-1), A12, lda, R(1), A22, lda);
        }
        const usize fail2 = cholesky_factor_rec(MatrixUplo::Upper, n2, A22, lda);
        return (fail2 == 0) ? 0 : (n1 + fail2);
    } else {
        T* A21 = A + n1;
        T* A22 = A + n1 + n1 * lda;
        trsm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n2, n1,
             one_val<T>(), A, lda, A21, lda);
        if constexpr (kIsComplex<T>) {
            herk(MatrixUplo::Lower, MatrixTranspose::NoTrans, n2, n1, R(-1), A21, lda, R(1), A22, lda);
        } else {
            syrk(MatrixUplo::Lower, MatrixTranspose::NoTrans, n2, n1, R(-1), A21, lda, R(1), A22, lda);
        }
        const usize fail2 = cholesky_factor_rec(MatrixUplo::Lower, n2, A22, lda);
        return (fail2 == 0) ? 0 : (n1 + fail2);
    }
}

template <typename T>
usize cholesky_factor_impl(MatrixUplo uplo, usize n, T* A, usize lda) noexcept {
    using R = RealOf<T>;
    if (n == 0) return 0;
    constexpr usize kMinBlockedMt = usize{256};
    if (n < kMinBlockedMt || get_num_threads() <= 1u || linalg_detail::in_parallel_team()) {
        return cholesky_factor_rec(uplo, n, A, lda);
    }

#if defined(KEEL_LINALG_WITH_HIGHWAY)
    if (uplo == MatrixUplo::Upper && n >= usize{384}) {
        if constexpr (SameAs<T, f32>) {
            return linalg_detail::potrf_upper_mt_highway_f32(n, A, lda);
        } else if constexpr (SameAs<T, f64>) {
            return linalg_detail::potrf_upper_mt_highway_f64(n, A, lda);
        }
    }
#endif

    const usize nb = (n <= 512) ? usize{64} : ((n <= 1024) ? usize{96} : usize{160});
    for (usize j = 0; j < n; j += nb) {
        const usize jb = linalg_detail::linalg_min(nb, n - j);
        T* A_jj = A + j + j * lda;
        const usize fail = cholesky_factor_rec(uplo, jb, A_jj, lda);
        if (fail != 0) return j + fail;

        if (j + jb < n) {
            const usize rem = n - (j + jb);
            T* A_22 = A + (j + jb) + (j + jb) * lda;
            if (uplo == MatrixUplo::Upper) {
                T* A_12 = A + j + (j + jb) * lda;
                trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, jb, rem,
                     one_val<T>(), A_jj, lda, A_12, lda);
                if constexpr (kIsComplex<T>) {
                    herk(MatrixUplo::Upper, MatrixTranspose::ConjTrans, rem, jb, R(-1), A_12, lda, R(1), A_22, lda);
                } else {
                    syrk(MatrixUplo::Upper, MatrixTranspose::Trans, rem, jb, R(-1), A_12, lda, R(1), A_22, lda);
                }
            } else {
                T* A_21 = A + (j + jb) + j * lda;
                trsm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, rem, jb,
                     one_val<T>(), A_jj, lda, A_21, lda);
                if constexpr (kIsComplex<T>) {
                    herk(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, jb, R(-1), A_21, lda, R(1), A_22, lda);
                } else {
                    syrk(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, jb, R(-1), A_21, lda, R(1), A_22, lda);
                }
            }
        }
    }
    return 0;
}

template <typename T>
usize cholesky_upper_impl(const T* A, T* R_out, usize n) noexcept {
    using R = RealOf<T>;
    if (n == 0) return 0;
    const R imag_tol = IsSame<T, c32> ? R(1e-5) : R(1e-11);
    if constexpr (kIsComplex<T>) {
        for (usize col = 0; col < n; ++col) {
            if (keel::abs(A[col + col * n].imag()) > imag_tol) {
                for (usize c = 0; c < n; ++c) {
                    if (A != R_out) keel::mem_copy(R_out + c * n, A + c * n, (c + 1) * sizeof(T));
                    if (c + 1 < n) keel::mem_set(R_out + c + 1 + c * n, 0, (n - c - 1) * sizeof(T));
                }
                return col + 1;
            }
        }
    }
    if (n >= 192 && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
        linalg_detail::parallel_for(n, 32, [&](usize cb, usize ce) noexcept {
            for (usize col = cb; col < ce; ++col) {
                if (A != R_out) {
                    keel::mem_copy(R_out + col * n, A + col * n, (col + 1) * sizeof(T));
                }
                if (col + 1 < n) {
                    keel::mem_set(R_out + col + 1 + col * n, 0, (n - col - 1) * sizeof(T));
                }
            }
        });
    } else {
        for (usize col = 0; col < n; ++col) {
            if (A != R_out) {
                keel::mem_copy(R_out + col * n, A + col * n, (col + 1) * sizeof(T));
            }
            if (col + 1 < n) {
                keel::mem_set(R_out + col + 1 + col * n, 0, (n - col - 1) * sizeof(T));
            }
        }
    }
    return cholesky_factor_impl(MatrixUplo::Upper, n, R_out, n);
}

template <typename T>
bool check_cholesky_diag(usize n, const T* A, usize lda) noexcept {
    using R = RealOf<T>;
    for (usize i = 0; i < n; ++i) {
        const R d = real_part(A[i + i * lda]);
        if (d <= R(0) || !keel::is_finite(d)) return false;
    }
    return true;
}

template <typename T>
bool cholesky_solve_impl(MatrixUplo uplo, usize n, usize nrhs, const T* A, usize lda, T* B, usize ldb) noexcept {
    if (n == 0 || nrhs == 0) return true;
    if (!check_cholesky_diag(n, A, lda)) return false;

    if (uplo == MatrixUplo::Upper) {
        if (nrhs == 1) {
            trsv(MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, A, lda, B, 1);
            trsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A, lda, B, 1);
        } else {
            trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, nrhs,
                 one_val<T>(), A, lda, B, ldb);
            trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, nrhs,
                 one_val<T>(), A, lda, B, ldb);
        }
    } else {
        if (nrhs == 1) {
            trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A, lda, B, 1);
            trsv(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, A, lda, B, 1);
        } else {
            trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, nrhs,
                 one_val<T>(), A, lda, B, ldb);
            trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, nrhs,
                 one_val<T>(), A, lda, B, ldb);
        }
    }
    return true;
}

// Recursive BLAS-3 triangular product: Upper -> U * U^H, Lower -> L^H * L.
template <typename T>
void lauum_recursive(MatrixUplo uplo, usize n, T* A, usize lda) noexcept {
    using R = RealOf<T>;
    if (n == 0) return;
    if (n == 1) {
        const R a00 = real_part(A[0]);
        A[0] = T(a00 * a00);
        return;
    }
    if (n <= 32) {
        if (uplo == MatrixUplo::Upper) {
            for (usize i = 0; i < n; ++i) {
                const R aii = real_part(A[i + i * lda]);
                T* col_i = A + i * lda;
                if (i + 1 < n) {
                    R rsum = aii * aii;
                    for (usize j = i + 1; j < n; ++j) rsum += abs_sq(A[i + j * lda]);
                    col_i[i] = T(rsum);
                    if (i > 0) {
                        for (usize row = 0; row < i; ++row) {
                            col_i[row] *= T(aii);
                        }
                        for (usize j = i + 1; j < n; ++j) {
                            const T* col_j = A + j * lda;
                            const T mult = conj_val(col_j[i]);
                            for (usize row = 0; row < i; ++row) {
                                col_i[row] += col_j[row] * mult;
                            }
                        }
                    }
                } else {
                    for (usize row = 0; row < i; ++row) {
                        col_i[row] *= T(aii);
                    }
                    col_i[i] = T(aii * aii);
                }
            }
        } else {
            for (usize i = 0; i < n; ++i) {
                const R aii = real_part(A[i + i * lda]);
                if (i + 1 < n) {
                    const usize rem = n - i - 1;
                    R csum = aii * aii;
                    for (usize r = i + 1; r < n; ++r) csum += abs_sq(A[r + i * lda]);
                    A[i + i * lda] = T(csum);
                    if (i > 0) {
                        for (usize col = 0; col < i; ++col) {
                            T s = T(aii) * A[i + col * lda];
                            for (usize r = i + 1; r < n; ++r) {
                                s += conj_val(A[r + i * lda]) * A[r + col * lda];
                            }
                            A[i + col * lda] = s;
                        }
                    }
                    keel::unused(rem);
                } else {
                    if (i > 0) {
                        for (usize col = 0; col < i; ++col) {
                            A[i + col * lda] = T(aii) * A[i + col * lda];
                        }
                    }
                    A[i + i * lda] = T(aii * aii);
                }
            }
        }
        return;
    }

    const usize n1 = n / 2;
    const usize n2 = n - n1;
    T* A12 = A + n1 * lda;
    T* A21 = A + n1;
    T* A22 = A + n1 + n1 * lda;

    lauum_recursive(uplo, n1, A, lda);
    if (uplo == MatrixUplo::Upper) {
        if constexpr (kIsComplex<T>) {
            herk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n1, n2, R(1), A12, lda, R(1), A, lda);
        } else {
            syrk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n1, n2, R(1), A12, lda, R(1), A, lda);
        }
        trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n1, n2, one_val<T>(),
             A22, lda, A12, lda);
    } else {
        if constexpr (kIsComplex<T>) {
            herk(MatrixUplo::Lower, MatrixTranspose::ConjTrans, n1, n2, R(1), A21, lda, R(1), A, lda);
        } else {
            syrk(MatrixUplo::Lower, MatrixTranspose::Trans, n1, n2, R(1), A21, lda, R(1), A, lda);
        }
        trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n2, n1, one_val<T>(),
             A22, lda, A21, lda);
    }
    lauum_recursive(uplo, n2, A22, lda);
}

template <typename T>
bool cholesky_inv_impl(MatrixUplo uplo, usize n, T* A, usize lda) noexcept {
    if (n == 0) return true;
    if (!tri_inv(uplo, MatrixDiag::NonUnit, n, A, lda)) return false;
    lauum_recursive(uplo, n, A, lda);
    return true;
}

template <typename T>
bool cholesky_rcond_impl(MatrixUplo uplo, usize n, const T* A, usize lda, RealOf<T> anorm, RealOf<T>* rcond,
                         Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (!rcond) return false;
    if (n == 0) {
        *rcond = R(1);
        return true;
    }
    *rcond = R(0);
    if (!check_cholesky_diag(n, A, lda)) return true;
    if (anorm == R(0) || !keel::is_finite(anorm)) return true;

    const auto solve_step = [&](T* x, R* scale) noexcept {
        R s1 = R(1), s2 = R(1);
        if (uplo == MatrixUplo::Upper) {
            if (!safe_trsv(MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, A, lda, x, &s1))
                return false;
            if (!safe_trsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A, lda, x, &s2))
                return false;
        } else {
            if (!safe_trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A, lda, x, &s1))
                return false;
            if (!safe_trsv(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, A, lda, x, &s2))
                return false;
        }
        *scale = s1 * s2;
        return *scale > R(0);
    };

    return estimate_inv_1norm<T>(n, anorm, rcond, alloc, solve_step, solve_step);
}

template <typename T>
void swap_sym_rowcol(MatrixUplo uplo, bool herm_conj, usize n, T* A, usize lda, usize k, usize p) noexcept {
    if (k == p) return;
    if (k > p) keel::swap(k, p);
    const T dk = sym_diag_val(A[k + k * lda], herm_conj);
    const T dp = sym_diag_val(A[p + p * lda], herm_conj);
    A[k + k * lda] = dp;
    A[p + p * lda] = dk;

    if (uplo == MatrixUplo::Upper) {
        if (k > 0) swap(k, A + k * lda, A + p * lda);
        for (usize i = k + 1; i < p; ++i) {
            const T t = A[k + i * lda];
            A[k + i * lda] = sym_conj_val(A[i + p * lda], herm_conj);
            A[i + p * lda] = sym_conj_val(t, herm_conj);
        }
        A[k + p * lda] = sym_conj_val(A[k + p * lda], herm_conj);
        if (p + 1 < n) {
            swap(n - p - 1, A + k + (p + 1) * lda, as<isize>(lda), A + p + (p + 1) * lda, as<isize>(lda));
        }
    } else {
        for (usize j = 0; j < k; ++j) keel::swap(A[k + j * lda], A[p + j * lda]);
        for (usize i = k + 1; i < p; ++i) {
            const T t = A[i + k * lda];
            A[i + k * lda] = sym_conj_val(A[p + i * lda], herm_conj);
            A[p + i * lda] = sym_conj_val(t, herm_conj);
        }
        A[p + k * lda] = sym_conj_val(A[p + k * lda], herm_conj);
        if (p + 1 < n) {
            swap(n - p - 1, A + p + 1 + k * lda, A + p + 1 + p * lda);
        }
    }
}

template <typename T>
usize cholesky_pivoted_impl(MatrixUplo uplo, usize n, T* A, usize lda, i32* piv, RealOf<T> tol, usize* rank_out,
                            Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (rank_out) *rank_out = 0;
    if (n == 0) return 0;

    for (usize i = 0; i < n; ++i) piv[i] = as<i32>(i);

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> work(2 * n, R(0), scratch.allocator());

    R pmax = real_part(A[0]);
    usize pvt = 0;
    for (usize i = 0; i < n; ++i) {
        const R di = real_part(A[i + i * lda]);
        if (!keel::is_finite(di)) return 1;
        work[i] = di;
        if (di > pmax) {
            pmax = di;
            pvt = i;
        }
    }

    const R sstop = (tol < R(0)) ? (as<R>(n) * Limits<R>::kEpsilon * pmax) : tol;
    if (pmax <= R(0) || pmax <= sstop) {
        if (rank_out) *rank_out = 0;
        return 1;
    }

    constexpr usize kNb = 64;
    if (uplo == MatrixUplo::Upper) {
        for (usize k = 0; k < n; k += kNb) {
            const usize kb = linalg_detail::linalg_min(kNb, n - k);
            for (usize i = k; i < n; ++i) work[n + i] = R(0);
            if (k > 0) {
                pvt = k;
                pmax = R(-1);
                for (usize i = k; i < n; ++i) {
                    const R di = real_part(A[i + i * lda]);
                    if (!keel::is_finite(di)) return k + 1;
                    work[i] = di;
                    if (di > pmax) {
                        pmax = di;
                        pvt = i;
                    }
                }
                if (pmax <= sstop || !keel::is_finite(pmax)) {
                    if (rank_out) *rank_out = k;
                    return k + 1;
                }
            }

            usize jb_done = 0;
            for (usize j = k; j < k + kb; ++j) {
                if (j > k) {
                    pvt = j;
                    pmax = R(-1);
                    for (usize i = j; i < n; ++i) {
                        work[n + i] += abs_sq(A[j - 1 + i * lda]);
                        const R diag_est = work[i] - work[n + i];
                        if (diag_est > pmax) {
                            pmax = diag_est;
                            pvt = i;
                        }
                    }
                    if (pmax <= sstop || !keel::is_finite(pmax)) {
                        // Flush already computed columns [k..j-1] onto trailing [j..n-1] if j > k
                        if (j > k && j < n) {
                            const usize rem = n - j;
                            const usize done_c = j - k;
                            if constexpr (kIsComplex<T>) {
                                herk(MatrixUplo::Upper, MatrixTranspose::ConjTrans, rem, done_c, R(-1),
                                     A + k + j * lda, lda, R(1), A + j + j * lda, lda);
                            } else {
                                syrk(MatrixUplo::Upper, MatrixTranspose::Trans, rem, done_c, R(-1), A + k + j * lda,
                                     lda, R(1), A + j + j * lda, lda);
                            }
                        }
                        if (rank_out) *rank_out = j;
                        return j + 1;
                    }
                }

                if (pvt != j) {
                    // Swap columns/rows j and pvt in upper triangle A, plus work entries [j, pvt] and [n+j, n+pvt].
                    swap_sym_rowcol(MatrixUplo::Upper, true, n, A, lda, j, pvt);
                    keel::swap(work[j], work[pvt]);
                    keel::swap(work[n + j], work[n + pvt]);
                    keel::swap(piv[j], piv[pvt]);
                }

                const R ajj = keel::sqrt(pmax);
                A[j + j * lda] = T(ajj);
                const T inv_ajj = T(R(1) / ajj);

                if (j + 1 < n) {
                    const usize rem = n - j - 1;
                    if (j > k) {
                        if constexpr (kIsComplex<T>) {
                            T x_conj[64];
                            for (usize c = 0; c < j - k; ++c) x_conj[c] = keel::conj(A[k + c + j * lda]);
                            gemv(MatrixTranspose::Trans, j - k, rem, -one_val<T>(), A + k + (j + 1) * lda, lda, x_conj,
                                 1, one_val<T>(), A + j + (j + 1) * lda, as<isize>(lda));
                        } else {
                            gemv(MatrixTranspose::Trans, j - k, rem, -one_val<T>(), A + k + (j + 1) * lda, lda,
                                 A + k + j * lda, 1, one_val<T>(), A + j + (j + 1) * lda, as<isize>(lda));
                        }
                    }
                    scal(rem, inv_ajj, A + j + (j + 1) * lda, as<isize>(lda));
                }
                jb_done = j - k + 1;
            }

            if (k + jb_done < n) {
                const usize rem = n - (k + jb_done);
                if constexpr (kIsComplex<T>) {
                    herk(MatrixUplo::Upper, MatrixTranspose::ConjTrans, rem, jb_done, R(-1),
                         A + k + (k + jb_done) * lda, lda, R(1), A + (k + jb_done) + (k + jb_done) * lda, lda);
                } else {
                    syrk(MatrixUplo::Upper, MatrixTranspose::Trans, rem, jb_done, R(-1), A + k + (k + jb_done) * lda,
                         lda, R(1), A + (k + jb_done) + (k + jb_done) * lda, lda);
                }
                // Update work[j] with remaining active squared entries in [k..k+jb_done) for j >= k+jb_done
                for (usize j = k + jb_done; j < n; ++j) {
                    work[j] -= work[n + j] + abs_sq(A[k + jb_done - 1 + j * lda]);
                }
            }
        }
    } else {
        for (usize k = 0; k < n; k += kNb) {
            const usize kb = linalg_detail::linalg_min(kNb, n - k);
            for (usize i = k; i < n; ++i) work[n + i] = R(0);
            if (k > 0) {
                pvt = k;
                pmax = R(-1);
                for (usize i = k; i < n; ++i) {
                    const R di = real_part(A[i + i * lda]);
                    if (!keel::is_finite(di)) return k + 1;
                    work[i] = di;
                    if (di > pmax) {
                        pmax = di;
                        pvt = i;
                    }
                }
                if (pmax <= sstop || !keel::is_finite(pmax)) {
                    if (rank_out) *rank_out = k;
                    return k + 1;
                }
            }

            usize jb_done = 0;
            for (usize j = k; j < k + kb; ++j) {
                if (j > k) {
                    pvt = j;
                    pmax = R(-1);
                    for (usize i = j; i < n; ++i) {
                        work[n + i] += abs_sq(A[i + (j - 1) * lda]);
                        const R diag_est = work[i] - work[n + i];
                        if (diag_est > pmax) {
                            pmax = diag_est;
                            pvt = i;
                        }
                    }
                    if (pmax <= sstop || !keel::is_finite(pmax)) {
                        if (j > k && j < n) {
                            const usize rem = n - j;
                            const usize done_c = j - k;
                            if constexpr (kIsComplex<T>) {
                                herk(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, done_c, R(-1), A + j + k * lda,
                                     lda, R(1), A + j + j * lda, lda);
                            } else {
                                syrk(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, done_c, R(-1), A + j + k * lda,
                                     lda, R(1), A + j + j * lda, lda);
                            }
                        }
                        if (rank_out) *rank_out = j;
                        return j + 1;
                    }
                }

                if (pvt != j) {
                    swap_sym_rowcol(MatrixUplo::Lower, true, n, A, lda, j, pvt);
                    keel::swap(work[j], work[pvt]);
                    keel::swap(work[n + j], work[n + pvt]);
                    keel::swap(piv[j], piv[pvt]);
                }

                const R ajj = keel::sqrt(pmax);
                A[j + j * lda] = T(ajj);
                const T inv_ajj = T(R(1) / ajj);

                if (j + 1 < n) {
                    const usize rem = n - j - 1;
                    if (j > k) {
                        // A[j+1..n-1, j] -= conj(A[j+1..n-1, k..j-1]) * conj(A[j, k..j-1])
                        // Wait: A = L * L^H -> A_{rem, j} = L_{rem, k..j-1} * conj(L_{j, k..j-1}^T)
                        if constexpr (kIsComplex<T>) {
                            T y_row[64];
                            for (usize c = 0; c < j - k; ++c) y_row[c] = keel::conj(A[j + (k + c) * lda]);
                            gemv(MatrixTranspose::NoTrans, rem, j - k, -one_val<T>(), A + j + 1 + k * lda, lda, y_row,
                                 1, one_val<T>(), A + j + 1 + j * lda, 1);
                        } else {
                            gemv(MatrixTranspose::NoTrans, rem, j - k, -one_val<T>(), A + j + 1 + k * lda, lda,
                                 A + j + k * lda, as<isize>(lda), one_val<T>(), A + j + 1 + j * lda, 1);
                        }
                    }
                    scal(rem, inv_ajj, A + j + 1 + j * lda);
                }
                jb_done = j - k + 1;
            }

            if (k + jb_done < n) {
                const usize rem = n - (k + jb_done);
                if constexpr (kIsComplex<T>) {
                    herk(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, jb_done, R(-1),
                         A + (k + jb_done) + k * lda, lda, R(1), A + (k + jb_done) + (k + jb_done) * lda, lda);
                } else {
                    syrk(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, jb_done, R(-1),
                         A + (k + jb_done) + k * lda, lda, R(1), A + (k + jb_done) + (k + jb_done) * lda, lda);
                }
                for (usize j = k + jb_done; j < n; ++j) {
                    work[j] -= work[n + j] + abs_sq(A[j + (k + jb_done - 1) * lda]);
                }
            }
        }
    }

    if (rank_out) *rank_out = n;
    return 0;
}

// ============================================================================
// Unpivoted Crout LDL^T / LDL^H (all 4 types)
// ============================================================================

template <typename T>
usize ldl_factor_impl(const T* A, usize n, T* L, RealOf<T>* D, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return 0;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> A_sym(n * n, zero_val<T>(), scratch.allocator());
    keel::mem_copy(A_sym.data(), A, n * n * sizeof(T));

    for (usize j = 0; j < n; ++j) {
        if constexpr (kIsComplex<T>) {
            A_sym[j + j * n] = T(A_sym[j + j * n].real(), R(0));
        }
        for (usize i = 0; i < j; ++i) {
            const T avg = R(0.5) * (A_sym[i + j * n] + conj_val(A_sym[j + i * n]));
            A_sym[i + j * n] = avg;
            A_sym[j + i * n] = conj_val(avg);
        }
    }

    R anorm = R(0);
    for (usize k = 0; k < n * n; ++k) anorm += abs_sq(A_sym[k]);
    anorm = keel::sqrt(anorm);
    const R min_tol = Limits<R>::kMinPositive * R(16);
    const R tol = linalg_detail::linalg_max(min_tol, anorm * Limits<R>::kEpsilon * as<R>(n));

    for (usize k = 0; k < n * n; ++k) L[k] = zero_val<T>();

    for (usize k = 0; k < n; ++k) {
        R s = real_part(A_sym[k + k * n]);
        for (usize i = 0; i < k; ++i) {
            s -= abs_sq(L[k + i * n]) * D[i];
        }
        D[k] = s;
        if (keel::abs(D[k]) < tol) return k + 1;

        L[k + k * n] = one_val<T>();
        const R inv_dk = R(1) / D[k];
        for (usize j = k + 1; j < n; ++j) {
            T t = A_sym[j + k * n];
            for (usize i = 0; i < k; ++i) {
                t -= L[j + i * n] * conj_val(L[k + i * n]) * D[i];
            }
            L[j + k * n] = t * inv_dk;
        }
    }
    return 0;
}

// ============================================================================
// Blocked Bunch-Kaufman Factorization (sytrf/hetrf, sytrs/hetrs, sytri/hetri)
// ============================================================================

template <typename T>
usize bunch_kaufman_panel_upper(bool herm_conj, usize n, usize nb, T* A, usize lda, T* W, usize ldw, i32* ipiv,
                                usize* kb_out, usize k_start) noexcept {
    // Factors columns descending from k_start (inclusive) down by at most `nb` steps.
    // `W` has shape (k_start + 1) x (nb + 1); column j (j <= k_start) maps to W col `nb - (k_start - j)`.
    using R = RealOf<T>;
    keel::unused(n);
    const R alpha = (R(1) + keel::sqrt(R(17))) / R(8);
    const MatrixTranspose t_op = herm_conj ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const auto cabs1_el = solve_detail::cabs1<T>;

    const auto w_col_of = [&](usize j) noexcept -> usize { return nb - (k_start - j); };

    const auto update_col_from_panel = [&](usize target_col, usize col_in_w, usize active_k) noexcept {
        // Compute updated A[0..target_col, target_col] into W[0..target_col, col_in_w],
        // subtracting U_{panel} * D * op(U_{panel}) = W[:, kw+1..nb] * op(A[target_col, active_k+1..k_start]).
        for (usize i = 0; i <= target_col; ++i) W[i + col_in_w * ldw] = A[i + target_col * lda];
        W[target_col + col_in_w * ldw] = sym_diag_val(W[target_col + col_in_w * ldw], herm_conj);
        const usize ncols_done = k_start - active_k;
        if (ncols_done > 0) {
            const usize w_start_col = nb + 1 - ncols_done;
            const T* a_row_ptr = A + target_col + (active_k + 1) * lda;
            if (herm_conj && kIsComplex<T>) {
                alignas(64) T x_conj[128];
                for (usize c = 0; c < ncols_done; ++c) x_conj[c] = conj_val(a_row_ptr[c * lda]);
                gemv(MatrixTranspose::NoTrans, target_col + 1, ncols_done, -one_val<T>(), W + w_start_col * ldw, ldw,
                     x_conj, 1, one_val<T>(), W + col_in_w * ldw, 1);
            } else {
                gemv(MatrixTranspose::NoTrans, target_col + 1, ncols_done, -one_val<T>(), W + w_start_col * ldw, ldw,
                     a_row_ptr, as<isize>(lda), one_val<T>(), W + col_in_w * ldw, 1);
            }
            if (herm_conj) W[target_col + col_in_w * ldw] = sym_diag_val(W[target_col + col_in_w * ldw], true);
        }
    };

    const auto max_offdiag_before = [&](const T* vec, usize end_excl, usize* idx_out) noexcept -> R {
        R best = R(0);
        usize best_i = 0;
        for (usize i = 0; i < end_excl; ++i) {
            const R v = cabs1_el(vec[i]);
            if (v > best) {
                best = v;
                best_i = i;
            }
        }
        *idx_out = best_i;
        return best;
    };

    const auto max_offdiag_rowcol = [&](usize ima, const T* col_w, usize len, usize* jmax_out) noexcept -> R {
        // Off-diagonal of row/col ima within [0..len-1]: rows 0..ima-1 in col_w, and cols ima+1..len-1 in A/W!
        // Note `col_w` is updated col `ima` up to `len - 1`. Row `ima` for cols `ima+1..len-1` hasn't been stored in A,
        // wait: row `ima` for cols `ima+1..active_k` comes from A^{(upd)}[ima, ima+1..active_k] = W[ima, w_col_of(ima+1..active_k)]?
        // Actually in dlasyf Step U: column `ima` is in `col_w[0..ima-1]`, AND elements `ima+1..active_k` of row `ima` are ALREADY stored in `col_w`? NO!
        // `update_col_from_panel(ima, ...)` only updates rows `0..ima` (`A` only stores upper triangle)!
        // For j = ima+1..active_k, A[ima, j] IS updated along column j, OR we can compute row `ima` dot products directly?
        // Look: A[ima, active_k] was JUST computed in W[ima, kw] (`col k`)!
        // And for j in (ima+1..active_k - 1), computing row `ima` entry at col `j` = A[ima, j] - sum_{p > active_k} A[ima, p] * op(W[j, p]) (Wait: dot of W[ima, :] * op(A[j, :]))!
        // Wait: O(k^2) max scan would happen only for `ima`, whereas total ops for row `ima` in panel is at most (active_k - ima) * ncols_done << k^2! Even simpler:
        // For i in 0..ima-1: cabs1(col_w[i]);
        // For j in ima+1..active_k: compute entry (ima, j) updated by `W[ima, P]` and `op(A[j, P])` (length ncols_done <= 64!).
        // Check complexity: O(k * nb) per pivot step = O(n^2) total vs O(n^3) GEMMT — practically free and ZERO extra matrix memory!
        R best = R(0);
        usize best_j = ima;
        for (usize i = 0; i < ima; ++i) {
            const R v = cabs1_el(col_w[i]);
            if (v > best) {
                best = v;
                best_j = i;
            }
        }
        const usize ncols_done = k_start - (len - 1);
        const usize w_start_col = nb + 1 - ncols_done;
        for (usize j = ima + 1; j < len; ++j) {
            T val = A[ima + j * lda];
            for (usize c = 0; c < ncols_done; ++c) {
                const T a_jc = sym_conj_val(A[j + (len + c) * lda], herm_conj);
                val -= W[ima + (w_start_col + c) * ldw] * a_jc;
            }
            const R v = cabs1_el(val);
            if (v > best) {
                best = v;
                best_j = j;
            }
        }
        *jmax_out = best_j;
        return best;
    };

    usize k_idx = k_start;
    usize kb = 0;
    usize info = 0;

    while (kb < nb) {
        const usize kw = w_col_of(k_idx);
        update_col_from_panel(k_idx, kw, k_idx);

        usize kstep = 1;
        const R absakk = cabs1_el(W[k_idx + kw * ldw]);
        usize imax = 0;
        const R colmax = (k_idx > 0) ? max_offdiag_before(W + kw * ldw, k_idx, &imax) : R(0);

        usize kp = k_idx;
        if (keel::max(absakk, colmax) == R(0)) {
            if (info == 0) info = k_idx + 1;
            kp = k_idx;
            // Store updated zeroed column back into A
            for (usize i = 0; i <= k_idx; ++i) A[i + k_idx * lda] = W[i + kw * ldw];
            ipiv[k_idx] = as<i32>(kp);
            kb += 1;
            if (k_idx == 0) break;
            --k_idx;
            continue;
        }

        if (absakk >= alpha * colmax) {
            kp = k_idx;
        } else {
            // Check off-diagonal maximum in row/col `imax` using `W[:, kw - 1]` as scratch.
            update_col_from_panel(imax, kw - 1, k_idx);
            usize jmax = imax;
            const R rowmax = max_offdiag_rowcol(imax, W + (kw - 1) * ldw, k_idx + 1, &jmax);
            if (absakk >= alpha * colmax * (colmax / rowmax)) {
                kp = k_idx;
            } else if (cabs1_el(W[imax + (kw - 1) * ldw]) >= alpha * rowmax) {
                kp = imax;
                // Copy updated `imax` into W[:, kw] and `kstep = 1`, swap later!
                for (usize i = 0; i <= imax; ++i) W[i + kw * ldw] = W[i + (kw - 1) * ldw];
                // Wait: what about rows imax+1..k_idx of W[:, kw]? `swap_sym_rowcol` on A moves old col `k_idx` -> `imax` and updated cols are stored in A before swapping!
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        const usize kk = (kstep == 2) ? (k_idx - 1) : k_idx;
        const usize kkw = w_col_of(kk);

        if (kstep == 2 && kp != kk) {
            // Compute updated column kp in W[:, kkw] BEFORE swap? No, above we ALREADY put updated col `kp` in W[:, kw - 1] = W[:, kkw]!
            // Wait: double check! `kw - 1` IS `kkw`! And we still need to swap rows `kk` and `kp` in `A` AND `W`!
        }

        if (kp != kk) {
            swap_sym_rowcol(MatrixUplo::Upper, herm_conj, kk + 1, A, lda, kk, kp);
            const usize ncols_done = k_start - k_idx;
            if (ncols_done > 0) {
                const usize w_start_col = nb + 1 - ncols_done;
                swap(ncols_done, A + kk + (k_idx + 1) * lda, as<isize>(lda), A + kp + (k_idx + 1) * lda,
                     as<isize>(lda));
                swap(ncols_done, W + kk + w_start_col * ldw, as<isize>(ldw), W + kp + w_start_col * ldw,
                     as<isize>(ldw));
            }
            if (kstep == 2) {
                keel::swap(W[kk + kw * ldw], W[kp + kw * ldw]);
                update_col_from_panel(kk, kkw, k_idx);
            } else {
                update_col_from_panel(k_idx, kw, k_idx);
            }
        }

        if (kstep == 1) {
            for (usize i = 0; i <= k_idx; ++i) A[i + k_idx * lda] = W[i + kw * ldw];
            if (k_idx > 0) {
                const T d11 = A[k_idx + k_idx * lda];
                if (is_zero_val(d11)) {
                    if (info == 0) info = k_idx + 1;
                } else {
                    scal(k_idx, one_val<T>() / d11, A + k_idx * lda);
                }
            }
            ipiv[k_idx] = as<i32>(kp);
        } else {
            // kstep == 2: pivot block {k_idx - 1, k_idx} = {kk, k_idx}.
            // Note W[:, kkw] has updated col `kk`, W[:, kw] has updated col `k_idx`.
            const T d11 = W[kk + kkw * ldw];
            const T d12 = W[kk + kw * ldw];
            const T d22 = W[k_idx + kw * ldw];
            const T d21 = sym_conj_val(d12, herm_conj);

            A[kk + kk * lda] = d11;
            A[kk + k_idx * lda] = d12;
            A[k_idx + k_idx * lda] = d22;

            if (kk > 0) {
                const T inv_d12 = one_val<T>() / d12;
                const T inv_d21 = one_val<T>() / d21;
                const T r11 = d11 * inv_d21;
                const T r22 = d22 * inv_d12;
                const T denom = r11 * r22 - one_val<T>();
                if (is_zero_val(denom)) {
                    if (info == 0) info = kk + 1;
                } else {
                    const T inv_det = one_val<T>() / denom;
                    T* u1 = A + kk * lda;
                    T* u2 = A + k_idx * lda;
                    const T* w1 = W + kkw * ldw;
                    const T* w2 = W + kw * ldw;
                    for (usize i = 0; i < kk; ++i) {
                        const T wk1 = w1[i] * inv_d21;
                        const T wk2 = w2[i] * inv_d12;
                        u1[i] = inv_det * (r22 * wk1 - wk2);
                        u2[i] = inv_det * (r11 * wk2 - wk1);
                    }
                }
            }
            const i32 pv = ~as<i32>(kp);
            ipiv[kk] = pv;
            ipiv[k_idx] = pv;
        }

        kb += kstep;
        if (k_idx < kstep) break;
        k_idx -= kstep;
    }

    // Apply trailing GEMMT update to A[0..k_rem-1, 0..k_rem-1] where k_rem = k_start + 1 - kb.
    const usize k_rem = (k_start + 1 >= kb) ? (k_start + 1 - kb) : 0;
    if (k_rem > 0 && kb > 0) {
        const usize w_start_col = nb + 1 - kb;
        gemmt(MatrixUplo::Upper, MatrixTranspose::NoTrans, t_op, k_rem, kb, -one_val<T>(), A + k_rem * lda, lda,
              W + w_start_col * ldw, ldw, one_val<T>(), A, lda);
        if (herm_conj && kIsComplex<T>) {
            for (usize i = 0; i < k_rem; ++i) A[i + i * lda] = sym_diag_val(A[i + i * lda], true);
        }
    }

    // Undo temporary row swaps inside current panel columns of A so they match LAPACK U factors.
    {
        usize j = k_rem;
        while (j <= k_start) {
            if (ipiv[j] >= 0) {
                const usize jp = as<usize>(ipiv[j]);
                if (jp != j && j < k_start) {
                    swap(k_start - j, A + j + (j + 1) * lda, as<isize>(lda), A + jp + (j + 1) * lda, as<isize>(lda));
                }
                j += 1;
            } else {
                const usize jp = as<usize>(~ipiv[j]);
                if (jp != j && j + 1 < k_start) {
                    swap(k_start - (j + 1), A + j + (j + 2) * lda, as<isize>(lda), A + jp + (j + 2) * lda,
                         as<isize>(lda));
                }
                j += 2;
            }
        }
    }

    *kb_out = kb;
    return info;
}

template <typename T>
usize bunch_kaufman_panel_lower(bool herm_conj, usize n, usize nb, usize k_start, T* A, usize lda, T* W, usize ldw,
                                i32* ipiv, usize* kb_out) noexcept {
    // Factors columns ascending from `k_start` by at most `nb` steps.
    // `W` has shape (n - k_start) x (nb + 1), indexed relative to row `k_start`: W[(i - k_start) + (j - k_start) * ldw].
    using R = RealOf<T>;
    keel::unused(n);
    const R alpha = (R(1) + keel::sqrt(R(17))) / R(8);
    const MatrixTranspose t_op = herm_conj ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const auto cabs1_el = solve_detail::cabs1<T>;

    const usize rem_n = n - k_start;

    const auto update_col_from_panel = [&](usize target_col, usize col_in_w, usize ncols_done) noexcept {
        const usize w_row0 = target_col - k_start;
        for (usize i = target_col; i < n; ++i) {
            W[(i - k_start) + col_in_w * ldw] = A[i + target_col * lda];
        }
        W[w_row0 + col_in_w * ldw] = sym_diag_val(W[w_row0 + col_in_w * ldw], herm_conj);
        if (ncols_done > 0) {
            const T* a_row_ptr = A + target_col + k_start * lda;
            if (herm_conj && kIsComplex<T>) {
                alignas(64) T x_conj[128];
                for (usize c = 0; c < ncols_done; ++c) x_conj[c] = conj_val(a_row_ptr[c * lda]);
                gemv(MatrixTranspose::NoTrans, n - target_col, ncols_done, -one_val<T>(), W + w_row0, ldw, x_conj, 1,
                     one_val<T>(), W + w_row0 + col_in_w * ldw, 1);
            } else {
                gemv(MatrixTranspose::NoTrans, n - target_col, ncols_done, -one_val<T>(), W + w_row0, ldw, a_row_ptr,
                     as<isize>(lda), one_val<T>(), W + w_row0 + col_in_w * ldw, 1);
            }
            if (herm_conj) W[w_row0 + col_in_w * ldw] = sym_diag_val(W[w_row0 + col_in_w * ldw], true);
        }
    };

    const auto max_offdiag_after = [&](const T* wcol, usize k_row, usize* idx_out) noexcept -> R {
        R best = R(0);
        usize best_i = k_row;
        for (usize i = k_row + 1; i < n; ++i) {
            const R v = cabs1_el(wcol[i - k_start]);
            if (v > best) {
                best = v;
                best_i = i;
            }
        }
        *idx_out = best_i;
        return best;
    };

    const auto max_offdiag_rowcol = [&](usize ima, usize k_row, const T* wcol_ima, usize ncols_done,
                                        usize* jmax_out) noexcept -> R {
        // Off-diagonal of row/col `ima` within `[k_row .. n-1]`:
        // - columns j in k_row..ima-1 (entries (ima, j) updated by W[ima-k_start, 0..ncols_done-1] * op(A[j, k_start..k_row-1]))
        // - rows i in ima+1..n-1 in `wcol_ima[i - k_start]`.
        R best = R(0);
        usize best_j = ima;
        for (usize j = k_row; j < ima; ++j) {
            T val = A[ima + j * lda];
            for (usize c = 0; c < ncols_done; ++c) {
                const T a_jc = sym_conj_val(A[j + (k_start + c) * lda], herm_conj);
                val -= W[(ima - k_start) + c * ldw] * a_jc;
            }
            const R v = cabs1_el(val);
            if (v > best) {
                best = v;
                best_j = j;
            }
        }
        for (usize i = ima + 1; i < n; ++i) {
            const R v = cabs1_el(wcol_ima[i - k_start]);
            if (v > best) {
                best = v;
                best_j = i;
            }
        }
        *jmax_out = best_j;
        return best;
    };

    usize k_idx = k_start;
    usize kb = 0;
    usize info = 0;

    while (kb < nb && k_idx < n) {
        const usize kw = kb;
        update_col_from_panel(k_idx, kw, kb);

        usize kstep = 1;
        const R absakk = cabs1_el(W[(k_idx - k_start) + kw * ldw]);
        usize imax = k_idx;
        const R colmax =
            (k_idx + 1 < n) ? max_offdiag_after(W + kw * ldw, k_idx, &imax) : R(0);

        usize kp = k_idx;
        if (keel::max(absakk, colmax) == R(0)) {
            if (info == 0) info = k_idx + 1;
            kp = k_idx;
            for (usize i = k_idx; i < n; ++i) A[i + k_idx * lda] = W[(i - k_start) + kw * ldw];
            ipiv[k_idx] = as<i32>(kp);
            kb += 1;
            k_idx += 1;
            continue;
        }

        if (absakk >= alpha * colmax) {
            kp = k_idx;
        } else {
            update_col_from_panel(imax, kw + 1, kb);
            usize jmax = imax;
            const R rowmax = max_offdiag_rowcol(imax, k_idx, W + (kw + 1) * ldw, kb, &jmax);
            if (absakk >= alpha * colmax * (colmax / rowmax)) {
                kp = k_idx;
            } else if (cabs1_el(W[(imax - k_start) + (kw + 1) * ldw]) >= alpha * rowmax) {
                kp = imax;
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        const usize kk = (kstep == 2) ? (k_idx + 1) : k_idx;
        const usize kkw = kk - k_start;

        if (kp != kk) {
            swap_sym_rowcol(MatrixUplo::Lower, herm_conj, n - kk, A + kk + kk * lda, lda, 0, kp - kk);
            if (kb > 0) {
                swap(kb, A + kk + k_start * lda, as<isize>(lda), A + kp + k_start * lda, as<isize>(lda));
                swap(kb, W + (kk - k_start), as<isize>(ldw), W + (kp - k_start), as<isize>(ldw));
            }
            if (kstep == 2) {
                keel::swap(W[(kk - k_start) + kw * ldw], W[(kp - k_start) + kw * ldw]);
                update_col_from_panel(kk, kkw, kb);
            } else {
                update_col_from_panel(k_idx, kw, kb);
            }
        }

        if (kstep == 1) {
            for (usize i = k_idx; i < n; ++i) A[i + k_idx * lda] = W[(i - k_start) + kw * ldw];
            if (k_idx + 1 < n) {
                const T d11 = A[k_idx + k_idx * lda];
                if (is_zero_val(d11)) {
                    if (info == 0) info = k_idx + 1;
                } else {
                    scal(n - k_idx - 1, one_val<T>() / d11, A + k_idx + 1 + k_idx * lda);
                }
            }
            ipiv[k_idx] = as<i32>(kp);
        } else {
            const T d11 = W[(k_idx - k_start) + kw * ldw];
            const T d21 = W[(kk - k_start) + kw * ldw];
            const T d22 = W[(kk - k_start) + kkw * ldw];
            const T d12 = sym_conj_val(d21, herm_conj);

            A[k_idx + k_idx * lda] = d11;
            A[kk + k_idx * lda] = d21;
            A[kk + kk * lda] = d22;

            if (kk + 1 < n) {
                const T inv_d21 = one_val<T>() / d21;
                const T inv_d12 = one_val<T>() / d12;
                const T r11 = d11 * inv_d21;
                const T r22 = d22 * inv_d12;
                const T denom = r11 * r22 - one_val<T>();
                if (is_zero_val(denom)) {
                    if (info == 0) info = kk + 1;
                } else {
                    const T inv_det = one_val<T>() / denom;
                    T* l1 = A + k_idx * lda;
                    T* l2 = A + kk * lda;
                    const T* w1 = W + kw * ldw;
                    const T* w2 = W + kkw * ldw;
                    for (usize i = kk + 1; i < n; ++i) {
                        const T wk1 = w1[i - k_start] * inv_d21;
                        const T wk2 = w2[i - k_start] * inv_d12;
                        l1[i] = inv_det * (r22 * wk1 - wk2);
                        l2[i] = inv_det * (r11 * wk2 - wk1);
                    }
                }
            }
            const i32 pv = ~as<i32>(kp);
            ipiv[k_idx] = pv;
            ipiv[kk] = pv;
        }

        kb += kstep;
        k_idx += kstep;
    }

    if (k_idx < n && kb > 0) {
        const usize rem_tail = n - k_idx;
        gemmt(MatrixUplo::Lower, MatrixTranspose::NoTrans, t_op, rem_tail, kb, -one_val<T>(), A + k_idx + k_start * lda,
              lda, W + (k_idx - k_start), ldw, one_val<T>(), A + k_idx + k_idx * lda, lda);
        if (herm_conj && kIsComplex<T>) {
            for (usize i = k_idx; i < n; ++i) A[i + i * lda] = sym_diag_val(A[i + i * lda], true);
        }
    }

    // Undo temporary row swaps inside current panel columns of A so they match LAPACK L factors.
    {
        usize j = k_start + kb;
        while (j > k_start) {
            const usize jj = j - 1;
            if (ipiv[jj] >= 0) {
                const usize jp = as<usize>(ipiv[jj]);
                if (jp != jj && jj > k_start) {
                    swap(jj - k_start, A + jj + k_start * lda, as<isize>(lda), A + jp + k_start * lda, as<isize>(lda));
                }
                j -= 1;
            } else {
                const usize jp = as<usize>(~ipiv[jj]);
                if (jp != jj && jj > k_start + 1) {
                    swap((jj - 1) - k_start, A + jj + k_start * lda, as<isize>(lda), A + jp + k_start * lda,
                         as<isize>(lda));
                }
                j -= 2;
            }
        }
    }

    keel::unused(rem_n);
    *kb_out = kb;
    return info;
}

template <typename T>
usize bunch_kaufman_factor_impl(MatrixUplo uplo, bool herm_conj, usize n, T* A, usize lda, i32* ipiv,
                                Allocator* alloc) noexcept {
    if (n == 0) return 0;
    constexpr usize kNb = 64;
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> work(n * (kNb + 1), zero_val<T>(), scratch.allocator());

    usize info = 0;
    if (uplo == MatrixUplo::Upper) {
        usize k = n;
        while (k > 0) {
            const usize nb_cur = linalg_detail::linalg_min(kNb, k);
            usize kb = 0;
            const usize iinfo =
                bunch_kaufman_panel_upper(herm_conj, n, nb_cur, A, lda, work.data(), k, ipiv, &kb, k - 1);
            if (info == 0 && iinfo != 0) info = iinfo;
            k = (k >= kb) ? (k - kb) : 0;
        }
    } else {
        usize k = 0;
        while (k < n) {
            const usize nb_cur = linalg_detail::linalg_min(kNb, n - k);
            usize kb = 0;
            const usize iinfo =
                bunch_kaufman_panel_lower(herm_conj, n, nb_cur, k, A, lda, work.data(), n - k, ipiv, &kb);
            if (info == 0 && iinfo != 0) info = iinfo;
            k += kb;
        }
    }
    return info;
}

template <typename T>
bool bunch_kaufman_solve_impl(MatrixUplo uplo, bool herm_conj, usize n, usize nrhs, const T* A, usize lda,
                              const i32* ipiv, T* B, usize ldb) noexcept {
    if (n == 0 || nrhs == 0) return true;

    const auto solve_2x2_rows = [&](usize r1, usize r2, const T& d11, const T& d12, const T& d21,
                                    const T& d22) noexcept -> bool {
        const T inv_d21 = one_val<T>() / d21;
        const T inv_d12 = one_val<T>() / d12;
        const T s11 = d11 * inv_d21;
        const T s22 = d22 * inv_d12;
        const T denom = s11 * s22 - one_val<T>();
        if (is_zero_val(denom) || !keel::is_finite(real_part(denom))) return false;
        const T inv_det = one_val<T>() / denom;
        for (usize j = 0; j < nrhs; ++j) {
            const T b1 = B[r1 + j * ldb];
            const T b2 = B[r2 + j * ldb];
            const T b1_21 = b1 * inv_d21;
            const T b2_21 = b2 * inv_d21;
            const T b1_12 = b1 * inv_d12;
            const T b2_12 = b2 * inv_d12;
            B[r1 + j * ldb] = inv_det * (s22 * b1_21 - b2_21);
            B[r2 + j * ldb] = inv_det * (s11 * b2_12 - b1_12);
        }
        return true;
    };

    if (uplo == MatrixUplo::Upper) {
        // Phase 1: Backwards solve U * P * X = B
        for (usize k = n; k-- > 0;) {
            if (ipiv[k] >= 0) {
                const usize kp = as<usize>(ipiv[k]);
                if (kp != k) swap(nrhs, B + k, as<isize>(ldb), B + kp, as<isize>(ldb));
                if (k > 0) {
                    geru(k, nrhs, -one_val<T>(), A + k * lda, 1, B + k, as<isize>(ldb), B, ldb);
                }
            } else {
                if (k == 0) return false;
                const usize kp = as<usize>(~ipiv[k]);
                if (kp != k - 1) swap(nrhs, B + k - 1, as<isize>(ldb), B + kp, as<isize>(ldb));
                if (k > 1) {
                    geru(k - 1, nrhs, -one_val<T>(), A + (k - 1) * lda, 1, B + k - 1, as<isize>(ldb), B, ldb);
                    geru(k - 1, nrhs, -one_val<T>(), A + k * lda, 1, B + k, as<isize>(ldb), B, ldb);
                }
                --k;
            }
        }

        // Middle: Solve D * X = X
        for (usize k = 0; k < n;) {
            if (ipiv[k] >= 0) {
                const T dk = sym_diag_val(A[k + k * lda], herm_conj);
                if (is_zero_val(dk)) return false;
                scal(nrhs, one_val<T>() / dk, B + k, as<isize>(ldb));
                k += 1;
            } else {
                if (k + 1 >= n) return false;
                const T d11 = sym_diag_val(A[k + k * lda], herm_conj);
                const T d12 = A[k + (k + 1) * lda];
                const T d21 = sym_conj_val(d12, herm_conj);
                const T d22 = sym_diag_val(A[k + 1 + (k + 1) * lda], herm_conj);
                if (!solve_2x2_rows(k, k + 1, d11, d12, d21, d22)) return false;
                k += 2;
            }
        }

        // Phase 2: Forward solve P^T * U^op * X = B
        for (usize k = 0; k < n;) {
            if (ipiv[k] >= 0) {
                const usize kp = as<usize>(ipiv[k]);
                if (k > 0) {
                    for (usize rhs = 0; rhs < nrhs; ++rhs) {
                        B[k + rhs * ldb] -= dot_contig(k, A + k * lda, B + rhs * ldb, herm_conj);
                    }
                }
                if (kp != k) swap(nrhs, B + k, as<isize>(ldb), B + kp, as<isize>(ldb));
                k += 1;
            } else {
                if (k + 1 >= n) return false;
                const usize kp = as<usize>(~ipiv[k]);
                if (k > 0) {
                    for (usize rhs = 0; rhs < nrhs; ++rhs) {
                        B[k + rhs * ldb] -= dot_contig(k, A + k * lda, B + rhs * ldb, herm_conj);
                        B[k + 1 + rhs * ldb] -= dot_contig(k, A + (k + 1) * lda, B + rhs * ldb, herm_conj);
                    }
                }
                if (kp != k) swap(nrhs, B + k, as<isize>(ldb), B + kp, as<isize>(ldb));
                k += 2;
            }
        }
    } else {
        // Lower Phase 1: Forward solve L * P * X = B
        for (usize k = 0; k < n;) {
            if (ipiv[k] >= 0) {
                const usize kp = as<usize>(ipiv[k]);
                if (kp != k) swap(nrhs, B + k, as<isize>(ldb), B + kp, as<isize>(ldb));
                if (k + 1 < n) {
                    geru(n - k - 1, nrhs, -one_val<T>(), A + k + 1 + k * lda, 1, B + k, as<isize>(ldb), B + k + 1,
                         ldb);
                }
                k += 1;
            } else {
                if (k + 1 >= n) return false;
                const usize kp = as<usize>(~ipiv[k]);
                if (kp != k + 1) swap(nrhs, B + k + 1, as<isize>(ldb), B + kp, as<isize>(ldb));
                if (k + 2 < n) {
                    geru(n - k - 2, nrhs, -one_val<T>(), A + k + 2 + k * lda, 1, B + k, as<isize>(ldb), B + k + 2,
                         ldb);
                    geru(n - k - 2, nrhs, -one_val<T>(), A + k + 2 + (k + 1) * lda, 1, B + k + 1, as<isize>(ldb),
                         B + k + 2, ldb);
                }
                k += 2;
            }
        }

        // Middle: Solve D * X = X
        for (usize k = 0; k < n;) {
            if (ipiv[k] >= 0) {
                const T dk = sym_diag_val(A[k + k * lda], herm_conj);
                if (is_zero_val(dk)) return false;
                scal(nrhs, one_val<T>() / dk, B + k, as<isize>(ldb));
                k += 1;
            } else {
                if (k + 1 >= n) return false;
                const T d11 = sym_diag_val(A[k + k * lda], herm_conj);
                const T d21 = A[k + 1 + k * lda];
                const T d12 = sym_conj_val(d21, herm_conj);
                const T d22 = sym_diag_val(A[k + 1 + (k + 1) * lda], herm_conj);
                if (!solve_2x2_rows(k, k + 1, d11, d12, d21, d22)) return false;
                k += 2;
            }
        }

        // Phase 2: Backward solve P^T * L^op * X = B
        for (usize k = n; k-- > 0;) {
            if (ipiv[k] >= 0) {
                const usize kp = as<usize>(ipiv[k]);
                if (k + 1 < n) {
                    const usize rem = n - k - 1;
                    for (usize rhs = 0; rhs < nrhs; ++rhs) {
                        B[k + rhs * ldb] -= dot_contig(rem, A + k + 1 + k * lda, B + k + 1 + rhs * ldb, herm_conj);
                    }
                }
                if (kp != k) swap(nrhs, B + k, as<isize>(ldb), B + kp, as<isize>(ldb));
            } else {
                if (k == 0) return false;
                const usize kp = as<usize>(~ipiv[k]);
                if (k + 1 < n) {
                    const usize rem = n - k - 1;
                    for (usize rhs = 0; rhs < nrhs; ++rhs) {
                        B[k + rhs * ldb] -= dot_contig(rem, A + k + 1 + k * lda, B + k + 1 + rhs * ldb, herm_conj);
                        B[k - 1 + rhs * ldb] -=
                            dot_contig(rem, A + k + 1 + (k - 1) * lda, B + k + 1 + rhs * ldb, herm_conj);
                    }
                }
                if (kp != k) swap(nrhs, B + k, as<isize>(ldb), B + kp, as<isize>(ldb));
                --k;
            }
        }
    }
    return true;
}

template <typename T>
bool bunch_kaufman_inv_impl(MatrixUplo uplo, bool herm_conj, usize n, T* A, usize lda, const i32* ipiv,
                            Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return true;

    for (usize k = 0; k < n;) {
        if (ipiv[k] >= 0) {
            const T dk = sym_diag_val(A[k + k * lda], herm_conj);
            if (is_zero_val(dk)) return false;
            A[k + k * lda] = one_val<T>() / dk;
            k += 1;
        } else {
            if (k + 1 >= n) return false;
            const T d11 = sym_diag_val(A[k + k * lda], herm_conj);
            const T d22 = sym_diag_val(A[k + 1 + (k + 1) * lda], herm_conj);
            const T off = (uplo == MatrixUplo::Upper) ? A[k + (k + 1) * lda] : A[k + 1 + k * lda];
            const T d12 = (uplo == MatrixUplo::Upper) ? off : sym_conj_val(off, herm_conj);
            const T d21 = (uplo == MatrixUplo::Upper) ? sym_conj_val(off, herm_conj) : off;
            const T r11 = d11 / d21;
            const T r22 = d22 / d12;
            const T denom = r11 * r22 - one_val<T>();
            if (is_zero_val(denom) || !keel::is_finite(real_part(denom))) return false;
            const T inv_d12 = one_val<T>() / d12;
            const T inv_d21 = one_val<T>() / d21;
            const T t = one_val<T>() / denom;
            A[k + k * lda] = sym_diag_val((r22 * t) * inv_d21, herm_conj);
            A[k + 1 + (k + 1) * lda] = sym_diag_val((r11 * t) * inv_d12, herm_conj);
            if (uplo == MatrixUplo::Upper) {
                A[k + (k + 1) * lda] = -t * inv_d21;
            } else {
                A[k + 1 + k * lda] = -t * inv_d12;
            }
            k += 2;
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> work(n * 2, zero_val<T>(), scratch.allocator());

    const auto sym_or_hem_mv = [&](usize sz, const T* Mat, const T* x, T* y) noexcept {
        if (herm_conj && kIsComplex<T>) {
            hemv(uplo, sz, -one_val<T>(), Mat, lda, x, 1, zero_val<T>(), y, 1);
        } else {
            symv(uplo, sz, -one_val<T>(), Mat, lda, x, 1, zero_val<T>(), y, 1);
        }
    };

    if (uplo == MatrixUplo::Upper) {
        for (usize k = 0; k < n;) {
            if (ipiv[k] >= 0) {
                const usize kp = as<usize>(ipiv[k]);
                if (k > 0) {
                    copy(k, A + k * lda, work.data());
                    sym_or_hem_mv(k, A, work.data(), A + k * lda);
                    A[k + k * lda] -= sym_diag_val(dot_contig(k, work.data(), A + k * lda, herm_conj), herm_conj);
                }
                if (kp != k) {
                    swap_sym_rowcol(MatrixUplo::Upper, herm_conj, k + 1, A, lda, k, kp);
                }
                k += 1;
            } else {
                if (k + 1 >= n) return false;
                const usize kp = as<usize>(~ipiv[k]);
                if (k > 0) {
                    copy(k, A + k * lda, work.data());
                    copy(k, A + (k + 1) * lda, work.data() + n);
                    sym_or_hem_mv(k, A, work.data(), A + k * lda);
                    A[k + k * lda] -= sym_diag_val(dot_contig(k, work.data(), A + k * lda, herm_conj), herm_conj);
                    A[k + (k + 1) * lda] -= dot_contig(k, A + k * lda, work.data() + n, herm_conj);
                    sym_or_hem_mv(k, A, work.data() + n, A + (k + 1) * lda);
                    A[k + 1 + (k + 1) * lda] -=
                        sym_diag_val(dot_contig(k, work.data() + n, A + (k + 1) * lda, herm_conj), herm_conj);
                }
                if (kp != k) {
                    swap_sym_rowcol(MatrixUplo::Upper, herm_conj, k + 2, A, lda, k, kp);
                }
                k += 2;
            }
        }
    } else {
        for (usize k = n; k-- > 0;) {
            if (ipiv[k] >= 0) {
                const usize kp = as<usize>(ipiv[k]);
                const usize rem = n - k - 1;
                if (rem > 0) {
                    copy(rem, A + k + 1 + k * lda, work.data());
                    sym_or_hem_mv(rem, A + k + 1 + (k + 1) * lda, work.data(), A + k + 1 + k * lda);
                    A[k + k * lda] -=
                        sym_diag_val(dot_contig(rem, work.data(), A + k + 1 + k * lda, herm_conj), herm_conj);
                }
                if (kp != k) {
                    // Swap within lower submatrix starting at row/col k (indices relative to k).
                    swap_sym_rowcol(MatrixUplo::Lower, herm_conj, n - k, A + k + k * lda, lda, 0, kp - k);
                }
            } else {
                if (k == 0) return false;
                const usize kp = as<usize>(~ipiv[k]);
                const usize rem = n - k - 1;
                if (rem > 0) {
                    copy(rem, A + k + 1 + (k - 1) * lda, work.data());
                    copy(rem, A + k + 1 + k * lda, work.data() + n);
                    sym_or_hem_mv(rem, A + k + 1 + (k + 1) * lda, work.data() + n, A + k + 1 + k * lda);
                    A[k + k * lda] -=
                        sym_diag_val(dot_contig(rem, work.data() + n, A + k + 1 + k * lda, herm_conj), herm_conj);
                    A[k + (k - 1) * lda] -= dot_contig(rem, A + k + 1 + k * lda, work.data(), herm_conj);
                    sym_or_hem_mv(rem, A + k + 1 + (k + 1) * lda, work.data(), A + k + 1 + (k - 1) * lda);
                    A[k - 1 + (k - 1) * lda] -=
                        sym_diag_val(dot_contig(rem, work.data(), A + k + 1 + (k - 1) * lda, herm_conj), herm_conj);
                }
                if (kp != k) {
                    swap_sym_rowcol(MatrixUplo::Lower, herm_conj, n - (k - 1), A + (k - 1) + (k - 1) * lda, lda, 1,
                                    kp - (k - 1));
                }
                --k;
            }
        }
    }
    keel::unused(R(0));
    return true;
}

} // namespace

namespace lapack {

template <LinalgScalar T>
usize cholesky_factor(MatrixUplo uplo, usize n, T* a, usize lda) noexcept {
    return cholesky_factor_impl(uplo, n, a, lda);
}

template <LinalgScalar T>
bool cholesky_solve(MatrixUplo uplo, usize n, usize nrhs, const T* l_or_u, usize lda, T* b, usize ldb) noexcept {
    return cholesky_solve_impl(uplo, n, nrhs, l_or_u, lda, b, ldb);
}

template <LinalgScalar T>
bool cholesky_inv(MatrixUplo uplo, usize n, T* l_or_u, usize lda) noexcept {
    return cholesky_inv_impl(uplo, n, l_or_u, lda);
}

template <LinalgScalar T>
bool cholesky_rcond(
    MatrixUplo uplo,
    usize n,
    const T* l_or_u,
    usize lda,
    RealOf<T> anorm,
    RealOf<T>* rcond,
    Allocator* alloc
) {
    return cholesky_rcond_impl(uplo, n, l_or_u, lda, anorm, rcond, alloc);
}

template <LinalgScalar T>
usize cholesky_pivoted(
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    i32* piv,
    usize* rank_out,
    RealOf<T> tol,
    Allocator* alloc
) {
    return cholesky_pivoted_impl(uplo, n, a, lda, piv, tol, rank_out, alloc);
}

template <LinalgScalar T>
usize ldl_bunch_kaufman(MatrixUplo uplo, usize n, T* a, usize lda, i32* ipiv, Allocator* alloc) {
    return bunch_kaufman_factor_impl(uplo, kIsComplex<T>, n, a, lda, ipiv, alloc);
}

template <LinalgScalar T>
bool ldl_bunch_kaufman_solve(
    MatrixUplo uplo,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    const i32* ipiv,
    T* b,
    usize ldb
) noexcept {
    return bunch_kaufman_solve_impl(uplo, kIsComplex<T>, n, nrhs, a, lda, ipiv, b, ldb);
}

template <LinalgScalar T>
bool ldl_bunch_kaufman_inv(MatrixUplo uplo, usize n, T* a, usize lda, const i32* ipiv, Allocator* alloc) {
    return bunch_kaufman_inv_impl(uplo, kIsComplex<T>, n, a, lda, ipiv, alloc);
}

template <LinalgScalar T>
usize sym_bunch_kaufman(MatrixUplo uplo, usize n, T* a, usize lda, i32* ipiv, Allocator* alloc) {
    return bunch_kaufman_factor_impl(uplo, false, n, a, lda, ipiv, alloc);
}

template <LinalgScalar T>
bool sym_bunch_kaufman_solve(
    MatrixUplo uplo,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    const i32* ipiv,
    T* b,
    usize ldb
) noexcept {
    return bunch_kaufman_solve_impl(uplo, false, n, nrhs, a, lda, ipiv, b, ldb);
}

template <LinalgScalar T>
bool sym_bunch_kaufman_inv(MatrixUplo uplo, usize n, T* a, usize lda, const i32* ipiv, Allocator* alloc) {
    return bunch_kaufman_inv_impl(uplo, false, n, a, lda, ipiv, alloc);
}

template <LinalgScalar T>
usize cholesky_hermitian_diag_fail(usize n, const T* a, usize lda) noexcept {
    if constexpr (kIsComplex<T>) {
        using RealT = RealOf<T>;
        const RealT imag_tol = SameAs<T, c32> ? as<RealT>(1e-5) : as<RealT>(1e-11);
        for (usize col = 0u; col < n; ++col) {
            if (keel::abs(a[col + col * lda].imag()) > imag_tol) {
                return col + 1u;
            }
        }
    } else {
        keel::unused(n, a, lda);
    }
    return 0u;
}

template <LinalgScalar T>
void copy_triangle_zero_other(
    MatrixUplo uplo,
    usize n,
    const T* src,
    usize lds,
    T* dst,
    usize ldd
) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    const bool lower = (uplo == MatrixUplo::Lower);
    auto fill_col = [&](usize col) noexcept {
        if (lower) {
            if (col > 0u) keel::mem_zero(dst + col * ldd, col * sizeof(T));
            keel::mem_copy(dst + col + col * ldd, src + col + col * lds, (n - col) * sizeof(T));
        } else {
            keel::mem_copy(dst + col * ldd, src + col * lds, (col + 1u) * sizeof(T));
            if (col + 1u < n) {
                keel::mem_zero(dst + col + 1u + col * ldd, (n - col - 1u) * sizeof(T));
            }
        }
    };
    if (n >= 192u && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
        constexpr usize kChunk = 16u;
        const usize n_chunks = (n + kChunk - 1u) / kChunk;
        linalg_detail::parallel_for(n_chunks, 1u, [&](usize cb, usize ce) noexcept {
            for (usize c = cb; c < ce; ++c) {
                const usize col0 = c * kChunk;
                const usize col1 = linalg_detail::linalg_min(col0 + kChunk, n);
                for (usize col = col0; col < col1; ++col) fill_col(col);
            }
        });
    } else {
        for (usize col = 0u; col < n; ++col) fill_col(col);
    }
}

template usize cholesky_factor<f32>(MatrixUplo, usize, f32*, usize) noexcept;
template usize cholesky_factor<f64>(MatrixUplo, usize, f64*, usize) noexcept;
template usize cholesky_factor<c32>(MatrixUplo, usize, c32*, usize) noexcept;
template usize cholesky_factor<c64>(MatrixUplo, usize, c64*, usize) noexcept;

template usize cholesky_hermitian_diag_fail<f32>(usize, const f32*, usize) noexcept;
template usize cholesky_hermitian_diag_fail<f64>(usize, const f64*, usize) noexcept;
template usize cholesky_hermitian_diag_fail<c32>(usize, const c32*, usize) noexcept;
template usize cholesky_hermitian_diag_fail<c64>(usize, const c64*, usize) noexcept;

template void copy_triangle_zero_other<f32>(MatrixUplo, usize, const f32*, usize, f32*, usize) noexcept;
template void copy_triangle_zero_other<f64>(MatrixUplo, usize, const f64*, usize, f64*, usize) noexcept;
template void copy_triangle_zero_other<c32>(MatrixUplo, usize, const c32*, usize, c32*, usize) noexcept;
template void copy_triangle_zero_other<c64>(MatrixUplo, usize, const c64*, usize, c64*, usize) noexcept;

template bool cholesky_solve<f32>(MatrixUplo, usize, usize, const f32*, usize, f32*, usize) noexcept;
template bool cholesky_solve<f64>(MatrixUplo, usize, usize, const f64*, usize, f64*, usize) noexcept;
template bool cholesky_solve<c32>(MatrixUplo, usize, usize, const c32*, usize, c32*, usize) noexcept;
template bool cholesky_solve<c64>(MatrixUplo, usize, usize, const c64*, usize, c64*, usize) noexcept;

template bool cholesky_inv<f32>(MatrixUplo, usize, f32*, usize) noexcept;
template bool cholesky_inv<f64>(MatrixUplo, usize, f64*, usize) noexcept;
template bool cholesky_inv<c32>(MatrixUplo, usize, c32*, usize) noexcept;
template bool cholesky_inv<c64>(MatrixUplo, usize, c64*, usize) noexcept;

template bool cholesky_rcond<f32>(MatrixUplo, usize, const f32*, usize, f32, f32*, Allocator*);
template bool cholesky_rcond<f64>(MatrixUplo, usize, const f64*, usize, f64, f64*, Allocator*);
template bool cholesky_rcond<c32>(MatrixUplo, usize, const c32*, usize, f32, f32*, Allocator*);
template bool cholesky_rcond<c64>(MatrixUplo, usize, const c64*, usize, f64, f64*, Allocator*);

template usize cholesky_pivoted<f32>(MatrixUplo, usize, f32*, usize, i32*, usize*, f32, Allocator*);
template usize cholesky_pivoted<f64>(MatrixUplo, usize, f64*, usize, i32*, usize*, f64, Allocator*);
template usize cholesky_pivoted<c32>(MatrixUplo, usize, c32*, usize, i32*, usize*, f32, Allocator*);
template usize cholesky_pivoted<c64>(MatrixUplo, usize, c64*, usize, i32*, usize*, f64, Allocator*);

template usize ldl_bunch_kaufman<f32>(MatrixUplo, usize, f32*, usize, i32*, Allocator*);
template usize ldl_bunch_kaufman<f64>(MatrixUplo, usize, f64*, usize, i32*, Allocator*);
template usize ldl_bunch_kaufman<c32>(MatrixUplo, usize, c32*, usize, i32*, Allocator*);
template usize ldl_bunch_kaufman<c64>(MatrixUplo, usize, c64*, usize, i32*, Allocator*);

template bool ldl_bunch_kaufman_solve<f32>(MatrixUplo, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
template bool ldl_bunch_kaufman_solve<f64>(MatrixUplo, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
template bool ldl_bunch_kaufman_solve<c32>(MatrixUplo, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
template bool ldl_bunch_kaufman_solve<c64>(MatrixUplo, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

template bool ldl_bunch_kaufman_inv<f32>(MatrixUplo, usize, f32*, usize, const i32*, Allocator*);
template bool ldl_bunch_kaufman_inv<f64>(MatrixUplo, usize, f64*, usize, const i32*, Allocator*);
template bool ldl_bunch_kaufman_inv<c32>(MatrixUplo, usize, c32*, usize, const i32*, Allocator*);
template bool ldl_bunch_kaufman_inv<c64>(MatrixUplo, usize, c64*, usize, const i32*, Allocator*);

template usize sym_bunch_kaufman<f32>(MatrixUplo, usize, f32*, usize, i32*, Allocator*);
template usize sym_bunch_kaufman<f64>(MatrixUplo, usize, f64*, usize, i32*, Allocator*);
template usize sym_bunch_kaufman<c32>(MatrixUplo, usize, c32*, usize, i32*, Allocator*);
template usize sym_bunch_kaufman<c64>(MatrixUplo, usize, c64*, usize, i32*, Allocator*);

template bool sym_bunch_kaufman_solve<f32>(MatrixUplo, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
template bool sym_bunch_kaufman_solve<f64>(MatrixUplo, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
template bool sym_bunch_kaufman_solve<c32>(MatrixUplo, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
template bool sym_bunch_kaufman_solve<c64>(MatrixUplo, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

template bool sym_bunch_kaufman_inv<f32>(MatrixUplo, usize, f32*, usize, const i32*, Allocator*);
template bool sym_bunch_kaufman_inv<f64>(MatrixUplo, usize, f64*, usize, const i32*, Allocator*);
template bool sym_bunch_kaufman_inv<c32>(MatrixUplo, usize, c32*, usize, const i32*, Allocator*);
template bool sym_bunch_kaufman_inv<c64>(MatrixUplo, usize, c64*, usize, const i32*, Allocator*);

} // namespace lapack

namespace detail {

template <LinalgScalar T>
usize cholesky_upper(const T* a, T* r_out, usize n) noexcept {
    return cholesky_upper_impl(a, r_out, n);
}

template <LinalgScalar T>
usize ldl_factor(const T* a, usize n, T* l, RealOf<T>* d, Allocator* alloc) {
    return ldl_factor_impl(a, n, l, d, alloc);
}

template usize cholesky_upper<f32>(const f32*, f32*, usize) noexcept;
template usize cholesky_upper<f64>(const f64*, f64*, usize) noexcept;
template usize cholesky_upper<c32>(const c32*, c32*, usize) noexcept;
template usize cholesky_upper<c64>(const c64*, c64*, usize) noexcept;

template usize ldl_factor<f32>(const f32*, usize, f32*, f32*, Allocator*);
template usize ldl_factor<f64>(const f64*, usize, f64*, f64*, Allocator*);
template usize ldl_factor<c32>(const c32*, usize, c32*, f32*, Allocator*);
template usize ldl_factor<c64>(const c64*, usize, c64*, f64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
