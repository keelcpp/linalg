#include "blas3_layout_inl.h"
#include "keel/core.h"
#include "keel/complex.h"
#include "keel/linalg/blas1.h"
#include "keel/linalg/blas3.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

template <typename T>
inline T conj_if_needed(T val, bool do_conj) noexcept {
    if constexpr (ComplexScalar<T>) {
        return do_conj ? keel::conj(val) : val;
    } else {
        keel::unused(do_conj);
        return val;
    }
}

template <typename T>
inline T symm_herm_elem(const T* A, usize lda, MatrixUplo uplo, usize r, usize c, bool is_herm) noexcept {
    if (r == c) {
        if constexpr (ComplexScalar<T>) {
            if (is_herm) return T(A[r + r * lda].real(), RealOf<T>(0));
        }
        return A[r + r * lda];
    }
    const bool in_uplo = (uplo == MatrixUplo::Upper) ? (r < c) : (r > c);
    const T v = in_uplo ? A[r + c * lda] : A[c + r * lda];
    return in_uplo ? v : conj_if_needed(v, is_herm);
}

template <typename T>
void gemmt_portable(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, T alpha,
                    const T* A, usize lda, const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {
    if (n == 0) return;
    if (k == 0 || alpha == T(0)) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C, ldc, false);
        return;
    }

    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool beta_zero = (beta == T(0));
    const bool beta_one = (beta == T(1));
    const bool nt_a = (transa == MatrixTranspose::NoTrans);
    const bool nt_b = (transb == MatrixTranspose::NoTrans);
    const bool cj_a = (transa == MatrixTranspose::ConjTrans);
    const bool cj_b = (transb == MatrixTranspose::ConjTrans);

    for (usize j = 0; j < n; ++j) {
        const usize i_beg = is_upper ? 0 : j;
        const usize i_end = is_upper ? (j + 1) : n;
        for (usize i = i_beg; i < i_end; ++i) {
            T sum = T(0);
            for (usize p = 0; p < k; ++p) {
                const T av = conj_if_needed(nt_a ? A[i + p * lda] : A[p + i * lda], !nt_a && cj_a);
                const T bv = conj_if_needed(nt_b ? B[p + j * ldb] : B[j + p * ldb], !nt_b && cj_b);
                sum += av * bv;
            }
            if (beta_zero) {
                C[i + j * ldc] = alpha * sum;
            } else if (beta_one) {
                C[i + j * ldc] += alpha * sum;
            } else {
                C[i + j * ldc] = beta * C[i + j * ldc] + alpha * sum;
            }
        }
    }
}

template <typename T>
void syrk_portable(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, T beta,
                   T* C, usize ldc) noexcept {
    MatrixTranspose rhs_tr = MatrixTranspose::NoTrans;
    if (trans == MatrixTranspose::NoTrans) {
        rhs_tr = MatrixTranspose::Trans;
    } else if (RealScalar<T>) {
        trans = MatrixTranspose::Trans;
    }
    gemmt_portable(uplo, trans, rhs_tr, n, k, alpha, A, lda, A, lda, beta, C, ldc);
}

template <typename T>
void herk_portable(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, RealOf<T> alpha, const T* A, usize lda,
                   RealOf<T> beta, T* C, usize ldc) noexcept {
    using R = RealOf<T>;
    if constexpr (RealScalar<T>) {
        syrk_portable(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
    } else {
        if (k == 0 || alpha == R(0)) {
            blas3_detail::scale_triangle_col_major(uplo, n, T(beta, R(0)), C, ldc, true);
            return;
        }
        if (beta != R(0)) blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
        const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
        gemmt_portable(uplo, lhs_tr, rhs_tr, n, k, T(alpha, R(0)), A, lda, A, lda, T(beta, R(0)), C, ldc);
        blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
    }
}

template <typename T>
void syr2k_portable(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda,
                    const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {
    if (n == 0) return;
    if (k == 0 || alpha == T(0)) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C, ldc, false);
        return;
    }
    const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
    const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
    gemmt_portable(uplo, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    gemmt_portable(uplo, lhs_tr, rhs_tr, n, k, alpha, B, ldb, A, lda, T(1), C, ldc);
}

template <typename T>
void her2k_portable(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda,
                    const T* B, usize ldb, RealOf<T> beta, T* C, usize ldc) noexcept {
    using R = RealOf<T>;
    if constexpr (RealScalar<T>) {
        syr2k_portable(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        if (n == 0) return;
        if (k == 0 || alpha == T(R(0), R(0))) {
            blas3_detail::scale_triangle_col_major(uplo, n, T(beta, R(0)), C, ldc, true);
            return;
        }
        if (beta != R(0)) blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
        const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
        const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        gemmt_portable(uplo, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, T(beta, R(0)), C, ldc);
        gemmt_portable(uplo, lhs_tr, rhs_tr, n, k, keel::conj(alpha), B, ldb, A, lda, T(R(1), R(0)), C, ldc);
        blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
    }
}

template <typename T>
void symm_hemm_portable(MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda, const T* B,
                        usize ldb, T beta, T* C, usize ldc, bool is_herm) noexcept {
    if (m == 0 || n == 0) return;
    const bool beta_zero = (beta == T(0));
    const bool beta_one = (beta == T(1));
    if (alpha == T(0)) {
        for (usize j = 0; j < n; ++j) {
            if (beta_zero) {
                keel::mem_set(C + j * ldc, 0, m * sizeof(T));
            } else if (!beta_one) {
                keel::linalg::blas::scal(m, beta, C + j * ldc);
            }
        }
        return;
    }

    const usize k = (side == MatrixSide::Left) ? m : n;
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            T sum = T(0);
            if (side == MatrixSide::Left) {
                for (usize p = 0; p < k; ++p) {
                    sum += symm_herm_elem(A, lda, uplo, i, p, is_herm) * B[p + j * ldb];
                }
            } else {
                for (usize p = 0; p < k; ++p) {
                    sum += B[i + p * ldb] * symm_herm_elem(A, lda, uplo, p, j, is_herm);
                }
            }
            if (beta_zero) {
                C[i + j * ldc] = alpha * sum;
            } else if (beta_one) {
                C[i + j * ldc] += alpha * sum;
            } else {
                C[i + j * ldc] = beta * C[i + j * ldc] + alpha * sum;
            }
        }
    }
}

template <typename T>
void trmm_portable(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, T alpha,
                   const T* A, usize lda, T* B, usize ldb) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == T(0)) {
        for (usize j = 0; j < n; ++j) {
            keel::mem_set(B + j * ldb, 0, m * sizeof(T));
        }
        return;
    }
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool no_trans = (transa == MatrixTranspose::NoTrans);
    const bool is_conj = (transa == MatrixTranspose::ConjTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;
    auto get_a = [&](usize r, usize c) noexcept -> T {
        if (r == c && is_unit) return T(1);
        const T v = no_trans ? A[r + c * lda] : A[c + r * lda];
        return no_trans ? v : conj_if_needed(v, is_conj);
    };

    if (side == MatrixSide::Left) {
        if (op_upper) {
            for (usize j = 0; j < n; ++j) {
                T* bcol = B + j * ldb;
                for (usize i = 0; i < m; ++i) {
                    T temp = get_a(i, i) * bcol[i];
                    for (usize k = i + 1; k < m; ++k) temp += get_a(i, k) * bcol[k];
                    bcol[i] = alpha * temp;
                }
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                T* bcol = B + j * ldb;
                for (usize i = m; i-- > 0;) {
                    T temp = get_a(i, i) * bcol[i];
                    for (usize k = 0; k < i; ++k) temp += get_a(i, k) * bcol[k];
                    bcol[i] = alpha * temp;
                }
            }
        }
    } else {
        if (op_upper) {
            for (usize j = n; j-- > 0;) {
                T* dst = B + j * ldb;
                const T ajj = alpha * get_a(j, j);
                for (usize i = 0; i < m; ++i) dst[i] *= ajj;
                for (usize k = 0; k < j; ++k) {
                    const T akj = alpha * get_a(k, j);
                    const T* src = B + k * ldb;
                    for (usize i = 0; i < m; ++i) dst[i] += akj * src[i];
                }
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                T* dst = B + j * ldb;
                const T ajj = alpha * get_a(j, j);
                for (usize i = 0; i < m; ++i) dst[i] *= ajj;
                for (usize k = j + 1; k < n; ++k) {
                    const T akj = alpha * get_a(k, j);
                    const T* src = B + k * ldb;
                    for (usize i = 0; i < m; ++i) dst[i] += akj * src[i];
                }
            }
        }
    }
}

template <typename T>
void trsm_base_portable(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n,
                        const T* A, usize lda, T* B, usize ldb) noexcept {
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool no_trans = (trans == MatrixTranspose::NoTrans);
    const bool is_conj = (trans == MatrixTranspose::ConjTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;
    auto get_a = [&](usize r, usize c) noexcept -> T {
        if (r == c && is_unit) return T(1);
        const T v = no_trans ? A[r + c * lda] : A[c + r * lda];
        return no_trans ? v : conj_if_needed(v, is_conj);
    };

    if (side == MatrixSide::Left) {
        if (!op_upper) {
            for (usize j = 0; j < n; ++j) {
                T* bcol = B + j * ldb;
                for (usize k = 0; k < m; ++k) {
                    if (!is_unit) bcol[k] /= get_a(k, k);
                    const T xk = bcol[k];
                    if (xk == T(0)) continue;
                    for (usize i = k + 1; i < m; ++i) bcol[i] -= get_a(i, k) * xk;
                }
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                T* bcol = B + j * ldb;
                for (usize k = m; k-- > 0;) {
                    if (!is_unit) bcol[k] /= get_a(k, k);
                    const T xk = bcol[k];
                    if (xk == T(0)) continue;
                    for (usize i = 0; i < k; ++i) bcol[i] -= get_a(i, k) * xk;
                }
            }
        }
    } else {
        if (op_upper) {
            for (usize k = 0; k < n; ++k) {
                T* kcol = B + k * ldb;
                if (!is_unit) keel::linalg::blas::scal(m, T(1) / get_a(k, k), kcol);
                for (usize j = k + 1; j < n; ++j) {
                    keel::linalg::blas::axpy(m, -get_a(k, j), kcol, B + j * ldb);
                }
            }
        } else {
            for (usize k = n; k-- > 0;) {
                T* kcol = B + k * ldb;
                if (!is_unit) keel::linalg::blas::scal(m, T(1) / get_a(k, k), kcol);
                for (usize j = 0; j < k; ++j) {
                    keel::linalg::blas::axpy(m, -get_a(k, j), kcol, B + j * ldb);
                }
            }
        }
    }
}

template <typename T>
void trsm_portable(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, T alpha,
                   const T* A, usize lda, T* B, usize ldb) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == T(0)) {
        for (usize j = 0; j < n; ++j) keel::mem_set(B + j * ldb, 0, m * sizeof(T));
        return;
    }
    if (alpha != T(1)) {
        for (usize j = 0; j < n; ++j) keel::linalg::blas::scal(m, alpha, B + j * ldb);
    }
    if constexpr (RealScalar<T>) {
        if (trans == MatrixTranspose::ConjTrans) trans = MatrixTranspose::Trans;
    }
    const bool op_upper = (uplo == MatrixUplo::Upper) == (trans == MatrixTranspose::NoTrans);
    constexpr usize kNb = 32;

    if (side == MatrixSide::Left) {
        if (!op_upper) {
            for (usize i = 0; i < m; i += kNb) {
                const usize ib = keel::min(kNb, m - i);
                trsm_base_portable(MatrixSide::Left, uplo, trans, diag, ib, n, A + i + i * lda, lda, B + i, ldb);
                if (i + ib < m) {
                    const T* a_off = (trans == MatrixTranspose::NoTrans) ? (A + (i + ib) + i * lda) : (A + i + (i + ib) * lda);
                    gemm(trans, MatrixTranspose::NoTrans, m - i - ib, n, ib, T(-1), a_off, lda, B + i, ldb, T(1),
                         B + i + ib, ldb);
                }
            }
        } else {
            usize rem = m;
            while (rem > 0) {
                const usize ib = keel::min(kNb, rem);
                const usize i = rem - ib;
                trsm_base_portable(MatrixSide::Left, uplo, trans, diag, ib, n, A + i + i * lda, lda, B + i, ldb);
                if (i > 0) {
                    const T* a_off = (trans == MatrixTranspose::NoTrans) ? (A + i * lda) : (A + i);
                    gemm(trans, MatrixTranspose::NoTrans, i, n, ib, T(-1), a_off, lda, B + i, ldb, T(1), B, ldb);
                }
                rem = i;
            }
        }
    } else {
        if (op_upper) {
            for (usize j = 0; j < n; j += kNb) {
                const usize jb = keel::min(kNb, n - j);
                trsm_base_portable(MatrixSide::Right, uplo, trans, diag, m, jb, A + j + j * lda, lda, B + j * ldb, ldb);
                if (j + jb < n) {
                    const T* a_off = (trans == MatrixTranspose::NoTrans) ? (A + j + (j + jb) * lda) : (A + (j + jb) + j * lda);
                    gemm(MatrixTranspose::NoTrans, trans, m, n - j - jb, jb, T(-1), B + j * ldb, ldb, a_off, lda,
                         T(1), B + (j + jb) * ldb, ldb);
                }
            }
        } else {
            usize rem = n;
            while (rem > 0) {
                const usize jb = keel::min(kNb, rem);
                const usize j = rem - jb;
                trsm_base_portable(MatrixSide::Right, uplo, trans, diag, m, jb, A + j + j * lda, lda, B + j * ldb, ldb);
                if (j > 0) {
                    const T* a_off = (trans == MatrixTranspose::NoTrans) ? (A + j) : (A + j * lda);
                    gemm(MatrixTranspose::NoTrans, trans, m, j, jb, T(-1), B + j * ldb, ldb, a_off, lda, T(1), B, ldb);
                }
                rem = j;
            }
        }
    }
}

} // namespace

namespace blas {

template <LinalgScalar T>
void trsm(
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    const usize tdim = (side == MatrixSide::Left) ? m : n;
    const usize odim = (side == MatrixSide::Left) ? n : m;
    const usize work = linalg_detail::gemm_work_units<T>(tdim, tdim, odim) / 2;
    const u32 max_t = (odim >= 24) ? as<u32>(odim / 12) : 1u;
    const u32 nt = (odim >= 24 && work >= 2400000) ? linalg_detail::effective_threads(work, 750000, max_t) : 1u;
    if (nt > 1u && alpha != T(0)) {
        const usize calign = (odim >= as<usize>(nt) * 24) ? 24 : 12;
        linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
            usize beg = 0;
            usize end = 0;
            linalg_detail::split_aligned_range(odim, tid, actual_nt, calign, beg, end);
            if (beg < end) {
                const usize cnt = end - beg;
                if (side == MatrixSide::Left) {
                    trsm_portable(side, uplo, trans, diag, m, cnt, alpha, a, lda, b + beg * ldb, ldb);
                } else {
                    trsm_portable(side, uplo, trans, diag, cnt, n, alpha, a, lda, b + beg, ldb);
                }
            }
        });
        return;
    }
    trsm_portable(side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
}

template <LinalgScalar T>
void trsm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        trsm(side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    } else {
        trsm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), trans, diag, n, m, alpha, a, lda, b, ldb);
    }
}

template <LinalgScalar T>
void trmm(
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    const usize tdim = (side == MatrixSide::Left) ? m : n;
    const usize odim = (side == MatrixSide::Left) ? n : m;
    const usize work = linalg_detail::gemm_work_units<T>(tdim, tdim, odim) / 2;
    const u32 max_t = (odim >= 24) ? as<u32>(odim / 12) : 1u;
    const u32 nt = (odim >= 24 && work >= 2400000) ? linalg_detail::effective_threads(work, 750000, max_t) : 1u;
    if (nt > 1u && alpha != T(0)) {
        const usize calign = (odim >= as<usize>(nt) * 24) ? 24 : 12;
        linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
            usize beg = 0;
            usize end = 0;
            linalg_detail::split_aligned_range(odim, tid, actual_nt, calign, beg, end);
            if (beg < end) {
                const usize cnt = end - beg;
                if (side == MatrixSide::Left) {
                    trmm_portable(side, uplo, trans_a, diag, m, cnt, alpha, a, lda, b + beg * ldb, ldb);
                } else {
                    trmm_portable(side, uplo, trans_a, diag, cnt, n, alpha, a, lda, b + beg, ldb);
                }
            }
        });
        return;
    }
    trmm_portable(side, uplo, trans_a, diag, m, n, alpha, a, lda, b, ldb);
}

template <LinalgScalar T>
void trmm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        trmm(side, uplo, trans_a, diag, m, n, alpha, a, lda, b, ldb);
    } else {
        trmm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), trans_a, diag, n, m, alpha, a, lda, b, ldb);
    }
}

template <LinalgScalar T>
void syrk(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    syrk_portable(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

template <LinalgScalar T>
void syrk(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        syrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    } else {
        const MatrixUplo fu = blas3_detail::flip_uplo(uplo);
        if (trans == MatrixTranspose::NoTrans) {
            syrk(fu, MatrixTranspose::Trans, n, k, alpha, a, lda, beta, c, ldc);
        } else if constexpr (RealScalar<T>) {
            syrk(fu, MatrixTranspose::NoTrans, n, k, alpha, a, lda, beta, c, ldc);
        } else if (trans == MatrixTranspose::Trans) {
            syrk(fu, MatrixTranspose::NoTrans, n, k, alpha, a, lda, beta, c, ldc);
        } else {
            gemmt(fu, MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, n, k, alpha, a, lda, a, lda, beta, c, ldc);
        }
    }
}

template <LinalgScalar T>
void herk(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    RealOf<T> alpha,
    const T* a,
    usize lda,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    herk_portable(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

template <LinalgScalar T>
void herk(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    RealOf<T> alpha,
    const T* a,
    usize lda,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        herk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    } else {
        const MatrixTranspose ft =
            (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        herk(blas3_detail::flip_uplo(uplo), ft, n, k, alpha, a, lda, beta, c, ldc);
    }
}

template <LinalgScalar T>
void syr2k(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    syr2k_portable(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void syr2k(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        syr2k(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        const MatrixTranspose ft =
            (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
        syr2k(blas3_detail::flip_uplo(uplo), ft, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void her2k(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    her2k_portable(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void her2k(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        her2k(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        const MatrixTranspose ft =
            (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        her2k(blas3_detail::flip_uplo(uplo), ft, n, k, conj_if_needed(alpha, ComplexScalar<T>), a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void symm(
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    symm_hemm_portable(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc, false);
}

template <LinalgScalar T>
void symm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        symm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        symm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), n, m, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void hemm(
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    symm_hemm_portable(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc, ComplexScalar<T>);
}

template <LinalgScalar T>
void hemm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        hemm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        hemm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), n, m, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void gemmt(
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    gemmt_portable(uplo, trans_a, trans_b, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void gemmt(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        gemmt(uplo, trans_a, trans_b, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        gemmt(blas3_detail::flip_uplo(uplo), trans_b, trans_a, n, k, alpha, b, ldb, a, lda, beta, c, ldc);
    }
}

template void trsm<f32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trsm<f64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trsm<c32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trsm<c64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void trsm<f32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trsm<f64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trsm<c32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trsm<c64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void trmm<f32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trmm<f64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trmm<c32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trmm<c64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void trmm<f32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trmm<f64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trmm<c32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trmm<c64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void syrk<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void syrk<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void syrk<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, c32, c32*, usize) noexcept;
template void syrk<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, c64, c64*, usize) noexcept;

template void syrk<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void syrk<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void syrk<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, c32, c32*, usize) noexcept;
template void syrk<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, c64, c64*, usize) noexcept;

template void herk<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void herk<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void herk<c32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const c32*, usize, f32, c32*, usize) noexcept;
template void herk<c64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const c64*, usize, f64, c64*, usize) noexcept;

template void herk<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void herk<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void herk<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const c32*, usize, f32, c32*, usize) noexcept;
template void herk<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const c64*, usize, f64, c64*, usize) noexcept;

template void syr2k<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void syr2k<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void syr2k<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void syr2k<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void syr2k<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void syr2k<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void syr2k<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void syr2k<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void her2k<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void her2k<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void her2k<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, f32, c32*, usize) noexcept;
template void her2k<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, f64, c64*, usize) noexcept;

template void her2k<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void her2k<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void her2k<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, f32, c32*, usize) noexcept;
template void her2k<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, f64, c64*, usize) noexcept;

template void symm<f32>(MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void symm<f64>(MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void symm<c32>(MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void symm<c64>(MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void symm<f32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void symm<f64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void symm<c32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void symm<c64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void hemm<f32>(MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void hemm<f64>(MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void hemm<c32>(MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void hemm<c64>(MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void hemm<f32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void hemm<f64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void hemm<c32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void hemm<c64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void gemmt<f32>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void gemmt<f64>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void gemmt<c32>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void gemmt<c64>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void gemmt<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void gemmt<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void gemmt<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void gemmt<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

} // namespace blas

} // namespace keel::linalg
