#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level Linear Solvers, Matrix Norms, LU, Cholesky, Bunch-Kaufman & Banded
// (Column-Major across f32, f64, c32, c64)
// ============================================================================

#define KEEL_LINALG_DECLARE_SOLVE_BLAS_API(T, R)                                                                       \
    [[nodiscard]] R matrix_norm(MatrixNorm norm, usize m, usize n, const T* A, usize lda,                              \
                                Allocator* alloc = nullptr);                                                           \
    [[nodiscard]] R sym_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* A, usize lda,                         \
                             Allocator* alloc = nullptr);                                                              \
    [[nodiscard]] R herm_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* A, usize lda,                        \
                              Allocator* alloc = nullptr);                                                             \
    [[nodiscard]] R tri_norm(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda,        \
                             Allocator* alloc = nullptr);                                                              \
                                                                                                                       \
    void row_permute(usize n, T* A, usize lda, usize k1, usize k2, const i32* piv, isize incx = 1) noexcept;           \
    [[nodiscard]] bool lu_factor(usize m, usize n, T* A, usize lda, i32* piv) noexcept;                                \
    [[nodiscard]] bool lu_factor_general(usize m, usize n, T* A, i32* piv) noexcept;                                   \
    [[nodiscard]] bool lu_factor_general(usize m, usize n, T* A, usize lda, i32* piv) noexcept;                        \
    [[nodiscard]] bool lu_solve(MatrixTranspose trans, usize n, usize nrhs, const T* LU, usize ldlu, const i32* piv,   \
                                T* B, usize ldb) noexcept;                                                             \
    [[nodiscard]] bool lu_solve(usize n, usize nrhs, const T* LU, usize ldlu, const i32* piv, T* B,                    \
                                usize ldb) noexcept;                                                                   \
    [[nodiscard]] bool lu_inv(usize n, T* LU, usize ldlu, const i32* piv, Allocator* alloc = nullptr);                 \
    [[nodiscard]] bool lu_rcond(MatrixNorm norm, usize n, const T* LU, usize ldlu, R anorm, R* rcond,                  \
                                Allocator* alloc = nullptr);                                                           \
    [[nodiscard]] isize equilibrate(usize m, usize n, const T* A, usize lda, R* r, R* c, R* rowcnd, R* colcnd,         \
                                    R* amax) noexcept;                                                                 \
    [[nodiscard]] bool la_solve(const T* A, usize m, usize n, const T* B, usize nrhs, T* X,                            \
                                Allocator* alloc = nullptr);                                                           \
    [[nodiscard]] bool matrix_inv(const T* A, usize n, T* A_inv, Allocator* alloc = nullptr);                          \
                                                                                                                       \
    [[nodiscard]] usize cholesky_factor(MatrixUplo uplo, usize n, T* A, usize lda) noexcept;                           \
    [[nodiscard]] usize cholesky_upper(const T* A, T* R_out, usize n) noexcept;                                        \
    [[nodiscard]] bool cholesky_solve(MatrixUplo uplo, usize n, usize nrhs, const T* L_or_U, usize lda, T* B,          \
                                      usize ldb) noexcept;                                                             \
    [[nodiscard]] bool cholesky_inv(MatrixUplo uplo, usize n, T* L_or_U, usize lda) noexcept;                          \
    [[nodiscard]] bool cholesky_rcond(MatrixUplo uplo, usize n, const T* L_or_U, usize lda, R anorm, R* rcond,         \
                                      Allocator* alloc = nullptr);                                                     \
    [[nodiscard]] usize cholesky_pivoted(MatrixUplo uplo, usize n, T* A, usize lda, i32* piv, usize* rank_out,         \
                                         R tol = as<R>(-1), Allocator* alloc = nullptr);                               \
                                                                                                                       \
    [[nodiscard]] usize ldl_factor(const T* A, usize n, T* L, R* D, Allocator* alloc = nullptr);                       \
    [[nodiscard]] usize ldl_bunch_kaufman(MatrixUplo uplo, usize n, T* A, usize lda, i32* ipiv,                        \
                                          Allocator* alloc = nullptr);                                                 \
    [[nodiscard]] bool ldl_bunch_kaufman_solve(MatrixUplo uplo, usize n, usize nrhs, const T* A, usize lda,            \
                                               const i32* ipiv, T* B, usize ldb) noexcept;                             \
    [[nodiscard]] bool ldl_bunch_kaufman_inv(MatrixUplo uplo, usize n, T* A, usize lda, const i32* ipiv,               \
                                             Allocator* alloc = nullptr);                                              \
    [[nodiscard]] usize sym_bunch_kaufman(MatrixUplo uplo, usize n, T* A, usize lda, i32* ipiv,                        \
                                          Allocator* alloc = nullptr);                                                 \
    [[nodiscard]] bool sym_bunch_kaufman_solve(MatrixUplo uplo, usize n, usize nrhs, const T* A, usize lda,            \
                                               const i32* ipiv, T* B, usize ldb) noexcept;                             \
    [[nodiscard]] bool sym_bunch_kaufman_inv(MatrixUplo uplo, usize n, T* A, usize lda, const i32* ipiv,               \
                                             Allocator* alloc = nullptr);                                              \
                                                                                                                       \
    [[nodiscard]] bool tri_solve(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize nrhs,         \
                                 const T* A, usize lda, T* B, usize ldb) noexcept;                                     \
    [[nodiscard]] bool tri_inv(MatrixUplo uplo, MatrixDiag diag, usize n, T* A, usize lda) noexcept;                   \
    [[nodiscard]] bool tri_rcond(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda,    \
                                 R* rcond, Allocator* alloc = nullptr);                                                \
                                                                                                                       \
    [[nodiscard]] bool tridiag_solve(usize n, usize nrhs, T* dl, T* d, T* du, T* B, usize ldb) noexcept;               \
    [[nodiscard]] bool spd_tridiag_solve(usize n, usize nrhs, R* d, T* e, T* B, usize ldb) noexcept;                   \
                                                                                                                       \
    [[nodiscard]] bool band_lu_factor(usize m, usize n, usize kl, usize ku, T* AB, usize ldab, i32* piv) noexcept;     \
    [[nodiscard]] bool band_lu_solve(MatrixTranspose trans, usize n, usize kl, usize ku, usize nrhs, const T* AB,      \
                                     usize ldab, const i32* piv, T* B, usize ldb) noexcept;                            \
    [[nodiscard]] bool band_lu_solve(usize n, usize kl, usize ku, usize nrhs, const T* AB, usize ldab, const i32* piv, \
                                     T* B, usize ldb) noexcept;                                                        \
    [[nodiscard]] usize band_cholesky_factor(MatrixUplo uplo, usize n, usize kd, T* AB, usize ldab) noexcept;          \
    [[nodiscard]] bool band_cholesky_solve(MatrixUplo uplo, usize n, usize kd, usize nrhs, const T* AB, usize ldab,    \
                                           T* B, usize ldb) noexcept;

KEEL_LINALG_DECLARE_SOLVE_BLAS_API(f32, f32)
KEEL_LINALG_DECLARE_SOLVE_BLAS_API(f64, f64)
KEEL_LINALG_DECLARE_SOLVE_BLAS_API(c32, f32)
KEEL_LINALG_DECLARE_SOLVE_BLAS_API(c64, f64)

#undef KEEL_LINALG_DECLARE_SOLVE_BLAS_API

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level Linear Solvers, Matrix Norms & Factorizations
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> matrix_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return RealOf<T>{0};
    return blas::matrix_norm(norm, a.rows(), a.cols(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> sym_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    return blas::sym_norm(norm, uplo, a.rows(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> herm_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    return blas::herm_norm(norm, uplo, a.rows(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> tri_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    return blas::tri_norm(norm, uplo, diag, a.rows(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error row_permute(
    ArrayRef<i32> piv,
    usize k1,
    usize k2,
    isize incx,
    MutMatRef<T> a
) noexcept {
    if (a.empty() || k2 > a.rows() || piv.size() < k2) return Error{ErrorCode::InvalidArgument};
    blas::row_permute(a.cols(), a.data(), a.rows(), k1, k2, piv.data(), incx);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error row_permute(ArrayRef<i32> piv, usize k1, usize k2, MutMatRef<T> a) noexcept {
    return row_permute(piv, k1, k2, isize{1}, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_factor(MutMatRef<T> a, MutArrayRef<i32> piv) noexcept {
    if (a.empty()) return Error::ok();
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (piv.size() < min_mn) return Error{ErrorCode::InvalidArgument};
    if (!blas::lu_factor(a.rows(), a.cols(), a.data(), a.rows(), piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_factor_general(MutMatRef<T> a, MutArrayRef<i32> piv) noexcept {
    if (a.empty()) return Error::ok();
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (piv.size() < min_mn) return Error{ErrorCode::InvalidArgument};
    if (!blas::lu_factor_general(a.rows(), a.cols(), a.data(), a.rows(), piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    MatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutMatRef<T> b
) noexcept {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (piv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!blas::lu_solve(trans, n, b.cols(), lu.data(), n, piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(MatRef<T> lu, ArrayRef<i32> piv, MutMatRef<T> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    MatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutArrayRef<T> b
) noexcept {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0) return Error::ok();
    if (piv.size() < n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (!blas::lu_solve(trans, n, 1, lu.data(), n, piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(MatRef<T> lu, ArrayRef<i32> piv, MutArrayRef<T> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_inv(ArrayRef<i32> piv, MutMatRef<T> lu, Allocator* alloc = nullptr) {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0) return Error::ok();
    if (piv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!blas::lu_inv(n, lu.data(), n, piv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> lu_rcond(
    MatRef<T> lu,
    RealOf<T> anorm,
    MatrixNorm norm = MatrixNorm::One,
    Allocator* alloc = nullptr
) {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!blas::lu_rcond(norm, lu.rows(), lu.data(), lu.rows(), anorm, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<EquilibrateInfo<RealOf<T>>> equilibrate(
    MatRef<T> a,
    MutArrayRef<RealOf<T>> r,
    MutArrayRef<RealOf<T>> c
) noexcept {
    using R = RealOf<T>;
    if (r.size() < a.rows() || c.size() < a.cols()) return Error{ErrorCode::InvalidArgument};
    EquilibrateInfo<R> info{};
    const isize code = blas::equilibrate(
        a.rows(),
        a.cols(),
        a.data(),
        a.rows(),
        r.data(),
        c.data(),
        &info.row_cond,
        &info.col_cond,
        &info.max_abs
    );
    if (code > 0) {
        info.zero_row = as<usize>(code - 1);
    } else if (code < 0) {
        info.zero_col = as<usize>(-code - 1);
    }
    return info;
}

/// Linear system / overdetermined least-squares solver `A * X = B`.
template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.empty() || x.empty()) return Error{ErrorCode::InvalidArgument};
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::la_solve(a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Single-RHS linear system solver `A * x = b`.
template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    MatRef<T> a,
    ArrayRef<T> b,
    MutArrayRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::la_solve(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Matrix inverse `A_inv = A^{-1}`.
template <LinalgScalar T>
[[nodiscard]] inline Error inv(MatRef<T> a, MutMatRef<T> a_inv, Allocator* alloc = nullptr) {
    if (a.rows() != a.cols() || a_inv.rows() != a.rows() || a_inv.cols() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (!blas::matrix_inv(a.data(), a.rows(), a_inv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// In-place matrix inverse `A <- A^{-1}`.
template <LinalgScalar T>
[[nodiscard]] inline Error inv(MutMatRef<T> a, Allocator* alloc = nullptr) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (!blas::matrix_inv(a.data(), a.rows(), a.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_factor(MatrixUplo uplo, MutMatRef<T> a) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (blas::cholesky_factor(uplo, a.rows(), a.data(), a.rows()) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_factor(MutMatRef<T> a) noexcept {
    return cholesky_factor(MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_upper(MatRef<T> a, MutMatRef<T> r_out) noexcept {
    if (a.rows() != a.cols() || r_out.rows() != a.rows() || r_out.cols() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (blas::cholesky_upper(a.data(), r_out.data(), a.rows()) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MatrixUplo uplo, MutMatRef<T> b) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = factor.rows();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!blas::cholesky_solve(uplo, n, b.cols(), factor.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MutMatRef<T> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MatrixUplo uplo, MutArrayRef<T> b) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = factor.rows();
    if (n == 0) return Error::ok();
    if (b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (!blas::cholesky_solve(uplo, n, 1, factor.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MutArrayRef<T> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_inv(MatrixUplo uplo, MutMatRef<T> factor) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    if (factor.empty()) return Error::ok();
    if (!blas::cholesky_inv(uplo, factor.rows(), factor.data(), factor.rows())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_inv(MutMatRef<T> factor) noexcept {
    return cholesky_inv(MatrixUplo::Lower, factor);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> cholesky_rcond(
    MatRef<T> factor,
    RealOf<T> anorm,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!blas::cholesky_rcond(uplo, factor.rows(), factor.data(), factor.rows(), anorm, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

/// Pivoted Cholesky factorization `P^T * A * P = U^H * U` or `L * L^H`; returns numerical rank.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> cholesky_pivoted(
    MatrixUplo uplo,
    RealOf<T> tol,
    MutMatRef<T> a,
    MutArrayRef<i32> piv,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols() || piv.size() < a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return usize{0};
    usize rank = 0;
    (void)blas::cholesky_pivoted(uplo, a.rows(), a.data(), a.rows(), piv.data(), &rank, tol, alloc);
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> cholesky_pivoted(
    MutMatRef<T> a,
    MutArrayRef<i32> piv,
    Allocator* alloc = nullptr
) {
    return cholesky_pivoted(MatrixUplo::Upper, as<RealOf<T>>(-1), a, piv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_factor(
    MatRef<T> a,
    MutMatRef<T> l_out,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || l_out.rows() != n || l_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (blas::ldl_factor(a.data(), n, l_out.data(), d_out.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Bunch-Kaufman factorization with 0-based `ipiv` (`ipiv[k] >= 0` for 1x1 pivot `kp = ipiv[k]`,
/// `ipiv[k] < 0` for 2x2 pivot `kp = ~ipiv[k]`).
template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman(
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (blas::ldl_bunch_kaufman(uplo, n, a.data(), n, ipiv.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman(
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    return ldl_bunch_kaufman(MatrixUplo::Lower, a, ipiv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (!blas::ldl_bunch_kaufman_solve(uplo, n, b.cols(), a.data(), n, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(MatRef<T> a, ArrayRef<i32> ipiv, MutMatRef<T> b) noexcept {
    return ldl_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_inv(
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!blas::ldl_bunch_kaufman_inv(uplo, n, a.data(), n, ipiv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_inv(ArrayRef<i32> ipiv, MutMatRef<T> a, Allocator* alloc = nullptr) {
    return ldl_bunch_kaufman_inv(ipiv, MatrixUplo::Lower, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman(
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (blas::sym_bunch_kaufman(uplo, n, a.data(), n, ipiv.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman(
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    return sym_bunch_kaufman(MatrixUplo::Lower, a, ipiv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (!blas::sym_bunch_kaufman_solve(uplo, n, b.cols(), a.data(), n, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(MatRef<T> a, ArrayRef<i32> ipiv, MutMatRef<T> b) noexcept {
    return sym_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_inv(
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!blas::sym_bunch_kaufman_inv(uplo, n, a.data(), n, ipiv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_inv(ArrayRef<i32> ipiv, MutMatRef<T> a, Allocator* alloc = nullptr) {
    return sym_bunch_kaufman_inv(ipiv, MatrixUplo::Lower, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutMatRef<T> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (!blas::tri_solve(uplo, trans, diag, n, b.cols(), a.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(MatRef<T> a, MutMatRef<T> b) noexcept {
    return tri_solve(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_inv(MatrixUplo uplo, MatrixDiag diag, MutMatRef<T> a) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (!blas::tri_inv(uplo, diag, a.rows(), a.data(), a.rows())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_inv(MutMatRef<T> a) noexcept {
    return tri_inv(MatrixUplo::Upper, MatrixDiag::NonUnit, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> tri_rcond(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::One,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!blas::tri_rcond(norm, uplo, diag, a.rows(), a.data(), a.rows(), &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_solve(
    MutArrayRef<T> dl,
    MutArrayRef<T> d,
    MutArrayRef<T> du,
    MutMatRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (b.rows() != n || dl.size() < (n - 1) || du.size() < (n - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::tridiag_solve(n, b.cols(), dl.data(), d.data(), du.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_solve(
    MutArrayRef<T> dl,
    MutArrayRef<T> d,
    MutArrayRef<T> du,
    MutArrayRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0) return Error::ok();
    if (b.size() != n || dl.size() < (n - 1) || du.size() < (n - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::tridiag_solve(n, 1, dl.data(), d.data(), du.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error spd_tridiag_solve(
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<T> e,
    MutMatRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (b.rows() != n || e.size() < (n - 1)) return Error{ErrorCode::InvalidArgument};
    if (!blas::spd_tridiag_solve(n, b.cols(), d.data(), e.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error spd_tridiag_solve(
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<T> e,
    MutArrayRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0) return Error::ok();
    if (b.size() != n || e.size() < (n - 1)) return Error{ErrorCode::InvalidArgument};
    if (!blas::spd_tridiag_solve(n, 1, d.data(), e.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_factor(
    usize m,
    usize kl,
    usize ku,
    MutMatRef<T> ab,
    MutArrayRef<i32> piv
) noexcept {
    const usize n = ab.cols();
    const usize min_mn = (m < n) ? m : n;
    if (m == 0 || n == 0) return Error::ok();
    if (ab.rows() < (2 * kl + ku + 1) || piv.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::band_lu_factor(m, n, kl, ku, ab.data(), ab.rows(), piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_solve(
    MatRef<T> ab,
    usize kl,
    usize ku,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutMatRef<T> b
) noexcept {
    const usize n = ab.cols();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (ab.rows() < (2 * kl + ku + 1) || piv.size() < n || b.rows() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::band_lu_solve(trans, n, kl, ku, b.cols(), ab.data(), ab.rows(), piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_solve(
    MatRef<T> ab,
    usize kl,
    usize ku,
    ArrayRef<i32> piv,
    MutMatRef<T> b
) noexcept {
    return band_lu_solve(ab, kl, ku, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_factor(
    usize kd,
    MatrixUplo uplo,
    MutMatRef<T> ab
) noexcept {
    const usize n = ab.cols();
    if (n == 0) return Error::ok();
    if (ab.rows() < (kd + 1)) return Error{ErrorCode::InvalidArgument};
    if (blas::band_cholesky_factor(uplo, n, kd, ab.data(), ab.rows()) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_factor(usize kd, MutMatRef<T> ab) noexcept {
    return band_cholesky_factor(kd, MatrixUplo::Upper, ab);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(
    MatRef<T> ab,
    usize kd,
    MatrixUplo uplo,
    MutMatRef<T> b
) noexcept {
    const usize n = ab.cols();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (ab.rows() < (kd + 1) || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!blas::band_cholesky_solve(uplo, n, kd, b.cols(), ab.data(), ab.rows(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(MatRef<T> ab, usize kd, MutMatRef<T> b) noexcept {
    return band_cholesky_solve(ab, kd, MatrixUplo::Upper, b);
}

} // namespace keel::linalg
