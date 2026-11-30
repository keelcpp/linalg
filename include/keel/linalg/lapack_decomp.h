#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level Orthogonal Decompositions (QR/LQ/QL/RQ/RZ), QRCP, Least Squares,
// SVD, Factorization Updates, NNLS, RREF, and GSVD (Column-Major)
// ============================================================================

#define KEEL_LINALG_DECLARE_DECOMP_BLAS_API(T, R)                                                                      \
    void householder_gen(usize n, T& alpha, T* x, isize incx, T& tau) noexcept;                                        \
                                                                                                                       \
    void qr_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr);                             \
    void qr_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr);            \
    void qr_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr);                                       \
                                                                                                                       \
    void lq_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr);                             \
    void lq_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr);            \
    void lq_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr);                                       \
                                                                                                                       \
    void ql_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr);                             \
    void ql_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr);            \
    void ql_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr);                                       \
                                                                                                                       \
    void rq_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr);                             \
    void rq_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr);            \
    void rq_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr);                                       \
                                                                                                                       \
    void rz_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr);                             \
    void rz_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, usize l, const T* A,           \
                     usize lda, const T* tau, T* C, usize ldc, Allocator* alloc = nullptr);                            \
                                                                                                                       \
    void qr_householder(const T* A, usize m, usize n, T* Q, T* R_out, Allocator* alloc = nullptr);                     \
    void qr_pivoted_factor(usize m, usize n, T* A, usize lda, usize* perm, T* tau, Allocator* alloc = nullptr);        \
    void qr_pivoted(const T* A, usize m, usize n, T* Q, T* R_out, usize* perm, Allocator* alloc = nullptr);            \
                                                                                                                       \
    [[nodiscard]] bool lstsq(MatrixTranspose trans, usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb,    \
                             Allocator* alloc = nullptr);                                                              \
    [[nodiscard]] bool lstsq(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, Allocator* alloc = nullptr);  \
    [[nodiscard]] bool lstsq_pivoted(usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb, R rcond,          \
                                     usize* rank_out, Allocator* alloc = nullptr);                                     \
    [[nodiscard]] bool lstsq_pivoted(const T* A, usize m, usize n, const T* B, usize nrhs, T* X,                       \
                                     R rcond = as<R>(-1), usize* rank_out = nullptr, Allocator* alloc = nullptr);      \
    [[nodiscard]] bool lstsq_svd(usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb, R rcond,              \
                                 R* singular_values, usize* rank_out, Allocator* alloc = nullptr);                     \
    [[nodiscard]] bool lstsq_svd(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, R rcond = as<R>(-1),      \
                                 usize* rank_out = nullptr, R* singular_values = nullptr, Allocator* alloc = nullptr); \
                                                                                                                       \
    void bidiag_factor(usize m, usize n, T* A, usize lda, R* d, R* e, T* tauq, T* taup, Allocator* alloc = nullptr);   \
    [[nodiscard]] bool svd(SvdJob job, usize m, usize n, T* A, usize lda, R* S, T* U, usize ldu, T* V, usize ldv,      \
                           Allocator* alloc = nullptr);                                                                \
    [[nodiscard]] bool svd(SvdJob job, const T* A, usize m, usize n, T* U, R* S, T* V, Allocator* alloc = nullptr);    \
    void svd_jacobi_inplace(T* A, usize m, usize n, T* V, R* S, Allocator* alloc = nullptr);                           \
    void svd_full(const T* A, usize m, usize n, T* U, R* S, T* V, Allocator* alloc = nullptr);                         \
                                                                                                                       \
    [[nodiscard]] bool gsvd_values(const T* A, usize m, const T* B, usize p, usize n, R* sigmas,                       \
                                   Allocator* alloc = nullptr);                                                        \
    [[nodiscard]] bool gsvd_full(const T* A, usize m, const T* B, usize p, usize n, T* U, T* V, T* X, R* C, R* S,      \
                                 Allocator* alloc = nullptr);                                                          \
                                                                                                                       \
    void qr_update(T* Q, T* R_mat, usize m, usize n, const T* u, const T* v, Allocator* alloc = nullptr);              \
    void qr_insert_col(const T* Q_in, const T* R_in, usize m, usize n, usize col, const T* x, T* Q_out, T* R_out,      \
                       Allocator* alloc = nullptr);                                                                    \
    void qr_delete_col(const T* Q_in, const T* R_in, usize m, usize n, usize col, T* Q_out, T* R_out) noexcept;        \
    void qr_insert_row(const T* Q_in, const T* R_in, usize m, usize n, usize row, const T* x, T* Q_out,                \
                       T* R_out) noexcept;                                                                             \
    void qr_delete_row(const T* Q_in, const T* R_in, usize m, usize n, usize row, T* Q_out, T* R_out,                  \
                       Allocator* alloc = nullptr);                                                                    \
    [[nodiscard]] bool cholesky_update(T* R_mat, usize n, const T* x, bool downdate, Allocator* alloc = nullptr);      \
                                                                                                                       \
    [[nodiscard]] usize rref(T* A, usize m, usize n, R tol = as<R>(-1), usize* pivot_cols = nullptr) noexcept;

KEEL_LINALG_DECLARE_DECOMP_BLAS_API(f32, f32)
KEEL_LINALG_DECLARE_DECOMP_BLAS_API(f64, f64)
KEEL_LINALG_DECLARE_DECOMP_BLAS_API(c32, f32)
KEEL_LINALG_DECLARE_DECOMP_BLAS_API(c64, f64)

#undef KEEL_LINALG_DECLARE_DECOMP_BLAS_API

[[nodiscard]] NnlsStats lsqnonneg(
    const f32* C,
    usize m,
    usize n,
    const f32* d,
    f32* x,
    f32* residual = nullptr,
    Allocator* alloc = nullptr
);

[[nodiscard]] NnlsStats lsqnonneg(
    const f64* C,
    usize m,
    usize n,
    const f64* d,
    f64* x,
    f64* residual = nullptr,
    Allocator* alloc = nullptr
);

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level Orthogonal Decompositions, Least Squares & SVD
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline HouseholderReflector<T> householder_gen(T alpha, MutArrayRef<T> x) noexcept {
    HouseholderReflector<T> out{alpha, T{}};
    blas::householder_gen(x.size() + 1, out.beta, x.data(), 1, out.tau);
    return out;
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_factor(MutMatRef<T> a, MutArrayRef<T> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    blas::qr_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_generate(
    ArrayRef<T> tau,
    usize k,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    if (k > a.cols() || a.cols() > a.rows() || tau.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qr_generate(a.rows(), a.cols(), k, a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_multiply(
    MatRef<T> a,
    ArrayRef<T> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<T> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (a.rows() != q_dim || a.cols() < k || k > q_dim) return Error{ErrorCode::InvalidArgument};
    blas::qr_multiply(side, trans, c.rows(), c.cols(), k, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_factor(MutMatRef<T> a, MutArrayRef<T> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    blas::lq_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_generate(
    ArrayRef<T> tau,
    usize k,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    if (k > a.rows() || a.rows() > a.cols() || tau.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::lq_generate(a.rows(), a.cols(), k, a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_multiply(
    MatRef<T> a,
    ArrayRef<T> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<T> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (a.cols() != q_dim || a.rows() < k || k > q_dim) return Error{ErrorCode::InvalidArgument};
    blas::lq_multiply(side, trans, c.rows(), c.cols(), k, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_factor(MutMatRef<T> a, MutArrayRef<T> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    blas::ql_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_factor(MutMatRef<T> a, MutArrayRef<T> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    blas::rq_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_factor(MutMatRef<T> a, MutArrayRef<T> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    if (a.rows() > a.cols() || tau.size() < a.rows()) return Error{ErrorCode::InvalidArgument};
    blas::rz_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

/// Full Householder QR decomposition `A = Q * R` (`Q` is `m x m`, `R` is `m x n`).
template <LinalgScalar T>
[[nodiscard]] inline Error qr_householder(
    MatRef<T> a,
    MutMatRef<T> q_out,
    MutMatRef<T> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (r_out.rows() != m || r_out.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (!q_out.empty() && (q_out.rows() != m || q_out.cols() != m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    blas::qr_householder(a.data(), m, n, q_out.empty() ? nullptr : q_out.data(), r_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_pivoted_factor(
    MutMatRef<T> a,
    MutArrayRef<usize> perm,
    MutArrayRef<T> tau,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (perm.size() < a.cols() || tau.size() < k) return Error{ErrorCode::InvalidArgument};
    blas::qr_pivoted_factor(a.rows(), a.cols(), a.data(), a.rows(), perm.data(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_pivoted(
    MatRef<T> a,
    MutMatRef<T> q_out,
    MutMatRef<T> r_out,
    MutArrayRef<usize> perm,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (q_out.rows() != m || q_out.cols() != m || r_out.rows() != m || r_out.cols() != n || perm.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    blas::qr_pivoted(a.data(), m, n, q_out.data(), r_out.data(), perm.data(), alloc);
    return Error::ok();
}

/// Linear least-squares solver `min_X ||A * X - B||_F`.
template <LinalgScalar T>
[[nodiscard]] inline Error lstsq(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.empty() || x.empty()) return Error{ErrorCode::InvalidArgument};
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::lstsq(a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lstsq(
    MatRef<T> a,
    ArrayRef<T> b,
    MutArrayRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::lstsq(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Rank-revealing QRCP least-squares solver; returns effective numerical rank.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    MatRef<T> b,
    RealOf<T> rcond,
    MutMatRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.empty() || x.empty()) return Error{ErrorCode::InvalidArgument};
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize rank = 0;
    if (!blas::lstsq_pivoted(a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), rcond, &rank, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> x,
    Allocator* alloc = nullptr
) {
    return lstsq_pivoted(a, b, as<RealOf<T>>(-1), x, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    ArrayRef<T> b,
    RealOf<T> rcond,
    MutArrayRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize rank = 0;
    if (!blas::lstsq_pivoted(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), rcond, &rank, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    ArrayRef<T> b,
    MutArrayRef<T> x,
    Allocator* alloc = nullptr
) {
    return lstsq_pivoted(a, b, as<RealOf<T>>(-1), x, alloc);
}

/// Minimum-norm SVD least-squares solver; returns effective numerical rank.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    MatRef<T> b,
    RealOf<T> rcond,
    MutMatRef<T> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.empty() || x.empty()) return Error{ErrorCode::InvalidArgument};
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!singular_values.empty() && singular_values.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize rank = 0;
    RealOf<T>* s_ptr = singular_values.empty() ? nullptr : singular_values.data();
    if (!blas::lstsq_svd(a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), rcond, &rank, s_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    return lstsq_svd(a, b, as<RealOf<T>>(-1), x, singular_values, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    ArrayRef<T> b,
    RealOf<T> rcond,
    MutArrayRef<T> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (!singular_values.empty() && singular_values.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize rank = 0;
    RealOf<T>* s_ptr = singular_values.empty() ? nullptr : singular_values.data();
    if (!blas::lstsq_svd(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), rcond, &rank, s_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    ArrayRef<T> b,
    MutArrayRef<T> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    return lstsq_svd(a, b, as<RealOf<T>>(-1), x, singular_values, alloc);
}

/// Singular Value Decomposition `A = U * diag(S) * V^H` (columns of `V` are right singular vectors).
template <LinalgScalar T>
[[nodiscard]] inline Error svd(
    MatRef<T> a,
    SvdJob job,
    MutMatRef<T> u_out,
    MutArrayRef<RealOf<T>> s_out,
    MutMatRef<T> v_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize k = (m < n) ? m : n;
    if (s_out.size() < k) return Error{ErrorCode::InvalidArgument};
    if (job == SvdJob::All) {
        if (u_out.rows() != m || u_out.cols() != m || v_out.rows() != n || v_out.cols() != n) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else if (job == SvdJob::Thin) {
        if (u_out.rows() != m || u_out.cols() != k || v_out.rows() != n || v_out.cols() != k) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    T* u_ptr = (job == SvdJob::None) ? nullptr : u_out.data();
    T* v_ptr = (job == SvdJob::None) ? nullptr : v_out.data();
    if (!blas::svd(job, a.data(), m, n, u_ptr, s_out.data(), v_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// Singular values only (`SvdJob::None`).
template <LinalgScalar T>
[[nodiscard]] inline Error svd_values(
    MatRef<T> a,
    MutArrayRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (s_out.size() < k) return Error{ErrorCode::InvalidArgument};
    if (!blas::svd(SvdJob::None, a.data(), a.rows(), a.cols(), nullptr, s_out.data(), nullptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// Full Singular Value Decomposition `A = U * diag(S) * V^H` (`U` is `m x m`, `V` is `n x n`).
template <LinalgScalar T>
[[nodiscard]] inline Error svd_full(
    MatRef<T> a,
    MutMatRef<T> u_out,
    MutArrayRef<RealOf<T>> s_out,
    MutMatRef<T> v_out,
    Allocator* alloc = nullptr
) {
    return svd(a, SvdJob::All, u_out, s_out, v_out, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error svd_jacobi_inplace(
    MutMatRef<T> a,
    MutMatRef<T> v_out,
    MutArrayRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize k = (m < n) ? m : n;
    if (v_out.rows() != n || v_out.cols() != n || s_out.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::svd_jacobi_inplace(a.data(), m, n, v_out.data(), s_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gsvd_values(
    MatRef<T> a,
    MatRef<T> b,
    MutArrayRef<RealOf<T>> sigmas,
    Allocator* alloc = nullptr
) {
    if (a.cols() != b.cols()) return Error{ErrorCode::InvalidArgument};
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (sigmas.size() < k) return Error{ErrorCode::InvalidArgument};
    if (!blas::gsvd_values(a.data(), a.rows(), b.data(), b.rows(), a.cols(), sigmas.data(), alloc)) {
        return Error{ErrorCode::NoConvergence};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gsvd_full(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> u_out,
    MutMatRef<T> v_out,
    MutMatRef<T> x_out,
    MutMatRef<RealOf<T>> c_out,
    MutMatRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize p = b.rows();
    const usize n = a.cols();
    if (b.cols() != n || u_out.rows() != m || u_out.cols() != m || v_out.rows() != p || v_out.cols() != n ||
        x_out.rows() != n || x_out.cols() != n || c_out.rows() != m || c_out.cols() != n || s_out.rows() != p ||
        s_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::gsvd_full(
            a.data(),
            m,
            b.data(),
            p,
            n,
            u_out.data(),
            v_out.data(),
            x_out.data(),
            c_out.data(),
            s_out.data(),
            alloc)) {
        return Error{ErrorCode::NoConvergence};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_update(
    ArrayRef<T> u,
    ArrayRef<T> v,
    MutMatRef<T> q,
    MutMatRef<T> r_mat,
    Allocator* alloc = nullptr
) {
    const usize m = r_mat.rows();
    const usize n = r_mat.cols();
    if (q.rows() != m || q.cols() != m || u.size() != m || v.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qr_update(q.data(), r_mat.data(), m, n, u.data(), v.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_insert_col(
    MatRef<T> q_in,
    MatRef<T> r_in,
    usize col,
    ArrayRef<T> x,
    MutMatRef<T> q_out,
    MutMatRef<T> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (col > n || q_in.rows() != m || q_in.cols() != m || x.size() != m || q_out.rows() != m ||
        q_out.cols() != m || r_out.rows() != m || r_out.cols() != (n + 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qr_insert_col(q_in.data(), r_in.data(), m, n, col, x.data(), q_out.data(), r_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_delete_col(
    MatRef<T> q_in,
    MatRef<T> r_in,
    usize col,
    MutMatRef<T> q_out,
    MutMatRef<T> r_out
) noexcept {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (n == 0 || col >= n || q_in.rows() != m || q_in.cols() != m || q_out.rows() != m || q_out.cols() != m ||
        r_out.rows() != m || r_out.cols() != (n - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qr_delete_col(q_in.data(), r_in.data(), m, n, col, q_out.data(), r_out.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_insert_row(
    MatRef<T> q_in,
    MatRef<T> r_in,
    usize row,
    ArrayRef<T> x,
    MutMatRef<T> q_out,
    MutMatRef<T> r_out
) noexcept {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (row > m || q_in.rows() != m || q_in.cols() != m || x.size() != n || q_out.rows() != (m + 1) ||
        q_out.cols() != (m + 1) || r_out.rows() != (m + 1) || r_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qr_insert_row(q_in.data(), r_in.data(), m, n, row, x.data(), q_out.data(), r_out.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_delete_row(
    MatRef<T> q_in,
    MatRef<T> r_in,
    usize row,
    MutMatRef<T> q_out,
    MutMatRef<T> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (m == 0 || row >= m || q_in.rows() != m || q_in.cols() != m || q_out.rows() != (m - 1) ||
        q_out.cols() != (m - 1) || r_out.rows() != (m - 1) || r_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qr_delete_row(q_in.data(), r_in.data(), m, n, row, q_out.data(), r_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_update(
    ArrayRef<T> x,
    bool downdate,
    MutMatRef<T> r_mat,
    Allocator* alloc = nullptr
) {
    const usize n = r_mat.rows();
    if (r_mat.cols() != n || x.size() != n) return Error{ErrorCode::InvalidArgument};
    if (!blas::cholesky_update(r_mat.data(), n, x.data(), downdate, alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Reduced row echelon form in place; returns rank and optionally fills 0-based `pivot_cols`.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> rref(
    MutMatRef<T> a,
    RealOf<T> tol = as<RealOf<T>>(-1),
    MutArrayRef<usize> pivot_cols = {}
) noexcept {
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (!pivot_cols.empty() && pivot_cols.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize* piv_ptr = pivot_cols.empty() ? nullptr : pivot_cols.data();
    return blas::rref(a.data(), a.rows(), a.cols(), tol, piv_ptr);
}

/// Lawson-Hanson non-negative least squares `min_{x >= 0} ||C * x - d||_2^2`.
template <RealScalar R>
[[nodiscard]] inline Result<NnlsStats> lsqnonneg(
    MatRef<R> c,
    ArrayRef<R> d,
    MutArrayRef<R> x,
    MutArrayRef<R> residual = {},
    Allocator* alloc = nullptr
) {
    if (d.size() != c.rows() || x.size() != c.cols()) return Error{ErrorCode::InvalidArgument};
    if (!residual.empty() && residual.size() < c.rows()) return Error{ErrorCode::InvalidArgument};
    R* res_ptr = residual.empty() ? nullptr : residual.data();
    return blas::lsqnonneg(c.data(), c.rows(), c.cols(), d.data(), x.data(), res_ptr, alloc);
}

} // namespace keel::linalg
