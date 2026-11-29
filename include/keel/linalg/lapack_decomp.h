#pragma once

#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Orthogonal Decompositions (QR/LQ/QL/RQ/RZ), QRCP, Linear Least Squares,
// SVD, Factorization Updates, NNLS, RREF, and GSVD (Column-Major)
// ============================================================================

#define KEEL_LINALG_DECLARE_DECOMP_API(T, R)                                                                           \
    void householder_gen(usize n, T& alpha, T* x, isize incx, T& tau) noexcept;                                        \
                                                                                                                       \
    void qr_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr) noexcept;                    \
    void qr_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr) noexcept;   \
    void qr_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr) noexcept;                              \
                                                                                                                       \
    void lq_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr) noexcept;                    \
    void lq_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr) noexcept;   \
    void lq_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr) noexcept;                              \
                                                                                                                       \
    void ql_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr) noexcept;                    \
    void ql_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr) noexcept;   \
    void ql_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr) noexcept;                              \
                                                                                                                       \
    void rq_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr) noexcept;                    \
    void rq_generate(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc = nullptr) noexcept;   \
    void rq_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,         \
                     const T* tau, T* C, usize ldc, Allocator* alloc = nullptr) noexcept;                              \
                                                                                                                       \
    void rz_factor(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc = nullptr) noexcept;                    \
    void rz_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, usize l, const T* A,           \
                     usize lda, const T* tau, T* C, usize ldc, Allocator* alloc = nullptr) noexcept;                   \
                                                                                                                       \
    void qr_householder(const T* A, usize m, usize n, T* Q, T* R_out, Allocator* alloc = nullptr) noexcept;            \
    void qr_pivoted_factor(usize m, usize n, T* A, usize lda, usize* perm, T* tau,                                     \
                           Allocator* alloc = nullptr) noexcept;                                                       \
    void qr_pivoted(const T* A, usize m, usize n, T* Q, T* R_out, usize* perm,                                         \
                    Allocator* alloc = nullptr) noexcept;                                                              \
                                                                                                                       \
    [[nodiscard]] bool lstsq(MatrixTranspose trans, usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb,    \
                             Allocator* alloc = nullptr) noexcept;                                                     \
    [[nodiscard]] bool lstsq(const T* A, usize m, usize n, const T* B, usize nrhs, T* X,                               \
                             Allocator* alloc = nullptr) noexcept;                                                     \
    [[nodiscard]] bool lstsq_pivoted(usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb, R rcond,          \
                                     usize* rank_out, Allocator* alloc = nullptr) noexcept;                            \
    [[nodiscard]] bool lstsq_pivoted(const T* A, usize m, usize n, const T* B, usize nrhs, T* X,                       \
                                     R rcond = as<R>(-1), usize* rank_out = nullptr,                                   \
                                     Allocator* alloc = nullptr) noexcept;                                             \
    [[nodiscard]] bool lstsq_svd(usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb, R rcond,              \
                                 R* singular_values, usize* rank_out, Allocator* alloc = nullptr) noexcept;            \
    [[nodiscard]] bool lstsq_svd(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, R rcond = as<R>(-1),      \
                                 usize* rank_out = nullptr, R* singular_values = nullptr,                              \
                                 Allocator* alloc = nullptr) noexcept;                                                 \
                                                                                                                       \
    void svd_jacobi_inplace(T* A, usize m, usize n, T* V, R* S, Allocator* alloc = nullptr) noexcept;                  \
    void svd_full(const T* A, usize m, usize n, T* U, R* S, T* V, Allocator* alloc = nullptr) noexcept;                \
                                                                                                                       \
    void qr_update(T* Q, T* R_mat, usize m, usize n, const T* u, const T* v, Allocator* alloc = nullptr) noexcept;     \
    void qr_insert_col(const T* Q_in, const T* R_in, usize m, usize n, usize col, const T* x, T* Q_out, T* R_out,      \
                       Allocator* alloc = nullptr) noexcept;                                                           \
    void qr_delete_col(const T* Q_in, const T* R_in, usize m, usize n, usize col, T* Q_out, T* R_out) noexcept;        \
    void qr_insert_row(const T* Q_in, const T* R_in, usize m, usize n, usize row, const T* x, T* Q_out,                \
                       T* R_out) noexcept;                                                                             \
    void qr_delete_row(const T* Q_in, const T* R_in, usize m, usize n, usize row, T* Q_out, T* R_out,                  \
                       Allocator* alloc = nullptr) noexcept;                                                           \
    [[nodiscard]] bool cholesky_update(T* R_mat, usize n, const T* x, bool downdate,                                   \
                                       Allocator* alloc = nullptr) noexcept;                                           \
                                                                                                                       \
    usize rref(T* A, usize m, usize n, R tol = as<R>(-1), usize* pivot_cols = nullptr) noexcept;

KEEL_LINALG_DECLARE_DECOMP_API(f32, f32)
KEEL_LINALG_DECLARE_DECOMP_API(f64, f64)
KEEL_LINALG_DECLARE_DECOMP_API(c32, f32)
KEEL_LINALG_DECLARE_DECOMP_API(c64, f64)

#undef KEEL_LINALG_DECLARE_DECOMP_API

/// Lawson-Hanson active-set non-negative least squares: min_{x >= 0} ||C * x - d||_2^2.
///   C        : m x n column-major
///   d        : length m
///   x        : length n (output)
///   residual : optional length m output receiving d - C * x
NnlsStats lsqnonneg(const f64* C, usize m, usize n, const f64* d, f64* x, f64* residual = nullptr,
                    Allocator* alloc = nullptr) noexcept;

/// Generalized singular values of (A, B) where A is m x n, B is p x n (m + p >= n) (f64).
/// Writes min(m, n) values sorted ascending into `sigmas` (Inf where s_i == 0).
void gsvd_values(const f64* A, usize m, const f64* B, usize p, usize n, f64* sigmas,
                 Allocator* alloc = nullptr) noexcept;

/// Generalized singular values of (A, B) (c64).
void gsvd_values(const c64* A, usize m, const c64* B, usize p, usize n, f64* sigmas,
                 Allocator* alloc = nullptr) noexcept;

/// Generalized SVD of (A, B) where A is m x n, B is p x n (m + p >= n) (f64):
///   A = U * C * X^T,  B = V * S * X^T
///   U : m x m, V : p x n, X : n x n, C : m x n (diagonal), S : p x n (diagonal).
void gsvd_full(const f64* A, usize m, const f64* B, usize p, usize n, f64* U, f64* V, f64* X, f64* C, f64* S,
               Allocator* alloc = nullptr) noexcept;

/// Generalized SVD of (A, B) (c64): A = U * C * X^H, B = V * S * X^H.
void gsvd_full(const c64* A, usize m, const c64* B, usize p, usize n, c64* U, c64* V, c64* X, f64* C, f64* S,
               Allocator* alloc = nullptr) noexcept;

} // namespace keel::linalg
