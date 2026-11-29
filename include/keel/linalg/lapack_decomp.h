#pragma once

#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// QR, SVD, Factorization Updates, NNLS, RREF, and GSVD (Column-Major)
// ============================================================================

/// Full Householder QR factorization A = Q * R (f64).
///   A : m x n column-major
///   Q : m x m column-major (orthogonal)
///   R : m x n column-major (upper triangular)
void qr_householder(const f64* A, usize m, usize n, f64* Q, f64* R, Allocator* alloc = nullptr) noexcept;

/// Full Householder QR factorization A = Q * R (c64).
void qr_householder(const c64* A, usize m, usize n, c64* Q, c64* R, Allocator* alloc = nullptr) noexcept;

/// Column-pivoted Householder QR factorization A * P = Q * R (f64).
///   perm : n elements receiving 0-based column permutation indices.
void qr_pivoted(const f64* A, usize m, usize n, f64* Q, f64* R, usize* perm, Allocator* alloc = nullptr) noexcept;

/// Column-pivoted Householder QR factorization A * P = Q * R (c64).
void qr_pivoted(const c64* A, usize m, usize n, c64* Q, c64* R, usize* perm, Allocator* alloc = nullptr) noexcept;

/// One-sided Jacobi thin SVD for m >= n (f64): A = U * diag(S) * V^T.
/// On input `A` is m x n column-major; on output `A` is overwritten with U (m x n),
/// `V` (n x n column-major) holds right singular vectors, and `S` (n) holds non-negative
/// singular values in descending order.
void svd_jacobi_inplace(f64* A, usize m, usize n, f64* V, f64* S, Allocator* alloc = nullptr) noexcept;

/// One-sided Jacobi thin SVD for m >= n (c64): A = U * diag(S) * V^H.
void svd_jacobi_inplace(c64* A, usize m, usize n, c64* V, f64* S, Allocator* alloc = nullptr) noexcept;

/// Full SVD for arbitrary m x n matrix (f64): A = U * diag(S) * V^T.
///   A : m x n column-major (unmodified)
///   U : m x m column-major (orthogonal)
///   S : min(m, n) descending non-negative singular values
///   V : n x n column-major (orthogonal)
void svd_full(const f64* A, usize m, usize n, f64* U, f64* S, f64* V, Allocator* alloc = nullptr) noexcept;

/// Full SVD for arbitrary m x n matrix (c64): A = U * diag(S) * V^H.
void svd_full(const c64* A, usize m, usize n, c64* U, f64* S, c64* V, Allocator* alloc = nullptr) noexcept;

/// Rank-1 QR update (Daniel-Gragg-Kaufman-Stewart): given A = Q * R
/// (Q is m x m, R is m x n), updates (Q, R) in place so Q_new * R_new = Q * R + u * v^T.
void qr_update(f64* Q, f64* R, usize m, usize n, const f64* u, const f64* v, Allocator* alloc = nullptr) noexcept;

/// Insert column `x` (length m) at 0-based index `col` (0 <= col <= n) into A = Q * R.
///   Q_in (m x m), R_in (m x n) -> Q_out (m x m), R_out (m x (n+1)).
void qr_insert_col(const f64* Q_in, const f64* R_in, usize m, usize n, usize col, const f64* x, f64* Q_out,
                   f64* R_out, Allocator* alloc = nullptr) noexcept;

/// Delete 0-based column `col` (0 <= col < n) from A = Q * R.
///   Q_in (m x m), R_in (m x n) -> Q_out (m x m), R_out (m x (n-1)).
void qr_delete_col(const f64* Q_in, const f64* R_in, usize m, usize n, usize col, f64* Q_out, f64* R_out) noexcept;

/// Insert row `x` (length n) at 0-based index `row` (0 <= row <= m) into A = Q * R.
///   Q_in (m x m), R_in (m x n) -> Q_out ((m+1) x (m+1)), R_out ((m+1) x n).
void qr_insert_row(const f64* Q_in, const f64* R_in, usize m, usize n, usize row, const f64* x, f64* Q_out,
                   f64* R_out) noexcept;

/// Delete 0-based row `row` (0 <= row < m) from A = Q * R.
///   Q_in (m x m), R_in (m x n) -> Q_out ((m-1) x (m-1)), R_out ((m-1) x n).
void qr_delete_row(const f64* Q_in, const f64* R_in, usize m, usize n, usize row, f64* Q_out, f64* R_out,
                   Allocator* alloc = nullptr) noexcept;

/// Rank-1 Cholesky update (downdate == false: R^T R + x x^T) or downdate (downdate == true: R^T R - x x^T).
/// `R` is n x n upper triangular (updated in place), `x` has length n.
/// Returns true on success, false if downdate would break positive-definiteness.
[[nodiscard]] bool cholesky_update(f64* R, usize n, const f64* x, bool downdate, Allocator* alloc = nullptr) noexcept;

/// Lawson-Hanson active-set non-negative least squares: min_{x >= 0} ||C * x - d||_2^2.
///   C        : m x n column-major
///   d        : length m
///   x        : length n (output)
///   residual : optional length m output receiving d - C * x
NnlsStats lsqnonneg(const f64* C, usize m, usize n, const f64* d, f64* x, f64* residual = nullptr,
                    Allocator* alloc = nullptr) noexcept;

/// Reduced row echelon form (Gauss-Jordan elimination with partial pivoting) in place on m x n matrix `A` (f64).
///   tol        : pivot threshold; if tol < 0.0, computed automatically from ||A||_inf * max(m, n) * eps
///   pivot_cols : optional caller buffer of length >= min(m, n) receiving 0-based pivot column indices
/// Returns the numerical rank (number of pivot columns found).
usize rref(f64* A, usize m, usize n, f64 tol = -1.0, usize* pivot_cols = nullptr) noexcept;

/// Reduced row echelon form in place on m x n matrix `A` (c64).
usize rref(c64* A, usize m, usize n, f64 tol = -1.0, usize* pivot_cols = nullptr) noexcept;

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
