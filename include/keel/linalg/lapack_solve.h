#pragma once

#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Linear Solvers, LU, Cholesky, and LDL^T/LDL^H Factorizations (Column-Major)
// ============================================================================

/// Recursive blocked LU factorization with partial pivoting (f64).
/// Returns false if a zero pivot is encountered (singular matrix).
[[nodiscard]] bool lu_factor(f64* A, usize lda, i32* piv, usize m, usize n) noexcept;

/// Recursive blocked LU factorization with partial pivoting (c64).
[[nodiscard]] bool lu_factor(c64* A, usize lda, i32* piv, usize m, usize n) noexcept;

/// General LU factorization with partial pivoting for any m x n matrix (including wide or singular) (f64).
/// Stores 0-based pivot row indices in `piv[0..min(m,n)-1]`.
/// Never aborts on zero pivots; returns true iff all min(m,n) pivots were non-zero.
bool lu_factor_general(f64* A, usize m, usize n, i32* piv) noexcept;

/// General LU factorization with partial pivoting for any m x n matrix (c64).
bool lu_factor_general(c64* A, usize m, usize n, i32* piv) noexcept;

/// Solve A * X = B for X (f64).
///   A : m x n column-major (m >= n; square uses blocked LU, tall uses Householder QR)
///   B : m x nrhs column-major
///   X : n x nrhs column-major (caller-allocated)
/// Returns false if m < n, singular (square), or rank-deficient (tall).
[[nodiscard]] bool la_solve(const f64* A, usize m, usize n, const f64* B, usize nrhs, f64* X,
                            Allocator* alloc = nullptr) noexcept;

/// Solve A * X = B for X (c64).
[[nodiscard]] bool la_solve(const c64* A, usize m, usize n, const c64* B, usize nrhs, c64* X,
                            Allocator* alloc = nullptr) noexcept;

/// Compute matrix inverse A^{-1} of n x n column-major matrix A into A_inv (f64).
/// Returns false if A is singular.
[[nodiscard]] bool matrix_inv(const f64* A, usize n, f64* A_inv, Allocator* alloc = nullptr) noexcept;

/// Compute matrix inverse A^{-1} of n x n column-major matrix A into A_inv (c64).
[[nodiscard]] bool matrix_inv(const c64* A, usize n, c64* A_inv, Allocator* alloc = nullptr) noexcept;

/// Blocked upper-triangular Cholesky factorization A = R^T * R (f64).
/// `A` and `R` are n x n column-major (may alias).
/// Returns 0 on success (SPD), or the 1-based leading minor index where non-positive-definiteness occurred.
[[nodiscard]] usize cholesky_upper(const f64* A, f64* R, usize n) noexcept;

/// Blocked upper-triangular Cholesky factorization A = R^H * R (c64).
[[nodiscard]] usize cholesky_upper(const c64* A, c64* R, usize n) noexcept;

/// Unpivoted Crout LDL^T factorization of symmetric n x n matrix A (f64): A = L * diag(D) * L^T.
/// Symmetrizes A internally into scratch; `L` is n x n unit lower triangular, `D` has length n.
/// Returns 0 on success, or the 1-based pivot index where a near-zero pivot occurred.
[[nodiscard]] usize ldl_factor(const f64* A, usize n, f64* L, f64* D, Allocator* alloc = nullptr) noexcept;

/// Unpivoted Crout LDL^H factorization of Hermitian n x n matrix A (c64): A = L * diag(D) * L^H.
/// Hermitianizes A internally into scratch; `L` is n x n unit lower triangular, `D` has length n (real).
/// Returns 0 on success, or the 1-based pivot index where a near-zero pivot occurred.
[[nodiscard]] usize ldl_factor(const c64* A, usize n, c64* L, f64* D, Allocator* alloc = nullptr) noexcept;

} // namespace keel::linalg
