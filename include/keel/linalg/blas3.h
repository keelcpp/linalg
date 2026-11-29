#pragma once

#include "keel/linalg/types.h"

namespace keel::linalg {

// ============================================================================
// BLAS Level 3 (Matrix-Matrix Operations)
// ============================================================================

/// General matrix-matrix multiply (column-major): C = alpha * op(A) * op(B) + beta * C (f32).
/// op(A) is (m x k), op(B) is (k x n), C is (m x n).
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f32 alpha, const f32* A, usize lda,
          const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// General matrix-matrix multiply (column-major): C = alpha * op(A) * op(B) + beta * C (f64).
/// op(A) is (m x k), op(B) is (k x n), C is (m x n).
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f64 alpha, const f64* A, usize lda,
          const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// General matrix-matrix multiply (column-major): C = alpha * op(A) * op(B) + beta * C (c32).
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c32 alpha, const c32* A, usize lda,
          const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// General matrix-matrix multiply (column-major): C = alpha * op(A) * op(B) + beta * C (c64).
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c64 alpha, const c64* A, usize lda,
          const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// General matrix-matrix multiply with explicit layout (ColMajor or RowMajor):
/// C = alpha * op(A) * op(B) + beta * C (f32).
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f32 alpha,
          const f32* A, usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// General matrix-matrix multiply with explicit layout (f64).
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f64 alpha,
          const f64* A, usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// General matrix-matrix multiply with explicit layout (c32).
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c32 alpha,
          const c32* A, usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// General matrix-matrix multiply with explicit layout (c64).
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c64 alpha,
          const c64* A, usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Triangular matrix solve: op(A) * X = alpha * B (Left) or X * op(A) = alpha * B (Right) (f64).
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, f64 alpha,
          const f64* A, usize lda, f64* B, usize ldb) noexcept;

/// Triangular matrix solve (c64).
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, c64 alpha,
          const c64* A, usize lda, c64* B, usize ldb) noexcept;

/// Symmetric rank-k update: C = alpha * A * A^T + beta * C (NoTrans) or alpha * A^T * A + beta * C (f64).
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, f64 beta,
          f64* C, usize ldc) noexcept;

/// Hermitian rank-k update: C = alpha * A * A^H + beta * C (NoTrans) or alpha * A^H * A + beta * C (c64).
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, c64 beta,
          c64* C, usize ldc) noexcept;

/// Unblocked LU panel factorization with partial pivoting (f64).
/// Stores 0-based pivot indices (shifted by `offset_row`) in `piv[0..min(m,n)-1]`.
/// Returns false if a zero pivot is encountered.
[[nodiscard]] bool lu_panel(f64* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

/// Unblocked LU panel factorization with partial pivoting (c64).
[[nodiscard]] bool lu_panel(c64* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

} // namespace keel::linalg
