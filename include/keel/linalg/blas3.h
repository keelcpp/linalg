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

/// Triangular matrix solve (column-major): op(A) * X = alpha * B (Left) or X * op(A) = alpha * B (Right) (f32).
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, f32 alpha,
          const f32* A, usize lda, f32* B, usize ldb) noexcept;

/// Triangular matrix solve (column-major, f64).
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, f64 alpha,
          const f64* A, usize lda, f64* B, usize ldb) noexcept;

/// Triangular matrix solve (column-major, c32).
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, c32 alpha,
          const c32* A, usize lda, c32* B, usize ldb) noexcept;

/// Triangular matrix solve (column-major, c64).
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, c64 alpha,
          const c64* A, usize lda, c64* B, usize ldb) noexcept;

/// Triangular matrix solve with explicit layout (f32).
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept;

/// Triangular matrix solve with explicit layout (f64).
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept;

/// Triangular matrix solve with explicit layout (c32).
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept;

/// Triangular matrix solve with explicit layout (c64).
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply (column-major): B = alpha * op(A) * B (Left) or alpha * B * op(A) (Right) (f32).
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, f32 alpha,
          const f32* A, usize lda, f32* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply (column-major, f64).
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, f64 alpha,
          const f64* A, usize lda, f64* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply (column-major, c32).
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, c32 alpha,
          const c32* A, usize lda, c32* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply (column-major, c64).
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, c64 alpha,
          const c64* A, usize lda, c64* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply with explicit layout (f32).
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply with explicit layout (f64).
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply with explicit layout (c32).
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept;

/// Triangular matrix-matrix multiply with explicit layout (c64).
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept;

/// Symmetric rank-k update (column-major): C = alpha * A * A^T + beta * C (NoTrans) or alpha * A^T * A + beta * C (f32).
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, f32 beta,
          f32* C, usize ldc) noexcept;

/// Symmetric rank-k update (column-major, f64).
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, f64 beta,
          f64* C, usize ldc) noexcept;

/// Complex symmetric rank-k update (column-major, c32).
/// Note: ConjTrans behaves as A^H * A for backward compatibility with internal Cholesky callers; use herk for Hermitian updates.
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A, usize lda, c32 beta,
          c32* C, usize ldc) noexcept;

/// Complex symmetric rank-k update (column-major, c64).
/// Note: ConjTrans behaves as A^H * A for backward compatibility with internal Cholesky callers; use herk for Hermitian updates.
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, c64 beta,
          c64* C, usize ldc) noexcept;

/// Symmetric rank-k update with explicit layout (f32).
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
          usize lda, f32 beta, f32* C, usize ldc) noexcept;

/// Symmetric rank-k update with explicit layout (f64).
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
          usize lda, f64 beta, f64* C, usize ldc) noexcept;

/// Complex symmetric rank-k update with explicit layout (c32).
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
          usize lda, c32 beta, c32* C, usize ldc) noexcept;

/// Complex symmetric rank-k update with explicit layout (c64).
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
          usize lda, c64 beta, c64* C, usize ldc) noexcept;

/// Hermitian rank-k update (column-major): C = alpha * A * A^H + beta * C (NoTrans) or alpha * A^H * A + beta * C (f32).
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, f32 beta,
          f32* C, usize ldc) noexcept;

/// Hermitian rank-k update (column-major, f64).
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, f64 beta,
          f64* C, usize ldc) noexcept;

/// Hermitian rank-k update (column-major, c32 with real alpha and beta).
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const c32* A, usize lda, f32 beta,
          c32* C, usize ldc) noexcept;

/// Hermitian rank-k update (column-major, c64 with real alpha and beta).
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const c64* A, usize lda, f64 beta,
          c64* C, usize ldc) noexcept;

/// Hermitian rank-k update with explicit layout (f32).
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
          usize lda, f32 beta, f32* C, usize ldc) noexcept;

/// Hermitian rank-k update with explicit layout (f64).
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
          usize lda, f64 beta, f64* C, usize ldc) noexcept;

/// Hermitian rank-k update with explicit layout (c32).
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const c32* A,
          usize lda, f32 beta, c32* C, usize ldc) noexcept;

/// Hermitian rank-k update with explicit layout (c64).
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const c64* A,
          usize lda, f64 beta, c64* C, usize ldc) noexcept;

/// Symmetric rank-2k update (column-major): C = alpha * A * B^T + alpha * B * A^T + beta * C (NoTrans)
/// or alpha * A^T * B + alpha * B^T * A + beta * C (Trans) (f32).
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* B,
           usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Symmetric rank-2k update (column-major, f64).
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* B,
           usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Symmetric rank-2k update (column-major, c32).
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* B,
           usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Symmetric rank-2k update (column-major, c64).
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* B,
           usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Symmetric rank-2k update with explicit layout (f32).
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
           usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Symmetric rank-2k update with explicit layout (f64).
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
           usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Symmetric rank-2k update with explicit layout (c32).
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
           usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Symmetric rank-2k update with explicit layout (c64).
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
           usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Hermitian rank-2k update (column-major): C = alpha * A * B^H + conj(alpha) * B * A^H + beta * C (NoTrans)
/// or alpha * A^H * B + conj(alpha) * B^H * A + beta * C (ConjTrans) (f32).
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* B,
           usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Hermitian rank-2k update (column-major, f64).
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* B,
           usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Hermitian rank-2k update (column-major, c32 with real beta).
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* B,
           usize ldb, f32 beta, c32* C, usize ldc) noexcept;

/// Hermitian rank-2k update (column-major, c64 with real beta).
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* B,
           usize ldb, f64 beta, c64* C, usize ldc) noexcept;

/// Hermitian rank-2k update with explicit layout (f32).
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
           usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Hermitian rank-2k update with explicit layout (f64).
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
           usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Hermitian rank-2k update with explicit layout (c32).
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
           usize lda, const c32* B, usize ldb, f32 beta, c32* C, usize ldc) noexcept;

/// Hermitian rank-2k update with explicit layout (c64).
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
           usize lda, const c64* B, usize ldb, f64 beta, c64* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply (column-major): C = alpha * A * B + beta * C (Left) or alpha * B * A + beta * C (Right) (f32).
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* B,
          usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply (column-major, f64).
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* B,
          usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply (column-major, c32).
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* B,
          usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply (column-major, c64).
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* B,
          usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply with explicit layout (f32).
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda,
          const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply with explicit layout (f64).
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda,
          const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply with explicit layout (c32).
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda,
          const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Symmetric matrix-matrix multiply with explicit layout (c64).
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda,
          const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply (column-major): C = alpha * A * B + beta * C (Left) or alpha * B * A + beta * C (Right) (f32).
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* B,
          usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply (column-major, f64).
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* B,
          usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply (column-major, c32).
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* B,
          usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply (column-major, c64).
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* B,
          usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply with explicit layout (f32).
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda,
          const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply with explicit layout (f64).
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda,
          const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply with explicit layout (c32).
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda,
          const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Hermitian matrix-matrix multiply with explicit layout (c64).
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda,
          const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply (column-major): updates only `uplo` of n x n matrix C = alpha * op(A) * op(B) + beta * C (f32).
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, f32 alpha, const f32* A,
           usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply (column-major, f64).
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, f64 alpha, const f64* A,
           usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply (column-major, c32).
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, c32 alpha, const c32* A,
           usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply (column-major, c64).
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, c64 alpha, const c64* A,
           usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply with explicit layout (f32).
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           f32 alpha, const f32* A, usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply with explicit layout (f64).
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           f64 alpha, const f64* A, usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply with explicit layout (c32).
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           c32 alpha, const c32* A, usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;

/// Triangular-output matrix-matrix multiply with explicit layout (c64).
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           c64 alpha, const c64* A, usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

/// Unblocked LU panel factorization with partial pivoting (f32).
/// Stores 0-based pivot indices (shifted by `offset_row`) in `piv[0..min(m,n)-1]`.
/// Returns false if a zero pivot is encountered.
[[nodiscard]] bool lu_panel(f32* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

/// Unblocked LU panel factorization with partial pivoting (f64).
[[nodiscard]] bool lu_panel(f64* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

/// Unblocked LU panel factorization with partial pivoting (c32).
[[nodiscard]] bool lu_panel(c32* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

/// Unblocked LU panel factorization with partial pivoting (c64).
[[nodiscard]] bool lu_panel(c64* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

} // namespace keel::linalg
