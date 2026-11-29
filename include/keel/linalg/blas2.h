#pragma once

#include "keel/linalg/types.h"

namespace keel::linalg {

// ============================================================================
// BLAS Level 2 (Matrix-Vector & Rank-1/2 Operations: f32, f64, c32, c64)
// ============================================================================

// --- GEMV: y = alpha * op(A) * x + beta * y ---

void gemv(usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* x, isize incx, f32 beta, f32* y,
          isize incy) noexcept;
void gemv(usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, isize incx, f64 beta, f64* y,
          isize incy) noexcept;
void gemv(usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* x, isize incx, c32 beta, c32* y,
          isize incy) noexcept;
void gemv(usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, isize incx, c64 beta, c64* y,
          isize incy) noexcept;

void gemv(MatrixTranspose trans, usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* x, isize incx,
          f32 beta, f32* y, isize incy) noexcept;
void gemv(MatrixTranspose trans, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, isize incx,
          f64 beta, f64* y, isize incy) noexcept;
void gemv(MatrixTranspose trans, usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* x, isize incx,
          c32 beta, c32* y, isize incy) noexcept;
void gemv(MatrixTranspose trans, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, isize incx,
          c64 beta, c64* y, isize incy) noexcept;

void gemv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, f32 alpha, const f32* A, usize lda,
          const f32* x, isize incx, f32 beta, f32* y, isize incy) noexcept;
void gemv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, f64 alpha, const f64* A, usize lda,
          const f64* x, isize incx, f64 beta, f64* y, isize incy) noexcept;
void gemv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, c32 alpha, const c32* A, usize lda,
          const c32* x, isize incx, c32 beta, c32* y, isize incy) noexcept;
void gemv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, c64 alpha, const c64* A, usize lda,
          const c64* x, isize incx, c64 beta, c64* y, isize incy) noexcept;

// --- SYMV / HEMV: y = alpha * A * x + beta * y ---

void symv(MatrixUplo uplo, usize n, f32 alpha, const f32* A, usize lda, const f32* x, isize incx, f32 beta, f32* y,
          isize incy) noexcept;
void symv(MatrixUplo uplo, usize n, f64 alpha, const f64* A, usize lda, const f64* x, isize incx, f64 beta, f64* y,
          isize incy) noexcept;
void symv(MatrixUplo uplo, usize n, c32 alpha, const c32* A, usize lda, const c32* x, isize incx, c32 beta, c32* y,
          isize incy) noexcept;
void symv(MatrixUplo uplo, usize n, c64 alpha, const c64* A, usize lda, const c64* x, isize incx, c64 beta, c64* y,
          isize incy) noexcept;

void symv(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* A, usize lda, const f32* x, isize incx,
          f32 beta, f32* y, isize incy) noexcept;
void symv(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* A, usize lda, const f64* x, isize incx,
          f64 beta, f64* y, isize incy) noexcept;
void symv(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* A, usize lda, const c32* x, isize incx,
          c32 beta, c32* y, isize incy) noexcept;
void symv(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* A, usize lda, const c64* x, isize incx,
          c64 beta, c64* y, isize incy) noexcept;

void hemv(MatrixUplo uplo, usize n, f32 alpha, const f32* A, usize lda, const f32* x, isize incx, f32 beta, f32* y,
          isize incy) noexcept;
void hemv(MatrixUplo uplo, usize n, f64 alpha, const f64* A, usize lda, const f64* x, isize incx, f64 beta, f64* y,
          isize incy) noexcept;
void hemv(MatrixUplo uplo, usize n, c32 alpha, const c32* A, usize lda, const c32* x, isize incx, c32 beta, c32* y,
          isize incy) noexcept;
void hemv(MatrixUplo uplo, usize n, c64 alpha, const c64* A, usize lda, const c64* x, isize incx, c64 beta, c64* y,
          isize incy) noexcept;

void hemv(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* A, usize lda, const f32* x, isize incx,
          f32 beta, f32* y, isize incy) noexcept;
void hemv(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* A, usize lda, const f64* x, isize incx,
          f64 beta, f64* y, isize incy) noexcept;
void hemv(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* A, usize lda, const c32* x, isize incx,
          c32 beta, c32* y, isize incy) noexcept;
void hemv(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* A, usize lda, const c64* x, isize incx,
          c64 beta, c64* y, isize incy) noexcept;

// --- TRMV / TRSV: x = op(A) * x  |  op(A) * x_out = x ---

void trmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* A, usize lda, f32* x,
          isize incx) noexcept;
void trmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* A, usize lda, f64* x,
          isize incx) noexcept;
void trmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* A, usize lda, c32* x,
          isize incx) noexcept;
void trmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* A, usize lda, c64* x,
          isize incx) noexcept;

void trmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* A,
          usize lda, f32* x, isize incx) noexcept;
void trmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* A,
          usize lda, f64* x, isize incx) noexcept;
void trmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* A,
          usize lda, c32* x, isize incx) noexcept;
void trmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* A,
          usize lda, c64* x, isize incx) noexcept;

void trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* A, usize lda, f32* x,
          isize incx) noexcept;
void trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* A, usize lda, f64* x,
          isize incx) noexcept;
void trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* A, usize lda, c32* x,
          isize incx) noexcept;
void trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* A, usize lda, c64* x,
          isize incx) noexcept;

void trsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* A,
          usize lda, f32* x, isize incx) noexcept;
void trsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* A,
          usize lda, f64* x, isize incx) noexcept;
void trsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* A,
          usize lda, c32* x, isize incx) noexcept;
void trsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* A,
          usize lda, c64* x, isize incx) noexcept;

// --- GER / GERU / GERC: A += alpha * x * y^T (or y^H) ---

void ger(usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A, usize lda) noexcept;
void ger(usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A, usize lda) noexcept;
void ger(usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A, usize lda) noexcept;
void ger(usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A, usize lda) noexcept;

void ger(MatrixLayout layout, usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A,
         usize lda) noexcept;
void ger(MatrixLayout layout, usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A,
         usize lda) noexcept;
void ger(MatrixLayout layout, usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A,
         usize lda) noexcept;
void ger(MatrixLayout layout, usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A,
         usize lda) noexcept;

void geru(usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A, usize lda) noexcept;
void geru(usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A, usize lda) noexcept;
void geru(usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A, usize lda) noexcept;
void geru(usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A, usize lda) noexcept;

void geru(MatrixLayout layout, usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A,
          usize lda) noexcept;
void geru(MatrixLayout layout, usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A,
          usize lda) noexcept;
void geru(MatrixLayout layout, usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A,
          usize lda) noexcept;
void geru(MatrixLayout layout, usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A,
          usize lda) noexcept;

void gerc(usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A, usize lda) noexcept;
void gerc(usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A, usize lda) noexcept;
void gerc(usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A, usize lda) noexcept;
void gerc(usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A, usize lda) noexcept;

void gerc(MatrixLayout layout, usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A,
          usize lda) noexcept;
void gerc(MatrixLayout layout, usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A,
          usize lda) noexcept;
void gerc(MatrixLayout layout, usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A,
          usize lda) noexcept;
void gerc(MatrixLayout layout, usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A,
          usize lda) noexcept;

// --- SYR / HER / SYR2 / HER2 ---

void syr(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* A, usize lda) noexcept;
void syr(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* A, usize lda) noexcept;
void syr(MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, c32* A, usize lda) noexcept;
void syr(MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, c64* A, usize lda) noexcept;

void syr(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* A, usize lda) noexcept;
void syr(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* A, usize lda) noexcept;
void syr(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, c32* A, usize lda) noexcept;
void syr(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, c64* A, usize lda) noexcept;

void her(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* A, usize lda) noexcept;
void her(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* A, usize lda) noexcept;
void her(MatrixUplo uplo, usize n, f32 alpha, const c32* x, isize incx, c32* A, usize lda) noexcept;
void her(MatrixUplo uplo, usize n, f64 alpha, const c64* x, isize incx, c64* A, usize lda) noexcept;

void her(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* A, usize lda) noexcept;
void her(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* A, usize lda) noexcept;
void her(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const c32* x, isize incx, c32* A, usize lda) noexcept;
void her(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const c64* x, isize incx, c64* A, usize lda) noexcept;

void syr2(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A,
          usize lda) noexcept;
void syr2(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A,
          usize lda) noexcept;
void syr2(MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A,
          usize lda) noexcept;
void syr2(MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A,
          usize lda) noexcept;

void syr2(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy,
          f32* A, usize lda) noexcept;
void syr2(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy,
          f64* A, usize lda) noexcept;
void syr2(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy,
          c32* A, usize lda) noexcept;
void syr2(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy,
          c64* A, usize lda) noexcept;

void her2(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* A,
          usize lda) noexcept;
void her2(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* A,
          usize lda) noexcept;
void her2(MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* A,
          usize lda) noexcept;
void her2(MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* A,
          usize lda) noexcept;

void her2(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy,
          f32* A, usize lda) noexcept;
void her2(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy,
          f64* A, usize lda) noexcept;
void her2(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy,
          c32* A, usize lda) noexcept;
void her2(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy,
          c64* A, usize lda) noexcept;

// --- Banded BLAS-2: GBMV / SBMV / HBMV / TBMV / TBSV ---

void gbmv(MatrixTranspose trans, usize m, usize n, usize kl, usize ku, f32 alpha, const f32* A, usize lda, const f32* x,
          isize incx, f32 beta, f32* y, isize incy) noexcept;
void gbmv(MatrixTranspose trans, usize m, usize n, usize kl, usize ku, f64 alpha, const f64* A, usize lda, const f64* x,
          isize incx, f64 beta, f64* y, isize incy) noexcept;
void gbmv(MatrixTranspose trans, usize m, usize n, usize kl, usize ku, c32 alpha, const c32* A, usize lda, const c32* x,
          isize incx, c32 beta, c32* y, isize incy) noexcept;
void gbmv(MatrixTranspose trans, usize m, usize n, usize kl, usize ku, c64 alpha, const c64* A, usize lda, const c64* x,
          isize incx, c64 beta, c64* y, isize incy) noexcept;

void gbmv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, usize kl, usize ku, f32 alpha, const f32* A,
          usize lda, const f32* x, isize incx, f32 beta, f32* y, isize incy) noexcept;
void gbmv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, usize kl, usize ku, f64 alpha, const f64* A,
          usize lda, const f64* x, isize incx, f64 beta, f64* y, isize incy) noexcept;
void gbmv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, usize kl, usize ku, c32 alpha, const c32* A,
          usize lda, const c32* x, isize incx, c32 beta, c32* y, isize incy) noexcept;
void gbmv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, usize kl, usize ku, c64 alpha, const c64* A,
          usize lda, const c64* x, isize incx, c64 beta, c64* y, isize incy) noexcept;

void sbmv(MatrixUplo uplo, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* x, isize incx, f32 beta,
          f32* y, isize incy) noexcept;
void sbmv(MatrixUplo uplo, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* x, isize incx, f64 beta,
          f64* y, isize incy) noexcept;
void sbmv(MatrixUplo uplo, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* x, isize incx, c32 beta,
          c32* y, isize incy) noexcept;
void sbmv(MatrixUplo uplo, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* x, isize incx, c64 beta,
          c64* y, isize incy) noexcept;

void sbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* x,
          isize incx, f32 beta, f32* y, isize incy) noexcept;
void sbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* x,
          isize incx, f64 beta, f64* y, isize incy) noexcept;
void sbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* x,
          isize incx, c32 beta, c32* y, isize incy) noexcept;
void sbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* x,
          isize incx, c64 beta, c64* y, isize incy) noexcept;

void hbmv(MatrixUplo uplo, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* x, isize incx, f32 beta,
          f32* y, isize incy) noexcept;
void hbmv(MatrixUplo uplo, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* x, isize incx, f64 beta,
          f64* y, isize incy) noexcept;
void hbmv(MatrixUplo uplo, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* x, isize incx, c32 beta,
          c32* y, isize incy) noexcept;
void hbmv(MatrixUplo uplo, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* x, isize incx, c64 beta,
          c64* y, isize incy) noexcept;

void hbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* x,
          isize incx, f32 beta, f32* y, isize incy) noexcept;
void hbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* x,
          isize incx, f64 beta, f64* y, isize incy) noexcept;
void hbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* x,
          isize incx, c32 beta, c32* y, isize incy) noexcept;
void hbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* x,
          isize incx, c64 beta, c64* y, isize incy) noexcept;

void tbmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f32* A, usize lda, f32* x,
          isize incx) noexcept;
void tbmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f64* A, usize lda, f64* x,
          isize incx) noexcept;
void tbmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c32* A, usize lda, c32* x,
          isize incx) noexcept;
void tbmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c64* A, usize lda, c64* x,
          isize incx) noexcept;

void tbmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f32* A,
          usize lda, f32* x, isize incx) noexcept;
void tbmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f64* A,
          usize lda, f64* x, isize incx) noexcept;
void tbmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c32* A,
          usize lda, c32* x, isize incx) noexcept;
void tbmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c64* A,
          usize lda, c64* x, isize incx) noexcept;

void tbsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f32* A, usize lda, f32* x,
          isize incx) noexcept;
void tbsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f64* A, usize lda, f64* x,
          isize incx) noexcept;
void tbsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c32* A, usize lda, c32* x,
          isize incx) noexcept;
void tbsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c64* A, usize lda, c64* x,
          isize incx) noexcept;

void tbsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f32* A,
          usize lda, f32* x, isize incx) noexcept;
void tbsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const f64* A,
          usize lda, f64* x, isize incx) noexcept;
void tbsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c32* A,
          usize lda, c32* x, isize incx) noexcept;
void tbsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const c64* A,
          usize lda, c64* x, isize incx) noexcept;

// --- Packed BLAS-2: SPMV / HPMV / TPMV / TPSV / SPR / HPR / SPR2 / HPR2 ---

void spmv(MatrixUplo uplo, usize n, f32 alpha, const f32* Ap, const f32* x, isize incx, f32 beta, f32* y,
          isize incy) noexcept;
void spmv(MatrixUplo uplo, usize n, f64 alpha, const f64* Ap, const f64* x, isize incx, f64 beta, f64* y,
          isize incy) noexcept;
void spmv(MatrixUplo uplo, usize n, c32 alpha, const c32* Ap, const c32* x, isize incx, c32 beta, c32* y,
          isize incy) noexcept;
void spmv(MatrixUplo uplo, usize n, c64 alpha, const c64* Ap, const c64* x, isize incx, c64 beta, c64* y,
          isize incy) noexcept;

void spmv(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* Ap, const f32* x, isize incx, f32 beta,
          f32* y, isize incy) noexcept;
void spmv(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* Ap, const f64* x, isize incx, f64 beta,
          f64* y, isize incy) noexcept;
void spmv(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* Ap, const c32* x, isize incx, c32 beta,
          c32* y, isize incy) noexcept;
void spmv(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* Ap, const c64* x, isize incx, c64 beta,
          c64* y, isize incy) noexcept;

void hpmv(MatrixUplo uplo, usize n, f32 alpha, const f32* Ap, const f32* x, isize incx, f32 beta, f32* y,
          isize incy) noexcept;
void hpmv(MatrixUplo uplo, usize n, f64 alpha, const f64* Ap, const f64* x, isize incx, f64 beta, f64* y,
          isize incy) noexcept;
void hpmv(MatrixUplo uplo, usize n, c32 alpha, const c32* Ap, const c32* x, isize incx, c32 beta, c32* y,
          isize incy) noexcept;
void hpmv(MatrixUplo uplo, usize n, c64 alpha, const c64* Ap, const c64* x, isize incx, c64 beta, c64* y,
          isize incy) noexcept;

void hpmv(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* Ap, const f32* x, isize incx, f32 beta,
          f32* y, isize incy) noexcept;
void hpmv(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* Ap, const f64* x, isize incx, f64 beta,
          f64* y, isize incy) noexcept;
void hpmv(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* Ap, const c32* x, isize incx, c32 beta,
          c32* y, isize incy) noexcept;
void hpmv(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* Ap, const c64* x, isize incx, c64 beta,
          c64* y, isize incy) noexcept;

void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* Ap, f32* x, isize incx) noexcept;
void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* Ap, f64* x, isize incx) noexcept;
void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* Ap, c32* x, isize incx) noexcept;
void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* Ap, c64* x, isize incx) noexcept;

void tpmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* Ap, f32* x,
          isize incx) noexcept;
void tpmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* Ap, f64* x,
          isize incx) noexcept;
void tpmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* Ap, c32* x,
          isize incx) noexcept;
void tpmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* Ap, c64* x,
          isize incx) noexcept;

void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* Ap, f32* x, isize incx) noexcept;
void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* Ap, f64* x, isize incx) noexcept;
void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* Ap, c32* x, isize incx) noexcept;
void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* Ap, c64* x, isize incx) noexcept;

void tpsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f32* Ap, f32* x,
          isize incx) noexcept;
void tpsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const f64* Ap, f64* x,
          isize incx) noexcept;
void tpsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c32* Ap, c32* x,
          isize incx) noexcept;
void tpsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const c64* Ap, c64* x,
          isize incx) noexcept;

void spr(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* Ap) noexcept;
void spr(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* Ap) noexcept;
void spr(MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, c32* Ap) noexcept;
void spr(MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, c64* Ap) noexcept;

void spr(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* Ap) noexcept;
void spr(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* Ap) noexcept;
void spr(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, c32* Ap) noexcept;
void spr(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, c64* Ap) noexcept;

void hpr(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* Ap) noexcept;
void hpr(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* Ap) noexcept;
void hpr(MatrixUplo uplo, usize n, f32 alpha, const c32* x, isize incx, c32* Ap) noexcept;
void hpr(MatrixUplo uplo, usize n, f64 alpha, const c64* x, isize incx, c64* Ap) noexcept;

void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, f32* Ap) noexcept;
void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, f64* Ap) noexcept;
void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const c32* x, isize incx, c32* Ap) noexcept;
void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const c64* x, isize incx, c64* Ap) noexcept;

void spr2(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* Ap) noexcept;
void spr2(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* Ap) noexcept;
void spr2(MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* Ap) noexcept;
void spr2(MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* Ap) noexcept;

void spr2(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy,
          f32* Ap) noexcept;
void spr2(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy,
          f64* Ap) noexcept;
void spr2(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy,
          c32* Ap) noexcept;
void spr2(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy,
          c64* Ap) noexcept;

void hpr2(MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy, f32* Ap) noexcept;
void hpr2(MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy, f64* Ap) noexcept;
void hpr2(MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy, c32* Ap) noexcept;
void hpr2(MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy, c64* Ap) noexcept;

void hpr2(MatrixLayout layout, MatrixUplo uplo, usize n, f32 alpha, const f32* x, isize incx, const f32* y, isize incy,
          f32* Ap) noexcept;
void hpr2(MatrixLayout layout, MatrixUplo uplo, usize n, f64 alpha, const f64* x, isize incx, const f64* y, isize incy,
          f64* Ap) noexcept;
void hpr2(MatrixLayout layout, MatrixUplo uplo, usize n, c32 alpha, const c32* x, isize incx, const c32* y, isize incy,
          c32* Ap) noexcept;
void hpr2(MatrixLayout layout, MatrixUplo uplo, usize n, c64 alpha, const c64* x, isize incx, const c64* y, isize incy,
          c64* Ap) noexcept;

} // namespace keel::linalg
