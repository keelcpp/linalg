#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/ref.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level BLAS Level 2 Kernels (Raw Pointers, Leading Dimensions & Strides)
// ============================================================================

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

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level BLAS Level 2 (MatRef / MutMatRef / ArrayRef)
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    MatRef<T> a,
    MatrixTranspose trans,
    ArrayRef<T> x,
    T alpha,
    T beta,
    MutArrayRef<T> y
) noexcept {
    if (a.empty()) return Error{ErrorCode::InvalidArgument};
    const usize m = a.rows();
    const usize n = a.cols();
    const usize x_len = (trans == MatrixTranspose::NoTrans) ? n : m;
    const usize y_len = (trans == MatrixTranspose::NoTrans) ? m : n;
    if (x.size() != x_len || y.size() != y_len) return Error{ErrorCode::InvalidArgument};
    blas::gemv(trans, m, n, alpha, a.data(), m, x.data(), 1, beta, y.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(MatRef<T> a, ArrayRef<T> x, T alpha, T beta, MutArrayRef<T> y) noexcept {
    return gemv(a, MatrixTranspose::NoTrans, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(MatRef<T> a, MatrixTranspose trans, ArrayRef<T> x, MutArrayRef<T> y) noexcept {
    return gemv(a, trans, x, T{1}, T{0}, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(MatRef<T> a, ArrayRef<T> x, MutArrayRef<T> y) noexcept {
    return gemv(a, MatrixTranspose::NoTrans, x, T{1}, T{0}, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error symv(
    MatRef<T> a,
    MatrixUplo uplo,
    ArrayRef<T> x,
    T alpha,
    T beta,
    MutArrayRef<T> y
) noexcept {
    if (a.empty() || a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (x.size() != n || y.size() != n) return Error{ErrorCode::InvalidArgument};
    blas::symv(uplo, n, alpha, a.data(), n, x.data(), 1, beta, y.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error symv(MatRef<T> a, ArrayRef<T> x, T alpha, T beta, MutArrayRef<T> y) noexcept {
    return symv(a, MatrixUplo::Lower, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemv(
    MatRef<T> a,
    MatrixUplo uplo,
    ArrayRef<T> x,
    T alpha,
    T beta,
    MutArrayRef<T> y
) noexcept {
    if (a.empty() || a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (x.size() != n || y.size() != n) return Error{ErrorCode::InvalidArgument};
    blas::hemv(uplo, n, alpha, a.data(), n, x.data(), 1, beta, y.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemv(MatRef<T> a, ArrayRef<T> x, T alpha, T beta, MutArrayRef<T> y) noexcept {
    return hemv(a, MatrixUplo::Lower, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmv(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<T> x
) noexcept {
    if (a.empty() || a.rows() != a.cols() || x.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::trmv(uplo, trans, diag, a.rows(), a.data(), a.rows(), x.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmv(MatRef<T> a, MutArrayRef<T> x) noexcept {
    return trmv(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, x);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsv(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<T> x
) noexcept {
    if (a.empty() || a.rows() != a.cols() || x.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::trsv(uplo, trans, diag, a.rows(), a.data(), a.rows(), x.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsv(MatRef<T> a, MutArrayRef<T> x) noexcept {
    return trsv(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, x);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ger(ArrayRef<T> x, ArrayRef<T> y, T alpha, MutMatRef<T> a) noexcept {
    if (a.empty() || x.size() != a.rows() || y.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::ger(a.rows(), a.cols(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error geru(ArrayRef<T> x, ArrayRef<T> y, T alpha, MutMatRef<T> a) noexcept {
    if (a.empty() || x.size() != a.rows() || y.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::geru(a.rows(), a.cols(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gerc(ArrayRef<T> x, ArrayRef<T> y, T alpha, MutMatRef<T> a) noexcept {
    if (a.empty() || x.size() != a.rows() || y.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::gerc(a.rows(), a.cols(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr(
    ArrayRef<T> x,
    T alpha,
    MatrixUplo uplo,
    MutMatRef<T> a
) noexcept {
    if (a.empty() || a.rows() != a.cols() || x.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::syr(uplo, a.rows(), alpha, x.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr(ArrayRef<T> x, T alpha, MutMatRef<T> a) noexcept {
    return syr(x, alpha, MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error her(
    ArrayRef<T> x,
    RealOf<T> alpha,
    MatrixUplo uplo,
    MutMatRef<T> a
) noexcept {
    if (a.empty() || a.rows() != a.cols() || x.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::her(uplo, a.rows(), alpha, x.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her(ArrayRef<T> x, RealOf<T> alpha, MutMatRef<T> a) noexcept {
    return her(x, alpha, MatrixUplo::Lower, a);
}

} // namespace keel::linalg
