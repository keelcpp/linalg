#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/ref.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level BLAS Level 2 Kernels (Raw Pointers, Leading Dimensions & Strides)
// ============================================================================

template <LinalgScalar T>
void gemv(
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void gemv(
    MatrixTranspose trans,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void gemv(
    MatrixLayout layout,
    MatrixTranspose trans,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void symv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void symv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void hemv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void hemv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void trmv(
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void trmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void trsv(
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void trsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void ger(
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void ger(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void geru(
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void geru(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void gerc(
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void gerc(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void syr(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* a, usize lda) noexcept;

template <LinalgScalar T>
void syr(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void her(MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* a, usize lda) noexcept;

template <LinalgScalar T>
void her(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    RealOf<T> alpha,
    const T* x,
    isize incx,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void syr2(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void syr2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void her2(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void her2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept;

template <LinalgScalar T>
void gbmv(
    MatrixTranspose trans,
    usize m,
    usize n,
    usize kl,
    usize ku,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void gbmv(
    MatrixLayout layout,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize kl,
    usize ku,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void sbmv(
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void sbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void hbmv(
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void hbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void tbmv(
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void tbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void tbsv(
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void tbsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void spmv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void spmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void hpmv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void hpmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept;

template <LinalgScalar T>
void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx) noexcept;

template <LinalgScalar T>
void tpmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* ap,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx) noexcept;

template <LinalgScalar T>
void tpsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* ap,
    T* x,
    isize incx
) noexcept;

template <LinalgScalar T>
void spr(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* ap) noexcept;

template <LinalgScalar T>
void spr(MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* ap) noexcept;

template <LinalgScalar T>
void hpr(MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* ap) noexcept;

template <LinalgScalar T>
void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* ap) noexcept;

template <LinalgScalar T>
void spr2(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap) noexcept;

template <LinalgScalar T>
void spr2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* ap
) noexcept;

template <LinalgScalar T>
void hpr2(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap) noexcept;

template <LinalgScalar T>
void hpr2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* ap
) noexcept;

extern template void gemv<f32>(usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
extern template void gemv<f64>(usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
extern template void gemv<c32>(usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
extern template void gemv<c64>(usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

extern template void gemv<f32>(
    MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void gemv<f64>(
    MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void gemv<c32>(
    MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void gemv<c64>(
    MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void gemv<f32>(
    MatrixLayout, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void gemv<f64>(
    MatrixLayout, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void gemv<c32>(
    MatrixLayout, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void gemv<c64>(
    MatrixLayout, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void symv<f32>(MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
extern template void symv<f64>(MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
extern template void symv<c32>(MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
extern template void symv<c64>(MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

extern template void symv<f32>(
    MatrixLayout, MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void symv<f64>(
    MatrixLayout, MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void symv<c32>(
    MatrixLayout, MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void symv<c64>(
    MatrixLayout, MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void hemv<f32>(MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
extern template void hemv<f64>(MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
extern template void hemv<c32>(MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
extern template void hemv<c64>(MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

extern template void hemv<f32>(
    MatrixLayout, MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void hemv<f64>(
    MatrixLayout, MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void hemv<c32>(
    MatrixLayout, MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void hemv<c64>(
    MatrixLayout, MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void trmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
extern template void trmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
extern template void trmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
extern template void trmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

extern template void trmv<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize
) noexcept;
extern template void trmv<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize
) noexcept;
extern template void trmv<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize
) noexcept;
extern template void trmv<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize
) noexcept;

extern template void trsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
extern template void trsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
extern template void trsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
extern template void trsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

extern template void trsv<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize
) noexcept;
extern template void trsv<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize
) noexcept;
extern template void trsv<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize
) noexcept;
extern template void trsv<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize
) noexcept;

extern template void ger<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void ger<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void ger<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void ger<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void ger<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void ger<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void ger<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void ger<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void geru<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void geru<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void geru<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void geru<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void geru<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void geru<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void geru<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void geru<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void gerc<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void gerc<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void gerc<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void gerc<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void gerc<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void gerc<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void gerc<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void gerc<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void syr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
extern template void syr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
extern template void syr<c32>(MatrixUplo, usize, c32, const c32*, isize, c32*, usize) noexcept;
extern template void syr<c64>(MatrixUplo, usize, c64, const c64*, isize, c64*, usize) noexcept;

extern template void syr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
extern template void syr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
extern template void syr<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, c32*, usize) noexcept;
extern template void syr<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, c64*, usize) noexcept;

extern template void her<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
extern template void her<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
extern template void her<c32>(MatrixUplo, usize, f32, const c32*, isize, c32*, usize) noexcept;
extern template void her<c64>(MatrixUplo, usize, f64, const c64*, isize, c64*, usize) noexcept;

extern template void her<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
extern template void her<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
extern template void her<c32>(MatrixLayout, MatrixUplo, usize, f32, const c32*, isize, c32*, usize) noexcept;
extern template void her<c64>(MatrixLayout, MatrixUplo, usize, f64, const c64*, isize, c64*, usize) noexcept;

extern template void syr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void syr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void syr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void syr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void syr2<f32>(
    MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize
) noexcept;
extern template void syr2<f64>(
    MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize
) noexcept;
extern template void syr2<c32>(
    MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize
) noexcept;
extern template void syr2<c64>(
    MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize
) noexcept;

extern template void her2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
extern template void her2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
extern template void her2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
extern template void her2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

extern template void her2<f32>(
    MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize
) noexcept;
extern template void her2<f64>(
    MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize
) noexcept;
extern template void her2<c32>(
    MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize
) noexcept;
extern template void her2<c64>(
    MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize
) noexcept;

extern template void gbmv<f32>(
    MatrixTranspose, usize, usize, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void gbmv<f64>(
    MatrixTranspose, usize, usize, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void gbmv<c32>(
    MatrixTranspose, usize, usize, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void gbmv<c64>(
    MatrixTranspose, usize, usize, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void gbmv<f32>(
    MatrixLayout, MatrixTranspose, usize, usize, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void gbmv<f64>(
    MatrixLayout, MatrixTranspose, usize, usize, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void gbmv<c32>(
    MatrixLayout, MatrixTranspose, usize, usize, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void gbmv<c64>(
    MatrixLayout, MatrixTranspose, usize, usize, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void sbmv<f32>(
    MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void sbmv<f64>(
    MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void sbmv<c32>(
    MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void sbmv<c64>(
    MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void sbmv<f32>(
    MatrixLayout, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void sbmv<f64>(
    MatrixLayout, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void sbmv<c32>(
    MatrixLayout, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void sbmv<c64>(
    MatrixLayout, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void hbmv<f32>(
    MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void hbmv<f64>(
    MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void hbmv<c32>(
    MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void hbmv<c64>(
    MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void hbmv<f32>(
    MatrixLayout, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void hbmv<f64>(
    MatrixLayout, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void hbmv<c32>(
    MatrixLayout, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void hbmv<c64>(
    MatrixLayout, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void tbmv<f32>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize
) noexcept;
extern template void tbmv<f64>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize
) noexcept;
extern template void tbmv<c32>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize
) noexcept;
extern template void tbmv<c64>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize
) noexcept;

extern template void tbmv<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize
) noexcept;
extern template void tbmv<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize
) noexcept;
extern template void tbmv<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize
) noexcept;
extern template void tbmv<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize
) noexcept;

extern template void tbsv<f32>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize
) noexcept;
extern template void tbsv<f64>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize
) noexcept;
extern template void tbsv<c32>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize
) noexcept;
extern template void tbsv<c64>(
    MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize
) noexcept;

extern template void tbsv<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize
) noexcept;
extern template void tbsv<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize
) noexcept;
extern template void tbsv<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize
) noexcept;
extern template void tbsv<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize
) noexcept;

extern template void spmv<f32>(MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
extern template void spmv<f64>(MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
extern template void spmv<c32>(MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
extern template void spmv<c64>(MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

extern template void spmv<f32>(
    MatrixLayout, MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void spmv<f64>(
    MatrixLayout, MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void spmv<c32>(
    MatrixLayout, MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void spmv<c64>(
    MatrixLayout, MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void hpmv<f32>(MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
extern template void hpmv<f64>(MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
extern template void hpmv<c32>(MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
extern template void hpmv<c64>(MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

extern template void hpmv<f32>(
    MatrixLayout, MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize
) noexcept;
extern template void hpmv<f64>(
    MatrixLayout, MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize
) noexcept;
extern template void hpmv<c32>(
    MatrixLayout, MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize
) noexcept;
extern template void hpmv<c64>(
    MatrixLayout, MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize
) noexcept;

extern template void tpmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
extern template void tpmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
extern template void tpmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
extern template void tpmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

extern template void tpmv<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize
) noexcept;
extern template void tpmv<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize
) noexcept;
extern template void tpmv<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize
) noexcept;
extern template void tpmv<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize
) noexcept;

extern template void tpsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
extern template void tpsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
extern template void tpsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
extern template void tpsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

extern template void tpsv<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize
) noexcept;
extern template void tpsv<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize
) noexcept;
extern template void tpsv<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize
) noexcept;
extern template void tpsv<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize
) noexcept;

extern template void spr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
extern template void spr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
extern template void spr<c32>(MatrixUplo, usize, c32, const c32*, isize, c32*) noexcept;
extern template void spr<c64>(MatrixUplo, usize, c64, const c64*, isize, c64*) noexcept;

extern template void spr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
extern template void spr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
extern template void spr<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, c32*) noexcept;
extern template void spr<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, c64*) noexcept;

extern template void hpr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
extern template void hpr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
extern template void hpr<c32>(MatrixUplo, usize, f32, const c32*, isize, c32*) noexcept;
extern template void hpr<c64>(MatrixUplo, usize, f64, const c64*, isize, c64*) noexcept;

extern template void hpr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
extern template void hpr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
extern template void hpr<c32>(MatrixLayout, MatrixUplo, usize, f32, const c32*, isize, c32*) noexcept;
extern template void hpr<c64>(MatrixLayout, MatrixUplo, usize, f64, const c64*, isize, c64*) noexcept;

extern template void spr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
extern template void spr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
extern template void spr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
extern template void spr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

extern template void spr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
extern template void spr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
extern template void spr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
extern template void spr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

extern template void hpr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
extern template void hpr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
extern template void hpr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
extern template void hpr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

extern template void hpr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
extern template void hpr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
extern template void hpr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
extern template void hpr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level BLAS Level 2 (MatRef / StridedMatRef / ArrayRef / StridedVecRef)
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    MatRef<T> a,
    MatrixTranspose trans,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize x_len = (trans == MatrixTranspose::NoTrans) ? n : m;
    const usize y_len = (trans == MatrixTranspose::NoTrans) ? m : n;
    if (x.size() != x_len || y.size() != y_len) return Error{ErrorCode::InvalidArgument};
    if (m == 0 || n == 0) return Error::ok();
    blas::gemv(trans, m, n, alpha, a.data(), m, x.data(), 1, beta, y.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    return gemv(a, MatrixTranspose::NoTrans, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    MatRef<T> a,
    MatrixTranspose trans,
    ArrayRef<ScalarOf<T>> x,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    return gemv(a, trans, x, T{1}, T{0}, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(MatRef<T> a, ArrayRef<ScalarOf<T>> x, MutArrayRef<ScalarOf<T>> y) noexcept {
    return gemv(a, MatrixTranspose::NoTrans, x, T{1}, T{0}, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    StridedMatRef<T> a,
    MatrixTranspose trans,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize x_len = (trans == MatrixTranspose::NoTrans) ? n : m;
    const usize y_len = (trans == MatrixTranspose::NoTrans) ? m : n;
    if (x.size() != x_len || y.size() != y_len) return Error{ErrorCode::InvalidArgument};
    if (m == 0 || n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::gemv(
        layout, trans, m, n, alpha, a.data(), lda, x.data(), as<isize>(x.stride(0)), beta, y.data(),
        as<isize>(y.stride(0))
    );
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    return gemv(a, MatrixTranspose::NoTrans, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    StridedMatRef<T> a,
    MatrixTranspose trans,
    StridedVecRef<ScalarOf<T>> x,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    return gemv(a, trans, x, T{1}, T{0}, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemv(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> x,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    return gemv(a, MatrixTranspose::NoTrans, x, T{1}, T{0}, y);
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemv(
    MA a,
    MatrixTranspose trans,
    VX x,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    VY y
) noexcept {
    using T = MatScalarOf<MA>;
    return gemv<T>(StridedMatRef<T>(a), trans, StridedVecRef<T>(x), alpha, beta, MutStridedVecRef<T>(y));
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemv(MA a, VX x, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, VY y) noexcept {
    using T = MatScalarOf<MA>;
    return gemv<T>(StridedMatRef<T>(a), MatrixTranspose::NoTrans, StridedVecRef<T>(x), alpha, beta, MutStridedVecRef<T>(y));
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemv(MA a, MatrixTranspose trans, VX x, VY y) noexcept {
    using T = MatScalarOf<MA>;
    return gemv<T>(StridedMatRef<T>(a), trans, StridedVecRef<T>(x), T{1}, T{0}, MutStridedVecRef<T>(y));
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemv(MA a, VX x, VY y) noexcept {
    using T = MatScalarOf<MA>;
    return gemv<T>(StridedMatRef<T>(a), MatrixTranspose::NoTrans, StridedVecRef<T>(x), T{1}, T{0}, MutStridedVecRef<T>(y));
}

template <LinalgScalar T>
[[nodiscard]] inline Error symv(
    MatRef<T> a,
    MatrixUplo uplo,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (x.size() != n || y.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    blas::symv(uplo, n, alpha, a.data(), n, x.data(), 1, beta, y.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error symv(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    return symv(a, MatrixUplo::Lower, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error symv(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (x.size() != n || y.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::symv(
        layout, uplo, n, alpha, a.data(), lda, x.data(), as<isize>(x.stride(0)), beta, y.data(), as<isize>(y.stride(0))
    );
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error symv(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    return symv(a, MatrixUplo::Lower, x, alpha, beta, y);
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error symv(
    MA a,
    MatrixUplo uplo,
    VX x,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    VY y
) noexcept {
    using T = MatScalarOf<MA>;
    return symv<T>(StridedMatRef<T>(a), uplo, StridedVecRef<T>(x), alpha, beta, MutStridedVecRef<T>(y));
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error symv(MA a, VX x, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, VY y) noexcept {
    using T = MatScalarOf<MA>;
    return symv<T>(StridedMatRef<T>(a), MatrixUplo::Lower, StridedVecRef<T>(x), alpha, beta, MutStridedVecRef<T>(y));
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemv(
    MatRef<T> a,
    MatrixUplo uplo,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (x.size() != n || y.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    blas::hemv(uplo, n, alpha, a.data(), n, x.data(), 1, beta, y.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemv(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutArrayRef<ScalarOf<T>> y
) noexcept {
    return hemv(a, MatrixUplo::Lower, x, alpha, beta, y);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemv(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (x.size() != n || y.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::hemv(
        layout, uplo, n, alpha, a.data(), lda, x.data(), as<isize>(x.stride(0)), beta, y.data(), as<isize>(y.stride(0))
    );
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemv(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedVecRef<ScalarOf<T>> y
) noexcept {
    return hemv(a, MatrixUplo::Lower, x, alpha, beta, y);
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error hemv(
    MA a,
    MatrixUplo uplo,
    VX x,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    VY y
) noexcept {
    using T = MatScalarOf<MA>;
    return hemv<T>(StridedMatRef<T>(a), uplo, StridedVecRef<T>(x), alpha, beta, MutStridedVecRef<T>(y));
}

template <AnyMatView MA, AnyVecView VX, AnyMutVecView VY>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> && IsSame<MatScalarOf<MA>, VecScalarOf<VY>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error hemv(MA a, VX x, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, VY y) noexcept {
    using T = MatScalarOf<MA>;
    return hemv<T>(StridedMatRef<T>(a), MatrixUplo::Lower, StridedVecRef<T>(x), alpha, beta, MutStridedVecRef<T>(y));
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmv(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<ScalarOf<T>> x
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::trmv(uplo, trans, diag, a.rows(), a.data(), a.rows(), x.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmv(MatRef<T> a, MutArrayRef<ScalarOf<T>> x) noexcept {
    return trmv(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, x);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmv(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutStridedVecRef<ScalarOf<T>> x
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::trmv(layout, uplo, trans, diag, a.rows(), a.data(), lda, x.data(), as<isize>(x.stride(0)));
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmv(StridedMatRef<T> a, MutStridedVecRef<ScalarOf<T>> x) noexcept {
    return trmv(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, x);
}

template <AnyMatView MA, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trmv(MA a, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, VX x) noexcept {
    using T = MatScalarOf<MA>;
    return trmv<T>(StridedMatRef<T>(a), uplo, trans, diag, MutStridedVecRef<T>(x));
}

template <AnyMatView MA, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trmv(MA a, VX x) noexcept {
    using T = MatScalarOf<MA>;
    return trmv<T>(StridedMatRef<T>(a), MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, MutStridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsv(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<ScalarOf<T>> x
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::trsv(uplo, trans, diag, a.rows(), a.data(), a.rows(), x.data(), 1);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsv(MatRef<T> a, MutArrayRef<ScalarOf<T>> x) noexcept {
    return trsv(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, x);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsv(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutStridedVecRef<ScalarOf<T>> x
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::trsv(layout, uplo, trans, diag, a.rows(), a.data(), lda, x.data(), as<isize>(x.stride(0)));
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsv(StridedMatRef<T> a, MutStridedVecRef<ScalarOf<T>> x) noexcept {
    return trsv(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, x);
}

template <AnyMatView MA, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trsv(MA a, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, VX x) noexcept {
    using T = MatScalarOf<MA>;
    return trsv<T>(StridedMatRef<T>(a), uplo, trans, diag, MutStridedVecRef<T>(x));
}

template <AnyMatView MA, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!IsSame<MA, MatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trsv(MA a, VX x) noexcept {
    using T = MatScalarOf<MA>;
    return trsv<T>(StridedMatRef<T>(a), MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, MutStridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline Error ger(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutMatRef<T> a
) noexcept {
    if (x.size() != a.rows() || y.size() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::ger(a.rows(), a.cols(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ger(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutStridedMatRef<T> a
) noexcept {
    if (x.size() != a.rows() || y.size() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::ger(layout, a.rows(), a.cols(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), a.data(), lda);
    return Error::ok();
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ger(VX x, VY y, MatScalarOf<MA> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return ger<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, MutStridedMatRef<T>(a));
}

template <LinalgScalar T>
[[nodiscard]] inline Error geru(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutMatRef<T> a
) noexcept {
    if (x.size() != a.rows() || y.size() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::geru(a.rows(), a.cols(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error geru(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutStridedMatRef<T> a
) noexcept {
    if (x.size() != a.rows() || y.size() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::geru(layout, a.rows(), a.cols(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), a.data(), lda);
    return Error::ok();
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error geru(VX x, VY y, MatScalarOf<MA> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return geru<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, MutStridedMatRef<T>(a));
}

template <LinalgScalar T>
[[nodiscard]] inline Error gerc(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutMatRef<T> a
) noexcept {
    if (x.size() != a.rows() || y.size() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::gerc(a.rows(), a.cols(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gerc(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutStridedMatRef<T> a
) noexcept {
    if (x.size() != a.rows() || y.size() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::gerc(layout, a.rows(), a.cols(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), a.data(), lda);
    return Error::ok();
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gerc(VX x, VY y, MatScalarOf<MA> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return gerc<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, MutStridedMatRef<T>(a));
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr(
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    MatrixUplo uplo,
    MutMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::syr(uplo, a.rows(), alpha, x.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr(ArrayRef<ScalarOf<T>> x, ScalarOf<T> alpha, MutMatRef<T> a) noexcept {
    return syr(x, alpha, MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr(
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> alpha,
    MatrixUplo uplo,
    MutStridedMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::syr(layout, uplo, a.rows(), alpha, x.data(), as<isize>(x.stride(0)), a.data(), lda);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr(StridedVecRef<ScalarOf<T>> x, ScalarOf<T> alpha, MutStridedMatRef<T> a) noexcept {
    return syr(x, alpha, MatrixUplo::Lower, a);
}

template <AnyVecView VX, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syr(VX x, MatScalarOf<MA> alpha, MatrixUplo uplo, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return syr<T>(StridedVecRef<T>(x), alpha, uplo, MutStridedMatRef<T>(a));
}

template <AnyVecView VX, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syr(VX x, MatScalarOf<MA> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return syr<T>(StridedVecRef<T>(x), alpha, MatrixUplo::Lower, MutStridedMatRef<T>(a));
}

template <LinalgScalar T>
[[nodiscard]] inline Error her(
    ArrayRef<ScalarOf<T>> x,
    RealOf<T> alpha,
    MatrixUplo uplo,
    MutMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    blas::her(uplo, a.rows(), alpha, x.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her(ArrayRef<ScalarOf<T>> x, RealOf<T> alpha, MutMatRef<T> a) noexcept {
    return her(x, alpha, MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error her(
    StridedVecRef<ScalarOf<T>> x,
    RealOf<T> alpha,
    MatrixUplo uplo,
    MutStridedMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::her(layout, uplo, a.rows(), alpha, x.data(), as<isize>(x.stride(0)), a.data(), lda);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her(StridedVecRef<ScalarOf<T>> x, RealOf<T> alpha, MutStridedMatRef<T> a) noexcept {
    return her(x, alpha, MatrixUplo::Lower, a);
}

template <AnyVecView VX, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error her(VX x, RealOf<MatScalarOf<MA>> alpha, MatrixUplo uplo, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return her<T>(StridedVecRef<T>(x), alpha, uplo, MutStridedMatRef<T>(a));
}

template <AnyVecView VX, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error her(VX x, RealOf<MatScalarOf<MA>> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return her<T>(StridedVecRef<T>(x), alpha, MatrixUplo::Lower, MutStridedMatRef<T>(a));
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MatrixUplo uplo,
    MutMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows() || y.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    blas::syr2(uplo, a.rows(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutMatRef<T> a
) noexcept {
    return syr2(x, y, alpha, MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MatrixUplo uplo,
    MutStridedMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows() || y.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::syr2(layout, uplo, a.rows(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), a.data(), lda);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutStridedMatRef<T> a
) noexcept {
    return syr2(x, y, alpha, MatrixUplo::Lower, a);
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syr2(VX x, VY y, MatScalarOf<MA> alpha, MatrixUplo uplo, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return syr2<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, uplo, MutStridedMatRef<T>(a));
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syr2(VX x, VY y, MatScalarOf<MA> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return syr2<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, MatrixUplo::Lower, MutStridedMatRef<T>(a));
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MatrixUplo uplo,
    MutMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows() || y.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    blas::her2(uplo, a.rows(), alpha, x.data(), 1, y.data(), 1, a.data(), a.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2(
    ArrayRef<ScalarOf<T>> x,
    ArrayRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutMatRef<T> a
) noexcept {
    return her2(x, y, alpha, MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MatrixUplo uplo,
    MutStridedMatRef<T> a
) noexcept {
    if (a.rows() != a.cols() || x.size() != a.rows() || y.size() != a.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize lda = 1;
    if (!detail::extract_blas_layout(a, layout, lda)) return Error{ErrorCode::InvalidArgument};
    blas::her2(layout, uplo, a.rows(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), a.data(), lda);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2(
    StridedVecRef<ScalarOf<T>> x,
    StridedVecRef<ScalarOf<T>> y,
    ScalarOf<T> alpha,
    MutStridedMatRef<T> a
) noexcept {
    return her2(x, y, alpha, MatrixUplo::Lower, a);
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error her2(VX x, VY y, MatScalarOf<MA> alpha, MatrixUplo uplo, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return her2<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, uplo, MutStridedMatRef<T>(a));
}

template <AnyVecView VX, AnyVecView VY, AnyMutMatView MA>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MA>> && IsSame<VecScalarOf<VY>, MatScalarOf<MA>> &&
             (!IsSame<MA, MutMatRef<MatScalarOf<MA>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>> ||
              detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<MA, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error her2(VX x, VY y, MatScalarOf<MA> alpha, MA a) noexcept {
    using T = MatScalarOf<MA>;
    return her2<T>(StridedVecRef<T>(x), StridedVecRef<T>(y), alpha, MatrixUplo::Lower, MutStridedMatRef<T>(a));
}

} // namespace keel::linalg
