#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level BLAS Level 3 Kernels (Raw Pointers & Leading Dimensions)
// ============================================================================

template <LinalgScalar T>
void gemm(
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void gemm(
    MatrixLayout layout,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void trsm(
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
void trsm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
void trmm(
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
void trmm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
void syrk(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void syrk(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void herk(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    RealOf<T> alpha,
    const T* a,
    usize lda,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void herk(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    RealOf<T> alpha,
    const T* a,
    usize lda,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void syr2k(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void syr2k(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void her2k(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void her2k(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void symm(
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void symm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void hemm(
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void hemm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void gemmt(
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

template <LinalgScalar T>
void gemmt(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept;

/// Out-of-place cache-blocked SIMD + multi-threaded 2D column-major matrix transpose
/// (`[rows x cols] -> [cols x rows]`) for arbitrary fixed-width element sizes (1, 2, 4, 8, 16, ... bytes).
void transpose_bytes_2d(const void* src, void* dst, usize rows, usize cols, usize elem_size) noexcept;

/// Out-of-place cache-blocked 2D column-major complex transpose (`conjugate = false` for A.' or `true` for A').
template <ComplexScalar C>
void transpose_complex_2d(const C* src, C* dst, usize rows, usize cols, bool conjugate = false) noexcept;

template <typename T>
inline void transpose_2d(const T* src, T* dst, usize rows, usize cols) noexcept {
    transpose_bytes_2d(src, dst, rows, cols, sizeof(T));
}

extern template void transpose_complex_2d<c32>(const c32*, c32*, usize, usize, bool) noexcept;
extern template void transpose_complex_2d<c64>(const c64*, c64*, usize, usize, bool) noexcept;

/// Out-of-place multi-threaded 3-D paged column-major transpose (`[rows x cols x pages] -> [cols x rows x pages]`).
void transpose_pages_bytes_3d(
    const void* src,
    void* dst,
    usize rows,
    usize cols,
    usize pages,
    usize elem_size
) noexcept;

/// Out-of-place multi-threaded 3-D paged complex transpose (`conjugate = false` for .' or `true` for ').
template <ComplexScalar C>
void transpose_pages_complex_3d(
    const C* src,
    C* dst,
    usize rows,
    usize cols,
    usize pages,
    bool conjugate = false
) noexcept;

extern template void transpose_pages_complex_3d<c32>(const c32*, c32*, usize, usize, usize, bool) noexcept;
extern template void transpose_pages_complex_3d<c64>(const c64*, c64*, usize, usize, usize, bool) noexcept;

/// Batched N-D column-major matrix multiply with numpy/array-style singleton batch broadcasting.
/// Computes C[..., p] = op(A[..., p]) * op(B[..., p]) across all broadcast output pages.
template <LinalgScalar T>
void gemm_batched_nd(
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    ArrayRef<usize> a_batch,
    const T* b,
    usize ldb,
    ArrayRef<usize> b_batch,
    T* c,
    usize ldc,
    ArrayRef<usize> out_batch
) noexcept;

extern template void gemm_batched_nd<f32>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const f32*, usize, ArrayRef<usize>, const f32*, usize, ArrayRef<usize>, f32*, usize, ArrayRef<usize>
) noexcept;
extern template void gemm_batched_nd<f64>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const f64*, usize, ArrayRef<usize>, const f64*, usize, ArrayRef<usize>, f64*, usize, ArrayRef<usize>
) noexcept;
extern template void gemm_batched_nd<c32>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const c32*, usize, ArrayRef<usize>, const c32*, usize, ArrayRef<usize>, c32*, usize, ArrayRef<usize>
) noexcept;
extern template void gemm_batched_nd<c64>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const c64*, usize, ArrayRef<usize>, const c64*, usize, ArrayRef<usize>, c64*, usize, ArrayRef<usize>
) noexcept;

/// Fused `(A * B) .* C` reduction along `dim` (`dim == 1` sums rows -> 1 x N; `dim == 2` sums cols -> M x 1).
template <LinalgScalar T>
void matmul_mul_sum_dim(
    const T* a,
    const T* b,
    const T* c,
    T* out,
    usize m,
    usize k,
    usize n,
    i32 dim
) noexcept;

extern template void matmul_mul_sum_dim<f32>(
    const f32*, const f32*, const f32*, f32*, usize, usize, usize, i32
) noexcept;
extern template void matmul_mul_sum_dim<f64>(
    const f64*, const f64*, const f64*, f64*, usize, usize, usize, i32
) noexcept;
extern template void matmul_mul_sum_dim<c32>(
    const c32*, const c32*, const c32*, c32*, usize, usize, usize, i32
) noexcept;
extern template void matmul_mul_sum_dim<c64>(
    const c64*, const c64*, const c64*, c64*, usize, usize, usize, i32
) noexcept;

extern template void gemm<f32>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void gemm<f64>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void gemm<c32>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void gemm<c64>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void gemm<f32>(
    MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, f32, const f32*, usize, const f32*, usize, f32,
    f32*, usize
) noexcept;
extern template void gemm<f64>(
    MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, f64, const f64*, usize, const f64*, usize, f64,
    f64*, usize
) noexcept;
extern template void gemm<c32>(
    MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, c32, const c32*, usize, const c32*, usize, c32,
    c32*, usize
) noexcept;
extern template void gemm<c64>(
    MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, c64, const c64*, usize, const c64*, usize, c64,
    c64*, usize
) noexcept;

extern template void trsm<f32>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize
) noexcept;
extern template void trsm<f64>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize
) noexcept;
extern template void trsm<c32>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize
) noexcept;
extern template void trsm<c64>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize
) noexcept;

extern template void trsm<f32>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize
) noexcept;
extern template void trsm<f64>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize
) noexcept;
extern template void trsm<c32>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize
) noexcept;
extern template void trsm<c64>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize
) noexcept;

extern template void trmm<f32>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize
) noexcept;
extern template void trmm<f64>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize
) noexcept;
extern template void trmm<c32>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize
) noexcept;
extern template void trmm<c64>(
    MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize
) noexcept;

extern template void trmm<f32>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize
) noexcept;
extern template void trmm<f64>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize
) noexcept;
extern template void trmm<c32>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize
) noexcept;
extern template void trmm<c64>(
    MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize
) noexcept;

extern template void syrk<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
extern template void syrk<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
extern template void syrk<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, c32, c32*, usize) noexcept;
extern template void syrk<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, c64, c64*, usize) noexcept;

extern template void syrk<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void syrk<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void syrk<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void syrk<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void herk<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
extern template void herk<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
extern template void herk<c32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const c32*, usize, f32, c32*, usize) noexcept;
extern template void herk<c64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const c64*, usize, f64, c64*, usize) noexcept;

extern template void herk<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void herk<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void herk<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const c32*, usize, f32, c32*, usize
) noexcept;
extern template void herk<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const c64*, usize, f64, c64*, usize
) noexcept;

extern template void syr2k<f32>(
    MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void syr2k<f64>(
    MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void syr2k<c32>(
    MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void syr2k<c64>(
    MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void syr2k<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void syr2k<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void syr2k<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void syr2k<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void her2k<f32>(
    MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void her2k<f64>(
    MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void her2k<c32>(
    MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, f32, c32*, usize
) noexcept;
extern template void her2k<c64>(
    MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, f64, c64*, usize
) noexcept;

extern template void her2k<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void her2k<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void her2k<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, f32, c32*, usize
) noexcept;
extern template void her2k<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, f64, c64*, usize
) noexcept;

extern template void symm<f32>(
    MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void symm<f64>(
    MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void symm<c32>(
    MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void symm<c64>(
    MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void symm<f32>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void symm<f64>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void symm<c32>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void symm<c64>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void hemm<f32>(
    MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void hemm<f64>(
    MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void hemm<c32>(
    MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void hemm<c64>(
    MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void hemm<f32>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void hemm<f64>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void hemm<c32>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void hemm<c64>(
    MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void gemmt<f32>(
    MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize
) noexcept;
extern template void gemmt<f64>(
    MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize
) noexcept;
extern template void gemmt<c32>(
    MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize
) noexcept;
extern template void gemmt<c64>(
    MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize
) noexcept;

extern template void gemmt<f32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize,
    f32, f32*, usize
) noexcept;
extern template void gemmt<f64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize,
    f64, f64*, usize
) noexcept;
extern template void gemmt<c32>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize,
    c32, c32*, usize
) noexcept;
extern template void gemmt<c64>(
    MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize,
    c64, c64*, usize
) noexcept;

} // namespace keel::linalg::blas

namespace keel::linalg {

namespace detail {

template <LinalgScalar T>
[[nodiscard]] constexpr bool extract_transposable_layout(
    StridedMatRef<T> m,
    MatrixLayout target_layout,
    MatrixTranspose& io_trans,
    usize& out_ld
) noexcept {
    if (extract_specific_layout(m, target_layout, out_ld)) {
        return true;
    }
    const MatrixLayout alt_layout =
        (target_layout == MatrixLayout::ColMajor) ? MatrixLayout::RowMajor : MatrixLayout::ColMajor;
    if (!extract_specific_layout(m, alt_layout, out_ld)) {
        return false;
    }
    if constexpr (ComplexScalar<T>) {
        if (io_trans == MatrixTranspose::ConjTrans) {
            return false;
        }
    }
    io_trans = (io_trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
    return true;
}

} // namespace detail

// ============================================================================
// Safe Application-Level BLAS Level 3 (MatRef / MutMatRef & StridedMatRef)
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Error gemm(
    MatRef<T> a,
    MatrixTranspose trans_a,
    MatRef<ScalarOf<T>> b,
    MatrixTranspose trans_b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    const usize m = (trans_a == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k_a = (trans_a == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    const usize k_b = (trans_b == MatrixTranspose::NoTrans) ? b.rows() : b.cols();
    const usize n = (trans_b == MatrixTranspose::NoTrans) ? b.cols() : b.rows();
    if (k_a != k_b || c.rows() != m || c.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (m == 0 || n == 0) return Error::ok();
    blas::gemm(trans_a, trans_b, m, n, k_a, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemm(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return gemm(a, MatrixTranspose::NoTrans, b, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemm(
    StridedMatRef<T> a,
    MatrixTranspose trans_a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixTranspose trans_b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    const usize m = (trans_a == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k_a = (trans_a == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    const usize k_b = (trans_b == MatrixTranspose::NoTrans) ? b.rows() : b.cols();
    const usize n = (trans_b == MatrixTranspose::NoTrans) ? b.cols() : b.rows();
    if (k_a != k_b || c.rows() != m || c.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (m == 0 || n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc)) return Error{ErrorCode::InvalidArgument};
    MatrixTranspose ta = trans_a;
    MatrixTranspose tb = trans_b;
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_transposable_layout(a, layout, ta, lda) ||
        !detail::extract_transposable_layout(b, layout, tb, ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::gemm(layout, ta, tb, m, n, k_a, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemm(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return gemm(a, MatrixTranspose::NoTrans, b, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemm(
    MA a,
    MatrixTranspose trans_a,
    MB b,
    MatrixTranspose trans_b,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return gemm<T>(StridedMatRef<T>(a), trans_a, StridedMatRef<T>(b), trans_b, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemm(MA a, MB b, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return gemm<T>(
        StridedMatRef<T>(a), MatrixTranspose::NoTrans, StridedMatRef<T>(b), MatrixTranspose::NoTrans, alpha, beta,
        MutStridedMatRef<T>(c)
    );
}

/// Matrix-matrix product `C = op(A) * op(B)`.
template <LinalgScalar T>
[[nodiscard]] inline Error matmul(
    MatRef<T> a,
    MatrixTranspose trans_a,
    MatRef<ScalarOf<T>> b,
    MatrixTranspose trans_b,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return gemm(a, trans_a, b, trans_b, T{1}, T{0}, c);
}

/// Matrix-matrix product `C = A * B`.
template <LinalgScalar T>
[[nodiscard]] inline Error matmul(MatRef<T> a, MatRef<ScalarOf<T>> b, MutMatRef<ScalarOf<T>> c) noexcept {
    return gemm(a, MatrixTranspose::NoTrans, b, MatrixTranspose::NoTrans, T{1}, T{0}, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error matmul(
    StridedMatRef<T> a,
    MatrixTranspose trans_a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixTranspose trans_b,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return gemm(a, trans_a, b, trans_b, T{1}, T{0}, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error matmul(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return gemm(a, MatrixTranspose::NoTrans, b, MatrixTranspose::NoTrans, T{1}, T{0}, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error matmul(MA a, MatrixTranspose trans_a, MB b, MatrixTranspose trans_b, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return gemm<T>(StridedMatRef<T>(a), trans_a, StridedMatRef<T>(b), trans_b, T{1}, T{0}, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error matmul(MA a, MB b, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return gemm<T>(
        StridedMatRef<T>(a), MatrixTranspose::NoTrans, StridedMatRef<T>(b), MatrixTranspose::NoTrans, T{1}, T{0},
        MutStridedMatRef<T>(c)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsm(
    MatRef<T> a,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    ScalarOf<T> alpha,
    MutMatRef<ScalarOf<T>> b
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize expected = (side == MatrixSide::Left) ? b.rows() : b.cols();
    if (a.rows() != expected) return Error{ErrorCode::InvalidArgument};
    if (b.empty()) return Error::ok();
    blas::trsm(side, uplo, trans, diag, b.rows(), b.cols(), alpha, a.data(), a.rows(), b.data(), b.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsm(MatRef<T> a, ScalarOf<T> alpha, MutMatRef<ScalarOf<T>> b) noexcept {
    return trsm(a, MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, alpha, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsm(
    StridedMatRef<T> a,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    ScalarOf<T> alpha,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize expected = (side == MatrixSide::Left) ? b.rows() : b.cols();
    if (a.rows() != expected) return Error{ErrorCode::InvalidArgument};
    if (b.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldb = 1;
    usize lda = 1;
    if (!detail::extract_blas_layout(b.as_ref(), layout, ldb) || !detail::extract_specific_layout(a, layout, lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::trsm(layout, side, uplo, trans, diag, b.rows(), b.cols(), alpha, a.data(), lda, b.data(), ldb);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsm(StridedMatRef<T> a, ScalarOf<T> alpha, MutStridedMatRef<ScalarOf<T>> b) noexcept {
    return trsm(a, MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, alpha, b);
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trsm(
    MA a,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MatScalarOf<MA> alpha,
    MB b
) noexcept {
    using T = MatScalarOf<MA>;
    return trsm<T>(StridedMatRef<T>(a), side, uplo, trans, diag, alpha, MutStridedMatRef<T>(b));
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trsm(MA a, MatScalarOf<MA> alpha, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return trsm<T>(
        StridedMatRef<T>(a), MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, alpha,
        MutStridedMatRef<T>(b)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmm(
    MatRef<T> a,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    ScalarOf<T> alpha,
    MutMatRef<ScalarOf<T>> b
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize expected = (side == MatrixSide::Left) ? b.rows() : b.cols();
    if (a.rows() != expected) return Error{ErrorCode::InvalidArgument};
    if (b.empty()) return Error::ok();
    blas::trmm(side, uplo, trans, diag, b.rows(), b.cols(), alpha, a.data(), a.rows(), b.data(), b.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmm(MatRef<T> a, ScalarOf<T> alpha, MutMatRef<ScalarOf<T>> b) noexcept {
    return trmm(a, MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, alpha, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmm(
    StridedMatRef<T> a,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    ScalarOf<T> alpha,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize expected = (side == MatrixSide::Left) ? b.rows() : b.cols();
    if (a.rows() != expected) return Error{ErrorCode::InvalidArgument};
    if (b.empty()) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldb = 1;
    usize lda = 1;
    if (!detail::extract_blas_layout(b.as_ref(), layout, ldb) || !detail::extract_specific_layout(a, layout, lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::trmm(layout, side, uplo, trans, diag, b.rows(), b.cols(), alpha, a.data(), lda, b.data(), ldb);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmm(StridedMatRef<T> a, ScalarOf<T> alpha, MutStridedMatRef<ScalarOf<T>> b) noexcept {
    return trmm(a, MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, alpha, b);
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trmm(
    MA a,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MatScalarOf<MA> alpha,
    MB b
) noexcept {
    using T = MatScalarOf<MA>;
    return trmm<T>(StridedMatRef<T>(a), side, uplo, trans, diag, alpha, MutStridedMatRef<T>(b));
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error trmm(MA a, MatScalarOf<MA> alpha, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return trmm<T>(
        StridedMatRef<T>(a), MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, alpha,
        MutStridedMatRef<T>(b)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error syrk(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    blas::syrk(uplo, trans, n, k, alpha, a.data(), a.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syrk(MatRef<T> a, ScalarOf<T> alpha, ScalarOf<T> beta, MutMatRef<ScalarOf<T>> c) noexcept {
    return syrk(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error syrk(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    MatrixTranspose ta = trans;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) ||
        !detail::extract_transposable_layout(a, layout, ta, lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::syrk(layout, uplo, ta, n, k, alpha, a.data(), lda, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syrk(
    StridedMatRef<T> a,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return syrk(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syrk(
    MA a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return syrk<T>(StridedMatRef<T>(a), uplo, trans, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syrk(MA a, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return syrk<T>(StridedMatRef<T>(a), MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, MutStridedMatRef<T>(c));
}

template <LinalgScalar T>
[[nodiscard]] inline Error herk(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    RealOf<T> alpha,
    RealOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    blas::herk(uplo, trans, n, k, alpha, a.data(), a.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error herk(MatRef<T> a, RealOf<T> alpha, RealOf<T> beta, MutMatRef<ScalarOf<T>> c) noexcept {
    return herk(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error herk(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    RealOf<T> alpha,
    RealOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) || !detail::extract_specific_layout(a, layout, lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::herk(layout, uplo, trans, n, k, alpha, a.data(), lda, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error herk(
    StridedMatRef<T> a,
    RealOf<T> alpha,
    RealOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return herk(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error herk(
    MA a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    RealOf<MatScalarOf<MA>> alpha,
    RealOf<MatScalarOf<MA>> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return herk<T>(StridedMatRef<T>(a), uplo, trans, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error herk(MA a, RealOf<MatScalarOf<MA>> alpha, RealOf<MatScalarOf<MA>> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return herk<T>(StridedMatRef<T>(a), MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, MutStridedMatRef<T>(c));
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2k(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MatrixUplo uplo,
    MatrixTranspose trans,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols() || a.rows() != b.rows() || a.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    blas::syr2k(uplo, trans, n, k, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2k(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return syr2k(a, b, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2k(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixUplo uplo,
    MatrixTranspose trans,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols() || a.rows() != b.rows() || a.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) ||
        !detail::extract_specific_layout(a, layout, lda) ||
        !detail::extract_specific_layout(b, layout, ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::syr2k(layout, uplo, trans, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syr2k(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return syr2k(a, b, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syr2k(
    MA a,
    MB b,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return syr2k<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), uplo, trans, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error syr2k(MA a, MB b, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return syr2k<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta,
        MutStridedMatRef<T>(c)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2k(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MatrixUplo uplo,
    MatrixTranspose trans,
    ScalarOf<T> alpha,
    RealOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols() || a.rows() != b.rows() || a.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    blas::her2k(uplo, trans, n, k, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2k(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    RealOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return her2k(a, b, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2k(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixUplo uplo,
    MatrixTranspose trans,
    ScalarOf<T> alpha,
    RealOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols() || a.rows() != b.rows() || a.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) ||
        !detail::extract_specific_layout(a, layout, lda) ||
        !detail::extract_specific_layout(b, layout, ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::her2k(layout, uplo, trans, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error her2k(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    RealOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return her2k(a, b, MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error her2k(
    MA a,
    MB b,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatScalarOf<MA> alpha,
    RealOf<MatScalarOf<MA>> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return her2k<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), uplo, trans, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error her2k(MA a, MB b, MatScalarOf<MA> alpha, RealOf<MatScalarOf<MA>> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return her2k<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), MatrixUplo::Upper, MatrixTranspose::NoTrans, alpha, beta,
        MutStridedMatRef<T>(c)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error symm(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MatrixSide side,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize m = b.rows();
    const usize n = b.cols();
    const usize expected = (side == MatrixSide::Left) ? m : n;
    if (a.rows() != expected || c.rows() != m || c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    blas::symm(side, uplo, m, n, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error symm(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return symm(a, b, MatrixSide::Left, MatrixUplo::Lower, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error symm(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixSide side,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize m = b.rows();
    const usize n = b.cols();
    const usize expected = (side == MatrixSide::Left) ? m : n;
    if (a.rows() != expected || c.rows() != m || c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) ||
        !detail::extract_specific_layout(a, layout, lda) ||
        !detail::extract_specific_layout(b, layout, ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::symm(layout, side, uplo, m, n, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error symm(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return symm(a, b, MatrixSide::Left, MatrixUplo::Lower, alpha, beta, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error symm(
    MA a,
    MB b,
    MatrixSide side,
    MatrixUplo uplo,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return symm<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), side, uplo, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error symm(MA a, MB b, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return symm<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), MatrixSide::Left, MatrixUplo::Lower, alpha, beta, MutStridedMatRef<T>(c)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemm(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MatrixSide side,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize m = b.rows();
    const usize n = b.cols();
    const usize expected = (side == MatrixSide::Left) ? m : n;
    if (a.rows() != expected || c.rows() != m || c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    blas::hemm(side, uplo, m, n, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemm(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return hemm(a, b, MatrixSide::Left, MatrixUplo::Lower, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemm(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixSide side,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize m = b.rows();
    const usize n = b.cols();
    const usize expected = (side == MatrixSide::Left) ? m : n;
    if (a.rows() != expected || c.rows() != m || c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) ||
        !detail::extract_specific_layout(a, layout, lda) ||
        !detail::extract_specific_layout(b, layout, ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::hemm(layout, side, uplo, m, n, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemm(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return hemm(a, b, MatrixSide::Left, MatrixUplo::Lower, alpha, beta, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error hemm(
    MA a,
    MB b,
    MatrixSide side,
    MatrixUplo uplo,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return hemm<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), side, uplo, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error hemm(MA a, MB b, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return hemm<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), MatrixSide::Left, MatrixUplo::Lower, alpha, beta, MutStridedMatRef<T>(c)
    );
}

/// Triangular-output matrix product `tri(C) = alpha * op(A) * op(B) + beta * tri(C)` (updates only `uplo` triangle).
template <LinalgScalar T>
[[nodiscard]] inline Error gemmt(
    MatRef<T> a,
    MatrixTranspose trans_a,
    MatRef<ScalarOf<T>> b,
    MatrixTranspose trans_b,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n_a = (trans_a == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k_a = (trans_a == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    const usize k_b = (trans_b == MatrixTranspose::NoTrans) ? b.rows() : b.cols();
    const usize n_b = (trans_b == MatrixTranspose::NoTrans) ? b.cols() : b.rows();
    if (n_a != n_b || k_a != k_b || c.rows() != n_a) return Error{ErrorCode::InvalidArgument};
    if (n_a == 0) return Error::ok();
    blas::gemmt(uplo, trans_a, trans_b, n_a, k_a, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemmt(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutMatRef<ScalarOf<T>> c
) noexcept {
    return gemmt(a, MatrixTranspose::NoTrans, b, MatrixTranspose::NoTrans, uplo, alpha, beta, c);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemmt(
    StridedMatRef<T> a,
    MatrixTranspose trans_a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixTranspose trans_b,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    if (c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n_a = (trans_a == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k_a = (trans_a == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    const usize k_b = (trans_b == MatrixTranspose::NoTrans) ? b.rows() : b.cols();
    const usize n_b = (trans_b == MatrixTranspose::NoTrans) ? b.cols() : b.rows();
    if (n_a != n_b || k_a != k_b || c.rows() != n_a) return Error{ErrorCode::InvalidArgument};
    if (n_a == 0) return Error::ok();
    MatrixLayout layout = MatrixLayout::ColMajor;
    usize ldc = 1;
    usize lda = 1;
    usize ldb = 1;
    MatrixTranspose ta = trans_a;
    MatrixTranspose tb = trans_b;
    if (!detail::extract_blas_layout(c.as_ref(), layout, ldc) ||
        !detail::extract_transposable_layout(a, layout, ta, lda) ||
        !detail::extract_transposable_layout(b, layout, tb, ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::gemmt(layout, uplo, ta, tb, n_a, k_a, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gemmt(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MatrixUplo uplo,
    ScalarOf<T> alpha,
    ScalarOf<T> beta,
    MutStridedMatRef<ScalarOf<T>> c
) noexcept {
    return gemmt(a, MatrixTranspose::NoTrans, b, MatrixTranspose::NoTrans, uplo, alpha, beta, c);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemmt(
    MA a,
    MatrixTranspose trans_a,
    MB b,
    MatrixTranspose trans_b,
    MatrixUplo uplo,
    MatScalarOf<MA> alpha,
    MatScalarOf<MA> beta,
    MC c
) noexcept {
    using T = MatScalarOf<MA>;
    return gemmt<T>(StridedMatRef<T>(a), trans_a, StridedMatRef<T>(b), trans_b, uplo, alpha, beta, MutStridedMatRef<T>(c));
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gemmt(MA a, MB b, MatrixUplo uplo, MatScalarOf<MA> alpha, MatScalarOf<MA> beta, MC c) noexcept {
    using T = MatScalarOf<MA>;
    return gemmt<T>(
        StridedMatRef<T>(a), MatrixTranspose::NoTrans, StridedMatRef<T>(b), MatrixTranspose::NoTrans, uplo, alpha, beta,
        MutStridedMatRef<T>(c)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error transpose(MatRef<T> src, MutMatRef<T> dst, bool conjugate = false) noexcept {
    if (dst.rows() != src.cols() || dst.cols() != src.rows()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if constexpr (ComplexScalar<T>) {
        blas::transpose_complex_2d<T>(src.data(), dst.data(), src.rows(), src.cols(), conjugate);
    } else {
        keel::unused(conjugate);
        blas::transpose_2d<T>(src.data(), dst.data(), src.rows(), src.cols());
    }
    return Error::ok();
}

} // namespace keel::linalg
