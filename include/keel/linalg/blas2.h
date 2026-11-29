#pragma once

#include "keel/linalg/types.h"

namespace keel::linalg {

// ============================================================================
// BLAS Level 2 (Matrix-Vector Operations, Column-Major)
// ============================================================================

/// y = alpha * A * x + beta * y (A is m x n column-major with leading dim lda).
void gemv(usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, usize incx, f64 beta, f64* y,
          usize incy) noexcept;

/// y = alpha * op(A) * x + beta * y (A is m x n column-major with leading dim lda).
void gemv(MatrixTranspose trans, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, usize incx,
          f64 beta, f64* y, usize incy) noexcept;

/// y = alpha * A * x + beta * y (A is m x n column-major with leading dim lda, c64).
void gemv(usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx, c64 beta, c64* y,
          usize incy) noexcept;

/// y = alpha * op(A) * x + beta * y (A is m x n column-major with leading dim lda, c64).
void gemv(MatrixTranspose trans, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx,
          c64 beta, c64* y, usize incy) noexcept;

/// Rank-1 update: A = alpha * x * y^T + A (A is m x n column-major).
void ger(usize m, usize n, f64 alpha, const f64* x, usize incx, const f64* y, usize incy, f64* A, usize lda) noexcept;

} // namespace keel::linalg
