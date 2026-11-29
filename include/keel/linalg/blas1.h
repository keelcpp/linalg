#pragma once

#include "keel/linalg/types.h"

namespace keel::linalg {

// ============================================================================
// BLAS Level 1 (Vector Operations)
// ============================================================================

/// y = alpha * x + y (f64).
void axpy(usize n, f64 alpha, const f64* x, f64* y) noexcept;

/// y = alpha * x + y (c64).
void axpy(usize n, c64 alpha, const c64* x, c64* y) noexcept;

/// Real dot product: sum_{i=0}^{n-1} x[i] * y[i].
[[nodiscard]] f64 dot(usize n, const f64* x, const f64* y) noexcept;

/// Conjugate complex dot product: sum_{i=0}^{n-1} conj(x[i]) * y[i].
[[nodiscard]] c64 dotc(usize n, const c64* x, const c64* y) noexcept;

/// Unconjugated complex dot product: sum_{i=0}^{n-1} x[i] * y[i].
[[nodiscard]] c64 dotu(usize n, const c64* x, const c64* y) noexcept;

/// Overflow-safe Euclidean 2-norm ||x||_2 (f64).
[[nodiscard]] f64 nrm2(usize n, const f64* x) noexcept;

/// Overflow-safe Euclidean 2-norm ||x||_2 (c64).
[[nodiscard]] f64 nrm2(usize n, const c64* x) noexcept;

/// x = alpha * x (f64).
void scal(usize n, f64 alpha, f64* x) noexcept;

/// x = alpha * x (c64).
void scal(usize n, c64 alpha, c64* x) noexcept;

} // namespace keel::linalg
