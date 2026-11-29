#pragma once

#include "keel/function_ref.h"
#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Matrix Functions and Sylvester Equation (Column-Major)
// ============================================================================

/// Matrix exponential exp(A) for n x n matrix via scaling-and-squaring Pade(6) (f64).
/// Returns false if the Pade denominator matrix is singular.
[[nodiscard]] bool expm(const f64* A, usize n, f64* X, Allocator* alloc = nullptr) noexcept;

/// Matrix exponential exp(A) for n x n matrix via scaling-and-squaring Pade(6) (c64).
[[nodiscard]] bool expm(const c64* A, usize n, c64* X, Allocator* alloc = nullptr) noexcept;

/// Principal matrix square root sqrt(A) for n x n matrix via complex Schur + Bjorck-Hammarling (c64).
/// Returns false if the underlying Schur decomposition fails to converge.
[[nodiscard]] bool sqrtm(const c64* A, usize n, c64* X, Allocator* alloc = nullptr) noexcept;

/// Principal matrix logarithm log(A) for n x n matrix via complex Schur + inverse scaling-and-squaring (c64).
/// Returns false if the underlying Schur decomposition fails to converge.
[[nodiscard]] bool logm(const c64* A, usize n, c64* X, Allocator* alloc = nullptr) noexcept;

/// General matrix function f(A) for n x n matrix via complex Schur + Parlett recurrence (c64).
/// Returns false if the underlying Schur decomposition fails to converge.
[[nodiscard]] bool funm(const c64* A, usize n, FunctionRef<c64(c64)> f, c64* X, Allocator* alloc = nullptr) noexcept;

/// Solve the Sylvester equation A * X + X * B = C via Bartels-Stewart (complex Schur) (c64).
///   A : m x m, B : n x n, C : m x n, X : m x n (column-major).
/// Returns false if Schur decomposition fails to converge.
[[nodiscard]] bool sylvester(const c64* A, usize m, const c64* B, usize n, const c64* C, c64* X,
                             Allocator* alloc = nullptr) noexcept;

/// Action of the matrix exponential exp(t * A) * v via Arnoldi Krylov projection (f64).
///   A : n x n, v : length n, out : length n.
/// Returns false if the projected Pade solve fails.
[[nodiscard]] bool expmv(f64 t, const f64* A, usize n, const f64* v, f64* out, Allocator* alloc = nullptr) noexcept;

} // namespace keel::linalg
