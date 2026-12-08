#pragma once

#include "keel/arena.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/ref.h"

namespace keel::linalg {

// ============================================================================
// Standard Test & Structured Matrices (Column-Major)
// ============================================================================

/// Populate square `n x n` magic square in `out` (no-op if empty or non-square).
void magic_square(MutMatRef<f64> out, Allocator* alloc = nullptr) noexcept;

/// Populate Hilbert matrix `out(i, j) = 1 / (i + j + 1)`.
void hilbert(MutMatRef<f64> out) noexcept;

/// Populate exact/closed-form inverse Hilbert matrix in square `out` (no-op if empty or non-square).
void inv_hilbert(MutMatRef<f64> out) noexcept;

/// Populate symmetric Pascal matrix `out(i, j) = C(i + j, i)` in square `out` (no-op if empty or non-square).
void pascal_symmetric(MutMatRef<f64> out) noexcept;

/// Populate symmetric tridiagonal Wilkinson eigenvalue test matrix in square `out` (no-op if empty or non-square).
void wilkinson(MutMatRef<f64> out) noexcept;

/// Returns `true` if `n` is a supported Hadamard order (`0`, `1`, or `2^k * {1, 12, 20}`).
[[nodiscard]] bool is_valid_hadamard_order(usize n) noexcept;

/// Populate Hadamard matrix of order `n` in square `out`; returns `InvalidArgument` if non-square or unsupported order.
[[nodiscard]] Error hadamard(MutMatRef<f64> out) noexcept;

/// Populate the classic 8x8 Rosser symmetric eigenvalue test matrix (no-op unless `out` is 8x8).
void rosser(MutMatRef<f64> out) noexcept;

/// Populate `n x n` Vandermonde matrix `out(i, j) = v[i]^(n - 1 - j)` where `n = v.size()`.
void vandermonde(ArrayRef<f64> v, MutMatRef<f64> out) noexcept;

/// Populate `(pn - 1) x (pn - 1)` companion matrix of `poly_coeffs`; returns `InvalidArgument` on zero leading coeff or shape mismatch.
[[nodiscard]] Error companion(ArrayRef<f64> poly_coeffs, MutMatRef<f64> out) noexcept;

/// Populate Toeplitz matrix from first column `col` and first row `row` (symmetric from `col` when `row` is empty).
void toeplitz(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f64> out) noexcept;
void toeplitz_f64_to_f32(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f32> out) noexcept;
void toeplitz_complex(ArrayRef<c64> col, ArrayRef<c64> row, bool hermitian_single_arg, MutMatRef<c64> out) noexcept;

/// Populate Hankel matrix from first column `col` and last row `row` (zero-filled below anti-diagonal when `row` is empty).
void hankel(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f64> out) noexcept;
void hankel_f64_to_f32(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f32> out) noexcept;
void hankel_complex(ArrayRef<c64> col, ArrayRef<c64> row, MutMatRef<c64> out) noexcept;

/// Evaluate the 2-variable peaks surface on an `n x n` grid over `[-3, 3] x [-3, 3]` (no-op if empty or non-square).
void peaks_surface(MutMatRef<f64> out) noexcept;

/// Populate `(n+1) x (n+1)` coordinate matrices of the unit sphere.
void sphere_grid(usize n, MutMatRef<f64> x_out, MutMatRef<f64> y_out, MutMatRef<f64> z_out) noexcept;

/// Populate `radii.size() x (n+1)` coordinate matrices of a cylinder with profile `radii`.
void cylinder_grid(ArrayRef<f64> radii, usize n, MutMatRef<f64> x_out, MutMatRef<f64> y_out, MutMatRef<f64> z_out) noexcept;

/// Populate `(n+1) x (n+1)` coordinate matrices of an ellipsoid centered at `(xc, yc, zc)` with semi-axes `(xr, yr, zr)`.
void ellipsoid_grid(
    f64 xc,
    f64 yc,
    f64 zc,
    f64 xr,
    f64 yr,
    f64 zr,
    usize n,
    MutMatRef<f64> x_out,
    MutMatRef<f64> y_out,
    MutMatRef<f64> z_out
) noexcept;

// ============================================================================
// Diagonal Construction & Extraction Helpers
// ============================================================================

/// Returns the number of elements on the `k`-th diagonal of a `rows x cols` matrix.
[[nodiscard]] inline usize diag_length(usize rows, usize cols, i32 k) noexcept {
    const i64 ak_signed = (k < 0) ? -as<i64>(k) : as<i64>(k);
    const usize ak = as<usize>(ak_signed);
    const usize row0 = (k >= 0) ? usize{0} : ak;
    const usize col0 = (k >= 0) ? ak : usize{0};
    if (row0 < rows && col0 < cols) {
        return keel::min(rows - row0, cols - col0);
    }
    return usize{0};
}

/// Zero-fills square `out` of size `(v.size() + |k|) x (v.size() + |k|)` and places `v` on diagonal `k`.
template <typename T>
inline void diag_from_vec(ArrayRef<T> v, i32 k, MutMatRef<T> out) noexcept {
    const usize n = v.size();
    const i64 ak_signed = (k < 0) ? -as<i64>(k) : as<i64>(k);
    const usize ak = as<usize>(ak_signed);
    const usize m = n + ak;
    if (m == 0u || out.rows() != m || out.cols() != m) {
        return;
    }
    out.fill(T{});
    for (usize i = 0u; i < n; ++i) {
        const usize row = (k >= 0) ? i : (i + ak);
        const usize col = (k >= 0) ? (i + ak) : i;
        out(row, col) = v[i];
    }
}

/// Extracts the `k`-th diagonal of `a` into `out` (`out.size() >= diag_length(a.rows(), a.cols(), k)`).
template <typename T>
inline void diag_extract(MatRef<T> a, i32 k, MutArrayRef<T> out) noexcept {
    const usize rows = a.rows();
    const usize cols = a.cols();
    const usize len = diag_length(rows, cols, k);
    if (len == 0u || out.size() < len) {
        return;
    }
    const i64 ak_signed = (k < 0) ? -as<i64>(k) : as<i64>(k);
    const usize ak = as<usize>(ak_signed);
    const usize row0 = (k >= 0) ? usize{0} : ak;
    const usize col0 = (k >= 0) ? ak : usize{0};
    for (usize i = 0u; i < len; ++i) {
        out[i] = a(row0 + i, col0 + i);
    }
}

} // namespace keel::linalg
