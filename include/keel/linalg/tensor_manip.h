#pragma once

#include "keel/core.h"
#include "keel/ref.h"

namespace keel::linalg {

// ============================================================================
// POD Byte-Tensor & Array Rearrangement Kernels (Column-Major)
// ============================================================================

/// Permute an N-D column-major POD byte tensor using axis coalescing, 2-D
/// transpose delegation, and cache-blocked parallel tiling.
void permute_bytes_nd(
    const void* src,
    void* dst,
    ArrayRef<usize> in_dims,
    ArrayRef<usize> out_dims,
    ArrayRef<i32> perm_1based,
    usize elem_size,
    u32 max_workers = 6u
) noexcept;

/// Reverse slices along the middle axis of a contiguous `B x N x O` POD tensor.
void flip_bytes_bno(
    const void* src,
    void* dst,
    usize b_inner,
    usize n_flip,
    usize o_outer,
    usize elem_size,
    u32 max_workers = 6u
) noexcept;

/// Copy lower-triangular elements (`col - row <= k_offset`) and zero-fill the rest.
void tril_bytes_2d(
    const void* src,
    void* dst,
    usize rows,
    usize cols,
    i64 k_offset,
    usize elem_size
) noexcept;

/// Copy upper-triangular elements (`col - row >= k_offset`) and zero-fill the rest.
void triu_bytes_2d(
    const void* src,
    void* dst,
    usize rows,
    usize cols,
    i64 k_offset,
    usize elem_size
) noexcept;

/// Rotate a `src_rows x src_cols` column-major POD matrix counterclockwise by `k_mod4 * 90` degrees.
void rot90_bytes_2d(
    const void* src,
    void* dst,
    usize src_rows,
    usize src_cols,
    i32 k_mod4,
    usize elem_size
) noexcept;

/// Circularly shift a 2-D `rows x cols` column-major `f64` matrix by `(k_row, k_col)`.
void circshift_2d_f64(
    const f64* src,
    f64* dst,
    usize rows,
    usize cols,
    i64 k_row,
    i64 k_col
) noexcept;

/// Replicate a `r x c x p` column-major `f64` tensor `m x n x q` times into `(r*m) x (c*n) x (p*q)`.
void repmat_3d_f64(
    const f64* src,
    usize r,
    usize c,
    usize p,
    usize m,
    usize n,
    usize q,
    f64* dst
) noexcept;

} // namespace keel::linalg
