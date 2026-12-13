#include "keel/linalg/tensor_manip.h"

#include "keel/algo.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg/blas3.h"
#include "keel/memory.h"
#include "keel/tensor_layout.h"
#include "linalg_internal.h"

namespace keel::linalg {

namespace {

inline constexpr usize kMaxTensorRank = 32u;

[[nodiscard]] usize wrap_shift(i64 k, usize n) noexcept {
    if (n == 0u) return 0u;
    i64 m = k % as<i64>(n);
    if (m < 0) m += as<i64>(n);
    return as<usize>(m);
}

} // namespace

void permute_bytes_nd(
    const void* src,
    void* dst,
    ArrayRef<usize> in_dims,
    ArrayRef<usize> out_dims,
    ArrayRef<i32> perm_1based,
    usize elem_size,
    u32 max_workers
) noexcept {
    keel::unused(max_workers);
    const usize nd = in_dims.size();
    if (nd == 0u || nd > kMaxTensorRank || out_dims.size() != nd || perm_1based.size() != nd) {
        return;
    }
    usize perm_0based[kMaxTensorRank]{};
    for (usize k = 0u; k < nd; ++k) {
        const i32 pk = perm_1based[k];
        if (pk < 1 || as<usize>(pk) > nd) {
            return;
        }
        perm_0based[k] = as<usize>(pk - 1);
    }
    keel::permute_bytes_nd(src, dst, in_dims, ArrayRef<usize>(perm_0based, nd), elem_size);
}

void flip_bytes_bno(
    const void* src,
    void* dst,
    usize b_inner,
    usize n_flip,
    usize o_outer,
    usize elem_size,
    u32 max_workers
) noexcept {
    keel::unused(max_workers);
    keel::flip_bytes_bno(src, dst, b_inner, n_flip, o_outer, elem_size);
}

void tril_bytes_2d(
    const void* src,
    void* dst,
    usize rows,
    usize cols,
    i64 k_offset,
    usize elem_size
) noexcept {
    if (src == nullptr || dst == nullptr || rows == 0u || cols == 0u || elem_size == 0u) {
        return;
    }
    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    keel::mem_zero(d, rows * cols * elem_size);
    for (usize c = 0u; c < cols; ++c) {
        const i64 min_r = as<i64>(c) - k_offset;
        const usize r_start = (min_r <= 0) ? 0u : as<usize>(min_r);
        if (r_start < rows) {
            const usize off = (c * rows + r_start) * elem_size;
            keel::mem_copy(d + off, s + off, (rows - r_start) * elem_size);
        }
    }
}

void triu_bytes_2d(
    const void* src,
    void* dst,
    usize rows,
    usize cols,
    i64 k_offset,
    usize elem_size
) noexcept {
    if (src == nullptr || dst == nullptr || rows == 0u || cols == 0u || elem_size == 0u) {
        return;
    }
    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    keel::mem_zero(d, rows * cols * elem_size);
    for (usize c = 0u; c < cols; ++c) {
        const i64 max_r = as<i64>(c) - k_offset;
        if (max_r >= 0) {
            const usize count = (max_r >= as<i64>(rows)) ? rows : as<usize>(max_r + 1);
            const usize off = c * rows * elem_size;
            keel::mem_copy(d + off, s + off, count * elem_size);
        }
    }
}

void rot90_bytes_2d(
    const void* src,
    void* dst,
    usize src_rows,
    usize src_cols,
    i32 k_mod4,
    usize elem_size
) noexcept {
    if (src == nullptr || dst == nullptr || src_rows == 0u || src_cols == 0u || elem_size == 0u) {
        return;
    }
    i32 km = k_mod4 % 4;
    if (km < 0) km += 4;

    if (km == 0) {
        keel::mem_copy(dst, src, src_rows * src_cols * elem_size);
        return;
    }

    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    if (km == 1) {
        for (usize c = 0u; c < src_cols; ++c) {
            for (usize rr = 0u; rr < src_rows; ++rr) {
                keel::mem_copy(
                    d + (rr * src_cols + (src_cols - 1u - c)) * elem_size,
                    s + (c * src_rows + rr) * elem_size,
                    elem_size);
            }
        }
    } else if (km == 2) {
        for (usize c = 0u; c < src_cols; ++c) {
            for (usize rr = 0u; rr < src_rows; ++rr) {
                keel::mem_copy(
                    d + ((src_cols - 1u - c) * src_rows + (src_rows - 1u - rr)) * elem_size,
                    s + (c * src_rows + rr) * elem_size,
                    elem_size);
            }
        }
    } else {
        for (usize c = 0u; c < src_cols; ++c) {
            for (usize rr = 0u; rr < src_rows; ++rr) {
                keel::mem_copy(
                    d + ((src_rows - 1u - rr) * src_cols + c) * elem_size,
                    s + (c * src_rows + rr) * elem_size,
                    elem_size);
            }
        }
    }
}

void circshift_2d_f64(
    const f64* src,
    f64* dst,
    usize rows,
    usize cols,
    i64 k_row,
    i64 k_col
) noexcept {
    if (src == nullptr || dst == nullptr || rows == 0u || cols == 0u) {
        return;
    }
    const usize sh_r = wrap_shift(k_row, rows);
    const usize sh_c = wrap_shift(k_col, cols);
    for (usize c = 0u; c < cols; ++c) {
        const usize src_c = (c + cols - sh_c) % cols;
        for (usize rr = 0u; rr < rows; ++rr) {
            const usize src_r = (rr + rows - sh_r) % rows;
            dst[c * rows + rr] = src[src_c * rows + src_r];
        }
    }
}

void repmat_3d_f64(
    const f64* src,
    usize r,
    usize c,
    usize p,
    usize m,
    usize n,
    usize q,
    f64* dst
) noexcept {
    if (src == nullptr || dst == nullptr || r == 0u || c == 0u || p == 0u ||
        m == 0u || n == 0u || q == 0u) {
        return;
    }
    const usize out_r = r * m;
    const usize out_c = c * n;
    for (usize src_page = 0u; src_page < p; ++src_page) {
        f64* first_page = dst + src_page * out_r * out_c;
        for (usize c_tile = 0u; c_tile < n; ++c_tile) {
            for (usize col = 0u; col < c; ++col) {
                const f64* col_src = src + src_page * r * c + col * r;
                for (usize r_tile = 0u; r_tile < m; ++r_tile) {
                    f64* col_dst = first_page + (c_tile * c + col) * out_r + r_tile * r;
                    keel::copy_n(col_src, r, col_dst);
                }
            }
        }
        for (usize p_tile = 1u; p_tile < q; ++p_tile) {
            f64* target_page = dst + (p_tile * p + src_page) * out_r * out_c;
            keel::copy_n(first_page, out_r * out_c, target_page);
        }
    }
}

} // namespace keel::linalg
