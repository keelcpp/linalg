#include "keel/linalg/tensor_manip.h"

#include "keel/algo.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg/blas3.h"
#include "keel/memory.h"
#include "linalg_internal.h"

namespace keel::linalg {

namespace {

inline constexpr usize kMaxTensorRank = 32u;
inline constexpr usize kPermuteParallelBytes = 256u * 1024u;
inline constexpr usize kFlipParallelBytes = 256u * 1024u;

template <typename Elem, usize kTile>
void permute_blocked_nd_typed(
    const Elem* src,
    Elem* dst,
    const usize* c_dim,
    const usize* c_in_stride,
    const usize* c_out_stride,
    usize m,
    usize ax_in0,
    usize total_bytes,
    u32 max_workers
) noexcept {
    usize o_dim[kMaxTensorRank]{};
    usize o_in_stride[kMaxTensorRank]{};
    usize o_out_stride[kMaxTensorRank]{};
    usize n_outer = 0u;
    usize outer_count = 1u;
    for (usize k = 1u; k < m; ++k) {
        if (k == ax_in0) continue;
        o_dim[n_outer] = c_dim[k];
        o_in_stride[n_outer] = c_in_stride[k];
        o_out_stride[n_outer] = c_out_stride[k];
        outer_count *= c_dim[k];
        ++n_outer;
    }

    const usize d0 = c_dim[0];
    const usize d1 = c_dim[ax_in0];
    const usize s0_in = c_in_stride[0];
    const usize s1_out = c_out_stride[ax_in0];
    const usize n_tiles0 = (d0 + kTile - 1u) / kTile;
    const usize n_tiles1 = (d1 + kTile - 1u) / kTile;
    const usize total_jobs = outer_count * n_tiles0 * n_tiles1;
    const usize thresh = (total_bytes >= kPermuteParallelBytes && total_jobs >= 2u)
                             ? 1u
                             : (total_jobs + 1u);

    linalg_detail::parallel_for(total_jobs, thresh,
        [=](usize j0, usize j1) noexcept {
            Elem tile[kTile][kTile + 1u];
            for (usize job = j0; job < j1; ++job) {
                const usize t1 = job % n_tiles1;
                const usize rem1 = job / n_tiles1;
                const usize t0 = rem1 % n_tiles0;
                usize rem_o = rem1 / n_tiles0;

                usize base_in = 0u;
                usize base_out = 0u;
                for (usize ok = 0u; ok < n_outer; ++ok) {
                    const usize coord = rem_o % o_dim[ok];
                    rem_o /= o_dim[ok];
                    base_in += coord * o_in_stride[ok];
                    base_out += coord * o_out_stride[ok];
                }

                const usize i0_start = t0 * kTile;
                const usize i0_len = keel::min(kTile, d0 - i0_start);
                const usize i1_start = t1 * kTile;
                const usize i1_len = keel::min(kTile, d1 - i1_start);

                for (usize a = 0u; a < i0_len; ++a) {
                    const Elem* src_row = src + base_in + (i0_start + a) * s0_in + i1_start;
                    for (usize b = 0u; b < i1_len; ++b) {
                        tile[b][a] = src_row[b];
                    }
                }
                for (usize b = 0u; b < i1_len; ++b) {
                    Elem* dst_col = dst + base_out + (i1_start + b) * s1_out + i0_start;
                    keel::mem_copy(dst_col, &tile[b][0], i0_len * sizeof(Elem));
                }
            }
        },
        max_workers);
}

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
    const usize nd = in_dims.size();
    if (src == nullptr || dst == nullptr || elem_size == 0u || nd == 0u ||
        nd > kMaxTensorRank || out_dims.size() != nd || perm_1based.size() != nd) {
        return;
    }

    usize total_elems = 1u;
    for (usize i = 0u; i < nd; ++i) {
        total_elems *= in_dims[i];
    }
    const usize total_bytes = total_elems * elem_size;
    if (total_bytes == 0u) {
        return;
    }

    usize in_strides[kMaxTensorRank]{};
    in_strides[0] = 1u;
    for (usize i = 1u; i < nd; ++i) {
        in_strides[i] = in_strides[i - 1u] * in_dims[i - 1u];
    }

    usize c_dim[kMaxTensorRank]{};
    usize c_in_stride[kMaxTensorRank]{};
    usize m = 0u;
    for (usize k = 0u; k < nd; ++k) {
        const usize dk = out_dims[k];
        if (dk <= 1u) {
            continue;
        }
        const i32 pk = perm_1based[k];
        if (pk < 1 || as<usize>(pk) > nd) {
            return;
        }
        const usize sk = in_strides[as<usize>(pk - 1)];
        if (m > 0u && sk == c_in_stride[m - 1u] * c_dim[m - 1u]) {
            c_dim[m - 1u] *= dk;
        } else {
            c_dim[m] = dk;
            c_in_stride[m] = sk;
            ++m;
        }
    }

    if (m <= 1u) {
        if (total_bytes >= (usize{1} << 20)) {
            const auto* s = static_cast<const u8*>(src);
            auto* d = static_cast<u8*>(dst);
            linalg_detail::parallel_for(total_bytes, usize{1} << 19,
                [s, d](usize b0, usize b1) noexcept {
                    keel::mem_copy(d + b0, s + b0, b1 - b0);
                },
                max_workers);
        } else {
            keel::mem_copy(dst, src, total_bytes);
        }
        return;
    }

    if (m == 2u && c_in_stride[1] == 1u && c_in_stride[0] == c_dim[1]) {
        blas::transpose_bytes_2d(src, dst, c_dim[1], c_dim[0], elem_size);
        return;
    }

    usize c_out_stride[kMaxTensorRank]{};
    c_out_stride[0] = 1u;
    for (usize k = 1u; k < m; ++k) {
        c_out_stride[k] = c_out_stride[k - 1u] * c_dim[k - 1u];
    }

    if (c_in_stride[0] == 1u) {
        const usize col_bytes = c_dim[0] * elem_size;
        const usize outer_count = total_elems / c_dim[0];
        const auto* s = static_cast<const u8*>(src);
        auto* d = static_cast<u8*>(dst);
        const usize thresh = (total_bytes >= kPermuteParallelBytes && outer_count >= 2u)
                                 ? keel::max<usize>(1u, (64u * 1024u) / col_bytes)
                                 : (outer_count + 1u);
        linalg_detail::parallel_for(outer_count, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    usize rem = o;
                    usize src_el = 0u;
                    for (usize k = 1u; k < m; ++k) {
                        const usize ck = rem % c_dim[k];
                        rem /= c_dim[k];
                        src_el += ck * c_in_stride[k];
                    }
                    keel::mem_copy(d + o * col_bytes, s + src_el * elem_size, col_bytes);
                }
            },
            max_workers);
        return;
    }

    if (m == 3u && c_in_stride[1] == 1u && c_in_stride[0] == c_dim[1] &&
        c_in_stride[2] == c_dim[0] * c_dim[1]) {
        const usize in_r = c_dim[1];
        const usize in_c = c_dim[0];
        const usize pages = c_dim[2];
        const usize page_bytes = in_r * in_c * elem_size;
        const auto* s = static_cast<const u8*>(src);
        auto* d = static_cast<u8*>(dst);
        if (pages == 1u || page_bytes >= kPermuteParallelBytes) {
            for (usize pp = 0u; pp < pages; ++pp) {
                blas::transpose_bytes_2d(s + pp * page_bytes, d + pp * page_bytes, in_r, in_c, elem_size);
            }
            return;
        }
    }

    usize ax_in0 = 0u;
    for (usize k = 1u; k < m; ++k) {
        if (c_in_stride[k] == 1u) {
            ax_in0 = k;
            break;
        }
    }
    if (ax_in0 > 0u) {
        switch (elem_size) {
            case 1u:
                permute_blocked_nd_typed<u8, 64u>(
                    static_cast<const u8*>(src), static_cast<u8*>(dst),
                    c_dim, c_in_stride, c_out_stride, m, ax_in0, total_bytes, max_workers);
                return;
            case 2u:
                permute_blocked_nd_typed<u16, 64u>(
                    static_cast<const u16*>(src), static_cast<u16*>(dst),
                    c_dim, c_in_stride, c_out_stride, m, ax_in0, total_bytes, max_workers);
                return;
            case 4u:
                permute_blocked_nd_typed<u32, 64u>(
                    static_cast<const u32*>(src), static_cast<u32*>(dst),
                    c_dim, c_in_stride, c_out_stride, m, ax_in0, total_bytes, max_workers);
                return;
            case 8u:
                permute_blocked_nd_typed<u64, 32u>(
                    static_cast<const u64*>(src), static_cast<u64*>(dst),
                    c_dim, c_in_stride, c_out_stride, m, ax_in0, total_bytes, max_workers);
                return;
            case 16u:
                permute_blocked_nd_typed<c64, 32u>(
                    static_cast<const c64*>(src), static_cast<c64*>(dst),
                    c_dim, c_in_stride, c_out_stride, m, ax_in0, total_bytes, max_workers);
                return;
            default:
                break;
        }
    }

    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    for (usize idx = 0u; idx < total_elems; ++idx) {
        usize rem = idx;
        usize src_el = 0u;
        for (usize k = 0u; k < m; ++k) {
            const usize ck = rem % c_dim[k];
            rem /= c_dim[k];
            src_el += ck * c_in_stride[k];
        }
        keel::mem_copy(d + idx * elem_size, s + src_el * elem_size, elem_size);
    }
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
    if (src == nullptr || dst == nullptr || elem_size == 0u || b_inner == 0u ||
        n_flip == 0u || o_outer == 0u) {
        return;
    }
    const usize total_bytes = o_outer * n_flip * b_inner * elem_size;
    if (n_flip <= 1u) {
        keel::mem_copy(dst, src, total_bytes);
        return;
    }

    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    const usize slice_bytes = b_inner * elem_size;

    if (total_bytes >= kFlipParallelBytes && o_outer >= 2u) {
        linalg_detail::parallel_for(o_outer, 1u,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    const usize outer_base = o * n_flip * slice_bytes;
                    for (usize i = 0u; i < n_flip; ++i) {
                        keel::mem_copy(
                            d + outer_base + i * slice_bytes,
                            s + outer_base + (n_flip - 1u - i) * slice_bytes,
                            slice_bytes);
                    }
                }
            },
            max_workers);
    } else if (total_bytes >= kFlipParallelBytes && n_flip >= 2u) {
        linalg_detail::parallel_for(n_flip, 1u,
            [=](usize i0, usize i1) noexcept {
                for (usize o = 0u; o < o_outer; ++o) {
                    const usize outer_base = o * n_flip * slice_bytes;
                    for (usize i = i0; i < i1; ++i) {
                        keel::mem_copy(
                            d + outer_base + i * slice_bytes,
                            s + outer_base + (n_flip - 1u - i) * slice_bytes,
                            slice_bytes);
                    }
                }
            },
            max_workers);
    } else {
        for (usize o = 0u; o < o_outer; ++o) {
            const usize outer_base = o * n_flip * slice_bytes;
            for (usize i = 0u; i < n_flip; ++i) {
                keel::mem_copy(
                    d + outer_base + i * slice_bytes,
                    s + outer_base + (n_flip - 1u - i) * slice_bytes,
                    slice_bytes);
            }
        }
    }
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
