#include "keel/algo.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/memory.h"
#include "linalg_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "transpose_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void TransposeTileU64(const u64* HWY_RESTRICT src, u64* HWY_RESTRICT dst,
                      usize rows, usize cols, usize i0, usize i1) {
    constexpr usize kTile = 32;
    constexpr usize kPad = 34;
    alignas(64) u64 tile[kTile][kPad];

    const usize i_len = i1 - i0;
    for (usize j0 = 0; j0 < cols; j0 += kTile) {
        const usize j1 = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const usize j_len = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (i_len == kTile && j_len == kTile) {
            const hn::FixedTag<u64, 2> d64;
            for (usize jj = 0; jj < kTile; jj += 4) {
                const u64* s0 = src + (j0 + jj + 0) * rows + i0;
                const u64* s1 = src + (j0 + jj + 1) * rows + i0;
                const u64* s2 = src + (j0 + jj + 2) * rows + i0;
                const u64* s3 = src + (j0 + jj + 3) * rows + i0;
                for (usize ii = 0; ii < kTile; ii += 4) {
                    const auto c0_lo = hn::LoadU(d64, s0 + ii);
                    const auto c1_lo = hn::LoadU(d64, s1 + ii);
                    const auto c2_lo = hn::LoadU(d64, s2 + ii);
                    const auto c3_lo = hn::LoadU(d64, s3 + ii);

                    hn::StoreU(hn::InterleaveLower(d64, c0_lo, c1_lo), d64, &tile[ii + 0][jj + 0]);
                    hn::StoreU(hn::InterleaveUpper(d64, c0_lo, c1_lo), d64, &tile[ii + 1][jj + 0]);
                    hn::StoreU(hn::InterleaveLower(d64, c2_lo, c3_lo), d64, &tile[ii + 0][jj + 2]);
                    hn::StoreU(hn::InterleaveUpper(d64, c2_lo, c3_lo), d64, &tile[ii + 1][jj + 2]);

                    const auto c0_hi = hn::LoadU(d64, s0 + ii + 2);
                    const auto c1_hi = hn::LoadU(d64, s1 + ii + 2);
                    const auto c2_hi = hn::LoadU(d64, s2 + ii + 2);
                    const auto c3_hi = hn::LoadU(d64, s3 + ii + 2);

                    hn::StoreU(hn::InterleaveLower(d64, c0_hi, c1_hi), d64, &tile[ii + 2][jj + 0]);
                    hn::StoreU(hn::InterleaveUpper(d64, c0_hi, c1_hi), d64, &tile[ii + 3][jj + 0]);
                    hn::StoreU(hn::InterleaveLower(d64, c2_hi, c3_hi), d64, &tile[ii + 2][jj + 2]);
                    hn::StoreU(hn::InterleaveUpper(d64, c2_hi, c3_hi), d64, &tile[ii + 3][jj + 2]);
                }
            }
            for (usize ii = 0; ii < kTile; ++ii) {
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            }
            continue;
        }
#endif
        for (usize jj = 0; jj < j_len; ++jj) {
            const u64* sp = src + (j0 + jj) * rows + i0;
            for (usize ii = 0; ii < i_len; ++ii) {
                tile[ii][jj] = sp[ii];
            }
        }
        for (usize ii = 0; ii < i_len; ++ii) {
            keel::copy_n(&tile[ii][0], j_len, dst + (i0 + ii) * cols + j0);
        }
    }
}

void TransposeTileU32(const u32* HWY_RESTRICT src, u32* HWY_RESTRICT dst,
                      usize rows, usize cols, usize i0, usize i1) {
    constexpr usize kTile = 64;
    constexpr usize kPad = 68;
    alignas(64) u32 tile[kTile][kPad];

    const usize i_len = i1 - i0;
    for (usize j0 = 0; j0 < cols; j0 += kTile) {
        const usize j1 = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const usize j_len = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (i_len == kTile && j_len == kTile) {
            const hn::FixedTag<u32, 4> d32;
            const hn::FixedTag<u64, 2> d64;
            for (usize jj = 0; jj < kTile; jj += 4) {
                const u32* s0 = src + (j0 + jj + 0) * rows + i0;
                const u32* s1 = src + (j0 + jj + 1) * rows + i0;
                const u32* s2 = src + (j0 + jj + 2) * rows + i0;
                const u32* s3 = src + (j0 + jj + 3) * rows + i0;
                for (usize ii = 0; ii < kTile; ii += 4) {
                    const auto c0 = hn::LoadU(d32, s0 + ii);
                    const auto c1 = hn::LoadU(d32, s1 + ii);
                    const auto c2 = hn::LoadU(d32, s2 + ii);
                    const auto c3 = hn::LoadU(d32, s3 + ii);

                    const auto t0 = hn::BitCast(d64, hn::InterleaveLower(d32, c0, c1));
                    const auto t1 = hn::BitCast(d64, hn::InterleaveUpper(d32, c0, c1));
                    const auto t2 = hn::BitCast(d64, hn::InterleaveLower(d32, c2, c3));
                    const auto t3 = hn::BitCast(d64, hn::InterleaveUpper(d32, c2, c3));

                    hn::StoreU(hn::BitCast(d32, hn::InterleaveLower(d64, t0, t2)), d32, &tile[ii + 0][jj]);
                    hn::StoreU(hn::BitCast(d32, hn::InterleaveUpper(d64, t0, t2)), d32, &tile[ii + 1][jj]);
                    hn::StoreU(hn::BitCast(d32, hn::InterleaveLower(d64, t1, t3)), d32, &tile[ii + 2][jj]);
                    hn::StoreU(hn::BitCast(d32, hn::InterleaveUpper(d64, t1, t3)), d32, &tile[ii + 3][jj]);
                }
            }
            for (usize ii = 0; ii < kTile; ++ii) {
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            }
            continue;
        }
#endif
        for (usize jj = 0; jj < j_len; ++jj) {
            const u32* sp = src + (j0 + jj) * rows + i0;
            for (usize ii = 0; ii < i_len; ++ii) {
                tile[ii][jj] = sp[ii];
            }
        }
        for (usize ii = 0; ii < i_len; ++ii) {
            keel::copy_n(&tile[ii][0], j_len, dst + (i0 + ii) * cols + j0);
        }
    }
}

void TransposeTileU16(const u16* HWY_RESTRICT src, u16* HWY_RESTRICT dst,
                      usize rows, usize cols, usize i0, usize i1) {
    constexpr usize kTile = 64;
    constexpr usize kPad = 72;
    alignas(64) u16 tile[kTile][kPad];

    const usize i_len = i1 - i0;
    for (usize j0 = 0; j0 < cols; j0 += kTile) {
        const usize j1 = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const usize j_len = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (i_len == kTile && j_len == kTile) {
            const hn::FixedTag<u16, 8> d16;
            const hn::FixedTag<u32, 4> d32;
            const hn::FixedTag<u64, 2> d64;
            for (usize jj = 0; jj < kTile; jj += 8) {
                const u16* s0 = src + (j0 + jj + 0) * rows + i0;
                const u16* s1 = src + (j0 + jj + 1) * rows + i0;
                const u16* s2 = src + (j0 + jj + 2) * rows + i0;
                const u16* s3 = src + (j0 + jj + 3) * rows + i0;
                const u16* s4 = src + (j0 + jj + 4) * rows + i0;
                const u16* s5 = src + (j0 + jj + 5) * rows + i0;
                const u16* s6 = src + (j0 + jj + 6) * rows + i0;
                const u16* s7 = src + (j0 + jj + 7) * rows + i0;
                for (usize ii = 0; ii < kTile; ii += 8) {
                    const auto c0 = hn::LoadU(d16, s0 + ii);
                    const auto c1 = hn::LoadU(d16, s1 + ii);
                    const auto c2 = hn::LoadU(d16, s2 + ii);
                    const auto c3 = hn::LoadU(d16, s3 + ii);
                    const auto c4 = hn::LoadU(d16, s4 + ii);
                    const auto c5 = hn::LoadU(d16, s5 + ii);
                    const auto c6 = hn::LoadU(d16, s6 + ii);
                    const auto c7 = hn::LoadU(d16, s7 + ii);

                    const auto a01_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c0, c1));
                    const auto a01_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c0, c1));
                    const auto a23_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c2, c3));
                    const auto a23_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c2, c3));
                    const auto a45_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c4, c5));
                    const auto a45_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c4, c5));
                    const auto a67_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c6, c7));
                    const auto a67_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c6, c7));

                    const auto b0 = hn::BitCast(d64, hn::InterleaveLower(d32, a01_lo, a23_lo));
                    const auto b1 = hn::BitCast(d64, hn::InterleaveUpper(d32, a01_lo, a23_lo));
                    const auto b2 = hn::BitCast(d64, hn::InterleaveLower(d32, a45_lo, a67_lo));
                    const auto b3 = hn::BitCast(d64, hn::InterleaveUpper(d32, a45_lo, a67_lo));

                    const auto b4 = hn::BitCast(d64, hn::InterleaveLower(d32, a01_hi, a23_hi));
                    const auto b5 = hn::BitCast(d64, hn::InterleaveUpper(d32, a01_hi, a23_hi));
                    const auto b6 = hn::BitCast(d64, hn::InterleaveLower(d32, a45_hi, a67_hi));
                    const auto b7 = hn::BitCast(d64, hn::InterleaveUpper(d32, a45_hi, a67_hi));

                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b0, b2)), d16, &tile[ii + 0][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b0, b2)), d16, &tile[ii + 1][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b1, b3)), d16, &tile[ii + 2][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b1, b3)), d16, &tile[ii + 3][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b4, b6)), d16, &tile[ii + 4][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b4, b6)), d16, &tile[ii + 5][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b5, b7)), d16, &tile[ii + 6][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b5, b7)), d16, &tile[ii + 7][jj]);
                }
            }
            for (usize ii = 0; ii < kTile; ++ii) {
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            }
            continue;
        }
#endif
        for (usize jj = 0; jj < j_len; ++jj) {
            const u16* sp = src + (j0 + jj) * rows + i0;
            for (usize ii = 0; ii < i_len; ++ii) {
                tile[ii][jj] = sp[ii];
            }
        }
        for (usize ii = 0; ii < i_len; ++ii) {
            keel::copy_n(&tile[ii][0], j_len, dst + (i0 + ii) * cols + j0);
        }
    }
}

void TransposeTileU8(const u8* HWY_RESTRICT src, u8* HWY_RESTRICT dst,
                     usize rows, usize cols, usize i0, usize i1) {
    constexpr usize kTile = 64;
    constexpr usize kPad = 72;
    alignas(64) u8 tile[kTile][kPad];

    const usize i_len = i1 - i0;
    for (usize j0 = 0; j0 < cols; j0 += kTile) {
        const usize j1 = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const usize j_len = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (i_len == kTile && j_len == kTile) {
            const hn::FixedTag<u8, 8> d8;
            const hn::FixedTag<u16, 4> d16;
            const hn::FixedTag<u32, 2> d32;
            for (usize jj = 0; jj < kTile; jj += 8) {
                const u8* s0 = src + (j0 + jj + 0) * rows + i0;
                const u8* s1 = src + (j0 + jj + 1) * rows + i0;
                const u8* s2 = src + (j0 + jj + 2) * rows + i0;
                const u8* s3 = src + (j0 + jj + 3) * rows + i0;
                const u8* s4 = src + (j0 + jj + 4) * rows + i0;
                const u8* s5 = src + (j0 + jj + 5) * rows + i0;
                const u8* s6 = src + (j0 + jj + 6) * rows + i0;
                const u8* s7 = src + (j0 + jj + 7) * rows + i0;
                for (usize ii = 0; ii < kTile; ii += 8) {
                    const auto c0 = hn::LoadU(d8, s0 + ii);
                    const auto c1 = hn::LoadU(d8, s1 + ii);
                    const auto c2 = hn::LoadU(d8, s2 + ii);
                    const auto c3 = hn::LoadU(d8, s3 + ii);
                    const auto c4 = hn::LoadU(d8, s4 + ii);
                    const auto c5 = hn::LoadU(d8, s5 + ii);
                    const auto c6 = hn::LoadU(d8, s6 + ii);
                    const auto c7 = hn::LoadU(d8, s7 + ii);

                    const auto a01_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c0, c1));
                    const auto a01_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c0, c1));
                    const auto a23_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c2, c3));
                    const auto a23_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c2, c3));
                    const auto a45_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c4, c5));
                    const auto a45_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c4, c5));
                    const auto a67_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c6, c7));
                    const auto a67_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c6, c7));

                    const auto b0 = hn::BitCast(d32, hn::InterleaveLower(d16, a01_lo, a23_lo));
                    const auto b1 = hn::BitCast(d32, hn::InterleaveUpper(d16, a01_lo, a23_lo));
                    const auto b2 = hn::BitCast(d32, hn::InterleaveLower(d16, a45_lo, a67_lo));
                    const auto b3 = hn::BitCast(d32, hn::InterleaveUpper(d16, a45_lo, a67_lo));

                    const auto b4 = hn::BitCast(d32, hn::InterleaveLower(d16, a01_hi, a23_hi));
                    const auto b5 = hn::BitCast(d32, hn::InterleaveUpper(d16, a01_hi, a23_hi));
                    const auto b6 = hn::BitCast(d32, hn::InterleaveLower(d16, a45_hi, a67_hi));
                    const auto b7 = hn::BitCast(d32, hn::InterleaveUpper(d16, a45_hi, a67_hi));

                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b0, b2)), d8, &tile[ii + 0][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b0, b2)), d8, &tile[ii + 1][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b1, b3)), d8, &tile[ii + 2][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b1, b3)), d8, &tile[ii + 3][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b4, b6)), d8, &tile[ii + 4][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b4, b6)), d8, &tile[ii + 5][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b5, b7)), d8, &tile[ii + 6][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b5, b7)), d8, &tile[ii + 7][jj]);
                }
            }
            for (usize ii = 0; ii < kTile; ++ii) {
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            }
            continue;
        }
#endif
        for (usize jj = 0; jj < j_len; ++jj) {
            const u8* sp = src + (j0 + jj) * rows + i0;
            for (usize ii = 0; ii < i_len; ++ii) {
                tile[ii][jj] = sp[ii];
            }
        }
        for (usize ii = 0; ii < i_len; ++ii) {
            keel::copy_n(&tile[ii][0], j_len, dst + (i0 + ii) * cols + j0);
        }
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::linalg
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::linalg {

HWY_EXPORT(TransposeTileU64);
HWY_EXPORT(TransposeTileU32);
HWY_EXPORT(TransposeTileU16);
HWY_EXPORT(TransposeTileU8);

namespace {
#if defined(__EMSCRIPTEN__)
constexpr usize kTransposeParallelBytes = 4 * 1024 * 1024;
#else
constexpr usize kTransposeParallelBytes = 256 * 1024;
#endif
constexpr u32 kTransposeMaxWorkers = 6u;
} // namespace

namespace blas {

template <ComplexScalar C>
void transpose_complex_2d(const C* src, C* dst, usize rows, usize cols, bool conjugate) noexcept {
    if (rows == 0 || cols == 0) return;
    const usize total = rows * cols;
    if (rows == 1 || cols == 1) {
        if (!conjugate) {
            keel::copy_n(src, total, dst);
        } else {
            const usize thresh = (total * sizeof(C) >= kTransposeParallelBytes) ? usize{16384} : (total + usize{1});
            linalg_detail::parallel_for(total, thresh, [=](usize s, usize e) noexcept {
                for (usize k = s; k < e; ++k) {
                    dst[k] = keel::conj(src[k]);
                }
            }, kTransposeMaxWorkers);
        }
        return;
    }

    if constexpr (sizeof(C) == 8) {
        if (!conjugate) {
            transpose_bytes_2d(src, dst, rows, cols, 8);
            return;
        }
    }

    constexpr usize kTile = 32;
    constexpr usize kPad = 33;
    const usize n_blocks = (rows + kTile - 1) / kTile;
    const usize total_bytes = total * sizeof(C);
    const usize thresh = (total_bytes >= kTransposeParallelBytes && n_blocks >= 2) ? usize{2} : (n_blocks + usize{1});

    linalg_detail::parallel_for(n_blocks, thresh, [=](usize b0, usize b1) noexcept {
        alignas(64) C tile[kTile][kPad];
        for (usize b = b0; b < b1; ++b) {
            const usize i0 = b * kTile;
            const usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
            const usize i_len = i1 - i0;
            for (usize j0 = 0; j0 < cols; j0 += kTile) {
                const usize j1 = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
                const usize j_len = j1 - j0;
                if (conjugate) {
                    for (usize jj = 0; jj < j_len; ++jj) {
                        const C* sp = src + (j0 + jj) * rows + i0;
                        for (usize ii = 0; ii < i_len; ++ii) {
                            tile[ii][jj] = keel::conj(sp[ii]);
                        }
                    }
                } else {
                    for (usize jj = 0; jj < j_len; ++jj) {
                        const C* sp = src + (j0 + jj) * rows + i0;
                        for (usize ii = 0; ii < i_len; ++ii) {
                            tile[ii][jj] = sp[ii];
                        }
                    }
                }
                for (usize ii = 0; ii < i_len; ++ii) {
                    keel::copy_n(&tile[ii][0], j_len, dst + (i0 + ii) * cols + j0);
                }
            }
        }
    }, kTransposeMaxWorkers);
}

void transpose_bytes_2d(const void* src, void* dst, usize rows, usize cols, usize elem_size) noexcept {
    if (rows == 0 || cols == 0 || elem_size == 0) return;
    if (rows == 1 || cols == 1) {
        keel::mem_copy(dst, src, rows * cols * elem_size);
        return;
    }

    const usize total_bytes = rows * cols * elem_size;
    if (elem_size == 8) {
        constexpr usize kTile = 32;
        const usize n_blocks = (rows + kTile - 1) / kTile;
        const usize thresh = (total_bytes >= kTransposeParallelBytes && n_blocks >= 2) ? usize{2} : (n_blocks + usize{1});
        const auto* s = static_cast<const u64*>(src);
        auto* d = static_cast<u64*>(dst);
        linalg_detail::parallel_for(n_blocks, thresh, [=](usize b0, usize b1) noexcept {
            for (usize b = b0; b < b1; ++b) {
                const usize i0 = b * kTile;
                const usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                HWY_DYNAMIC_DISPATCH(TransposeTileU64)(s, d, rows, cols, i0, i1);
            }
        }, kTransposeMaxWorkers);
        return;
    }

    if (elem_size == 4) {
        constexpr usize kTile = 64;
        const usize n_blocks = (rows + kTile - 1) / kTile;
        const usize thresh = (total_bytes >= kTransposeParallelBytes && n_blocks >= 2) ? usize{2} : (n_blocks + usize{1});
        const auto* s = static_cast<const u32*>(src);
        auto* d = static_cast<u32*>(dst);
        linalg_detail::parallel_for(n_blocks, thresh, [=](usize b0, usize b1) noexcept {
            for (usize b = b0; b < b1; ++b) {
                const usize i0 = b * kTile;
                const usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                HWY_DYNAMIC_DISPATCH(TransposeTileU32)(s, d, rows, cols, i0, i1);
            }
        }, kTransposeMaxWorkers);
        return;
    }

    if (elem_size == 2) {
        constexpr usize kTile = 64;
        const usize n_blocks = (rows + kTile - 1) / kTile;
        const usize thresh = (total_bytes >= kTransposeParallelBytes && n_blocks >= 2) ? usize{2} : (n_blocks + usize{1});
        const auto* s = static_cast<const u16*>(src);
        auto* d = static_cast<u16*>(dst);
        linalg_detail::parallel_for(n_blocks, thresh, [=](usize b0, usize b1) noexcept {
            for (usize b = b0; b < b1; ++b) {
                const usize i0 = b * kTile;
                const usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                HWY_DYNAMIC_DISPATCH(TransposeTileU16)(s, d, rows, cols, i0, i1);
            }
        }, kTransposeMaxWorkers);
        return;
    }

    if (elem_size == 1) {
        constexpr usize kTile = 64;
        const usize n_blocks = (rows + kTile - 1) / kTile;
        const usize thresh = (total_bytes >= kTransposeParallelBytes && n_blocks >= 2) ? usize{2} : (n_blocks + usize{1});
        const auto* s = static_cast<const u8*>(src);
        auto* d = static_cast<u8*>(dst);
        linalg_detail::parallel_for(n_blocks, thresh, [=](usize b0, usize b1) noexcept {
            for (usize b = b0; b < b1; ++b) {
                const usize i0 = b * kTile;
                const usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                HWY_DYNAMIC_DISPATCH(TransposeTileU8)(s, d, rows, cols, i0, i1);
            }
        }, kTransposeMaxWorkers);
        return;
    }

    if (elem_size == 16) {
        transpose_complex_2d<c64>(static_cast<const c64*>(src), static_cast<c64*>(dst), rows, cols, false);
        return;
    }

    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    for (usize i = 0; i < rows; ++i) {
        for (usize j = 0; j < cols; ++j) {
            keel::mem_copy(d + (i * cols + j) * elem_size, s + (j * rows + i) * elem_size, elem_size);
        }
    }
}

template void transpose_complex_2d<c32>(const c32*, c32*, usize, usize, bool) noexcept;
template void transpose_complex_2d<c64>(const c64*, c64*, usize, usize, bool) noexcept;

} // namespace blas
} // namespace keel::linalg
#endif
