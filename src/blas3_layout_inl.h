#pragma once

#include "keel/arena.h"
#include "keel/core.h"
#include "keel/complex.h"
#include "keel/linalg/types.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg {

template <typename R>
struct DualPackBuffer {
    static constexpr usize kMaxStackElems = 16384 / sizeof(R);
    alignas(64) R stack_buf[kMaxStackElems];
    ArenaTemp scratch{};
    R* a_pack = nullptr;
    R* b_pack = nullptr;

    void init(usize a_elems, usize b_elems) noexcept {
        const usize total = a_elems + b_elems;
        if (total <= kMaxStackElems) {
            a_pack = stack_buf;
            b_pack = stack_buf + a_elems;
        } else {
            scratch = get_scratch(nullptr);
            a_pack = scratch.alloc_slice<R>(a_elems, 64).data();
            b_pack = scratch.alloc_slice<R>(b_elems, 64).data();
        }
    }
};

} // namespace keel::linalg

namespace keel::linalg::blas3_detail {

[[nodiscard]] constexpr MatrixUplo flip_uplo(MatrixUplo u) noexcept {
    return (u == MatrixUplo::Upper) ? MatrixUplo::Lower : MatrixUplo::Upper;
}

[[nodiscard]] constexpr MatrixSide flip_side(MatrixSide s) noexcept {
    return (s == MatrixSide::Left) ? MatrixSide::Right : MatrixSide::Left;
}

template <typename T>
inline void scale_triangle_col_major(MatrixUplo uplo, usize n, T beta, T* C, usize ldc,
                                     bool force_real_diag = false) noexcept {
    if (n == 0) return;
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool beta_zero = (beta == T(0));
    const bool beta_one = (beta == T(1));
    if (beta_one && !force_real_diag) return;

    auto run_cols = [&](usize j_beg, usize j_end) noexcept {
        for (usize j = j_beg; j < j_end; ++j) {
            const usize i_beg = is_upper ? 0 : j;
            const usize i_end = is_upper ? (j + 1) : n;
            T* col = C + j * ldc;
            if (beta_zero) {
                for (usize i = i_beg; i < i_end; ++i) {
                    col[i] = T(0);
                }
            } else {
                for (usize i = i_beg; i < i_end; ++i) {
                    if (!beta_one) col[i] *= beta;
                }
                if constexpr (ComplexScalar<T>) {
                    if (force_real_diag) {
                        using R = RealOf<T>;
                        col[j] = T(col[j].real(), R(0));
                    }
                }
            }
        }
    };
    const usize bytes_tri = ((n * n) / 2) * sizeof(T);
    const u32 nt = (bytes_tri >= 512 * 1024 && n >= 128)
                       ? linalg_detail::effective_threads(bytes_tri, 131072, as<u32>(n / 16))
                       : 1u;
    if (nt > 1u) {
        linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
            usize j0 = 0, j1 = 0;
            linalg_detail::split_range(n, tid, actual_nt, j0, j1);
            run_cols(j0, j1);
        });
    } else {
        run_cols(0, n);
    }
}

template <typename T>
inline void force_herm_diag_zero_imag(usize n, T* C, usize ldc) noexcept {
    if constexpr (ComplexScalar<T>) {
        using R = RealOf<T>;
        for (usize i = 0; i < n; ++i) {
            C[i + i * ldc] = T(C[i + i * ldc].real(), R(0));
        }
    } else {
        (void)n;
        (void)C;
        (void)ldc;
    }
}

} // namespace keel::linalg::blas3_detail
