#pragma once

#include "keel/core.h"
#include "keel/complex.h"
#include "keel/linalg/types.h"
#include "keel/math.h"
#include "linalg_internal.h"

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

    for (usize j = 0; j < n; ++j) {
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
