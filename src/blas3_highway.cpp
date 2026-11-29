#include "keel/arena.h"
#include "keel/array.h"
#include "keel/core.h"
#include "keel/complex.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"


#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "blas3_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/cache_control.h>

HWY_BEFORE_NAMESPACE();
namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
struct GemmBlocking;

template <>
struct GemmBlocking<keel::f64> {
    static constexpr keel::usize kMc = 144;
    static constexpr keel::usize kKc = 256;
    static constexpr keel::usize kNc = 1008;
    static constexpr keel::usize kUnpackedMaxM = 48;
    static constexpr keel::usize kUnpackedMaxN = 48;
    static constexpr keel::usize kUnpackedMaxK = 64;
};

template <>
struct GemmBlocking<keel::f32> {
    static constexpr keel::usize kMc = 240;
    static constexpr keel::usize kKc = 384;
    static constexpr keel::usize kNc = 2016;
    static constexpr keel::usize kUnpackedMaxM = 64;
    static constexpr keel::usize kUnpackedMaxN = 64;
    static constexpr keel::usize kUnpackedMaxK = 64;
};

template <>
struct GemmBlocking<keel::c64> {
    static constexpr keel::usize kMc = 96;
    static constexpr keel::usize kKc = 256;
    static constexpr keel::usize kNc = 1008;
    static constexpr keel::usize kUnpackedMaxM = 48;
    static constexpr keel::usize kUnpackedMaxN = 48;
    static constexpr keel::usize kUnpackedMaxK = 48;
};

template <>
struct GemmBlocking<keel::c32> {
    static constexpr keel::usize kMc = 192;
    static constexpr keel::usize kKc = 256;
    static constexpr keel::usize kNc = 2016;
    static constexpr keel::usize kUnpackedMaxM = 48;
    static constexpr keel::usize kUnpackedMaxN = 48;
    static constexpr keel::usize kUnpackedMaxK = 64;
};

template <typename R>
[[nodiscard]] inline keel::usize RoundUpSize(keel::usize x, keel::usize align) noexcept {
    return ((x + align - 1) / align) * align;
}

template <keel::usize kCols, RealScalar R>
void GemmRealUnpackedCols(keel::usize m, keel::usize k, keel::usize j0, R alpha, const R* A, keel::usize lda,
                          const R* B, keel::usize ldb, R beta, R* C, keel::usize ldc) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const R* b_cols[kCols];
    R* c_cols[kCols];
    for (keel::usize col = 0; col < kCols; ++col) {
        b_cols[col] = B + (j0 + col) * ldb;
        c_cols[col] = C + (j0 + col) * ldc;
    }

    const bool beta_zero = (beta == R(0));
    const bool beta_one = (beta == R(1));

    keel::usize i = 0;
    for (; i + 2 * N <= m; i += 2 * N) {
        hn::Vec<decltype(d)> c0[kCols];
        hn::Vec<decltype(d)> c1[kCols];
        for (keel::usize col = 0; col < kCols; ++col) {
            c0[col] = hn::Zero(d);
            c1[col] = hn::Zero(d);
        }

        keel::usize p = 0;
        for (; p + 4 <= k; p += 4) {
            for (keel::usize u = 0; u < 4; ++u) {
                const R* a_p = A + i + (p + u) * lda;
                const auto a0 = hn::LoadU(d, a_p + 0 * N);
                const auto a1 = hn::LoadU(d, a_p + 1 * N);
                for (keel::usize col = 0; col < kCols; ++col) {
                    const auto b_val = hn::Set(d, b_cols[col][p + u]);
                    c0[col] = hn::MulAdd(a0, b_val, c0[col]);
                    c1[col] = hn::MulAdd(a1, b_val, c1[col]);
                }
            }
        }
        for (; p < k; ++p) {
            const R* a_p = A + i + p * lda;
            const auto a0 = hn::LoadU(d, a_p + 0 * N);
            const auto a1 = hn::LoadU(d, a_p + 1 * N);
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto b_val = hn::Set(d, b_cols[col][p]);
                c0[col] = hn::MulAdd(a0, b_val, c0[col]);
                c1[col] = hn::MulAdd(a1, b_val, c1[col]);
            }
        }

        const auto v_alpha = hn::Set(d, alpha);
        if (beta_zero) {
            for (keel::usize col = 0; col < kCols; ++col) {
                hn::StoreU(hn::Mul(c0[col], v_alpha), d, c_cols[col] + i + 0 * N);
                hn::StoreU(hn::Mul(c1[col], v_alpha), d, c_cols[col] + i + 1 * N);
            }
        } else if (beta_one) {
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto r0 = hn::MulAdd(c0[col], v_alpha, hn::LoadU(d, c_cols[col] + i + 0 * N));
                const auto r1 = hn::MulAdd(c1[col], v_alpha, hn::LoadU(d, c_cols[col] + i + 1 * N));
                hn::StoreU(r0, d, c_cols[col] + i + 0 * N);
                hn::StoreU(r1, d, c_cols[col] + i + 1 * N);
            }
        } else {
            const auto v_beta = hn::Set(d, beta);
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto r0 = hn::MulAdd(hn::LoadU(d, c_cols[col] + i + 0 * N), v_beta, hn::Mul(c0[col], v_alpha));
                const auto r1 = hn::MulAdd(hn::LoadU(d, c_cols[col] + i + 1 * N), v_beta, hn::Mul(c1[col], v_alpha));
                hn::StoreU(r0, d, c_cols[col] + i + 0 * N);
                hn::StoreU(r1, d, c_cols[col] + i + 1 * N);
            }
        }
    }

    for (; i + N <= m; i += N) {
        hn::Vec<decltype(d)> c0[kCols];
        for (keel::usize col = 0; col < kCols; ++col) {
            c0[col] = hn::Zero(d);
        }

        keel::usize p = 0;
        for (; p + 4 <= k; p += 4) {
            for (keel::usize u = 0; u < 4; ++u) {
                const auto a0 = hn::LoadU(d, A + i + (p + u) * lda);
                for (keel::usize col = 0; col < kCols; ++col) {
                    const auto b_val = hn::Set(d, b_cols[col][p + u]);
                    c0[col] = hn::MulAdd(a0, b_val, c0[col]);
                }
            }
        }
        for (; p < k; ++p) {
            const auto a0 = hn::LoadU(d, A + i + p * lda);
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto b_val = hn::Set(d, b_cols[col][p]);
                c0[col] = hn::MulAdd(a0, b_val, c0[col]);
            }
        }

        const auto v_alpha = hn::Set(d, alpha);
        if (beta_zero) {
            for (keel::usize col = 0; col < kCols; ++col) {
                hn::StoreU(hn::Mul(c0[col], v_alpha), d, c_cols[col] + i);
            }
        } else if (beta_one) {
            for (keel::usize col = 0; col < kCols; ++col) {
                hn::StoreU(hn::MulAdd(c0[col], v_alpha, hn::LoadU(d, c_cols[col] + i)), d, c_cols[col] + i);
            }
        } else {
            const auto v_beta = hn::Set(d, beta);
            for (keel::usize col = 0; col < kCols; ++col) {
                hn::StoreU(hn::MulAdd(hn::LoadU(d, c_cols[col] + i), v_beta, hn::Mul(c0[col], v_alpha)), d,
                           c_cols[col] + i);
            }
        }
    }

    if (i < m) {
        const keel::usize rem = m - i;
        hn::Vec<decltype(d)> c0[kCols];
        for (keel::usize col = 0; col < kCols; ++col) {
            c0[col] = hn::Zero(d);
        }

        for (keel::usize p = 0; p < k; ++p) {
            const auto a0 = hn::LoadN(d, A + i + p * lda, rem);
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto b_val = hn::Set(d, b_cols[col][p]);
                c0[col] = hn::MulAdd(a0, b_val, c0[col]);
            }
        }

        const auto v_alpha = hn::Set(d, alpha);
        if (beta_zero) {
            for (keel::usize col = 0; col < kCols; ++col) {
                hn::StoreN(hn::Mul(c0[col], v_alpha), d, c_cols[col] + i, rem);
            }
        } else if (beta_one) {
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto cur = hn::LoadN(d, c_cols[col] + i, rem);
                hn::StoreN(hn::MulAdd(c0[col], v_alpha, cur), d, c_cols[col] + i, rem);
            }
        } else {
            const auto v_beta = hn::Set(d, beta);
            for (keel::usize col = 0; col < kCols; ++col) {
                const auto cur = hn::LoadN(d, c_cols[col] + i, rem);
                hn::StoreN(hn::MulAdd(cur, v_beta, hn::Mul(c0[col], v_alpha)), d, c_cols[col] + i, rem);
            }
        }
    }
}

template <RealScalar R>
void GemmRealUnpackedSmall(keel::usize m, keel::usize n, keel::usize k, R alpha, const R* A, keel::usize lda,
                           const R* B, keel::usize ldb, R beta, R* C, keel::usize ldc) noexcept {
    keel::usize j = 0;
    if constexpr (sizeof(R) == 4) {
        if (n > 16) {
            for (; j + 6 <= n; j += 6) {
                GemmRealUnpackedCols<6>(m, k, j, alpha, A, lda, B, ldb, beta, C, ldc);
            }
        }
    }
    for (; j + 4 <= n; j += 4) {
        GemmRealUnpackedCols<4>(m, k, j, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    if (j + 2 <= n) {
        GemmRealUnpackedCols<2>(m, k, j, alpha, A, lda, B, ldb, beta, C, ldc);
        j += 2;
    }
    if (j < n) {
        GemmRealUnpackedCols<1>(m, k, j, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

template <RealScalar R>
void PackBReal(keel::usize kc, keel::usize nc, keel::usize nr, MatrixTranspose transb, const R* B, keel::usize ldb,
               R* B_pack) noexcept {
    const bool notrans = (transb == MatrixTranspose::NoTrans);
    if (notrans) {
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, nc - jr);
            R* b_p = B_pack + jr * kc;
            if (cur_nr == nr) {
                const R* b_base = B + jr * ldb;
                keel::usize kk = 0;
                for (; kk + 4 <= kc; kk += 4) {
                    for (keel::usize c = 0; c < nr; ++c) {
                        const R* bc = b_base + c * ldb + kk;
                        b_p[(kk + 0) * nr + c] = bc[0];
                        b_p[(kk + 1) * nr + c] = bc[1];
                        b_p[(kk + 2) * nr + c] = bc[2];
                        b_p[(kk + 3) * nr + c] = bc[3];
                    }
                }
                for (; kk < kc; ++kk) {
                    for (keel::usize c = 0; c < nr; ++c) {
                        b_p[kk * nr + c] = b_base[c * ldb + kk];
                    }
                }
            } else {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    for (keel::usize c = 0; c < cur_nr; ++c) {
                        b_p[kk * nr + c] = B[kk + (jr + c) * ldb];
                    }
                    for (keel::usize c = cur_nr; c < nr; ++c) {
                        b_p[kk * nr + c] = R(0);
                    }
                }
            }
        }
    } else {
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, nc - jr);
            R* b_p = B_pack + jr * kc;
            for (keel::usize kk = 0; kk < kc; ++kk) {
                const R* b_row = B + jr + kk * ldb;
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    b_p[kk * nr + c] = b_row[c];
                }
                for (keel::usize c = cur_nr; c < nr; ++c) {
                    b_p[kk * nr + c] = R(0);
                }
            }
        }
    }
}

template <keel::usize kMrVec, RealScalar R>
void PackAReal(keel::usize mc, keel::usize kc, MatrixTranspose transa, const R* A, keel::usize lda, R* A_pack) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize mr = kMrVec * N;
    const bool notrans = (transa == MatrixTranspose::NoTrans);

    if (notrans) {
        for (keel::usize ii = 0; ii < mc; ii += mr) {
            const keel::usize cur_mr = keel::min(mr, mc - ii);
            R* a_p = A_pack + ii * kc;
            if (cur_mr == mr) {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* a_col = A + ii + kk * lda;
                    R* dst = a_p + kk * mr;
                    for (keel::usize v = 0; v < kMrVec; ++v) {
                        hn::Store(hn::LoadU(d, a_col + v * N), d, dst + v * N);
                    }
                }
            } else {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* a_col = A + ii + kk * lda;
                    R* dst = a_p + kk * mr;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        dst[r] = a_col[r];
                    }
                    for (keel::usize r = cur_mr; r < mr; ++r) {
                        dst[r] = R(0);
                    }
                }
            }
        }
    } else {
        for (keel::usize ii = 0; ii < mc; ii += mr) {
            const keel::usize cur_mr = keel::min(mr, mc - ii);
            R* a_p = A_pack + ii * kc;
            keel::usize kk = 0;
            for (; kk + 4 <= kc; kk += 4) {
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const R* src = A + kk + (ii + r) * lda;
                    a_p[(kk + 0) * mr + r] = src[0];
                    a_p[(kk + 1) * mr + r] = src[1];
                    a_p[(kk + 2) * mr + r] = src[2];
                    a_p[(kk + 3) * mr + r] = src[3];
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    a_p[(kk + 0) * mr + r] = R(0);
                    a_p[(kk + 1) * mr + r] = R(0);
                    a_p[(kk + 2) * mr + r] = R(0);
                    a_p[(kk + 3) * mr + r] = R(0);
                }
            }
            for (; kk < kc; ++kk) {
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    a_p[kk * mr + r] = A[kk + (ii + r) * lda];
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    a_p[kk * mr + r] = R(0);
                }
            }
        }
    }
}

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_INLINE void MicrokernelReal(keel::usize kc, keel::usize cur_mr, keel::usize cur_nr, R alpha, const R* a_p,
                                const R* b_p, R eff_beta, R* c_ptr, keel::usize ldc) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize mr = kMrVec * N;

    for (keel::usize c = 0; c < cur_nr; ++c) {
        hwy::Prefetch(c_ptr + c * ldc);
    }

    hn::Vec<decltype(d)> acc[kMrVec * kNr];
    for (keel::usize idx = 0; idx < kMrVec * kNr; ++idx) {
        acc[idx] = hn::Zero(d);
    }

    auto step_k = [&](const R* a_step, const R* b_step) HWY_ATTR {
        hn::Vec<decltype(d)> a_vec[kMrVec];
        for (keel::usize v = 0; v < kMrVec; ++v) {
            a_vec[v] = hn::Load(d, a_step + v * N);
        }
        for (keel::usize j = 0; j < kNr; ++j) {
            const auto b_val = hn::Set(d, b_step[j]);
            for (keel::usize v = 0; v < kMrVec; ++v) {
                acc[j * kMrVec + v] = hn::MulAdd(a_vec[v], b_val, acc[j * kMrVec + v]);
            }
        }
    };

    keel::usize kk = 0;
    for (; kk + 4 <= kc; kk += 4) {
        hwy::Prefetch(a_p + (kk + 16) * mr);
        hwy::Prefetch(b_p + (kk + 16) * kNr);
        step_k(a_p + (kk + 0) * mr, b_p + (kk + 0) * kNr);
        step_k(a_p + (kk + 1) * mr, b_p + (kk + 1) * kNr);
        step_k(a_p + (kk + 2) * mr, b_p + (kk + 2) * kNr);
        step_k(a_p + (kk + 3) * mr, b_p + (kk + 3) * kNr);
    }
    for (; kk < kc; ++kk) {
        step_k(a_p + kk * mr, b_p + kk * kNr);
    }

    if (cur_mr == mr && cur_nr == kNr) {
        const auto v_alpha = hn::Set(d, alpha);
        if (eff_beta == R(0)) {
            for (keel::usize j = 0; j < kNr; ++j) {
                R* col_c = c_ptr + j * ldc;
                for (keel::usize v = 0; v < kMrVec; ++v) {
                    hn::StoreU(hn::Mul(acc[j * kMrVec + v], v_alpha), d, col_c + v * N);
                }
            }
        } else if (eff_beta == R(1)) {
            for (keel::usize j = 0; j < kNr; ++j) {
                R* col_c = c_ptr + j * ldc;
                for (keel::usize v = 0; v < kMrVec; ++v) {
                    const auto res = hn::MulAdd(acc[j * kMrVec + v], v_alpha, hn::LoadU(d, col_c + v * N));
                    hn::StoreU(res, d, col_c + v * N);
                }
            }
        } else {
            const auto v_beta = hn::Set(d, eff_beta);
            for (keel::usize j = 0; j < kNr; ++j) {
                R* col_c = c_ptr + j * ldc;
                for (keel::usize v = 0; v < kMrVec; ++v) {
                    const auto scaled = hn::Mul(acc[j * kMrVec + v], v_alpha);
                    const auto res = hn::MulAdd(hn::LoadU(d, col_c + v * N), v_beta, scaled);
                    hn::StoreU(res, d, col_c + v * N);
                }
            }
        }
    } else if (mr <= 64) {
        alignas(64) R tmp_c[64 * kNr];
        for (keel::usize j = 0; j < cur_nr; ++j) {
            for (keel::usize v = 0; v < kMrVec; ++v) {
                hn::Store(acc[j * kMrVec + v], d, tmp_c + j * mr + v * N);
            }
        }
        if (eff_beta == R(0)) {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                R* col_c = c_ptr + c * ldc;
                const R* src = tmp_c + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    col_c[r] = alpha * src[r];
                }
            }
        } else if (eff_beta == R(1)) {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                R* col_c = c_ptr + c * ldc;
                const R* src = tmp_c + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    col_c[r] += alpha * src[r];
                }
            }
        } else {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                R* col_c = c_ptr + c * ldc;
                const R* src = tmp_c + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    col_c[r] = eff_beta * col_c[r] + alpha * src[r];
                }
            }
        }
    } else {
        for (keel::usize c = 0; c < cur_nr; ++c) {
            R* col_c = c_ptr + c * ldc;
            const R* b_col = b_p + c;
            for (keel::usize r = 0; r < cur_mr; ++r) {
                R s = R(0);
                for (keel::usize p = 0; p < kc; ++p) {
                    s += a_p[p * mr + r] * b_col[p * kNr];
                }
                if (eff_beta == R(0)) {
                    col_c[r] = alpha * s;
                } else {
                    col_c[r] = eff_beta * col_c[r] + alpha * s;
                }
            }
        }
    }
}

template <RealScalar R>
void GemmRealKernel(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
                    R alpha, const R* A, keel::usize lda, const R* B, keel::usize ldb, R beta, R* C,
                    keel::usize ldc) noexcept {
    if (m == 0 || n == 0) return;

    if (transa == MatrixTranspose::ConjTrans) transa = MatrixTranspose::Trans;
    if (transb == MatrixTranspose::ConjTrans) transb = MatrixTranspose::Trans;

    if (k == 0 || alpha == R(0)) {
        if (beta == R(0)) {
            for (keel::usize j = 0; j < n; ++j) {
                keel::mem_set(C + j * ldc, 0, m * sizeof(R));
            }
        } else if (beta != R(1)) {
            for (keel::usize j = 0; j < n; ++j) {
                keel::linalg::scal(m, beta, C + j * ldc);
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    if (transa == MatrixTranspose::NoTrans && transb == MatrixTranspose::NoTrans &&
        m <= GemmBlocking<R>::kUnpackedMaxM && n <= GemmBlocking<R>::kUnpackedMaxN &&
        k <= GemmBlocking<R>::kUnpackedMaxK) {
        GemmRealUnpackedSmall(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);

#if HWY_ARCH_ARM_A64 || (HWY_ARCH_X86 && defined(HWY_AVX3) && HWY_TARGET <= HWY_AVX3)
    constexpr keel::usize kMrVec = 3;
    constexpr keel::usize kNr = 8;
#else
    constexpr keel::usize kMrVec = 2;
    constexpr keel::usize kNr = 6;
#endif
    const keel::usize mr = kMrVec * N;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(mc_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc_alloc * nc_alloc_pad, 64);
    R* a_pack = a_pack_slice.data();
    R* b_pack = b_pack_slice.data();

    for (keel::usize jc = 0; jc < n; jc += nc_block) {
        const keel::usize nc = keel::min(nc_block, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_block) {
            const keel::usize kc = keel::min(kc_block, k - pc);
            const R current_beta = (pc == 0) ? beta : R(1);

            const R* b_sub = (transb == MatrixTranspose::NoTrans) ? (B + pc + jc * ldb) : (B + jc + pc * ldb);
            PackBReal(kc, nc, nr, transb, b_sub, ldb, b_pack);

            for (keel::usize ic = 0; ic < m; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, m - ic);
                const R* a_sub = (transa == MatrixTranspose::NoTrans) ? (A + ic + pc * lda) : (A + pc + ic * lda);
                PackAReal<kMrVec>(mc, kc, transa, a_sub, lda, a_pack);

                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + jr * kc;
                    for (keel::usize ir = 0; ir < mc; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        const R* a_tile = a_pack + ir * kc;
                        R* c_tile = C + (ic + ir) + (jc + jr) * ldc;
                        MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_tile, b_tile, current_beta, c_tile,
                                                     ldc);
                    }
                }
            }
        }
    }

    keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
}

template <keel::usize kCols, ComplexScalar C>
void GemmComplexUnpackedCols(keel::usize m, keel::usize k, keel::usize j0, const C* alpha_ptr, const C* A,
                             keel::usize lda, const C* B, keel::usize ldb, const C* beta_ptr, C* C_mat,
                             keel::usize ldc) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize lanes = hn::Lanes(d);

    const C alpha = *alpha_ptr;
    const C beta = *beta_ptr;
    const bool alpha_one = (alpha.real() == R(1) && alpha.imag() == R(0));
    const bool alpha_real = (alpha.imag() == R(0));
    const bool beta_zero = (beta.real() == R(0) && beta.imag() == R(0));
    const bool beta_one = (beta.real() == R(1) && beta.imag() == R(0));

    const C* b_cols[kCols];
    C* c_cols[kCols];
    for (keel::usize col = 0; col < kCols; ++col) {
        b_cols[col] = B + (j0 + col) * ldb;
        c_cols[col] = C_mat + (j0 + col) * ldc;
    }

    auto apply_epilogue = [&](hn::Vec<decltype(d)> u_val, hn::Vec<decltype(d)> v_val) HWY_ATTR {
        alignas(64) R neg_pos_arr[64];
        for (keel::usize s = 0; s < lanes; s += 2) {
            neg_pos_arr[s + 0] = R(-1);
            neg_pos_arr[s + 1] = R(1);
        }
        const auto v_neg_pos = hn::Load(d, neg_pos_arr);
        const auto ab = hn::MulAdd(hn::Reverse2(d, v_val), v_neg_pos, u_val);
        if (alpha_one) return ab;
        if (alpha_real) return hn::Mul(ab, hn::Set(d, alpha.real()));
        alignas(64) R alpha_i_arr[64];
        for (keel::usize s = 0; s < lanes; s += 2) {
            alpha_i_arr[s + 0] = -alpha.imag();
            alpha_i_arr[s + 1] = alpha.imag();
        }
        return hn::MulAdd(hn::Reverse2(d, ab), hn::Load(d, alpha_i_arr), hn::Mul(ab, hn::Set(d, alpha.real())));
    };

    auto store_full = [&](R* dst, hn::Vec<decltype(d)> sc) HWY_ATTR {
        if (beta_zero) {
            hn::StoreU(sc, d, dst);
        } else if (beta_one) {
            hn::StoreU(hn::Add(hn::LoadU(d, dst), sc), d, dst);
        } else {
            alignas(64) R beta_i_arr[64];
            for (keel::usize s = 0; s < lanes; s += 2) {
                beta_i_arr[s + 0] = -beta.imag();
                beta_i_arr[s + 1] = beta.imag();
            }
            const auto old_v = hn::LoadU(d, dst);
            const auto b_old = hn::MulAdd(hn::Reverse2(d, old_v), hn::Load(d, beta_i_arr),
                                          hn::Mul(old_v, hn::Set(d, beta.real())));
            hn::StoreU(hn::Add(b_old, sc), d, dst);
        }
    };

    auto store_partial = [&](R* dst, hn::Vec<decltype(d)> sc, keel::usize rem_reals) HWY_ATTR {
        if (beta_zero) {
            hn::StoreN(sc, d, dst, rem_reals);
        } else if (beta_one) {
            hn::StoreN(hn::Add(hn::LoadN(d, dst, rem_reals), sc), d, dst, rem_reals);
        } else {
            alignas(64) R beta_i_arr[64];
            for (keel::usize s = 0; s < lanes; s += 2) {
                beta_i_arr[s + 0] = -beta.imag();
                beta_i_arr[s + 1] = beta.imag();
            }
            const auto old_v = hn::LoadN(d, dst, rem_reals);
            const auto b_old = hn::MulAdd(hn::Reverse2(d, old_v), hn::Load(d, beta_i_arr),
                                          hn::Mul(old_v, hn::Set(d, beta.real())));
            hn::StoreN(hn::Add(b_old, sc), d, dst, rem_reals);
        }
    };

    keel::usize i = 0;
    if (lanes >= 2 && lanes <= 64) {
        const keel::usize c_step = lanes / 2;
        const R* a_r_base = reinterpret_cast<const R*>(A);

        for (; i + 2 * c_step <= m; i += 2 * c_step) {
            hn::Vec<decltype(d)> u0[kCols], v0[kCols], u1[kCols], v1[kCols];
            for (keel::usize col = 0; col < kCols; ++col) {
                u0[col] = hn::Zero(d);
                v0[col] = hn::Zero(d);
                u1[col] = hn::Zero(d);
                v1[col] = hn::Zero(d);
            }
            keel::usize p = 0;
            for (; p + 4 <= k; p += 4) {
                for (keel::usize u = 0; u < 4; ++u) {
                    const R* a_p = a_r_base + 2 * (i + (p + u) * lda);
                    const auto a0 = hn::LoadU(d, a_p + 0 * lanes);
                    const auto a1 = hn::LoadU(d, a_p + 1 * lanes);
                    for (keel::usize col = 0; col < kCols; ++col) {
                        const R* bp = reinterpret_cast<const R*>(b_cols[col] + p + u);
                        const auto b_re = hn::Set(d, bp[0]);
                        u0[col] = hn::MulAdd(a0, b_re, u0[col]);
                        u1[col] = hn::MulAdd(a1, b_re, u1[col]);
                        const auto b_im = hn::Set(d, bp[1]);
                        v0[col] = hn::MulAdd(a0, b_im, v0[col]);
                        v1[col] = hn::MulAdd(a1, b_im, v1[col]);
                    }
                }
            }
            for (; p < k; ++p) {
                const R* a_p = a_r_base + 2 * (i + p * lda);
                const auto a0 = hn::LoadU(d, a_p + 0 * lanes);
                const auto a1 = hn::LoadU(d, a_p + 1 * lanes);
                for (keel::usize col = 0; col < kCols; ++col) {
                    const R* bp = reinterpret_cast<const R*>(b_cols[col] + p);
                    const auto b_re = hn::Set(d, bp[0]);
                    u0[col] = hn::MulAdd(a0, b_re, u0[col]);
                    u1[col] = hn::MulAdd(a1, b_re, u1[col]);
                    const auto b_im = hn::Set(d, bp[1]);
                    v0[col] = hn::MulAdd(a0, b_im, v0[col]);
                    v1[col] = hn::MulAdd(a1, b_im, v1[col]);
                }
            }
            for (keel::usize col = 0; col < kCols; ++col) {
                R* c_r = reinterpret_cast<R*>(c_cols[col] + i);
                store_full(c_r + 0 * lanes, apply_epilogue(u0[col], v0[col]));
                store_full(c_r + 1 * lanes, apply_epilogue(u1[col], v1[col]));
            }
        }

        for (; i + c_step <= m; i += c_step) {
            hn::Vec<decltype(d)> u0[kCols], v0[kCols];
            for (keel::usize col = 0; col < kCols; ++col) {
                u0[col] = hn::Zero(d);
                v0[col] = hn::Zero(d);
            }
            keel::usize p = 0;
            for (; p + 4 <= k; p += 4) {
                for (keel::usize u = 0; u < 4; ++u) {
                    const auto a0 = hn::LoadU(d, a_r_base + 2 * (i + (p + u) * lda));
                    for (keel::usize col = 0; col < kCols; ++col) {
                        const R* bp = reinterpret_cast<const R*>(b_cols[col] + p + u);
                        u0[col] = hn::MulAdd(a0, hn::Set(d, bp[0]), u0[col]);
                        v0[col] = hn::MulAdd(a0, hn::Set(d, bp[1]), v0[col]);
                    }
                }
            }
            for (; p < k; ++p) {
                const auto a0 = hn::LoadU(d, a_r_base + 2 * (i + p * lda));
                for (keel::usize col = 0; col < kCols; ++col) {
                    const R* bp = reinterpret_cast<const R*>(b_cols[col] + p);
                    u0[col] = hn::MulAdd(a0, hn::Set(d, bp[0]), u0[col]);
                    v0[col] = hn::MulAdd(a0, hn::Set(d, bp[1]), v0[col]);
                }
            }
            for (keel::usize col = 0; col < kCols; ++col) {
                R* c_r = reinterpret_cast<R*>(c_cols[col] + i);
                store_full(c_r, apply_epilogue(u0[col], v0[col]));
            }
        }

        if (i < m) {
            const keel::usize rem_cplx = m - i;
            const keel::usize rem_reals = rem_cplx * 2;
            hn::Vec<decltype(d)> u0[kCols], v0[kCols];
            for (keel::usize col = 0; col < kCols; ++col) {
                u0[col] = hn::Zero(d);
                v0[col] = hn::Zero(d);
            }
            for (keel::usize p = 0; p < k; ++p) {
                const auto a0 = hn::LoadN(d, a_r_base + 2 * (i + p * lda), rem_reals);
                for (keel::usize col = 0; col < kCols; ++col) {
                    const R* bp = reinterpret_cast<const R*>(b_cols[col] + p);
                    u0[col] = hn::MulAdd(a0, hn::Set(d, bp[0]), u0[col]);
                    v0[col] = hn::MulAdd(a0, hn::Set(d, bp[1]), v0[col]);
                }
            }
            for (keel::usize col = 0; col < kCols; ++col) {
                R* c_r = reinterpret_cast<R*>(c_cols[col] + i);
                store_partial(c_r, apply_epilogue(u0[col], v0[col]), rem_reals);
            }
            return;
        }
        return;
    }

    for (; i < m; ++i) {
        C acc[kCols];
        for (keel::usize col = 0; col < kCols; ++col) {
            acc[col] = C(R(0), R(0));
        }
        for (keel::usize p = 0; p < k; ++p) {
            const C av = A[i + p * lda];
            for (keel::usize col = 0; col < kCols; ++col) {
                acc[col] += av * b_cols[col][p];
            }
        }
        for (keel::usize col = 0; col < kCols; ++col) {
            if (beta_zero) {
                c_cols[col][i] = alpha * acc[col];
            } else if (beta_one) {
                c_cols[col][i] += alpha * acc[col];
            } else {
                c_cols[col][i] = beta * c_cols[col][i] + alpha * acc[col];
            }
        }
    }
}

template <ComplexScalar C>
void GemmComplexUnpackedSmall(keel::usize m, keel::usize n, keel::usize k, C alpha, const C* A, keel::usize lda,
                              const C* B, keel::usize ldb, C beta, C* C_mat, keel::usize ldc) noexcept {
    keel::usize j = 0;
    for (; j + 3 <= n; j += 3) {
        GemmComplexUnpackedCols<3>(m, k, j, &alpha, A, lda, B, ldb, &beta, C_mat, ldc);
    }
    for (; j < n; ++j) {
        GemmComplexUnpackedCols<1>(m, k, j, &alpha, A, lda, B, ldb, &beta, C_mat, ldc);
    }
}

template <ComplexScalar C>
void PackBComplex(keel::usize kc, keel::usize nc, keel::usize nr, MatrixTranspose transb, const C* B, keel::usize ldb,
                  RealOf<C>* B_pack_r) noexcept {
    using R = RealOf<C>;
    const bool notrans = (transb == MatrixTranspose::NoTrans);
    const bool conj_b = (transb == MatrixTranspose::ConjTrans);
    const keel::usize stride = 2 * nr;

    if (notrans) {
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, nc - jr);
            R* b_p = B_pack_r + 2 * jr * kc;
            if (cur_nr == nr) {
                const C* b_base = B + jr * ldb;
                keel::usize kk = 0;
                for (; kk + 4 <= kc; kk += 4) {
                    for (keel::usize c = 0; c < nr; ++c) {
                        const C* bc = b_base + c * ldb + kk;
                        b_p[(kk + 0) * stride + 2 * c + 0] = bc[0].real();
                        b_p[(kk + 0) * stride + 2 * c + 1] = bc[0].imag();
                        b_p[(kk + 1) * stride + 2 * c + 0] = bc[1].real();
                        b_p[(kk + 1) * stride + 2 * c + 1] = bc[1].imag();
                        b_p[(kk + 2) * stride + 2 * c + 0] = bc[2].real();
                        b_p[(kk + 2) * stride + 2 * c + 1] = bc[2].imag();
                        b_p[(kk + 3) * stride + 2 * c + 0] = bc[3].real();
                        b_p[(kk + 3) * stride + 2 * c + 1] = bc[3].imag();
                    }
                }
                for (; kk < kc; ++kk) {
                    R* dst = b_p + kk * stride;
                    for (keel::usize c = 0; c < nr; ++c) {
                        const C val = b_base[c * ldb + kk];
                        dst[2 * c + 0] = val.real();
                        dst[2 * c + 1] = val.imag();
                    }
                }
            } else {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    R* dst = b_p + kk * stride;
                    for (keel::usize c = 0; c < cur_nr; ++c) {
                        const C val = B[kk + (jr + c) * ldb];
                        dst[2 * c + 0] = val.real();
                        dst[2 * c + 1] = val.imag();
                    }
                    for (keel::usize c = cur_nr; c < nr; ++c) {
                        dst[2 * c + 0] = R(0);
                        dst[2 * c + 1] = R(0);
                    }
                }
            }
        }
    } else {
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, nc - jr);
            R* b_p = B_pack_r + 2 * jr * kc;
            for (keel::usize kk = 0; kk < kc; ++kk) {
                const C* b_row = B + jr + kk * ldb;
                R* dst = b_p + kk * stride;
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    const C val = b_row[c];
                    dst[2 * c + 0] = val.real();
                    dst[2 * c + 1] = conj_b ? -val.imag() : val.imag();
                }
                for (keel::usize c = cur_nr; c < nr; ++c) {
                    dst[2 * c + 0] = R(0);
                    dst[2 * c + 1] = R(0);
                }
            }
        }
    }
}

template <keel::usize kMrRealVec, ComplexScalar C>
void PackAComplexInterleaved(keel::usize mc, keel::usize kc, MatrixTranspose transa, const C* A, keel::usize lda,
                              RealOf<C>* A_pack_r) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize a_stride = kMrRealVec * N;
    const keel::usize mr_cplx = a_stride / 2;
    const bool notrans = (transa == MatrixTranspose::NoTrans);
    const bool conj_a = (transa == MatrixTranspose::ConjTrans);

    if (notrans) {
        for (keel::usize ii = 0; ii < mc; ii += mr_cplx) {
            const keel::usize cur_mr = keel::min(mr_cplx, mc - ii);
            R* a_p = A_pack_r + 2 * ii * kc;
            if (cur_mr == mr_cplx) {
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* src = reinterpret_cast<const R*>(A + ii + kk * lda);
                    R* dst = a_p + kk * a_stride;
                    for (keel::usize v = 0; v < kMrRealVec; ++v) {
                        hn::Store(hn::LoadU(d, src + v * N), d, dst + v * N);
                    }
                }
            } else {
                const keel::usize cur_reals = 2 * cur_mr;
                for (keel::usize kk = 0; kk < kc; ++kk) {
                    const R* src = reinterpret_cast<const R*>(A + ii + kk * lda);
                    R* dst = a_p + kk * a_stride;
                    for (keel::usize s = 0; s < cur_reals; ++s) {
                        dst[s] = src[s];
                    }
                    for (keel::usize s = cur_reals; s < a_stride; ++s) {
                        dst[s] = R(0);
                    }
                }
            }
        }
    } else {
        for (keel::usize ii = 0; ii < mc; ii += mr_cplx) {
            const keel::usize cur_mr = keel::min(mr_cplx, mc - ii);
            R* a_p = A_pack_r + 2 * ii * kc;
            keel::usize kk = 0;
            for (; kk + 4 <= kc; kk += 4) {
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const C* src = A + kk + (ii + r) * lda;
                    for (keel::usize u = 0; u < 4; ++u) {
                        R* dst = a_p + (kk + u) * a_stride;
                        dst[2 * r + 0] = src[u].real();
                        dst[2 * r + 1] = conj_a ? -src[u].imag() : src[u].imag();
                    }
                }
                for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
                    for (keel::usize u = 0; u < 4; ++u) {
                        R* dst = a_p + (kk + u) * a_stride;
                        dst[2 * r + 0] = R(0);
                        dst[2 * r + 1] = R(0);
                    }
                }
            }
            for (; kk < kc; ++kk) {
                R* dst = a_p + kk * a_stride;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const C val = A[kk + (ii + r) * lda];
                    dst[2 * r + 0] = val.real();
                    dst[2 * r + 1] = conj_a ? -val.imag() : val.imag();
                }
                for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
                    dst[2 * r + 0] = R(0);
                    dst[2 * r + 1] = R(0);
                }
            }
        }
    }
}

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_INLINE void MicrokernelComplexInterleaved(keel::usize kc, keel::usize cur_mr, keel::usize cur_nr,
                                              const C* alpha_ptr, const RealOf<C>* a_p, const RealOf<C>* b_p,
                                              const C* eff_beta_ptr, C* c_ptr, keel::usize ldc) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize a_stride = kMrRealVec * N;
    const keel::usize mr_cplx = a_stride / 2;
    const keel::usize b_stride = 2 * kNr;

    for (keel::usize c = 0; c < cur_nr; ++c) {
        hwy::Prefetch(c_ptr + c * ldc);
    }

    hn::Vec<decltype(d)> u_acc[kMrRealVec * kNr];
    hn::Vec<decltype(d)> v_acc[kMrRealVec * kNr];
    for (keel::usize idx = 0; idx < kMrRealVec * kNr; ++idx) {
        u_acc[idx] = hn::Zero(d);
        v_acc[idx] = hn::Zero(d);
    }

    auto step_k = [&](const R* a_step, const R* b_step) HWY_ATTR {
        hn::Vec<decltype(d)> a_vec[kMrRealVec];
        for (keel::usize v = 0; v < kMrRealVec; ++v) {
            a_vec[v] = hn::Load(d, a_step + v * N);
        }
        for (keel::usize j = 0; j < kNr; ++j) {
            const auto br = hn::Set(d, b_step[2 * j + 0]);
            for (keel::usize v = 0; v < kMrRealVec; ++v) {
                u_acc[j * kMrRealVec + v] = hn::MulAdd(a_vec[v], br, u_acc[j * kMrRealVec + v]);
            }
            const auto bi = hn::Set(d, b_step[2 * j + 1]);
            for (keel::usize v = 0; v < kMrRealVec; ++v) {
                v_acc[j * kMrRealVec + v] = hn::MulAdd(a_vec[v], bi, v_acc[j * kMrRealVec + v]);
            }
        }
    };

    keel::usize kk = 0;
    for (; kk + 4 <= kc; kk += 4) {
        hwy::Prefetch(a_p + (kk + 16) * a_stride);
        hwy::Prefetch(b_p + (kk + 16) * b_stride);
        step_k(a_p + (kk + 0) * a_stride, b_p + (kk + 0) * b_stride);
        step_k(a_p + (kk + 1) * a_stride, b_p + (kk + 1) * b_stride);
        step_k(a_p + (kk + 2) * a_stride, b_p + (kk + 2) * b_stride);
        step_k(a_p + (kk + 3) * a_stride, b_p + (kk + 3) * b_stride);
    }
    for (; kk < kc; ++kk) {
        step_k(a_p + kk * a_stride, b_p + kk * b_stride);
    }

    const C alpha = *alpha_ptr;
    const C eff_beta = *eff_beta_ptr;
    const bool alpha_one = (alpha.real() == R(1) && alpha.imag() == R(0));
    const bool alpha_real = (alpha.imag() == R(0));
    const bool beta_zero = (eff_beta.real() == R(0) && eff_beta.imag() == R(0));
    const bool beta_one = (eff_beta.real() == R(1) && eff_beta.imag() == R(0));

    if (N >= 2 && N <= 64) {
        alignas(64) R neg_pos_arr[64];
        for (keel::usize s = 0; s < N; s += 2) {
            neg_pos_arr[s + 0] = R(-1);
            neg_pos_arr[s + 1] = R(1);
        }
        const auto v_neg_pos = hn::Load(d, neg_pos_arr);

        if (cur_mr == mr_cplx && cur_nr == kNr) {
            alignas(64) R alpha_i_arr[64];
            alignas(64) R beta_i_arr[64];
            for (keel::usize s = 0; s < N; s += 2) {
                alpha_i_arr[s + 0] = -alpha.imag();
                alpha_i_arr[s + 1] = alpha.imag();
                beta_i_arr[s + 0] = -eff_beta.imag();
                beta_i_arr[s + 1] = eff_beta.imag();
            }
            const auto v_ar = hn::Set(d, alpha.real());
            const auto v_ai = hn::Load(d, alpha_i_arr);
            const auto v_br = hn::Set(d, eff_beta.real());
            const auto v_bi = hn::Load(d, beta_i_arr);

            for (keel::usize j = 0; j < kNr; ++j) {
                R* col_r = reinterpret_cast<R*>(c_ptr + j * ldc);
                for (keel::usize v = 0; v < kMrRealVec; ++v) {
                    const keel::usize idx = j * kMrRealVec + v;
                    const auto ab = hn::MulAdd(hn::Reverse2(d, v_acc[idx]), v_neg_pos, u_acc[idx]);
                    const auto sc = alpha_one
                                        ? ab
                                        : (alpha_real
                                               ? hn::Mul(ab, v_ar)
                                               : hn::MulAdd(hn::Reverse2(d, ab), v_ai, hn::Mul(ab, v_ar)));
                    if (beta_zero) {
                        hn::StoreU(sc, d, col_r + v * N);
                    } else if (beta_one) {
                        hn::StoreU(hn::Add(hn::LoadU(d, col_r + v * N), sc), d, col_r + v * N);
                    } else {
                        const auto old_v = hn::LoadU(d, col_r + v * N);
                        const auto b_old = hn::MulAdd(hn::Reverse2(d, old_v), v_bi, hn::Mul(old_v, v_br));
                        hn::StoreU(hn::Add(b_old, sc), d, col_r + v * N);
                    }
                }
            }
            return;
        } else if (mr_cplx <= 64) {
            alignas(64) C tmp_c[64 * kNr];
            for (keel::usize j = 0; j < cur_nr; ++j) {
                R* dst_r = reinterpret_cast<R*>(tmp_c + j * mr_cplx);
                for (keel::usize v = 0; v < kMrRealVec; ++v) {
                    const keel::usize idx = j * kMrRealVec + v;
                    const auto ab = hn::MulAdd(hn::Reverse2(d, v_acc[idx]), v_neg_pos, u_acc[idx]);
                    hn::StoreU(ab, d, dst_r + v * N);
                }
            }
            if (beta_zero) {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    C* col_c = c_ptr + c * ldc;
                    const C* src = tmp_c + c * mr_cplx;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        col_c[r] = alpha_one ? src[r] : (alpha * src[r]);
                    }
                }
            } else if (beta_one) {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    C* col_c = c_ptr + c * ldc;
                    const C* src = tmp_c + c * mr_cplx;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        col_c[r] += alpha_one ? src[r] : (alpha * src[r]);
                    }
                }
            } else {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    C* col_c = c_ptr + c * ldc;
                    const C* src = tmp_c + c * mr_cplx;
                    for (keel::usize r = 0; r < cur_mr; ++r) {
                        col_c[r] = eff_beta * col_c[r] + (alpha_one ? src[r] : (alpha * src[r]));
                    }
                }
            }
            return;
        }
    }

    for (keel::usize c = 0; c < cur_nr; ++c) {
        C* col_c = c_ptr + c * ldc;
        const R* b_col = b_p + 2 * c;
        for (keel::usize r = 0; r < cur_mr; ++r) {
            R acc_r = R(0);
            R acc_i = R(0);
            for (keel::usize p = 0; p < kc; ++p) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                const R ar_v = a_p[p * a_stride + 2 * r + 0];
                const R ai_v = a_p[p * a_stride + 2 * r + 1];
                const R br_v = b_col[p * b_stride + 0];
                const R bi_v = b_col[p * b_stride + 1];
                acc_r += ar_v * br_v - ai_v * bi_v;
                acc_i += ar_v * bi_v + ai_v * br_v;
            }
            const C acc(acc_r, acc_i);
            if (beta_zero) {
                col_c[r] = alpha * acc;
            } else {
                col_c[r] = eff_beta * col_c[r] + alpha * acc;
            }
        }
    }
}

template <ComplexScalar C>
void GemmComplexKernel(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
                       C alpha, const C* A, keel::usize lda, const C* B, keel::usize ldb, C beta, C* C_mat,
                       keel::usize ldc) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return;

    if (k == 0 || (alpha.real() == R(0) && alpha.imag() == R(0))) {
        if (beta.real() == R(0) && beta.imag() == R(0)) {
            for (keel::usize j = 0; j < n; ++j) {
                keel::mem_set(C_mat + j * ldc, 0, m * sizeof(C));
            }
        } else if (beta.real() != R(1) || beta.imag() != R(0)) {
            for (keel::usize j = 0; j < n; ++j) {
                keel::linalg::scal(m, beta, C_mat + j * ldc);
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    if (transa == MatrixTranspose::NoTrans && transb == MatrixTranspose::NoTrans &&
        m <= GemmBlocking<C>::kUnpackedMaxM && n <= GemmBlocking<C>::kUnpackedMaxN &&
        k <= GemmBlocking<C>::kUnpackedMaxK) {
        GemmComplexUnpackedSmall(m, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc);
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);

    if (N < 2) {
        const bool beta_zero = (beta.real() == R(0) && beta.imag() == R(0));
        const bool beta_one = (beta.real() == R(1) && beta.imag() == R(0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) {
                C sum(R(0), R(0));
                for (keel::usize p = 0; p < k; ++p) {
                    C av = (transa == MatrixTranspose::NoTrans) ? A[i + p * lda] : A[p + i * lda];
                    if (transa == MatrixTranspose::ConjTrans) av = keel::conj(av);
                    C bv = (transb == MatrixTranspose::NoTrans) ? B[p + j * ldb] : B[j + p * ldb];
                    if (transb == MatrixTranspose::ConjTrans) bv = keel::conj(bv);
                    sum += av * bv;
                }
                if (beta_zero) {
                    C_mat[i + j * ldc] = alpha * sum;
                } else if (beta_one) {
                    C_mat[i + j * ldc] += alpha * sum;
                } else {
                    C_mat[i + j * ldc] = beta * C_mat[i + j * ldc] + alpha * sum;
                }
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

#if HWY_ARCH_ARM_A64 || (HWY_ARCH_X86 && defined(HWY_AVX3) && HWY_TARGET <= HWY_AVX3)
    constexpr keel::usize kMrRealVec = 3;
    constexpr keel::usize kNr = 4;
#else
    constexpr keel::usize kMrRealVec = 2;
    constexpr keel::usize kNr = 3;
#endif
    const keel::usize mr = kMrRealVec * (N / 2);
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(2 * mc_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(2 * kc_alloc * nc_alloc_pad, 64);
    R* a_pack = a_pack_slice.data();
    R* b_pack = b_pack_slice.data();

    for (keel::usize jc = 0; jc < n; jc += nc_block) {
        const keel::usize nc = keel::min(nc_block, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_block) {
            const keel::usize kc = keel::min(kc_block, k - pc);
            const C current_beta = (pc == 0) ? beta : C(R(1), R(0));

            const C* b_sub = (transb == MatrixTranspose::NoTrans) ? (B + pc + jc * ldb) : (B + jc + pc * ldb);
            PackBComplex(kc, nc, nr, transb, b_sub, ldb, b_pack);

            for (keel::usize ic = 0; ic < m; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, m - ic);
                const C* a_sub = (transa == MatrixTranspose::NoTrans) ? (A + ic + pc * lda) : (A + pc + ic * lda);
                PackAComplexInterleaved<kMrRealVec>(mc, kc, transa, a_sub, lda, a_pack);

                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + 2 * jr * kc;
                    for (keel::usize ir = 0; ir < mc; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        const R* a_tile = a_pack + 2 * ir * kc;
                        C* c_tile = C_mat + (ic + ir) + (jc + jr) * ldc;
                        MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha, a_tile, b_tile,
                                                                       &current_beta, c_tile, ldc);
                    }
                }
            }
        }
    }

    keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
}

void GemmFloatKernel(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
                     keel::f32 alpha, const keel::f32* A, keel::usize lda, const keel::f32* B, keel::usize ldb,
                     keel::f32 beta, keel::f32* C, keel::usize ldc) {
    GemmRealKernel<keel::f32>(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void GemmDoubleKernel(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
                      keel::f64 alpha, const keel::f64* A, keel::usize lda, const keel::f64* B, keel::usize ldb,
                      keel::f64 beta, keel::f64* C, keel::usize ldc) {
    GemmRealKernel<keel::f64>(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void GemmComplexFloatKernel(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
                            keel::usize k, keel::c32 alpha, const keel::c32* A, keel::usize lda, const keel::c32* B,
                            keel::usize ldb, keel::c32 beta, keel::c32* C, keel::usize ldc) {
    GemmComplexKernel<keel::c32>(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void GemmComplexDoubleKernel(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
                             keel::usize k, keel::c64 alpha, const keel::c64* A, keel::usize lda, const keel::c64* B,
                             keel::usize ldb, keel::c64 beta, keel::c64* C, keel::usize ldc) {
    GemmComplexKernel<keel::c64>(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}



bool LuPanelDoubleKernel(keel::f64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);

    for (keel::usize j = 0; j < n; ++j) {
        keel::usize pivot = j;
        keel::f64 pmax = keel::abs(A[j + j * lda]);
        const keel::f64 *c_ptr = A + j * lda;
        const keel::usize rem_piv = m - (j + 1);

        if (rem_piv >= N) {
            keel::usize i = j + 1;
            auto v_max = hn::Set(d, pmax);
            for (; i + N <= m; i += N) {
                auto v_val = hn::Abs(hn::LoadU(d, c_ptr + i));
                v_max = hn::Max(v_max, v_val);
            }
            const keel::f64 vec_pmax = hn::ReduceMax(d, v_max);
            if (vec_pmax > pmax) {
                for (keel::usize k = j + 1; k < m; ++k) {
                    const keel::f64 v = keel::abs(c_ptr[k]);
                    if (v > pmax) {
                        pmax = v;
                        pivot = k;
                    }
                }
            } else {
                for (; i < m; ++i) {
                    const keel::f64 v = keel::abs(c_ptr[i]);
                    if (v > pmax) {
                        pmax = v;
                        pivot = i;
                    }
                }
            }
        } else {
            for (keel::usize i = j + 1; i < m; ++i) {
                const keel::f64 v = keel::abs(c_ptr[i]);
                if (v > pmax) { pmax = v; pivot = i; }
            }
        }

        if (pmax == 0.0) return false;
        piv[j] = as<keel::i32>(pivot + offset_row);
        if (pivot != j) {
            keel::f64 *r1 = A + j;
            keel::f64 *r2 = A + pivot;
            keel::usize col = 0;
            for (; col + 8 <= n; col += 8) {
                keel::f64 t0 = r1[(col + 0) * lda]; r1[(col + 0) * lda] = r2[(col + 0) * lda]; r2[(col + 0) * lda] = t0;
                keel::f64 t1 = r1[(col + 1) * lda]; r1[(col + 1) * lda] = r2[(col + 1) * lda]; r2[(col + 1) * lda] = t1;
                keel::f64 t2 = r1[(col + 2) * lda]; r1[(col + 2) * lda] = r2[(col + 2) * lda]; r2[(col + 2) * lda] = t2;
                keel::f64 t3 = r1[(col + 3) * lda]; r1[(col + 3) * lda] = r2[(col + 3) * lda]; r2[(col + 3) * lda] = t3;
                keel::f64 t4 = r1[(col + 4) * lda]; r1[(col + 4) * lda] = r2[(col + 4) * lda]; r2[(col + 4) * lda] = t4;
                keel::f64 t5 = r1[(col + 5) * lda]; r1[(col + 5) * lda] = r2[(col + 5) * lda]; r2[(col + 5) * lda] = t5;
                keel::f64 t6 = r1[(col + 6) * lda]; r1[(col + 6) * lda] = r2[(col + 6) * lda]; r2[(col + 6) * lda] = t6;
                keel::f64 t7 = r1[(col + 7) * lda]; r1[(col + 7) * lda] = r2[(col + 7) * lda]; r2[(col + 7) * lda] = t7;
            }
            for (; col < n; ++col) {
                keel::f64 t = r1[col * lda]; r1[col * lda] = r2[col * lda]; r2[col * lda] = t;
            }
        }
        const keel::f64 inv_pivot = 1.0 / A[j + j * lda];
        keel::f64 *scale_ptr = A + j * lda + (j + 1);
        const keel::usize rem_scale = m - (j + 1);
        auto v_inv = hn::Set(d, inv_pivot);
        keel::usize si = 0;
        for (; si + N <= rem_scale; si += N) {
            hn::StoreU(hn::Mul(hn::LoadU(d, scale_ptr + si), v_inv), d, scale_ptr + si);
        }
        for (; si < rem_scale; ++si) {
            scale_ptr[si] *= inv_pivot;
        }

        const keel::f64 *l_col = A + j * lda;
        const keel::usize rem_m = m - (j + 1);

        keel::usize col = j + 1;
        for (; col + 4 <= n; col += 4) {
            const keel::f64 f0 = A[j + (col + 0) * lda];
            const keel::f64 f1 = A[j + (col + 1) * lda];
            const keel::f64 f2 = A[j + (col + 2) * lda];
            const keel::f64 f3 = A[j + (col + 3) * lda];

            keel::f64 *c0 = A + (col + 0) * lda + (j + 1);
            keel::f64 *c1 = A + (col + 1) * lda + (j + 1);
            keel::f64 *c2 = A + (col + 2) * lda + (j + 1);
            keel::f64 *c3 = A + (col + 3) * lda + (j + 1);
            const keel::f64 *x_ptr = l_col + (j + 1);

            if (rem_m > 0) {
                auto v_nf0 = hn::Set(d, -f0);
                auto v_nf1 = hn::Set(d, -f1);
                auto v_nf2 = hn::Set(d, -f2);
                auto v_nf3 = hn::Set(d, -f3);

                keel::usize idx = 0;
                for (; idx + N <= rem_m; idx += N) {
                    auto v_x = hn::LoadU(d, x_ptr + idx);
                    hn::StoreU(hn::MulAdd(v_x, v_nf0, hn::LoadU(d, c0 + idx)), d, c0 + idx);
                    hn::StoreU(hn::MulAdd(v_x, v_nf1, hn::LoadU(d, c1 + idx)), d, c1 + idx);
                    hn::StoreU(hn::MulAdd(v_x, v_nf2, hn::LoadU(d, c2 + idx)), d, c2 + idx);
                    hn::StoreU(hn::MulAdd(v_x, v_nf3, hn::LoadU(d, c3 + idx)), d, c3 + idx);
                }
                for (; idx < rem_m; ++idx) {
                    const keel::f64 vx = x_ptr[idx];
                    c0[idx] += vx * (-f0);
                    c1[idx] += vx * (-f1);
                    c2[idx] += vx * (-f2);
                    c3[idx] += vx * (-f3);
                }
            }
        }
        for (; col < n; ++col) {
            const keel::f64 f = A[j + col * lda];
            if (f == 0.0) continue;
            keel::f64 *col_ptr = A + col * lda;

            if (rem_m > 0) {
                const keel::f64 *x_ptr = l_col + (j + 1);
                keel::f64 *y_ptr = col_ptr + (j + 1);
                auto v_neg_f = hn::Set(d, -f);

                keel::usize idx = 0;
                for (; idx + N <= rem_m; idx += N) {
                    auto v_y = hn::MulAdd(hn::LoadU(d, x_ptr + idx), v_neg_f, hn::LoadU(d, y_ptr + idx));
                    hn::StoreU(v_y, d, y_ptr + idx);
                }
                for (; idx < rem_m; ++idx) {
                    y_ptr[idx] += x_ptr[idx] * (-f);
                }
            }
        }
    }
    return true;
}

bool LuPanelComplexKernel(keel::c64 *A_cplx, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    keel::f64 *A = reinterpret_cast<keel::f64*>(A_cplx);

    for (keel::usize j = 0; j < n; ++j) {
        keel::usize pivot = j;
        keel::f64 pmax = keel::norm(A_cplx[j + j * lda]);
        
        // Pivot search (scalar is sufficient for complex magnitude since it's O(m))
        for (keel::usize i = j + 1; i < m; ++i) {
            keel::f64 v = keel::norm(A_cplx[i + j * lda]);
            if (v > pmax) { pmax = v; pivot = i; }
        }

        if (pmax == 0.0) return false;
        piv[j] = as<keel::i32>(pivot + offset_row);
        
        if (pivot != j) {
            keel::c64 *r1 = A_cplx + j;
            keel::c64 *r2 = A_cplx + pivot;
            keel::usize col = 0;
            for (; col + 4 <= n; col += 4) {
                keel::swap(r1[(col + 0) * lda], r2[(col + 0) * lda]);
                keel::swap(r1[(col + 1) * lda], r2[(col + 1) * lda]);
                keel::swap(r1[(col + 2) * lda], r2[(col + 2) * lda]);
                keel::swap(r1[(col + 3) * lda], r2[(col + 3) * lda]);
            }
            for (; col < n; ++col) {
                keel::swap(r1[col * lda], r2[col * lda]);
            }
        }

        const keel::c64 inv_pivot = 1.0 / A_cplx[j + j * lda];
        for (keel::usize i = j + 1; i < m; ++i) {
            A_cplx[i + j * lda] *= inv_pivot;
        }

        const keel::f64 *l_col = A + 2 * j * lda;
        const keel::usize rem_m = m - (j + 1);
        
        keel::usize col = j + 1;
        for (; col + 2 <= n; col += 2) {
            const keel::c64 f0 = A_cplx[j + (col + 0) * lda];
            const keel::c64 f1 = A_cplx[j + (col + 1) * lda];
            
            keel::f64 *c0 = A + 2 * (col + 0) * lda + 2 * (j + 1);
            keel::f64 *c1 = A + 2 * (col + 1) * lda + 2 * (j + 1);
            const keel::f64 *x_ptr = l_col + 2 * (j + 1);

            if (rem_m > 0) {
                auto v_fr0 = hn::Set(d, f0.real());
                auto v_fi0 = hn::Set(d, f0.imag());
                auto v_fr1 = hn::Set(d, f1.real());
                auto v_fi1 = hn::Set(d, f1.imag());

                keel::usize idx = 0;
                for (; idx + N <= rem_m; idx += N) {
                    hn::Vec<decltype(d)> xr, xi;
                    hn::LoadInterleaved2(d, x_ptr + 2 * idx, xr, xi);
                    
                    hn::Vec<decltype(d)> yr0, yi0;
                    hn::LoadInterleaved2(d, c0 + 2 * idx, yr0, yi0);
                    auto yr_out0 = hn::MulAdd(xi, v_fi0, hn::NegMulAdd(xr, v_fr0, yr0));
                    auto yi_out0 = hn::NegMulAdd(xi, v_fr0, hn::NegMulAdd(xr, v_fi0, yi0));
                    hn::StoreInterleaved2(yr_out0, yi_out0, d, c0 + 2 * idx);

                    hn::Vec<decltype(d)> yr1, yi1;
                    hn::LoadInterleaved2(d, c1 + 2 * idx, yr1, yi1);
                    auto yr_out1 = hn::MulAdd(xi, v_fi1, hn::NegMulAdd(xr, v_fr1, yr1));
                    auto yi_out1 = hn::NegMulAdd(xi, v_fr1, hn::NegMulAdd(xr, v_fi1, yi1));
                    hn::StoreInterleaved2(yr_out1, yi_out1, d, c1 + 2 * idx);
                }
                for (; idx < rem_m; ++idx) {
                    A_cplx[idx + (j + 1) + (col + 0) * lda] -= A_cplx[idx + (j + 1) + j * lda] * f0;
                    A_cplx[idx + (j + 1) + (col + 1) * lda] -= A_cplx[idx + (j + 1) + j * lda] * f1;
                }
            }
        }
        for (; col < n; ++col) {
            const keel::c64 f = A_cplx[j + col * lda];
            if (f.real() == 0.0 && f.imag() == 0.0) continue;
            
            keel::f64 *c_col = A + 2 * col * lda + 2 * (j + 1);
            const keel::f64 *x_ptr = l_col + 2 * (j + 1);
            
            if (rem_m > 0) {
                auto v_fr = hn::Set(d, f.real());
                auto v_fi = hn::Set(d, f.imag());
                
                keel::usize idx = 0;
                for (; idx + N <= rem_m; idx += N) {
                    hn::Vec<decltype(d)> xr, xi;
                    hn::LoadInterleaved2(d, x_ptr + 2 * idx, xr, xi);
                    
                    hn::Vec<decltype(d)> yr, yi;
                    hn::LoadInterleaved2(d, c_col + 2 * idx, yr, yi);
                    auto yr_out = hn::MulAdd(xi, v_fi, hn::NegMulAdd(xr, v_fr, yr));
                    auto yi_out = hn::NegMulAdd(xi, v_fr, hn::NegMulAdd(xr, v_fi, yi));
                    hn::StoreInterleaved2(yr_out, yi_out, d, c_col + 2 * idx);
                }
                for (; idx < rem_m; ++idx) {
                    A_cplx[idx + (j + 1) + col * lda] -= A_cplx[idx + (j + 1) + j * lda] * f;
                }
            }
        }
    }
    return true;
}

void SolveLuTinyComplexKernel(keel::usize n, keel::usize nrhs, const keel::c64 *LU, const keel::c64 *inv_diag,
                              const keel::usize *perm, const keel::c64 *B, keel::usize ldb, keel::c64 *X,
                              keel::usize ldx)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize lanes = hn::Lanes(d);
    constexpr keel::usize kNB = 32;

    // Scalar fast path for tiny nrhs (< vector width) or unsupported vector width.
    if (nrhs < lanes || lanes > kNB) {
        keel::c64 col_buf[8];
        for (keel::usize j = 0; j < nrhs; ++j) {
            const keel::c64 *bcol = B + j * ldb;
            for (keel::usize r = 0; r < n; ++r) {
                col_buf[r] = bcol[perm[r]];
            }
            for (keel::usize k = 0; k < n; ++k) {
                const keel::c64 xk = col_buf[k];
                for (keel::usize i = k + 1; i < n; ++i) {
                    col_buf[i] -= LU[i + k * n] * xk;
                }
            }
            for (keel::usize k = n; k-- > 0;) {
                const keel::c64 xk = col_buf[k] * inv_diag[k];
                col_buf[k] = xk;
                for (keel::usize i = 0; i < k; ++i) {
                    col_buf[i] -= LU[i + k * n] * xk;
                }
            }
            keel::c64 *xcol = X + j * ldx;
            for (keel::usize r = 0; r < n; ++r) {
                xcol[r] = col_buf[r];
            }
        }
        return;
    }

    const keel::usize strip = (kNB / lanes) * lanes;

    // Register-resident specialized fused permute + L-solve + U-solve for 3x3 complex systems.
    if (n == 3) {
        alignas(64) keel::f64 xr[3 * kNB];
        alignas(64) keel::f64 xi[3 * kNB];

        const keel::usize p0 = perm[0];
        const keel::usize p1 = perm[1];
        const keel::usize p2 = perm[2];

        const keel::f64 l10r = LU[1 + 0 * 3].real(), l10i = LU[1 + 0 * 3].imag();
        const keel::f64 l20r = LU[2 + 0 * 3].real(), l20i = LU[2 + 0 * 3].imag();
        const keel::f64 l21r = LU[2 + 1 * 3].real(), l21i = LU[2 + 1 * 3].imag();

        const keel::f64 u01r = LU[0 + 1 * 3].real(), u01i = LU[0 + 1 * 3].imag();
        const keel::f64 u02r = LU[0 + 2 * 3].real(), u02i = LU[0 + 2 * 3].imag();
        const keel::f64 u12r = LU[1 + 2 * 3].real(), u12i = LU[1 + 2 * 3].imag();

        const keel::f64 d0r = inv_diag[0].real(), d0i = inv_diag[0].imag();
        const keel::f64 d1r = inv_diag[1].real(), d1i = inv_diag[1].imag();
        const keel::f64 d2r = inv_diag[2].real(), d2i = inv_diag[2].imag();

        for (keel::usize j = 0; j < nrhs; j += strip) {
            const keel::usize cur_nb = (nrhs - j < strip) ? (nrhs - j) : strip;
            const keel::usize nb_pad = ((cur_nb + lanes - 1) / lanes) * lanes;

            for (keel::usize c = 0; c < cur_nb; ++c) {
                const keel::c64 *bcol = B + (j + c) * ldb;
                const keel::c64 b0 = bcol[p0];
                const keel::c64 b1 = bcol[p1];
                const keel::c64 b2 = bcol[p2];
                xr[0 * kNB + c] = b0.real();
                xi[0 * kNB + c] = b0.imag();
                xr[1 * kNB + c] = b1.real();
                xi[1 * kNB + c] = b1.imag();
                xr[2 * kNB + c] = b2.real();
                xi[2 * kNB + c] = b2.imag();
            }
            for (keel::usize c = cur_nb; c < nb_pad; ++c) {
                xr[0 * kNB + c] = 0.0;
                xi[0 * kNB + c] = 0.0;
                xr[1 * kNB + c] = 0.0;
                xi[1 * kNB + c] = 0.0;
                xr[2 * kNB + c] = 0.0;
                xi[2 * kNB + c] = 0.0;
            }

            for (keel::usize v = 0; v < nb_pad; v += lanes) {
                auto x0r = hn::LoadU(d, xr + 0 * kNB + v);
                auto x0i = hn::LoadU(d, xi + 0 * kNB + v);
                auto x1r = hn::LoadU(d, xr + 1 * kNB + v);
                auto x1i = hn::LoadU(d, xi + 1 * kNB + v);
                auto x2r = hn::LoadU(d, xr + 2 * kNB + v);
                auto x2i = hn::LoadU(d, xi + 2 * kNB + v);

                // Forward substitution: L * y = P * b
                {
                    const auto vr = hn::Set(d, l10r);
                    const auto vi = hn::Set(d, l10i);
                    x1r = hn::MulAdd(vi, x0i, hn::NegMulAdd(vr, x0r, x1r));
                    x1i = hn::NegMulAdd(vi, x0r, hn::NegMulAdd(vr, x0i, x1i));
                }
                {
                    const auto vr = hn::Set(d, l20r);
                    const auto vi = hn::Set(d, l20i);
                    x2r = hn::MulAdd(vi, x0i, hn::NegMulAdd(vr, x0r, x2r));
                    x2i = hn::NegMulAdd(vi, x0r, hn::NegMulAdd(vr, x0i, x2i));
                }
                {
                    const auto vr = hn::Set(d, l21r);
                    const auto vi = hn::Set(d, l21i);
                    x2r = hn::MulAdd(vi, x1i, hn::NegMulAdd(vr, x1r, x2r));
                    x2i = hn::NegMulAdd(vi, x1r, hn::NegMulAdd(vr, x1i, x2i));
                }

                // Backward substitution: U * x = y
                {
                    const auto vr = hn::Set(d, d2r);
                    const auto vi = hn::Set(d, d2i);
                    const auto nr = hn::NegMulAdd(x2i, vi, hn::Mul(x2r, vr));
                    const auto ni = hn::MulAdd(x2i, vr, hn::Mul(x2r, vi));
                    x2r = nr;
                    x2i = ni;
                }
                {
                    const auto vr = hn::Set(d, u12r);
                    const auto vi = hn::Set(d, u12i);
                    x1r = hn::MulAdd(vi, x2i, hn::NegMulAdd(vr, x2r, x1r));
                    x1i = hn::NegMulAdd(vi, x2r, hn::NegMulAdd(vr, x2i, x1i));
                }
                {
                    const auto vr = hn::Set(d, d1r);
                    const auto vi = hn::Set(d, d1i);
                    const auto nr = hn::NegMulAdd(x1i, vi, hn::Mul(x1r, vr));
                    const auto ni = hn::MulAdd(x1i, vr, hn::Mul(x1r, vi));
                    x1r = nr;
                    x1i = ni;
                }
                {
                    const auto vr = hn::Set(d, u02r);
                    const auto vi = hn::Set(d, u02i);
                    x0r = hn::MulAdd(vi, x2i, hn::NegMulAdd(vr, x2r, x0r));
                    x0i = hn::NegMulAdd(vi, x2r, hn::NegMulAdd(vr, x2i, x0i));
                }
                {
                    const auto vr = hn::Set(d, u01r);
                    const auto vi = hn::Set(d, u01i);
                    x0r = hn::MulAdd(vi, x1i, hn::NegMulAdd(vr, x1r, x0r));
                    x0i = hn::NegMulAdd(vi, x1r, hn::NegMulAdd(vr, x1i, x0i));
                }
                {
                    const auto vr = hn::Set(d, d0r);
                    const auto vi = hn::Set(d, d0i);
                    const auto nr = hn::NegMulAdd(x0i, vi, hn::Mul(x0r, vr));
                    const auto ni = hn::MulAdd(x0i, vr, hn::Mul(x0r, vi));
                    x0r = nr;
                    x0i = ni;
                }

                hn::StoreU(x0r, d, xr + 0 * kNB + v);
                hn::StoreU(x0i, d, xi + 0 * kNB + v);
                hn::StoreU(x1r, d, xr + 1 * kNB + v);
                hn::StoreU(x1i, d, xi + 1 * kNB + v);
                hn::StoreU(x2r, d, xr + 2 * kNB + v);
                hn::StoreU(x2i, d, xi + 2 * kNB + v);
            }

            for (keel::usize c = 0; c < cur_nb; ++c) {
                keel::c64 *xcol = X + (j + c) * ldx;
                xcol[0] = keel::c64(xr[0 * kNB + c], xi[0 * kNB + c]);
                xcol[1] = keel::c64(xr[1 * kNB + c], xi[1 * kNB + c]);
                xcol[2] = keel::c64(xr[2 * kNB + c], xi[2 * kNB + c]);
            }
        }
        return;
    }

    // General SIMD path for 1 <= n <= 8 (n != 3).
    alignas(64) keel::f64 xr[8 * kNB];
    alignas(64) keel::f64 xi[8 * kNB];

    for (keel::usize j = 0; j < nrhs; j += strip) {
        const keel::usize cur_nb = (nrhs - j < strip) ? (nrhs - j) : strip;
        const keel::usize nb_pad = ((cur_nb + lanes - 1) / lanes) * lanes;

        for (keel::usize c = 0; c < cur_nb; ++c) {
            const keel::c64 *bcol = B + (j + c) * ldb;
            for (keel::usize r = 0; r < n; ++r) {
                const keel::c64 bv = bcol[perm[r]];
                xr[r * kNB + c] = bv.real();
                xi[r * kNB + c] = bv.imag();
            }
        }
        for (keel::usize c = cur_nb; c < nb_pad; ++c) {
            for (keel::usize r = 0; r < n; ++r) {
                xr[r * kNB + c] = 0.0;
                xi[r * kNB + c] = 0.0;
            }
        }

        for (keel::usize v = 0; v < nb_pad; v += lanes) {
            // Forward substitution: L * y = P * b
            for (keel::usize k = 0; k < n; ++k) {
                const auto xkr = hn::LoadU(d, xr + k * kNB + v);
                const auto xki = hn::LoadU(d, xi + k * kNB + v);
                for (keel::usize i = k + 1; i < n; ++i) {
                    const keel::c64 lik = LU[i + k * n];
                    const auto vlr = hn::Set(d, lik.real());
                    const auto vli = hn::Set(d, lik.imag());
                    auto xir = hn::LoadU(d, xr + i * kNB + v);
                    auto xii = hn::LoadU(d, xi + i * kNB + v);
                    xir = hn::MulAdd(vli, xki, hn::NegMulAdd(vlr, xkr, xir));
                    xii = hn::NegMulAdd(vli, xkr, hn::NegMulAdd(vlr, xki, xii));
                    hn::StoreU(xir, d, xr + i * kNB + v);
                    hn::StoreU(xii, d, xi + i * kNB + v);
                }
            }

            // Backward substitution: U * x = y
            for (keel::usize k = n; k-- > 0;) {
                const auto xkr = hn::LoadU(d, xr + k * kNB + v);
                const auto xki = hn::LoadU(d, xi + k * kNB + v);
                const auto vdr = hn::Set(d, inv_diag[k].real());
                const auto vdi = hn::Set(d, inv_diag[k].imag());
                const auto nr = hn::NegMulAdd(xki, vdi, hn::Mul(xkr, vdr));
                const auto ni = hn::MulAdd(xki, vdr, hn::Mul(xkr, vdi));
                hn::StoreU(nr, d, xr + k * kNB + v);
                hn::StoreU(ni, d, xi + k * kNB + v);
                for (keel::usize i = 0; i < k; ++i) {
                    const keel::c64 uik = LU[i + k * n];
                    const auto vur = hn::Set(d, uik.real());
                    const auto vui = hn::Set(d, uik.imag());
                    auto xir = hn::LoadU(d, xr + i * kNB + v);
                    auto xii = hn::LoadU(d, xi + i * kNB + v);
                    xir = hn::MulAdd(vui, ni, hn::NegMulAdd(vur, nr, xir));
                    xii = hn::NegMulAdd(vui, nr, hn::NegMulAdd(vur, ni, xii));
                    hn::StoreU(xir, d, xr + i * kNB + v);
                    hn::StoreU(xii, d, xi + i * kNB + v);
                }
            }
        }

        for (keel::usize c = 0; c < cur_nb; ++c) {
            keel::c64 *xcol = X + (j + c) * ldx;
            for (keel::usize r = 0; r < n; ++r) {
                xcol[r] = keel::c64(xr[r * kNB + c], xi[r * kNB + c]);
            }
        }
    }
}


// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace keel::linalg
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::linalg {

HWY_EXPORT(GemmFloatKernel);
HWY_EXPORT(GemmDoubleKernel);
HWY_EXPORT(GemmComplexFloatKernel);
HWY_EXPORT(GemmComplexDoubleKernel);
HWY_EXPORT(LuPanelDoubleKernel);
HWY_EXPORT(LuPanelComplexKernel);
HWY_EXPORT(SolveLuTinyComplexKernel);

namespace linalg_detail {

void solve_lu_tiny_complex(usize n, usize nrhs, const c64 *LU, const c64 *inv_diag, const usize *perm,
                           const c64 *B, usize ldb, c64 *X, usize ldx) noexcept
{
    HWY_DYNAMIC_DISPATCH(SolveLuTinyComplexKernel)(n, nrhs, LU, inv_diag, perm, B, ldb, X, ldx);
}

} // namespace linalg_detail

bool lu_panel(keel::f64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    return HWY_DYNAMIC_DISPATCH(LuPanelDoubleKernel)(A, lda, piv, m, n, offset_row);
}

bool lu_panel(keel::c64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    return HWY_DYNAMIC_DISPATCH(LuPanelComplexKernel)(A, lda, piv, m, n, offset_row);
}

template <typename T>
static void gemm_vec_n1_blas1(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize k, T alpha,
                              const T* A, keel::usize lda, const T* B, keel::usize ldb, T beta, T* C) noexcept
{
    const bool zero_alpha = (k == 0 || alpha == T(0));
    if (zero_alpha) {
        if (beta == T(0)) {
            keel::mem_set(C, 0, m * sizeof(T));
        } else if (beta != T(1)) {
            keel::linalg::scal(m, beta, C);
        }
        return;
    }

    if (transa == MatrixTranspose::NoTrans) {
        if (beta == T(0)) {
            keel::mem_set(C, 0, m * sizeof(T));
        } else if (beta != T(1)) {
            keel::linalg::scal(m, beta, C);
        }
        const keel::usize b_step = (transb == MatrixTranspose::NoTrans) ? 1 : ldb;
        const bool conj_b = (transb == MatrixTranspose::ConjTrans);
        for (keel::usize p = 0; p < k; ++p) {
            T b_val = B[p * b_step];
            if constexpr (ComplexScalar<T>) {
                if (conj_b) b_val = keel::conj(b_val);
            }
            keel::linalg::axpy(m, alpha * b_val, A + p * lda, C);
        }
        return;
    }

    const keel::isize inc_b = (transb == MatrixTranspose::NoTrans) ? as<keel::isize>(1) : as<keel::isize>(ldb);
    const bool beta_zero = (beta == T(0));
    const bool beta_one = (beta == T(1));
    for (keel::usize i = 0; i < m; ++i) {
        const T* a_col = A + i * lda;
        T sum = T(0);
        if constexpr (ComplexScalar<T>) {
            if (transb == MatrixTranspose::ConjTrans) {
                if (transa == MatrixTranspose::ConjTrans) {
                    sum = keel::conj(keel::linalg::dotu(k, a_col, as<keel::isize>(1), B, inc_b));
                } else {
                    sum = keel::linalg::dotc(k, B, inc_b, a_col, as<keel::isize>(1));
                }
            } else if (transa == MatrixTranspose::ConjTrans) {
                sum = keel::linalg::dotc(k, a_col, as<keel::isize>(1), B, inc_b);
            } else {
                sum = keel::linalg::dotu(k, a_col, as<keel::isize>(1), B, inc_b);
            }
        } else {
            sum = keel::linalg::dot(k, a_col, as<keel::isize>(1), B, inc_b);
        }
        if (beta_zero) {
            C[i] = alpha * sum;
        } else if (beta_one) {
            C[i] += alpha * sum;
        } else {
            C[i] = beta * C[i] + alpha * sum;
        }
    }
}

void gemm(MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::f32 alpha, const keel::f32 *A, keel::usize lda,
          const keel::f32 *B, keel::usize ldb,
          keel::f32 beta, keel::f32 *C, keel::usize ldc) noexcept
{
    if (m == 0 || n == 0)
        return;

    if (n == 1) {
        gemm_vec_n1_blas1(transa, transb, m, k, alpha, A, lda, B, ldb, beta, C);
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    HWY_DYNAMIC_DISPATCH(GemmFloatKernel)(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::f64 alpha, const keel::f64 *A, keel::usize lda,
          const keel::f64 *B, keel::usize ldb,
          keel::f64 beta, keel::f64 *C, keel::usize ldc) noexcept
{
    if (m == 0 || n == 0)
        return;

    // Fast GEMV dispatch for single-column RHS (avoids BLIS packing overhead).
    if (n == 1) {
        const keel::usize incx = (transb == MatrixTranspose::NoTrans) ? 1 : ldb;
        const keel::usize a_rows = (transa == MatrixTranspose::NoTrans) ? m : k;
        const keel::usize a_cols = (transa == MatrixTranspose::NoTrans) ? k : m;
        gemv(transa, a_rows, a_cols, alpha, A, lda, B, incx, beta, C, 1);
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    HWY_DYNAMIC_DISPATCH(GemmDoubleKernel)(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::c32 alpha, const keel::c32 *A, keel::usize lda,
          const keel::c32 *B, keel::usize ldb,
          keel::c32 beta, keel::c32 *C, keel::usize ldc) noexcept
{
    if (m == 0 || n == 0)
        return;

    if (n == 1) {
        gemm_vec_n1_blas1(transa, transb, m, k, alpha, A, lda, B, ldb, beta, C);
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    HWY_DYNAMIC_DISPATCH(GemmComplexFloatKernel)(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::c64 alpha, const keel::c64 *A, keel::usize lda,
          const keel::c64 *B, keel::usize ldb,
          keel::c64 beta, keel::c64 *C, keel::usize ldc) noexcept
{
    if (m == 0 || n == 0)
        return;

    // Fast Highway GEMV dispatch for complex matrix-vector multiply (n == 1) and skinny tall-A x B (m > 4, n <= 4).
    if (n == 1) {
        const keel::usize a_rows = (transa == MatrixTranspose::NoTrans) ? m : k;
        const keel::usize a_cols = (transa == MatrixTranspose::NoTrans) ? k : m;
        if (transb == MatrixTranspose::NoTrans) {
            gemv(transa, a_rows, a_cols, alpha, A, lda, B, 1, beta, C, 1);
        } else if (transb == MatrixTranspose::Trans) {
            gemv(transa, a_rows, a_cols, alpha, A, lda, B, ldb, beta, C, 1);
        } else {
            // ConjTrans on a 1 x k row vector B: conjugate into contiguous scratch buffer.
            keel::ArenaTemp scratch = keel::get_scratch(nullptr);
            auto x_buf = scratch.alloc_slice<keel::c64>(k, 64);
            keel::c64 *x_ptr = x_buf.data();
            for (keel::usize p = 0; p < k; ++p) {
                x_ptr[p] = keel::conj(B[p * ldb]);
            }
            gemv(transa, a_rows, a_cols, alpha, A, lda, x_ptr, 1, beta, C, 1);
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    if (m > 4 && n <= 4 && transb == MatrixTranspose::NoTrans) {
        const keel::usize a_rows = (transa == MatrixTranspose::NoTrans) ? m : k;
        const keel::usize a_cols = (transa == MatrixTranspose::NoTrans) ? k : m;
        for (keel::usize j = 0; j < n; ++j) {
            gemv(transa, a_rows, a_cols, alpha, A, lda, B + j * ldb, 1, beta, C + j * ldc, 1);
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    HWY_DYNAMIC_DISPATCH(GemmComplexDoubleKernel)(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
static void gemm_layout_dispatch(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb,
                                 keel::usize m, keel::usize n, keel::usize k,
                                 T alpha, const T *A, keel::usize lda,
                                 const T *B, keel::usize ldb,
                                 T beta, T *C, keel::usize ldc) noexcept
{
    if (layout == MatrixLayout::ColMajor) {
        gemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        gemm(transb, transa, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc);
    }
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::f32 alpha, const keel::f32 *A, keel::usize lda,
          const keel::f32 *B, keel::usize ldb,
          keel::f32 beta, keel::f32 *C, keel::usize ldc) noexcept
{
    gemm_layout_dispatch(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::f64 alpha, const keel::f64 *A, keel::usize lda,
          const keel::f64 *B, keel::usize ldb,
          keel::f64 beta, keel::f64 *C, keel::usize ldc) noexcept
{
    gemm_layout_dispatch(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::c32 alpha, const keel::c32 *A, keel::usize lda,
          const keel::c32 *B, keel::usize ldb,
          keel::c32 beta, keel::c32 *C, keel::usize ldc) noexcept
{
    gemm_layout_dispatch(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::c64 alpha, const keel::c64 *A, keel::usize lda,
          const keel::c64 *B, keel::usize ldb,
          keel::c64 beta, keel::c64 *C, keel::usize ldc) noexcept
{
    gemm_layout_dispatch(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T> inline constexpr bool is_complex_type_v = false;
template <typename U> inline constexpr bool is_complex_type_v<keel::Complex<U>> = true;

template <typename T>
void gemm_dispatch(keel::usize m, keel::usize n, keel::usize k,
                   T alpha, const T *A, keel::usize lda,
                   const T *B, keel::usize ldb,
                   T beta, T *C, keel::usize ldc)
{
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
void trsm_base(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag,
               keel::usize m, keel::usize n,
               T alpha, const T *A, keel::usize lda,
               T *B, keel::usize ldb)
{
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool is_conj = (trans == MatrixTranspose::ConjTrans);

    auto get_a = [&](keel::usize r, keel::usize c) -> T {
        T val = (trans == MatrixTranspose::NoTrans) ? A[r + c * lda] : A[c + r * lda];
        if constexpr (is_complex_type_v<T>) {
            if (is_conj && trans != MatrixTranspose::NoTrans) return keel::conj(val);
        }
        return val;
    };

    if (side == MatrixSide::Left) {
        if (alpha != T(1)) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) {
                    B[i + j * ldb] *= alpha;
                }
            }
        }
        for (keel::usize j = 0; j < n; ++j) {
            if (uplo == MatrixUplo::Lower && trans == MatrixTranspose::NoTrans) {
                for (keel::usize k = 0; k < m; ++k) {
                    if (!is_unit) B[k + j * ldb] /= get_a(k, k);
                    const T xkj = B[k + j * ldb];
                    if (xkj == T(0)) continue;
                    for (keel::usize i = k + 1; i < m; ++i) B[i + j * ldb] -= get_a(i, k) * xkj;
                }
            } else if (uplo == MatrixUplo::Lower && trans != MatrixTranspose::NoTrans) {
                for (keel::isize k = as<keel::isize>(m) - 1; k >= 0; --k) {
                    if (!is_unit) B[k + j * ldb] /= get_a(k, k);
                    const T xkj = B[k + j * ldb];
                    for (keel::isize i = k - 1; i >= 0; --i) B[i + j * ldb] -= get_a(i, k) * xkj;
                }
            } else if (uplo == MatrixUplo::Upper && trans == MatrixTranspose::NoTrans) {
                for (keel::isize k = as<keel::isize>(m) - 1; k >= 0; --k) {
                    if (!is_unit) B[k + j * ldb] /= get_a(k, k);
                    const T xkj = B[k + j * ldb];
                    if (xkj == T(0)) continue;
                    for (keel::isize i = k - 1; i >= 0; --i) B[i + j * ldb] -= get_a(i, k) * xkj;
                }
            } else { // Upper + Trans
                for (keel::usize k = 0; k < m; ++k) {
                    if (!is_unit) B[k + j * ldb] /= get_a(k, k);
                    const T xkj = B[k + j * ldb];
                    for (keel::usize i = k + 1; i < m; ++i) B[i + j * ldb] -= get_a(i, k) * xkj;
                }
            }
        }
    } else {
        if (alpha != T(1)) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) B[i + j * ldb] *= alpha;
            }
        }
        if (uplo == MatrixUplo::Lower && trans == MatrixTranspose::NoTrans) {
            for (keel::isize k = as<keel::isize>(n) - 1; k >= 0; --k) {
                if (!is_unit) {
                    T akk = get_a(k, k);
                    for (keel::usize i = 0; i < m; ++i) B[i + k * ldb] /= akk;
                }
                for (keel::isize j = k - 1; j >= 0; --j) {
                    T akj = get_a(k, j);
                    for (keel::usize i = 0; i < m; ++i) B[i + j * ldb] -= B[i + k * ldb] * akj;
                }
            }
        } else if (uplo == MatrixUplo::Lower && trans != MatrixTranspose::NoTrans) {
            for (keel::usize k = 0; k < n; ++k) {
                if (!is_unit) {
                    T akk = get_a(k, k);
                    for (keel::usize i = 0; i < m; ++i) B[i + k * ldb] /= akk;
                }
                for (keel::usize j = k + 1; j < n; ++j) {
                    T akj = get_a(k, j);
                    for (keel::usize i = 0; i < m; ++i) B[i + j * ldb] -= B[i + k * ldb] * akj;
                }
            }
        } else if (uplo == MatrixUplo::Upper && trans == MatrixTranspose::NoTrans) {
            for (keel::usize k = 0; k < n; ++k) {
                if (!is_unit) {
                    T akk = get_a(k, k);
                    for (keel::usize i = 0; i < m; ++i) B[i + k * ldb] /= akk;
                }
                for (keel::usize j = k + 1; j < n; ++j) {
                    T akj = get_a(k, j);
                    for (keel::usize i = 0; i < m; ++i) B[i + j * ldb] -= B[i + k * ldb] * akj;
                }
            }
        } else { // Upper + Trans
            for (keel::isize k = as<keel::isize>(n) - 1; k >= 0; --k) {
                if (!is_unit) {
                    T akk = get_a(k, k);
                    for (keel::usize i = 0; i < m; ++i) B[i + k * ldb] /= akk;
                }
                for (keel::isize j = k - 1; j >= 0; --j) {
                    T akj = get_a(k, j);
                    for (keel::usize i = 0; i < m; ++i) B[i + j * ldb] -= B[i + k * ldb] * akj;
                }
            }
        }
    }
}

template <typename T>
void trsm_generic(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag,
                  keel::usize m, keel::usize n,
                  T alpha, const T *A, keel::usize lda,
                  T *B, keel::usize ldb)
{
    if (m == 0 || n == 0) return;
    
    // Scale B by alpha upfront
    if (alpha != T(1)) {
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) B[i + j * ldb] *= alpha;
        }
    }

    if (side == MatrixSide::Left) {
        if (m <= 8) {
            trsm_base(side, uplo, trans, diag, m, n, T(1), A, lda, B, ldb);
            return;
        }
        keel::usize m1 = m / 2;
        keel::usize m2 = m - m1;
        
        if (uplo == MatrixUplo::Lower && trans == MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m1, n, T(1), A, lda, B, ldb);
            gemm_dispatch(m2, n, m1, T(-1), A + m1, lda, B, ldb, T(1), B + m1, ldb);
            trsm_generic(side, uplo, trans, diag, m2, n, T(1), A + m1 + m1 * lda, lda, B + m1, ldb);
        } else if (uplo == MatrixUplo::Upper && trans == MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m2, n, T(1), A + m1 + m1 * lda, lda, B + m1, ldb);
            gemm_dispatch(m1, n, m2, T(-1), A + m1 * lda, lda, B + m1, ldb, T(1), B, ldb);
            trsm_generic(side, uplo, trans, diag, m1, n, T(1), A, lda, B, ldb);
        } else if (uplo == MatrixUplo::Upper && trans != MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m1, n, T(1), A, lda, B, ldb);
            keel::Array<T> U01_T(m2 * m1, nullptr);
            for(keel::usize c=0; c<m2; ++c) {
                for(keel::usize r=0; r<m1; ++r) {
                    T val = A[r + (m1 + c)*lda];
                    if constexpr (is_complex_type_v<T>) {
                        if (trans == MatrixTranspose::ConjTrans) val = keel::conj(val);
                    }
                    U01_T[c + r*m2] = val; 
                }
            }
            gemm_dispatch(m2, n, m1, T(-1), U01_T.data(), m2, B, ldb, T(1), B + m1, ldb);
            trsm_generic(side, uplo, trans, diag, m2, n, T(1), A + m1 + m1 * lda, lda, B + m1, ldb);
        } else if (uplo == MatrixUplo::Lower && trans != MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m2, n, T(1), A + m1 + m1 * lda, lda, B + m1, ldb);
            keel::Array<T> L10_T(m1 * m2, nullptr);
            for(keel::usize c=0; c<m1; ++c) {
                for(keel::usize r=0; r<m2; ++r) {
                    T val = A[(m1 + r) + c*lda];
                    if constexpr (is_complex_type_v<T>) {
                        if (trans == MatrixTranspose::ConjTrans) val = keel::conj(val);
                    }
                    L10_T[c + r*m1] = val;
                }
            }
            gemm_dispatch(m1, n, m2, T(-1), L10_T.data(), m1, B + m1, ldb, T(1), B, ldb);
            trsm_generic(side, uplo, trans, diag, m1, n, T(1), A, lda, B, ldb);
        }
    } else { // Right side
        if (n <= 8) {
            trsm_base(side, uplo, trans, diag, m, n, T(1), A, lda, B, ldb);
            return;
        }
        keel::usize n1 = n / 2;
        keel::usize n2 = n - n1;

        if (uplo == MatrixUplo::Lower && trans == MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m, n2, T(1), A + n1 + n1 * lda, lda, B + n1 * ldb, ldb);
            gemm_dispatch(m, n1, n2, T(-1), B + n1 * ldb, ldb, A + n1, lda, T(1), B, ldb);
            trsm_generic(side, uplo, trans, diag, m, n1, T(1), A, lda, B, ldb);
        } else if (uplo == MatrixUplo::Upper && trans == MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m, n1, T(1), A, lda, B, ldb);
            gemm_dispatch(m, n2, n1, T(-1), B, ldb, A + n1 * lda, lda, T(1), B + n1 * ldb, ldb);
            trsm_generic(side, uplo, trans, diag, m, n2, T(1), A + n1 + n1 * lda, lda, B + n1 * ldb, ldb);
        } else if (uplo == MatrixUplo::Upper && trans != MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m, n2, T(1), A + n1 + n1 * lda, lda, B + n1 * ldb, ldb);
            keel::Array<T> U01_T(n2 * n1, nullptr);
            for(keel::usize c=0; c<n2; ++c) {
                for(keel::usize r=0; r<n1; ++r) {
                    T val = A[r + (n1 + c)*lda];
                    if constexpr (is_complex_type_v<T>) {
                        if (trans == MatrixTranspose::ConjTrans) val = keel::conj(val);
                    }
                    U01_T[c + r*n2] = val; 
                }
            }
            gemm_dispatch(m, n1, n2, T(-1), B + n1 * ldb, ldb, U01_T.data(), n2, T(1), B, ldb);
            trsm_generic(side, uplo, trans, diag, m, n1, T(1), A, lda, B, ldb);
        } else if (uplo == MatrixUplo::Lower && trans != MatrixTranspose::NoTrans) {
            trsm_generic(side, uplo, trans, diag, m, n1, T(1), A, lda, B, ldb);
            keel::Array<T> L10_T(n1 * n2, nullptr);
            for(keel::usize c=0; c<n1; ++c) {
                for(keel::usize r=0; r<n2; ++r) {
                    T val = A[(n1 + r) + c*lda];
                    if constexpr (is_complex_type_v<T>) {
                        if (trans == MatrixTranspose::ConjTrans) val = keel::conj(val);
                    }
                    L10_T[c + r*n1] = val;
                }
            }
            gemm_dispatch(m, n2, n1, T(-1), B, ldb, L10_T.data(), n1, T(1), B + n1 * ldb, ldb);
            trsm_generic(side, uplo, trans, diag, m, n2, T(1), A + n1 + n1 * lda, lda, B + n1 * ldb, ldb);
        }
    }
}

template <typename T>
void syrk_recursive(MatrixUplo uplo, MatrixTranspose trans,
                    keel::usize n, keel::usize k,
                    T alpha, const T *V_T, keel::usize ld_v_t, const T *V, keel::usize ld_v,
                    T *C, keel::usize ldc)
{
    if (n <= 8) {
        for (keel::usize j = 0; j < n; ++j) {
            keel::usize i_start = (uplo == MatrixUplo::Lower) ? j : 0;
            keel::usize i_end   = (uplo == MatrixUplo::Lower) ? n : j + 1;
            for (keel::usize i = i_start; i < i_end; ++i) {
                T sum = 0;
                for (keel::usize l = 0; l < k; ++l) {
                    sum += V_T[i + l * ld_v_t] * V[l + j * ld_v];
                }
                C[i + j * ldc] += alpha * sum;
            }
        }
        return;
    }

    keel::usize n1 = n / 2;
    keel::usize n2 = n - n1;

    if (uplo == MatrixUplo::Upper) {
        syrk_recursive(uplo, trans, n1, k, alpha, V_T, ld_v_t, V, ld_v, C, ldc);
        gemm_dispatch(n1, n2, k, alpha, V_T, ld_v_t, V + n1 * ld_v, ld_v, T(1), C + n1 * ldc, ldc);
        syrk_recursive(uplo, trans, n2, k, alpha, V_T + n1, ld_v_t, V + n1 * ld_v, ld_v, C + n1 + n1 * ldc, ldc);
    } else {
        syrk_recursive(uplo, trans, n1, k, alpha, V_T, ld_v_t, V, ld_v, C, ldc);
        gemm_dispatch(n2, n1, k, alpha, V_T + n1, ld_v_t, V, ld_v, T(1), C + n1, ldc);
        syrk_recursive(uplo, trans, n2, k, alpha, V_T + n1, ld_v_t, V + n1 * ld_v, ld_v, C + n1 + n1 * ldc, ldc);
    }
}

template <typename T>
void syrk_generic(MatrixUplo uplo, MatrixTranspose trans,
                  keel::usize n, keel::usize k,
                  T alpha, const T *A, keel::usize lda,
                  T beta, T *C, keel::usize ldc)
{
    if (n == 0) return;

    if (beta != T(1)) {
        for (keel::usize j = 0; j < n; ++j) {
            keel::usize i_start = (uplo == MatrixUplo::Lower) ? j : 0;
            keel::usize i_end   = (uplo == MatrixUplo::Lower) ? n : j + 1;
            if (beta == T(0)) {
                for (keel::usize i = i_start; i < i_end; ++i) C[i + j * ldc] = T(0);
            } else {
                for (keel::usize i = i_start; i < i_end; ++i) C[i + j * ldc] *= beta;
            }
        }
    }
    
    if (k == 0 || alpha == T(0)) return;

    const bool is_trans = (trans != MatrixTranspose::NoTrans);
    const bool is_conj  = (trans == MatrixTranspose::ConjTrans);

    keel::Array<T> V_T(n * k, nullptr);
    keel::Array<T> V(k * n, nullptr);
    
    if (!is_trans) {
        for (keel::usize col = 0; col < k; ++col) {
            for (keel::usize row = 0; row < n; ++row) {
                V_T[row + col * n] = A[row + col * lda];
                T val = A[row + col * lda];
                if constexpr (is_complex_type_v<T>) {
                    if (is_conj) val = keel::conj(val);
                }
                V[col + row * k] = val;
            }
        }
    } else {
        for (keel::usize col = 0; col < n; ++col) {
            for (keel::usize row = 0; row < k; ++row) {
                V[row + col * k] = A[row + col * lda];
                T val = A[row + col * lda];
                if constexpr (is_complex_type_v<T>) {
                    if (is_conj) val = keel::conj(val);
                }
                V_T[col + row * n] = val;
            }
        }
    }

    syrk_recursive(uplo, trans, n, k, alpha, V_T.data(), n, V.data(), k, C, ldc);
}

void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag,
          keel::usize m, keel::usize n,
          keel::f64 alpha, const keel::f64 *A, keel::usize lda,
          keel::f64 *B, keel::usize ldb) noexcept
{
    trsm_generic(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag,
          keel::usize m, keel::usize n,
          keel::c64 alpha, const keel::c64 *A, keel::usize lda,
          keel::c64 *B, keel::usize ldb) noexcept
{
    trsm_generic(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

void syrk(MatrixUplo uplo, MatrixTranspose trans,
          keel::usize n, keel::usize k,
          keel::f64 alpha, const keel::f64 *A, keel::usize lda,
          keel::f64 beta, keel::f64 *C, keel::usize ldc) noexcept
{
    syrk_generic(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

void syrk(MatrixUplo uplo, MatrixTranspose trans,
          keel::usize n, keel::usize k,
          keel::c64 alpha, const keel::c64 *A, keel::usize lda,
          keel::c64 beta, keel::c64 *C, keel::usize ldc) noexcept
{
    syrk_generic(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

} // namespace keel::linalg
#endif
