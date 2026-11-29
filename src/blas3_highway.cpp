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

HWY_BEFORE_NAMESPACE();
namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void GemmDoubleKernel(keel::usize m, keel::usize n, keel::usize k,
                      keel::f64 alpha, const keel::f64 *A, keel::usize lda,
                      const keel::f64 *B, keel::usize ldb,
                      keel::f64 beta, keel::f64 *C, keel::usize ldc)
{
    if (m == 0 || n == 0) return;

    // Handle beta scaling when k == 0 or alpha == 0
    if (k == 0 || alpha == 0.0) {
        if (beta == 0.0) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) {
                    C[i + j * ldc] = 0.0;
                }
            }
        } else if (beta != 1.0) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) {
                    C[i + j * ldc] *= beta;
                }
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);

    // BLIS blocking parameters
    constexpr keel::usize mr_vec = 2;              // 2 vector rows (2 * N)
    const keel::usize mr = mr_vec * N;              // e.g. 8 doubles for AVX2, 16 for AVX-512
    constexpr keel::usize nr = 6;                   // 6 columns
    constexpr keel::usize kc_block = 256;           // L2-resident A-panel width
    constexpr keel::usize mc_block = 256;           // L2-resident A-panel height
    constexpr keel::usize nc_block = 2048;          // L3-resident B-panel width

    // Zero-allocation stack-based fast path for small matrices (m, n, k <= 64)
    if (m <= 64 && n <= 64 && k <= 64) {
        alignas(64) keel::f64 A_pack[144 * 64 + 64];
        alignas(64) keel::f64 B_pack[144 * 64 + 64];

        const keel::usize mc = m;
        const keel::usize nc = n;
        const keel::usize kc = k;

        // Pack B (kc x nc) into row-panels of width nr
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            keel::usize cur_nr = keel::min(nr, nc - jr);
            keel::f64 *b_p = B_pack + jr * kc;
            for (keel::usize kk = 0; kk < kc; ++kk) {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    b_p[kk * nr + c] = B[kk + (jr + c) * ldb];
                }
                for (keel::usize c = cur_nr; c < nr; ++c) {
                    b_p[kk * nr + c] = 0.0;
                }
            }
        }

        // Pack A (mc x kc) into column-panels of height mr
        for (keel::usize ii = 0; ii < mc; ii += mr) {
            keel::usize cur_mr = keel::min(mr, mc - ii);
            keel::f64 *a_p = A_pack + ii * kc;
            for (keel::usize kk = 0; kk < kc; ++kk) {
                const keel::f64 *a_col = A + ii + kk * lda;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    a_p[kk * mr + r] = a_col[r];
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    a_p[kk * mr + r] = 0.0;
                }
            }
        }

        // SIMD Highway Kernel over C
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            keel::usize cur_nr = keel::min(nr, nc - jr);
            const keel::f64 *b_p_tile = B_pack + jr * kc;

            for (keel::usize ir = 0; ir < mc; ir += mr) {
                keel::usize cur_mr = keel::min(mr, mc - ir);
                const keel::f64 *a_p = A_pack + ir * kc;
                keel::f64 *c_ptr = C + ir + jr * ldc;

                if (cur_mr == mr && cur_nr == nr) {
                    auto c00 = hn::Zero(d), c01 = hn::Zero(d), c02 = hn::Zero(d), c03 = hn::Zero(d), c04 = hn::Zero(d), c05 = hn::Zero(d);
                    auto c10 = hn::Zero(d), c11 = hn::Zero(d), c12 = hn::Zero(d), c13 = hn::Zero(d), c14 = hn::Zero(d), c15 = hn::Zero(d);

                    for (keel::usize kk = 0; kk < kc; ++kk) {
                        auto a0 = hn::LoadU(d, a_p + kk * mr + 0 * N);
                        auto a1 = hn::LoadU(d, a_p + kk * mr + 1 * N);

                        const keel::f64 *b_col = b_p_tile + kk * nr;
                        auto b0 = hn::Set(d, b_col[0]);
                        auto b1 = hn::Set(d, b_col[1]);
                        auto b2 = hn::Set(d, b_col[2]);
                        auto b3 = hn::Set(d, b_col[3]);
                        auto b4 = hn::Set(d, b_col[4]);
                        auto b5 = hn::Set(d, b_col[5]);

                        c00 = hn::MulAdd(a0, b0, c00); c10 = hn::MulAdd(a1, b0, c10);
                        c01 = hn::MulAdd(a0, b1, c01); c11 = hn::MulAdd(a1, b1, c11);
                        c02 = hn::MulAdd(a0, b2, c02); c12 = hn::MulAdd(a1, b2, c12);
                        c03 = hn::MulAdd(a0, b3, c03); c13 = hn::MulAdd(a1, b3, c13);
                        c04 = hn::MulAdd(a0, b4, c04); c14 = hn::MulAdd(a1, b4, c14);
                        c05 = hn::MulAdd(a0, b5, c05); c15 = hn::MulAdd(a1, b5, c15);
                    }

                    auto v_alpha = hn::Set(d, alpha);
                    auto v_beta = hn::Set(d, beta);

                    #define STORE_COL_FAST(col_idx, acc0, acc1) \
                    { \
                        keel::f64 *col_c = c_ptr + col_idx * ldc; \
                        auto r0 = hn::Mul(acc0, v_alpha); \
                        auto r1 = hn::Mul(acc1, v_alpha); \
                        if (beta != 0.0) { \
                            r0 = hn::MulAdd(hn::LoadU(d, col_c + 0 * N), v_beta, r0); \
                            r1 = hn::MulAdd(hn::LoadU(d, col_c + 1 * N), v_beta, r1); \
                        } \
                        hn::StoreU(r0, d, col_c + 0 * N); \
                        hn::StoreU(r1, d, col_c + 1 * N); \
                    }

                    STORE_COL_FAST(0, c00, c10);
                    STORE_COL_FAST(1, c01, c11);
                    STORE_COL_FAST(2, c02, c12);
                    STORE_COL_FAST(3, c03, c13);
                    STORE_COL_FAST(4, c04, c14);
                    STORE_COL_FAST(5, c05, c15);
                    #undef STORE_COL_FAST
                } else {
                    for (keel::usize c = 0; c < cur_nr; ++c) {
                        keel::f64 *col_c = c_ptr + c * ldc;
                        const keel::f64 *b_col = b_p_tile + c;
                        for (keel::usize r = 0; r < cur_mr; ++r) {
                            keel::f64 acc = 0.0;
                            for (keel::usize kk = 0; kk < kc; ++kk) {
                                acc += a_p[kk * mr + r] * b_col[kk * nr];
                            }
                            if (beta == 0.0) {
                                col_c[r] = alpha * acc;
                            } else {
                                col_c[r] = beta * col_c[r] + alpha * acc;
                            }
                        }
                    }
                }
            }
        }

        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    // Threshold for FLOPs: 2 * m * n * k >= 8,000,000 (n >= 160 for square GEMM)
    const keel::usize total_flops = 2 * m * n * k;
    constexpr keel::usize kGemmParallelFlopThreshold = 1'000'000;

    // Determinism note: FP summation order within a C tile is fixed by the
    // microkernel; parallelism across independent jc column blocks of C does
    // not change per-element floating point summation order or results.
    const keel::usize p_thresh = (total_flops >= kGemmParallelFlopThreshold) ? keel::usize{1} : n + 1;

    keel::Atomic<keel::usize> active_threads{0};

    // Limit threads for small n to avoid redundant packing of A
    keel::i32 max_threads = as<keel::i32>(keel::max<keel::usize>(1, n / 16));

    keel::linalg::linalg_detail::parallel_for(n, p_thresh, [&](keel::usize jc_start, keel::usize jc_end) {
        active_threads.fetch_add(1, keel::MemoryOrder::Relaxed);
        const keel::usize mc_padded = ((mc_block + mr - 1) / mr) * mr;
        constexpr keel::usize nc_padded = ((nc_block + nr - 1) / nr) * nr;
        // Zero-allocation thread_local static packing buffers (persisted per thread)
        thread_local static keel::Array<keel::f64> A_pack(mc_padded * kc_block + 64, 0.0, nullptr);
        thread_local static keel::Array<keel::f64> B_pack(kc_block * nc_padded + 64, 0.0, nullptr);
        if (A_pack.size() < mc_padded * kc_block + 64)
            A_pack = keel::Array<keel::f64>(mc_padded * kc_block + 64, 0.0, nullptr);
        if (B_pack.size() < kc_block * nc_padded + 64)
            B_pack = keel::Array<keel::f64>(kc_block * nc_padded + 64, 0.0, nullptr);

        for (keel::usize jc = jc_start; jc < jc_end; jc += nc_block) {
            keel::usize nc = keel::min(nc_block, jc_end - jc);

            for (keel::usize pc = 0; pc < k; pc += kc_block) {
                keel::usize kc = keel::min(kc_block, k - pc);
                keel::f64 current_beta = (pc == 0) ? beta : 1.0;

                // Pack B panel ONCE per (jc, pc) tile
                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    keel::usize cur_nr = keel::min(nr, nc - jr);
                    keel::f64 *b_p = B_pack.data() + jr * kc;
                    for (keel::usize kk = 0; kk < kc; ++kk) {
                        for (keel::usize c = 0; c < cur_nr; ++c) {
                            b_p[kk * nr + c] = B[(pc + kk) + (jc + jr + c) * ldb];
                        }
                        for (keel::usize c = cur_nr; c < nr; ++c) {
                            b_p[kk * nr + c] = 0.0;
                        }
                    }
                }

                for (keel::usize ic = 0; ic < m; ic += mc_block) {
                    keel::usize mc = keel::min(mc_block, m - ic);

                    // Pack A block (mc x kc) into column-panels of height mr
                    for (keel::usize ii = 0; ii < mc; ii += mr) {
                        keel::usize cur_mr = keel::min(mr, mc - ii);
                        keel::f64 *a_p = A_pack.data() + ii * kc;
                        for (keel::usize kk = 0; kk < kc; ++kk) {
                            const keel::f64 *a_col = A + (ic + ii) + (pc + kk) * lda;
                            for (keel::usize r = 0; r < cur_mr; ++r) {
                                a_p[kk * mr + r] = a_col[r];
                            }
                            for (keel::usize r = cur_mr; r < mr; ++r) {
                                a_p[kk * mr + r] = 0.0;
                            }
                        }
                    }

                    // Microkernel loop over jr (width nr) and ir (height mr)
                    for (keel::usize jr = 0; jr < nc; jr += nr) {
                        keel::usize cur_nr = keel::min(nr, nc - jr);
                        const keel::f64 *b_p_tile = B_pack.data() + jr * kc;

                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                            keel::usize cur_mr = keel::min(mr, mc - ir);
                            const keel::f64 *a_p = A_pack.data() + ir * kc;
                            keel::f64 *c_ptr = C + (ic + ir) + (jc + jr) * ldc;

                            if (cur_mr == mr && cur_nr == nr) {
                                // Full mr x nr SIMD microkernel (12 accumulator registers)
                                auto c00 = hn::Zero(d), c01 = hn::Zero(d), c02 = hn::Zero(d), c03 = hn::Zero(d), c04 = hn::Zero(d), c05 = hn::Zero(d);
                                auto c10 = hn::Zero(d), c11 = hn::Zero(d), c12 = hn::Zero(d), c13 = hn::Zero(d), c14 = hn::Zero(d), c15 = hn::Zero(d);

                                for (keel::usize kk = 0; kk < kc; ++kk) {
                                    auto a0 = hn::LoadU(d, a_p + kk * mr + 0 * N);
                                    auto a1 = hn::LoadU(d, a_p + kk * mr + 1 * N);

                                    const keel::f64 *b_col = b_p_tile + kk * nr;
                                    auto b0 = hn::Set(d, b_col[0]);
                                    auto b1 = hn::Set(d, b_col[1]);
                                    auto b2 = hn::Set(d, b_col[2]);
                                    auto b3 = hn::Set(d, b_col[3]);
                                    auto b4 = hn::Set(d, b_col[4]);
                                    auto b5 = hn::Set(d, b_col[5]);

                                    c00 = hn::MulAdd(a0, b0, c00); c10 = hn::MulAdd(a1, b0, c10);
                                    c01 = hn::MulAdd(a0, b1, c01); c11 = hn::MulAdd(a1, b1, c11);
                                    c02 = hn::MulAdd(a0, b2, c02); c12 = hn::MulAdd(a1, b2, c12);
                                    c03 = hn::MulAdd(a0, b3, c03); c13 = hn::MulAdd(a1, b3, c13);
                                    c04 = hn::MulAdd(a0, b4, c04); c14 = hn::MulAdd(a1, b4, c14);
                                    c05 = hn::MulAdd(a0, b5, c05); c15 = hn::MulAdd(a1, b5, c15);
                                }

                                auto v_alpha = hn::Set(d, alpha);
                                auto v_beta = hn::Set(d, current_beta);

                                #define STORE_COL(col_idx, acc0, acc1) \
                                { \
                                    keel::f64 *col_c = c_ptr + col_idx * ldc; \
                                    auto r0 = hn::Mul(acc0, v_alpha); \
                                    auto r1 = hn::Mul(acc1, v_alpha); \
                                    if (current_beta != 0.0) { \
                                        r0 = hn::MulAdd(hn::LoadU(d, col_c + 0 * N), v_beta, r0); \
                                        r1 = hn::MulAdd(hn::LoadU(d, col_c + 1 * N), v_beta, r1); \
                                    } \
                                    hn::StoreU(r0, d, col_c + 0 * N); \
                                    hn::StoreU(r1, d, col_c + 1 * N); \
                                }

                                STORE_COL(0, c00, c10);
                                STORE_COL(1, c01, c11);
                                STORE_COL(2, c02, c12);
                                STORE_COL(3, c03, c13);
                                STORE_COL(4, c04, c14);
                                STORE_COL(5, c05, c15);
                                #undef STORE_COL
                            } else {
                                // Scalar edge kernel for tail tiles
                                for (keel::usize c = 0; c < cur_nr; ++c) {
                                    keel::f64 *col_c = c_ptr + c * ldc;
                                    const keel::f64 *b_col = b_p_tile + c;
                                    for (keel::usize r = 0; r < cur_mr; ++r) {
                                        keel::f64 acc = 0.0;
                                        for (keel::usize kk = 0; kk < kc; ++kk) {
                                            acc += a_p[kk * mr + r] * b_col[kk * nr];
                                        }
                                        if (current_beta == 0.0) {
                                            col_c[r] = alpha * acc;
                                        } else {
                                            col_c[r] = current_beta * col_c[r] + alpha * acc;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }, max_threads);

    keel::linalg::linalg_detail::g_last_gemm_threads_used.store(active_threads.load());
}



template <keel::usize MFixed>
void GemmComplexSmallMWideN(keel::usize n, keel::usize k,
                            keel::c64 alpha, const keel::c64 *A, keel::usize lda,
                            const keel::c64 *B, keel::usize ldb,
                            keel::c64 beta, keel::c64 *C, keel::usize ldc)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize lanes = hn::Lanes(d);
    constexpr keel::usize kNB = 32;
    constexpr keel::usize kKB = 16;
    const keel::usize strip = (kNB / lanes) * lanes;

    const bool alpha_one = (alpha.real() == 1.0 && alpha.imag() == 0.0);
    const bool beta_zero = (beta.real() == 0.0 && beta.imag() == 0.0);
    const bool beta_one = (beta.real() == 1.0 && beta.imag() == 0.0);

    const auto v_ar = hn::Set(d, alpha.real());
    const auto v_ai = hn::Set(d, alpha.imag());

    alignas(64) keel::f64 br_tile[kKB * kNB];
    alignas(64) keel::f64 bi_tile[kKB * kNB];
    alignas(64) keel::f64 cr_tile[MFixed * kNB];
    alignas(64) keel::f64 ci_tile[MFixed * kNB];

    for (keel::usize j = 0; j < n; j += strip) {
        const keel::usize cur_nb = (n - j < strip) ? (n - j) : strip;
        const keel::usize nb_pad = ((cur_nb + lanes - 1) / lanes) * lanes;

        for (keel::usize p0 = 0; p0 < k; p0 += kKB) {
            const keel::usize cur_k = (k - p0 < kKB) ? (k - p0) : kKB;
            const bool first_k = (p0 == 0);
            const bool last_k = (p0 + cur_k == k);

            for (keel::usize c = 0; c < cur_nb; ++c) {
                const keel::c64 *bcol = B + p0 + (j + c) * ldb;
                for (keel::usize p = 0; p < cur_k; ++p) {
                    br_tile[p * kNB + c] = bcol[p].real();
                    bi_tile[p * kNB + c] = bcol[p].imag();
                }
            }
            for (keel::usize c = cur_nb; c < nb_pad; ++c) {
                for (keel::usize p = 0; p < cur_k; ++p) {
                    br_tile[p * kNB + c] = 0.0;
                    bi_tile[p * kNB + c] = 0.0;
                }
            }

            for (keel::usize v = 0; v < nb_pad; v += lanes) {
                hn::Vec<decltype(d)> cr[MFixed];
                hn::Vec<decltype(d)> ci[MFixed];
                if (first_k) {
                    for (keel::usize r = 0; r < MFixed; ++r) {
                        cr[r] = hn::Zero(d);
                        ci[r] = hn::Zero(d);
                    }
                } else {
                    for (keel::usize r = 0; r < MFixed; ++r) {
                        cr[r] = hn::LoadU(d, cr_tile + r * kNB + v);
                        ci[r] = hn::LoadU(d, ci_tile + r * kNB + v);
                    }
                }

                for (keel::usize p = 0; p < cur_k; ++p) {
                    const auto vbr = hn::LoadU(d, br_tile + p * kNB + v);
                    const auto vbi = hn::LoadU(d, bi_tile + p * kNB + v);
                    const keel::c64 *acol = A + (p0 + p) * lda;
                    for (keel::usize r = 0; r < MFixed; ++r) {
                        const auto var = hn::Set(d, acol[r].real());
                        const auto vai = hn::Set(d, acol[r].imag());
                        cr[r] = hn::Add(cr[r], hn::Sub(hn::Mul(var, vbr), hn::Mul(vai, vbi)));
                        ci[r] = hn::Add(ci[r], hn::Add(hn::Mul(var, vbi), hn::Mul(vai, vbr)));
                    }
                }

                if (last_k && !alpha_one) {
                    for (keel::usize r = 0; r < MFixed; ++r) {
                        const auto nr = hn::NegMulAdd(ci[r], v_ai, hn::Mul(cr[r], v_ar));
                        const auto ni = hn::MulAdd(ci[r], v_ar, hn::Mul(cr[r], v_ai));
                        cr[r] = nr;
                        ci[r] = ni;
                    }
                }
                for (keel::usize r = 0; r < MFixed; ++r) {
                    hn::StoreU(cr[r], d, cr_tile + r * kNB + v);
                    hn::StoreU(ci[r], d, ci_tile + r * kNB + v);
                }
            }
        }

        if (beta_zero) {
            for (keel::usize c = 0; c < cur_nb; ++c) {
                keel::c64 *ccol = C + (j + c) * ldc;
                for (keel::usize r = 0; r < MFixed; ++r) {
                    ccol[r] = keel::c64(cr_tile[r * kNB + c], ci_tile[r * kNB + c]);
                }
            }
        } else if (beta_one) {
            for (keel::usize c = 0; c < cur_nb; ++c) {
                keel::c64 *ccol = C + (j + c) * ldc;
                for (keel::usize r = 0; r < MFixed; ++r) {
                    ccol[r] += keel::c64(cr_tile[r * kNB + c], ci_tile[r * kNB + c]);
                }
            }
        } else {
            for (keel::usize c = 0; c < cur_nb; ++c) {
                keel::c64 *ccol = C + (j + c) * ldc;
                for (keel::usize r = 0; r < MFixed; ++r) {
                    ccol[r] = beta * ccol[r] + keel::c64(cr_tile[r * kNB + c], ci_tile[r * kNB + c]);
                }
            }
        }
    }
}

void GemmComplexSmallMN(keel::usize m, keel::usize n, keel::usize k,
                        keel::c64 alpha, const keel::c64 *A, keel::usize lda,
                        const keel::c64 *B, keel::usize ldb,
                        keel::c64 beta, keel::c64 *C, keel::usize ldc)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize lanes = hn::Lanes(d);

    const bool alpha_one = (alpha.real() == 1.0 && alpha.imag() == 0.0);
    const bool beta_zero = (beta.real() == 0.0 && beta.imag() == 0.0);
    const bool beta_one = (beta.real() == 1.0 && beta.imag() == 0.0);

    keel::f64 acc_r[4][4] = {};
    keel::f64 acc_i[4][4] = {};

    if (k < lanes) {
        for (keel::usize j = 0; j < n; ++j) {
            const keel::c64 *bcol = B + j * ldb;
            for (keel::usize p = 0; p < k; ++p) {
                const keel::f64 br = bcol[p].real();
                const keel::f64 bi = bcol[p].imag();
                const keel::c64 *acol = A + p * lda;
                for (keel::usize r = 0; r < m; ++r) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    const keel::f64 ar = acol[r].real();
                    const keel::f64 ai = acol[r].imag();
                    acc_r[r][j] += ar * br - ai * bi;
                    acc_i[r][j] += ar * bi + ai * br;
                }
            }
        }
    } else {
        constexpr keel::usize kKB = 128;
        alignas(64) keel::f64 ar_buf[4 * kKB];
        alignas(64) keel::f64 ai_buf[4 * kKB];

        for (keel::usize p0 = 0; p0 < k; p0 += kKB) {
            const keel::usize cur_k = (k - p0 < kKB) ? (k - p0) : kKB;
            for (keel::usize p = 0; p < cur_k; ++p) {
                const keel::c64 *acol = A + (p0 + p) * lda;
                for (keel::usize r = 0; r < m; ++r) {
                    ar_buf[r * kKB + p] = acol[r].real();
                    ai_buf[r * kKB + p] = acol[r].imag();
                }
            }

            for (keel::usize j = 0; j < n; ++j) {
                const keel::f64 *bcol_f64 = reinterpret_cast<const keel::f64 *>(B + p0 + j * ldb);
                hn::Vec<decltype(d)> vr[4];
                hn::Vec<decltype(d)> vi[4];
                for (keel::usize r = 0; r < m; ++r) {
                    vr[r] = hn::Zero(d);
                    vi[r] = hn::Zero(d);
                }

                keel::usize p = 0;
                for (; p + lanes <= cur_k; p += lanes) {
                    hn::Vec<decltype(d)> vbr;
                    hn::Vec<decltype(d)> vbi;
                    hn::LoadInterleaved2(d, bcol_f64 + 2 * p, vbr, vbi);
                    for (keel::usize r = 0; r < m; ++r) {
                        const auto var = hn::LoadU(d, ar_buf + r * kKB + p);
                        const auto vai = hn::LoadU(d, ai_buf + r * kKB + p);
                        vr[r] = hn::Add(vr[r], hn::Sub(hn::Mul(var, vbr), hn::Mul(vai, vbi)));
                        vi[r] = hn::Add(vi[r], hn::Add(hn::Mul(var, vbi), hn::Mul(vai, vbr)));
                    }
                }
                for (keel::usize r = 0; r < m; ++r) {
                    acc_r[r][j] += hn::ReduceSum(d, vr[r]);
                    acc_i[r][j] += hn::ReduceSum(d, vi[r]);
                }
                for (; p < cur_k; ++p) {
                    const keel::f64 br = B[(p0 + p) + j * ldb].real();
                    const keel::f64 bi = B[(p0 + p) + j * ldb].imag();
                    const keel::c64 *acol = A + (p0 + p) * lda;
                    for (keel::usize r = 0; r < m; ++r) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                        const keel::f64 ar = acol[r].real();
                        const keel::f64 ai = acol[r].imag();
                        acc_r[r][j] += ar * br - ai * bi;
                        acc_i[r][j] += ar * bi + ai * br;
                    }
                }
            }
        }
    }

    for (keel::usize j = 0; j < n; ++j) {
        keel::c64 *ccol = C + j * ldc;
        for (keel::usize r = 0; r < m; ++r) {
            const keel::c64 raw(acc_r[r][j], acc_i[r][j]);
            const keel::c64 scaled = alpha_one ? raw : (alpha * raw);
            if (beta_zero) {
                ccol[r] = scaled;
            } else if (beta_one) {
                ccol[r] += scaled;
            } else {
                ccol[r] = beta * ccol[r] + scaled;
            }
        }
    }
}

void GemmComplexKernel(keel::usize m, keel::usize n, keel::usize k,
                       keel::c64 alpha, const keel::c64 *A, keel::usize lda,
                       const keel::c64 *B, keel::usize ldb,
                       keel::c64 beta, keel::c64 *C, keel::usize ldc)
{
    if (m == 0 || n == 0) return;

    if (k == 0 || alpha == keel::c64(0.0, 0.0)) {
        if (beta == keel::c64(0.0, 0.0)) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) C[i + j * ldc] = keel::c64(0.0, 0.0);
            }
        } else if (beta != keel::c64(1.0, 0.0)) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) C[i + j * ldc] *= beta;
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);

    // Fast SIMD paths for small-M complex GEMM (avoids BLIS packing and scalar tail).
    if (m <= 4) {
        if (n <= 4) {
            GemmComplexSmallMN(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        if (N <= 32) {
            switch (m) {
                case 1: GemmComplexSmallMWideN<1>(n, k, alpha, A, lda, B, ldb, beta, C, ldc); break;
                case 2: GemmComplexSmallMWideN<2>(n, k, alpha, A, lda, B, ldb, beta, C, ldc); break;
                case 3: GemmComplexSmallMWideN<3>(n, k, alpha, A, lda, B, ldb, beta, C, ldc); break;
                case 4: GemmComplexSmallMWideN<4>(n, k, alpha, A, lda, B, ldb, beta, C, ldc); break;
                default: break;
            }
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
    }

    constexpr keel::usize mr_vec = 2;
    const keel::usize mr = mr_vec * N;
    constexpr keel::usize nr = 6;
    constexpr keel::usize kc_block = 256;
    constexpr keel::usize mc_block = 256;
    constexpr keel::usize nc_block = 2048;

    // Zero-allocation stack-based fast path for small complex matrices (m, n, k <= 64)
    if (m <= 64 && n <= 64 && k <= 64) {
        alignas(64) keel::f64 Ar_pack[144 * 64 + 64];
        alignas(64) keel::f64 Ai_pack[144 * 64 + 64];
        alignas(64) keel::f64 Br_pack[144 * 64 + 64];
        alignas(64) keel::f64 Bi_pack[144 * 64 + 64];

        const keel::usize mc = m;
        const keel::usize nc = n;
        const keel::usize kc = k;

        // Pack B real/imag
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            keel::usize cur_nr = keel::min(nr, nc - jr);
            keel::f64 *br_p = Br_pack + jr * kc;
            keel::f64 *bi_p = Bi_pack + jr * kc;
            for (keel::usize kk = 0; kk < kc; ++kk) {
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    keel::c64 b_val = B[kk + (jr + c) * ldb];
                    br_p[kk * nr + c] = b_val.real();
                    bi_p[kk * nr + c] = b_val.imag();
                }
                for (keel::usize c = cur_nr; c < nr; ++c) {
                    br_p[kk * nr + c] = 0.0;
                    bi_p[kk * nr + c] = 0.0;
                }
            }
        }

        // Pack A real/imag
        for (keel::usize ii = 0; ii < mc; ii += mr) {
            keel::usize cur_mr = keel::min(mr, mc - ii);
            keel::f64 *ar_p = Ar_pack + ii * kc;
            keel::f64 *ai_p = Ai_pack + ii * kc;
            for (keel::usize kk = 0; kk < kc; ++kk) {
                const keel::c64 *a_col = A + ii + kk * lda;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    ar_p[kk * mr + r] = a_col[r].real();
                    ai_p[kk * mr + r] = a_col[r].imag();
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    ar_p[kk * mr + r] = 0.0;
                    ai_p[kk * mr + r] = 0.0;
                }
            }
        }

        // SIMD 4M Kernel
        for (keel::usize jr = 0; jr < nc; jr += nr) {
            keel::usize cur_nr = keel::min(nr, nc - jr);
            const keel::f64 *br_p_tile = Br_pack + jr * kc;
            const keel::f64 *bi_p_tile = Bi_pack + jr * kc;

            for (keel::usize ir = 0; ir < mc; ir += mr) {
                keel::usize cur_mr = keel::min(mr, mc - ir);
                const keel::f64 *ar_p = Ar_pack + ir * kc;
                const keel::f64 *ai_p = Ai_pack + ir * kc;
                keel::c64 *c_ptr = C + ir + jr * ldc;

                if (cur_mr == mr && cur_nr == nr) {
                    auto cr00 = hn::Zero(d), cr01 = hn::Zero(d), cr02 = hn::Zero(d), cr03 = hn::Zero(d), cr04 = hn::Zero(d), cr05 = hn::Zero(d);
                    auto cr10 = hn::Zero(d), cr11 = hn::Zero(d), cr12 = hn::Zero(d), cr13 = hn::Zero(d), cr14 = hn::Zero(d), cr15 = hn::Zero(d);
                    auto ci00 = hn::Zero(d), ci01 = hn::Zero(d), ci02 = hn::Zero(d), ci03 = hn::Zero(d), ci04 = hn::Zero(d), ci05 = hn::Zero(d);
                    auto ci10 = hn::Zero(d), ci11 = hn::Zero(d), ci12 = hn::Zero(d), ci13 = hn::Zero(d), ci14 = hn::Zero(d), ci15 = hn::Zero(d);

                    for (keel::usize kk = 0; kk < kc; ++kk) {
                        auto ar0 = hn::LoadU(d, ar_p + kk * mr + 0 * N);
                        auto ar1 = hn::LoadU(d, ar_p + kk * mr + 1 * N);
                        auto ai0 = hn::LoadU(d, ai_p + kk * mr + 0 * N);
                        auto ai1 = hn::LoadU(d, ai_p + kk * mr + 1 * N);

                        const keel::f64 *br_k = br_p_tile + kk * nr;
                        const keel::f64 *bi_k = bi_p_tile + kk * nr;

                        #define KERNEL_COL_FAST(col_idx, cr_acc0, cr_acc1, ci_acc0, ci_acc1) \
                        { \
                            auto br = hn::Set(d, br_k[col_idx]); \
                            auto bi = hn::Set(d, bi_k[col_idx]); \
                            cr_acc0 = hn::Add(cr_acc0, hn::Sub(hn::Mul(ar0, br), hn::Mul(ai0, bi))); \
                            cr_acc1 = hn::Add(cr_acc1, hn::Sub(hn::Mul(ar1, br), hn::Mul(ai1, bi))); \
                            ci_acc0 = hn::Add(ci_acc0, hn::Add(hn::Mul(ar0, bi), hn::Mul(ai0, br))); \
                            ci_acc1 = hn::Add(ci_acc1, hn::Add(hn::Mul(ar1, bi), hn::Mul(ai1, br))); \
                        }

                        KERNEL_COL_FAST(0, cr00, cr10, ci00, ci10);
                        KERNEL_COL_FAST(1, cr01, cr11, ci01, ci11);
                        KERNEL_COL_FAST(2, cr02, cr12, ci02, ci12);
                        KERNEL_COL_FAST(3, cr03, cr13, ci03, ci13);
                        KERNEL_COL_FAST(4, cr04, cr14, ci04, ci14);
                        KERNEL_COL_FAST(5, cr05, cr15, ci05, ci15);
                        #undef KERNEL_COL_FAST
                    }

                    auto v_alpha_r = hn::Set(d, alpha.real());
                    auto v_alpha_i = hn::Set(d, alpha.imag());

                    #define STORE_COMPLEX_COL_FAST(col_idx, cr0, cr1, ci0, ci1) \
                    { \
                        keel::c64 *col_c = c_ptr + col_idx * ldc; \
                        auto yr0 = hn::Mul(cr0, v_alpha_r); \
                        yr0 = hn::NegMulAdd(ci0, v_alpha_i, yr0); \
                        auto yr1 = hn::Mul(cr1, v_alpha_r); \
                        yr1 = hn::NegMulAdd(ci1, v_alpha_i, yr1); \
                        auto yi0 = hn::Mul(cr0, v_alpha_i); \
                        yi0 = hn::MulAdd(ci0, v_alpha_r, yi0); \
                        auto yi1 = hn::Mul(cr1, v_alpha_i); \
                        yi1 = hn::MulAdd(ci1, v_alpha_r, yi1); \
                        alignas(64) keel::f64 buf_r0[16], buf_r1[16], buf_i0[16], buf_i1[16]; \
                        hn::StoreU(yr0, d, buf_r0); \
                        hn::StoreU(yr1, d, buf_r1); \
                        hn::StoreU(yi0, d, buf_i0); \
                        hn::StoreU(yi1, d, buf_i1); \
                        for (keel::usize r = 0; r < N; ++r) { \
                            keel::c64 c_val = keel::c64(buf_r0[r], buf_i0[r]); \
                            if (beta != keel::c64(0.0, 0.0)) { \
                                c_val += col_c[r + 0 * N] * beta; \
                            } \
                            col_c[r + 0 * N] = c_val; \
                        } \
                        for (keel::usize r = 0; r < N; ++r) { \
                            keel::c64 c_val = keel::c64(buf_r1[r], buf_i1[r]); \
                            if (beta != keel::c64(0.0, 0.0)) { \
                                c_val += col_c[r + 1 * N] * beta; \
                            } \
                            col_c[r + 1 * N] = c_val; \
                        } \
                    }

                    STORE_COMPLEX_COL_FAST(0, cr00, cr10, ci00, ci10);
                    STORE_COMPLEX_COL_FAST(1, cr01, cr11, ci01, ci11);
                    STORE_COMPLEX_COL_FAST(2, cr02, cr12, ci02, ci12);
                    STORE_COMPLEX_COL_FAST(3, cr03, cr13, ci03, ci13);
                    STORE_COMPLEX_COL_FAST(4, cr04, cr14, ci04, ci14);
                    STORE_COMPLEX_COL_FAST(5, cr05, cr15, ci05, ci15);
                    #undef STORE_COMPLEX_COL_FAST
                } else {
                    for (keel::usize c = 0; c < cur_nr; ++c) {
                        keel::c64 *col_c = c_ptr + c * ldc;
                        const keel::f64 *br_col = br_p_tile + c;
                        const keel::f64 *bi_col = bi_p_tile + c;
                        for (keel::usize r = 0; r < cur_mr; ++r) {
                            keel::f64 acc_r = 0.0;
                            keel::f64 acc_i = 0.0;
                            for (keel::usize kk = 0; kk < kc; ++kk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                                const keel::f64 ar = ar_p[kk * mr + r];
                                const keel::f64 ai = ai_p[kk * mr + r];
                                const keel::f64 br = br_col[kk * nr];
                                const keel::f64 bi = bi_col[kk * nr];
                                acc_r += ar * br - ai * bi;
                                acc_i += ar * bi + ai * br;
                            }
                            const keel::c64 acc(acc_r, acc_i);
                            if (beta == keel::c64(0.0, 0.0)) {
                                col_c[r] = alpha * acc;
                            } else {
                                col_c[r] = beta * col_c[r] + alpha * acc;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const keel::usize total_flops = 8 * m * n * k;
    constexpr keel::usize kGemmParallelFlopThreshold = 1'000'000;
    const keel::usize p_thresh = (total_flops >= kGemmParallelFlopThreshold) ? keel::usize{1} : n + 1;

    // Limit threads for small n to avoid redundant packing of A
    keel::i32 max_threads = as<keel::i32>(keel::max<keel::usize>(1, n / 16));

    keel::linalg::linalg_detail::parallel_for(n, p_thresh, [=](keel::usize jc_start, keel::usize jc_end) {
        const keel::usize mc_padded = ((mc_block + mr - 1) / mr) * mr;
        constexpr keel::usize nc_padded = ((nc_block + nr - 1) / nr) * nr;
        thread_local static keel::Array<keel::f64> Ar_pack(mc_padded * kc_block + 64, 0.0, nullptr);
        thread_local static keel::Array<keel::f64> Ai_pack(mc_padded * kc_block + 64, 0.0, nullptr);
        thread_local static keel::Array<keel::f64> Br_pack(kc_block * nc_padded + 64, 0.0, nullptr);
        thread_local static keel::Array<keel::f64> Bi_pack(kc_block * nc_padded + 64, 0.0, nullptr);
        if (Ar_pack.size() < mc_padded * kc_block + 64) {
            Ar_pack = keel::Array<keel::f64>(mc_padded * kc_block + 64, 0.0, nullptr);
            Ai_pack = keel::Array<keel::f64>(mc_padded * kc_block + 64, 0.0, nullptr);
        }
        if (Br_pack.size() < kc_block * nc_padded + 64) {
            Br_pack = keel::Array<keel::f64>(kc_block * nc_padded + 64, 0.0, nullptr);
            Bi_pack = keel::Array<keel::f64>(kc_block * nc_padded + 64, 0.0, nullptr);
        }

        for (keel::usize jc = jc_start; jc < jc_end; jc += nc_block) {
            keel::usize nc = keel::min(nc_block, jc_end - jc);

            for (keel::usize pc = 0; pc < k; pc += kc_block) {
                keel::usize kc = keel::min(kc_block, k - pc);
                keel::c64 current_beta = (pc == 0) ? beta : keel::c64(1.0, 0.0);

                // Pack B real and imaginary blocks ONCE per (jc, pc) tile
                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    keel::usize cur_nr = keel::min(nr, nc - jr);
                    keel::f64 *br_p = Br_pack.data() + jr * kc;
                    keel::f64 *bi_p = Bi_pack.data() + jr * kc;
                    for (keel::usize kk = 0; kk < kc; ++kk) {
                        for (keel::usize c = 0; c < cur_nr; ++c) {
                            keel::c64 b_val = B[(pc + kk) + (jc + jr + c) * ldb];
                            br_p[kk * nr + c] = b_val.real();
                            bi_p[kk * nr + c] = b_val.imag();
                        }
                        for (keel::usize c = cur_nr; c < nr; ++c) {
                            br_p[kk * nr + c] = 0.0;
                            bi_p[kk * nr + c] = 0.0;
                        }
                    }
                }

                for (keel::usize ic = 0; ic < m; ic += mc_block) {
                    keel::usize mc = keel::min(mc_block, m - ic);

                    // Pack A real and imaginary blocks ONCE per tile
                    for (keel::usize ii = 0; ii < mc; ii += mr) {
                        keel::usize cur_mr = keel::min(mr, mc - ii);
                        keel::f64 *ar_p = Ar_pack.data() + ii * kc;
                        keel::f64 *ai_p = Ai_pack.data() + ii * kc;
                        for (keel::usize kk = 0; kk < kc; ++kk) {
                            const keel::c64 *a_col = A + (ic + ii) + (pc + kk) * lda;
                            for (keel::usize r = 0; r < cur_mr; ++r) {
                                ar_p[kk * mr + r] = a_col[r].real();
                                ai_p[kk * mr + r] = a_col[r].imag();
                            }
                            for (keel::usize r = cur_mr; r < mr; ++r) {
                                ar_p[kk * mr + r] = 0.0;
                                ai_p[kk * mr + r] = 0.0;
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < nc; jr += nr) {
                        keel::usize cur_nr = keel::min(nr, nc - jr);
                        const keel::f64 *br_p_tile = Br_pack.data() + jr * kc;
                        const keel::f64 *bi_p_tile = Bi_pack.data() + jr * kc;

                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                            keel::usize cur_mr = keel::min(mr, mc - ir);
                            const keel::f64 *ar_p = Ar_pack.data() + ir * kc;
                            const keel::f64 *ai_p = Ai_pack.data() + ir * kc;
                            keel::c64 *c_ptr = C + (ic + ir) + (jc + jr) * ldc;

                            if (cur_mr == mr && cur_nr == nr) {
                                // 4M SIMD accumulators: Real part (cr) and Imag part (ci)
                                auto cr00 = hn::Zero(d), cr01 = hn::Zero(d), cr02 = hn::Zero(d), cr03 = hn::Zero(d), cr04 = hn::Zero(d), cr05 = hn::Zero(d);
                                auto cr10 = hn::Zero(d), cr11 = hn::Zero(d), cr12 = hn::Zero(d), cr13 = hn::Zero(d), cr14 = hn::Zero(d), cr15 = hn::Zero(d);
                                auto ci00 = hn::Zero(d), ci01 = hn::Zero(d), ci02 = hn::Zero(d), ci03 = hn::Zero(d), ci04 = hn::Zero(d), ci05 = hn::Zero(d);
                                auto ci10 = hn::Zero(d), ci11 = hn::Zero(d), ci12 = hn::Zero(d), ci13 = hn::Zero(d), ci14 = hn::Zero(d), ci15 = hn::Zero(d);

                                for (keel::usize kk = 0; kk < kc; ++kk) {
                                    auto ar0 = hn::LoadU(d, ar_p + kk * mr + 0 * N);
                                    auto ar1 = hn::LoadU(d, ar_p + kk * mr + 1 * N);
                                    auto ai0 = hn::LoadU(d, ai_p + kk * mr + 0 * N);
                                    auto ai1 = hn::LoadU(d, ai_p + kk * mr + 1 * N);

                                    const keel::f64 *br_k = br_p_tile + kk * nr;
                                    const keel::f64 *bi_k = bi_p_tile + kk * nr;

                                    #define KERNEL_COL(col_idx, cr_acc0, cr_acc1, ci_acc0, ci_acc1) \
                                    { \
                                        auto br = hn::Set(d, br_k[col_idx]); \
                                        auto bi = hn::Set(d, bi_k[col_idx]); \
                                        cr_acc0 = hn::Add(cr_acc0, hn::Sub(hn::Mul(ar0, br), hn::Mul(ai0, bi))); \
                                        cr_acc1 = hn::Add(cr_acc1, hn::Sub(hn::Mul(ar1, br), hn::Mul(ai1, bi))); \
                                        ci_acc0 = hn::Add(ci_acc0, hn::Add(hn::Mul(ar0, bi), hn::Mul(ai0, br))); \
                                        ci_acc1 = hn::Add(ci_acc1, hn::Add(hn::Mul(ar1, bi), hn::Mul(ai1, br))); \
                                    }

                                    KERNEL_COL(0, cr00, cr10, ci00, ci10);
                                    KERNEL_COL(1, cr01, cr11, ci01, ci11);
                                    KERNEL_COL(2, cr02, cr12, ci02, ci12);
                                    KERNEL_COL(3, cr03, cr13, ci03, ci13);
                                    KERNEL_COL(4, cr04, cr14, ci04, ci14);
                                    KERNEL_COL(5, cr05, cr15, ci05, ci15);
                                    #undef KERNEL_COL
                                }

                                auto v_alpha_r = hn::Set(d, alpha.real());
                                auto v_alpha_i = hn::Set(d, alpha.imag());
                                [[maybe_unused]] auto v_beta_r = hn::Set(d, current_beta.real());
                                [[maybe_unused]] auto v_beta_i = hn::Set(d, current_beta.imag());

                                #define STORE_COMPLEX_COL(col_idx, cr0, cr1, ci0, ci1) \
                                { \
                                    keel::c64 *col_c = c_ptr + col_idx * ldc; \
                                    auto yr0 = hn::Mul(cr0, v_alpha_r); \
                                    yr0 = hn::NegMulAdd(ci0, v_alpha_i, yr0); \
                                    auto yr1 = hn::Mul(cr1, v_alpha_r); \
                                    yr1 = hn::NegMulAdd(ci1, v_alpha_i, yr1); \
                                    auto yi0 = hn::Mul(cr0, v_alpha_i); \
                                    yi0 = hn::MulAdd(ci0, v_alpha_r, yi0); \
                                    auto yi1 = hn::Mul(cr1, v_alpha_i); \
                                    yi1 = hn::MulAdd(ci1, v_alpha_r, yi1); \
                                    alignas(64) keel::f64 buf_r0[16], buf_r1[16], buf_i0[16], buf_i1[16]; \
                                    hn::StoreU(yr0, d, buf_r0); \
                                    hn::StoreU(yr1, d, buf_r1); \
                                    hn::StoreU(yi0, d, buf_i0); \
                                    hn::StoreU(yi1, d, buf_i1); \
                                    for (keel::usize r = 0; r < N; ++r) { \
                                        keel::c64 c_val = keel::c64(buf_r0[r], buf_i0[r]); \
                                        if (current_beta != keel::c64(0.0, 0.0)) { \
                                            c_val += col_c[r + 0 * N] * current_beta; \
                                        } \
                                        col_c[r + 0 * N] = c_val; \
                                    } \
                                    for (keel::usize r = 0; r < N; ++r) { \
                                        keel::c64 c_val = keel::c64(buf_r1[r], buf_i1[r]); \
                                        if (current_beta != keel::c64(0.0, 0.0)) { \
                                            c_val += col_c[r + 1 * N] * current_beta; \
                                        } \
                                        col_c[r + 1 * N] = c_val; \
                                    } \
                                }

                                STORE_COMPLEX_COL(0, cr00, cr10, ci00, ci10);
                                STORE_COMPLEX_COL(1, cr01, cr11, ci01, ci11);
                                STORE_COMPLEX_COL(2, cr02, cr12, ci02, ci12);
                                STORE_COMPLEX_COL(3, cr03, cr13, ci03, ci13);
                                STORE_COMPLEX_COL(4, cr04, cr14, ci04, ci14);
                                STORE_COMPLEX_COL(5, cr05, cr15, ci05, ci15);
                                #undef STORE_COMPLEX_COL
                            } else {
                                // Tail scalar edge kernel
                                for (keel::usize c = 0; c < cur_nr; ++c) {
                                    keel::c64 *col_c = c_ptr + c * ldc;
                                    const keel::f64 *br_col = br_p_tile + c;
                                    const keel::f64 *bi_col = bi_p_tile + c;
                                    for (keel::usize r = 0; r < cur_mr; ++r) {
                                        keel::f64 acc_r = 0.0;
                                        keel::f64 acc_i = 0.0;
                                        for (keel::usize kk = 0; kk < kc; ++kk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                                            const keel::f64 ar = ar_p[kk * mr + r];
                                            const keel::f64 ai = ai_p[kk * mr + r];
                                            const keel::f64 br = br_col[kk * nr];
                                            const keel::f64 bi = bi_col[kk * nr];
                                            acc_r += ar * br - ai * bi;
                                            acc_i += ar * bi + ai * br;
                                        }
                                        const keel::c64 acc(acc_r, acc_i);
                                        if (current_beta == keel::c64(0.0, 0.0)) {
                                            col_c[r] = alpha * acc;
                                        } else {
                                            col_c[r] = current_beta * col_c[r] + alpha * acc;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }, max_threads);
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

HWY_EXPORT(GemmDoubleKernel);
HWY_EXPORT(GemmComplexKernel);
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

void gemm(MatrixTranspose transa, MatrixTranspose transb,
          keel::usize m, keel::usize n, keel::usize k,
          keel::f64 alpha, const keel::f64 *A, keel::usize lda,
          const keel::f64 *B, keel::usize ldb,
          keel::f64 beta, keel::f64 *C, keel::usize ldc) noexcept
{
    if (m == 0 || n == 0)
        return;

    // Fast GEMV dispatch for single-column RHS (avoids A_trans allocation and BLIS packing).
    if (n == 1) {
        const keel::usize incx = (transb == MatrixTranspose::NoTrans) ? 1 : ldb;
        const keel::usize a_rows = (transa == MatrixTranspose::NoTrans) ? m : k;
        const keel::usize a_cols = (transa == MatrixTranspose::NoTrans) ? k : m;
        gemv(transa, a_rows, a_cols, alpha, A, lda, B, incx, beta, C, 1);
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const keel::f64 *A_eff = A;
    keel::usize lda_eff = lda;
    keel::Array<keel::f64> A_trans;
    if (transa != MatrixTranspose::NoTrans && k > 0 && alpha != 0.0) {
        A_trans.resize(m * k);
        for (keel::usize p = 0; p < k; ++p)
            for (keel::usize i = 0; i < m; ++i)
                A_trans[i + p * m] = A[p + i * lda];
        A_eff = A_trans.data();
        lda_eff = m;
    }

    const keel::f64 *B_eff = B;
    keel::usize ldb_eff = ldb;
    keel::Array<keel::f64> B_trans;
    if (transb != MatrixTranspose::NoTrans && k > 0 && alpha != 0.0) {
        B_trans.resize(k * n);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize p = 0; p < k; ++p)
                B_trans[p + j * k] = B[j + p * ldb];
        B_eff = B_trans.data();
        ldb_eff = k;
    }

    HWY_DYNAMIC_DISPATCH(GemmDoubleKernel)(m, n, k, alpha, A_eff, lda_eff, B_eff, ldb_eff, beta, C, ldc);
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
            // ConjTrans on a 1 x k row vector B: conjugate into contiguous buffer.
            constexpr keel::usize kStackX = 512;
            keel::c64 x_stack[kStackX];
            keel::Array<keel::c64> x_heap;
            keel::c64 *x_ptr = x_stack;
            if (k > kStackX) {
                x_heap.resize(k);
                x_ptr = x_heap.data();
            }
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

    const keel::c64 *A_eff = A;
    keel::usize lda_eff = lda;
    keel::Array<keel::c64> A_trans;
    if (transa != MatrixTranspose::NoTrans && k > 0 && alpha != keel::c64(0.0, 0.0)) {
        const bool conjA = (transa == MatrixTranspose::ConjTrans);
        A_trans.resize(m * k);
        for (keel::usize p = 0; p < k; ++p)
            for (keel::usize i = 0; i < m; ++i) {
                const auto v = A[p + i * lda];
                A_trans[i + p * m] = conjA ? keel::conj(v) : v;
            }
        A_eff = A_trans.data();
        lda_eff = m;
    }

    const keel::c64 *B_eff = B;
    keel::usize ldb_eff = ldb;
    keel::Array<keel::c64> B_trans;
    if (transb != MatrixTranspose::NoTrans && k > 0 && alpha != keel::c64(0.0, 0.0)) {
        const bool conjB = (transb == MatrixTranspose::ConjTrans);
        B_trans.resize(k * n);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize p = 0; p < k; ++p) {
                const auto v = B[j + p * ldb];
                B_trans[p + j * k] = conjB ? keel::conj(v) : v;
            }
        B_eff = B_trans.data();
        ldb_eff = k;
    }

    HWY_DYNAMIC_DISPATCH(GemmComplexKernel)(m, n, k, alpha, A_eff, lda_eff, B_eff, ldb_eff, beta, C, ldc);
}

template <typename T> inline constexpr bool is_complex_type_v = false;
template <typename U> inline constexpr bool is_complex_type_v<keel::Complex<U>> = true;

template <typename T>
void gemm_dispatch(keel::usize m, keel::usize n, keel::usize k,
                   T alpha, const T *A, keel::usize lda,
                   const T *B, keel::usize ldb,
                   T beta, T *C, keel::usize ldc)
{
    if constexpr (is_complex_type_v<T>) {
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, k, as<keel::f64>(alpha),
             reinterpret_cast<const keel::f64*>(A), lda,
             reinterpret_cast<const keel::f64*>(B), ldb,
             as<keel::f64>(beta),
             reinterpret_cast<keel::f64*>(C), ldc);
    }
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
