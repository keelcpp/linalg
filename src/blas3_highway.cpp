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

#include "blas3_microkernels_inl.h"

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

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void GemmRealSingle(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
                                 keel::usize k, R alpha, const R* A, keel::usize lda, const R* B, keel::usize ldb,
                                 R beta, R* C, keel::usize ldc, keel::usize mr) noexcept {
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

template <RealScalar R>
struct GemmRealMtParams {
    MatrixTranspose transa;
    MatrixTranspose transb;
    keel::usize m;
    keel::usize n;
    keel::usize k;
    R alpha;
    const R* A;
    keel::usize lda;
    const R* B;
    keel::usize ldb;
    R beta;
    R* C;
    keel::usize ldc;
    keel::usize mr;
    keel::usize m_slab_max;
    keel::usize n_panel_tiles;
    keel::usize nc_step;
    R* a_pack_slab;
    R* b_pack_slab;
    keel::u32 actual_threads;
    keel::Atomic<keel::usize>* next_tile;
    keel::Atomic<keel::usize>* next_pack_a;
    keel::Atomic<keel::usize>* next_pack_b;
};

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void GemmRealMtWorker(const GemmRealMtParams<R>& p, keel::u32 tid, keel::u32 nt,
                                   linalg_detail::TeamBarrier& bar) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;

    if (tid == 0u) {
        linalg_detail::g_last_gemm_threads_used.store(as<keel::usize>(nt), keel::MemoryOrder::Relaxed);
    }

    keel::u32 sense = 0u;

    keel::usize a_epoch = 0;
    keel::usize b_epoch = 0;
    const keel::usize a_chunk = 2;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const R current_beta = (pc == 0) ? p.beta : R(1);
        const keel::usize raw_jr_l2 = 262144 / (nr * kc * sizeof(R) + 1);
        const keel::usize jr_l2_tiles = (raw_jr_l2 < 4) ? 4 : ((raw_jr_l2 > 16) ? 16 : raw_jr_l2);

        for (keel::usize m0 = 0; m0 < p.m; m0 += p.m_slab_max) {
            const keel::usize m_cur = keel::min(p.m_slab_max, p.m - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            {
                keel::Atomic<keel::usize>& a_ctr = p.next_pack_a[a_epoch & 1u];
                for (;;) {
                    const keel::usize ir_t0 = a_ctr.fetch_add(a_chunk, keel::MemoryOrder::Relaxed);
                    if (ir_t0 >= m_cur_tiles) break;
                    const keel::usize ir_t1 = keel::min(ir_t0 + a_chunk, m_cur_tiles);
                    const keel::usize ir_off = ir_t0 * p.mr;
                    const keel::usize mc_pack = keel::min((ir_t1 - ir_t0) * p.mr, m_cur - ir_off);
                    const R* a_sub = (p.transa == MatrixTranspose::NoTrans) ? (p.A + (m0 + ir_off) + pc * p.lda)
                                                                            : (p.A + pc + (m0 + ir_off) * p.lda);
                    PackAReal<kMrVec>(mc_pack, kc, p.transa, a_sub, p.lda, p.a_pack_slab + ir_off * kc);
                }
            }
            if (tid == 0u) {
                p.next_pack_a[(a_epoch + 1u) & 1u].store(0, keel::MemoryOrder::Relaxed);
            }
            ++a_epoch;

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;
                const keel::usize b_chunk =
                    keel::max<keel::usize>(4, n_cur_tiles / (as<keel::usize>(nt) * 4));

                {
                    keel::Atomic<keel::usize>& b_ctr = p.next_pack_b[b_epoch & 1u];
                    for (;;) {
                        const keel::usize jr_t0 = b_ctr.fetch_add(b_chunk, keel::MemoryOrder::Relaxed);
                        if (jr_t0 >= n_cur_tiles) break;
                        const keel::usize jr_t1 = keel::min(jr_t0 + b_chunk, n_cur_tiles);
                        const keel::usize jr_off = jr_t0 * nr;
                        const keel::usize nc_pack = keel::min((jr_t1 - jr_t0) * nr, nc - jr_off);
                        const R* b_sub = (p.transb == MatrixTranspose::NoTrans) ? (p.B + pc + (jc + jr_off) * p.ldb)
                                                                                : (p.B + (jc + jr_off) + pc * p.ldb);
                        PackBReal(kc, nc_pack, nr, p.transb, b_sub, p.ldb, p.b_pack_slab + jr_off * kc);
                    }
                }

                if (tid == 0u) {
                    p.next_pack_b[(b_epoch + 1u) & 1u].store(0, keel::MemoryOrder::Relaxed);
                    p.next_tile->store(0, keel::MemoryOrder::Relaxed);
                }
                ++b_epoch;
                bar.wait(sense);

                // Dynamic atomic macro-tile stealing across hybrid P+E cores.
                keel::usize mt_step = 8;
                keel::usize nt_step = jr_l2_tiles;
                const keel::usize macro_mult = (p.m >= 1024 && p.n >= 1024 && p.k >= 1024) ? 28 : 4;
                const keel::usize target_macro = macro_mult * as<keel::usize>(nt);
                while (((m_cur_tiles + mt_step - 1) / mt_step) * ((n_cur_tiles + nt_step - 1) / nt_step) <
                           target_macro &&
                       (mt_step > 2 || nt_step > 2)) {
                    if (nt_step > mt_step) {
                        nt_step = keel::max<keel::usize>(2, nt_step / 2);
                    } else {
                        mt_step = keel::max<keel::usize>(2, mt_step / 2);
                    }
                }
                const keel::usize m_macro = (m_cur_tiles + mt_step - 1) / mt_step;
                const keel::usize n_macro = (n_cur_tiles + nt_step - 1) / nt_step;
                const keel::usize total_macro = m_macro * n_macro;

                for (;;) {
                    const keel::usize tile = p.next_tile->fetch_add(1, keel::MemoryOrder::Relaxed);
                    if (tile >= total_macro) break;
                    const keel::usize ni = tile / m_macro;
                    const keel::usize mi = tile % m_macro;
                    const keel::usize ir_t_beg = mi * mt_step;
                    const keel::usize ir_t_end = keel::min(ir_t_beg + mt_step, m_cur_tiles);
                    const keel::usize jr_t_beg = ni * nt_step;
                    const keel::usize jr_t_end = keel::min(jr_t_beg + nt_step, n_cur_tiles);
                    for (keel::usize jr_idx = jr_t_beg; jr_idx < jr_t_end; ++jr_idx) {
                        const keel::usize jr = jr_idx * nr;
                        const keel::usize cur_nr = keel::min(nr, nc - jr);
                        const R* b_tile = p.b_pack_slab + jr * kc;
                        for (keel::usize ir_idx = ir_t_beg; ir_idx < ir_t_end; ++ir_idx) {
                            const keel::usize ir = ir_idx * p.mr;
                            const keel::usize cur_mr = keel::min(p.mr, m_cur - ir);
                            R* c_tile = p.C + (m0 + ir) + (jc + jr) * p.ldc;
                            MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, p.alpha, p.a_pack_slab + ir * kc,
                                                         b_tile, current_beta, c_tile, p.ldc);
                        }
                    }
                }

                const bool last_iter =
                    (pc + kc_block >= p.k) && (m0 + p.m_slab_max >= p.m) && (jc + p.nc_step >= p.n);
                if (!last_iter) {
                    bar.wait(sense);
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
                keel::linalg::blas::scal(m, beta, C + j * ldc);
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const keel::usize work_units = linalg_detail::gemm_work_units<R>(m, n, k);

    if (work_units <= 2200000 && transa == MatrixTranspose::NoTrans && transb == MatrixTranspose::NoTrans &&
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

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize n_panel_tiles = (keel::min(n, nc_step) + nr - 1) / nr;

    const keel::usize m_tiles = (m + mr - 1) / mr;
    const keel::usize n_tiles = (n + nr - 1) / nr;
    const keel::u32 max_tile_threads =
        as<keel::u32>(keel::min(m_tiles * n_panel_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
    const keel::usize min_mt_work = (m >= 96 && n >= 96) ? 1600000 : 2400000;
    const keel::usize work_per_thread = (m >= 96 && n >= 96) ? 550000 : 600000;
    const keel::u32 req_threads =
        ((m > 64 || n > 64) && work_units >= min_mt_work)
            ? linalg_detail::effective_threads(work_units, work_per_thread, max_tile_threads)
            : 1u;

    const keel::u32 actual_threads = req_threads;
    keel::unused(n_tiles);

    if (actual_threads <= 1u) {
        if (transa == MatrixTranspose::NoTrans && transb == MatrixTranspose::NoTrans &&
            m <= GemmBlocking<R>::kUnpackedMaxM && n <= GemmBlocking<R>::kUnpackedMaxN &&
            k <= GemmBlocking<R>::kUnpackedMaxK) {
            GemmRealUnpackedSmall(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        GemmRealSingle<kMrVec, kNr, R>(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
        return;
    }

    keel::unused(mc_block);
    constexpr keel::usize base_slab = (sizeof(R) == 4) ? 4096 : 2048;
    const keel::usize m_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(m, m_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc_alloc * nc_alloc_pad, 64);
    keel::Atomic<keel::usize> next_tile{0};
    keel::Atomic<keel::usize> next_pack_a[2]{{0}, {0}};
    keel::Atomic<keel::usize> next_pack_b[2]{{0}, {0}};

    const GemmRealMtParams<R> params{
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        A,
        lda,
        B,
        ldb,
        beta,
        C,
        ldc,
        mr,
        m_slab_max,
        n_panel_tiles,
        nc_step,
        a_pack_slice.data(),
        b_pack_slice.data(),
        actual_threads,
        &next_tile,
        next_pack_a,
        next_pack_b,
    };

    linalg_detail::parallel_team(actual_threads, [&](keel::u32 tid, keel::u32 nt,
                                                      linalg_detail::TeamBarrier& bar) noexcept {
        GemmRealMtWorker<kMrVec, kNr, R>(params, tid, nt, bar);
    });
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

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_NOINLINE void GemmComplexSingle(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
                                    keel::usize k, C alpha, const C* A, keel::usize lda, const C* B, keel::usize ldb,
                                    C beta, C* C_mat, keel::usize ldc, keel::usize mr) noexcept {
    using R = RealOf<C>;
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

template <ComplexScalar C>
struct GemmComplexMtParams {
    using R = RealOf<C>;
    MatrixTranspose transa;
    MatrixTranspose transb;
    keel::usize m;
    keel::usize n;
    keel::usize k;
    C alpha;
    const C* A;
    keel::usize lda;
    const C* B;
    keel::usize ldb;
    C beta;
    C* C_mat;
    keel::usize ldc;
    keel::usize mr;
    keel::usize m_slab_max;
    keel::usize n_panel_tiles;
    keel::usize nc_step;
    R* a_pack_slab;
    R* b_pack_slab;
    keel::u32 actual_threads;
    keel::Atomic<keel::usize>* next_tile;
    keel::Atomic<keel::usize>* next_pack_a;
    keel::Atomic<keel::usize>* next_pack_b;
};

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_NOINLINE void GemmComplexMtWorker(const GemmComplexMtParams<C>& p, keel::u32 tid, keel::u32 nt,
                                      linalg_detail::TeamBarrier& bar) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;

    if (tid == 0u) {
        linalg_detail::g_last_gemm_threads_used.store(as<keel::usize>(nt), keel::MemoryOrder::Relaxed);
    }

    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const C current_beta = (pc == 0) ? p.beta : C(R(1), R(0));
        const keel::usize raw_jr_l2 = 262144 / (nr * kc * sizeof(C) + 1);
        const keel::usize jr_l2_tiles = (raw_jr_l2 < 4) ? 4 : ((raw_jr_l2 > 16) ? 16 : raw_jr_l2);

        for (keel::usize m0 = 0; m0 < p.m; m0 += p.m_slab_max) {
            const keel::usize m_cur = keel::min(p.m_slab_max, p.m - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            {
                keel::usize ir_t0 = 0;
                keel::usize ir_t1 = 0;
                linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
                if (ir_t0 < ir_t1) {
                    const keel::usize ir_off = ir_t0 * p.mr;
                    const keel::usize mc_pack = keel::min((ir_t1 - ir_t0) * p.mr, m_cur - ir_off);
                    const C* a_sub = (p.transa == MatrixTranspose::NoTrans) ? (p.A + (m0 + ir_off) + pc * p.lda)
                                                                            : (p.A + pc + (m0 + ir_off) * p.lda);
                    PackAComplexInterleaved<kMrRealVec>(mc_pack, kc, p.transa, a_sub, p.lda,
                                                        p.a_pack_slab + 2 * ir_off * kc);
                }
            }

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;

                {
                    keel::usize jr_t0 = 0;
                    keel::usize jr_t1 = 0;
                    linalg_detail::split_range(n_cur_tiles, tid, nt, jr_t0, jr_t1);
                    if (jr_t0 < jr_t1) {
                        const keel::usize jr_off = jr_t0 * nr;
                        const keel::usize nc_pack = keel::min((jr_t1 - jr_t0) * nr, nc - jr_off);
                        const C* b_sub = (p.transb == MatrixTranspose::NoTrans) ? (p.B + pc + (jc + jr_off) * p.ldb)
                                                                                : (p.B + (jc + jr_off) + pc * p.ldb);
                        PackBComplex(kc, nc_pack, nr, p.transb, b_sub, p.ldb, p.b_pack_slab + 2 * jr_off * kc);
                    }
                }

                if (tid == 0u) {
                    p.next_tile->store(0, keel::MemoryOrder::Relaxed);
                }
                bar.wait(sense);

                // Dynamic atomic macro-tile stealing across hybrid P+E cores.
                keel::usize mt_step = 8;
                keel::usize nt_step = jr_l2_tiles;
                const keel::usize macro_mult = (p.m >= 1024 && p.n >= 1024 && p.k >= 1024) ? 28 : 4;
                const keel::usize target_macro = macro_mult * as<keel::usize>(nt);
                while (((m_cur_tiles + mt_step - 1) / mt_step) * ((n_cur_tiles + nt_step - 1) / nt_step) <
                           target_macro &&
                       (mt_step > 2 || nt_step > 2)) {
                    if (nt_step > mt_step) {
                        nt_step = keel::max<keel::usize>(2, nt_step / 2);
                    } else {
                        mt_step = keel::max<keel::usize>(2, mt_step / 2);
                    }
                }
                const keel::usize m_macro = (m_cur_tiles + mt_step - 1) / mt_step;
                const keel::usize n_macro = (n_cur_tiles + nt_step - 1) / nt_step;
                const keel::usize total_macro = m_macro * n_macro;

                for (;;) {
                    const keel::usize tile = p.next_tile->fetch_add(1, keel::MemoryOrder::Relaxed);
                    if (tile >= total_macro) break;
                    const keel::usize ni = tile / m_macro;
                    const keel::usize mi = tile % m_macro;
                    const keel::usize ir_t_beg = mi * mt_step;
                    const keel::usize ir_t_end = keel::min(ir_t_beg + mt_step, m_cur_tiles);
                    const keel::usize jr_t_beg = ni * nt_step;
                    const keel::usize jr_t_end = keel::min(jr_t_beg + nt_step, n_cur_tiles);
                    for (keel::usize jr_idx = jr_t_beg; jr_idx < jr_t_end; ++jr_idx) {
                        const keel::usize jr = jr_idx * nr;
                        const keel::usize cur_nr = keel::min(nr, nc - jr);
                        const R* b_tile = p.b_pack_slab + 2 * jr * kc;
                        for (keel::usize ir_idx = ir_t_beg; ir_idx < ir_t_end; ++ir_idx) {
                            const keel::usize ir = ir_idx * p.mr;
                            const keel::usize cur_mr = keel::min(p.mr, m_cur - ir);
                            C* c_tile = p.C_mat + (m0 + ir) + (jc + jr) * p.ldc;
                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                kc, cur_mr, cur_nr, &p.alpha, p.a_pack_slab + 2 * ir * kc, b_tile, &current_beta,
                                c_tile, p.ldc);
                        }
                    }
                }

                const bool last_iter =
                    (pc + kc_block >= p.k) && (m0 + p.m_slab_max >= p.m) && (jc + p.nc_step >= p.n);
                if (!last_iter) {
                    bar.wait(sense);
                }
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
                keel::linalg::blas::scal(m, beta, C_mat + j * ldc);
            }
        }
        keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
        return;
    }

    const keel::usize work_units = linalg_detail::gemm_work_units<C>(m, n, k);

    if (work_units <= 2200000 && transa == MatrixTranspose::NoTrans && transb == MatrixTranspose::NoTrans &&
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

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize n_panel_tiles = (keel::min(n, nc_step) + nr - 1) / nr;

    const keel::usize m_tiles = (m + mr - 1) / mr;
    const keel::usize n_tiles = (n + nr - 1) / nr;
    const keel::u32 max_tile_threads =
        as<keel::u32>(keel::min(m_tiles * n_panel_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
    const keel::usize min_mt_work = (m >= 96 && n >= 96) ? 1600000 : 2400000;
    const keel::usize work_per_thread = (m >= 96 && n >= 96) ? 550000 : 600000;
    const keel::u32 req_threads =
        ((m > 64 || n > 64) && work_units >= min_mt_work)
            ? linalg_detail::effective_threads(work_units, work_per_thread, max_tile_threads)
            : 1u;

    const keel::u32 actual_threads = req_threads;
    keel::unused(n_tiles, mc_block);

    if (actual_threads <= 1u) {
        if (transa == MatrixTranspose::NoTrans && transb == MatrixTranspose::NoTrans &&
            m <= GemmBlocking<C>::kUnpackedMaxM && n <= GemmBlocking<C>::kUnpackedMaxN &&
            k <= GemmBlocking<C>::kUnpackedMaxK) {
            GemmComplexUnpackedSmall(m, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc);
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        GemmComplexSingle<kMrRealVec, kNr, C>(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc, mr);
        return;
    }

    constexpr keel::usize base_slab = 2048;
    const keel::usize m_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(m, m_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(2 * m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(2 * kc_alloc * nc_alloc_pad, 64);
    keel::Atomic<keel::usize> next_tile{0};

    const GemmComplexMtParams<C> params{
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        A,
        lda,
        B,
        ldb,
        beta,
        C_mat,
        ldc,
        mr,
        m_slab_max,
        n_panel_tiles,
        nc_step,
        a_pack_slice.data(),
        b_pack_slice.data(),
        actual_threads,
        &next_tile,
    };

    linalg_detail::parallel_team(actual_threads, [&](keel::u32 tid, keel::u32 nt,
                                                      linalg_detail::TeamBarrier& bar) noexcept {
        GemmComplexMtWorker<kMrRealVec, kNr, C>(params, tid, nt, bar);
    });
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



template <RealScalar R>
bool LuPanelRealKernel(R *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize k_lim = linalg_detail::linalg_min(m, n);

    for (keel::usize j = 0; j < k_lim; ++j) {
        keel::usize pivot = j;
        R pmax = keel::abs(A[j + j * lda]);
        const R *c_ptr = A + j * lda;
        const keel::usize rem_piv = m - (j + 1);

        if (rem_piv >= N) {
            keel::usize i = j + 1;
            auto v_max = hn::Set(d, pmax);
            for (; i + N <= m; i += N) {
                auto v_val = hn::Abs(hn::LoadU(d, c_ptr + i));
                v_max = hn::Max(v_max, v_val);
            }
            const R vec_pmax = hn::ReduceMax(d, v_max);
            if (vec_pmax > pmax) {
                for (keel::usize k = j + 1; k < m; ++k) {
                    const R v = keel::abs(c_ptr[k]);
                    if (v > pmax) {
                        pmax = v;
                        pivot = k;
                    }
                }
            } else {
                for (; i < m; ++i) {
                    const R v = keel::abs(c_ptr[i]);
                    if (v > pmax) {
                        pmax = v;
                        pivot = i;
                    }
                }
            }
        } else {
            for (keel::usize i = j + 1; i < m; ++i) {
                const R v = keel::abs(c_ptr[i]);
                if (v > pmax) { pmax = v; pivot = i; }
            }
        }

        if (pmax == R(0)) return false;
        piv[j] = as<keel::i32>(pivot + offset_row);
        if (pivot != j) {
            R *r1 = A + j;
            R *r2 = A + pivot;
            keel::usize col = 0;
            for (; col + 8 <= n; col += 8) {
                R t0 = r1[(col + 0) * lda]; r1[(col + 0) * lda] = r2[(col + 0) * lda]; r2[(col + 0) * lda] = t0;
                R t1 = r1[(col + 1) * lda]; r1[(col + 1) * lda] = r2[(col + 1) * lda]; r2[(col + 1) * lda] = t1;
                R t2 = r1[(col + 2) * lda]; r1[(col + 2) * lda] = r2[(col + 2) * lda]; r2[(col + 2) * lda] = t2;
                R t3 = r1[(col + 3) * lda]; r1[(col + 3) * lda] = r2[(col + 3) * lda]; r2[(col + 3) * lda] = t3;
                R t4 = r1[(col + 4) * lda]; r1[(col + 4) * lda] = r2[(col + 4) * lda]; r2[(col + 4) * lda] = t4;
                R t5 = r1[(col + 5) * lda]; r1[(col + 5) * lda] = r2[(col + 5) * lda]; r2[(col + 5) * lda] = t5;
                R t6 = r1[(col + 6) * lda]; r1[(col + 6) * lda] = r2[(col + 6) * lda]; r2[(col + 6) * lda] = t6;
                R t7 = r1[(col + 7) * lda]; r1[(col + 7) * lda] = r2[(col + 7) * lda]; r2[(col + 7) * lda] = t7;
            }
            for (; col < n; ++col) {
                R t = r1[col * lda]; r1[col * lda] = r2[col * lda]; r2[col * lda] = t;
            }
        }
        const R inv_pivot = R(1) / A[j + j * lda];
        R *scale_ptr = A + j * lda + (j + 1);
        const keel::usize rem_scale = m - (j + 1);
        auto v_inv = hn::Set(d, inv_pivot);
        keel::usize si = 0;
        for (; si + N <= rem_scale; si += N) {
            hn::StoreU(hn::Mul(hn::LoadU(d, scale_ptr + si), v_inv), d, scale_ptr + si);
        }
        for (; si < rem_scale; ++si) {
            scale_ptr[si] *= inv_pivot;
        }

        const R *l_col = A + j * lda;
        const keel::usize rem_m = m - (j + 1);

        keel::usize col = j + 1;
        for (; col + 4 <= n; col += 4) {
            const R f0 = A[j + (col + 0) * lda];
            const R f1 = A[j + (col + 1) * lda];
            const R f2 = A[j + (col + 2) * lda];
            const R f3 = A[j + (col + 3) * lda];

            R *c0 = A + (col + 0) * lda + (j + 1);
            R *c1 = A + (col + 1) * lda + (j + 1);
            R *c2 = A + (col + 2) * lda + (j + 1);
            R *c3 = A + (col + 3) * lda + (j + 1);
            const R *x_ptr = l_col + (j + 1);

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
                    const R vx = x_ptr[idx];
                    c0[idx] += vx * (-f0);
                    c1[idx] += vx * (-f1);
                    c2[idx] += vx * (-f2);
                    c3[idx] += vx * (-f3);
                }
            }
        }
        for (; col < n; ++col) {
            const R f = A[j + col * lda];
            if (f == R(0)) continue;
            R *col_ptr = A + col * lda;

            if (rem_m > 0) {
                const R *x_ptr = l_col + (j + 1);
                R *y_ptr = col_ptr + (j + 1);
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

template <ComplexScalar C>
bool LuPanelComplexKernelT(C *A_cplx, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    R *A = reinterpret_cast<R*>(A_cplx);
    const auto cabs1 = [](const C& z) noexcept { return keel::abs(z.real()) + keel::abs(z.imag()); };
    const keel::usize k_lim = linalg_detail::linalg_min(m, n);

    for (keel::usize j = 0; j < k_lim; ++j) {
        keel::usize pivot = j;
        R pmax = cabs1(A_cplx[j + j * lda]);

        for (keel::usize i = j + 1; i < m; ++i) {
            const R v = cabs1(A_cplx[i + j * lda]);
            if (v > pmax) { pmax = v; pivot = i; }
        }

        if (pmax == R(0)) return false;
        piv[j] = as<keel::i32>(pivot + offset_row);

        if (pivot != j) {
            C *r1 = A_cplx + j;
            C *r2 = A_cplx + pivot;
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

        const C inv_pivot = C(R(1), R(0)) / A_cplx[j + j * lda];
        for (keel::usize i = j + 1; i < m; ++i) {
            A_cplx[i + j * lda] *= inv_pivot;
        }

        const R *l_col = A + 2 * j * lda;
        const keel::usize rem_m = m - (j + 1);

        keel::usize col = j + 1;
        for (; col + 2 <= n; col += 2) {
            const C f0 = A_cplx[j + (col + 0) * lda];
            const C f1 = A_cplx[j + (col + 1) * lda];

            R *c0 = A + 2 * (col + 0) * lda + 2 * (j + 1);
            R *c1 = A + 2 * (col + 1) * lda + 2 * (j + 1);
            const R *x_ptr = l_col + 2 * (j + 1);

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
            const C f = A_cplx[j + col * lda];
            if (f.real() == R(0) && f.imag() == R(0)) continue;

            R *c_col = A + 2 * col * lda + 2 * (j + 1);
            const R *x_ptr = l_col + 2 * (j + 1);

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

bool LuPanelFloatKernel(keel::f32 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    return LuPanelRealKernel(A, lda, piv, m, n, offset_row);
}

bool LuPanelDoubleKernel(keel::f64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    return LuPanelRealKernel(A, lda, piv, m, n, offset_row);
}

bool LuPanelComplexFloatKernel(keel::c32 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    return LuPanelComplexKernelT(A, lda, piv, m, n, offset_row);
}

bool LuPanelComplexDoubleKernel(keel::c64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row)
{
    return LuPanelComplexKernelT(A, lda, piv, m, n, offset_row);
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
using namespace blas;
using namespace lapack;


HWY_EXPORT(GemmFloatKernel);
HWY_EXPORT(GemmDoubleKernel);
HWY_EXPORT(GemmComplexFloatKernel);
HWY_EXPORT(GemmComplexDoubleKernel);
HWY_EXPORT(LuPanelFloatKernel);
HWY_EXPORT(LuPanelDoubleKernel);
HWY_EXPORT(LuPanelComplexFloatKernel);
HWY_EXPORT(LuPanelComplexDoubleKernel);
HWY_EXPORT(SolveLuTinyComplexKernel);

namespace linalg_detail {

void solve_lu_tiny_complex(usize n, usize nrhs, const c64 *LU, const c64 *inv_diag, const usize *perm,
                           const c64 *B, usize ldb, c64 *X, usize ldx) noexcept
{
    HWY_DYNAMIC_DISPATCH(SolveLuTinyComplexKernel)(n, nrhs, LU, inv_diag, perm, B, ldb, X, ldx);
}

} // namespace linalg_detail

namespace lapack {

template <LinalgScalar T>
bool lu_panel(usize m, usize n, T* a, usize lda, i32* piv, usize offset_row) noexcept {
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(LuPanelFloatKernel)(a, lda, piv, m, n, offset_row);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(LuPanelDoubleKernel)(a, lda, piv, m, n, offset_row);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(LuPanelComplexFloatKernel)(a, lda, piv, m, n, offset_row);
    } else {
        return HWY_DYNAMIC_DISPATCH(LuPanelComplexDoubleKernel)(a, lda, piv, m, n, offset_row);
    }
}

template bool lu_panel<f32>(usize, usize, f32*, usize, i32*, usize) noexcept;
template bool lu_panel<f64>(usize, usize, f64*, usize, i32*, usize) noexcept;
template bool lu_panel<c32>(usize, usize, c32*, usize, i32*, usize) noexcept;
template bool lu_panel<c64>(usize, usize, c64*, usize, i32*, usize) noexcept;

} // namespace lapack

namespace blas {

template <typename T>
static void gemm_vec_n1_blas1(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize k, T alpha,
                              const T* A, keel::usize lda, const T* B, keel::usize ldb, T beta, T* C) noexcept
{
    const bool zero_alpha = (k == 0 || alpha == T(0));
    if (zero_alpha) {
        if (beta == T(0)) {
            keel::mem_set(C, 0, m * sizeof(T));
        } else if (beta != T(1)) {
            keel::linalg::blas::scal(m, beta, C);
        }
        return;
    }

    if (transa == MatrixTranspose::NoTrans) {
        if (beta == T(0)) {
            keel::mem_set(C, 0, m * sizeof(T));
        } else if (beta != T(1)) {
            keel::linalg::blas::scal(m, beta, C);
        }
        const keel::usize b_step = (transb == MatrixTranspose::NoTrans) ? 1 : ldb;
        const bool conj_b = (transb == MatrixTranspose::ConjTrans);
        for (keel::usize p = 0; p < k; ++p) {
            T b_val = B[p * b_step];
            if constexpr (ComplexScalar<T>) {
                if (conj_b) b_val = keel::conj(b_val);
            }
            keel::linalg::blas::axpy(m, alpha * b_val, A + p * lda, C);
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
                    sum = keel::conj(keel::linalg::blas::dotu(k, a_col, as<keel::isize>(1), B, inc_b));
                } else {
                    sum = keel::linalg::blas::dotc(k, B, inc_b, a_col, as<keel::isize>(1));
                }
            } else if (transa == MatrixTranspose::ConjTrans) {
                sum = keel::linalg::blas::dotc(k, a_col, as<keel::isize>(1), B, inc_b);
            } else {
                sum = keel::linalg::blas::dotu(k, a_col, as<keel::isize>(1), B, inc_b);
            }
        } else {
            sum = keel::linalg::blas::dot(k, a_col, as<keel::isize>(1), B, inc_b);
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

template <LinalgScalar T>
static bool try_gemm_k_split(
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (m == 0 || n == 0 || m > 64 || n > 64 || k < 1024) {
        return false;
    }
    if (alpha == T(0)) {
        return false;
    }
    const usize mnk = linalg_detail::saturating_mul(m, linalg_detail::saturating_mul(n, k));
    if (mnk < usize{1048576}) {
        return false;
    }
    const usize target_chunks = keel::min<usize>(usize{16}, (k + usize{511}) / usize{512});
    if (target_chunks < 2) {
        return false;
    }
    const usize work_units = linalg_detail::gemm_work_units<T>(m, n, k);
    const u32 nt = linalg_detail::effective_threads(work_units, usize{262144}, as<u32>(target_chunks));
    if (nt <= 1u) {
        return false;
    }
    const usize mn = m * n;
    const usize k_step = (k + target_chunks - 1) / target_chunks;
    const usize n_chk = (k + k_step - 1) / k_step;
    if (n_chk < 2) {
        return false;
    }
    ArenaTemp scratch = get_scratch(nullptr);
    MutArrayRef<T> partials = scratch.alloc_slice<T>(n_chk * mn, 64);
    if (partials.size() != n_chk * mn) {
        return false;
    }
    T* part_ptr = partials.data();
    usize used_nt = 1;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier& /*bar*/) noexcept {
        if (tid == 0u) {
            used_nt = as<usize>(actual_nt);
        }
        usize c0 = 0;
        usize c1 = 0;
        linalg_detail::split_range(n_chk, tid, actual_nt, c0, c1);
        for (usize ci = c0; ci < c1; ++ci) {
            const usize k_beg = ci * k_step;
            const usize k_len = keel::min<usize>(k_step, k - k_beg);
            const T* sub_a = (trans_a == MatrixTranspose::NoTrans) ? (a + k_beg * lda) : (a + k_beg);
            const T* sub_b = (trans_b == MatrixTranspose::NoTrans) ? (b + k_beg) : (b + k_beg * ldb);
            gemm<T>(trans_a, trans_b, m, n, k_len, alpha, sub_a, lda, sub_b, ldb, T(0), part_ptr + ci * mn, m);
        }
    });

    const bool beta_zero = (beta == T(0));
    const bool beta_one = (beta == T(1));
    for (usize j = 0; j < n; ++j) {
        T* c_col = c + j * ldc;
        const T* p0_col = part_ptr + j * m;
        if (beta_zero) {
            for (usize i = 0; i < m; ++i) c_col[i] = p0_col[i];
        } else if (beta_one) {
            for (usize i = 0; i < m; ++i) c_col[i] += p0_col[i];
        } else {
            for (usize i = 0; i < m; ++i) c_col[i] = beta * c_col[i] + p0_col[i];
        }
    }
    for (usize ci = 1; ci < n_chk; ++ci) {
        const T* pc_base = part_ptr + ci * mn;
        for (usize j = 0; j < n; ++j) {
            T* c_col = c + j * ldc;
            const T* pc_col = pc_base + j * m;
            for (usize i = 0; i < m; ++i) c_col[i] += pc_col[i];
        }
    }
    keel::linalg::linalg_detail::g_last_gemm_threads_used.store(used_nt);
    return true;
}

template <LinalgScalar T>
void gemm(
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (m == 0 || n == 0) {
        return;
    }

    if (try_gemm_k_split<T>(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
        return;
    }

    if constexpr (IsSame<T, f32>) {
        if (n == 1) {
            gemm_vec_n1_blas1(trans_a, trans_b, m, k, alpha, a, lda, b, ldb, beta, c);
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        HWY_DYNAMIC_DISPATCH(GemmFloatKernel)(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else if constexpr (IsSame<T, f64>) {
        if (n == 1) {
            const isize incx = (trans_b == MatrixTranspose::NoTrans) ? isize(1) : as<isize>(ldb);
            const usize a_rows = (trans_a == MatrixTranspose::NoTrans) ? m : k;
            const usize a_cols = (trans_a == MatrixTranspose::NoTrans) ? k : m;
            gemv(trans_a, a_rows, a_cols, alpha, a, lda, b, incx, beta, c, 1);
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        HWY_DYNAMIC_DISPATCH(GemmDoubleKernel)(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else if constexpr (IsSame<T, c32>) {
        if (n == 1) {
            gemm_vec_n1_blas1(trans_a, trans_b, m, k, alpha, a, lda, b, ldb, beta, c);
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        HWY_DYNAMIC_DISPATCH(GemmComplexFloatKernel)(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        if (n == 1) {
            const usize a_rows = (trans_a == MatrixTranspose::NoTrans) ? m : k;
            const usize a_cols = (trans_a == MatrixTranspose::NoTrans) ? k : m;
            if (trans_b == MatrixTranspose::NoTrans) {
                gemv(trans_a, a_rows, a_cols, alpha, a, lda, b, 1, beta, c, 1);
            } else if (trans_b == MatrixTranspose::Trans) {
                gemv(trans_a, a_rows, a_cols, alpha, a, lda, b, as<isize>(ldb), beta, c, 1);
            } else {
                ArenaTemp scratch = get_scratch(nullptr);
                auto x_buf = scratch.alloc_slice<c64>(k, 64);
                c64* x_ptr = x_buf.data();
                for (usize p = 0; p < k; ++p) {
                    x_ptr[p] = conj(b[p * ldb]);
                }
                gemv(trans_a, a_rows, a_cols, alpha, a, lda, x_ptr, 1, beta, c, 1);
            }
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        if (m > 4 && n <= 4 && trans_b == MatrixTranspose::NoTrans) {
            const usize a_rows = (trans_a == MatrixTranspose::NoTrans) ? m : k;
            const usize a_cols = (trans_a == MatrixTranspose::NoTrans) ? k : m;
            for (usize j = 0; j < n; ++j) {
                gemv(trans_a, a_rows, a_cols, alpha, a, lda, b + j * ldb, 1, beta, c + j * ldc, 1);
            }
            keel::linalg::linalg_detail::g_last_gemm_threads_used.store(1);
            return;
        }
        HWY_DYNAMIC_DISPATCH(GemmComplexDoubleKernel)(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void gemm(
    MatrixLayout layout,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        gemm(trans_b, trans_a, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc);
    }
}

template void gemm<f32>(MatrixTranspose, MatrixTranspose, usize, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void gemm<f64>(MatrixTranspose, MatrixTranspose, usize, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void gemm<c32>(MatrixTranspose, MatrixTranspose, usize, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void gemm<c64>(MatrixTranspose, MatrixTranspose, usize, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void gemm<f32>(MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void gemm<f64>(MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void gemm<c32>(MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void gemm<c64>(MatrixLayout, MatrixTranspose, MatrixTranspose, usize, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

} // namespace blas

} // namespace keel::linalg
#endif
