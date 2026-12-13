// Clang/GCC scalar fallback / FP contraction pragma safety handled per-kernel where needed.
#include "blas3_layout_inl.h"
#include "keel/arena.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg/blas1.h"
#include "keel/linalg/blas3.h"
#include "keel/math.h"
#include "linalg_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "symm_syrk_highway.cpp"
#include <hwy/foreach_target.h>

#include <hwy/cache_control.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();

namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#include "blas3_microkernels_inl.h"

template <typename T>
inline T ConjIf(T val, bool do_conj) noexcept {
    if constexpr (ComplexScalar<T>) {
        return do_conj ? keel::conj(val) : val;
    } else {
        keel::unused(do_conj);
        return val;
    }
}

template <typename T>
inline T SymmHermElem(const T* A, keel::usize lda, MatrixUplo uplo, keel::usize r, keel::usize c,
                      bool is_herm) noexcept {
    if (r == c) {
        if constexpr (ComplexScalar<T>) {
            if (is_herm) return T(A[r + r * lda].real(), RealOf<T>(0));
        }
        return A[r + r * lda];
    }
    const bool in_uplo = (uplo == MatrixUplo::Upper) ? (r < c) : (r > c);
    const T v = in_uplo ? A[r + c * lda] : A[c + r * lda];
    return in_uplo ? v : ConjIf(v, is_herm);
}

// ============================================================================
// GEMMT Kernels
// ============================================================================

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_INLINE void GemmtRunMicroTileReal(bool is_upper, R alpha, R* C, keel::usize ldc, keel::usize mr,
                                      keel::usize m0_off, keel::usize jc_off, keel::usize kc, R current_beta,
                                      keel::usize ir, keel::usize jr, keel::usize cur_mr, keel::usize cur_nr,
                                      const R* a_tile, const R* b_tile, R* tmp_c) noexcept {
    constexpr keel::usize nr = kNr;
    const keel::usize ci0 = m0_off + ir;
    const keel::usize ci1 = ci0 + cur_mr - 1;
    const keel::usize cj0 = jc_off + jr;
    const keel::usize cj1 = cj0 + cur_nr - 1;

    if (is_upper) {
        if (ci0 > cj1) return;
        if (ci1 <= cj0) {
            MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_tile, b_tile, current_beta, C + ci0 + cj0 * ldc,
                                         ldc);
            return;
        }
    } else {
        if (ci1 < cj0) return;
        if (ci0 >= cj1) {
            MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_tile, b_tile, current_beta, C + ci0 + cj0 * ldc,
                                         ldc);
            return;
        }
    }

    if (mr <= 64) {
        MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_tile, b_tile, R(0), tmp_c, mr);
        const hn::ScalableTag<R> d;
        const keel::usize lanes = hn::Lanes(d);
        for (keel::usize jj = 0; jj < cur_nr; ++jj) {
            const keel::usize gj = cj0 + jj;
            keel::usize ii_beg = 0;
            keel::usize ii_end = cur_mr;
            if (is_upper) {
                ii_end = (gj >= ci0) ? keel::min(cur_mr, gj - ci0 + 1) : 0;
            } else {
                ii_beg = (gj > ci0) ? keel::min(cur_mr, gj - ci0) : 0;
            }
            R* col_c = C + ci0 + gj * ldc;
            const R* src = tmp_c + jj * mr;
            keel::usize ii = ii_beg;
            if (current_beta == R(0)) {
                for (; ii + lanes <= ii_end; ii += lanes) {
                    hn::StoreU(hn::LoadU(d, src + ii), d, col_c + ii);
                }
                for (; ii < ii_end; ++ii) col_c[ii] = src[ii];
            } else if (current_beta == R(1)) {
                for (; ii + lanes <= ii_end; ii += lanes) {
                    hn::StoreU(hn::Add(hn::LoadU(d, col_c + ii), hn::LoadU(d, src + ii)), d, col_c + ii);
                }
                for (; ii < ii_end; ++ii) col_c[ii] += src[ii];
            } else {
                const auto v_beta = hn::Set(d, current_beta);
                for (; ii + lanes <= ii_end; ii += lanes) {
                    hn::StoreU(hn::MulAdd(hn::LoadU(d, col_c + ii), v_beta, hn::LoadU(d, src + ii)), d, col_c + ii);
                }
                for (; ii < ii_end; ++ii) {
                    col_c[ii] = current_beta * col_c[ii] + src[ii];
                }
            }
        }
    } else {
        for (keel::usize jj = 0; jj < cur_nr; ++jj) {
            const keel::usize gj = cj0 + jj;
            keel::usize ii_beg = is_upper ? 0 : ((gj > ci0) ? keel::min(cur_mr, gj - ci0) : 0);
            keel::usize ii_end = is_upper ? ((gj >= ci0) ? keel::min(cur_mr, gj - ci0 + 1) : 0) : cur_mr;
            const R* bp = b_tile + jj;
            for (keel::usize ii = ii_beg; ii < ii_end; ++ii) {
                R s = R(0);
                for (keel::usize p = 0; p < kc; ++p) s += a_tile[p * mr + ii] * bp[p * nr];
                R& dst = C[ci0 + ii + gj * ldc];
                dst = (current_beta == R(0)) ? (alpha * s) : (current_beta * dst + alpha * s);
            }
        }
    }
}

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void GemmtRealSingle(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n,
                                  keel::usize k, R alpha, const R* A, keel::usize lda, const R* B, keel::usize ldb,
                                  R beta, R* C, keel::usize ldc, keel::usize mr) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;
    const bool is_upper = (uplo == MatrixUplo::Upper);

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(n, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    DualPackBuffer<R> pack_buf;
    pack_buf.init(mc_alloc_pad * kc_alloc, kc_alloc * nc_alloc_pad);
    R* a_pack = pack_buf.a_pack;
    R* b_pack = pack_buf.b_pack;
    alignas(64) R tmp_c[64 * kNr];

    for (keel::usize jc = 0; jc < n; jc += nc_step) {
        const keel::usize nc = keel::min(nc_step, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_block) {
            const keel::usize kc = keel::min(kc_block, k - pc);
            const R current_beta = (pc == 0) ? beta : R(1);

            const R* b_sub = (transb == MatrixTranspose::NoTrans) ? (B + pc + jc * ldb) : (B + jc + pc * ldb);
            PackBReal(kc, nc, nr, transb, b_sub, ldb, b_pack);

            for (keel::usize ic = 0; ic < n; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, n - ic);
                if (is_upper && ic >= jc + nc) continue;
                if (!is_upper && ic + mc <= jc) continue;

                const R* a_sub = (transa == MatrixTranspose::NoTrans) ? (A + ic + pc * lda) : (A + pc + ic * lda);
                PackAReal<kMrVec>(mc, kc, transa, a_sub, lda, a_pack);

                const keel::usize jr_beg = is_upper ? ((ic > jc) ? (((ic - jc) / nr) * nr) : 0) : 0;
                const keel::usize jr_lim =
                    is_upper ? nc : ((ic + mc > jc) ? keel::min(nc, ic + mc - jc) : 0);
                for (keel::usize jr = jr_beg; jr < jr_lim; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + jr * kc;
                    const keel::usize ir_beg = is_upper ? 0 : ((jc + jr > ic) ? (((jc + jr - ic) / mr) * mr) : 0);
                    const keel::usize ir_lim =
                        is_upper ? ((jc + jr + cur_nr > ic) ? keel::min(mc, jc + jr + cur_nr - ic) : 0) : mc;
                    for (keel::usize ir = ir_beg; ir < ir_lim; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        GemmtRunMicroTileReal<kMrVec, kNr, R>(is_upper, alpha, C, ldc, mr, ic, jc, kc, current_beta,
                                                              ir, jr, cur_mr, cur_nr, a_pack + ir * kc, b_tile, tmp_c);
                    }
                }
            }
        }
    }
}

template <RealScalar R>
struct GemmtRealMtParams {
    bool is_upper;
    MatrixTranspose transa;
    MatrixTranspose transb;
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
    keel::usize n_slab_max;
    keel::usize nc_step;
    R* a_pack_slab;
    R* b_pack_slab;
};

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void GemmtRealMtWorker(const GemmtRealMtParams<R>& p, keel::u32 tid, keel::u32 nt,
                                    linalg_detail::TeamBarrier& bar) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    const keel::usize k_macro_m = (p.n >= 512) ? 8 : ((p.n >= 256) ? 4 : 2);
    const keel::usize macro_m = k_macro_m * p.mr;
    const keel::usize nt_sz = as<keel::usize>(nt);
    const keel::usize tid_sz = as<keel::usize>(tid);

    alignas(64) R tmp_c[64 * kNr];
    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const R current_beta = (pc == 0) ? p.beta : R(1);

        for (keel::usize m0 = 0; m0 < p.n; m0 += p.n_slab_max) {
            const keel::usize m_cur = keel::min(p.n_slab_max, p.n - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            keel::usize ir_t0 = 0;
            keel::usize ir_t1 = 0;
            linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
            if (ir_t0 < ir_t1) {
                const keel::usize ir_off = ir_t0 * p.mr;
                const keel::usize mc_pack = keel::min((ir_t1 - ir_t0) * p.mr, m_cur - ir_off);
                const R* a_sub = (p.transa == MatrixTranspose::NoTrans) ? (p.A + (m0 + ir_off) + pc * p.lda)
                                                                      : (p.A + pc + (m0 + ir_off) * p.lda);
                PackAReal<kMrVec>(mc_pack, kc, p.transa, a_sub, p.lda, p.a_pack_slab + ir_off * kc);
            }

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                if (p.is_upper && m0 >= jc + nc) continue;
                if (!p.is_upper && m0 + m_cur <= jc) continue;

                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;
                keel::usize jr_t0 = 0;
                keel::usize jr_t1 = 0;
                linalg_detail::split_range(n_cur_tiles, tid, nt, jr_t0, jr_t1);
                if (jr_t0 < jr_t1) {
                    const keel::usize jr_off = jr_t0 * nr;
                    const keel::usize nc_pack = keel::min((jr_t1 - jr_t0) * nr, nc - jr_off);
                    const R* b_sub = (p.transb == MatrixTranspose::NoTrans) ? (p.B + pc + (jc + jr_off) * p.ldb)
                                                                          : (p.B + (jc + jr_off) + pc * p.ldb);
                    PackBReal(kc, nc_pack, nr, p.transb, b_sub, p.ldb, p.b_pack_slab + jr_off * kc);
                }
                bar.wait(sense);

                const keel::usize macro_n = 2 * nr;
                const keel::usize mt_m = (m_cur + macro_m - 1) / macro_m;
                const keel::usize mt_n = (nc + macro_n - 1) / macro_n;

                if (mt_n >= 2 * nt_sz) {
                    const keel::usize mc_l2 = 8 * p.mr;
                    for (keel::usize ic = 0; ic < m_cur; ic += mc_l2) {
                        const keel::usize mc = keel::min(mc_l2, m_cur - ic);
                        for (keel::usize pair_base = 0; pair_base < mt_n; pair_base += 2 * nt_sz) {
                            for (keel::usize side_idx = 0; side_idx < 2; ++side_idx) {
                                const keel::usize nb =
                                    (side_idx == 0) ? (pair_base + tid_sz) : (pair_base + 2 * nt_sz - 1 - tid_sz);
                                if (nb >= mt_n) continue;
                                const keel::usize jr_base = nb * macro_n;
                                const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);
                                if (p.is_upper) {
                                    if (m0 + ic >= jc + jr_lim) continue;
                                } else {
                                    if (m0 + ic + mc <= jc + jr_base) continue;
                                }
                                for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                                    const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                                    const R* b_tile = p.b_pack_slab + jr * kc;
                                    for (keel::usize ir = ic; ir < ic + mc; ir += p.mr) {
                                        const keel::usize cur_mr = keel::min(p.mr, ic + mc - ir);
                                        GemmtRunMicroTileReal<kMrVec, kNr, R>(
                                            p.is_upper, p.alpha, p.C, p.ldc, p.mr, m0, jc, kc, current_beta, ir, jr,
                                            cur_mr, cur_nr, p.a_pack_slab + ir * kc, b_tile, tmp_c);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    keel::usize running_idx = 0;
                    for (keel::usize nb = 0; nb < mt_n; ++nb) {
                        const keel::usize jr_base = nb * macro_n;
                        const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);
                        keel::usize mb_beg = 0;
                        keel::usize mb_end = mt_m;
                        if (p.is_upper) {
                            if (m0 >= jc + jr_lim) continue;
                            mb_end = keel::min(mt_m, (jc + jr_lim - m0 + macro_m - 1) / macro_m);
                        } else {
                            if (m0 + m_cur <= jc + jr_base) continue;
                            if (jc + jr_base >= m0 + macro_m) {
                                mb_beg = (jc + jr_base - m0) / macro_m;
                            }
                        }
                        if (mb_beg >= mb_end) continue;
                        const keel::usize count_mb = mb_end - mb_beg;
                        const keel::usize rem = running_idx % nt_sz;
                        const keel::usize first_off = (tid_sz >= rem) ? (tid_sz - rem) : (tid_sz + nt_sz - rem);
                        running_idx += count_mb;

                        for (keel::usize off = first_off; off < count_mb; off += nt_sz) {
                            const keel::usize mb = mb_beg + off;
                            const keel::usize ir_base = mb * macro_m;
                            const keel::usize ir_lim = keel::min(ir_base + macro_m, m_cur);
                            for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                                const R* b_tile = p.b_pack_slab + jr * kc;
                                for (keel::usize ir = ir_base; ir < ir_lim; ir += p.mr) {
                                    const keel::usize cur_mr = keel::min(p.mr, ir_lim - ir);
                                    GemmtRunMicroTileReal<kMrVec, kNr, R>(p.is_upper, p.alpha, p.C, p.ldc, p.mr, m0, jc,
                                                                          kc, current_beta, ir, jr, cur_mr, cur_nr,
                                                                          p.a_pack_slab + ir * kc, b_tile, tmp_c);
                                }
                            }
                        }
                    }
                }

                bar.wait(sense);
            }
        }
    }
}

template <RealScalar R>
void GemmtRealKernel(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n, keel::usize k,
                     R alpha, const R* A, keel::usize lda, const R* B, keel::usize ldb, R beta, R* C,
                     keel::usize ldc) noexcept {
    if (n == 0) return;
    if (k == 0 || alpha == R(0)) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C, ldc, false);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrVec = Blas3TileConfig::kRealMrVec;
    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
    const keel::usize mr = kMrVec * N;
    constexpr keel::usize nr = kNr;

    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const keel::usize tri_work = linalg_detail::gemm_work_units<R>(n, n, k) / 2;
    const keel::usize min_tri_work = (n >= 96) ? 1600000 : 2400000;
    const keel::usize tri_per_thread = (n >= 96) ? 550000 : 750000;
    const keel::u32 nt_req =
        (n > 64 && tri_work >= min_tri_work) ? linalg_detail::effective_threads(tri_work, tri_per_thread) : 1u;

    if (nt_req <= 1u) {
        GemmtRealSingle<kMrVec, kNr, R>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
        return;
    }

    constexpr keel::usize base_slab = (sizeof(R) == 4) ? 4096 : 2048;
    const keel::usize n_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(n, n_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc_alloc * nc_alloc_pad, 64);

    const GemmtRealMtParams<R> params{
        uplo == MatrixUplo::Upper, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr, n_slab_max, nc_step,
        a_pack_slice.data(), b_pack_slice.data(),
    };

    linalg_detail::parallel_team(nt_req, [&](keel::u32 tid, keel::u32 nt, linalg_detail::TeamBarrier& bar) noexcept {
        GemmtRealMtWorker<kMrVec, kNr, R>(params, tid, nt, bar);
    });
}

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_INLINE void GemmtRunMicroTileComplex(bool is_upper, C alpha, C* C_mat, keel::usize ldc, keel::usize mr,
                                         keel::usize m0_off, keel::usize jc_off, keel::usize kc, C current_beta,
                                         bool cur_b_zero, bool cur_b_one, keel::usize ir, keel::usize jr,
                                         keel::usize cur_mr, keel::usize cur_nr, const RealOf<C>* a_tile,
                                         const RealOf<C>* b_tile, C* tmp_c) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    const C zero_c(R(0), R(0));
    const keel::usize ci0 = m0_off + ir;
    const keel::usize ci1 = ci0 + cur_mr - 1;
    const keel::usize cj0 = jc_off + jr;
    const keel::usize cj1 = cj0 + cur_nr - 1;

    if (is_upper) {
        if (ci0 > cj1) return;
        if (ci1 <= cj0) {
            MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha, a_tile, b_tile, &current_beta,
                                                           C_mat + ci0 + cj0 * ldc, ldc);
            return;
        }
    } else {
        if (ci1 < cj0) return;
        if (ci0 >= cj1) {
            MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha, a_tile, b_tile, &current_beta,
                                                           C_mat + ci0 + cj0 * ldc, ldc);
            return;
        }
    }

    if (mr >= 1 && mr <= 64) {
        MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha, a_tile, b_tile, &zero_c, tmp_c, mr);
        for (keel::usize jj = 0; jj < cur_nr; ++jj) {
            const keel::usize gj = cj0 + jj;
            keel::usize ii_beg = 0;
            keel::usize ii_end = cur_mr;
            if (is_upper) {
                ii_end = (gj >= ci0) ? keel::min(cur_mr, gj - ci0 + 1) : 0;
            } else {
                ii_beg = (gj > ci0) ? keel::min(cur_mr, gj - ci0) : 0;
            }
            C* col_c = C_mat + ci0 + gj * ldc;
            const C* src = tmp_c + jj * mr;
            if (cur_b_zero) {
                for (keel::usize ii = ii_beg; ii < ii_end; ++ii) col_c[ii] = src[ii];
            } else if (cur_b_one) {
                for (keel::usize ii = ii_beg; ii < ii_end; ++ii) col_c[ii] += src[ii];
            } else {
                for (keel::usize ii = ii_beg; ii < ii_end; ++ii) {
                    col_c[ii] = current_beta * col_c[ii] + src[ii];
                }
            }
        }
    } else {
        const keel::usize a_str = 2 * mr;
        const keel::usize b_str = 2 * nr;
        for (keel::usize jj = 0; jj < cur_nr; ++jj) {
            const keel::usize gj = cj0 + jj;
            keel::usize ii_beg = is_upper ? 0 : ((gj > ci0) ? keel::min(cur_mr, gj - ci0) : 0);
            keel::usize ii_end = is_upper ? ((gj >= ci0) ? keel::min(cur_mr, gj - ci0 + 1) : 0) : cur_mr;
            const R* b_col = b_tile + 2 * jj;
            for (keel::usize ii = ii_beg; ii < ii_end; ++ii) {
                R sr = R(0);
                R si = R(0);
                for (keel::usize p = 0; p < kc; ++p) {
                    const R ar = a_tile[p * a_str + 2 * ii + 0];
                    const R ai = a_tile[p * a_str + 2 * ii + 1];
                    const R br = b_col[p * b_str + 0];
                    const R bi = b_col[p * b_str + 1];
                    sr += ar * br - ai * bi;
                    si += ar * bi + ai * br;
                }
                const C prod = alpha * C(sr, si);
                C& dst = C_mat[ci0 + ii + gj * ldc];
                dst = cur_b_zero ? prod : (current_beta * dst + prod);
            }
        }
    }
}

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_NOINLINE void GemmtComplexSingle(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n,
                                     keel::usize k, C alpha, const C* A, keel::usize lda, const C* B, keel::usize ldb,
                                     C beta, C* C_mat, keel::usize ldc, keel::usize mr) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;
    const bool is_upper = (uplo == MatrixUplo::Upper);

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(n, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    DualPackBuffer<R> pack_buf;
    pack_buf.init(2 * mc_alloc_pad * kc_alloc, 2 * kc_alloc * nc_alloc_pad);
    R* a_pack = pack_buf.a_pack;
    R* b_pack = pack_buf.b_pack;
    alignas(64) C tmp_c[64 * kNr];

    for (keel::usize jc = 0; jc < n; jc += nc_step) {
        const keel::usize nc = keel::min(nc_step, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_block) {
            const keel::usize kc = keel::min(kc_block, k - pc);
            const C current_beta = (pc == 0) ? beta : C(R(1), R(0));
            const bool cur_b_zero = (current_beta.real() == R(0) && current_beta.imag() == R(0));
            const bool cur_b_one = (current_beta.real() == R(1) && current_beta.imag() == R(0));

            const C* b_sub = (transb == MatrixTranspose::NoTrans) ? (B + pc + jc * ldb) : (B + jc + pc * ldb);
            PackBComplex(kc, nc, nr, transb, b_sub, ldb, b_pack);

            for (keel::usize ic = 0; ic < n; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, n - ic);
                if (is_upper && ic >= jc + nc) continue;
                if (!is_upper && ic + mc <= jc) continue;

                const C* a_sub = (transa == MatrixTranspose::NoTrans) ? (A + ic + pc * lda) : (A + pc + ic * lda);
                PackAComplexInterleaved<kMrRealVec>(mc, kc, transa, a_sub, lda, a_pack);

                const keel::usize jr_beg = is_upper ? ((ic > jc) ? (((ic - jc) / nr) * nr) : 0) : 0;
                const keel::usize jr_lim =
                    is_upper ? nc : ((ic + mc > jc) ? keel::min(nc, ic + mc - jc) : 0);
                for (keel::usize jr = jr_beg; jr < jr_lim; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + 2 * jr * kc;
                    const keel::usize ir_beg = is_upper ? 0 : ((jc + jr > ic) ? (((jc + jr - ic) / mr) * mr) : 0);
                    const keel::usize ir_lim =
                        is_upper ? ((jc + jr + cur_nr > ic) ? keel::min(mc, jc + jr + cur_nr - ic) : 0) : mc;
                    for (keel::usize ir = ir_beg; ir < ir_lim; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        GemmtRunMicroTileComplex<kMrRealVec, kNr, C>(is_upper, alpha, C_mat, ldc, mr, ic, jc, kc,
                                                                     current_beta, cur_b_zero, cur_b_one, ir, jr,
                                                                     cur_mr, cur_nr, a_pack + 2 * ir * kc, b_tile,
                                                                     tmp_c);
                    }
                }
            }
        }
    }
}

template <ComplexScalar C>
struct GemmtComplexMtParams {
    using R = RealOf<C>;
    bool is_upper;
    MatrixTranspose transa;
    MatrixTranspose transb;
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
    keel::usize n_slab_max;
    keel::usize nc_step;
    R* a_pack_slab;
    R* b_pack_slab;
};

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_NOINLINE void GemmtComplexMtWorker(const GemmtComplexMtParams<C>& p, keel::u32 tid, keel::u32 nt,
                                       linalg_detail::TeamBarrier& bar) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    const keel::usize k_macro_m = (p.n >= 512) ? 8 : ((p.n >= 256) ? 4 : 2);
    const keel::usize macro_m = k_macro_m * p.mr;
    const keel::usize nt_sz = as<keel::usize>(nt);
    const keel::usize tid_sz = as<keel::usize>(tid);

    alignas(64) C tmp_c[64 * kNr];
    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const C current_beta = (pc == 0) ? p.beta : C(R(1), R(0));
        const bool cur_b_zero = (current_beta.real() == R(0) && current_beta.imag() == R(0));
        const bool cur_b_one = (current_beta.real() == R(1) && current_beta.imag() == R(0));

        for (keel::usize m0 = 0; m0 < p.n; m0 += p.n_slab_max) {
            const keel::usize m_cur = keel::min(p.n_slab_max, p.n - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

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

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                if (p.is_upper && m0 >= jc + nc) continue;
                if (!p.is_upper && m0 + m_cur <= jc) continue;

                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;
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
                bar.wait(sense);

                const keel::usize macro_n = 2 * nr;
                const keel::usize mt_m = (m_cur + macro_m - 1) / macro_m;
                const keel::usize mt_n = (nc + macro_n - 1) / macro_n;

                if (mt_n >= 2 * nt_sz) {
                    const keel::usize mc_l2 = 8 * p.mr;
                    for (keel::usize ic = 0; ic < m_cur; ic += mc_l2) {
                        const keel::usize mc = keel::min(mc_l2, m_cur - ic);
                        for (keel::usize pair_base = 0; pair_base < mt_n; pair_base += 2 * nt_sz) {
                            for (keel::usize side_idx = 0; side_idx < 2; ++side_idx) {
                                const keel::usize nb =
                                    (side_idx == 0) ? (pair_base + tid_sz) : (pair_base + 2 * nt_sz - 1 - tid_sz);
                                if (nb >= mt_n) continue;
                                const keel::usize jr_base = nb * macro_n;
                                const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);
                                if (p.is_upper) {
                                    if (m0 + ic >= jc + jr_lim) continue;
                                } else {
                                    if (m0 + ic + mc <= jc + jr_base) continue;
                                }
                                for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                                    const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                                    const R* b_tile = p.b_pack_slab + 2 * jr * kc;
                                    for (keel::usize ir = ic; ir < ic + mc; ir += p.mr) {
                                        const keel::usize cur_mr = keel::min(p.mr, ic + mc - ir);
                                        GemmtRunMicroTileComplex<kMrRealVec, kNr, C>(
                                            p.is_upper, p.alpha, p.C_mat, p.ldc, p.mr, m0, jc, kc, current_beta,
                                            cur_b_zero, cur_b_one, ir, jr, cur_mr, cur_nr, p.a_pack_slab + 2 * ir * kc,
                                            b_tile, tmp_c);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    keel::usize running_idx = 0;
                    for (keel::usize nb = 0; nb < mt_n; ++nb) {
                        const keel::usize jr_base = nb * macro_n;
                        const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);
                        keel::usize mb_beg = 0;
                        keel::usize mb_end = mt_m;
                        if (p.is_upper) {
                            if (m0 >= jc + jr_lim) continue;
                            mb_end = keel::min(mt_m, (jc + jr_lim - m0 + macro_m - 1) / macro_m);
                        } else {
                            if (m0 + m_cur <= jc + jr_base) continue;
                            if (jc + jr_base >= m0 + macro_m) {
                                mb_beg = (jc + jr_base - m0) / macro_m;
                            }
                        }
                        if (mb_beg >= mb_end) continue;
                        const keel::usize count_mb = mb_end - mb_beg;
                        const keel::usize rem = running_idx % nt_sz;
                        const keel::usize first_off = (tid_sz >= rem) ? (tid_sz - rem) : (tid_sz + nt_sz - rem);
                        running_idx += count_mb;

                        for (keel::usize off = first_off; off < count_mb; off += nt_sz) {
                            const keel::usize mb = mb_beg + off;
                            const keel::usize ir_base = mb * macro_m;
                            const keel::usize ir_lim = keel::min(ir_base + macro_m, m_cur);
                            for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                                const R* b_tile = p.b_pack_slab + 2 * jr * kc;
                                for (keel::usize ir = ir_base; ir < ir_lim; ir += p.mr) {
                                    const keel::usize cur_mr = keel::min(p.mr, ir_lim - ir);
                                    GemmtRunMicroTileComplex<kMrRealVec, kNr, C>(
                                        p.is_upper, p.alpha, p.C_mat, p.ldc, p.mr, m0, jc, kc, current_beta, cur_b_zero,
                                        cur_b_one, ir, jr, cur_mr, cur_nr, p.a_pack_slab + 2 * ir * kc, b_tile, tmp_c);
                                }
                            }
                        }
                    }
                }

                bar.wait(sense);
            }
        }
    }
}

template <ComplexScalar C>
void GemmtComplexKernel(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n, keel::usize k,
                        C alpha, const C* A, keel::usize lda, const C* B, keel::usize ldb, C beta, C* C_mat,
                        keel::usize ldc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;
    if (k == 0 || alpha == C(R(0), R(0))) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C_mat, ldc, false);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = (kMrRealVec * N) / 2;
    constexpr keel::usize nr = kNr;

    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize tri_work = linalg_detail::gemm_work_units<C>(n, n, k) / 2;
    const keel::usize min_tri_work = (n >= 96) ? 1600000 : 2400000;
    const keel::usize tri_per_thread = (n >= 96) ? 550000 : 750000;
    const keel::u32 nt_req =
        (n > 64 && tri_work >= min_tri_work) ? linalg_detail::effective_threads(tri_work, tri_per_thread) : 1u;

    if (nt_req <= 1u) {
        GemmtComplexSingle<kMrRealVec, kNr, C>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc,
                                               mr);
        return;
    }

    constexpr keel::usize base_slab = (sizeof(C) == 8) ? 2048 : 1024;
    const keel::usize n_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(n, n_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(2 * m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(2 * kc_alloc * nc_alloc_pad, 64);

    const GemmtComplexMtParams<C> params{
        uplo == MatrixUplo::Upper, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc, mr, n_slab_max,
        nc_step, a_pack_slice.data(), b_pack_slice.data(),
    };

    linalg_detail::parallel_team(nt_req, [&](keel::u32 tid, keel::u32 nt, linalg_detail::TeamBarrier& bar) noexcept {
        GemmtComplexMtWorker<kMrRealVec, kNr, C>(params, tid, nt, bar);
    });
}

// ============================================================================
// Fused SYR2K / HER2K 1T Kernels (single C update pass over 2*kc depth)
// ============================================================================

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void Syr2kRealSingle(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, R alpha,
                                  const R* A, keel::usize lda, const R* B, keel::usize ldb, R beta, R* C,
                                  keel::usize ldc, keel::usize mr) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_half = GemmBlocking<R>::kKc / 2;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
    const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

    const keel::usize kc2_alloc = 2 * keel::min(k, kc_half);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(n, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    DualPackBuffer<R> pack_buf;
    pack_buf.init(mc_alloc_pad * kc2_alloc, kc2_alloc * nc_alloc_pad);
    R* a_pack = pack_buf.a_pack;
    R* b_pack = pack_buf.b_pack;
    alignas(64) R tmp_c[64 * kNr];

    for (keel::usize jc = 0; jc < n; jc += nc_step) {
        const keel::usize nc = keel::min(nc_step, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_half) {
            const keel::usize kc = keel::min(kc_half, k - pc);
            const keel::usize k2 = 2 * kc;
            const R current_beta = (pc == 0) ? beta : R(1);

            const R* b_rhs = (rhs_tr == MatrixTranspose::NoTrans) ? (B + pc + jc * ldb) : (B + jc + pc * ldb);
            const R* a_rhs = (rhs_tr == MatrixTranspose::NoTrans) ? (A + pc + jc * lda) : (A + jc + pc * lda);
            PackBRealStrided(kc, nc, nr, k2, rhs_tr, b_rhs, ldb, b_pack);
            PackBRealStrided(kc, nc, nr, k2, rhs_tr, a_rhs, lda, b_pack + kc * nr);

            for (keel::usize ic = 0; ic < n; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, n - ic);
                if (is_upper && ic >= jc + nc) continue;
                if (!is_upper && ic + mc <= jc) continue;

                for (keel::usize ir = 0; ir < mc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                    R* dst_ir = a_pack + ir * k2;
                    const R* a_sub = (lhs_tr == MatrixTranspose::NoTrans) ? (A + (ic + ir) + pc * lda)
                                                                          : (A + pc + (ic + ir) * lda);
                    const R* b_sub = (lhs_tr == MatrixTranspose::NoTrans) ? (B + (ic + ir) + pc * ldb)
                                                                          : (B + pc + (ic + ir) * ldb);
                    PackAReal<kMrVec>(cur_mr, kc, lhs_tr, a_sub, lda, dst_ir);
                    PackAReal<kMrVec>(cur_mr, kc, lhs_tr, b_sub, ldb, dst_ir + kc * mr);
                }

                const keel::usize jr_beg = is_upper ? ((ic > jc) ? (((ic - jc) / nr) * nr) : 0) : 0;
                const keel::usize jr_lim =
                    is_upper ? nc : ((ic + mc > jc) ? keel::min(nc, ic + mc - jc) : 0);
                for (keel::usize jr = jr_beg; jr < jr_lim; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + jr * k2;
                    const keel::usize ir_beg = is_upper ? 0 : ((jc + jr > ic) ? (((jc + jr - ic) / mr) * mr) : 0);
                    const keel::usize ir_lim =
                        is_upper ? ((jc + jr + cur_nr > ic) ? keel::min(mc, jc + jr + cur_nr - ic) : 0) : mc;
                    for (keel::usize ir = ir_beg; ir < ir_lim; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        GemmtRunMicroTileReal<kMrVec, kNr, R>(is_upper, alpha, C, ldc, mr, ic, jc, k2, current_beta,
                                                              ir, jr, cur_mr, cur_nr, a_pack + ir * k2, b_tile, tmp_c);
                    }
                }
            }
        }
    }
}

template <RealScalar R>
void Syr2kRealKernel(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, R alpha, const R* A,
                     keel::usize lda, const R* B, keel::usize ldb, R beta, R* C, keel::usize ldc) noexcept {
    if (n == 0) return;
    if (k == 0 || alpha == R(0)) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C, ldc, false);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrVec = Blas3TileConfig::kRealMrVec;
    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
    const keel::usize mr = kMrVec * N;
    Syr2kRealSingle<kMrVec, kNr, R>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
}

template <ComplexScalar C>
HWY_INLINE void ScalePackedComplexRange(RealOf<C>* ptr, keel::usize complex_count, C scale) noexcept {
    using R = RealOf<C>;
    const R sr = scale.real();
    const R si = scale.imag();
    for (keel::usize i = 0; i < complex_count; ++i) {
        const R xr = ptr[2 * i + 0];
        const R xi = ptr[2 * i + 1];
        ptr[2 * i + 0] = xr * sr - xi * si;
        ptr[2 * i + 1] = xr * si + xi * sr;
    }
}

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C, bool kIsHerm>
HWY_NOINLINE void Syr2kHer2kComplexSingle(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, C alpha,
                                          const C* A, keel::usize lda, const C* B, keel::usize ldb, C beta, C* C_mat,
                                          keel::usize ldc, keel::usize mr) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_half = GemmBlocking<C>::kKc / 2;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const MatrixTranspose opp_tr = kIsHerm ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : opp_tr;
    const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? opp_tr : MatrixTranspose::NoTrans;

    const bool split_alpha = kIsHerm && (alpha.imag() != R(0));
    const C eff_alpha = split_alpha ? C(R(1), R(0)) : alpha;
    const C alpha_conj = keel::conj(alpha);

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

    const keel::usize kc2_alloc = 2 * keel::min(k, kc_half);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(n, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    DualPackBuffer<R> pack_buf;
    pack_buf.init(2 * mc_alloc_pad * kc2_alloc, 2 * kc2_alloc * nc_alloc_pad);
    R* a_pack = pack_buf.a_pack;
    R* b_pack = pack_buf.b_pack;
    alignas(64) C tmp_c[64 * kNr];

    for (keel::usize jc = 0; jc < n; jc += nc_step) {
        const keel::usize nc = keel::min(nc_step, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_half) {
            const keel::usize kc = keel::min(kc_half, k - pc);
            const keel::usize k2 = 2 * kc;
            const C current_beta = (pc == 0) ? beta : C(R(1), R(0));
            const bool cur_b_zero = (current_beta.real() == R(0) && current_beta.imag() == R(0));
            const bool cur_b_one = (current_beta.real() == R(1) && current_beta.imag() == R(0));

            const C* b_rhs = (rhs_tr == MatrixTranspose::NoTrans) ? (B + pc + jc * ldb) : (B + jc + pc * ldb);
            const C* a_rhs = (rhs_tr == MatrixTranspose::NoTrans) ? (A + pc + jc * lda) : (A + jc + pc * lda);
            PackBComplexStrided(kc, nc, nr, k2, rhs_tr, b_rhs, ldb, b_pack);
            PackBComplexStrided(kc, nc, nr, k2, rhs_tr, a_rhs, lda, b_pack + 2 * kc * nr);

            for (keel::usize ic = 0; ic < n; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, n - ic);
                if (is_upper && ic >= jc + nc) continue;
                if (!is_upper && ic + mc <= jc) continue;

                for (keel::usize ir = 0; ir < mc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                    R* dst_ir = a_pack + 2 * ir * k2;
                    const C* a_sub = (lhs_tr == MatrixTranspose::NoTrans) ? (A + (ic + ir) + pc * lda)
                                                                          : (A + pc + (ic + ir) * lda);
                    const C* b_sub = (lhs_tr == MatrixTranspose::NoTrans) ? (B + (ic + ir) + pc * ldb)
                                                                          : (B + pc + (ic + ir) * ldb);
                    PackAComplexInterleaved<kMrRealVec>(cur_mr, kc, lhs_tr, a_sub, lda, dst_ir);
                    PackAComplexInterleaved<kMrRealVec>(cur_mr, kc, lhs_tr, b_sub, ldb, dst_ir + 2 * kc * mr);
                    if (split_alpha) {
                        ScalePackedComplexRange(dst_ir, kc * mr, alpha);
                        ScalePackedComplexRange(dst_ir + 2 * kc * mr, kc * mr, alpha_conj);
                    }
                }

                const keel::usize jr_beg = is_upper ? ((ic > jc) ? (((ic - jc) / nr) * nr) : 0) : 0;
                const keel::usize jr_lim =
                    is_upper ? nc : ((ic + mc > jc) ? keel::min(nc, ic + mc - jc) : 0);
                for (keel::usize jr = jr_beg; jr < jr_lim; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + 2 * jr * k2;
                    const keel::usize ir_beg = is_upper ? 0 : ((jc + jr > ic) ? (((jc + jr - ic) / mr) * mr) : 0);
                    const keel::usize ir_lim =
                        is_upper ? ((jc + jr + cur_nr > ic) ? keel::min(mc, jc + jr + cur_nr - ic) : 0) : mc;
                    for (keel::usize ir = ir_beg; ir < ir_lim; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        GemmtRunMicroTileComplex<kMrRealVec, kNr, C>(is_upper, eff_alpha, C_mat, ldc, mr, ic, jc, k2,
                                                                     current_beta, cur_b_zero, cur_b_one, ir, jr,
                                                                     cur_mr, cur_nr, a_pack + 2 * ir * k2, b_tile,
                                                                     tmp_c);
                    }
                }
            }
        }
    }
}

template <ComplexScalar C>
struct Syr2kComplexMtParams {
    using R = RealOf<C>;
    bool is_upper;
    bool split_alpha;
    MatrixTranspose lhs_tr;
    MatrixTranspose rhs_tr;
    keel::usize n;
    keel::usize k;
    C eff_alpha;
    C alpha;
    C alpha_conj;
    const C* A;
    keel::usize lda;
    const C* B;
    keel::usize ldb;
    C beta;
    C* C_mat;
    keel::usize ldc;
    keel::usize mr;
    keel::usize n_slab_max;
    keel::usize nc_step;
    R* a_pack_slab;
    R* b_pack_slab;
};

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_NOINLINE void Syr2kHer2kComplexMtWorker(const Syr2kComplexMtParams<C>& p, keel::u32 tid, keel::u32 nt,
                                            linalg_detail::TeamBarrier& bar) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_half = GemmBlocking<C>::kKc / 2;
    const keel::usize k_macro_m = (p.n >= 512) ? 8 : ((p.n >= 256) ? 4 : 2);
    const keel::usize macro_m = k_macro_m * p.mr;
    const keel::usize nt_sz = as<keel::usize>(nt);
    const keel::usize tid_sz = as<keel::usize>(tid);

    alignas(64) C tmp_c[64 * kNr];
    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_half) {
        const keel::usize kc = keel::min(kc_half, p.k - pc);
        const keel::usize k2 = 2 * kc;
        const C current_beta = (pc == 0) ? p.beta : C(R(1), R(0));
        const bool cur_b_zero = (current_beta.real() == R(0) && current_beta.imag() == R(0));
        const bool cur_b_one = (current_beta.real() == R(1) && current_beta.imag() == R(0));

        for (keel::usize m0 = 0; m0 < p.n; m0 += p.n_slab_max) {
            const keel::usize m_cur = keel::min(p.n_slab_max, p.n - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            keel::usize ir_t0 = 0;
            keel::usize ir_t1 = 0;
            linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
            for (keel::usize t = ir_t0; t < ir_t1; ++t) {
                const keel::usize ir = t * p.mr;
                const keel::usize cur_mr = keel::min(p.mr, m_cur - ir);
                R* dst_ir = p.a_pack_slab + 2 * ir * k2;
                const C* a_sub = (p.lhs_tr == MatrixTranspose::NoTrans) ? (p.A + (m0 + ir) + pc * p.lda)
                                                                        : (p.A + pc + (m0 + ir) * p.lda);
                const C* b_sub = (p.lhs_tr == MatrixTranspose::NoTrans) ? (p.B + (m0 + ir) + pc * p.ldb)
                                                                        : (p.B + pc + (m0 + ir) * p.ldb);
                PackAComplexInterleaved<kMrRealVec>(cur_mr, kc, p.lhs_tr, a_sub, p.lda, dst_ir);
                PackAComplexInterleaved<kMrRealVec>(cur_mr, kc, p.lhs_tr, b_sub, p.ldb, dst_ir + 2 * kc * p.mr);
                if (p.split_alpha) {
                    ScalePackedComplexRange(dst_ir, kc * p.mr, p.alpha);
                    ScalePackedComplexRange(dst_ir + 2 * kc * p.mr, kc * p.mr, p.alpha_conj);
                }
            }

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                if (p.is_upper && m0 >= jc + nc) continue;
                if (!p.is_upper && m0 + m_cur <= jc) continue;

                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;
                keel::usize jr_t0 = 0;
                keel::usize jr_t1 = 0;
                linalg_detail::split_range(n_cur_tiles, tid, nt, jr_t0, jr_t1);
                if (jr_t0 < jr_t1) {
                    const keel::usize jr_off = jr_t0 * nr;
                    const keel::usize nc_pack = keel::min((jr_t1 - jr_t0) * nr, nc - jr_off);
                    const C* b_rhs = (p.rhs_tr == MatrixTranspose::NoTrans) ? (p.B + pc + (jc + jr_off) * p.ldb)
                                                                            : (p.B + (jc + jr_off) + pc * p.ldb);
                    const C* a_rhs = (p.rhs_tr == MatrixTranspose::NoTrans) ? (p.A + pc + (jc + jr_off) * p.lda)
                                                                            : (p.A + (jc + jr_off) + pc * p.lda);
                    R* dst_jr = p.b_pack_slab + 2 * jr_off * k2;
                    PackBComplexStrided(kc, nc_pack, nr, k2, p.rhs_tr, b_rhs, p.ldb, dst_jr);
                    PackBComplexStrided(kc, nc_pack, nr, k2, p.rhs_tr, a_rhs, p.lda, dst_jr + 2 * kc * nr);
                }
                bar.wait(sense);

                const keel::usize macro_n = 2 * nr;
                const keel::usize mt_m = (m_cur + macro_m - 1) / macro_m;
                const keel::usize mt_n = (nc + macro_n - 1) / macro_n;

                if (mt_n >= 2 * nt_sz) {
                    const keel::usize mc_l2 = 8 * p.mr;
                    for (keel::usize ic = 0; ic < m_cur; ic += mc_l2) {
                        const keel::usize mc = keel::min(mc_l2, m_cur - ic);
                        for (keel::usize pair_base = 0; pair_base < mt_n; pair_base += 2 * nt_sz) {
                            for (keel::usize side_idx = 0; side_idx < 2; ++side_idx) {
                                const keel::usize nb =
                                    (side_idx == 0) ? (pair_base + tid_sz) : (pair_base + 2 * nt_sz - 1 - tid_sz);
                                if (nb >= mt_n) continue;
                                const keel::usize jr_base = nb * macro_n;
                                const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);
                                if (p.is_upper) {
                                    if (m0 + ic >= jc + jr_lim) continue;
                                } else {
                                    if (m0 + ic + mc <= jc + jr_base) continue;
                                }
                                for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                                    const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                                    const R* b_tile = p.b_pack_slab + 2 * jr * k2;
                                    for (keel::usize ir = ic; ir < ic + mc; ir += p.mr) {
                                        const keel::usize cur_mr = keel::min(p.mr, ic + mc - ir);
                                        GemmtRunMicroTileComplex<kMrRealVec, kNr, C>(
                                            p.is_upper, p.eff_alpha, p.C_mat, p.ldc, p.mr, m0, jc, k2, current_beta,
                                            cur_b_zero, cur_b_one, ir, jr, cur_mr, cur_nr,
                                            p.a_pack_slab + 2 * ir * k2, b_tile, tmp_c);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    keel::usize running_idx = 0;
                    for (keel::usize nb = 0; nb < mt_n; ++nb) {
                        const keel::usize jr_base = nb * macro_n;
                        const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);
                        keel::usize mb_beg = 0;
                        keel::usize mb_end = mt_m;
                        if (p.is_upper) {
                            if (m0 >= jc + jr_lim) continue;
                            mb_end = keel::min(mt_m, (jc + jr_lim - m0 + macro_m - 1) / macro_m);
                        } else {
                            if (m0 + m_cur <= jc + jr_base) continue;
                            if (jc + jr_base >= m0 + macro_m) {
                                mb_beg = (jc + jr_base - m0) / macro_m;
                            }
                        }
                        if (mb_beg >= mb_end) continue;
                        const keel::usize count_mb = mb_end - mb_beg;
                        const keel::usize rem = running_idx % nt_sz;
                        const keel::usize first_off = (tid_sz >= rem) ? (tid_sz - rem) : (tid_sz + nt_sz - rem);
                        running_idx += count_mb;

                        for (keel::usize off = first_off; off < count_mb; off += nt_sz) {
                            const keel::usize mb = mb_beg + off;
                            const keel::usize ir_base = mb * macro_m;
                            const keel::usize ir_lim = keel::min(ir_base + macro_m, m_cur);
                            for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                                const R* b_tile = p.b_pack_slab + 2 * jr * k2;
                                for (keel::usize ir = ir_base; ir < ir_lim; ir += p.mr) {
                                    const keel::usize cur_mr = keel::min(p.mr, ir_lim - ir);
                                    GemmtRunMicroTileComplex<kMrRealVec, kNr, C>(
                                        p.is_upper, p.eff_alpha, p.C_mat, p.ldc, p.mr, m0, jc, k2, current_beta,
                                        cur_b_zero, cur_b_one, ir, jr, cur_mr, cur_nr, p.a_pack_slab + 2 * ir * k2,
                                        b_tile, tmp_c);
                                }
                            }
                        }
                    }
                }

                bar.wait(sense);
            }
        }
    }
}

template <ComplexScalar C, bool kIsHerm>
void Syr2kHer2kComplexKernel(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, C alpha, const C* A,
                             keel::usize lda, const C* B, keel::usize ldb, C beta, C* C_mat, keel::usize ldc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;
    if (k == 0 || alpha == C(R(0), R(0))) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C_mat, ldc, kIsHerm);
        return;
    }
    if constexpr (kIsHerm) {
        if (beta.real() != R(0)) blas3_detail::force_herm_diag_zero_imag(n, C_mat, ldc);
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = (kMrRealVec * N) / 2;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_half = GemmBlocking<C>::kKc / 2;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize tri_work = linalg_detail::gemm_work_units<C>(n, n, k);
    const keel::u32 nt_req =
        (n > 64 && tri_work >= 3600000) ? linalg_detail::effective_threads(tri_work, 750000) : 1u;
    if (nt_req <= 1u) {
        Syr2kHer2kComplexSingle<kMrRealVec, kNr, C, kIsHerm>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C_mat,
                                                             ldc, mr);
    } else {
        const MatrixTranspose opp_tr = kIsHerm ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
        const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : opp_tr;
        const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? opp_tr : MatrixTranspose::NoTrans;
        const bool split_alpha = kIsHerm && (alpha.imag() != R(0));
        const C eff_alpha = split_alpha ? C(R(1), R(0)) : alpha;
        const C alpha_conj = keel::conj(alpha);

        constexpr keel::usize base_slab = (sizeof(C) == 8) ? 2048 : 1024;
        const keel::usize n_slab_max = RoundUpSize<R>(base_slab, mr);
        const keel::usize max_nc = nc_block + nc_block / 4;
        const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
        const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
        const keel::usize kc2_alloc = 2 * keel::min(k, kc_half);
        const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(n, n_slab_max), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        auto a_pack_slice = scratch.alloc_slice<R>(2 * m_slab_alloc_pad * kc2_alloc, 64);
        auto b_pack_slice = scratch.alloc_slice<R>(2 * kc2_alloc * nc_alloc_pad, 64);

        const Syr2kComplexMtParams<C> params{
            uplo == MatrixUplo::Upper, split_alpha, lhs_tr, rhs_tr, n, k, eff_alpha, alpha, alpha_conj, A, lda, B, ldb,
            beta, C_mat, ldc, mr, n_slab_max, nc_step, a_pack_slice.data(), b_pack_slice.data(),
        };

        linalg_detail::parallel_team(nt_req,
                                     [&](keel::u32 tid, keel::u32 nt, linalg_detail::TeamBarrier& bar) noexcept {
                                         Syr2kHer2kComplexMtWorker<kMrRealVec, kNr, C>(params, tid, nt, bar);
                                     });
    }
    if constexpr (kIsHerm) {
        blas3_detail::force_herm_diag_zero_imag(n, C_mat, ldc);
    }
}

// ============================================================================
// SYMM / HEMM Kernels
// ============================================================================

template <keel::usize kMrVec, RealScalar R>
void PackSymmARealBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize mc, keel::usize kc,
                        keel::usize mr, const R* A, keel::usize lda, R* a_pack) noexcept {
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const keel::usize c_end = c0 + kc;
    for (keel::usize ii = 0; ii < mc; ii += mr) {
        const keel::usize cur_mr = keel::min(mr, mc - ii);
        const keel::usize gi = r0 + ii;
        const keel::usize gi_end = gi + cur_mr;
        R* a_p = a_pack + ii * kc;

        // Interval 1: gc < gi (strictly Lower triangle)
        const keel::usize k1_end = keel::min(c_end, gi);
        if (c0 < k1_end) {
            const keel::usize k1 = k1_end - c0;
            const MatrixTranspose tr1 = is_upper ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
            const R* src1 = is_upper ? (A + c0 + gi * lda) : (A + gi + c0 * lda);
            PackAReal<kMrVec>(cur_mr, k1, tr1, src1, lda, a_p);
        }

        // Interval 2: diagonal overlap [max(c0, gi), min(c_end, gi_end))
        const keel::usize k2_beg = keel::max(c0, gi);
        const keel::usize k2_end = keel::min(c_end, gi_end);
        for (keel::usize gc = k2_beg; gc < k2_end; ++gc) {
            R* dst = a_p + (gc - c0) * mr;
            for (keel::usize r = 0; r < cur_mr; ++r) {
                dst[r] = SymmHermElem(A, lda, uplo, gi + r, gc, false);
            }
            for (keel::usize r = cur_mr; r < mr; ++r) dst[r] = R(0);
        }

        // Interval 3: gc >= gi_end (strictly Upper triangle)
        const keel::usize k3_beg = keel::max(c0, gi_end);
        if (k3_beg < c_end) {
            const keel::usize k3 = c_end - k3_beg;
            const MatrixTranspose tr3 = is_upper ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
            const R* src3 = is_upper ? (A + gi + k3_beg * lda) : (A + k3_beg + gi * lda);
            PackAReal<kMrVec>(cur_mr, k3, tr3, src3, lda, a_p + (k3_beg - c0) * mr);
        }
    }
}

template <keel::usize kNr, RealScalar R>
void PackSymmBRealBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize kc, keel::usize nc,
                        const R* A, keel::usize lda, R* b_pack) noexcept {
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const keel::usize r_end = r0 + kc;
    for (keel::usize jr = 0; jr < nc; jr += kNr) {
        const keel::usize cur_nr = keel::min(kNr, nc - jr);
        const keel::usize gj = c0 + jr;
        const keel::usize gj_end = gj + cur_nr;
        R* b_p = b_pack + jr * kc;

        // Interval 1: gr < gj (strictly Upper triangle)
        const keel::usize k1_end = keel::min(r_end, gj);
        if (r0 < k1_end) {
            const keel::usize k1 = k1_end - r0;
            const MatrixTranspose tr1 = is_upper ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
            const R* src1 = is_upper ? (A + r0 + gj * lda) : (A + gj + r0 * lda);
            PackBReal(k1, cur_nr, kNr, tr1, src1, lda, b_p);
        }

        // Interval 2: diagonal overlap [max(r0, gj), min(r_end, gj_end))
        const keel::usize k2_beg = keel::max(r0, gj);
        const keel::usize k2_end = keel::min(r_end, gj_end);
        for (keel::usize gr = k2_beg; gr < k2_end; ++gr) {
            R* dst = b_p + (gr - r0) * kNr;
            for (keel::usize c = 0; c < cur_nr; ++c) {
                dst[c] = SymmHermElem(A, lda, uplo, gr, gj + c, false);
            }
            for (keel::usize c = cur_nr; c < kNr; ++c) dst[c] = R(0);
        }

        // Interval 3: gr >= gj_end (strictly Lower triangle)
        const keel::usize k3_beg = keel::max(r0, gj_end);
        if (k3_beg < r_end) {
            const keel::usize k3 = r_end - k3_beg;
            const MatrixTranspose tr3 = is_upper ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
            const R* src3 = is_upper ? (A + gj + k3_beg * lda) : (A + k3_beg + gj * lda);
            PackBReal(k3, cur_nr, kNr, tr3, src3, lda, b_p + (k3_beg - r0) * kNr);
        }
    }
}

template <keel::usize kMrRealVec, ComplexScalar C, bool kIsHerm>
void PackSymmHermAComplexBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize mc, keel::usize kc,
                                keel::usize mr_cplx, const C* A, keel::usize lda, RealOf<C>* a_pack_r) noexcept {
    using R = RealOf<C>;
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const MatrixTranspose opp_tr = kIsHerm ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const keel::usize a_stride = 2 * mr_cplx;
    const keel::usize c_end = c0 + kc;
    for (keel::usize ii = 0; ii < mc; ii += mr_cplx) {
        const keel::usize cur_mr = keel::min(mr_cplx, mc - ii);
        const keel::usize gi = r0 + ii;
        const keel::usize gi_end = gi + cur_mr;
        R* a_p = a_pack_r + 2 * ii * kc;

        // Interval 1: gc < gi (strictly Lower triangle)
        const keel::usize k1_end = keel::min(c_end, gi);
        if (c0 < k1_end) {
            const keel::usize k1 = k1_end - c0;
            const MatrixTranspose tr1 = is_upper ? opp_tr : MatrixTranspose::NoTrans;
            const C* src1 = is_upper ? (A + c0 + gi * lda) : (A + gi + c0 * lda);
            PackAComplexInterleaved<kMrRealVec>(cur_mr, k1, tr1, src1, lda, a_p);
        }

        // Interval 2: diagonal overlap
        const keel::usize k2_beg = keel::max(c0, gi);
        const keel::usize k2_end = keel::min(c_end, gi_end);
        for (keel::usize gc = k2_beg; gc < k2_end; ++gc) {
            R* dst = a_p + (gc - c0) * a_stride;
            for (keel::usize r = 0; r < cur_mr; ++r) {
                const C val = SymmHermElem(A, lda, uplo, gi + r, gc, kIsHerm);
                dst[2 * r + 0] = val.real();
                dst[2 * r + 1] = val.imag();
            }
            for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
                dst[2 * r + 0] = R(0);
                dst[2 * r + 1] = R(0);
            }
        }

        // Interval 3: gc >= gi_end (strictly Upper triangle)
        const keel::usize k3_beg = keel::max(c0, gi_end);
        if (k3_beg < c_end) {
            const keel::usize k3 = c_end - k3_beg;
            const MatrixTranspose tr3 = is_upper ? MatrixTranspose::NoTrans : opp_tr;
            const C* src3 = is_upper ? (A + gi + k3_beg * lda) : (A + k3_beg + gi * lda);
            PackAComplexInterleaved<kMrRealVec>(cur_mr, k3, tr3, src3, lda, a_p + (k3_beg - c0) * a_stride);
        }
    }
}

template <keel::usize kNr, ComplexScalar C, bool kIsHerm>
void PackSymmHermBComplexBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize kc, keel::usize nc,
                                const C* A, keel::usize lda, RealOf<C>* b_pack_r) noexcept {
    using R = RealOf<C>;
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const MatrixTranspose opp_tr = kIsHerm ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const keel::usize b_stride = 2 * kNr;
    const keel::usize r_end = r0 + kc;
    for (keel::usize jr = 0; jr < nc; jr += kNr) {
        const keel::usize cur_nr = keel::min(kNr, nc - jr);
        const keel::usize gj = c0 + jr;
        const keel::usize gj_end = gj + cur_nr;
        R* b_p = b_pack_r + 2 * jr * kc;

        // Interval 1: gr < gj (strictly Upper triangle)
        const keel::usize k1_end = keel::min(r_end, gj);
        if (r0 < k1_end) {
            const keel::usize k1 = k1_end - r0;
            const MatrixTranspose tr1 = is_upper ? MatrixTranspose::NoTrans : opp_tr;
            const C* src1 = is_upper ? (A + r0 + gj * lda) : (A + gj + r0 * lda);
            PackBComplex(k1, cur_nr, kNr, tr1, src1, lda, b_p);
        }

        // Interval 2: diagonal overlap
        const keel::usize k2_beg = keel::max(r0, gj);
        const keel::usize k2_end = keel::min(r_end, gj_end);
        for (keel::usize gr = k2_beg; gr < k2_end; ++gr) {
            R* dst = b_p + (gr - r0) * b_stride;
            for (keel::usize c = 0; c < cur_nr; ++c) {
                const C val = SymmHermElem(A, lda, uplo, gr, gj + c, kIsHerm);
                dst[2 * c + 0] = val.real();
                dst[2 * c + 1] = val.imag();
            }
            for (keel::usize c = cur_nr; c < kNr; ++c) {
                dst[2 * c + 0] = R(0);
                dst[2 * c + 1] = R(0);
            }
        }

        // Interval 3: gr >= gj_end (strictly Lower triangle)
        const keel::usize k3_beg = keel::max(r0, gj_end);
        if (k3_beg < r_end) {
            const keel::usize k3 = r_end - k3_beg;
            const MatrixTranspose tr3 = is_upper ? opp_tr : MatrixTranspose::NoTrans;
            const C* src3 = is_upper ? (A + gj + k3_beg * lda) : (A + k3_beg + gj * lda);
            PackBComplex(k3, cur_nr, kNr, tr3, src3, lda, b_p + (k3_beg - r0) * b_stride);
        }
    }
}

template <keel::usize kNr, RealScalar R>
HWY_INLINE void SymmPackBRealSlice(MatrixSide side, MatrixUplo uplo, const R* A, keel::usize lda, const R* B,
                                   keel::usize ldb, keel::usize pc, keel::usize jc, keel::usize kc,
                                   keel::usize jr_off, keel::usize nc_pack, R* dst) noexcept {
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const keel::usize gj0 = jc + jr_off;
    if (side == MatrixSide::Left) {
        PackBReal(kc, nc_pack, kNr, MatrixTranspose::NoTrans, B + pc + gj0 * ldb, ldb, dst);
    } else {
        const bool strictly_in = is_upper ? (pc + kc <= gj0) : (pc >= gj0 + nc_pack);
        const bool strictly_opp = is_upper ? (pc >= gj0 + nc_pack) : (pc + kc <= gj0);
        if (strictly_in) {
            PackBReal(kc, nc_pack, kNr, MatrixTranspose::NoTrans, A + pc + gj0 * lda, lda, dst);
        } else if (strictly_opp) {
            PackBReal(kc, nc_pack, kNr, MatrixTranspose::Trans, A + gj0 + pc * lda, lda, dst);
        } else {
            PackSymmBRealBlock<kNr>(uplo, pc, gj0, kc, nc_pack, A, lda, dst);
        }
    }
}

template <keel::usize kMrVec, RealScalar R>
HWY_INLINE void SymmPackARealSlice(MatrixSide side, MatrixUplo uplo, const R* A, keel::usize lda, const R* B,
                                   keel::usize ldb, keel::usize mr, keel::usize pc, keel::usize m0, keel::usize kc,
                                   keel::usize mc_pack, keel::usize ir_off, R* dst) noexcept {
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const keel::usize gi0 = m0 + ir_off;
    if (side == MatrixSide::Left) {
        const bool strictly_in = is_upper ? (gi0 + mc_pack <= pc) : (gi0 >= pc + kc);
        const bool strictly_opp = is_upper ? (gi0 >= pc + kc) : (gi0 + mc_pack <= pc);
        if (strictly_in) {
            PackAReal<kMrVec>(mc_pack, kc, MatrixTranspose::NoTrans, A + gi0 + pc * lda, lda, dst);
        } else if (strictly_opp) {
            PackAReal<kMrVec>(mc_pack, kc, MatrixTranspose::Trans, A + pc + gi0 * lda, lda, dst);
        } else {
            PackSymmARealBlock<kMrVec>(uplo, gi0, pc, mc_pack, kc, mr, A, lda, dst);
        }
    } else {
        PackAReal<kMrVec>(mc_pack, kc, MatrixTranspose::NoTrans, B + gi0 + pc * ldb, ldb, dst);
    }
}

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void SymmRealSingle(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::usize k, R alpha,
                                 const R* A, keel::usize lda, const R* B, keel::usize ldb, R beta, R* C,
                                 keel::usize ldc, keel::usize mr) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);

    DualPackBuffer<R> pack_buf;
    pack_buf.init(mc_alloc_pad * kc_alloc, kc_alloc * nc_alloc_pad);
    R* a_pack = pack_buf.a_pack;
    R* b_pack = pack_buf.b_pack;

    for (keel::usize jc = 0; jc < n; jc += nc_block) {
        const keel::usize nc = keel::min(nc_block, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_block) {
            const keel::usize kc = keel::min(kc_block, k - pc);
            const R current_beta = (pc == 0) ? beta : R(1);
            SymmPackBRealSlice<kNr, R>(side, uplo, A, lda, B, ldb, pc, jc, kc, 0, nc, b_pack);

            for (keel::usize ic = 0; ic < m; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, m - ic);
                SymmPackARealSlice<kMrVec, R>(side, uplo, A, lda, B, ldb, mr, pc, ic, kc, mc, 0, a_pack);

                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + jr * kc;
                    for (keel::usize ir = 0; ir < mc; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                     current_beta, C + (ic + ir) + (jc + jr) * ldc, ldc);
                    }
                }
            }
        }
    }
}

template <RealScalar R>
struct SymmRealMtParams {
    MatrixSide side;
    MatrixUplo uplo;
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
    keel::u32 tm;
    keel::u32 tn;
};

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void SymmRealMtWorker(const SymmRealMtParams<R>& p, keel::u32 tid, keel::u32 nt,
                                   linalg_detail::TeamBarrier& bar) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    keel::u32 sense = 0u;
    const keel::usize mc_l2 = 8 * p.mr;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const R current_beta = (pc == 0) ? p.beta : R(1);
        const keel::usize raw_jr_l2 = 262144 / (nr * kc * sizeof(R) + 1);
        const keel::usize jr_l2_tiles = (raw_jr_l2 < 4) ? 4 : ((raw_jr_l2 > 64) ? 64 : raw_jr_l2);

        for (keel::usize m0 = 0; m0 < p.m; m0 += p.m_slab_max) {
            const keel::usize m_cur = keel::min(p.m_slab_max, p.m - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            keel::u32 tm_eff = p.tm;
            keel::u32 tn_eff = p.tn;
            if (nt != p.actual_threads || m_cur != p.m) {
                linalg_detail::choose_2d_grid(nt, m_cur_tiles, p.n_panel_tiles, m_cur, keel::min(p.n, p.nc_step),
                                              tm_eff, tn_eff);
            }
            const keel::u32 active_nt = tm_eff * tn_eff;
            const bool in_grid = (tid < active_nt);
            const keel::u32 tid_m = in_grid ? (tid / tn_eff) : 0u;
            const keel::u32 tid_n = in_grid ? (tid % tn_eff) : 0u;

            {
                keel::usize ir_t0 = 0;
                keel::usize ir_t1 = 0;
                linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
                if (ir_t0 < ir_t1) {
                    const keel::usize ir_off = ir_t0 * p.mr;
                    const keel::usize mc_pack = keel::min((ir_t1 - ir_t0) * p.mr, m_cur - ir_off);
                    SymmPackARealSlice<kMrVec, R>(p.side, p.uplo, p.A, p.lda, p.B, p.ldb, p.mr, pc, m0, kc, mc_pack,
                                                  ir_off, p.a_pack_slab + ir_off * kc);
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
                        SymmPackBRealSlice<kNr, R>(p.side, p.uplo, p.A, p.lda, p.B, p.ldb, pc, jc, kc, jr_off, nc_pack,
                                                   p.b_pack_slab + jr_off * kc);
                    }
                }

                bar.wait(sense);

                if (in_grid) {
                    keel::usize tm_t0 = 0;
                    keel::usize tm_t1 = 0;
                    keel::usize tn_t0 = 0;
                    keel::usize tn_t1 = 0;
                    linalg_detail::split_range(m_cur_tiles, tid_m, tm_eff, tm_t0, tm_t1);
                    linalg_detail::split_range(n_cur_tiles, tid_n, tn_eff, tn_t0, tn_t1);
                    if (tm_t0 < tm_t1 && tn_t0 < tn_t1) {
                        const keel::usize ir_beg = tm_t0 * p.mr;
                        const keel::usize ir_end = keel::min(tm_t1 * p.mr, m_cur);
                        for (keel::usize j_sub = tn_t0; j_sub < tn_t1; j_sub += jr_l2_tiles) {
                            const keel::usize j_sub_end = keel::min(j_sub + jr_l2_tiles, tn_t1);
                            for (keel::usize ic = ir_beg; ic < ir_end; ic += mc_l2) {
                                const keel::usize mc = keel::min(mc_l2, ir_end - ic);
                                for (keel::usize jr_idx = j_sub; jr_idx < j_sub_end; ++jr_idx) {
                                    const keel::usize jr = jr_idx * nr;
                                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                                    const R* b_tile = p.b_pack_slab + jr * kc;
                                    for (keel::usize ir = 0; ir < mc; ir += p.mr) {
                                        const keel::usize cur_mr = keel::min(p.mr, mc - ir);
                                        MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, p.alpha,
                                                                     p.a_pack_slab + (ic + ir) * kc, b_tile,
                                                                     current_beta,
                                                                     p.C + (m0 + ic + ir) + (jc + jr) * p.ldc, p.ldc);
                                    }
                                }
                            }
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
void SymmRealKernel(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, R alpha, const R* A,
                    keel::usize lda, const R* B, keel::usize ldb, R beta, R* C, keel::usize ldc) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == R(0)) {
        if (beta == R(0)) {
            for (keel::usize j = 0; j < n; ++j) keel::mem_set(C + j * ldc, 0, m * sizeof(R));
        } else if (beta != R(1)) {
            for (keel::usize j = 0; j < n; ++j) keel::linalg::blas::scal(m, beta, C + j * ldc);
        }
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrVec = Blas3TileConfig::kRealMrVec;
    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
    const keel::usize mr = kMrVec * N;
    constexpr keel::usize nr = kNr;

    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize n_panel_tiles = (keel::min(n, nc_step) + nr - 1) / nr;

    const keel::usize k = (side == MatrixSide::Left) ? m : n;
    const keel::usize m_tiles = (m + mr - 1) / mr;
    const keel::usize work_units = linalg_detail::gemm_work_units<R>(m, n, k);
    const keel::u32 max_tile_threads =
        as<keel::u32>(keel::min(m_tiles * n_panel_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
    const keel::u32 req_threads =
        ((m > 64 || n > 64) && work_units >= 1600000)
            ? linalg_detail::effective_threads(work_units, 600000, max_tile_threads)
            : 1u;

    keel::u32 tm = 1u;
    keel::u32 tn = 1u;
    if (req_threads > 1u) {
        linalg_detail::choose_2d_grid(req_threads, m_tiles, n_panel_tiles, m, keel::min(n, nc_step), tm, tn);
    }
    const keel::u32 actual_threads = tm * tn;

    if (actual_threads <= 1u) {
        SymmRealSingle<kMrVec, kNr, R>(side, uplo, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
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

    const SymmRealMtParams<R> params{
        side,
        uplo,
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
        tm,
        tn,
    };

    linalg_detail::parallel_team(actual_threads, [&](keel::u32 tid, keel::u32 nt,
                                                      linalg_detail::TeamBarrier& bar) noexcept {
        SymmRealMtWorker<kMrVec, kNr, R>(params, tid, nt, bar);
    });
}

template <keel::usize kNr, ComplexScalar C, bool kIsHerm>
HWY_INLINE void SymmPackBComplexSlice(MatrixSide side, MatrixUplo uplo, const C* A, keel::usize lda, const C* B,
                                      keel::usize ldb, keel::usize pc, keel::usize jc, keel::usize kc,
                                      keel::usize jr_off, keel::usize nc_pack, RealOf<C>* dst) noexcept {
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const MatrixTranspose opp_tr = kIsHerm ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const keel::usize gj0 = jc + jr_off;
    if (side == MatrixSide::Left) {
        PackBComplex(kc, nc_pack, kNr, MatrixTranspose::NoTrans, B + pc + gj0 * ldb, ldb, dst);
    } else {
        const bool strictly_in = is_upper ? (pc + kc <= gj0) : (pc >= gj0 + nc_pack);
        const bool strictly_opp = is_upper ? (pc >= gj0 + nc_pack) : (pc + kc <= gj0);
        if (strictly_in) {
            PackBComplex(kc, nc_pack, kNr, MatrixTranspose::NoTrans, A + pc + gj0 * lda, lda, dst);
        } else if (strictly_opp) {
            PackBComplex(kc, nc_pack, kNr, opp_tr, A + gj0 + pc * lda, lda, dst);
        } else {
            PackSymmHermBComplexBlock<kNr, C, kIsHerm>(uplo, pc, gj0, kc, nc_pack, A, lda, dst);
        }
    }
}

template <keel::usize kMrRealVec, ComplexScalar C, bool kIsHerm>
HWY_INLINE void SymmPackAComplexSlice(MatrixSide side, MatrixUplo uplo, const C* A, keel::usize lda, const C* B,
                                      keel::usize ldb, keel::usize mr, keel::usize pc, keel::usize m0, keel::usize kc,
                                      keel::usize mc_pack, keel::usize ir_off, RealOf<C>* dst) noexcept {
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const MatrixTranspose opp_tr = kIsHerm ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const keel::usize gi0 = m0 + ir_off;
    if (side == MatrixSide::Left) {
        const bool strictly_in = is_upper ? (gi0 + mc_pack <= pc) : (gi0 >= pc + kc);
        const bool strictly_opp = is_upper ? (gi0 >= pc + kc) : (gi0 + mc_pack <= pc);
        if (strictly_in) {
            PackAComplexInterleaved<kMrRealVec>(mc_pack, kc, MatrixTranspose::NoTrans, A + gi0 + pc * lda, lda, dst);
        } else if (strictly_opp) {
            PackAComplexInterleaved<kMrRealVec>(mc_pack, kc, opp_tr, A + pc + gi0 * lda, lda, dst);
        } else {
            PackSymmHermAComplexBlock<kMrRealVec, C, kIsHerm>(uplo, gi0, pc, mc_pack, kc, mr, A, lda, dst);
        }
    } else {
        PackAComplexInterleaved<kMrRealVec>(mc_pack, kc, MatrixTranspose::NoTrans, B + gi0 + pc * ldb, ldb, dst);
    }
}

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C, bool kIsHerm>
HWY_NOINLINE void SymmHermComplexSingle(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::usize k,
                                        C alpha, const C* A, keel::usize lda, const C* B, keel::usize ldb, C beta,
                                        C* C_mat, keel::usize ldc, keel::usize mr) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);

    DualPackBuffer<R> pack_buf;
    pack_buf.init(2 * mc_alloc_pad * kc_alloc, 2 * kc_alloc * nc_alloc_pad);
    R* a_pack = pack_buf.a_pack;
    R* b_pack = pack_buf.b_pack;

    for (keel::usize jc = 0; jc < n; jc += nc_block) {
        const keel::usize nc = keel::min(nc_block, n - jc);
        for (keel::usize pc = 0; pc < k; pc += kc_block) {
            const keel::usize kc = keel::min(kc_block, k - pc);
            const C current_beta = (pc == 0) ? beta : C(R(1), R(0));
            SymmPackBComplexSlice<kNr, C, kIsHerm>(side, uplo, A, lda, B, ldb, pc, jc, kc, 0, nc, b_pack);

            for (keel::usize ic = 0; ic < m; ic += mc_block) {
                const keel::usize mc = keel::min(mc_block, m - ic);
                SymmPackAComplexSlice<kMrRealVec, C, kIsHerm>(side, uplo, A, lda, B, ldb, mr, pc, ic, kc, mc, 0,
                                                              a_pack);

                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + 2 * jr * kc;
                    for (keel::usize ir = 0; ir < mc; ir += mr) {
                        const keel::usize cur_mr = keel::min(mr, mc - ir);
                        MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha,
                                                                       a_pack + 2 * ir * kc, b_tile, &current_beta,
                                                                       C_mat + (ic + ir) + (jc + jr) * ldc, ldc);
                    }
                }
            }
        }
    }
}

template <ComplexScalar C>
struct SymmComplexMtParams {
    using R = RealOf<C>;
    MatrixSide side;
    MatrixUplo uplo;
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
    keel::u32 tm;
    keel::u32 tn;
};

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C, bool kIsHerm>
HWY_NOINLINE void SymmHermComplexMtWorker(const SymmComplexMtParams<C>& p, keel::u32 tid, keel::u32 nt,
                                          linalg_detail::TeamBarrier& bar) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    keel::u32 sense = 0u;
    const keel::usize mc_l2 = 8 * p.mr;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const C current_beta = (pc == 0) ? p.beta : C(R(1), R(0));
        const keel::usize raw_jr_l2 = 262144 / (nr * kc * sizeof(C) + 1);
        const keel::usize jr_l2_tiles = (raw_jr_l2 < 4) ? 4 : ((raw_jr_l2 > 64) ? 64 : raw_jr_l2);

        for (keel::usize m0 = 0; m0 < p.m; m0 += p.m_slab_max) {
            const keel::usize m_cur = keel::min(p.m_slab_max, p.m - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            keel::u32 tm_eff = p.tm;
            keel::u32 tn_eff = p.tn;
            if (nt != p.actual_threads || m_cur != p.m) {
                linalg_detail::choose_2d_grid(nt, m_cur_tiles, p.n_panel_tiles, m_cur, keel::min(p.n, p.nc_step),
                                              tm_eff, tn_eff);
            }
            const keel::u32 active_nt = tm_eff * tn_eff;
            const bool in_grid = (tid < active_nt);
            const keel::u32 tid_m = in_grid ? (tid / tn_eff) : 0u;
            const keel::u32 tid_n = in_grid ? (tid % tn_eff) : 0u;

            {
                keel::usize ir_t0 = 0;
                keel::usize ir_t1 = 0;
                linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
                if (ir_t0 < ir_t1) {
                    const keel::usize ir_off = ir_t0 * p.mr;
                    const keel::usize mc_pack = keel::min((ir_t1 - ir_t0) * p.mr, m_cur - ir_off);
                    SymmPackAComplexSlice<kMrRealVec, C, kIsHerm>(p.side, p.uplo, p.A, p.lda, p.B, p.ldb, p.mr, pc, m0,
                                                                  kc, mc_pack, ir_off,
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
                        SymmPackBComplexSlice<kNr, C, kIsHerm>(p.side, p.uplo, p.A, p.lda, p.B, p.ldb, pc, jc, kc,
                                                               jr_off, nc_pack, p.b_pack_slab + 2 * jr_off * kc);
                    }
                }

                bar.wait(sense);

                if (in_grid) {
                    keel::usize tm_t0 = 0;
                    keel::usize tm_t1 = 0;
                    keel::usize tn_t0 = 0;
                    keel::usize tn_t1 = 0;
                    linalg_detail::split_range(m_cur_tiles, tid_m, tm_eff, tm_t0, tm_t1);
                    linalg_detail::split_range(n_cur_tiles, tid_n, tn_eff, tn_t0, tn_t1);
                    if (tm_t0 < tm_t1 && tn_t0 < tn_t1) {
                        const keel::usize ir_beg = tm_t0 * p.mr;
                        const keel::usize ir_end = keel::min(tm_t1 * p.mr, m_cur);
                        for (keel::usize j_sub = tn_t0; j_sub < tn_t1; j_sub += jr_l2_tiles) {
                            const keel::usize j_sub_end = keel::min(j_sub + jr_l2_tiles, tn_t1);
                            for (keel::usize ic = ir_beg; ic < ir_end; ic += mc_l2) {
                                const keel::usize mc = keel::min(mc_l2, ir_end - ic);
                                for (keel::usize jr_idx = j_sub; jr_idx < j_sub_end; ++jr_idx) {
                                    const keel::usize jr = jr_idx * nr;
                                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                                    const R* b_tile = p.b_pack_slab + 2 * jr * kc;
                                    for (keel::usize ir = 0; ir < mc; ir += p.mr) {
                                        const keel::usize cur_mr = keel::min(p.mr, mc - ir);
                                        MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                            kc, cur_mr, cur_nr, &p.alpha, p.a_pack_slab + 2 * (ic + ir) * kc, b_tile,
                                            &current_beta, p.C_mat + (m0 + ic + ir) + (jc + jr) * p.ldc, p.ldc);
                                    }
                                }
                            }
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

template <ComplexScalar C, bool kIsHerm>
void SymmHermComplexKernel(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, C alpha, const C* A,
                           keel::usize lda, const C* B, keel::usize ldb, C beta, C* C_mat, keel::usize ldc) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return;
    if (alpha == C(R(0), R(0))) {
        if (beta == C(R(0), R(0))) {
            for (keel::usize j = 0; j < n; ++j) keel::mem_set(C_mat + j * ldc, 0, m * sizeof(C));
        } else if (beta != C(R(1), R(0))) {
            for (keel::usize j = 0; j < n; ++j) keel::linalg::blas::scal(m, beta, C_mat + j * ldc);
        }
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = (kMrRealVec * N) / 2;
    constexpr keel::usize nr = kNr;

    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize n_panel_tiles = (keel::min(n, nc_step) + nr - 1) / nr;

    const keel::usize k = (side == MatrixSide::Left) ? m : n;
    const keel::usize m_tiles = (m + mr - 1) / mr;
    const keel::usize work_units = linalg_detail::gemm_work_units<C>(m, n, k);
    const keel::u32 max_tile_threads =
        as<keel::u32>(keel::min(m_tiles * n_panel_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
    const keel::u32 req_threads =
        ((m > 64 || n > 64) && work_units >= 1600000)
            ? linalg_detail::effective_threads(work_units, 600000, max_tile_threads)
            : 1u;

    keel::u32 tm = 1u;
    keel::u32 tn = 1u;
    if (req_threads > 1u) {
        linalg_detail::choose_2d_grid(req_threads, m_tiles, n_panel_tiles, m, keel::min(n, nc_step), tm, tn);
    }
    const keel::u32 actual_threads = tm * tn;
    keel::unused(mc_block);

    if (actual_threads <= 1u) {
        SymmHermComplexSingle<kMrRealVec, kNr, C, kIsHerm>(side, uplo, m, n, k, alpha, A, lda, B, ldb, beta, C_mat,
                                                           ldc, mr);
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

    const SymmComplexMtParams<C> params{
        side,
        uplo,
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
        tm,
        tn,
    };

    linalg_detail::parallel_team(actual_threads, [&](keel::u32 tid, keel::u32 nt,
                                                      linalg_detail::TeamBarrier& bar) noexcept {
        SymmHermComplexMtWorker<kMrRealVec, kNr, C, kIsHerm>(params, tid, nt, bar);
    });
}

void GemmtFloat(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n, keel::usize k,
                keel::f32 alpha, const keel::f32* A, keel::usize lda, const keel::f32* B, keel::usize ldb,
                keel::f32 beta, keel::f32* C, keel::usize ldc) {
    GemmtRealKernel<keel::f32>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void GemmtDouble(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n, keel::usize k,
                 keel::f64 alpha, const keel::f64* A, keel::usize lda, const keel::f64* B, keel::usize ldb,
                 keel::f64 beta, keel::f64* C, keel::usize ldc) {
    GemmtRealKernel<keel::f64>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void GemmtComplexFloat(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n, keel::usize k,
                       keel::c32 alpha, const keel::c32* A, keel::usize lda, const keel::c32* B, keel::usize ldb,
                       keel::c32 beta, keel::c32* C, keel::usize ldc) {
    GemmtComplexKernel<keel::c32>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void GemmtComplexDouble(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, keel::usize n, keel::usize k,
                        keel::c64 alpha, const keel::c64* A, keel::usize lda, const keel::c64* B, keel::usize ldb,
                        keel::c64 beta, keel::c64* C, keel::usize ldc) {
    GemmtComplexKernel<keel::c64>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void Syr2kFloat(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, keel::f32 alpha, const keel::f32* A,
                keel::usize lda, const keel::f32* B, keel::usize ldb, keel::f32 beta, keel::f32* C, keel::usize ldc) {
    Syr2kRealKernel<keel::f32>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void Syr2kDouble(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, keel::f64 alpha,
                 const keel::f64* A, keel::usize lda, const keel::f64* B, keel::usize ldb, keel::f64 beta, keel::f64* C,
                 keel::usize ldc) {
    Syr2kRealKernel<keel::f64>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void Syr2kComplexFloat(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, keel::c32 alpha,
                       const keel::c32* A, keel::usize lda, const keel::c32* B, keel::usize ldb, keel::c32 beta,
                       keel::c32* C, keel::usize ldc) {
    Syr2kHer2kComplexKernel<keel::c32, false>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void Syr2kComplexDouble(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, keel::c64 alpha,
                        const keel::c64* A, keel::usize lda, const keel::c64* B, keel::usize ldb, keel::c64 beta,
                        keel::c64* C, keel::usize ldc) {
    Syr2kHer2kComplexKernel<keel::c64, false>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void Her2kComplexFloat(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, keel::c32 alpha,
                       const keel::c32* A, keel::usize lda, const keel::c32* B, keel::usize ldb, keel::f32 beta,
                       keel::c32* C, keel::usize ldc) {
    Syr2kHer2kComplexKernel<keel::c32, true>(uplo, trans, n, k, alpha, A, lda, B, ldb,
                                            keel::c32(beta, keel::f32(0)), C, ldc);
}
void Her2kComplexDouble(MatrixUplo uplo, MatrixTranspose trans, keel::usize n, keel::usize k, keel::c64 alpha,
                        const keel::c64* A, keel::usize lda, const keel::c64* B, keel::usize ldb, keel::f64 beta,
                        keel::c64* C, keel::usize ldc) {
    Syr2kHer2kComplexKernel<keel::c64, true>(uplo, trans, n, k, alpha, A, lda, B, ldb,
                                            keel::c64(beta, keel::f64(0)), C, ldc);
}

void SymmFloat(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::f32 alpha, const keel::f32* A,
               keel::usize lda, const keel::f32* B, keel::usize ldb, keel::f32 beta, keel::f32* C, keel::usize ldc) {
    SymmRealKernel<keel::f32>(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
void SymmDouble(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::f64 alpha, const keel::f64* A,
                keel::usize lda, const keel::f64* B, keel::usize ldb, keel::f64 beta, keel::f64* C, keel::usize ldc) {
    SymmRealKernel<keel::f64>(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
void SymmComplexFloat(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::c32 alpha,
                      const keel::c32* A, keel::usize lda, const keel::c32* B, keel::usize ldb, keel::c32 beta,
                      keel::c32* C, keel::usize ldc) {
    SymmHermComplexKernel<keel::c32, false>(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
void SymmComplexDouble(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::c64 alpha,
                       const keel::c64* A, keel::usize lda, const keel::c64* B, keel::usize ldb, keel::c64 beta,
                       keel::c64* C, keel::usize ldc) {
    SymmHermComplexKernel<keel::c64, false>(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
void HemmComplexFloat(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::c32 alpha,
                      const keel::c32* A, keel::usize lda, const keel::c32* B, keel::usize ldb, keel::c32 beta,
                      keel::c32* C, keel::usize ldc) {
    SymmHermComplexKernel<keel::c32, true>(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
void HemmComplexDouble(MatrixSide side, MatrixUplo uplo, keel::usize m, keel::usize n, keel::c64 alpha,
                       const keel::c64* A, keel::usize lda, const keel::c64* B, keel::usize ldb, keel::c64 beta,
                       keel::c64* C, keel::usize ldc) {
    SymmHermComplexKernel<keel::c64, true>(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

} // namespace HWY_NAMESPACE
} // namespace keel::linalg

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::linalg {
using namespace blas;

HWY_EXPORT(GemmtFloat);
HWY_EXPORT(GemmtDouble);
HWY_EXPORT(GemmtComplexFloat);
HWY_EXPORT(GemmtComplexDouble);

HWY_EXPORT(Syr2kFloat);
HWY_EXPORT(Syr2kDouble);
HWY_EXPORT(Syr2kComplexFloat);
HWY_EXPORT(Syr2kComplexDouble);
HWY_EXPORT(Her2kComplexFloat);
HWY_EXPORT(Her2kComplexDouble);

HWY_EXPORT(SymmFloat);
HWY_EXPORT(SymmDouble);
HWY_EXPORT(SymmComplexFloat);
HWY_EXPORT(SymmComplexDouble);
HWY_EXPORT(HemmComplexFloat);
HWY_EXPORT(HemmComplexDouble);

namespace {

template <typename T>
inline T conj_if_host(T val, bool do_conj) noexcept {
    if constexpr (ComplexScalar<T>) {
        return do_conj ? keel::conj(val) : val;
    } else {
        keel::unused(do_conj);
        return val;
    }
}

template <typename T>
inline void dispatch_gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, T alpha,
                           const T* A, usize lda, const T* B, usize ldb, T beta, T* C, usize ldc) noexcept;
template <>
inline void dispatch_gemmt<f32>(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
                                f32 alpha, const f32* A, usize lda, const f32* B, usize ldb, f32 beta, f32* C,
                                usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(GemmtFloat)(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_gemmt<f64>(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
                                f64 alpha, const f64* A, usize lda, const f64* B, usize ldb, f64 beta, f64* C,
                                usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(GemmtDouble)(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_gemmt<c32>(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
                                c32 alpha, const c32* A, usize lda, const c32* B, usize ldb, c32 beta, c32* C,
                                usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(GemmtComplexFloat)(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_gemmt<c64>(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
                                c64 alpha, const c64* A, usize lda, const c64* B, usize ldb, c64 beta, c64* C,
                                usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(GemmtComplexDouble)(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
inline void dispatch_symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda,
                          const T* B, usize ldb, T beta, T* C, usize ldc) noexcept;
template <>
inline void dispatch_symm<f32>(MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda,
                               const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(SymmFloat)(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_symm<f64>(MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda,
                               const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(SymmDouble)(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_symm<c32>(MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda,
                               const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(SymmComplexFloat)(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_symm<c64>(MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda,
                               const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(SymmComplexDouble)(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
inline void dispatch_hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda,
                          const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {
    if constexpr (RealScalar<T>) {
        dispatch_symm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
    } else if constexpr (SameAs<T, c32>) {
        HWY_DYNAMIC_DISPATCH(HemmComplexFloat)(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        HWY_DYNAMIC_DISPATCH(HemmComplexDouble)(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

template <typename T>
inline void dispatch_syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda,
                           const T* B, usize ldb, T beta, T* C, usize ldc) noexcept;
template <>
inline void dispatch_syr2k<f32>(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
                                usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2kFloat)(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_syr2k<f64>(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
                                usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2kDouble)(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_syr2k<c32>(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
                                usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2kComplexFloat)(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
template <>
inline void dispatch_syr2k<c64>(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
                                usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2kComplexDouble)(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
inline void dispatch_her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda,
                           const T* B, usize ldb, RealOf<T> beta, T* C, usize ldc) noexcept {
    if constexpr (RealScalar<T>) {
        dispatch_syr2k(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else if constexpr (SameAs<T, c32>) {
        HWY_DYNAMIC_DISPATCH(Her2kComplexFloat)(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        HWY_DYNAMIC_DISPATCH(Her2kComplexDouble)(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

template <typename T>
void syrk_impl(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, T beta, T* C,
               usize ldc) noexcept {
    MatrixTranspose rhs_tr = MatrixTranspose::NoTrans;
    if (trans == MatrixTranspose::NoTrans) {
        rhs_tr = MatrixTranspose::Trans;
    } else if constexpr (RealScalar<T>) {
        trans = MatrixTranspose::Trans;
    }
    dispatch_gemmt(uplo, trans, rhs_tr, n, k, alpha, A, lda, A, lda, beta, C, ldc);
}

template <typename T>
void herk_impl(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, RealOf<T> alpha, const T* A, usize lda,
               RealOf<T> beta, T* C, usize ldc) noexcept {
    using R = RealOf<T>;
    if constexpr (RealScalar<T>) {
        syrk_impl(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
    } else {
        if (n == 0) return;
        if (k == 0 || alpha == R(0)) {
            blas3_detail::scale_triangle_col_major(uplo, n, T(beta, R(0)), C, ldc, true);
            return;
        }
        if (beta != R(0)) blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
        const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
        const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, T(alpha, R(0)), A, lda, A, lda, T(beta, R(0)), C, ldc);
        blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
    }
}

template <typename T>
void syr2k_impl(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, const T* B,
                usize ldb, T beta, T* C, usize ldc) noexcept {
    if (n == 0) return;
    if (k == 0 || alpha == T(0)) {
        blas3_detail::scale_triangle_col_major(uplo, n, beta, C, ldc, false);
        return;
    }
    if (n >= 128 || (RealScalar<T> && n > 64 && linalg_detail::gemm_work_units<T>(n, n, k) >= 3600000)) {
        const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
        const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
        dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, alpha, B, ldb, A, lda, T(1), C, ldc);
        return;
    }
    dispatch_syr2k(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
void her2k_impl(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, const T* B,
                usize ldb, RealOf<T> beta, T* C, usize ldc) noexcept {
    using R = RealOf<T>;
    if constexpr (RealScalar<T>) {
        syr2k_impl(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        if (n == 0) return;
        if (k == 0 || alpha == T(R(0), R(0))) {
            blas3_detail::scale_triangle_col_major(uplo, n, T(beta, R(0)), C, ldc, true);
            return;
        }
        if (n >= 128 && n <= 512) {
            if (beta != R(0)) blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
            const MatrixTranspose lhs_tr =
                (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
            const MatrixTranspose rhs_tr =
                (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
            dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, T(beta, R(0)), C, ldc);
            dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, keel::conj(alpha), B, ldb, A, lda, T(R(1), R(0)), C, ldc);
            blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
            return;
        }
        dispatch_her2k(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

} // namespace

namespace blas {

template <LinalgScalar T>
void syrk(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    syrk_impl(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

template <LinalgScalar T>
void syrk(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        syrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    } else {
        const MatrixUplo fu = blas3_detail::flip_uplo(uplo);
        if (trans == MatrixTranspose::NoTrans) {
            syrk(fu, MatrixTranspose::Trans, n, k, alpha, a, lda, beta, c, ldc);
        } else if constexpr (RealScalar<T>) {
            syrk(fu, MatrixTranspose::NoTrans, n, k, alpha, a, lda, beta, c, ldc);
        } else if (trans == MatrixTranspose::Trans) {
            syrk(fu, MatrixTranspose::NoTrans, n, k, alpha, a, lda, beta, c, ldc);
        } else {
            gemmt(fu, MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, n, k, alpha, a, lda, a, lda, beta, c, ldc);
        }
    }
}

template <LinalgScalar T>
void herk(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    RealOf<T> alpha,
    const T* a,
    usize lda,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    herk_impl(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}

template <LinalgScalar T>
void herk(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    RealOf<T> alpha,
    const T* a,
    usize lda,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        herk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    } else {
        const MatrixTranspose ft =
            (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        herk(blas3_detail::flip_uplo(uplo), ft, n, k, alpha, a, lda, beta, c, ldc);
    }
}

template <LinalgScalar T>
void syr2k(
    MatrixUplo uplo,
    MatrixTranspose trans,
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
    syr2k_impl(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void syr2k(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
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
        syr2k(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        const MatrixTranspose ft =
            (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
        syr2k(blas3_detail::flip_uplo(uplo), ft, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void her2k(
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    her2k_impl(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void her2k(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    RealOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        her2k(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        const MatrixTranspose ft =
            (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        her2k(blas3_detail::flip_uplo(uplo), ft, n, k, conj_if_host(alpha, ComplexScalar<T>), a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void symm(
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    dispatch_symm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void symm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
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
        symm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        symm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), n, m, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void hemm(
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    ScalarOf<T> beta,
    T* c,
    usize ldc
) noexcept {
    dispatch_hemm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void hemm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    usize m,
    usize n,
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
        hemm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        hemm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), n, m, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

template <LinalgScalar T>
void gemmt(
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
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
    dispatch_gemmt(uplo, trans_a, trans_b, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <LinalgScalar T>
void gemmt(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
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
        gemmt(uplo, trans_a, trans_b, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        gemmt(blas3_detail::flip_uplo(uplo), trans_b, trans_a, n, k, alpha, b, ldb, a, lda, beta, c, ldc);
    }
}

template void syrk<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void syrk<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void syrk<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, c32, c32*, usize) noexcept;
template void syrk<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, c64, c64*, usize) noexcept;

template void syrk<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void syrk<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void syrk<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, c32, c32*, usize) noexcept;
template void syrk<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, c64, c64*, usize) noexcept;

template void herk<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void herk<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void herk<c32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const c32*, usize, f32, c32*, usize) noexcept;
template void herk<c64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const c64*, usize, f64, c64*, usize) noexcept;

template void herk<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, f32, f32*, usize) noexcept;
template void herk<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, f64, f64*, usize) noexcept;
template void herk<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const c32*, usize, f32, c32*, usize) noexcept;
template void herk<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const c64*, usize, f64, c64*, usize) noexcept;

template void syr2k<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void syr2k<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void syr2k<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void syr2k<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void syr2k<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void syr2k<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void syr2k<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void syr2k<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void her2k<f32>(MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void her2k<f64>(MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void her2k<c32>(MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, f32, c32*, usize) noexcept;
template void her2k<c64>(MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, f64, c64*, usize) noexcept;

template void her2k<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void her2k<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void her2k<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, f32, c32*, usize) noexcept;
template void her2k<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, f64, c64*, usize) noexcept;

template void symm<f32>(MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void symm<f64>(MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void symm<c32>(MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void symm<c64>(MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void symm<f32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void symm<f64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void symm<c32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void symm<c64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void hemm<f32>(MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void hemm<f64>(MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void hemm<c32>(MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void hemm<c64>(MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void hemm<f32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void hemm<f64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void hemm<c32>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void hemm<c64>(MatrixLayout, MatrixSide, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void gemmt<f32>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void gemmt<f64>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void gemmt<c32>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void gemmt<c64>(MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

template void gemmt<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, usize, f32, f32*, usize) noexcept;
template void gemmt<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, usize, f64, f64*, usize) noexcept;
template void gemmt<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, usize, c32, c32*, usize) noexcept;
template void gemmt<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, usize, c64, c64*, usize) noexcept;

} // namespace blas

} // namespace keel::linalg

#endif // HWY_ONCE
