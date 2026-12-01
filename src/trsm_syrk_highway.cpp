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
#define HWY_TARGET_INCLUDE "trsm_syrk_highway.cpp"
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
        (void)do_conj;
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

template <typename T>
inline T TriOpElem(MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize r, keel::usize c,
                   const T* A, keel::usize lda) noexcept {
    const bool no_trans = (transa == MatrixTranspose::NoTrans);
    const bool is_conj = (transa == MatrixTranspose::ConjTrans);
    if (r == c) {
        if (diag == MatrixDiag::Unit) return T(1);
        return ConjIf(A[r + r * lda], !no_trans && is_conj);
    }
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;
    const bool active = op_upper ? (r < c) : (r > c);
    if (!active) return T(0);
    const T v = no_trans ? A[r + c * lda] : A[c + r * lda];
    return ConjIf(v, !no_trans && is_conj);
}

template <typename T>
void ScaleMatKernel(keel::usize m, keel::usize n, T alpha, T* B, keel::usize ldb) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == T(1)) return;
    auto scale_cols = [&](keel::usize j_beg, keel::usize j_end) noexcept {
        if (alpha == T(0)) {
            for (keel::usize j = j_beg; j < j_end; ++j) {
                keel::mem_set(B + j * ldb, 0, m * sizeof(T));
            }
        } else {
            for (keel::usize j = j_beg; j < j_end; ++j) {
                keel::linalg::blas::scal(m, alpha, B + j * ldb);
            }
        }
    };
    const keel::usize bytes = m * n * sizeof(T);
    const keel::u32 nt = (bytes >= 512 * 1024 && n >= 32)
                             ? linalg_detail::effective_threads(bytes, 131072, as<keel::u32>(n / 4))
                             : 1u;
    if (nt > 1u) {
        linalg_detail::parallel_team(nt, [&](keel::u32 tid, keel::u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
            keel::usize j0 = 0;
            keel::usize j1 = 0;
            linalg_detail::split_range(n, tid, actual_nt, j0, j1);
            scale_cols(j0, j1);
        });
    } else {
        scale_cols(0, n);
    }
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

template <typename R>
struct DualPackBuffer {
    static constexpr keel::usize kMaxStackElems = 16384 / sizeof(R);
    alignas(64) R stack_buf[kMaxStackElems];
    keel::ArenaTemp scratch{};
    R* a_pack = nullptr;
    R* b_pack = nullptr;

    void init(keel::usize a_elems, keel::usize b_elems) noexcept {
        const keel::usize total = a_elems + b_elems;
        if (total <= kMaxStackElems) {
            a_pack = stack_buf;
            b_pack = stack_buf + a_elems;
        } else {
            scratch = keel::get_scratch(nullptr);
            a_pack = scratch.alloc_slice<R>(a_elems, 64).data();
            b_pack = scratch.alloc_slice<R>(b_elems, 64).data();
        }
    }
};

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
struct Syr2kRealMtParams {
    bool is_upper;
    MatrixTranspose lhs_tr;
    MatrixTranspose rhs_tr;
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
HWY_NOINLINE void Syr2kRealMtWorker(const Syr2kRealMtParams<R>& p, keel::u32 tid, keel::u32 nt,
                                    linalg_detail::TeamBarrier& bar) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_half = GemmBlocking<R>::kKc / 2;
    const keel::usize k_macro_m = (p.n >= 512) ? 8 : ((p.n >= 256) ? 4 : 2);
    const keel::usize macro_m = k_macro_m * p.mr;
    const keel::usize nt_sz = as<keel::usize>(nt);
    const keel::usize tid_sz = as<keel::usize>(tid);

    alignas(64) R tmp_c[64 * kNr];
    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_half) {
        const keel::usize kc = keel::min(kc_half, p.k - pc);
        const keel::usize k2 = 2 * kc;
        const R current_beta = (pc == 0) ? p.beta : R(1);

        for (keel::usize m0 = 0; m0 < p.n; m0 += p.n_slab_max) {
            const keel::usize m_cur = keel::min(p.n_slab_max, p.n - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            keel::usize ir_t0 = 0;
            keel::usize ir_t1 = 0;
            linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
            for (keel::usize t = ir_t0; t < ir_t1; ++t) {
                const keel::usize ir = t * p.mr;
                const keel::usize cur_mr = keel::min(p.mr, m_cur - ir);
                R* dst_ir = p.a_pack_slab + ir * k2;
                const R* a_sub = (p.lhs_tr == MatrixTranspose::NoTrans) ? (p.A + (m0 + ir) + pc * p.lda)
                                                                        : (p.A + pc + (m0 + ir) * p.lda);
                const R* b_sub = (p.lhs_tr == MatrixTranspose::NoTrans) ? (p.B + (m0 + ir) + pc * p.ldb)
                                                                        : (p.B + pc + (m0 + ir) * p.ldb);
                PackAReal<kMrVec>(cur_mr, kc, p.lhs_tr, a_sub, p.lda, dst_ir);
                PackAReal<kMrVec>(cur_mr, kc, p.lhs_tr, b_sub, p.ldb, dst_ir + kc * p.mr);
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
                    const R* b_rhs = (p.rhs_tr == MatrixTranspose::NoTrans) ? (p.B + pc + (jc + jr_off) * p.ldb)
                                                                            : (p.B + (jc + jr_off) + pc * p.ldb);
                    const R* a_rhs = (p.rhs_tr == MatrixTranspose::NoTrans) ? (p.A + pc + (jc + jr_off) * p.lda)
                                                                            : (p.A + (jc + jr_off) + pc * p.lda);
                    R* dst_jr = p.b_pack_slab + jr_off * k2;
                    PackBRealStrided(kc, nc_pack, nr, k2, p.rhs_tr, b_rhs, p.ldb, dst_jr);
                    PackBRealStrided(kc, nc_pack, nr, k2, p.rhs_tr, a_rhs, p.lda, dst_jr + kc * nr);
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
                                    const R* b_tile = p.b_pack_slab + jr * k2;
                                    for (keel::usize ir = ic; ir < ic + mc; ir += p.mr) {
                                        const keel::usize cur_mr = keel::min(p.mr, ic + mc - ir);
                                        GemmtRunMicroTileReal<kMrVec, kNr, R>(
                                            p.is_upper, p.alpha, p.C, p.ldc, p.mr, m0, jc, k2, current_beta, ir, jr,
                                            cur_mr, cur_nr, p.a_pack_slab + ir * k2, b_tile, tmp_c);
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
                                const R* b_tile = p.b_pack_slab + jr * k2;
                                for (keel::usize ir = ir_base; ir < ir_lim; ir += p.mr) {
                                    const keel::usize cur_mr = keel::min(p.mr, ir_lim - ir);
                                    GemmtRunMicroTileReal<kMrVec, kNr, R>(p.is_upper, p.alpha, p.C, p.ldc, p.mr, m0, jc,
                                                                          k2, current_beta, ir, jr, cur_mr, cur_nr,
                                                                          p.a_pack_slab + ir * k2, b_tile, tmp_c);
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
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_half = GemmBlocking<R>::kKc / 2;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const keel::usize tri_work = linalg_detail::gemm_work_units<R>(n, n, k);
    const keel::u32 nt_req =
        (n > 64 && tri_work >= 3600000) ? linalg_detail::effective_threads(tri_work, 750000) : 1u;
    if (nt_req <= 1u) {
        Syr2kRealSingle<kMrVec, kNr, R>(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
        return;
    }

    const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
    const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;

    constexpr keel::usize base_slab = (sizeof(R) == 4) ? 4096 : 2048;
    const keel::usize n_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);
    const keel::usize kc2_alloc = 2 * keel::min(k, kc_half);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(n, n_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(m_slab_alloc_pad * kc2_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc2_alloc * nc_alloc_pad, 64);

    const Syr2kRealMtParams<R> params{
        uplo == MatrixUplo::Upper, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr, n_slab_max, nc_step,
        a_pack_slice.data(), b_pack_slice.data(),
    };

    linalg_detail::parallel_team(nt_req, [&](keel::u32 tid, keel::u32 nt, linalg_detail::TeamBarrier& bar) noexcept {
        Syr2kRealMtWorker<kMrVec, kNr, R>(params, tid, nt, bar);
    });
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

    (void)mc_block;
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
    (void)mc_block;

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

// ============================================================================
// Blocked Packed TRMM Kernels (Real & Complex)
// ============================================================================

template <keel::usize kMrVec, RealScalar R>
HWY_INLINE void PackTrmmDiagLeftRealStrip(MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize diag_off,
                                          keel::usize cur_mr, keel::usize mr, const R* A, keel::usize lda,
                                          R* dst_pack) noexcept {
    for (keel::usize kk = 0; kk < cur_mr; ++kk) {
        R* dst = dst_pack + kk * mr;
        for (keel::usize r = 0; r < cur_mr; ++r) {
            dst[r] = TriOpElem(uplo, transa, diag, diag_off + r, diag_off + kk, A, lda);
        }
        for (keel::usize r = cur_mr; r < mr; ++r) dst[r] = R(0);
    }
}

template <keel::usize kNr, RealScalar R>
HWY_INLINE void PackTrmmDiagRightRealStrip(MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag,
                                           keel::usize diag_off, keel::usize cur_nr, const R* A, keel::usize lda,
                                           R* dst_pack) noexcept {
    for (keel::usize kk = 0; kk < cur_nr; ++kk) {
        R* dst = dst_pack + kk * kNr;
        for (keel::usize c = 0; c < cur_nr; ++c) {
            dst[c] = TriOpElem(uplo, transa, diag, diag_off + kk, diag_off + c, A, lda);
        }
        for (keel::usize c = cur_nr; c < kNr; ++c) dst[c] = R(0);
    }
}

template <keel::usize kMrRealVec, ComplexScalar C>
HWY_INLINE void PackTrmmDiagLeftComplexStrip(MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag,
                                             keel::usize diag_off, keel::usize cur_mr, keel::usize mr_cplx, const C* A,
                                             keel::usize lda, RealOf<C>* dst_pack_r) noexcept {
    using R = RealOf<C>;
    const keel::usize a_stride = 2 * mr_cplx;
    for (keel::usize kk = 0; kk < cur_mr; ++kk) {
        R* dst = dst_pack_r + kk * a_stride;
        for (keel::usize r = 0; r < cur_mr; ++r) {
            const C val = TriOpElem(uplo, transa, diag, diag_off + r, diag_off + kk, A, lda);
            dst[2 * r + 0] = val.real();
            dst[2 * r + 1] = val.imag();
        }
        for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
            dst[2 * r + 0] = R(0);
            dst[2 * r + 1] = R(0);
        }
    }
}

template <keel::usize kNr, ComplexScalar C>
HWY_INLINE void PackTrmmDiagRightComplexStrip(MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag,
                                              keel::usize diag_off, keel::usize cur_nr, const C* A, keel::usize lda,
                                              RealOf<C>* dst_pack_r) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize b_stride = 2 * kNr;
    for (keel::usize kk = 0; kk < cur_nr; ++kk) {
        R* dst = dst_pack_r + kk * b_stride;
        for (keel::usize c = 0; c < cur_nr; ++c) {
            const C val = TriOpElem(uplo, transa, diag, diag_off + kk, diag_off + c, A, lda);
            dst[2 * c + 0] = val.real();
            dst[2 * c + 1] = val.imag();
        }
        for (keel::usize c = cur_nr; c < kNr; ++c) {
            dst[2 * c + 0] = R(0);
            dst[2 * c + 1] = R(0);
        }
    }
}

template <RealScalar R>
HWY_NOINLINE void TrmmRealKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag,
                                 keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda, R* B,
                                 keel::usize ldb) noexcept {
    if (m == 0 || n == 0) return;

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrVec = Blas3TileConfig::kRealMrVec;
    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
    const keel::usize mr = kMrVec * N;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const bool no_trans = (transa == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

    constexpr keel::usize max_mt_tdim = 4096;
    const keel::usize tdim = (side == MatrixSide::Left) ? m : n;
    const keel::usize odim = (side == MatrixSide::Left) ? n : m;
    if (!linalg_detail::in_parallel_team() && tdim <= max_mt_tdim) {
        const keel::usize odim_tiles = (side == MatrixSide::Left) ? ((n + nr - 1) / nr) : ((m + mr - 1) / mr);
        const keel::usize work = linalg_detail::gemm_work_units<R>(tdim, tdim, odim) / 2;
        const keel::u32 max_t =
            as<keel::u32>(keel::min(odim_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
        const keel::usize min_trmm_work = (odim >= 96) ? 1600000 : 2400000;
        const keel::usize trmm_per_thread = (odim >= 96) ? 550000 : 750000;
        const keel::u32 req_nt =
            ((tdim > 64 || odim > 64) && odim_tiles >= 2 && work >= min_trmm_work)
                ? linalg_detail::effective_threads(work, trmm_per_thread, max_t)
                : 1u;
        if (req_nt > 1u) {
            const keel::usize kc_step = (tdim <= 256) ? keel::min<keel::usize>(128, kc_block) : kc_block;
            if (side == MatrixSide::Left) {
                const keel::usize kc_alloc = keel::min(m, kc_step);
                const keel::usize m_pad = RoundUpSize<R>(m, mr);
                const keel::usize kc_pad = RoundUpSize<R>(kc_alloc, mr);
                const keel::usize tid0_nc_max = RoundUpSize<R>(((odim_tiles + req_nt - 1) / req_nt) * nr, nr);
                const keel::usize mc_l2 = 8 * mr;

                keel::ArenaTemp scratch = keel::get_scratch(nullptr);
                R* a_off_slab = scratch.alloc_slice<R>(m_pad * kc_alloc, 64).data();
                R* a_diag_slab = scratch.alloc_slice<R>(kc_pad * kc_alloc, 64).data();
                R* b_pack_tid0 = scratch.alloc_slice<R>(kc_alloc * tid0_nc_max, 64).data();

                linalg_detail::parallel_team(
                    req_nt, [&](keel::u32 tid, keel::u32 actual_nt, linalg_detail::TeamBarrier& bar) noexcept {
                        keel::u32 sense = 0u;
                        keel::usize jr_t0 = 0;
                        keel::usize jr_t1 = 0;
                        linalg_detail::split_range(odim_tiles, tid, actual_nt, jr_t0, jr_t1);
                        const bool has_cols = (jr_t0 < jr_t1);
                        const keel::usize j_beg = jr_t0 * nr;
                        const keel::usize nc_tid = has_cols ? keel::min((jr_t1 - jr_t0) * nr, n - j_beg) : 0;
                        const keel::usize nc_tid_pad = RoundUpSize<R>(nc_tid, nr);

                        keel::ArenaTemp tid_scratch{};
                        R* b_pack_priv = b_pack_tid0;
                        if (has_cols && (tid != 0u || nc_tid_pad > tid0_nc_max)) {
                            tid_scratch = keel::get_scratch(nullptr);
                            b_pack_priv = tid_scratch.alloc_slice<R>(kc_alloc * nc_tid_pad, 64).data();
                        }

                        for (keel::usize step_idx = 0;; ++step_idx) {
                            keel::usize pc = 0;
                            keel::usize kc = 0;
                            bool last_step = false;
                            if (op_upper) {
                                pc = step_idx * kc_step;
                                if (pc >= m) break;
                                kc = keel::min(kc_step, m - pc);
                                last_step = (pc + kc_step >= m);
                            } else {
                                const keel::usize consumed = step_idx * kc_step;
                                if (consumed >= m) break;
                                const keel::usize pc_end = m - consumed;
                                kc = keel::min(kc_step, pc_end);
                                pc = pc_end - kc;
                                last_step = (pc == 0);
                            }

                            const keel::usize off_i0 = op_upper ? 0 : (pc + kc);
                            const keel::usize off_m = op_upper ? pc : (m - off_i0);
                            const keel::usize off_tiles = (off_m + mr - 1) / mr;
                            keel::usize ot0 = 0;
                            keel::usize ot1 = 0;
                            linalg_detail::split_range(off_tiles, tid, actual_nt, ot0, ot1);
                            if (ot0 < ot1) {
                                const keel::usize ir_off = ot0 * mr;
                                const keel::usize mc_pack = keel::min((ot1 - ot0) * mr, off_m - ir_off);
                                const R* a_sub = no_trans ? (A + (off_i0 + ir_off) + pc * lda)
                                                          : (A + pc + (off_i0 + ir_off) * lda);
                                PackAReal<kMrVec>(mc_pack, kc, transa, a_sub, lda, a_off_slab + ir_off * kc);
                            }

                            const keel::usize diag_tiles = (kc + mr - 1) / mr;
                            keel::usize dt0 = 0;
                            keel::usize dt1 = 0;
                            linalg_detail::split_range(diag_tiles, tid, actual_nt, dt0, dt1);
                            for (keel::usize dt = dt0; dt < dt1; ++dt) {
                                const keel::usize ir = dt * mr;
                                const keel::usize cur_mr = keel::min(mr, kc - ir);
                                R* dst_diag = a_diag_slab + ir * kc;
                                if (op_upper) {
                                    const keel::usize k_active = kc - ir;
                                    PackTrmmDiagLeftRealStrip<kMrVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A, lda,
                                                                      dst_diag);
                                    if (k_active > cur_mr) {
                                        const keel::usize k_rem = k_active - cur_mr;
                                        const R* a_rem = no_trans ? (A + (pc + ir) + (pc + ir + cur_mr) * lda)
                                                                  : (A + (pc + ir + cur_mr) + (pc + ir) * lda);
                                        PackAReal<kMrVec>(cur_mr, k_rem, transa, a_rem, lda, dst_diag + cur_mr * mr);
                                    }
                                } else {
                                    if (ir > 0) {
                                        const R* a_pre =
                                            no_trans ? (A + (pc + ir) + pc * lda) : (A + pc + (pc + ir) * lda);
                                        PackAReal<kMrVec>(cur_mr, ir, transa, a_pre, lda, dst_diag);
                                    }
                                    PackTrmmDiagLeftRealStrip<kMrVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A, lda,
                                                                      dst_diag + ir * mr);
                                }
                            }

                            if (has_cols) {
                                PackBReal(kc, nc_tid, nr, MatrixTranspose::NoTrans, B + pc + j_beg * ldb, ldb,
                                          b_pack_priv);
                            }

                            bar.wait(sense);

                            if (has_cols) {
                                for (keel::usize ic = 0; ic < off_m; ic += mc_l2) {
                                    const keel::usize mc = keel::min(mc_l2, off_m - ic);
                                    for (keel::usize jr = 0; jr < nc_tid; jr += nr) {
                                        const keel::usize cur_nr = keel::min(nr, nc_tid - jr);
                                        const R* b_tile = b_pack_priv + jr * kc;
                                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                                            MicrokernelRealIsolated<kMrVec, kNr>(
                                                kc, cur_mr, cur_nr, alpha, a_off_slab + (ic + ir) * kc, b_tile, R(1),
                                                B + (off_i0 + ic + ir) + (j_beg + jr) * ldb, ldb);
                                        }
                                    }
                                }

                                for (keel::usize jr = 0; jr < nc_tid; jr += nr) {
                                    const keel::usize cur_nr = keel::min(nr, nc_tid - jr);
                                    const R* b_col_pack = b_pack_priv + jr * kc;
                                    for (keel::usize ir = 0; ir < kc; ir += mr) {
                                        const keel::usize cur_mr = keel::min(mr, kc - ir);
                                        const keel::usize k_active = op_upper ? (kc - ir) : (ir + cur_mr);
                                        const R* a_diag = a_diag_slab + ir * kc;
                                        const R* b_tile = op_upper ? (b_col_pack + ir * nr) : b_col_pack;
                                        MicrokernelRealIsolated<kMrVec, kNr>(k_active, cur_mr, cur_nr, alpha, a_diag, b_tile,
                                                                     R(0), B + (pc + ir) + (j_beg + jr) * ldb, ldb);
                                    }
                                }
                            }

                            if (!last_step) {
                                bar.wait(sense);
                            } else {
                                break;
                            }
                        }
                    });
                return;
            } else {
                const keel::usize kc_alloc = keel::min(n, kc_step);
                const keel::usize n_pad = RoundUpSize<R>(n, nr);
                const keel::usize kc_diag_pad = RoundUpSize<R>(kc_alloc, nr);
                const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);

                keel::ArenaTemp scratch = keel::get_scratch(nullptr);
                R* b_off_slab = scratch.alloc_slice<R>(kc_alloc * n_pad, 64).data();
                R* b_diag_slab = scratch.alloc_slice<R>(kc_alloc * kc_diag_pad, 64).data();
                R* a_pack_tid0 = scratch.alloc_slice<R>(mc_alloc_pad * kc_alloc, 64).data();

                linalg_detail::parallel_team(
                    req_nt, [&](keel::u32 tid, keel::u32 actual_nt, linalg_detail::TeamBarrier& bar) noexcept {
                        keel::u32 sense = 0u;
                        keel::usize ir_t0 = 0;
                        keel::usize ir_t1 = 0;
                        linalg_detail::split_range(odim_tiles, tid, actual_nt, ir_t0, ir_t1);
                        const bool has_rows = (ir_t0 < ir_t1);
                        const keel::usize i_beg = ir_t0 * mr;
                        const keel::usize mc_tid = has_rows ? keel::min((ir_t1 - ir_t0) * mr, m - i_beg) : 0;

                        keel::ArenaTemp tid_scratch{};
                        R* a_pack_priv = a_pack_tid0;
                        if (has_rows && tid != 0u) {
                            tid_scratch = keel::get_scratch(nullptr);
                            a_pack_priv = tid_scratch.alloc_slice<R>(mc_alloc_pad * kc_alloc, 64).data();
                        }

                        for (keel::usize step_idx = 0;; ++step_idx) {
                            keel::usize pc = 0;
                            keel::usize kc = 0;
                            bool last_step = false;
                            if (op_upper) {
                                const keel::usize consumed = step_idx * kc_step;
                                if (consumed >= n) break;
                                const keel::usize pc_end = n - consumed;
                                kc = keel::min(kc_step, pc_end);
                                pc = pc_end - kc;
                                last_step = (pc == 0);
                            } else {
                                pc = step_idx * kc_step;
                                if (pc >= n) break;
                                kc = keel::min(kc_step, n - pc);
                                last_step = (pc + kc_step >= n);
                            }

                            const keel::usize off_j0 = op_upper ? (pc + kc) : 0;
                            const keel::usize off_n = op_upper ? (n - off_j0) : pc;
                            const keel::usize off_tiles = (off_n + nr - 1) / nr;
                            keel::usize ot0 = 0;
                            keel::usize ot1 = 0;
                            linalg_detail::split_range(off_tiles, tid, actual_nt, ot0, ot1);
                            if (ot0 < ot1) {
                                const keel::usize jr_off = ot0 * nr;
                                const keel::usize nc_pack = keel::min((ot1 - ot0) * nr, off_n - jr_off);
                                const R* a_sub = no_trans ? (A + pc + (off_j0 + jr_off) * lda)
                                                          : (A + (off_j0 + jr_off) + pc * lda);
                                PackBReal(kc, nc_pack, nr, transa, a_sub, lda, b_off_slab + jr_off * kc);
                            }

                            const keel::usize diag_tiles = (kc + nr - 1) / nr;
                            keel::usize dt0 = 0;
                            keel::usize dt1 = 0;
                            linalg_detail::split_range(diag_tiles, tid, actual_nt, dt0, dt1);
                            for (keel::usize dt = dt0; dt < dt1; ++dt) {
                                const keel::usize jr = dt * nr;
                                const keel::usize cur_nr = keel::min(nr, kc - jr);
                                R* dst_jr = b_diag_slab + jr * kc;
                                if (op_upper) {
                                    if (jr > 0) {
                                        const R* a_pre =
                                            no_trans ? (A + pc + (pc + jr) * lda) : (A + (pc + jr) + pc * lda);
                                        PackBReal(jr, cur_nr, nr, transa, a_pre, lda, dst_jr);
                                    }
                                    PackTrmmDiagRightRealStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda,
                                                                    dst_jr + jr * nr);
                                } else {
                                    const keel::usize k_active = kc - jr;
                                    PackTrmmDiagRightRealStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda,
                                                                    dst_jr);
                                    if (k_active > cur_nr) {
                                        const keel::usize k_rem = k_active - cur_nr;
                                        const R* a_rem = no_trans ? (A + (pc + jr + cur_nr) + (pc + jr) * lda)
                                                                  : (A + (pc + jr) + (pc + jr + cur_nr) * lda);
                                        PackBReal(k_rem, cur_nr, nr, transa, a_rem, lda, dst_jr + cur_nr * nr);
                                    }
                                }
                            }

                            bar.wait(sense);

                            if (has_rows) {
                                for (keel::usize ic = 0; ic < mc_tid; ic += mc_block) {
                                    const keel::usize mc = keel::min(mc_block, mc_tid - ic);
                                    PackAReal<kMrVec>(mc, kc, MatrixTranspose::NoTrans, B + (i_beg + ic) + pc * ldb,
                                                      ldb, a_pack_priv);
                                    for (keel::usize jr = 0; jr < off_n; jr += nr) {
                                        const keel::usize cur_nr = keel::min(nr, off_n - jr);
                                        const R* b_tile = b_off_slab + jr * kc;
                                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                                            MicrokernelRealIsolated<kMrVec, kNr>(
                                                kc, cur_mr, cur_nr, alpha, a_pack_priv + ir * kc, b_tile, R(1),
                                                B + (i_beg + ic + ir) + (off_j0 + jr) * ldb, ldb);
                                        }
                                    }
                                    for (keel::usize jr = 0; jr < kc; jr += nr) {
                                        const keel::usize cur_nr = keel::min(nr, kc - jr);
                                        const keel::usize k_active = op_upper ? (jr + cur_nr) : (kc - jr);
                                        const R* b_tile = b_diag_slab + jr * kc;
                                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                                            const R* a_tile =
                                                op_upper ? (a_pack_priv + ir * kc) : (a_pack_priv + ir * kc + jr * mr);
                                            MicrokernelRealIsolated<kMrVec, kNr>(
                                                k_active, cur_mr, cur_nr, alpha, a_tile, b_tile, R(0),
                                                B + (i_beg + ic + ir) + (pc + jr) * ldb, ldb);
                                        }
                                    }
                                }
                            }

                            if (!last_step) {
                                bar.wait(sense);
                            } else {
                                break;
                            }
                        }
                    });
                return;
            }
        }
    }

    DualPackBuffer<R> pack_buf;
    if (side == MatrixSide::Left) {
        const keel::usize kc_alloc = keel::min(m, kc_block);
        const keel::usize kc_diag_pad = RoundUpSize<R>(kc_alloc, mr);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);
        pack_buf.init((mc_alloc_pad + kc_diag_pad) * kc_alloc, kc_alloc * nc_alloc_pad);
        R* a_pack = pack_buf.a_pack;
        R* a_diag_pack = a_pack + mc_alloc_pad * kc_alloc;
        R* b_pack = pack_buf.b_pack;

        if (op_upper) {
            for (keel::usize pc = 0; pc < m; pc += kc_block) {
                const keel::usize kc = keel::min(kc_block, m - pc);
                for (keel::usize ir = 0; ir < kc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, kc - ir);
                    const keel::usize k_active = kc - ir;
                    R* dst_diag = a_diag_pack + ir * kc;
                    PackTrmmDiagLeftRealStrip<kMrVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A, lda, dst_diag);
                    if (k_active > cur_mr) {
                        const keel::usize k_rem = k_active - cur_mr;
                        const R* a_rem = no_trans ? (A + (pc + ir) + (pc + ir + cur_mr) * lda)
                                                  : (A + (pc + ir + cur_mr) + (pc + ir) * lda);
                        PackAReal<kMrVec>(cur_mr, k_rem, transa, a_rem, lda, dst_diag + cur_mr * mr);
                    }
                }

                for (keel::usize jc = 0; jc < n; jc += nc_step) {
                    const keel::usize nc = keel::min(nc_step, n - jc);
                    PackBReal(kc, nc, nr, MatrixTranspose::NoTrans, B + pc + jc * ldb, ldb, b_pack);

                    for (keel::usize ic = 0; ic < pc; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, pc - ic);
                        const R* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAReal<kMrVec>(mc, kc, transa, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < nc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, nc - jr);
                        const R* b_col_pack = b_pack + jr * kc;
                        for (keel::usize ir = 0; ir < kc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, kc - ir);
                            const keel::usize k_active = kc - ir;
                            MicrokernelRealIsolated<kMrVec, kNr>(k_active, cur_mr, cur_nr, alpha, a_diag_pack + ir * kc,
                                                         b_col_pack + ir * nr, R(0), B + (pc + ir) + (jc + jr) * ldb,
                                                         ldb);
                        }
                    }
                }
            }
        } else {
            for (keel::usize pc_end = m; pc_end > 0;) {
                const keel::usize kc = keel::min(kc_block, pc_end);
                const keel::usize pc = pc_end - kc;
                pc_end = pc;

                for (keel::usize ir = 0; ir < kc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, kc - ir);
                    R* dst_diag = a_diag_pack + ir * kc;
                    if (ir > 0) {
                        const R* a_pre = no_trans ? (A + (pc + ir) + pc * lda) : (A + pc + (pc + ir) * lda);
                        PackAReal<kMrVec>(cur_mr, ir, transa, a_pre, lda, dst_diag);
                    }
                    PackTrmmDiagLeftRealStrip<kMrVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A, lda,
                                                      dst_diag + ir * mr);
                }

                for (keel::usize jc = 0; jc < n; jc += nc_step) {
                    const keel::usize nc = keel::min(nc_step, n - jc);
                    PackBReal(kc, nc, nr, MatrixTranspose::NoTrans, B + pc + jc * ldb, ldb, b_pack);

                    for (keel::usize ic = pc + kc; ic < m; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, m - ic);
                        const R* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAReal<kMrVec>(mc, kc, transa, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < nc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, nc - jr);
                        const R* b_col_pack = b_pack + jr * kc;
                        for (keel::usize ir = 0; ir < kc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, kc - ir);
                            const keel::usize k_active = ir + cur_mr;
                            MicrokernelRealIsolated<kMrVec, kNr>(k_active, cur_mr, cur_nr, alpha, a_diag_pack + ir * kc,
                                                         b_col_pack, R(0), B + (pc + ir) + (jc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        }
    } else {
        const keel::usize kc_alloc = keel::min(n, kc_block);
        const keel::usize kc_diag_pad = RoundUpSize<R>(kc_alloc, nr);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);
        pack_buf.init(mc_alloc_pad * kc_alloc, kc_alloc * (nc_alloc_pad + kc_diag_pad));
        R* a_pack = pack_buf.a_pack;
        R* b_pack = pack_buf.b_pack;
        R* b_diag_pack = b_pack + kc_alloc * nc_alloc_pad;

        if (op_upper) {
            for (keel::usize pc_end = n; pc_end > 0;) {
                const keel::usize kc = keel::min(kc_block, pc_end);
                const keel::usize pc = pc_end - kc;
                pc_end = pc;
                const keel::usize off_jc = pc + kc;
                const keel::usize off_n = n - off_jc;
                const bool single_off = (off_n > 0 && off_n <= nc_step);
                if (single_off) {
                    const R* a_sub = no_trans ? (A + pc + off_jc * lda) : (A + off_jc + pc * lda);
                    PackBReal(kc, off_n, nr, transa, a_sub, lda, b_pack);
                }
                for (keel::usize jr = 0; jr < kc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, kc - jr);
                    R* dst_jr = b_diag_pack + jr * kc;
                    if (jr > 0) {
                        const R* a_pre = no_trans ? (A + pc + (pc + jr) * lda) : (A + (pc + jr) + pc * lda);
                        PackBReal(jr, cur_nr, nr, transa, a_pre, lda, dst_jr);
                    }
                    PackTrmmDiagRightRealStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda, dst_jr + jr * nr);
                }

                for (keel::usize ic = 0; ic < m; ic += mc_block) {
                    const keel::usize mc = keel::min(mc_block, m - ic);
                    PackAReal<kMrVec>(mc, kc, MatrixTranspose::NoTrans, B + ic + pc * ldb, ldb, a_pack);
                    if (single_off) {
                        for (keel::usize jr = 0; jr < off_n; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, off_n - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (off_jc + jr) * ldb, ldb);
                            }
                        }
                    } else {
                        for (keel::usize jc = off_jc; jc < n; jc += nc_step) {
                            const keel::usize nc = keel::min(nc_step, n - jc);
                            const R* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                            PackBReal(kc, nc, nr, transa, a_sub, lda, b_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = b_pack + jr * kc;
                                for (keel::usize ir = 0; ir < mc; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                                    MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                                 R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                                }
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < kc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, kc - jr);
                        const keel::usize k_active = jr + cur_nr;
                        const R* b_tile = b_diag_pack + jr * kc;
                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                            MicrokernelRealIsolated<kMrVec, kNr>(k_active, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                         R(0), B + (ic + ir) + (pc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        } else {
            for (keel::usize pc = 0; pc < n; pc += kc_block) {
                const keel::usize kc = keel::min(kc_block, n - pc);
                const bool single_off = (pc > 0 && pc <= nc_step);
                if (single_off) {
                    const R* a_sub = no_trans ? (A + pc) : (A + pc * lda);
                    PackBReal(kc, pc, nr, transa, a_sub, lda, b_pack);
                }
                for (keel::usize jr = 0; jr < kc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, kc - jr);
                    const keel::usize k_active = kc - jr;
                    R* dst_jr = b_diag_pack + jr * kc;
                    PackTrmmDiagRightRealStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda, dst_jr);
                    if (k_active > cur_nr) {
                        const keel::usize k_rem = k_active - cur_nr;
                        const R* a_rem = no_trans ? (A + (pc + jr + cur_nr) + (pc + jr) * lda)
                                                  : (A + (pc + jr) + (pc + jr + cur_nr) * lda);
                        PackBReal(k_rem, cur_nr, nr, transa, a_rem, lda, dst_jr + cur_nr * nr);
                    }
                }

                for (keel::usize ic = 0; ic < m; ic += mc_block) {
                    const keel::usize mc = keel::min(mc_block, m - ic);
                    PackAReal<kMrVec>(mc, kc, MatrixTranspose::NoTrans, B + ic + pc * ldb, ldb, a_pack);
                    if (single_off) {
                        for (keel::usize jr = 0; jr < pc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, pc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + jr * ldb, ldb);
                            }
                        }
                    } else {
                        for (keel::usize jc = 0; jc < pc; jc += nc_step) {
                            const keel::usize nc = keel::min(nc_step, pc - jc);
                            const R* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                            PackBReal(kc, nc, nr, transa, a_sub, lda, b_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = b_pack + jr * kc;
                                for (keel::usize ir = 0; ir < mc; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                                    MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, alpha, a_pack + ir * kc, b_tile,
                                                                 R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                                }
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < kc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, kc - jr);
                        const keel::usize k_active = kc - jr;
                        const R* b_tile = b_diag_pack + jr * kc;
                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                            MicrokernelRealIsolated<kMrVec, kNr>(k_active, cur_mr, cur_nr, alpha, a_pack + ir * kc + jr * mr,
                                                         b_tile, R(0), B + (ic + ir) + (pc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        }
    }
}

template <ComplexScalar C>
HWY_NOINLINE void TrmmComplexKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag,
                                    keel::usize m, keel::usize n, C alpha, const C* A, keel::usize lda, C* B,
                                    keel::usize ldb) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return;

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = (kMrRealVec * N) / 2;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;
    const C zero_c(R(0), R(0));
    const C one_c(R(1), R(0));

    const bool no_trans = (transa == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;

    const keel::usize max_nc = nc_block + nc_block / 4;
    const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
    const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

    constexpr keel::usize max_mt_tdim = (sizeof(C) == 16) ? 2048 : 4096;
    const keel::usize tdim = (side == MatrixSide::Left) ? m : n;
    const keel::usize odim = (side == MatrixSide::Left) ? n : m;
    if (!linalg_detail::in_parallel_team() && tdim <= max_mt_tdim) {
        const keel::usize odim_tiles = (side == MatrixSide::Left) ? ((n + nr - 1) / nr) : ((m + mr - 1) / mr);
        const keel::usize work = linalg_detail::gemm_work_units<C>(tdim, tdim, odim) / 2;
        const keel::u32 max_t =
            as<keel::u32>(keel::min(odim_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
        const keel::usize min_trmm_work = (odim >= 96) ? 1600000 : 2400000;
        const keel::usize trmm_per_thread = (odim >= 96) ? 550000 : 750000;
        const keel::u32 req_nt =
            ((tdim > 64 || odim > 64) && odim_tiles >= 2 && work >= min_trmm_work)
                ? linalg_detail::effective_threads(work, trmm_per_thread, max_t)
                : 1u;
        if (req_nt > 1u) {
            const keel::usize kc_step = (tdim <= 256) ? keel::min<keel::usize>(128, kc_block) : kc_block;
            if (side == MatrixSide::Left) {
                const keel::usize kc_alloc = keel::min(m, kc_step);
                const keel::usize m_pad = RoundUpSize<R>(m, mr);
                const keel::usize kc_pad = RoundUpSize<R>(kc_alloc, mr);
                const keel::usize tid0_nc_max = RoundUpSize<R>(((odim_tiles + req_nt - 1) / req_nt) * nr, nr);
                const keel::usize mc_l2 = 8 * mr;

                keel::ArenaTemp scratch = keel::get_scratch(nullptr);
                R* a_off_slab = scratch.alloc_slice<R>(2 * m_pad * kc_alloc, 64).data();
                R* a_diag_slab = scratch.alloc_slice<R>(2 * kc_pad * kc_alloc, 64).data();
                R* b_pack_tid0 = scratch.alloc_slice<R>(2 * kc_alloc * tid0_nc_max, 64).data();

                linalg_detail::parallel_team(
                    req_nt, [&](keel::u32 tid, keel::u32 actual_nt, linalg_detail::TeamBarrier& bar) noexcept {
                        keel::u32 sense = 0u;
                        keel::usize jr_t0 = 0;
                        keel::usize jr_t1 = 0;
                        linalg_detail::split_range(odim_tiles, tid, actual_nt, jr_t0, jr_t1);
                        const bool has_cols = (jr_t0 < jr_t1);
                        const keel::usize j_beg = jr_t0 * nr;
                        const keel::usize nc_tid = has_cols ? keel::min((jr_t1 - jr_t0) * nr, n - j_beg) : 0;
                        const keel::usize nc_tid_pad = RoundUpSize<R>(nc_tid, nr);

                        keel::ArenaTemp tid_scratch{};
                        R* b_pack_priv = b_pack_tid0;
                        if (has_cols && (tid != 0u || nc_tid_pad > tid0_nc_max)) {
                            tid_scratch = keel::get_scratch(nullptr);
                            b_pack_priv = tid_scratch.alloc_slice<R>(2 * kc_alloc * nc_tid_pad, 64).data();
                        }

                        for (keel::usize step_idx = 0;; ++step_idx) {
                            keel::usize pc = 0;
                            keel::usize kc = 0;
                            bool last_step = false;
                            if (op_upper) {
                                pc = step_idx * kc_step;
                                if (pc >= m) break;
                                kc = keel::min(kc_step, m - pc);
                                last_step = (pc + kc_step >= m);
                            } else {
                                const keel::usize consumed = step_idx * kc_step;
                                if (consumed >= m) break;
                                const keel::usize pc_end = m - consumed;
                                kc = keel::min(kc_step, pc_end);
                                pc = pc_end - kc;
                                last_step = (pc == 0);
                            }

                            const keel::usize off_i0 = op_upper ? 0 : (pc + kc);
                            const keel::usize off_m = op_upper ? pc : (m - off_i0);
                            const keel::usize off_tiles = (off_m + mr - 1) / mr;
                            keel::usize ot0 = 0;
                            keel::usize ot1 = 0;
                            linalg_detail::split_range(off_tiles, tid, actual_nt, ot0, ot1);
                            if (ot0 < ot1) {
                                const keel::usize ir_off = ot0 * mr;
                                const keel::usize mc_pack = keel::min((ot1 - ot0) * mr, off_m - ir_off);
                                const C* a_sub = no_trans ? (A + (off_i0 + ir_off) + pc * lda)
                                                          : (A + pc + (off_i0 + ir_off) * lda);
                                PackAComplexInterleaved<kMrRealVec>(mc_pack, kc, transa, a_sub, lda,
                                                                    a_off_slab + 2 * ir_off * kc);
                            }

                            const keel::usize diag_tiles = (kc + mr - 1) / mr;
                            keel::usize dt0 = 0;
                            keel::usize dt1 = 0;
                            linalg_detail::split_range(diag_tiles, tid, actual_nt, dt0, dt1);
                            for (keel::usize dt = dt0; dt < dt1; ++dt) {
                                const keel::usize ir = dt * mr;
                                const keel::usize cur_mr = keel::min(mr, kc - ir);
                                R* dst_diag = a_diag_slab + 2 * ir * kc;
                                if (op_upper) {
                                    const keel::usize k_active = kc - ir;
                                    PackTrmmDiagLeftComplexStrip<kMrRealVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A,
                                                                             lda, dst_diag);
                                    if (k_active > cur_mr) {
                                        const keel::usize k_rem = k_active - cur_mr;
                                        const C* a_rem = no_trans ? (A + (pc + ir) + (pc + ir + cur_mr) * lda)
                                                                  : (A + (pc + ir + cur_mr) + (pc + ir) * lda);
                                        PackAComplexInterleaved<kMrRealVec>(cur_mr, k_rem, transa, a_rem, lda,
                                                                            dst_diag + 2 * cur_mr * mr);
                                    }
                                } else {
                                    if (ir > 0) {
                                        const C* a_pre =
                                            no_trans ? (A + (pc + ir) + pc * lda) : (A + pc + (pc + ir) * lda);
                                        PackAComplexInterleaved<kMrRealVec>(cur_mr, ir, transa, a_pre, lda, dst_diag);
                                    }
                                    PackTrmmDiagLeftComplexStrip<kMrRealVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A,
                                                                             lda, dst_diag + 2 * ir * mr);
                                }
                            }

                            if (has_cols) {
                                PackBComplex(kc, nc_tid, nr, MatrixTranspose::NoTrans, B + pc + j_beg * ldb, ldb,
                                             b_pack_priv);
                            }

                            bar.wait(sense);

                            if (has_cols) {
                                for (keel::usize ic = 0; ic < off_m; ic += mc_l2) {
                                    const keel::usize mc = keel::min(mc_l2, off_m - ic);
                                    for (keel::usize jr = 0; jr < nc_tid; jr += nr) {
                                        const keel::usize cur_nr = keel::min(nr, nc_tid - jr);
                                        const R* b_tile = b_pack_priv + 2 * jr * kc;
                                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                                kc, cur_mr, cur_nr, &alpha, a_off_slab + 2 * (ic + ir) * kc, b_tile,
                                                &one_c, B + (off_i0 + ic + ir) + (j_beg + jr) * ldb, ldb);
                                        }
                                    }
                                }

                                for (keel::usize jr = 0; jr < nc_tid; jr += nr) {
                                    const keel::usize cur_nr = keel::min(nr, nc_tid - jr);
                                    const R* b_col_pack = b_pack_priv + 2 * jr * kc;
                                    for (keel::usize ir = 0; ir < kc; ir += mr) {
                                        const keel::usize cur_mr = keel::min(mr, kc - ir);
                                        const keel::usize k_active = op_upper ? (kc - ir) : (ir + cur_mr);
                                        const R* a_diag = a_diag_slab + 2 * ir * kc;
                                        const R* b_tile = op_upper ? (b_col_pack + 2 * ir * nr) : b_col_pack;
                                        MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                            k_active, cur_mr, cur_nr, &alpha, a_diag, b_tile, &zero_c,
                                            B + (pc + ir) + (j_beg + jr) * ldb, ldb);
                                    }
                                }
                            }

                            if (!last_step) {
                                bar.wait(sense);
                            } else {
                                break;
                            }
                        }
                    });
                return;
            } else {
                const keel::usize kc_alloc = keel::min(n, kc_step);
                const keel::usize n_pad = RoundUpSize<R>(n, nr);
                const keel::usize kc_diag_pad = RoundUpSize<R>(kc_alloc, nr);
                const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);

                keel::ArenaTemp scratch = keel::get_scratch(nullptr);
                R* b_off_slab = scratch.alloc_slice<R>(2 * kc_alloc * n_pad, 64).data();
                R* b_diag_slab = scratch.alloc_slice<R>(2 * kc_alloc * kc_diag_pad, 64).data();
                R* a_pack_tid0 = scratch.alloc_slice<R>(2 * mc_alloc_pad * kc_alloc, 64).data();

                linalg_detail::parallel_team(
                    req_nt, [&](keel::u32 tid, keel::u32 actual_nt, linalg_detail::TeamBarrier& bar) noexcept {
                        keel::u32 sense = 0u;
                        keel::usize ir_t0 = 0;
                        keel::usize ir_t1 = 0;
                        linalg_detail::split_range(odim_tiles, tid, actual_nt, ir_t0, ir_t1);
                        const bool has_rows = (ir_t0 < ir_t1);
                        const keel::usize i_beg = ir_t0 * mr;
                        const keel::usize mc_tid = has_rows ? keel::min((ir_t1 - ir_t0) * mr, m - i_beg) : 0;

                        keel::ArenaTemp tid_scratch{};
                        R* a_pack_priv = a_pack_tid0;
                        if (has_rows && tid != 0u) {
                            tid_scratch = keel::get_scratch(nullptr);
                            a_pack_priv = tid_scratch.alloc_slice<R>(2 * mc_alloc_pad * kc_alloc, 64).data();
                        }

                        for (keel::usize step_idx = 0;; ++step_idx) {
                            keel::usize pc = 0;
                            keel::usize kc = 0;
                            bool last_step = false;
                            if (op_upper) {
                                const keel::usize consumed = step_idx * kc_step;
                                if (consumed >= n) break;
                                const keel::usize pc_end = n - consumed;
                                kc = keel::min(kc_step, pc_end);
                                pc = pc_end - kc;
                                last_step = (pc == 0);
                            } else {
                                pc = step_idx * kc_step;
                                if (pc >= n) break;
                                kc = keel::min(kc_step, n - pc);
                                last_step = (pc + kc_step >= n);
                            }

                            const keel::usize off_j0 = op_upper ? (pc + kc) : 0;
                            const keel::usize off_n = op_upper ? (n - off_j0) : pc;
                            const keel::usize off_tiles = (off_n + nr - 1) / nr;
                            keel::usize ot0 = 0;
                            keel::usize ot1 = 0;
                            linalg_detail::split_range(off_tiles, tid, actual_nt, ot0, ot1);
                            if (ot0 < ot1) {
                                const keel::usize jr_off = ot0 * nr;
                                const keel::usize nc_pack = keel::min((ot1 - ot0) * nr, off_n - jr_off);
                                const C* a_sub = no_trans ? (A + pc + (off_j0 + jr_off) * lda)
                                                          : (A + (off_j0 + jr_off) + pc * lda);
                                PackBComplex(kc, nc_pack, nr, transa, a_sub, lda, b_off_slab + 2 * jr_off * kc);
                            }

                            const keel::usize diag_tiles = (kc + nr - 1) / nr;
                            keel::usize dt0 = 0;
                            keel::usize dt1 = 0;
                            linalg_detail::split_range(diag_tiles, tid, actual_nt, dt0, dt1);
                            for (keel::usize dt = dt0; dt < dt1; ++dt) {
                                const keel::usize jr = dt * nr;
                                const keel::usize cur_nr = keel::min(nr, kc - jr);
                                R* dst_jr = b_diag_slab + 2 * jr * kc;
                                if (op_upper) {
                                    if (jr > 0) {
                                        const C* a_pre =
                                            no_trans ? (A + pc + (pc + jr) * lda) : (A + (pc + jr) + pc * lda);
                                        PackBComplex(jr, cur_nr, nr, transa, a_pre, lda, dst_jr);
                                    }
                                    PackTrmmDiagRightComplexStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda,
                                                                       dst_jr + 2 * jr * nr);
                                } else {
                                    const keel::usize k_active = kc - jr;
                                    PackTrmmDiagRightComplexStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda,
                                                                       dst_jr);
                                    if (k_active > cur_nr) {
                                        const keel::usize k_rem = k_active - cur_nr;
                                        const C* a_rem = no_trans ? (A + (pc + jr + cur_nr) + (pc + jr) * lda)
                                                                  : (A + (pc + jr) + (pc + jr + cur_nr) * lda);
                                        PackBComplex(k_rem, cur_nr, nr, transa, a_rem, lda, dst_jr + 2 * cur_nr * nr);
                                    }
                                }
                            }

                            bar.wait(sense);

                            if (has_rows) {
                                for (keel::usize ic = 0; ic < mc_tid; ic += mc_block) {
                                    const keel::usize mc = keel::min(mc_block, mc_tid - ic);
                                    PackAComplexInterleaved<kMrRealVec>(mc, kc, MatrixTranspose::NoTrans,
                                                                        B + (i_beg + ic) + pc * ldb, ldb, a_pack_priv);
                                    for (keel::usize jr = 0; jr < off_n; jr += nr) {
                                        const keel::usize cur_nr = keel::min(nr, off_n - jr);
                                        const R* b_tile = b_off_slab + 2 * jr * kc;
                                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                                kc, cur_mr, cur_nr, &alpha, a_pack_priv + 2 * ir * kc, b_tile, &one_c,
                                                B + (i_beg + ic + ir) + (off_j0 + jr) * ldb, ldb);
                                        }
                                    }
                                    for (keel::usize jr = 0; jr < kc; jr += nr) {
                                        const keel::usize cur_nr = keel::min(nr, kc - jr);
                                        const keel::usize k_active = op_upper ? (jr + cur_nr) : (kc - jr);
                                        const R* b_tile = b_diag_slab + 2 * jr * kc;
                                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                                            const R* a_tile = op_upper ? (a_pack_priv + 2 * ir * kc)
                                                                       : (a_pack_priv + 2 * ir * kc + 2 * jr * mr);
                                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                                k_active, cur_mr, cur_nr, &alpha, a_tile, b_tile, &zero_c,
                                                B + (i_beg + ic + ir) + (pc + jr) * ldb, ldb);
                                        }
                                    }
                                }
                            }

                            if (!last_step) {
                                bar.wait(sense);
                            } else {
                                break;
                            }
                        }
                    });
                return;
            }
        }
    }

    DualPackBuffer<R> pack_buf;
    if (side == MatrixSide::Left) {
        const keel::usize kc_alloc = keel::min(m, kc_block);
        const keel::usize kc_diag_pad = RoundUpSize<R>(kc_alloc, mr);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);
        pack_buf.init(2 * (mc_alloc_pad + kc_diag_pad) * kc_alloc, 2 * kc_alloc * nc_alloc_pad);
        R* a_pack = pack_buf.a_pack;
        R* a_diag_pack = a_pack + 2 * mc_alloc_pad * kc_alloc;
        R* b_pack = pack_buf.b_pack;

        if (op_upper) {
            for (keel::usize pc = 0; pc < m; pc += kc_block) {
                const keel::usize kc = keel::min(kc_block, m - pc);
                for (keel::usize ir = 0; ir < kc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, kc - ir);
                    const keel::usize k_active = kc - ir;
                    R* dst_diag = a_diag_pack + 2 * ir * kc;
                    PackTrmmDiagLeftComplexStrip<kMrRealVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A, lda, dst_diag);
                    if (k_active > cur_mr) {
                        const keel::usize k_rem = k_active - cur_mr;
                        const C* a_rem = no_trans ? (A + (pc + ir) + (pc + ir + cur_mr) * lda)
                                                  : (A + (pc + ir + cur_mr) + (pc + ir) * lda);
                        PackAComplexInterleaved<kMrRealVec>(cur_mr, k_rem, transa, a_rem, lda,
                                                            dst_diag + 2 * cur_mr * mr);
                    }
                }

                for (keel::usize jc = 0; jc < n; jc += nc_step) {
                    const keel::usize nc = keel::min(nc_step, n - jc);
                    PackBComplex(kc, nc, nr, MatrixTranspose::NoTrans, B + pc + jc * ldb, ldb, b_pack);

                    for (keel::usize ic = 0; ic < pc; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, pc - ic);
                        const C* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAComplexInterleaved<kMrRealVec>(mc, kc, transa, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha,
                                                                               a_pack + 2 * ir * kc, b_tile, &one_c,
                                                                               B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < nc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, nc - jr);
                        const R* b_col_pack = b_pack + 2 * jr * kc;
                        for (keel::usize ir = 0; ir < kc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, kc - ir);
                            const keel::usize k_active = kc - ir;
                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                k_active, cur_mr, cur_nr, &alpha, a_diag_pack + 2 * ir * kc, b_col_pack + 2 * ir * nr,
                                &zero_c, B + (pc + ir) + (jc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        } else {
            for (keel::usize pc_end = m; pc_end > 0;) {
                const keel::usize kc = keel::min(kc_block, pc_end);
                const keel::usize pc = pc_end - kc;
                pc_end = pc;

                for (keel::usize ir = 0; ir < kc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, kc - ir);
                    R* dst_diag = a_diag_pack + 2 * ir * kc;
                    if (ir > 0) {
                        const C* a_pre = no_trans ? (A + (pc + ir) + pc * lda) : (A + pc + (pc + ir) * lda);
                        PackAComplexInterleaved<kMrRealVec>(cur_mr, ir, transa, a_pre, lda, dst_diag);
                    }
                    PackTrmmDiagLeftComplexStrip<kMrRealVec>(uplo, transa, diag, pc + ir, cur_mr, mr, A, lda,
                                                             dst_diag + 2 * ir * mr);
                }

                for (keel::usize jc = 0; jc < n; jc += nc_step) {
                    const keel::usize nc = keel::min(nc_step, n - jc);
                    PackBComplex(kc, nc, nr, MatrixTranspose::NoTrans, B + pc + jc * ldb, ldb, b_pack);

                    for (keel::usize ic = pc + kc; ic < m; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, m - ic);
                        const C* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAComplexInterleaved<kMrRealVec>(mc, kc, transa, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(kc, cur_mr, cur_nr, &alpha,
                                                                               a_pack + 2 * ir * kc, b_tile, &one_c,
                                                                               B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < nc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, nc - jr);
                        const R* b_col_pack = b_pack + 2 * jr * kc;
                        for (keel::usize ir = 0; ir < kc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, kc - ir);
                            const keel::usize k_active = ir + cur_mr;
                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                k_active, cur_mr, cur_nr, &alpha, a_diag_pack + 2 * ir * kc, b_col_pack, &zero_c,
                                B + (pc + ir) + (jc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        }
    } else {
        const keel::usize kc_alloc = keel::min(n, kc_block);
        const keel::usize kc_diag_pad = RoundUpSize<R>(kc_alloc, nr);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);
        pack_buf.init(2 * mc_alloc_pad * kc_alloc, 2 * kc_alloc * (nc_alloc_pad + kc_diag_pad));
        R* a_pack = pack_buf.a_pack;
        R* b_pack = pack_buf.b_pack;
        R* b_diag_pack = b_pack + 2 * kc_alloc * nc_alloc_pad;

        if (op_upper) {
            for (keel::usize pc_end = n; pc_end > 0;) {
                const keel::usize kc = keel::min(kc_block, pc_end);
                const keel::usize pc = pc_end - kc;
                pc_end = pc;
                const keel::usize off_jc = pc + kc;
                const keel::usize off_n = n - off_jc;
                const bool single_off = (off_n > 0 && off_n <= nc_step);
                if (single_off) {
                    const C* a_sub = no_trans ? (A + pc + off_jc * lda) : (A + off_jc + pc * lda);
                    PackBComplex(kc, off_n, nr, transa, a_sub, lda, b_pack);
                }
                for (keel::usize jr = 0; jr < kc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, kc - jr);
                    R* dst_jr = b_diag_pack + 2 * jr * kc;
                    if (jr > 0) {
                        const C* a_pre = no_trans ? (A + pc + (pc + jr) * lda) : (A + (pc + jr) + pc * lda);
                        PackBComplex(jr, cur_nr, nr, transa, a_pre, lda, dst_jr);
                    }
                    PackTrmmDiagRightComplexStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda,
                                                       dst_jr + 2 * jr * nr);
                }

                for (keel::usize ic = 0; ic < m; ic += mc_block) {
                    const keel::usize mc = keel::min(mc_block, m - ic);
                    PackAComplexInterleaved<kMrRealVec>(mc, kc, MatrixTranspose::NoTrans, B + ic + pc * ldb, ldb,
                                                        a_pack);
                    if (single_off) {
                        for (keel::usize jr = 0; jr < off_n; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, off_n - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                    kc, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * kc, b_tile, &one_c,
                                    B + (ic + ir) + (off_jc + jr) * ldb, ldb);
                            }
                        }
                    } else {
                        for (keel::usize jc = off_jc; jc < n; jc += nc_step) {
                            const keel::usize nc = keel::min(nc_step, n - jc);
                            const C* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                            PackBComplex(kc, nc, nr, transa, a_sub, lda, b_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = b_pack + 2 * jr * kc;
                                for (keel::usize ir = 0; ir < mc; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        kc, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * kc, b_tile, &one_c,
                                        B + (ic + ir) + (jc + jr) * ldb, ldb);
                                }
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < kc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, kc - jr);
                        const keel::usize k_active = jr + cur_nr;
                        const R* b_tile = b_diag_pack + 2 * jr * kc;
                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(k_active, cur_mr, cur_nr, &alpha,
                                                                           a_pack + 2 * ir * kc, b_tile, &zero_c,
                                                                           B + (ic + ir) + (pc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        } else {
            for (keel::usize pc = 0; pc < n; pc += kc_block) {
                const keel::usize kc = keel::min(kc_block, n - pc);
                const bool single_off = (pc > 0 && pc <= nc_step);
                if (single_off) {
                    const C* a_sub = no_trans ? (A + pc) : (A + pc * lda);
                    PackBComplex(kc, pc, nr, transa, a_sub, lda, b_pack);
                }
                for (keel::usize jr = 0; jr < kc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, kc - jr);
                    const keel::usize k_active = kc - jr;
                    R* dst_jr = b_diag_pack + 2 * jr * kc;
                    PackTrmmDiagRightComplexStrip<kNr>(uplo, transa, diag, pc + jr, cur_nr, A, lda, dst_jr);
                    if (k_active > cur_nr) {
                        const keel::usize k_rem = k_active - cur_nr;
                        const C* a_rem = no_trans ? (A + (pc + jr + cur_nr) + (pc + jr) * lda)
                                                  : (A + (pc + jr) + (pc + jr + cur_nr) * lda);
                        PackBComplex(k_rem, cur_nr, nr, transa, a_rem, lda, dst_jr + 2 * cur_nr * nr);
                    }
                }

                for (keel::usize ic = 0; ic < m; ic += mc_block) {
                    const keel::usize mc = keel::min(mc_block, m - ic);
                    PackAComplexInterleaved<kMrRealVec>(mc, kc, MatrixTranspose::NoTrans, B + ic + pc * ldb, ldb,
                                                        a_pack);
                    if (single_off) {
                        for (keel::usize jr = 0; jr < pc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, pc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                    kc, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * kc, b_tile, &one_c,
                                    B + (ic + ir) + jr * ldb, ldb);
                            }
                        }
                    } else {
                        for (keel::usize jc = 0; jc < pc; jc += nc_step) {
                            const keel::usize nc = keel::min(nc_step, pc - jc);
                            const C* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                            PackBComplex(kc, nc, nr, transa, a_sub, lda, b_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = b_pack + 2 * jr * kc;
                                for (keel::usize ir = 0; ir < mc; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        kc, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * kc, b_tile, &one_c,
                                        B + (ic + ir) + (jc + jr) * ldb, ldb);
                                }
                            }
                        }
                    }

                    for (keel::usize jr = 0; jr < kc; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, kc - jr);
                        const keel::usize k_active = kc - jr;
                        const R* b_tile = b_diag_pack + 2 * jr * kc;
                        for (keel::usize ir = 0; ir < mc; ir += mr) {
                            const keel::usize cur_mr = keel::min(mr, mc - ir);
                            MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                k_active, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * kc + 2 * jr * mr, b_tile, &zero_c,
                                B + (ic + ir) + (pc + jr) * ldb, ldb);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// TRSM Blocked Real Kernel + SIMD Base Kernels
// ============================================================================

template <RealScalar R>
void TrsmBaseRealKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                        keel::usize n, const R* A, keel::usize lda, R* B, keel::usize ldb) noexcept {
    if (m == 0 || n == 0) return;
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool no_trans = (trans == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);

    alignas(64) R inv_d[64];
    const keel::usize kdim = (side == MatrixSide::Left) ? m : n;
    for (keel::usize k = 0; k < kdim; ++k) {
        inv_d[k] = is_unit ? R(1) : (R(1) / A[k + k * lda]);
    }

    if (side == MatrixSide::Left) {
        alignas(64) R ap[64 * 64];
        for (keel::usize k = 0; k < m; ++k) {
            R* dst = ap + k * m;
            if (!op_upper) {
                for (keel::usize i = k + 1; i < m; ++i) {
                    dst[i] = no_trans ? A[i + k * lda] : A[k + i * lda];
                }
            } else {
                for (keel::usize i = 0; i < k; ++i) {
                    dst[i] = no_trans ? A[i + k * lda] : A[k + i * lda];
                }
            }
        }

        if (N <= 16) {
            alignas(64) R w[64 * 32];
            const keel::usize s2 = 2 * N;
            keel::usize j0 = 0;
            for (; j0 + s2 <= n; j0 += s2) {
                for (keel::usize c = 0; c < s2; ++c) {
                    const R* bcol = B + (j0 + c) * ldb;
                    for (keel::usize i = 0; i < m; ++i) w[i * s2 + c] = bcol[i];
                }

                if (!op_upper) {
                    for (keel::usize k = 0; k < m; ++k) {
                        const R* col_a = ap + k * m;
                        auto vk0 = hn::Load(d, w + k * s2 + 0);
                        auto vk1 = hn::Load(d, w + k * s2 + N);
                        if (!is_unit) {
                            const auto vinv = hn::Set(d, inv_d[k]);
                            vk0 = hn::Mul(vk0, vinv);
                            vk1 = hn::Mul(vk1, vinv);
                            hn::Store(vk0, d, w + k * s2 + 0);
                            hn::Store(vk1, d, w + k * s2 + N);
                        }
                        for (keel::usize i = k + 1; i < m; ++i) {
                            const auto va = hn::Set(d, col_a[i]);
                            hn::Store(hn::NegMulAdd(va, vk0, hn::Load(d, w + i * s2 + 0)), d, w + i * s2 + 0);
                            hn::Store(hn::NegMulAdd(va, vk1, hn::Load(d, w + i * s2 + N)), d, w + i * s2 + N);
                        }
                    }
                } else {
                    for (keel::usize k = m; k-- > 0;) {
                        const R* col_a = ap + k * m;
                        auto vk0 = hn::Load(d, w + k * s2 + 0);
                        auto vk1 = hn::Load(d, w + k * s2 + N);
                        if (!is_unit) {
                            const auto vinv = hn::Set(d, inv_d[k]);
                            vk0 = hn::Mul(vk0, vinv);
                            vk1 = hn::Mul(vk1, vinv);
                            hn::Store(vk0, d, w + k * s2 + 0);
                            hn::Store(vk1, d, w + k * s2 + N);
                        }
                        for (keel::usize i = 0; i < k; ++i) {
                            const auto va = hn::Set(d, col_a[i]);
                            hn::Store(hn::NegMulAdd(va, vk0, hn::Load(d, w + i * s2 + 0)), d, w + i * s2 + 0);
                            hn::Store(hn::NegMulAdd(va, vk1, hn::Load(d, w + i * s2 + N)), d, w + i * s2 + N);
                        }
                    }
                }

                for (keel::usize c = 0; c < s2; ++c) {
                    R* bcol = B + (j0 + c) * ldb;
                    for (keel::usize i = 0; i < m; ++i) bcol[i] = w[i * s2 + c];
                }
            }

            for (; j0 < n; j0 += N) {
                const keel::usize cur_cols = keel::min(N, n - j0);
                for (keel::usize i = 0; i < m; ++i) {
                    R* wi = w + i * N;
                    for (keel::usize c = 0; c < cur_cols; ++c) wi[c] = B[i + (j0 + c) * ldb];
                    for (keel::usize c = cur_cols; c < N; ++c) wi[c] = R(0);
                }

                if (!op_upper) {
                    for (keel::usize k = 0; k < m; ++k) {
                        const R* col_a = ap + k * m;
                        auto vk = hn::Load(d, w + k * N);
                        if (!is_unit) {
                            vk = hn::Mul(vk, hn::Set(d, inv_d[k]));
                            hn::Store(vk, d, w + k * N);
                        }
                        for (keel::usize i = k + 1; i < m; ++i) {
                            const auto vi = hn::Load(d, w + i * N);
                            hn::Store(hn::NegMulAdd(hn::Set(d, col_a[i]), vk, vi), d, w + i * N);
                        }
                    }
                } else {
                    for (keel::usize k = m; k-- > 0;) {
                        const R* col_a = ap + k * m;
                        auto vk = hn::Load(d, w + k * N);
                        if (!is_unit) {
                            vk = hn::Mul(vk, hn::Set(d, inv_d[k]));
                            hn::Store(vk, d, w + k * N);
                        }
                        for (keel::usize i = 0; i < k; ++i) {
                            const auto vi = hn::Load(d, w + i * N);
                            hn::Store(hn::NegMulAdd(hn::Set(d, col_a[i]), vk, vi), d, w + i * N);
                        }
                    }
                }

                for (keel::usize c = 0; c < cur_cols; ++c) {
                    R* bcol = B + (j0 + c) * ldb;
                    for (keel::usize i = 0; i < m; ++i) bcol[i] = w[i * N + c];
                }
            }
        } else {
            for (keel::usize j = 0; j < n; ++j) {
                R* bcol = B + j * ldb;
                if (!op_upper) {
                    for (keel::usize k = 0; k < m; ++k) {
                        if (!is_unit) bcol[k] *= inv_d[k];
                        const R xk = bcol[k];
                        const R* col_a = ap + k * m;
                        for (keel::usize i = k + 1; i < m; ++i) bcol[i] -= col_a[i] * xk;
                    }
                } else {
                    for (keel::usize k = m; k-- > 0;) {
                        if (!is_unit) bcol[k] *= inv_d[k];
                        const R xk = bcol[k];
                        const R* col_a = ap + k * m;
                        for (keel::usize i = 0; i < k; ++i) bcol[i] -= col_a[i] * xk;
                    }
                }
            }
        }
    } else {
        auto update_cols = [&](keel::usize k, keel::usize j_beg, keel::usize j_end) HWY_ATTR {
            const R* kcol = B + k * ldb;
            R* kcol_mut = B + k * ldb;
            if (!is_unit && inv_d[k] != R(1)) {
                const auto vinv = hn::Set(d, inv_d[k]);
                keel::usize i = 0;
                for (; i + N <= m; i += N) {
                    hn::StoreU(hn::Mul(hn::LoadU(d, kcol_mut + i), vinv), d, kcol_mut + i);
                }
                for (; i < m; ++i) kcol_mut[i] *= inv_d[k];
            }
            keel::usize j = j_beg;
            for (; j + 4 <= j_end; j += 4) {
                const auto a0 = hn::Set(d, no_trans ? A[k + (j + 0) * lda] : A[(j + 0) + k * lda]);
                const auto a1 = hn::Set(d, no_trans ? A[k + (j + 1) * lda] : A[(j + 1) + k * lda]);
                const auto a2 = hn::Set(d, no_trans ? A[k + (j + 2) * lda] : A[(j + 2) + k * lda]);
                const auto a3 = hn::Set(d, no_trans ? A[k + (j + 3) * lda] : A[(j + 3) + k * lda]);
                R* c0 = B + (j + 0) * ldb;
                R* c1 = B + (j + 1) * ldb;
                R* c2 = B + (j + 2) * ldb;
                R* c3 = B + (j + 3) * ldb;
                keel::usize i = 0;
                for (; i + N <= m; i += N) {
                    const auto vk = hn::LoadU(d, kcol + i);
                    hn::StoreU(hn::NegMulAdd(a0, vk, hn::LoadU(d, c0 + i)), d, c0 + i);
                    hn::StoreU(hn::NegMulAdd(a1, vk, hn::LoadU(d, c1 + i)), d, c1 + i);
                    hn::StoreU(hn::NegMulAdd(a2, vk, hn::LoadU(d, c2 + i)), d, c2 + i);
                    hn::StoreU(hn::NegMulAdd(a3, vk, hn::LoadU(d, c3 + i)), d, c3 + i);
                }
                if (i < m) {
                    const R s0 = no_trans ? A[k + (j + 0) * lda] : A[(j + 0) + k * lda];
                    const R s1 = no_trans ? A[k + (j + 1) * lda] : A[(j + 1) + k * lda];
                    const R s2 = no_trans ? A[k + (j + 2) * lda] : A[(j + 2) + k * lda];
                    const R s3 = no_trans ? A[k + (j + 3) * lda] : A[(j + 3) + k * lda];
                    for (; i < m; ++i) {
                        const R kv = kcol[i];
                        c0[i] -= s0 * kv;
                        c1[i] -= s1 * kv;
                        c2[i] -= s2 * kv;
                        c3[i] -= s3 * kv;
                    }
                }
            }
            for (; j < j_end; ++j) {
                const R akj = no_trans ? A[k + j * lda] : A[j + k * lda];
                if (akj == R(0)) continue;
                const auto vaj = hn::Set(d, akj);
                R* cj = B + j * ldb;
                keel::usize i = 0;
                for (; i + N <= m; i += N) {
                    hn::StoreU(hn::NegMulAdd(vaj, hn::LoadU(d, kcol + i), hn::LoadU(d, cj + i)), d, cj + i);
                }
                for (; i < m; ++i) cj[i] -= akj * kcol[i];
            }
        };

        if (op_upper) {
            for (keel::usize k = 0; k < n; ++k) update_cols(k, k + 1, n);
        } else {
            for (keel::usize k = n; k-- > 0;) update_cols(k, 0, k);
        }
    }
}

template <ComplexScalar C>
void TrsmBaseComplexKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                           keel::usize n, const C* A, keel::usize lda, C* B, keel::usize ldb) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return;
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool no_trans = (trans == MatrixTranspose::NoTrans);
    const bool is_conj = (trans == MatrixTranspose::ConjTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);

    alignas(64) R inv_r[32];
    alignas(64) R inv_i[32];
    const keel::usize kdim = (side == MatrixSide::Left) ? m : n;
    for (keel::usize k = 0; k < kdim; ++k) {
        if (is_unit) {
            inv_r[k] = R(1);
            inv_i[k] = R(0);
        } else {
            const C dk = C(R(1), R(0)) / ConjIf(A[k + k * lda], !no_trans && is_conj);
            inv_r[k] = dk.real();
            inv_i[k] = dk.imag();
        }
    }

    if (side == MatrixSide::Left) {
        alignas(64) R ar[32 * 32];
        alignas(64) R ai[32 * 32];
        for (keel::usize k = 0; k < m; ++k) {
            R* dstr = ar + k * m;
            R* dsti = ai + k * m;
            if (!op_upper) {
                for (keel::usize i = k + 1; i < m; ++i) {
                    const C val = ConjIf(no_trans ? A[i + k * lda] : A[k + i * lda], !no_trans && is_conj);
                    dstr[i] = val.real();
                    dsti[i] = val.imag();
                }
            } else {
                for (keel::usize i = 0; i < k; ++i) {
                    const C val = ConjIf(no_trans ? A[i + k * lda] : A[k + i * lda], !no_trans && is_conj);
                    dstr[i] = val.real();
                    dsti[i] = val.imag();
                }
            }
        }

        if (N <= 16) {
            alignas(64) R wr[32 * 16];
            alignas(64) R wi[32 * 16];
            for (keel::usize j0 = 0; j0 < n; j0 += N) {
                const keel::usize cur_cols = keel::min(N, n - j0);
                for (keel::usize i = 0; i < m; ++i) {
                    R* wri = wr + i * N;
                    R* wii = wi + i * N;
                    for (keel::usize c = 0; c < cur_cols; ++c) {
                        const C val = B[i + (j0 + c) * ldb];
                        wri[c] = val.real();
                        wii[c] = val.imag();
                    }
                    for (keel::usize c = cur_cols; c < N; ++c) {
                        wri[c] = R(0);
                        wii[c] = R(0);
                    }
                }

                auto step_k = [&](keel::usize k, keel::usize i_beg, keel::usize i_end) HWY_ATTR {
                    auto xkr = hn::Load(d, wr + k * N);
                    auto xki = hn::Load(d, wi + k * N);
                    if (!is_unit) {
                        const auto dr = hn::Set(d, inv_r[k]);
                        const auto di = hn::Set(d, inv_i[k]);
                        const auto nxr = hn::NegMulAdd(xki, di, hn::Mul(xkr, dr));
                        const auto nxi = hn::MulAdd(xki, dr, hn::Mul(xkr, di));
                        xkr = nxr;
                        xki = nxi;
                        hn::Store(xkr, d, wr + k * N);
                        hn::Store(xki, d, wi + k * N);
                    }
                    const R* col_ar = ar + k * m;
                    const R* col_ai = ai + k * m;
                    for (keel::usize i = i_beg; i < i_end; ++i) {
                        const auto var = hn::Set(d, col_ar[i]);
                        const auto vai = hn::Set(d, col_ai[i]);
                        auto vir = hn::Load(d, wr + i * N);
                        auto vii = hn::Load(d, wi + i * N);
                        vir = hn::NegMulAdd(var, xkr, vir);
                        vir = hn::MulAdd(vai, xki, vir);
                        vii = hn::NegMulAdd(var, xki, vii);
                        vii = hn::NegMulAdd(vai, xkr, vii);
                        hn::Store(vir, d, wr + i * N);
                        hn::Store(vii, d, wi + i * N);
                    }
                };

                if (!op_upper) {
                    for (keel::usize k = 0; k < m; ++k) step_k(k, k + 1, m);
                } else {
                    for (keel::usize k = m; k-- > 0;) step_k(k, 0, k);
                }

                for (keel::usize c = 0; c < cur_cols; ++c) {
                    C* bcol = B + (j0 + c) * ldb;
                    for (keel::usize i = 0; i < m; ++i) bcol[i] = C(wr[i * N + c], wi[i * N + c]);
                }
            }
        } else {
            for (keel::usize j = 0; j < n; ++j) {
                C* bcol = B + j * ldb;
                if (!op_upper) {
                    for (keel::usize k = 0; k < m; ++k) {
                        if (!is_unit) bcol[k] *= C(inv_r[k], inv_i[k]);
                        const C xk = bcol[k];
                        const R* col_ar = ar + k * m;
                        const R* col_ai = ai + k * m;
                        for (keel::usize i = k + 1; i < m; ++i) bcol[i] -= C(col_ar[i], col_ai[i]) * xk;
                    }
                } else {
                    for (keel::usize k = m; k-- > 0;) {
                        if (!is_unit) bcol[k] *= C(inv_r[k], inv_i[k]);
                        const C xk = bcol[k];
                        const R* col_ar = ar + k * m;
                        const R* col_ai = ai + k * m;
                        for (keel::usize i = 0; i < k; ++i) bcol[i] -= C(col_ar[i], col_ai[i]) * xk;
                    }
                }
            }
        }
    } else {
        alignas(64) R neg_pos_arr[64];
        const bool simd_cmul = (N >= 2 && N <= 64);
        if (simd_cmul) {
            for (keel::usize s = 0; s < N; s += 2) {
                neg_pos_arr[s + 0] = R(-1);
                neg_pos_arr[s + 1] = R(1);
            }
        }
        const keel::usize cplx_per_vec = N / 2;

        auto update_cols = [&](keel::usize k, keel::usize j_beg, keel::usize j_end) HWY_ATTR {
            C* kcol = B + k * ldb;
            if (!is_unit) {
                const C dk(inv_r[k], inv_i[k]);
                if (dk != C(R(1), R(0))) {
                    keel::linalg::blas::scal(m, dk, kcol);
                }
            }
            if (simd_cmul && cplx_per_vec >= 1) {
                const auto v_neg_pos = hn::Load(d, neg_pos_arr);
                const R* kcol_r = reinterpret_cast<const R*>(kcol);
                for (keel::usize j = j_beg; j < j_end; ++j) {
                    const C akj = ConjIf(no_trans ? A[k + j * lda] : A[j + k * lda], !no_trans && is_conj);
                    if (akj == C(R(0), R(0))) continue;
                    const auto v_ar = hn::Set(d, -akj.real());
                    const auto v_ai = hn::Mul(hn::Set(d, -akj.imag()), v_neg_pos);
                    C* cj = B + j * ldb;
                    R* cj_r = reinterpret_cast<R*>(cj);
                    keel::usize i = 0;
                    for (; i + cplx_per_vec <= m; i += cplx_per_vec) {
                        const auto xk = hn::LoadU(d, kcol_r + 2 * i);
                        const auto yj = hn::LoadU(d, cj_r + 2 * i);
                        const auto prod = hn::MulAdd(hn::Reverse2(d, xk), v_ai, hn::Mul(xk, v_ar));
                        hn::StoreU(hn::Add(yj, prod), d, cj_r + 2 * i);
                    }
                    for (; i < m; ++i) cj[i] -= akj * kcol[i];
                }
            } else {
                for (keel::usize j = j_beg; j < j_end; ++j) {
                    const C akj = ConjIf(no_trans ? A[k + j * lda] : A[j + k * lda], !no_trans && is_conj);
                    if (akj == C(R(0), R(0))) continue;
                    keel::linalg::blas::axpy(m, -akj, kcol, B + j * ldb);
                }
            }
        };

        if (op_upper) {
            for (keel::usize k = 0; k < n; ++k) update_cols(k, k + 1, n);
        } else {
            for (keel::usize k = n; k-- > 0;) update_cols(k, 0, k);
        }
    }
}

#if HWY_ARCH_X86 && defined(HWY_AVX2) && HWY_TARGET <= HWY_AVX2
template <class D>
HWY_INLINE void Transpose8x8F32(D d8, hn::Vec<D>& c0, hn::Vec<D>& c1, hn::Vec<D>& c2, hn::Vec<D>& c3, hn::Vec<D>& c4,
                                hn::Vec<D>& c5, hn::Vec<D>& c6, hn::Vec<D>& c7) noexcept {
    const hn::Repartition<keel::f64, D> d64;
    const auto t0 = hn::InterleaveLower(d8, c0, c1);
    const auto t1 = hn::InterleaveUpper(d8, c0, c1);
    const auto t2 = hn::InterleaveLower(d8, c2, c3);
    const auto t3 = hn::InterleaveUpper(d8, c2, c3);
    const auto t4 = hn::InterleaveLower(d8, c4, c5);
    const auto t5 = hn::InterleaveUpper(d8, c4, c5);
    const auto t6 = hn::InterleaveLower(d8, c6, c7);
    const auto t7 = hn::InterleaveUpper(d8, c6, c7);

    const auto u0 = hn::BitCast(d8, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t2)));
    const auto u1 = hn::BitCast(d8, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t2)));
    const auto u2 = hn::BitCast(d8, hn::InterleaveLower(d64, hn::BitCast(d64, t1), hn::BitCast(d64, t3)));
    const auto u3 = hn::BitCast(d8, hn::InterleaveUpper(d64, hn::BitCast(d64, t1), hn::BitCast(d64, t3)));
    const auto u4 = hn::BitCast(d8, hn::InterleaveLower(d64, hn::BitCast(d64, t4), hn::BitCast(d64, t6)));
    const auto u5 = hn::BitCast(d8, hn::InterleaveUpper(d64, hn::BitCast(d64, t4), hn::BitCast(d64, t6)));
    const auto u6 = hn::BitCast(d8, hn::InterleaveLower(d64, hn::BitCast(d64, t5), hn::BitCast(d64, t7)));
    const auto u7 = hn::BitCast(d8, hn::InterleaveUpper(d64, hn::BitCast(d64, t5), hn::BitCast(d64, t7)));

    c0 = hn::ConcatLowerLower(d8, u4, u0);
    c1 = hn::ConcatLowerLower(d8, u5, u1);
    c2 = hn::ConcatLowerLower(d8, u6, u2);
    c3 = hn::ConcatLowerLower(d8, u7, u3);
    c4 = hn::ConcatUpperUpper(d8, u4, u0);
    c5 = hn::ConcatUpperUpper(d8, u5, u1);
    c6 = hn::ConcatUpperUpper(d8, u6, u2);
    c7 = hn::ConcatUpperUpper(d8, u7, u3);
}

template <bool kOpUpper, class D>
HWY_INLINE void Solve8x8InRegF32(D d8, bool is_unit, const keel::f32* inv_d, const keel::f32* ap, keel::usize ap_stride,
                                  hn::Vec<D> r[8]) noexcept {
    if constexpr (!kOpUpper) {
        for (keel::usize k = 0; k < 8; ++k) {
            if (!is_unit) {
                r[k] = hn::Mul(r[k], hn::Set(d8, inv_d[k]));
            }
            const keel::f32* col_a = ap + k * ap_stride;
            for (keel::usize i = k + 1; i < 8; ++i) {
                r[i] = hn::NegMulAdd(hn::Set(d8, col_a[i]), r[k], r[i]);
            }
        }
    } else {
        for (keel::usize k = 8; k-- > 0;) {
            if (!is_unit) {
                r[k] = hn::Mul(r[k], hn::Set(d8, inv_d[k]));
            }
            const keel::f32* col_a = ap + k * ap_stride;
            for (keel::usize i = 0; i < k; ++i) {
                r[i] = hn::NegMulAdd(hn::Set(d8, col_a[i]), r[k], r[i]);
            }
        }
    }
}

template <class D>
HWY_INLINE void Transpose4x4F64(D d4, hn::Vec<D>& c0, hn::Vec<D>& c1, hn::Vec<D>& c2, hn::Vec<D>& c3) noexcept {
    const auto u0 = hn::InterleaveLower(d4, c0, c1);
    const auto u1 = hn::InterleaveUpper(d4, c0, c1);
    const auto u2 = hn::InterleaveLower(d4, c2, c3);
    const auto u3 = hn::InterleaveUpper(d4, c2, c3);

    c0 = hn::ConcatLowerLower(d4, u2, u0);
    c1 = hn::ConcatLowerLower(d4, u3, u1);
    c2 = hn::ConcatUpperUpper(d4, u2, u0);
    c3 = hn::ConcatUpperUpper(d4, u3, u1);
}

template <bool kOpUpper, class D>
HWY_INLINE void Solve4x4InRegF64(D d4, bool is_unit, const keel::f64* inv_d, const keel::f64* ap, keel::usize ap_stride,
                                  hn::Vec<D> r[4]) noexcept {
    if constexpr (!kOpUpper) {
        for (keel::usize k = 0; k < 4; ++k) {
            if (!is_unit) {
                r[k] = hn::Mul(r[k], hn::Set(d4, inv_d[k]));
            }
            const keel::f64* col_a = ap + k * ap_stride;
            for (keel::usize i = k + 1; i < 4; ++i) {
                r[i] = hn::NegMulAdd(hn::Set(d4, col_a[i]), r[k], r[i]);
            }
        }
    } else {
        for (keel::usize k = 4; k-- > 0;) {
            if (!is_unit) {
                r[k] = hn::Mul(r[k], hn::Set(d4, inv_d[k]));
            }
            const keel::f64* col_a = ap + k * ap_stride;
            for (keel::usize i = 0; i < k; ++i) {
                r[i] = hn::NegMulAdd(hn::Set(d4, col_a[i]), r[k], r[i]);
            }
        }
    }
}
#endif // HWY_ARCH_X86 && defined(HWY_AVX2) && HWY_TARGET <= HWY_AVX2

template <RealScalar R>
HWY_INLINE void TrsmPrepareDiagLeftReal(bool op_upper, bool no_trans, bool is_unit, keel::usize m_sub, const R* A_sub,
                                        keel::usize lda, R* inv_d, R* ap) noexcept {
    for (keel::usize k = 0; k < m_sub; ++k) {
        inv_d[k] = is_unit ? R(1) : (R(1) / A_sub[k + k * lda]);
        R* dst = ap + k * m_sub;
        if (!op_upper) {
            for (keel::usize i = k + 1; i < m_sub; ++i) {
                dst[i] = no_trans ? A_sub[i + k * lda] : A_sub[k + i * lda];
            }
        } else {
            for (keel::usize i = 0; i < k; ++i) {
                dst[i] = no_trans ? A_sub[i + k * lda] : A_sub[k + i * lda];
            }
        }
    }
}

template <RealScalar R>
HWY_INLINE void TrsmSmallLeftPrepackedReal(bool op_upper, bool is_unit, keel::usize m_sub, keel::usize n_sub,
                                           const R* inv_d, const R* ap, R* B_sub, keel::usize ldb) noexcept {
    if (m_sub == 0 || n_sub == 0) return;
    keel::usize j0 = 0;

#if HWY_ARCH_X86 && defined(HWY_AVX2) && HWY_TARGET <= HWY_AVX2
    if constexpr (SameAs<R, keel::f32>) {
        if (m_sub == 16 || m_sub == 8) {
            const hn::FixedTag<keel::f32, 8> d8;
            if (m_sub == 8) {
                for (; j0 + 8 <= n_sub; j0 += 8) {
                    hn::Vec<decltype(d8)> r[8];
                    for (keel::usize c = 0; c < 8; ++c) r[c] = hn::LoadU(d8, B_sub + (j0 + c) * ldb);
                    Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                    if (op_upper) {
                        Solve8x8InRegF32<true>(d8, is_unit, inv_d, ap, 8, r);
                    } else {
                        Solve8x8InRegF32<false>(d8, is_unit, inv_d, ap, 8, r);
                    }
                    Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                    for (keel::usize c = 0; c < 8; ++c) hn::StoreU(r[c], d8, B_sub + (j0 + c) * ldb);
                }
            } else {
                alignas(64) keel::f32 w_half[64];
                for (; j0 + 8 <= n_sub; j0 += 8) {
                    if (!op_upper) {
                        hn::Vec<decltype(d8)> r[8];
                        for (keel::usize c = 0; c < 8; ++c) r[c] = hn::LoadU(d8, B_sub + (j0 + c) * ldb);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        Solve8x8InRegF32<false>(d8, is_unit, inv_d, ap, 16, r);
                        for (keel::usize k = 0; k < 8; ++k) hn::Store(r[k], d8, w_half + k * 8);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        for (keel::usize c = 0; c < 8; ++c) hn::StoreU(r[c], d8, B_sub + (j0 + c) * ldb);

                        for (keel::usize c = 0; c < 8; ++c) r[c] = hn::LoadU(d8, B_sub + 8 + (j0 + c) * ldb);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        for (keel::usize k = 0; k < 8; ++k) {
                            const auto vk = hn::Load(d8, w_half + k * 8);
                            const keel::f32* col_a = ap + k * 16 + 8;
                            for (keel::usize i = 0; i < 8; ++i) {
                                r[i] = hn::NegMulAdd(hn::Set(d8, col_a[i]), vk, r[i]);
                            }
                        }
                        Solve8x8InRegF32<false>(d8, is_unit, inv_d + 8, ap + 8 * 16 + 8, 16, r);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        for (keel::usize c = 0; c < 8; ++c) hn::StoreU(r[c], d8, B_sub + 8 + (j0 + c) * ldb);
                    } else {
                        hn::Vec<decltype(d8)> r[8];
                        for (keel::usize c = 0; c < 8; ++c) r[c] = hn::LoadU(d8, B_sub + 8 + (j0 + c) * ldb);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        Solve8x8InRegF32<true>(d8, is_unit, inv_d + 8, ap + 8 * 16 + 8, 16, r);
                        for (keel::usize k = 0; k < 8; ++k) hn::Store(r[k], d8, w_half + k * 8);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        for (keel::usize c = 0; c < 8; ++c) hn::StoreU(r[c], d8, B_sub + 8 + (j0 + c) * ldb);

                        for (keel::usize c = 0; c < 8; ++c) r[c] = hn::LoadU(d8, B_sub + (j0 + c) * ldb);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        for (keel::usize k = 0; k < 8; ++k) {
                            const auto vk = hn::Load(d8, w_half + k * 8);
                            const keel::f32* col_a = ap + (8 + k) * 16;
                            for (keel::usize i = 0; i < 8; ++i) {
                                r[i] = hn::NegMulAdd(hn::Set(d8, col_a[i]), vk, r[i]);
                            }
                        }
                        Solve8x8InRegF32<true>(d8, is_unit, inv_d, ap, 16, r);
                        Transpose8x8F32(d8, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                        for (keel::usize c = 0; c < 8; ++c) hn::StoreU(r[c], d8, B_sub + (j0 + c) * ldb);
                    }
                }
            }
        }
    } else if constexpr (SameAs<R, keel::f64>) {
        if (m_sub == 8 || m_sub == 4) {
            const hn::FixedTag<keel::f64, 4> d4;
            if (m_sub == 4) {
                for (; j0 + 4 <= n_sub; j0 += 4) {
                    hn::Vec<decltype(d4)> r[4];
                    for (keel::usize c = 0; c < 4; ++c) r[c] = hn::LoadU(d4, B_sub + (j0 + c) * ldb);
                    Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                    if (op_upper) {
                        Solve4x4InRegF64<true>(d4, is_unit, inv_d, ap, 4, r);
                    } else {
                        Solve4x4InRegF64<false>(d4, is_unit, inv_d, ap, 4, r);
                    }
                    Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                    for (keel::usize c = 0; c < 4; ++c) hn::StoreU(r[c], d4, B_sub + (j0 + c) * ldb);
                }
            } else {
                alignas(64) keel::f64 w_half[16];
                for (; j0 + 4 <= n_sub; j0 += 4) {
                    if (!op_upper) {
                        hn::Vec<decltype(d4)> r[4];
                        for (keel::usize c = 0; c < 4; ++c) r[c] = hn::LoadU(d4, B_sub + (j0 + c) * ldb);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        Solve4x4InRegF64<false>(d4, is_unit, inv_d, ap, 8, r);
                        for (keel::usize k = 0; k < 4; ++k) hn::Store(r[k], d4, w_half + k * 4);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        for (keel::usize c = 0; c < 4; ++c) hn::StoreU(r[c], d4, B_sub + (j0 + c) * ldb);

                        for (keel::usize c = 0; c < 4; ++c) r[c] = hn::LoadU(d4, B_sub + 4 + (j0 + c) * ldb);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        for (keel::usize k = 0; k < 4; ++k) {
                            const auto vk = hn::Load(d4, w_half + k * 4);
                            const keel::f64* col_a = ap + k * 8 + 4;
                            for (keel::usize i = 0; i < 4; ++i) {
                                r[i] = hn::NegMulAdd(hn::Set(d4, col_a[i]), vk, r[i]);
                            }
                        }
                        Solve4x4InRegF64<false>(d4, is_unit, inv_d + 4, ap + 4 * 8 + 4, 8, r);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        for (keel::usize c = 0; c < 4; ++c) hn::StoreU(r[c], d4, B_sub + 4 + (j0 + c) * ldb);
                    } else {
                        hn::Vec<decltype(d4)> r[4];
                        for (keel::usize c = 0; c < 4; ++c) r[c] = hn::LoadU(d4, B_sub + 4 + (j0 + c) * ldb);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        Solve4x4InRegF64<true>(d4, is_unit, inv_d + 4, ap + 4 * 8 + 4, 8, r);
                        for (keel::usize k = 0; k < 4; ++k) hn::Store(r[k], d4, w_half + k * 4);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        for (keel::usize c = 0; c < 4; ++c) hn::StoreU(r[c], d4, B_sub + 4 + (j0 + c) * ldb);

                        for (keel::usize c = 0; c < 4; ++c) r[c] = hn::LoadU(d4, B_sub + (j0 + c) * ldb);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        for (keel::usize k = 0; k < 4; ++k) {
                            const auto vk = hn::Load(d4, w_half + k * 4);
                            const keel::f64* col_a = ap + (4 + k) * 8;
                            for (keel::usize i = 0; i < 4; ++i) {
                                r[i] = hn::NegMulAdd(hn::Set(d4, col_a[i]), vk, r[i]);
                            }
                        }
                        Solve4x4InRegF64<true>(d4, is_unit, inv_d, ap, 8, r);
                        Transpose4x4F64(d4, r[0], r[1], r[2], r[3]);
                        for (keel::usize c = 0; c < 4; ++c) hn::StoreU(r[c], d4, B_sub + (j0 + c) * ldb);
                    }
                }
            }
        }
    }
#endif // HWY_ARCH_X86 && defined(HWY_AVX2) && HWY_TARGET <= HWY_AVX2

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    if (j0 < n_sub && N <= 16) {
        alignas(64) R w[64 * 16];
        for (; j0 < n_sub; j0 += N) {
            const keel::usize cur_cols = keel::min(N, n_sub - j0);
            for (keel::usize i = 0; i < m_sub; ++i) {
                R* wi = w + i * N;
                for (keel::usize c = 0; c < cur_cols; ++c) wi[c] = B_sub[i + (j0 + c) * ldb];
                for (keel::usize c = cur_cols; c < N; ++c) wi[c] = R(0);
            }
            if (!op_upper) {
                for (keel::usize k = 0; k < m_sub; ++k) {
                    const R* col_a = ap + k * m_sub;
                    auto vk = hn::Load(d, w + k * N);
                    if (!is_unit) {
                        vk = hn::Mul(vk, hn::Set(d, inv_d[k]));
                        hn::Store(vk, d, w + k * N);
                    }
                    for (keel::usize i = k + 1; i < m_sub; ++i) {
                        const auto vi = hn::Load(d, w + i * N);
                        hn::Store(hn::NegMulAdd(hn::Set(d, col_a[i]), vk, vi), d, w + i * N);
                    }
                }
            } else {
                for (keel::usize k = m_sub; k-- > 0;) {
                    const R* col_a = ap + k * m_sub;
                    auto vk = hn::Load(d, w + k * N);
                    if (!is_unit) {
                        vk = hn::Mul(vk, hn::Set(d, inv_d[k]));
                        hn::Store(vk, d, w + k * N);
                    }
                    for (keel::usize i = 0; i < k; ++i) {
                        const auto vi = hn::Load(d, w + i * N);
                        hn::Store(hn::NegMulAdd(hn::Set(d, col_a[i]), vk, vi), d, w + i * N);
                    }
                }
            }
            for (keel::usize c = 0; c < cur_cols; ++c) {
                R* bcol = B_sub + (j0 + c) * ldb;
                for (keel::usize i = 0; i < m_sub; ++i) bcol[i] = w[i * N + c];
            }
        }
    } else {
        for (; j0 < n_sub; ++j0) {
            R* bcol = B_sub + j0 * ldb;
            if (!op_upper) {
                for (keel::usize k = 0; k < m_sub; ++k) {
                    if (!is_unit) bcol[k] *= inv_d[k];
                    const R xk = bcol[k];
                    const R* col_a = ap + k * m_sub;
                    for (keel::usize i = k + 1; i < m_sub; ++i) bcol[i] -= col_a[i] * xk;
                }
            } else {
                for (keel::usize k = m_sub; k-- > 0;) {
                    if (!is_unit) bcol[k] *= inv_d[k];
                    const R xk = bcol[k];
                    const R* col_a = ap + k * m_sub;
                    for (keel::usize i = 0; i < k; ++i) bcol[i] -= col_a[i] * xk;
                }
            }
        }
    }
}

template <keel::usize kNr, RealScalar R>
HWY_INLINE void PackBSubRowsReal(keel::usize cur_mr, keel::usize nc, keel::usize kc_stride, keel::usize row_off,
                                 const R* B_ptr, keel::usize ldb, R* b_pack) noexcept {
    for (keel::usize jr = 0; jr < nc; jr += kNr) {
        const keel::usize cur_nr = keel::min(kNr, nc - jr);
        R* dst_base = b_pack + jr * kc_stride + row_off * kNr;
        if (cur_nr == kNr) {
            const R* b_base = B_ptr + jr * ldb;
            keel::usize r = 0;
            for (; r + 4 <= cur_mr; r += 4) {
                for (keel::usize c = 0; c < kNr; ++c) {
                    const R* bc = b_base + c * ldb + r;
                    dst_base[(r + 0) * kNr + c] = bc[0];
                    dst_base[(r + 1) * kNr + c] = bc[1];
                    dst_base[(r + 2) * kNr + c] = bc[2];
                    dst_base[(r + 3) * kNr + c] = bc[3];
                }
            }
            for (; r < cur_mr; ++r) {
                for (keel::usize c = 0; c < kNr; ++c) {
                    dst_base[r * kNr + c] = b_base[c * ldb + r];
                }
            }
        } else {
            for (keel::usize r = 0; r < cur_mr; ++r) {
                R* dst = dst_base + r * kNr;
                for (keel::usize c = 0; c < cur_nr; ++c) dst[c] = B_ptr[r + (jr + c) * ldb];
                for (keel::usize c = cur_nr; c < kNr; ++c) dst[c] = R(0);
            }
        }
    }
}

template <keel::usize kMrVec, RealScalar R>
HWY_INLINE void PackASubColsReal(keel::usize mc, keel::usize cur_nr, keel::usize kc_stride, keel::usize col_off,
                                 const R* B_ptr, keel::usize ldb, R* a_pack) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize mr = kMrVec * N;
    for (keel::usize ir = 0; ir < mc; ir += mr) {
        const keel::usize cur_mr = keel::min(mr, mc - ir);
        R* dst_base = a_pack + ir * kc_stride + col_off * mr;
        if (cur_mr == mr) {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                const R* bcol = B_ptr + ir + c * ldb;
                R* dst = dst_base + c * mr;
                for (keel::usize v = 0; v < kMrVec; ++v) {
                    hn::Store(hn::LoadU(d, bcol + v * N), d, dst + v * N);
                }
            }
        } else {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                const R* bcol = B_ptr + ir + c * ldb;
                R* dst = dst_base + c * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) dst[r] = bcol[r];
                for (keel::usize r = cur_mr; r < mr; ++r) dst[r] = R(0);
            }
        }
    }
}

template <RealScalar R>
HWY_NOINLINE void TrsmRealKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag,
                                 keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda, R* B,
                                 keel::usize ldb) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == R(0)) {
        for (keel::usize j = 0; j < n; ++j) keel::mem_set(B + j * ldb, 0, m * sizeof(R));
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrVec = Blas3TileConfig::kRealMrVec;
    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
    const keel::usize mr = kMrVec * N;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize nc_block = GemmBlocking<R>::kNc;

    const bool no_trans = (trans == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;
    const bool need_alpha = (alpha != R(1));

    if (side == MatrixSide::Right && n <= 32 && m <= 64 && !need_alpha) {
        TrsmBaseRealKernel(MatrixSide::Right, uplo, trans, diag, m, n, A, lda, B, ldb);
        return;
    }

    DualPackBuffer<R> pack_buf;
    if (side == MatrixSide::Left) {
        const bool is_unit = (diag == MatrixDiag::Unit);
        const keel::usize kc_target =
            (sizeof(R) == 4) ? ((m <= 256) ? keel::usize{64} : ((m <= 512) ? keel::usize{128} : keel::usize{256}))
                             : (GemmBlocking<R>::kKc / mr) * mr;
        const keel::usize kc_max = RoundUpSize<R>(keel::max<keel::usize>(mr, kc_target), mr);
        const keel::usize max_nc = nc_block + nc_block / 4;
        const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
        const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

        const keel::usize kc_alloc = keel::min(m, kc_max);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);
        pack_buf.init(mc_alloc_pad * kc_alloc, kc_alloc * nc_alloc_pad);
        R* a_pack = pack_buf.a_pack;
        R* b_pack = pack_buf.b_pack;

        alignas(64) R inv_d[48];
        alignas(64) R ap[48 * 48];

        for (keel::usize jc = 0; jc < n; jc += nc_step) {
            const keel::usize nc = keel::min(nc_step, n - jc);
            if (need_alpha) {
                const auto va = hn::Set(d, alpha);
                for (keel::usize j = 0; j < nc; ++j) {
                    R* bcol = B + (jc + j) * ldb;
                    keel::usize i = 0;
                    for (; i + N <= m; i += N) hn::StoreU(hn::Mul(hn::LoadU(d, bcol + i), va), d, bcol + i);
                    for (; i < m; ++i) bcol[i] *= alpha;
                }
            }

            if (!op_upper) {
                for (keel::usize pc = 0; pc < m; pc += kc_max) {
                    const keel::usize kc = keel::min(kc_max, m - pc);
                    for (keel::usize ib = 0; ib < kc; ib += mr) {
                        const keel::usize cur_mr = keel::min(mr, kc - ib);
                        if (ib > 0) {
                            const R* a_sub = no_trans ? (A + (pc + ib) + pc * lda) : (A + pc + (pc + ib) * lda);
                            PackAReal<kMrVec>(cur_mr, ib, trans, a_sub, lda, a_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                MicrokernelRealIsolated<kMrVec, kNr>(ib, cur_mr, cur_nr, R(-1), a_pack, b_pack + jr * kc,
                                                             R(1), B + (pc + ib) + (jc + jr) * ldb, ldb);
                            }
                        }
                        TrsmPrepareDiagLeftReal(op_upper, no_trans, is_unit, cur_mr,
                                                A + (pc + ib) + (pc + ib) * lda, lda, inv_d, ap);
                        TrsmSmallLeftPrepackedReal(op_upper, is_unit, cur_mr, nc, inv_d, ap,
                                                   B + (pc + ib) + jc * ldb, ldb);
                        if (ib + cur_mr < kc || pc + kc < m) {
                            PackBSubRowsReal<kNr>(cur_mr, nc, kc, ib, B + (pc + ib) + jc * ldb, ldb, b_pack);
                        }
                    }

                    for (keel::usize ic = pc + kc; ic < m; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, m - ic);
                        const R* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAReal<kMrVec>(mc, kc, trans, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, R(-1), a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            } else {
                for (keel::usize pc_end = m; pc_end > 0;) {
                    const keel::usize kc = keel::min(kc_max, pc_end);
                    const keel::usize pc = pc_end - kc;
                    pc_end = pc;

                    for (keel::usize ib_end = kc; ib_end > 0;) {
                        const keel::usize ib = ((ib_end - 1) / mr) * mr;
                        const keel::usize cur_mr = ib_end - ib;
                        ib_end = ib;
                        const keel::usize k_rem = kc - (ib + cur_mr);
                        if (k_rem > 0) {
                            const R* a_sub = no_trans ? (A + (pc + ib) + (pc + ib + cur_mr) * lda)
                                                      : (A + (pc + ib + cur_mr) + (pc + ib) * lda);
                            PackAReal<kMrVec>(cur_mr, k_rem, trans, a_sub, lda, a_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                MicrokernelRealIsolated<kMrVec, kNr>(k_rem, cur_mr, cur_nr, R(-1), a_pack,
                                                             b_pack + jr * kc + (ib + cur_mr) * nr, R(1),
                                                             B + (pc + ib) + (jc + jr) * ldb, ldb);
                            }
                        }
                        TrsmPrepareDiagLeftReal(op_upper, no_trans, is_unit, cur_mr,
                                                A + (pc + ib) + (pc + ib) * lda, lda, inv_d, ap);
                        TrsmSmallLeftPrepackedReal(op_upper, is_unit, cur_mr, nc, inv_d, ap,
                                                   B + (pc + ib) + jc * ldb, ldb);
                        if (ib > 0 || pc > 0) {
                            PackBSubRowsReal<kNr>(cur_mr, nc, kc, ib, B + (pc + ib) + jc * ldb, ldb, b_pack);
                        }
                    }

                    for (keel::usize ic = 0; ic < pc; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, pc - ic);
                        const R* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAReal<kMrVec>(mc, kc, trans, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, R(-1), a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            }
        }
    } else {
        const keel::usize kc_r_target =
            (sizeof(R) == 4) ? ((n <= 128) ? keel::usize{36} : keel::usize{96})
                             : (GemmBlocking<R>::kKc / nr) * nr;
        const keel::usize kc_r = RoundUpSize<R>(keel::max<keel::usize>(nr, kc_r_target), nr);
        const keel::usize kc_alloc = keel::min(n, kc_r);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);
        pack_buf.init(mc_alloc_pad * kc_alloc, kc_alloc * nc_alloc_pad);
        R* a_pack = pack_buf.a_pack;
        R* b_pack = pack_buf.b_pack;

        for (keel::usize ic = 0; ic < m; ic += mc_block) {
            const keel::usize mc = keel::min(mc_block, m - ic);
            if (need_alpha) {
                const auto va = hn::Set(d, alpha);
                for (keel::usize j = 0; j < n; ++j) {
                    R* bcol = B + ic + j * ldb;
                    keel::usize i = 0;
                    for (; i + N <= mc; i += N) hn::StoreU(hn::Mul(hn::LoadU(d, bcol + i), va), d, bcol + i);
                    for (; i < mc; ++i) bcol[i] *= alpha;
                }
            }

            if (op_upper) {
                for (keel::usize pc = 0; pc < n; pc += kc_r) {
                    const keel::usize kc = keel::min(kc_r, n - pc);
                    for (keel::usize jb = 0; jb < kc; jb += nr) {
                        const keel::usize cur_nr = keel::min(nr, kc - jb);
                        if (jb > 0) {
                            const R* a_sub = no_trans ? (A + pc + (pc + jb) * lda) : (A + (pc + jb) + pc * lda);
                            PackBReal(jb, cur_nr, nr, trans, a_sub, lda, b_pack);
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(jb, cur_mr, cur_nr, R(-1), a_pack + ir * kc, b_pack,
                                                             R(1), B + (ic + ir) + (pc + jb) * ldb, ldb);
                            }
                        }
                        TrsmBaseRealKernel(MatrixSide::Right, uplo, trans, diag, mc, cur_nr,
                                           A + (pc + jb) + (pc + jb) * lda, lda, B + ic + (pc + jb) * ldb, ldb);
                        if (jb + cur_nr < kc || pc + kc < n) {
                            PackASubColsReal<kMrVec>(mc, cur_nr, kc, jb, B + ic + (pc + jb) * ldb, ldb, a_pack);
                        }
                    }

                    for (keel::usize jc = pc + kc; jc < n; jc += nc_block) {
                        const keel::usize nc = keel::min(nc_block, n - jc);
                        const R* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                        PackBReal(kc, nc, nr, trans, a_sub, lda, b_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, R(-1), a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            } else {
                for (keel::usize pc_end = n; pc_end > 0;) {
                    const keel::usize kc = keel::min(kc_r, pc_end);
                    const keel::usize pc = pc_end - kc;
                    pc_end = pc;
                    for (keel::usize jb_end = kc; jb_end > 0;) {
                        const keel::usize jb = ((jb_end - 1) / nr) * nr;
                        const keel::usize cur_nr = jb_end - jb;
                        jb_end = jb;
                        const keel::usize k_rem = kc - (jb + cur_nr);
                        if (k_rem > 0) {
                            const R* a_sub = no_trans ? (A + (pc + jb + cur_nr) + (pc + jb) * lda)
                                                      : (A + (pc + jb) + (pc + jb + cur_nr) * lda);
                            PackBReal(k_rem, cur_nr, nr, trans, a_sub, lda, b_pack);
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(k_rem, cur_mr, cur_nr, R(-1),
                                                             a_pack + ir * kc + (jb + cur_nr) * mr, b_pack, R(1),
                                                             B + (ic + ir) + (pc + jb) * ldb, ldb);
                            }
                        }
                        TrsmBaseRealKernel(MatrixSide::Right, uplo, trans, diag, mc, cur_nr,
                                           A + (pc + jb) + (pc + jb) * lda, lda, B + ic + (pc + jb) * ldb, ldb);
                        if (jb > 0 || pc > 0) {
                            PackASubColsReal<kMrVec>(mc, cur_nr, kc, jb, B + ic + (pc + jb) * ldb, ldb, a_pack);
                        }
                    }

                    for (keel::usize jc = 0; jc < pc; jc += nc_block) {
                        const keel::usize nc = keel::min(nc_block, pc - jc);
                        const R* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                        PackBReal(kc, nc, nr, trans, a_sub, lda, b_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelRealIsolated<kMrVec, kNr>(kc, cur_mr, cur_nr, R(-1), a_pack + ir * kc, b_tile,
                                                             R(1), B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <keel::usize kMrRealVec, ComplexScalar C>
HWY_INLINE void PackASubColsComplex(keel::usize mc, keel::usize cur_nr, keel::usize kc_stride, keel::usize col_off,
                                    const C* B_ptr, keel::usize ldb, RealOf<C>* a_pack) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize a_stride = kMrRealVec * N;
    const keel::usize mr_cplx = a_stride / 2;
    for (keel::usize ir = 0; ir < mc; ir += mr_cplx) {
        const keel::usize cur_mr = keel::min(mr_cplx, mc - ir);
        R* dst_base = a_pack + 2 * ir * kc_stride + col_off * a_stride;
        if (cur_mr == mr_cplx) {
            for (keel::usize c = 0; c < cur_nr; ++c) {
                const R* src = reinterpret_cast<const R*>(B_ptr + ir + c * ldb);
                R* dst = dst_base + c * a_stride;
                for (keel::usize v = 0; v < kMrRealVec; ++v) {
                    hn::Store(hn::LoadU(d, src + v * N), d, dst + v * N);
                }
            }
        } else {
            const keel::usize cur_reals = 2 * cur_mr;
            for (keel::usize c = 0; c < cur_nr; ++c) {
                const R* src = reinterpret_cast<const R*>(B_ptr + ir + c * ldb);
                R* dst = dst_base + c * a_stride;
                for (keel::usize s = 0; s < cur_reals; ++s) dst[s] = src[s];
                for (keel::usize s = cur_reals; s < a_stride; ++s) dst[s] = R(0);
            }
        }
    }
}

template <ComplexScalar C>
HWY_NOINLINE void TrsmComplexKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag,
                                    keel::usize m, keel::usize n, C alpha, const C* A, keel::usize lda, C* B,
                                    keel::usize ldb) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return;
    const C zero_c(R(0), R(0));
    const C one_c(R(1), R(0));
    const C neg_one_c(R(-1), R(0));
    if (alpha == zero_c) {
        for (keel::usize j = 0; j < n; ++j) keel::mem_set(B + j * ldb, 0, m * sizeof(C));
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = (kMrRealVec * N) / 2;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const bool no_trans = (trans == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;
    const bool need_alpha = (alpha != one_c);

    if (side == MatrixSide::Left && m <= 32 && n <= 32 && !need_alpha) {
        TrsmBaseComplexKernel(MatrixSide::Left, uplo, trans, diag, m, n, A, lda, B, ldb);
        return;
    }
    if (side == MatrixSide::Right && n <= 32 && m <= 64 && !need_alpha) {
        TrsmBaseComplexKernel(MatrixSide::Right, uplo, trans, diag, m, n, A, lda, B, ldb);
        return;
    }

    DualPackBuffer<R> pack_buf;
    if (side == MatrixSide::Left) {
        const keel::usize diag_step = (16 >= mr && 16 <= 32) ? ((16 / mr) * mr) : ((mr <= 32) ? mr : 32);
        const keel::usize kc_target =
            (sizeof(C) == 8) ? ((m <= 256) ? keel::usize{64} : keel::usize{128})
                             : ((m <= 256) ? keel::usize{64} : keel::usize{128});
        const keel::usize kc_max = RoundUpSize<R>(keel::max<keel::usize>(diag_step, kc_target), diag_step);
        const keel::usize max_nc = nc_block + nc_block / 4;
        const keel::usize jc_blocks = (n + max_nc - 1) / max_nc;
        const keel::usize nc_step = RoundUpSize<R>((n + jc_blocks - 1) / jc_blocks, nr);

        const keel::usize kc_alloc = keel::min(m, kc_max);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::max(keel::min(m, mc_block), diag_step), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);
        pack_buf.init(2 * mc_alloc_pad * kc_alloc, 2 * kc_alloc * nc_alloc_pad);
        R* a_pack = pack_buf.a_pack;
        R* b_pack = pack_buf.b_pack;

        for (keel::usize jc = 0; jc < n; jc += nc_step) {
            const keel::usize nc = keel::min(nc_step, n - jc);
            if (need_alpha) {
                for (keel::usize j = 0; j < nc; ++j) {
                    keel::linalg::blas::scal(m, alpha, B + (jc + j) * ldb);
                }
            }

            if (!op_upper) {
                for (keel::usize pc = 0; pc < m; pc += kc_max) {
                    const keel::usize kc = keel::min(kc_max, m - pc);
                    for (keel::usize ib = 0; ib < kc; ib += diag_step) {
                        const keel::usize cur_diag = keel::min(diag_step, kc - ib);
                        if (ib > 0) {
                            const C* a_sub = no_trans ? (A + (pc + ib) + pc * lda) : (A + pc + (pc + ib) * lda);
                            PackAComplexInterleaved<kMrRealVec>(cur_diag, ib, trans, a_sub, lda, a_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = b_pack + 2 * jr * kc;
                                for (keel::usize ir = 0; ir < cur_diag; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, cur_diag - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        ib, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * ib, b_tile, &one_c,
                                        B + (pc + ib + ir) + (jc + jr) * ldb, ldb);
                                }
                            }
                        }
                        TrsmBaseComplexKernel(MatrixSide::Left, uplo, trans, diag, cur_diag, nc,
                                              A + (pc + ib) + (pc + ib) * lda, lda, B + (pc + ib) + jc * ldb, ldb);
                        if (ib + cur_diag < kc || pc + kc < m) {
                            PackBComplexStrided(cur_diag, nc, nr, kc, MatrixTranspose::NoTrans,
                                                B + (pc + ib) + jc * ldb, ldb, b_pack + 2 * ib * nr);
                        }
                    }

                    for (keel::usize ic = pc + kc; ic < m; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, m - ic);
                        const C* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAComplexInterleaved<kMrRealVec>(mc, kc, trans, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                    kc, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * kc, b_tile, &one_c,
                                    B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            } else {
                for (keel::usize pc_end = m; pc_end > 0;) {
                    const keel::usize kc = keel::min(kc_max, pc_end);
                    const keel::usize pc = pc_end - kc;
                    pc_end = pc;

                    for (keel::usize ib_end = kc; ib_end > 0;) {
                        const keel::usize ib = ((ib_end - 1) / diag_step) * diag_step;
                        const keel::usize cur_diag = ib_end - ib;
                        ib_end = ib;
                        const keel::usize k_rem = kc - (ib + cur_diag);
                        if (k_rem > 0) {
                            const C* a_sub = no_trans ? (A + (pc + ib) + (pc + ib + cur_diag) * lda)
                                                      : (A + (pc + ib + cur_diag) + (pc + ib) * lda);
                            PackAComplexInterleaved<kMrRealVec>(cur_diag, k_rem, trans, a_sub, lda, a_pack);
                            for (keel::usize jr = 0; jr < nc; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = b_pack + 2 * jr * kc + 2 * (ib + cur_diag) * nr;
                                for (keel::usize ir = 0; ir < cur_diag; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, cur_diag - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        k_rem, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * k_rem, b_tile, &one_c,
                                        B + (pc + ib + ir) + (jc + jr) * ldb, ldb);
                                }
                            }
                        }
                        TrsmBaseComplexKernel(MatrixSide::Left, uplo, trans, diag, cur_diag, nc,
                                              A + (pc + ib) + (pc + ib) * lda, lda, B + (pc + ib) + jc * ldb, ldb);
                        if (ib > 0 || pc > 0) {
                            PackBComplexStrided(cur_diag, nc, nr, kc, MatrixTranspose::NoTrans,
                                                B + (pc + ib) + jc * ldb, ldb, b_pack + 2 * ib * nr);
                        }
                    }

                    for (keel::usize ic = 0; ic < pc; ic += mc_block) {
                        const keel::usize mc = keel::min(mc_block, pc - ic);
                        const C* a_sub = no_trans ? (A + ic + pc * lda) : (A + pc + ic * lda);
                        PackAComplexInterleaved<kMrRealVec>(mc, kc, trans, a_sub, lda, a_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                    kc, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * kc, b_tile, &one_c,
                                    B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            }
        }
    } else {
        const keel::usize diag_step_n = keel::min<keel::usize>(2 * nr, 32);
        const keel::usize kc_r_target = (n <= 128) ? keel::usize{48} : keel::usize{120};
        const keel::usize kc_r = RoundUpSize<R>(keel::max<keel::usize>(diag_step_n, kc_r_target), diag_step_n);
        const keel::usize kc_alloc = keel::min(n, kc_r);
        const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(m, mc_block), mr);
        const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::max(keel::min(n, nc_block), diag_step_n), nr);
        pack_buf.init(2 * mc_alloc_pad * kc_alloc, 2 * kc_alloc * nc_alloc_pad);
        R* a_pack = pack_buf.a_pack;
        R* b_pack = pack_buf.b_pack;

        for (keel::usize ic = 0; ic < m; ic += mc_block) {
            const keel::usize mc = keel::min(mc_block, m - ic);
            if (need_alpha) {
                for (keel::usize j = 0; j < n; ++j) {
                    keel::linalg::blas::scal(mc, alpha, B + ic + j * ldb);
                }
            }

            if (op_upper) {
                for (keel::usize pc = 0; pc < n; pc += kc_r) {
                    const keel::usize kc = keel::min(kc_r, n - pc);
                    for (keel::usize jb = 0; jb < kc; jb += diag_step_n) {
                        const keel::usize cur_dn = keel::min(diag_step_n, kc - jb);
                        if (jb > 0) {
                            const C* a_sub = no_trans ? (A + pc + (pc + jb) * lda) : (A + (pc + jb) + pc * lda);
                            PackBComplex(jb, cur_dn, nr, trans, a_sub, lda, b_pack);
                            for (keel::usize jr = 0; jr < cur_dn; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, cur_dn - jr);
                                const R* b_tile = b_pack + 2 * jr * jb;
                                for (keel::usize ir = 0; ir < mc; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        jb, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * kc, b_tile, &one_c,
                                        B + (ic + ir) + (pc + jb + jr) * ldb, ldb);
                                }
                            }
                        }
                        TrsmBaseComplexKernel(MatrixSide::Right, uplo, trans, diag, mc, cur_dn,
                                              A + (pc + jb) + (pc + jb) * lda, lda, B + ic + (pc + jb) * ldb, ldb);
                        if (jb + cur_dn < kc || pc + kc < n) {
                            PackASubColsComplex<kMrRealVec>(mc, cur_dn, kc, jb, B + ic + (pc + jb) * ldb, ldb, a_pack);
                        }
                    }

                    for (keel::usize jc = pc + kc; jc < n; jc += nc_block) {
                        const keel::usize nc = keel::min(nc_block, n - jc);
                        const C* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                        PackBComplex(kc, nc, nr, trans, a_sub, lda, b_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                    kc, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * kc, b_tile, &one_c,
                                    B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            } else {
                for (keel::usize pc_end = n; pc_end > 0;) {
                    const keel::usize kc = keel::min(kc_r, pc_end);
                    const keel::usize pc = pc_end - kc;
                    pc_end = pc;
                    for (keel::usize jb_end = kc; jb_end > 0;) {
                        const keel::usize jb = ((jb_end - 1) / diag_step_n) * diag_step_n;
                        const keel::usize cur_dn = jb_end - jb;
                        jb_end = jb;
                        const keel::usize k_rem = kc - (jb + cur_dn);
                        if (k_rem > 0) {
                            const C* a_sub = no_trans ? (A + (pc + jb + cur_dn) + (pc + jb) * lda)
                                                      : (A + (pc + jb) + (pc + jb + cur_dn) * lda);
                            PackBComplex(k_rem, cur_dn, nr, trans, a_sub, lda, b_pack);
                            for (keel::usize jr = 0; jr < cur_dn; jr += nr) {
                                const keel::usize cur_nr = keel::min(nr, cur_dn - jr);
                                const R* b_tile = b_pack + 2 * jr * k_rem;
                                for (keel::usize ir = 0; ir < mc; ir += mr) {
                                    const keel::usize cur_mr = keel::min(mr, mc - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        k_rem, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * kc + 2 * (jb + cur_dn) * mr,
                                        b_tile, &one_c, B + (ic + ir) + (pc + jb + jr) * ldb, ldb);
                                }
                            }
                        }
                        TrsmBaseComplexKernel(MatrixSide::Right, uplo, trans, diag, mc, cur_dn,
                                              A + (pc + jb) + (pc + jb) * lda, lda, B + ic + (pc + jb) * ldb, ldb);
                        if (jb > 0 || pc > 0) {
                            PackASubColsComplex<kMrRealVec>(mc, cur_dn, kc, jb, B + ic + (pc + jb) * ldb, ldb, a_pack);
                        }
                    }

                    for (keel::usize jc = 0; jc < pc; jc += nc_block) {
                        const keel::usize nc = keel::min(nc_block, pc - jc);
                        const C* a_sub = no_trans ? (A + pc + jc * lda) : (A + jc + pc * lda);
                        PackBComplex(kc, nc, nr, trans, a_sub, lda, b_pack);
                        for (keel::usize jr = 0; jr < nc; jr += nr) {
                            const keel::usize cur_nr = keel::min(nr, nc - jr);
                            const R* b_tile = b_pack + 2 * jr * kc;
                            for (keel::usize ir = 0; ir < mc; ir += mr) {
                                const keel::usize cur_mr = keel::min(mr, mc - ir);
                                MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                    kc, cur_mr, cur_nr, &neg_one_c, a_pack + 2 * ir * kc, b_tile, &one_c,
                                    B + (ic + ir) + (jc + jr) * ldb, ldb);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Highway SIMD Unblocked Cholesky Panel (potf2, n <= 64)
// ============================================================================

template <RealScalar R>
keel::usize Potf2RealKernel(MatrixUplo uplo, keel::usize n, R* A, keel::usize lda) noexcept {
    if (n == 0) return 0;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);

    if (uplo == MatrixUplo::Lower) {
        keel::usize j = 0;
        for (; j + 4 <= n; j += 4) {
            R* col0 = A + (j + 0) * lda + j;
            R* col1 = A + (j + 1) * lda + j;
            R* col2 = A + (j + 2) * lda + j;
            R* col3 = A + (j + 3) * lda + j;
            const R u01 = col1[0];
            const R u02 = col2[0];
            const R u12 = col2[1];
            const R u03 = col3[0];
            const R u13 = col3[1];
            const R u23 = col3[2];
            auto restore_upper = [&]() noexcept {
                col1[0] = u01;
                col2[0] = u02;
                col2[1] = u12;
                col3[0] = u03;
                col3[1] = u13;
                col3[2] = u23;
            };
            const keel::usize len = n - j;
            for (keel::usize k = 0; k < j; ++k) {
                const R* ck = A + k * lda + j;
                const R s0 = ck[0];
                const R s1 = ck[1];
                const R s2 = ck[2];
                const R s3 = ck[3];
                const auto v0 = hn::Set(d, s0);
                const auto v1 = hn::Set(d, s1);
                const auto v2 = hn::Set(d, s2);
                const auto v3 = hn::Set(d, s3);
                keel::usize i = 0;
                for (; i + N <= len; i += N) {
                    const auto vk = hn::LoadU(d, ck + i);
                    hn::StoreU(hn::NegMulAdd(v0, vk, hn::LoadU(d, col0 + i)), d, col0 + i);
                    hn::StoreU(hn::NegMulAdd(v1, vk, hn::LoadU(d, col1 + i)), d, col1 + i);
                    hn::StoreU(hn::NegMulAdd(v2, vk, hn::LoadU(d, col2 + i)), d, col2 + i);
                    hn::StoreU(hn::NegMulAdd(v3, vk, hn::LoadU(d, col3 + i)), d, col3 + i);
                }
                for (; i < len; ++i) {
                    const R kv = ck[i];
                    col0[i] -= s0 * kv;
                    col1[i] -= s1 * kv;
                    col2[i] -= s2 * kv;
                    col3[i] -= s3 * kv;
                }
            }

            // Column j + 0
            {
                const R d0 = col0[0];
                if (d0 <= R(0) || !keel::is_finite(d0)) {
                    restore_upper();
                    return j + 1;
                }
                const R diag0 = keel::sqrt(d0);
                col0[0] = diag0;
                const R inv0 = R(1) / diag0;
                const auto vinv0 = hn::Set(d, inv0);
                keel::usize i = 1;
                for (; i + N <= len; i += N) {
                    hn::StoreU(hn::Mul(hn::LoadU(d, col0 + i), vinv0), d, col0 + i);
                }
                for (; i < len; ++i) col0[i] *= inv0;
                const R p1 = col0[1];
                const R p2 = col0[2];
                const R p3 = col0[3];
                const auto vp1 = hn::Set(d, p1);
                const auto vp2 = hn::Set(d, p2);
                const auto vp3 = hn::Set(d, p3);
                i = 1;
                for (; i + N <= len; i += N) {
                    const auto v0 = hn::LoadU(d, col0 + i);
                    hn::StoreU(hn::NegMulAdd(vp1, v0, hn::LoadU(d, col1 + i)), d, col1 + i);
                    hn::StoreU(hn::NegMulAdd(vp2, v0, hn::LoadU(d, col2 + i)), d, col2 + i);
                    hn::StoreU(hn::NegMulAdd(vp3, v0, hn::LoadU(d, col3 + i)), d, col3 + i);
                }
                for (; i < len; ++i) {
                    const R v0 = col0[i];
                    col1[i] -= p1 * v0;
                    col2[i] -= p2 * v0;
                    col3[i] -= p3 * v0;
                }
            }

            // Column j + 1
            {
                const R d1 = col1[1];
                if (d1 <= R(0) || !keel::is_finite(d1)) {
                    restore_upper();
                    return j + 2;
                }
                const R diag1 = keel::sqrt(d1);
                col1[1] = diag1;
                const R inv1 = R(1) / diag1;
                const auto vinv1 = hn::Set(d, inv1);
                keel::usize i = 2;
                for (; i + N <= len; i += N) {
                    hn::StoreU(hn::Mul(hn::LoadU(d, col1 + i), vinv1), d, col1 + i);
                }
                for (; i < len; ++i) col1[i] *= inv1;
                const R p2 = col1[2];
                const R p3 = col1[3];
                const auto vp2 = hn::Set(d, p2);
                const auto vp3 = hn::Set(d, p3);
                i = 2;
                for (; i + N <= len; i += N) {
                    const auto v1 = hn::LoadU(d, col1 + i);
                    hn::StoreU(hn::NegMulAdd(vp2, v1, hn::LoadU(d, col2 + i)), d, col2 + i);
                    hn::StoreU(hn::NegMulAdd(vp3, v1, hn::LoadU(d, col3 + i)), d, col3 + i);
                }
                for (; i < len; ++i) {
                    const R v1 = col1[i];
                    col2[i] -= p2 * v1;
                    col3[i] -= p3 * v1;
                }
            }

            // Column j + 2
            {
                const R d2 = col2[2];
                if (d2 <= R(0) || !keel::is_finite(d2)) {
                    restore_upper();
                    return j + 3;
                }
                const R diag2 = keel::sqrt(d2);
                col2[2] = diag2;
                const R inv2 = R(1) / diag2;
                const auto vinv2 = hn::Set(d, inv2);
                keel::usize i = 3;
                for (; i + N <= len; i += N) {
                    hn::StoreU(hn::Mul(hn::LoadU(d, col2 + i), vinv2), d, col2 + i);
                }
                for (; i < len; ++i) col2[i] *= inv2;
                const R p3 = col2[3];
                const auto vp3 = hn::Set(d, p3);
                i = 3;
                for (; i + N <= len; i += N) {
                    const auto v2 = hn::LoadU(d, col2 + i);
                    hn::StoreU(hn::NegMulAdd(vp3, v2, hn::LoadU(d, col3 + i)), d, col3 + i);
                }
                for (; i < len; ++i) col3[i] -= p3 * col2[i];
            }

            // Column j + 3
            {
                const R d3 = col3[3];
                if (d3 <= R(0) || !keel::is_finite(d3)) {
                    restore_upper();
                    return j + 4;
                }
                const R diag3 = keel::sqrt(d3);
                col3[3] = diag3;
                const R inv3 = R(1) / diag3;
                const auto vinv3 = hn::Set(d, inv3);
                keel::usize i = 4;
                for (; i + N <= len; i += N) {
                    hn::StoreU(hn::Mul(hn::LoadU(d, col3 + i), vinv3), d, col3 + i);
                }
                for (; i < len; ++i) col3[i] *= inv3;
            }
            restore_upper();
        }

        for (; j < n; ++j) {
            R* col_j = A + j * lda + j;
            const keel::usize len = n - j;
            for (keel::usize k = 0; k < j; ++k) {
                const R* ck = A + k * lda + j;
                const R sk = ck[0];
                for (keel::usize i = 0; i < len; ++i) col_j[i] -= sk * ck[i];
            }
            const R d_val = col_j[0];
            if (d_val <= R(0) || !keel::is_finite(d_val)) return j + 1;
            const R diag = keel::sqrt(d_val);
            col_j[0] = diag;
            const R inv_d = R(1) / diag;
            for (keel::usize i = 1; i < len; ++i) col_j[i] *= inv_d;
        }
    } else {
        alignas(64) R inv_diag[64];
        for (keel::usize j = 0; j < n; ++j) {
            R* col_j = A + j * lda;
            R sum_off = R(0);
            keel::usize i = 0;
            for (; i + 4 <= j; i += 4) {
                const R* c0 = A + (i + 0) * lda;
                const R* c1 = A + (i + 1) * lda;
                const R* c2 = A + (i + 2) * lda;
                const R* c3 = A + (i + 3) * lda;
                auto acc0 = hn::Zero(d);
                auto acc1 = hn::Zero(d);
                auto acc2 = hn::Zero(d);
                auto acc3 = hn::Zero(d);
                keel::usize k = 0;
                for (; k + N <= i; k += N) {
                    const auto vj = hn::LoadU(d, col_j + k);
                    acc0 = hn::MulAdd(hn::LoadU(d, c0 + k), vj, acc0);
                    acc1 = hn::MulAdd(hn::LoadU(d, c1 + k), vj, acc1);
                    acc2 = hn::MulAdd(hn::LoadU(d, c2 + k), vj, acc2);
                    acc3 = hn::MulAdd(hn::LoadU(d, c3 + k), vj, acc3);
                }
                R d0 = hn::ReduceSum(d, acc0);
                R d1 = hn::ReduceSum(d, acc1);
                R d2 = hn::ReduceSum(d, acc2);
                R d3 = hn::ReduceSum(d, acc3);
                for (; k < i; ++k) {
                    const R vj = col_j[k];
                    d0 += c0[k] * vj;
                    d1 += c1[k] * vj;
                    d2 += c2[k] * vj;
                    d3 += c3[k] * vj;
                }
                const R s0 = (col_j[i + 0] - d0) * inv_diag[i + 0];
                col_j[i + 0] = s0;
                sum_off += s0 * s0;

                const R s1 = (col_j[i + 1] - (d1 + c1[i + 0] * s0)) * inv_diag[i + 1];
                col_j[i + 1] = s1;
                sum_off += s1 * s1;

                const R s2 = (col_j[i + 2] - (d2 + c2[i + 0] * s0 + c2[i + 1] * s1)) * inv_diag[i + 2];
                col_j[i + 2] = s2;
                sum_off += s2 * s2;

                const R s3 = (col_j[i + 3] - (d3 + c3[i + 0] * s0 + c3[i + 1] * s1 + c3[i + 2] * s2)) * inv_diag[i + 3];
                col_j[i + 3] = s3;
                sum_off += s3 * s3;
            }
            for (; i < j; ++i) {
                const R* ci = A + i * lda;
                auto acc = hn::Zero(d);
                keel::usize k = 0;
                for (; k + N <= i; k += N) {
                    acc = hn::MulAdd(hn::LoadU(d, ci + k), hn::LoadU(d, col_j + k), acc);
                }
                R dt = hn::ReduceSum(d, acc);
                for (; k < i; ++k) dt += ci[k] * col_j[k];
                const R s = (col_j[i] - dt) * inv_diag[i];
                col_j[i] = s;
                sum_off += s * s;
            }
            const R d_val = col_j[j] - sum_off;
            if (d_val <= R(0) || !keel::is_finite(d_val)) return j + 1;
            const R diag = keel::sqrt(d_val);
            col_j[j] = diag;
            inv_diag[j] = R(1) / diag;
        }
    }
    return 0;
}

void ScaleMatFloat(keel::usize m, keel::usize n, keel::f32 alpha, keel::f32* B, keel::usize ldb) {
    ScaleMatKernel<keel::f32>(m, n, alpha, B, ldb);
}
void ScaleMatDouble(keel::usize m, keel::usize n, keel::f64 alpha, keel::f64* B, keel::usize ldb) {
    ScaleMatKernel<keel::f64>(m, n, alpha, B, ldb);
}
void ScaleMatComplexFloat(keel::usize m, keel::usize n, keel::c32 alpha, keel::c32* B, keel::usize ldb) {
    ScaleMatKernel<keel::c32>(m, n, alpha, B, ldb);
}
void ScaleMatComplexDouble(keel::usize m, keel::usize n, keel::c64 alpha, keel::c64* B, keel::usize ldb) {
    ScaleMatKernel<keel::c64>(m, n, alpha, B, ldb);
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

void TrmmFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m, keel::usize n,
               keel::f32 alpha, const keel::f32* A, keel::usize lda, keel::f32* B, keel::usize ldb) {
    TrmmRealKernel<keel::f32>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
void TrmmDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m, keel::usize n,
                keel::f64 alpha, const keel::f64* A, keel::usize lda, keel::f64* B, keel::usize ldb) {
    TrmmRealKernel<keel::f64>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
void TrmmComplexFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                      keel::usize n, keel::c32 alpha, const keel::c32* A, keel::usize lda, keel::c32* B,
                      keel::usize ldb) {
    TrmmComplexKernel<keel::c32>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
void TrmmComplexDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                       keel::usize n, keel::c64 alpha, const keel::c64* A, keel::usize lda, keel::c64* B,
                       keel::usize ldb) {
    TrmmComplexKernel<keel::c64>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}

void TrsmFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m, keel::usize n,
               keel::f32 alpha, const keel::f32* A, keel::usize lda, keel::f32* B, keel::usize ldb) {
    TrsmRealKernel<keel::f32>(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}
void TrsmDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m, keel::usize n,
                keel::f64 alpha, const keel::f64* A, keel::usize lda, keel::f64* B, keel::usize ldb) {
    TrsmRealKernel<keel::f64>(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}
void TrsmComplexFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                      keel::usize n, keel::c32 alpha, const keel::c32* A, keel::usize lda, keel::c32* B,
                      keel::usize ldb) {
    TrsmComplexKernel<keel::c32>(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}
void TrsmComplexDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                       keel::usize n, keel::c64 alpha, const keel::c64* A, keel::usize lda, keel::c64* B,
                       keel::usize ldb) {
    TrsmComplexKernel<keel::c64>(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

keel::usize Potf2Float(MatrixUplo uplo, keel::usize n, keel::f32* A, keel::usize lda) {
    return Potf2RealKernel<keel::f32>(uplo, n, A, lda);
}
keel::usize Potf2Double(MatrixUplo uplo, keel::usize n, keel::f64* A, keel::usize lda) {
    return Potf2RealKernel<keel::f64>(uplo, n, A, lda);
}

} // namespace HWY_NAMESPACE
} // namespace keel::linalg

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::linalg {
using namespace blas;
using namespace lapack;


HWY_EXPORT(ScaleMatFloat);
HWY_EXPORT(ScaleMatDouble);
HWY_EXPORT(ScaleMatComplexFloat);
HWY_EXPORT(ScaleMatComplexDouble);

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

HWY_EXPORT(TrmmFloat);
HWY_EXPORT(TrmmDouble);
HWY_EXPORT(TrmmComplexFloat);
HWY_EXPORT(TrmmComplexDouble);

HWY_EXPORT(TrsmFloat);
HWY_EXPORT(TrsmDouble);
HWY_EXPORT(TrsmComplexFloat);
HWY_EXPORT(TrsmComplexDouble);

HWY_EXPORT(Potf2Float);
HWY_EXPORT(Potf2Double);

namespace linalg_detail {

usize potf2_highway_f32(MatrixUplo uplo, usize n, f32* A, usize lda) noexcept {
    return HWY_DYNAMIC_DISPATCH(Potf2Float)(uplo, n, A, lda);
}

usize potf2_highway_f64(MatrixUplo uplo, usize n, f64* A, usize lda) noexcept {
    return HWY_DYNAMIC_DISPATCH(Potf2Double)(uplo, n, A, lda);
}

} // namespace linalg_detail

namespace {

template <typename T>
inline T conj_if_host(T val, bool do_conj) noexcept {
    if constexpr (ComplexScalar<T>) {
        return do_conj ? keel::conj(val) : val;
    } else {
        (void)do_conj;
        return val;
    }
}

template <typename T>
inline void dispatch_scale_mat(usize m, usize n, T alpha, T* B, usize ldb) noexcept;
template <>
inline void dispatch_scale_mat<f32>(usize m, usize n, f32 alpha, f32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(ScaleMatFloat)(m, n, alpha, B, ldb);
}
template <>
inline void dispatch_scale_mat<f64>(usize m, usize n, f64 alpha, f64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(ScaleMatDouble)(m, n, alpha, B, ldb);
}
template <>
inline void dispatch_scale_mat<c32>(usize m, usize n, c32 alpha, c32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(ScaleMatComplexFloat)(m, n, alpha, B, ldb);
}
template <>
inline void dispatch_scale_mat<c64>(usize m, usize n, c64 alpha, c64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(ScaleMatComplexDouble)(m, n, alpha, B, ldb);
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
inline void dispatch_trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n,
                          T alpha, const T* A, usize lda, T* B, usize ldb) noexcept;
template <>
inline void dispatch_trmm<f32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                               usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmFloat)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trmm<f64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                               usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmDouble)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trmm<c32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                               usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmComplexFloat)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trmm<c64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                               usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmComplexDouble)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}

template <typename T>
inline void dispatch_trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n,
                          T alpha, const T* A, usize lda, T* B, usize ldb) noexcept;
template <>
inline void dispatch_trsm<f32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                               usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmFloat)(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trsm<f64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                               usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmDouble)(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trsm<c32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                               usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmComplexFloat)(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trsm<c64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                               usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmComplexDouble)(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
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
    if (n >= 128) {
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
void trsm(
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == T(0)) {
        dispatch_scale_mat(m, n, T(0), b, ldb);
        return;
    }
    if constexpr (RealScalar<T>) {
        if (trans == MatrixTranspose::ConjTrans) trans = MatrixTranspose::Trans;
    }
    const usize tdim = (side == MatrixSide::Left) ? m : n;
    const usize odim = (side == MatrixSide::Left) ? n : m;
    const usize work = linalg_detail::gemm_work_units<T>(tdim, tdim, odim) / 2;
    const u32 max_t = (odim >= 24) ? as<u32>(odim / 12) : 1u;
    const usize min_trsm_work = (odim >= 192) ? 1600000 : 3200000;
    const usize trsm_per_thread = (odim >= 192) ? 450000 : 750000;
    const u32 nt = ((tdim > 64 || odim > 64) && odim >= 24 && work >= min_trsm_work)
                       ? linalg_detail::effective_threads(work, trsm_per_thread, max_t)
                       : 1u;
    if (nt > 1u) {
        const usize calign = (side == MatrixSide::Left)
                                 ? (RealScalar<T> ? 6 : 12)
                                 : ((odim >= as<usize>(nt) * 48) ? 48 : ((odim >= as<usize>(nt) * 24) ? 24 : 16));
        linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
            usize beg = 0;
            usize end = 0;
            linalg_detail::split_aligned_range(odim, tid, actual_nt, calign, beg, end);
            if (beg < end) {
                const usize cnt = end - beg;
                if (side == MatrixSide::Left) {
                    dispatch_trsm(side, uplo, trans, diag, m, cnt, alpha, a, lda, b + beg * ldb, ldb);
                } else {
                    dispatch_trsm(side, uplo, trans, diag, cnt, n, alpha, a, lda, b + beg, ldb);
                }
            }
        });
        return;
    }
    dispatch_trsm(side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
}

template <LinalgScalar T>
void trsm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        trsm(side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    } else {
        trsm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), trans, diag, n, m, alpha, a, lda, b, ldb);
    }
}

template <LinalgScalar T>
void trmm(
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    if (m == 0 || n == 0) return;
    if (alpha == T(0)) {
        dispatch_scale_mat(m, n, T(0), b, ldb);
        return;
    }
    if constexpr (RealScalar<T>) {
        if (trans_a == MatrixTranspose::ConjTrans) trans_a = MatrixTranspose::Trans;
    }
    constexpr usize max_inner_mt_tdim = (sizeof(T) == 16) ? 2048 : 4096;
    const usize tdim = (side == MatrixSide::Left) ? m : n;
    const usize odim = (side == MatrixSide::Left) ? n : m;
    if (tdim > max_inner_mt_tdim) {
        const usize work = linalg_detail::gemm_work_units<T>(tdim, tdim, odim) / 2;
        const u32 max_t = (odim >= 24) ? as<u32>(odim / 12) : 1u;
        const u32 nt = (odim >= 24 && work >= 2400000) ? linalg_detail::effective_threads(work, 800000, max_t) : 1u;
        if (nt > 1u) {
            const usize calign = (side == MatrixSide::Left)
                                     ? ((odim >= as<usize>(nt) * 24) ? 24 : 12)
                                     : ((odim >= as<usize>(nt) * 48) ? 48 : ((odim >= as<usize>(nt) * 24) ? 24 : 16));
            linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
                usize beg = 0;
                usize end = 0;
                linalg_detail::split_aligned_range(odim, tid, actual_nt, calign, beg, end);
                if (beg < end) {
                    const usize cnt = end - beg;
                    if (side == MatrixSide::Left) {
                        dispatch_trmm(side, uplo, trans_a, diag, m, cnt, alpha, a, lda, b + beg * ldb, ldb);
                    } else {
                        dispatch_trmm(side, uplo, trans_a, diag, cnt, n, alpha, a, lda, b + beg, ldb);
                    }
                }
            });
            return;
        }
    }
    dispatch_trmm(side, uplo, trans_a, diag, m, n, alpha, a, lda, b, ldb);
}

template <LinalgScalar T>
void trmm(
    MatrixLayout layout,
    MatrixSide side,
    MatrixUplo uplo,
    MatrixTranspose trans_a,
    MatrixDiag diag,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        trmm(side, uplo, trans_a, diag, m, n, alpha, a, lda, b, ldb);
    } else {
        trmm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), trans_a, diag, n, m, alpha, a, lda, b, ldb);
    }
}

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

template void trsm<f32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trsm<f64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trsm<c32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trsm<c64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void trsm<f32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trsm<f64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trsm<c32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trsm<c64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void trmm<f32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trmm<f64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trmm<c32>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trmm<c64>(MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

template void trmm<f32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f32, const f32*, usize, f32*, usize) noexcept;
template void trmm<f64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, f64, const f64*, usize, f64*, usize) noexcept;
template void trmm<c32>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c32, const c32*, usize, c32*, usize) noexcept;
template void trmm<c64>(MatrixLayout, MatrixSide, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, c64, const c64*, usize, c64*, usize) noexcept;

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
