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
                keel::linalg::scal(m, alpha, B + j * ldb);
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
            if (current_beta == R(0)) {
                for (keel::usize ii = ii_beg; ii < ii_end; ++ii) col_c[ii] = src[ii];
            } else if (current_beta == R(1)) {
                for (keel::usize ii = ii_beg; ii < ii_end; ++ii) col_c[ii] += src[ii];
            } else {
                for (keel::usize ii = ii_beg; ii < ii_end; ++ii) {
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

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(n, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(mc_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc_alloc * nc_alloc_pad, 64);
    R* a_pack = a_pack_slice.data();
    R* b_pack = b_pack_slice.data();
    alignas(64) R tmp_c[64 * kNr];

    for (keel::usize jc = 0; jc < n; jc += nc_block) {
        const keel::usize nc = keel::min(nc_block, n - jc);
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

                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + jr * kc;
                    for (keel::usize ir = 0; ir < mc; ir += mr) {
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
    keel::Atomic<keel::usize>* next_tile;
};

template <keel::usize kMrVec, keel::usize kNr, RealScalar R>
HWY_NOINLINE void GemmtRealMtWorker(const GemmtRealMtParams<R>& p, keel::u32 tid, keel::u32 nt,
                                    linalg_detail::TeamBarrier& bar) noexcept {
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;
    constexpr keel::usize kMacroM = 2;
    constexpr keel::usize kMacroN = 2;
    const keel::usize macro_m = kMacroM * p.mr;
    const keel::usize macro_n = kMacroN * nr;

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
                if (tid == 0u) {
                    p.next_tile->store(0, keel::MemoryOrder::Relaxed);
                }
                bar.wait(sense);

                const keel::usize mt_m = (m_cur + macro_m - 1) / macro_m;
                const keel::usize mt_n = (nc + macro_n - 1) / macro_n;
                const keel::usize total_macro = mt_m * mt_n;

                for (;;) {
                    const keel::usize idx = p.next_tile->fetch_add(1, keel::MemoryOrder::Relaxed);
                    if (idx >= total_macro) break;
                    const keel::usize mb = idx % mt_m;
                    const keel::usize nb = idx / mt_m;
                    const keel::usize ir_base = mb * macro_m;
                    const keel::usize jr_base = nb * macro_n;
                    const keel::usize ir_lim = keel::min(ir_base + macro_m, m_cur);
                    const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);

                    if (p.is_upper && (m0 + ir_base) >= (jc + jr_lim)) continue;
                    if (!p.is_upper && (m0 + ir_lim) <= (jc + jr_base)) continue;

                    for (keel::usize jr = jr_base; jr < jr_lim; jr += nr) {
                        const keel::usize cur_nr = keel::min(nr, jr_lim - jr);
                        const R* b_tile = p.b_pack_slab + jr * kc;
                        for (keel::usize ir = ir_base; ir < ir_lim; ir += p.mr) {
                            const keel::usize cur_mr = keel::min(p.mr, ir_lim - ir);
                            GemmtRunMicroTileReal<kMrVec, kNr, R>(p.is_upper, p.alpha, p.C, p.ldc, p.mr, m0, jc, kc,
                                                                  current_beta, ir, jr, cur_mr, cur_nr,
                                                                  p.a_pack_slab + ir * kc, b_tile, tmp_c);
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
    const keel::u32 nt_req = (n >= 64) ? linalg_detail::effective_threads(tri_work, 4500000) : 1u;

    if (nt_req <= 1u) {
        GemmtRealSingle<kMrVec, kNr, R>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
        return;
    }

    constexpr keel::usize base_slab = (sizeof(R) == 4) ? 4096 : 2048;
    const keel::usize n_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize nc_step = (n > nc_block && n <= nc_block + nc_block / 4) ? RoundUpSize<R>(n, nr) : nc_block;
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(n, n_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc_alloc * nc_alloc_pad, 64);
    keel::Atomic<keel::usize> next_tile{0};

    const GemmtRealMtParams<R> params{
        uplo == MatrixUplo::Upper, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr, n_slab_max, nc_step,
        a_pack_slice.data(), b_pack_slice.data(), &next_tile,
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

    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize mc_alloc_pad = RoundUpSize<R>(keel::min(n, mc_block), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_block), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(2 * mc_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(2 * kc_alloc * nc_alloc_pad, 64);
    R* a_pack = a_pack_slice.data();
    R* b_pack = b_pack_slice.data();
    alignas(64) C tmp_c[64 * kNr];

    for (keel::usize jc = 0; jc < n; jc += nc_block) {
        const keel::usize nc = keel::min(nc_block, n - jc);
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

                for (keel::usize jr = 0; jr < nc; jr += nr) {
                    const keel::usize cur_nr = keel::min(nr, nc - jr);
                    const R* b_tile = b_pack + 2 * jr * kc;
                    for (keel::usize ir = 0; ir < mc; ir += mr) {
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
    keel::Atomic<keel::usize>* next_tile;
};

template <keel::usize kMrRealVec, keel::usize kNr, ComplexScalar C>
HWY_NOINLINE void GemmtComplexMtWorker(const GemmtComplexMtParams<C>& p, keel::u32 tid, keel::u32 nt,
                                       linalg_detail::TeamBarrier& bar) noexcept {
    using R = RealOf<C>;
    constexpr keel::usize nr = kNr;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize kMacroM = 2;
    constexpr keel::usize kMacroN = 2;
    const keel::usize macro_m = kMacroM * p.mr;
    const keel::usize macro_n = kMacroN * nr;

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
                if (tid == 0u) {
                    p.next_tile->store(0, keel::MemoryOrder::Relaxed);
                }
                bar.wait(sense);

                const keel::usize mt_m = (m_cur + macro_m - 1) / macro_m;
                const keel::usize mt_n = (nc + macro_n - 1) / macro_n;
                const keel::usize total_macro = mt_m * mt_n;

                for (;;) {
                    const keel::usize idx = p.next_tile->fetch_add(1, keel::MemoryOrder::Relaxed);
                    if (idx >= total_macro) break;
                    const keel::usize mb = idx % mt_m;
                    const keel::usize nb = idx / mt_m;
                    const keel::usize ir_base = mb * macro_m;
                    const keel::usize jr_base = nb * macro_n;
                    const keel::usize ir_lim = keel::min(ir_base + macro_m, m_cur);
                    const keel::usize jr_lim = keel::min(jr_base + macro_n, nc);

                    if (p.is_upper && (m0 + ir_base) >= (jc + jr_lim)) continue;
                    if (!p.is_upper && (m0 + ir_lim) <= (jc + jr_base)) continue;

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
    const keel::usize mr = kMrRealVec * (N / 2);
    constexpr keel::usize nr = kNr;

    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize tri_work = linalg_detail::gemm_work_units<C>(n, n, k) / 2;
    const keel::u32 nt_req = (n >= 48) ? linalg_detail::effective_threads(tri_work, 4500000) : 1u;

    if (nt_req <= 1u) {
        GemmtComplexSingle<kMrRealVec, kNr, C>(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc,
                                               mr);
        return;
    }

    constexpr keel::usize base_slab = (sizeof(C) == 8) ? 2048 : 1024;
    const keel::usize n_slab_max = RoundUpSize<R>(base_slab, mr);
    const keel::usize nc_step = (n > nc_block && n <= nc_block + nc_block / 4) ? RoundUpSize<R>(n, nr) : nc_block;
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(n, n_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(2 * m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(2 * kc_alloc * nc_alloc_pad, 64);
    keel::Atomic<keel::usize> next_tile{0};

    const GemmtComplexMtParams<C> params{
        uplo == MatrixUplo::Upper, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C_mat, ldc, mr, n_slab_max,
        nc_step, a_pack_slice.data(), b_pack_slice.data(), &next_tile,
    };

    linalg_detail::parallel_team(nt_req, [&](keel::u32 tid, keel::u32 nt, linalg_detail::TeamBarrier& bar) noexcept {
        GemmtComplexMtWorker<kMrRealVec, kNr, C>(params, tid, nt, bar);
    });
}

// ============================================================================
// SYMM / HEMM Kernels
// ============================================================================

template <RealScalar R>
void PackSymmARealBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize mc, keel::usize kc,
                        keel::usize mr, const R* A, keel::usize lda, R* a_pack) noexcept {
    for (keel::usize ii = 0; ii < mc; ii += mr) {
        const keel::usize cur_mr = keel::min(mr, mc - ii);
        R* a_p = a_pack + ii * kc;
        for (keel::usize kk = 0; kk < kc; ++kk) {
            const keel::usize gc = c0 + kk;
            R* dst = a_p + kk * mr;
            for (keel::usize r = 0; r < cur_mr; ++r) {
                dst[r] = SymmHermElem(A, lda, uplo, r0 + ii + r, gc, false);
            }
            for (keel::usize r = cur_mr; r < mr; ++r) {
                dst[r] = R(0);
            }
        }
    }
}

template <RealScalar R>
void PackSymmBRealBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize kc, keel::usize nc,
                        keel::usize nr, const R* A, keel::usize lda, R* b_pack) noexcept {
    for (keel::usize jr = 0; jr < nc; jr += nr) {
        const keel::usize cur_nr = keel::min(nr, nc - jr);
        R* b_p = b_pack + jr * kc;
        for (keel::usize kk = 0; kk < kc; ++kk) {
            const keel::usize gr = r0 + kk;
            R* dst = b_p + kk * nr;
            for (keel::usize c = 0; c < cur_nr; ++c) {
                dst[c] = SymmHermElem(A, lda, uplo, gr, c0 + jr + c, false);
            }
            for (keel::usize c = cur_nr; c < nr; ++c) {
                dst[c] = R(0);
            }
        }
    }
}

template <ComplexScalar C, bool kIsHerm>
void PackSymmHermAComplexBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize mc, keel::usize kc,
                                keel::usize mr_cplx, const C* A, keel::usize lda, RealOf<C>* a_pack_r) noexcept {
    using R = RealOf<C>;
    const keel::usize a_stride = 2 * mr_cplx;
    for (keel::usize ii = 0; ii < mc; ii += mr_cplx) {
        const keel::usize cur_mr = keel::min(mr_cplx, mc - ii);
        R* a_p = a_pack_r + 2 * ii * kc;
        for (keel::usize kk = 0; kk < kc; ++kk) {
            const keel::usize gc = c0 + kk;
            R* dst = a_p + kk * a_stride;
            for (keel::usize r = 0; r < cur_mr; ++r) {
                const C val = SymmHermElem(A, lda, uplo, r0 + ii + r, gc, kIsHerm);
                dst[2 * r + 0] = val.real();
                dst[2 * r + 1] = val.imag();
            }
            for (keel::usize r = cur_mr; r < mr_cplx; ++r) {
                dst[2 * r + 0] = R(0);
                dst[2 * r + 1] = R(0);
            }
        }
    }
}

template <ComplexScalar C, bool kIsHerm>
void PackSymmHermBComplexBlock(MatrixUplo uplo, keel::usize r0, keel::usize c0, keel::usize kc, keel::usize nc,
                                keel::usize nr, const C* A, keel::usize lda, RealOf<C>* b_pack_r) noexcept {
    using R = RealOf<C>;
    const keel::usize b_stride = 2 * nr;
    for (keel::usize jr = 0; jr < nc; jr += nr) {
        const keel::usize cur_nr = keel::min(nr, nc - jr);
        R* b_p = b_pack_r + 2 * jr * kc;
        for (keel::usize kk = 0; kk < kc; ++kk) {
            const keel::usize gr = r0 + kk;
            R* dst = b_p + kk * b_stride;
            for (keel::usize c = 0; c < cur_nr; ++c) {
                const C val = SymmHermElem(A, lda, uplo, gr, c0 + jr + c, kIsHerm);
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
            PackSymmBRealBlock(uplo, pc, gj0, kc, nc_pack, kNr, A, lda, dst);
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
            PackSymmARealBlock(uplo, gi0, pc, mc_pack, kc, mr, A, lda, dst);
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
    keel::usize m_tiles;
    keel::usize n_tiles;
    keel::usize m_slab_max;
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
    constexpr keel::usize mc_block = GemmBlocking<R>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<R>::kKc;

    keel::u32 tm_eff = p.tm;
    keel::u32 tn_eff = p.tn;
    if (nt != p.actual_threads) {
        linalg_detail::choose_2d_grid(nt, p.m_tiles, p.n_tiles, p.m, p.n, tm_eff, tn_eff);
    }
    const keel::u32 active_nt = tm_eff * tn_eff;
    const bool in_grid = (tid < active_nt);
    const keel::u32 tid_m = in_grid ? (tid / tn_eff) : 0u;
    const keel::u32 tid_n = in_grid ? (tid % tn_eff) : 0u;
    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const R current_beta = (pc == 0) ? p.beta : R(1);

        for (keel::usize m0 = 0; m0 < p.m; m0 += p.m_slab_max) {
            const keel::usize m_cur = keel::min(p.m_slab_max, p.m - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;

                if (jc == 0) {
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
                        const keel::usize i_beg = tm_t0 * p.mr;
                        const keel::usize i_end = keel::min(tm_t1 * p.mr, m_cur);
                        for (keel::usize ir_blk = i_beg; ir_blk < i_end; ir_blk += mc_block) {
                            const keel::usize ir_blk_end = keel::min(ir_blk + mc_block, i_end);
                            for (keel::usize jr_idx = tn_t0; jr_idx < tn_t1; ++jr_idx) {
                                const keel::usize jr = jr_idx * nr;
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = p.b_pack_slab + jr * kc;
                                for (keel::usize ir = ir_blk; ir < ir_blk_end; ir += p.mr) {
                                    const keel::usize cur_mr = keel::min(p.mr, ir_blk_end - ir);
                                    MicrokernelReal<kMrVec, kNr>(kc, cur_mr, cur_nr, p.alpha,
                                                                 p.a_pack_slab + ir * kc, b_tile, current_beta,
                                                                 p.C + (m0 + ir) + (jc + jr) * p.ldc, p.ldc);
                                }
                            }
                        }
                    }
                }

                const bool last_iter = (pc + kc_block >= p.k) && (m0 + p.m_slab_max >= p.m) && (jc + p.nc_step >= p.n);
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
            for (keel::usize j = 0; j < n; ++j) keel::linalg::scal(m, beta, C + j * ldc);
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

    const keel::usize k = (side == MatrixSide::Left) ? m : n;
    const keel::usize m_tiles = (m + mr - 1) / mr;
    const keel::usize n_tiles = (n + nr - 1) / nr;
    const keel::usize work_units = linalg_detail::gemm_work_units<R>(m, n, k);
    const keel::u32 max_tile_threads =
        as<keel::u32>(keel::min(m_tiles * n_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
    const keel::u32 req_threads = linalg_detail::effective_threads(work_units, 2000000, max_tile_threads);

    keel::u32 tm = 1u;
    keel::u32 tn = 1u;
    if (req_threads > 1u) {
        linalg_detail::choose_2d_grid(req_threads, m_tiles, n_tiles, m, n, tm, tn);
    }
    const keel::u32 actual_threads = tm * tn;

    if (actual_threads <= 1u) {
        SymmRealSingle<kMrVec, kNr, R>(side, uplo, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, mr);
        return;
    }

    constexpr keel::usize base_slab = (sizeof(R) == 4) ? 4096 : 2048;
    const keel::usize m_slab_max = RoundUpSize<R>(keel::max(mc_block * as<keel::usize>(tm), base_slab), mr);
    const keel::usize nc_step = (n > nc_block && n <= nc_block + nc_block / 4) ? RoundUpSize<R>(n, nr) : nc_block;
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(m, m_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(kc_alloc * nc_alloc_pad, 64);

    const SymmRealMtParams<R> params{
        side, uplo, m,   n,           k,           alpha,   A,       lda,          B,
        ldb,  beta, C,   ldc,         mr,          m_tiles, n_tiles, m_slab_max,   nc_step,
        a_pack_slice.data(), b_pack_slice.data(), actual_threads, tm, tn,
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
            PackSymmHermBComplexBlock<C, kIsHerm>(uplo, pc, gj0, kc, nc_pack, kNr, A, lda, dst);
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
            PackSymmHermAComplexBlock<C, kIsHerm>(uplo, gi0, pc, mc_pack, kc, mr, A, lda, dst);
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
    keel::usize m_tiles;
    keel::usize n_tiles;
    keel::usize m_slab_max;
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
    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;

    keel::u32 tm_eff = p.tm;
    keel::u32 tn_eff = p.tn;
    if (nt != p.actual_threads) {
        linalg_detail::choose_2d_grid(nt, p.m_tiles, p.n_tiles, p.m, p.n, tm_eff, tn_eff);
    }
    const keel::u32 active_nt = tm_eff * tn_eff;
    const bool in_grid = (tid < active_nt);
    const keel::u32 tid_m = in_grid ? (tid / tn_eff) : 0u;
    const keel::u32 tid_n = in_grid ? (tid % tn_eff) : 0u;
    keel::u32 sense = 0u;

    for (keel::usize pc = 0; pc < p.k; pc += kc_block) {
        const keel::usize kc = keel::min(kc_block, p.k - pc);
        const C current_beta = (pc == 0) ? p.beta : C(R(1), R(0));

        for (keel::usize m0 = 0; m0 < p.m; m0 += p.m_slab_max) {
            const keel::usize m_cur = keel::min(p.m_slab_max, p.m - m0);
            const keel::usize m_cur_tiles = (m_cur + p.mr - 1) / p.mr;

            for (keel::usize jc = 0; jc < p.n; jc += p.nc_step) {
                const keel::usize nc = keel::min(p.nc_step, p.n - jc);
                const keel::usize n_cur_tiles = (nc + nr - 1) / nr;

                if (jc == 0) {
                    keel::usize ir_t0 = 0;
                    keel::usize ir_t1 = 0;
                    linalg_detail::split_range(m_cur_tiles, tid, nt, ir_t0, ir_t1);
                    if (ir_t0 < ir_t1) {
                        const keel::usize ir_off = ir_t0 * p.mr;
                        const keel::usize mc_pack = keel::min((ir_t1 - ir_t0) * p.mr, m_cur - ir_off);
                        SymmPackAComplexSlice<kMrRealVec, C, kIsHerm>(p.side, p.uplo, p.A, p.lda, p.B, p.ldb, p.mr, pc,
                                                                      m0, kc, mc_pack, ir_off,
                                                                      p.a_pack_slab + 2 * ir_off * kc);
                    }
                }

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
                        const keel::usize i_beg = tm_t0 * p.mr;
                        const keel::usize i_end = keel::min(tm_t1 * p.mr, m_cur);
                        for (keel::usize ir_blk = i_beg; ir_blk < i_end; ir_blk += mc_block) {
                            const keel::usize ir_blk_end = keel::min(ir_blk + mc_block, i_end);
                            for (keel::usize jr_idx = tn_t0; jr_idx < tn_t1; ++jr_idx) {
                                const keel::usize jr = jr_idx * nr;
                                const keel::usize cur_nr = keel::min(nr, nc - jr);
                                const R* b_tile = p.b_pack_slab + 2 * jr * kc;
                                for (keel::usize ir = ir_blk; ir < ir_blk_end; ir += p.mr) {
                                    const keel::usize cur_mr = keel::min(p.mr, ir_blk_end - ir);
                                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(
                                        kc, cur_mr, cur_nr, &p.alpha, p.a_pack_slab + 2 * ir * kc, b_tile,
                                        &current_beta, p.C_mat + (m0 + ir) + (jc + jr) * p.ldc, p.ldc);
                                }
                            }
                        }
                    }
                }

                const bool last_iter = (pc + kc_block >= p.k) && (m0 + p.m_slab_max >= p.m) && (jc + p.nc_step >= p.n);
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
            for (keel::usize j = 0; j < n; ++j) keel::linalg::scal(m, beta, C_mat + j * ldc);
        }
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = kMrRealVec * (N / 2);
    constexpr keel::usize nr = kNr;

    constexpr keel::usize mc_block = GemmBlocking<C>::kMc;
    constexpr keel::usize kc_block = GemmBlocking<C>::kKc;
    constexpr keel::usize nc_block = GemmBlocking<C>::kNc;

    const keel::usize k = (side == MatrixSide::Left) ? m : n;
    const keel::usize m_tiles = (m + mr - 1) / mr;
    const keel::usize n_tiles = (n + nr - 1) / nr;
    const keel::usize work_units = linalg_detail::gemm_work_units<C>(m, n, k);
    const keel::u32 max_tile_threads =
        as<keel::u32>(keel::min(m_tiles * n_tiles, as<keel::usize>(linalg_detail::kMaxTeamThreads)));
    const keel::u32 req_threads = linalg_detail::effective_threads(work_units, 2000000, max_tile_threads);

    keel::u32 tm = 1u;
    keel::u32 tn = 1u;
    if (req_threads > 1u) {
        linalg_detail::choose_2d_grid(req_threads, m_tiles, n_tiles, m, n, tm, tn);
    }
    const keel::u32 actual_threads = tm * tn;

    if (actual_threads <= 1u) {
        SymmHermComplexSingle<kMrRealVec, kNr, C, kIsHerm>(side, uplo, m, n, k, alpha, A, lda, B, ldb, beta, C_mat,
                                                           ldc, mr);
        return;
    }

    constexpr keel::usize base_slab = (sizeof(C) == 8) ? 2048 : 1024;
    const keel::usize m_slab_max = RoundUpSize<R>(keel::max(mc_block * as<keel::usize>(tm), base_slab), mr);
    const keel::usize nc_step = (n > nc_block && n <= nc_block + nc_block / 4) ? RoundUpSize<R>(n, nr) : nc_block;
    const keel::usize kc_alloc = keel::min(k, kc_block);
    const keel::usize m_slab_alloc_pad = RoundUpSize<R>(keel::min(m, m_slab_max), mr);
    const keel::usize nc_alloc_pad = RoundUpSize<R>(keel::min(n, nc_step), nr);

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    auto a_pack_slice = scratch.alloc_slice<R>(2 * m_slab_alloc_pad * kc_alloc, 64);
    auto b_pack_slice = scratch.alloc_slice<R>(2 * kc_alloc * nc_alloc_pad, 64);

    const SymmComplexMtParams<C> params{
        side, uplo, m,     n,           k,           alpha,   A,       lda,          B,
        ldb,  beta, C_mat, ldc,         mr,          m_tiles, n_tiles, m_slab_max,   nc_step,
        a_pack_slice.data(), b_pack_slice.data(), actual_threads, tm, tn,
    };

    linalg_detail::parallel_team(actual_threads, [&](keel::u32 tid, keel::u32 nt,
                                                      linalg_detail::TeamBarrier& bar) noexcept {
        SymmHermComplexMtWorker<kMrRealVec, kNr, C, kIsHerm>(params, tid, nt, bar);
    });
}

// ============================================================================
// TRMM Diagonal Block Kernels (in-place via packed scratch B strip)
// ============================================================================

template <RealScalar R>
void TrmmDiagRealKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                        keel::usize n, R alpha, const R* A, keel::usize lda, R* B, keel::usize ldb) noexcept {
    if (m == 0 || n == 0) return;

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrVec = Blas3TileConfig::kRealMrVec;
    constexpr keel::usize kNr = Blas3TileConfig::kRealNr;
    const keel::usize mr = kMrVec * N;
    constexpr keel::usize nr = kNr;

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (side == MatrixSide::Left) {
        const keel::usize m_pad = RoundUpSize<R>(m, mr);
        const keel::usize nc_strip = keel::min(n, GemmBlocking<R>::kNc);
        const keel::usize nc_pad = RoundUpSize<R>(nc_strip, nr);
        auto a_pack_slice = scratch.alloc_slice<R>(m_pad * m, 64);
        auto b_pack_slice = scratch.alloc_slice<R>(m * nc_pad, 64);
        R* a_pack = a_pack_slice.data();
        R* b_pack = b_pack_slice.data();

        for (keel::usize ii = 0; ii < m; ii += mr) {
            const keel::usize cur_mr = keel::min(mr, m - ii);
            R* a_p = a_pack + ii * m;
            for (keel::usize kk = 0; kk < m; ++kk) {
                R* dst = a_p + kk * mr;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    dst[r] = TriOpElem(uplo, transa, diag, ii + r, kk, A, lda);
                }
                for (keel::usize r = cur_mr; r < mr; ++r) dst[r] = R(0);
            }
        }

        for (keel::usize jc = 0; jc < n; jc += nc_strip) {
            const keel::usize cur_nc = keel::min(nc_strip, n - jc);
            PackBReal(m, cur_nc, nr, MatrixTranspose::NoTrans, B + jc * ldb, ldb, b_pack);
            for (keel::usize jr = 0; jr < cur_nc; jr += nr) {
                const keel::usize cur_nr = keel::min(nr, cur_nc - jr);
                const R* b_tile = b_pack + jr * m;
                for (keel::usize ir = 0; ir < m; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, m - ir);
                    MicrokernelReal<kMrVec, kNr>(m, cur_mr, cur_nr, alpha, a_pack + ir * m, b_tile, R(0),
                                                 B + ir + (jc + jr) * ldb, ldb);
                }
            }
        }
    } else {
        const keel::usize n_pad = RoundUpSize<R>(n, nr);
        const keel::usize mc_strip = keel::min(m, GemmBlocking<R>::kMc);
        const keel::usize mc_pad = RoundUpSize<R>(mc_strip, mr);
        auto b_pack_slice = scratch.alloc_slice<R>(n * n_pad, 64);
        auto a_pack_slice = scratch.alloc_slice<R>(mc_pad * n, 64);
        R* b_pack = b_pack_slice.data();
        R* a_pack = a_pack_slice.data();

        for (keel::usize jr = 0; jr < n; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, n - jr);
            R* b_p = b_pack + jr * n;
            for (keel::usize kk = 0; kk < n; ++kk) {
                R* dst = b_p + kk * nr;
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    dst[c] = TriOpElem(uplo, transa, diag, kk, jr + c, A, lda);
                }
                for (keel::usize c = cur_nr; c < nr; ++c) dst[c] = R(0);
            }
        }

        for (keel::usize ic = 0; ic < m; ic += mc_strip) {
            const keel::usize cur_mc = keel::min(mc_strip, m - ic);
            PackAReal<kMrVec>(cur_mc, n, MatrixTranspose::NoTrans, B + ic, ldb, a_pack);
            for (keel::usize jr = 0; jr < n; jr += nr) {
                const keel::usize cur_nr = keel::min(nr, n - jr);
                const R* b_tile = b_pack + jr * n;
                for (keel::usize ir = 0; ir < cur_mc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, cur_mc - ir);
                    MicrokernelReal<kMrVec, kNr>(n, cur_mr, cur_nr, alpha, a_pack + ir * n, b_tile, R(0),
                                                 B + (ic + ir) + jr * ldb, ldb);
                }
            }
        }
    }
}

template <ComplexScalar C>
void TrmmDiagComplexKernel(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                           keel::usize n, C alpha, const C* A, keel::usize lda, C* B, keel::usize ldb) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return;

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    constexpr keel::usize kMrRealVec = Blas3TileConfig::kCplxMrRealVec;
    constexpr keel::usize kNr = Blas3TileConfig::kCplxNr;
    const keel::usize mr = kMrRealVec * (N / 2);
    constexpr keel::usize nr = kNr;
    const C zero_c(R(0), R(0));

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (side == MatrixSide::Left) {
        const keel::usize m_pad = RoundUpSize<R>(m, mr);
        const keel::usize nc_strip = keel::min(n, GemmBlocking<C>::kNc);
        const keel::usize nc_pad = RoundUpSize<R>(nc_strip, nr);
        auto a_pack_slice = scratch.alloc_slice<R>(2 * m_pad * m, 64);
        auto b_pack_slice = scratch.alloc_slice<R>(2 * m * nc_pad, 64);
        R* a_pack = a_pack_slice.data();
        R* b_pack = b_pack_slice.data();

        const keel::usize a_stride = 2 * mr;
        for (keel::usize ii = 0; ii < m; ii += mr) {
            const keel::usize cur_mr = keel::min(mr, m - ii);
            R* a_p = a_pack + 2 * ii * m;
            for (keel::usize kk = 0; kk < m; ++kk) {
                R* dst = a_p + kk * a_stride;
                for (keel::usize r = 0; r < cur_mr; ++r) {
                    const C val = TriOpElem(uplo, transa, diag, ii + r, kk, A, lda);
                    dst[2 * r + 0] = val.real();
                    dst[2 * r + 1] = val.imag();
                }
                for (keel::usize r = cur_mr; r < mr; ++r) {
                    dst[2 * r + 0] = R(0);
                    dst[2 * r + 1] = R(0);
                }
            }
        }

        for (keel::usize jc = 0; jc < n; jc += nc_strip) {
            const keel::usize cur_nc = keel::min(nc_strip, n - jc);
            PackBComplex(m, cur_nc, nr, MatrixTranspose::NoTrans, B + jc * ldb, ldb, b_pack);
            for (keel::usize jr = 0; jr < cur_nc; jr += nr) {
                const keel::usize cur_nr = keel::min(nr, cur_nc - jr);
                const R* b_tile = b_pack + 2 * jr * m;
                for (keel::usize ir = 0; ir < m; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, m - ir);
                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(m, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * m,
                                                                   b_tile, &zero_c, B + ir + (jc + jr) * ldb, ldb);
                }
            }
        }
    } else {
        const keel::usize n_pad = RoundUpSize<R>(n, nr);
        const keel::usize mc_strip = keel::min(m, GemmBlocking<C>::kMc);
        const keel::usize mc_pad = RoundUpSize<R>(mc_strip, mr);
        auto b_pack_slice = scratch.alloc_slice<R>(2 * n * n_pad, 64);
        auto a_pack_slice = scratch.alloc_slice<R>(2 * mc_pad * n, 64);
        R* b_pack = b_pack_slice.data();
        R* a_pack = a_pack_slice.data();

        const keel::usize b_stride = 2 * nr;
        for (keel::usize jr = 0; jr < n; jr += nr) {
            const keel::usize cur_nr = keel::min(nr, n - jr);
            R* b_p = b_pack + 2 * jr * n;
            for (keel::usize kk = 0; kk < n; ++kk) {
                R* dst = b_p + kk * b_stride;
                for (keel::usize c = 0; c < cur_nr; ++c) {
                    const C val = TriOpElem(uplo, transa, diag, kk, jr + c, A, lda);
                    dst[2 * c + 0] = val.real();
                    dst[2 * c + 1] = val.imag();
                }
                for (keel::usize c = cur_nr; c < nr; ++c) {
                    dst[2 * c + 0] = R(0);
                    dst[2 * c + 1] = R(0);
                }
            }
        }

        for (keel::usize ic = 0; ic < m; ic += mc_strip) {
            const keel::usize cur_mc = keel::min(mc_strip, m - ic);
            PackAComplexInterleaved<kMrRealVec>(cur_mc, n, MatrixTranspose::NoTrans, B + ic, ldb, a_pack);
            for (keel::usize jr = 0; jr < n; jr += nr) {
                const keel::usize cur_nr = keel::min(nr, n - jr);
                const R* b_tile = b_pack + 2 * jr * n;
                for (keel::usize ir = 0; ir < cur_mc; ir += mr) {
                    const keel::usize cur_mr = keel::min(mr, cur_mc - ir);
                    MicrokernelComplexInterleaved<kMrRealVec, kNr>(n, cur_mr, cur_nr, &alpha, a_pack + 2 * ir * n,
                                                                   b_tile, &zero_c, B + (ic + ir) + jr * ldb, ldb);
                }
            }
        }
    }
}

// ============================================================================
// TRSM SIMD Base Kernels (m <= 32 for Left, n <= 32 for Right)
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

    alignas(64) R inv_d[32];
    const keel::usize kdim = (side == MatrixSide::Left) ? m : n;
    for (keel::usize k = 0; k < kdim; ++k) {
        inv_d[k] = is_unit ? R(1) : (R(1) / A[k + k * lda]);
    }

    if (side == MatrixSide::Left) {
        alignas(64) R ap[32 * 32];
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
            alignas(64) R w[32 * 32];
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
                    keel::linalg::scal(m, dk, kcol);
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
                    keel::linalg::axpy(m, -akj, kcol, B + j * ldb);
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

void TrmmDiagFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                   keel::usize n, keel::f32 alpha, const keel::f32* A, keel::usize lda, keel::f32* B,
                   keel::usize ldb) {
    TrmmDiagRealKernel<keel::f32>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
void TrmmDiagDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                    keel::usize n, keel::f64 alpha, const keel::f64* A, keel::usize lda, keel::f64* B,
                    keel::usize ldb) {
    TrmmDiagRealKernel<keel::f64>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
void TrmmDiagComplexFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                          keel::usize n, keel::c32 alpha, const keel::c32* A, keel::usize lda, keel::c32* B,
                          keel::usize ldb) {
    TrmmDiagComplexKernel<keel::c32>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
void TrmmDiagComplexDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, keel::usize m,
                           keel::usize n, keel::c64 alpha, const keel::c64* A, keel::usize lda, keel::c64* B,
                           keel::usize ldb) {
    TrmmDiagComplexKernel<keel::c64>(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}

void TrsmBaseFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                   keel::usize n, const keel::f32* A, keel::usize lda, keel::f32* B, keel::usize ldb) {
    TrsmBaseRealKernel<keel::f32>(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}
void TrsmBaseDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                    keel::usize n, const keel::f64* A, keel::usize lda, keel::f64* B, keel::usize ldb) {
    TrsmBaseRealKernel<keel::f64>(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}
void TrsmBaseComplexFloat(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                          keel::usize n, const keel::c32* A, keel::usize lda, keel::c32* B, keel::usize ldb) {
    TrsmBaseComplexKernel<keel::c32>(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}
void TrsmBaseComplexDouble(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, keel::usize m,
                           keel::usize n, const keel::c64* A, keel::usize lda, keel::c64* B, keel::usize ldb) {
    TrsmBaseComplexKernel<keel::c64>(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}

} // namespace HWY_NAMESPACE
} // namespace keel::linalg

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::linalg {

HWY_EXPORT(ScaleMatFloat);
HWY_EXPORT(ScaleMatDouble);
HWY_EXPORT(ScaleMatComplexFloat);
HWY_EXPORT(ScaleMatComplexDouble);

HWY_EXPORT(GemmtFloat);
HWY_EXPORT(GemmtDouble);
HWY_EXPORT(GemmtComplexFloat);
HWY_EXPORT(GemmtComplexDouble);

HWY_EXPORT(SymmFloat);
HWY_EXPORT(SymmDouble);
HWY_EXPORT(SymmComplexFloat);
HWY_EXPORT(SymmComplexDouble);
HWY_EXPORT(HemmComplexFloat);
HWY_EXPORT(HemmComplexDouble);

HWY_EXPORT(TrmmDiagFloat);
HWY_EXPORT(TrmmDiagDouble);
HWY_EXPORT(TrmmDiagComplexFloat);
HWY_EXPORT(TrmmDiagComplexDouble);

HWY_EXPORT(TrsmBaseFloat);
HWY_EXPORT(TrsmBaseDouble);
HWY_EXPORT(TrsmBaseComplexFloat);
HWY_EXPORT(TrsmBaseComplexDouble);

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
inline void dispatch_trmm_diag(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                               usize n, T alpha, const T* A, usize lda, T* B, usize ldb) noexcept;
template <>
inline void dispatch_trmm_diag<f32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                                    usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmDiagFloat)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trmm_diag<f64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                                    usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmDiagDouble)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trmm_diag<c32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                                    usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmDiagComplexFloat)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}
template <>
inline void dispatch_trmm_diag<c64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
                                    usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrmmDiagComplexDouble)(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
}

template <typename T>
inline void dispatch_trsm_base(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                               usize n, const T* A, usize lda, T* B, usize ldb) noexcept;
template <>
inline void dispatch_trsm_base<f32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                                    usize n, const f32* A, usize lda, f32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmBaseFloat)(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}
template <>
inline void dispatch_trsm_base<f64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                                    usize n, const f64* A, usize lda, f64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmBaseDouble)(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}
template <>
inline void dispatch_trsm_base<c32>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                                    usize n, const c32* A, usize lda, c32* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmBaseComplexFloat)(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}
template <>
inline void dispatch_trsm_base<c64>(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
                                    usize n, const c64* A, usize lda, c64* B, usize ldb) noexcept {
    HWY_DYNAMIC_DISPATCH(TrsmBaseComplexDouble)(side, uplo, trans, diag, m, n, A, lda, B, ldb);
}

template <typename T>
void trmm_recursive(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n,
                    T alpha, const T* A, usize lda, T* B, usize ldb) noexcept {
    constexpr usize kBase = 64;
    const usize dim = (side == MatrixSide::Left) ? m : n;
    if (dim <= kBase) {
        dispatch_trmm_diag(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);
        return;
    }

    const usize k1 = (dim <= 2 * kBase) ? kBase : (((dim / 2) / kBase) * kBase);
    const usize k2 = dim - k1;
    const bool no_trans = (transa == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;

    if (side == MatrixSide::Left) {
        if (op_upper) {
            const T* a01 = no_trans ? (A + k1 * lda) : (A + k1);
            trmm_recursive(side, uplo, transa, diag, k1, n, alpha, A, lda, B, ldb);
            gemm(transa, MatrixTranspose::NoTrans, k1, n, k2, alpha, a01, lda, B + k1, ldb, T(1), B, ldb);
            trmm_recursive(side, uplo, transa, diag, k2, n, alpha, A + k1 + k1 * lda, lda, B + k1, ldb);
        } else {
            const T* a10 = no_trans ? (A + k1) : (A + k1 * lda);
            trmm_recursive(side, uplo, transa, diag, k2, n, alpha, A + k1 + k1 * lda, lda, B + k1, ldb);
            gemm(transa, MatrixTranspose::NoTrans, k2, n, k1, alpha, a10, lda, B, ldb, T(1), B + k1, ldb);
            trmm_recursive(side, uplo, transa, diag, k1, n, alpha, A, lda, B, ldb);
        }
    } else {
        if (op_upper) {
            const T* a01 = no_trans ? (A + k1 * lda) : (A + k1);
            trmm_recursive(side, uplo, transa, diag, m, k2, alpha, A + k1 + k1 * lda, lda, B + k1 * ldb, ldb);
            gemm(MatrixTranspose::NoTrans, transa, m, k2, k1, alpha, B, ldb, a01, lda, T(1), B + k1 * ldb, ldb);
            trmm_recursive(side, uplo, transa, diag, m, k1, alpha, A, lda, B, ldb);
        } else {
            const T* a10 = no_trans ? (A + k1) : (A + k1 * lda);
            trmm_recursive(side, uplo, transa, diag, m, k1, alpha, A, lda, B, ldb);
            gemm(MatrixTranspose::NoTrans, transa, m, k1, k2, alpha, B + k1 * ldb, ldb, a10, lda, T(1), B, ldb);
            trmm_recursive(side, uplo, transa, diag, m, k2, alpha, A + k1 + k1 * lda, lda, B + k1 * ldb, ldb);
        }
    }
}

template <typename T>
void trsm_recursive(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n,
                    const T* A, usize lda, T* B, usize ldb) noexcept {
    constexpr usize kBase = 32;
    const usize dim = (side == MatrixSide::Left) ? m : n;
    if (dim <= kBase) {
        dispatch_trsm_base(side, uplo, trans, diag, m, n, A, lda, B, ldb);
        return;
    }

    const usize k1 = (dim <= 2 * kBase) ? kBase : (((dim / 2) / kBase) * kBase);
    const usize k2 = dim - k1;
    const bool no_trans = (trans == MatrixTranspose::NoTrans);
    const bool op_upper = (uplo == MatrixUplo::Upper) == no_trans;

    if (side == MatrixSide::Left) {
        if (!op_upper) {
            const T* a10 = no_trans ? (A + k1) : (A + k1 * lda);
            trsm_recursive(side, uplo, trans, diag, k1, n, A, lda, B, ldb);
            gemm(trans, MatrixTranspose::NoTrans, k2, n, k1, T(-1), a10, lda, B, ldb, T(1), B + k1, ldb);
            trsm_recursive(side, uplo, trans, diag, k2, n, A + k1 + k1 * lda, lda, B + k1, ldb);
        } else {
            const T* a01 = no_trans ? (A + k1 * lda) : (A + k1);
            trsm_recursive(side, uplo, trans, diag, k2, n, A + k1 + k1 * lda, lda, B + k1, ldb);
            gemm(trans, MatrixTranspose::NoTrans, k1, n, k2, T(-1), a01, lda, B + k1, ldb, T(1), B, ldb);
            trsm_recursive(side, uplo, trans, diag, k1, n, A, lda, B, ldb);
        }
    } else {
        if (op_upper) {
            const T* a01 = no_trans ? (A + k1 * lda) : (A + k1);
            trsm_recursive(side, uplo, trans, diag, m, k1, A, lda, B, ldb);
            gemm(MatrixTranspose::NoTrans, trans, m, k2, k1, T(-1), B, ldb, a01, lda, T(1), B + k1 * ldb, ldb);
            trsm_recursive(side, uplo, trans, diag, m, k2, A + k1 + k1 * lda, lda, B + k1 * ldb, ldb);
        } else {
            const T* a10 = no_trans ? (A + k1) : (A + k1 * lda);
            trsm_recursive(side, uplo, trans, diag, m, k2, A + k1 + k1 * lda, lda, B + k1 * ldb, ldb);
            gemm(MatrixTranspose::NoTrans, trans, m, k1, k2, T(-1), B + k1 * ldb, ldb, a10, lda, T(1), B, ldb);
            trsm_recursive(side, uplo, trans, diag, m, k1, A, lda, B, ldb);
        }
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
    const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
    const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
    dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, alpha, B, ldb, A, lda, T(1), C, ldc);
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
        if (beta != R(0)) blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
        const MatrixTranspose lhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
        const MatrixTranspose rhs_tr = (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, alpha, A, lda, B, ldb, T(beta, R(0)), C, ldc);
        dispatch_gemmt(uplo, lhs_tr, rhs_tr, n, k, keel::conj(alpha), B, ldb, A, lda, T(R(1), R(0)), C, ldc);
        blas3_detail::force_herm_diag_zero_imag(n, C, ldc);
    }
}

} // namespace

#define KEEL_DEFINE_BLAS3_HWY_SET(T, R)                                                                                \
    void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, T alpha,     \
              const T* A, usize lda, T* B, usize ldb) noexcept {                                                       \
        if (m == 0 || n == 0) return;                                                                                  \
        if (alpha == T(0)) {                                                                                           \
            dispatch_scale_mat(m, n, T(0), B, ldb);                                                                    \
            return;                                                                                                    \
        }                                                                                                              \
        if constexpr (RealScalar<T>) {                                                                                 \
            if (trans == MatrixTranspose::ConjTrans) trans = MatrixTranspose::Trans;                                   \
        }                                                                                                              \
        const usize tdim = (side == MatrixSide::Left) ? m : n;                                                         \
        const usize odim = (side == MatrixSide::Left) ? n : m;                                                         \
        const usize work = linalg_detail::gemm_work_units<T>(tdim, tdim, odim) / 2;                                    \
        const u32 max_t = (odim >= 32) ? as<u32>(odim / 16) : 1u;                                                      \
        const u32 nt = (odim >= 32) ? linalg_detail::effective_threads(work, 4500000, max_t) : 1u;                      \
        if (nt > 1u) {                                                                                                 \
            const usize calign = (side == MatrixSide::Left) ? 8 : 16;                                                  \
            linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {       \
                usize beg = 0;                                                                                         \
                usize end = 0;                                                                                         \
                linalg_detail::split_aligned_range(odim, tid, actual_nt, calign, beg, end);                            \
                if (beg < end) {                                                                                       \
                    const usize cnt = end - beg;                                                                       \
                    if (side == MatrixSide::Left) {                                                                    \
                        if (alpha != T(1)) dispatch_scale_mat(m, cnt, alpha, B + beg * ldb, ldb);                      \
                        trsm_recursive(side, uplo, trans, diag, m, cnt, A, lda, B + beg * ldb, ldb);                   \
                    } else {                                                                                           \
                        if (alpha != T(1)) dispatch_scale_mat(cnt, n, alpha, B + beg, ldb);                            \
                        trsm_recursive(side, uplo, trans, diag, cnt, n, A, lda, B + beg, ldb);                         \
                    }                                                                                                  \
                }                                                                                                      \
            });                                                                                                        \
            return;                                                                                                    \
        }                                                                                                              \
        if (alpha != T(1)) dispatch_scale_mat(m, n, alpha, B, ldb);                                                    \
        trsm_recursive(side, uplo, trans, diag, m, n, A, lda, B, ldb);                                                 \
    }                                                                                                                  \
    void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,  \
              usize n, T alpha, const T* A, usize lda, T* B, usize ldb) noexcept {                                     \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            trsm(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);                                                \
        } else {                                                                                                       \
            trsm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), trans, diag, n, m, alpha, A, lda, B,    \
                 ldb);                                                                                                 \
        }                                                                                                              \
    }                                                                                                                  \
    void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, T alpha,    \
              const T* A, usize lda, T* B, usize ldb) noexcept {                                                       \
        if (m == 0 || n == 0) return;                                                                                  \
        if (alpha == T(0)) {                                                                                           \
            dispatch_scale_mat(m, n, T(0), B, ldb);                                                                    \
            return;                                                                                                    \
        }                                                                                                              \
        if constexpr (RealScalar<T>) {                                                                                 \
            if (transa == MatrixTranspose::ConjTrans) transa = MatrixTranspose::Trans;                                 \
        }                                                                                                              \
        const usize tdim = (side == MatrixSide::Left) ? m : n;                                                         \
        const usize odim = (side == MatrixSide::Left) ? n : m;                                                         \
        const usize work = linalg_detail::gemm_work_units<T>(tdim, tdim, odim) / 2;                                    \
        const u32 max_t = (odim >= 32) ? as<u32>(odim / 16) : 1u;                                                      \
        const u32 nt = (odim >= 32) ? linalg_detail::effective_threads(work, 4500000, max_t) : 1u;                      \
        if (nt > 1u) {                                                                                                 \
            const usize calign = (side == MatrixSide::Left) ? 8 : 16;                                                  \
            linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {       \
                usize beg = 0;                                                                                         \
                usize end = 0;                                                                                         \
                linalg_detail::split_aligned_range(odim, tid, actual_nt, calign, beg, end);                            \
                if (beg < end) {                                                                                       \
                    const usize cnt = end - beg;                                                                       \
                    if (side == MatrixSide::Left) {                                                                    \
                        trmm_recursive(side, uplo, transa, diag, m, cnt, alpha, A, lda, B + beg * ldb, ldb);           \
                    } else {                                                                                           \
                        trmm_recursive(side, uplo, transa, diag, cnt, n, alpha, A, lda, B + beg, ldb);                 \
                    }                                                                                                  \
                }                                                                                                      \
            });                                                                                                        \
            return;                                                                                                    \
        }                                                                                                              \
        trmm_recursive(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);                                         \
    }                                                                                                                  \
    void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, \
              usize n, T alpha, const T* A, usize lda, T* B, usize ldb) noexcept {                                     \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            trmm(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb);                                               \
        } else {                                                                                                       \
            trmm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), transa, diag, n, m, alpha, A, lda, B,   \
                 ldb);                                                                                                 \
        }                                                                                                              \
    }                                                                                                                  \
    void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, T beta, T* C,  \
              usize ldc) noexcept {                                                                                    \
        syrk_impl(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);                                                     \
    }                                                                                                                  \
    void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A,      \
              usize lda, T beta, T* C, usize ldc) noexcept {                                                           \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            syrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);                                                      \
        } else {                                                                                                       \
            const MatrixUplo fu = blas3_detail::flip_uplo(uplo);                                                       \
            if (trans == MatrixTranspose::NoTrans) {                                                                   \
                syrk(fu, MatrixTranspose::Trans, n, k, alpha, A, lda, beta, C, ldc);                                   \
            } else if (RealScalar<T> || trans == MatrixTranspose::Trans) {                                             \
                syrk(fu, MatrixTranspose::NoTrans, n, k, alpha, A, lda, beta, C, ldc);                                 \
            } else {                                                                                                   \
                gemmt(fu, MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, n, k, alpha, A, lda, A, lda, beta, C,  \
                      ldc);                                                                                            \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, R alpha, const T* A, usize lda, R beta, T* C,  \
              usize ldc) noexcept {                                                                                    \
        herk_impl(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);                                                     \
    }                                                                                                                  \
    void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, R alpha, const T* A,      \
              usize lda, R beta, T* C, usize ldc) noexcept {                                                           \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            herk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);                                                      \
        } else {                                                                                                       \
            const MatrixTranspose ft =                                                                                 \
                (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;          \
            herk(blas3_detail::flip_uplo(uplo), ft, n, k, alpha, A, lda, beta, C, ldc);                                \
        }                                                                                                              \
    }                                                                                                                  \
    void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, const T* B,   \
               usize ldb, T beta, T* C, usize ldc) noexcept {                                                          \
        syr2k_impl(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                                            \
    }                                                                                                                  \
    void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A,     \
               usize lda, const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {                                   \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            syr2k(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                                             \
        } else {                                                                                                       \
            const MatrixTranspose ft =                                                                                 \
                (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;              \
            syr2k(blas3_detail::flip_uplo(uplo), ft, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                       \
        }                                                                                                              \
    }                                                                                                                  \
    void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A, usize lda, const T* B,   \
               usize ldb, R beta, T* C, usize ldc) noexcept {                                                          \
        her2k_impl(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                                            \
    }                                                                                                                  \
    void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, T alpha, const T* A,     \
               usize lda, const T* B, usize ldb, R beta, T* C, usize ldc) noexcept {                                   \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            her2k(uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                                             \
        } else {                                                                                                       \
            const MatrixTranspose ft =                                                                                 \
                (trans == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;          \
            her2k(blas3_detail::flip_uplo(uplo), ft, n, k, conj_if_host(alpha, ComplexScalar<T>), A, lda, B, ldb,      \
                  beta, C, ldc);                                                                                       \
        }                                                                                                              \
    }                                                                                                                  \
    void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda, const T* B,          \
              usize ldb, T beta, T* C, usize ldc) noexcept {                                                           \
        dispatch_symm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);                                          \
    }                                                                                                                  \
    void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda, \
              const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {                                               \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            symm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);                                               \
        } else {                                                                                                       \
            symm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), n, m, alpha, A, lda, B, ldb, beta, C,   \
                 ldc);                                                                                                 \
        }                                                                                                              \
    }                                                                                                                  \
    void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda, const T* B,          \
              usize ldb, T beta, T* C, usize ldc) noexcept {                                                           \
        dispatch_hemm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);                                          \
    }                                                                                                                  \
    void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, T alpha, const T* A, usize lda, \
              const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {                                               \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            hemm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);                                               \
        } else {                                                                                                       \
            hemm(blas3_detail::flip_side(side), blas3_detail::flip_uplo(uplo), n, m, alpha, A, lda, B, ldb, beta, C,   \
                 ldc);                                                                                                 \
        }                                                                                                              \
    }                                                                                                                  \
    void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, T alpha, const T* A, \
               usize lda, const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {                                   \
        dispatch_gemmt(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                               \
    }                                                                                                                  \
    void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, \
               T alpha, const T* A, usize lda, const T* B, usize ldb, T beta, T* C, usize ldc) noexcept {              \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            gemmt(uplo, transa, transb, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                                    \
        } else {                                                                                                       \
            gemmt(blas3_detail::flip_uplo(uplo), transb, transa, n, k, alpha, B, ldb, A, lda, beta, C, ldc);           \
        }                                                                                                              \
    }

KEEL_DEFINE_BLAS3_HWY_SET(f32, f32)
KEEL_DEFINE_BLAS3_HWY_SET(f64, f64)
KEEL_DEFINE_BLAS3_HWY_SET(c32, f32)
KEEL_DEFINE_BLAS3_HWY_SET(c64, f64)

#undef KEEL_DEFINE_BLAS3_HWY_SET

} // namespace keel::linalg

#endif // HWY_ONCE
