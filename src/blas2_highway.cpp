#include "blas2_layout_inl.h"
#include "keel/arena.h"
#include "keel/linalg/blas1.h"
#include "keel/linalg/blas2.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "blas2_highway.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();

namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ============================================================================
// Stack / Arena Contiguous Vector Helpers (Zero Heap Allocations)
// ============================================================================

template <typename T>
[[nodiscard]] inline const T* GatherContigVec(const T* src, keel::usize n, keel::isize inc, bool do_conj,
                                              T* stack_buf, keel::ArenaTemp& scratch) noexcept {
    if (n == 0) return src;
    if (inc == 1 && !do_conj) return src;
    T* dst = (n <= 512) ? stack_buf : scratch.alloc_slice<T>(n, 64).data();
    const keel::isize off = blas2_detail::start_offset(n, inc);
    for (keel::usize i = 0; i < n; ++i) {
        dst[i] = blas2_detail::conj_if(src[off + keel::as<keel::isize>(i) * inc], do_conj);
    }
    return dst;
}

template <typename T>
[[nodiscard]] inline T* PrepareContigInOutVec(T* src_dst, keel::usize n, keel::isize inc, T* stack_buf,
                                              keel::ArenaTemp& scratch) noexcept {
    if (n == 0 || inc == 1) return src_dst;
    T* dst = (n <= 512) ? stack_buf : scratch.alloc_slice<T>(n, 64).data();
    const keel::isize off = blas2_detail::start_offset(n, inc);
    for (keel::usize i = 0; i < n; ++i) {
        dst[i] = src_dst[off + keel::as<keel::isize>(i) * inc];
    }
    return dst;
}

template <typename T>
inline void CommitContigVec(const T* contig, T* dst, keel::usize n, keel::isize inc) noexcept {
    if (n == 0 || inc == 1) return;
    const keel::isize off = blas2_detail::start_offset(n, inc);
    for (keel::usize i = 0; i < n; ++i) {
        dst[off + keel::as<keel::isize>(i) * inc] = contig[i];
    }
}

// ============================================================================
// Low-Level Inline SIMD Segment Primitives (Inside HWY_NAMESPACE)
// ============================================================================

template <RealScalar R>
HWY_INLINE void SimdAxpyReal(keel::usize n, R alpha, const R* x, R* y) noexcept {
    if (n == 0 || alpha == R(0)) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    keel::usize i = 0;
    for (; i + 2 * N <= n; i += 2 * N) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + N), va, hn::LoadU(d, y + i + N)), d, y + i + N);
    }
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

template <RealScalar R>
HWY_INLINE R SimdDotReal(keel::usize n, const R* a, const R* x) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    auto s0 = hn::Zero(d);
    auto s1 = hn::Zero(d);
    keel::usize i = 0;
    for (; i + 2 * N <= n; i += 2 * N) {
        s0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, x + i), s0);
        s1 = hn::MulAdd(hn::LoadU(d, a + i + N), hn::LoadU(d, x + i + N), s1);
    }
    for (; i + N <= n; i += N) {
        s0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, x + i), s0);
    }
    R acc = hn::ReduceSum(d, hn::Add(s0, s1));
    for (; i < n; ++i) acc += a[i] * x[i];
    return acc;
}

template <RealScalar R>
HWY_INLINE R SimdAxpyDotReal(keel::usize n, R scale_y, const R* a, const R* x, R* y) noexcept {
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const auto vs = hn::Set(d, scale_y);
    auto s0 = hn::Zero(d);
    auto s1 = hn::Zero(d);
    keel::usize i = 0;
    for (; i + 2 * N <= n; i += 2 * N) {
        const auto a0 = hn::LoadU(d, a + i);
        const auto a1 = hn::LoadU(d, a + i + N);
        s0 = hn::MulAdd(a0, hn::LoadU(d, x + i), s0);
        s1 = hn::MulAdd(a1, hn::LoadU(d, x + i + N), s1);
        hn::StoreU(hn::MulAdd(a0, vs, hn::LoadU(d, y + i)), d, y + i);
        hn::StoreU(hn::MulAdd(a1, vs, hn::LoadU(d, y + i + N)), d, y + i + N);
    }
    for (; i + N <= n; i += N) {
        const auto a0 = hn::LoadU(d, a + i);
        s0 = hn::MulAdd(a0, hn::LoadU(d, x + i), s0);
        hn::StoreU(hn::MulAdd(a0, vs, hn::LoadU(d, y + i)), d, y + i);
    }
    R acc = hn::ReduceSum(d, hn::Add(s0, s1));
    for (; i < n; ++i) {
        const R ai = a[i];
        y[i] += scale_y * ai;
        acc += ai * x[i];
    }
    return acc;
}

template <ComplexScalar C>
HWY_INLINE C ReduceComplexPair(hn::Vec<hn::ScalableTag<RealOf<C>>> u,
                               hn::Vec<hn::ScalableTag<RealOf<C>>> v, bool conj_a) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    alignas(64) R bu[64];
    alignas(64) R bv[64];
    hn::Store(u, d, bu);
    hn::Store(v, d, bv);
    R re_e = R(0), re_o = R(0), im_e = R(0), im_o = R(0);
    for (keel::usize s = 0; s < N; s += 2) {
        re_e += bu[s + 0];
        re_o += bu[s + 1];
        im_e += bv[s + 0];
        im_o += bv[s + 1];
    }
    const R re = conj_a ? (re_e + re_o) : (re_e - re_o);
    const R im = conj_a ? (im_e - im_o) : (im_e + im_o);
    return C(re, im);
}

template <ComplexScalar C>
HWY_INLINE void SimdAxpyComplex(keel::usize n, C alpha, bool conj_a, const C* a, C* y) noexcept {
    using R = RealOf<C>;
    if (n == 0 || alpha == C(R(0), R(0))) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize cplx_lanes = N / 2;
    keel::usize i = 0;
    if (N >= 2 && N <= 64 && cplx_lanes >= 1) {
        alignas(64) R ai_negpos[64];
        alignas(64) R ar_arr[64];
        for (keel::usize s = 0; s < N; s += 2) {
            ar_arr[s + 0] = alpha.real();
            ar_arr[s + 1] = conj_a ? -alpha.real() : alpha.real();
            ai_negpos[s + 0] = conj_a ? alpha.imag() : -alpha.imag();
            ai_negpos[s + 1] = alpha.imag();
        }
        const auto var = hn::Load(d, ar_arr);
        const auto vai = hn::Load(d, ai_negpos);
        const R* a_r = reinterpret_cast<const R*>(a);
        R* y_r = reinterpret_cast<R*>(y);
        for (; i + cplx_lanes <= n; i += cplx_lanes) {
            const auto va = hn::LoadU(d, a_r + 2 * i);
            const auto vy = hn::LoadU(d, y_r + 2 * i);
            const auto prod = hn::MulAdd(hn::Reverse2(d, va), vai, hn::Mul(va, var));
            hn::StoreU(hn::Add(vy, prod), d, y_r + 2 * i);
        }
    }
    for (; i < n; ++i) y[i] += alpha * blas2_detail::conj_if(a[i], conj_a);
}

template <ComplexScalar C>
HWY_INLINE C SimdDotComplex(keel::usize n, bool conj_a, const C* a, const C* x) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize cplx_lanes = N / 2;
    R sr = R(0);
    R si = R(0);
    keel::usize i = 0;
    if (N >= 2 && N <= 64 && cplx_lanes >= 1) {
        auto u = hn::Zero(d);
        auto v = hn::Zero(d);
        const R* a_r = reinterpret_cast<const R*>(a);
        const R* x_r = reinterpret_cast<const R*>(x);
        for (; i + cplx_lanes <= n; i += cplx_lanes) {
            const auto va = hn::LoadU(d, a_r + 2 * i);
            const auto vx = hn::LoadU(d, x_r + 2 * i);
            u = hn::MulAdd(va, vx, u);
            v = hn::MulAdd(va, hn::Reverse2(d, vx), v);
        }
        const C red = ReduceComplexPair<C>(u, v, conj_a);
        sr = red.real();
        si = red.imag();
    }
    for (; i < n; ++i) {
        const C prod = blas2_detail::conj_if(a[i], conj_a) * x[i];
        sr += prod.real();
        si += prod.imag();
    }
    return C(sr, si);
}

template <ComplexScalar C>
HWY_INLINE C SimdAxpyDotComplex(keel::usize n, C temp1, bool conj_stored, bool is_herm, const C* a, const C* x,
                                C* y) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize cplx_lanes = N / 2;
    const bool conj_aij = is_herm && conj_stored;
    const bool conj_aji = is_herm && !conj_stored;
    R sr = R(0);
    R si = R(0);
    keel::usize i = 0;
    if (N >= 2 && N <= 64 && cplx_lanes >= 1) {
        alignas(64) R tr_arr[64];
        alignas(64) R ti_arr[64];
        for (keel::usize s = 0; s < N; s += 2) {
            tr_arr[s + 0] = temp1.real();
            tr_arr[s + 1] = conj_aij ? -temp1.real() : temp1.real();
            ti_arr[s + 0] = conj_aij ? temp1.imag() : -temp1.imag();
            ti_arr[s + 1] = temp1.imag();
        }
        const auto vtr = hn::Load(d, tr_arr);
        const auto vti = hn::Load(d, ti_arr);
        auto u = hn::Zero(d);
        auto v = hn::Zero(d);
        const R* a_r = reinterpret_cast<const R*>(a);
        const R* x_r = reinterpret_cast<const R*>(x);
        R* y_r = reinterpret_cast<R*>(y);
        for (; i + cplx_lanes <= n; i += cplx_lanes) {
            const auto va = hn::LoadU(d, a_r + 2 * i);
            const auto vx = hn::LoadU(d, x_r + 2 * i);
            const auto vy = hn::LoadU(d, y_r + 2 * i);
            const auto prod = hn::MulAdd(hn::Reverse2(d, va), vti, hn::Mul(va, vtr));
            hn::StoreU(hn::Add(vy, prod), d, y_r + 2 * i);
            u = hn::MulAdd(va, vx, u);
            v = hn::MulAdd(va, hn::Reverse2(d, vx), v);
        }
        const C red = ReduceComplexPair<C>(u, v, conj_aji);
        sr = red.real();
        si = red.imag();
    }
    for (; i < n; ++i) {
        const C aij = blas2_detail::conj_if(a[i], conj_aij);
        const C aji = is_herm ? keel::conj(aij) : aij;
        y[i] += temp1 * aij;
        const C p = aji * x[i];
        sr += p.real();
        si += p.imag();
    }
    return C(sr, si);
}

// ============================================================================
// GEMV Real Kernels
// ============================================================================

template <RealScalar R>
void GemvNoTransRealKernel(keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda, const R* x,
                           keel::isize incx, R beta, R* y, keel::isize incy) noexcept {
    if (m == 0) return;
    if (alpha == R(0) || n == 0) {
        blas2_detail::scale_vec(m, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize x_off_len = blas2_detail::start_offset(n, incx);
    auto x_at = [&](keel::usize j) HWY_ATTR -> R { return alpha * x[x_off_len + keel::as<keel::isize>(j) * incx]; };

    constexpr keel::usize kStrip = (sizeof(R) == 4) ? 4096 : 2048;
    alignas(64) R y_buf[4096];
    const bool direct_y = (incy == 1);
    const bool beta_zero = (beta == R(0));
    const bool beta_one = (beta == R(1));

    for (keel::usize i0 = 0; i0 < m; i0 += kStrip) {
        const keel::usize cur_m = keel::min(kStrip, m - i0);
        R* yp = direct_y ? (y + i0) : y_buf;

        bool first_col_zero = false;
        if (!direct_y) {
            first_col_zero = true;
        } else if (beta_zero) {
            first_col_zero = true;
        } else if (!beta_one) {
            const auto vb = hn::Set(d, beta);
            keel::usize i = 0;
            for (; i + N <= cur_m; i += N) {
                hn::StoreU(hn::Mul(hn::LoadU(d, yp + i), vb), d, yp + i);
            }
            for (; i < cur_m; ++i) yp[i] *= beta;
        }

        keel::usize j = 0;
        for (; j + 8 <= n; j += 8) {
            const auto vx0 = hn::Set(d, x_at(j + 0));
            const auto vx1 = hn::Set(d, x_at(j + 1));
            const auto vx2 = hn::Set(d, x_at(j + 2));
            const auto vx3 = hn::Set(d, x_at(j + 3));
            const auto vx4 = hn::Set(d, x_at(j + 4));
            const auto vx5 = hn::Set(d, x_at(j + 5));
            const auto vx6 = hn::Set(d, x_at(j + 6));
            const auto vx7 = hn::Set(d, x_at(j + 7));
            const R s0 = x_at(j + 0), s1 = x_at(j + 1), s2 = x_at(j + 2), s3 = x_at(j + 3);
            const R s4 = x_at(j + 4), s5 = x_at(j + 5), s6 = x_at(j + 6), s7 = x_at(j + 7);
            const R* a0 = A + i0 + (j + 0) * lda;
            const R* a1 = A + i0 + (j + 1) * lda;
            const R* a2 = A + i0 + (j + 2) * lda;
            const R* a3 = A + i0 + (j + 3) * lda;
            const R* a4 = A + i0 + (j + 4) * lda;
            const R* a5 = A + i0 + (j + 5) * lda;
            const R* a6 = A + i0 + (j + 6) * lda;
            const R* a7 = A + i0 + (j + 7) * lda;

            keel::usize i = 0;
            if (first_col_zero) {
                for (; i + 2 * N <= cur_m; i += 2 * N) {
                    auto y0 = hn::Mul(hn::LoadU(d, a0 + i), vx0);
                    auto y1 = hn::Mul(hn::LoadU(d, a0 + i + N), vx0);
                    y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a4 + i), vx4, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a4 + i + N), vx4, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a5 + i), vx5, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a5 + i + N), vx5, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a6 + i), vx6, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a6 + i + N), vx6, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a7 + i), vx7, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a7 + i + N), vx7, y1);
                    hn::StoreU(y0, d, yp + i);
                    hn::StoreU(y1, d, yp + i + N);
                }
                for (; i < cur_m; ++i) {
                    yp[i] = ((a0[i] * s0 + a1[i] * s1) + (a2[i] * s2 + a3[i] * s3)) +
                            ((a4[i] * s4 + a5[i] * s5) + (a6[i] * s6 + a7[i] * s7));
                }
                first_col_zero = false;
            } else {
                for (; i + 2 * N <= cur_m; i += 2 * N) {
                    auto y0 = hn::LoadU(d, yp + i);
                    auto y1 = hn::LoadU(d, yp + i + N);
                    y0 = hn::MulAdd(hn::LoadU(d, a0 + i), vx0, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a0 + i + N), vx0, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a4 + i), vx4, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a4 + i + N), vx4, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a5 + i), vx5, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a5 + i + N), vx5, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a6 + i), vx6, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a6 + i + N), vx6, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a7 + i), vx7, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a7 + i + N), vx7, y1);
                    hn::StoreU(y0, d, yp + i);
                    hn::StoreU(y1, d, yp + i + N);
                }
                for (; i < cur_m; ++i) {
                    yp[i] += ((a0[i] * s0 + a1[i] * s1) + (a2[i] * s2 + a3[i] * s3)) +
                             ((a4[i] * s4 + a5[i] * s5) + (a6[i] * s6 + a7[i] * s7));
                }
            }
        }

        if (j + 4 <= n) {
            const auto vx0 = hn::Set(d, x_at(j + 0));
            const auto vx1 = hn::Set(d, x_at(j + 1));
            const auto vx2 = hn::Set(d, x_at(j + 2));
            const auto vx3 = hn::Set(d, x_at(j + 3));
            const R s0 = x_at(j + 0), s1 = x_at(j + 1), s2 = x_at(j + 2), s3 = x_at(j + 3);
            const R* a0 = A + i0 + (j + 0) * lda;
            const R* a1 = A + i0 + (j + 1) * lda;
            const R* a2 = A + i0 + (j + 2) * lda;
            const R* a3 = A + i0 + (j + 3) * lda;
            keel::usize i = 0;
            if (first_col_zero) {
                for (; i + 2 * N <= cur_m; i += 2 * N) {
                    auto y0 = hn::Mul(hn::LoadU(d, a0 + i), vx0);
                    auto y1 = hn::Mul(hn::LoadU(d, a0 + i + N), vx0);
                    y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                    hn::StoreU(y0, d, yp + i);
                    hn::StoreU(y1, d, yp + i + N);
                }
                for (; i < cur_m; ++i) yp[i] = (a0[i] * s0 + a1[i] * s1) + (a2[i] * s2 + a3[i] * s3);
                first_col_zero = false;
            } else {
                for (; i + 2 * N <= cur_m; i += 2 * N) {
                    auto y0 = hn::LoadU(d, yp + i);
                    auto y1 = hn::LoadU(d, yp + i + N);
                    y0 = hn::MulAdd(hn::LoadU(d, a0 + i), vx0, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a0 + i + N), vx0, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                    y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                    hn::StoreU(y0, d, yp + i);
                    hn::StoreU(y1, d, yp + i + N);
                }
                for (; i < cur_m; ++i) yp[i] += (a0[i] * s0 + a1[i] * s1) + (a2[i] * s2 + a3[i] * s3);
            }
            j += 4;
        }

        if (first_col_zero) {
            const auto vzero = hn::Zero(d);
            keel::usize i = 0;
            for (; i + N <= cur_m; i += N) hn::StoreU(vzero, d, yp + i);
            for (; i < cur_m; ++i) yp[i] = R(0);
        }

        for (; j < n; ++j) {
            SimdAxpyReal(cur_m, x_at(j), A + i0 + j * lda, yp);
        }

        if (!direct_y) {
            const keel::isize y_off = blas2_detail::start_offset(m, incy);
            if (beta_zero) {
                for (keel::usize i = 0; i < cur_m; ++i) y[y_off + keel::as<keel::isize>(i0 + i) * incy] = yp[i];
            } else if (beta_one) {
                for (keel::usize i = 0; i < cur_m; ++i) y[y_off + keel::as<keel::isize>(i0 + i) * incy] += yp[i];
            } else {
                for (keel::usize i = 0; i < cur_m; ++i) {
                    R& dst = y[y_off + keel::as<keel::isize>(i0 + i) * incy];
                    dst = beta * dst + yp[i];
                }
            }
        }
    }
}

template <RealScalar R>
void GemvTransRealKernel(keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda, const R* x,
                         keel::isize incx, R beta, R* y, keel::isize incy) noexcept {
    if (n == 0) return;
    if (alpha == R(0) || m == 0) {
        blas2_detail::scale_vec(n, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    alignas(64) R x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, m, incx, false, x_stack, scratch);

    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    const bool beta_zero = (beta == R(0));
    const bool beta_one = (beta == R(1));

    auto store_y = [&](keel::usize j, R sum) HWY_ATTR {
        R& dst = y[y_off + keel::as<keel::isize>(j) * incy];
        const R scaled = alpha * sum;
        if (beta_zero) {
            dst = scaled;
        } else if (beta_one) {
            dst += scaled;
        } else {
            dst = beta * dst + scaled;
        }
    };

    keel::usize j = 0;
    for (; j + 4 <= n; j += 4) {
        const R* a0 = A + (j + 0) * lda;
        const R* a1 = A + (j + 1) * lda;
        const R* a2 = A + (j + 2) * lda;
        const R* a3 = A + (j + 3) * lda;

        auto c0a = hn::Zero(d), c0b = hn::Zero(d);
        auto c1a = hn::Zero(d), c1b = hn::Zero(d);
        auto c2a = hn::Zero(d), c2b = hn::Zero(d);
        auto c3a = hn::Zero(d), c3b = hn::Zero(d);

        keel::usize i = 0;
        for (; i + 2 * N <= m; i += 2 * N) {
            const auto vx0 = hn::LoadU(d, xp + i);
            const auto vx1 = hn::LoadU(d, xp + i + N);
            c0a = hn::MulAdd(hn::LoadU(d, a0 + i), vx0, c0a);
            c0b = hn::MulAdd(hn::LoadU(d, a0 + i + N), vx1, c0b);
            c1a = hn::MulAdd(hn::LoadU(d, a1 + i), vx0, c1a);
            c1b = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, c1b);
            c2a = hn::MulAdd(hn::LoadU(d, a2 + i), vx0, c2a);
            c2b = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx1, c2b);
            c3a = hn::MulAdd(hn::LoadU(d, a3 + i), vx0, c3a);
            c3b = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx1, c3b);
        }
        R s0 = hn::ReduceSum(d, hn::Add(c0a, c0b));
        R s1 = hn::ReduceSum(d, hn::Add(c1a, c1b));
        R s2 = hn::ReduceSum(d, hn::Add(c2a, c2b));
        R s3 = hn::ReduceSum(d, hn::Add(c3a, c3b));
        for (; i < m; ++i) {
            const R xi = xp[i];
            s0 += a0[i] * xi;
            s1 += a1[i] * xi;
            s2 += a2[i] * xi;
            s3 += a3[i] * xi;
        }
        store_y(j + 0, s0);
        store_y(j + 1, s1);
        store_y(j + 2, s2);
        store_y(j + 3, s3);
    }
    for (; j < n; ++j) {
        store_y(j, SimdDotReal(m, A + j * lda, xp));
    }
}

// ============================================================================
// GEMV Complex Kernels (Interleaved AVX2/SIMD without Permute Overhead)
// ============================================================================

template <ComplexScalar C>
void GemvNoTransComplexKernel(bool conj_a, keel::usize m, keel::usize n, C alpha, const C* A, keel::usize lda,
                              const C* x, keel::isize incx, C beta, C* y, keel::isize incy) noexcept {
    using R = RealOf<C>;
    if (m == 0) return;
    if (alpha == C(R(0), R(0)) || n == 0) {
        blas2_detail::scale_vec(m, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize cplx_lanes = N / 2;
    const keel::isize x_off = blas2_detail::start_offset(n, incx);
    // Use identity conj(A) * x = conj(A * conj(x)) to keep inner loop conj-free.
    auto x_eff = [&](keel::usize j) HWY_ATTR -> C {
        return blas2_detail::conj_if(x[x_off + keel::as<keel::isize>(j) * incx], conj_a);
    };

    constexpr keel::usize kStrip = (sizeof(R) == 4) ? 2048 : 1024;
    alignas(64) R u_buf[2048 * 2];
    alignas(64) R v_buf[2048 * 2];

    const bool simd_ok = (N >= 2 && N <= 64 && cplx_lanes >= 1);
    alignas(64) R neg_pos_arr[64];
    alignas(64) R conj_mask_arr[64];
    if (simd_ok) {
        for (keel::usize s = 0; s < N; s += 2) {
            neg_pos_arr[s + 0] = R(-1);
            neg_pos_arr[s + 1] = R(1);
            conj_mask_arr[s + 0] = R(1);
            conj_mask_arr[s + 1] = conj_a ? R(-1) : R(1);
        }
    }

    const bool alpha_one = (alpha == C(R(1), R(0)));
    const bool beta_zero = (beta == C(R(0), R(0)));
    const bool beta_one = (beta == C(R(1), R(0)));
    const keel::isize y_off = blas2_detail::start_offset(m, incy);

    for (keel::usize i0 = 0; i0 < m; i0 += kStrip) {
        const keel::usize cur_m = keel::min(kStrip, m - i0);
        const keel::usize cur_r = 2 * cur_m;

        bool zero_init = true;
        keel::usize j = 0;
        if (simd_ok) {
            for (; j + 4 <= n; j += 4) {
                const C x0 = x_eff(j + 0);
                const C x1 = x_eff(j + 1);
                const C x2 = x_eff(j + 2);
                const C x3 = x_eff(j + 3);
                const auto r0 = hn::Set(d, x0.real()), im0 = hn::Set(d, x0.imag());
                const auto r1 = hn::Set(d, x1.real()), im1 = hn::Set(d, x1.imag());
                const auto r2 = hn::Set(d, x2.real()), im2 = hn::Set(d, x2.imag());
                const auto r3 = hn::Set(d, x3.real()), im3 = hn::Set(d, x3.imag());

                const R* a0 = reinterpret_cast<const R*>(A + i0 + (j + 0) * lda);
                const R* a1 = reinterpret_cast<const R*>(A + i0 + (j + 1) * lda);
                const R* a2 = reinterpret_cast<const R*>(A + i0 + (j + 2) * lda);
                const R* a3 = reinterpret_cast<const R*>(A + i0 + (j + 3) * lda);

                keel::usize s = 0;
                if (zero_init) {
                    for (; s + N <= cur_r; s += N) {
                        auto u = hn::Mul(hn::LoadU(d, a0 + s), r0);
                        auto v = hn::Mul(hn::LoadU(d, a0 + s), im0);
                        const auto p1 = hn::LoadU(d, a1 + s);
                        u = hn::MulAdd(p1, r1, u);
                        v = hn::MulAdd(p1, im1, v);
                        const auto p2 = hn::LoadU(d, a2 + s);
                        u = hn::MulAdd(p2, r2, u);
                        v = hn::MulAdd(p2, im2, v);
                        const auto p3 = hn::LoadU(d, a3 + s);
                        u = hn::MulAdd(p3, r3, u);
                        v = hn::MulAdd(p3, im3, v);
                        hn::Store(u, d, u_buf + s);
                        hn::Store(v, d, v_buf + s);
                    }
                    for (keel::usize c = s / 2; c < cur_m; ++c) {
                        const C s0 = A[i0 + c + (j + 0) * lda] * x0 + A[i0 + c + (j + 1) * lda] * x1 +
                                     A[i0 + c + (j + 2) * lda] * x2 + A[i0 + c + (j + 3) * lda] * x3;
                        u_buf[2 * c + 0] = s0.real();
                        u_buf[2 * c + 1] = s0.imag();
                        v_buf[2 * c + 0] = R(0);
                        v_buf[2 * c + 1] = R(0);
                    }
                    zero_init = false;
                } else {
                    for (; s + N <= cur_r; s += N) {
                        auto u = hn::Load(d, u_buf + s);
                        auto v = hn::Load(d, v_buf + s);
                        const auto p0 = hn::LoadU(d, a0 + s);
                        u = hn::MulAdd(p0, r0, u);
                        v = hn::MulAdd(p0, im0, v);
                        const auto p1 = hn::LoadU(d, a1 + s);
                        u = hn::MulAdd(p1, r1, u);
                        v = hn::MulAdd(p1, im1, v);
                        const auto p2 = hn::LoadU(d, a2 + s);
                        u = hn::MulAdd(p2, r2, u);
                        v = hn::MulAdd(p2, im2, v);
                        const auto p3 = hn::LoadU(d, a3 + s);
                        u = hn::MulAdd(p3, r3, u);
                        v = hn::MulAdd(p3, im3, v);
                        hn::Store(u, d, u_buf + s);
                        hn::Store(v, d, v_buf + s);
                    }
                    for (keel::usize c = s / 2; c < cur_m; ++c) {
                        const C s0 = A[i0 + c + (j + 0) * lda] * x0 + A[i0 + c + (j + 1) * lda] * x1 +
                                     A[i0 + c + (j + 2) * lda] * x2 + A[i0 + c + (j + 3) * lda] * x3;
                        u_buf[2 * c + 0] += s0.real();
                        u_buf[2 * c + 1] += s0.imag();
                    }
                }
            }

            if (zero_init) {
                const auto vzero = hn::Zero(d);
                for (keel::usize s = 0; s + N <= cur_r; s += N) {
                    hn::Store(vzero, d, u_buf + s);
                    hn::Store(vzero, d, v_buf + s);
                }
                for (keel::usize s = (cur_r / N) * N; s < cur_r; ++s) {
                    u_buf[s] = R(0);
                    v_buf[s] = R(0);
                }
                zero_init = false;
            }

            for (; j < n; ++j) {
                const C xj = x_eff(j);
                if (xj == C(R(0), R(0))) continue;
                const auto rj = hn::Set(d, xj.real()), ij = hn::Set(d, xj.imag());
                const R* aj = reinterpret_cast<const R*>(A + i0 + j * lda);
                keel::usize s = 0;
                for (; s + N <= cur_r; s += N) {
                    const auto p = hn::LoadU(d, aj + s);
                    hn::Store(hn::MulAdd(p, rj, hn::Load(d, u_buf + s)), d, u_buf + s);
                    hn::Store(hn::MulAdd(p, ij, hn::Load(d, v_buf + s)), d, v_buf + s);
                }
                for (keel::usize c = s / 2; c < cur_m; ++c) {
                    const C p = A[i0 + c + j * lda] * xj;
                    u_buf[2 * c + 0] += p.real();
                    u_buf[2 * c + 1] += p.imag();
                }
            }

            // Epilogue: finalize ab = u + Reverse2(v)*{-1,+1}, apply conj_a, alpha, beta
            const auto v_np = hn::Load(d, neg_pos_arr);
            const auto v_cm = hn::Load(d, conj_mask_arr);
            R* y_r = reinterpret_cast<R*>(y + i0);
            alignas(64) R ar_arr[64], ai_arr[64], br_arr[64], bi_arr[64];
            for (keel::usize s = 0; s < N; s += 2) {
                ar_arr[s + 0] = alpha.real();
                ar_arr[s + 1] = alpha.real();
                ai_arr[s + 0] = -alpha.imag();
                ai_arr[s + 1] = alpha.imag();
                br_arr[s + 0] = beta.real();
                br_arr[s + 1] = beta.real();
                bi_arr[s + 0] = -beta.imag();
                bi_arr[s + 1] = beta.imag();
            }
            const auto v_ar = hn::Load(d, ar_arr), v_ai = hn::Load(d, ai_arr);
            const auto v_br = hn::Load(d, br_arr), v_bi = hn::Load(d, bi_arr);

            keel::usize s = 0;
            if (incy == 1) {
                for (; s + N <= cur_r; s += N) {
                    auto ab = hn::MulAdd(hn::Reverse2(d, hn::Load(d, v_buf + s)), v_np, hn::Load(d, u_buf + s));
                    if (conj_a) ab = hn::Mul(ab, v_cm);
                    const auto sc = alpha_one ? ab : hn::MulAdd(hn::Reverse2(d, ab), v_ai, hn::Mul(ab, v_ar));
                    if (beta_zero) {
                        hn::StoreU(sc, d, y_r + s);
                    } else if (beta_one) {
                        hn::StoreU(hn::Add(hn::LoadU(d, y_r + s), sc), d, y_r + s);
                    } else {
                        const auto yv = hn::LoadU(d, y_r + s);
                        const auto b_old = hn::MulAdd(hn::Reverse2(d, yv), v_bi, hn::Mul(yv, v_br));
                        hn::StoreU(hn::Add(b_old, sc), d, y_r + s);
                    }
                }
            }
            for (keel::usize c = s / 2; c < cur_m; ++c) {
                const R re = u_buf[2 * c + 0] - v_buf[2 * c + 1];
                const R im = u_buf[2 * c + 1] + v_buf[2 * c + 0];
                const C raw = conj_a ? C(re, -im) : C(re, im);
                const C sc = alpha_one ? raw : (alpha * raw);
                C& dst = y[y_off + keel::as<keel::isize>(i0 + c) * incy];
                if (beta_zero) {
                    dst = sc;
                } else if (beta_one) {
                    dst += sc;
                } else {
                    dst = beta * dst + sc;
                }
            }
        } else {
            // Portable SIMD-free tail for wide N > 64 or N < 2
            for (keel::usize c = 0; c < cur_m; ++c) {
                C sum(R(0), R(0));
                for (keel::usize col = 0; col < n; ++col) {
                    sum += A[i0 + c + col * lda] * x_eff(col);
                }
                const C raw = conj_a ? keel::conj(sum) : sum;
                const C sc = alpha * raw;
                C& dst = y[y_off + keel::as<keel::isize>(i0 + c) * incy];
                dst = beta_zero ? sc : (beta * dst + sc);
            }
        }
    }
}

template <ComplexScalar C>
void GemvTransComplexKernel(bool conj_a, keel::usize m, keel::usize n, C alpha, const C* A, keel::usize lda,
                            const C* x, keel::isize incx, C beta, C* y, keel::isize incy) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;
    if (alpha == C(R(0), R(0)) || m == 0) {
        blas2_detail::scale_vec(n, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize cplx_lanes = N / 2;
    alignas(64) C x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const C* xp = GatherContigVec(x, m, incx, false, x_stack, scratch);

    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    const bool alpha_one = (alpha == C(R(1), R(0)));
    const bool beta_zero = (beta == C(R(0), R(0)));
    const bool beta_one = (beta == C(R(1), R(0)));

    auto store_y = [&](keel::usize j, C sum) HWY_ATTR {
        const C sc = alpha_one ? sum : (alpha * sum);
        C& dst = y[y_off + keel::as<keel::isize>(j) * incy];
        if (beta_zero) {
            dst = sc;
        } else if (beta_one) {
            dst += sc;
        } else {
            dst = beta * dst + sc;
        }
    };

    keel::usize j = 0;
    if (N >= 2 && N <= 64 && cplx_lanes >= 1) {
        const R* xp_r = reinterpret_cast<const R*>(xp);
        for (; j + 4 <= n; j += 4) {
            const R* a0 = reinterpret_cast<const R*>(A + (j + 0) * lda);
            const R* a1 = reinterpret_cast<const R*>(A + (j + 1) * lda);
            const R* a2 = reinterpret_cast<const R*>(A + (j + 2) * lda);
            const R* a3 = reinterpret_cast<const R*>(A + (j + 3) * lda);
            auto u0 = hn::Zero(d), v0 = hn::Zero(d);
            auto u1 = hn::Zero(d), v1 = hn::Zero(d);
            auto u2 = hn::Zero(d), v2 = hn::Zero(d);
            auto u3 = hn::Zero(d), v3 = hn::Zero(d);

            keel::usize i = 0;
            for (; i + cplx_lanes <= m; i += cplx_lanes) {
                const auto vx = hn::LoadU(d, xp_r + 2 * i);
                const auto vx_rev = hn::Reverse2(d, vx);
                const auto va0 = hn::LoadU(d, a0 + 2 * i);
                u0 = hn::MulAdd(va0, vx, u0);
                v0 = hn::MulAdd(va0, vx_rev, v0);
                const auto va1 = hn::LoadU(d, a1 + 2 * i);
                u1 = hn::MulAdd(va1, vx, u1);
                v1 = hn::MulAdd(va1, vx_rev, v1);
                const auto va2 = hn::LoadU(d, a2 + 2 * i);
                u2 = hn::MulAdd(va2, vx, u2);
                v2 = hn::MulAdd(va2, vx_rev, v2);
                const auto va3 = hn::LoadU(d, a3 + 2 * i);
                u3 = hn::MulAdd(va3, vx, u3);
                v3 = hn::MulAdd(va3, vx_rev, v3);
            }

            C s0 = ReduceComplexPair<C>(u0, v0, conj_a);
            C s1 = ReduceComplexPair<C>(u1, v1, conj_a);
            C s2 = ReduceComplexPair<C>(u2, v2, conj_a);
            C s3 = ReduceComplexPair<C>(u3, v3, conj_a);
            for (; i < m; ++i) {
                const C xi = xp[i];
                s0 += blas2_detail::conj_if(A[i + (j + 0) * lda], conj_a) * xi;
                s1 += blas2_detail::conj_if(A[i + (j + 1) * lda], conj_a) * xi;
                s2 += blas2_detail::conj_if(A[i + (j + 2) * lda], conj_a) * xi;
                s3 += blas2_detail::conj_if(A[i + (j + 3) * lda], conj_a) * xi;
            }
            store_y(j + 0, s0);
            store_y(j + 1, s1);
            store_y(j + 2, s2);
            store_y(j + 3, s3);
        }
    }
    for (; j < n; ++j) {
        store_y(j, SimdDotComplex(m, conj_a, A + j * lda, xp));
    }
}

// ============================================================================
// SYMV / HEMV 4-Column Fused SIMD Kernels
// ============================================================================

template <RealScalar R>
void SymvRealKernel(MatrixUplo uplo, keel::usize n, R alpha, const R* A, keel::usize lda, const R* x,
                    keel::isize incx, R beta, R* y, keel::isize incy) noexcept {
    if (n == 0) return;
    if (alpha == R(0)) {
        blas2_detail::scale_vec(n, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    alignas(64) R x_stack[512];
    alignas(64) R y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);

    R* yp = (incy == 1) ? y : ((n <= 512) ? y_stack : scratch.alloc_slice<R>(n, 64).data());
    if (incy == 1) {
        blas2_detail::scale_vec(n, beta, yp, 1);
    } else {
        keel::mem_set(yp, 0, n * sizeof(R));
    }

    const bool is_upper = (uplo == MatrixUplo::Upper);
    keel::usize j = 0;

    for (; j + 4 <= n; j += 4) {
        const R t0 = alpha * xp[j + 0], t1 = alpha * xp[j + 1];
        const R t2 = alpha * xp[j + 2], t3 = alpha * xp[j + 3];
        const auto vt0 = hn::Set(d, t0), vt1 = hn::Set(d, t1), vt2 = hn::Set(d, t2), vt3 = hn::Set(d, t3);
        const R* a0 = A + (j + 0) * lda;
        const R* a1 = A + (j + 1) * lda;
        const R* a2 = A + (j + 2) * lda;
        const R* a3 = A + (j + 3) * lda;

        auto s0 = hn::Zero(d), s1 = hn::Zero(d), s2 = hn::Zero(d), s3 = hn::Zero(d);
        const keel::usize seg_beg = is_upper ? 0 : (j + 4);
        const keel::usize seg_end = is_upper ? j : n;
        keel::usize i = seg_beg;
        for (; i + N <= seg_end; i += N) {
            const auto vx = hn::LoadU(d, xp + i);
            auto vy = hn::LoadU(d, yp + i);
            const auto va0 = hn::LoadU(d, a0 + i);
            const auto va1 = hn::LoadU(d, a1 + i);
            const auto va2 = hn::LoadU(d, a2 + i);
            const auto va3 = hn::LoadU(d, a3 + i);
            vy = hn::MulAdd(va0, vt0, vy);
            s0 = hn::MulAdd(va0, vx, s0);
            vy = hn::MulAdd(va1, vt1, vy);
            s1 = hn::MulAdd(va1, vx, s1);
            vy = hn::MulAdd(va2, vt2, vy);
            s2 = hn::MulAdd(va2, vx, s2);
            vy = hn::MulAdd(va3, vt3, vy);
            s3 = hn::MulAdd(va3, vx, s3);
            hn::StoreU(vy, d, yp + i);
        }
        R d0 = hn::ReduceSum(d, s0), d1 = hn::ReduceSum(d, s1), d2 = hn::ReduceSum(d, s2), d3 = hn::ReduceSum(d, s3);
        for (; i < seg_end; ++i) {
            const R xi = xp[i];
            const R v0 = a0[i], v1 = a1[i], v2 = a2[i], v3 = a3[i];
            yp[i] += (t0 * v0 + t1 * v1) + (t2 * v2 + t3 * v3);
            d0 += v0 * xi;
            d1 += v1 * xi;
            d2 += v2 * xi;
            d3 += v3 * xi;
        }
        yp[j + 0] += alpha * d0;
        yp[j + 1] += alpha * d1;
        yp[j + 2] += alpha * d2;
        yp[j + 3] += alpha * d3;

        // 4x4 diagonal block
        for (keel::usize c = 0; c < 4; ++c) {
            const keel::usize gc = j + c;
            const R tc = alpha * xp[gc];
            R dc = R(0);
            const R* ac = A + gc * lda;
            const keel::usize r_beg = is_upper ? j : (gc + 1);
            const keel::usize r_end = is_upper ? gc : (j + 4);
            for (keel::usize r = r_beg; r < r_end; ++r) {
                yp[r] += tc * ac[r];
                dc += ac[r] * xp[r];
            }
            yp[gc] += tc * ac[gc] + alpha * dc;
        }
    }

    for (; j < n; ++j) {
        const R* aj = A + j * lda;
        const R t1 = alpha * xp[j];
        const keel::usize seg_beg = is_upper ? 0 : (j + 1);
        const keel::usize seg_end = is_upper ? j : n;
        const R t2 = SimdAxpyDotReal(seg_end - seg_beg, t1, aj + seg_beg, xp + seg_beg, yp + seg_beg);
        yp[j] += t1 * aj[j] + alpha * t2;
    }

    if (incy != 1) {
        const keel::isize y_off = blas2_detail::start_offset(n, incy);
        if (beta == R(0)) {
            for (keel::usize i = 0; i < n; ++i) y[y_off + keel::as<keel::isize>(i) * incy] = yp[i];
        } else if (beta == R(1)) {
            for (keel::usize i = 0; i < n; ++i) y[y_off + keel::as<keel::isize>(i) * incy] += yp[i];
        } else {
            for (keel::usize i = 0; i < n; ++i) {
                R& dst = y[y_off + keel::as<keel::isize>(i) * incy];
                dst = beta * dst + yp[i];
            }
        }
    }
}

template <ComplexScalar C>
void SymvHemvComplexKernel(MatrixUplo uplo, bool is_herm, bool conj_stored, keel::usize n, C alpha, const C* A,
                           keel::usize lda, const C* x, keel::isize incx, C beta, C* y, keel::isize incy) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;
    if (alpha == C(R(0), R(0))) {
        blas2_detail::scale_vec(n, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize cplx_lanes = N / 2;
    alignas(64) C x_stack[512];
    alignas(64) C y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const C* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);

    C* yp = (incy == 1) ? y : ((n <= 512) ? y_stack : scratch.alloc_slice<C>(n, 64).data());
    if (incy == 1) {
        blas2_detail::scale_vec(n, beta, yp, 1);
    } else {
        keel::mem_set(yp, 0, n * sizeof(C));
    }

    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool conj_aij = is_herm && conj_stored;
    const bool conj_aji = is_herm && !conj_stored;
    const bool simd_ok = (N >= 2 && N <= 64 && cplx_lanes >= 1);

    keel::usize j = 0;
    if (simd_ok) {
        for (; j + 2 <= n; j += 2) {
            const C t0 = alpha * xp[j + 0];
            const C t1 = alpha * xp[j + 1];
            alignas(64) R r0_a[64], i0_a[64], r1_a[64], i1_a[64];
            for (keel::usize s = 0; s < N; s += 2) {
                r0_a[s + 0] = t0.real();
                r0_a[s + 1] = conj_aij ? -t0.real() : t0.real();
                i0_a[s + 0] = conj_aij ? t0.imag() : -t0.imag();
                i0_a[s + 1] = t0.imag();
                r1_a[s + 0] = t1.real();
                r1_a[s + 1] = conj_aij ? -t1.real() : t1.real();
                i1_a[s + 0] = conj_aij ? t1.imag() : -t1.imag();
                i1_a[s + 1] = t1.imag();
            }
            const auto vr0 = hn::Load(d, r0_a), vi0 = hn::Load(d, i0_a);
            const auto vr1 = hn::Load(d, r1_a), vi1 = hn::Load(d, i1_a);
            const R* a0_r = reinterpret_cast<const R*>(A + (j + 0) * lda);
            const R* a1_r = reinterpret_cast<const R*>(A + (j + 1) * lda);
            const R* x_r = reinterpret_cast<const R*>(xp);
            R* y_r = reinterpret_cast<R*>(yp);
            auto u0 = hn::Zero(d), v0 = hn::Zero(d), u1 = hn::Zero(d), v1 = hn::Zero(d);

            const keel::usize seg_beg = is_upper ? 0 : (j + 2);
            const keel::usize seg_end = is_upper ? j : n;
            keel::usize i = seg_beg;
            for (; i + cplx_lanes <= seg_end; i += cplx_lanes) {
                const auto vx = hn::LoadU(d, x_r + 2 * i);
                const auto vx_rev = hn::Reverse2(d, vx);
                auto vy = hn::LoadU(d, y_r + 2 * i);

                const auto va0 = hn::LoadU(d, a0_r + 2 * i);
                vy = hn::Add(vy, hn::MulAdd(hn::Reverse2(d, va0), vi0, hn::Mul(va0, vr0)));
                u0 = hn::MulAdd(va0, vx, u0);
                v0 = hn::MulAdd(va0, vx_rev, v0);

                const auto va1 = hn::LoadU(d, a1_r + 2 * i);
                vy = hn::Add(vy, hn::MulAdd(hn::Reverse2(d, va1), vi1, hn::Mul(va1, vr1)));
                u1 = hn::MulAdd(va1, vx, u1);
                v1 = hn::MulAdd(va1, vx_rev, v1);

                hn::StoreU(vy, d, y_r + 2 * i);
            }
            C d0 = ReduceComplexPair<C>(u0, v0, conj_aji);
            C d1 = ReduceComplexPair<C>(u1, v1, conj_aji);
            for (; i < seg_end; ++i) {
                const C aij0 = blas2_detail::conj_if(A[i + (j + 0) * lda], conj_aij);
                const C aij1 = blas2_detail::conj_if(A[i + (j + 1) * lda], conj_aij);
                yp[i] += t0 * aij0 + t1 * aij1;
                d0 += (is_herm ? keel::conj(aij0) : aij0) * xp[i];
                d1 += (is_herm ? keel::conj(aij1) : aij1) * xp[i];
            }
            yp[j + 0] += alpha * d0;
            yp[j + 1] += alpha * d1;

            for (keel::usize c = 0; c < 2; ++c) {
                const keel::usize gc = j + c;
                const C tc = alpha * xp[gc];
                C dc(R(0), R(0));
                const keel::usize r_beg = is_upper ? j : (gc + 1);
                const keel::usize r_end = is_upper ? gc : (j + 2);
                for (keel::usize r = r_beg; r < r_end; ++r) {
                    const C aij = blas2_detail::conj_if(A[r + gc * lda], conj_aij);
                    const C aji = is_herm ? keel::conj(aij) : aij;
                    yp[r] += tc * aij;
                    dc += aji * xp[r];
                }
                C diag = A[gc + gc * lda];
                if (is_herm) diag = C(diag.real(), R(0));
                yp[gc] += tc * diag + alpha * dc;
            }
        }
    }

    for (; j < n; ++j) {
        const C* aj = A + j * lda;
        const C t1 = alpha * xp[j];
        const keel::usize seg_beg = is_upper ? 0 : (j + 1);
        const keel::usize seg_end = is_upper ? j : n;
        const C t2 = SimdAxpyDotComplex(seg_end - seg_beg, t1, conj_stored, is_herm, aj + seg_beg, xp + seg_beg,
                                        yp + seg_beg);
        C diag = aj[j];
        if (is_herm) diag = C(diag.real(), R(0));
        yp[j] += t1 * diag + alpha * t2;
    }

    if (incy != 1) {
        const keel::isize y_off = blas2_detail::start_offset(n, incy);
        if (beta == C(R(0), R(0))) {
            for (keel::usize i = 0; i < n; ++i) y[y_off + keel::as<keel::isize>(i) * incy] = yp[i];
        } else if (beta == C(R(1), R(0))) {
            for (keel::usize i = 0; i < n; ++i) y[y_off + keel::as<keel::isize>(i) * incy] += yp[i];
        } else {
            for (keel::usize i = 0; i < n; ++i) {
                C& dst = y[y_off + keel::as<keel::isize>(i) * incy];
                dst = beta * dst + yp[i];
            }
        }
    }
}

// ============================================================================
// GER / SYR / HER / SYR2 / HER2 Kernels
// ============================================================================

template <RealScalar R>
void GerRealKernel(keel::usize m, keel::usize n, R alpha, const R* x, keel::isize incx, const R* y, keel::isize incy,
                   R* A, keel::usize lda) noexcept {
    if (m == 0 || n == 0 || alpha == R(0)) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    alignas(64) R x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, m, incx, false, x_stack, scratch);
    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    auto y_at = [&](keel::usize j) HWY_ATTR -> R { return alpha * y[y_off + keel::as<keel::isize>(j) * incy]; };

    keel::usize j = 0;
    for (; j + 4 <= n; j += 4) {
        const auto vy0 = hn::Set(d, y_at(j + 0)), vy1 = hn::Set(d, y_at(j + 1));
        const auto vy2 = hn::Set(d, y_at(j + 2)), vy3 = hn::Set(d, y_at(j + 3));
        const R sy0 = y_at(j + 0), sy1 = y_at(j + 1), sy2 = y_at(j + 2), sy3 = y_at(j + 3);
        R* a0 = A + (j + 0) * lda;
        R* a1 = A + (j + 1) * lda;
        R* a2 = A + (j + 2) * lda;
        R* a3 = A + (j + 3) * lda;
        keel::usize i = 0;
        for (; i + N <= m; i += N) {
            const auto vx = hn::LoadU(d, xp + i);
            hn::StoreU(hn::MulAdd(vx, vy0, hn::LoadU(d, a0 + i)), d, a0 + i);
            hn::StoreU(hn::MulAdd(vx, vy1, hn::LoadU(d, a1 + i)), d, a1 + i);
            hn::StoreU(hn::MulAdd(vx, vy2, hn::LoadU(d, a2 + i)), d, a2 + i);
            hn::StoreU(hn::MulAdd(vx, vy3, hn::LoadU(d, a3 + i)), d, a3 + i);
        }
        for (; i < m; ++i) {
            const R xi = xp[i];
            a0[i] += xi * sy0;
            a1[i] += xi * sy1;
            a2[i] += xi * sy2;
            a3[i] += xi * sy3;
        }
    }
    for (; j < n; ++j) SimdAxpyReal(m, y_at(j), xp, A + j * lda);
}

template <ComplexScalar C>
void GerComplexKernel(bool conj_x, bool conj_y, keel::usize m, keel::usize n, C alpha, const C* x, keel::isize incx,
                      const C* y, keel::isize incy, C* A, keel::usize lda) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0 || alpha == C(R(0), R(0))) return;
    alignas(64) C x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const C* xp = GatherContigVec(x, m, incx, conj_x, x_stack, scratch);
    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    for (keel::usize j = 0; j < n; ++j) {
        const C yj = alpha * blas2_detail::conj_if(y[y_off + keel::as<keel::isize>(j) * incy], conj_y);
        SimdAxpyComplex(m, yj, false, xp, A + j * lda);
    }
}

template <RealScalar R>
void SyrRealKernel(MatrixUplo uplo, keel::usize n, R alpha, const R* x, keel::isize incx, R* A,
                   keel::usize lda) noexcept {
    if (n == 0 || alpha == R(0)) return;
    alignas(64) R x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    for (keel::usize j = 0; j < n; ++j) {
        const R scale = alpha * xp[j];
        if (scale == R(0)) continue;
        if (is_upper) {
            SimdAxpyReal(j + 1, scale, xp, A + j * lda);
        } else {
            SimdAxpyReal(n - j, scale, xp + j, A + j + j * lda);
        }
    }
}

template <ComplexScalar C>
void SyrHerComplexKernel(MatrixUplo uplo, bool is_herm, bool conj_x, keel::usize n, C alpha, const C* x,
                         keel::isize incx, C* A, keel::usize lda) noexcept {
    using R = RealOf<C>;
    if (n == 0 || alpha == C(R(0), R(0))) return;
    alignas(64) C x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const C* xp = GatherContigVec(x, n, incx, conj_x, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    for (keel::usize j = 0; j < n; ++j) {
        const C xj = xp[j];
        if (xj == C(R(0), R(0))) {
            if (is_herm) A[j + j * lda] = C(A[j + j * lda].real(), R(0));
            continue;
        }
        const C scale = alpha * (is_herm ? keel::conj(xj) : xj);
        C* aj = A + j * lda;
        if (is_upper) {
            SimdAxpyComplex(j, scale, false, xp, aj);
        } else {
            SimdAxpyComplex(n - j - 1, scale, false, xp + j + 1, aj + j + 1);
        }
        if (is_herm) {
            const C prod = xj * scale;
            aj[j] = C(aj[j].real() + prod.real(), R(0));
        } else {
            aj[j] += xj * scale;
        }
    }
}

template <RealScalar R>
void Syr2RealKernel(MatrixUplo uplo, keel::usize n, R alpha, const R* x, keel::isize incx, const R* y, keel::isize incy,
                    R* A, keel::usize lda) noexcept {
    if (n == 0 || alpha == R(0)) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    alignas(64) R x_stack[512];
    alignas(64) R y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);
    const R* yp = GatherContigVec(y, n, incy, false, y_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    for (keel::usize j = 0; j < n; ++j) {
        const R t1 = alpha * yp[j], t2 = alpha * xp[j];
        if (t1 == R(0) && t2 == R(0)) continue;
        const auto vt1 = hn::Set(d, t1), vt2 = hn::Set(d, t2);
        const keel::usize beg = is_upper ? 0 : j;
        const keel::usize end = is_upper ? (j + 1) : n;
        R* aj = A + j * lda;
        keel::usize i = beg;
        for (; i + N <= end; i += N) {
            auto av = hn::LoadU(d, aj + i);
            av = hn::MulAdd(hn::LoadU(d, xp + i), vt1, av);
            av = hn::MulAdd(hn::LoadU(d, yp + i), vt2, av);
            hn::StoreU(av, d, aj + i);
        }
        for (; i < end; ++i) aj[i] += xp[i] * t1 + yp[i] * t2;
    }
}

template <ComplexScalar C>
void Syr2Her2ComplexKernel(MatrixUplo uplo, bool is_herm, bool conj_xy, keel::usize n, C alpha, const C* x,
                           keel::isize incx, const C* y, keel::isize incy, C* A, keel::usize lda) noexcept {
    using R = RealOf<C>;
    if (n == 0 || alpha == C(R(0), R(0))) return;
    alignas(64) C x_stack[512];
    alignas(64) C y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const C* xp = GatherContigVec(x, n, incx, conj_xy, x_stack, scratch);
    const C* yp = GatherContigVec(y, n, incy, conj_xy, y_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const C alpha_c = is_herm ? keel::conj(alpha) : alpha;

    for (keel::usize j = 0; j < n; ++j) {
        const C xj = xp[j], yj = yp[j];
        if (xj == C(R(0), R(0)) && yj == C(R(0), R(0))) {
            if (is_herm) A[j + j * lda] = C(A[j + j * lda].real(), R(0));
            continue;
        }
        const C t1 = alpha * (is_herm ? keel::conj(yj) : yj);
        const C t2 = alpha_c * (is_herm ? keel::conj(xj) : xj);
        C* aj = A + j * lda;
        if (is_upper) {
            SimdAxpyComplex(j, t1, false, xp, aj);
            SimdAxpyComplex(j, t2, false, yp, aj);
        } else {
            SimdAxpyComplex(n - j - 1, t1, false, xp + j + 1, aj + j + 1);
            SimdAxpyComplex(n - j - 1, t2, false, yp + j + 1, aj + j + 1);
        }
        if (is_herm) {
            const C prod = xj * t1 + yj * t2;
            aj[j] = C(aj[j].real() + prod.real(), R(0));
        } else {
            aj[j] += xj * t1 + yj * t2;
        }
    }
}

// ============================================================================
// TRMV / TRSV Blocked SIMD Kernels
// ============================================================================

template <RealScalar R>
void TrmvRealKernel(MatrixUplo uplo, bool trans_a, MatrixDiag diag, keel::usize n, const R* A, keel::usize lda, R* x,
                    keel::isize incx) noexcept {
    if (n == 0) return;
    alignas(64) R x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    R* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);
    constexpr keel::usize kNb = 64;

    if (!trans_a) {
        if (is_upper) {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                const keel::usize j_end = j0 + jb;
                if (j0 > 0) {
                    GemvNoTransRealKernel(j0, jb, R(1), A + j0 * lda, lda, xp + j0, 1, R(1), xp, 1);
                }
                for (keel::usize j = j0; j < j_end; ++j) {
                    const R t = xp[j];
                    if (t == R(0)) continue;
                    const R* aj = A + j * lda;
                    if (j > j0) SimdAxpyReal(j - j0, t, aj + j0, xp + j0);
                    if (!is_unit) xp[j] = t * aj[j];
                }
            }
        } else {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                if (rem < n) {
                    GemvNoTransRealKernel(n - rem, jb, R(1), A + rem + j0 * lda, lda, xp + j0, 1, R(1), xp + rem, 1);
                }
                for (keel::usize j = rem; j-- > j0;) {
                    const R t = xp[j];
                    if (t == R(0)) continue;
                    const R* aj = A + j * lda;
                    if (j + 1 < rem) SimdAxpyReal(rem - j - 1, t, aj + j + 1, xp + j + 1);
                    if (!is_unit) xp[j] = t * aj[j];
                }
                rem = j0;
            }
        }
    } else {
        if (is_upper) {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                for (keel::usize j = rem; j-- > j0;) {
                    const R* aj = A + j * lda;
                    R t = is_unit ? xp[j] : (aj[j] * xp[j]);
                    if (j > j0) t += SimdDotReal(j - j0, aj + j0, xp + j0);
                    xp[j] = t;
                }
                if (j0 > 0) {
                    GemvTransRealKernel(j0, jb, R(1), A + j0 * lda, lda, xp, 1, R(1), xp + j0, 1);
                }
                rem = j0;
            }
        } else {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                const keel::usize j_end = j0 + jb;
                for (keel::usize j = j0; j < j_end; ++j) {
                    const R* aj = A + j * lda;
                    R t = is_unit ? xp[j] : (aj[j] * xp[j]);
                    if (j + 1 < j_end) t += SimdDotReal(j_end - j - 1, aj + j + 1, xp + j + 1);
                    xp[j] = t;
                }
                if (j_end < n) {
                    GemvTransRealKernel(n - j_end, jb, R(1), A + j_end + j0 * lda, lda, xp + j_end, 1, R(1), xp + j0,
                                        1);
                }
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <ComplexScalar C>
void TrmvComplexKernel(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, keel::usize n, const C* A,
                       keel::usize lda, C* x, keel::isize incx) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;
    alignas(64) C x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    C* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);
    constexpr keel::usize kNb = 64;
    const C one_c(R(1), R(0));

    if (!trans_a) {
        if (is_upper) {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                const keel::usize j_end = j0 + jb;
                if (j0 > 0) {
                    GemvNoTransComplexKernel(conj_a, j0, jb, one_c, A + j0 * lda, lda, xp + j0, 1, one_c, xp, 1);
                }
                for (keel::usize j = j0; j < j_end; ++j) {
                    const C t = xp[j];
                    if (t == C(R(0), R(0))) continue;
                    const C* aj = A + j * lda;
                    if (j > j0) SimdAxpyComplex(j - j0, t, conj_a, aj + j0, xp + j0);
                    if (!is_unit) xp[j] = t * blas2_detail::conj_if(aj[j], conj_a);
                }
            }
        } else {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                if (rem < n) {
                    GemvNoTransComplexKernel(conj_a, n - rem, jb, one_c, A + rem + j0 * lda, lda, xp + j0, 1, one_c,
                                             xp + rem, 1);
                }
                for (keel::usize j = rem; j-- > j0;) {
                    const C t = xp[j];
                    if (t == C(R(0), R(0))) continue;
                    const C* aj = A + j * lda;
                    if (j + 1 < rem) SimdAxpyComplex(rem - j - 1, t, conj_a, aj + j + 1, xp + j + 1);
                    if (!is_unit) xp[j] = t * blas2_detail::conj_if(aj[j], conj_a);
                }
                rem = j0;
            }
        }
    } else {
        if (is_upper) {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                for (keel::usize j = rem; j-- > j0;) {
                    const C* aj = A + j * lda;
                    C t = is_unit ? xp[j] : (blas2_detail::conj_if(aj[j], conj_a) * xp[j]);
                    if (j > j0) t += SimdDotComplex(j - j0, conj_a, aj + j0, xp + j0);
                    xp[j] = t;
                }
                if (j0 > 0) {
                    GemvTransComplexKernel(conj_a, j0, jb, one_c, A + j0 * lda, lda, xp, 1, one_c, xp + j0, 1);
                }
                rem = j0;
            }
        } else {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                const keel::usize j_end = j0 + jb;
                for (keel::usize j = j0; j < j_end; ++j) {
                    const C* aj = A + j * lda;
                    C t = is_unit ? xp[j] : (blas2_detail::conj_if(aj[j], conj_a) * xp[j]);
                    if (j + 1 < j_end) t += SimdDotComplex(j_end - j - 1, conj_a, aj + j + 1, xp + j + 1);
                    xp[j] = t;
                }
                if (j_end < n) {
                    GemvTransComplexKernel(conj_a, n - j_end, jb, one_c, A + j_end + j0 * lda, lda, xp + j_end, 1,
                                           one_c, xp + j0, 1);
                }
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <RealScalar R>
void TrsvRealKernel(MatrixUplo uplo, bool trans_a, MatrixDiag diag, keel::usize n, const R* A, keel::usize lda, R* x,
                    keel::isize incx) noexcept {
    if (n == 0) return;
    alignas(64) R x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    R* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);
    constexpr keel::usize kNb = 64;

    if (!trans_a) {
        if (is_upper) {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                for (keel::usize j = rem; j-- > j0;) {
                    if (!is_unit) xp[j] /= A[j + j * lda];
                    const R t = xp[j];
                    if (t != R(0) && j > j0) SimdAxpyReal(j - j0, -t, A + j0 + j * lda, xp + j0);
                }
                if (j0 > 0) {
                    GemvNoTransRealKernel(j0, jb, R(-1), A + j0 * lda, lda, xp + j0, 1, R(1), xp, 1);
                }
                rem = j0;
            }
        } else {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                const keel::usize j_end = j0 + jb;
                for (keel::usize j = j0; j < j_end; ++j) {
                    if (!is_unit) xp[j] /= A[j + j * lda];
                    const R t = xp[j];
                    if (t != R(0) && j + 1 < j_end) SimdAxpyReal(j_end - j - 1, -t, A + j + 1 + j * lda, xp + j + 1);
                }
                if (j_end < n) {
                    GemvNoTransRealKernel(n - j_end, jb, R(-1), A + j_end + j0 * lda, lda, xp + j0, 1, R(1),
                                          xp + j_end, 1);
                }
            }
        }
    } else {
        if (is_upper) {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                if (j0 > 0) {
                    GemvTransRealKernel(j0, jb, R(-1), A + j0 * lda, lda, xp, 1, R(1), xp + j0, 1);
                }
                for (keel::usize j = j0; j < j0 + jb; ++j) {
                    const R* aj = A + j * lda;
                    R t = xp[j] - SimdDotReal(j - j0, aj + j0, xp + j0);
                    if (!is_unit) t /= aj[j];
                    xp[j] = t;
                }
            }
        } else {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                if (rem < n) {
                    GemvTransRealKernel(n - rem, jb, R(-1), A + rem + j0 * lda, lda, xp + rem, 1, R(1), xp + j0, 1);
                }
                for (keel::usize j = rem; j-- > j0;) {
                    const R* aj = A + j * lda;
                    R t = xp[j] - SimdDotReal(rem - j - 1, aj + j + 1, xp + j + 1);
                    if (!is_unit) t /= aj[j];
                    xp[j] = t;
                }
                rem = j0;
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <ComplexScalar C>
void TrsvComplexKernel(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, keel::usize n, const C* A,
                       keel::usize lda, C* x, keel::isize incx) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;
    alignas(64) C x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    C* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);
    constexpr keel::usize kNb = 64;

    if (!trans_a) {
        if (is_upper) {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                for (keel::usize j = rem; j-- > j0;) {
                    if (!is_unit) xp[j] /= blas2_detail::conj_if(A[j + j * lda], conj_a);
                    const C t = xp[j];
                    if (t != C(R(0), R(0)) && j > j0) SimdAxpyComplex(j - j0, -t, conj_a, A + j0 + j * lda, xp + j0);
                }
                if (j0 > 0) {
                    GemvNoTransComplexKernel(conj_a, j0, jb, C(R(-1), R(0)), A + j0 * lda, lda, xp + j0, 1,
                                             C(R(1), R(0)), xp, 1);
                }
                rem = j0;
            }
        } else {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                const keel::usize j_end = j0 + jb;
                for (keel::usize j = j0; j < j_end; ++j) {
                    if (!is_unit) xp[j] /= blas2_detail::conj_if(A[j + j * lda], conj_a);
                    const C t = xp[j];
                    if (t != C(R(0), R(0)) && j + 1 < j_end) {
                        SimdAxpyComplex(j_end - j - 1, -t, conj_a, A + j + 1 + j * lda, xp + j + 1);
                    }
                }
                if (j_end < n) {
                    GemvNoTransComplexKernel(conj_a, n - j_end, jb, C(R(-1), R(0)), A + j_end + j0 * lda, lda,
                                             xp + j0, 1, C(R(1), R(0)), xp + j_end, 1);
                }
            }
        }
    } else {
        if (is_upper) {
            for (keel::usize j0 = 0; j0 < n; j0 += kNb) {
                const keel::usize jb = keel::min(kNb, n - j0);
                if (j0 > 0) {
                    GemvTransComplexKernel(conj_a, j0, jb, C(R(-1), R(0)), A + j0 * lda, lda, xp, 1, C(R(1), R(0)),
                                           xp + j0, 1);
                }
                for (keel::usize j = j0; j < j0 + jb; ++j) {
                    const C* aj = A + j * lda;
                    C t = xp[j] - SimdDotComplex(j - j0, conj_a, aj + j0, xp + j0);
                    if (!is_unit) t /= blas2_detail::conj_if(aj[j], conj_a);
                    xp[j] = t;
                }
            }
        } else {
            keel::usize rem = n;
            while (rem > 0) {
                const keel::usize jb = keel::min(kNb, rem);
                const keel::usize j0 = rem - jb;
                if (rem < n) {
                    GemvTransComplexKernel(conj_a, n - rem, jb, C(R(-1), R(0)), A + rem + j0 * lda, lda, xp + rem, 1,
                                           C(R(1), R(0)), xp + j0, 1);
                }
                for (keel::usize j = rem; j-- > j0;) {
                    const C* aj = A + j * lda;
                    C t = xp[j] - SimdDotComplex(rem - j - 1, conj_a, aj + j + 1, xp + j + 1);
                    if (!is_unit) t /= blas2_detail::conj_if(aj[j], conj_a);
                    xp[j] = t;
                }
                rem = j0;
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

// ============================================================================
// SIMD Banded & Packed Kernels
// ============================================================================

template <typename T>
void GbmvKernel(bool trans_a, bool conj_a, keel::usize m, keel::usize n, keel::usize kl, keel::usize ku, T alpha,
                const T* A, keel::usize lda, const T* x, keel::isize incx, T beta, T* y, keel::isize incy) noexcept {
    const keel::usize ylen = trans_a ? n : m;
    const keel::usize xlen = trans_a ? m : n;
    if (ylen == 0) return;
    if (alpha == T(0) || xlen == 0) {
        blas2_detail::scale_vec(ylen, beta, y, incy);
        return;
    }
    alignas(64) T x_stack[512];
    alignas(64) T y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = GatherContigVec(x, xlen, incx, false, x_stack, scratch);
    T* yp = (incy == 1) ? y : ((ylen <= 512) ? y_stack : scratch.alloc_slice<T>(ylen, 64).data());
    if (incy == 1) {
        blas2_detail::scale_vec(ylen, beta, yp, 1);
    } else {
        keel::mem_set(yp, 0, ylen * sizeof(T));
    }

    if (!trans_a) {
        for (keel::usize j = 0; j < n; ++j) {
            const T xj = alpha * xp[j];
            if (xj == T(0)) continue;
            const keel::usize i_beg = (j > ku) ? (j - ku) : 0;
            const keel::usize i_end = keel::min(m, j + kl + 1);
            if (i_beg >= i_end) continue;
            const T* seg_a = A + (ku + i_beg - j) + j * lda;
            if constexpr (RealScalar<T>) {
                SimdAxpyReal(i_end - i_beg, xj, seg_a, yp + i_beg);
            } else {
                SimdAxpyComplex(i_end - i_beg, xj, conj_a, seg_a, yp + i_beg);
            }
        }
    } else {
        for (keel::usize j = 0; j < n; ++j) {
            const keel::usize i_beg = (j > ku) ? (j - ku) : 0;
            const keel::usize i_end = keel::min(m, j + kl + 1);
            if (i_beg >= i_end) continue;
            const T* seg_a = A + (ku + i_beg - j) + j * lda;
            T sum = T(0);
            if constexpr (RealScalar<T>) {
                sum = SimdDotReal(i_end - i_beg, seg_a, xp + i_beg);
            } else {
                sum = SimdDotComplex(i_end - i_beg, conj_a, seg_a, xp + i_beg);
            }
            yp[j] += alpha * sum;
        }
    }

    if (incy != 1) {
        const keel::isize y_off = blas2_detail::start_offset(ylen, incy);
        for (keel::usize i = 0; i < ylen; ++i) {
            T& dst = y[y_off + keel::as<keel::isize>(i) * incy];
            dst = (beta == T(0)) ? yp[i] : ((beta == T(1)) ? (dst + yp[i]) : (beta * dst + yp[i]));
        }
    }
}

template <typename T>
void SbmvHbmvKernel(MatrixUplo uplo, bool is_herm, bool conj_stored, keel::usize n, keel::usize k, T alpha, const T* A,
                    keel::usize lda, const T* x, keel::isize incx, T beta, T* y, keel::isize incy) noexcept {
    if (n == 0) return;
    if (alpha == T(0)) {
        blas2_detail::scale_vec(n, beta, y, incy);
        return;
    }
    alignas(64) T x_stack[512];
    alignas(64) T y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);
    T* yp = (incy == 1) ? y : ((n <= 512) ? y_stack : scratch.alloc_slice<T>(n, 64).data());
    if (incy == 1) {
        blas2_detail::scale_vec(n, beta, yp, 1);
    } else {
        keel::mem_set(yp, 0, n * sizeof(T));
    }

    const bool is_upper = (uplo == MatrixUplo::Upper);
    for (keel::usize j = 0; j < n; ++j) {
        const T t1 = alpha * xp[j];
        const T* aj = A + j * lda;
        T t2 = T(0);
        if (is_upper) {
            const keel::usize i_beg = (j > k) ? (j - k) : 0;
            const keel::usize len = j - i_beg;
            if (len > 0) {
                if constexpr (RealScalar<T>) {
                    t2 = SimdAxpyDotReal(len, t1, aj + k - len, xp + i_beg, yp + i_beg);
                } else {
                    t2 = SimdAxpyDotComplex(len, t1, conj_stored, is_herm, aj + k - len, xp + i_beg, yp + i_beg);
                }
            }
            T diag = aj[k];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            yp[j] += t1 * diag + alpha * t2;
        } else {
            const keel::usize i_end = keel::min(n, j + k + 1);
            const keel::usize len = i_end - j - 1;
            if (len > 0) {
                if constexpr (RealScalar<T>) {
                    t2 = SimdAxpyDotReal(len, t1, aj + 1, xp + j + 1, yp + j + 1);
                } else {
                    t2 = SimdAxpyDotComplex(len, t1, conj_stored, is_herm, aj + 1, xp + j + 1, yp + j + 1);
                }
            }
            T diag = aj[0];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            yp[j] += t1 * diag + alpha * t2;
        }
    }

    if (incy != 1) {
        const keel::isize y_off = blas2_detail::start_offset(n, incy);
        for (keel::usize i = 0; i < n; ++i) {
            T& dst = y[y_off + keel::as<keel::isize>(i) * incy];
            dst = (beta == T(0)) ? yp[i] : ((beta == T(1)) ? (dst + yp[i]) : (beta * dst + yp[i]));
        }
    }
}

template <typename T>
void TbmvKernel(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, keel::usize n, keel::usize k, const T* A,
                keel::usize lda, T* x, keel::isize incx) noexcept {
    if (n == 0) return;
    alignas(64) T x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    T* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            for (keel::usize j = 0; j < n; ++j) {
                const T t = xp[j];
                if (t == T(0)) continue;
                const T* aj = A + j * lda;
                const keel::usize i_beg = (j > k) ? (j - k) : 0;
                const keel::usize len = j - i_beg;
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(len, t, aj + k - len, xp + i_beg);
                    } else {
                        SimdAxpyComplex(len, t, conj_a, aj + k - len, xp + i_beg);
                    }
                }
                if (!is_unit) xp[j] = t * blas2_detail::conj_if(aj[k], conj_a);
            }
        } else {
            for (keel::usize j = n; j-- > 0;) {
                const T t = xp[j];
                if (t == T(0)) continue;
                const T* aj = A + j * lda;
                const keel::usize len = keel::min(n - j - 1, k);
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(len, t, aj + 1, xp + j + 1);
                    } else {
                        SimdAxpyComplex(len, t, conj_a, aj + 1, xp + j + 1);
                    }
                }
                if (!is_unit) xp[j] = t * blas2_detail::conj_if(aj[0], conj_a);
            }
        }
    } else {
        if (is_upper) {
            for (keel::usize j = n; j-- > 0;) {
                const T* aj = A + j * lda;
                T t = is_unit ? xp[j] : (blas2_detail::conj_if(aj[k], conj_a) * xp[j]);
                const keel::usize i_beg = (j > k) ? (j - k) : 0;
                const keel::usize len = j - i_beg;
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        t += SimdDotReal(len, aj + k - len, xp + i_beg);
                    } else {
                        t += SimdDotComplex(len, conj_a, aj + k - len, xp + i_beg);
                    }
                }
                xp[j] = t;
            }
        } else {
            for (keel::usize j = 0; j < n; ++j) {
                const T* aj = A + j * lda;
                T t = is_unit ? xp[j] : (blas2_detail::conj_if(aj[0], conj_a) * xp[j]);
                const keel::usize len = keel::min(n - j - 1, k);
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        t += SimdDotReal(len, aj + 1, xp + j + 1);
                    } else {
                        t += SimdDotComplex(len, conj_a, aj + 1, xp + j + 1);
                    }
                }
                xp[j] = t;
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <typename T>
void TbsvKernel(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, keel::usize n, keel::usize k, const T* A,
                keel::usize lda, T* x, keel::isize incx) noexcept {
    if (n == 0) return;
    alignas(64) T x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    T* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            for (keel::usize j = n; j-- > 0;) {
                T t = xp[j];
                if (t == T(0)) continue;
                const T* aj = A + j * lda;
                if (!is_unit) t /= blas2_detail::conj_if(aj[k], conj_a);
                xp[j] = t;
                const keel::usize i_beg = (j > k) ? (j - k) : 0;
                const keel::usize len = j - i_beg;
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(len, -t, aj + k - len, xp + i_beg);
                    } else {
                        SimdAxpyComplex(len, -t, conj_a, aj + k - len, xp + i_beg);
                    }
                }
            }
        } else {
            for (keel::usize j = 0; j < n; ++j) {
                T t = xp[j];
                if (t == T(0)) continue;
                const T* aj = A + j * lda;
                if (!is_unit) t /= blas2_detail::conj_if(aj[0], conj_a);
                xp[j] = t;
                const keel::usize len = keel::min(n - j - 1, k);
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(len, -t, aj + 1, xp + j + 1);
                    } else {
                        SimdAxpyComplex(len, -t, conj_a, aj + 1, xp + j + 1);
                    }
                }
            }
        }
    } else {
        if (is_upper) {
            for (keel::usize j = 0; j < n; ++j) {
                const T* aj = A + j * lda;
                T t = xp[j];
                const keel::usize i_beg = (j > k) ? (j - k) : 0;
                const keel::usize len = j - i_beg;
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        t -= SimdDotReal(len, aj + k - len, xp + i_beg);
                    } else {
                        t -= SimdDotComplex(len, conj_a, aj + k - len, xp + i_beg);
                    }
                }
                if (!is_unit) t /= blas2_detail::conj_if(aj[k], conj_a);
                xp[j] = t;
            }
        } else {
            for (keel::usize j = n; j-- > 0;) {
                const T* aj = A + j * lda;
                T t = xp[j];
                const keel::usize len = keel::min(n - j - 1, k);
                if (len > 0) {
                    if constexpr (RealScalar<T>) {
                        t -= SimdDotReal(len, aj + 1, xp + j + 1);
                    } else {
                        t -= SimdDotComplex(len, conj_a, aj + 1, xp + j + 1);
                    }
                }
                if (!is_unit) t /= blas2_detail::conj_if(aj[0], conj_a);
                xp[j] = t;
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <typename T>
void SpmvHpmvKernel(MatrixUplo uplo, bool is_herm, bool conj_stored, keel::usize n, T alpha, const T* Ap, const T* x,
                    keel::isize incx, T beta, T* y, keel::isize incy) noexcept {
    if (n == 0) return;
    if (alpha == T(0)) {
        blas2_detail::scale_vec(n, beta, y, incy);
        return;
    }
    alignas(64) T x_stack[512];
    alignas(64) T y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);
    T* yp = (incy == 1) ? y : ((n <= 512) ? y_stack : scratch.alloc_slice<T>(n, 64).data());
    if (incy == 1) {
        blas2_detail::scale_vec(n, beta, yp, 1);
    } else {
        keel::mem_set(yp, 0, n * sizeof(T));
    }

    const bool is_upper = (uplo == MatrixUplo::Upper);
    keel::usize p = 0;
    if (is_upper) {
        for (keel::usize j = 0; j < n; ++j) {
            const T t1 = alpha * xp[j];
            T t2 = T(0);
            if (j > 0) {
                if constexpr (RealScalar<T>) {
                    t2 = SimdAxpyDotReal(j, t1, Ap + p, xp, yp);
                } else {
                    t2 = SimdAxpyDotComplex(j, t1, conj_stored, is_herm, Ap + p, xp, yp);
                }
            }
            T diag = Ap[p + j];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            yp[j] += t1 * diag + alpha * t2;
            p += j + 1;
        }
    } else {
        for (keel::usize j = 0; j < n; ++j) {
            const T t1 = alpha * xp[j];
            T t2 = T(0);
            if (j + 1 < n) {
                if constexpr (RealScalar<T>) {
                    t2 = SimdAxpyDotReal(n - j - 1, t1, Ap + p + 1, xp + j + 1, yp + j + 1);
                } else {
                    t2 = SimdAxpyDotComplex(n - j - 1, t1, conj_stored, is_herm, Ap + p + 1, xp + j + 1, yp + j + 1);
                }
            }
            T diag = Ap[p];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            yp[j] += t1 * diag + alpha * t2;
            p += n - j;
        }
    }

    if (incy != 1) {
        const keel::isize y_off = blas2_detail::start_offset(n, incy);
        for (keel::usize i = 0; i < n; ++i) {
            T& dst = y[y_off + keel::as<keel::isize>(i) * incy];
            dst = (beta == T(0)) ? yp[i] : ((beta == T(1)) ? (dst + yp[i]) : (beta * dst + yp[i]));
        }
    }
}

template <typename T>
void TpmvKernel(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, keel::usize n, const T* Ap, T* x,
                keel::isize incx) noexcept {
    if (n == 0) return;
    alignas(64) T x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    T* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            keel::usize p = 0;
            for (keel::usize j = 0; j < n; ++j) {
                const T t = xp[j];
                if (t != T(0)) {
                    if (j > 0) {
                        if constexpr (RealScalar<T>) {
                            SimdAxpyReal(j, t, Ap + p, xp);
                        } else {
                            SimdAxpyComplex(j, t, conj_a, Ap + p, xp);
                        }
                    }
                    if (!is_unit) xp[j] = t * blas2_detail::conj_if(Ap[p + j], conj_a);
                }
                p += j + 1;
            }
        } else {
            keel::usize p = n * (n + 1) / 2;
            for (keel::usize j = n; j-- > 0;) {
                p -= n - j;
                const T t = xp[j];
                if (t != T(0)) {
                    if (j + 1 < n) {
                        if constexpr (RealScalar<T>) {
                            SimdAxpyReal(n - j - 1, t, Ap + p + 1, xp + j + 1);
                        } else {
                            SimdAxpyComplex(n - j - 1, t, conj_a, Ap + p + 1, xp + j + 1);
                        }
                    }
                    if (!is_unit) xp[j] = t * blas2_detail::conj_if(Ap[p], conj_a);
                }
            }
        }
    } else {
        if (is_upper) {
            keel::usize p = n * (n + 1) / 2;
            for (keel::usize j = n; j-- > 0;) {
                p -= j + 1;
                T t = is_unit ? xp[j] : (blas2_detail::conj_if(Ap[p + j], conj_a) * xp[j]);
                if (j > 0) {
                    if constexpr (RealScalar<T>) {
                        t += SimdDotReal(j, Ap + p, xp);
                    } else {
                        t += SimdDotComplex(j, conj_a, Ap + p, xp);
                    }
                }
                xp[j] = t;
            }
        } else {
            keel::usize p = 0;
            for (keel::usize j = 0; j < n; ++j) {
                T t = is_unit ? xp[j] : (blas2_detail::conj_if(Ap[p], conj_a) * xp[j]);
                if (j + 1 < n) {
                    if constexpr (RealScalar<T>) {
                        t += SimdDotReal(n - j - 1, Ap + p + 1, xp + j + 1);
                    } else {
                        t += SimdDotComplex(n - j - 1, conj_a, Ap + p + 1, xp + j + 1);
                    }
                }
                xp[j] = t;
                p += n - j;
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <typename T>
void TpsvKernel(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, keel::usize n, const T* Ap, T* x,
                keel::isize incx) noexcept {
    if (n == 0) return;
    alignas(64) T x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    T* xp = PrepareContigInOutVec(x, n, incx, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            keel::usize p = n * (n + 1) / 2;
            for (keel::usize j = n; j-- > 0;) {
                p -= j + 1;
                T t = xp[j];
                if (t == T(0)) continue;
                if (!is_unit) t /= blas2_detail::conj_if(Ap[p + j], conj_a);
                xp[j] = t;
                if (j > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(j, -t, Ap + p, xp);
                    } else {
                        SimdAxpyComplex(j, -t, conj_a, Ap + p, xp);
                    }
                }
            }
        } else {
            keel::usize p = 0;
            for (keel::usize j = 0; j < n; ++j) {
                T t = xp[j];
                if (t != T(0)) {
                    if (!is_unit) t /= blas2_detail::conj_if(Ap[p], conj_a);
                    xp[j] = t;
                    if (j + 1 < n) {
                        if constexpr (RealScalar<T>) {
                            SimdAxpyReal(n - j - 1, -t, Ap + p + 1, xp + j + 1);
                        } else {
                            SimdAxpyComplex(n - j - 1, -t, conj_a, Ap + p + 1, xp + j + 1);
                        }
                    }
                }
                p += n - j;
            }
        }
    } else {
        if (is_upper) {
            keel::usize p = 0;
            for (keel::usize j = 0; j < n; ++j) {
                T t = xp[j];
                if (j > 0) {
                    if constexpr (RealScalar<T>) {
                        t -= SimdDotReal(j, Ap + p, xp);
                    } else {
                        t -= SimdDotComplex(j, conj_a, Ap + p, xp);
                    }
                }
                if (!is_unit) t /= blas2_detail::conj_if(Ap[p + j], conj_a);
                xp[j] = t;
                p += j + 1;
            }
        } else {
            keel::usize p = n * (n + 1) / 2;
            for (keel::usize j = n; j-- > 0;) {
                p -= n - j;
                T t = xp[j];
                if (j + 1 < n) {
                    if constexpr (RealScalar<T>) {
                        t -= SimdDotReal(n - j - 1, Ap + p + 1, xp + j + 1);
                    } else {
                        t -= SimdDotComplex(n - j - 1, conj_a, Ap + p + 1, xp + j + 1);
                    }
                }
                if (!is_unit) t /= blas2_detail::conj_if(Ap[p], conj_a);
                xp[j] = t;
            }
        }
    }
    CommitContigVec(xp, x, n, incx);
}

template <typename T>
void SprHprKernel(MatrixUplo uplo, bool is_herm, bool conj_x, keel::usize n, T alpha, const T* x, keel::isize incx,
                  T* Ap) noexcept {
    if (n == 0 || alpha == T(0)) return;
    alignas(64) T x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = GatherContigVec(x, n, incx, conj_x, x_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    keel::usize p = 0;

    if (is_upper) {
        for (keel::usize j = 0; j < n; ++j) {
            const T xj = xp[j];
            if (xj != T(0)) {
                const T scale = alpha * (is_herm ? blas2_detail::conj_if(xj, true) : xj);
                if (j > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(j, scale, xp, Ap + p);
                    } else {
                        SimdAxpyComplex(j, scale, false, xp, Ap + p);
                    }
                }
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * scale;
                        Ap[p + j] = T(Ap[p + j].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p + j] += xj * scale;
                    }
                } else {
                    Ap[p + j] += xj * scale;
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p + j] = T(Ap[p + j].real(), RealOf<T>(0));
            }
            p += j + 1;
        }
    } else {
        for (keel::usize j = 0; j < n; ++j) {
            const T xj = xp[j];
            if (xj != T(0)) {
                const T scale = alpha * (is_herm ? blas2_detail::conj_if(xj, true) : xj);
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * scale;
                        Ap[p] = T(Ap[p].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p] += xj * scale;
                    }
                } else {
                    Ap[p] += xj * scale;
                }
                if (j + 1 < n) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(n - j - 1, scale, xp + j + 1, Ap + p + 1);
                    } else {
                        SimdAxpyComplex(n - j - 1, scale, false, xp + j + 1, Ap + p + 1);
                    }
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p] = T(Ap[p].real(), RealOf<T>(0));
            }
            p += n - j;
        }
    }
}

template <typename T>
void Spr2Hpr2Kernel(MatrixUplo uplo, bool is_herm, bool conj_xy, keel::usize n, T alpha, const T* x, keel::isize incx,
                    const T* y, keel::isize incy, T* Ap) noexcept {
    if (n == 0 || alpha == T(0)) return;
    alignas(64) T x_stack[512];
    alignas(64) T y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = GatherContigVec(x, n, incx, conj_xy, x_stack, scratch);
    const T* yp = GatherContigVec(y, n, incy, conj_xy, y_stack, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const T alpha_c = is_herm ? blas2_detail::conj_if(alpha, true) : alpha;
    keel::usize p = 0;

    if (is_upper) {
        for (keel::usize j = 0; j < n; ++j) {
            const T xj = xp[j], yj = yp[j];
            if (xj != T(0) || yj != T(0)) {
                const T t1 = alpha * (is_herm ? blas2_detail::conj_if(yj, true) : yj);
                const T t2 = alpha_c * (is_herm ? blas2_detail::conj_if(xj, true) : xj);
                if (j > 0) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(j, t1, xp, Ap + p);
                        SimdAxpyReal(j, t2, yp, Ap + p);
                    } else {
                        SimdAxpyComplex(j, t1, false, xp, Ap + p);
                        SimdAxpyComplex(j, t2, false, yp, Ap + p);
                    }
                }
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * t1 + yj * t2;
                        Ap[p + j] = T(Ap[p + j].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p + j] += xj * t1 + yj * t2;
                    }
                } else {
                    Ap[p + j] += xj * t1 + yj * t2;
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p + j] = T(Ap[p + j].real(), RealOf<T>(0));
            }
            p += j + 1;
        }
    } else {
        for (keel::usize j = 0; j < n; ++j) {
            const T xj = xp[j], yj = yp[j];
            if (xj != T(0) || yj != T(0)) {
                const T t1 = alpha * (is_herm ? blas2_detail::conj_if(yj, true) : yj);
                const T t2 = alpha_c * (is_herm ? blas2_detail::conj_if(xj, true) : xj);
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * t1 + yj * t2;
                        Ap[p] = T(Ap[p].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p] += xj * t1 + yj * t2;
                    }
                } else {
                    Ap[p] += xj * t1 + yj * t2;
                }
                if (j + 1 < n) {
                    if constexpr (RealScalar<T>) {
                        SimdAxpyReal(n - j - 1, t1, xp + j + 1, Ap + p + 1);
                        SimdAxpyReal(n - j - 1, t2, yp + j + 1, Ap + p + 1);
                    } else {
                        SimdAxpyComplex(n - j - 1, t1, false, xp + j + 1, Ap + p + 1);
                        SimdAxpyComplex(n - j - 1, t2, false, yp + j + 1, Ap + p + 1);
                    }
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p] = T(Ap[p].real(), RealOf<T>(0));
            }
            p += n - j;
        }
    }
}

// ============================================================================
// Per-Target Typed Entry Points (Inside HWY_NAMESPACE)
// ============================================================================

#define KEEL_BLAS2_HWY_COMMON(NAME, T)                                                                                 \
    void Gbmv##NAME(bool ta, bool ca, keel::usize m, keel::usize n, keel::usize kl, keel::usize ku, T alpha,           \
                    const T* A, keel::usize lda, const T* x, keel::isize incx, T beta, T* y, keel::isize incy) {       \
        GbmvKernel<T>(ta, ca, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);                                    \
    }                                                                                                                  \
    void SbmvHbmv##NAME(MatrixUplo uplo, bool ih, bool cs, keel::usize n, keel::usize k, T alpha, const T* A,          \
                        keel::usize lda, const T* x, keel::isize incx, T beta, T* y, keel::isize incy) {               \
        SbmvHbmvKernel<T>(uplo, ih, cs, n, k, alpha, A, lda, x, incx, beta, y, incy);                                  \
    }                                                                                                                  \
    void Tbmv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, keel::usize k, const T* A,      \
                    keel::usize lda, T* x, keel::isize incx) {                                                         \
        TbmvKernel<T>(uplo, ta, ca, diag, n, k, A, lda, x, incx);                                                      \
    }                                                                                                                  \
    void Tbsv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, keel::usize k, const T* A,      \
                    keel::usize lda, T* x, keel::isize incx) {                                                         \
        TbsvKernel<T>(uplo, ta, ca, diag, n, k, A, lda, x, incx);                                                      \
    }                                                                                                                  \
    void SpmvHpmv##NAME(MatrixUplo uplo, bool ih, bool cs, keel::usize n, T alpha, const T* Ap, const T* x,            \
                        keel::isize incx, T beta, T* y, keel::isize incy) {                                            \
        SpmvHpmvKernel<T>(uplo, ih, cs, n, alpha, Ap, x, incx, beta, y, incy);                                         \
    }                                                                                                                  \
    void Tpmv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, const T* Ap, T* x,              \
                    keel::isize incx) {                                                                                \
        TpmvKernel<T>(uplo, ta, ca, diag, n, Ap, x, incx);                                                             \
    }                                                                                                                  \
    void Tpsv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, const T* Ap, T* x,              \
                    keel::isize incx) {                                                                                \
        TpsvKernel<T>(uplo, ta, ca, diag, n, Ap, x, incx);                                                             \
    }                                                                                                                  \
    void SprHpr##NAME(MatrixUplo uplo, bool ih, bool cx, keel::usize n, T alpha, const T* x, keel::isize incx,         \
                      T* Ap) {                                                                                         \
        SprHprKernel<T>(uplo, ih, cx, n, alpha, x, incx, Ap);                                                          \
    }                                                                                                                  \
    void Spr2Hpr2##NAME(MatrixUplo uplo, bool ih, bool cxy, keel::usize n, T alpha, const T* x, keel::isize incx,      \
                        const T* y, keel::isize incy, T* Ap) {                                                         \
        Spr2Hpr2Kernel<T>(uplo, ih, cxy, n, alpha, x, incx, y, incy, Ap);                                              \
    }

#define KEEL_BLAS2_HWY_REAL(NAME, R)                                                                                   \
    void Gemv##NAME(bool ta, bool ca, keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda, const R* x,  \
                    keel::isize incx, R beta, R* y, keel::isize incy) {                                                \
        (void)ca;                                                                                                      \
        if (ta) GemvTransRealKernel<R>(m, n, alpha, A, lda, x, incx, beta, y, incy);                                   \
        else GemvNoTransRealKernel<R>(m, n, alpha, A, lda, x, incx, beta, y, incy);                                    \
    }                                                                                                                  \
    void SymvHemv##NAME(MatrixUplo uplo, bool ih, bool cs, keel::usize n, R alpha, const R* A, keel::usize lda,        \
                        const R* x, keel::isize incx, R beta, R* y, keel::isize incy) {                                \
        (void)ih;                                                                                                      \
        (void)cs;                                                                                                      \
        SymvRealKernel<R>(uplo, n, alpha, A, lda, x, incx, beta, y, incy);                                             \
    }                                                                                                                  \
    void Trmv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, const R* A, keel::usize lda,    \
                    R* x, keel::isize incx) {                                                                          \
        (void)ca;                                                                                                      \
        TrmvRealKernel<R>(uplo, ta, diag, n, A, lda, x, incx);                                                         \
    }                                                                                                                  \
    void Trsv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, const R* A, keel::usize lda,    \
                    R* x, keel::isize incx) {                                                                          \
        (void)ca;                                                                                                      \
        TrsvRealKernel<R>(uplo, ta, diag, n, A, lda, x, incx);                                                         \
    }                                                                                                                  \
    void Ger##NAME(bool cx, bool cy, keel::usize m, keel::usize n, R alpha, const R* x, keel::isize incx, const R* y,  \
                   keel::isize incy, R* A, keel::usize lda) {                                                          \
        (void)cx;                                                                                                      \
        (void)cy;                                                                                                      \
        GerRealKernel<R>(m, n, alpha, x, incx, y, incy, A, lda);                                                       \
    }                                                                                                                  \
    void SyrHer##NAME(MatrixUplo uplo, bool ih, bool cx, keel::usize n, R alpha, const R* x, keel::isize incx, R* A,   \
                      keel::usize lda) {                                                                               \
        (void)ih;                                                                                                      \
        (void)cx;                                                                                                      \
        SyrRealKernel<R>(uplo, n, alpha, x, incx, A, lda);                                                             \
    }                                                                                                                  \
    void Syr2Her2##NAME(MatrixUplo uplo, bool ih, bool cxy, keel::usize n, R alpha, const R* x, keel::isize incx,      \
                        const R* y, keel::isize incy, R* A, keel::usize lda) {                                         \
        (void)ih;                                                                                                      \
        (void)cxy;                                                                                                     \
        Syr2RealKernel<R>(uplo, n, alpha, x, incx, y, incy, A, lda);                                                   \
    }                                                                                                                  \
    KEEL_BLAS2_HWY_COMMON(NAME, R)

#define KEEL_BLAS2_HWY_CPLX(NAME, C)                                                                                   \
    void Gemv##NAME(bool ta, bool ca, keel::usize m, keel::usize n, C alpha, const C* A, keel::usize lda, const C* x,  \
                    keel::isize incx, C beta, C* y, keel::isize incy) {                                                \
        if (ta) GemvTransComplexKernel<C>(ca, m, n, alpha, A, lda, x, incx, beta, y, incy);                            \
        else GemvNoTransComplexKernel<C>(ca, m, n, alpha, A, lda, x, incx, beta, y, incy);                             \
    }                                                                                                                  \
    void SymvHemv##NAME(MatrixUplo uplo, bool ih, bool cs, keel::usize n, C alpha, const C* A, keel::usize lda,        \
                        const C* x, keel::isize incx, C beta, C* y, keel::isize incy) {                                \
        SymvHemvComplexKernel<C>(uplo, ih, cs, n, alpha, A, lda, x, incx, beta, y, incy);                              \
    }                                                                                                                  \
    void Trmv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, const C* A, keel::usize lda,    \
                    C* x, keel::isize incx) {                                                                          \
        TrmvComplexKernel<C>(uplo, ta, ca, diag, n, A, lda, x, incx);                                                  \
    }                                                                                                                  \
    void Trsv##NAME(MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, keel::usize n, const C* A, keel::usize lda,    \
                    C* x, keel::isize incx) {                                                                          \
        TrsvComplexKernel<C>(uplo, ta, ca, diag, n, A, lda, x, incx);                                                  \
    }                                                                                                                  \
    void Ger##NAME(bool cx, bool cy, keel::usize m, keel::usize n, C alpha, const C* x, keel::isize incx, const C* y,  \
                   keel::isize incy, C* A, keel::usize lda) {                                                          \
        GerComplexKernel<C>(cx, cy, m, n, alpha, x, incx, y, incy, A, lda);                                            \
    }                                                                                                                  \
    void SyrHer##NAME(MatrixUplo uplo, bool ih, bool cx, keel::usize n, C alpha, const C* x, keel::isize incx, C* A,   \
                      keel::usize lda) {                                                                               \
        SyrHerComplexKernel<C>(uplo, ih, cx, n, alpha, x, incx, A, lda);                                               \
    }                                                                                                                  \
    void Syr2Her2##NAME(MatrixUplo uplo, bool ih, bool cxy, keel::usize n, C alpha, const C* x, keel::isize incx,      \
                        const C* y, keel::isize incy, C* A, keel::usize lda) {                                         \
        Syr2Her2ComplexKernel<C>(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);                                   \
    }                                                                                                                  \
    KEEL_BLAS2_HWY_COMMON(NAME, C)

KEEL_BLAS2_HWY_REAL(Float, keel::f32)
KEEL_BLAS2_HWY_REAL(Double, keel::f64)
KEEL_BLAS2_HWY_CPLX(ComplexFloat, keel::c32)
KEEL_BLAS2_HWY_CPLX(ComplexDouble, keel::c64)

#undef KEEL_BLAS2_HWY_COMMON
#undef KEEL_BLAS2_HWY_REAL
#undef KEEL_BLAS2_HWY_CPLX

} // namespace HWY_NAMESPACE
} // namespace keel::linalg

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::linalg {

#define KEEL_EXPORT_BLAS2_TYPE(NAME)                                                                                   \
    HWY_EXPORT(Gemv##NAME);                                                                                            \
    HWY_EXPORT(SymvHemv##NAME);                                                                                        \
    HWY_EXPORT(Trmv##NAME);                                                                                            \
    HWY_EXPORT(Trsv##NAME);                                                                                            \
    HWY_EXPORT(Ger##NAME);                                                                                             \
    HWY_EXPORT(SyrHer##NAME);                                                                                          \
    HWY_EXPORT(Syr2Her2##NAME);                                                                                        \
    HWY_EXPORT(Gbmv##NAME);                                                                                            \
    HWY_EXPORT(SbmvHbmv##NAME);                                                                                        \
    HWY_EXPORT(Tbmv##NAME);                                                                                            \
    HWY_EXPORT(Tbsv##NAME);                                                                                            \
    HWY_EXPORT(SpmvHpmv##NAME);                                                                                        \
    HWY_EXPORT(Tpmv##NAME);                                                                                            \
    HWY_EXPORT(Tpsv##NAME);                                                                                            \
    HWY_EXPORT(SprHpr##NAME);                                                                                          \
    HWY_EXPORT(Spr2Hpr2##NAME);

KEEL_EXPORT_BLAS2_TYPE(Float)
KEEL_EXPORT_BLAS2_TYPE(Double)
KEEL_EXPORT_BLAS2_TYPE(ComplexFloat)
KEEL_EXPORT_BLAS2_TYPE(ComplexDouble)

#undef KEEL_EXPORT_BLAS2_TYPE

namespace {

template <typename T>
inline void hwy_gemv(bool ta, bool ca, usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta,
                     T* y, isize incy) noexcept;
template <>
inline void hwy_gemv<f32>(bool ta, bool ca, usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* x,
                          isize incx, f32 beta, f32* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(GemvFloat)(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
template <>
inline void hwy_gemv<f64>(bool ta, bool ca, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x,
                          isize incx, f64 beta, f64* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(GemvDouble)(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
template <>
inline void hwy_gemv<c32>(bool ta, bool ca, usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* x,
                          isize incx, c32 beta, c32* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(GemvComplexFloat)(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
template <>
inline void hwy_gemv<c64>(bool ta, bool ca, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x,
                          isize incx, c64 beta, c64* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(GemvComplexDouble)(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

template <typename T>
inline void hwy_symv_hemv(MatrixUplo uplo, bool ih, bool cs, usize n, T alpha, const T* A, usize lda, const T* x,
                          isize incx, T beta, T* y, isize incy) noexcept;
template <>
inline void hwy_symv_hemv<f32>(MatrixUplo uplo, bool ih, bool cs, usize n, f32 alpha, const f32* A, usize lda,
                               const f32* x, isize incx, f32 beta, f32* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(SymvHemvFloat)(uplo, ih, cs, n, alpha, A, lda, x, incx, beta, y, incy);
}
template <>
inline void hwy_symv_hemv<f64>(MatrixUplo uplo, bool ih, bool cs, usize n, f64 alpha, const f64* A, usize lda,
                               const f64* x, isize incx, f64 beta, f64* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(SymvHemvDouble)(uplo, ih, cs, n, alpha, A, lda, x, incx, beta, y, incy);
}
template <>
inline void hwy_symv_hemv<c32>(MatrixUplo uplo, bool ih, bool cs, usize n, c32 alpha, const c32* A, usize lda,
                               const c32* x, isize incx, c32 beta, c32* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(SymvHemvComplexFloat)(uplo, ih, cs, n, alpha, A, lda, x, incx, beta, y, incy);
}
template <>
inline void hwy_symv_hemv<c64>(MatrixUplo uplo, bool ih, bool cs, usize n, c64 alpha, const c64* A, usize lda,
                               const c64* x, isize incx, c64 beta, c64* y, isize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(SymvHemvComplexDouble)(uplo, ih, cs, n, alpha, A, lda, x, incx, beta, y, incy);
}

template <typename T>
inline void hwy_ger(bool cx, bool cy, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,
                    usize lda) noexcept;
template <>
inline void hwy_ger<f32>(bool cx, bool cy, usize m, usize n, f32 alpha, const f32* x, isize incx, const f32* y,
                         isize incy, f32* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(GerFloat)(cx, cy, m, n, alpha, x, incx, y, incy, A, lda);
}
template <>
inline void hwy_ger<f64>(bool cx, bool cy, usize m, usize n, f64 alpha, const f64* x, isize incx, const f64* y,
                         isize incy, f64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(GerDouble)(cx, cy, m, n, alpha, x, incx, y, incy, A, lda);
}
template <>
inline void hwy_ger<c32>(bool cx, bool cy, usize m, usize n, c32 alpha, const c32* x, isize incx, const c32* y,
                         isize incy, c32* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(GerComplexFloat)(cx, cy, m, n, alpha, x, incx, y, incy, A, lda);
}
template <>
inline void hwy_ger<c64>(bool cx, bool cy, usize m, usize n, c64 alpha, const c64* x, isize incx, const c64* y,
                         isize incy, c64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(GerComplexDouble)(cx, cy, m, n, alpha, x, incx, y, incy, A, lda);
}

template <typename T>
inline void hwy_syr_her(MatrixUplo uplo, bool ih, bool cx, usize n, T alpha, const T* x, isize incx, T* A,
                        usize lda) noexcept;
template <>
inline void hwy_syr_her<f32>(MatrixUplo uplo, bool ih, bool cx, usize n, f32 alpha, const f32* x, isize incx, f32* A,
                             usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(SyrHerFloat)(uplo, ih, cx, n, alpha, x, incx, A, lda);
}
template <>
inline void hwy_syr_her<f64>(MatrixUplo uplo, bool ih, bool cx, usize n, f64 alpha, const f64* x, isize incx, f64* A,
                             usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(SyrHerDouble)(uplo, ih, cx, n, alpha, x, incx, A, lda);
}
template <>
inline void hwy_syr_her<c32>(MatrixUplo uplo, bool ih, bool cx, usize n, c32 alpha, const c32* x, isize incx, c32* A,
                             usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(SyrHerComplexFloat)(uplo, ih, cx, n, alpha, x, incx, A, lda);
}
template <>
inline void hwy_syr_her<c64>(MatrixUplo uplo, bool ih, bool cx, usize n, c64 alpha, const c64* x, isize incx, c64* A,
                             usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(SyrHerComplexDouble)(uplo, ih, cx, n, alpha, x, incx, A, lda);
}

template <typename T>
inline void hwy_syr2_her2(MatrixUplo uplo, bool ih, bool cxy, usize n, T alpha, const T* x, isize incx, const T* y,
                          isize incy, T* A, usize lda) noexcept;
template <>
inline void hwy_syr2_her2<f32>(MatrixUplo uplo, bool ih, bool cxy, usize n, f32 alpha, const f32* x, isize incx,
                               const f32* y, isize incy, f32* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2Float)(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);
}
template <>
inline void hwy_syr2_her2<f64>(MatrixUplo uplo, bool ih, bool cxy, usize n, f64 alpha, const f64* x, isize incx,
                               const f64* y, isize incy, f64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2Double)(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);
}
template <>
inline void hwy_syr2_her2<c32>(MatrixUplo uplo, bool ih, bool cxy, usize n, c32 alpha, const c32* x, isize incx,
                               const c32* y, isize incy, c32* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2ComplexFloat)(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);
}
template <>
inline void hwy_syr2_her2<c64>(MatrixUplo uplo, bool ih, bool cxy, usize n, c64 alpha, const c64* x, isize incx,
                               const c64* y, isize incy, c64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2ComplexDouble)(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);
}

template <typename T>
inline const T* gather_host_vec(const T* src, usize n, isize inc, bool do_conj, ArenaTemp& scratch) noexcept {
    if (n == 0 || (inc == 1 && !do_conj)) return src;
    T* dst = scratch.alloc_slice<T>(n, 64).data();
    const isize off = blas2_detail::start_offset(n, inc);
    for (usize i = 0; i < n; ++i) {
        dst[i] = blas2_detail::conj_if(src[off + as<isize>(i) * inc], do_conj);
    }
    return dst;
}

template <typename T>
void gemv_mt(bool ta, bool ca, usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,
             isize incy) noexcept {
    const usize bytes = linalg_detail::saturating_mul(m, linalg_detail::saturating_mul(n, sizeof(T)));
    const usize out_dim = ta ? n : m;
    const usize min_out = ta ? 64 : 128;
    const u32 raw_max_t = (out_dim >= 32) ? as<u32>(out_dim / 16) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{8});
    const u32 nt = (alpha != T(0) && m > 0 && n > 0 && incy > 0 && out_dim >= min_out && bytes >= 768 * 1024)
                       ? linalg_detail::effective_threads(bytes, 393216, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_gemv(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const usize xlen = ta ? m : n;
    const T* xp = gather_host_vec(x, xlen, incx, false, scratch);
    const usize s_align = (!ta || sizeof(T) == 4) ? 16 : 8;

    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0;
        usize end = 0;
        linalg_detail::split_aligned_range(out_dim, tid, actual_nt, s_align, beg, end);
        if (beg >= end) return;
        const usize cnt = end - beg;
        if (!ta) {
            hwy_gemv(false, ca, cnt, n, alpha, A + beg, lda, xp, 1, beta, y + as<isize>(beg) * incy, incy);
        } else {
            hwy_gemv(true, ca, m, cnt, alpha, A + beg * lda, lda, xp, 1, beta, y + as<isize>(beg) * incy, incy);
        }
    });
}

template <typename T>
void symv_hemv_mt(MatrixUplo uplo, bool ih, bool cs, usize n, T alpha, const T* A, usize lda, const T* x, isize incx,
                  T beta, T* y, isize incy) noexcept {
    const usize bytes = linalg_detail::saturating_mul(n, linalg_detail::saturating_mul(n, sizeof(T)));
    const u32 raw_max_t = (n >= 64) ? as<u32>(n / 32) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{8});
    const u32 nt = (alpha != T(0) && n >= 512 && incy > 0 && bytes >= 1536 * 1024)
                       ? linalg_detail::effective_threads(bytes / 2, 393216, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_symv_hemv(uplo, ih, cs, n, alpha, A, lda, x, incx, beta, y, incy);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = gather_host_vec(x, n, incx, false, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool conj_lo = ih && cs;
    const bool conj_tr = ih && !cs;

    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize i0 = 0;
        usize i1 = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, 16, i0, i1);
        if (i0 >= i1) return;
        const usize nb = i1 - i0;
        T* y_strip = y + as<isize>(i0) * incy;

        hwy_symv_hemv(uplo, ih, cs, nb, alpha, A + i0 + i0 * lda, lda, xp + i0, 1, beta, y_strip, incy);

        if (i0 > 0) {
            if (is_upper) {
                hwy_gemv(true, conj_tr, i0, nb, alpha, A + i0 * lda, lda, xp, 1, T(1), y_strip, incy);
            } else {
                hwy_gemv(false, conj_lo, nb, i0, alpha, A + i0, lda, xp, 1, T(1), y_strip, incy);
            }
        }
        if (i1 < n) {
            const usize rem = n - i1;
            if (is_upper) {
                hwy_gemv(false, conj_lo, nb, rem, alpha, A + i0 + i1 * lda, lda, xp + i1, 1, T(1), y_strip, incy);
            } else {
                hwy_gemv(true, conj_tr, rem, nb, alpha, A + i1 + i0 * lda, lda, xp + i1, 1, T(1), y_strip, incy);
            }
        }
    });
}

template <typename T>
void ger_mt(bool cx, bool cy, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,
            usize lda) noexcept {
    const usize bytes = linalg_detail::saturating_mul(m, linalg_detail::saturating_mul(n, sizeof(T)));
    const u32 raw_max_t = (n >= 16) ? as<u32>(n / 8) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{6});
    const u32 nt = (alpha != T(0) && m >= 256 && n >= 256 && bytes >= 1536 * 1024)
                       ? linalg_detail::effective_threads(bytes, 786432, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_ger(cx, cy, m, n, alpha, x, incx, y, incy, A, lda);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = gather_host_vec(x, m, incx, cx, scratch);
    const T* yp = gather_host_vec(y, n, incy, cy, scratch);

    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize j0 = 0;
        usize j1 = 0;
        linalg_detail::split_range(n, tid, actual_nt, j0, j1);
        if (j0 < j1) {
            hwy_ger(false, false, m, j1 - j0, alpha, xp, 1, yp + j0, 1, A + j0 * lda, lda);
        }
    });
}

template <typename T>
void syr_her_mt(MatrixUplo uplo, bool ih, bool cx, usize n, T alpha, const T* x, isize incx, T* A,
                usize lda) noexcept {
    const usize bytes = linalg_detail::saturating_mul(n, linalg_detail::saturating_mul(n, sizeof(T))) / 2;
    const u32 raw_max_t = (n >= 32) ? as<u32>(n / 16) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{6});
    const u32 nt = (alpha != T(0) && n >= 512 && bytes >= 1024 * 1024)
                       ? linalg_detail::effective_threads(bytes, 524288, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_syr_her(uplo, ih, cx, n, alpha, x, incx, A, lda);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = gather_host_vec(x, n, incx, cx, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    constexpr usize kBlk = 64;
    const usize n_blks = (n + kBlk - 1) / kBlk;
    keel::Atomic<usize> next_blk{0};

    linalg_detail::parallel_team(nt, [&](u32, u32, linalg_detail::TeamBarrier&) noexcept {
        for (;;) {
            const usize b = next_blk.fetch_add(1, keel::MemoryOrder::Relaxed);
            if (b >= n_blks) break;
            const usize j0 = b * kBlk;
            const usize nb = (j0 + kBlk <= n) ? kBlk : (n - j0);
            const usize j1 = j0 + nb;
            hwy_syr_her(uplo, ih, false, nb, alpha, xp + j0, 1, A + j0 + j0 * lda, lda);
            if (is_upper && j0 > 0) {
                hwy_ger(false, ih, j0, nb, alpha, xp, 1, xp + j0, 1, A + j0 * lda, lda);
            } else if (!is_upper && j1 < n) {
                hwy_ger(false, ih, n - j1, nb, alpha, xp + j1, 1, xp + j0, 1, A + j1 + j0 * lda, lda);
            }
        }
    });
}

template <typename T>
void syr2_her2_mt(MatrixUplo uplo, bool ih, bool cxy, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,
                 T* A, usize lda) noexcept {
    const usize bytes = linalg_detail::saturating_mul(n, linalg_detail::saturating_mul(n, sizeof(T)));
    const u32 raw_max_t = (n >= 32) ? as<u32>(n / 16) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{6});
    const u32 nt = (alpha != T(0) && n >= 512 && bytes >= 2 * 1024 * 1024)
                       ? linalg_detail::effective_threads(bytes, 1048576, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_syr2_her2(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = gather_host_vec(x, n, incx, cxy, scratch);
    const T* yp = gather_host_vec(y, n, incy, cxy, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const T alpha_c = (ComplexScalar<T> && ih) ? blas2_detail::conj_if(alpha, true) : alpha;
    constexpr usize kBlk = 64;
    const usize n_blks = (n + kBlk - 1) / kBlk;
    keel::Atomic<usize> next_blk{0};

    linalg_detail::parallel_team(nt, [&](u32, u32, linalg_detail::TeamBarrier&) noexcept {
        for (;;) {
            const usize b = next_blk.fetch_add(1, keel::MemoryOrder::Relaxed);
            if (b >= n_blks) break;
            const usize j0 = b * kBlk;
            const usize nb = (j0 + kBlk <= n) ? kBlk : (n - j0);
            const usize j1 = j0 + nb;
            hwy_syr2_her2(uplo, ih, false, nb, alpha, xp + j0, 1, yp + j0, 1, A + j0 + j0 * lda, lda);
            const usize row_off = is_upper ? 0 : j1;
            const usize row_len = is_upper ? j0 : (n - j1);
            if (row_len > 0) {
                for (usize jj = 0; jj < nb; ++jj) {
                    const T y_c = blas2_detail::conj_if(yp[j0 + jj], ih);
                    const T x_c = blas2_detail::conj_if(xp[j0 + jj], ih);
                    T* col = A + row_off + (j0 + jj) * lda;
                    axpy(row_len, alpha * y_c, xp + row_off, 1, col, 1);
                    axpy(row_len, alpha_c * x_c, yp + row_off, 1, col, 1);
                }
            }
        }
    });
}

} // namespace

#define KEEL_DEFINE_BLAS2_PUBLIC(T, R, NAME)                                                                           \
    void gemv(usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,                  \
              isize incy) noexcept {                                                                                   \
        gemv_mt(false, false, m, n, alpha, A, lda, x, incx, beta, y, incy);                                            \
    }                                                                                                                  \
    void gemv(MatrixTranspose trans, usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, \
              T* y, isize incy) noexcept {                                                                             \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        gemv_mt(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);                                                  \
    }                                                                                                                  \
    void gemv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, T alpha, const T* A, usize lda,            \
              const T* x, isize incx, T beta, T* y, isize incy) noexcept {                                             \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        const usize rm = (layout == MatrixLayout::ColMajor) ? m : n;                                                   \
        const usize rn = (layout == MatrixLayout::ColMajor) ? n : m;                                                   \
        gemv_mt(ta, ca, rm, rn, alpha, A, lda, x, incx, beta, y, incy);                                                \
    }                                                                                                                  \
    void symv(MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,          \
              isize incy) noexcept {                                                                                   \
        symv_hemv_mt(uplo, false, false, n, alpha, A, lda, x, incx, beta, y, incy);                                    \
    }                                                                                                                  \
    void symv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx,   \
              T beta, T* y, isize incy) noexcept {                                                                     \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        symv_hemv_mt(eu, false, false, n, alpha, A, lda, x, incx, beta, y, incy);                                      \
    }                                                                                                                  \
    void hemv(MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,          \
              isize incy) noexcept {                                                                                   \
        symv_hemv_mt(uplo, ComplexScalar<T>, false, n, alpha, A, lda, x, incx, beta, y, incy);                         \
    }                                                                                                                  \
    void hemv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx,   \
              T beta, T* y, isize incy) noexcept {                                                                     \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        symv_hemv_mt(eu, ComplexScalar<T>, rm, n, alpha, A, lda, x, incx, beta, y, incy);                              \
    }                                                                                                                  \
    void trmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A, usize lda, T* x,           \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Trmv##NAME)(uplo, ta, ca, diag, n, A, lda, x, incx);                                      \
    }                                                                                                                  \
    void trmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A,       \
              usize lda, T* x, isize incx) noexcept {                                                                  \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Trmv##NAME)(eu, ta, ca, diag, n, A, lda, x, incx);                                        \
    }                                                                                                                  \
    void trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A, usize lda, T* x,           \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Trsv##NAME)(uplo, ta, ca, diag, n, A, lda, x, incx);                                      \
    }                                                                                                                  \
    void trsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A,       \
              usize lda, T* x, isize incx) noexcept {                                                                  \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Trsv##NAME)(eu, ta, ca, diag, n, A, lda, x, incx);                                        \
    }                                                                                                                  \
    void ger(usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A, usize lda) noexcept {    \
        ger_mt(false, false, m, n, alpha, x, incx, y, incy, A, lda);                                                   \
    }                                                                                                                  \
    void ger(MatrixLayout layout, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,     \
             usize lda) noexcept {                                                                                     \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            ger_mt(false, false, m, n, alpha, x, incx, y, incy, A, lda);                                               \
        } else {                                                                                                       \
            ger_mt(false, false, n, m, alpha, y, incy, x, incx, A, lda);                                               \
        }                                                                                                              \
    }                                                                                                                  \
    void geru(usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A, usize lda) noexcept {   \
        ger(m, n, alpha, x, incx, y, incy, A, lda);                                                                    \
    }                                                                                                                  \
    void geru(MatrixLayout layout, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,    \
              usize lda) noexcept {                                                                                    \
        ger(layout, m, n, alpha, x, incx, y, incy, A, lda);                                                            \
    }                                                                                                                  \
    void gerc(usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A, usize lda) noexcept {   \
        ger_mt(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, A, lda);                                        \
    }                                                                                                                  \
    void gerc(MatrixLayout layout, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,    \
              usize lda) noexcept {                                                                                    \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            ger_mt(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, A, lda);                                    \
        } else {                                                                                                       \
            ger_mt(ComplexScalar<T>, false, n, m, alpha, y, incy, x, incx, A, lda);                                    \
        }                                                                                                              \
    }                                                                                                                  \
    void syr(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* A, usize lda) noexcept {                    \
        syr_her_mt(uplo, false, false, n, alpha, x, incx, A, lda);                                                     \
    }                                                                                                                  \
    void syr(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* A, usize lda) noexcept { \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        syr_her_mt(eu, false, false, n, alpha, x, incx, A, lda);                                                       \
    }                                                                                                                  \
    void her(MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* A, usize lda) noexcept {                    \
        syr_her_mt(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, A, lda);                                       \
    }                                                                                                                  \
    void her(MatrixLayout layout, MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* A, usize lda) noexcept { \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        syr_her_mt(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, A, lda);                                            \
    }                                                                                                                  \
    void syr2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,                 \
              usize lda) noexcept {                                                                                    \
        syr2_her2_mt(uplo, false, false, n, alpha, x, incx, y, incy, A, lda);                                          \
    }                                                                                                                  \
    void syr2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* A, usize lda) noexcept {                                                                              \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        syr2_her2_mt(eu, false, false, n, alpha, x, incx, y, incy, A, lda);                                            \
    }                                                                                                                  \
    void her2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,                 \
              usize lda) noexcept {                                                                                    \
        syr2_her2_mt(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, A, lda);                               \
    }                                                                                                                  \
    void her2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* A, usize lda) noexcept {                                                                              \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        syr2_her2_mt(eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), x, incx, y,    \
                     incy, A, lda);                                                                                    \
    }                                                                                                                  \
    void gbmv(MatrixTranspose trans, usize m, usize n, usize kl, usize ku, T alpha, const T* A, usize lda, const T* x, \
              isize incx, T beta, T* y, isize incy) noexcept {                                                         \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Gbmv##NAME)(ta, ca, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);                 \
    }                                                                                                                  \
    void gbmv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, usize kl, usize ku, T alpha, const T* A,   \
              usize lda, const T* x, isize incx, T beta, T* y, isize incy) noexcept {                                  \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Gbmv##NAME)(ta, ca, rm ? n : m, rm ? m : n, rm ? ku : kl, rm ? kl : ku, alpha, A, lda, x, \
                                         incx, beta, y, incy);                                                         \
    }                                                                                                                  \
    void sbmv(MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y, \
              isize incy) noexcept {                                                                                   \
        HWY_DYNAMIC_DISPATCH(SbmvHbmv##NAME)(uplo, false, false, n, k, alpha, A, lda, x, incx, beta, y, incy);         \
    }                                                                                                                  \
    void sbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x,      \
              isize incx, T beta, T* y, isize incy) noexcept {                                                         \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        HWY_DYNAMIC_DISPATCH(SbmvHbmv##NAME)(eu, false, false, n, k, alpha, A, lda, x, incx, beta, y, incy);           \
    }                                                                                                                  \
    void hbmv(MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y, \
              isize incy) noexcept {                                                                                   \
        HWY_DYNAMIC_DISPATCH(SbmvHbmv##NAME)(uplo, ComplexScalar<T>, false, n, k, alpha, A, lda, x, incx, beta, y,     \
                                             incy);                                                                    \
    }                                                                                                                  \
    void hbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x,      \
              isize incx, T beta, T* y, isize incy) noexcept {                                                         \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        HWY_DYNAMIC_DISPATCH(SbmvHbmv##NAME)(eu, ComplexScalar<T>, rm, n, k, alpha, A, lda, x, incx, beta, y, incy);   \
    }                                                                                                                  \
    void tbmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* A, usize lda, T* x,  \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Tbmv##NAME)(uplo, ta, ca, diag, n, k, A, lda, x, incx);                                   \
    }                                                                                                                  \
    void tbmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k,          \
              const T* A, usize lda, T* x, isize incx) noexcept {                                                      \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Tbmv##NAME)(eu, ta, ca, diag, n, k, A, lda, x, incx);                                     \
    }                                                                                                                  \
    void tbsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* A, usize lda, T* x,  \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Tbsv##NAME)(uplo, ta, ca, diag, n, k, A, lda, x, incx);                                   \
    }                                                                                                                  \
    void tbsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k,          \
              const T* A, usize lda, T* x, isize incx) noexcept {                                                      \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Tbsv##NAME)(eu, ta, ca, diag, n, k, A, lda, x, incx);                                     \
    }                                                                                                                  \
    void spmv(MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta, T* y,                    \
              isize incy) noexcept {                                                                                   \
        HWY_DYNAMIC_DISPATCH(SpmvHpmv##NAME)(uplo, false, false, n, alpha, Ap, x, incx, beta, y, incy);                \
    }                                                                                                                  \
    void spmv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta,     \
              T* y, isize incy) noexcept {                                                                             \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        HWY_DYNAMIC_DISPATCH(SpmvHpmv##NAME)(eu, false, false, n, alpha, Ap, x, incx, beta, y, incy);                  \
    }                                                                                                                  \
    void hpmv(MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta, T* y,                    \
              isize incy) noexcept {                                                                                   \
        HWY_DYNAMIC_DISPATCH(SpmvHpmv##NAME)(uplo, ComplexScalar<T>, false, n, alpha, Ap, x, incx, beta, y, incy);     \
    }                                                                                                                  \
    void hpmv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta,     \
              T* y, isize incy) noexcept {                                                                             \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        HWY_DYNAMIC_DISPATCH(SpmvHpmv##NAME)(eu, ComplexScalar<T>, rm, n, alpha, Ap, x, incx, beta, y, incy);          \
    }                                                                                                                  \
    void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap, T* x,                     \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Tpmv##NAME)(uplo, ta, ca, diag, n, Ap, x, incx);                                          \
    }                                                                                                                  \
    void tpmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap,      \
              T* x, isize incx) noexcept {                                                                             \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Tpmv##NAME)(eu, ta, ca, diag, n, Ap, x, incx);                                            \
    }                                                                                                                  \
    void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap, T* x,                     \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        HWY_DYNAMIC_DISPATCH(Tpsv##NAME)(uplo, ta, ca, diag, n, Ap, x, incx);                                          \
    }                                                                                                                  \
    void tpsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap,      \
              T* x, isize incx) noexcept {                                                                             \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        HWY_DYNAMIC_DISPATCH(Tpsv##NAME)(eu, ta, ca, diag, n, Ap, x, incx);                                            \
    }                                                                                                                  \
    void spr(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* Ap) noexcept {                              \
        HWY_DYNAMIC_DISPATCH(SprHpr##NAME)(uplo, false, false, n, alpha, x, incx, Ap);                                 \
    }                                                                                                                  \
    void spr(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* Ap) noexcept {         \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        HWY_DYNAMIC_DISPATCH(SprHpr##NAME)(eu, false, false, n, alpha, x, incx, Ap);                                   \
    }                                                                                                                  \
    void hpr(MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* Ap) noexcept {                              \
        HWY_DYNAMIC_DISPATCH(SprHpr##NAME)(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, Ap);                   \
    }                                                                                                                  \
    void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* Ap) noexcept {         \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        HWY_DYNAMIC_DISPATCH(SprHpr##NAME)(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, Ap);                        \
    }                                                                                                                  \
    void spr2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* Ap) noexcept {     \
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2##NAME)(uplo, false, false, n, alpha, x, incx, y, incy, Ap);                      \
    }                                                                                                                  \
    void spr2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* Ap) noexcept {                                                                                        \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2##NAME)(eu, false, false, n, alpha, x, incx, y, incy, Ap);                        \
    }                                                                                                                  \
    void hpr2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* Ap) noexcept {     \
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2##NAME)(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, Ap);           \
    }                                                                                                                  \
    void hpr2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* Ap) noexcept {                                                                                        \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2##NAME)(eu, ComplexScalar<T>, rm, n,                                              \
                                             blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), x, incx, y, incy,   \
                                             Ap);                                                                      \
    }

KEEL_DEFINE_BLAS2_PUBLIC(f32, f32, Float)
KEEL_DEFINE_BLAS2_PUBLIC(f64, f64, Double)
KEEL_DEFINE_BLAS2_PUBLIC(c32, f32, ComplexFloat)
KEEL_DEFINE_BLAS2_PUBLIC(c64, f64, ComplexDouble)

#undef KEEL_DEFINE_BLAS2_PUBLIC

} // namespace keel::linalg

#endif // HWY_ONCE
