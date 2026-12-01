#include "blas2_layout_inl.h"
#include "keel/arena.h"
#include "keel/linalg/blas1.h"
#include "keel/linalg/blas2.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "blas2_highway.cpp"
#include <hwy/foreach_target.h>

#include <hwy/cache_control.h>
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
    const auto alt_sign = hn::OddEven(hn::Set(d, R(-1)), hn::Set(d, R(1)));
    const R re = conj_a ? hn::ReduceSum(d, u) : hn::ReduceSum(d, hn::Mul(u, alt_sign));
    const R im = conj_a ? hn::ReduceSum(d, hn::Mul(v, alt_sign)) : hn::ReduceSum(d, v);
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
    if (N >= 2 && cplx_lanes >= 1) {
        const auto var = conj_a ? hn::OddEven(hn::Set(d, -alpha.real()), hn::Set(d, alpha.real()))
                                : hn::Set(d, alpha.real());
        const auto vai = conj_a ? hn::Set(d, alpha.imag())
                                : hn::OddEven(hn::Set(d, alpha.imag()), hn::Set(d, -alpha.imag()));
        const R* a_r = reinterpret_cast<const R*>(a);
        R* y_r = reinterpret_cast<R*>(y);
        for (; i + 2 * cplx_lanes <= n; i += 2 * cplx_lanes) {
            const auto va0 = hn::LoadU(d, a_r + 2 * i);
            const auto va1 = hn::LoadU(d, a_r + 2 * i + N);
            const auto vy0 = hn::LoadU(d, y_r + 2 * i);
            const auto vy1 = hn::LoadU(d, y_r + 2 * i + N);
            const auto p0 = hn::MulAdd(hn::Reverse2(d, va0), vai, hn::MulAdd(va0, var, vy0));
            const auto p1 = hn::MulAdd(hn::Reverse2(d, va1), vai, hn::MulAdd(va1, var, vy1));
            hn::StoreU(p0, d, y_r + 2 * i);
            hn::StoreU(p1, d, y_r + 2 * i + N);
        }
        for (; i + cplx_lanes <= n; i += cplx_lanes) {
            const auto va = hn::LoadU(d, a_r + 2 * i);
            const auto vy = hn::LoadU(d, y_r + 2 * i);
            const auto prod = hn::MulAdd(hn::Reverse2(d, va), vai, hn::MulAdd(va, var, vy));
            hn::StoreU(prod, d, y_r + 2 * i);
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
                           keel::isize incx, R beta, R* y, keel::isize incy) noexcept;

template <RealScalar R>
HWY_NOINLINE void GemvNoTransRealStridedHelper(keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda,
                                               const R* x, keel::isize incx, R beta, R* y,
                                               keel::isize incy) noexcept {
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    R* y_buf = scratch.alloc_slice<R>(m, 64).data();
    GemvNoTransRealKernel<R>(m, n, alpha, A, lda, x, incx, R(0), y_buf, 1);
    const keel::isize y_off = blas2_detail::start_offset(m, incy);
    if (beta == R(0)) {
        for (keel::usize i = 0; i < m; ++i) y[y_off + keel::as<keel::isize>(i) * incy] = y_buf[i];
    } else if (beta == R(1)) {
        for (keel::usize i = 0; i < m; ++i) y[y_off + keel::as<keel::isize>(i) * incy] += y_buf[i];
    } else {
        for (keel::usize i = 0; i < m; ++i) {
            R& dst = y[y_off + keel::as<keel::isize>(i) * incy];
            dst = beta * dst + y_buf[i];
        }
    }
}

template <RealScalar R>
void GemvNoTransRealKernel(keel::usize m, keel::usize n, R alpha, const R* A, keel::usize lda, const R* x,
                           keel::isize incx, R beta, R* y, keel::isize incy) noexcept {
    if (m == 0) return;
    if (alpha == R(0) || n == 0) {
        blas2_detail::scale_vec(m, beta, y, incy);
        return;
    }
    const bool no_alias =
        (reinterpret_cast<keel::usize>(y + m) <= reinterpret_cast<keel::usize>(A)) ||
        (reinterpret_cast<keel::usize>(A + (n - 1) * lda + m) <= reinterpret_cast<keel::usize>(y));
    if (incy != 1 || !no_alias) {
        GemvNoTransRealStridedHelper(m, n, alpha, A, lda, x, incx, beta, y, incy);
        return;
    }

    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize x_off_len = blas2_detail::start_offset(n, incx);
    auto x_at = [&](keel::usize j) HWY_ATTR -> R { return alpha * x[x_off_len + keel::as<keel::isize>(j) * incx]; };

    constexpr keel::usize kStrip = (sizeof(R) == 4) ? 2048 : 1024;
    const bool stride_4k_alias =
        (sizeof(R) == 8) && (lda >= 1024) && (((lda * sizeof(R)) & keel::usize{4095}) == 0);
    const bool beta_zero = (beta == R(0));
    const bool beta_one = (beta == R(1));

    for (keel::usize i0 = 0; i0 < m; i0 += kStrip) {
        const keel::usize cur_m = keel::min(kStrip, m - i0);
        R* HWY_RESTRICT yp = y + i0;

        bool first_col_zero = false;
        if (beta_zero) {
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
        if (!stride_4k_alias) {
            for (; j + 8 <= n; j += 8) {
                const R s0 = x_at(j + 0), s1 = x_at(j + 1), s2 = x_at(j + 2), s3 = x_at(j + 3);
                const R s4 = x_at(j + 4), s5 = x_at(j + 5), s6 = x_at(j + 6), s7 = x_at(j + 7);
                const auto vx0 = hn::Set(d, s0), vx1 = hn::Set(d, s1), vx2 = hn::Set(d, s2), vx3 = hn::Set(d, s3);
                const auto vx4 = hn::Set(d, s4), vx5 = hn::Set(d, s5), vx6 = hn::Set(d, s6), vx7 = hn::Set(d, s7);
                const R* HWY_RESTRICT a0 = A + i0 + (j + 0) * lda;
                const R* HWY_RESTRICT a1 = A + i0 + (j + 1) * lda;
                const R* HWY_RESTRICT a2 = A + i0 + (j + 2) * lda;
                const R* HWY_RESTRICT a3 = A + i0 + (j + 3) * lda;
                const R* HWY_RESTRICT a4 = A + i0 + (j + 4) * lda;
                const R* HWY_RESTRICT a5 = A + i0 + (j + 5) * lda;
                const R* HWY_RESTRICT a6 = A + i0 + (j + 6) * lda;
                const R* HWY_RESTRICT a7 = A + i0 + (j + 7) * lda;

                keel::usize i = 0;
                if (first_col_zero) {
                    for (; i + 2 * N <= cur_m; i += 2 * N) {
                        auto y0 = hn::Mul(hn::LoadU(d, a0 + i), vx0);
                        auto y1 = hn::Mul(hn::LoadU(d, a0 + i + N), vx0);
                        auto y0_b = hn::Mul(hn::LoadU(d, a4 + i), vx4);
                        auto y1_b = hn::Mul(hn::LoadU(d, a4 + i + N), vx4);
                        y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                        y0_b = hn::MulAdd(hn::LoadU(d, a5 + i), vx5, y0_b);
                        y1_b = hn::MulAdd(hn::LoadU(d, a5 + i + N), vx5, y1_b);
                        y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                        y0_b = hn::MulAdd(hn::LoadU(d, a6 + i), vx6, y0_b);
                        y1_b = hn::MulAdd(hn::LoadU(d, a6 + i + N), vx6, y1_b);
                        y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                        y0_b = hn::MulAdd(hn::LoadU(d, a7 + i), vx7, y0_b);
                        y1_b = hn::MulAdd(hn::LoadU(d, a7 + i + N), vx7, y1_b);
                        hn::StoreU(hn::Add(y0, y0_b), d, yp + i);
                        hn::StoreU(hn::Add(y1, y1_b), d, yp + i + N);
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
                        auto y0_b = hn::Mul(hn::LoadU(d, a4 + i), vx4);
                        auto y1_b = hn::Mul(hn::LoadU(d, a4 + i + N), vx4);
                        y0 = hn::MulAdd(hn::LoadU(d, a0 + i), vx0, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a0 + i + N), vx0, y1);
                        y0_b = hn::MulAdd(hn::LoadU(d, a5 + i), vx5, y0_b);
                        y1_b = hn::MulAdd(hn::LoadU(d, a5 + i + N), vx5, y1_b);
                        y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                        y0_b = hn::MulAdd(hn::LoadU(d, a6 + i), vx6, y0_b);
                        y1_b = hn::MulAdd(hn::LoadU(d, a6 + i + N), vx6, y1_b);
                        y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                        y0_b = hn::MulAdd(hn::LoadU(d, a7 + i), vx7, y0_b);
                        y1_b = hn::MulAdd(hn::LoadU(d, a7 + i + N), vx7, y1_b);
                        y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                        y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                        hn::StoreU(hn::Add(y0, y0_b), d, yp + i);
                        hn::StoreU(hn::Add(y1, y1_b), d, yp + i + N);
                    }
                    for (; i < cur_m; ++i) {
                        yp[i] += ((a0[i] * s0 + a1[i] * s1) + (a2[i] * s2 + a3[i] * s3)) +
                                 ((a4[i] * s4 + a5[i] * s5) + (a6[i] * s6 + a7[i] * s7));
                    }
                }
            }
        }

        for (; j + 4 <= n; j += 4) {
            const R s0 = x_at(j + 0), s1 = x_at(j + 1), s2 = x_at(j + 2), s3 = x_at(j + 3);
            const auto vx0 = hn::Set(d, s0), vx1 = hn::Set(d, s1), vx2 = hn::Set(d, s2), vx3 = hn::Set(d, s3);
            const R* HWY_RESTRICT a0 = A + i0 + (j + 0) * lda;
            const R* HWY_RESTRICT a1 = A + i0 + (j + 1) * lda;
            const R* HWY_RESTRICT a2 = A + i0 + (j + 2) * lda;
            const R* HWY_RESTRICT a3 = A + i0 + (j + 3) * lda;
            keel::usize i = 0;
            if (first_col_zero) {
                for (; i + 4 * N <= cur_m; i += 4 * N) {
                    auto y0 = hn::Mul(hn::LoadU(d, a0 + i), vx0);
                    auto y1 = hn::Mul(hn::LoadU(d, a0 + i + N), vx0);
                    auto y2 = hn::Mul(hn::LoadU(d, a0 + i + 2 * N), vx0);
                    auto y3 = hn::Mul(hn::LoadU(d, a0 + i + 3 * N), vx0);
                    y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a1 + i + 2 * N), vx1, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a1 + i + 3 * N), vx1, y3);
                    y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a2 + i + 2 * N), vx2, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a2 + i + 3 * N), vx2, y3);
                    y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a3 + i + 2 * N), vx3, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a3 + i + 3 * N), vx3, y3);
                    hn::StoreU(y0, d, yp + i);
                    hn::StoreU(y1, d, yp + i + N);
                    hn::StoreU(y2, d, yp + i + 2 * N);
                    hn::StoreU(y3, d, yp + i + 3 * N);
                }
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
                for (; i + 4 * N <= cur_m; i += 4 * N) {
                    auto y0 = hn::LoadU(d, yp + i);
                    auto y1 = hn::LoadU(d, yp + i + N);
                    auto y2 = hn::LoadU(d, yp + i + 2 * N);
                    auto y3 = hn::LoadU(d, yp + i + 3 * N);
                    y0 = hn::MulAdd(hn::LoadU(d, a0 + i), vx0, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a0 + i + N), vx0, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a0 + i + 2 * N), vx0, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a0 + i + 3 * N), vx0, y3);
                    y0 = hn::MulAdd(hn::LoadU(d, a1 + i), vx1, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a1 + i + N), vx1, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a1 + i + 2 * N), vx1, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a1 + i + 3 * N), vx1, y3);
                    y0 = hn::MulAdd(hn::LoadU(d, a2 + i), vx2, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a2 + i + N), vx2, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a2 + i + 2 * N), vx2, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a2 + i + 3 * N), vx2, y3);
                    y0 = hn::MulAdd(hn::LoadU(d, a3 + i), vx3, y0);
                    y1 = hn::MulAdd(hn::LoadU(d, a3 + i + N), vx3, y1);
                    y2 = hn::MulAdd(hn::LoadU(d, a3 + i + 2 * N), vx3, y2);
                    y3 = hn::MulAdd(hn::LoadU(d, a3 + i + 3 * N), vx3, y3);
                    hn::StoreU(y0, d, yp + i);
                    hn::StoreU(y1, d, yp + i + N);
                    hn::StoreU(y2, d, yp + i + 2 * N);
                    hn::StoreU(y3, d, yp + i + 3 * N);
                }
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
                              const C* x, keel::isize incx, C beta, C* y, keel::isize incy) noexcept;

template <ComplexScalar C>
HWY_NOINLINE void GemvNoTransComplexStridedHelper(bool conj_a, keel::usize m, keel::usize n, C alpha, const C* A,
                                                  keel::usize lda, const C* x, keel::isize incx, C beta, C* y,
                                                  keel::isize incy, bool simd_ok) noexcept {
    using R = RealOf<C>;
    const keel::isize y_off = blas2_detail::start_offset(m, incy);
    if (simd_ok) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        C* y_buf = scratch.alloc_slice<C>(m, 64).data();
        GemvNoTransComplexKernel<C>(conj_a, m, n, alpha, A, lda, x, incx, C(R(0), R(0)), y_buf, 1);
        if (beta == C(R(0), R(0))) {
            for (keel::usize i = 0; i < m; ++i) y[y_off + keel::as<keel::isize>(i) * incy] = y_buf[i];
        } else if (beta == C(R(1), R(0))) {
            for (keel::usize i = 0; i < m; ++i) y[y_off + keel::as<keel::isize>(i) * incy] += y_buf[i];
        } else {
            for (keel::usize i = 0; i < m; ++i) {
                C& dst = y[y_off + keel::as<keel::isize>(i) * incy];
                dst = beta * dst + y_buf[i];
            }
        }
        return;
    }
    const keel::isize x_off = blas2_detail::start_offset(n, incx);
    const bool beta_zero = (beta == C(R(0), R(0)));
    for (keel::usize c = 0; c < m; ++c) {
        C sum(R(0), R(0));
        for (keel::usize col = 0; col < n; ++col) {
            sum += blas2_detail::conj_if(A[c + col * lda], conj_a) * x[x_off + keel::as<keel::isize>(col) * incx];
        }
        const C sc = alpha * sum;
        C& dst = y[y_off + keel::as<keel::isize>(c) * incy];
        dst = beta_zero ? sc : (beta * dst + sc);
    }
}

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
    const bool simd_ok = (N >= 2 && cplx_lanes >= 1);
    const bool no_alias =
        (reinterpret_cast<keel::usize>(y + m) <= reinterpret_cast<keel::usize>(A)) ||
        (reinterpret_cast<keel::usize>(A + (n - 1) * lda + m) <= reinterpret_cast<keel::usize>(y));
    if (incy != 1 || !no_alias || !simd_ok) {
        GemvNoTransComplexStridedHelper(conj_a, m, n, alpha, A, lda, x, incx, beta, y, incy, simd_ok);
        return;
    }

    const keel::isize x_off = blas2_detail::start_offset(n, incx);
    auto w_at = [&](keel::usize j) HWY_ATTR -> C { return alpha * x[x_off + keel::as<keel::isize>(j) * incx]; };

    constexpr keel::usize kStrip = (sizeof(R) == 4) ? 2048 : 1024;
    const bool beta_zero = (beta == C(R(0), R(0)));
    const bool beta_one = (beta == C(R(1), R(0)));

    for (keel::usize i0 = 0; i0 < m; i0 += kStrip) {
        const keel::usize cur_m = keel::min(kStrip, m - i0);
        const keel::usize cur_r = 2 * cur_m;
        R* HWY_RESTRICT yp = reinterpret_cast<R*>(y + i0);
        C* HWY_RESTRICT yc = y + i0;

        bool first_col_zero = false;
        if (beta_zero) {
            first_col_zero = true;
        } else if (!beta_one) {
            const auto v_br = hn::Set(d, beta.real());
            const auto v_bi = hn::OddEven(hn::Set(d, beta.imag()), hn::Set(d, -beta.imag()));
            keel::usize s = 0;
            for (; s + N <= cur_r; s += N) {
                const auto yv = hn::LoadU(d, yp + s);
                hn::StoreU(hn::MulAdd(hn::Reverse2(d, yv), v_bi, hn::Mul(yv, v_br)), d, yp + s);
            }
            for (keel::usize c = s / 2; c < cur_m; ++c) {
                yc[c] *= beta;
            }
        }

        keel::usize j = 0;
        for (; j + 4 <= n; j += 4) {
            const C w0 = w_at(j + 0), w1 = w_at(j + 1), w2 = w_at(j + 2), w3 = w_at(j + 3);
            const auto r0 = hn::Set(d, w0.real()), im0 = hn::Set(d, w0.imag());
            const auto r1 = hn::Set(d, w1.real()), im1 = hn::Set(d, w1.imag());
            const auto r2 = hn::Set(d, w2.real()), im2 = hn::Set(d, w2.imag());
            const auto r3 = hn::Set(d, w3.real()), im3 = hn::Set(d, w3.imag());

            const R* HWY_RESTRICT a0 = reinterpret_cast<const R*>(A + i0 + (j + 0) * lda);
            const R* HWY_RESTRICT a1 = reinterpret_cast<const R*>(A + i0 + (j + 1) * lda);
            const R* HWY_RESTRICT a2 = reinterpret_cast<const R*>(A + i0 + (j + 2) * lda);
            const R* HWY_RESTRICT a3 = reinterpret_cast<const R*>(A + i0 + (j + 3) * lda);

            keel::usize s = 0;
            for (; s + 2 * N <= cur_r; s += 2 * N) {
                const auto p0_a = hn::LoadU(d, a0 + s);
                auto u0 = hn::Mul(p0_a, r0), v0 = hn::Mul(p0_a, im0);
                const auto p0_b = hn::LoadU(d, a0 + s + N);
                auto u1 = hn::Mul(p0_b, r0), v1 = hn::Mul(p0_b, im0);
                const auto p1_a = hn::LoadU(d, a1 + s);
                u0 = hn::MulAdd(p1_a, r1, u0);
                v0 = hn::MulAdd(p1_a, im1, v0);
                const auto p1_b = hn::LoadU(d, a1 + s + N);
                u1 = hn::MulAdd(p1_b, r1, u1);
                v1 = hn::MulAdd(p1_b, im1, v1);
                const auto p2_a = hn::LoadU(d, a2 + s);
                u0 = hn::MulAdd(p2_a, r2, u0);
                v0 = hn::MulAdd(p2_a, im2, v0);
                const auto p2_b = hn::LoadU(d, a2 + s + N);
                u1 = hn::MulAdd(p2_b, r2, u1);
                v1 = hn::MulAdd(p2_b, im2, v1);
                const auto p3_a = hn::LoadU(d, a3 + s);
                u0 = hn::MulAdd(p3_a, r3, u0);
                v0 = hn::MulAdd(p3_a, im3, v0);
                const auto p3_b = hn::LoadU(d, a3 + s + N);
                u1 = hn::MulAdd(p3_b, r3, u1);
                v1 = hn::MulAdd(p3_b, im3, v1);

                const auto vr0 = hn::Reverse2(d, v0);
                const auto vr1 = hn::Reverse2(d, v1);
                const auto ab0 = conj_a ? hn::OddEven(hn::Sub(vr0, u0), hn::Add(u0, vr0))
                                        : hn::OddEven(hn::Add(u0, vr0), hn::Sub(u0, vr0));
                const auto ab1 = conj_a ? hn::OddEven(hn::Sub(vr1, u1), hn::Add(u1, vr1))
                                        : hn::OddEven(hn::Add(u1, vr1), hn::Sub(u1, vr1));
                if (first_col_zero) {
                    hn::StoreU(ab0, d, yp + s);
                    hn::StoreU(ab1, d, yp + s + N);
                } else {
                    hn::StoreU(hn::Add(hn::LoadU(d, yp + s), ab0), d, yp + s);
                    hn::StoreU(hn::Add(hn::LoadU(d, yp + s + N), ab1), d, yp + s + N);
                }
            }
            if (s + N <= cur_r) {
                const auto p0 = hn::LoadU(d, a0 + s);
                auto u = hn::Mul(p0, r0), v = hn::Mul(p0, im0);
                const auto p1 = hn::LoadU(d, a1 + s);
                u = hn::MulAdd(p1, r1, u);
                v = hn::MulAdd(p1, im1, v);
                const auto p2 = hn::LoadU(d, a2 + s);
                u = hn::MulAdd(p2, r2, u);
                v = hn::MulAdd(p2, im2, v);
                const auto p3 = hn::LoadU(d, a3 + s);
                u = hn::MulAdd(p3, r3, u);
                v = hn::MulAdd(p3, im3, v);
                const auto vr = hn::Reverse2(d, v);
                const auto ab = conj_a ? hn::OddEven(hn::Sub(vr, u), hn::Add(u, vr))
                                       : hn::OddEven(hn::Add(u, vr), hn::Sub(u, vr));
                if (first_col_zero) {
                    hn::StoreU(ab, d, yp + s);
                } else {
                    hn::StoreU(hn::Add(hn::LoadU(d, yp + s), ab), d, yp + s);
                }
                s += N;
            }
            for (keel::usize c = s / 2; c < cur_m; ++c) {
                const C sum = blas2_detail::conj_if(A[i0 + c + (j + 0) * lda], conj_a) * w0 +
                              blas2_detail::conj_if(A[i0 + c + (j + 1) * lda], conj_a) * w1 +
                              blas2_detail::conj_if(A[i0 + c + (j + 2) * lda], conj_a) * w2 +
                              blas2_detail::conj_if(A[i0 + c + (j + 3) * lda], conj_a) * w3;
                if (first_col_zero) {
                    yc[c] = sum;
                } else {
                    yc[c] += sum;
                }
            }
            first_col_zero = false;
        }

        if (first_col_zero) {
            const auto vzero = hn::Zero(d);
            keel::usize s = 0;
            for (; s + N <= cur_r; s += N) hn::StoreU(vzero, d, yp + s);
            for (keel::usize c = s / 2; c < cur_m; ++c) yc[c] = C(R(0), R(0));
        }

        for (; j < n; ++j) {
            SimdAxpyComplex(cur_m, w_at(j), conj_a, A + i0 + j * lda, yc);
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
                   R* A, keel::usize lda) noexcept;

template <RealScalar R>
HWY_NOINLINE void GerRealStridedHelper(keel::usize m, keel::usize n, R alpha, const R* x, keel::isize incx, const R* y,
                                       keel::isize incy, R* A, keel::usize lda) noexcept {
    alignas(64) R x_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, m, incx, false, x_stack, scratch);
    GerRealKernel<R>(m, n, alpha, xp, 1, y, incy, A, lda);
}

template <RealScalar R>
void GerRealKernel(keel::usize m, keel::usize n, R alpha, const R* x, keel::isize incx, const R* y, keel::isize incy,
                   R* A, keel::usize lda) noexcept {
    if (m == 0 || n == 0 || alpha == R(0)) return;
    if (incx != 1) {
        GerRealStridedHelper(m, n, alpha, x, incx, y, incy, A, lda);
        return;
    }
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    auto y_at = [&](keel::usize j) HWY_ATTR -> R { return alpha * y[y_off + keel::as<keel::isize>(j) * incy]; };
    const bool cols_disjoint =
        (lda >= m) &&
        ((reinterpret_cast<keel::usize>(x + m) <= reinterpret_cast<keel::usize>(A)) ||
         (reinterpret_cast<keel::usize>(A + (n - 1) * lda + m) <= reinterpret_cast<keel::usize>(x)));

    // Use 4-column register reuse while A fits in L2 (< 256 KB); switch to 2-column
    // RFO-friendly streaming with 8 KB L1D x-strips when A is L3/DRAM-resident.
    if (m * n * sizeof(R) >= 262144) {
        constexpr keel::usize kStrip = (sizeof(R) == 4) ? 2048 : 1024;
        for (keel::usize i0 = 0; i0 < m; i0 += kStrip) {
            const keel::usize cur_m = keel::min(kStrip, m - i0);
            const R* xp = x + i0;
            keel::usize j = 0;
            for (; j + 2 <= n; j += 2) {
                const R sy0 = y_at(j + 0);
                const R sy1 = y_at(j + 1);
                const auto vy0 = hn::Set(d, sy0);
                const auto vy1 = hn::Set(d, sy1);
                R* a0 = A + i0 + (j + 0) * lda;
                R* a1 = A + i0 + (j + 1) * lda;
                keel::usize i = 0;
                if (cols_disjoint && cur_m >= 4 * N) {
                    keel::usize blocks = cur_m / (4 * N);
                    const R* HWY_RESTRICT xrp = xp;
                    R* HWY_RESTRICT c0 = a0;
                    R* HWY_RESTRICT c1 = a1;
                    i = blocks * 4 * N;
                    for (; blocks > 0; --blocks, xrp += 4 * N, c0 += 4 * N, c1 += 4 * N) {
                        hwy::Prefetch(c0 + 8 * N);
                        hwy::Prefetch(c1 + 8 * N);
                        const auto vx0 = hn::LoadU(d, xrp + 0 * N);
                        const auto vx1 = hn::LoadU(d, xrp + 1 * N);
                        const auto vx2 = hn::LoadU(d, xrp + 2 * N);
                        const auto vx3 = hn::LoadU(d, xrp + 3 * N);
                        const auto c0_0 = hn::LoadU(d, c0 + 0 * N);
                        const auto c0_1 = hn::LoadU(d, c0 + 1 * N);
                        const auto c0_2 = hn::LoadU(d, c0 + 2 * N);
                        const auto c0_3 = hn::LoadU(d, c0 + 3 * N);
                        const auto c1_0 = hn::LoadU(d, c1 + 0 * N);
                        const auto c1_1 = hn::LoadU(d, c1 + 1 * N);
                        const auto c1_2 = hn::LoadU(d, c1 + 2 * N);
                        const auto c1_3 = hn::LoadU(d, c1 + 3 * N);
                        hn::StoreU(hn::MulAdd(vx0, vy0, c0_0), d, c0 + 0 * N);
                        hn::StoreU(hn::MulAdd(vx1, vy0, c0_1), d, c0 + 1 * N);
                        hn::StoreU(hn::MulAdd(vx2, vy0, c0_2), d, c0 + 2 * N);
                        hn::StoreU(hn::MulAdd(vx3, vy0, c0_3), d, c0 + 3 * N);
                        hn::StoreU(hn::MulAdd(vx0, vy1, c1_0), d, c1 + 0 * N);
                        hn::StoreU(hn::MulAdd(vx1, vy1, c1_1), d, c1 + 1 * N);
                        hn::StoreU(hn::MulAdd(vx2, vy1, c1_2), d, c1 + 2 * N);
                        hn::StoreU(hn::MulAdd(vx3, vy1, c1_3), d, c1 + 3 * N);
                    }
                }
                for (; i + N <= cur_m; i += N) {
                    const auto vx = hn::LoadU(d, xp + i);
                    hn::StoreU(hn::MulAdd(vx, vy0, hn::LoadU(d, a0 + i)), d, a0 + i);
                    hn::StoreU(hn::MulAdd(vx, vy1, hn::LoadU(d, a1 + i)), d, a1 + i);
                }
                for (; i < cur_m; ++i) {
                    const R xi = xp[i];
                    a0[i] += xi * sy0;
                    a1[i] += xi * sy1;
                }
            }
            for (; j < n; ++j) SimdAxpyReal(cur_m, y_at(j), xp, A + i0 + j * lda);
        }
        return;
    }

    const R* xp = x;
    keel::usize j = 0;
    for (; j + 4 <= n; j += 4) {
        const R sy0 = y_at(j + 0), sy1 = y_at(j + 1), sy2 = y_at(j + 2), sy3 = y_at(j + 3);
        const auto vy0 = hn::Set(d, sy0), vy1 = hn::Set(d, sy1), vy2 = hn::Set(d, sy2), vy3 = hn::Set(d, sy3);
        R* a0 = A + (j + 0) * lda;
        R* a1 = A + (j + 1) * lda;
        R* a2 = A + (j + 2) * lda;
        R* a3 = A + (j + 3) * lda;
        keel::usize i = 0;
        if (cols_disjoint && m >= 2 * N) {
            keel::usize blocks = m / (2 * N);
            const R* HWY_RESTRICT xrp = xp;
            R* HWY_RESTRICT c0 = a0;
            R* HWY_RESTRICT c1 = a1;
            R* HWY_RESTRICT c2 = a2;
            R* HWY_RESTRICT c3 = a3;
            i = blocks * 2 * N;
            for (; blocks > 0; --blocks, xrp += 2 * N, c0 += 2 * N, c1 += 2 * N, c2 += 2 * N, c3 += 2 * N) {
                const auto vx0 = hn::LoadU(d, xrp);
                const auto vx1 = hn::LoadU(d, xrp + N);
                const auto la0_0 = hn::LoadU(d, c0);
                const auto la0_1 = hn::LoadU(d, c0 + N);
                const auto la1_0 = hn::LoadU(d, c1);
                const auto la1_1 = hn::LoadU(d, c1 + N);
                const auto la2_0 = hn::LoadU(d, c2);
                const auto la2_1 = hn::LoadU(d, c2 + N);
                const auto la3_0 = hn::LoadU(d, c3);
                const auto la3_1 = hn::LoadU(d, c3 + N);
                hn::StoreU(hn::MulAdd(vx0, vy0, la0_0), d, c0);
                hn::StoreU(hn::MulAdd(vx1, vy0, la0_1), d, c0 + N);
                hn::StoreU(hn::MulAdd(vx0, vy1, la1_0), d, c1);
                hn::StoreU(hn::MulAdd(vx1, vy1, la1_1), d, c1 + N);
                hn::StoreU(hn::MulAdd(vx0, vy2, la2_0), d, c2);
                hn::StoreU(hn::MulAdd(vx1, vy2, la2_1), d, c2 + N);
                hn::StoreU(hn::MulAdd(vx0, vy3, la3_0), d, c3);
                hn::StoreU(hn::MulAdd(vx1, vy3, la3_1), d, c3 + N);
            }
        }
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
    if (j + 2 <= n) {
        const R sy0 = y_at(j + 0), sy1 = y_at(j + 1);
        const auto vy0 = hn::Set(d, sy0), vy1 = hn::Set(d, sy1);
        R* a0 = A + (j + 0) * lda;
        R* a1 = A + (j + 1) * lda;
        keel::usize i = 0;
        for (; i + N <= m; i += N) {
            const auto vx = hn::LoadU(d, xp + i);
            hn::StoreU(hn::MulAdd(vx, vy0, hn::LoadU(d, a0 + i)), d, a0 + i);
            hn::StoreU(hn::MulAdd(vx, vy1, hn::LoadU(d, a1 + i)), d, a1 + i);
        }
        for (; i < m; ++i) {
            const R xi = xp[i];
            a0[i] += xi * sy0;
            a1[i] += xi * sy1;
        }
        j += 2;
    }
    for (; j < n; ++j) SimdAxpyReal(m, y_at(j), xp, A + j * lda);
}

template <ComplexScalar C>
void GerComplexKernel(bool conj_x, bool conj_y, keel::usize m, keel::usize n, C alpha, const C* x, keel::isize incx,
                      const C* y, keel::isize incy, C* A, keel::usize lda) noexcept;

template <ComplexScalar C>
HWY_NOINLINE void GerComplexStridedHelper(bool conj_x, bool conj_y, keel::usize m, keel::usize n, C alpha, const C* x,
                                          keel::isize incx, const C* y, keel::isize incy, C* A,
                                          keel::usize lda) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const bool x_overlaps_a =
        (incx == 1) && (lda >= m) &&
        !((reinterpret_cast<keel::usize>(x + m) <= reinterpret_cast<keel::usize>(A)) ||
          (reinterpret_cast<keel::usize>(A + (n - 1) * lda + m) <= reinterpret_cast<keel::usize>(x)));
    if (lda >= m && N >= 2 && (incx != 1 || conj_x || x_overlaps_a)) {
        alignas(64) C x_stack[512];
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        C* dst = (m <= 512) ? x_stack : scratch.alloc_slice<C>(m, 64).data();
        const keel::isize x_off = blas2_detail::start_offset(m, incx);
        for (keel::usize i = 0; i < m; ++i) {
            dst[i] = blas2_detail::conj_if(x[x_off + keel::as<keel::isize>(i) * incx], conj_x);
        }
        GerComplexKernel<C>(false, conj_y, m, n, alpha, dst, 1, y, incy, A, lda);
        return;
    }
    const keel::isize x_off = blas2_detail::start_offset(m, incx);
    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    for (keel::usize j = 0; j < n; ++j) {
        const C yj = alpha * blas2_detail::conj_if(y[y_off + keel::as<keel::isize>(j) * incy], conj_y);
        if (yj == C(R(0), R(0))) continue;
        C* col = A + j * lda;
        for (keel::usize i = 0; i < m; ++i) {
            col[i] += blas2_detail::conj_if(x[x_off + keel::as<keel::isize>(i) * incx], conj_x) * yj;
        }
    }
}

template <ComplexScalar C>
void GerComplexKernel(bool conj_x, bool conj_y, keel::usize m, keel::usize n, C alpha, const C* x, keel::isize incx,
                      const C* y, keel::isize incy, C* A, keel::usize lda) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0 || alpha == C(R(0), R(0))) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const bool cols_disjoint =
        (lda >= m) &&
        ((reinterpret_cast<keel::usize>(x + m) <= reinterpret_cast<keel::usize>(A)) ||
         (reinterpret_cast<keel::usize>(A + (n - 1) * lda + m) <= reinterpret_cast<keel::usize>(x)));
    if (incx != 1 || conj_x || !cols_disjoint || N < 2) {
        GerComplexStridedHelper(conj_x, conj_y, m, n, alpha, x, incx, y, incy, A, lda);
        return;
    }

    keel::usize start_c = 0;
    const keel::usize mis = reinterpret_cast<keel::usize>(A) & keel::usize{31};
    if constexpr (sizeof(C) == 16) {
        if (m >= 4 * N && mis == keel::usize{16}) start_c = 1;
    } else if (mis != 0 && (mis % sizeof(C)) == 0 && m >= 4 * N) {
        start_c = (keel::usize{32} - mis) / sizeof(C);
    }

    const keel::usize rem_m = m - start_c;
    const keel::usize count = 2 * rem_m;
    const R* HWY_RESTRICT xr_base = reinterpret_cast<const R*>(x + start_c);
    const keel::isize y_off = blas2_detail::start_offset(n, incy);
    auto y_at = [&](keel::usize j) HWY_ATTR -> C {
        return alpha * blas2_detail::conj_if(y[y_off + keel::as<keel::isize>(j) * incy], conj_y);
    };

    keel::usize j = 0;
    C* col = A;
    for (; j + 2 <= n; j += 2, col += 2 * lda) {
        const C yj0 = y_at(j + 0), yj1 = y_at(j + 1);
        for (keel::usize c_i = 0; c_i < start_c; ++c_i) {
            const C x_ci = x[c_i];
            col[c_i] += x_ci * yj0;
            col[lda + c_i] += x_ci * yj1;
        }
        const auto vyr0 = hn::Set(d, yj0.real());
        const auto vyi0 = hn::OddEven(hn::Set(d, yj0.imag()), hn::Set(d, -yj0.imag()));
        const auto vyr1 = hn::Set(d, yj1.real());
        const auto vyi1 = hn::OddEven(hn::Set(d, yj1.imag()), hn::Set(d, -yj1.imag()));

        const R* HWY_RESTRICT xrp = xr_base;
        R* HWY_RESTRICT c0 = reinterpret_cast<R*>(col + start_c);
        R* HWY_RESTRICT c1 = reinterpret_cast<R*>(col + lda + start_c);
        keel::usize r_idx = 0;
        if (count >= 4 * N) {
            keel::usize blocks4 = count / (4 * N);
            r_idx = blocks4 * 4 * N;
            for (; blocks4 > 0; --blocks4, xrp += 4 * N, c0 += 4 * N, c1 += 4 * N) {
                {
                    const auto vx_a = hn::LoadU(d, xrp);
                    const auto vx_rev_a = hn::Reverse2(d, vx_a);
                    const auto vx_b = hn::LoadU(d, xrp + N);
                    const auto vx_rev_b = hn::Reverse2(d, vx_b);
                    const auto la0_a = hn::LoadU(d, c0);
                    const auto la1_a = hn::LoadU(d, c1);
                    const auto la0_b = hn::LoadU(d, c0 + N);
                    const auto la1_b = hn::LoadU(d, c1 + N);
                    hn::StoreU(hn::MulAdd(vx_rev_a, vyi0, hn::MulAdd(vx_a, vyr0, la0_a)), d, c0);
                    hn::StoreU(hn::MulAdd(vx_rev_a, vyi1, hn::MulAdd(vx_a, vyr1, la1_a)), d, c1);
                    hn::StoreU(hn::MulAdd(vx_rev_b, vyi0, hn::MulAdd(vx_b, vyr0, la0_b)), d, c0 + N);
                    hn::StoreU(hn::MulAdd(vx_rev_b, vyi1, hn::MulAdd(vx_b, vyr1, la1_b)), d, c1 + N);
                }
                {
                    const auto vx_a = hn::LoadU(d, xrp + 2 * N);
                    const auto vx_rev_a = hn::Reverse2(d, vx_a);
                    const auto vx_b = hn::LoadU(d, xrp + 3 * N);
                    const auto vx_rev_b = hn::Reverse2(d, vx_b);
                    const auto la0_a = hn::LoadU(d, c0 + 2 * N);
                    const auto la1_a = hn::LoadU(d, c1 + 2 * N);
                    const auto la0_b = hn::LoadU(d, c0 + 3 * N);
                    const auto la1_b = hn::LoadU(d, c1 + 3 * N);
                    hn::StoreU(hn::MulAdd(vx_rev_a, vyi0, hn::MulAdd(vx_a, vyr0, la0_a)), d, c0 + 2 * N);
                    hn::StoreU(hn::MulAdd(vx_rev_a, vyi1, hn::MulAdd(vx_a, vyr1, la1_a)), d, c1 + 2 * N);
                    hn::StoreU(hn::MulAdd(vx_rev_b, vyi0, hn::MulAdd(vx_b, vyr0, la0_b)), d, c0 + 3 * N);
                    hn::StoreU(hn::MulAdd(vx_rev_b, vyi1, hn::MulAdd(vx_b, vyr1, la1_b)), d, c1 + 3 * N);
                }
            }
        }
        if (r_idx + 2 * N <= count) {
            const auto vx_a = hn::LoadU(d, xrp);
            const auto vx_rev_a = hn::Reverse2(d, vx_a);
            const auto vx_b = hn::LoadU(d, xrp + N);
            const auto vx_rev_b = hn::Reverse2(d, vx_b);
            const auto la0_a = hn::LoadU(d, c0);
            const auto la1_a = hn::LoadU(d, c1);
            const auto la0_b = hn::LoadU(d, c0 + N);
            const auto la1_b = hn::LoadU(d, c1 + N);
            hn::StoreU(hn::MulAdd(vx_rev_a, vyi0, hn::MulAdd(vx_a, vyr0, la0_a)), d, c0);
            hn::StoreU(hn::MulAdd(vx_rev_a, vyi1, hn::MulAdd(vx_a, vyr1, la1_a)), d, c1);
            hn::StoreU(hn::MulAdd(vx_rev_b, vyi0, hn::MulAdd(vx_b, vyr0, la0_b)), d, c0 + N);
            hn::StoreU(hn::MulAdd(vx_rev_b, vyi1, hn::MulAdd(vx_b, vyr1, la1_b)), d, c1 + N);
            xrp += 2 * N;
            c0 += 2 * N;
            c1 += 2 * N;
            r_idx += 2 * N;
        }
        if (r_idx + N <= count) {
            const auto vx = hn::LoadU(d, xrp);
            const auto vx_rev = hn::Reverse2(d, vx);
            hn::StoreU(hn::MulAdd(vx_rev, vyi0, hn::MulAdd(vx, vyr0, hn::LoadU(d, c0))), d, c0);
            hn::StoreU(hn::MulAdd(vx_rev, vyi1, hn::MulAdd(vx, vyr1, hn::LoadU(d, c1))), d, c1);
            r_idx += N;
        }
        for (keel::usize c_i = start_c + r_idx / 2; c_i < m; ++c_i) {
            const C x_ci = x[c_i];
            col[c_i] += x_ci * yj0;
            col[lda + c_i] += x_ci * yj1;
        }
    }
    for (; j < n; ++j, col += lda) {
        SimdAxpyComplex(m, y_at(j), false, x, col);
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
void Syr2RealColsKernel(MatrixUplo uplo, keel::usize n, keel::usize j_beg, keel::usize j_end, R alpha, const R* xp,
                        const R* yp, R* A, keel::usize lda) noexcept {
    if (n == 0 || j_beg >= j_end || alpha == R(0)) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    keel::usize j = j_beg;
    for (; j + 2 <= j_end; j += 2) {
        const R t1_0 = alpha * yp[j + 0], t2_0 = alpha * xp[j + 0];
        const R t1_1 = alpha * yp[j + 1], t2_1 = alpha * xp[j + 1];
        R* HWY_RESTRICT aj0 = A + (j + 0) * lda;
        R* HWY_RESTRICT aj1 = A + (j + 1) * lda;

        const auto vt1_0 = hn::Set(d, t1_0), vt2_0 = hn::Set(d, t2_0);
        const auto vt1_1 = hn::Set(d, t1_1), vt2_1 = hn::Set(d, t2_1);

        if (is_upper) {
            keel::usize i = 0;
            for (; i + 2 * N <= j; i += 2 * N) {
                const auto vx0 = hn::LoadU(d, xp + i), vy0 = hn::LoadU(d, yp + i);
                const auto vx1 = hn::LoadU(d, xp + i + N), vy1 = hn::LoadU(d, yp + i + N);
                auto a00 = hn::LoadU(d, aj0 + i), a10 = hn::LoadU(d, aj1 + i);
                auto a01 = hn::LoadU(d, aj0 + i + N), a11 = hn::LoadU(d, aj1 + i + N);
                a00 = hn::MulAdd(vy0, vt2_0, hn::MulAdd(vx0, vt1_0, a00));
                a10 = hn::MulAdd(vy0, vt2_1, hn::MulAdd(vx0, vt1_1, a10));
                a01 = hn::MulAdd(vy1, vt2_0, hn::MulAdd(vx1, vt1_0, a01));
                a11 = hn::MulAdd(vy1, vt2_1, hn::MulAdd(vx1, vt1_1, a11));
                hn::StoreU(a00, d, aj0 + i);
                hn::StoreU(a10, d, aj1 + i);
                hn::StoreU(a01, d, aj0 + i + N);
                hn::StoreU(a11, d, aj1 + i + N);
            }
            for (; i + N <= j; i += N) {
                const auto vx = hn::LoadU(d, xp + i), vy = hn::LoadU(d, yp + i);
                hn::StoreU(hn::MulAdd(vy, vt2_0, hn::MulAdd(vx, vt1_0, hn::LoadU(d, aj0 + i))), d, aj0 + i);
                hn::StoreU(hn::MulAdd(vy, vt2_1, hn::MulAdd(vx, vt1_1, hn::LoadU(d, aj1 + i))), d, aj1 + i);
            }
            for (; i < j; ++i) {
                const R xi = xp[i], yi = yp[i];
                aj0[i] += xi * t1_0 + yi * t2_0;
                aj1[i] += xi * t1_1 + yi * t2_1;
            }
            aj0[j] += xp[j] * t1_0 + yp[j] * t2_0;
            aj1[j] += xp[j] * t1_1 + yp[j] * t2_1;
            aj1[j + 1] += xp[j + 1] * t1_1 + yp[j + 1] * t2_1;
        } else {
            aj0[j] += xp[j] * t1_0 + yp[j] * t2_0;
            aj0[j + 1] += xp[j + 1] * t1_0 + yp[j + 1] * t2_0;
            aj1[j + 1] += xp[j + 1] * t1_1 + yp[j + 1] * t2_1;
            keel::usize i = j + 2;
            for (; i + 2 * N <= n; i += 2 * N) {
                const auto vx0 = hn::LoadU(d, xp + i), vy0 = hn::LoadU(d, yp + i);
                const auto vx1 = hn::LoadU(d, xp + i + N), vy1 = hn::LoadU(d, yp + i + N);
                auto a00 = hn::LoadU(d, aj0 + i), a10 = hn::LoadU(d, aj1 + i);
                auto a01 = hn::LoadU(d, aj0 + i + N), a11 = hn::LoadU(d, aj1 + i + N);
                a00 = hn::MulAdd(vy0, vt2_0, hn::MulAdd(vx0, vt1_0, a00));
                a10 = hn::MulAdd(vy0, vt2_1, hn::MulAdd(vx0, vt1_1, a10));
                a01 = hn::MulAdd(vy1, vt2_0, hn::MulAdd(vx1, vt1_0, a01));
                a11 = hn::MulAdd(vy1, vt2_1, hn::MulAdd(vx1, vt1_1, a11));
                hn::StoreU(a00, d, aj0 + i);
                hn::StoreU(a10, d, aj1 + i);
                hn::StoreU(a01, d, aj0 + i + N);
                hn::StoreU(a11, d, aj1 + i + N);
            }
            for (; i + N <= n; i += N) {
                const auto vx = hn::LoadU(d, xp + i), vy = hn::LoadU(d, yp + i);
                hn::StoreU(hn::MulAdd(vy, vt2_0, hn::MulAdd(vx, vt1_0, hn::LoadU(d, aj0 + i))), d, aj0 + i);
                hn::StoreU(hn::MulAdd(vy, vt2_1, hn::MulAdd(vx, vt1_1, hn::LoadU(d, aj1 + i))), d, aj1 + i);
            }
            for (; i < n; ++i) {
                const R xi = xp[i], yi = yp[i];
                aj0[i] += xi * t1_0 + yi * t2_0;
                aj1[i] += xi * t1_1 + yi * t2_1;
            }
        }
    }

    for (; j < j_end; ++j) {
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

template <RealScalar R>
void Syr2RealKernel(MatrixUplo uplo, keel::usize n, R alpha, const R* x, keel::isize incx, const R* y, keel::isize incy,
                    R* A, keel::usize lda) noexcept {
    if (n == 0 || alpha == R(0)) return;
    alignas(64) R x_stack[512];
    alignas(64) R y_stack[512];
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const R* xp = GatherContigVec(x, n, incx, false, x_stack, scratch);
    const R* yp = GatherContigVec(y, n, incy, false, y_stack, scratch);
    Syr2RealColsKernel<R>(uplo, n, 0, n, alpha, xp, yp, A, lda);
}

template <ComplexScalar C>
void Syr2Her2ComplexColsKernel(MatrixUplo uplo, bool is_herm, keel::usize n, keel::usize j_beg, keel::usize j_end,
                               C alpha, const C* xp, const C* yp, C* A, keel::usize lda) noexcept {
    using R = RealOf<C>;
    if (n == 0 || j_beg >= j_end || alpha == C(R(0), R(0))) return;
    const hn::ScalableTag<R> d;
    const keel::usize N = hn::Lanes(d);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const C alpha_c = is_herm ? keel::conj(alpha) : alpha;

    for (keel::usize j = j_beg; j < j_end; ++j) {
        const C xj = xp[j], yj = yp[j];
        if (xj == C(R(0), R(0)) && yj == C(R(0), R(0))) {
            if (is_herm) A[j + j * lda] = C(A[j + j * lda].real(), R(0));
            continue;
        }
        const C t1 = alpha * (is_herm ? keel::conj(yj) : yj);
        const C t2 = alpha_c * (is_herm ? keel::conj(xj) : xj);
        C* aj = A + j * lda;
        const keel::usize off_beg = is_upper ? 0 : (j + 1);
        const keel::usize off_end = is_upper ? j : n;
        keel::usize i = off_beg;
        if (N >= 2 && off_end > off_beg) {
            const auto vt1r = hn::Set(d, t1.real());
            const auto vt1i = hn::OddEven(hn::Set(d, t1.imag()), hn::Set(d, -t1.imag()));
            const auto vt2r = hn::Set(d, t2.real());
            const auto vt2i = hn::OddEven(hn::Set(d, t2.imag()), hn::Set(d, -t2.imag()));
            const keel::usize cplx_step = N / 2;
            for (; i + cplx_step <= off_end; i += cplx_step) {
                const auto vx = hn::LoadU(d, reinterpret_cast<const R*>(xp + i));
                const auto vy = hn::LoadU(d, reinterpret_cast<const R*>(yp + i));
                auto va = hn::LoadU(d, reinterpret_cast<const R*>(aj + i));
                va = hn::MulAdd(hn::Reverse2(d, vx), vt1i, hn::MulAdd(vx, vt1r, va));
                va = hn::MulAdd(hn::Reverse2(d, vy), vt2i, hn::MulAdd(vy, vt2r, va));
                hn::StoreU(va, d, reinterpret_cast<R*>(aj + i));
            }
        }
        for (; i < off_end; ++i) {
            aj[i] += xp[i] * t1 + yp[i] * t2;
        }
        if (is_herm) {
            const C prod = xj * t1 + yj * t2;
            aj[j] = C(aj[j].real() + prod.real(), R(0));
        } else {
            aj[j] += xj * t1 + yj * t2;
        }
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
    Syr2Her2ComplexColsKernel<C>(uplo, is_herm, n, 0, n, alpha, xp, yp, A, lda);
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
    void Syr2Her2Cols##NAME(MatrixUplo uplo, bool ih, keel::usize n, keel::usize j0, keel::usize j1, R alpha,          \
                            const R* xp, const R* yp, R* A, keel::usize lda) {                                         \
        (void)ih;                                                                                                      \
        Syr2RealColsKernel<R>(uplo, n, j0, j1, alpha, xp, yp, A, lda);                                                 \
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
    void Syr2Her2Cols##NAME(MatrixUplo uplo, bool ih, keel::usize n, keel::usize j0, keel::usize j1, C alpha,          \
                            const C* xp, const C* yp, C* A, keel::usize lda) {                                         \
        Syr2Her2ComplexColsKernel<C>(uplo, ih, n, j0, j1, alpha, xp, yp, A, lda);                                      \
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
using namespace blas;
using namespace lapack;


#define KEEL_EXPORT_BLAS2_TYPE(NAME)                                                                                   \
    HWY_EXPORT(Gemv##NAME);                                                                                            \
    HWY_EXPORT(SymvHemv##NAME);                                                                                        \
    HWY_EXPORT(Trmv##NAME);                                                                                            \
    HWY_EXPORT(Trsv##NAME);                                                                                            \
    HWY_EXPORT(Ger##NAME);                                                                                             \
    HWY_EXPORT(SyrHer##NAME);                                                                                          \
    HWY_EXPORT(Syr2Her2##NAME);                                                                                        \
    HWY_EXPORT(Syr2Her2Cols##NAME);                                                                                    \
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
inline void hwy_syr2_her2_cols(MatrixUplo uplo, bool ih, usize n, usize j0, usize j1, T alpha, const T* xp,
                               const T* yp, T* A, usize lda) noexcept;
template <>
inline void hwy_syr2_her2_cols<f32>(MatrixUplo uplo, bool ih, usize n, usize j0, usize j1, f32 alpha, const f32* xp,
                                    const f32* yp, f32* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2ColsFloat)(uplo, ih, n, j0, j1, alpha, xp, yp, A, lda);
}
template <>
inline void hwy_syr2_her2_cols<f64>(MatrixUplo uplo, bool ih, usize n, usize j0, usize j1, f64 alpha, const f64* xp,
                                    const f64* yp, f64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2ColsDouble)(uplo, ih, n, j0, j1, alpha, xp, yp, A, lda);
}
template <>
inline void hwy_syr2_her2_cols<c32>(MatrixUplo uplo, bool ih, usize n, usize j0, usize j1, c32 alpha, const c32* xp,
                                    const c32* yp, c32* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2ColsComplexFloat)(uplo, ih, n, j0, j1, alpha, xp, yp, A, lda);
}
template <>
inline void hwy_syr2_her2_cols<c64>(MatrixUplo uplo, bool ih, usize n, usize j0, usize j1, c64 alpha, const c64* xp,
                                    const c64* yp, c64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(Syr2Her2ColsComplexDouble)(uplo, ih, n, j0, j1, alpha, xp, yp, A, lda);
}

[[nodiscard]] inline usize tri_col_cut(bool is_upper, usize n, u32 k, u32 parts) noexcept {
    if (k == 0u) return 0;
    if (k >= parts) return n;
    usize raw = 0;
    if (is_upper) {
        raw = as<usize>(keel::sqrt(as<f64>(k) / as<f64>(parts)) * as<f64>(n) + 0.5);
    } else {
        const usize rem = as<usize>(keel::sqrt(as<f64>(parts - k) / as<f64>(parts)) * as<f64>(n) + 0.5);
        raw = (rem < n) ? (n - rem) : 0;
    }
    raw = (raw + 1) & ~usize{1};
    return (raw <= n) ? raw : n;
}

inline void split_tri_cols(bool is_upper, usize n, u32 tid, u32 parts, usize& j0, usize& j1) noexcept {
    if (parts == 0u || tid >= parts || n == 0) {
        j0 = 0;
        j1 = 0;
        return;
    }
    j0 = tri_col_cut(is_upper, n, tid, parts);
    j1 = tri_col_cut(is_upper, n, tid + 1u, parts);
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
    if (!ta && alpha != T(0) && m >= 64 && m <= 4096 && n >= 128 && incy == 1 && bytes >= 768 * 1024) {
        const bool no_alias =
            (reinterpret_cast<usize>(y + m) <= reinterpret_cast<usize>(A)) ||
            (reinterpret_cast<usize>(A + (n - 1) * lda + m) <= reinterpret_cast<usize>(y));
        if (no_alias) {
            const u32 col_max_t = keel::min(as<u32>(n / 32), (bytes <= 16 * 1024 * 1024) ? u32{8} : u32{16});
            const u32 nt_col = linalg_detail::effective_threads(bytes, 196608, col_max_t);
            if (nt_col > 1u) {
                ArenaTemp scratch = keel::get_scratch(nullptr);
                const T* xp = gather_host_vec(x, n, incx, false, scratch);
                const usize y_stride = (m + usize{15}) & ~usize{15};
                T* y_priv = scratch.alloc_slice<T>(as<usize>(nt_col) * y_stride, 64).data();
                bool active_part[linalg_detail::kMaxTeamThreads]{};
                u32 used_nt = 1u;

                linalg_detail::parallel_team(
                    nt_col, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
                        if (tid == 0u) used_nt = actual_nt;
                        usize j0 = 0;
                        usize j1 = 0;
                        linalg_detail::split_aligned_range(n, tid, actual_nt, 4, j0, j1);
                        if (j0 >= j1) {
                            if (tid == 0u) blas2_detail::scale_vec(m, beta, y, 1);
                            return;
                        }
                        const usize nb = j1 - j0;
                        if (tid == 0u) {
                            hwy_gemv(false, ca, m, nb, alpha, A + j0 * lda, lda, xp + j0, 1, beta, y, 1);
                        } else {
                            T* yp_t = y_priv + as<usize>(tid) * y_stride;
                            hwy_gemv(false, ca, m, nb, alpha, A + j0 * lda, lda, xp + j0, 1, T(0), yp_t, 1);
                            active_part[tid] = true;
                        }
                    }
                );

                for (u32 t = 1u; t < used_nt; ++t) {
                    if (active_part[t]) {
                        blas::axpy(m, T(1), y_priv + as<usize>(t) * y_stride, y);
                    }
                }
                return;
            }
        }
    }

    const usize out_dim = ta ? n : m;
    const usize min_out = 64;
    const usize min_slice = (!ta) ? 32 : 16;
    const u32 raw_max_t = (out_dim >= 2 * min_slice) ? as<u32>(out_dim / min_slice) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{16});
    const u32 nt = (alpha != T(0) && m > 0 && n > 0 && incy > 0 && out_dim >= min_out && bytes >= 768 * 1024)
                       ? linalg_detail::effective_threads(bytes, 196608, max_t)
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
    const u32 max_t = keel::min(raw_max_t, (bytes <= 8 * 1024 * 1024) ? u32{8} : u32{16});
    const u32 nt = (alpha != T(0) && n >= 512 && incy > 0 && bytes >= 2 * 1024 * 1024)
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

    if (n <= 4096 && incy == 1) {
        const bool no_alias =
            (reinterpret_cast<usize>(y + n) <= reinterpret_cast<usize>(A)) ||
            (reinterpret_cast<usize>(A + (n - 1) * lda + n) <= reinterpret_cast<usize>(y));
        if (no_alias) {
            const usize y_stride = (n + usize{15}) & ~usize{15};
            T* y_priv = scratch.alloc_slice<T>(as<usize>(nt) * y_stride, 64).data();
            usize j0_arr[linalg_detail::kMaxTeamThreads]{};
            usize j1_arr[linalg_detail::kMaxTeamThreads]{};
            u32 used_nt = 1u;

            linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
                if (tid == 0u) used_nt = actual_nt;
                usize j0 = 0;
                usize j1 = 0;
                split_tri_cols(is_upper, n, tid, actual_nt, j0, j1);
                j0_arr[tid] = j0;
                j1_arr[tid] = j1;
                if (j0 >= j1) return;
                const usize nb = j1 - j0;
                T* yp_t = y_priv + as<usize>(tid) * y_stride;

                hwy_symv_hemv(uplo, ih, cs, nb, alpha, A + j0 + j0 * lda, lda, xp + j0, 1, T(0), yp_t + j0, 1);

                if (is_upper && j0 > 0) {
                    hwy_gemv(false, conj_lo, j0, nb, alpha, A + j0 * lda, lda, xp + j0, 1, T(0), yp_t, 1);
                    hwy_gemv(true, conj_tr, j0, nb, alpha, A + j0 * lda, lda, xp, 1, T(1), yp_t + j0, 1);
                } else if (!is_upper && j1 < n) {
                    const usize rem = n - j1;
                    hwy_gemv(false, conj_lo, rem, nb, alpha, A + j1 + j0 * lda, lda, xp + j0, 1, T(0), yp_t + j1, 1);
                    hwy_gemv(true, conj_tr, rem, nb, alpha, A + j1 + j0 * lda, lda, xp + j1, 1, T(1), yp_t + j0, 1);
                }
            });

            blas2_detail::scale_vec(n, beta, y, 1);
            for (u32 t = 0u; t < used_nt; ++t) {
                const usize j0 = j0_arr[t];
                const usize j1 = j1_arr[t];
                if (j0 >= j1) continue;
                const T* yp_t = y_priv + as<usize>(t) * y_stride;
                if (is_upper) {
                    blas::axpy(j1, T(1), yp_t, y);
                } else {
                    blas::axpy(n - j0, T(1), yp_t + j0, y + j0);
                }
            }
            return;
        }
    }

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
    const u32 max_t = keel::min(raw_max_t, u32{16});
    const u32 nt = (alpha != T(0) && m >= 256 && n >= 256 && bytes >= 2 * 1024 * 1024)
                       ? linalg_detail::effective_threads(bytes, 393216, max_t)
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
        linalg_detail::split_aligned_range(n, tid, actual_nt, 4, j0, j1);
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
    const u32 max_t = keel::min(raw_max_t, u32{16});
    const u32 nt = (alpha != T(0) && n >= 512 && bytes >= 1024 * 1024)
                       ? linalg_detail::effective_threads(bytes, 393216, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_syr_her(uplo, ih, cx, n, alpha, x, incx, A, lda);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = gather_host_vec(x, n, incx, cx, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize j0 = 0;
        usize j1 = 0;
        split_tri_cols(is_upper, n, tid, actual_nt, j0, j1);
        if (j0 >= j1) return;
        const usize nb = j1 - j0;
        hwy_syr_her(uplo, ih, false, nb, alpha, xp + j0, 1, A + j0 + j0 * lda, lda);
        if (is_upper && j0 > 0) {
            hwy_ger(false, ih, j0, nb, alpha, xp, 1, xp + j0, 1, A + j0 * lda, lda);
        } else if (!is_upper && j1 < n) {
            hwy_ger(false, ih, n - j1, nb, alpha, xp + j1, 1, xp + j0, 1, A + j1 + j0 * lda, lda);
        }
    });
}

template <typename T>
void syr2_her2_mt(MatrixUplo uplo, bool ih, bool cxy, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,
                 T* A, usize lda) noexcept {
    const usize bytes = linalg_detail::saturating_mul(n, linalg_detail::saturating_mul(n, sizeof(T))) / 2;
    const u32 raw_max_t = (n >= 32) ? as<u32>(n / 16) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{16});
    const u32 nt = (alpha != T(0) && n >= 512 && bytes >= 1024 * 1024)
                       ? linalg_detail::effective_threads(bytes, 393216, max_t)
                       : 1u;
    if (nt <= 1u) {
        hwy_syr2_her2(uplo, ih, cxy, n, alpha, x, incx, y, incy, A, lda);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    const T* xp = gather_host_vec(x, n, incx, cxy, scratch);
    const T* yp = gather_host_vec(y, n, incy, cxy, scratch);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize j0 = 0;
        usize j1 = 0;
        split_tri_cols(is_upper, n, tid, actual_nt, j0, j1);
        if (j0 < j1) {
            hwy_syr2_her2_cols(uplo, ih, n, j0, j1, alpha, xp, yp, A, lda);
        }
    });
}

template <LinalgScalar T>
void dispatch_trmv(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, const T* a, usize lda, T* x, isize incx
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(TrmvFloat)(uplo, ta, ca, diag, n, a, lda, x, incx);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(TrmvDouble)(uplo, ta, ca, diag, n, a, lda, x, incx);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(TrmvComplexFloat)(uplo, ta, ca, diag, n, a, lda, x, incx);
    } else {
        HWY_DYNAMIC_DISPATCH(TrmvComplexDouble)(uplo, ta, ca, diag, n, a, lda, x, incx);
    }
}

template <LinalgScalar T>
void trmv_mt(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, const T* A, usize lda, T* x, isize incx
) noexcept {
    const usize bytes = linalg_detail::saturating_mul(n, linalg_detail::saturating_mul(n, sizeof(T))) / 2;
    const u32 raw_max_t = (n >= 64) ? as<u32>(n / 32) : 1u;
    const u32 max_t = keel::min(raw_max_t, u32{16});
    const u32 nt = (n >= 512 && incx > 0 && bytes >= 512 * 1024)
                       ? linalg_detail::effective_threads(bytes, 196608, max_t)
                       : 1u;
    if (nt <= 1u) {
        dispatch_trmv(uplo, ta, ca, diag, n, A, lda, x, incx);
        return;
    }

    ArenaTemp scratch = keel::get_scratch(nullptr);
    T* xp = scratch.alloc_slice<T>(n, 64).data();
    if (incx == 1) {
        keel::mem_copy(xp, x, n * sizeof(T));
    } else {
        for (usize i = 0; i < n; ++i) {
            xp[i] = x[as<isize>(i) * incx];
        }
    }

    const bool is_upper = (uplo == MatrixUplo::Upper);
    constexpr usize kBlk = 64;
    const usize n_blks = (n + kBlk - 1) / kBlk;
    keel::Atomic<usize> next_blk{0};

    linalg_detail::parallel_team(nt, [&](u32, u32, linalg_detail::TeamBarrier&) noexcept {
        for (;;) {
            const usize b = next_blk.fetch_add(1, keel::MemoryOrder::Relaxed);
            if (b >= n_blks) break;
            const usize i0 = b * kBlk;
            const usize nb = (i0 + kBlk <= n) ? kBlk : (n - i0);
            const usize i1 = i0 + nb;
            T* x_strip = x + as<isize>(i0) * incx;

            if (incx == 1) {
                keel::mem_copy(x_strip, xp + i0, nb * sizeof(T));
            } else {
                for (usize k = 0; k < nb; ++k) {
                    x_strip[as<isize>(k) * incx] = xp[i0 + k];
                }
            }

            dispatch_trmv(uplo, ta, ca, diag, nb, A + i0 + i0 * lda, lda, x_strip, incx);

            if (!ta) {
                if (is_upper) {
                    if (i1 < n) {
                        hwy_gemv(false, ca, nb, n - i1, T(1), A + i0 + i1 * lda, lda, xp + i1, 1, T(1), x_strip, incx);
                    }
                } else {
                    if (i0 > 0) {
                        hwy_gemv(false, ca, nb, i0, T(1), A + i0, lda, xp, 1, T(1), x_strip, incx);
                    }
                }
            } else {
                if (is_upper) {
                    if (i0 > 0) {
                        hwy_gemv(true, ca, i0, nb, T(1), A + i0 * lda, lda, xp, 1, T(1), x_strip, incx);
                    }
                } else {
                    if (i1 < n) {
                        hwy_gemv(true, ca, n - i1, nb, T(1), A + i1 + i0 * lda, lda, xp + i1, 1, T(1), x_strip, incx);
                    }
                }
            }
        }
    });
}

template <LinalgScalar T>
void dispatch_trsv(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, const T* a, usize lda, T* x, isize incx
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(TrsvFloat)(uplo, ta, ca, diag, n, a, lda, x, incx);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(TrsvDouble)(uplo, ta, ca, diag, n, a, lda, x, incx);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(TrsvComplexFloat)(uplo, ta, ca, diag, n, a, lda, x, incx);
    } else {
        HWY_DYNAMIC_DISPATCH(TrsvComplexDouble)(uplo, ta, ca, diag, n, a, lda, x, incx);
    }
}

template <LinalgScalar T>
void dispatch_gbmv(
    bool ta,
    bool ca,
    usize m,
    usize n,
    usize kl,
    usize ku,
    T alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    T beta,
    T* y,
    isize incy
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(GbmvFloat)(ta, ca, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(GbmvDouble)(ta, ca, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(GbmvComplexFloat)(ta, ca, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy);
    } else {
        HWY_DYNAMIC_DISPATCH(GbmvComplexDouble)(ta, ca, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy);
    }
}

template <LinalgScalar T>
void dispatch_sbmv_hbmv(
    MatrixUplo uplo,
    bool herm,
    bool conj_diag_flip,
    usize n,
    usize k,
    T alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    T beta,
    T* y,
    isize incy
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(SbmvHbmvFloat)(uplo, herm, conj_diag_flip, n, k, alpha, a, lda, x, incx, beta, y, incy);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(SbmvHbmvDouble)(uplo, herm, conj_diag_flip, n, k, alpha, a, lda, x, incx, beta, y, incy);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(SbmvHbmvComplexFloat)(
            uplo, herm, conj_diag_flip, n, k, alpha, a, lda, x, incx, beta, y, incy
        );
    } else {
        HWY_DYNAMIC_DISPATCH(SbmvHbmvComplexDouble)(
            uplo, herm, conj_diag_flip, n, k, alpha, a, lda, x, incx, beta, y, incy
        );
    }
}

template <LinalgScalar T>
void dispatch_tbmv(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, usize k, const T* a, usize lda, T* x, isize incx
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(TbmvFloat)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(TbmvDouble)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(TbmvComplexFloat)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    } else {
        HWY_DYNAMIC_DISPATCH(TbmvComplexDouble)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    }
}

template <LinalgScalar T>
void dispatch_tbsv(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, usize k, const T* a, usize lda, T* x, isize incx
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(TbsvFloat)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(TbsvDouble)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(TbsvComplexFloat)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    } else {
        HWY_DYNAMIC_DISPATCH(TbsvComplexDouble)(uplo, ta, ca, diag, n, k, a, lda, x, incx);
    }
}

template <LinalgScalar T>
void dispatch_spmv_hpmv(
    MatrixUplo uplo,
    bool herm,
    bool conj_flip,
    usize n,
    T alpha,
    const T* ap,
    const T* x,
    isize incx,
    T beta,
    T* y,
    isize incy
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(SpmvHpmvFloat)(uplo, herm, conj_flip, n, alpha, ap, x, incx, beta, y, incy);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(SpmvHpmvDouble)(uplo, herm, conj_flip, n, alpha, ap, x, incx, beta, y, incy);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(SpmvHpmvComplexFloat)(uplo, herm, conj_flip, n, alpha, ap, x, incx, beta, y, incy);
    } else {
        HWY_DYNAMIC_DISPATCH(SpmvHpmvComplexDouble)(uplo, herm, conj_flip, n, alpha, ap, x, incx, beta, y, incy);
    }
}

template <LinalgScalar T>
void dispatch_tpmv(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, const T* ap, T* x, isize incx
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(TpmvFloat)(uplo, ta, ca, diag, n, ap, x, incx);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(TpmvDouble)(uplo, ta, ca, diag, n, ap, x, incx);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(TpmvComplexFloat)(uplo, ta, ca, diag, n, ap, x, incx);
    } else {
        HWY_DYNAMIC_DISPATCH(TpmvComplexDouble)(uplo, ta, ca, diag, n, ap, x, incx);
    }
}

template <LinalgScalar T>
void dispatch_tpsv(
    MatrixUplo uplo, bool ta, bool ca, MatrixDiag diag, usize n, const T* ap, T* x, isize incx
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(TpsvFloat)(uplo, ta, ca, diag, n, ap, x, incx);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(TpsvDouble)(uplo, ta, ca, diag, n, ap, x, incx);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(TpsvComplexFloat)(uplo, ta, ca, diag, n, ap, x, incx);
    } else {
        HWY_DYNAMIC_DISPATCH(TpsvComplexDouble)(uplo, ta, ca, diag, n, ap, x, incx);
    }
}

template <LinalgScalar T>
void dispatch_spr_hpr(
    MatrixUplo uplo, bool herm, bool conj_flip, usize n, T alpha, const T* x, isize incx, T* ap
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(SprHprFloat)(uplo, herm, conj_flip, n, alpha, x, incx, ap);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(SprHprDouble)(uplo, herm, conj_flip, n, alpha, x, incx, ap);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(SprHprComplexFloat)(uplo, herm, conj_flip, n, alpha, x, incx, ap);
    } else {
        HWY_DYNAMIC_DISPATCH(SprHprComplexDouble)(uplo, herm, conj_flip, n, alpha, x, incx, ap);
    }
}

template <LinalgScalar T>
void dispatch_spr2_hpr2(
    MatrixUplo uplo, bool herm, bool conj_flip, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* ap
) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2Float)(uplo, herm, conj_flip, n, alpha, x, incx, y, incy, ap);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2Double)(uplo, herm, conj_flip, n, alpha, x, incx, y, incy, ap);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2ComplexFloat)(uplo, herm, conj_flip, n, alpha, x, incx, y, incy, ap);
    } else {
        HWY_DYNAMIC_DISPATCH(Spr2Hpr2ComplexDouble)(uplo, herm, conj_flip, n, alpha, x, incx, y, incy, ap);
    }
}

} // namespace

namespace blas {

template <LinalgScalar T>
void gemv(
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    gemv_mt(false, false, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void gemv(
    MatrixTranspose trans,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    gemv_mt(ta, ca, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void gemv(
    MatrixLayout layout,
    MatrixTranspose trans,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    const usize rm = (layout == MatrixLayout::ColMajor) ? m : n;
    const usize rn = (layout == MatrixLayout::ColMajor) ? n : m;
    gemv_mt(ta, ca, rm, rn, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void symv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    symv_hemv_mt(uplo, false, false, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void symv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    symv_hemv_mt(eu, false, false, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hemv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    symv_hemv_mt(uplo, ComplexScalar<T>, false, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hemv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    symv_hemv_mt(eu, ComplexScalar<T>, rm, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void trmv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    trmv_mt(uplo, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void trmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    trmv_mt(eu, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void trsv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    dispatch_trsv(uplo, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void trsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    dispatch_trsv(eu, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void ger(
    usize m, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    ger_mt(false, false, m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void ger(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        ger_mt(false, false, m, n, alpha, x, incx, y, incy, a, lda);
    } else {
        ger_mt(false, false, n, m, alpha, y, incy, x, incx, a, lda);
    }
}

template <LinalgScalar T>
void geru(
    usize m, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    ger(m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void geru(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    ger(layout, m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void gerc(
    usize m, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    ger_mt(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void gerc(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        ger_mt(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, a, lda);
    } else {
        ger_mt(ComplexScalar<T>, false, n, m, alpha, y, incy, x, incx, a, lda);
    }
}

template <LinalgScalar T>
void syr(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* a, usize lda) noexcept {
    syr_her_mt(uplo, false, false, n, alpha, x, incx, a, lda);
}

template <LinalgScalar T>
void syr(
    MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* a, usize lda
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    syr_her_mt(eu, false, false, n, alpha, x, incx, a, lda);
}

template <LinalgScalar T>
void her(MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* a, usize lda) noexcept {
    syr_her_mt(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, a, lda);
}

template <LinalgScalar T>
void her(
    MatrixLayout layout, MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* a, usize lda
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    syr_her_mt(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, a, lda);
}

template <LinalgScalar T>
void syr2(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    syr2_her2_mt(uplo, false, false, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void syr2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    syr2_her2_mt(eu, false, false, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void her2(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    syr2_her2_mt(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void her2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    syr2_her2_mt(
        eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), x, incx, y, incy, a, lda
    );
}

template <LinalgScalar T>
void gbmv(
    MatrixTranspose trans,
    usize m,
    usize n,
    usize kl,
    usize ku,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    dispatch_gbmv(ta, ca, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void gbmv(
    MatrixLayout layout,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize kl,
    usize ku,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    dispatch_gbmv(ta, ca, rm ? n : m, rm ? m : n, rm ? ku : kl, rm ? kl : ku, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void sbmv(
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    dispatch_sbmv_hbmv(uplo, false, false, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void sbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    dispatch_sbmv_hbmv(eu, false, false, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hbmv(
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    dispatch_sbmv_hbmv(uplo, ComplexScalar<T>, false, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    dispatch_sbmv_hbmv(eu, ComplexScalar<T>, rm, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void tbmv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    dispatch_tbmv(uplo, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void tbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    dispatch_tbmv(eu, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void tbsv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    dispatch_tbsv(uplo, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void tbsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    dispatch_tbsv(eu, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void spmv(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* ap, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy
) noexcept {
    dispatch_spmv_hpmv(uplo, false, false, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void spmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    dispatch_spmv_hpmv(eu, false, false, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hpmv(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* ap, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy
) noexcept {
    dispatch_spmv_hpmv(uplo, ComplexScalar<T>, false, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hpmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    dispatch_spmv_hpmv(eu, ComplexScalar<T>, rm, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    dispatch_tpmv(uplo, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void tpmv(
    MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    dispatch_tpmv(eu, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    dispatch_tpsv(uplo, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void tpsv(
    MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    dispatch_tpsv(eu, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void spr(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    dispatch_spr_hpr(uplo, false, false, n, alpha, x, incx, ap);
}

template <LinalgScalar T>
void spr(MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    dispatch_spr_hpr(eu, false, false, n, alpha, x, incx, ap);
}

template <LinalgScalar T>
void hpr(MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    dispatch_spr_hpr(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, ap);
}

template <LinalgScalar T>
void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    dispatch_spr_hpr(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, ap);
}

template <LinalgScalar T>
void spr2(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap) noexcept {
    dispatch_spr2_hpr2(uplo, false, false, n, alpha, x, incx, y, incy, ap);
}

template <LinalgScalar T>
void spr2(
    MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    dispatch_spr2_hpr2(eu, false, false, n, alpha, x, incx, y, incy, ap);
}

template <LinalgScalar T>
void hpr2(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap) noexcept {
    dispatch_spr2_hpr2(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, ap);
}

template <LinalgScalar T>
void hpr2(
    MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    dispatch_spr2_hpr2(
        eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), x, incx, y, incy, ap
    );
}

template void gemv<f32>(usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gemv<f64>(usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gemv<c32>(usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gemv<c64>(usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void gemv<f32>(MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gemv<f64>(MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gemv<c32>(MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gemv<c64>(MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void gemv<f32>(MatrixLayout, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gemv<f64>(MatrixLayout, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gemv<c32>(MatrixLayout, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gemv<c64>(MatrixLayout, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void symv<f32>(MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void symv<f64>(MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void symv<c32>(MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void symv<c64>(MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void symv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void symv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void symv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void symv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hemv<f32>(MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hemv<f64>(MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hemv<c32>(MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hemv<c64>(MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hemv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hemv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hemv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hemv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void trmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void trmv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trmv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trmv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trmv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void trsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void trsv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trsv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trsv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trsv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void ger<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void ger<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void ger<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void ger<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void ger<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void ger<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void ger<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void ger<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void geru<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void geru<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void geru<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void geru<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void geru<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void geru<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void geru<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void geru<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void gerc<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void gerc<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void gerc<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void gerc<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void gerc<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void gerc<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void gerc<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void gerc<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void syr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void syr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void syr<c32>(MatrixUplo, usize, c32, const c32*, isize, c32*, usize) noexcept;
template void syr<c64>(MatrixUplo, usize, c64, const c64*, isize, c64*, usize) noexcept;

template void syr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void syr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void syr<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, c32*, usize) noexcept;
template void syr<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, c64*, usize) noexcept;

template void her<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void her<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void her<c32>(MatrixUplo, usize, f32, const c32*, isize, c32*, usize) noexcept;
template void her<c64>(MatrixUplo, usize, f64, const c64*, isize, c64*, usize) noexcept;

template void her<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void her<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void her<c32>(MatrixLayout, MatrixUplo, usize, f32, const c32*, isize, c32*, usize) noexcept;
template void her<c64>(MatrixLayout, MatrixUplo, usize, f64, const c64*, isize, c64*, usize) noexcept;

template void syr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void syr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void syr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void syr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void syr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void syr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void syr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void syr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void her2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void her2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void her2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void her2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void her2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void her2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void her2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void her2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void gbmv<f32>(MatrixTranspose, usize, usize, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gbmv<f64>(MatrixTranspose, usize, usize, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gbmv<c32>(MatrixTranspose, usize, usize, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gbmv<c64>(MatrixTranspose, usize, usize, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void gbmv<f32>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gbmv<f64>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gbmv<c32>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gbmv<c64>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void sbmv<f32>(MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void sbmv<f64>(MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void sbmv<c32>(MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void sbmv<c64>(MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void sbmv<f32>(MatrixLayout, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void sbmv<f64>(MatrixLayout, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void sbmv<c32>(MatrixLayout, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void sbmv<c64>(MatrixLayout, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hbmv<f32>(MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hbmv<f64>(MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hbmv<c32>(MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hbmv<c64>(MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hbmv<f32>(MatrixLayout, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hbmv<f64>(MatrixLayout, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hbmv<c32>(MatrixLayout, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hbmv<c64>(MatrixLayout, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void tbmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void tbmv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbmv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbmv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbmv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void tbsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void tbsv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbsv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbsv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbsv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void spmv<f32>(MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void spmv<f64>(MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void spmv<c32>(MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void spmv<c64>(MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void spmv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void spmv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void spmv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void spmv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void hpmv<f32>(MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void hpmv<f64>(MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void hpmv<c32>(MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void hpmv<c64>(MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void hpmv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void hpmv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void hpmv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void hpmv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void tpmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void tpmv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpmv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpmv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpmv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void tpsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void tpsv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpsv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpsv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpsv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void spr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void spr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void spr<c32>(MatrixUplo, usize, c32, const c32*, isize, c32*) noexcept;
template void spr<c64>(MatrixUplo, usize, c64, const c64*, isize, c64*) noexcept;

template void spr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void spr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void spr<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, c32*) noexcept;
template void spr<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, c64*) noexcept;

template void hpr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void hpr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void hpr<c32>(MatrixUplo, usize, f32, const c32*, isize, c32*) noexcept;
template void hpr<c64>(MatrixUplo, usize, f64, const c64*, isize, c64*) noexcept;

template void hpr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void hpr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void hpr<c32>(MatrixLayout, MatrixUplo, usize, f32, const c32*, isize, c32*) noexcept;
template void hpr<c64>(MatrixLayout, MatrixUplo, usize, f64, const c64*, isize, c64*) noexcept;

template void spr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void spr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void spr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void spr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

template void spr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void spr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void spr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void spr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

template void hpr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void hpr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void hpr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void hpr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

template void hpr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void hpr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void hpr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void hpr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

} // namespace blas

} // namespace keel::linalg

#endif // HWY_ONCE
