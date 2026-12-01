#include "keel/linalg.h"
#include "keel/math.h"
#include "blas1_scalar.h"
#include "linalg_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "blas1_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/cache_control.h>

HWY_BEFORE_NAMESPACE();
namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <RealScalar R>
void SwapRealVec(usize count, R* x, R* y) {
    if (count == 0 || x == y) return;
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 4 * lanes <= count; i += 4 * lanes) {
        const auto x0 = hn::LoadU(d, x + i + 0 * lanes);
        const auto x1 = hn::LoadU(d, x + i + 1 * lanes);
        const auto x2 = hn::LoadU(d, x + i + 2 * lanes);
        const auto x3 = hn::LoadU(d, x + i + 3 * lanes);
        const auto y0 = hn::LoadU(d, y + i + 0 * lanes);
        const auto y1 = hn::LoadU(d, y + i + 1 * lanes);
        const auto y2 = hn::LoadU(d, y + i + 2 * lanes);
        const auto y3 = hn::LoadU(d, y + i + 3 * lanes);
        hn::StoreU(y0, d, x + i + 0 * lanes);
        hn::StoreU(y1, d, x + i + 1 * lanes);
        hn::StoreU(y2, d, x + i + 2 * lanes);
        hn::StoreU(y3, d, x + i + 3 * lanes);
        hn::StoreU(x0, d, y + i + 0 * lanes);
        hn::StoreU(x1, d, y + i + 1 * lanes);
        hn::StoreU(x2, d, y + i + 2 * lanes);
        hn::StoreU(x3, d, y + i + 3 * lanes);
    }
    for (; i + lanes <= count; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto vy = hn::LoadU(d, y + i);
        hn::StoreU(vy, d, x + i);
        hn::StoreU(vx, d, y + i);
    }
    for (; i < count; ++i) {
        keel::swap(x[i], y[i]);
    }
}

template <RealScalar R>
void ScalRealVec(usize count, R alpha, R* x) {
    if (count == 0 || alpha == R(1)) return;
    if (alpha == R(0)) {
        keel::mem_set(x, 0, count * sizeof(R));
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    usize i = 0;
    for (; i + 4 * lanes <= count; i += 4 * lanes) {
        hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 0 * lanes), va), d, x + i + 0 * lanes);
        hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 1 * lanes), va), d, x + i + 1 * lanes);
        hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 2 * lanes), va), d, x + i + 2 * lanes);
        hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 3 * lanes), va), d, x + i + 3 * lanes);
    }
    for (; i + lanes <= count; i += lanes) {
        hn::StoreU(hn::Mul(hn::LoadU(d, x + i), va), d, x + i);
    }
    for (; i < count; ++i) {
        x[i] *= alpha;
    }
}

template <ComplexScalar C>
void ScalComplexVec(usize n, C alpha, C* x) {
    using R = RealOf<C>;
    if (n == 0) return;
    if (alpha.real() == R(0) && alpha.imag() == R(0)) {
        keel::mem_set(x, 0, n * sizeof(C));
        return;
    }
    if (alpha.real() == R(1) && alpha.imag() == R(0)) return;
    if (alpha.imag() == R(0)) {
        ScalRealVec(n * 2, alpha.real(), reinterpret_cast<R*>(x));
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const usize count = n * 2;
    R* ptr = reinterpret_cast<R*>(x);
    usize i = 0;
    if (lanes >= 2) {
        const auto v_ar = hn::Set(d, alpha.real());
        const auto v_ai = hn::OddEven(hn::Set(d, alpha.imag()), hn::Set(d, -alpha.imag()));
        for (; i + 4 * lanes <= count; i += 4 * lanes) {
            const auto v0 = hn::LoadU(d, ptr + i + 0 * lanes);
            const auto v1 = hn::LoadU(d, ptr + i + 1 * lanes);
            const auto v2 = hn::LoadU(d, ptr + i + 2 * lanes);
            const auto v3 = hn::LoadU(d, ptr + i + 3 * lanes);
            const auto r0 = hn::MulAdd(hn::Reverse2(d, v0), v_ai, hn::Mul(v0, v_ar));
            const auto r1 = hn::MulAdd(hn::Reverse2(d, v1), v_ai, hn::Mul(v1, v_ar));
            const auto r2 = hn::MulAdd(hn::Reverse2(d, v2), v_ai, hn::Mul(v2, v_ar));
            const auto r3 = hn::MulAdd(hn::Reverse2(d, v3), v_ai, hn::Mul(v3, v_ar));
            hn::StoreU(r0, d, ptr + i + 0 * lanes);
            hn::StoreU(r1, d, ptr + i + 1 * lanes);
            hn::StoreU(r2, d, ptr + i + 2 * lanes);
            hn::StoreU(r3, d, ptr + i + 3 * lanes);
        }
        for (; i + 2 * lanes <= count; i += 2 * lanes) {
            const auto v0 = hn::LoadU(d, ptr + i + 0 * lanes);
            const auto v1 = hn::LoadU(d, ptr + i + 1 * lanes);
            const auto r0 = hn::MulAdd(hn::Reverse2(d, v0), v_ai, hn::Mul(v0, v_ar));
            const auto r1 = hn::MulAdd(hn::Reverse2(d, v1), v_ai, hn::Mul(v1, v_ar));
            hn::StoreU(r0, d, ptr + i + 0 * lanes);
            hn::StoreU(r1, d, ptr + i + 1 * lanes);
        }
        for (; i + lanes <= count; i += lanes) {
            const auto v0 = hn::LoadU(d, ptr + i);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, v0), v_ai, hn::Mul(v0, v_ar)), d, ptr + i);
        }
    }
    for (usize c = i / 2; c < n; ++c) {
        x[c] *= alpha;
    }
}

template <RealScalar R>
HWY_NOINLINE void AxpyRealOverlapFallback(usize n, R alpha, const R* x, R* y) {
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

template <RealScalar R>
void AxpyRealVec(usize n, R alpha, const R* x, R* y) {
    if (n == 0 || alpha == R(0)) return;
    if (x == y) {
        ScalRealVec(n, R(1) + alpha, y);
        return;
    }
    const bool disjoint = (reinterpret_cast<usize>(x + n) <= reinterpret_cast<usize>(y)) ||
                          (reinterpret_cast<usize>(y + n) <= reinterpret_cast<usize>(x));
    if (!disjoint) {
        AxpyRealOverlapFallback(n, alpha, x, y);
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    usize i = 0;
    const usize mis = reinterpret_cast<usize>(y) & usize{31};
    if (mis != 0 && (mis % sizeof(R)) == 0 && n >= 8 * lanes) {
        const usize peel = (usize{32} - mis) / sizeof(R);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < peel; ++i) y[i] += alpha * x[i];
    }
    if (n - i >= 4 * lanes) {
        usize blocks4 = (n - i) / (4 * lanes);
        const R* HWY_RESTRICT xp = x + i;
        R* HWY_RESTRICT yp = y + i;
        i += blocks4 * 4 * lanes;
        for (; blocks4 > 0; --blocks4, xp += 4 * lanes, yp += 4 * lanes) {
            auto vy0 = hn::LoadU(d, yp + 0 * lanes);
            auto vy1 = hn::LoadU(d, yp + 1 * lanes);
            auto vy2 = hn::LoadU(d, yp + 2 * lanes);
            auto vy3 = hn::LoadU(d, yp + 3 * lanes);
            const auto vx0 = hn::LoadU(d, xp + 0 * lanes);
            const auto vx1 = hn::LoadU(d, xp + 1 * lanes);
            const auto vx2 = hn::LoadU(d, xp + 2 * lanes);
            const auto vx3 = hn::LoadU(d, xp + 3 * lanes);
            vy0 = hn::MulAdd(vx0, va, vy0);
            vy1 = hn::MulAdd(vx1, va, vy1);
            vy2 = hn::MulAdd(vx2, va, vy2);
            vy3 = hn::MulAdd(vx3, va, vy3);
            hn::StoreU(vy0, d, yp + 0 * lanes);
            hn::StoreU(vy1, d, yp + 1 * lanes);
            hn::StoreU(vy2, d, yp + 2 * lanes);
            hn::StoreU(vy3, d, yp + 3 * lanes);
        }
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

template <ComplexScalar C, bool ConjX>
HWY_NOINLINE void AxpyComplexOverlapFallback(usize n, C alpha, const C* x, C* y) {
    for (usize c = 0; c < n; ++c) {
        if constexpr (ConjX) {
            y[c] += alpha * keel::conj(x[c]);
        } else {
            y[c] += alpha * x[c];
        }
    }
}

template <ComplexScalar C, bool ConjX>
void AxpyComplexVec(usize n, C alpha, const C* x, C* y) {
    using R = RealOf<C>;
    if (n == 0 || (alpha.real() == R(0) && alpha.imag() == R(0))) return;
    if (!ConjX && alpha.imag() == R(0)) {
        AxpyRealVec(n * 2, alpha.real(), reinterpret_cast<const R*>(x), reinterpret_cast<R*>(y));
        return;
    }
    if (x == y && !ConjX) {
        ScalComplexVec(n, C(R(1) + alpha.real(), alpha.imag()), y);
        return;
    }
    const bool disjoint = (reinterpret_cast<usize>(x + n) <= reinterpret_cast<usize>(y)) ||
                          (reinterpret_cast<usize>(y + n) <= reinterpret_cast<usize>(x));
    if (!disjoint) {
        AxpyComplexOverlapFallback<C, ConjX>(n, alpha, x, y);
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    usize c_idx = 0;
    const usize mis = reinterpret_cast<usize>(y) & usize{31};
    if constexpr (sizeof(C) == 16) {
        if (mis == usize{16} && n >= 4 * lanes) {
            y[0] += ConjX ? (alpha * keel::conj(x[0])) : (alpha * x[0]);
            c_idx = 1;
        }
    } else if (mis != 0 && (mis % sizeof(C)) == 0 && n >= 4 * lanes) {
        const usize peel = (usize{32} - mis) / sizeof(C);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; c_idx < peel; ++c_idx) {
            y[c_idx] += ConjX ? (alpha * keel::conj(x[c_idx])) : (alpha * x[c_idx]);
        }
    }
    const usize rem = (n - c_idx) * 2;
    const R* HWY_RESTRICT xrp = reinterpret_cast<const R*>(x + c_idx);
    R* HWY_RESTRICT yrp = reinterpret_cast<R*>(y + c_idx);
    usize i = 0;
    if (lanes >= 2) {
        const auto v_same = ConjX ? hn::OddEven(hn::Set(d, -alpha.real()), hn::Set(d, alpha.real()))
                                  : hn::Set(d, alpha.real());
        const auto v_cross = ConjX ? hn::Set(d, alpha.imag())
                                   : hn::OddEven(hn::Set(d, alpha.imag()), hn::Set(d, -alpha.imag()));
        if (rem >= 8 * lanes) {
            usize blocks8 = rem / (8 * lanes);
            i = blocks8 * 8 * lanes;
            for (; blocks8 > 0; --blocks8, xrp += 8 * lanes, yrp += 8 * lanes) {
                const auto vx0 = hn::LoadU(d, xrp + 0 * lanes);
                const auto vx1 = hn::LoadU(d, xrp + 1 * lanes);
                const auto vx2 = hn::LoadU(d, xrp + 2 * lanes);
                const auto vx3 = hn::LoadU(d, xrp + 3 * lanes);
                auto vy0 = hn::LoadU(d, yrp + 0 * lanes);
                auto vy1 = hn::LoadU(d, yrp + 1 * lanes);
                auto vy2 = hn::LoadU(d, yrp + 2 * lanes);
                auto vy3 = hn::LoadU(d, yrp + 3 * lanes);
                vy0 = hn::MulAdd(hn::Reverse2(d, vx0), v_cross, hn::MulAdd(vx0, v_same, vy0));
                vy1 = hn::MulAdd(hn::Reverse2(d, vx1), v_cross, hn::MulAdd(vx1, v_same, vy1));
                vy2 = hn::MulAdd(hn::Reverse2(d, vx2), v_cross, hn::MulAdd(vx2, v_same, vy2));
                vy3 = hn::MulAdd(hn::Reverse2(d, vx3), v_cross, hn::MulAdd(vx3, v_same, vy3));
                hn::StoreU(vy0, d, yrp + 0 * lanes);
                hn::StoreU(vy1, d, yrp + 1 * lanes);
                hn::StoreU(vy2, d, yrp + 2 * lanes);
                hn::StoreU(vy3, d, yrp + 3 * lanes);
                const auto vx4 = hn::LoadU(d, xrp + 4 * lanes);
                const auto vx5 = hn::LoadU(d, xrp + 5 * lanes);
                const auto vx6 = hn::LoadU(d, xrp + 6 * lanes);
                const auto vx7 = hn::LoadU(d, xrp + 7 * lanes);
                auto vy4 = hn::LoadU(d, yrp + 4 * lanes);
                auto vy5 = hn::LoadU(d, yrp + 5 * lanes);
                auto vy6 = hn::LoadU(d, yrp + 6 * lanes);
                auto vy7 = hn::LoadU(d, yrp + 7 * lanes);
                vy4 = hn::MulAdd(hn::Reverse2(d, vx4), v_cross, hn::MulAdd(vx4, v_same, vy4));
                vy5 = hn::MulAdd(hn::Reverse2(d, vx5), v_cross, hn::MulAdd(vx5, v_same, vy5));
                vy6 = hn::MulAdd(hn::Reverse2(d, vx6), v_cross, hn::MulAdd(vx6, v_same, vy6));
                vy7 = hn::MulAdd(hn::Reverse2(d, vx7), v_cross, hn::MulAdd(vx7, v_same, vy7));
                hn::StoreU(vy4, d, yrp + 4 * lanes);
                hn::StoreU(vy5, d, yrp + 5 * lanes);
                hn::StoreU(vy6, d, yrp + 6 * lanes);
                hn::StoreU(vy7, d, yrp + 7 * lanes);
            }
        }
        if (rem - i >= 4 * lanes) {
            const auto vx0 = hn::LoadU(d, xrp + 0 * lanes);
            const auto vx1 = hn::LoadU(d, xrp + 1 * lanes);
            const auto vx2 = hn::LoadU(d, xrp + 2 * lanes);
            const auto vx3 = hn::LoadU(d, xrp + 3 * lanes);
            auto vy0 = hn::LoadU(d, yrp + 0 * lanes);
            auto vy1 = hn::LoadU(d, yrp + 1 * lanes);
            auto vy2 = hn::LoadU(d, yrp + 2 * lanes);
            auto vy3 = hn::LoadU(d, yrp + 3 * lanes);
            vy0 = hn::MulAdd(hn::Reverse2(d, vx0), v_cross, hn::MulAdd(vx0, v_same, vy0));
            vy1 = hn::MulAdd(hn::Reverse2(d, vx1), v_cross, hn::MulAdd(vx1, v_same, vy1));
            vy2 = hn::MulAdd(hn::Reverse2(d, vx2), v_cross, hn::MulAdd(vx2, v_same, vy2));
            vy3 = hn::MulAdd(hn::Reverse2(d, vx3), v_cross, hn::MulAdd(vx3, v_same, vy3));
            hn::StoreU(vy0, d, yrp + 0 * lanes);
            hn::StoreU(vy1, d, yrp + 1 * lanes);
            hn::StoreU(vy2, d, yrp + 2 * lanes);
            hn::StoreU(vy3, d, yrp + 3 * lanes);
            xrp += 4 * lanes;
            yrp += 4 * lanes;
            i += 4 * lanes;
        }
        for (; i + lanes <= rem; i += lanes, xrp += lanes, yrp += lanes) {
            const auto vx0 = hn::LoadU(d, xrp);
            auto vy0 = hn::LoadU(d, yrp);
            vy0 = hn::MulAdd(hn::Reverse2(d, vx0), v_cross, hn::MulAdd(vx0, v_same, vy0));
            hn::StoreU(vy0, d, yrp);
        }
    }
    for (usize c = c_idx + i / 2; c < n; ++c) {
        if constexpr (ConjX) {
            y[c] += alpha * keel::conj(x[c]);
        } else {
            y[c] += alpha * x[c];
        }
    }
}

template <RealScalar R>
void AxpbyRealVec(usize n, R alpha, const R* x, R beta, R* y) {
    if (n == 0) return;
    if (alpha == R(0)) {
        ScalRealVec(n, beta, y);
        return;
    }
    if (beta == R(1)) {
        AxpyRealVec(n, alpha, x, y);
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    if (beta == R(0)) {
        usize i = 0;
        for (; i + 4 * lanes <= n; i += 4 * lanes) {
            hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 0 * lanes), va), d, y + i + 0 * lanes);
            hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 1 * lanes), va), d, y + i + 1 * lanes);
            hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 2 * lanes), va), d, y + i + 2 * lanes);
            hn::StoreU(hn::Mul(hn::LoadU(d, x + i + 3 * lanes), va), d, y + i + 3 * lanes);
        }
        for (; i + lanes <= n; i += lanes) {
            hn::StoreU(hn::Mul(hn::LoadU(d, x + i), va), d, y + i);
        }
        for (; i < n; ++i) y[i] = alpha * x[i];
        return;
    }
    const auto vb = hn::Set(d, beta);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 0 * lanes), va, hn::Mul(hn::LoadU(d, y + i + 0 * lanes), vb)), d,
                   y + i + 0 * lanes);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 1 * lanes), va, hn::Mul(hn::LoadU(d, y + i + 1 * lanes), vb)), d,
                   y + i + 1 * lanes);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 2 * lanes), va, hn::Mul(hn::LoadU(d, y + i + 2 * lanes), vb)), d,
                   y + i + 2 * lanes);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 3 * lanes), va, hn::Mul(hn::LoadU(d, y + i + 3 * lanes), vb)), d,
                   y + i + 3 * lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::Mul(hn::LoadU(d, y + i), vb)), d, y + i);
    }
    for (; i < n; ++i) {
        y[i] = alpha * x[i] + beta * y[i];
    }
}

template <ComplexScalar C>
void AxpbyComplexVec(usize n, C alpha, const C* x, C beta, C* y) {
    using R = RealOf<C>;
    if (n == 0) return;
    const bool a0 = (alpha.real() == R(0) && alpha.imag() == R(0));
    const bool b0 = (beta.real() == R(0) && beta.imag() == R(0));
    const bool b1 = (beta.real() == R(1) && beta.imag() == R(0));
    if (a0) {
        ScalComplexVec(n, beta, y);
        return;
    }
    if (b1) {
        AxpyComplexVec<C, false>(n, alpha, x, y);
        return;
    }
    if (alpha.imag() == R(0) && beta.imag() == R(0)) {
        AxpbyRealVec(n * 2, alpha.real(), reinterpret_cast<const R*>(x), beta.real(), reinterpret_cast<R*>(y));
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const usize count = n * 2;
    const R* xp = reinterpret_cast<const R*>(x);
    R* yp = reinterpret_cast<R*>(y);
    usize i = 0;
    if (lanes >= 2) {
        const auto v_ar = hn::Set(d, alpha.real());
        const auto v_ai = hn::OddEven(hn::Set(d, alpha.imag()), hn::Set(d, -alpha.imag()));
        if (b0) {
            for (; i + 4 * lanes <= count; i += 4 * lanes) {
                const auto vx0 = hn::LoadU(d, xp + i + 0 * lanes);
                const auto vx1 = hn::LoadU(d, xp + i + 1 * lanes);
                const auto vx2 = hn::LoadU(d, xp + i + 2 * lanes);
                const auto vx3 = hn::LoadU(d, xp + i + 3 * lanes);
                hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx0), v_ai, hn::Mul(vx0, v_ar)), d, yp + i + 0 * lanes);
                hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx1), v_ai, hn::Mul(vx1, v_ar)), d, yp + i + 1 * lanes);
                hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx2), v_ai, hn::Mul(vx2, v_ar)), d, yp + i + 2 * lanes);
                hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx3), v_ai, hn::Mul(vx3, v_ar)), d, yp + i + 3 * lanes);
            }
            for (; i + lanes <= count; i += lanes) {
                const auto vx = hn::LoadU(d, xp + i);
                const auto res = hn::MulAdd(hn::Reverse2(d, vx), v_ai, hn::Mul(vx, v_ar));
                hn::StoreU(res, d, yp + i);
            }
        } else {
            const auto v_br = hn::Set(d, beta.real());
            const auto v_bi = hn::OddEven(hn::Set(d, beta.imag()), hn::Set(d, -beta.imag()));
            for (; i + 4 * lanes <= count; i += 4 * lanes) {
                const auto vx0 = hn::LoadU(d, xp + i + 0 * lanes);
                const auto vy0 = hn::LoadU(d, yp + i + 0 * lanes);
                const auto vx1 = hn::LoadU(d, xp + i + 1 * lanes);
                const auto vy1 = hn::LoadU(d, yp + i + 1 * lanes);
                const auto vx2 = hn::LoadU(d, xp + i + 2 * lanes);
                const auto vy2 = hn::LoadU(d, yp + i + 2 * lanes);
                const auto vx3 = hn::LoadU(d, xp + i + 3 * lanes);
                const auto vy3 = hn::LoadU(d, yp + i + 3 * lanes);
                auto r0 = hn::MulAdd(hn::Reverse2(d, vy0), v_bi, hn::Mul(vy0, v_br));
                auto r1 = hn::MulAdd(hn::Reverse2(d, vy1), v_bi, hn::Mul(vy1, v_br));
                auto r2 = hn::MulAdd(hn::Reverse2(d, vy2), v_bi, hn::Mul(vy2, v_br));
                auto r3 = hn::MulAdd(hn::Reverse2(d, vy3), v_bi, hn::Mul(vy3, v_br));
                r0 = hn::MulAdd(hn::Reverse2(d, vx0), v_ai, hn::MulAdd(vx0, v_ar, r0));
                r1 = hn::MulAdd(hn::Reverse2(d, vx1), v_ai, hn::MulAdd(vx1, v_ar, r1));
                r2 = hn::MulAdd(hn::Reverse2(d, vx2), v_ai, hn::MulAdd(vx2, v_ar, r2));
                r3 = hn::MulAdd(hn::Reverse2(d, vx3), v_ai, hn::MulAdd(vx3, v_ar, r3));
                hn::StoreU(r0, d, yp + i + 0 * lanes);
                hn::StoreU(r1, d, yp + i + 1 * lanes);
                hn::StoreU(r2, d, yp + i + 2 * lanes);
                hn::StoreU(r3, d, yp + i + 3 * lanes);
            }
            for (; i + lanes <= count; i += lanes) {
                const auto vx = hn::LoadU(d, xp + i);
                const auto vy = hn::LoadU(d, yp + i);
                auto res = hn::MulAdd(hn::Reverse2(d, vy), v_bi, hn::Mul(vy, v_br));
                res = hn::MulAdd(vx, v_ar, res);
                res = hn::MulAdd(hn::Reverse2(d, vx), v_ai, res);
                hn::StoreU(res, d, yp + i);
            }
        }
    }
    for (usize c = i / 2; c < n; ++c) {
        y[c] = b0 ? (alpha * x[c]) : (alpha * x[c] + beta * y[c]);
    }
}

template <RealScalar R>
R DotRealVec(usize n, const R* x, const R* y) {
    if (n == 0) return R(0);
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    R peel_sum = R(0);
    usize i = 0;
    const usize mis = reinterpret_cast<usize>(x) & usize{31};
    if (mis != 0 && (mis % sizeof(R)) == 0 && n >= 8 * lanes) {
        const usize peel = (usize{32} - mis) / sizeof(R);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < peel; ++i) peel_sum += x[i] * y[i];
    }
    auto acc0 = hn::Zero(d);
    auto acc1 = hn::Zero(d);
    auto acc2 = hn::Zero(d);
    auto acc3 = hn::Zero(d);
    auto acc4 = hn::Zero(d);
    auto acc5 = hn::Zero(d);
    auto acc6 = hn::Zero(d);
    auto acc7 = hn::Zero(d);
    if (n - i >= 8 * lanes) {
        usize blocks = (n - i) / (8 * lanes);
        const R* xp = x + i;
        const R* yp = y + i;
        i += blocks * 8 * lanes;
        for (; blocks > 0; --blocks, xp += 8 * lanes, yp += 8 * lanes) {
            acc0 = hn::MulAdd(hn::LoadU(d, xp + 0 * lanes), hn::LoadU(d, yp + 0 * lanes), acc0);
            acc1 = hn::MulAdd(hn::LoadU(d, xp + 1 * lanes), hn::LoadU(d, yp + 1 * lanes), acc1);
            acc2 = hn::MulAdd(hn::LoadU(d, xp + 2 * lanes), hn::LoadU(d, yp + 2 * lanes), acc2);
            acc3 = hn::MulAdd(hn::LoadU(d, xp + 3 * lanes), hn::LoadU(d, yp + 3 * lanes), acc3);
            acc4 = hn::MulAdd(hn::LoadU(d, xp + 4 * lanes), hn::LoadU(d, yp + 4 * lanes), acc4);
            acc5 = hn::MulAdd(hn::LoadU(d, xp + 5 * lanes), hn::LoadU(d, yp + 5 * lanes), acc5);
            acc6 = hn::MulAdd(hn::LoadU(d, xp + 6 * lanes), hn::LoadU(d, yp + 6 * lanes), acc6);
            acc7 = hn::MulAdd(hn::LoadU(d, xp + 7 * lanes), hn::LoadU(d, yp + 7 * lanes), acc7);
        }
    }
    acc0 = hn::Add(hn::Add(hn::Add(acc0, acc4), hn::Add(acc1, acc5)),
                   hn::Add(hn::Add(acc2, acc6), hn::Add(acc3, acc7)));
    for (; i + lanes <= n; i += lanes) {
        acc0 = hn::MulAdd(hn::LoadU(d, x + i), hn::LoadU(d, y + i), acc0);
    }
    R total = peel_sum + hn::ReduceSum(d, acc0);
    for (; i < n; ++i) {
        total += x[i] * y[i];
    }
    return total;
}

f64 DsdotVec(usize n, const f32* x, const f32* y) {
    if (n == 0) return 0.0;
    const hn::ScalableTag<f64> df64;
    const hn::Rebind<f32, decltype(df64)> df32;
    const usize lanes = hn::Lanes(df64);
    auto acc0 = hn::Zero(df64);
    auto acc1 = hn::Zero(df64);
    auto acc2 = hn::Zero(df64);
    auto acc3 = hn::Zero(df64);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto x0 = hn::PromoteTo(df64, hn::LoadU(df32, x + i + 0 * lanes));
        const auto y0 = hn::PromoteTo(df64, hn::LoadU(df32, y + i + 0 * lanes));
        acc0 = hn::MulAdd(x0, y0, acc0);
        const auto x1 = hn::PromoteTo(df64, hn::LoadU(df32, x + i + 1 * lanes));
        const auto y1 = hn::PromoteTo(df64, hn::LoadU(df32, y + i + 1 * lanes));
        acc1 = hn::MulAdd(x1, y1, acc1);
        const auto x2 = hn::PromoteTo(df64, hn::LoadU(df32, x + i + 2 * lanes));
        const auto y2 = hn::PromoteTo(df64, hn::LoadU(df32, y + i + 2 * lanes));
        acc2 = hn::MulAdd(x2, y2, acc2);
        const auto x3 = hn::PromoteTo(df64, hn::LoadU(df32, x + i + 3 * lanes));
        const auto y3 = hn::PromoteTo(df64, hn::LoadU(df32, y + i + 3 * lanes));
        acc3 = hn::MulAdd(x3, y3, acc3);
    }
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::PromoteTo(df64, hn::LoadU(df32, x + i));
        const auto vy = hn::PromoteTo(df64, hn::LoadU(df32, y + i));
        acc0 = hn::MulAdd(vx, vy, acc0);
    }
    f64 total = hn::ReduceSum(df64, hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3)));
    for (; i < n; ++i) {
        total += as<f64>(x[i]) * as<f64>(y[i]);
    }
    return total;
}

template <ComplexScalar C, bool ConjX>
C DotComplexVec(usize n, const C* x, const C* y) {
    using R = RealOf<C>;
    if (n == 0) return C(R(0), R(0));
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    R re = R(0);
    R im = R(0);
    usize c_idx = 0;
    const usize mis = reinterpret_cast<usize>(x) & usize{31};
    auto add_peel = [&](usize c) HWY_ATTR {
        const R xr = x[c].real(), xi = x[c].imag();
        const R yr = y[c].real(), yi = y[c].imag();
        if constexpr (ConjX) {
            re += xr * yr + xi * yi;
            im += xr * yi - xi * yr;
        } else {
            re += xr * yr - xi * yi;
            im += xr * yi + xi * yr;
        }
    };
    if constexpr (sizeof(C) == 16) {
        if (mis == usize{16} && n >= 4 * lanes) {
            add_peel(0);
            c_idx = 1;
        }
    } else if (mis != 0 && (mis % sizeof(C)) == 0 && n >= 4 * lanes) {
        const usize peel = (usize{32} - mis) / sizeof(C);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; c_idx < peel; ++c_idx) add_peel(c_idx);
    }
    const usize rem = (n - c_idx) * 2;
    const R* xp = reinterpret_cast<const R*>(x + c_idx);
    const R* yp = reinterpret_cast<const R*>(y + c_idx);
    usize i = 0;
    if (lanes >= 2) {
        auto same0 = hn::Zero(d), same1 = hn::Zero(d), same2 = hn::Zero(d), same3 = hn::Zero(d);
        auto cross0 = hn::Zero(d), cross1 = hn::Zero(d), cross2 = hn::Zero(d), cross3 = hn::Zero(d);
        if (rem >= 4 * lanes) {
            usize blocks = rem / (4 * lanes);
            const R* xp_b = xp;
            const R* yp_b = yp;
            i = blocks * 4 * lanes;
            for (; blocks > 0; --blocks, xp_b += 4 * lanes, yp_b += 4 * lanes) {
                const auto vx0 = hn::LoadU(d, xp_b + 0 * lanes), vy0 = hn::LoadU(d, yp_b + 0 * lanes);
                const auto vx1 = hn::LoadU(d, xp_b + 1 * lanes), vy1 = hn::LoadU(d, yp_b + 1 * lanes);
                const auto vx2 = hn::LoadU(d, xp_b + 2 * lanes), vy2 = hn::LoadU(d, yp_b + 2 * lanes);
                const auto vx3 = hn::LoadU(d, xp_b + 3 * lanes), vy3 = hn::LoadU(d, yp_b + 3 * lanes);
                same0 = hn::MulAdd(vx0, vy0, same0);
                cross0 = hn::MulAdd(vx0, hn::Reverse2(d, vy0), cross0);
                same1 = hn::MulAdd(vx1, vy1, same1);
                cross1 = hn::MulAdd(vx1, hn::Reverse2(d, vy1), cross1);
                same2 = hn::MulAdd(vx2, vy2, same2);
                cross2 = hn::MulAdd(vx2, hn::Reverse2(d, vy2), cross2);
                same3 = hn::MulAdd(vx3, vy3, same3);
                cross3 = hn::MulAdd(vx3, hn::Reverse2(d, vy3), cross3);
            }
        }
        for (; i + lanes <= rem; i += lanes) {
            const auto vx0 = hn::LoadU(d, xp + i);
            const auto vy0 = hn::LoadU(d, yp + i);
            same0 = hn::MulAdd(vx0, vy0, same0);
            cross0 = hn::MulAdd(vx0, hn::Reverse2(d, vy0), cross0);
        }
        const auto same_all = hn::Add(hn::Add(same0, same1), hn::Add(same2, same3));
        const auto cross_all = hn::Add(hn::Add(cross0, cross1), hn::Add(cross2, cross3));
        const auto alt_sign = hn::OddEven(hn::Set(d, R(-1)), hn::Set(d, R(1)));
        if constexpr (ConjX) {
            re += hn::ReduceSum(d, same_all);
            im += hn::ReduceSum(d, hn::Mul(cross_all, alt_sign));
        } else {
            re += hn::ReduceSum(d, hn::Mul(same_all, alt_sign));
            im += hn::ReduceSum(d, cross_all);
        }
    }
    for (usize c = c_idx + i / 2; c < n; ++c) {
        add_peel(c);
    }
    return C(re, im);
}

template <RealScalar R>
R Nrm2RealVec(usize count, const R* x) {
    if (count == 0) return R(0);
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);

    constexpr R kSafeMin = IsSame<R, f32> ? R(1e-14f) : R(1e-145);
    constexpr R kSafeMax = IsSame<R, f32> ? R(1e14f) : R(1e145);
    constexpr usize kBlock = 4096;

    R total_scale = R(0);
    R total_ssq = R(1);
    bool has_inf = false;
    bool has_nan = false;

    for (usize blk = 0; blk < count; blk += kBlock) {
        const usize end = (blk + kBlock < count) ? (blk + kBlock) : count;
        auto s0 = hn::Zero(d);
        auto s1 = hn::Zero(d);
        auto s2 = hn::Zero(d);
        auto s3 = hn::Zero(d);
        auto m0 = hn::Zero(d);
        auto m1 = hn::Zero(d);
        auto m2 = hn::Zero(d);
        auto m3 = hn::Zero(d);
        usize i = blk;
        for (; i + 4 * lanes <= end; i += 4 * lanes) {
            const auto v0 = hn::LoadU(d, x + i + 0 * lanes);
            const auto v1 = hn::LoadU(d, x + i + 1 * lanes);
            const auto v2 = hn::LoadU(d, x + i + 2 * lanes);
            const auto v3 = hn::LoadU(d, x + i + 3 * lanes);
            s0 = hn::MulAdd(v0, v0, s0);
            s1 = hn::MulAdd(v1, v1, s1);
            s2 = hn::MulAdd(v2, v2, s2);
            s3 = hn::MulAdd(v3, v3, s3);
            m0 = hn::Max(m0, hn::Abs(v0));
            m1 = hn::Max(m1, hn::Abs(v1));
            m2 = hn::Max(m2, hn::Abs(v2));
            m3 = hn::Max(m3, hn::Abs(v3));
        }
        for (; i + lanes <= end; i += lanes) {
            const auto v0 = hn::LoadU(d, x + i);
            s0 = hn::MulAdd(v0, v0, s0);
            m0 = hn::Max(m0, hn::Abs(v0));
        }
        R block_sum = hn::ReduceSum(d, hn::Add(hn::Add(s0, s1), hn::Add(s2, s3)));
        R block_max = hn::ReduceMax(d, hn::Max(hn::Max(m0, m1), hn::Max(m2, m3)));
        for (; i < end; ++i) {
            const R v = x[i];
            const R av = keel::abs(v);
            block_sum += v * v;
            if (keel::is_nan(av) || av > block_max) {
                block_max = av;
            }
        }
        if (keel::is_finite(block_sum) && keel::is_finite(block_max) &&
            (block_max == R(0) || (block_max >= kSafeMin && block_max <= kSafeMax))) {
            blas1_scalar::combine_ssq(total_scale, total_ssq, R(1), block_sum);
        } else {
            blas1_scalar::lassq_range(x, blk, end, total_scale, total_ssq, has_inf, has_nan);
        }
    }

    if (has_nan) return Limits<R>::quiet_nan();
    if (has_inf) return Limits<R>::infinity();
    if (total_scale == R(0)) return R(0);
    return total_scale * keel::sqrt(total_ssq);
}

template <RealScalar R>
R AsumRealVec(usize count, const R* x) {
    if (count == 0) return R(0);
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    R peel_sum = R(0);
    usize i = 0;
    const usize mis = reinterpret_cast<usize>(x) & usize{31};
    if (mis != 0 && (mis % sizeof(R)) == 0 && count >= 8 * lanes) {
        const usize peel = (usize{32} - mis) / sizeof(R);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < peel; ++i) peel_sum += keel::abs(x[i]);
    }
    auto a0 = hn::Zero(d);
    auto a1 = hn::Zero(d);
    auto a2 = hn::Zero(d);
    auto a3 = hn::Zero(d);
    auto a4 = hn::Zero(d);
    auto a5 = hn::Zero(d);
    auto a6 = hn::Zero(d);
    auto a7 = hn::Zero(d);
    if (count - i >= 8 * lanes) {
        usize blocks = (count - i) / (8 * lanes);
        const R* xp = x + i;
        i += blocks * 8 * lanes;
        for (; blocks > 0; --blocks, xp += 8 * lanes) {
            a0 = hn::Add(a0, hn::Abs(hn::LoadU(d, xp + 0 * lanes)));
            a1 = hn::Add(a1, hn::Abs(hn::LoadU(d, xp + 1 * lanes)));
            a2 = hn::Add(a2, hn::Abs(hn::LoadU(d, xp + 2 * lanes)));
            a3 = hn::Add(a3, hn::Abs(hn::LoadU(d, xp + 3 * lanes)));
            a4 = hn::Add(a4, hn::Abs(hn::LoadU(d, xp + 4 * lanes)));
            a5 = hn::Add(a5, hn::Abs(hn::LoadU(d, xp + 5 * lanes)));
            a6 = hn::Add(a6, hn::Abs(hn::LoadU(d, xp + 6 * lanes)));
            a7 = hn::Add(a7, hn::Abs(hn::LoadU(d, xp + 7 * lanes)));
        }
    }
    a0 = hn::Add(hn::Add(hn::Add(a0, a4), hn::Add(a1, a5)),
                 hn::Add(hn::Add(a2, a6), hn::Add(a3, a7)));
    for (; i + lanes <= count; i += lanes) {
        a0 = hn::Add(a0, hn::Abs(hn::LoadU(d, x + i)));
    }
    R total = peel_sum + hn::ReduceSum(d, a0);
    for (; i < count; ++i) {
        total += keel::abs(x[i]);
    }
    return total;
}

template <RealScalar R>
R SumRealVec(usize count, const R* x) {
    if (count == 0) return R(0);
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    auto s0 = hn::Zero(d);
    auto s1 = hn::Zero(d);
    auto s2 = hn::Zero(d);
    auto s3 = hn::Zero(d);
    usize i = 0;
    for (; i + 4 * lanes <= count; i += 4 * lanes) {
        s0 = hn::Add(s0, hn::LoadU(d, x + i + 0 * lanes));
        s1 = hn::Add(s1, hn::LoadU(d, x + i + 1 * lanes));
        s2 = hn::Add(s2, hn::LoadU(d, x + i + 2 * lanes));
        s3 = hn::Add(s3, hn::LoadU(d, x + i + 3 * lanes));
    }
    for (; i + lanes <= count; i += lanes) {
        s0 = hn::Add(s0, hn::LoadU(d, x + i));
    }
    R total = hn::ReduceSum(d, hn::Add(hn::Add(s0, s1), hn::Add(s2, s3)));
    for (; i < count; ++i) {
        total += x[i];
    }
    return total;
}

template <typename T, bool FindMax>
usize IamaxIaminVec(usize n, const T* x) {
    if (n <= 1) return 0;
    using R = RealOf<T>;
    R best_val = blas1_scalar::norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;

    const hn::ScalableTag<R> d;
    const hn::RebindToUnsigned<decltype(d)> du;
    using TU = hn::TFromD<decltype(du)>;
    const usize lanes = hn::Lanes(d);
    if (lanes > 64) {
        return FindMax ? blas1_scalar::iamax_unit(n, x) : blas1_scalar::iamin_unit(n, x);
    }

    constexpr usize kMaxChunk = usize{1} << 30;
    for (usize base = 0; base < n; base += kMaxChunk) {
        const usize rem = n - base;
        const usize chunk = (rem < kMaxChunk) ? rem : kMaxChunk;

        auto v_best_val = hn::Set(d, best_val);
        auto v_best_idx = hn::Set(du, as<TU>(0));
        bool chunk_improved = false;

        auto v_idx = hn::Iota(du, as<TU>(0));
        const auto v_step = hn::Set(du, as<TU>(lanes));

        usize i = 0;
        for (; i + lanes <= chunk; i += lanes) {
            hn::Vec<decltype(d)> v_mag;
            if constexpr (ScalarTraits<T>::kIsComplex) {
                hn::Vec<decltype(d)> vr;
                hn::Vec<decltype(d)> vi;
                hn::LoadInterleaved2(d, reinterpret_cast<const R*>(x + base + i), vr, vi);
                v_mag = hn::Add(hn::Abs(vr), hn::Abs(vi));
            } else {
                v_mag = hn::Abs(hn::LoadU(d, x + base + i));
            }
            const auto mask = FindMax ? hn::Gt(v_mag, v_best_val) : hn::Lt(v_mag, v_best_val);
            v_best_val = hn::IfThenElse(mask, v_mag, v_best_val);
            v_best_idx = hn::IfThenElse(hn::RebindMask(du, mask), v_idx, v_best_idx);
            v_idx = hn::Add(v_idx, v_step);
            chunk_improved = true;
        }

        if (chunk_improved) {
            alignas(64) R val_buf[64];
            alignas(64) TU idx_buf[64];
            hn::Store(v_best_val, d, val_buf);
            hn::Store(v_best_idx, du, idx_buf);
            for (usize k = 0; k < lanes; ++k) {
                const R cand_val = val_buf[k];
                const usize cand_idx = base + as<usize>(idx_buf[k]);
                const bool strictly_better = FindMax ? (cand_val > best_val) : (cand_val < best_val);
                if (strictly_better || (cand_val == best_val && cand_idx < best_idx)) {
                    best_val = cand_val;
                    best_idx = cand_idx;
                }
            }
        }

        for (; i < chunk; ++i) {
            const R cand_val = blas1_scalar::norm1(x[base + i]);
            const bool better = FindMax ? (cand_val > best_val) : (cand_val < best_val);
            if (better) {
                best_val = cand_val;
                best_idx = base + i;
            }
        }
    }
    return best_idx;
}

template <RealScalar R>
void RotRealVec(usize count, R* x, R* y, R c, R s) {
    if (count == 0 || (c == R(1) && s == R(0))) return;
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const auto vc = hn::Set(d, c);
    const auto vs = hn::Set(d, s);
    usize i = 0;
    if (count >= 8192) {
        const bool disjoint = (reinterpret_cast<usize>(x + count) <= reinterpret_cast<usize>(y)) ||
                              (reinterpret_cast<usize>(y + count) <= reinterpret_cast<usize>(x));
        if (disjoint) {
            usize blocks = count / (4 * lanes);
            R* HWY_RESTRICT xp = x;
            R* HWY_RESTRICT yp = y;
            i = blocks * 4 * lanes;
            for (; blocks > 0; --blocks, xp += 4 * lanes, yp += 4 * lanes) {
                hwy::Prefetch(xp + 16 * lanes);
                hwy::Prefetch(yp + 16 * lanes);
                const auto x0 = hn::LoadU(d, xp + 0 * lanes);
                const auto y0 = hn::LoadU(d, yp + 0 * lanes);
                const auto x1 = hn::LoadU(d, xp + 1 * lanes);
                const auto y1 = hn::LoadU(d, yp + 1 * lanes);
                const auto x2 = hn::LoadU(d, xp + 2 * lanes);
                const auto y2 = hn::LoadU(d, yp + 2 * lanes);
                const auto x3 = hn::LoadU(d, xp + 3 * lanes);
                const auto y3 = hn::LoadU(d, yp + 3 * lanes);
                hn::StoreU(hn::MulAdd(y0, vs, hn::Mul(x0, vc)), d, xp + 0 * lanes);
                hn::StoreU(hn::NegMulAdd(x0, vs, hn::Mul(y0, vc)), d, yp + 0 * lanes);
                hn::StoreU(hn::MulAdd(y1, vs, hn::Mul(x1, vc)), d, xp + 1 * lanes);
                hn::StoreU(hn::NegMulAdd(x1, vs, hn::Mul(y1, vc)), d, yp + 1 * lanes);
                hn::StoreU(hn::MulAdd(y2, vs, hn::Mul(x2, vc)), d, xp + 2 * lanes);
                hn::StoreU(hn::NegMulAdd(x2, vs, hn::Mul(y2, vc)), d, yp + 2 * lanes);
                hn::StoreU(hn::MulAdd(y3, vs, hn::Mul(x3, vc)), d, xp + 3 * lanes);
                hn::StoreU(hn::NegMulAdd(x3, vs, hn::Mul(y3, vc)), d, yp + 3 * lanes);
            }
        }
    }
    for (; i + 2 * lanes <= count; i += 2 * lanes) {
        const auto x0 = hn::LoadU(d, x + i + 0 * lanes);
        const auto y0 = hn::LoadU(d, y + i + 0 * lanes);
        const auto x1 = hn::LoadU(d, x + i + 1 * lanes);
        const auto y1 = hn::LoadU(d, y + i + 1 * lanes);
        hn::StoreU(hn::MulAdd(y0, vs, hn::Mul(x0, vc)), d, x + i + 0 * lanes);
        hn::StoreU(hn::NegMulAdd(x0, vs, hn::Mul(y0, vc)), d, y + i + 0 * lanes);
        hn::StoreU(hn::MulAdd(y1, vs, hn::Mul(x1, vc)), d, x + i + 1 * lanes);
        hn::StoreU(hn::NegMulAdd(x1, vs, hn::Mul(y1, vc)), d, y + i + 1 * lanes);
    }
    for (; i + lanes <= count; i += lanes) {
        const auto x0 = hn::LoadU(d, x + i);
        const auto y0 = hn::LoadU(d, y + i);
        hn::StoreU(hn::MulAdd(y0, vs, hn::Mul(x0, vc)), d, x + i);
        hn::StoreU(hn::NegMulAdd(x0, vs, hn::Mul(y0, vc)), d, y + i);
    }
    for (; i < count; ++i) {
        const R xi = x[i];
        const R yi = y[i];
        x[i] = c * xi + s * yi;
        y[i] = c * yi - s * xi;
    }
}

template <ComplexScalar C>
void RotComplexVec(usize n, C* x, C* y, RealOf<C> c, C s) {
    using R = RealOf<C>;
    if (n == 0 || (c == R(1) && s.real() == R(0) && s.imag() == R(0))) return;
    if (s.imag() == R(0)) {
        RotRealVec(n * 2, reinterpret_cast<R*>(x), reinterpret_cast<R*>(y), c, s.real());
        return;
    }
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const usize count = n * 2;
    R* xp = reinterpret_cast<R*>(x);
    R* yp = reinterpret_cast<R*>(y);
    usize i = 0;
    if (lanes >= 2) {
        const auto vc = hn::Set(d, c);
        const auto vsr = hn::Set(d, s.real());
        const auto vnsr = hn::Set(d, -s.real());
        const auto vsi = hn::OddEven(hn::Set(d, s.imag()), hn::Set(d, -s.imag()));
        // -conj(s) = (-sr, +si) -> real part: -sr*xr - si*xi, imag part: -sr*xi + si*xr
        // so cross term multiplier is [-si, +si] == vsi as well!
        for (; i + 2 * lanes <= count; i += 2 * lanes) {
            const auto vx0 = hn::LoadU(d, xp + i);
            const auto vy0 = hn::LoadU(d, yp + i);
            const auto vx1 = hn::LoadU(d, xp + i + lanes);
            const auto vy1 = hn::LoadU(d, yp + i + lanes);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, vy0), vsi, hn::MulAdd(vy0, vsr, hn::Mul(vx0, vc))), d, xp + i);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx0), vsi, hn::MulAdd(vx0, vnsr, hn::Mul(vy0, vc))), d, yp + i);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, vy1), vsi, hn::MulAdd(vy1, vsr, hn::Mul(vx1, vc))), d,
                       xp + i + lanes);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx1), vsi, hn::MulAdd(vx1, vnsr, hn::Mul(vy1, vc))), d,
                       yp + i + lanes);
        }
        for (; i + lanes <= count; i += lanes) {
            const auto vx = hn::LoadU(d, xp + i);
            const auto vy = hn::LoadU(d, yp + i);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, vy), vsi, hn::MulAdd(vy, vsr, hn::Mul(vx, vc))), d, xp + i);
            hn::StoreU(hn::MulAdd(hn::Reverse2(d, vx), vsi, hn::MulAdd(vx, vnsr, hn::Mul(vy, vc))), d, yp + i);
        }
    }
    const C s_conj = keel::conj(s);
    for (usize k = i / 2; k < n; ++k) {
        const C xk = x[k];
        const C yk = y[k];
        x[k] = c * xk + s * yk;
        y[k] = c * yk - s_conj * xk;
    }
}

template <RealScalar R>
void RotmRealVec(usize n, R* x, R* y, const R* param) {
    if (n == 0) return;
    const R flag = param[0];
    if (flag < R(-1)) return;
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    if (flag < R(0)) {
        const auto vh11 = hn::Set(d, param[1]);
        const auto vh21 = hn::Set(d, param[2]);
        const auto vh12 = hn::Set(d, param[3]);
        const auto vh22 = hn::Set(d, param[4]);
        for (; i + lanes <= n; i += lanes) {
            const auto vx = hn::LoadU(d, x + i);
            const auto vy = hn::LoadU(d, y + i);
            hn::StoreU(hn::MulAdd(vy, vh12, hn::Mul(vx, vh11)), d, x + i);
            hn::StoreU(hn::MulAdd(vx, vh21, hn::Mul(vy, vh22)), d, y + i);
        }
        const R h11 = param[1];
        const R h21 = param[2];
        const R h12 = param[3];
        const R h22 = param[4];
        for (; i < n; ++i) {
            const R w = x[i];
            const R z = y[i];
            x[i] = w * h11 + z * h12;
            y[i] = w * h21 + z * h22;
        }
    } else if (flag == R(0)) {
        const auto vh21 = hn::Set(d, param[2]);
        const auto vh12 = hn::Set(d, param[3]);
        for (; i + lanes <= n; i += lanes) {
            const auto vx = hn::LoadU(d, x + i);
            const auto vy = hn::LoadU(d, y + i);
            hn::StoreU(hn::MulAdd(vy, vh12, vx), d, x + i);
            hn::StoreU(hn::MulAdd(vx, vh21, vy), d, y + i);
        }
        const R h21 = param[2];
        const R h12 = param[3];
        for (; i < n; ++i) {
            const R w = x[i];
            const R z = y[i];
            x[i] = w + z * h12;
            y[i] = w * h21 + z;
        }
    } else {
        const auto vh11 = hn::Set(d, param[1]);
        const auto vh22 = hn::Set(d, param[4]);
        for (; i + lanes <= n; i += lanes) {
            const auto vx = hn::LoadU(d, x + i);
            const auto vy = hn::LoadU(d, y + i);
            hn::StoreU(hn::MulAdd(vx, vh11, vy), d, x + i);
            hn::StoreU(hn::MulSub(vy, vh22, vx), d, y + i);
        }
        const R h11 = param[1];
        const R h22 = param[4];
        for (; i < n; ++i) {
            const R w = x[i];
            const R z = y[i];
            x[i] = w * h11 + z;
            y[i] = -w + z * h22;
        }
    }
}

// Concrete non-template kernels for HWY_EXPORT
void SwapF32Kernel(usize n, f32* x, f32* y) { SwapRealVec(n, x, y); }
void SwapF64Kernel(usize n, f64* x, f64* y) { SwapRealVec(n, x, y); }
void SwapC32Kernel(usize n, c32* x, c32* y) { SwapRealVec(n * 2, reinterpret_cast<f32*>(x), reinterpret_cast<f32*>(y)); }
void SwapC64Kernel(usize n, c64* x, c64* y) { SwapRealVec(n * 2, reinterpret_cast<f64*>(x), reinterpret_cast<f64*>(y)); }

void ScalF32Kernel(usize n, f32 alpha, f32* x) { ScalRealVec(n, alpha, x); }
void ScalF64Kernel(usize n, f64 alpha, f64* x) { ScalRealVec(n, alpha, x); }
void ScalC32Kernel(usize n, c32 alpha, c32* x) { ScalComplexVec(n, alpha, x); }
void ScalC64Kernel(usize n, c64 alpha, c64* x) { ScalComplexVec(n, alpha, x); }
void ScalC32RealKernel(usize n, f32 alpha, c32* x) { ScalRealVec(n * 2, alpha, reinterpret_cast<f32*>(x)); }
void ScalC64RealKernel(usize n, f64 alpha, c64* x) { ScalRealVec(n * 2, alpha, reinterpret_cast<f64*>(x)); }

void AxpyF32Kernel(usize n, f32 alpha, const f32* x, f32* y) { AxpyRealVec(n, alpha, x, y); }
void AxpyF64Kernel(usize n, f64 alpha, const f64* x, f64* y) { AxpyRealVec(n, alpha, x, y); }
void AxpyC32Kernel(usize n, c32 alpha, const c32* x, c32* y) { AxpyComplexVec<c32, false>(n, alpha, x, y); }
void AxpyC64Kernel(usize n, c64 alpha, const c64* x, c64* y) { AxpyComplexVec<c64, false>(n, alpha, x, y); }
void AxpycC32Kernel(usize n, c32 alpha, const c32* x, c32* y) { AxpyComplexVec<c32, true>(n, alpha, x, y); }
void AxpycC64Kernel(usize n, c64 alpha, const c64* x, c64* y) { AxpyComplexVec<c64, true>(n, alpha, x, y); }

void AxpbyF32Kernel(usize n, f32 alpha, const f32* x, f32 beta, f32* y) { AxpbyRealVec(n, alpha, x, beta, y); }
void AxpbyF64Kernel(usize n, f64 alpha, const f64* x, f64 beta, f64* y) { AxpbyRealVec(n, alpha, x, beta, y); }
void AxpbyC32Kernel(usize n, c32 alpha, const c32* x, c32 beta, c32* y) { AxpbyComplexVec(n, alpha, x, beta, y); }
void AxpbyC64Kernel(usize n, c64 alpha, const c64* x, c64 beta, c64* y) { AxpbyComplexVec(n, alpha, x, beta, y); }

f32 DotF32Kernel(usize n, const f32* x, const f32* y) { return DotRealVec(n, x, y); }
f64 DotF64Kernel(usize n, const f64* x, const f64* y) { return DotRealVec(n, x, y); }
f64 DsdotKernel(usize n, const f32* x, const f32* y) { return DsdotVec(n, x, y); }
c32 DotcC32Kernel(usize n, const c32* x, const c32* y) { return DotComplexVec<c32, true>(n, x, y); }
c64 DotcC64Kernel(usize n, const c64* x, const c64* y) { return DotComplexVec<c64, true>(n, x, y); }
c32 DotuC32Kernel(usize n, const c32* x, const c32* y) { return DotComplexVec<c32, false>(n, x, y); }
c64 DotuC64Kernel(usize n, const c64* x, const c64* y) { return DotComplexVec<c64, false>(n, x, y); }

f32 Nrm2F32Kernel(usize n, const f32* x) { return Nrm2RealVec(n, x); }
f64 Nrm2F64Kernel(usize n, const f64* x) { return Nrm2RealVec(n, x); }
f32 Nrm2C32Kernel(usize n, const c32* x) { return Nrm2RealVec(n * 2, reinterpret_cast<const f32*>(x)); }
f64 Nrm2C64Kernel(usize n, const c64* x) { return Nrm2RealVec(n * 2, reinterpret_cast<const f64*>(x)); }

f32 AsumF32Kernel(usize n, const f32* x) { return AsumRealVec(n, x); }
f64 AsumF64Kernel(usize n, const f64* x) { return AsumRealVec(n, x); }
f32 AsumC32Kernel(usize n, const c32* x) { return AsumRealVec(n * 2, reinterpret_cast<const f32*>(x)); }
f64 AsumC64Kernel(usize n, const c64* x) { return AsumRealVec(n * 2, reinterpret_cast<const f64*>(x)); }

f32 SumF32Kernel(usize n, const f32* x) { return SumRealVec(n, x); }
f64 SumF64Kernel(usize n, const f64* x) { return SumRealVec(n, x); }
f32 SumC32Kernel(usize n, const c32* x) { return SumRealVec(n * 2, reinterpret_cast<const f32*>(x)); }
f64 SumC64Kernel(usize n, const c64* x) { return SumRealVec(n * 2, reinterpret_cast<const f64*>(x)); }

usize IamaxF32Kernel(usize n, const f32* x) { return IamaxIaminVec<f32, true>(n, x); }
usize IamaxF64Kernel(usize n, const f64* x) { return IamaxIaminVec<f64, true>(n, x); }
usize IamaxC32Kernel(usize n, const c32* x) { return IamaxIaminVec<c32, true>(n, x); }
usize IamaxC64Kernel(usize n, const c64* x) { return IamaxIaminVec<c64, true>(n, x); }

usize IaminF32Kernel(usize n, const f32* x) { return IamaxIaminVec<f32, false>(n, x); }
usize IaminF64Kernel(usize n, const f64* x) { return IamaxIaminVec<f64, false>(n, x); }
usize IaminC32Kernel(usize n, const c32* x) { return IamaxIaminVec<c32, false>(n, x); }
usize IaminC64Kernel(usize n, const c64* x) { return IamaxIaminVec<c64, false>(n, x); }

void RotF32Kernel(usize n, f32* x, f32* y, f32 c, f32 s) { RotRealVec(n, x, y, c, s); }
void RotF64Kernel(usize n, f64* x, f64* y, f64 c, f64 s) { RotRealVec(n, x, y, c, s); }
void RotCsKernel(usize n, c32* x, c32* y, f32 c, f32 s) {
    RotRealVec(n * 2, reinterpret_cast<f32*>(x), reinterpret_cast<f32*>(y), c, s);
}
void RotZdKernel(usize n, c64* x, c64* y, f64 c, f64 s) {
    RotRealVec(n * 2, reinterpret_cast<f64*>(x), reinterpret_cast<f64*>(y), c, s);
}
void RotC32Kernel(usize n, c32* x, c32* y, f32 c, c32 s) { RotComplexVec(n, x, y, c, s); }
void RotC64Kernel(usize n, c64* x, c64* y, f64 c, c64 s) { RotComplexVec(n, x, y, c, s); }

void RotmF32Kernel(usize n, f32* x, f32* y, const f32* param) { RotmRealVec(n, x, y, param); }
void RotmF64Kernel(usize n, f64* x, f64* y, const f64* param) { RotmRealVec(n, x, y, param); }

// ============================================================================
// Secular Equation Solvers + Gu-Eisenstat z_hat + UM/VM Kernels (D&C Eig/SVD)
// ============================================================================

inline void SecularRescaleScalar(f64& prod, i64& step) noexcept {
    constexpr f64 kTwoP512 = __builtin_bit_cast(f64, u64{1023 + 512} << 52);
    constexpr f64 kTwoM512 = __builtin_bit_cast(f64, u64{1023 - 512} << 52);
    if (prod <= 0.0) {
        prod = 0.0;
        step = i64{0};
        return;
    }
    while (prod < kTwoM512) {
        prod *= kTwoP512;
        step -= i64{1};
    }
    while (prod > kTwoP512) {
        prod *= kTwoM512;
        step += i64{1};
    }
}

inline f64 SecularFinalizeSqrt(f64 prod, i64 step) noexcept {
    constexpr f64 kTwoP256 = __builtin_bit_cast(f64, u64{1023 + 256} << 52);
    constexpr f64 kTwoM256 = __builtin_bit_cast(f64, u64{1023 - 256} << 52);
    if (prod <= 0.0) return 0.0;
    f64 zh = keel::sqrt(prod);
    while (step > i64{0}) {
        zh *= kTwoP256;
        step -= i64{1};
    }
    while (step < i64{0}) {
        zh *= kTwoM256;
        step += i64{1};
    }
    return zh;
}

template <RealScalar R>
void SecularTridUmImpl(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, R* d_final, R* UM,
                       f64* work_f64) noexcept {
    if (K == 0) return;
    if (K == 1) {
        const f64 shift = rho * z[0] * z[0];
        d_final[0] = as<R>((d[0] + shift) * orgnrm);
        UM[0] = R(-1);
        return;
    }

    const usize ld_del = linalg_detail::secular_ld(K);
    f64* deltas = work_f64;
    f64* z2 = deltas + ld_del * K;
    f64* lambdas = z2 + K;
    f64* z_hat = lambdas + K;

    const hn::ScalableTag<f64> df64;
    const hn::RebindToSigned<decltype(df64)> di64;
    const usize lanes = hn::Lanes(df64);
    const auto vone = hn::Set(df64, 1.0);
    const auto vzero = hn::Zero(df64);

    f64 znorm2 = 0.0;
    for (usize i = 0; i < K; ++i) {
        const f64 zi2 = z[i] * z[i];
        z2[i] = rho * zi2;
        znorm2 += zi2;
    }

    constexpr f64 eps = Limits<f64>::kEpsilon;
    auto solve_j = [&](usize j) HWY_ATTR noexcept {
        f64 orig = 0.0;
        f64 lo = 0.0;
        f64 hi = 0.0;
        if (j + 1 < K) {
            const f64 mid = 0.5 * (d[j] + d[j + 1]);
            const auto vmid = hn::Set(df64, mid);
            auto vsum = vzero;
            usize k = 0;
            for (; k + lanes <= K; k += lanes) {
                vsum = hn::Add(vsum, hn::Div(hn::LoadU(df64, z2 + k), hn::Sub(hn::LoadU(df64, d + k), vmid)));
            }
            f64 f_mid = 1.0 + hn::ReduceSum(df64, vsum);
            for (; k < K; ++k) f_mid += z2[k] / (d[k] - mid);
            if (f_mid <= 0.0) {
                orig = d[j + 1];
                lo = mid - orig;
                hi = 0.0;
            } else {
                orig = d[j];
                lo = 0.0;
                hi = mid - orig;
            }
        } else {
            orig = d[K - 1];
            lo = 0.0;
            hi = rho * znorm2 + 16.0 * eps * (keel::abs(orig) + rho * znorm2);
        }

        const auto vorig = hn::Set(df64, orig);
        f64 tau = 0.5 * (lo + hi);
        for (usize it = 0; it < 60; ++it) {
            const auto vtau = hn::Set(df64, tau);
            auto vpsi = vzero;
            auto vdpsi = vzero;
            usize k = 0;
            const usize end_l = j + 1;
            for (; k + 2 * lanes <= end_l; k += 2 * lanes) {
                const auto vdk0 = hn::Sub(hn::Sub(hn::LoadU(df64, d + k), vorig), vtau);
                const auto vdk1 = hn::Sub(hn::Sub(hn::LoadU(df64, d + k + lanes), vorig), vtau);
                const auto vinv0 = hn::Div(vone, vdk0);
                const auto vinv1 = hn::Div(vone, vdk1);
                const auto vt0 = hn::Mul(hn::LoadU(df64, z2 + k), vinv0);
                const auto vt1 = hn::Mul(hn::LoadU(df64, z2 + k + lanes), vinv1);
                vpsi = hn::Add(vpsi, hn::Add(vt0, vt1));
                vdpsi = hn::MulAdd(vt0, vinv0, vdpsi);
                vdpsi = hn::MulAdd(vt1, vinv1, vdpsi);
            }
            for (; k + lanes <= end_l; k += lanes) {
                const auto vdk = hn::Sub(hn::Sub(hn::LoadU(df64, d + k), vorig), vtau);
                const auto vinv = hn::Div(vone, vdk);
                const auto vt = hn::Mul(hn::LoadU(df64, z2 + k), vinv);
                vpsi = hn::Add(vpsi, vt);
                vdpsi = hn::MulAdd(vt, vinv, vdpsi);
            }
            f64 psi = hn::ReduceSum(df64, vpsi);
            f64 dpsi = hn::ReduceSum(df64, vdpsi);
            for (; k < end_l; ++k) {
                const f64 dk = (d[k] - orig) - tau;
                const f64 inv_dk = 1.0 / dk;
                const f64 t = z2[k] * inv_dk;
                psi += t;
                dpsi += t * inv_dk;
            }

            auto vphi = vzero;
            auto vdphi = vzero;
            for (; k + 2 * lanes <= K; k += 2 * lanes) {
                const auto vdk0 = hn::Sub(hn::Sub(hn::LoadU(df64, d + k), vorig), vtau);
                const auto vdk1 = hn::Sub(hn::Sub(hn::LoadU(df64, d + k + lanes), vorig), vtau);
                const auto vinv0 = hn::Div(vone, vdk0);
                const auto vinv1 = hn::Div(vone, vdk1);
                const auto vt0 = hn::Mul(hn::LoadU(df64, z2 + k), vinv0);
                const auto vt1 = hn::Mul(hn::LoadU(df64, z2 + k + lanes), vinv1);
                vphi = hn::Add(vphi, hn::Add(vt0, vt1));
                vdphi = hn::MulAdd(vt0, vinv0, vdphi);
                vdphi = hn::MulAdd(vt1, vinv1, vdphi);
            }
            for (; k + lanes <= K; k += lanes) {
                const auto vdk = hn::Sub(hn::Sub(hn::LoadU(df64, d + k), vorig), vtau);
                const auto vinv = hn::Div(vone, vdk);
                const auto vt = hn::Mul(hn::LoadU(df64, z2 + k), vinv);
                vphi = hn::Add(vphi, vt);
                vdphi = hn::MulAdd(vt, vinv, vdphi);
            }
            f64 phi = hn::ReduceSum(df64, vphi);
            f64 dphi = hn::ReduceSum(df64, vdphi);
            for (; k < K; ++k) {
                const f64 dk = (d[k] - orig) - tau;
                const f64 inv_dk = 1.0 / dk;
                const f64 t = z2[k] * inv_dk;
                phi += t;
                dphi += t * inv_dk;
            }

            const f64 f = 1.0 + psi + phi;
            const f64 err_bnd = 4.0 * eps * (1.0 + keel::abs(psi) + keel::abs(phi));
            if (keel::abs(f) <= err_bnd) break;

            if (f < 0.0) {
                if (tau > lo) lo = tau;
            } else {
                if (tau < hi) hi = tau;
            }

            f64 dtau = 0.0;
            if (j + 1 < K) {
                const f64 del_L = (d[j] - orig) - tau;
                const f64 del_R = (d[j + 1] - orig) - tau;
                const f64 aq = f - del_L * dpsi - del_R * dphi;
                const f64 C1 = dpsi * (del_L * del_L);
                const f64 C2 = dphi * (del_R * del_R);
                const f64 bq = -aq * (del_L + del_R) - C1 - C2;
                const f64 cq = f * del_L * del_R;
                const f64 disc = linalg_detail::linalg_max(0.0, bq * bq - 4.0 * aq * cq);
                const f64 sdisc = keel::sqrt(disc);
                if (bq <= 0.0) {
                    dtau = (bq - sdisc != 0.0) ? ((2.0 * cq) / (-bq + sdisc)) : (-f / (dpsi + dphi));
                } else {
                    dtau = (aq != 0.0) ? ((-bq - sdisc) / (2.0 * aq)) : (-f / (dpsi + dphi));
                }
            } else {
                const f64 df = dpsi + dphi;
                const f64 del_L = (d[K - 1] - orig) - tau;
                const f64 c0 = f - df * del_L;
                dtau = (c0 != 0.0) ? ((f * del_L) / c0) : (-f / df);
            }

            f64 tau_new = tau + dtau;
            if (!(tau_new > lo && tau_new < hi)) {
                tau_new = 0.5 * (lo + hi);
            }
            const f64 step = keel::abs(tau_new - tau);
            tau = tau_new;
            if (step <= 2.0 * eps * linalg_detail::linalg_max(keel::abs(tau), keel::abs(hi - lo))) break;
        }

        lambdas[j] = orig + tau;
        f64* dcol = deltas + j * ld_del;
        const auto vtau_final = hn::Set(df64, tau);
        usize i = 0;
        for (; i + lanes <= K; i += lanes) {
            hn::StoreU(hn::Sub(hn::Sub(hn::LoadU(df64, d + i), vorig), vtau_final), df64, dcol + i);
        }
        for (; i < K; ++i) dcol[i] = (d[i] - orig) - tau;
    };
    linalg_detail::parallel_for(K, (K >= 192) ? 16 : 32, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) solve_j(j);
    });

    constexpr f64 kTwoP512 = __builtin_bit_cast(f64, u64{1023 + 512} << 52);
    constexpr f64 kTwoM512 = __builtin_bit_cast(f64, u64{1023 - 512} << 52);
    const usize n_blocks = (K + lanes - 1) / lanes;
    linalg_detail::parallel_for(n_blocks, (K >= 192) ? 4 : 8, [&](usize bb, usize be) noexcept {
        const auto v_lo_bnd = hn::Set(df64, kTwoM512);
        const auto v_hi_bnd = hn::Set(df64, kTwoP512);
        const auto v_i64_one = hn::Set(di64, i64{1});
        for (usize b = bb; b < be; ++b) {
            const usize i0 = b * lanes;
            if (lanes <= 64 && i0 + lanes <= K) {
                alignas(64) f64 prod_arr[64];
                alignas(64) i64 step_arr[64];
                for (usize l = 0; l < lanes; ++l) {
                    const usize i = i0 + l;
                    f64 p = -deltas[i + i * ld_del] / rho;
                    if (p <= 0.0) {
                        prod_arr[l] = 0.0;
                        step_arr[l] = i64{0};
                        continue;
                    }
                    i64 st = i64{0};
                    for (usize m = 0; m < lanes; ++m) {
                        if (m == l) continue;
                        const usize jm = i0 + m;
                        const f64 r = (-deltas[i + jm * ld_del]) / (d[jm] - d[i]);
                        p = (r > 0.0) ? (p * r) : 0.0;
                    }
                    SecularRescaleScalar(p, st);
                    prod_arr[l] = p;
                    step_arr[l] = st;
                }

                auto vprod = hn::Load(df64, prod_arr);
                auto vsteps = hn::Load(di64, step_arr);
                const auto vd_i = hn::LoadU(df64, d + i0);
                auto rescale_vec = [&]() HWY_ATTR noexcept {
                    const auto m_lo = hn::And(hn::Gt(vprod, vzero), hn::Lt(vprod, v_lo_bnd));
                    const auto m_hi = hn::Gt(vprod, v_hi_bnd);
                    if (!hn::AllFalse(df64, hn::Or(m_lo, m_hi))) {
                        vprod = hn::IfThenElse(m_lo, hn::Mul(vprod, v_hi_bnd), vprod);
                        vprod = hn::IfThenElse(m_hi, hn::Mul(vprod, v_lo_bnd), vprod);
                        vsteps = hn::IfThenElse(hn::RebindMask(di64, m_lo), hn::Sub(vsteps, v_i64_one), vsteps);
                        vsteps = hn::IfThenElse(hn::RebindMask(di64, m_hi), hn::Add(vsteps, v_i64_one), vsteps);
                    }
                };
                auto scan_range = [&](usize j_beg, usize j_end) HWY_ATTR noexcept {
                    usize cnt = 0;
                    for (usize j = j_beg; j < j_end; ++j) {
                        const auto vnum = hn::Neg(hn::LoadU(df64, deltas + i0 + j * ld_del));
                        const auto vden = hn::Sub(hn::Set(df64, d[j]), vd_i);
                        vprod = hn::Mul(vprod, hn::Max(vzero, hn::Div(vnum, vden)));
                        if ((++cnt & usize{7}) == usize{0}) rescale_vec();
                    }
                    rescale_vec();
                };
                scan_range(0, i0);
                scan_range(i0 + lanes, K);
                hn::Store(vprod, df64, prod_arr);
                hn::Store(vsteps, di64, step_arr);
                for (usize l = 0; l < lanes; ++l) {
                    z_hat[i0 + l] = SecularFinalizeSqrt(prod_arr[l], step_arr[l]);
                }
            } else {
                const usize i_end = (i0 + lanes < K) ? (i0 + lanes) : K;
                for (usize i = i0; i < i_end; ++i) {
                    f64 p = -deltas[i + i * ld_del] / rho;
                    if (p <= 0.0) {
                        z_hat[i] = 0.0;
                        continue;
                    }
                    i64 st = i64{0};
                    usize cnt = 0;
                    for (usize j = 0; j < K; ++j) {
                        if (j == i) continue;
                        const f64 r = (-deltas[i + j * ld_del]) / (d[j] - d[i]);
                        if (r <= 0.0) {
                            p = 0.0;
                            break;
                        }
                        p *= r;
                        if ((++cnt & usize{7}) == usize{0}) SecularRescaleScalar(p, st);
                    }
                    SecularRescaleScalar(p, st);
                    z_hat[i] = SecularFinalizeSqrt(p, st);
                }
            }
        }
    });

    linalg_detail::parallel_for(K, (K >= 192) ? 24 : 48, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) {
            f64* dcol = deltas + j * ld_del;
            auto vnsq = vzero;
            usize i = 0;
            for (; i + lanes <= K; i += lanes) {
                const auto vval = hn::Div(hn::LoadU(df64, z_hat + i), hn::LoadU(df64, dcol + i));
                hn::StoreU(vval, df64, dcol + i);
                vnsq = hn::MulAdd(vval, vval, vnsq);
            }
            f64 nsq = hn::ReduceSum(df64, vnsq);
            for (; i < K; ++i) {
                const f64 val = z_hat[i] / dcol[i];
                dcol[i] = val;
                nsq += val * val;
            }
            const f64 inv_nrm = (nsq > 0.0) ? (1.0 / keel::sqrt(nsq)) : 0.0;
            R* um_col = UM + j * K;
            for (usize r = 0; r < K; ++r) {
                um_col[r] = as<R>(dcol[r] * inv_nrm);
            }
            d_final[j] = as<R>(lambdas[j] * orgnrm);
        }
    });
}

template <RealScalar R>
void SecularSvdUvmImpl(usize K, f64 orgnrm, const f64* ds, const f64* z, R* s_final, R* UM, R* VM,
                       f64* work_f64) noexcept {
    if (K == 0) return;
    if (K == 1) {
        const f64 sig = keel::hypot(ds[0], z[0]);
        s_final[0] = as<R>(sig * orgnrm);
        UM[0] = R(-1);
        VM[0] = R(-1);
        return;
    }

    const usize ld_del = linalg_detail::secular_ld(K);
    f64* deltas = work_f64;
    f64* z2 = deltas + ld_del * K;
    f64* sigmas = z2 + K;
    f64* z_hat = sigmas + K;

    const hn::ScalableTag<f64> df64;
    const hn::RebindToSigned<decltype(df64)> di64;
    const usize lanes = hn::Lanes(df64);
    const auto vone = hn::Set(df64, 1.0);
    const auto vzero = hn::Zero(df64);

    f64 znorm2 = 0.0;
    for (usize i = 0; i < K; ++i) {
        z2[i] = z[i] * z[i];
        znorm2 += z2[i];
    }
    const f64 znorm = keel::sqrt(znorm2);
    constexpr f64 eps = Limits<f64>::kEpsilon;

    auto solve_j = [&](usize j) HWY_ATTR noexcept {
        f64 orig = 0.0;
        f64 lo = 0.0;
        f64 hi = 0.0;
        if (j + 1 < K) {
            const f64 mid = 0.5 * (ds[j] + ds[j + 1]);
            const auto vmid = hn::Set(df64, mid);
            auto vsum = vzero;
            usize k = 0;
            for (; k + lanes <= K; k += lanes) {
                const auto vds = hn::LoadU(df64, ds + k);
                const auto vden = hn::Mul(hn::Sub(vds, vmid), hn::Add(vds, vmid));
                vsum = hn::Add(vsum, hn::Div(hn::LoadU(df64, z2 + k), vden));
            }
            f64 f_mid = 1.0 + hn::ReduceSum(df64, vsum);
            for (; k < K; ++k) f_mid += z2[k] / ((ds[k] - mid) * (ds[k] + mid));
            if (f_mid <= 0.0) {
                orig = ds[j + 1];
                lo = mid - orig;
                hi = 0.0;
            } else {
                orig = ds[j];
                lo = 0.0;
                hi = mid - orig;
            }
        } else {
            orig = ds[K - 1];
            lo = 0.0;
            hi = keel::hypot(orig, znorm) - orig + keel::abs(z[K - 1]) + 16.0 * eps * linalg_detail::linalg_max(1.0, orig);
        }

        const auto vorig = hn::Set(df64, orig);
        f64 tau = 0.5 * (lo + hi);
        for (usize it = 0; it < 60; ++it) {
            const f64 sig_cur = orig + tau;
            const auto vtau = hn::Set(df64, tau);
            const auto vsig = hn::Set(df64, sig_cur);

            auto vpsi = vzero;
            auto vdpsi_x = vzero;
            usize k = 0;
            const usize end_l = j + 1;
            for (; k + 2 * lanes <= end_l; k += 2 * lanes) {
                const auto vds0 = hn::LoadU(df64, ds + k);
                const auto vds1 = hn::LoadU(df64, ds + k + lanes);
                const auto vden0 = hn::Mul(hn::Sub(hn::Sub(vds0, vorig), vtau), hn::Add(vds0, vsig));
                const auto vden1 = hn::Mul(hn::Sub(hn::Sub(vds1, vorig), vtau), hn::Add(vds1, vsig));
                const auto vinv0 = hn::Div(vone, vden0);
                const auto vinv1 = hn::Div(vone, vden1);
                const auto vt0 = hn::Mul(hn::LoadU(df64, z2 + k), vinv0);
                const auto vt1 = hn::Mul(hn::LoadU(df64, z2 + k + lanes), vinv1);
                vpsi = hn::Add(vpsi, hn::Add(vt0, vt1));
                vdpsi_x = hn::MulAdd(vt0, vinv0, vdpsi_x);
                vdpsi_x = hn::MulAdd(vt1, vinv1, vdpsi_x);
            }
            for (; k + lanes <= end_l; k += lanes) {
                const auto vds = hn::LoadU(df64, ds + k);
                const auto vden = hn::Mul(hn::Sub(hn::Sub(vds, vorig), vtau), hn::Add(vds, vsig));
                const auto vinv = hn::Div(vone, vden);
                const auto vt = hn::Mul(hn::LoadU(df64, z2 + k), vinv);
                vpsi = hn::Add(vpsi, vt);
                vdpsi_x = hn::MulAdd(vt, vinv, vdpsi_x);
            }
            f64 psi = hn::ReduceSum(df64, vpsi);
            f64 dpsi_x = hn::ReduceSum(df64, vdpsi_x);
            for (; k < end_l; ++k) {
                const f64 dm = (ds[k] - orig) - tau;
                const f64 dp = ds[k] + sig_cur;
                const f64 inv_den = 1.0 / (dm * dp);
                const f64 t = z2[k] * inv_den;
                psi += t;
                dpsi_x += t * inv_den;
            }

            auto vphi = vzero;
            auto vdphi_x = vzero;
            for (; k + 2 * lanes <= K; k += 2 * lanes) {
                const auto vds0 = hn::LoadU(df64, ds + k);
                const auto vds1 = hn::LoadU(df64, ds + k + lanes);
                const auto vden0 = hn::Mul(hn::Sub(hn::Sub(vds0, vorig), vtau), hn::Add(vds0, vsig));
                const auto vden1 = hn::Mul(hn::Sub(hn::Sub(vds1, vorig), vtau), hn::Add(vds1, vsig));
                const auto vinv0 = hn::Div(vone, vden0);
                const auto vinv1 = hn::Div(vone, vden1);
                const auto vt0 = hn::Mul(hn::LoadU(df64, z2 + k), vinv0);
                const auto vt1 = hn::Mul(hn::LoadU(df64, z2 + k + lanes), vinv1);
                vphi = hn::Add(vphi, hn::Add(vt0, vt1));
                vdphi_x = hn::MulAdd(vt0, vinv0, vdphi_x);
                vdphi_x = hn::MulAdd(vt1, vinv1, vdphi_x);
            }
            for (; k + lanes <= K; k += lanes) {
                const auto vds = hn::LoadU(df64, ds + k);
                const auto vden = hn::Mul(hn::Sub(hn::Sub(vds, vorig), vtau), hn::Add(vds, vsig));
                const auto vinv = hn::Div(vone, vden);
                const auto vt = hn::Mul(hn::LoadU(df64, z2 + k), vinv);
                vphi = hn::Add(vphi, vt);
                vdphi_x = hn::MulAdd(vt, vinv, vdphi_x);
            }
            f64 phi = hn::ReduceSum(df64, vphi);
            f64 dphi_x = hn::ReduceSum(df64, vdphi_x);
            for (; k < K; ++k) {
                const f64 dm = (ds[k] - orig) - tau;
                const f64 dp = ds[k] + sig_cur;
                const f64 inv_den = 1.0 / (dm * dp);
                const f64 t = z2[k] * inv_den;
                phi += t;
                dphi_x += t * inv_den;
            }

            const f64 f = 1.0 + psi + phi;
            if (keel::abs(f) <= 4.0 * eps * (1.0 + keel::abs(psi) + keel::abs(phi))) break;

            if (f < 0.0) {
                if (tau > lo) lo = tau;
            } else {
                if (tau < hi) hi = tau;
            }

            f64 tau_new = 0.0;
            if (j + 1 < K) {
                const f64 del_L = -(((ds[j] - orig) - tau) * (ds[j] + sig_cur));
                const f64 del_R = (((ds[j + 1] - orig) - tau) * (ds[j + 1] + sig_cur));
                const f64 C1 = dpsi_x * (del_L * del_L);
                const f64 C2 = dphi_x * (del_R * del_R);
                const f64 c0 = f + C1 / del_L - C2 / del_R;
                const f64 aq = c0;
                const f64 bq = c0 * (del_R - del_L) + C1 + C2;
                const f64 cq = f * del_L * del_R;
                const f64 disc = linalg_detail::linalg_max(0.0, bq * bq + 4.0 * aq * cq);
                const f64 sdisc = keel::sqrt(disc);
                f64 dx = 0.0;
                if (bq >= 0.0) {
                    dx = (bq + sdisc != 0.0) ? ((-2.0 * cq) / (bq + sdisc)) : 0.0;
                } else {
                    dx = (aq != 0.0) ? ((bq - sdisc) / (2.0 * aq)) : 0.0;
                }
                const f64 s2_new = sig_cur * sig_cur + dx;
                if (s2_new > 0.0) {
                    tau_new = tau + dx / (sig_cur + keel::sqrt(s2_new));
                } else {
                    const f64 df = (dpsi_x + dphi_x) * (2.0 * sig_cur);
                    tau_new = tau - f / df;
                }
            } else {
                const f64 del_L = -(((ds[K - 1] - orig) - tau) * (ds[K - 1] + sig_cur));
                const f64 d_all_x = dpsi_x + dphi_x;
                const f64 C1 = d_all_x * (del_L * del_L);
                const f64 c0 = f + C1 / del_L;
                const f64 dx = (c0 > 0.0) ? ((-f * del_L) / c0) : 0.0;
                const f64 s2_new = sig_cur * sig_cur + dx;
                if (c0 > 0.0 && s2_new > 0.0) {
                    tau_new = tau + dx / (sig_cur + keel::sqrt(s2_new));
                } else {
                    const f64 df = d_all_x * (2.0 * sig_cur);
                    tau_new = tau - f / df;
                }
            }

            if (!(tau_new > lo && tau_new < hi)) {
                tau_new = 0.5 * (lo + hi);
            }
            const f64 step = keel::abs(tau_new - tau);
            tau = tau_new;
            if (step <= 2.0 * eps * linalg_detail::linalg_max(keel::abs(tau), keel::abs(hi - lo))) break;
        }

        sigmas[j] = orig + tau;
        f64* dcol = deltas + j * ld_del;
        const auto vtau_final = hn::Set(df64, tau);
        usize i = 0;
        for (; i + lanes <= K; i += lanes) {
            hn::StoreU(hn::Sub(hn::Sub(hn::LoadU(df64, ds + i), vorig), vtau_final), df64, dcol + i);
        }
        for (; i < K; ++i) dcol[i] = (ds[i] - orig) - tau;
    };
    linalg_detail::parallel_for(K, (K >= 192) ? 16 : 32, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) solve_j(j);
    });

    constexpr f64 kTwoP512 = __builtin_bit_cast(f64, u64{1023 + 512} << 52);
    constexpr f64 kTwoM512 = __builtin_bit_cast(f64, u64{1023 - 512} << 52);
    const usize n_blocks = (K + lanes - 1) / lanes;
    linalg_detail::parallel_for(n_blocks, (K >= 192) ? 4 : 8, [&](usize bb, usize be) noexcept {
        const auto v_lo_bnd = hn::Set(df64, kTwoM512);
        const auto v_hi_bnd = hn::Set(df64, kTwoP512);
        const auto v_i64_one = hn::Set(di64, i64{1});
        for (usize b = bb; b < be; ++b) {
            const usize i0 = b * lanes;
            if (lanes <= 64 && i0 + lanes <= K) {
                alignas(64) f64 prod_arr[64];
                alignas(64) i64 step_arr[64];
                for (usize l = 0; l < lanes; ++l) {
                    const usize i = i0 + l;
                    f64 p = (-deltas[i + i * ld_del]) * (ds[i] + sigmas[i]);
                    if (p <= 0.0) {
                        prod_arr[l] = 0.0;
                        step_arr[l] = i64{0};
                        continue;
                    }
                    i64 st = i64{0};
                    for (usize m = 0; m < lanes; ++m) {
                        if (m == l) continue;
                        const usize jm = i0 + m;
                        const f64 num = (-deltas[i + jm * ld_del]) * (ds[i] + sigmas[jm]);
                        const f64 den = (ds[jm] - ds[i]) * (ds[jm] + ds[i]);
                        const f64 r = num / den;
                        p = (r > 0.0) ? (p * r) : 0.0;
                    }
                    SecularRescaleScalar(p, st);
                    prod_arr[l] = p;
                    step_arr[l] = st;
                }

                auto vprod = hn::Load(df64, prod_arr);
                auto vsteps = hn::Load(di64, step_arr);
                const auto vds_i = hn::LoadU(df64, ds + i0);
                auto rescale_vec = [&]() HWY_ATTR noexcept {
                    const auto m_lo = hn::And(hn::Gt(vprod, vzero), hn::Lt(vprod, v_lo_bnd));
                    const auto m_hi = hn::Gt(vprod, v_hi_bnd);
                    if (!hn::AllFalse(df64, hn::Or(m_lo, m_hi))) {
                        vprod = hn::IfThenElse(m_lo, hn::Mul(vprod, v_hi_bnd), vprod);
                        vprod = hn::IfThenElse(m_hi, hn::Mul(vprod, v_lo_bnd), vprod);
                        vsteps = hn::IfThenElse(hn::RebindMask(di64, m_lo), hn::Sub(vsteps, v_i64_one), vsteps);
                        vsteps = hn::IfThenElse(hn::RebindMask(di64, m_hi), hn::Add(vsteps, v_i64_one), vsteps);
                    }
                };
                auto scan_range = [&](usize j_beg, usize j_end) HWY_ATTR noexcept {
                    usize cnt = 0;
                    for (usize j = j_beg; j < j_end; ++j) {
                        const auto vnum = hn::Mul(hn::Neg(hn::LoadU(df64, deltas + i0 + j * ld_del)),
                                                  hn::Add(vds_i, hn::Set(df64, sigmas[j])));
                        const auto vds_j = hn::Set(df64, ds[j]);
                        const auto vden = hn::Mul(hn::Sub(vds_j, vds_i), hn::Add(vds_j, vds_i));
                        vprod = hn::Mul(vprod, hn::Max(vzero, hn::Div(vnum, vden)));
                        if ((++cnt & usize{7}) == usize{0}) rescale_vec();
                    }
                    rescale_vec();
                };
                scan_range(0, i0);
                scan_range(i0 + lanes, K);
                hn::Store(vprod, df64, prod_arr);
                hn::Store(vsteps, di64, step_arr);
                for (usize l = 0; l < lanes; ++l) {
                    z_hat[i0 + l] = SecularFinalizeSqrt(prod_arr[l], step_arr[l]);
                }
            } else {
                const usize i_end = (i0 + lanes < K) ? (i0 + lanes) : K;
                for (usize i = i0; i < i_end; ++i) {
                    f64 p = (-deltas[i + i * ld_del]) * (ds[i] + sigmas[i]);
                    if (p <= 0.0) {
                        z_hat[i] = 0.0;
                        continue;
                    }
                    i64 st = i64{0};
                    usize cnt = 0;
                    for (usize j = 0; j < K; ++j) {
                        if (j == i) continue;
                        const f64 num = (-deltas[i + j * ld_del]) * (ds[i] + sigmas[j]);
                        const f64 den = (ds[j] - ds[i]) * (ds[j] + ds[i]);
                        const f64 r = num / den;
                        if (r <= 0.0) {
                            p = 0.0;
                            break;
                        }
                        p *= r;
                        if ((++cnt & usize{7}) == usize{0}) SecularRescaleScalar(p, st);
                    }
                    SecularRescaleScalar(p, st);
                    z_hat[i] = SecularFinalizeSqrt(p, st);
                }
            }
        }
    });

    linalg_detail::parallel_for(K, (K >= 192) ? 24 : 48, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) {
            f64* dcol = deltas + j * ld_del;
            const f64 sigj = sigmas[j];
            const auto vsig = hn::Set(df64, sigj);
            const f64 u0 = z_hat[0] / (dcol[0] * (ds[0] + sigj));
            dcol[0] = u0;
            auto vunrm = vzero;
            auto vvnrm = vzero;
            usize i = 1;
            for (; i + lanes <= K; i += lanes) {
                const auto vds = hn::LoadU(df64, ds + i);
                const auto vden = hn::Mul(hn::LoadU(df64, dcol + i), hn::Add(vds, vsig));
                const auto vu = hn::Div(hn::LoadU(df64, z_hat + i), vden);
                hn::StoreU(vu, df64, dcol + i);
                vunrm = hn::MulAdd(vu, vu, vunrm);
                const auto vv = hn::Mul(vds, vu);
                vvnrm = hn::MulAdd(vv, vv, vvnrm);
            }
            f64 unrm_sq = u0 * u0 + hn::ReduceSum(df64, vunrm);
            f64 vnrm_sq = 1.0 + hn::ReduceSum(df64, vvnrm);
            for (; i < K; ++i) {
                const f64 uval = z_hat[i] / (dcol[i] * (ds[i] + sigj));
                dcol[i] = uval;
                unrm_sq += uval * uval;
                const f64 vval = ds[i] * uval;
                vnrm_sq += vval * vval;
            }
            const f64 inv_unrm = (unrm_sq > 0.0) ? (1.0 / keel::sqrt(unrm_sq)) : 0.0;
            const f64 inv_vnrm = 1.0 / keel::sqrt(vnrm_sq);
            R* um_col = UM + j * K;
            R* vm_col = VM + j * K;
            um_col[0] = as<R>(u0 * inv_unrm);
            vm_col[0] = as<R>(-inv_vnrm);
            for (usize r = 1; r < K; ++r) {
                const f64 uv = dcol[r];
                um_col[r] = as<R>(uv * inv_unrm);
                vm_col[r] = as<R>((ds[r] * uv) * inv_vnrm);
            }
            s_final[j] = as<R>(sigj * orgnrm);
        }
    });
}

void SecularTridUmF32Kernel(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, f32* d_final, f32* UM,
                            f64* work_f64) {
    SecularTridUmImpl<f32>(K, rho, orgnrm, d, z, d_final, UM, work_f64);
}
void SecularTridUmF64Kernel(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, f64* d_final, f64* UM,
                            f64* work_f64) {
    SecularTridUmImpl<f64>(K, rho, orgnrm, d, z, d_final, UM, work_f64);
}
void SecularSvdUvmF32Kernel(usize K, f64 orgnrm, const f64* ds, const f64* z, f32* s_final, f32* UM, f32* VM,
                             f64* work_f64) {
    SecularSvdUvmImpl<f32>(K, orgnrm, ds, z, s_final, UM, VM, work_f64);
}
void SecularSvdUvmF64Kernel(usize K, f64 orgnrm, const f64* ds, const f64* z, f64* s_final, f64* UM, f64* VM,
                             f64* work_f64) {
    SecularSvdUvmImpl<f64>(K, orgnrm, ds, z, s_final, UM, VM, work_f64);
}

template <RealScalar T>
void Larfx3RightImpl(usize m, T* col0, T* col1, T* col2, T tau, T v0, T v1, T v2) {
    if (tau == T(0) || m == 0) return;
    const T t0 = tau * v0;
    const T t1 = tau * v1;
    const T t2 = tau * v2;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto vv0 = hn::Set(d, v0);
    const auto vv1 = hn::Set(d, v1);
    const auto vv2 = hn::Set(d, v2);
    const auto vt0 = hn::Set(d, t0);
    const auto vt1 = hn::Set(d, t1);
    const auto vt2 = hn::Set(d, t2);
    usize i = 0;
    for (; i + 2 * lanes <= m; i += 2 * lanes) {
        const auto a0 = hn::LoadU(d, col0 + i);
        const auto a1 = hn::LoadU(d, col1 + i);
        const auto a2 = hn::LoadU(d, col2 + i);
        const auto b0 = hn::LoadU(d, col0 + i + lanes);
        const auto b1 = hn::LoadU(d, col1 + i + lanes);
        const auto b2 = hn::LoadU(d, col2 + i + lanes);
        const auto dot_a = hn::MulAdd(vv2, a2, hn::MulAdd(vv1, a1, hn::Mul(vv0, a0)));
        const auto dot_b = hn::MulAdd(vv2, b2, hn::MulAdd(vv1, b1, hn::Mul(vv0, b0)));
        hn::StoreU(hn::NegMulAdd(dot_a, vt0, a0), d, col0 + i);
        hn::StoreU(hn::NegMulAdd(dot_a, vt1, a1), d, col1 + i);
        hn::StoreU(hn::NegMulAdd(dot_a, vt2, a2), d, col2 + i);
        hn::StoreU(hn::NegMulAdd(dot_b, vt0, b0), d, col0 + i + lanes);
        hn::StoreU(hn::NegMulAdd(dot_b, vt1, b1), d, col1 + i + lanes);
        hn::StoreU(hn::NegMulAdd(dot_b, vt2, b2), d, col2 + i + lanes);
    }
    for (; i + lanes <= m; i += lanes) {
        const auto a0 = hn::LoadU(d, col0 + i);
        const auto a1 = hn::LoadU(d, col1 + i);
        const auto a2 = hn::LoadU(d, col2 + i);
        const auto dot_a = hn::MulAdd(vv2, a2, hn::MulAdd(vv1, a1, hn::Mul(vv0, a0)));
        hn::StoreU(hn::NegMulAdd(dot_a, vt0, a0), d, col0 + i);
        hn::StoreU(hn::NegMulAdd(dot_a, vt1, a1), d, col1 + i);
        hn::StoreU(hn::NegMulAdd(dot_a, vt2, a2), d, col2 + i);
    }
    for (; i < m; ++i) {
        const T c0 = col0[i], c1 = col1[i], c2 = col2[i];
        const T dot = v0 * c0 + v1 * c1 + v2 * c2;
        col0[i] = c0 - dot * t0;
        col1[i] = c1 - dot * t1;
        col2[i] = c2 - dot * t2;
    }
}

template <RealScalar T>
void Larfx3LeftImpl(usize ncols, T* row_base, usize ldm, T tau, T v0, T v1, T v2) {
    if (tau == T(0) || ncols == 0) return;
    const T t0 = tau * v0;
    const T t1 = tau * v1;
    const T t2 = tau * v2;
    usize j = 0;
    for (; j + 4 <= ncols; j += 4) {
        T* p0 = row_base + j * ldm;
        T* p1 = p0 + ldm;
        T* p2 = p1 + ldm;
        T* p3 = p2 + ldm;
        const T d0 = v0 * p0[0] + v1 * p0[1] + v2 * p0[2];
        const T d1 = v0 * p1[0] + v1 * p1[1] + v2 * p1[2];
        const T d2 = v0 * p2[0] + v1 * p2[1] + v2 * p2[2];
        const T d3 = v0 * p3[0] + v1 * p3[1] + v2 * p3[2];
        p0[0] -= d0 * t0;
        p0[1] -= d0 * t1;
        p0[2] -= d0 * t2;
        p1[0] -= d1 * t0;
        p1[1] -= d1 * t1;
        p1[2] -= d1 * t2;
        p2[0] -= d2 * t0;
        p2[1] -= d2 * t1;
        p2[2] -= d2 * t2;
        p3[0] -= d3 * t0;
        p3[1] -= d3 * t1;
        p3[2] -= d3 * t2;
    }
    for (; j < ncols; ++j) {
        T* p = row_base + j * ldm;
        const T d = v0 * p[0] + v1 * p[1] + v2 * p[2];
        p[0] -= d * t0;
        p[1] -= d * t1;
        p[2] -= d * t2;
    }
}

void Larfx3RightF32Kernel(usize m, f32* col0, f32* col1, f32* col2, f32 tau, f32 v0, f32 v1, f32 v2) {
    Larfx3RightImpl<f32>(m, col0, col1, col2, tau, v0, v1, v2);
}
void Larfx3RightF64Kernel(usize m, f64* col0, f64* col1, f64* col2, f64 tau, f64 v0, f64 v1, f64 v2) {
    Larfx3RightImpl<f64>(m, col0, col1, col2, tau, v0, v1, v2);
}
void Larfx3LeftF32Kernel(usize ncols, f32* row_base, usize ldm, f32 tau, f32 v0, f32 v1, f32 v2) {
    Larfx3LeftImpl<f32>(ncols, row_base, ldm, tau, v0, v1, v2);
}
void Larfx3LeftF64Kernel(usize ncols, f64* row_base, usize ldm, f64 tau, f64 v0, f64 v1, f64 v2) {
    Larfx3LeftImpl<f64>(ncols, row_base, ldm, tau, v0, v1, v2);
}

template <ComplexScalar C>
void Zlarfx2LeftImpl(usize ncols, C* row_base, usize ldm, RealOf<C> c, C s) {
    using R = RealOf<C>;
    const R sr = s.real();
    const R si = s.imag();
    if (ncols == 0 || (c == R(1) && sr == R(0) && si == R(0))) return;

    R* base = reinterpret_cast<R*>(row_base);
    const usize stride = usize{2} * ldm;
    usize j = 0;
    for (; j + 4 <= ncols; j += 4) {
        R* p0 = base + j * stride;
        R* p1 = p0 + stride;
        R* p2 = p1 + stride;
        R* p3 = p2 + stride;

        const R a0 = p0[0], b0 = p0[1], d0 = p0[2], e0 = p0[3];
        const R a1 = p1[0], b1 = p1[1], d1 = p1[2], e1 = p1[3];
        const R a2 = p2[0], b2 = p2[1], d2 = p2[2], e2 = p2[3];
        const R a3 = p3[0], b3 = p3[1], d3 = p3[2], e3 = p3[3];

        p0[0] = c * a0 + sr * d0 - si * e0;
        p0[1] = c * b0 + sr * e0 + si * d0;
        p0[2] = c * d0 - sr * a0 - si * b0;
        p0[3] = c * e0 + si * a0 - sr * b0;

        p1[0] = c * a1 + sr * d1 - si * e1;
        p1[1] = c * b1 + sr * e1 + si * d1;
        p1[2] = c * d1 - sr * a1 - si * b1;
        p1[3] = c * e1 + si * a1 - sr * b1;

        p2[0] = c * a2 + sr * d2 - si * e2;
        p2[1] = c * b2 + sr * e2 + si * d2;
        p2[2] = c * d2 - sr * a2 - si * b2;
        p2[3] = c * e2 + si * a2 - sr * b2;

        p3[0] = c * a3 + sr * d3 - si * e3;
        p3[1] = c * b3 + sr * e3 + si * d3;
        p3[2] = c * d3 - sr * a3 - si * b3;
        p3[3] = c * e3 + si * a3 - sr * b3;
    }
    for (; j < ncols; ++j) {
        R* p = base + j * stride;
        const R a = p[0], b = p[1], d = p[2], e = p[3];
        p[0] = c * a + sr * d - si * e;
        p[1] = c * b + sr * e + si * d;
        p[2] = c * d - sr * a - si * b;
        p[3] = c * e + si * a - sr * b;
    }
}

void Zlarfx2LeftC32Kernel(usize ncols, c32* row_base, usize ldm, f32 c, c32 s) {
    Zlarfx2LeftImpl<c32>(ncols, row_base, ldm, c, s);
}
void Zlarfx2LeftC64Kernel(usize ncols, c64* row_base, usize ldm, f64 c, c64 s) {
    Zlarfx2LeftImpl<c64>(ncols, row_base, ldm, c, s);
}

template <ComplexScalar C>
inline bool MakeGivensCFast(C f, C g, RealOf<C>& c, C& s) noexcept {
    using R = RealOf<C>;
    const R fr = f.real(), fi = f.imag();
    const R gr = g.real(), gi = g.imag();
    if (gr == R(0) && gi == R(0)) {
        c = R(1);
        s = C(R(0), R(0));
        return false;
    }
    const R f2 = fr * fr + fi * fi;
    const R g2 = gr * gr + gi * gi;
    const R fg2 = f2 + g2;
    constexpr R kLo = IsSame<R, f32> ? R(1e-16f) : R(1e-140);
    constexpr R kHi = IsSame<R, f32> ? R(1e+16f) : R(1e+140);
    if (f2 >= kLo && fg2 <= kHi) {
        const R d_inv = R(1) / keel::sqrt(f2 * fg2);
        c = f2 * d_inv;
        s = C((fr * gr + fi * gi) * d_inv, (fi * gr - fr * gi) * d_inv);
        return true;
    }
    const R sf = linalg_detail::linalg_max(keel::abs(fr), keel::abs(fi));
    const R sg = linalg_detail::linalg_max(keel::abs(gr), keel::abs(gi));
    const R scale = linalg_detail::linalg_max(sf, sg);
    if (scale == R(0)) {
        c = R(1);
        s = C(R(0), R(0));
        return false;
    }
    if (sf == R(0)) {
        c = R(0);
        const R grs = gr / sg, gis = gi / sg;
        const R inv_g = R(1) / keel::sqrt(grs * grs + gis * gis);
        s = C(grs * inv_g, -gis * inv_g);
        return true;
    }
    const R fr1 = fr / sf, fi1 = fi / sf;
    const R fn = keel::sqrt(fr1 * fr1 + fi1 * fi1);
    const C phase(fr1 / fn, fi1 / fn);
    const R fs = (sf / scale) * fn;
    const R grs = gr / scale, gis = gi / scale;
    const R nrm = keel::sqrt(fs * fs + grs * grs + gis * gis);
    c = fs / nrm;
    const R inv_nrm = R(1) / nrm;
    s = phase * C(grs * inv_nrm, -gis * inv_nrm);
    return true;
}

template <ComplexScalar C>
inline RealOf<C> Cabs1Fast(C z) noexcept {
    return keel::abs(z.real()) + keel::abs(z.imag());
}

template <ComplexScalar C>
inline bool MakeReflector3CFast(C x0, C x1, C x2, RealOf<C>& w0, C& w1, C& w2, C& beta) noexcept {
    using R = RealOf<C>;
    const R scl = Cabs1Fast(x0) + Cabs1Fast(x1) + Cabs1Fast(x2);
    if (scl == R(0)) {
        w0 = R(0);
        w1 = C(R(0), R(0));
        w2 = C(R(0), R(0));
        beta = C(R(0), R(0));
        return false;
    }
    const C y0 = x0 / scl, y1 = x1 / scl, y2 = x2 / scl;
    const R a0_2 = y0.real() * y0.real() + y0.imag() * y0.imag();
    const R tail2 = y1.real() * y1.real() + y1.imag() * y1.imag() + y2.real() * y2.real() + y2.imag() * y2.imag();
    if (tail2 == R(0)) {
        w0 = R(0);
        w1 = C(R(0), R(0));
        w2 = C(R(0), R(0));
        beta = x0;
        return false;
    }
    const R nrm2 = a0_2 + tail2;
    const R nrm = keel::sqrt(nrm2);
    const R abs_y0 = keel::sqrt(a0_2);
    const R nf = R(1) / keel::sqrt(nrm2 + abs_y0 * nrm);
    w0 = (abs_y0 + nrm) * nf;
    if (abs_y0 > R(0)) {
        const R inv_ay0 = R(1) / abs_y0;
        const C conj_phase(y0.real() * inv_ay0, -y0.imag() * inv_ay0);
        w1 = (conj_phase * y1) * nf;
        w2 = (conj_phase * y2) * nf;
        beta = C(-scl * nrm * y0.real() * inv_ay0, -scl * nrm * y0.imag() * inv_ay0);
    } else {
        w1 = y1 * nf;
        w2 = y2 * nf;
        beta = C(-scl * nrm, R(0));
    }
    return true;
}

template <ComplexScalar C>
void Zlarfx3LeftImpl(usize ncols, C* row_base, usize ldm, RealOf<C> w0, C w1, C w2) {
    using R = RealOf<C>;
    if (ncols == 0 || w0 == R(0)) return;
    const R w1r = w1.real(), w1i = w1.imag();
    const R w2r = w2.real(), w2i = w2.imag();
    R* base = reinterpret_cast<R*>(row_base);
    const usize stride = usize{2} * ldm;
    usize j = 0;
    for (; j + 4 <= ncols; j += 4) {
        R* p0 = base + j * stride;
        R* p1 = p0 + stride;
        R* p2 = p1 + stride;
        R* p3 = p2 + stride;

        const R dr0 = w0 * p0[0] + w1r * p0[2] + w1i * p0[3] + w2r * p0[4] + w2i * p0[5];
        const R di0 = w0 * p0[1] + w1r * p0[3] - w1i * p0[2] + w2r * p0[5] - w2i * p0[4];
        const R dr1 = w0 * p1[0] + w1r * p1[2] + w1i * p1[3] + w2r * p1[4] + w2i * p1[5];
        const R di1 = w0 * p1[1] + w1r * p1[3] - w1i * p1[2] + w2r * p1[5] - w2i * p1[4];
        const R dr2 = w0 * p2[0] + w1r * p2[2] + w1i * p2[3] + w2r * p2[4] + w2i * p2[5];
        const R di2 = w0 * p2[1] + w1r * p2[3] - w1i * p2[2] + w2r * p2[5] - w2i * p2[4];
        const R dr3 = w0 * p3[0] + w1r * p3[2] + w1i * p3[3] + w2r * p3[4] + w2i * p3[5];
        const R di3 = w0 * p3[1] + w1r * p3[3] - w1i * p3[2] + w2r * p3[5] - w2i * p3[4];

        p0[0] -= w0 * dr0;
        p0[1] -= w0 * di0;
        p0[2] -= w1r * dr0 - w1i * di0;
        p0[3] -= w1r * di0 + w1i * dr0;
        p0[4] -= w2r * dr0 - w2i * di0;
        p0[5] -= w2r * di0 + w2i * dr0;

        p1[0] -= w0 * dr1;
        p1[1] -= w0 * di1;
        p1[2] -= w1r * dr1 - w1i * di1;
        p1[3] -= w1r * di1 + w1i * dr1;
        p1[4] -= w2r * dr1 - w2i * di1;
        p1[5] -= w2r * di1 + w2i * dr1;

        p2[0] -= w0 * dr2;
        p2[1] -= w0 * di2;
        p2[2] -= w1r * dr2 - w1i * di2;
        p2[3] -= w1r * di2 + w1i * dr2;
        p2[4] -= w2r * dr2 - w2i * di2;
        p2[5] -= w2r * di2 + w2i * dr2;

        p3[0] -= w0 * dr3;
        p3[1] -= w0 * di3;
        p3[2] -= w1r * dr3 - w1i * di3;
        p3[3] -= w1r * di3 + w1i * dr3;
        p3[4] -= w2r * dr3 - w2i * di3;
        p3[5] -= w2r * di3 + w2i * dr3;
    }
    for (; j < ncols; ++j) {
        R* p = base + j * stride;
        const R dr = w0 * p[0] + w1r * p[2] + w1i * p[3] + w2r * p[4] + w2i * p[5];
        const R di = w0 * p[1] + w1r * p[3] - w1i * p[2] + w2r * p[5] - w2i * p[4];
        p[0] -= w0 * dr;
        p[1] -= w0 * di;
        p[2] -= w1r * dr - w1i * di;
        p[3] -= w1r * di + w1i * dr;
        p[4] -= w2r * dr - w2i * di;
        p[5] -= w2r * di + w2i * dr;
    }
}

template <ComplexScalar C>
void Zlarfx3RightImpl(usize m, C* col0, C* col1, C* col2, RealOf<C> w0, C w1, C w2) {
    using R = RealOf<C>;
    if (m == 0 || w0 == R(0)) return;
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const usize count = usize{2} * m;
    R* xp0 = reinterpret_cast<R*>(col0);
    R* xp1 = reinterpret_cast<R*>(col1);
    R* xp2 = reinterpret_cast<R*>(col2);
    usize i = 0;
    if (lanes >= 2) {
        const auto vw0 = hn::Set(d, w0);
        const auto vw1r = hn::Set(d, w1.real());
        const auto vw1i_alt = hn::OddEven(hn::Set(d, w1.imag()), hn::Set(d, -w1.imag()));
        const auto vw2r = hn::Set(d, w2.real());
        const auto vw2i_alt = hn::OddEven(hn::Set(d, w2.imag()), hn::Set(d, -w2.imag()));
        for (; i + lanes <= count; i += lanes) {
            const auto c0 = hn::LoadU(d, xp0 + i);
            const auto c1 = hn::LoadU(d, xp1 + i);
            const auto c2 = hn::LoadU(d, xp2 + i);
            auto dv = hn::Mul(c0, vw0);
            dv = hn::MulAdd(c1, vw1r, dv);
            dv = hn::MulAdd(hn::Reverse2(d, c1), vw1i_alt, dv);
            dv = hn::MulAdd(c2, vw2r, dv);
            dv = hn::MulAdd(hn::Reverse2(d, c2), vw2i_alt, dv);
            const auto dv_rev = hn::Reverse2(d, dv);
            hn::StoreU(hn::NegMulAdd(dv, vw0, c0), d, xp0 + i);
            hn::StoreU(hn::MulAdd(dv_rev, vw1i_alt, hn::NegMulAdd(dv, vw1r, c1)), d, xp1 + i);
            hn::StoreU(hn::MulAdd(dv_rev, vw2i_alt, hn::NegMulAdd(dv, vw2r, c2)), d, xp2 + i);
        }
    }
    const C w1c = keel::conj(w1), w2c = keel::conj(w2);
    for (usize k = i / 2; k < m; ++k) {
        const C dval = col0[k] * w0 + col1[k] * w1 + col2[k] * w2;
        col0[k] -= dval * w0;
        col1[k] -= dval * w1c;
        col2[k] -= dval * w2c;
    }
}

template <ComplexScalar C>
void Zlaqr5SlabImpl(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges, const C* sh1,
                    const C* sh2, usize* pos, bool* started, bool& all_started, C* H_w, C* Q_w) {
    using R = RealOf<C>;
    usize max_q_row = 0;
    for (;;) {
        if (cur == l && !all_started) {
            usize b_next = 0;
            while (b_next < m_bulges && started[b_next]) ++b_next;
            if (b_next < m_bulges && (b_next == 0 || pos[b_next - 1] >= l + 3)) {
                started[b_next] = true;
                pos[b_next] = l;
                if (b_next + 1 == m_bulges) all_started = true;
            }
        }
        if (win_end < p) {
            if (all_started && pos[0] > win_end - 3) break;
        } else {
            if (all_started && pos[m_bulges - 1] >= p) break;
        }

        bool progressed = false;
        for (usize b = 0; b < m_bulges; ++b) {
            if (!started[b] || pos[b] >= p) continue;
            const usize gk = pos[b];
            if (win_end < p && gk > win_end - 3) continue;
            progressed = true;

            const usize k = gk - cur;
            const usize r = (gk <= p - 2) ? usize{3} : usize{2};
            if (r == 3) {
                C x0(R(0), R(0)), x1(R(0), R(0)), x2(R(0), R(0));
                if (gk == l) {
                    const C h00 = H_w[0], h01 = H_w[bdim];
                    const C h10 = H_w[1], h11 = H_w[1 + bdim];
                    const C h21 = H_w[2 + bdim];
                    const R s = Cabs1Fast(h00 - sh2[b]) + Cabs1Fast(h10);
                    if (s > R(0)) {
                        const R inv_s = R(1) / s;
                        const C h10s = h10 * inv_s;
                        const C d02s = (h00 - sh2[b]) * inv_s;
                        x0 = (h00 - sh1[b]) * d02s + h01 * h10s;
                        x1 = h10s * ((h00 - sh1[b]) + (h11 - sh2[b]));
                        x2 = h10s * h21;
                    }
                } else {
                    x0 = H_w[k + (k - 1) * bdim];
                    x1 = H_w[(k + 1) + (k - 1) * bdim];
                    x2 = H_w[(k + 2) + (k - 1) * bdim];
                }
                R w0 = R(0);
                C w1(R(0), R(0)), w2(R(0), R(0)), beta(R(0), R(0));
                if (MakeReflector3CFast<C>(x0, x1, x2, w0, w1, w2, beta)) {
                    const usize c0 = (gk > l) ? k : 0;
                    if (gk > l) {
                        H_w[k + (k - 1) * bdim] = beta;
                        H_w[(k + 1) + (k - 1) * bdim] = C(R(0), R(0));
                        H_w[(k + 2) + (k - 1) * bdim] = C(R(0), R(0));
                    }
                    Zlarfx3LeftImpl<C>(bdim - c0, H_w + k + c0 * bdim, bdim, w0, w1, w2);
                    const usize m_r = linalg_detail::linalg_min(k + 4, bdim);
                    Zlarfx3RightImpl<C>(m_r, H_w + k * bdim, H_w + (k + 1) * bdim, H_w + (k + 2) * bdim, w0, w1, w2);
                    if (k + 2 > max_q_row) max_q_row = k + 2;
                    Zlarfx3RightImpl<C>(max_q_row + 1, Q_w + k * bdim, Q_w + (k + 1) * bdim, Q_w + (k + 2) * bdim, w0,
                                        w1, w2);
                }
            } else {
                const C x0 = (gk == l) ? (H_w[0] - sh2[b]) : H_w[k + (k - 1) * bdim];
                const C x1 = (gk == l) ? H_w[1] : H_w[(k + 1) + (k - 1) * bdim];
                R c = R(1);
                C s(R(0), R(0));
                if (MakeGivensCFast<C>(x0, x1, c, s)) {
                    const C s_conj = keel::conj(s);
                    const usize c0 = (gk > l) ? k : 0;
                    if (gk > l) {
                        H_w[k + (k - 1) * bdim] = c * x0 + s * x1;
                        H_w[(k + 1) + (k - 1) * bdim] = C(R(0), R(0));
                    }
                    Zlarfx2LeftImpl<C>(bdim - c0, H_w + k + c0 * bdim, bdim, c, s);
                    const usize r1 = linalg_detail::linalg_min(k + 2, bdim - 1);
                    RotComplexVec<C>(r1 + 1, H_w + k * bdim, H_w + (k + 1) * bdim, c, s_conj);
                    if (k + 1 > max_q_row) max_q_row = k + 1;
                    RotComplexVec<C>(max_q_row + 1, Q_w + k * bdim, Q_w + (k + 1) * bdim, c, s_conj);
                }
            }
            ++pos[b];
        }
        if (!progressed) break;
    }
}

void Zlaqr5SlabC32Kernel(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges, const c32* sh1,
                         const c32* sh2, usize* pos, bool* started, bool& all_started, c32* H_w, c32* Q_w) {
    Zlaqr5SlabImpl<c32>(bdim, cur, win_end, l, p, m_bulges, sh1, sh2, pos, started, all_started, H_w, Q_w);
}
void Zlaqr5SlabC64Kernel(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges, const c64* sh1,
                         const c64* sh2, usize* pos, bool* started, bool& all_started, c64* H_w, c64* Q_w) {
    Zlaqr5SlabImpl<c64>(bdim, cur, win_end, l, p, m_bulges, sh1, sh2, pos, started, all_started, H_w, Q_w);
}

} // namespace HWY_NAMESPACE
} // namespace keel::linalg
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::linalg {
using namespace blas;
using namespace lapack;


HWY_EXPORT(SwapF32Kernel);
HWY_EXPORT(SwapF64Kernel);
HWY_EXPORT(SwapC32Kernel);
HWY_EXPORT(SwapC64Kernel);

HWY_EXPORT(ScalF32Kernel);
HWY_EXPORT(ScalF64Kernel);
HWY_EXPORT(ScalC32Kernel);
HWY_EXPORT(ScalC64Kernel);
HWY_EXPORT(ScalC32RealKernel);
HWY_EXPORT(ScalC64RealKernel);

HWY_EXPORT(AxpyF32Kernel);
HWY_EXPORT(AxpyF64Kernel);
HWY_EXPORT(AxpyC32Kernel);
HWY_EXPORT(AxpyC64Kernel);
HWY_EXPORT(AxpycC32Kernel);
HWY_EXPORT(AxpycC64Kernel);

HWY_EXPORT(AxpbyF32Kernel);
HWY_EXPORT(AxpbyF64Kernel);
HWY_EXPORT(AxpbyC32Kernel);
HWY_EXPORT(AxpbyC64Kernel);

HWY_EXPORT(DotF32Kernel);
HWY_EXPORT(DotF64Kernel);
HWY_EXPORT(DsdotKernel);
HWY_EXPORT(DotcC32Kernel);
HWY_EXPORT(DotcC64Kernel);
HWY_EXPORT(DotuC32Kernel);
HWY_EXPORT(DotuC64Kernel);

HWY_EXPORT(Nrm2F32Kernel);
HWY_EXPORT(Nrm2F64Kernel);
HWY_EXPORT(Nrm2C32Kernel);
HWY_EXPORT(Nrm2C64Kernel);

HWY_EXPORT(AsumF32Kernel);
HWY_EXPORT(AsumF64Kernel);
HWY_EXPORT(AsumC32Kernel);
HWY_EXPORT(AsumC64Kernel);

HWY_EXPORT(SumF32Kernel);
HWY_EXPORT(SumF64Kernel);
HWY_EXPORT(SumC32Kernel);
HWY_EXPORT(SumC64Kernel);

HWY_EXPORT(IamaxF32Kernel);
HWY_EXPORT(IamaxF64Kernel);
HWY_EXPORT(IamaxC32Kernel);
HWY_EXPORT(IamaxC64Kernel);

HWY_EXPORT(IaminF32Kernel);
HWY_EXPORT(IaminF64Kernel);
HWY_EXPORT(IaminC32Kernel);
HWY_EXPORT(IaminC64Kernel);

HWY_EXPORT(RotF32Kernel);
HWY_EXPORT(RotF64Kernel);
HWY_EXPORT(RotCsKernel);
HWY_EXPORT(RotZdKernel);
HWY_EXPORT(RotC32Kernel);
HWY_EXPORT(RotC64Kernel);

HWY_EXPORT(RotmF32Kernel);
HWY_EXPORT(RotmF64Kernel);

HWY_EXPORT(SecularTridUmF32Kernel);
HWY_EXPORT(SecularTridUmF64Kernel);
HWY_EXPORT(SecularSvdUvmF32Kernel);
HWY_EXPORT(SecularSvdUvmF64Kernel);
HWY_EXPORT(Larfx3RightF32Kernel);
HWY_EXPORT(Larfx3RightF64Kernel);
HWY_EXPORT(Larfx3LeftF32Kernel);
HWY_EXPORT(Larfx3LeftF64Kernel);
HWY_EXPORT(Zlarfx2LeftC32Kernel);
HWY_EXPORT(Zlarfx2LeftC64Kernel);
HWY_EXPORT(Zlaqr5SlabC32Kernel);
HWY_EXPORT(Zlaqr5SlabC64Kernel);

namespace {

template <typename T>
[[nodiscard]] constexpr usize blas1_elem_align() noexcept {
    return (64 / sizeof(T) >= 8) ? (64 / sizeof(T)) : 8;
}

template <typename T>
[[nodiscard]] inline bool blas1_disjoint(const T* x, const T* y, usize n) noexcept {
    const usize xb = reinterpret_cast<usize>(x);
    const usize xe = reinterpret_cast<usize>(x + n);
    const usize yb = reinterpret_cast<usize>(y);
    const usize ye = reinterpret_cast<usize>(y + n);
    return (xe <= yb) || (ye <= xb);
}

constexpr usize kBlas1MinBytes1Vec = 524288;
constexpr usize kBlas1MinBytes2Vec = 786432;

template <LinalgScalar T>
inline void swap_1t(usize n, T* x, T* y) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(SwapF32Kernel)(n, x, y);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(SwapF64Kernel)(n, x, y);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(SwapC32Kernel)(n, x, y);
    } else {
        HWY_DYNAMIC_DISPATCH(SwapC64Kernel)(n, x, y);
    }
}

template <LinalgScalar T>
inline void scal_1t(usize n, T alpha, T* x) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(ScalF32Kernel)(n, alpha, x);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(ScalF64Kernel)(n, alpha, x);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(ScalC32Kernel)(n, alpha, x);
    } else {
        HWY_DYNAMIC_DISPATCH(ScalC64Kernel)(n, alpha, x);
    }
}

template <ComplexScalar C>
inline void scal_real_1t(usize n, RealOf<C> alpha, C* x) noexcept {
    if constexpr (IsSame<C, c32>) {
        HWY_DYNAMIC_DISPATCH(ScalC32RealKernel)(n, alpha, x);
    } else {
        HWY_DYNAMIC_DISPATCH(ScalC64RealKernel)(n, alpha, x);
    }
}

template <LinalgScalar T>
inline void axpy_1t(usize n, ScalarOf<T> alpha, const T* x, T* y) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(AxpyF32Kernel)(n, alpha, x, y);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(AxpyF64Kernel)(n, alpha, x, y);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(AxpyC32Kernel)(n, alpha, x, y);
    } else {
        HWY_DYNAMIC_DISPATCH(AxpyC64Kernel)(n, alpha, x, y);
    }
}

template <ComplexScalar C>
inline void axpyc_1t(usize n, ScalarOf<C> alpha, const C* x, C* y) noexcept {
    if constexpr (IsSame<C, c32>) {
        HWY_DYNAMIC_DISPATCH(AxpycC32Kernel)(n, alpha, x, y);
    } else {
        HWY_DYNAMIC_DISPATCH(AxpycC64Kernel)(n, alpha, x, y);
    }
}

template <LinalgScalar T>
inline void axpby_1t(usize n, ScalarOf<T> alpha, const T* x, ScalarOf<T> beta, T* y) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(AxpbyF32Kernel)(n, alpha, x, beta, y);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(AxpbyF64Kernel)(n, alpha, x, beta, y);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(AxpbyC32Kernel)(n, alpha, x, beta, y);
    } else {
        HWY_DYNAMIC_DISPATCH(AxpbyC64Kernel)(n, alpha, x, beta, y);
    }
}

template <RealScalar R>
inline R dot_1t(usize n, const R* x, const R* y) noexcept {
    if constexpr (IsSame<R, f32>) {
        return HWY_DYNAMIC_DISPATCH(DotF32Kernel)(n, x, y);
    } else {
        return HWY_DYNAMIC_DISPATCH(DotF64Kernel)(n, x, y);
    }
}

template <ComplexScalar C>
inline C dotc_1t(usize n, const C* x, const C* y) noexcept {
    if constexpr (IsSame<C, c32>) {
        return HWY_DYNAMIC_DISPATCH(DotcC32Kernel)(n, x, y);
    } else {
        return HWY_DYNAMIC_DISPATCH(DotcC64Kernel)(n, x, y);
    }
}

template <ComplexScalar C>
inline C dotu_1t(usize n, const C* x, const C* y) noexcept {
    if constexpr (IsSame<C, c32>) {
        return HWY_DYNAMIC_DISPATCH(DotuC32Kernel)(n, x, y);
    } else {
        return HWY_DYNAMIC_DISPATCH(DotuC64Kernel)(n, x, y);
    }
}

template <LinalgScalar T>
inline RealOf<T> nrm2_1t(usize n, const T* x) noexcept {
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(Nrm2F32Kernel)(n, x);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(Nrm2F64Kernel)(n, x);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(Nrm2C32Kernel)(n, x);
    } else {
        return HWY_DYNAMIC_DISPATCH(Nrm2C64Kernel)(n, x);
    }
}

template <LinalgScalar T>
inline RealOf<T> asum_1t(usize n, const T* x) noexcept {
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(AsumF32Kernel)(n, x);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(AsumF64Kernel)(n, x);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(AsumC32Kernel)(n, x);
    } else {
        return HWY_DYNAMIC_DISPATCH(AsumC64Kernel)(n, x);
    }
}

template <LinalgScalar T>
inline RealOf<T> sum_1t(usize n, const T* x) noexcept {
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(SumF32Kernel)(n, x);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(SumF64Kernel)(n, x);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(SumC32Kernel)(n, x);
    } else {
        return HWY_DYNAMIC_DISPATCH(SumC64Kernel)(n, x);
    }
}

template <LinalgScalar T>
inline usize iamax_1t(usize n, const T* x) noexcept {
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(IamaxF32Kernel)(n, x);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(IamaxF64Kernel)(n, x);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(IamaxC32Kernel)(n, x);
    } else {
        return HWY_DYNAMIC_DISPATCH(IamaxC64Kernel)(n, x);
    }
}

template <LinalgScalar T>
inline usize iamin_1t(usize n, const T* x) noexcept {
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(IaminF32Kernel)(n, x);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(IaminF64Kernel)(n, x);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(IaminC32Kernel)(n, x);
    } else {
        return HWY_DYNAMIC_DISPATCH(IaminC64Kernel)(n, x);
    }
}

template <LinalgScalar T>
inline void rot_1t(usize n, T* x, T* y, RealOf<T> c, T s) noexcept {
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(RotF32Kernel)(n, x, y, c, s);
    } else if constexpr (IsSame<T, f64>) {
        HWY_DYNAMIC_DISPATCH(RotF64Kernel)(n, x, y, c, s);
    } else if constexpr (IsSame<T, c32>) {
        HWY_DYNAMIC_DISPATCH(RotC32Kernel)(n, x, y, c, s);
    } else {
        HWY_DYNAMIC_DISPATCH(RotC64Kernel)(n, x, y, c, s);
    }
}

template <ComplexScalar C>
inline void rot_real_1t(usize n, C* x, C* y, RealOf<C> c, RealOf<C> s) noexcept {
    if constexpr (IsSame<C, c32>) {
        HWY_DYNAMIC_DISPATCH(RotCsKernel)(n, x, y, c, s);
    } else {
        HWY_DYNAMIC_DISPATCH(RotZdKernel)(n, x, y, c, s);
    }
}

template <RealScalar R>
inline void rotm_1t(usize n, R* x, R* y, const R* param) noexcept {
    if constexpr (IsSame<R, f32>) {
        HWY_DYNAMIC_DISPATCH(RotmF32Kernel)(n, x, y, param);
    } else {
        HWY_DYNAMIC_DISPATCH(RotmF64Kernel)(n, x, y, param);
    }
}

} // namespace

namespace blas {

template <LinalgScalar T>
void swap(usize n, T* x, T* y) noexcept {
    if (n == 0 || x == y) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        swap_1t(n, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) swap_1t(end - beg, x + beg, y + beg);
    });
}

template <LinalgScalar T>
void copy(usize n, const T* x, T* y) noexcept {
    if (n == 0 || x == y) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::copy_unit(n, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::copy_unit(end - beg, x + beg, y + beg);
    });
}

template <LinalgScalar T>
void scal(usize n, T alpha, T* x) noexcept {
    if (n == 0 || alpha == T(1)) return;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) {
        scal_1t(n, alpha, x);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) scal_1t(end - beg, alpha, x + beg);
    });
}

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x) noexcept {
    if (n == 0 || alpha == RealOf<C>(1)) return;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(C));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) {
        scal_real_1t(n, alpha, x);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) scal_real_1t(end - beg, alpha, x + beg);
    });
}

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, T* y) noexcept {
    if (n == 0 || alpha == T(0)) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt =
        (x == y || blas1_disjoint(x, y, n)) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        axpy_1t(n, alpha, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) axpy_1t(end - beg, alpha, x + beg, y + beg);
    });
}

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, C* y) noexcept {
    if (n == 0 || alpha == C(RealOf<C>(0), RealOf<C>(0))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt =
        (x == y || blas1_disjoint(x, y, n)) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        axpyc_1t(n, alpha, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) axpyc_1t(end - beg, alpha, x + beg, y + beg);
    });
}

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, ScalarOf<T> beta, T* y) noexcept {
    if (n == 0 || (alpha == T(0) && beta == T(1))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt =
        (x == y || blas1_disjoint(x, y, n)) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        axpby_1t(n, alpha, x, beta, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) axpby_1t(end - beg, alpha, x + beg, beta, y + beg);
    });
}

template <RealScalar R>
R dot(usize n, const R* x, const R* y) noexcept {
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(R));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return dot_1t(n, x, y);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<R>(), beg, end);
        if (beg < end) partials[tid] = dot_1t(end - beg, x + beg, y + beg);
    });
    R total = R(0);
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

f64 dsdot(usize n, const f32* x, const f32* y) noexcept {
    if (n == 0) return 0.0;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(f32));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return HWY_DYNAMIC_DISPATCH(DsdotKernel)(n, x, y);
    f64 partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<f32>(), beg, end);
        if (beg < end) partials[tid] = HWY_DYNAMIC_DISPATCH(DsdotKernel)(end - beg, x + beg, y + beg);
    });
    f64 total = 0.0;
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <ComplexScalar C>
C dotc(usize n, const C* x, const C* y) noexcept {
    using R = RealOf<C>;
    if (n == 0) return C(R(0), R(0));
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return dotc_1t(n, x, y);
    C partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) partials[tid] = dotc_1t(end - beg, x + beg, y + beg);
    });
    C total(R(0), R(0));
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <ComplexScalar C>
C dotu(usize n, const C* x, const C* y) noexcept {
    using R = RealOf<C>;
    if (n == 0) return C(R(0), R(0));
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return dotu_1t(n, x, y);
    C partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) partials[tid] = dotu_1t(end - beg, x + beg, y + beg);
    });
    C total(R(0), R(0));
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <LinalgScalar T>
RealOf<T> nrm2(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return nrm2_1t(n, x);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) partials[tid] = nrm2_1t(end - beg, x + beg);
    });
    R total_scale = R(0);
    R total_ssq = R(1);
    bool has_inf = false;
    for (u32 t = 0u; t < used_nt; ++t) {
        const R v = partials[t];
        if (keel::is_nan(v)) return Limits<R>::quiet_nan();
        if (keel::is_inf(v)) {
            has_inf = true;
        } else if (v > R(0)) {
            blas1_scalar::combine_ssq(total_scale, total_ssq, v, R(1));
        }
    }
    if (has_inf) return Limits<R>::infinity();
    if (total_scale == R(0)) return R(0);
    return total_scale * keel::sqrt(total_ssq);
}

template <LinalgScalar T>
RealOf<T> asum(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return asum_1t(n, x);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) partials[tid] = asum_1t(end - beg, x + beg);
    });
    R total = R(0);
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <LinalgScalar T>
RealOf<T> sum(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return sum_1t(n, x);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) partials[tid] = sum_1t(end - beg, x + beg);
    });
    R total = R(0);
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <LinalgScalar T>
usize iamax(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n <= 1) return 0;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return iamax_1t(n, x);
    usize best_idxs[linalg_detail::kMaxTeamThreads]{};
    R best_vals[linalg_detail::kMaxTeamThreads]{};
    bool valid_chunks[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) {
            const usize gi = beg + iamax_1t(end - beg, x + beg);
            best_idxs[tid] = gi;
            best_vals[tid] = blas1_scalar::norm1(x[gi]);
            valid_chunks[tid] = true;
        }
    });
    R best_val = blas1_scalar::norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (u32 t = 0u; t < used_nt; ++t) {
        if (!valid_chunks[t]) continue;
        const R cv = best_vals[t];
        if (keel::is_nan(cv)) return iamax_1t(n, x);
        if (cv > best_val) {
            best_val = cv;
            best_idx = best_idxs[t];
        }
    }
    return best_idx;
}

template <LinalgScalar T>
usize iamin(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n <= 1) return 0;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return iamin_1t(n, x);
    usize best_idxs[linalg_detail::kMaxTeamThreads]{};
    R best_vals[linalg_detail::kMaxTeamThreads]{};
    bool valid_chunks[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) {
            const usize gi = beg + iamin_1t(end - beg, x + beg);
            best_idxs[tid] = gi;
            best_vals[tid] = blas1_scalar::norm1(x[gi]);
            valid_chunks[tid] = true;
        }
    });
    R best_val = blas1_scalar::norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (u32 t = 0u; t < used_nt; ++t) {
        if (!valid_chunks[t]) continue;
        const R cv = best_vals[t];
        if (keel::is_nan(cv)) return iamin_1t(n, x);
        if (cv < best_val) {
            best_val = cv;
            best_idx = best_idxs[t];
        }
    }
    return best_idx;
}

template <LinalgScalar T>
void rot(usize n, T* x, T* y, RealOf<T> c, T s) noexcept {
    if (n == 0 || (c == RealOf<T>(1) && s == T(0))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec, 8u) : 1u;
    if (nt <= 1u) {
        rot_1t(n, x, y, c, s);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) rot_1t(end - beg, x + beg, y + beg, c, s);
    });
}

template <ComplexScalar C>
void rot(usize n, C* x, C* y, RealOf<C> c, RealOf<C> s) noexcept {
    if (n == 0 || (c == RealOf<C>(1) && s == RealOf<C>(0))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec, 8u) : 1u;
    if (nt <= 1u) {
        rot_real_1t(n, x, y, c, s);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) rot_real_1t(end - beg, x + beg, y + beg, c, s);
    });
}

template <RealScalar R>
void rotm(usize n, R* x, R* y, const R* param) noexcept {
    if (n == 0 || param == nullptr || param[0] == R(-2)) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(R));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        rotm_1t(n, x, y, param);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<R>(), beg, end);
        if (beg < end) rotm_1t(end - beg, x + beg, y + beg, param);
    });
}

template void swap<f32>(usize, f32*, f32*) noexcept;
template void swap<f64>(usize, f64*, f64*) noexcept;
template void swap<c32>(usize, c32*, c32*) noexcept;
template void swap<c64>(usize, c64*, c64*) noexcept;

template void copy<f32>(usize, const f32*, f32*) noexcept;
template void copy<f64>(usize, const f64*, f64*) noexcept;
template void copy<c32>(usize, const c32*, c32*) noexcept;
template void copy<c64>(usize, const c64*, c64*) noexcept;

template void scal<f32>(usize, f32, f32*) noexcept;
template void scal<f64>(usize, f64, f64*) noexcept;
template void scal<c32>(usize, c32, c32*) noexcept;
template void scal<c64>(usize, c64, c64*) noexcept;
template void scal<c32>(usize, f32, c32*) noexcept;
template void scal<c64>(usize, f64, c64*) noexcept;

template void axpy<f32>(usize, f32, const f32*, f32*) noexcept;
template void axpy<f64>(usize, f64, const f64*, f64*) noexcept;
template void axpy<c32>(usize, c32, const c32*, c32*) noexcept;
template void axpy<c64>(usize, c64, const c64*, c64*) noexcept;

template void axpyc<c32>(usize, c32, const c32*, c32*) noexcept;
template void axpyc<c64>(usize, c64, const c64*, c64*) noexcept;

template void axpby<f32>(usize, f32, const f32*, f32, f32*) noexcept;
template void axpby<f64>(usize, f64, const f64*, f64, f64*) noexcept;
template void axpby<c32>(usize, c32, const c32*, c32, c32*) noexcept;
template void axpby<c64>(usize, c64, const c64*, c64, c64*) noexcept;

template f32 dot<f32>(usize, const f32*, const f32*) noexcept;
template f64 dot<f64>(usize, const f64*, const f64*) noexcept;

template c32 dotc<c32>(usize, const c32*, const c32*) noexcept;
template c64 dotc<c64>(usize, const c64*, const c64*) noexcept;

template c32 dotu<c32>(usize, const c32*, const c32*) noexcept;
template c64 dotu<c64>(usize, const c64*, const c64*) noexcept;

template f32 nrm2<f32>(usize, const f32*) noexcept;
template f64 nrm2<f64>(usize, const f64*) noexcept;
template f32 nrm2<c32>(usize, const c32*) noexcept;
template f64 nrm2<c64>(usize, const c64*) noexcept;

template f32 asum<f32>(usize, const f32*) noexcept;
template f64 asum<f64>(usize, const f64*) noexcept;
template f32 asum<c32>(usize, const c32*) noexcept;
template f64 asum<c64>(usize, const c64*) noexcept;

template f32 sum<f32>(usize, const f32*) noexcept;
template f64 sum<f64>(usize, const f64*) noexcept;
template f32 sum<c32>(usize, const c32*) noexcept;
template f64 sum<c64>(usize, const c64*) noexcept;

template usize iamax<f32>(usize, const f32*) noexcept;
template usize iamax<f64>(usize, const f64*) noexcept;
template usize iamax<c32>(usize, const c32*) noexcept;
template usize iamax<c64>(usize, const c64*) noexcept;

template usize iamin<f32>(usize, const f32*) noexcept;
template usize iamin<f64>(usize, const f64*) noexcept;
template usize iamin<c32>(usize, const c32*) noexcept;
template usize iamin<c64>(usize, const c64*) noexcept;

template void rot<f32>(usize, f32*, f32*, f32, f32) noexcept;
template void rot<f64>(usize, f64*, f64*, f64, f64) noexcept;
template void rot<c32>(usize, c32*, c32*, f32, c32) noexcept;
template void rot<c64>(usize, c64*, c64*, f64, c64) noexcept;
template void rot<c32>(usize, c32*, c32*, f32, f32) noexcept;
template void rot<c64>(usize, c64*, c64*, f64, f64) noexcept;

template void rotm<f32>(usize, f32*, f32*, const f32*) noexcept;
template void rotm<f64>(usize, f64*, f64*, const f64*) noexcept;

} // namespace blas

namespace linalg_detail {

void secular_trid_um_highway_f32(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, f32* d_final, f32* UM,
                                 f64* work_f64) noexcept {
    HWY_DYNAMIC_DISPATCH(SecularTridUmF32Kernel)(K, rho, orgnrm, d, z, d_final, UM, work_f64);
}
void secular_trid_um_highway_f64(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, f64* d_final, f64* UM,
                                 f64* work_f64) noexcept {
    HWY_DYNAMIC_DISPATCH(SecularTridUmF64Kernel)(K, rho, orgnrm, d, z, d_final, UM, work_f64);
}
void secular_svd_uvm_highway_f32(usize K, f64 orgnrm, const f64* ds, const f64* z, f32* s_final, f32* UM, f32* VM,
                                 f64* work_f64) noexcept {
    HWY_DYNAMIC_DISPATCH(SecularSvdUvmF32Kernel)(K, orgnrm, ds, z, s_final, UM, VM, work_f64);
}
void secular_svd_uvm_highway_f64(usize K, f64 orgnrm, const f64* ds, const f64* z, f64* s_final, f64* UM, f64* VM,
                                 f64* work_f64) noexcept {
    HWY_DYNAMIC_DISPATCH(SecularSvdUvmF64Kernel)(K, orgnrm, ds, z, s_final, UM, VM, work_f64);
}
void larfx3_right_highway_f32(usize m, f32* col0, f32* col1, f32* col2, f32 tau, f32 v0, f32 v1, f32 v2) noexcept {
    HWY_DYNAMIC_DISPATCH(Larfx3RightF32Kernel)(m, col0, col1, col2, tau, v0, v1, v2);
}
void larfx3_right_highway_f64(usize m, f64* col0, f64* col1, f64* col2, f64 tau, f64 v0, f64 v1, f64 v2) noexcept {
    HWY_DYNAMIC_DISPATCH(Larfx3RightF64Kernel)(m, col0, col1, col2, tau, v0, v1, v2);
}
void larfx3_left_highway_f32(usize ncols, f32* row_base, usize ldm, f32 tau, f32 v0, f32 v1, f32 v2) noexcept {
    HWY_DYNAMIC_DISPATCH(Larfx3LeftF32Kernel)(ncols, row_base, ldm, tau, v0, v1, v2);
}
void larfx3_left_highway_f64(usize ncols, f64* row_base, usize ldm, f64 tau, f64 v0, f64 v1, f64 v2) noexcept {
    HWY_DYNAMIC_DISPATCH(Larfx3LeftF64Kernel)(ncols, row_base, ldm, tau, v0, v1, v2);
}
void zlarfx2_left_highway_c32(usize ncols, c32* row_base, usize ldm, f32 c, c32 s) noexcept {
    HWY_DYNAMIC_DISPATCH(Zlarfx2LeftC32Kernel)(ncols, row_base, ldm, c, s);
}
void zlarfx2_left_highway_c64(usize ncols, c64* row_base, usize ldm, f64 c, c64 s) noexcept {
    HWY_DYNAMIC_DISPATCH(Zlarfx2LeftC64Kernel)(ncols, row_base, ldm, c, s);
}
void zlaqr5_slab_highway_c32(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges,
                             const c32* sh1, const c32* sh2, usize* pos, bool* started, bool& all_started, c32* H_w,
                             c32* Q_w) noexcept {
    HWY_DYNAMIC_DISPATCH(Zlaqr5SlabC32Kernel)(bdim, cur, win_end, l, p, m_bulges, sh1, sh2, pos, started, all_started,
                                              H_w, Q_w);
}
void zlaqr5_slab_highway_c64(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges,
                             const c64* sh1, const c64* sh2, usize* pos, bool* started, bool& all_started, c64* H_w,
                             c64* Q_w) noexcept {
    HWY_DYNAMIC_DISPATCH(Zlaqr5SlabC64Kernel)(bdim, cur, win_end, l, p, m_bulges, sh1, sh2, pos, started, all_started,
                                              H_w, Q_w);
}

} // namespace linalg_detail

} // namespace keel::linalg
#endif
