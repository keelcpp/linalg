#include "keel/linalg.h"
#include "keel/math.h"
#include "blas1_scalar.h"
#include "linalg_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "blas1_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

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
    if (lanes >= 2 && lanes <= 64) {
        alignas(64) R ai_signs[64];
        for (usize k = 0; k < lanes; k += 2) {
            ai_signs[k + 0] = -alpha.imag();
            ai_signs[k + 1] = alpha.imag();
        }
        const auto v_ar = hn::Set(d, alpha.real());
        const auto v_ai = hn::Load(d, ai_signs);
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
void AxpyRealVec(usize n, R alpha, const R* x, R* y) {
    if (n == 0 || alpha == R(0)) return;
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 0 * lanes), va, hn::LoadU(d, y + i + 0 * lanes)), d,
                   y + i + 0 * lanes);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 1 * lanes), va, hn::LoadU(d, y + i + 1 * lanes)), d,
                   y + i + 1 * lanes);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 2 * lanes), va, hn::LoadU(d, y + i + 2 * lanes)), d,
                   y + i + 2 * lanes);
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i + 3 * lanes), va, hn::LoadU(d, y + i + 3 * lanes)), d,
                   y + i + 3 * lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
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
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const usize count = n * 2;
    const R* xp = reinterpret_cast<const R*>(x);
    R* yp = reinterpret_cast<R*>(y);
    usize i = 0;
    if (lanes >= 2 && lanes <= 64) {
        alignas(64) R same_arr[64];
        alignas(64) R cross_arr[64];
        for (usize k = 0; k < lanes; k += 2) {
            if constexpr (ConjX) {
                same_arr[k + 0] = alpha.real();
                same_arr[k + 1] = -alpha.real();
                cross_arr[k + 0] = alpha.imag();
                cross_arr[k + 1] = alpha.imag();
            } else {
                same_arr[k + 0] = alpha.real();
                same_arr[k + 1] = alpha.real();
                cross_arr[k + 0] = -alpha.imag();
                cross_arr[k + 1] = alpha.imag();
            }
        }
        const auto v_same = hn::Load(d, same_arr);
        const auto v_cross = hn::Load(d, cross_arr);
        for (; i + 2 * lanes <= count; i += 2 * lanes) {
            const auto vx0 = hn::LoadU(d, xp + i + 0 * lanes);
            const auto vx1 = hn::LoadU(d, xp + i + 1 * lanes);
            auto vy0 = hn::LoadU(d, yp + i + 0 * lanes);
            auto vy1 = hn::LoadU(d, yp + i + 1 * lanes);
            vy0 = hn::MulAdd(vx0, v_same, vy0);
            vy1 = hn::MulAdd(vx1, v_same, vy1);
            vy0 = hn::MulAdd(hn::Reverse2(d, vx0), v_cross, vy0);
            vy1 = hn::MulAdd(hn::Reverse2(d, vx1), v_cross, vy1);
            hn::StoreU(vy0, d, yp + i + 0 * lanes);
            hn::StoreU(vy1, d, yp + i + 1 * lanes);
        }
        for (; i + lanes <= count; i += lanes) {
            const auto vx0 = hn::LoadU(d, xp + i);
            auto vy0 = hn::LoadU(d, yp + i);
            vy0 = hn::MulAdd(vx0, v_same, vy0);
            vy0 = hn::MulAdd(hn::Reverse2(d, vx0), v_cross, vy0);
            hn::StoreU(vy0, d, yp + i);
        }
    }
    for (usize c = i / 2; c < n; ++c) {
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
    if (lanes >= 2 && lanes <= 64) {
        alignas(64) R ai_signs[64];
        alignas(64) R bi_signs[64];
        for (usize k = 0; k < lanes; k += 2) {
            ai_signs[k + 0] = -alpha.imag();
            ai_signs[k + 1] = alpha.imag();
            bi_signs[k + 0] = -beta.imag();
            bi_signs[k + 1] = beta.imag();
        }
        const auto v_ar = hn::Set(d, alpha.real());
        const auto v_ai = hn::Load(d, ai_signs);
        if (b0) {
            for (; i + lanes <= count; i += lanes) {
                const auto vx = hn::LoadU(d, xp + i);
                const auto res = hn::MulAdd(hn::Reverse2(d, vx), v_ai, hn::Mul(vx, v_ar));
                hn::StoreU(res, d, yp + i);
            }
        } else {
            const auto v_br = hn::Set(d, beta.real());
            const auto v_bi = hn::Load(d, bi_signs);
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
    auto acc0 = hn::Zero(d);
    auto acc1 = hn::Zero(d);
    auto acc2 = hn::Zero(d);
    auto acc3 = hn::Zero(d);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        acc0 = hn::MulAdd(hn::LoadU(d, x + i + 0 * lanes), hn::LoadU(d, y + i + 0 * lanes), acc0);
        acc1 = hn::MulAdd(hn::LoadU(d, x + i + 1 * lanes), hn::LoadU(d, y + i + 1 * lanes), acc1);
        acc2 = hn::MulAdd(hn::LoadU(d, x + i + 2 * lanes), hn::LoadU(d, y + i + 2 * lanes), acc2);
        acc3 = hn::MulAdd(hn::LoadU(d, x + i + 3 * lanes), hn::LoadU(d, y + i + 3 * lanes), acc3);
    }
    for (; i + lanes <= n; i += lanes) {
        acc0 = hn::MulAdd(hn::LoadU(d, x + i), hn::LoadU(d, y + i), acc0);
    }
    R total = hn::ReduceSum(d, hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3)));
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
    const usize count = n * 2;
    const R* xp = reinterpret_cast<const R*>(x);
    const R* yp = reinterpret_cast<const R*>(y);
    R sum_rr = R(0);
    R sum_ii = R(0);
    R sum_ri = R(0);
    R sum_ir = R(0);
    usize i = 0;
    if (lanes >= 2 && lanes <= 64) {
        auto same0 = hn::Zero(d);
        auto same1 = hn::Zero(d);
        auto cross0 = hn::Zero(d);
        auto cross1 = hn::Zero(d);
        for (; i + 2 * lanes <= count; i += 2 * lanes) {
            const auto vx0 = hn::LoadU(d, xp + i + 0 * lanes);
            const auto vy0 = hn::LoadU(d, yp + i + 0 * lanes);
            same0 = hn::MulAdd(vx0, vy0, same0);
            cross0 = hn::MulAdd(vx0, hn::Reverse2(d, vy0), cross0);
            const auto vx1 = hn::LoadU(d, xp + i + 1 * lanes);
            const auto vy1 = hn::LoadU(d, yp + i + 1 * lanes);
            same1 = hn::MulAdd(vx1, vy1, same1);
            cross1 = hn::MulAdd(vx1, hn::Reverse2(d, vy1), cross1);
        }
        for (; i + lanes <= count; i += lanes) {
            const auto vx0 = hn::LoadU(d, xp + i);
            const auto vy0 = hn::LoadU(d, yp + i);
            same0 = hn::MulAdd(vx0, vy0, same0);
            cross0 = hn::MulAdd(vx0, hn::Reverse2(d, vy0), cross0);
        }
        alignas(64) R same_buf[64];
        alignas(64) R cross_buf[64];
        hn::Store(hn::Add(same0, same1), d, same_buf);
        hn::Store(hn::Add(cross0, cross1), d, cross_buf);
        for (usize k = 0; k < lanes; k += 2) {
            sum_rr += same_buf[k + 0];
            sum_ii += same_buf[k + 1];
            sum_ri += cross_buf[k + 0];
            sum_ir += cross_buf[k + 1];
        }
    }
    R re = ConjX ? (sum_rr + sum_ii) : (sum_rr - sum_ii);
    R im = ConjX ? (sum_ri - sum_ir) : (sum_ri + sum_ir);
    for (usize c = i / 2; c < n; ++c) {
        const R xr = x[c].real();
        const R xi = x[c].imag();
        const R yr = y[c].real();
        const R yi = y[c].imag();
        if constexpr (ConjX) {
            re += xr * yr + xi * yi;
            im += xr * yi - xi * yr;
        } else {
            re += xr * yr - xi * yi;
            im += xr * yi + xi * yr;
        }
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
    auto a0 = hn::Zero(d);
    auto a1 = hn::Zero(d);
    auto a2 = hn::Zero(d);
    auto a3 = hn::Zero(d);
    usize i = 0;
    for (; i + 4 * lanes <= count; i += 4 * lanes) {
        a0 = hn::Add(a0, hn::Abs(hn::LoadU(d, x + i + 0 * lanes)));
        a1 = hn::Add(a1, hn::Abs(hn::LoadU(d, x + i + 1 * lanes)));
        a2 = hn::Add(a2, hn::Abs(hn::LoadU(d, x + i + 2 * lanes)));
        a3 = hn::Add(a3, hn::Abs(hn::LoadU(d, x + i + 3 * lanes)));
    }
    for (; i + lanes <= count; i += lanes) {
        a0 = hn::Add(a0, hn::Abs(hn::LoadU(d, x + i)));
    }
    R total = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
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
    if (lanes >= 2 && lanes <= 64) {
        alignas(64) R si_arr[64];
        alignas(64) R sr_neg_arr[64];
        for (usize k = 0; k < lanes; k += 2) {
            si_arr[k + 0] = -s.imag();
            si_arr[k + 1] = s.imag();
            sr_neg_arr[k + 0] = -s.real();
            sr_neg_arr[k + 1] = -s.real();
        }
        const auto vc = hn::Set(d, c);
        const auto vsr = hn::Set(d, s.real());
        const auto vsi = hn::Load(d, si_arr);
        const auto vnsr = hn::Load(d, sr_neg_arr);
        // -conj(s) = (-sr, +si) -> real part: -sr*xr - si*xi, imag part: -sr*xi + si*xr
        // so cross term multiplier is [-si, +si] == si_arr as well!
        for (; i + lanes <= count; i += lanes) {
            const auto vx = hn::LoadU(d, xp + i);
            const auto vy = hn::LoadU(d, yp + i);
            const auto nx = hn::MulAdd(hn::Reverse2(d, vy), vsi, hn::MulAdd(vy, vsr, hn::Mul(vx, vc)));
            const auto ny = hn::MulAdd(hn::Reverse2(d, vx), vsi, hn::MulAdd(vx, vnsr, hn::Mul(vy, vc)));
            hn::StoreU(nx, d, xp + i);
            hn::StoreU(ny, d, yp + i);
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

} // namespace HWY_NAMESPACE
} // namespace keel::linalg
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::linalg {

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

void swap(usize n, f32* x, f32* y) noexcept { HWY_DYNAMIC_DISPATCH(SwapF32Kernel)(n, x, y); }
void swap(usize n, f64* x, f64* y) noexcept { HWY_DYNAMIC_DISPATCH(SwapF64Kernel)(n, x, y); }
void swap(usize n, c32* x, c32* y) noexcept { HWY_DYNAMIC_DISPATCH(SwapC32Kernel)(n, x, y); }
void swap(usize n, c64* x, c64* y) noexcept { HWY_DYNAMIC_DISPATCH(SwapC64Kernel)(n, x, y); }

void copy(usize n, const f32* x, f32* y) noexcept { blas1_scalar::copy_unit(n, x, y); }
void copy(usize n, const f64* x, f64* y) noexcept { blas1_scalar::copy_unit(n, x, y); }
void copy(usize n, const c32* x, c32* y) noexcept { blas1_scalar::copy_unit(n, x, y); }
void copy(usize n, const c64* x, c64* y) noexcept { blas1_scalar::copy_unit(n, x, y); }

void scal(usize n, f32 alpha, f32* x) noexcept { HWY_DYNAMIC_DISPATCH(ScalF32Kernel)(n, alpha, x); }
void scal(usize n, f64 alpha, f64* x) noexcept { HWY_DYNAMIC_DISPATCH(ScalF64Kernel)(n, alpha, x); }
void scal(usize n, c32 alpha, c32* x) noexcept { HWY_DYNAMIC_DISPATCH(ScalC32Kernel)(n, alpha, x); }
void scal(usize n, c64 alpha, c64* x) noexcept { HWY_DYNAMIC_DISPATCH(ScalC64Kernel)(n, alpha, x); }
void scal(usize n, f32 alpha, c32* x) noexcept { HWY_DYNAMIC_DISPATCH(ScalC32RealKernel)(n, alpha, x); }
void scal(usize n, f64 alpha, c64* x) noexcept { HWY_DYNAMIC_DISPATCH(ScalC64RealKernel)(n, alpha, x); }

void axpy(usize n, f32 alpha, const f32* x, f32* y) noexcept { HWY_DYNAMIC_DISPATCH(AxpyF32Kernel)(n, alpha, x, y); }
void axpy(usize n, f64 alpha, const f64* x, f64* y) noexcept { HWY_DYNAMIC_DISPATCH(AxpyF64Kernel)(n, alpha, x, y); }
void axpy(usize n, c32 alpha, const c32* x, c32* y) noexcept { HWY_DYNAMIC_DISPATCH(AxpyC32Kernel)(n, alpha, x, y); }
void axpy(usize n, c64 alpha, const c64* x, c64* y) noexcept { HWY_DYNAMIC_DISPATCH(AxpyC64Kernel)(n, alpha, x, y); }

void axpyc(usize n, c32 alpha, const c32* x, c32* y) noexcept { HWY_DYNAMIC_DISPATCH(AxpycC32Kernel)(n, alpha, x, y); }
void axpyc(usize n, c64 alpha, const c64* x, c64* y) noexcept { HWY_DYNAMIC_DISPATCH(AxpycC64Kernel)(n, alpha, x, y); }

void axpby(usize n, f32 alpha, const f32* x, f32 beta, f32* y) noexcept {
    HWY_DYNAMIC_DISPATCH(AxpbyF32Kernel)(n, alpha, x, beta, y);
}
void axpby(usize n, f64 alpha, const f64* x, f64 beta, f64* y) noexcept {
    HWY_DYNAMIC_DISPATCH(AxpbyF64Kernel)(n, alpha, x, beta, y);
}
void axpby(usize n, c32 alpha, const c32* x, c32 beta, c32* y) noexcept {
    HWY_DYNAMIC_DISPATCH(AxpbyC32Kernel)(n, alpha, x, beta, y);
}
void axpby(usize n, c64 alpha, const c64* x, c64 beta, c64* y) noexcept {
    HWY_DYNAMIC_DISPATCH(AxpbyC64Kernel)(n, alpha, x, beta, y);
}

f32 dot(usize n, const f32* x, const f32* y) noexcept { return HWY_DYNAMIC_DISPATCH(DotF32Kernel)(n, x, y); }
f64 dot(usize n, const f64* x, const f64* y) noexcept { return HWY_DYNAMIC_DISPATCH(DotF64Kernel)(n, x, y); }
f64 dsdot(usize n, const f32* x, const f32* y) noexcept { return HWY_DYNAMIC_DISPATCH(DsdotKernel)(n, x, y); }
c32 dotc(usize n, const c32* x, const c32* y) noexcept { return HWY_DYNAMIC_DISPATCH(DotcC32Kernel)(n, x, y); }
c64 dotc(usize n, const c64* x, const c64* y) noexcept { return HWY_DYNAMIC_DISPATCH(DotcC64Kernel)(n, x, y); }
c32 dotu(usize n, const c32* x, const c32* y) noexcept { return HWY_DYNAMIC_DISPATCH(DotuC32Kernel)(n, x, y); }
c64 dotu(usize n, const c64* x, const c64* y) noexcept { return HWY_DYNAMIC_DISPATCH(DotuC64Kernel)(n, x, y); }

f32 nrm2(usize n, const f32* x) noexcept { return HWY_DYNAMIC_DISPATCH(Nrm2F32Kernel)(n, x); }
f64 nrm2(usize n, const f64* x) noexcept { return HWY_DYNAMIC_DISPATCH(Nrm2F64Kernel)(n, x); }
f32 nrm2(usize n, const c32* x) noexcept { return HWY_DYNAMIC_DISPATCH(Nrm2C32Kernel)(n, x); }
f64 nrm2(usize n, const c64* x) noexcept { return HWY_DYNAMIC_DISPATCH(Nrm2C64Kernel)(n, x); }

f32 asum(usize n, const f32* x) noexcept { return HWY_DYNAMIC_DISPATCH(AsumF32Kernel)(n, x); }
f64 asum(usize n, const f64* x) noexcept { return HWY_DYNAMIC_DISPATCH(AsumF64Kernel)(n, x); }
f32 asum(usize n, const c32* x) noexcept { return HWY_DYNAMIC_DISPATCH(AsumC32Kernel)(n, x); }
f64 asum(usize n, const c64* x) noexcept { return HWY_DYNAMIC_DISPATCH(AsumC64Kernel)(n, x); }

f32 sum(usize n, const f32* x) noexcept { return HWY_DYNAMIC_DISPATCH(SumF32Kernel)(n, x); }
f64 sum(usize n, const f64* x) noexcept { return HWY_DYNAMIC_DISPATCH(SumF64Kernel)(n, x); }
f32 sum(usize n, const c32* x) noexcept { return HWY_DYNAMIC_DISPATCH(SumC32Kernel)(n, x); }
f64 sum(usize n, const c64* x) noexcept { return HWY_DYNAMIC_DISPATCH(SumC64Kernel)(n, x); }

usize iamax(usize n, const f32* x) noexcept { return HWY_DYNAMIC_DISPATCH(IamaxF32Kernel)(n, x); }
usize iamax(usize n, const f64* x) noexcept { return HWY_DYNAMIC_DISPATCH(IamaxF64Kernel)(n, x); }
usize iamax(usize n, const c32* x) noexcept { return HWY_DYNAMIC_DISPATCH(IamaxC32Kernel)(n, x); }
usize iamax(usize n, const c64* x) noexcept { return HWY_DYNAMIC_DISPATCH(IamaxC64Kernel)(n, x); }

usize iamin(usize n, const f32* x) noexcept { return HWY_DYNAMIC_DISPATCH(IaminF32Kernel)(n, x); }
usize iamin(usize n, const f64* x) noexcept { return HWY_DYNAMIC_DISPATCH(IaminF64Kernel)(n, x); }
usize iamin(usize n, const c32* x) noexcept { return HWY_DYNAMIC_DISPATCH(IaminC32Kernel)(n, x); }
usize iamin(usize n, const c64* x) noexcept { return HWY_DYNAMIC_DISPATCH(IaminC64Kernel)(n, x); }

void rot(usize n, f32* x, f32* y, f32 c, f32 s) noexcept { HWY_DYNAMIC_DISPATCH(RotF32Kernel)(n, x, y, c, s); }
void rot(usize n, f64* x, f64* y, f64 c, f64 s) noexcept { HWY_DYNAMIC_DISPATCH(RotF64Kernel)(n, x, y, c, s); }
void rot(usize n, c32* x, c32* y, f32 c, f32 s) noexcept { HWY_DYNAMIC_DISPATCH(RotCsKernel)(n, x, y, c, s); }
void rot(usize n, c64* x, c64* y, f64 c, f64 s) noexcept { HWY_DYNAMIC_DISPATCH(RotZdKernel)(n, x, y, c, s); }
void rot(usize n, c32* x, c32* y, f32 c, c32 s) noexcept { HWY_DYNAMIC_DISPATCH(RotC32Kernel)(n, x, y, c, s); }
void rot(usize n, c64* x, c64* y, f64 c, c64 s) noexcept { HWY_DYNAMIC_DISPATCH(RotC64Kernel)(n, x, y, c, s); }

void rotm(usize n, f32* x, f32* y, const f32* param) noexcept { HWY_DYNAMIC_DISPATCH(RotmF32Kernel)(n, x, y, param); }
void rotm(usize n, f64* x, f64* y, const f64* param) noexcept { HWY_DYNAMIC_DISPATCH(RotmF64Kernel)(n, x, y, param); }

} // namespace keel::linalg
#endif
