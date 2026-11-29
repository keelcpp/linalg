#pragma once

#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg/types.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg::blas1_scalar {

[[nodiscard]] inline isize start_offset(usize n, isize inc) noexcept {
    return (inc < 0) ? ((-inc) * (as<isize>(n) - 1)) : isize{0};
}

template <typename T>
[[nodiscard]] inline auto norm1(const T& x) noexcept {
    if constexpr (ScalarTraits<T>::kIsComplex) {
        return keel::abs(x.real()) + keel::abs(x.imag());
    } else {
        return keel::abs(x);
    }
}

template <typename T>
[[nodiscard]] inline bool is_zero(const T& x) noexcept {
    if constexpr (ScalarTraits<T>::kIsComplex) {
        using R = RealOf<T>;
        return x.real() == R(0) && x.imag() == R(0);
    } else {
        return x == T(0);
    }
}

template <typename T>
[[nodiscard]] inline bool is_one(const T& x) noexcept {
    if constexpr (ScalarTraits<T>::kIsComplex) {
        using R = RealOf<T>;
        return x.real() == R(1) && x.imag() == R(0);
    } else {
        return x == T(1);
    }
}

template <typename T>
[[nodiscard]] inline T conj_val(const T& x) noexcept {
    if constexpr (ScalarTraits<T>::kIsComplex) {
        return keel::conj(x);
    } else {
        return x;
    }
}

// ============================================================================
// Overflow-Safe Sum of Squares (Blue / LAPACK lassq invariant: norm^2 = scale^2 * ssq)
// ============================================================================

template <RealScalar R>
inline void combine_ssq(R& scale, R& ssq, R b_scale, R b_ssq) noexcept {
    if (b_ssq == R(0) || b_scale == R(0)) return;
    if (scale == R(0) || ssq == R(0)) {
        scale = b_scale;
        ssq = b_ssq;
        return;
    }
    if (scale >= b_scale) {
        const R ratio = b_scale / scale;
        ssq += b_ssq * (ratio * ratio);
    } else {
        const R ratio = scale / b_scale;
        ssq = b_ssq + ssq * (ratio * ratio);
        scale = b_scale;
    }
}

template <RealScalar R>
inline void accum_lassq_scalar(R val, R& scale, R& ssq, bool& has_inf, bool& has_nan) noexcept {
    const R ax = keel::abs(val);
    if (keel::is_nan(ax)) {
        has_nan = true;
        return;
    }
    if (keel::is_inf(ax)) {
        has_inf = true;
        return;
    }
    if (ax != R(0)) {
        if (scale < ax) {
            const R r = scale / ax;
            ssq = R(1) + ssq * r * r;
            scale = ax;
        } else {
            const R r = ax / scale;
            ssq += r * r;
        }
    }
}

template <RealScalar R>
inline void lassq_range(const R* x, usize begin, usize end, R& scale, R& ssq, bool& has_inf, bool& has_nan) noexcept {
    for (usize i = begin; i < end; ++i) {
        accum_lassq_scalar(x[i], scale, ssq, has_inf, has_nan);
    }
}

// ============================================================================
// Unit-Stride Scalar Implementations (used by portable fallback & small tails)
// ============================================================================

template <typename T>
inline void swap_unit(usize n, T* x, T* y) noexcept {
    for (usize i = 0; i < n; ++i) {
        keel::swap(x[i], y[i]);
    }
}

template <typename T>
inline void copy_unit(usize n, const T* x, T* y) noexcept {
    if (n == 0 || x == y) return;
    keel::mem_copy(y, x, n * sizeof(T));
}

template <typename T, typename AlphaT>
inline void scal_unit(usize n, AlphaT alpha, T* x) noexcept {
    if (n == 0) return;
    if (is_zero(alpha)) {
        for (usize i = 0; i < n; ++i) x[i] = T(0);
        return;
    }
    if (is_one(alpha)) return;
    for (usize i = 0; i < n; ++i) {
        x[i] *= alpha;
    }
}

template <typename T>
inline void axpy_unit(usize n, T alpha, const T* x, T* y) noexcept {
    if (n == 0 || is_zero(alpha)) return;
    for (usize i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

template <typename C>
inline void axpyc_unit(usize n, C alpha, const C* x, C* y) noexcept {
    if (n == 0 || is_zero(alpha)) return;
    for (usize i = 0; i < n; ++i) {
        y[i] += alpha * keel::conj(x[i]);
    }
}

template <typename T>
inline void axpby_unit(usize n, T alpha, const T* x, T beta, T* y) noexcept {
    if (n == 0) return;
    const bool a0 = is_zero(alpha);
    const bool b0 = is_zero(beta);
    const bool b1 = is_one(beta);
    if (b0) {
        if (a0) {
            for (usize i = 0; i < n; ++i) y[i] = T(0);
        } else {
            for (usize i = 0; i < n; ++i) y[i] = alpha * x[i];
        }
        return;
    }
    if (a0) {
        scal_unit(n, beta, y);
        return;
    }
    if (b1) {
        axpy_unit(n, alpha, x, y);
        return;
    }
    for (usize i = 0; i < n; ++i) {
        y[i] = alpha * x[i] + beta * y[i];
    }
}

template <RealScalar R>
[[nodiscard]] inline R dot_unit(usize n, const R* x, const R* y) noexcept {
    R s0 = R(0);
    R s1 = R(0);
    R s2 = R(0);
    R s3 = R(0);
    usize i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += x[i + 0] * y[i + 0];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
    }
    R total = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        total += x[i] * y[i];
    }
    return total;
}

[[nodiscard]] inline f64 dsdot_unit(usize n, const f32* x, const f32* y) noexcept {
    f64 s0 = 0.0;
    f64 s1 = 0.0;
    f64 s2 = 0.0;
    f64 s3 = 0.0;
    usize i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += as<f64>(x[i + 0]) * as<f64>(y[i + 0]);
        s1 += as<f64>(x[i + 1]) * as<f64>(y[i + 1]);
        s2 += as<f64>(x[i + 2]) * as<f64>(y[i + 2]);
        s3 += as<f64>(x[i + 3]) * as<f64>(y[i + 3]);
    }
    f64 total = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        total += as<f64>(x[i]) * as<f64>(y[i]);
    }
    return total;
}

template <ComplexScalar C, bool ConjX>
[[nodiscard]] inline C dot_complex_unit(usize n, const C* x, const C* y) noexcept {
    using R = RealOf<C>;
    R re = R(0);
    R im = R(0);
    for (usize i = 0; i < n; ++i) {
        const R xr = x[i].real();
        const R xi = x[i].imag();
        const R yr = y[i].real();
        const R yi = y[i].imag();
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

template <typename T>
[[nodiscard]] inline RealOf<T> nrm2_unit(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    R scale = R(0);
    R ssq = R(1);
    bool has_inf = false;
    bool has_nan = false;
    if constexpr (ScalarTraits<T>::kIsComplex) {
        lassq_range(reinterpret_cast<const R*>(x), 0, n * 2, scale, ssq, has_inf, has_nan);
    } else {
        lassq_range(x, 0, n, scale, ssq, has_inf, has_nan);
    }
    if (has_nan) return Limits<R>::quiet_nan();
    if (has_inf) return Limits<R>::infinity();
    if (scale == R(0)) return R(0);
    return scale * keel::sqrt(ssq);
}

template <typename T>
[[nodiscard]] inline RealOf<T> asum_unit(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    const R* ptr = nullptr;
    usize count = n;
    if constexpr (ScalarTraits<T>::kIsComplex) {
        ptr = reinterpret_cast<const R*>(x);
        count = n * 2;
    } else {
        ptr = x;
    }
    R s0 = R(0);
    R s1 = R(0);
    R s2 = R(0);
    R s3 = R(0);
    usize i = 0;
    for (; i + 4 <= count; i += 4) {
        s0 += keel::abs(ptr[i + 0]);
        s1 += keel::abs(ptr[i + 1]);
        s2 += keel::abs(ptr[i + 2]);
        s3 += keel::abs(ptr[i + 3]);
    }
    R total = (s0 + s1) + (s2 + s3);
    for (; i < count; ++i) {
        total += keel::abs(ptr[i]);
    }
    return total;
}

template <typename T>
[[nodiscard]] inline RealOf<T> sum_unit(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    const R* ptr = nullptr;
    usize count = n;
    if constexpr (ScalarTraits<T>::kIsComplex) {
        ptr = reinterpret_cast<const R*>(x);
        count = n * 2;
    } else {
        ptr = x;
    }
    R s0 = R(0);
    R s1 = R(0);
    R s2 = R(0);
    R s3 = R(0);
    usize i = 0;
    for (; i + 4 <= count; i += 4) {
        s0 += ptr[i + 0];
        s1 += ptr[i + 1];
        s2 += ptr[i + 2];
        s3 += ptr[i + 3];
    }
    R total = (s0 + s1) + (s2 + s3);
    for (; i < count; ++i) {
        total += ptr[i];
    }
    return total;
}

template <typename T>
[[nodiscard]] inline usize iamax_unit(usize n, const T* x) noexcept {
    if (n <= 1) return 0;
    using R = RealOf<T>;
    R best_val = norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (usize i = 1; i < n; ++i) {
        const R v = norm1(x[i]);
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

template <typename T>
[[nodiscard]] inline usize iamin_unit(usize n, const T* x) noexcept {
    if (n <= 1) return 0;
    using R = RealOf<T>;
    R best_val = norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (usize i = 1; i < n; ++i) {
        const R v = norm1(x[i]);
        if (v < best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

template <typename T, typename SType>
inline void rot_unit(usize n, T* x, T* y, RealOf<T> c, SType s) noexcept {
    if (n == 0 || (c == RealOf<T>(1) && is_zero(s))) return;
    if constexpr (ScalarTraits<T>::kIsComplex && ScalarTraits<SType>::kIsComplex) {
        const SType s_conj = keel::conj(s);
        for (usize i = 0; i < n; ++i) {
            const T xi = x[i];
            const T yi = y[i];
            x[i] = c * xi + s * yi;
            y[i] = c * yi - s_conj * xi;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            const T xi = x[i];
            const T yi = y[i];
            x[i] = c * xi + s * yi;
            y[i] = c * yi - s * xi;
        }
    }
}

template <RealScalar R>
inline void rotm_unit(usize n, R* x, R* y, const R* param) noexcept {
    if (n == 0) return;
    const R flag = param[0];
    if (flag < R(-1)) return;
    if (flag < R(0)) {
        const R h11 = param[1];
        const R h21 = param[2];
        const R h12 = param[3];
        const R h22 = param[4];
        for (usize i = 0; i < n; ++i) {
            const R w = x[i];
            const R z = y[i];
            x[i] = w * h11 + z * h12;
            y[i] = w * h21 + z * h22;
        }
    } else if (flag == R(0)) {
        const R h21 = param[2];
        const R h12 = param[3];
        for (usize i = 0; i < n; ++i) {
            const R w = x[i];
            const R z = y[i];
            x[i] = w + z * h12;
            y[i] = w * h21 + z;
        }
    } else {
        const R h11 = param[1];
        const R h22 = param[4];
        for (usize i = 0; i < n; ++i) {
            const R w = x[i];
            const R z = y[i];
            x[i] = w * h11 + z;
            y[i] = -w + z * h22;
        }
    }
}

// ============================================================================
// Strided Scalar Implementations
// ============================================================================

template <typename T>
inline void swap_strided(usize n, T* x, isize incx, T* y, isize incy) noexcept {
    if (n == 0) return;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    for (usize i = 0; i < n; ++i) {
        keel::swap(x[ix], y[iy]);
        ix += incx;
        iy += incy;
    }
}

template <typename T>
inline void copy_strided(usize n, const T* x, isize incx, T* y, isize incy) noexcept {
    if (n == 0) return;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    for (usize i = 0; i < n; ++i) {
        y[iy] = x[ix];
        ix += incx;
        iy += incy;
    }
}

template <typename T, typename AlphaT>
inline void scal_strided(usize n, AlphaT alpha, T* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return;
    if (is_zero(alpha)) {
        for (usize i = 0; i < n; ++i) x[as<isize>(i) * incx] = T(0);
        return;
    }
    if (is_one(alpha)) return;
    for (usize i = 0; i < n; ++i) {
        x[as<isize>(i) * incx] *= alpha;
    }
}

template <typename T>
inline void axpy_strided(usize n, T alpha, const T* x, isize incx, T* y, isize incy) noexcept {
    if (n == 0 || is_zero(alpha)) return;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    for (usize i = 0; i < n; ++i) {
        y[iy] += alpha * x[ix];
        ix += incx;
        iy += incy;
    }
}

template <typename C>
inline void axpyc_strided(usize n, C alpha, const C* x, isize incx, C* y, isize incy) noexcept {
    if (n == 0 || is_zero(alpha)) return;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    for (usize i = 0; i < n; ++i) {
        y[iy] += alpha * keel::conj(x[ix]);
        ix += incx;
        iy += incy;
    }
}

template <typename T>
inline void axpby_strided(usize n, T alpha, const T* x, isize incx, T beta, T* y, isize incy) noexcept {
    if (n == 0) return;
    const bool a0 = is_zero(alpha);
    const bool b0 = is_zero(beta);
    const bool b1 = is_one(beta);
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    if (b0) {
        if (a0) {
            for (usize i = 0; i < n; ++i) {
                y[iy] = T(0);
                iy += incy;
            }
        } else {
            for (usize i = 0; i < n; ++i) {
                y[iy] = alpha * x[ix];
                ix += incx;
                iy += incy;
            }
        }
        return;
    }
    if (a0) {
        for (usize i = 0; i < n; ++i) {
            y[iy] *= beta;
            iy += incy;
        }
        return;
    }
    if (b1) {
        for (usize i = 0; i < n; ++i) {
            y[iy] += alpha * x[ix];
            ix += incx;
            iy += incy;
        }
        return;
    }
    for (usize i = 0; i < n; ++i) {
        y[iy] = alpha * x[ix] + beta * y[iy];
        ix += incx;
        iy += incy;
    }
}

template <RealScalar R>
[[nodiscard]] inline R dot_strided(usize n, const R* x, isize incx, const R* y, isize incy) noexcept {
    if (n == 0) return R(0);
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    R sum = R(0);
    for (usize i = 0; i < n; ++i) {
        sum += x[ix] * y[iy];
        ix += incx;
        iy += incy;
    }
    return sum;
}

[[nodiscard]] inline f64 dsdot_strided(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    if (n == 0) return 0.0;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        sum += as<f64>(x[ix]) * as<f64>(y[iy]);
        ix += incx;
        iy += incy;
    }
    return sum;
}

template <ComplexScalar C, bool ConjX>
[[nodiscard]] inline C dot_complex_strided(usize n, const C* x, isize incx, const C* y, isize incy) noexcept {
    using R = RealOf<C>;
    if (n == 0) return C(R(0), R(0));
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    R re = R(0);
    R im = R(0);
    for (usize i = 0; i < n; ++i) {
        const R xr = x[ix].real();
        const R xi = x[ix].imag();
        const R yr = y[iy].real();
        const R yi = y[iy].imag();
        if constexpr (ConjX) {
            re += xr * yr + xi * yi;
            im += xr * yi - xi * yr;
        } else {
            re += xr * yr - xi * yi;
            im += xr * yi + xi * yr;
        }
        ix += incx;
        iy += incy;
    }
    return C(re, im);
}

template <typename T>
[[nodiscard]] inline RealOf<T> nrm2_strided(usize n, const T* x, isize incx) noexcept {
    using R = RealOf<T>;
    if (n == 0 || incx <= 0) return R(0);
    R scale = R(0);
    R ssq = R(1);
    bool has_inf = false;
    bool has_nan = false;
    for (usize i = 0; i < n; ++i) {
        const T& v = x[as<isize>(i) * incx];
        if constexpr (ScalarTraits<T>::kIsComplex) {
            accum_lassq_scalar(v.real(), scale, ssq, has_inf, has_nan);
            accum_lassq_scalar(v.imag(), scale, ssq, has_inf, has_nan);
        } else {
            accum_lassq_scalar(v, scale, ssq, has_inf, has_nan);
        }
    }
    if (has_nan) return Limits<R>::quiet_nan();
    if (has_inf) return Limits<R>::infinity();
    if (scale == R(0)) return R(0);
    return scale * keel::sqrt(ssq);
}

template <typename T>
[[nodiscard]] inline RealOf<T> asum_strided(usize n, const T* x, isize incx) noexcept {
    using R = RealOf<T>;
    if (n == 0 || incx <= 0) return R(0);
    R total = R(0);
    for (usize i = 0; i < n; ++i) {
        total += norm1(x[as<isize>(i) * incx]);
    }
    return total;
}

template <typename T>
[[nodiscard]] inline RealOf<T> sum_strided(usize n, const T* x, isize incx) noexcept {
    using R = RealOf<T>;
    if (n == 0 || incx <= 0) return R(0);
    R total = R(0);
    for (usize i = 0; i < n; ++i) {
        const T& v = x[as<isize>(i) * incx];
        if constexpr (ScalarTraits<T>::kIsComplex) {
            total += v.real() + v.imag();
        } else {
            total += v;
        }
    }
    return total;
}

template <typename T>
[[nodiscard]] inline usize iamax_strided(usize n, const T* x, isize incx) noexcept {
    if (n <= 1 || incx <= 0) return 0;
    using R = RealOf<T>;
    R best_val = norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (usize i = 1; i < n; ++i) {
        const R v = norm1(x[as<isize>(i) * incx]);
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

template <typename T>
[[nodiscard]] inline usize iamin_strided(usize n, const T* x, isize incx) noexcept {
    if (n <= 1 || incx <= 0) return 0;
    using R = RealOf<T>;
    R best_val = norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (usize i = 1; i < n; ++i) {
        const R v = norm1(x[as<isize>(i) * incx]);
        if (v < best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

template <typename T, typename SType>
inline void rot_strided(usize n, T* x, isize incx, T* y, isize incy, RealOf<T> c, SType s) noexcept {
    if (n == 0 || (c == RealOf<T>(1) && is_zero(s))) return;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    if constexpr (ScalarTraits<T>::kIsComplex && ScalarTraits<SType>::kIsComplex) {
        const SType s_conj = keel::conj(s);
        for (usize i = 0; i < n; ++i) {
            const T xi = x[ix];
            const T yi = y[iy];
            x[ix] = c * xi + s * yi;
            y[iy] = c * yi - s_conj * xi;
            ix += incx;
            iy += incy;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            const T xi = x[ix];
            const T yi = y[iy];
            x[ix] = c * xi + s * yi;
            y[iy] = c * yi - s * xi;
            ix += incx;
            iy += incy;
        }
    }
}

template <RealScalar R>
inline void rotm_strided(usize n, R* x, isize incx, R* y, isize incy, const R* param) noexcept {
    if (n == 0) return;
    const R flag = param[0];
    if (flag < R(-1)) return;
    isize ix = start_offset(n, incx);
    isize iy = start_offset(n, incy);
    if (flag < R(0)) {
        const R h11 = param[1];
        const R h21 = param[2];
        const R h12 = param[3];
        const R h22 = param[4];
        for (usize i = 0; i < n; ++i) {
            const R w = x[ix];
            const R z = y[iy];
            x[ix] = w * h11 + z * h12;
            y[iy] = w * h21 + z * h22;
            ix += incx;
            iy += incy;
        }
    } else if (flag == R(0)) {
        const R h21 = param[2];
        const R h12 = param[3];
        for (usize i = 0; i < n; ++i) {
            const R w = x[ix];
            const R z = y[iy];
            x[ix] = w + z * h12;
            y[iy] = w * h21 + z;
            ix += incx;
            iy += incy;
        }
    } else {
        const R h11 = param[1];
        const R h22 = param[4];
        for (usize i = 0; i < n; ++i) {
            const R w = x[ix];
            const R z = y[iy];
            x[ix] = w * h11 + z;
            y[iy] = -w + z * h22;
            ix += incx;
            iy += incy;
        }
    }
}

// ============================================================================
// Givens & Modified Givens Generators
// ============================================================================

template <RealScalar R>
inline void rotg_real(R& a, R& b, R& c, R& s) noexcept {
    const R abs_a = keel::abs(a);
    const R abs_b = keel::abs(b);
    const R roe = (abs_a > abs_b) ? a : b;
    const R scale = abs_a + abs_b;
    if (scale == R(0)) {
        c = R(1);
        s = R(0);
        a = R(0);
        b = R(0);
        return;
    }
    const R sa = a / scale;
    const R sb = b / scale;
    R r = scale * keel::sqrt(sa * sa + sb * sb);
    if (roe < R(0)) r = -r;
    c = a / r;
    s = b / r;
    R z = R(1);
    if (abs_a > abs_b) {
        z = s;
    } else if (c != R(0)) {
        z = R(1) / c;
    }
    a = r;
    b = z;
}

template <RealScalar R>
inline void rotg_complex(Complex<R>& a, Complex<R> b, R& c, Complex<R>& s) noexcept {
    if (b.real() == R(0) && b.imag() == R(0)) {
        c = R(1);
        s = Complex<R>(R(0), R(0));
        return;
    }
    const R abs_a = keel::hypot(a.real(), a.imag());
    const R abs_b = keel::hypot(b.real(), b.imag());
    if (abs_a == R(0)) {
        c = R(0);
        s = keel::conj(b) / abs_b;
        a = Complex<R>(abs_b, R(0));
        return;
    }
    const R scale = abs_a + abs_b;
    const R sa = abs_a / scale;
    const R sb = abs_b / scale;
    const R norm = scale * keel::sqrt(sa * sa + sb * sb);
    const Complex<R> alpha = a / abs_a;
    c = abs_a / norm;
    s = alpha * keel::conj(b) / norm;
    a = alpha * norm;
}

template <RealScalar R>
inline void rotmg_real(R& d1, R& d2, R& x1, R y1, R* param) noexcept {
    constexpr R gam = R(4096);
    constexpr R gamsq = gam * gam;
    constexpr R rgamsq = R(1) / gamsq;

    if (d1 < R(0)) {
        param[0] = R(-1);
        param[1] = R(0);
        param[2] = R(0);
        param[3] = R(0);
        param[4] = R(0);
        d1 = R(0);
        d2 = R(0);
        x1 = R(0);
        return;
    }

    const R p2 = d2 * y1;
    if (p2 == R(0)) {
        param[0] = R(-2);
        return;
    }

    const R p1 = d1 * x1;
    const R q2 = p2 * y1;
    const R q1 = p1 * x1;

    R flag = R(0);
    R h11 = R(0);
    R h12 = R(0);
    R h21 = R(0);
    R h22 = R(0);

    if (keel::abs(q1) > keel::abs(q2)) {
        h21 = -y1 / x1;
        h12 = p2 / p1;
        const R u = R(1) - h12 * h21;
        if (u > R(0)) {
            flag = R(0);
            d1 /= u;
            d2 /= u;
            x1 *= u;
        } else {
            flag = R(-1);
            h11 = R(0);
            h12 = R(0);
            h21 = R(0);
            h22 = R(0);
            d1 = R(0);
            d2 = R(0);
            x1 = R(0);
        }
    } else if (q2 < R(0)) {
        flag = R(-1);
        h11 = R(0);
        h12 = R(0);
        h21 = R(0);
        h22 = R(0);
        d1 = R(0);
        d2 = R(0);
        x1 = R(0);
    } else {
        flag = R(1);
        h11 = p1 / p2;
        h22 = x1 / y1;
        const R u = R(1) + h11 * h22;
        const R temp = d2 / u;
        d2 = d1 / u;
        d1 = temp;
        x1 = y1 * u;
    }

    if (d1 != R(0)) {
        while (d1 <= rgamsq || d1 >= gamsq) {
            if (flag == R(0)) {
                h11 = R(1);
                h22 = R(1);
                flag = R(-1);
            } else if (flag == R(1)) {
                h21 = R(-1);
                h12 = R(1);
                flag = R(-1);
            }
            if (d1 <= rgamsq) {
                d1 *= gamsq;
                x1 /= gam;
                h11 /= gam;
                h12 /= gam;
            } else {
                d1 /= gamsq;
                x1 *= gam;
                h11 *= gam;
                h12 *= gam;
            }
        }
    }

    if (d2 != R(0)) {
        while (keel::abs(d2) <= rgamsq || keel::abs(d2) >= gamsq) {
            if (flag == R(0)) {
                h11 = R(1);
                h22 = R(1);
                flag = R(-1);
            } else if (flag == R(1)) {
                h21 = R(-1);
                h12 = R(1);
                flag = R(-1);
            }
            if (keel::abs(d2) <= rgamsq) {
                d2 *= gamsq;
                h21 /= gam;
                h22 /= gam;
            } else {
                d2 /= gamsq;
                h21 *= gam;
                h22 *= gam;
            }
        }
    }

    param[0] = flag;
    if (flag < R(0)) {
        param[1] = h11;
        param[2] = h21;
        param[3] = h12;
        param[4] = h22;
    } else if (flag == R(0)) {
        param[2] = h21;
        param[3] = h12;
    } else {
        param[1] = h11;
        param[4] = h22;
    }
}

} // namespace keel::linalg::blas1_scalar
