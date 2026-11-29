#include "keel/linalg.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "blas2_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::linalg {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void GemvDoubleKernel(usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, usize incx, f64 beta, f64* y,
                      usize incy) {
    if (m == 0) return;
    const hn::ScalableTag<f64> d;
    const usize lanes = hn::Lanes(d);

    if (beta == 0.0) {
        for (usize i = 0; i < m; ++i) y[i * incy] = 0.0;
    } else if (beta != 1.0) {
        for (usize i = 0; i < m; ++i) y[i * incy] *= beta;
    }

    if (alpha == 0.0 || n == 0) return;

    if (incy == 1) {
        for (usize j = 0; j < n; ++j) {
            const f64 xj = alpha * x[j * incx];
            if (xj == 0.0) continue;
            const f64* aj = A + j * lda;
            const auto v_x = hn::Set(d, xj);

            usize i = 0;
            for (; i + lanes <= m; i += lanes) {
                const auto v_y = hn::MulAdd(hn::LoadU(d, aj + i), v_x, hn::LoadU(d, y + i));
                hn::StoreU(v_y, d, y + i);
            }
            for (; i < m; ++i) y[i] += aj[i] * xj;
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const f64 xj = alpha * x[j * incx];
            if (xj == 0.0) continue;
            const f64* aj = A + j * lda;
            for (usize i = 0; i < m; ++i) y[i * incy] += aj[i] * xj;
        }
    }
}

void GerDoubleKernel(usize m, usize n, f64 alpha, const f64* x, usize incx, const f64* y, usize incy, f64* A,
                     usize lda) {
    if (alpha == 0.0 || m == 0 || n == 0) return;
    const hn::ScalableTag<f64> d;
    const usize lanes = hn::Lanes(d);

    for (usize j = 0; j < n; ++j) {
        const f64 yj = alpha * y[j * incy];
        if (yj == 0.0) continue;
        f64* aj = A + j * lda;
        const auto v_y = hn::Set(d, yj);

        if (incx == 1) {
            usize i = 0;
            for (; i + lanes <= m; i += lanes) {
                const auto v_a = hn::MulAdd(hn::LoadU(d, x + i), v_y, hn::LoadU(d, aj + i));
                hn::StoreU(v_a, d, aj + i);
            }
            for (; i < m; ++i) aj[i] += x[i] * yj;
        } else {
            for (usize i = 0; i < m; ++i) aj[i] += x[i * incx] * yj;
        }
    }
}

void GemvComplexNoTransKernel(usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx, c64 beta,
                              c64* y, usize incy) {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    if (m == 0) return;

    const bool alpha_zero = (alpha.real() == 0.0 && alpha.imag() == 0.0);
    const bool alpha_one = (alpha.real() == 1.0 && alpha.imag() == 0.0);
    const bool beta_zero = (beta.real() == 0.0 && beta.imag() == 0.0);
    const bool beta_one = (beta.real() == 1.0 && beta.imag() == 0.0);

    if (alpha_zero || n == 0) {
        if (beta_zero) {
            for (usize i = 0; i < m; ++i) y[i * incy] = c64(0.0, 0.0);
        } else if (!beta_one) {
            for (usize i = 0; i < m; ++i) y[i * incy] *= beta;
        }
        return;
    }

    const hn::ScalableTag<f64> d;
    const usize lanes = hn::Lanes(d);
    constexpr usize kStrip = 512;
    alignas(64) f64 yr[kStrip];
    alignas(64) f64 yi[kStrip];

    const f64* A_f64 = reinterpret_cast<const f64*>(A);
    f64* y_f64 = reinterpret_cast<f64*>(y);
    const auto v_zero = hn::Zero(d);

    for (usize i0 = 0; i0 < m; i0 += kStrip) {
        const usize cur_m = (m - i0 < kStrip) ? (m - i0) : kStrip;

        // Zero L1-resident SOA accumulator strip.
        {
            usize i = 0;
            for (; i + lanes <= cur_m; i += lanes) {
                hn::StoreU(v_zero, d, yr + i);
                hn::StoreU(v_zero, d, yi + i);
            }
            for (; i < cur_m; ++i) {
                yr[i] = 0.0;
                yi[i] = 0.0;
            }
        }

        // Accumulate 4 columns of A per pass over the L1 strip to minimize accumulator traffic.
        usize j = 0;
        for (; j + 4 <= n; j += 4) {
            const c64 x0 = x[(j + 0) * incx];
            const c64 x1 = x[(j + 1) * incx];
            const c64 x2 = x[(j + 2) * incx];
            const c64 x3 = x[(j + 3) * incx];

            const auto vxr0 = hn::Set(d, x0.real());
            const auto vxi0 = hn::Set(d, x0.imag());
            const auto vxr1 = hn::Set(d, x1.real());
            const auto vxi1 = hn::Set(d, x1.imag());
            const auto vxr2 = hn::Set(d, x2.real());
            const auto vxi2 = hn::Set(d, x2.imag());
            const auto vxr3 = hn::Set(d, x3.real());
            const auto vxi3 = hn::Set(d, x3.imag());

            const f64* a0 = A_f64 + 2 * (i0 + (j + 0) * lda);
            const f64* a1 = A_f64 + 2 * (i0 + (j + 1) * lda);
            const f64* a2 = A_f64 + 2 * (i0 + (j + 2) * lda);
            const f64* a3 = A_f64 + 2 * (i0 + (j + 3) * lda);

            usize i = 0;
            for (; i + lanes <= cur_m; i += lanes) {
                auto vr = hn::LoadU(d, yr + i);
                auto vi = hn::LoadU(d, yi + i);
                hn::Vec<decltype(d)> ar;
                hn::Vec<decltype(d)> ai;

                hn::LoadInterleaved2(d, a0 + 2 * i, ar, ai);
                vr = hn::NegMulAdd(ai, vxi0, hn::MulAdd(ar, vxr0, vr));
                vi = hn::MulAdd(ai, vxr0, hn::MulAdd(ar, vxi0, vi));

                hn::LoadInterleaved2(d, a1 + 2 * i, ar, ai);
                vr = hn::NegMulAdd(ai, vxi1, hn::MulAdd(ar, vxr1, vr));
                vi = hn::MulAdd(ai, vxr1, hn::MulAdd(ar, vxi1, vi));

                hn::LoadInterleaved2(d, a2 + 2 * i, ar, ai);
                vr = hn::NegMulAdd(ai, vxi2, hn::MulAdd(ar, vxr2, vr));
                vi = hn::MulAdd(ai, vxr2, hn::MulAdd(ar, vxi2, vi));

                hn::LoadInterleaved2(d, a3 + 2 * i, ar, ai);
                vr = hn::NegMulAdd(ai, vxi3, hn::MulAdd(ar, vxr3, vr));
                vi = hn::MulAdd(ai, vxr3, hn::MulAdd(ar, vxi3, vi));

                hn::StoreU(vr, d, yr + i);
                hn::StoreU(vi, d, yi + i);
            }
            for (; i < cur_m; ++i) {
                const c64 v0 = A[(i0 + i) + (j + 0) * lda] * x0;
                const c64 v1 = A[(i0 + i) + (j + 1) * lda] * x1;
                const c64 v2 = A[(i0 + i) + (j + 2) * lda] * x2;
                const c64 v3 = A[(i0 + i) + (j + 3) * lda] * x3;
                yr[i] += (v0.real() + v1.real()) + (v2.real() + v3.real());
                yi[i] += (v0.imag() + v1.imag()) + (v2.imag() + v3.imag());
            }
        }

        // Remaining columns (0..3).
        for (; j < n; ++j) {
            const c64 xj = x[j * incx];
            if (xj.real() == 0.0 && xj.imag() == 0.0) continue;
            const auto vxr = hn::Set(d, xj.real());
            const auto vxi = hn::Set(d, xj.imag());
            const f64* aj = A_f64 + 2 * (i0 + j * lda);

            usize i = 0;
            for (; i + lanes <= cur_m; i += lanes) {
                auto vr = hn::LoadU(d, yr + i);
                auto vi = hn::LoadU(d, yi + i);
                hn::Vec<decltype(d)> ar;
                hn::Vec<decltype(d)> ai;
                hn::LoadInterleaved2(d, aj + 2 * i, ar, ai);
                vr = hn::NegMulAdd(ai, vxi, hn::MulAdd(ar, vxr, vr));
                vi = hn::MulAdd(ai, vxr, hn::MulAdd(ar, vxi, vi));
                hn::StoreU(vr, d, yr + i);
                hn::StoreU(vi, d, yi + i);
            }
            for (; i < cur_m; ++i) {
                const c64 v = A[(i0 + i) + j * lda] * xj;
                yr[i] += v.real();
                yi[i] += v.imag();
            }
        }

        // Epilogue: apply alpha/beta and write back to y.
        if (incy == 1) {
            usize i = 0;
            if (alpha_one && beta_zero) {
                for (; i + lanes <= cur_m; i += lanes) {
                    const auto vr = hn::LoadU(d, yr + i);
                    const auto vi = hn::LoadU(d, yi + i);
                    hn::StoreInterleaved2(vr, vi, d, y_f64 + 2 * (i0 + i));
                }
                for (; i < cur_m; ++i) {
                    y[i0 + i] = c64(yr[i], yi[i]);
                }
            } else {
                const auto v_ar = hn::Set(d, alpha.real());
                const auto v_ai = hn::Set(d, alpha.imag());
                const auto v_br = hn::Set(d, beta.real());
                const auto v_bi = hn::Set(d, beta.imag());
                for (; i + lanes <= cur_m; i += lanes) {
                    auto sr = hn::LoadU(d, yr + i);
                    auto si = hn::LoadU(d, yi + i);
                    if (!alpha_one) {
                        const auto nr = hn::NegMulAdd(si, v_ai, hn::Mul(sr, v_ar));
                        const auto ni = hn::MulAdd(si, v_ar, hn::Mul(sr, v_ai));
                        sr = nr;
                        si = ni;
                    }
                    if (!beta_zero) {
                        hn::Vec<decltype(d)> yor;
                        hn::Vec<decltype(d)> yoi;
                        hn::LoadInterleaved2(d, y_f64 + 2 * (i0 + i), yor, yoi);
                        if (beta_one) {
                            sr = hn::Add(sr, yor);
                            si = hn::Add(si, yoi);
                        } else {
                            sr = hn::NegMulAdd(yoi, v_bi, hn::MulAdd(yor, v_br, sr));
                            si = hn::MulAdd(yoi, v_br, hn::MulAdd(yor, v_bi, si));
                        }
                    }
                    hn::StoreInterleaved2(sr, si, d, y_f64 + 2 * (i0 + i));
                }
                for (; i < cur_m; ++i) {
                    const c64 acc = alpha_one ? c64(yr[i], yi[i]) : (alpha * c64(yr[i], yi[i]));
                    if (beta_zero) {
                        y[i0 + i] = acc;
                    } else if (beta_one) {
                        y[i0 + i] += acc;
                    } else {
                        y[i0 + i] = beta * y[i0 + i] + acc;
                    }
                }
            }
        } else {
            for (usize i = 0; i < cur_m; ++i) {
                const c64 acc = alpha_one ? c64(yr[i], yi[i]) : (alpha * c64(yr[i], yi[i]));
                if (beta_zero) {
                    y[(i0 + i) * incy] = acc;
                } else if (beta_one) {
                    y[(i0 + i) * incy] += acc;
                } else {
                    y[(i0 + i) * incy] = beta * y[(i0 + i) * incy] + acc;
                }
            }
        }
    }
}

void GemvComplexTransKernel(bool conj_a, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx,
                            c64 beta, c64* y, usize incy) {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    // op(A) is n x m, y has length n, x has length m.
    if (n == 0) return;

    const bool alpha_zero = (alpha.real() == 0.0 && alpha.imag() == 0.0);
    const bool alpha_one = (alpha.real() == 1.0 && alpha.imag() == 0.0);
    const bool beta_zero = (beta.real() == 0.0 && beta.imag() == 0.0);
    const bool beta_one = (beta.real() == 1.0 && beta.imag() == 0.0);

    if (alpha_zero || m == 0) {
        if (beta_zero) {
            for (usize j = 0; j < n; ++j) y[j * incy] = c64(0.0, 0.0);
        } else if (!beta_one) {
            for (usize j = 0; j < n; ++j) y[j * incy] *= beta;
        }
        return;
    }

    const hn::ScalableTag<f64> d;
    const usize lanes = hn::Lanes(d);
    const f64* A_f64 = reinterpret_cast<const f64*>(A);
    const f64* x_f64 = reinterpret_cast<const f64*>(x);

    for (usize j = 0; j < n; ++j) {
        f64 sr = 0.0;
        f64 si = 0.0;
        if (incx == 1) {
            const f64* aj = A_f64 + 2 * j * lda;
            auto acc_r = hn::Zero(d);
            auto acc_i = hn::Zero(d);
            usize i = 0;
            if (!conj_a) {
                for (; i + lanes <= m; i += lanes) {
                    hn::Vec<decltype(d)> ar;
                    hn::Vec<decltype(d)> ai;
                    hn::Vec<decltype(d)> xr;
                    hn::Vec<decltype(d)> xi;
                    hn::LoadInterleaved2(d, aj + 2 * i, ar, ai);
                    hn::LoadInterleaved2(d, x_f64 + 2 * i, xr, xi);
                    acc_r = hn::NegMulAdd(ai, xi, hn::MulAdd(ar, xr, acc_r));
                    acc_i = hn::MulAdd(ai, xr, hn::MulAdd(ar, xi, acc_i));
                }
            } else {
                for (; i + lanes <= m; i += lanes) {
                    hn::Vec<decltype(d)> ar;
                    hn::Vec<decltype(d)> ai;
                    hn::Vec<decltype(d)> xr;
                    hn::Vec<decltype(d)> xi;
                    hn::LoadInterleaved2(d, aj + 2 * i, ar, ai);
                    hn::LoadInterleaved2(d, x_f64 + 2 * i, xr, xi);
                    acc_r = hn::MulAdd(ai, xi, hn::MulAdd(ar, xr, acc_r));
                    acc_i = hn::NegMulAdd(ai, xr, hn::MulAdd(ar, xi, acc_i));
                }
            }
            sr = hn::ReduceSum(d, acc_r);
            si = hn::ReduceSum(d, acc_i);
            const c64* aj_c = A + j * lda;
            for (; i < m; ++i) {
                const c64 av = conj_a ? keel::conj(aj_c[i]) : aj_c[i];
                const c64 prod = av * x[i];
                sr += prod.real();
                si += prod.imag();
            }
        } else {
            const c64* aj_c = A + j * lda;
            for (usize i = 0; i < m; ++i) {
                const c64 av = conj_a ? keel::conj(aj_c[i]) : aj_c[i];
                const c64 prod = av * x[i * incx];
                sr += prod.real();
                si += prod.imag();
            }
        }
        const c64 acc = alpha_one ? c64(sr, si) : (alpha * c64(sr, si));
        if (beta_zero) {
            y[j * incy] = acc;
        } else if (beta_one) {
            y[j * incy] += acc;
        } else {
            y[j * incy] = beta * y[j * incy] + acc;
        }
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::linalg
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::linalg {

HWY_EXPORT(GemvDoubleKernel);
HWY_EXPORT(GerDoubleKernel);
HWY_EXPORT(GemvComplexNoTransKernel);
HWY_EXPORT(GemvComplexTransKernel);

void gemv(usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, usize incx, f64 beta, f64* y,
          usize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(GemvDoubleKernel)(m, n, alpha, A, lda, x, incx, beta, y, incy);
}

void gemv(usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx, c64 beta, c64* y,
          usize incy) noexcept {
    HWY_DYNAMIC_DISPATCH(GemvComplexNoTransKernel)(m, n, alpha, A, lda, x, incx, beta, y, incy);
}

void gemv(MatrixTranspose trans, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx,
          c64 beta, c64* y, usize incy) noexcept {
    if (trans == MatrixTranspose::NoTrans) {
        HWY_DYNAMIC_DISPATCH(GemvComplexNoTransKernel)(m, n, alpha, A, lda, x, incx, beta, y, incy);
    } else {
        const bool conj_a = (trans == MatrixTranspose::ConjTrans);
        HWY_DYNAMIC_DISPATCH(GemvComplexTransKernel)(conj_a, m, n, alpha, A, lda, x, incx, beta, y, incy);
    }
}

void ger(usize m, usize n, f64 alpha, const f64* x, usize incx, const f64* y, usize incy, f64* A, usize lda) noexcept {
    HWY_DYNAMIC_DISPATCH(GerDoubleKernel)(m, n, alpha, x, incx, y, incy, A, lda);
}

} // namespace keel::linalg
#endif
