#include "keel/linalg.h"
#include "linalg_internal.h"

namespace keel::linalg {

void gemv(usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, usize incx, f64 beta, f64* y,
          usize incy) noexcept {
    if (m == 0) return;

    if (beta == 0.0) {
        for (usize i = 0; i < m; ++i) y[i * incy] = 0.0;
    } else if (beta != 1.0) {
        for (usize i = 0; i < m; ++i) y[i * incy] *= beta;
    }

    if (alpha == 0.0 || n == 0) return;

    constexpr usize kRowThreshold = 1024;
    linalg_detail::parallel_for(m, kRowThreshold, [=](usize i_start, usize i_end) {
        for (usize j = 0; j < n; ++j) {
            const f64 xj = alpha * x[j * incx];
            if (xj == 0.0) continue;
            const f64* aj = A + j * lda;
            for (usize i = i_start; i < i_end; ++i) {
                y[i * incy] += aj[i] * xj;
            }
        }
    });
}

void gemv(usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx, c64 beta, c64* y,
          usize incy) noexcept {
    if (m == 0) return;

    const bool alpha_zero = (alpha.real() == 0.0 && alpha.imag() == 0.0);
    const bool beta_zero = (beta.real() == 0.0 && beta.imag() == 0.0);
    const bool beta_one = (beta.real() == 1.0 && beta.imag() == 0.0);

    if (beta_zero) {
        for (usize i = 0; i < m; ++i) y[i * incy] = c64(0.0, 0.0);
    } else if (!beta_one) {
        for (usize i = 0; i < m; ++i) y[i * incy] *= beta;
    }

    if (alpha_zero || n == 0) return;

    for (usize j = 0; j < n; ++j) {
        const c64 xj = alpha * x[j * incx];
        if (xj.real() == 0.0 && xj.imag() == 0.0) continue;
        const c64* aj = A + j * lda;
        for (usize i = 0; i < m; ++i) {
            y[i * incy] += aj[i] * xj;
        }
    }
}

void gemv(MatrixTranspose trans, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* x, usize incx,
          c64 beta, c64* y, usize incy) noexcept {
    if (trans == MatrixTranspose::NoTrans) {
        gemv(m, n, alpha, A, lda, x, incx, beta, y, incy);
        return;
    }
    if (n == 0) return;
    const bool alpha_zero = (alpha.real() == 0.0 && alpha.imag() == 0.0);
    const bool beta_zero = (beta.real() == 0.0 && beta.imag() == 0.0);
    const bool beta_one = (beta.real() == 1.0 && beta.imag() == 0.0);
    const bool conj_a = (trans == MatrixTranspose::ConjTrans);

    if (beta_zero) {
        for (usize j = 0; j < n; ++j) y[j * incy] = c64(0.0, 0.0);
    } else if (!beta_one) {
        for (usize j = 0; j < n; ++j) y[j * incy] *= beta;
    }
    if (alpha_zero || m == 0) return;

    for (usize j = 0; j < n; ++j) {
        const c64* aj = A + j * lda;
        c64 sum(0.0, 0.0);
        for (usize i = 0; i < m; ++i) {
            const c64 av = conj_a ? keel::conj(aj[i]) : aj[i];
            sum += av * x[i * incx];
        }
        y[j * incy] += alpha * sum;
    }
}

void ger(usize m, usize n, f64 alpha, const f64* x, usize incx, const f64* y, usize incy, f64* A, usize lda) noexcept {
    if (alpha == 0.0 || m == 0 || n == 0) return;

    constexpr usize kParallelThreshold = 256;
    linalg_detail::parallel_for(n, kParallelThreshold, [=](usize j_start, usize j_end) {
        for (usize j = j_start; j < j_end; ++j) {
            const f64 yj = alpha * y[j * incy];
            if (yj == 0.0) continue;
            f64* aj = A + j * lda;
            if (incx == 1) {
                for (usize i = 0; i < m; ++i) aj[i] += x[i] * yj;
            } else {
                for (usize i = 0; i < m; ++i) aj[i] += x[i * incx] * yj;
            }
        }
    });
}

} // namespace keel::linalg
