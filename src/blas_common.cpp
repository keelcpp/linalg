#include "keel/linalg.h"
#include "keel/math.h"
#include "blas1_scalar.h"
#include "linalg_internal.h"

#if defined(KEEL_LINALG_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

namespace keel::linalg {

void set_num_threads(u32 num_threads) noexcept {
    linalg_detail::g_configured_threads.store(num_threads, MemoryOrder::Relaxed);
}

u32 get_num_threads() noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    const u32 cfg = linalg_detail::g_configured_threads.load(MemoryOrder::Relaxed);
    return (cfg == 0u) ? keel::hardware_concurrency() : cfg;
#else
    return 1u;
#endif
}

usize linalg_last_gemm_threads_used() noexcept {
    return linalg_detail::g_last_gemm_threads_used.load();
}

// ============================================================================
// BLAS Level 1: Strided Dispatch & Givens Generators
// ============================================================================

void swap(usize n, f32* x, isize incx, f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { swap(n, x, y); return; }
    blas1_scalar::swap_strided(n, x, incx, y, incy);
}

void swap(usize n, f64* x, isize incx, f64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { swap(n, x, y); return; }
    blas1_scalar::swap_strided(n, x, incx, y, incy);
}

void swap(usize n, c32* x, isize incx, c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { swap(n, x, y); return; }
    blas1_scalar::swap_strided(n, x, incx, y, incy);
}

void swap(usize n, c64* x, isize incx, c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { swap(n, x, y); return; }
    blas1_scalar::swap_strided(n, x, incx, y, incy);
}

void copy(usize n, const f32* x, isize incx, f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { copy(n, x, y); return; }
    blas1_scalar::copy_strided(n, x, incx, y, incy);
}

void copy(usize n, const f64* x, isize incx, f64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { copy(n, x, y); return; }
    blas1_scalar::copy_strided(n, x, incx, y, incy);
}

void copy(usize n, const c32* x, isize incx, c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { copy(n, x, y); return; }
    blas1_scalar::copy_strided(n, x, incx, y, incy);
}

void copy(usize n, const c64* x, isize incx, c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { copy(n, x, y); return; }
    blas1_scalar::copy_strided(n, x, incx, y, incy);
}

void scal(usize n, f32 alpha, f32* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

void scal(usize n, f64 alpha, f64* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

void scal(usize n, c32 alpha, c32* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

void scal(usize n, c64 alpha, c64* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

void scal(usize n, f32 alpha, c32* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

void scal(usize n, f64 alpha, c64* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

void axpy(usize n, f32 alpha, const f32* x, isize incx, f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpy(n, alpha, x, y); return; }
    blas1_scalar::axpy_strided(n, alpha, x, incx, y, incy);
}

void axpy(usize n, f64 alpha, const f64* x, isize incx, f64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpy(n, alpha, x, y); return; }
    blas1_scalar::axpy_strided(n, alpha, x, incx, y, incy);
}

void axpy(usize n, c32 alpha, const c32* x, isize incx, c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpy(n, alpha, x, y); return; }
    blas1_scalar::axpy_strided(n, alpha, x, incx, y, incy);
}

void axpy(usize n, c64 alpha, const c64* x, isize incx, c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpy(n, alpha, x, y); return; }
    blas1_scalar::axpy_strided(n, alpha, x, incx, y, incy);
}

void axpyc(usize n, c32 alpha, const c32* x, isize incx, c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpyc(n, alpha, x, y); return; }
    blas1_scalar::axpyc_strided(n, alpha, x, incx, y, incy);
}

void axpyc(usize n, c64 alpha, const c64* x, isize incx, c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpyc(n, alpha, x, y); return; }
    blas1_scalar::axpyc_strided(n, alpha, x, incx, y, incy);
}

void axpby(usize n, f32 alpha, const f32* x, isize incx, f32 beta, f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpby(n, alpha, x, beta, y); return; }
    blas1_scalar::axpby_strided(n, alpha, x, incx, beta, y, incy);
}

void axpby(usize n, f64 alpha, const f64* x, isize incx, f64 beta, f64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpby(n, alpha, x, beta, y); return; }
    blas1_scalar::axpby_strided(n, alpha, x, incx, beta, y, incy);
}

void axpby(usize n, c32 alpha, const c32* x, isize incx, c32 beta, c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpby(n, alpha, x, beta, y); return; }
    blas1_scalar::axpby_strided(n, alpha, x, incx, beta, y, incy);
}

void axpby(usize n, c64 alpha, const c64* x, isize incx, c64 beta, c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpby(n, alpha, x, beta, y); return; }
    blas1_scalar::axpby_strided(n, alpha, x, incx, beta, y, incy);
}

f32 dot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dot(n, x, y);
    return blas1_scalar::dot_strided(n, x, incx, y, incy);
}

f64 dot(usize n, const f64* x, isize incx, const f64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dot(n, x, y);
    return blas1_scalar::dot_strided(n, x, incx, y, incy);
}

f64 dsdot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dsdot(n, x, y);
    return blas1_scalar::dsdot_strided(n, x, incx, y, incy);
}

f32 sdsdot(usize n, f32 sb, const f32* x, const f32* y) noexcept {
    return as<f32>(as<f64>(sb) + dsdot(n, x, y));
}

f32 sdsdot(usize n, f32 sb, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    return as<f32>(as<f64>(sb) + dsdot(n, x, incx, y, incy));
}

c32 dotc(usize n, const c32* x, isize incx, const c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotc(n, x, y);
    return blas1_scalar::dot_complex_strided<c32, true>(n, x, incx, y, incy);
}

c64 dotc(usize n, const c64* x, isize incx, const c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotc(n, x, y);
    return blas1_scalar::dot_complex_strided<c64, true>(n, x, incx, y, incy);
}

c32 dotu(usize n, const c32* x, isize incx, const c32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotu(n, x, y);
    return blas1_scalar::dot_complex_strided<c32, false>(n, x, incx, y, incy);
}

c64 dotu(usize n, const c64* x, isize incx, const c64* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotu(n, x, y);
    return blas1_scalar::dot_complex_strided<c64, false>(n, x, incx, y, incy);
}

f32 nrm2(usize n, const f32* x, isize incx) noexcept {
    if (incx == 1) return nrm2(n, x);
    return blas1_scalar::nrm2_strided(n, x, incx);
}

f64 nrm2(usize n, const f64* x, isize incx) noexcept {
    if (incx == 1) return nrm2(n, x);
    return blas1_scalar::nrm2_strided(n, x, incx);
}

f32 nrm2(usize n, const c32* x, isize incx) noexcept {
    if (incx == 1) return nrm2(n, x);
    return blas1_scalar::nrm2_strided(n, x, incx);
}

f64 nrm2(usize n, const c64* x, isize incx) noexcept {
    if (incx == 1) return nrm2(n, x);
    return blas1_scalar::nrm2_strided(n, x, incx);
}

f32 asum(usize n, const f32* x, isize incx) noexcept {
    if (incx == 1) return asum(n, x);
    return blas1_scalar::asum_strided(n, x, incx);
}

f64 asum(usize n, const f64* x, isize incx) noexcept {
    if (incx == 1) return asum(n, x);
    return blas1_scalar::asum_strided(n, x, incx);
}

f32 asum(usize n, const c32* x, isize incx) noexcept {
    if (incx == 1) return asum(n, x);
    return blas1_scalar::asum_strided(n, x, incx);
}

f64 asum(usize n, const c64* x, isize incx) noexcept {
    if (incx == 1) return asum(n, x);
    return blas1_scalar::asum_strided(n, x, incx);
}

f32 sum(usize n, const f32* x, isize incx) noexcept {
    if (incx == 1) return sum(n, x);
    return blas1_scalar::sum_strided(n, x, incx);
}

f64 sum(usize n, const f64* x, isize incx) noexcept {
    if (incx == 1) return sum(n, x);
    return blas1_scalar::sum_strided(n, x, incx);
}

f32 sum(usize n, const c32* x, isize incx) noexcept {
    if (incx == 1) return sum(n, x);
    return blas1_scalar::sum_strided(n, x, incx);
}

f64 sum(usize n, const c64* x, isize incx) noexcept {
    if (incx == 1) return sum(n, x);
    return blas1_scalar::sum_strided(n, x, incx);
}

usize iamax(usize n, const f32* x, isize incx) noexcept {
    if (incx == 1) return iamax(n, x);
    return blas1_scalar::iamax_strided(n, x, incx);
}

usize iamax(usize n, const f64* x, isize incx) noexcept {
    if (incx == 1) return iamax(n, x);
    return blas1_scalar::iamax_strided(n, x, incx);
}

usize iamax(usize n, const c32* x, isize incx) noexcept {
    if (incx == 1) return iamax(n, x);
    return blas1_scalar::iamax_strided(n, x, incx);
}

usize iamax(usize n, const c64* x, isize incx) noexcept {
    if (incx == 1) return iamax(n, x);
    return blas1_scalar::iamax_strided(n, x, incx);
}

usize iamin(usize n, const f32* x, isize incx) noexcept {
    if (incx == 1) return iamin(n, x);
    return blas1_scalar::iamin_strided(n, x, incx);
}

usize iamin(usize n, const f64* x, isize incx) noexcept {
    if (incx == 1) return iamin(n, x);
    return blas1_scalar::iamin_strided(n, x, incx);
}

usize iamin(usize n, const c32* x, isize incx) noexcept {
    if (incx == 1) return iamin(n, x);
    return blas1_scalar::iamin_strided(n, x, incx);
}

usize iamin(usize n, const c64* x, isize incx) noexcept {
    if (incx == 1) return iamin(n, x);
    return blas1_scalar::iamin_strided(n, x, incx);
}

f32 amax(usize n, const f32* x) noexcept {
    return (n == 0) ? 0.0f : blas1_scalar::norm1(x[iamax(n, x)]);
}

f64 amax(usize n, const f64* x) noexcept {
    return (n == 0) ? 0.0 : blas1_scalar::norm1(x[iamax(n, x)]);
}

f32 amax(usize n, const c32* x) noexcept {
    return (n == 0) ? 0.0f : blas1_scalar::norm1(x[iamax(n, x)]);
}

f64 amax(usize n, const c64* x) noexcept {
    return (n == 0) ? 0.0 : blas1_scalar::norm1(x[iamax(n, x)]);
}

f32 amax(usize n, const f32* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0f;
    return blas1_scalar::norm1(x[as<isize>(iamax(n, x, incx)) * incx]);
}

f64 amax(usize n, const f64* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0;
    return blas1_scalar::norm1(x[as<isize>(iamax(n, x, incx)) * incx]);
}

f32 amax(usize n, const c32* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0f;
    return blas1_scalar::norm1(x[as<isize>(iamax(n, x, incx)) * incx]);
}

f64 amax(usize n, const c64* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0;
    return blas1_scalar::norm1(x[as<isize>(iamax(n, x, incx)) * incx]);
}

f32 amin(usize n, const f32* x) noexcept {
    return (n == 0) ? 0.0f : blas1_scalar::norm1(x[iamin(n, x)]);
}

f64 amin(usize n, const f64* x) noexcept {
    return (n == 0) ? 0.0 : blas1_scalar::norm1(x[iamin(n, x)]);
}

f32 amin(usize n, const c32* x) noexcept {
    return (n == 0) ? 0.0f : blas1_scalar::norm1(x[iamin(n, x)]);
}

f64 amin(usize n, const c64* x) noexcept {
    return (n == 0) ? 0.0 : blas1_scalar::norm1(x[iamin(n, x)]);
}

f32 amin(usize n, const f32* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0f;
    return blas1_scalar::norm1(x[as<isize>(iamin(n, x, incx)) * incx]);
}

f64 amin(usize n, const f64* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0;
    return blas1_scalar::norm1(x[as<isize>(iamin(n, x, incx)) * incx]);
}

f32 amin(usize n, const c32* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0f;
    return blas1_scalar::norm1(x[as<isize>(iamin(n, x, incx)) * incx]);
}

f64 amin(usize n, const c64* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return 0.0;
    return blas1_scalar::norm1(x[as<isize>(iamin(n, x, incx)) * incx]);
}

void rotg(f32& a, f32& b, f32& c, f32& s) noexcept {
    blas1_scalar::rotg_real(a, b, c, s);
}

void rotg(f64& a, f64& b, f64& c, f64& s) noexcept {
    blas1_scalar::rotg_real(a, b, c, s);
}

void rotg(c32& a, c32 b, f32& c, c32& s) noexcept {
    blas1_scalar::rotg_complex(a, b, c, s);
}

void rotg(c64& a, c64 b, f64& c, c64& s) noexcept {
    blas1_scalar::rotg_complex(a, b, c, s);
}

void rot(usize n, f32* x, isize incx, f32* y, isize incy, f32 c, f32 s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

void rot(usize n, f64* x, isize incx, f64* y, isize incy, f64 c, f64 s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

void rot(usize n, c32* x, isize incx, c32* y, isize incy, f32 c, f32 s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

void rot(usize n, c64* x, isize incx, c64* y, isize incy, f64 c, f64 s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

void rot(usize n, c32* x, isize incx, c32* y, isize incy, f32 c, c32 s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

void rot(usize n, c64* x, isize incx, c64* y, isize incy, f64 c, c64 s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

void rotmg(f32& d1, f32& d2, f32& x1, f32 y1, f32* param) noexcept {
    blas1_scalar::rotmg_real(d1, d2, x1, y1, param);
}

void rotmg(f64& d1, f64& d2, f64& x1, f64 y1, f64* param) noexcept {
    blas1_scalar::rotmg_real(d1, d2, x1, y1, param);
}

void rotm(usize n, f32* x, isize incx, f32* y, isize incy, const f32* param) noexcept {
    if (incx == 1 && incy == 1) { rotm(n, x, y, param); return; }
    blas1_scalar::rotm_strided(n, x, incx, y, incy, param);
}

void rotm(usize n, f64* x, isize incx, f64* y, isize incy, const f64* param) noexcept {
    if (incx == 1 && incy == 1) { rotm(n, x, y, param); return; }
    blas1_scalar::rotm_strided(n, x, incx, y, incy, param);
}

// ============================================================================
// BLAS Level 2 (Transposed Real GEMV)
// ============================================================================

void gemv(MatrixTranspose trans, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* x, usize incx,
          f64 beta, f64* y, usize incy) noexcept {
    if (trans == MatrixTranspose::NoTrans) {
        gemv(m, n, alpha, A, lda, x, incx, beta, y, incy);
        return;
    }
    // op(A) = A^T is n x m, y has length n, x has length m.
    if (n == 0) return;
    if (beta == 0.0) {
        for (usize j = 0; j < n; ++j) y[j * incy] = 0.0;
    } else if (beta != 1.0) {
        for (usize j = 0; j < n; ++j) y[j * incy] *= beta;
    }
    if (alpha == 0.0 || m == 0) return;
    for (usize j = 0; j < n; ++j) {
        const f64* aj = A + j * lda;
        f64 sum = 0.0;
        if (incx == 1) {
            sum = dot(m, aj, x);
        } else {
            for (usize i = 0; i < m; ++i) {
                sum += aj[i] * x[i * incx];
            }
        }
        y[j * incy] += alpha * sum;
    }
}

} // namespace keel::linalg
