#include "keel/linalg.h"
#include "blas1_scalar.h"

namespace keel::linalg::blas {

void swap(usize n, f32* x, f32* y) noexcept { blas1_scalar::swap_unit(n, x, y); }
void swap(usize n, f64* x, f64* y) noexcept { blas1_scalar::swap_unit(n, x, y); }
void swap(usize n, c32* x, c32* y) noexcept { blas1_scalar::swap_unit(n, x, y); }
void swap(usize n, c64* x, c64* y) noexcept { blas1_scalar::swap_unit(n, x, y); }

void copy(usize n, const f32* x, f32* y) noexcept { blas1_scalar::copy_unit(n, x, y); }
void copy(usize n, const f64* x, f64* y) noexcept { blas1_scalar::copy_unit(n, x, y); }
void copy(usize n, const c32* x, c32* y) noexcept { blas1_scalar::copy_unit(n, x, y); }
void copy(usize n, const c64* x, c64* y) noexcept { blas1_scalar::copy_unit(n, x, y); }

void scal(usize n, f32 alpha, f32* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }
void scal(usize n, f64 alpha, f64* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }
void scal(usize n, c32 alpha, c32* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }
void scal(usize n, c64 alpha, c64* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }
void scal(usize n, f32 alpha, c32* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }
void scal(usize n, f64 alpha, c64* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }

void axpy(usize n, f32 alpha, const f32* x, f32* y) noexcept { blas1_scalar::axpy_unit(n, alpha, x, y); }
void axpy(usize n, f64 alpha, const f64* x, f64* y) noexcept { blas1_scalar::axpy_unit(n, alpha, x, y); }
void axpy(usize n, c32 alpha, const c32* x, c32* y) noexcept { blas1_scalar::axpy_unit(n, alpha, x, y); }
void axpy(usize n, c64 alpha, const c64* x, c64* y) noexcept { blas1_scalar::axpy_unit(n, alpha, x, y); }

void axpyc(usize n, c32 alpha, const c32* x, c32* y) noexcept { blas1_scalar::axpyc_unit(n, alpha, x, y); }
void axpyc(usize n, c64 alpha, const c64* x, c64* y) noexcept { blas1_scalar::axpyc_unit(n, alpha, x, y); }

void axpby(usize n, f32 alpha, const f32* x, f32 beta, f32* y) noexcept { blas1_scalar::axpby_unit(n, alpha, x, beta, y); }
void axpby(usize n, f64 alpha, const f64* x, f64 beta, f64* y) noexcept { blas1_scalar::axpby_unit(n, alpha, x, beta, y); }
void axpby(usize n, c32 alpha, const c32* x, c32 beta, c32* y) noexcept { blas1_scalar::axpby_unit(n, alpha, x, beta, y); }
void axpby(usize n, c64 alpha, const c64* x, c64 beta, c64* y) noexcept { blas1_scalar::axpby_unit(n, alpha, x, beta, y); }

f32 dot(usize n, const f32* x, const f32* y) noexcept { return blas1_scalar::dot_unit(n, x, y); }
f64 dot(usize n, const f64* x, const f64* y) noexcept { return blas1_scalar::dot_unit(n, x, y); }
f64 dsdot(usize n, const f32* x, const f32* y) noexcept { return blas1_scalar::dsdot_unit(n, x, y); }
c32 dotc(usize n, const c32* x, const c32* y) noexcept { return blas1_scalar::dot_complex_unit<c32, true>(n, x, y); }
c64 dotc(usize n, const c64* x, const c64* y) noexcept { return blas1_scalar::dot_complex_unit<c64, true>(n, x, y); }
c32 dotu(usize n, const c32* x, const c32* y) noexcept { return blas1_scalar::dot_complex_unit<c32, false>(n, x, y); }
c64 dotu(usize n, const c64* x, const c64* y) noexcept { return blas1_scalar::dot_complex_unit<c64, false>(n, x, y); }

f32 nrm2(usize n, const f32* x) noexcept { return blas1_scalar::nrm2_unit(n, x); }
f64 nrm2(usize n, const f64* x) noexcept { return blas1_scalar::nrm2_unit(n, x); }
f32 nrm2(usize n, const c32* x) noexcept { return blas1_scalar::nrm2_unit(n, x); }
f64 nrm2(usize n, const c64* x) noexcept { return blas1_scalar::nrm2_unit(n, x); }

f32 asum(usize n, const f32* x) noexcept { return blas1_scalar::asum_unit(n, x); }
f64 asum(usize n, const f64* x) noexcept { return blas1_scalar::asum_unit(n, x); }
f32 asum(usize n, const c32* x) noexcept { return blas1_scalar::asum_unit(n, x); }
f64 asum(usize n, const c64* x) noexcept { return blas1_scalar::asum_unit(n, x); }

f32 sum(usize n, const f32* x) noexcept { return blas1_scalar::sum_unit(n, x); }
f64 sum(usize n, const f64* x) noexcept { return blas1_scalar::sum_unit(n, x); }
f32 sum(usize n, const c32* x) noexcept { return blas1_scalar::sum_unit(n, x); }
f64 sum(usize n, const c64* x) noexcept { return blas1_scalar::sum_unit(n, x); }

usize iamax(usize n, const f32* x) noexcept { return blas1_scalar::iamax_unit(n, x); }
usize iamax(usize n, const f64* x) noexcept { return blas1_scalar::iamax_unit(n, x); }
usize iamax(usize n, const c32* x) noexcept { return blas1_scalar::iamax_unit(n, x); }
usize iamax(usize n, const c64* x) noexcept { return blas1_scalar::iamax_unit(n, x); }

usize iamin(usize n, const f32* x) noexcept { return blas1_scalar::iamin_unit(n, x); }
usize iamin(usize n, const f64* x) noexcept { return blas1_scalar::iamin_unit(n, x); }
usize iamin(usize n, const c32* x) noexcept { return blas1_scalar::iamin_unit(n, x); }
usize iamin(usize n, const c64* x) noexcept { return blas1_scalar::iamin_unit(n, x); }

void rot(usize n, f32* x, f32* y, f32 c, f32 s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }
void rot(usize n, f64* x, f64* y, f64 c, f64 s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }
void rot(usize n, c32* x, c32* y, f32 c, f32 s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }
void rot(usize n, c64* x, c64* y, f64 c, f64 s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }
void rot(usize n, c32* x, c32* y, f32 c, c32 s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }
void rot(usize n, c64* x, c64* y, f64 c, c64 s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }

void rotm(usize n, f32* x, f32* y, const f32* param) noexcept { blas1_scalar::rotm_unit(n, x, y, param); }
void rotm(usize n, f64* x, f64* y, const f64* param) noexcept { blas1_scalar::rotm_unit(n, x, y, param); }

} // namespace keel::linalg::blas
