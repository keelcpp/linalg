#include "keel/linalg.h"
#include "blas1_scalar.h"

namespace keel::linalg::blas {

template <LinalgScalar T>
void swap(usize n, T* x, T* y) noexcept { blas1_scalar::swap_unit(n, x, y); }

template <LinalgScalar T>
void copy(usize n, const T* x, T* y) noexcept { blas1_scalar::copy_unit(n, x, y); }

template <LinalgScalar T>
void scal(usize n, T alpha, T* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x) noexcept { blas1_scalar::scal_unit(n, alpha, x); }

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, T* y) noexcept { blas1_scalar::axpy_unit(n, alpha, x, y); }

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, C* y) noexcept { blas1_scalar::axpyc_unit(n, alpha, x, y); }

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, ScalarOf<T> beta, T* y) noexcept {
    blas1_scalar::axpby_unit(n, alpha, x, beta, y);
}

template <RealScalar R>
R dot(usize n, const R* x, const R* y) noexcept { return blas1_scalar::dot_unit(n, x, y); }

f64 dsdot(usize n, const f32* x, const f32* y) noexcept { return blas1_scalar::dsdot_unit(n, x, y); }

template <ComplexScalar C>
C dotc(usize n, const C* x, const C* y) noexcept { return blas1_scalar::dot_complex_unit<C, true>(n, x, y); }

template <ComplexScalar C>
C dotu(usize n, const C* x, const C* y) noexcept { return blas1_scalar::dot_complex_unit<C, false>(n, x, y); }

template <LinalgScalar T>
RealOf<T> nrm2(usize n, const T* x) noexcept { return blas1_scalar::nrm2_unit(n, x); }

template <LinalgScalar T>
RealOf<T> asum(usize n, const T* x) noexcept { return blas1_scalar::asum_unit(n, x); }

template <LinalgScalar T>
RealOf<T> sum(usize n, const T* x) noexcept { return blas1_scalar::sum_unit(n, x); }

template <LinalgScalar T>
usize iamax(usize n, const T* x) noexcept { return blas1_scalar::iamax_unit(n, x); }

template <LinalgScalar T>
usize iamin(usize n, const T* x) noexcept { return blas1_scalar::iamin_unit(n, x); }

template <LinalgScalar T>
void rot(usize n, T* x, T* y, RealOf<T> c, T s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }

template <ComplexScalar C>
void rot(usize n, C* x, C* y, RealOf<C> c, RealOf<C> s) noexcept { blas1_scalar::rot_unit(n, x, y, c, s); }

template <RealScalar R>
void rotm(usize n, R* x, R* y, const R* param) noexcept { blas1_scalar::rotm_unit(n, x, y, param); }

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

} // namespace keel::linalg::blas
