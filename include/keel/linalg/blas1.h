#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/static_array.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level BLAS Level 1 Kernels (Raw Pointers & Signed Strides)
// ============================================================================

template <LinalgScalar T>
void swap(usize n, T* x, T* y) noexcept;

template <LinalgScalar T>
void swap(usize n, T* x, isize incx, T* y, isize incy) noexcept;

template <LinalgScalar T>
void copy(usize n, const T* x, T* y) noexcept;

template <LinalgScalar T>
void copy(usize n, const T* x, isize incx, T* y, isize incy) noexcept;

template <LinalgScalar T>
void scal(usize n, T alpha, T* x) noexcept;

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x) noexcept;

template <LinalgScalar T>
void scal(usize n, T alpha, T* x, isize incx) noexcept;

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x, isize incx) noexcept;

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, T* y) noexcept;

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, isize incx, T* y, isize incy) noexcept;

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, C* y) noexcept;

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, isize incx, C* y, isize incy) noexcept;

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, ScalarOf<T> beta, T* y) noexcept;

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy) noexcept;

template <RealScalar R>
[[nodiscard]] R dot(usize n, const R* x, const R* y) noexcept;

template <RealScalar R>
[[nodiscard]] R dot(usize n, const R* x, isize incx, const R* y, isize incy) noexcept;

[[nodiscard]] f64 dsdot(usize n, const f32* x, const f32* y) noexcept;
[[nodiscard]] f64 dsdot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept;

[[nodiscard]] f32 sdsdot(usize n, f32 sb, const f32* x, const f32* y) noexcept;
[[nodiscard]] f32 sdsdot(usize n, f32 sb, const f32* x, isize incx, const f32* y, isize incy) noexcept;

template <ComplexScalar C>
[[nodiscard]] C dotc(usize n, const C* x, const C* y) noexcept;

template <ComplexScalar C>
[[nodiscard]] C dotc(usize n, const C* x, isize incx, const C* y, isize incy) noexcept;

template <ComplexScalar C>
[[nodiscard]] C dotu(usize n, const C* x, const C* y) noexcept;

template <ComplexScalar C>
[[nodiscard]] C dotu(usize n, const C* x, isize incx, const C* y, isize incy) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> nrm2(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> nrm2(usize n, const T* x, isize incx) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> asum(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> asum(usize n, const T* x, isize incx) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> sum(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> sum(usize n, const T* x, isize incx) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize iamax(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize iamax(usize n, const T* x, isize incx) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize iamin(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize iamin(usize n, const T* x, isize incx) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> amax(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> amax(usize n, const T* x, isize incx) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> amin(usize n, const T* x) noexcept;

template <LinalgScalar T>
[[nodiscard]] RealOf<T> amin(usize n, const T* x, isize incx) noexcept;

template <RealScalar R>
void rotg(R& a, R& b, R& c, R& s) noexcept;

template <ComplexScalar C>
void rotg(C& a, C b, RealOf<C>& c, C& s) noexcept;

template <LinalgScalar T>
void rot(usize n, T* x, T* y, RealOf<T> c, T s) noexcept;

template <ComplexScalar C>
void rot(usize n, C* x, C* y, RealOf<C> c, RealOf<C> s) noexcept;

template <LinalgScalar T>
void rot(usize n, T* x, isize incx, T* y, isize incy, RealOf<T> c, T s) noexcept;

template <ComplexScalar C>
void rot(usize n, C* x, isize incx, C* y, isize incy, RealOf<C> c, RealOf<C> s) noexcept;

template <RealScalar R>
void rotmg(R& d1, R& d2, R& x1, R y1, R* param) noexcept;

template <RealScalar R>
void rotm(usize n, R* x, R* y, const R* param) noexcept;

template <RealScalar R>
void rotm(usize n, R* x, isize incx, R* y, isize incy, const R* param) noexcept;

extern template void swap<f32>(usize, f32*, f32*) noexcept;
extern template void swap<f64>(usize, f64*, f64*) noexcept;
extern template void swap<c32>(usize, c32*, c32*) noexcept;
extern template void swap<c64>(usize, c64*, c64*) noexcept;

extern template void swap<f32>(usize, f32*, isize, f32*, isize) noexcept;
extern template void swap<f64>(usize, f64*, isize, f64*, isize) noexcept;
extern template void swap<c32>(usize, c32*, isize, c32*, isize) noexcept;
extern template void swap<c64>(usize, c64*, isize, c64*, isize) noexcept;

extern template void copy<f32>(usize, const f32*, f32*) noexcept;
extern template void copy<f64>(usize, const f64*, f64*) noexcept;
extern template void copy<c32>(usize, const c32*, c32*) noexcept;
extern template void copy<c64>(usize, const c64*, c64*) noexcept;

extern template void copy<f32>(usize, const f32*, isize, f32*, isize) noexcept;
extern template void copy<f64>(usize, const f64*, isize, f64*, isize) noexcept;
extern template void copy<c32>(usize, const c32*, isize, c32*, isize) noexcept;
extern template void copy<c64>(usize, const c64*, isize, c64*, isize) noexcept;

extern template void scal<f32>(usize, f32, f32*) noexcept;
extern template void scal<f64>(usize, f64, f64*) noexcept;
extern template void scal<c32>(usize, c32, c32*) noexcept;
extern template void scal<c64>(usize, c64, c64*) noexcept;
extern template void scal<c32>(usize, f32, c32*) noexcept;
extern template void scal<c64>(usize, f64, c64*) noexcept;

extern template void scal<f32>(usize, f32, f32*, isize) noexcept;
extern template void scal<f64>(usize, f64, f64*, isize) noexcept;
extern template void scal<c32>(usize, c32, c32*, isize) noexcept;
extern template void scal<c64>(usize, c64, c64*, isize) noexcept;
extern template void scal<c32>(usize, f32, c32*, isize) noexcept;
extern template void scal<c64>(usize, f64, c64*, isize) noexcept;

extern template void axpy<f32>(usize, f32, const f32*, f32*) noexcept;
extern template void axpy<f64>(usize, f64, const f64*, f64*) noexcept;
extern template void axpy<c32>(usize, c32, const c32*, c32*) noexcept;
extern template void axpy<c64>(usize, c64, const c64*, c64*) noexcept;

extern template void axpy<f32>(usize, f32, const f32*, isize, f32*, isize) noexcept;
extern template void axpy<f64>(usize, f64, const f64*, isize, f64*, isize) noexcept;
extern template void axpy<c32>(usize, c32, const c32*, isize, c32*, isize) noexcept;
extern template void axpy<c64>(usize, c64, const c64*, isize, c64*, isize) noexcept;

extern template void axpyc<c32>(usize, c32, const c32*, c32*) noexcept;
extern template void axpyc<c64>(usize, c64, const c64*, c64*) noexcept;

extern template void axpyc<c32>(usize, c32, const c32*, isize, c32*, isize) noexcept;
extern template void axpyc<c64>(usize, c64, const c64*, isize, c64*, isize) noexcept;

extern template void axpby<f32>(usize, f32, const f32*, f32, f32*) noexcept;
extern template void axpby<f64>(usize, f64, const f64*, f64, f64*) noexcept;
extern template void axpby<c32>(usize, c32, const c32*, c32, c32*) noexcept;
extern template void axpby<c64>(usize, c64, const c64*, c64, c64*) noexcept;

extern template void axpby<f32>(usize, f32, const f32*, isize, f32, f32*, isize) noexcept;
extern template void axpby<f64>(usize, f64, const f64*, isize, f64, f64*, isize) noexcept;
extern template void axpby<c32>(usize, c32, const c32*, isize, c32, c32*, isize) noexcept;
extern template void axpby<c64>(usize, c64, const c64*, isize, c64, c64*, isize) noexcept;

extern template f32 dot<f32>(usize, const f32*, const f32*) noexcept;
extern template f64 dot<f64>(usize, const f64*, const f64*) noexcept;
extern template f32 dot<f32>(usize, const f32*, isize, const f32*, isize) noexcept;
extern template f64 dot<f64>(usize, const f64*, isize, const f64*, isize) noexcept;

extern template c32 dotc<c32>(usize, const c32*, const c32*) noexcept;
extern template c64 dotc<c64>(usize, const c64*, const c64*) noexcept;
extern template c32 dotc<c32>(usize, const c32*, isize, const c32*, isize) noexcept;
extern template c64 dotc<c64>(usize, const c64*, isize, const c64*, isize) noexcept;

extern template c32 dotu<c32>(usize, const c32*, const c32*) noexcept;
extern template c64 dotu<c64>(usize, const c64*, const c64*) noexcept;
extern template c32 dotu<c32>(usize, const c32*, isize, const c32*, isize) noexcept;
extern template c64 dotu<c64>(usize, const c64*, isize, const c64*, isize) noexcept;

extern template f32 nrm2<f32>(usize, const f32*) noexcept;
extern template f64 nrm2<f64>(usize, const f64*) noexcept;
extern template f32 nrm2<c32>(usize, const c32*) noexcept;
extern template f64 nrm2<c64>(usize, const c64*) noexcept;

extern template f32 nrm2<f32>(usize, const f32*, isize) noexcept;
extern template f64 nrm2<f64>(usize, const f64*, isize) noexcept;
extern template f32 nrm2<c32>(usize, const c32*, isize) noexcept;
extern template f64 nrm2<c64>(usize, const c64*, isize) noexcept;

extern template f32 asum<f32>(usize, const f32*) noexcept;
extern template f64 asum<f64>(usize, const f64*) noexcept;
extern template f32 asum<c32>(usize, const c32*) noexcept;
extern template f64 asum<c64>(usize, const c64*) noexcept;

extern template f32 asum<f32>(usize, const f32*, isize) noexcept;
extern template f64 asum<f64>(usize, const f64*, isize) noexcept;
extern template f32 asum<c32>(usize, const c32*, isize) noexcept;
extern template f64 asum<c64>(usize, const c64*, isize) noexcept;

extern template f32 sum<f32>(usize, const f32*) noexcept;
extern template f64 sum<f64>(usize, const f64*) noexcept;
extern template f32 sum<c32>(usize, const c32*) noexcept;
extern template f64 sum<c64>(usize, const c64*) noexcept;

extern template f32 sum<f32>(usize, const f32*, isize) noexcept;
extern template f64 sum<f64>(usize, const f64*, isize) noexcept;
extern template f32 sum<c32>(usize, const c32*, isize) noexcept;
extern template f64 sum<c64>(usize, const c64*, isize) noexcept;

extern template usize iamax<f32>(usize, const f32*) noexcept;
extern template usize iamax<f64>(usize, const f64*) noexcept;
extern template usize iamax<c32>(usize, const c32*) noexcept;
extern template usize iamax<c64>(usize, const c64*) noexcept;

extern template usize iamax<f32>(usize, const f32*, isize) noexcept;
extern template usize iamax<f64>(usize, const f64*, isize) noexcept;
extern template usize iamax<c32>(usize, const c32*, isize) noexcept;
extern template usize iamax<c64>(usize, const c64*, isize) noexcept;

extern template usize iamin<f32>(usize, const f32*) noexcept;
extern template usize iamin<f64>(usize, const f64*) noexcept;
extern template usize iamin<c32>(usize, const c32*) noexcept;
extern template usize iamin<c64>(usize, const c64*) noexcept;

extern template usize iamin<f32>(usize, const f32*, isize) noexcept;
extern template usize iamin<f64>(usize, const f64*, isize) noexcept;
extern template usize iamin<c32>(usize, const c32*, isize) noexcept;
extern template usize iamin<c64>(usize, const c64*, isize) noexcept;

extern template f32 amax<f32>(usize, const f32*) noexcept;
extern template f64 amax<f64>(usize, const f64*) noexcept;
extern template f32 amax<c32>(usize, const c32*) noexcept;
extern template f64 amax<c64>(usize, const c64*) noexcept;

extern template f32 amax<f32>(usize, const f32*, isize) noexcept;
extern template f64 amax<f64>(usize, const f64*, isize) noexcept;
extern template f32 amax<c32>(usize, const c32*, isize) noexcept;
extern template f64 amax<c64>(usize, const c64*, isize) noexcept;

extern template f32 amin<f32>(usize, const f32*) noexcept;
extern template f64 amin<f64>(usize, const f64*) noexcept;
extern template f32 amin<c32>(usize, const c32*) noexcept;
extern template f64 amin<c64>(usize, const c64*) noexcept;

extern template f32 amin<f32>(usize, const f32*, isize) noexcept;
extern template f64 amin<f64>(usize, const f64*, isize) noexcept;
extern template f32 amin<c32>(usize, const c32*, isize) noexcept;
extern template f64 amin<c64>(usize, const c64*, isize) noexcept;

extern template void rotg<f32>(f32&, f32&, f32&, f32&) noexcept;
extern template void rotg<f64>(f64&, f64&, f64&, f64&) noexcept;
extern template void rotg<c32>(c32&, c32, f32&, c32&) noexcept;
extern template void rotg<c64>(c64&, c64, f64&, c64&) noexcept;

extern template void rot<f32>(usize, f32*, f32*, f32, f32) noexcept;
extern template void rot<f64>(usize, f64*, f64*, f64, f64) noexcept;
extern template void rot<c32>(usize, c32*, c32*, f32, c32) noexcept;
extern template void rot<c64>(usize, c64*, c64*, f64, c64) noexcept;
extern template void rot<c32>(usize, c32*, c32*, f32, f32) noexcept;
extern template void rot<c64>(usize, c64*, c64*, f64, f64) noexcept;

extern template void rot<f32>(usize, f32*, isize, f32*, isize, f32, f32) noexcept;
extern template void rot<f64>(usize, f64*, isize, f64*, isize, f64, f64) noexcept;
extern template void rot<c32>(usize, c32*, isize, c32*, isize, f32, c32) noexcept;
extern template void rot<c64>(usize, c64*, isize, c64*, isize, f64, c64) noexcept;
extern template void rot<c32>(usize, c32*, isize, c32*, isize, f32, f32) noexcept;
extern template void rot<c64>(usize, c64*, isize, c64*, isize, f64, f64) noexcept;

extern template void rotmg<f32>(f32&, f32&, f32&, f32, f32*) noexcept;
extern template void rotmg<f64>(f64&, f64&, f64&, f64, f64*) noexcept;

extern template void rotm<f32>(usize, f32*, f32*, const f32*) noexcept;
extern template void rotm<f64>(usize, f64*, f64*, const f64*) noexcept;
extern template void rotm<f32>(usize, f32*, isize, f32*, isize, const f32*) noexcept;
extern template void rotm<f64>(usize, f64*, isize, f64*, isize, const f64*) noexcept;

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level BLAS Level 1 (ArrayRef & StridedVecRef)
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Error swap(MutArrayRef<T> x, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::swap(x.size(), x.data(), y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error swap(MutStridedVecRef<T> x, MutStridedVecRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::swap(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error copy(ArrayRef<ScalarOf<T>> x, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::copy(x.size(), x.data(), y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error copy(StridedVecRef<ScalarOf<T>> x, MutStridedVecRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::copy(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
    return Error::ok();
}

template <AnyVecView VX, AnyMutVecView VY>
    requires IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VY, MutArrayRef<VecScalarOf<VY>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<VY, MutStridedVecRef<VecScalarOf<VY>>>)
[[nodiscard]] inline Error copy(VX x, VY y) noexcept {
    using T = VecScalarOf<VY>;
    return copy<T>(StridedVecRef<T>(x), MutStridedVecRef<T>(y));
}

template <LinalgScalar T>
inline void scal(T alpha, MutArrayRef<T> x) noexcept {
    if (!x.empty()) blas::scal(x.size(), alpha, x.data());
}

template <ComplexScalar C>
inline void scal(RealOf<C> alpha, MutArrayRef<C> x) noexcept {
    if (!x.empty()) blas::scal(x.size(), alpha, x.data());
}

template <LinalgScalar T>
inline void scal(T alpha, MutStridedVecRef<T> x) noexcept {
    if (!x.empty()) blas::scal(x.size(), alpha, x.data(), as<isize>(x.stride(0)));
}

template <ComplexScalar C>
inline void scal(RealOf<C> alpha, MutStridedVecRef<C> x) noexcept {
    if (!x.empty()) blas::scal(x.size(), alpha, x.data(), as<isize>(x.stride(0)));
}

template <LinalgScalar T>
[[nodiscard]] inline Error axpy(ScalarOf<T> alpha, ArrayRef<ScalarOf<T>> x, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpy(x.size(), alpha, x.data(), y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error axpy(ScalarOf<T> alpha, StridedVecRef<ScalarOf<T>> x, MutStridedVecRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpy(x.size(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
    return Error::ok();
}

template <AnyVecView VX, AnyMutVecView VY>
    requires IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VY, MutArrayRef<VecScalarOf<VY>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<VY, MutStridedVecRef<VecScalarOf<VY>>>)
[[nodiscard]] inline Error axpy(VecScalarOf<VY> alpha, VX x, VY y) noexcept {
    using T = VecScalarOf<VY>;
    return axpy<T>(alpha, StridedVecRef<T>(x), MutStridedVecRef<T>(y));
}

template <ComplexScalar C>
[[nodiscard]] inline Error axpyc(ScalarOf<C> alpha, ArrayRef<ScalarOf<C>> x, MutArrayRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpyc(x.size(), alpha, x.data(), y.data());
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error axpyc(ScalarOf<C> alpha, StridedVecRef<ScalarOf<C>> x, MutStridedVecRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpyc(x.size(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
    return Error::ok();
}

template <AnyVecView VX, AnyMutVecView VY>
    requires ComplexScalar<VecScalarOf<VY>> && IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VY, MutArrayRef<VecScalarOf<VY>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<VY, MutStridedVecRef<VecScalarOf<VY>>>)
[[nodiscard]] inline Error axpyc(VecScalarOf<VY> alpha, VX x, VY y) noexcept {
    using C = VecScalarOf<VY>;
    return axpyc<C>(alpha, StridedVecRef<C>(x), MutStridedVecRef<C>(y));
}

template <LinalgScalar T>
[[nodiscard]] inline Error axpby(
    ScalarOf<T> alpha,
    ArrayRef<ScalarOf<T>> x,
    ScalarOf<T> beta,
    MutArrayRef<T> y
) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpby(x.size(), alpha, x.data(), beta, y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error axpby(
    ScalarOf<T> alpha,
    StridedVecRef<ScalarOf<T>> x,
    ScalarOf<T> beta,
    MutStridedVecRef<T> y
) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) {
        blas::axpby(x.size(), alpha, x.data(), as<isize>(x.stride(0)), beta, y.data(), as<isize>(y.stride(0)));
    }
    return Error::ok();
}

template <AnyVecView VX, AnyMutVecView VY>
    requires IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VY, MutArrayRef<VecScalarOf<VY>>> || detail::kIsStridedMdRef<RemoveCvRef<VX>>) &&
             (!IsSame<VY, MutStridedVecRef<VecScalarOf<VY>>>)
[[nodiscard]] inline Error axpby(VecScalarOf<VY> alpha, VX x, VecScalarOf<VY> beta, VY y) noexcept {
    using T = VecScalarOf<VY>;
    return axpby<T>(alpha, StridedVecRef<T>(x), beta, MutStridedVecRef<T>(y));
}

template <RealScalar R>
[[nodiscard]] inline Result<R> dot(ArrayRef<R> x, ArrayRef<ScalarOf<R>> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return R{0};
    return blas::dot(x.size(), x.data(), y.data());
}

template <RealScalar R>
[[nodiscard]] inline Result<R> dot(StridedVecRef<R> x, StridedVecRef<ScalarOf<R>> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return R{0};
    return blas::dot(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
}

template <AnyVecView VX, AnyVecView VY>
    requires RealScalar<VecScalarOf<VX>> && IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VX, ArrayRef<VecScalarOf<VX>>> || detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline Result<VecScalarOf<VX>> dot(VX x, VY y) noexcept {
    using R = VecScalarOf<VX>;
    return dot<R>(StridedVecRef<R>(x), StridedVecRef<R>(y));
}

[[nodiscard]] inline Result<f64> dsdot(ArrayRef<f32> x, ArrayRef<f32> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return 0.0;
    return blas::dsdot(x.size(), x.data(), y.data());
}

[[nodiscard]] inline Result<f64> dsdot(StridedVecRef<f32> x, StridedVecRef<f32> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return 0.0;
    return blas::dsdot(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
}

[[nodiscard]] inline Result<f32> sdsdot(f32 sb, ArrayRef<f32> x, ArrayRef<f32> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return sb;
    return blas::sdsdot(x.size(), sb, x.data(), y.data());
}

[[nodiscard]] inline Result<f32> sdsdot(f32 sb, StridedVecRef<f32> x, StridedVecRef<f32> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return sb;
    return blas::sdsdot(x.size(), sb, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
}

template <ComplexScalar C>
[[nodiscard]] inline Result<C> dotc(ArrayRef<C> x, ArrayRef<ScalarOf<C>> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return C{};
    return blas::dotc(x.size(), x.data(), y.data());
}

template <ComplexScalar C>
[[nodiscard]] inline Result<C> dotc(StridedVecRef<C> x, StridedVecRef<ScalarOf<C>> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return C{};
    return blas::dotc(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
}

template <AnyVecView VX, AnyVecView VY>
    requires ComplexScalar<VecScalarOf<VX>> && IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VX, ArrayRef<VecScalarOf<VX>>> || detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline Result<VecScalarOf<VX>> dotc(VX x, VY y) noexcept {
    using C = VecScalarOf<VX>;
    return dotc<C>(StridedVecRef<C>(x), StridedVecRef<C>(y));
}

template <ComplexScalar C>
[[nodiscard]] inline Result<C> dotu(ArrayRef<C> x, ArrayRef<ScalarOf<C>> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return C{};
    return blas::dotu(x.size(), x.data(), y.data());
}

template <ComplexScalar C>
[[nodiscard]] inline Result<C> dotu(StridedVecRef<C> x, StridedVecRef<ScalarOf<C>> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return C{};
    return blas::dotu(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
}

template <AnyVecView VX, AnyVecView VY>
    requires ComplexScalar<VecScalarOf<VX>> && IsSame<VecScalarOf<VX>, VecScalarOf<VY>> &&
             (!IsSame<VX, ArrayRef<VecScalarOf<VX>>> || detail::kIsStridedMdRef<RemoveCvRef<VY>>) &&
             (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline Result<VecScalarOf<VX>> dotu(VX x, VY y) noexcept {
    using C = VecScalarOf<VX>;
    return dotu<C>(StridedVecRef<C>(x), StridedVecRef<C>(y));
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> nrm2(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::nrm2(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> nrm2(StridedVecRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::nrm2(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline RealOf<VecScalarOf<VX>> nrm2(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return nrm2<T>(StridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> asum(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::asum(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> asum(StridedVecRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::asum(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline RealOf<VecScalarOf<VX>> asum(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return asum<T>(StridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> sum(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::sum(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> sum(StridedVecRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::sum(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline RealOf<VecScalarOf<VX>> sum(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return sum<T>(StridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline Optional<usize> iamax(ArrayRef<T> x) noexcept {
    if (x.empty()) return kNullOpt;
    return blas::iamax(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline Optional<usize> iamax(StridedVecRef<T> x) noexcept {
    if (x.empty()) return kNullOpt;
    return blas::iamax(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline Optional<usize> iamax(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return iamax<T>(StridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline Optional<usize> iamin(ArrayRef<T> x) noexcept {
    if (x.empty()) return kNullOpt;
    return blas::iamin(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline Optional<usize> iamin(StridedVecRef<T> x) noexcept {
    if (x.empty()) return kNullOpt;
    return blas::iamin(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline Optional<usize> iamin(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return iamin<T>(StridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> amax(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::amax(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> amax(StridedVecRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::amax(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline RealOf<VecScalarOf<VX>> amax(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return amax<T>(StridedVecRef<T>(x));
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> amin(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::amin(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> amin(StridedVecRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::amin(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <AnyVecView VX>
    requires(!IsSame<VX, ArrayRef<VecScalarOf<VX>>>) && (!IsSame<VX, StridedVecRef<VecScalarOf<VX>>>)
[[nodiscard]] inline RealOf<VecScalarOf<VX>> amin(VX x) noexcept {
    using T = VecScalarOf<VX>;
    return amin<T>(StridedVecRef<T>(x));
}

template <RealScalar R>
[[nodiscard]] inline GivensRotation<R> rotg(R a, R b) noexcept {
    GivensRotation<R> out{};
    blas::rotg(a, b, out.c, out.s);
    out.r = a;
    return out;
}

template <ComplexScalar C>
[[nodiscard]] inline GivensRotation<C> rotg(C a, C b) noexcept {
    GivensRotation<C> out{};
    blas::rotg(a, b, out.c, out.s);
    out.r = a;
    return out;
}

template <LinalgScalar T>
[[nodiscard]] inline Error rot(RealOf<T> c, T s, MutArrayRef<T> x, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::rot(x.size(), x.data(), y.data(), c, s);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error rot(RealOf<C> c, RealOf<C> s, MutArrayRef<C> x, MutArrayRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::rot(x.size(), x.data(), y.data(), c, s);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rot(RealOf<T> c, T s, MutStridedVecRef<T> x, MutStridedVecRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) {
        blas::rot(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), c, s);
    }
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error rot(RealOf<C> c, RealOf<C> s, MutStridedVecRef<C> x, MutStridedVecRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) {
        blas::rot(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), c, s);
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline ModifiedGivens<R> rotmg(R d1, R d2, R x1, R y1) noexcept {
    ModifiedGivens<R> out{d1, d2, x1, {}};
    blas::rotmg(out.d1, out.d2, out.x1, y1, out.param.data());
    return out;
}

template <RealScalar R>
[[nodiscard]] inline Error rotm(const StaticArray<R, 5>& param, MutArrayRef<R> x, MutArrayRef<R> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::rotm(x.size(), x.data(), y.data(), param.data());
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error rotm(
    const StaticArray<R, 5>& param,
    MutStridedVecRef<R> x,
    MutStridedVecRef<R> y
) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) {
        blas::rotm(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)), param.data());
    }
    return Error::ok();
}

} // namespace keel::linalg
