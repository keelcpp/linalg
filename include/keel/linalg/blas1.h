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

void swap(usize n, f32* x, f32* y) noexcept;
void swap(usize n, f64* x, f64* y) noexcept;
void swap(usize n, c32* x, c32* y) noexcept;
void swap(usize n, c64* x, c64* y) noexcept;

void swap(usize n, f32* x, isize incx, f32* y, isize incy) noexcept;
void swap(usize n, f64* x, isize incx, f64* y, isize incy) noexcept;
void swap(usize n, c32* x, isize incx, c32* y, isize incy) noexcept;
void swap(usize n, c64* x, isize incx, c64* y, isize incy) noexcept;

void copy(usize n, const f32* x, f32* y) noexcept;
void copy(usize n, const f64* x, f64* y) noexcept;
void copy(usize n, const c32* x, c32* y) noexcept;
void copy(usize n, const c64* x, c64* y) noexcept;

void copy(usize n, const f32* x, isize incx, f32* y, isize incy) noexcept;
void copy(usize n, const f64* x, isize incx, f64* y, isize incy) noexcept;
void copy(usize n, const c32* x, isize incx, c32* y, isize incy) noexcept;
void copy(usize n, const c64* x, isize incx, c64* y, isize incy) noexcept;

void scal(usize n, f32 alpha, f32* x) noexcept;
void scal(usize n, f64 alpha, f64* x) noexcept;
void scal(usize n, c32 alpha, c32* x) noexcept;
void scal(usize n, c64 alpha, c64* x) noexcept;
void scal(usize n, f32 alpha, c32* x) noexcept;
void scal(usize n, f64 alpha, c64* x) noexcept;

void scal(usize n, f32 alpha, f32* x, isize incx) noexcept;
void scal(usize n, f64 alpha, f64* x, isize incx) noexcept;
void scal(usize n, c32 alpha, c32* x, isize incx) noexcept;
void scal(usize n, c64 alpha, c64* x, isize incx) noexcept;
void scal(usize n, f32 alpha, c32* x, isize incx) noexcept;
void scal(usize n, f64 alpha, c64* x, isize incx) noexcept;

void axpy(usize n, f32 alpha, const f32* x, f32* y) noexcept;
void axpy(usize n, f64 alpha, const f64* x, f64* y) noexcept;
void axpy(usize n, c32 alpha, const c32* x, c32* y) noexcept;
void axpy(usize n, c64 alpha, const c64* x, c64* y) noexcept;

void axpy(usize n, f32 alpha, const f32* x, isize incx, f32* y, isize incy) noexcept;
void axpy(usize n, f64 alpha, const f64* x, isize incx, f64* y, isize incy) noexcept;
void axpy(usize n, c32 alpha, const c32* x, isize incx, c32* y, isize incy) noexcept;
void axpy(usize n, c64 alpha, const c64* x, isize incx, c64* y, isize incy) noexcept;

void axpyc(usize n, c32 alpha, const c32* x, c32* y) noexcept;
void axpyc(usize n, c64 alpha, const c64* x, c64* y) noexcept;

void axpyc(usize n, c32 alpha, const c32* x, isize incx, c32* y, isize incy) noexcept;
void axpyc(usize n, c64 alpha, const c64* x, isize incx, c64* y, isize incy) noexcept;

void axpby(usize n, f32 alpha, const f32* x, f32 beta, f32* y) noexcept;
void axpby(usize n, f64 alpha, const f64* x, f64 beta, f64* y) noexcept;
void axpby(usize n, c32 alpha, const c32* x, c32 beta, c32* y) noexcept;
void axpby(usize n, c64 alpha, const c64* x, c64 beta, c64* y) noexcept;

void axpby(usize n, f32 alpha, const f32* x, isize incx, f32 beta, f32* y, isize incy) noexcept;
void axpby(usize n, f64 alpha, const f64* x, isize incx, f64 beta, f64* y, isize incy) noexcept;
void axpby(usize n, c32 alpha, const c32* x, isize incx, c32 beta, c32* y, isize incy) noexcept;
void axpby(usize n, c64 alpha, const c64* x, isize incx, c64 beta, c64* y, isize incy) noexcept;

[[nodiscard]] f32 dot(usize n, const f32* x, const f32* y) noexcept;
[[nodiscard]] f64 dot(usize n, const f64* x, const f64* y) noexcept;
[[nodiscard]] f32 dot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept;
[[nodiscard]] f64 dot(usize n, const f64* x, isize incx, const f64* y, isize incy) noexcept;

[[nodiscard]] f64 dsdot(usize n, const f32* x, const f32* y) noexcept;
[[nodiscard]] f64 dsdot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept;

[[nodiscard]] f32 sdsdot(usize n, f32 sb, const f32* x, const f32* y) noexcept;
[[nodiscard]] f32 sdsdot(usize n, f32 sb, const f32* x, isize incx, const f32* y, isize incy) noexcept;

[[nodiscard]] c32 dotc(usize n, const c32* x, const c32* y) noexcept;
[[nodiscard]] c64 dotc(usize n, const c64* x, const c64* y) noexcept;
[[nodiscard]] c32 dotc(usize n, const c32* x, isize incx, const c32* y, isize incy) noexcept;
[[nodiscard]] c64 dotc(usize n, const c64* x, isize incx, const c64* y, isize incy) noexcept;

[[nodiscard]] c32 dotu(usize n, const c32* x, const c32* y) noexcept;
[[nodiscard]] c64 dotu(usize n, const c64* x, const c64* y) noexcept;
[[nodiscard]] c32 dotu(usize n, const c32* x, isize incx, const c32* y, isize incy) noexcept;
[[nodiscard]] c64 dotu(usize n, const c64* x, isize incx, const c64* y, isize incy) noexcept;

[[nodiscard]] f32 nrm2(usize n, const f32* x) noexcept;
[[nodiscard]] f64 nrm2(usize n, const f64* x) noexcept;
[[nodiscard]] f32 nrm2(usize n, const c32* x) noexcept;
[[nodiscard]] f64 nrm2(usize n, const c64* x) noexcept;

[[nodiscard]] f32 nrm2(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] f64 nrm2(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] f32 nrm2(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] f64 nrm2(usize n, const c64* x, isize incx) noexcept;

[[nodiscard]] f32 asum(usize n, const f32* x) noexcept;
[[nodiscard]] f64 asum(usize n, const f64* x) noexcept;
[[nodiscard]] f32 asum(usize n, const c32* x) noexcept;
[[nodiscard]] f64 asum(usize n, const c64* x) noexcept;

[[nodiscard]] f32 asum(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] f64 asum(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] f32 asum(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] f64 asum(usize n, const c64* x, isize incx) noexcept;

[[nodiscard]] f32 sum(usize n, const f32* x) noexcept;
[[nodiscard]] f64 sum(usize n, const f64* x) noexcept;
[[nodiscard]] f32 sum(usize n, const c32* x) noexcept;
[[nodiscard]] f64 sum(usize n, const c64* x) noexcept;

[[nodiscard]] f32 sum(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] f64 sum(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] f32 sum(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] f64 sum(usize n, const c64* x, isize incx) noexcept;

[[nodiscard]] usize iamax(usize n, const f32* x) noexcept;
[[nodiscard]] usize iamax(usize n, const f64* x) noexcept;
[[nodiscard]] usize iamax(usize n, const c32* x) noexcept;
[[nodiscard]] usize iamax(usize n, const c64* x) noexcept;

[[nodiscard]] usize iamax(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] usize iamax(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] usize iamax(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] usize iamax(usize n, const c64* x, isize incx) noexcept;

[[nodiscard]] usize iamin(usize n, const f32* x) noexcept;
[[nodiscard]] usize iamin(usize n, const f64* x) noexcept;
[[nodiscard]] usize iamin(usize n, const c32* x) noexcept;
[[nodiscard]] usize iamin(usize n, const c64* x) noexcept;

[[nodiscard]] usize iamin(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] usize iamin(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] usize iamin(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] usize iamin(usize n, const c64* x, isize incx) noexcept;

[[nodiscard]] f32 amax(usize n, const f32* x) noexcept;
[[nodiscard]] f64 amax(usize n, const f64* x) noexcept;
[[nodiscard]] f32 amax(usize n, const c32* x) noexcept;
[[nodiscard]] f64 amax(usize n, const c64* x) noexcept;

[[nodiscard]] f32 amax(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] f64 amax(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] f32 amax(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] f64 amax(usize n, const c64* x, isize incx) noexcept;

[[nodiscard]] f32 amin(usize n, const f32* x) noexcept;
[[nodiscard]] f64 amin(usize n, const f64* x) noexcept;
[[nodiscard]] f32 amin(usize n, const c32* x) noexcept;
[[nodiscard]] f64 amin(usize n, const c64* x) noexcept;

[[nodiscard]] f32 amin(usize n, const f32* x, isize incx) noexcept;
[[nodiscard]] f64 amin(usize n, const f64* x, isize incx) noexcept;
[[nodiscard]] f32 amin(usize n, const c32* x, isize incx) noexcept;
[[nodiscard]] f64 amin(usize n, const c64* x, isize incx) noexcept;

void rotg(f32& a, f32& b, f32& c, f32& s) noexcept;
void rotg(f64& a, f64& b, f64& c, f64& s) noexcept;
void rotg(c32& a, c32 b, f32& c, c32& s) noexcept;
void rotg(c64& a, c64 b, f64& c, c64& s) noexcept;

void rot(usize n, f32* x, f32* y, f32 c, f32 s) noexcept;
void rot(usize n, f64* x, f64* y, f64 c, f64 s) noexcept;
void rot(usize n, c32* x, c32* y, f32 c, f32 s) noexcept;
void rot(usize n, c64* x, c64* y, f64 c, f64 s) noexcept;
void rot(usize n, c32* x, c32* y, f32 c, c32 s) noexcept;
void rot(usize n, c64* x, c64* y, f64 c, c64 s) noexcept;

void rot(usize n, f32* x, isize incx, f32* y, isize incy, f32 c, f32 s) noexcept;
void rot(usize n, f64* x, isize incx, f64* y, isize incy, f64 c, f64 s) noexcept;
void rot(usize n, c32* x, isize incx, c32* y, isize incy, f32 c, f32 s) noexcept;
void rot(usize n, c64* x, isize incx, c64* y, isize incy, f64 c, f64 s) noexcept;
void rot(usize n, c32* x, isize incx, c32* y, isize incy, f32 c, c32 s) noexcept;
void rot(usize n, c64* x, isize incx, c64* y, isize incy, f64 c, c64 s) noexcept;

void rotmg(f32& d1, f32& d2, f32& x1, f32 y1, f32* param) noexcept;
void rotmg(f64& d1, f64& d2, f64& x1, f64 y1, f64* param) noexcept;

void rotm(usize n, f32* x, f32* y, const f32* param) noexcept;
void rotm(usize n, f64* x, f64* y, const f64* param) noexcept;
void rotm(usize n, f32* x, isize incx, f32* y, isize incy, const f32* param) noexcept;
void rotm(usize n, f64* x, isize incx, f64* y, isize incy, const f64* param) noexcept;

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level BLAS Level 1 (ArrayRef / StridedVecRef)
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
[[nodiscard]] inline Error copy(ArrayRef<T> x, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::copy(x.size(), x.data(), y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error copy(StridedVecRef<T> x, MutStridedVecRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::copy(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
    return Error::ok();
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

template <LinalgScalar T>
[[nodiscard]] inline Error axpy(T alpha, ArrayRef<T> x, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpy(x.size(), alpha, x.data(), y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error axpy(T alpha, StridedVecRef<T> x, MutStridedVecRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpy(x.size(), alpha, x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error axpyc(C alpha, ArrayRef<C> x, MutArrayRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpyc(x.size(), alpha, x.data(), y.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error axpby(T alpha, ArrayRef<T> x, T beta, MutArrayRef<T> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (!x.empty()) blas::axpby(x.size(), alpha, x.data(), beta, y.data());
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Result<R> dot(ArrayRef<R> x, ArrayRef<R> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return R{0};
    return blas::dot(x.size(), x.data(), y.data());
}

template <RealScalar R>
[[nodiscard]] inline Result<R> dot(StridedVecRef<R> x, StridedVecRef<R> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return R{0};
    return blas::dot(x.size(), x.data(), as<isize>(x.stride(0)), y.data(), as<isize>(y.stride(0)));
}

[[nodiscard]] inline Result<f64> dsdot(ArrayRef<f32> x, ArrayRef<f32> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return 0.0;
    return blas::dsdot(x.size(), x.data(), y.data());
}

[[nodiscard]] inline Result<f32> sdsdot(f32 sb, ArrayRef<f32> x, ArrayRef<f32> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return sb;
    return blas::sdsdot(x.size(), sb, x.data(), y.data());
}

template <ComplexScalar C>
[[nodiscard]] inline Result<C> dotc(ArrayRef<C> x, ArrayRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return C{};
    return blas::dotc(x.size(), x.data(), y.data());
}

template <ComplexScalar C>
[[nodiscard]] inline Result<C> dotu(ArrayRef<C> x, ArrayRef<C> y) noexcept {
    if (x.size() != y.size()) return Error{ErrorCode::InvalidArgument};
    if (x.empty()) return C{};
    return blas::dotu(x.size(), x.data(), y.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> nrm2(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::nrm2(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> nrm2(StridedVecRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::nrm2(x.size(), x.data(), as<isize>(x.stride(0)));
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> asum(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::asum(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> sum(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::sum(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline Optional<usize> iamax(ArrayRef<T> x) noexcept {
    if (x.empty()) return kNullOpt;
    return blas::iamax(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline Optional<usize> iamin(ArrayRef<T> x) noexcept {
    if (x.empty()) return kNullOpt;
    return blas::iamin(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> amax(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::amax(x.size(), x.data());
}

template <LinalgScalar T>
[[nodiscard]] inline RealOf<T> amin(ArrayRef<T> x) noexcept {
    return x.empty() ? RealOf<T>{0} : blas::amin(x.size(), x.data());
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

} // namespace keel::linalg
