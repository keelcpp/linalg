#pragma once

#include "keel/linalg/types.h"

namespace keel::linalg {

// ============================================================================
// BLAS Level 1 (Vector Operations: f32, f64, c32, c64)
// ============================================================================

// --- Swap: x <-> y ---

void swap(usize n, f32* x, f32* y) noexcept;
void swap(usize n, f64* x, f64* y) noexcept;
void swap(usize n, c32* x, c32* y) noexcept;
void swap(usize n, c64* x, c64* y) noexcept;

void swap(usize n, f32* x, isize incx, f32* y, isize incy) noexcept;
void swap(usize n, f64* x, isize incx, f64* y, isize incy) noexcept;
void swap(usize n, c32* x, isize incx, c32* y, isize incy) noexcept;
void swap(usize n, c64* x, isize incx, c64* y, isize incy) noexcept;

// --- Copy: y = x ---

void copy(usize n, const f32* x, f32* y) noexcept;
void copy(usize n, const f64* x, f64* y) noexcept;
void copy(usize n, const c32* x, c32* y) noexcept;
void copy(usize n, const c64* x, c64* y) noexcept;

void copy(usize n, const f32* x, isize incx, f32* y, isize incy) noexcept;
void copy(usize n, const f64* x, isize incx, f64* y, isize incy) noexcept;
void copy(usize n, const c32* x, isize incx, c32* y, isize incy) noexcept;
void copy(usize n, const c64* x, isize incx, c64* y, isize incy) noexcept;

// --- Scale: x = alpha * x ---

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

// --- AXPY: y = alpha * x + y ---

void axpy(usize n, f32 alpha, const f32* x, f32* y) noexcept;
void axpy(usize n, f64 alpha, const f64* x, f64* y) noexcept;
void axpy(usize n, c32 alpha, const c32* x, c32* y) noexcept;
void axpy(usize n, c64 alpha, const c64* x, c64* y) noexcept;

void axpy(usize n, f32 alpha, const f32* x, isize incx, f32* y, isize incy) noexcept;
void axpy(usize n, f64 alpha, const f64* x, isize incx, f64* y, isize incy) noexcept;
void axpy(usize n, c32 alpha, const c32* x, isize incx, c32* y, isize incy) noexcept;
void axpy(usize n, c64 alpha, const c64* x, isize incx, c64* y, isize incy) noexcept;

// --- AXPYC: y = alpha * conj(x) + y ---

void axpyc(usize n, c32 alpha, const c32* x, c32* y) noexcept;
void axpyc(usize n, c64 alpha, const c64* x, c64* y) noexcept;

void axpyc(usize n, c32 alpha, const c32* x, isize incx, c32* y, isize incy) noexcept;
void axpyc(usize n, c64 alpha, const c64* x, isize incx, c64* y, isize incy) noexcept;

// --- AXPBY: y = alpha * x + beta * y ---

void axpby(usize n, f32 alpha, const f32* x, f32 beta, f32* y) noexcept;
void axpby(usize n, f64 alpha, const f64* x, f64 beta, f64* y) noexcept;
void axpby(usize n, c32 alpha, const c32* x, c32 beta, c32* y) noexcept;
void axpby(usize n, c64 alpha, const c64* x, c64 beta, c64* y) noexcept;

void axpby(usize n, f32 alpha, const f32* x, isize incx, f32 beta, f32* y, isize incy) noexcept;
void axpby(usize n, f64 alpha, const f64* x, isize incx, f64 beta, f64* y, isize incy) noexcept;
void axpby(usize n, c32 alpha, const c32* x, isize incx, c32 beta, c32* y, isize incy) noexcept;
void axpby(usize n, c64 alpha, const c64* x, isize incx, c64 beta, c64* y, isize incy) noexcept;

// --- Dot Products ---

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

// --- Norms, Sums, and Extrema ---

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

// --- Givens & Modified Givens Rotations ---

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

} // namespace keel::linalg
