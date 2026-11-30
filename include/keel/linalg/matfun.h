#pragma once

#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"

namespace keel::linalg::detail {

template <LinalgScalar T>
[[nodiscard]] bool expm(const T* a, usize n, T* x, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool sqrtm(const T* a, usize n, T* x, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool logm(const T* a, usize n, T* x, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool funm(const T* a, usize n, FunctionRef<ComplexOf<T>(ComplexOf<T>)> f, T* x, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool sylvester(const T* a, usize m, const T* b, usize n, const T* c_mat, T* x, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool expmv(RealOf<T> t, const T* a, usize n, const T* v, T* out, Allocator* alloc = nullptr);

extern template bool expm<f32>(const f32*, usize, f32*, Allocator*);
extern template bool expm<f64>(const f64*, usize, f64*, Allocator*);
extern template bool expm<c32>(const c32*, usize, c32*, Allocator*);
extern template bool expm<c64>(const c64*, usize, c64*, Allocator*);

extern template bool sqrtm<f32>(const f32*, usize, f32*, Allocator*);
extern template bool sqrtm<f64>(const f64*, usize, f64*, Allocator*);
extern template bool sqrtm<c32>(const c32*, usize, c32*, Allocator*);
extern template bool sqrtm<c64>(const c64*, usize, c64*, Allocator*);

extern template bool logm<f32>(const f32*, usize, f32*, Allocator*);
extern template bool logm<f64>(const f64*, usize, f64*, Allocator*);
extern template bool logm<c32>(const c32*, usize, c32*, Allocator*);
extern template bool logm<c64>(const c64*, usize, c64*, Allocator*);

extern template bool funm<f32>(const f32*, usize, FunctionRef<c32(c32)>, f32*, Allocator*);
extern template bool funm<f64>(const f64*, usize, FunctionRef<c64(c64)>, f64*, Allocator*);
extern template bool funm<c32>(const c32*, usize, FunctionRef<c32(c32)>, c32*, Allocator*);
extern template bool funm<c64>(const c64*, usize, FunctionRef<c64(c64)>, c64*, Allocator*);

extern template bool sylvester<f32>(const f32*, usize, const f32*, usize, const f32*, f32*, Allocator*);
extern template bool sylvester<f64>(const f64*, usize, const f64*, usize, const f64*, f64*, Allocator*);
extern template bool sylvester<c32>(const c32*, usize, const c32*, usize, const c32*, c32*, Allocator*);
extern template bool sylvester<c64>(const c64*, usize, const c64*, usize, const c64*, c64*, Allocator*);

extern template bool expmv<f32>(f32, const f32*, usize, const f32*, f32*, Allocator*);
extern template bool expmv<f64>(f64, const f64*, usize, const f64*, f64*, Allocator*);
extern template bool expmv<c32>(f32, const c32*, usize, const c32*, c32*, Allocator*);
extern template bool expmv<c64>(f64, const c64*, usize, const c64*, c64*, Allocator*);

} // namespace keel::linalg::detail

namespace keel::linalg {

// ============================================================================
// Safe Application-Level Matrix Functions & Sylvester Equation
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Error expm(MatRef<T> a, MutMatRef<T> x_out, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::expm(a.data(), n, x_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sqrtm(MatRef<T> a, MutMatRef<T> x_out, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::sqrtm(a.data(), n, x_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error logm(MatRef<T> a, MutMatRef<T> x_out, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::logm(a.data(), n, x_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error funm(
    MatRef<T> a,
    FunctionRef<ComplexOf<T>(ComplexOf<T>)> f,
    MutMatRef<T> x_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::funm(a.data(), n, f, x_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// Sylvester equation `A * X + X * B = C` (`A` is `m x m`, `B` is `n x n`, `C` and `X` are `m x n`).
template <LinalgScalar T>
[[nodiscard]] inline Error sylvester(
    MatRef<T> a,
    MatRef<T> b,
    MatRef<T> c,
    MutMatRef<T> x_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = b.rows();
    if (a.cols() != m || b.cols() != n || c.rows() != m || c.cols() != n || x_out.rows() != m || x_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    if (!detail::sylvester(a.data(), m, b.data(), n, c.data(), x_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Krylov action of matrix exponential `out = exp(t * A) * v`.
template <LinalgScalar T>
[[nodiscard]] inline Error expmv(
    MatRef<T> a,
    ArrayRef<T> v,
    RealOf<T> t,
    MutArrayRef<T> out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || v.size() != n || out.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::expmv(t, a.data(), n, v.data(), out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

} // namespace keel::linalg
