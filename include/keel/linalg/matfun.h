#pragma once

#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level Matrix Functions and Sylvester Equation across f32/f64/c32/c64
// ============================================================================

#define KEEL_LINALG_DECLARE_MATFUN_BLAS_API(T, R, C)                                                                   \
    [[nodiscard]] bool expm(const T* A, usize n, T* X, Allocator* alloc = nullptr);                                    \
    [[nodiscard]] bool sqrtm(const T* A, usize n, T* X, Allocator* alloc = nullptr);                                   \
    [[nodiscard]] bool logm(const T* A, usize n, T* X, Allocator* alloc = nullptr);                                    \
    [[nodiscard]] bool funm(const T* A, usize n, FunctionRef<C(C)> f, T* X, Allocator* alloc = nullptr);               \
    [[nodiscard]] bool sylvester(const T* A, usize m, const T* B, usize n, const T* C_mat, T* X,                       \
                                 Allocator* alloc = nullptr);                                                          \
    [[nodiscard]] bool expmv(R t, const T* A, usize n, const T* v, T* out, Allocator* alloc = nullptr);

KEEL_LINALG_DECLARE_MATFUN_BLAS_API(f32, f32, c32)
KEEL_LINALG_DECLARE_MATFUN_BLAS_API(f64, f64, c64)
KEEL_LINALG_DECLARE_MATFUN_BLAS_API(c32, f32, c32)
KEEL_LINALG_DECLARE_MATFUN_BLAS_API(c64, f64, c64)

#undef KEEL_LINALG_DECLARE_MATFUN_BLAS_API

} // namespace keel::linalg::blas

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
    if (!blas::expm(a.data(), n, x_out.data(), alloc)) {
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
    if (!blas::sqrtm(a.data(), n, x_out.data(), alloc)) {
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
    if (!blas::logm(a.data(), n, x_out.data(), alloc)) {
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
    if (!blas::funm(a.data(), n, f, x_out.data(), alloc)) {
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
    if (!blas::sylvester(a.data(), m, b.data(), n, c.data(), x_out.data(), alloc)) {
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
    if (!blas::expmv(t, a.data(), n, v.data(), out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

} // namespace keel::linalg
