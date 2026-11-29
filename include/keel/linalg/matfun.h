#pragma once

#include "keel/function_ref.h"
#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Matrix Functions and Sylvester Equation (Column-Major) across f32/f64/c32/c64
// ============================================================================

#define KEEL_LINALG_DECLARE_MATFUN_API(T, R, C)                                                                        \
    [[nodiscard]] bool expm(const T* A, usize n, T* X, Allocator* alloc = nullptr) noexcept;                           \
    [[nodiscard]] bool sqrtm(const T* A, usize n, T* X, Allocator* alloc = nullptr) noexcept;                          \
    [[nodiscard]] bool logm(const T* A, usize n, T* X, Allocator* alloc = nullptr) noexcept;                           \
    [[nodiscard]] bool funm(const T* A, usize n, FunctionRef<C(C)> f, T* X, Allocator* alloc = nullptr) noexcept;      \
    [[nodiscard]] bool sylvester(const T* A, usize m, const T* B, usize n, const T* C_mat, T* X,                       \
                                 Allocator* alloc = nullptr) noexcept;                                                 \
    [[nodiscard]] bool expmv(R t, const T* A, usize n, const T* v, T* out, Allocator* alloc = nullptr) noexcept;

KEEL_LINALG_DECLARE_MATFUN_API(f32, f32, c32)
KEEL_LINALG_DECLARE_MATFUN_API(f64, f64, c64)
KEEL_LINALG_DECLARE_MATFUN_API(c32, f32, c32)
KEEL_LINALG_DECLARE_MATFUN_API(c64, f64, c64)

#undef KEEL_LINALG_DECLARE_MATFUN_API

} // namespace keel::linalg
