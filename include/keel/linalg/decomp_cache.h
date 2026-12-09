#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/linalg/lapack_solve.h"
#include "keel/linalg/types.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/result.h"

namespace keel::linalg {

// ============================================================================
// Cached Factorization Structures, Predicates, Builders & Solvers
// ============================================================================

enum class DecompKind : u8 {
    LU = 0,
    Chol,
    LDL,
    QR,
    COD,
    Triangular,
    PermutedTriangular,
    Banded,
    Hessenberg,
    Diagonal,
};

enum class DecompTriFlag : u8 {
    None = 0,
    Upper,
    Lower,
};

enum class DecompStatus : u8 {
    Ok = 0,
    InvalidArgument,
    NotSquare,
    NotHessenberg,
    NotPositiveDefinite,
    NotHermitianOrSymmetric,
    NotTriangular,
    NotPermutedTriangular,
    NotDiagonal,
};

/// Buffer-level cached matrix factorization shared across solves and diagnostics.
struct DecompFactors {
    DecompKind kind = DecompKind::Triangular;
    usize rows = 0u;
    usize cols = 0u;
    bool is_complex = false;
    bool is_single = false;
    bool is_upper = true;
    bool ldl_uses_lu_fallback = false;
    bool has_rcond = false;
    bool has_rank = false;
    bool is_singular = false;

    Array<f64> data1_r;
    Array<f64> data2_r;
    Array<c64> data1_c;
    Array<c64> data2_c;
    Array<f64> vec_r;
    Array<c64> vec_c;

    Array<f32> data1_r32;
    Array<f32> data2_r32;
    Array<c32> data1_c32;
    Array<c32> data2_c32;
    Array<f32> vec_r32;
    Array<c32> vec_c32;

    Array<usize> perm1;
    Array<usize> perm2;

    f64 rcond_val = kInf;
    f64 rank_tol = 0.0;
    usize num_rank = 0u;

    DecompFactors() noexcept = default;
    explicit DecompFactors(Allocator* alloc) noexcept
        : data1_r(alloc),
          data2_r(alloc),
          data1_c(alloc),
          data2_c(alloc),
          vec_r(alloc),
          vec_c(alloc),
          data1_r32(alloc),
          data2_r32(alloc),
          data1_c32(alloc),
          data2_c32(alloc),
          vec_r32(alloc),
          vec_c32(alloc),
          perm1(alloc),
          perm2(alloc) {}
};

// ----------------------------------------------------------------------------
// Structure predicates & norm / imaginary-part helpers on column-major buffers
// ----------------------------------------------------------------------------

template <LinalgScalar T>
[[nodiscard]] inline bool is_upper_tri_buf(const T* a, usize n) noexcept {
    if (n == 0u) return true;
    if (a == nullptr) return false;
    for (usize j = 0u; j < n; ++j) {
        for (usize i = j + 1u; i < n; ++i) {
            if (a[i + j * n] != T{}) return false;
        }
    }
    return true;
}

template <LinalgScalar T>
[[nodiscard]] inline bool is_lower_tri_buf(const T* a, usize n) noexcept {
    if (n == 0u) return true;
    if (a == nullptr) return false;
    for (usize j = 1u; j < n; ++j) {
        for (usize i = 0u; i < j; ++i) {
            if (a[i + j * n] != T{}) return false;
        }
    }
    return true;
}

template <LinalgScalar T>
[[nodiscard]] inline bool is_diagonal_buf(const T* a, usize n) noexcept {
    if (n == 0u) return true;
    if (a == nullptr) return false;
    for (usize j = 0u; j < n; ++j) {
        for (usize i = 0u; i < n; ++i) {
            if (i != j && a[i + j * n] != T{}) return false;
        }
    }
    return true;
}

template <LinalgScalar T>
[[nodiscard]] inline bool is_upper_hessenberg_buf(const T* a, usize n) noexcept {
    if (n == 0u) return true;
    if (a == nullptr) return false;
    for (usize j = 0u; j < n; ++j) {
        for (usize i = j + 2u; i < n; ++i) {
            if (a[i + j * n] != T{}) return false;
        }
    }
    return true;
}

template <LinalgScalar T>
[[nodiscard]] inline bool is_hermitian_buf(const T* a, usize n) noexcept {
    using R = RealOf<T>;
    if (n == 0u) return true;
    if (a == nullptr) return false;
    for (usize j = 0u; j < n; ++j) {
        if constexpr (ComplexScalar<T>) {
            if (a[j + j * n].imag() != R(0)) return false;
        }
        for (usize i = j + 1u; i < n; ++i) {
            const T aij = a[i + j * n];
            T aji{};
            if constexpr (ComplexScalar<T>) {
                aji = keel::conj(a[j + i * n]);
            } else {
                aji = a[j + i * n];
            }
            if (aij != aji) return false;
        }
    }
    return true;
}

template <LinalgScalar T>
[[nodiscard]] inline f64 one_norm_mat(const T* a, usize m, usize n, bool& has_nan_out) noexcept {
    has_nan_out = false;
    if (m == 0u || n == 0u) return 0.0;
    if (a == nullptr) return 0.0;
    f64 max_col = 0.0;
    for (usize j = 0u; j < n; ++j) {
        f64 s = 0.0;
        for (usize i = 0u; i < m; ++i) {
            const T v = a[i + j * m];
            bool v_nan = false;
            if constexpr (ComplexScalar<T>) {
                v_nan = keel::is_nan(v.real()) || keel::is_nan(v.imag());
            } else {
                v_nan = keel::is_nan(v);
            }
            if (v_nan) {
                has_nan_out = true;
                return kNaN;
            }
            s += as<f64>(keel::abs(v));
        }
        if (s > max_col) max_col = s;
    }
    return max_col;
}

template <ComplexScalar C>
[[nodiscard]] inline bool all_imag_nearly_zero(const C* data, usize n, RealOf<C> rtol) noexcept {
    using R = RealOf<C>;
    if (n == 0u) return true;
    if (data == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        if (keel::abs(data[i].imag()) > rtol * (R(1) + keel::abs(data[i].real()))) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool all_imag_nearly_zero_f64(const c64* data, usize n, f64 rtol = 1e-14) noexcept {
    return all_imag_nearly_zero<c64>(data, n, rtol);
}

[[nodiscard]] inline bool all_imag_nearly_zero_f32(const c32* data, usize n, f32 rtol = 1e-6f) noexcept {
    return all_imag_nearly_zero<c32>(data, n, rtol);
}

// ----------------------------------------------------------------------------
// Factor builders, condition estimator, rank query & triangular/cached solvers
// ----------------------------------------------------------------------------

template <LinalgScalar T>
[[nodiscard]] bool factor_permuted_triangular(
    const T* a,
    usize n,
    Array<usize>& row_perm,
    Array<usize>& col_perm,
    Array<T>& t_mat,
    Allocator* scratch_alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] f64 factor_rcond(
    const DecompFactors& f,
    f64 anorm,
    bool has_nan,
    Allocator* scratch_alloc = nullptr
);

[[nodiscard]] Result<f64> factor_rcond(const DecompFactors& f) noexcept;

[[nodiscard]] Result<usize> factor_rank(const DecompFactors& f) noexcept;
[[nodiscard]] Result<usize> factor_rank(const DecompFactors& f, f64 tol) noexcept;

template <LinalgScalar T>
[[nodiscard]] DecompStatus build_decomp_factors(
    const T* a,
    usize m,
    usize n,
    bool is_single,
    DecompKind kind,
    DecompTriFlag tri_flag,
    bool has_user_rank_tol,
    f64 user_rank_tol,
    DecompFactors& out,
    Allocator* scratch_alloc = nullptr
);

template <LinalgScalar T>
void solve_decomp_factors(
    const DecompFactors& f,
    bool conj_trans,
    const T* b,
    usize nrhs,
    T* x,
    Allocator* scratch_alloc = nullptr
);

extern template bool factor_permuted_triangular<f32>(const f32*, usize, Array<usize>&, Array<usize>&, Array<f32>&, Allocator*);
extern template bool factor_permuted_triangular<f64>(const f64*, usize, Array<usize>&, Array<usize>&, Array<f64>&, Allocator*);
extern template bool factor_permuted_triangular<c32>(const c32*, usize, Array<usize>&, Array<usize>&, Array<c32>&, Allocator*);
extern template bool factor_permuted_triangular<c64>(const c64*, usize, Array<usize>&, Array<usize>&, Array<c64>&, Allocator*);

extern template f64 factor_rcond<f32>(const DecompFactors&, f64, bool, Allocator*);
extern template f64 factor_rcond<f64>(const DecompFactors&, f64, bool, Allocator*);
extern template f64 factor_rcond<c32>(const DecompFactors&, f64, bool, Allocator*);
extern template f64 factor_rcond<c64>(const DecompFactors&, f64, bool, Allocator*);

extern template DecompStatus build_decomp_factors<f32>(const f32*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);
extern template DecompStatus build_decomp_factors<f64>(const f64*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);
extern template DecompStatus build_decomp_factors<c32>(const c32*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);
extern template DecompStatus build_decomp_factors<c64>(const c64*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);

extern template void solve_decomp_factors<f32>(const DecompFactors&, bool, const f32*, usize, f32*, Allocator*);
extern template void solve_decomp_factors<f64>(const DecompFactors&, bool, const f64*, usize, f64*, Allocator*);
extern template void solve_decomp_factors<c32>(const DecompFactors&, bool, const c32*, usize, c32*, Allocator*);
extern template void solve_decomp_factors<c64>(const DecompFactors&, bool, const c64*, usize, c64*, Allocator*);

} // namespace keel::linalg
