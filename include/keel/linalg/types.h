#pragma once

#include "keel/arena.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/md_ref.h"
#include "keel/optional.h"
#include "keel/static_array.h"

namespace keel::linalg {

// ============================================================================
// Matrix Layout, Operation Descriptors, Scalar Traits & Thread Control
// ============================================================================

enum class MatrixLayout : u8 {
    ColMajor = 0,
    RowMajor = 1,
};

enum class MatrixSide : u8 {
    Left = 0,
    Right = 1,
};

enum class MatrixUplo : u8 {
    Upper = 0,
    Lower = 1,
};

enum class MatrixTranspose : u8 {
    NoTrans = 0,
    Trans = 1,
    ConjTrans = 2,
};

enum class MatrixDiag : u8 {
    NonUnit = 0,
    Unit = 1,
};

enum class SvdJob : u8 {
    All = 0,
    Thin = 1,
    None = 2,
};

enum class EigJob : u8 {
    NoVec = 0,
    Vec = 1,
};

enum class EigRange : u8 {
    All = 0,
    Value = 1,
    Index = 2,
};

enum class GenEigType : u8 {
    Type1 = 1, // A * x = lambda * B * x
    Type2 = 2, // A * B * x = lambda * x
    Type3 = 3, // B * A * x = lambda * x
};

enum class MatrixNorm : u8 {
    One = 0,
    Inf = 1,
    Frobenius = 2,
    MaxAbs = 3,
};

template <typename T>
struct ScalarTraits;

template <>
struct ScalarTraits<f32> {
    using ValueType = f32;
    using RealType = f32;
    using ComplexType = c32;
    static constexpr bool kIsComplex = false;
};

template <>
struct ScalarTraits<f64> {
    using ValueType = f64;
    using RealType = f64;
    using ComplexType = c64;
    static constexpr bool kIsComplex = false;
};

template <>
struct ScalarTraits<c32> {
    using ValueType = c32;
    using RealType = f32;
    using ComplexType = c32;
    static constexpr bool kIsComplex = true;
};

template <>
struct ScalarTraits<c64> {
    using ValueType = c64;
    using RealType = f64;
    using ComplexType = c64;
    static constexpr bool kIsComplex = true;
};

template <typename T>
concept LinalgScalar = IsSame<T, f32> || IsSame<T, f64> || IsSame<T, c32> || IsSame<T, c64>;

template <typename T>
concept RealScalar = IsSame<T, f32> || IsSame<T, f64>;

template <typename T>
concept ComplexScalar = IsSame<T, c32> || IsSame<T, c64>;

template <LinalgScalar T>
using ScalarOf = typename ScalarTraits<T>::ValueType;

template <LinalgScalar T>
using RealOf = typename ScalarTraits<T>::RealType;

template <LinalgScalar T>
using ComplexOf = typename ScalarTraits<T>::ComplexType;

namespace detail {

using ::keel::detail::ConvertibleTo;
using ::keel::detail::kIsStridedMdRef;

/// Returns `true` when a 2D strided view is contiguous column-major in memory (`stride(0) == 1`, `stride(1) == rows`).
template <typename T>
[[nodiscard]] constexpr bool is_contiguous_col_major(StridedMatRef<T> m) noexcept {
    if (m.empty()) return true;
    const usize r = m.rows();
    const usize c = m.cols();
    if (r > 1 && m.stride(0) != 1) return false;
    if (c > 1 && m.stride(1) != r) return false;
    return true;
}

template <typename T>
[[nodiscard]] constexpr bool is_contiguous_col_major(MutStridedMatRef<T> m) noexcept {
    return is_contiguous_col_major<T>(StridedMatRef<T>(m));
}

/// Rejects degenerate self-aliasing strides on mutable 2D strided outputs.
template <typename T>
[[nodiscard]] constexpr bool is_valid_mut_strided_mat(MutStridedMatRef<T> m) noexcept {
    if (m.empty()) return true;
    const usize r = m.rows();
    const usize c = m.cols();
    if (r > 1 && m.stride(0) == 0) return false;
    if (c > 1 && m.stride(1) == 0) return false;
    if (r > 1 && c > 1 && m.stride(0) == m.stride(1)) return false;
    return true;
}

template <typename T>
constexpr void pack_col_major(StridedMatRef<T> src, T* dst) noexcept {
    const usize m = src.rows();
    const usize n = src.cols();
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            dst[i + j * m] = src(i, j);
        }
    }
}

template <typename T>
constexpr void unpack_col_major(const T* src, MutStridedMatRef<T> dst) noexcept {
    const usize m = dst.rows();
    const usize n = dst.cols();
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            dst(i, j) = src[i + j * m];
        }
    }
}

template <typename T>
[[nodiscard]] constexpr bool is_contiguous_vec(StridedVecRef<T> v) noexcept {
    return v.size() <= 1 || v.stride(0) == 1;
}

template <typename T>
[[nodiscard]] constexpr bool is_contiguous_vec(MutStridedVecRef<T> v) noexcept {
    return v.size() <= 1 || v.stride(0) == 1;
}

template <typename T>
[[nodiscard]] constexpr bool is_valid_mut_strided_vec(MutStridedVecRef<T> v) noexcept {
    return v.size() <= 1 || v.stride(0) != 0;
}

template <typename T>
constexpr void pack_vec(StridedVecRef<T> src, T* dst) noexcept {
    const usize n = src.size();
    for (usize i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

template <typename T>
constexpr void unpack_vec(const T* src, MutStridedVecRef<T> dst) noexcept {
    const usize n = dst.size();
    for (usize i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

template <typename T>
[[nodiscard]] inline bool try_scratch_slice(const ArenaTemp& scratch, usize count, MutArrayRef<T>& out) noexcept {
    if (count == 0) {
        out = MutArrayRef<T>{};
        return true;
    }
    T* ptr = scratch.arena().try_alloc_array<T>(count);
    if (ptr == nullptr) return false;
    out = MutArrayRef<T>(ptr, count);
    return true;
}

template <typename T>
[[nodiscard]] inline bool try_scratch_mat(
    const ArenaTemp& scratch,
    usize rows,
    usize cols,
    MutArrayRef<T>& out
) noexcept {
    if (rows == 0 || cols == 0) {
        out = MutArrayRef<T>{};
        return true;
    }
    if (rows > Limits<usize>::kMax / cols) return false;
    return try_scratch_slice<T>(scratch, rows * cols, out);
}

/// Validates whether a 2D strided view has unit row stride (`stride(0) == 1` when `rows > 1`)
/// and column stride `lda >= max(1, rows)` suitable for column-major BLAS/LAPACK kernels.
template <typename T>
[[nodiscard]] constexpr bool extract_col_major_lda(StridedMatRef<T> m, usize& out_lda) noexcept {
    if (m.empty()) {
        out_lda = 1;
        return true;
    }
    const usize r = m.rows();
    const usize c = m.cols();
    if (r > 1 && m.stride(0) != 1) {
        return false;
    }
    if (c > 1) {
        if (m.stride(1) < r) return false;
        out_lda = m.stride(1);
    } else {
        out_lda = (r > 0) ? r : 1;
    }
    return true;
}

template <typename T>
[[nodiscard]] constexpr bool extract_col_major_lda(MutStridedMatRef<T> m, usize& out_lda) noexcept {
    return extract_col_major_lda<T>(StridedMatRef<T>(m), out_lda);
}

/// Validates whether a 2D strided view is either column-major (`stride(0) == 1, lda = stride(1) >= rows`)
/// or row-major (`stride(1) == 1, lda = stride(0) >= cols`) for BLAS-2 / BLAS-3 kernels.
template <typename T>
[[nodiscard]] constexpr bool extract_blas_layout(
    StridedMatRef<T> m,
    MatrixLayout& out_layout,
    usize& out_lda
) noexcept {
    if (extract_col_major_lda(m, out_lda)) {
        out_layout = MatrixLayout::ColMajor;
        return true;
    }
    const usize r = m.rows();
    const usize c = m.cols();
    if (c > 1 && m.stride(1) != 1) {
        return false;
    }
    if (r > 1) {
        if (m.stride(0) < c) return false;
        out_lda = m.stride(0);
    } else {
        out_lda = (c > 0) ? c : 1;
    }
    out_layout = MatrixLayout::RowMajor;
    return true;
}

template <typename T>
[[nodiscard]] constexpr bool extract_blas_layout(
    MutStridedMatRef<T> m,
    MatrixLayout& out_layout,
    usize& out_lda
) noexcept {
    return extract_blas_layout<T>(StridedMatRef<T>(m), out_layout, out_lda);
}

/// Attempts to interpret `m` in the requested `target_layout`, returning `false` if strides are incompatible.
template <typename T>
[[nodiscard]] constexpr bool extract_specific_layout(
    StridedMatRef<T> m,
    MatrixLayout target_layout,
    usize& out_lda
) noexcept {
    if (target_layout == MatrixLayout::ColMajor) {
        return extract_col_major_lda(m, out_lda);
    }
    if (m.empty()) {
        out_lda = 1;
        return true;
    }
    const usize r = m.rows();
    const usize c = m.cols();
    if (c > 1 && m.stride(1) != 1) return false;
    if (r > 1) {
        if (m.stride(0) < c) return false;
        out_lda = m.stride(0);
    } else {
        out_lda = (c > 0) ? c : 1;
    }
    return true;
}

template <typename T>
[[nodiscard]] constexpr bool extract_specific_layout(
    MutStridedMatRef<T> m,
    MatrixLayout target_layout,
    usize& out_lda
) noexcept {
    return extract_specific_layout<T>(StridedMatRef<T>(m), target_layout, out_lda);
}

template <typename V>
struct MatViewTraits {
    static constexpr bool kIsMatView = false;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T, IsMdLayout Layout>
struct MatViewTraits<MdRef<T, 2, Layout>> {
    using Scalar = T;
    static constexpr bool kIsMatView = true;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T, IsMdLayout Layout>
struct MatViewTraits<MutMdRef<T, 2, Layout>> {
    using Scalar = T;
    static constexpr bool kIsMatView = true;
    static constexpr bool kIsMutable = true;
};

template <LinalgScalar T>
struct MatViewTraits<StridedMdRef<T, 2>> {
    using Scalar = T;
    static constexpr bool kIsMatView = true;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T>
struct MatViewTraits<MutStridedMdRef<T, 2>> {
    using Scalar = T;
    static constexpr bool kIsMatView = true;
    static constexpr bool kIsMutable = true;
};

template <typename V>
struct VecViewTraits {
    static constexpr bool kIsVecView = false;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T>
struct VecViewTraits<ArrayRef<T>> {
    using Scalar = T;
    static constexpr bool kIsVecView = true;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T>
struct VecViewTraits<MutArrayRef<T>> {
    using Scalar = T;
    static constexpr bool kIsVecView = true;
    static constexpr bool kIsMutable = true;
};

template <LinalgScalar T, IsMdLayout Layout>
struct VecViewTraits<MdRef<T, 1, Layout>> {
    using Scalar = T;
    static constexpr bool kIsVecView = true;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T, IsMdLayout Layout>
struct VecViewTraits<MutMdRef<T, 1, Layout>> {
    using Scalar = T;
    static constexpr bool kIsVecView = true;
    static constexpr bool kIsMutable = true;
};

template <LinalgScalar T>
struct VecViewTraits<StridedMdRef<T, 1>> {
    using Scalar = T;
    static constexpr bool kIsVecView = true;
    static constexpr bool kIsMutable = false;
};

template <LinalgScalar T>
struct VecViewTraits<MutStridedMdRef<T, 1>> {
    using Scalar = T;
    static constexpr bool kIsVecView = true;
    static constexpr bool kIsMutable = true;
};

} // namespace detail

template <typename V>
concept AnyMatView = detail::MatViewTraits<RemoveCvRef<V>>::kIsMatView;

template <typename V>
concept AnyMutMatView = detail::MatViewTraits<RemoveCvRef<V>>::kIsMutable;

template <typename V>
using MatScalarOf = typename detail::MatViewTraits<RemoveCvRef<V>>::Scalar;

template <typename V>
concept AnyVecView = detail::VecViewTraits<RemoveCvRef<V>>::kIsVecView;

template <typename V>
concept AnyMutVecView = detail::VecViewTraits<RemoveCvRef<V>>::kIsMutable;

template <typename V>
using VecScalarOf = typename detail::VecViewTraits<RemoveCvRef<V>>::Scalar;

/// Summary returned by `lsqnonneg`.
struct NnlsStats {
    f64 resnorm = 0.0;
    usize iterations = 0;
    bool converged = false;
};

/// 0-based equilibration diagnostics returned by `equilibrate`.
template <RealScalar R>
struct EquilibrateInfo {
    R row_cond = R{0};
    R col_cond = R{0};
    R max_abs = R{0};
    Optional<usize> zero_row{};
    Optional<usize> zero_col{};
};

/// 0-based active submatrix bounds `[low, high]` returned by `balance_matrix`.
struct BalanceBounds {
    usize low = 0;
    usize high = 0;
};

/// Givens plane rotation returned by `rotg(a, b)`: `[c s; -conj(s) c] * [a; b] = [r; 0]`.
template <LinalgScalar T>
struct GivensRotation {
    RealOf<T> c = RealOf<T>{1};
    T s{};
    T r{};
};

/// Modified Givens rotation returned by `rotmg(d1, d2, x1, y1)`.
template <RealScalar R>
struct ModifiedGivens {
    R d1 = R{0};
    R d2 = R{0};
    R x1 = R{0};
    StaticArray<R, 5> param{};
};

/// Householder reflector returned by `householder_gen(alpha, x)`.
template <LinalgScalar T>
struct HouseholderReflector {
    T beta{};
    T tau{};
};

/// Configure maximum worker threads used by `keel::linalg` kernels (`0` selects physical CPU cores automatically, `1` runs single-threaded).
void set_num_threads(u32 num_threads) noexcept;

/// Returns effective worker thread count configured for `keel::linalg`.
[[nodiscard]] u32 get_num_threads() noexcept;

/// Diagnostic: number of worker threads used in the most recent `gemm` call.
[[nodiscard]] usize last_gemm_threads_used() noexcept;

} // namespace keel::linalg
