#pragma once

#include "keel/complex.h"
#include "keel/core.h"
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
using RealOf = typename ScalarTraits<T>::RealType;

template <LinalgScalar T>
using ComplexOf = typename ScalarTraits<T>::ComplexType;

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
