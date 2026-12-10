#pragma once

#include "keel/arena.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/string.h"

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
[[nodiscard]] inline Error expm(MatRef<ScalarOf<T>> a, MutMatRef<T> x_out, Allocator* alloc = nullptr) {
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
[[nodiscard]] inline Error expm(StridedMatRef<ScalarOf<T>> a, MutStridedMatRef<T> x_out, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n || !detail::is_valid_mut_strided_mat(x_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(x_out)) {
        if (!detail::expm(a.data(), n, x_out.data(), alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (!detail::expm(a_tmp.data(), n, x_tmp.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_col_major(x_tmp.data(), x_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MA, MatRef<MatScalarOf<MX>>>)) &&
             (!IsSame<RemoveCvRef<MX>, MutStridedMatRef<MatScalarOf<MX>>>)
[[nodiscard]] inline Error expm(MA a, MX x_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MX>;
    return expm<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(x_out), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sqrtm(MatRef<ScalarOf<T>> a, MutMatRef<T> x_out, Allocator* alloc = nullptr) {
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
[[nodiscard]] inline Error sqrtm(StridedMatRef<ScalarOf<T>> a, MutStridedMatRef<T> x_out, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n || !detail::is_valid_mut_strided_mat(x_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(x_out)) {
        if (!detail::sqrtm(a.data(), n, x_out.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (!detail::sqrtm(a_tmp.data(), n, x_tmp.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(x_tmp.data(), x_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MA, MatRef<MatScalarOf<MX>>>)) &&
             (!IsSame<RemoveCvRef<MX>, MutStridedMatRef<MatScalarOf<MX>>>)
[[nodiscard]] inline Error sqrtm(MA a, MX x_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MX>;
    return sqrtm<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(x_out), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error logm(MatRef<ScalarOf<T>> a, MutMatRef<T> x_out, Allocator* alloc = nullptr) {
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
[[nodiscard]] inline Error logm(StridedMatRef<ScalarOf<T>> a, MutStridedMatRef<T> x_out, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n || !detail::is_valid_mut_strided_mat(x_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(x_out)) {
        if (!detail::logm(a.data(), n, x_out.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (!detail::logm(a_tmp.data(), n, x_tmp.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(x_tmp.data(), x_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MA, MatRef<MatScalarOf<MX>>>)) &&
             (!IsSame<RemoveCvRef<MX>, MutStridedMatRef<MatScalarOf<MX>>>)
[[nodiscard]] inline Error logm(MA a, MX x_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MX>;
    return logm<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(x_out), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error funm(
    MatRef<ScalarOf<T>> a,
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

template <LinalgScalar T>
[[nodiscard]] inline Error funm(
    StridedMatRef<ScalarOf<T>> a,
    FunctionRef<ComplexOf<T>(ComplexOf<T>)> f,
    MutStridedMatRef<T> x_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || x_out.rows() != n || x_out.cols() != n || !detail::is_valid_mut_strided_mat(x_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(x_out)) {
        if (!detail::funm(a.data(), n, f, x_out.data(), alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (!detail::funm(a_tmp.data(), n, f, x_tmp.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_col_major(x_tmp.data(), x_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MA, MatRef<MatScalarOf<MX>>>)) &&
             (!IsSame<RemoveCvRef<MX>, MutStridedMatRef<MatScalarOf<MX>>>)
[[nodiscard]] inline Error funm(
    MA a,
    FunctionRef<ComplexOf<MatScalarOf<MX>>(ComplexOf<MatScalarOf<MX>>)> f,
    MX x_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MX>;
    return funm<T>(StridedMatRef<T>(a), f, MutStridedMatRef<T>(x_out), alloc);
}

/// Sylvester equation `A * X + X * B = C` (`A` is `m x m`, `B` is `n x n`, `C` and `X` are `m x n`).
template <LinalgScalar T>
[[nodiscard]] inline Error sylvester(
    MatRef<ScalarOf<T>> a,
    MatRef<ScalarOf<T>> b,
    MatRef<ScalarOf<T>> c,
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

template <LinalgScalar T>
[[nodiscard]] inline Error sylvester(
    StridedMatRef<ScalarOf<T>> a,
    StridedMatRef<ScalarOf<T>> b,
    StridedMatRef<ScalarOf<T>> c,
    MutStridedMatRef<T> x_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = b.rows();
    if (a.cols() != m || b.cols() != n || c.rows() != m || c.cols() != n || x_out.rows() != m || x_out.cols() != n ||
        !detail::is_valid_mut_strided_mat(x_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b) &&
        detail::is_contiguous_col_major(c) && detail::is_contiguous_col_major(x_out)) {
        if (!detail::sylvester(a.data(), m, b.data(), n, c.data(), x_out.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> c_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, m, m, a_tmp) || !detail::try_scratch_mat(scratch, n, n, b_tmp) ||
        !detail::try_scratch_mat(scratch, m, n, c_tmp) || !detail::try_scratch_mat(scratch, m, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    detail::pack_col_major(c, c_tmp.data());
    if (!detail::sylvester(a_tmp.data(), m, b_tmp.data(), n, c_tmp.data(), x_tmp.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(x_tmp.data(), x_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMatView MC, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MX>> && IsSame<MatScalarOf<MB>, MatScalarOf<MX>> &&
             IsSame<MatScalarOf<MC>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MA, MatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MX>>> &&
                detail::ConvertibleTo<MC, MatRef<MatScalarOf<MX>>>)) &&
             (!IsSame<RemoveCvRef<MX>, MutStridedMatRef<MatScalarOf<MX>>>)
[[nodiscard]] inline Error sylvester(MA a, MB b, MC c, MX x_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MX>;
    return sylvester<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), StridedMatRef<T>(c), MutStridedMatRef<T>(x_out), alloc
    );
}

/// Krylov action of matrix exponential `out = exp(t * A) * v`.
template <LinalgScalar T>
[[nodiscard]] inline Error expmv(
    MatRef<ScalarOf<T>> a,
    ArrayRef<ScalarOf<T>> v,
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

template <LinalgScalar T>
[[nodiscard]] inline Error expmv(
    StridedMatRef<ScalarOf<T>> a,
    StridedVecRef<ScalarOf<T>> v,
    RealOf<T> t,
    MutStridedVecRef<T> out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || v.size() != n || out.size() != n || !detail::is_valid_mut_strided_vec(out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_vec(v) && detail::is_contiguous_vec(out)) {
        if (!detail::expmv(t, a.data(), n, v.data(), out.data(), alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> v_tmp;
    MutArrayRef<T> out_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_slice(scratch, n, v_tmp) ||
        !detail::try_scratch_slice(scratch, n, out_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_vec(v, v_tmp.data());
    if (!detail::expmv(t, a_tmp.data(), n, v_tmp.data(), out_tmp.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_vec(out_tmp.data(), out);
    return Error::ok();
}

template <AnyMatView MA, AnyVecView VV, AnyMutVecView VOUT>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VOUT>> && IsSame<VecScalarOf<VV>, VecScalarOf<VOUT>> &&
             (!(IsSame<RemoveCvRef<VOUT>, MutArrayRef<VecScalarOf<VOUT>>> &&
                detail::ConvertibleTo<MA, MatRef<VecScalarOf<VOUT>>> &&
                detail::ConvertibleTo<VV, ArrayRef<VecScalarOf<VOUT>>>)) &&
             (!IsSame<RemoveCvRef<VOUT>, MutStridedVecRef<VecScalarOf<VOUT>>>)
[[nodiscard]] inline Error expmv(
    MA a,
    VV v,
    RealOf<VecScalarOf<VOUT>> t,
    VOUT out,
    Allocator* alloc = nullptr
) {
    using T = VecScalarOf<VOUT>;
    return expmv<T>(StridedMatRef<T>(a), StridedVecRef<T>(v), t, MutStridedVecRef<T>(out), alloc);
}

// ============================================================================
// High-Level Matrix Utilities (Predicates, Spectrum Cleaning, SVD/LU/Kron)
// ============================================================================

[[nodiscard]] bool is_symmetric_approx(MatRef<f64> a, f64 tol = 1e-10) noexcept;
[[nodiscard]] bool is_hermitian_approx(MatRef<c64> a, f64 tol = 1e-10) noexcept;

/// Phase-align and strip roundoff imaginary parts from real-spectrum eigenpairs `(v, d)`.
[[nodiscard]] bool clean_real_spectrum(
    MutMatRef<c64> v,
    MutMatRef<c64> d,
    f64 imag_tol,
    bool allow_non_finite = false
) noexcept;

/// Extract `n` eigenvalues from a real quasi-triangular Schur factor `t` (`n x n`).
/// Returns `true` if any conjugate pair has a nonzero imaginary part.
[[nodiscard]] bool schur_quasi_tri_eigvals(MatRef<f64> t, MutArrayRef<c64> evals, f64 sub_tol = 0.0) noexcept;

/// Moore-Penrose pseudoinverse reconstructed from full SVD `A = U * diag(sigma) * V^H` via BLAS GEMM.
[[nodiscard]] Error pinv_from_svd(
    MatRef<f64> u,
    ArrayRef<f64> sigma,
    MatRef<f64> v,
    f64 cutoff,
    MutMatRef<f64> out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error pinv_from_svd(
    MatRef<c64> u,
    ArrayRef<f64> sigma,
    MatRef<c64> v,
    f64 cutoff,
    MutMatRef<c64> out,
    Allocator* alloc = nullptr
);

/// Eigenvalue condition numbers `s[i] = ||v_i||_2 * ||w_i||_2 / |w_i^T * v_i|` from right eigenvectors `v`.
[[nodiscard]] Error condeig_from_eig(MatRef<f64> v, MutArrayRef<f64> s_out, Allocator* alloc = nullptr);
[[nodiscard]] Error condeig_from_eig(MatRef<c64> v, MutArrayRef<f64> s_out, Allocator* alloc = nullptr);

/// 2-D Kronecker tensor product `out = kron(a, b)` (`(rA*rB) x (cA*cB)`, column-major).
[[nodiscard]] Error kron_2d(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error kron_2d(MatRef<c64> a, MatRef<c64> b, MutMatRef<c64> out) noexcept;

/// Unpack in-place LU factors `(lu, piv)` into explicit `(L, U, P)` matrices (`m x k`, `k x n`, `m x m`).
[[nodiscard]] Error lu_unpack(
    MatRef<f64> lu,
    ArrayRef<i32> piv,
    MutMatRef<f64> l_out,
    MutMatRef<f64> u_out,
    MutMatRef<f64> p_out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error lu_unpack(
    MatRef<c64> lu,
    ArrayRef<i32> piv,
    MutMatRef<c64> l_out,
    MutMatRef<c64> u_out,
    MutMatRef<f64> p_out,
    Allocator* alloc = nullptr
);

// ============================================================================
// Matrix Structure Predicates, Norms & Decomposition Utilities
// ============================================================================

[[nodiscard]] bool is_banded(MatRef<f64> a, i64 lower, i64 upper) noexcept;
[[nodiscard]] bool is_banded(MatRef<c64> a, i64 lower, i64 upper) noexcept;
[[nodiscard]] bool is_symmetric_exact(MatRef<f64> a, bool skew = false) noexcept;
[[nodiscard]] bool is_symmetric_exact(MatRef<c64> a, bool skew = false) noexcept;
[[nodiscard]] bool is_hermitian_exact(MatRef<c64> a, bool skew = false) noexcept;
[[nodiscard]] bool has_real_diagonal(MatRef<c64> a, f64 imag_tol = 0.0) noexcept;
[[nodiscard]] Pair<i64, i64> matrix_bandwidth(MatRef<f64> a) noexcept;
[[nodiscard]] Pair<i64, i64> matrix_bandwidth(MatRef<c64> a) noexcept;

[[nodiscard]] f64 vector_p_norm(ArrayRef<f64> x, f64 p) noexcept;
[[nodiscard]] f64 vector_p_norm(ArrayRef<c64> x, f64 p) noexcept;
[[nodiscard]] f64 matrix_norm_1(MatRef<f64> a) noexcept;
[[nodiscard]] f64 matrix_norm_1(MatRef<c64> a) noexcept;
[[nodiscard]] f64 matrix_norm_inf(MatRef<f64> a) noexcept;
[[nodiscard]] f64 matrix_norm_inf(MatRef<c64> a) noexcept;
[[nodiscard]] f64 matrix_norm_fro(MatRef<f64> a) noexcept;
[[nodiscard]] f64 matrix_norm_fro(MatRef<c64> a) noexcept;
void vecnorm_2d(MatRef<f64> a, f64 p, usize axis, MutArrayRef<f64> out) noexcept;
void vecnorm_2d(MatRef<c64> a, f64 p, usize axis, MutArrayRef<f64> out) noexcept;

enum class EigenClusterDomain : u8 {
    LeftHalfPlane = 0,
    RightHalfPlane,
    UnitDiskInterior,
    UnitDiskExterior
};

[[nodiscard]] bool parse_eigen_cluster_domain(StringRef domain, EigenClusterDomain& out) noexcept;
void ordschur_domain_mask(MatRef<c64> t, EigenClusterDomain domain, MutArrayRef<u8> select_out) noexcept;
void ordqz_domain_mask(MatRef<c64> aa, MatRef<c64> bb, EigenClusterDomain domain, MutArrayRef<u8> select_out) noexcept;

void ldl_lower_to_upper(MatRef<f64> l_lower, MutMatRef<f64> u_out) noexcept;
void ldl_lower_to_upper(MatRef<c64> l_lower, MutMatRef<c64> u_out) noexcept;

[[nodiscard]] f64 extract_sv_diag(MatRef<f64> s_mat, MutArrayRef<f64> sigma_out) noexcept;
[[nodiscard]] f64 extract_sv_diag(MatRef<c64> s_mat, MutArrayRef<f64> sigma_out) noexcept;
[[nodiscard]] usize count_sv_above(MatRef<f64> s_mat, f64 cutoff) noexcept;
[[nodiscard]] f64 clamped_min_sv(ArrayRef<f64> sigma) noexcept;

// ============================================================================
// High-Level Eigen, Cross/Dot, Matrix Property & Batched Page Kernels
// ============================================================================

[[nodiscard]] bool sym_matfun_reconstruct(
    MatRef<f64> v,
    MatRef<f64> d_mat,
    FunctionRef<f64(f64)> fn,
    MutMatRef<f64> out,
    f64& bad_eig_out,
    Allocator* alloc = nullptr
);
[[nodiscard]] bool try_sqrtm_2x2_real(MatRef<f64> a, MutMatRef<f64> out) noexcept;
[[nodiscard]] bool is_all_finite(ArrayRef<f64> a) noexcept;
[[nodiscard]] bool is_all_finite(ArrayRef<c64> a) noexcept;

[[nodiscard]] f64 matrix_trace(MatRef<f64> a) noexcept;
[[nodiscard]] c64 matrix_trace(MatRef<c64> a) noexcept;
[[nodiscard]] f64 det_from_lu(MatRef<f64> lu, ArrayRef<i32> piv) noexcept;
[[nodiscard]] c64 det_from_lu(MatRef<c64> lu, ArrayRef<i32> piv) noexcept;
[[nodiscard]] usize count_above(ArrayRef<f64> vals, f64 cutoff) noexcept;

void conj_transpose_square(MatRef<f64> a, MutMatRef<f64> out) noexcept;
void conj_transpose_square(MatRef<c64> a, MutMatRef<c64> out) noexcept;
[[nodiscard]] usize cholesky_upper_checked(MatRef<f64> a, MutMatRef<f64> r_out) noexcept;
[[nodiscard]] usize cholesky_upper_checked(MatRef<c64> a, MutMatRef<c64> r_out) noexcept;

void cross_2d(MatRef<f64> a, MatRef<f64> b, usize axis, MutMatRef<f64> out) noexcept;
void cross_2d(MatRef<c64> a, MatRef<c64> b, usize axis, MutMatRef<c64> out) noexcept;
void cross_2d_saturating(MatRef<f64> a, MatRef<f64> b, usize axis, f64 lo, f64 hi, MutMatRef<f64> out) noexcept;
void dot_2d(MatRef<f64> a, MatRef<f64> b, usize axis, MutArrayRef<f64> out) noexcept;
void dot_2d(MatRef<c64> a, MatRef<c64> b, usize axis, MutArrayRef<c64> out) noexcept;

[[nodiscard]] bool sylvester_diag_divide(MatRef<f64> da, MatRef<f64> db, MutMatRef<f64> y) noexcept;
void polyeig_build_companion(
    ArrayRef<f64> packed_coeffs,
    usize n,
    usize degree,
    MatRef<f64> ak_inv,
    MutMatRef<f64> companion_out
) noexcept;
void polyeig_build_companion(
    ArrayRef<c64> packed_coeffs,
    usize n,
    usize degree,
    MatRef<c64> ak_inv,
    MutMatRef<c64> companion_out
) noexcept;
void polyeig_extract_ve(MatRef<f64> v_big, MatRef<f64> d_big, usize n, MutMatRef<f64> v_out, MutArrayRef<f64> e_out) noexcept;
void polyeig_extract_ve(MatRef<c64> v_big, MatRef<c64> d_big, usize n, MutMatRef<c64> v_out, MutArrayRef<c64> e_out) noexcept;

void sort_hermitian_schur_eigenpairs(
    MatRef<c64> uc,
    MatRef<c64> tc,
    MutMatRef<c64> v_out,
    MutMatRef<f64> d_out,
    Allocator* alloc = nullptr
);
void match_and_normalize_left_eigvecs(
    MatRef<f64> vl,
    ArrayRef<f64> d_right,
    ArrayRef<f64> d_left,
    MutMatRef<f64> w_out,
    Allocator* alloc = nullptr
);

enum class EigsSigmaMode : u8 {
    LargestAbs = 0,
    SmallestAbs,
    LargestReal,
    SmallestReal,
    BothEndsReal,
    Shift
};

[[nodiscard]] bool parse_eigs_sigma_mode(StringRef s, EigsSigmaMode& out) noexcept;
void select_eigs_values(
    ArrayRef<c64> evals,
    usize k,
    EigsSigmaMode mode,
    c64 shift,
    MutArrayRef<c64> out,
    Allocator* alloc = nullptr
);
void select_eigs_pairs(
    MatRef<c64> v,
    ArrayRef<c64> d_diag,
    usize k,
    EigsSigmaMode mode,
    c64 shift,
    MutMatRef<c64> vk_out,
    MutMatRef<c64> dk_out,
    Allocator* alloc = nullptr
);

[[nodiscard]] bool batch_inv(
    ArrayRef<f64> a_pages,
    usize n,
    usize page_begin,
    usize page_end,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_eig_values(
    ArrayRef<f64> a_pages,
    usize n,
    usize pages,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_eig_vd(
    ArrayRef<f64> a_pages,
    usize n,
    usize pages,
    MutArrayRef<f64> v_pages,
    MutArrayRef<f64> d_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_svd_values(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    MutArrayRef<f64> s_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_svd_full(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    MutArrayRef<f64> u_pages,
    MutArrayRef<f64> s_pages,
    MutArrayRef<f64> v_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_pinv(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 tol,
    bool want_single,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_pagenorm(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 p,
    bool is_fro,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_pagenorm(
    ArrayRef<c64> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 p,
    bool is_fro,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_mldivide(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<f64> b_pages,
    usize nrhs,
    usize pages_b,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_mldivide(
    ArrayRef<c64> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<c64> b_pages,
    usize nrhs,
    usize pages_b,
    MutArrayRef<c64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_mrdivide(
    ArrayRef<f64> a_pages,
    usize ma,
    usize na,
    usize pages_a,
    ArrayRef<f64> b_pages,
    usize mb,
    usize pages_b,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_mrdivide(
    ArrayRef<c64> a_pages,
    usize ma,
    usize na,
    usize pages_a,
    ArrayRef<c64> b_pages,
    usize mb,
    usize pages_b,
    MutArrayRef<c64> out_pages,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error batch_lsqminnorm(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<f64> b_pages,
    usize nrhs,
    usize pages_b,
    bool have_tol,
    f64 tol_user,
    bool want_single,
    MutArrayRef<f64> out_pages,
    Allocator* alloc = nullptr
);

/// General fractional or complex matrix power `out = a^exp_c` for square matrix `a`.
[[nodiscard]] Error matpow_general(
    MatRef<c64> a,
    c64 exp_c,
    bool real_operands,
    MutMatRef<c64> out,
    bool& out_is_real,
    Allocator* alloc = nullptr
);

/// Build the `n x (n - r)` rational nullspace basis `z_out` from RREF matrix `r_mat` (`rm x n`)
/// and 0-based pivot column indices `piv_cols` (`r` elements).
[[nodiscard]] Error null_rational_from_rref(
    MatRef<f64> r_mat,
    ArrayRef<usize> piv_cols,
    MutMatRef<f64> z_out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error null_rational_from_rref(
    MatRef<c64> r_mat,
    ArrayRef<usize> piv_cols,
    MutMatRef<c64> z_out,
    Allocator* alloc = nullptr
);

/// Angle (in radians, `[0, pi/2]`) between subspaces spanned by orthonormal bases `qa` (`m x na`) and `qb` (`m x nb`).
[[nodiscard]] Result<f64> subspace_angle(
    MatRef<f64> qa,
    MatRef<f64> qb,
    Allocator* alloc = nullptr
);
[[nodiscard]] Result<f64> subspace_angle(
    MatRef<c64> qa,
    MatRef<c64> qb,
    Allocator* alloc = nullptr
);

/// Compute 2x2 real Givens rotation `g_out` (column-major `2x2`) and optional `y_out = g_out * x` (`2x1`) for `[x0, x1]`.
[[nodiscard]] Error planerot(
    ArrayRef<f64> x,
    MutMatRef<f64> g_out,
    MutArrayRef<f64> y_out = {}
) noexcept;

/// Relative 1-norm residual `||a - x^2||_1 / max(||a||_1, eps)` for square `a` and `x`.
[[nodiscard]] Result<f64> sqrtm_rel_residual_1(
    MatRef<f64> a,
    MatRef<f64> x,
    Allocator* alloc = nullptr
);
[[nodiscard]] Result<f64> sqrtm_rel_residual_1(
    MatRef<c64> a,
    MatRef<c64> x,
    Allocator* alloc = nullptr
);

/// 1-norm reciprocal condition number estimator (`1 / cond_1(a)` in `(0, inf]`, `0` on singular, `inf` on `0x0`).
[[nodiscard]] Result<f64> rcond_1(
    MatRef<f64> a,
    Allocator* alloc = nullptr
);
[[nodiscard]] Result<f64> rcond_1(
    MatRef<c64> a,
    Allocator* alloc = nullptr
);

/// 1-norm condition number estimator returning `cond_est` and optionally the unit-1-norm near-null vector `v_out`.
[[nodiscard]] Result<f64> condest_1(
    MatRef<f64> a,
    MutArrayRef<f64> v_out = {},
    Allocator* alloc = nullptr
);
[[nodiscard]] Result<f64> condest_1(
    MatRef<c64> a,
    MutArrayRef<c64> v_out = {},
    Allocator* alloc = nullptr
);

/// Integer matrix power `out = a^exp` (`exp == 0` -> identity, `exp > 0` -> binary exponentiation, `exp < 0` -> inverse power).
[[nodiscard]] Error matpow_int(
    MatRef<f64> a,
    i64 exp,
    MutMatRef<f64> out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error matpow_int(
    MatRef<c64> a,
    i64 exp,
    MutMatRef<c64> out,
    Allocator* alloc = nullptr
);

/// Scalar-to-matrix power `out = a^b = expm(ln(a) * b)` (`a > 0` for real `f64` overload; general complex for `c64`).
[[nodiscard]] Error scalar_matpow(
    f64 a,
    MatRef<f64> b,
    MutMatRef<f64> out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error scalar_matpow(
    c64 a,
    MatRef<c64> b,
    MutMatRef<c64> out,
    Allocator* alloc = nullptr
);

} // namespace keel::linalg
