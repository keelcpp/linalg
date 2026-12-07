#pragma once

#include "keel/arena.h"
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

} // namespace keel::linalg
