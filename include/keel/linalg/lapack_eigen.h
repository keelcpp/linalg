#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level Balancing, Symmetric/Hermitian & General Eigenvalue Problems,
// Hessenberg, Schur, and Generalized Schur (QZ) across f32/f64/c32/c64
// ============================================================================

#define KEEL_LINALG_DECLARE_EIGEN_COMMON_BLAS_API(T, R)                                                                \
    void balance_matrix(T* B, usize n, bool permute, R* scale, usize* perm = nullptr, usize* low_out = nullptr,        \
                        usize* high_out = nullptr) noexcept;                                                           \
                                                                                                                       \
    void tridiag_factor(MatrixUplo uplo, usize n, T* A, usize lda, R* d, R* e, T* tau, Allocator* alloc = nullptr);    \
    [[nodiscard]] bool eig_herm(EigJob job, MatrixUplo uplo, usize n, T* A, usize lda, R* D,                           \
                                Allocator* alloc = nullptr);                                                           \
    void eig_herm(const T* A, usize n, T* V, R* D, Allocator* alloc = nullptr);                                        \
    [[nodiscard]] bool eig_herm_select(EigJob job, EigRange range, MatrixUplo uplo, usize n, const T* A, usize lda,    \
                                       R vl, R vu, usize il, usize iu, R abstol, usize* m_out, R* D, T* V, usize ldv,  \
                                       Allocator* alloc = nullptr);                                                    \
    [[nodiscard]] bool eig_herm_generalized(GenEigType itype, EigJob job, MatrixUplo uplo, usize n, T* A, usize lda,   \
                                            T* B, usize ldb, R* D, Allocator* alloc = nullptr);                        \
                                                                                                                       \
    void hess_factor(usize n, usize ilo, usize ihi, T* A, usize lda, T* tau, Allocator* alloc = nullptr);              \
    void hess_generate(usize n, usize ilo, usize ihi, T* A, usize lda, const T* tau, Allocator* alloc = nullptr);      \
    void hess_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize ilo, usize ihi, const T* A,     \
                       usize lda, const T* tau, T* C, usize ldc, Allocator* alloc = nullptr);                          \
    void hess_reduce(T* H, usize n, T* P, Allocator* alloc = nullptr);

KEEL_LINALG_DECLARE_EIGEN_COMMON_BLAS_API(f32, f32)
KEEL_LINALG_DECLARE_EIGEN_COMMON_BLAS_API(f64, f64)
KEEL_LINALG_DECLARE_EIGEN_COMMON_BLAS_API(c32, f32)
KEEL_LINALG_DECLARE_EIGEN_COMMON_BLAS_API(c64, f64)

#undef KEEL_LINALG_DECLARE_EIGEN_COMMON_BLAS_API

#define KEEL_LINALG_DECLARE_EIGEN_REAL_BLAS_API(R, C)                                                                  \
    [[nodiscard]] bool tridiag_eig(EigJob job, usize n, R* d, R* e, R* Z, usize ldz, Allocator* alloc = nullptr);      \
    [[nodiscard]] bool eig_sym(EigJob job, MatrixUplo uplo, usize n, R* A, usize lda, R* D,                            \
                               Allocator* alloc = nullptr);                                                            \
    void eig_sym(const R* A, usize n, R* V, R* D, Allocator* alloc = nullptr);                                         \
    [[nodiscard]] bool eig_sym_select(EigJob job, EigRange range, MatrixUplo uplo, usize n, const R* A, usize lda,     \
                                      R vl, R vu, usize il, usize iu, R abstol, usize* m_out, R* D, R* V, usize ldv,   \
                                      Allocator* alloc = nullptr);                                                     \
    [[nodiscard]] bool eig_sym_generalized(const R* A, const R* B, usize n, R* V, R* D, Allocator* alloc = nullptr);   \
    [[nodiscard]] bool eigs_sym_generalized_smallest_abs(const R* A, const R* B, usize n, usize k, R* V, R* D,         \
                                                         Allocator* alloc = nullptr);                                  \
                                                                                                                       \
    void schur_real(const R* A, usize n, R* U, R* T, Allocator* alloc = nullptr);                                      \
    [[nodiscard]] bool schur_real(EigJob job, usize n, R* T, usize ldt, R* U, usize ldu, C* evals = nullptr,           \
                                  Allocator* alloc = nullptr);                                                         \
    void ordschur_real(R* U, R* T, usize n, const u8* select, Allocator* alloc = nullptr);                             \
    void schur_eigenvectors_real(const R* U, const R* T, usize n, C* VL, C* VR, C* evals,                              \
                                 Allocator* alloc = nullptr);                                                          \
    void rsf2csf(const R* UR, const R* TR, usize n, C* UC, C* TC) noexcept;                                            \
    [[nodiscard]] bool cdf2rdf(const C* V, const C* D, usize n, R* VR, R* DR) noexcept;                                \
    [[nodiscard]] bool eig_general(const R* A, usize n, C* evals, C* VL = nullptr, C* VR = nullptr,                    \
                                   Allocator* alloc = nullptr);                                                        \
                                                                                                                       \
    [[nodiscard]] bool qz_real(const R* A, const R* B, usize n, R* AA, R* BB, R* Q, R* Z,                              \
                               Allocator* alloc = nullptr);                                                            \
    void ordqz_real(R* AA, R* BB, R* Q, R* Z, usize n, const u8* select, Allocator* alloc = nullptr);                  \
    void qz_real_eigenvectors(const R* AA, const R* BB, const R* Z, usize n, C* V, C* evals,                           \
                              Allocator* alloc = nullptr);

KEEL_LINALG_DECLARE_EIGEN_REAL_BLAS_API(f32, c32)
KEEL_LINALG_DECLARE_EIGEN_REAL_BLAS_API(f64, c64)

#undef KEEL_LINALG_DECLARE_EIGEN_REAL_BLAS_API

#define KEEL_LINALG_DECLARE_EIGEN_COMPLEX_BLAS_API(C)                                                                  \
    [[nodiscard]] bool schur_complex(const C* A, usize n, C* U, C* T, Allocator* alloc = nullptr);                     \
    [[nodiscard]] bool schur_complex(EigJob job, usize n, C* T, usize ldt, C* U, usize ldu, C* evals = nullptr,        \
                                     Allocator* alloc = nullptr);                                                      \
    void ordschur_complex(C* U, C* T, usize n, const u8* select, Allocator* alloc = nullptr);                          \
    void schur_eigenvectors_complex(const C* U, const C* T, usize n, C* V, C* evals, Allocator* alloc = nullptr);      \
    void schur_eigenvectors_complex(const C* U, const C* T, usize n, C* VL, C* VR, C* evals,                           \
                                    Allocator* alloc = nullptr);                                                       \
    [[nodiscard]] bool eig_general(const C* A, usize n, C* evals, C* VL = nullptr, C* VR = nullptr,                    \
                                   Allocator* alloc = nullptr);                                                        \
                                                                                                                       \
    [[nodiscard]] bool qz_complex(const C* A, const C* B, usize n, C* AA, C* BB, C* Q, C* Z,                           \
                                  Allocator* alloc = nullptr);                                                         \
    void ordqz_complex(C* AA, C* BB, C* Q, C* Z, usize n, const u8* select, Allocator* alloc = nullptr);               \
    void qz_complex_eigenvectors(const C* AA, const C* BB, const C* Z, usize n, C* V, C* evals,                        \
                                 Allocator* alloc = nullptr);

KEEL_LINALG_DECLARE_EIGEN_COMPLEX_BLAS_API(c32)
KEEL_LINALG_DECLARE_EIGEN_COMPLEX_BLAS_API(c64)

#undef KEEL_LINALG_DECLARE_EIGEN_COMPLEX_BLAS_API

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level Eigenvalue, Hessenberg, Schur & QZ Decompositions
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Result<BalanceBounds> balance_matrix(
    bool permute,
    MutMatRef<T> b,
    MutArrayRef<RealOf<T>> scale,
    MutArrayRef<usize> perm = {}
) noexcept {
    const usize n = b.rows();
    if (b.cols() != n || scale.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!perm.empty() && perm.size() < n) return Error{ErrorCode::InvalidArgument};
    BalanceBounds bounds{};
    usize* perm_ptr = perm.empty() ? nullptr : perm.data();
    blas::balance_matrix(b.data(), n, permute, scale.data(), perm_ptr, &bounds.low, &bounds.high);
    return bounds;
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_factor(
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<RealOf<T>> e,
    MutArrayRef<T> tau,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const usize sub = (n > 1) ? (n - 1) : 0;
    if (d.size() < n || e.size() < sub || tau.size() < sub) return Error{ErrorCode::InvalidArgument};
    blas::tridiag_factor(uplo, n, a.data(), n, d.data(), e.data(), tau.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error tridiag_eig(
    EigJob job,
    MutArrayRef<R> d,
    MutArrayRef<R> e,
    MutMatRef<R> z = {},
    Allocator* alloc = nullptr
) {
    const usize n = d.size();
    if (n == 0) return Error::ok();
    if (e.size() < (n - 1)) return Error{ErrorCode::InvalidArgument};
    if (job == EigJob::Vec && (z.rows() != n || z.cols() != n)) return Error{ErrorCode::InvalidArgument};
    R* z_ptr = (job == EigJob::Vec) ? z.data() : nullptr;
    if (!blas::tridiag_eig(job, n, d.data(), e.data(), z_ptr, (n > 0) ? n : 1, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// Real symmetric eigenvalue decomposition `A = V * diag(D) * V^T` (ascending eigenvalues).
template <RealScalar R>
[[nodiscard]] inline Error eig_sym(
    MatRef<R> a,
    MutMatRef<R> v_out,
    MutArrayRef<R> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || v_out.rows() != n || v_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    for (usize i = 0; i < n * n; ++i) v_out.data()[i] = a.data()[i];
    if (!blas::eig_sym(EigJob::Vec, MatrixUplo::Lower, n, v_out.data(), n, d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// In-place real symmetric eigensolver (`EigJob::Vec` overwrites `a` with eigenvectors; `EigJob::NoVec` computes `d_out`).
template <RealScalar R>
[[nodiscard]] inline Error eig_sym(
    EigJob job,
    MatrixUplo uplo,
    MutMatRef<R> a,
    MutArrayRef<R> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || d_out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!blas::eig_sym(job, uplo, n, a.data(), n, d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// Selected real symmetric eigenvalues/eigenvectors (0-based index range `[il, iu]`); returns count found.
template <RealScalar R>
[[nodiscard]] inline Result<usize> eig_sym_select(
    MatRef<R> a,
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    R vl,
    R vu,
    usize il,
    usize iu,
    R abstol,
    MutArrayRef<R> d_out,
    MutMatRef<R> v_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return usize{0};
    if (range == EigRange::Index && (il > iu || iu >= n)) return Error{ErrorCode::InvalidArgument};
    const usize req = (range == EigRange::Index) ? (iu - il + 1) : n;
    if (d_out.size() < req) return Error{ErrorCode::InvalidArgument};
    if (job == EigJob::Vec && (v_out.rows() != n || v_out.cols() < req)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize m_found = 0;
    R* v_ptr = (job == EigJob::Vec) ? v_out.data() : nullptr;
    if (!blas::eig_sym_select(
            job, range, uplo, n, a.data(), n, vl, vu, il, iu, abstol, &m_found, d_out.data(), v_ptr, n, alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return m_found;
}

/// Hermitian / real symmetric eigenvalue decomposition `A = V * diag(D) * V^H` (ascending real eigenvalues).
template <LinalgScalar T>
[[nodiscard]] inline Error eig_herm(
    MatRef<T> a,
    MutMatRef<T> v_out,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || v_out.rows() != n || v_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    for (usize i = 0; i < n * n; ++i) v_out.data()[i] = a.data()[i];
    if (!blas::eig_herm(EigJob::Vec, MatrixUplo::Lower, n, v_out.data(), n, d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error eig_herm(
    EigJob job,
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || d_out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!blas::eig_herm(job, uplo, n, a.data(), n, d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> eig_herm_select(
    MatRef<T> a,
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    RealOf<T> vl,
    RealOf<T> vu,
    usize il,
    usize iu,
    RealOf<T> abstol,
    MutArrayRef<RealOf<T>> d_out,
    MutMatRef<T> v_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return usize{0};
    if (range == EigRange::Index && (il > iu || iu >= n)) return Error{ErrorCode::InvalidArgument};
    const usize req = (range == EigRange::Index) ? (iu - il + 1) : n;
    if (d_out.size() < req) return Error{ErrorCode::InvalidArgument};
    if (job == EigJob::Vec && (v_out.rows() != n || v_out.cols() < req)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize m_found = 0;
    T* v_ptr = (job == EigJob::Vec) ? v_out.data() : nullptr;
    if (!blas::eig_herm_select(
            job, range, uplo, n, a.data(), n, vl, vu, il, iu, abstol, &m_found, d_out.data(), v_ptr, n, alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return m_found;
}

template <RealScalar R>
[[nodiscard]] inline Error eig_sym_generalized(
    MatRef<R> a,
    MatRef<R> b,
    MutMatRef<R> v_out,
    MutArrayRef<R> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || v_out.rows() != n || v_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!blas::eig_sym_generalized(a.data(), b.data(), n, v_out.data(), d_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error eig_herm_generalized(
    GenEigType itype,
    EigJob job,
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutMatRef<T> b,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!blas::eig_herm_generalized(itype, job, uplo, n, a.data(), n, b.data(), n, d_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error eigs_sym_generalized_smallest_abs(
    MatRef<R> a,
    MatRef<R> b,
    usize k,
    MutMatRef<R> v_out,
    MutArrayRef<R> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || k > n || v_out.rows() != n || v_out.cols() < k ||
        d_out.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::eigs_sym_generalized_smallest_abs(a.data(), b.data(), n, k, v_out.data(), d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_reduce(MutMatRef<T> h, MutMatRef<T> p_out, Allocator* alloc = nullptr) {
    const usize n = h.rows();
    if (h.cols() != n || p_out.rows() != n || p_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::hess_reduce(h.data(), n, p_out.data(), alloc);
    return Error::ok();
}

/// Real Schur decomposition `A = U * T * U^T`.
template <RealScalar R>
[[nodiscard]] inline Error schur_real(
    MatRef<R> a,
    MutMatRef<R> u_out,
    MutMatRef<R> t_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || u_out.rows() != n || u_out.cols() != n || t_out.rows() != n || t_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::schur_real(a.data(), n, u_out.data(), t_out.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error ordschur_real(
    ArrayRef<u8> select,
    MutMatRef<R> u,
    MutMatRef<R> t,
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::ordschur_real(u.data(), t.data(), n, select.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error schur_eigenvectors_real(
    MatRef<R> u,
    MatRef<R> t,
    MutArrayRef<ComplexOf<R>> evals,
    MutMatRef<ComplexOf<R>> vl_out = {},
    MutMatRef<ComplexOf<R>> vr_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || evals.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vl_out.empty() && (vl_out.rows() != n || vl_out.cols() != n)) return Error{ErrorCode::InvalidArgument};
    if (!vr_out.empty() && (vr_out.rows() != n || vr_out.cols() != n)) return Error{ErrorCode::InvalidArgument};
    blas::schur_eigenvectors_real(
        u.data(),
        t.data(),
        n,
        vl_out.empty() ? nullptr : vl_out.data(),
        vr_out.empty() ? nullptr : vr_out.data(),
        evals.data(),
        alloc
    );
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error rsf2csf(
    MatRef<R> ur,
    MatRef<R> tr,
    MutMatRef<ComplexOf<R>> uc,
    MutMatRef<ComplexOf<R>> tc
) noexcept {
    const usize n = ur.rows();
    if (ur.cols() != n || tr.rows() != n || tr.cols() != n || uc.rows() != n || uc.cols() != n || tc.rows() != n ||
        tc.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::rsf2csf(ur.data(), tr.data(), n, uc.data(), tc.data());
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error cdf2rdf(
    MatRef<ComplexOf<R>> v,
    MatRef<ComplexOf<R>> d,
    MutMatRef<R> vr,
    MutMatRef<R> dr
) noexcept {
    const usize n = v.rows();
    if (v.cols() != n || d.rows() != n || d.cols() != n || vr.rows() != n || vr.cols() != n || dr.rows() != n ||
        dr.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::cdf2rdf(v.data(), d.data(), n, vr.data(), dr.data())) {
        return Error{ErrorCode::InvalidData};
    }
    return Error::ok();
}

/// Complex Schur decomposition `A = U * T * U^H`.
template <ComplexScalar C>
[[nodiscard]] inline Error schur_complex(
    MatRef<C> a,
    MutMatRef<C> u_out,
    MutMatRef<C> t_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || u_out.rows() != n || u_out.cols() != n || t_out.rows() != n || t_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::schur_complex(a.data(), n, u_out.data(), t_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error ordschur_complex(
    ArrayRef<u8> select,
    MutMatRef<C> u,
    MutMatRef<C> t,
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::ordschur_complex(u.data(), t.data(), n, select.data(), alloc);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error schur_eigenvectors_complex(
    MatRef<C> u,
    MatRef<C> t,
    MutArrayRef<C> evals,
    MutMatRef<C> vl_out = {},
    MutMatRef<C> vr_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || evals.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vl_out.empty() && (vl_out.rows() != n || vl_out.cols() != n)) return Error{ErrorCode::InvalidArgument};
    if (!vr_out.empty() && (vr_out.rows() != n || vr_out.cols() != n)) return Error{ErrorCode::InvalidArgument};
    blas::schur_eigenvectors_complex(
        u.data(),
        t.data(),
        n,
        vl_out.empty() ? nullptr : vl_out.data(),
        vr_out.empty() ? nullptr : vr_out.data(),
        evals.data(),
        alloc
    );
    return Error::ok();
}

/// Non-symmetric / general eigenvalue decomposition (`evals` required; `vl_out` and `vr_out` optional).
template <LinalgScalar T>
[[nodiscard]] inline Error eig_general(
    MatRef<T> a,
    MutArrayRef<ComplexOf<T>> evals,
    MutMatRef<ComplexOf<T>> vl_out = {},
    MutMatRef<ComplexOf<T>> vr_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || evals.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!vl_out.empty() && (vl_out.rows() != n || vl_out.cols() != n)) return Error{ErrorCode::InvalidArgument};
    if (!vr_out.empty() && (vr_out.rows() != n || vr_out.cols() != n)) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    ComplexOf<T>* vl_ptr = vl_out.empty() ? nullptr : vl_out.data();
    ComplexOf<T>* vr_ptr = vr_out.empty() ? nullptr : vr_out.data();
    if (!blas::eig_general(a.data(), n, evals.data(), vl_ptr, vr_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error qz_real(
    MatRef<R> a,
    MatRef<R> b,
    MutMatRef<R> aa_out,
    MutMatRef<R> bb_out,
    MutMatRef<R> q_out,
    MutMatRef<R> z_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || aa_out.rows() != n || aa_out.cols() != n ||
        bb_out.rows() != n || bb_out.cols() != n || q_out.rows() != n || q_out.cols() != n || z_out.rows() != n ||
        z_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::qz_real(a.data(), b.data(), n, aa_out.data(), bb_out.data(), q_out.data(), z_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error ordqz_real(
    ArrayRef<u8> select,
    MutMatRef<R> aa,
    MutMatRef<R> bb,
    MutMatRef<R> q,
    MutMatRef<R> z,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || q.rows() != n || q.cols() != n || z.rows() != n ||
        z.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::ordqz_real(aa.data(), bb.data(), q.data(), z.data(), n, select.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error qz_real_eigenvectors(
    MatRef<R> aa,
    MatRef<R> bb,
    MatRef<R> z,
    MutMatRef<ComplexOf<R>> v_out,
    MutArrayRef<ComplexOf<R>> evals_out,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || z.rows() != n || z.cols() != n || v_out.rows() != n ||
        v_out.cols() != n || evals_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qz_real_eigenvectors(aa.data(), bb.data(), z.data(), n, v_out.data(), evals_out.data(), alloc);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error qz_complex(
    MatRef<C> a,
    MatRef<C> b,
    MutMatRef<C> aa_out,
    MutMatRef<C> bb_out,
    MutMatRef<C> q_out,
    MutMatRef<C> z_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || aa_out.rows() != n || aa_out.cols() != n ||
        bb_out.rows() != n || bb_out.cols() != n || q_out.rows() != n || q_out.cols() != n || z_out.rows() != n ||
        z_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!blas::qz_complex(a.data(), b.data(), n, aa_out.data(), bb_out.data(), q_out.data(), z_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error ordqz_complex(
    ArrayRef<u8> select,
    MutMatRef<C> aa,
    MutMatRef<C> bb,
    MutMatRef<C> q,
    MutMatRef<C> z,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || q.rows() != n || q.cols() != n || z.rows() != n ||
        z.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::ordqz_complex(aa.data(), bb.data(), q.data(), z.data(), n, select.data(), alloc);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error qz_complex_eigenvectors(
    MatRef<C> aa,
    MatRef<C> bb,
    MatRef<C> z,
    MutMatRef<C> v_out,
    MutArrayRef<C> evals_out,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || z.rows() != n || z.cols() != n || v_out.rows() != n ||
        v_out.cols() != n || evals_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::qz_complex_eigenvectors(aa.data(), bb.data(), z.data(), n, v_out.data(), evals_out.data(), alloc);
    return Error::ok();
}

} // namespace keel::linalg
