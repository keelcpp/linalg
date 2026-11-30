#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace keel::linalg::lapack {

// ============================================================================
// Low-Level Column-Major LAPACK Symmetric/Hermitian, Hessenberg & Schur
// ============================================================================

template <LinalgScalar T>
void tridiag_factor(
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    RealOf<T>* d,
    RealOf<T>* e,
    T* tau,
    Allocator* alloc = nullptr
);

template <RealScalar R>
[[nodiscard]] bool tridiag_eig(
    EigJob job,
    usize n,
    R* d,
    R* e,
    R* z,
    usize ldz,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool eig_herm(
    EigJob job,
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    RealOf<T>* d,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool eig_herm_select(
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    usize n,
    const T* a,
    usize lda,
    RealOf<T> vl,
    RealOf<T> vu,
    usize il,
    usize iu,
    RealOf<T> abstol,
    usize* m_out,
    RealOf<T>* d,
    T* v,
    usize ldv,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool eig_herm_generalized(
    GenEigType itype,
    EigJob job,
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    RealOf<T>* d,
    Allocator* alloc = nullptr
);

template <RealScalar R>
[[nodiscard]] bool eig_sym(
    EigJob job,
    MatrixUplo uplo,
    usize n,
    R* a,
    usize lda,
    R* d,
    Allocator* alloc = nullptr
);

template <RealScalar R>
[[nodiscard]] bool eig_sym_select(
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    usize n,
    const R* a,
    usize lda,
    R vl,
    R vu,
    usize il,
    usize iu,
    R abstol,
    usize* m_out,
    R* d,
    R* v,
    usize ldv,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void hess_factor(usize n, usize ilo, usize ihi, T* a, usize lda, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void hess_generate(usize n, usize ilo, usize ihi, T* a, usize lda, const T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void hess_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize ilo,
    usize ihi,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc = nullptr
);

template <RealScalar R>
[[nodiscard]] bool schur_real(
    EigJob job,
    usize n,
    R* t,
    usize ldt,
    R* u,
    usize ldu,
    ComplexOf<R>* evals = nullptr,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
[[nodiscard]] bool schur_complex(
    EigJob job,
    usize n,
    C* t,
    usize ldt,
    C* u,
    usize ldu,
    C* evals = nullptr,
    Allocator* alloc = nullptr
);

extern template void tridiag_factor<f32>(MatrixUplo, usize, f32*, usize, f32*, f32*, f32*, Allocator*);
extern template void tridiag_factor<f64>(MatrixUplo, usize, f64*, usize, f64*, f64*, f64*, Allocator*);
extern template void tridiag_factor<c32>(MatrixUplo, usize, c32*, usize, f32*, f32*, c32*, Allocator*);
extern template void tridiag_factor<c64>(MatrixUplo, usize, c64*, usize, f64*, f64*, c64*, Allocator*);

extern template bool tridiag_eig<f32>(EigJob, usize, f32*, f32*, f32*, usize, Allocator*);
extern template bool tridiag_eig<f64>(EigJob, usize, f64*, f64*, f64*, usize, Allocator*);

extern template bool eig_herm<f32>(EigJob, MatrixUplo, usize, f32*, usize, f32*, Allocator*);
extern template bool eig_herm<f64>(EigJob, MatrixUplo, usize, f64*, usize, f64*, Allocator*);
extern template bool eig_herm<c32>(EigJob, MatrixUplo, usize, c32*, usize, f32*, Allocator*);
extern template bool eig_herm<c64>(EigJob, MatrixUplo, usize, c64*, usize, f64*, Allocator*);

extern template bool eig_herm_select<f32>(EigJob, EigRange, MatrixUplo, usize, const f32*, usize, f32, f32, usize, usize, f32, usize*, f32*, f32*, usize, Allocator*);
extern template bool eig_herm_select<f64>(EigJob, EigRange, MatrixUplo, usize, const f64*, usize, f64, f64, usize, usize, f64, usize*, f64*, f64*, usize, Allocator*);
extern template bool eig_herm_select<c32>(EigJob, EigRange, MatrixUplo, usize, const c32*, usize, f32, f32, usize, usize, f32, usize*, f32*, c32*, usize, Allocator*);
extern template bool eig_herm_select<c64>(EigJob, EigRange, MatrixUplo, usize, const c64*, usize, f64, f64, usize, usize, f64, usize*, f64*, c64*, usize, Allocator*);

extern template bool eig_herm_generalized<f32>(GenEigType, EigJob, MatrixUplo, usize, f32*, usize, f32*, usize, f32*, Allocator*);
extern template bool eig_herm_generalized<f64>(GenEigType, EigJob, MatrixUplo, usize, f64*, usize, f64*, usize, f64*, Allocator*);
extern template bool eig_herm_generalized<c32>(GenEigType, EigJob, MatrixUplo, usize, c32*, usize, c32*, usize, f32*, Allocator*);
extern template bool eig_herm_generalized<c64>(GenEigType, EigJob, MatrixUplo, usize, c64*, usize, c64*, usize, f64*, Allocator*);

extern template bool eig_sym<f32>(EigJob, MatrixUplo, usize, f32*, usize, f32*, Allocator*);
extern template bool eig_sym<f64>(EigJob, MatrixUplo, usize, f64*, usize, f64*, Allocator*);

extern template bool eig_sym_select<f32>(EigJob, EigRange, MatrixUplo, usize, const f32*, usize, f32, f32, usize, usize, f32, usize*, f32*, f32*, usize, Allocator*);
extern template bool eig_sym_select<f64>(EigJob, EigRange, MatrixUplo, usize, const f64*, usize, f64, f64, usize, usize, f64, usize*, f64*, f64*, usize, Allocator*);

extern template void hess_factor<f32>(usize, usize, usize, f32*, usize, f32*, Allocator*);
extern template void hess_factor<f64>(usize, usize, usize, f64*, usize, f64*, Allocator*);
extern template void hess_factor<c32>(usize, usize, usize, c32*, usize, c32*, Allocator*);
extern template void hess_factor<c64>(usize, usize, usize, c64*, usize, c64*, Allocator*);

extern template void hess_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
extern template void hess_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
extern template void hess_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
extern template void hess_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

extern template void hess_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
extern template void hess_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
extern template void hess_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
extern template void hess_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

extern template bool schur_real<f32>(EigJob, usize, f32*, usize, f32*, usize, c32*, Allocator*);
extern template bool schur_real<f64>(EigJob, usize, f64*, usize, f64*, usize, c64*, Allocator*);

extern template bool schur_complex<c32>(EigJob, usize, c32*, usize, c32*, usize, c32*, Allocator*);
extern template bool schur_complex<c64>(EigJob, usize, c64*, usize, c64*, usize, c64*, Allocator*);

} // namespace keel::linalg::lapack

namespace keel::linalg::detail {

template <LinalgScalar T>
void balance_matrix(
    T* b,
    usize n,
    bool permute,
    RealOf<T>* scale,
    usize* perm = nullptr,
    usize* low_out = nullptr,
    usize* high_out = nullptr
) noexcept;

template <LinalgScalar T>
void hess_reduce(T* h, usize n, T* p, Allocator* alloc = nullptr);

template <RealScalar R>
[[nodiscard]] bool eig_sym_generalized(const R* a, const R* b, usize n, R* v, R* d, Allocator* alloc = nullptr);

template <RealScalar R>
[[nodiscard]] bool eigs_sym_generalized_smallest_abs(
    const R* a,
    const R* b,
    usize n,
    usize k,
    R* v,
    R* d,
    Allocator* alloc = nullptr
);

template <RealScalar R>
void ordschur_real(R* u, R* t, usize n, const u8* select, Allocator* alloc = nullptr);

template <RealScalar R>
void schur_eigenvectors_real(
    const R* u,
    const R* t,
    usize n,
    ComplexOf<R>* vl,
    ComplexOf<R>* vr,
    ComplexOf<R>* evals,
    Allocator* alloc = nullptr
);

template <RealScalar R>
void rsf2csf(const R* ur, const R* tr, usize n, ComplexOf<R>* uc, ComplexOf<R>* tc) noexcept;

template <RealScalar R>
[[nodiscard]] bool cdf2rdf(const ComplexOf<R>* v, const ComplexOf<R>* d, usize n, R* vr, R* dr) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool eig_general(
    const T* a,
    usize n,
    ComplexOf<T>* evals,
    ComplexOf<T>* vl = nullptr,
    ComplexOf<T>* vr = nullptr,
    Allocator* alloc = nullptr
);

template <RealScalar R>
[[nodiscard]] bool qz_real(
    const R* a,
    const R* b,
    usize n,
    R* aa,
    R* bb,
    R* q,
    R* z,
    Allocator* alloc = nullptr
);

template <RealScalar R>
void ordqz_real(R* aa, R* bb, R* q, R* z, usize n, const u8* select, Allocator* alloc = nullptr);

template <RealScalar R>
void qz_real_eigenvectors(
    const R* aa,
    const R* bb,
    const R* z,
    usize n,
    ComplexOf<R>* v,
    ComplexOf<R>* evals,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
void ordschur_complex(C* u, C* t, usize n, const u8* select, Allocator* alloc = nullptr);

template <ComplexScalar C>
void schur_eigenvectors_complex(
    const C* u,
    const C* t,
    usize n,
    C* vl,
    C* vr,
    C* evals,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
[[nodiscard]] bool qz_complex(
    const C* a,
    const C* b,
    usize n,
    C* aa,
    C* bb,
    C* q,
    C* z,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
void ordqz_complex(C* aa, C* bb, C* q, C* z, usize n, const u8* select, Allocator* alloc = nullptr);

template <ComplexScalar C>
void qz_complex_eigenvectors(
    const C* aa,
    const C* bb,
    const C* z,
    usize n,
    C* v,
    C* evals,
    Allocator* alloc = nullptr
);

extern template void balance_matrix<f32>(f32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
extern template void balance_matrix<f64>(f64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;
extern template void balance_matrix<c32>(c32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
extern template void balance_matrix<c64>(c64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;

extern template void hess_reduce<f32>(f32*, usize, f32*, Allocator*);
extern template void hess_reduce<f64>(f64*, usize, f64*, Allocator*);
extern template void hess_reduce<c32>(c32*, usize, c32*, Allocator*);
extern template void hess_reduce<c64>(c64*, usize, c64*, Allocator*);

extern template bool eig_sym_generalized<f32>(const f32*, const f32*, usize, f32*, f32*, Allocator*);
extern template bool eig_sym_generalized<f64>(const f64*, const f64*, usize, f64*, f64*, Allocator*);

extern template bool eigs_sym_generalized_smallest_abs<f32>(const f32*, const f32*, usize, usize, f32*, f32*, Allocator*);
extern template bool eigs_sym_generalized_smallest_abs<f64>(const f64*, const f64*, usize, usize, f64*, f64*, Allocator*);

extern template void ordschur_real<f32>(f32*, f32*, usize, const u8*, Allocator*);
extern template void ordschur_real<f64>(f64*, f64*, usize, const u8*, Allocator*);

extern template void schur_eigenvectors_real<f32>(const f32*, const f32*, usize, c32*, c32*, c32*, Allocator*);
extern template void schur_eigenvectors_real<f64>(const f64*, const f64*, usize, c64*, c64*, c64*, Allocator*);

extern template void rsf2csf<f32>(const f32*, const f32*, usize, c32*, c32*) noexcept;
extern template void rsf2csf<f64>(const f64*, const f64*, usize, c64*, c64*) noexcept;

extern template bool cdf2rdf<f32>(const c32*, const c32*, usize, f32*, f32*) noexcept;
extern template bool cdf2rdf<f64>(const c64*, const c64*, usize, f64*, f64*) noexcept;

extern template bool eig_general<f32>(const f32*, usize, c32*, c32*, c32*, Allocator*);
extern template bool eig_general<f64>(const f64*, usize, c64*, c64*, c64*, Allocator*);
extern template bool eig_general<c32>(const c32*, usize, c32*, c32*, c32*, Allocator*);
extern template bool eig_general<c64>(const c64*, usize, c64*, c64*, c64*, Allocator*);

extern template bool qz_real<f32>(const f32*, const f32*, usize, f32*, f32*, f32*, f32*, Allocator*);
extern template bool qz_real<f64>(const f64*, const f64*, usize, f64*, f64*, f64*, f64*, Allocator*);

extern template void ordqz_real<f32>(f32*, f32*, f32*, f32*, usize, const u8*, Allocator*);
extern template void ordqz_real<f64>(f64*, f64*, f64*, f64*, usize, const u8*, Allocator*);

extern template void qz_real_eigenvectors<f32>(const f32*, const f32*, const f32*, usize, c32*, c32*, Allocator*);
extern template void qz_real_eigenvectors<f64>(const f64*, const f64*, const f64*, usize, c64*, c64*, Allocator*);

extern template void ordschur_complex<c32>(c32*, c32*, usize, const u8*, Allocator*);
extern template void ordschur_complex<c64>(c64*, c64*, usize, const u8*, Allocator*);

extern template void schur_eigenvectors_complex<c32>(const c32*, const c32*, usize, c32*, c32*, c32*, Allocator*);
extern template void schur_eigenvectors_complex<c64>(const c64*, const c64*, usize, c64*, c64*, c64*, Allocator*);

extern template bool qz_complex<c32>(const c32*, const c32*, usize, c32*, c32*, c32*, c32*, Allocator*);
extern template bool qz_complex<c64>(const c64*, const c64*, usize, c64*, c64*, c64*, c64*, Allocator*);

extern template void ordqz_complex<c32>(c32*, c32*, c32*, c32*, usize, const u8*, Allocator*);
extern template void ordqz_complex<c64>(c64*, c64*, c64*, c64*, usize, const u8*, Allocator*);

extern template void qz_complex_eigenvectors<c32>(const c32*, const c32*, const c32*, usize, c32*, c32*, Allocator*);
extern template void qz_complex_eigenvectors<c64>(const c64*, const c64*, const c64*, usize, c64*, c64*, Allocator*);

} // namespace keel::linalg::detail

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
    detail::balance_matrix(b.data(), n, permute, scale.data(), perm_ptr, &bounds.low, &bounds.high);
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
    lapack::tridiag_factor(uplo, n, a.data(), n, d.data(), e.data(), tau.data(), alloc);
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
    if (!lapack::tridiag_eig(job, n, d.data(), e.data(), z_ptr, (n > 0) ? n : 1, alloc)) {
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
    if (!lapack::eig_sym(EigJob::Vec, MatrixUplo::Lower, n, v_out.data(), n, d_out.data(), alloc)) {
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
    if (!lapack::eig_sym(job, uplo, n, a.data(), n, d_out.data(), alloc)) {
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
    if (!lapack::eig_sym_select(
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
    if (!lapack::eig_herm(EigJob::Vec, MatrixUplo::Lower, n, v_out.data(), n, d_out.data(), alloc)) {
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
    if (!lapack::eig_herm(job, uplo, n, a.data(), n, d_out.data(), alloc)) {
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
    if (!lapack::eig_herm_select(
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
    if (!detail::eig_sym_generalized(a.data(), b.data(), n, v_out.data(), d_out.data(), alloc)) {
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
    if (!lapack::eig_herm_generalized(itype, job, uplo, n, a.data(), n, b.data(), n, d_out.data(), alloc)) {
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
    if (!detail::eigs_sym_generalized_smallest_abs(a.data(), b.data(), n, k, v_out.data(), d_out.data(), alloc)) {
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
    detail::hess_reduce(h.data(), n, p_out.data(), alloc);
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
    if (n == 0) return Error::ok();
    for (usize i = 0; i < n * n; ++i) t_out.data()[i] = a.data()[i];
    if (!lapack::schur_real(
            EigJob::Vec, n, t_out.data(), n, u_out.data(), n, static_cast<ComplexOf<R>*>(nullptr), alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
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
    detail::ordschur_real(u.data(), t.data(), n, select.data(), alloc);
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
    detail::schur_eigenvectors_real(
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
    detail::rsf2csf(ur.data(), tr.data(), n, uc.data(), tc.data());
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
    if (!detail::cdf2rdf(v.data(), d.data(), n, vr.data(), dr.data())) {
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
    if (n == 0) return Error::ok();
    for (usize i = 0; i < n * n; ++i) t_out.data()[i] = a.data()[i];
    if (!lapack::schur_complex(EigJob::Vec, n, t_out.data(), n, u_out.data(), n, static_cast<C*>(nullptr), alloc)) {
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
    detail::ordschur_complex(u.data(), t.data(), n, select.data(), alloc);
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
    detail::schur_eigenvectors_complex(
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
    if (!detail::eig_general(a.data(), n, evals.data(), vl_ptr, vr_ptr, alloc)) {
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
    if (!detail::qz_real(a.data(), b.data(), n, aa_out.data(), bb_out.data(), q_out.data(), z_out.data(), alloc)) {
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
    detail::ordqz_real(aa.data(), bb.data(), q.data(), z.data(), n, select.data(), alloc);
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
    detail::qz_real_eigenvectors(aa.data(), bb.data(), z.data(), n, v_out.data(), evals_out.data(), alloc);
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
    if (!detail::qz_complex(a.data(), b.data(), n, aa_out.data(), bb_out.data(), q_out.data(), z_out.data(), alloc)) {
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
    detail::ordqz_complex(aa.data(), bb.data(), q.data(), z.data(), n, select.data(), alloc);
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
    detail::qz_complex_eigenvectors(aa.data(), bb.data(), z.data(), n, v_out.data(), evals_out.data(), alloc);
    return Error::ok();
}

} // namespace keel::linalg
