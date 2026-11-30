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
    MutArrayRef<ScalarOf<T>> tau,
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

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_factor(
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<RealOf<T>> e,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const usize sub = (n > 1) ? (n - 1) : 0;
    usize lda = 1;
    if (d.size() < n || e.size() < sub || tau.size() < sub || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::tridiag_factor(uplo, n, a.data(), lda, d.data(), e.data(), tau.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error tridiag_eig(
    EigJob job,
    MutArrayRef<R> d,
    MutArrayRef<ScalarOf<R>> e,
    MutMatRef<ScalarOf<R>> z = {},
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

template <RealScalar R>
[[nodiscard]] inline Error tridiag_eig(
    EigJob job,
    MutArrayRef<R> d,
    MutArrayRef<ScalarOf<R>> e,
    MutStridedMatRef<ScalarOf<R>> z,
    Allocator* alloc = nullptr
) {
    const usize n = d.size();
    if (n == 0) return Error::ok();
    if (e.size() < (n - 1)) return Error{ErrorCode::InvalidArgument};
    usize ldz = 1;
    if (job == EigJob::Vec) {
        if (z.rows() != n || z.cols() != n || !detail::extract_col_major_lda(z.as_ref(), ldz)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    R* z_ptr = (job == EigJob::Vec) ? z.data() : nullptr;
    if (!lapack::tridiag_eig(job, n, d.data(), e.data(), z_ptr, ldz, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

/// Real symmetric eigenvalue decomposition `A = V * diag(D) * V^T` (ascending eigenvalues).
template <RealScalar R>
[[nodiscard]] inline Error eig_sym(
    MatRef<R> a,
    MutMatRef<ScalarOf<R>> v_out,
    MutArrayRef<ScalarOf<R>> d_out,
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

template <RealScalar R>
[[nodiscard]] inline Error eig_sym(
    StridedMatRef<R> a,
    MutStridedMatRef<ScalarOf<R>> v_out,
    MutArrayRef<ScalarOf<R>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || v_out.rows() != n || v_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldv = 1;
    if (!detail::extract_col_major_lda(v_out.as_ref(), ldv)) return Error{ErrorCode::InvalidArgument};
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) v_out(i, j) = a(i, j);
    }
    if (!lapack::eig_sym(EigJob::Vec, MatrixUplo::Lower, n, v_out.data(), ldv, d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MV>
    requires RealScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MV, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error eig_sym(
    MA a,
    MV v_out,
    MutArrayRef<MatScalarOf<MA>> d_out,
    Allocator* alloc = nullptr
) {
    using R = MatScalarOf<MA>;
    return eig_sym<R>(StridedMatRef<R>(a), MutStridedMatRef<R>(v_out), d_out, alloc);
}

/// In-place real symmetric eigensolver (`EigJob::Vec` overwrites `a` with eigenvectors; `EigJob::NoVec` computes `d_out`).
template <RealScalar R>
[[nodiscard]] inline Error eig_sym(
    EigJob job,
    MatrixUplo uplo,
    MutMatRef<R> a,
    MutArrayRef<ScalarOf<R>> d_out,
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

template <RealScalar R>
[[nodiscard]] inline Error eig_sym(
    EigJob job,
    MatrixUplo uplo,
    MutStridedMatRef<R> a,
    MutArrayRef<ScalarOf<R>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || d_out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::eig_sym(job, uplo, n, a.data(), lda, d_out.data(), alloc)) {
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
    ScalarOf<R> vl,
    ScalarOf<R> vu,
    usize il,
    usize iu,
    ScalarOf<R> abstol,
    MutArrayRef<ScalarOf<R>> d_out,
    MutMatRef<ScalarOf<R>> v_out = {},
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

template <RealScalar R>
[[nodiscard]] inline Result<usize> eig_sym_select(
    StridedMatRef<R> a,
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    ScalarOf<R> vl,
    ScalarOf<R> vu,
    usize il,
    usize iu,
    ScalarOf<R> abstol,
    MutArrayRef<ScalarOf<R>> d_out,
    MutStridedMatRef<ScalarOf<R>> v_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return usize{0};
    if (range == EigRange::Index && (il > iu || iu >= n)) return Error{ErrorCode::InvalidArgument};
    const usize req = (range == EigRange::Index) ? (iu - il + 1) : n;
    usize lda = 1;
    usize ldv = n;
    if (d_out.size() < req || !detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    if (job == EigJob::Vec) {
        if (v_out.rows() != n || v_out.cols() < req || !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    usize m_found = 0;
    R* v_ptr = (job == EigJob::Vec) ? v_out.data() : nullptr;
    if (!lapack::eig_sym_select(
            job, range, uplo, n, a.data(), lda, vl, vu, il, iu, abstol, &m_found, d_out.data(), v_ptr, ldv, alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return m_found;
}

/// Hermitian / real symmetric eigenvalue decomposition `A = V * diag(D) * V^H` (ascending real eigenvalues).
template <LinalgScalar T>
[[nodiscard]] inline Error eig_herm(
    MatRef<T> a,
    MutMatRef<ScalarOf<T>> v_out,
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
    StridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> v_out,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || v_out.rows() != n || v_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldv = 1;
    if (!detail::extract_col_major_lda(v_out.as_ref(), ldv)) return Error{ErrorCode::InvalidArgument};
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) v_out(i, j) = a(i, j);
    }
    if (!lapack::eig_herm(EigJob::Vec, MatrixUplo::Lower, n, v_out.data(), ldv, d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MV>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MV, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error eig_herm(
    MA a,
    MV v_out,
    MutArrayRef<RealOf<MatScalarOf<MA>>> d_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return eig_herm<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(v_out), d_out, alloc);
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
[[nodiscard]] inline Error eig_herm(
    EigJob job,
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || d_out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::eig_herm(job, uplo, n, a.data(), lda, d_out.data(), alloc)) {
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
    MutMatRef<ScalarOf<T>> v_out = {},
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

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> eig_herm_select(
    StridedMatRef<T> a,
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    RealOf<T> vl,
    RealOf<T> vu,
    usize il,
    usize iu,
    RealOf<T> abstol,
    MutArrayRef<RealOf<T>> d_out,
    MutStridedMatRef<ScalarOf<T>> v_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return usize{0};
    if (range == EigRange::Index && (il > iu || iu >= n)) return Error{ErrorCode::InvalidArgument};
    const usize req = (range == EigRange::Index) ? (iu - il + 1) : n;
    usize lda = 1;
    usize ldv = n;
    if (d_out.size() < req || !detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    if (job == EigJob::Vec) {
        if (v_out.rows() != n || v_out.cols() < req || !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    usize m_found = 0;
    T* v_ptr = (job == EigJob::Vec) ? v_out.data() : nullptr;
    if (!lapack::eig_herm_select(
            job, range, uplo, n, a.data(), lda, vl, vu, il, iu, abstol, &m_found, d_out.data(), v_ptr, ldv, alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return m_found;
}

template <RealScalar R>
[[nodiscard]] inline Error eig_sym_generalized(
    MatRef<R> a,
    MatRef<ScalarOf<R>> b,
    MutMatRef<ScalarOf<R>> v_out,
    MutArrayRef<ScalarOf<R>> d_out,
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
    MutMatRef<ScalarOf<T>> b,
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

template <LinalgScalar T>
[[nodiscard]] inline Error eig_herm_generalized(
    GenEigType itype,
    EigJob job,
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> b,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda) || !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::eig_herm_generalized(itype, job, uplo, n, a.data(), lda, b.data(), ldb, d_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error eigs_sym_generalized_smallest_abs(
    MatRef<R> a,
    MatRef<ScalarOf<R>> b,
    usize k,
    MutMatRef<ScalarOf<R>> v_out,
    MutArrayRef<ScalarOf<R>> d_out,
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
[[nodiscard]] inline Error hess_factor(
    usize ilo,
    usize ihi,
    MutMatRef<T> a,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const usize req_tau = (n > 1) ? (n - 1) : 0;
    if (ilo > ihi || ihi >= n || tau.size() < req_tau) return Error{ErrorCode::InvalidArgument};
    lapack::hess_factor(n, ilo, ihi, a.data(), n, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_factor(
    MutMatRef<T> a,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    return hess_factor(usize{0}, n - 1, a, tau, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_factor(
    usize ilo,
    usize ihi,
    MutStridedMatRef<T> a,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const usize req_tau = (n > 1) ? (n - 1) : 0;
    usize lda = 1;
    if (ilo > ihi || ihi >= n || tau.size() < req_tau || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::hess_factor(n, ilo, ihi, a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_factor(
    MutStridedMatRef<T> a,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    return hess_factor(usize{0}, n - 1, a, tau, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize ilo,
    usize ihi,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const usize req_tau = (n > 1) ? (n - 1) : 0;
    if (ilo > ihi || ihi >= n || tau.size() < req_tau) return Error{ErrorCode::InvalidArgument};
    lapack::hess_generate(n, ilo, ihi, a.data(), n, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_generate(
    ArrayRef<ScalarOf<T>> tau,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    return hess_generate(tau, usize{0}, n - 1, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize ilo,
    usize ihi,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    const usize req_tau = (n > 1) ? (n - 1) : 0;
    usize lda = 1;
    if (ilo > ihi || ihi >= n || tau.size() < req_tau || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::hess_generate(n, ilo, ihi, a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_generate(
    ArrayRef<ScalarOf<T>> tau,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    return hess_generate(tau, usize{0}, n - 1, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    usize ilo,
    usize ihi,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize req_tau = (q_dim > 1) ? (q_dim - 1) : 0;
    if (a.rows() != q_dim || a.cols() != q_dim || ilo > ihi || ihi >= q_dim || tau.size() < req_tau) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::hess_multiply(
        side, trans, c.rows(), c.cols(), ilo, ihi, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc
    );
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    return hess_multiply(a, tau, usize{0}, q_dim - 1, side, trans, c, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    usize ilo,
    usize ihi,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize req_tau = (q_dim > 1) ? (q_dim - 1) : 0;
    usize lda = 1;
    usize ldc = 1;
    if (a.rows() != q_dim || a.cols() != q_dim || ilo > ihi || ihi >= q_dim || tau.size() < req_tau ||
        !detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(c.as_ref(), ldc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::hess_multiply(side, trans, c.rows(), c.cols(), ilo, ihi, a.data(), lda, tau.data(), c.data(), ldc, alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    return hess_multiply(a, tau, usize{0}, q_dim - 1, side, trans, c, alloc);
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error hess_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    usize ilo,
    usize ihi,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return hess_multiply<T>(StridedMatRef<T>(a), tau, ilo, ihi, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error hess_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return hess_multiply<T>(StridedMatRef<T>(a), tau, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_reduce(MutMatRef<T> h, MutMatRef<ScalarOf<T>> p_out, Allocator* alloc = nullptr) {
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
    MutMatRef<ScalarOf<R>> u_out,
    MutMatRef<ScalarOf<R>> t_out,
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
[[nodiscard]] inline Error schur_real(
    StridedMatRef<R> a,
    MutStridedMatRef<ScalarOf<R>> u_out,
    MutStridedMatRef<ScalarOf<R>> t_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || u_out.rows() != n || u_out.cols() != n || t_out.rows() != n || t_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldu = 1;
    usize ldt = 1;
    if (!detail::extract_col_major_lda(u_out.as_ref(), ldu) || !detail::extract_col_major_lda(t_out.as_ref(), ldt)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) t_out(i, j) = a(i, j);
    }
    if (!lapack::schur_real(
            EigJob::Vec, n, t_out.data(), ldt, u_out.data(), ldu, static_cast<ComplexOf<R>*>(nullptr), alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MU, AnyMutMatView MT>
    requires RealScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MU>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MT>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MU, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<MT, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error schur_real(MA a, MU u_out, MT t_out, Allocator* alloc = nullptr) {
    using R = MatScalarOf<MA>;
    return schur_real<R>(StridedMatRef<R>(a), MutStridedMatRef<R>(u_out), MutStridedMatRef<R>(t_out), alloc);
}

template <RealScalar R>
[[nodiscard]] inline Error ordschur_real(
    ArrayRef<u8> select,
    MutMatRef<R> u,
    MutMatRef<ScalarOf<R>> t,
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
    MatRef<ScalarOf<R>> t,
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
    MatRef<ScalarOf<R>> tr,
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
    MutMatRef<ScalarOf<R>> dr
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
    MutMatRef<ScalarOf<C>> u_out,
    MutMatRef<ScalarOf<C>> t_out,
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
[[nodiscard]] inline Error schur_complex(
    StridedMatRef<C> a,
    MutStridedMatRef<ScalarOf<C>> u_out,
    MutStridedMatRef<ScalarOf<C>> t_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || u_out.rows() != n || u_out.cols() != n || t_out.rows() != n || t_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldu = 1;
    usize ldt = 1;
    if (!detail::extract_col_major_lda(u_out.as_ref(), ldu) || !detail::extract_col_major_lda(t_out.as_ref(), ldt)) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) t_out(i, j) = a(i, j);
    }
    if (!lapack::schur_complex(EigJob::Vec, n, t_out.data(), ldt, u_out.data(), ldu, static_cast<C*>(nullptr), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MU, AnyMutMatView MT>
    requires ComplexScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MU>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MT>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MU, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<MT, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error schur_complex(MA a, MU u_out, MT t_out, Allocator* alloc = nullptr) {
    using C = MatScalarOf<MA>;
    return schur_complex<C>(StridedMatRef<C>(a), MutStridedMatRef<C>(u_out), MutStridedMatRef<C>(t_out), alloc);
}

template <ComplexScalar C>
[[nodiscard]] inline Error ordschur_complex(
    ArrayRef<u8> select,
    MutMatRef<C> u,
    MutMatRef<ScalarOf<C>> t,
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
    MatRef<ScalarOf<C>> t,
    MutArrayRef<ScalarOf<C>> evals,
    MutMatRef<ScalarOf<C>> vl_out = {},
    MutMatRef<ScalarOf<C>> vr_out = {},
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
    MatRef<ScalarOf<R>> b,
    MutMatRef<ScalarOf<R>> aa_out,
    MutMatRef<ScalarOf<R>> bb_out,
    MutMatRef<ScalarOf<R>> q_out,
    MutMatRef<ScalarOf<R>> z_out,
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
    MutMatRef<ScalarOf<R>> bb,
    MutMatRef<ScalarOf<R>> q,
    MutMatRef<ScalarOf<R>> z,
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
    MatRef<ScalarOf<R>> bb,
    MatRef<ScalarOf<R>> z,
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
    MatRef<ScalarOf<C>> b,
    MutMatRef<ScalarOf<C>> aa_out,
    MutMatRef<ScalarOf<C>> bb_out,
    MutMatRef<ScalarOf<C>> q_out,
    MutMatRef<ScalarOf<C>> z_out,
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
    MutMatRef<ScalarOf<C>> bb,
    MutMatRef<ScalarOf<C>> q,
    MutMatRef<ScalarOf<C>> z,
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
    MatRef<ScalarOf<C>> bb,
    MatRef<ScalarOf<C>> z,
    MutMatRef<ScalarOf<C>> v_out,
    MutArrayRef<ScalarOf<C>> evals_out,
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
