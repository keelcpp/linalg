#pragma once

#include "keel/arena.h"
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

template <LinalgScalar T>
void balance_matrix(
    usize n,
    T* b,
    usize ldb,
    bool permute,
    RealOf<T>* scale,
    usize* perm = nullptr,
    usize* low_out = nullptr,
    usize* high_out = nullptr
) noexcept;

template <LinalgScalar T>
void hess_reduce(usize n, T* h, usize ldh, T* p, usize ldp, Allocator* alloc = nullptr);

template <RealScalar R>
void ordschur_real(
    usize n,
    R* u,
    usize ldu,
    R* t,
    usize ldt,
    const u8* select,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
void ordschur_complex(
    usize n,
    C* u,
    usize ldu,
    C* t,
    usize ldt,
    const u8* select,
    Allocator* alloc = nullptr
);

template <RealScalar R>
[[nodiscard]] bool qz_real(
    usize n,
    const R* a,
    usize lda,
    const R* b,
    usize ldb,
    R* aa,
    usize ldaa,
    R* bb,
    usize ldbb,
    R* q,
    usize ldq,
    R* z,
    usize ldz,
    Allocator* alloc = nullptr
);

template <RealScalar R>
void ordqz_real(
    usize n,
    R* aa,
    usize ldaa,
    R* bb,
    usize ldbb,
    R* q,
    usize ldq,
    R* z,
    usize ldz,
    const u8* select,
    Allocator* alloc = nullptr
);

template <RealScalar R>
void qz_real_eigenvectors(
    usize n,
    const R* aa,
    usize ldaa,
    const R* bb,
    usize ldbb,
    const R* z,
    usize ldz,
    ComplexOf<R>* v,
    usize ldv,
    ComplexOf<R>* evals,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
[[nodiscard]] bool qz_complex(
    usize n,
    const C* a,
    usize lda,
    const C* b,
    usize ldb,
    C* aa,
    usize ldaa,
    C* bb,
    usize ldbb,
    C* q,
    usize ldq,
    C* z,
    usize ldz,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
void ordqz_complex(
    usize n,
    C* aa,
    usize ldaa,
    C* bb,
    usize ldbb,
    C* q,
    usize ldq,
    C* z,
    usize ldz,
    const u8* select,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
void qz_complex_eigenvectors(
    usize n,
    const C* aa,
    usize ldaa,
    const C* bb,
    usize ldbb,
    const C* z,
    usize ldz,
    C* v,
    usize ldv,
    C* evals,
    Allocator* alloc = nullptr
);

template <ComplexScalar C>
void qz_complex_left_eigenvectors(
    usize n,
    const C* aa,
    usize ldaa,
    const C* bb,
    usize ldbb,
    const C* q,
    usize ldq,
    C* w,
    usize ldw,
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

extern template void balance_matrix<f32>(usize, f32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
extern template void balance_matrix<f64>(usize, f64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;
extern template void balance_matrix<c32>(usize, c32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
extern template void balance_matrix<c64>(usize, c64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;

extern template void hess_reduce<f32>(usize, f32*, usize, f32*, usize, Allocator*);
extern template void hess_reduce<f64>(usize, f64*, usize, f64*, usize, Allocator*);
extern template void hess_reduce<c32>(usize, c32*, usize, c32*, usize, Allocator*);
extern template void hess_reduce<c64>(usize, c64*, usize, c64*, usize, Allocator*);

extern template void ordschur_real<f32>(usize, f32*, usize, f32*, usize, const u8*, Allocator*);
extern template void ordschur_real<f64>(usize, f64*, usize, f64*, usize, const u8*, Allocator*);

extern template void ordschur_complex<c32>(usize, c32*, usize, c32*, usize, const u8*, Allocator*);
extern template void ordschur_complex<c64>(usize, c64*, usize, c64*, usize, const u8*, Allocator*);

extern template bool qz_real<f32>(usize, const f32*, usize, const f32*, usize, f32*, usize, f32*, usize, f32*, usize, f32*, usize, Allocator*);
extern template bool qz_real<f64>(usize, const f64*, usize, const f64*, usize, f64*, usize, f64*, usize, f64*, usize, f64*, usize, Allocator*);

extern template void ordqz_real<f32>(usize, f32*, usize, f32*, usize, f32*, usize, f32*, usize, const u8*, Allocator*);
extern template void ordqz_real<f64>(usize, f64*, usize, f64*, usize, f64*, usize, f64*, usize, const u8*, Allocator*);

extern template void qz_real_eigenvectors<f32>(usize, const f32*, usize, const f32*, usize, const f32*, usize, c32*, usize, c32*, Allocator*);
extern template void qz_real_eigenvectors<f64>(usize, const f64*, usize, const f64*, usize, const f64*, usize, c64*, usize, c64*, Allocator*);

extern template bool qz_complex<c32>(usize, const c32*, usize, const c32*, usize, c32*, usize, c32*, usize, c32*, usize, c32*, usize, Allocator*);
extern template bool qz_complex<c64>(usize, const c64*, usize, const c64*, usize, c64*, usize, c64*, usize, c64*, usize, c64*, usize, Allocator*);

extern template void ordqz_complex<c32>(usize, c32*, usize, c32*, usize, c32*, usize, c32*, usize, const u8*, Allocator*);
extern template void ordqz_complex<c64>(usize, c64*, usize, c64*, usize, c64*, usize, c64*, usize, const u8*, Allocator*);

extern template void qz_complex_eigenvectors<c32>(usize, const c32*, usize, const c32*, usize, const c32*, usize, c32*, usize, c32*, Allocator*);
extern template void qz_complex_eigenvectors<c64>(usize, const c64*, usize, const c64*, usize, const c64*, usize, c64*, usize, c64*, Allocator*);

extern template void qz_complex_left_eigenvectors<c32>(usize, const c32*, usize, const c32*, usize, const c32*, usize, c32*, usize, Allocator*);
extern template void qz_complex_left_eigenvectors<c64>(usize, const c64*, usize, const c64*, usize, const c64*, usize, c64*, usize, Allocator*);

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

template <ComplexScalar C>
void qz_complex_left_eigenvectors(
    const C* aa,
    const C* bb,
    const C* q,
    usize n,
    C* w,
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

extern template void qz_complex_left_eigenvectors<c32>(const c32*, const c32*, const c32*, usize, c32*, Allocator*);
extern template void qz_complex_left_eigenvectors<c64>(const c64*, const c64*, const c64*, usize, c64*, Allocator*);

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
    if (n == 0) return bounds;
    usize* perm_ptr = perm.empty() ? nullptr : perm.data();
    lapack::balance_matrix(n, b.data(), n, permute, scale.data(), perm_ptr, &bounds.low, &bounds.high);
    return bounds;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<BalanceBounds> balance_matrix(
    bool permute,
    MutStridedMatRef<T> b,
    MutArrayRef<RealOf<T>> scale,
    MutArrayRef<usize> perm = {}
) noexcept {
    const usize n = b.rows();
    if (b.cols() != n || scale.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!perm.empty() && perm.size() < n) return Error{ErrorCode::InvalidArgument};
    BalanceBounds bounds{};
    if (n == 0) return bounds;
    usize ldb = 1;
    if (!detail::extract_col_major_lda(b.as_ref(), ldb)) return Error{ErrorCode::InvalidArgument};
    usize* perm_ptr = perm.empty() ? nullptr : perm.data();
    lapack::balance_matrix(n, b.data(), ldb, permute, scale.data(), perm_ptr, &bounds.low, &bounds.high);
    return bounds;
}

template <AnyMutMatView MB>
    requires(!IsSame<RemoveCvRef<MB>, MutMatRef<MatScalarOf<MB>>>) &&
            (!IsSame<RemoveCvRef<MB>, MutStridedMatRef<MatScalarOf<MB>>>)
[[nodiscard]] inline Result<BalanceBounds> balance_matrix(
    bool permute,
    MB b,
    MutArrayRef<RealOf<MatScalarOf<MB>>> scale,
    MutArrayRef<usize> perm = {}
) noexcept {
    using T = MatScalarOf<MB>;
    return balance_matrix<T>(permute, MutStridedMatRef<T>(b), scale, perm);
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

template <RealScalar R>
[[nodiscard]] inline Error eig_sym_generalized(
    StridedMatRef<R> a,
    StridedMatRef<ScalarOf<R>> b,
    MutStridedMatRef<ScalarOf<R>> v_out,
    MutArrayRef<ScalarOf<R>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || v_out.rows() != n || v_out.cols() != n || d_out.size() < n ||
        !detail::is_valid_mut_strided_mat(v_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b) &&
        detail::is_contiguous_col_major(v_out)) {
        if (!detail::eig_sym_generalized(a.data(), b.data(), n, v_out.data(), d_out.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<R> a_tmp;
    MutArrayRef<R> b_tmp;
    MutArrayRef<R> v_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, b_tmp) ||
        !detail::try_scratch_mat(scratch, n, n, v_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    if (!detail::eig_sym_generalized(a_tmp.data(), b_tmp.data(), n, v_tmp.data(), d_out.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(v_tmp.data(), v_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MV>
    requires RealScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MV>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error eig_sym_generalized(
    MA a,
    MB b,
    MV v_out,
    MutArrayRef<MatScalarOf<MA>> d_out,
    Allocator* alloc = nullptr
) {
    using R = MatScalarOf<MA>;
    return eig_sym_generalized<R>(StridedMatRef<R>(a), StridedMatRef<R>(b), MutStridedMatRef<R>(v_out), d_out, alloc);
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
    if (a.cols() != n || b.rows() != n || b.cols() != n || k > n || (k > 0 && (v_out.rows() != n || v_out.cols() < k)) ||
        d_out.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0 || k == 0) return Error::ok();
    if (!detail::eigs_sym_generalized_smallest_abs(a.data(), b.data(), n, k, v_out.data(), d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error eigs_sym_generalized_smallest_abs(
    StridedMatRef<R> a,
    StridedMatRef<ScalarOf<R>> b,
    usize k,
    MutStridedMatRef<ScalarOf<R>> v_out,
    MutArrayRef<ScalarOf<R>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || k > n ||
        (k > 0 && (v_out.rows() != n || v_out.cols() < k || !detail::is_valid_mut_strided_mat(v_out))) ||
        d_out.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0 || k == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b) &&
        detail::is_contiguous_col_major(v_out)) {
        if (!detail::eigs_sym_generalized_smallest_abs(a.data(), b.data(), n, k, v_out.data(), d_out.data(), alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<R> a_tmp;
    MutArrayRef<R> b_tmp;
    MutArrayRef<R> v_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, b_tmp) ||
        !detail::try_scratch_mat(scratch, n, k, v_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    if (!detail::eigs_sym_generalized_smallest_abs(a_tmp.data(), b_tmp.data(), n, k, v_tmp.data(), d_out.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    for (usize j = 0; j < k; ++j) {
        for (usize i = 0; i < n; ++i) v_out(i, j) = v_tmp[i + j * n];
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MV>
    requires RealScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MV>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error eigs_sym_generalized_smallest_abs(
    MA a,
    MB b,
    usize k,
    MV v_out,
    MutArrayRef<MatScalarOf<MA>> d_out,
    Allocator* alloc = nullptr
) {
    using R = MatScalarOf<MA>;
    return eigs_sym_generalized_smallest_abs<R>(
        StridedMatRef<R>(a), StridedMatRef<R>(b), k, MutStridedMatRef<R>(v_out), d_out, alloc
    );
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
    if (n == 0) return Error::ok();
    lapack::hess_reduce(n, h.data(), n, p_out.data(), n, alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hess_reduce(
    MutStridedMatRef<T> h,
    MutStridedMatRef<ScalarOf<T>> p_out,
    Allocator* alloc = nullptr
) {
    const usize n = h.rows();
    if (h.cols() != n || p_out.rows() != n || p_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldh = 1;
    usize ldp = 1;
    if (!detail::extract_col_major_lda(h.as_ref(), ldh) || !detail::extract_col_major_lda(p_out.as_ref(), ldp)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::hess_reduce(n, h.data(), ldh, p_out.data(), ldp, alloc);
    return Error::ok();
}

template <AnyMutMatView MH, AnyMutMatView MP>
    requires IsSame<MatScalarOf<MH>, MatScalarOf<MP>> &&
             (!(IsSame<RemoveCvRef<MH>, MutMatRef<MatScalarOf<MH>>> &&
                IsSame<RemoveCvRef<MP>, MutMatRef<MatScalarOf<MH>>>)) &&
             (!IsSame<RemoveCvRef<MH>, MutStridedMatRef<MatScalarOf<MH>>>)
[[nodiscard]] inline Error hess_reduce(MH h, MP p_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MH>;
    return hess_reduce<T>(MutStridedMatRef<T>(h), MutStridedMatRef<T>(p_out), alloc);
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
    if (n == 0) return Error::ok();
    lapack::ordschur_real(n, u.data(), n, t.data(), n, select.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error ordschur_real(
    ArrayRef<u8> select,
    MutStridedMatRef<R> u,
    MutStridedMatRef<ScalarOf<R>> t,
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldu = 1;
    usize ldt = 1;
    if (!detail::extract_col_major_lda(u.as_ref(), ldu) || !detail::extract_col_major_lda(t.as_ref(), ldt)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ordschur_real(n, u.data(), ldu, t.data(), ldt, select.data(), alloc);
    return Error::ok();
}

template <AnyMutMatView MU, AnyMutMatView MT>
    requires RealScalar<MatScalarOf<MU>> && IsSame<MatScalarOf<MU>, MatScalarOf<MT>> &&
             (!(IsSame<RemoveCvRef<MU>, MutMatRef<MatScalarOf<MU>>> &&
                IsSame<RemoveCvRef<MT>, MutMatRef<MatScalarOf<MU>>>)) &&
             (!IsSame<RemoveCvRef<MU>, MutStridedMatRef<MatScalarOf<MU>>>)
[[nodiscard]] inline Error ordschur_real(ArrayRef<u8> select, MU u, MT t, Allocator* alloc = nullptr) {
    using R = MatScalarOf<MU>;
    return ordschur_real<R>(select, MutStridedMatRef<R>(u), MutStridedMatRef<R>(t), alloc);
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
    if (n == 0) return Error::ok();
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
[[nodiscard]] inline Error schur_eigenvectors_real(
    StridedMatRef<R> u,
    StridedMatRef<ScalarOf<R>> t,
    MutArrayRef<ComplexOf<R>> evals,
    MutStridedMatRef<ComplexOf<R>> vl_out = {},
    MutStridedMatRef<ComplexOf<R>> vr_out = {},
    Allocator* alloc = nullptr
) {
    using C = ComplexOf<R>;
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || evals.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vl_out.empty() &&
        (vl_out.rows() != n || vl_out.cols() != n || !detail::is_valid_mut_strided_mat(vl_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vr_out.empty() &&
        (vr_out.rows() != n || vr_out.cols() != n || !detail::is_valid_mut_strided_mat(vr_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(u) && detail::is_contiguous_col_major(t) &&
        (vl_out.empty() || detail::is_contiguous_col_major(vl_out)) &&
        (vr_out.empty() || detail::is_contiguous_col_major(vr_out))) {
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
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<R> u_tmp;
    MutArrayRef<R> t_tmp;
    MutArrayRef<C> vl_tmp;
    MutArrayRef<C> vr_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, u_tmp) || !detail::try_scratch_mat(scratch, n, n, t_tmp) ||
        (!vl_out.empty() && !detail::try_scratch_mat(scratch, n, n, vl_tmp)) ||
        (!vr_out.empty() && !detail::try_scratch_mat(scratch, n, n, vr_tmp))) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(u, u_tmp.data());
    detail::pack_col_major(t, t_tmp.data());
    detail::schur_eigenvectors_real(
        u_tmp.data(),
        t_tmp.data(),
        n,
        vl_out.empty() ? nullptr : vl_tmp.data(),
        vr_out.empty() ? nullptr : vr_tmp.data(),
        evals.data(),
        alloc
    );
    if (!vl_out.empty()) detail::unpack_col_major(vl_tmp.data(), vl_out);
    if (!vr_out.empty()) detail::unpack_col_major(vr_tmp.data(), vr_out);
    return Error::ok();
}

template <AnyMatView MU, AnyMatView MT, AnyMutMatView MVL = MutStridedMatRef<ComplexOf<MatScalarOf<MU>>>, AnyMutMatView MVR = MutStridedMatRef<ComplexOf<MatScalarOf<MU>>>>
    requires RealScalar<MatScalarOf<MU>> && IsSame<MatScalarOf<MU>, MatScalarOf<MT>> &&
             IsSame<ComplexOf<MatScalarOf<MU>>, MatScalarOf<MVL>> &&
             IsSame<ComplexOf<MatScalarOf<MU>>, MatScalarOf<MVR>> &&
             (!(IsSame<RemoveCvRef<MU>, MatRef<MatScalarOf<MU>>> &&
                detail::ConvertibleTo<MT, MatRef<MatScalarOf<MU>>> &&
                IsSame<RemoveCvRef<MVL>, MutMatRef<ComplexOf<MatScalarOf<MU>>>> &&
                IsSame<RemoveCvRef<MVR>, MutMatRef<ComplexOf<MatScalarOf<MU>>>>)) &&
             (!IsSame<RemoveCvRef<MU>, StridedMatRef<MatScalarOf<MU>>>)
[[nodiscard]] inline Error schur_eigenvectors_real(
    MU u,
    MT t,
    MutArrayRef<ComplexOf<MatScalarOf<MU>>> evals,
    MVL vl_out = {},
    MVR vr_out = {},
    Allocator* alloc = nullptr
) {
    using R = MatScalarOf<MU>;
    using C = ComplexOf<R>;
    return schur_eigenvectors_real<R>(
        StridedMatRef<R>(u), StridedMatRef<R>(t), evals, MutStridedMatRef<C>(vl_out), MutStridedMatRef<C>(vr_out), alloc
    );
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
    if (n == 0) return Error::ok();
    detail::rsf2csf(ur.data(), tr.data(), n, uc.data(), tc.data());
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error rsf2csf(
    StridedMatRef<R> ur,
    StridedMatRef<ScalarOf<R>> tr,
    MutStridedMatRef<ComplexOf<R>> uc,
    MutStridedMatRef<ComplexOf<R>> tc,
    Allocator* alloc = nullptr
) {
    using C = ComplexOf<R>;
    const usize n = ur.rows();
    if (ur.cols() != n || tr.rows() != n || tr.cols() != n || uc.rows() != n || uc.cols() != n || tc.rows() != n ||
        tc.cols() != n || !detail::is_valid_mut_strided_mat(uc) || !detail::is_valid_mut_strided_mat(tc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(ur) && detail::is_contiguous_col_major(tr) &&
        detail::is_contiguous_col_major(uc) && detail::is_contiguous_col_major(tc)) {
        detail::rsf2csf(ur.data(), tr.data(), n, uc.data(), tc.data());
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<R> ur_tmp;
    MutArrayRef<R> tr_tmp;
    MutArrayRef<C> uc_tmp;
    MutArrayRef<C> tc_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, ur_tmp) || !detail::try_scratch_mat(scratch, n, n, tr_tmp) ||
        !detail::try_scratch_mat(scratch, n, n, uc_tmp) || !detail::try_scratch_mat(scratch, n, n, tc_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(ur, ur_tmp.data());
    detail::pack_col_major(tr, tr_tmp.data());
    detail::rsf2csf(ur_tmp.data(), tr_tmp.data(), n, uc_tmp.data(), tc_tmp.data());
    detail::unpack_col_major(uc_tmp.data(), uc);
    detail::unpack_col_major(tc_tmp.data(), tc);
    return Error::ok();
}

template <AnyMatView MUR, AnyMatView MTR, AnyMutMatView MUC, AnyMutMatView MTC>
    requires RealScalar<MatScalarOf<MUR>> && IsSame<MatScalarOf<MUR>, MatScalarOf<MTR>> &&
             IsSame<ComplexOf<MatScalarOf<MUR>>, MatScalarOf<MUC>> &&
             IsSame<ComplexOf<MatScalarOf<MUR>>, MatScalarOf<MTC>> &&
             (!(IsSame<RemoveCvRef<MUR>, MatRef<MatScalarOf<MUR>>> &&
                detail::ConvertibleTo<MTR, MatRef<MatScalarOf<MUR>>> &&
                IsSame<RemoveCvRef<MUC>, MutMatRef<ComplexOf<MatScalarOf<MUR>>>> &&
                IsSame<RemoveCvRef<MTC>, MutMatRef<ComplexOf<MatScalarOf<MUR>>>>)) &&
             (!IsSame<RemoveCvRef<MUR>, StridedMatRef<MatScalarOf<MUR>>>)
[[nodiscard]] inline Error rsf2csf(MUR ur, MTR tr, MUC uc, MTC tc, Allocator* alloc = nullptr) {
    using R = MatScalarOf<MUR>;
    using C = ComplexOf<R>;
    return rsf2csf<R>(
        StridedMatRef<R>(ur), StridedMatRef<R>(tr), MutStridedMatRef<C>(uc), MutStridedMatRef<C>(tc), alloc
    );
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
    if (n == 0) return Error::ok();
    if (!detail::cdf2rdf(v.data(), d.data(), n, vr.data(), dr.data())) {
        return Error{ErrorCode::InvalidData};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error cdf2rdf(
    StridedMatRef<ComplexOf<R>> v,
    StridedMatRef<ComplexOf<R>> d,
    MutStridedMatRef<R> vr,
    MutStridedMatRef<ScalarOf<R>> dr,
    Allocator* alloc = nullptr
) {
    using C = ComplexOf<R>;
    const usize n = v.rows();
    if (v.cols() != n || d.rows() != n || d.cols() != n || vr.rows() != n || vr.cols() != n || dr.rows() != n ||
        dr.cols() != n || !detail::is_valid_mut_strided_mat(vr) || !detail::is_valid_mut_strided_mat(dr)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(v) && detail::is_contiguous_col_major(d) &&
        detail::is_contiguous_col_major(vr) && detail::is_contiguous_col_major(dr)) {
        if (!detail::cdf2rdf(v.data(), d.data(), n, vr.data(), dr.data())) {
            return Error{ErrorCode::InvalidData};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<C> v_tmp;
    MutArrayRef<C> d_tmp;
    MutArrayRef<R> vr_tmp;
    MutArrayRef<R> dr_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, v_tmp) || !detail::try_scratch_mat(scratch, n, n, d_tmp) ||
        !detail::try_scratch_mat(scratch, n, n, vr_tmp) || !detail::try_scratch_mat(scratch, n, n, dr_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(v, v_tmp.data());
    detail::pack_col_major(d, d_tmp.data());
    if (!detail::cdf2rdf(v_tmp.data(), d_tmp.data(), n, vr_tmp.data(), dr_tmp.data())) {
        return Error{ErrorCode::InvalidData};
    }
    detail::unpack_col_major(vr_tmp.data(), vr);
    detail::unpack_col_major(dr_tmp.data(), dr);
    return Error::ok();
}

template <AnyMatView MV, AnyMatView MD, AnyMutMatView MVR, AnyMutMatView MDR>
    requires RealScalar<MatScalarOf<MVR>> && IsSame<MatScalarOf<MVR>, MatScalarOf<MDR>> &&
             IsSame<ComplexOf<MatScalarOf<MVR>>, MatScalarOf<MV>> &&
             IsSame<ComplexOf<MatScalarOf<MVR>>, MatScalarOf<MD>> &&
             (!(IsSame<RemoveCvRef<MVR>, MutMatRef<MatScalarOf<MVR>>> &&
                IsSame<RemoveCvRef<MDR>, MutMatRef<MatScalarOf<MVR>>> &&
                detail::ConvertibleTo<MV, MatRef<ComplexOf<MatScalarOf<MVR>>>> &&
                detail::ConvertibleTo<MD, MatRef<ComplexOf<MatScalarOf<MVR>>>>)) &&
             (!IsSame<RemoveCvRef<MVR>, MutStridedMatRef<MatScalarOf<MVR>>>)
[[nodiscard]] inline Error cdf2rdf(MV v, MD d, MVR vr, MDR dr, Allocator* alloc = nullptr) {
    using R = MatScalarOf<MVR>;
    using C = ComplexOf<R>;
    return cdf2rdf<R>(
        StridedMatRef<C>(v), StridedMatRef<C>(d), MutStridedMatRef<R>(vr), MutStridedMatRef<R>(dr), alloc
    );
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
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) t_out(i, j) = a(i, j);
    }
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
    if (n == 0) return Error::ok();
    lapack::ordschur_complex(n, u.data(), n, t.data(), n, select.data(), alloc);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error ordschur_complex(
    ArrayRef<u8> select,
    MutStridedMatRef<C> u,
    MutStridedMatRef<ScalarOf<C>> t,
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldu = 1;
    usize ldt = 1;
    if (!detail::extract_col_major_lda(u.as_ref(), ldu) || !detail::extract_col_major_lda(t.as_ref(), ldt)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ordschur_complex(n, u.data(), ldu, t.data(), ldt, select.data(), alloc);
    return Error::ok();
}

template <AnyMutMatView MU, AnyMutMatView MT>
    requires ComplexScalar<MatScalarOf<MU>> && IsSame<MatScalarOf<MU>, MatScalarOf<MT>> &&
             (!(IsSame<RemoveCvRef<MU>, MutMatRef<MatScalarOf<MU>>> &&
                IsSame<RemoveCvRef<MT>, MutMatRef<MatScalarOf<MU>>>)) &&
             (!IsSame<RemoveCvRef<MU>, MutStridedMatRef<MatScalarOf<MU>>>)
[[nodiscard]] inline Error ordschur_complex(ArrayRef<u8> select, MU u, MT t, Allocator* alloc = nullptr) {
    using C = MatScalarOf<MU>;
    return ordschur_complex<C>(select, MutStridedMatRef<C>(u), MutStridedMatRef<C>(t), alloc);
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
    if (n == 0) return Error::ok();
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

template <ComplexScalar C>
[[nodiscard]] inline Error schur_eigenvectors_complex(
    StridedMatRef<C> u,
    StridedMatRef<ScalarOf<C>> t,
    MutArrayRef<ScalarOf<C>> evals,
    MutStridedMatRef<ScalarOf<C>> vl_out = {},
    MutStridedMatRef<ScalarOf<C>> vr_out = {},
    Allocator* alloc = nullptr
) {
    const usize n = u.rows();
    if (u.cols() != n || t.rows() != n || t.cols() != n || evals.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vl_out.empty() &&
        (vl_out.rows() != n || vl_out.cols() != n || !detail::is_valid_mut_strided_mat(vl_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vr_out.empty() &&
        (vr_out.rows() != n || vr_out.cols() != n || !detail::is_valid_mut_strided_mat(vr_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(u) && detail::is_contiguous_col_major(t) &&
        (vl_out.empty() || detail::is_contiguous_col_major(vl_out)) &&
        (vr_out.empty() || detail::is_contiguous_col_major(vr_out))) {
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
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<C> u_tmp;
    MutArrayRef<C> t_tmp;
    MutArrayRef<C> vl_tmp;
    MutArrayRef<C> vr_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, u_tmp) || !detail::try_scratch_mat(scratch, n, n, t_tmp) ||
        (!vl_out.empty() && !detail::try_scratch_mat(scratch, n, n, vl_tmp)) ||
        (!vr_out.empty() && !detail::try_scratch_mat(scratch, n, n, vr_tmp))) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(u, u_tmp.data());
    detail::pack_col_major(t, t_tmp.data());
    detail::schur_eigenvectors_complex(
        u_tmp.data(),
        t_tmp.data(),
        n,
        vl_out.empty() ? nullptr : vl_tmp.data(),
        vr_out.empty() ? nullptr : vr_tmp.data(),
        evals.data(),
        alloc
    );
    if (!vl_out.empty()) detail::unpack_col_major(vl_tmp.data(), vl_out);
    if (!vr_out.empty()) detail::unpack_col_major(vr_tmp.data(), vr_out);
    return Error::ok();
}

template <AnyMatView MU, AnyMatView MT, AnyMutMatView MVL = MutStridedMatRef<MatScalarOf<MU>>, AnyMutMatView MVR = MutStridedMatRef<MatScalarOf<MU>>>
    requires ComplexScalar<MatScalarOf<MU>> && IsSame<MatScalarOf<MU>, MatScalarOf<MT>> &&
             IsSame<MatScalarOf<MU>, MatScalarOf<MVL>> && IsSame<MatScalarOf<MU>, MatScalarOf<MVR>> &&
             (!(IsSame<RemoveCvRef<MU>, MatRef<MatScalarOf<MU>>> &&
                detail::ConvertibleTo<MT, MatRef<MatScalarOf<MU>>> &&
                IsSame<RemoveCvRef<MVL>, MutMatRef<MatScalarOf<MU>>> &&
                IsSame<RemoveCvRef<MVR>, MutMatRef<MatScalarOf<MU>>>)) &&
             (!IsSame<RemoveCvRef<MU>, StridedMatRef<MatScalarOf<MU>>>)
[[nodiscard]] inline Error schur_eigenvectors_complex(
    MU u,
    MT t,
    MutArrayRef<MatScalarOf<MU>> evals,
    MVL vl_out = {},
    MVR vr_out = {},
    Allocator* alloc = nullptr
) {
    using C = MatScalarOf<MU>;
    return schur_eigenvectors_complex<C>(
        StridedMatRef<C>(u), StridedMatRef<C>(t), evals, MutStridedMatRef<C>(vl_out), MutStridedMatRef<C>(vr_out), alloc
    );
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

template <LinalgScalar T>
[[nodiscard]] inline Error eig_general(
    StridedMatRef<T> a,
    MutArrayRef<ComplexOf<T>> evals,
    MutStridedMatRef<ComplexOf<T>> vl_out = {},
    MutStridedMatRef<ComplexOf<T>> vr_out = {},
    Allocator* alloc = nullptr
) {
    using C = ComplexOf<T>;
    const usize n = a.rows();
    if (a.cols() != n || evals.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!vl_out.empty() &&
        (vl_out.rows() != n || vl_out.cols() != n || !detail::is_valid_mut_strided_mat(vl_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!vr_out.empty() &&
        (vr_out.rows() != n || vr_out.cols() != n || !detail::is_valid_mut_strided_mat(vr_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && (vl_out.empty() || detail::is_contiguous_col_major(vl_out)) &&
        (vr_out.empty() || detail::is_contiguous_col_major(vr_out))) {
        C* vl_ptr = vl_out.empty() ? nullptr : vl_out.data();
        C* vr_ptr = vr_out.empty() ? nullptr : vr_out.data();
        if (!detail::eig_general(a.data(), n, evals.data(), vl_ptr, vr_ptr, alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<C> vl_tmp;
    MutArrayRef<C> vr_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) ||
        (!vl_out.empty() && !detail::try_scratch_mat(scratch, n, n, vl_tmp)) ||
        (!vr_out.empty() && !detail::try_scratch_mat(scratch, n, n, vr_tmp))) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (!detail::eig_general(
            a_tmp.data(),
            n,
            evals.data(),
            vl_out.empty() ? nullptr : vl_tmp.data(),
            vr_out.empty() ? nullptr : vr_tmp.data(),
            alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    if (!vl_out.empty()) detail::unpack_col_major(vl_tmp.data(), vl_out);
    if (!vr_out.empty()) detail::unpack_col_major(vr_tmp.data(), vr_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MVL = MutMatRef<ComplexOf<MatScalarOf<MA>>>, AnyMutMatView MVR = MutMatRef<ComplexOf<MatScalarOf<MA>>>>
    requires IsSame<ComplexOf<MatScalarOf<MA>>, MatScalarOf<MVL>> &&
             IsSame<ComplexOf<MatScalarOf<MA>>, MatScalarOf<MVR>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MVL>, MutMatRef<ComplexOf<MatScalarOf<MA>>>> &&
                IsSame<RemoveCvRef<MVR>, MutMatRef<ComplexOf<MatScalarOf<MA>>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error eig_general(
    MA a,
    MutArrayRef<ComplexOf<MatScalarOf<MA>>> evals,
    MVL vl_out = {},
    MVR vr_out = {},
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    using C = ComplexOf<T>;
    return eig_general<T>(
        StridedMatRef<T>(a), evals, MutStridedMatRef<C>(vl_out), MutStridedMatRef<C>(vr_out), alloc
    );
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
    if (n == 0) return Error::ok();
    if (!lapack::qz_real(n, a.data(), n, b.data(), n, aa_out.data(), n, bb_out.data(), n, q_out.data(), n,
                         z_out.data(), n, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error qz_real(
    StridedMatRef<R> a,
    StridedMatRef<ScalarOf<R>> b,
    MutStridedMatRef<ScalarOf<R>> aa_out,
    MutStridedMatRef<ScalarOf<R>> bb_out,
    MutStridedMatRef<ScalarOf<R>> q_out,
    MutStridedMatRef<ScalarOf<R>> z_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || aa_out.rows() != n || aa_out.cols() != n ||
        bb_out.rows() != n || bb_out.cols() != n || q_out.rows() != n || q_out.cols() != n || z_out.rows() != n ||
        z_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    usize ldaa = 1;
    usize ldbb = 1;
    usize ldq = 1;
    usize ldz = 1;
    if (!detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(b, ldb) ||
        !detail::extract_col_major_lda(aa_out.as_ref(), ldaa) ||
        !detail::extract_col_major_lda(bb_out.as_ref(), ldbb) || !detail::extract_col_major_lda(q_out.as_ref(), ldq) ||
        !detail::extract_col_major_lda(z_out.as_ref(), ldz)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::qz_real(n, a.data(), lda, b.data(), ldb, aa_out.data(), ldaa, bb_out.data(), ldbb, q_out.data(), ldq,
                         z_out.data(), ldz, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MAA, AnyMutMatView MBB, AnyMutMatView MQ, AnyMutMatView MZ>
    requires RealScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MAA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MBB>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MQ>> && IsSame<MatScalarOf<MA>, MatScalarOf<MZ>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MAA>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MBB>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MZ>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error qz_real(MA a, MB b, MAA aa_out, MBB bb_out, MQ q_out, MZ z_out, Allocator* alloc = nullptr) {
    using R = MatScalarOf<MA>;
    return qz_real<R>(
        StridedMatRef<R>(a),
        StridedMatRef<R>(b),
        MutStridedMatRef<R>(aa_out),
        MutStridedMatRef<R>(bb_out),
        MutStridedMatRef<R>(q_out),
        MutStridedMatRef<R>(z_out),
        alloc
    );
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
    if (n == 0) return Error::ok();
    lapack::ordqz_real(n, aa.data(), n, bb.data(), n, q.data(), n, z.data(), n, select.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error ordqz_real(
    ArrayRef<u8> select,
    MutStridedMatRef<R> aa,
    MutStridedMatRef<ScalarOf<R>> bb,
    MutStridedMatRef<ScalarOf<R>> q,
    MutStridedMatRef<ScalarOf<R>> z,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || q.rows() != n || q.cols() != n || z.rows() != n ||
        z.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldaa = 1;
    usize ldbb = 1;
    usize ldq = 1;
    usize ldz = 1;
    if (!detail::extract_col_major_lda(aa.as_ref(), ldaa) || !detail::extract_col_major_lda(bb.as_ref(), ldbb) ||
        !detail::extract_col_major_lda(q.as_ref(), ldq) || !detail::extract_col_major_lda(z.as_ref(), ldz)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ordqz_real(n, aa.data(), ldaa, bb.data(), ldbb, q.data(), ldq, z.data(), ldz, select.data(), alloc);
    return Error::ok();
}

template <AnyMutMatView MAA, AnyMutMatView MBB, AnyMutMatView MQ, AnyMutMatView MZ>
    requires RealScalar<MatScalarOf<MAA>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MBB>> &&
             IsSame<MatScalarOf<MAA>, MatScalarOf<MQ>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MZ>> &&
             (!(IsSame<RemoveCvRef<MAA>, MutMatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MBB>, MutMatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MZ>, MutMatRef<MatScalarOf<MAA>>>)) &&
             (!IsSame<RemoveCvRef<MAA>, MutStridedMatRef<MatScalarOf<MAA>>>)
[[nodiscard]] inline Error ordqz_real(ArrayRef<u8> select, MAA aa, MBB bb, MQ q, MZ z, Allocator* alloc = nullptr) {
    using R = MatScalarOf<MAA>;
    return ordqz_real<R>(
        select, MutStridedMatRef<R>(aa), MutStridedMatRef<R>(bb), MutStridedMatRef<R>(q), MutStridedMatRef<R>(z), alloc
    );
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
    if (n == 0) return Error::ok();
    lapack::qz_real_eigenvectors(n, aa.data(), n, bb.data(), n, z.data(), n, v_out.data(), n, evals_out.data(), alloc);
    return Error::ok();
}

template <RealScalar R>
[[nodiscard]] inline Error qz_real_eigenvectors(
    StridedMatRef<R> aa,
    StridedMatRef<ScalarOf<R>> bb,
    StridedMatRef<ScalarOf<R>> z,
    MutStridedMatRef<ComplexOf<R>> v_out,
    MutArrayRef<ComplexOf<R>> evals_out,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || z.rows() != n || z.cols() != n || v_out.rows() != n ||
        v_out.cols() != n || evals_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldaa = 1;
    usize ldbb = 1;
    usize ldz = 1;
    usize ldv = 1;
    if (!detail::extract_col_major_lda(aa, ldaa) || !detail::extract_col_major_lda(bb, ldbb) ||
        !detail::extract_col_major_lda(z, ldz) || !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qz_real_eigenvectors(
        n, aa.data(), ldaa, bb.data(), ldbb, z.data(), ldz, v_out.data(), ldv, evals_out.data(), alloc
    );
    return Error::ok();
}

template <AnyMatView MAA, AnyMatView MBB, AnyMatView MZ, AnyMutMatView MV>
    requires RealScalar<MatScalarOf<MAA>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MBB>> &&
             IsSame<MatScalarOf<MAA>, MatScalarOf<MZ>> && IsSame<ComplexOf<MatScalarOf<MAA>>, MatScalarOf<MV>> &&
             (!(IsSame<RemoveCvRef<MAA>, MatRef<MatScalarOf<MAA>>> &&
                detail::ConvertibleTo<MBB, MatRef<MatScalarOf<MAA>>> &&
                detail::ConvertibleTo<MZ, MatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MV>, MutMatRef<ComplexOf<MatScalarOf<MAA>>>>)) &&
             (!IsSame<RemoveCvRef<MAA>, StridedMatRef<MatScalarOf<MAA>>>)
[[nodiscard]] inline Error qz_real_eigenvectors(
    MAA aa,
    MBB bb,
    MZ z,
    MV v_out,
    MutArrayRef<ComplexOf<MatScalarOf<MAA>>> evals_out,
    Allocator* alloc = nullptr
) {
    using R = MatScalarOf<MAA>;
    using C = ComplexOf<R>;
    return qz_real_eigenvectors<R>(
        StridedMatRef<R>(aa), StridedMatRef<R>(bb), StridedMatRef<R>(z), MutStridedMatRef<C>(v_out), evals_out, alloc
    );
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
    if (n == 0) return Error::ok();
    if (!lapack::qz_complex(n, a.data(), n, b.data(), n, aa_out.data(), n, bb_out.data(), n, q_out.data(), n,
                            z_out.data(), n, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error qz_complex(
    StridedMatRef<C> a,
    StridedMatRef<ScalarOf<C>> b,
    MutStridedMatRef<ScalarOf<C>> aa_out,
    MutStridedMatRef<ScalarOf<C>> bb_out,
    MutStridedMatRef<ScalarOf<C>> q_out,
    MutStridedMatRef<ScalarOf<C>> z_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || aa_out.rows() != n || aa_out.cols() != n ||
        bb_out.rows() != n || bb_out.cols() != n || q_out.rows() != n || q_out.cols() != n || z_out.rows() != n ||
        z_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    usize ldaa = 1;
    usize ldbb = 1;
    usize ldq = 1;
    usize ldz = 1;
    if (!detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(b, ldb) ||
        !detail::extract_col_major_lda(aa_out.as_ref(), ldaa) ||
        !detail::extract_col_major_lda(bb_out.as_ref(), ldbb) || !detail::extract_col_major_lda(q_out.as_ref(), ldq) ||
        !detail::extract_col_major_lda(z_out.as_ref(), ldz)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::qz_complex(n, a.data(), lda, b.data(), ldb, aa_out.data(), ldaa, bb_out.data(), ldbb, q_out.data(),
                            ldq, z_out.data(), ldz, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MAA, AnyMutMatView MBB, AnyMutMatView MQ, AnyMutMatView MZ>
    requires ComplexScalar<MatScalarOf<MA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MAA>> && IsSame<MatScalarOf<MA>, MatScalarOf<MBB>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MQ>> && IsSame<MatScalarOf<MA>, MatScalarOf<MZ>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MAA>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MBB>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MZ>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error qz_complex(
    MA a,
    MB b,
    MAA aa_out,
    MBB bb_out,
    MQ q_out,
    MZ z_out,
    Allocator* alloc = nullptr
) {
    using C = MatScalarOf<MA>;
    return qz_complex<C>(
        StridedMatRef<C>(a),
        StridedMatRef<C>(b),
        MutStridedMatRef<C>(aa_out),
        MutStridedMatRef<C>(bb_out),
        MutStridedMatRef<C>(q_out),
        MutStridedMatRef<C>(z_out),
        alloc
    );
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
    if (n == 0) return Error::ok();
    lapack::ordqz_complex(n, aa.data(), n, bb.data(), n, q.data(), n, z.data(), n, select.data(), alloc);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error ordqz_complex(
    ArrayRef<u8> select,
    MutStridedMatRef<C> aa,
    MutStridedMatRef<ScalarOf<C>> bb,
    MutStridedMatRef<ScalarOf<C>> q,
    MutStridedMatRef<ScalarOf<C>> z,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || q.rows() != n || q.cols() != n || z.rows() != n ||
        z.cols() != n || select.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldaa = 1;
    usize ldbb = 1;
    usize ldq = 1;
    usize ldz = 1;
    if (!detail::extract_col_major_lda(aa.as_ref(), ldaa) || !detail::extract_col_major_lda(bb.as_ref(), ldbb) ||
        !detail::extract_col_major_lda(q.as_ref(), ldq) || !detail::extract_col_major_lda(z.as_ref(), ldz)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ordqz_complex(n, aa.data(), ldaa, bb.data(), ldbb, q.data(), ldq, z.data(), ldz, select.data(), alloc);
    return Error::ok();
}

template <AnyMutMatView MAA, AnyMutMatView MBB, AnyMutMatView MQ, AnyMutMatView MZ>
    requires ComplexScalar<MatScalarOf<MAA>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MBB>> &&
             IsSame<MatScalarOf<MAA>, MatScalarOf<MQ>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MZ>> &&
             (!(IsSame<RemoveCvRef<MAA>, MutMatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MBB>, MutMatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MZ>, MutMatRef<MatScalarOf<MAA>>>)) &&
             (!IsSame<RemoveCvRef<MAA>, MutStridedMatRef<MatScalarOf<MAA>>>)
[[nodiscard]] inline Error ordqz_complex(ArrayRef<u8> select, MAA aa, MBB bb, MQ q, MZ z, Allocator* alloc = nullptr) {
    using C = MatScalarOf<MAA>;
    return ordqz_complex<C>(
        select, MutStridedMatRef<C>(aa), MutStridedMatRef<C>(bb), MutStridedMatRef<C>(q), MutStridedMatRef<C>(z), alloc
    );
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
    if (n == 0) return Error::ok();
    lapack::qz_complex_eigenvectors(n, aa.data(), n, bb.data(), n, z.data(), n, v_out.data(), n, evals_out.data(),
                                    alloc);
    return Error::ok();
}

template <ComplexScalar C>
[[nodiscard]] inline Error qz_complex_eigenvectors(
    StridedMatRef<C> aa,
    StridedMatRef<ScalarOf<C>> bb,
    StridedMatRef<ScalarOf<C>> z,
    MutStridedMatRef<ScalarOf<C>> v_out,
    MutArrayRef<ScalarOf<C>> evals_out,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || z.rows() != n || z.cols() != n || v_out.rows() != n ||
        v_out.cols() != n || evals_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    usize ldaa = 1;
    usize ldbb = 1;
    usize ldz = 1;
    usize ldv = 1;
    if (!detail::extract_col_major_lda(aa, ldaa) || !detail::extract_col_major_lda(bb, ldbb) ||
        !detail::extract_col_major_lda(z, ldz) || !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qz_complex_eigenvectors(
        n, aa.data(), ldaa, bb.data(), ldbb, z.data(), ldz, v_out.data(), ldv, evals_out.data(), alloc
    );
    return Error::ok();
}

template <AnyMatView MAA, AnyMatView MBB, AnyMatView MZ, AnyMutMatView MV>
    requires ComplexScalar<MatScalarOf<MAA>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MBB>> &&
             IsSame<MatScalarOf<MAA>, MatScalarOf<MZ>> && IsSame<MatScalarOf<MAA>, MatScalarOf<MV>> &&
             (!(IsSame<RemoveCvRef<MAA>, MatRef<MatScalarOf<MAA>>> &&
                detail::ConvertibleTo<MBB, MatRef<MatScalarOf<MAA>>> &&
                detail::ConvertibleTo<MZ, MatRef<MatScalarOf<MAA>>> &&
                IsSame<RemoveCvRef<MV>, MutMatRef<MatScalarOf<MAA>>>)) &&
             (!IsSame<RemoveCvRef<MAA>, StridedMatRef<MatScalarOf<MAA>>>)
[[nodiscard]] inline Error qz_complex_eigenvectors(
    MAA aa,
    MBB bb,
    MZ z,
    MV v_out,
    MutArrayRef<MatScalarOf<MAA>> evals_out,
    Allocator* alloc = nullptr
) {
    using C = MatScalarOf<MAA>;
    return qz_complex_eigenvectors<C>(
        StridedMatRef<C>(aa), StridedMatRef<C>(bb), StridedMatRef<C>(z), MutStridedMatRef<C>(v_out), evals_out, alloc
    );
}

template <ComplexScalar C>
[[nodiscard]] inline Error qz_complex_left_eigenvectors(
    MatRef<C> aa,
    MatRef<ScalarOf<C>> bb,
    MatRef<ScalarOf<C>> q,
    MutMatRef<ScalarOf<C>> w_out,
    Allocator* alloc = nullptr
) {
    const usize n = aa.rows();
    if (aa.cols() != n || bb.rows() != n || bb.cols() != n || q.rows() != n || q.cols() != n || w_out.rows() != n ||
        w_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    lapack::qz_complex_left_eigenvectors(n, aa.data(), n, bb.data(), n, q.data(), n, w_out.data(), n, alloc);
    return Error::ok();
}

} // namespace keel::linalg
