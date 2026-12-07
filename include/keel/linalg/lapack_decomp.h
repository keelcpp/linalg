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
// Low-Level Column-Major LAPACK Orthogonal Decompositions, Least Squares & SVD
// ============================================================================

template <LinalgScalar T>
void householder_gen(usize n, T& alpha, T* x, isize incx, T& tau) noexcept;

template <LinalgScalar T>
void qr_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void qr_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void qr_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void lq_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void lq_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void lq_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void ql_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void ql_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void ql_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void rq_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void rq_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void rq_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void rz_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
void rz_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    usize l,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void qr_pivoted_factor(usize m, usize n, T* a, usize lda, usize* perm, T* tau, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool lstsq(
    MatrixTranspose trans,
    usize m,
    usize n,
    usize nrhs,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool lstsq_pivoted(
    usize m,
    usize n,
    usize nrhs,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    RealOf<T> rcond,
    usize* rank_out,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool lstsq_svd(
    usize m,
    usize n,
    usize nrhs,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    RealOf<T> rcond,
    RealOf<T>* singular_values,
    usize* rank_out,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void bidiag_factor(
    usize m,
    usize n,
    T* a,
    usize lda,
    RealOf<T>* d,
    RealOf<T>* e,
    T* tauq,
    T* taup,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool svd(
    SvdJob job,
    usize m,
    usize n,
    T* a,
    usize lda,
    RealOf<T>* s,
    T* u,
    usize ldu,
    T* v,
    usize ldv,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void svd_jacobi_inplace(
    usize m,
    usize n,
    T* a,
    usize lda,
    T* v,
    usize ldv,
    RealOf<T>* s,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void qr_update(
    usize m,
    usize n,
    const T* u,
    isize incu,
    const T* v,
    isize incv,
    T* q,
    usize ldq,
    T* r_mat,
    usize ldr,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool cholesky_update(
    usize n,
    T* r_mat,
    usize ldr,
    const T* x,
    isize incx,
    bool downdate,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] usize rref(
    usize m,
    usize n,
    T* a,
    usize lda,
    RealOf<T> tol = as<RealOf<T>>(-1),
    usize* pivot_cols = nullptr
) noexcept;

extern template void householder_gen<f32>(usize, f32&, f32*, isize, f32&) noexcept;
extern template void householder_gen<f64>(usize, f64&, f64*, isize, f64&) noexcept;
extern template void householder_gen<c32>(usize, c32&, c32*, isize, c32&) noexcept;
extern template void householder_gen<c64>(usize, c64&, c64*, isize, c64&) noexcept;

extern template void qr_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
extern template void qr_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
extern template void qr_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
extern template void qr_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

extern template void qr_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
extern template void qr_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
extern template void qr_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
extern template void qr_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

extern template void qr_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
extern template void qr_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
extern template void qr_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
extern template void qr_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

extern template void lq_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
extern template void lq_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
extern template void lq_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
extern template void lq_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

extern template void lq_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
extern template void lq_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
extern template void lq_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
extern template void lq_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

extern template void lq_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
extern template void lq_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
extern template void lq_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
extern template void lq_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

extern template void ql_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
extern template void ql_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
extern template void ql_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
extern template void ql_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

extern template void ql_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
extern template void ql_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
extern template void ql_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
extern template void ql_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

extern template void ql_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
extern template void ql_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
extern template void ql_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
extern template void ql_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

extern template void rq_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
extern template void rq_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
extern template void rq_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
extern template void rq_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

extern template void rq_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
extern template void rq_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
extern template void rq_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
extern template void rq_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

extern template void rq_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
extern template void rq_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
extern template void rq_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
extern template void rq_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

extern template void rz_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
extern template void rz_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
extern template void rz_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
extern template void rz_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

extern template void rz_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
extern template void rz_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
extern template void rz_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
extern template void rz_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

extern template void qr_pivoted_factor<f32>(usize, usize, f32*, usize, usize*, f32*, Allocator*);
extern template void qr_pivoted_factor<f64>(usize, usize, f64*, usize, usize*, f64*, Allocator*);
extern template void qr_pivoted_factor<c32>(usize, usize, c32*, usize, usize*, c32*, Allocator*);
extern template void qr_pivoted_factor<c64>(usize, usize, c64*, usize, usize*, c64*, Allocator*);

extern template bool lstsq<f32>(MatrixTranspose, usize, usize, usize, f32*, usize, f32*, usize, Allocator*);
extern template bool lstsq<f64>(MatrixTranspose, usize, usize, usize, f64*, usize, f64*, usize, Allocator*);
extern template bool lstsq<c32>(MatrixTranspose, usize, usize, usize, c32*, usize, c32*, usize, Allocator*);
extern template bool lstsq<c64>(MatrixTranspose, usize, usize, usize, c64*, usize, c64*, usize, Allocator*);

extern template bool lstsq_pivoted<f32>(usize, usize, usize, f32*, usize, f32*, usize, f32, usize*, Allocator*);
extern template bool lstsq_pivoted<f64>(usize, usize, usize, f64*, usize, f64*, usize, f64, usize*, Allocator*);
extern template bool lstsq_pivoted<c32>(usize, usize, usize, c32*, usize, c32*, usize, f32, usize*, Allocator*);
extern template bool lstsq_pivoted<c64>(usize, usize, usize, c64*, usize, c64*, usize, f64, usize*, Allocator*);

extern template bool lstsq_svd<f32>(usize, usize, usize, f32*, usize, f32*, usize, f32, f32*, usize*, Allocator*);
extern template bool lstsq_svd<f64>(usize, usize, usize, f64*, usize, f64*, usize, f64, f64*, usize*, Allocator*);
extern template bool lstsq_svd<c32>(usize, usize, usize, c32*, usize, c32*, usize, f32, f32*, usize*, Allocator*);
extern template bool lstsq_svd<c64>(usize, usize, usize, c64*, usize, c64*, usize, f64, f64*, usize*, Allocator*);

extern template void bidiag_factor<f32>(usize, usize, f32*, usize, f32*, f32*, f32*, f32*, Allocator*);
extern template void bidiag_factor<f64>(usize, usize, f64*, usize, f64*, f64*, f64*, f64*, Allocator*);
extern template void bidiag_factor<c32>(usize, usize, c32*, usize, f32*, f32*, c32*, c32*, Allocator*);
extern template void bidiag_factor<c64>(usize, usize, c64*, usize, f64*, f64*, c64*, c64*, Allocator*);

extern template bool svd<f32>(SvdJob, usize, usize, f32*, usize, f32*, f32*, usize, f32*, usize, Allocator*);
extern template bool svd<f64>(SvdJob, usize, usize, f64*, usize, f64*, f64*, usize, f64*, usize, Allocator*);
extern template bool svd<c32>(SvdJob, usize, usize, c32*, usize, f32*, c32*, usize, c32*, usize, Allocator*);
extern template bool svd<c64>(SvdJob, usize, usize, c64*, usize, f64*, c64*, usize, c64*, usize, Allocator*);

extern template void svd_jacobi_inplace<f32>(usize, usize, f32*, usize, f32*, usize, f32*, Allocator*);
extern template void svd_jacobi_inplace<f64>(usize, usize, f64*, usize, f64*, usize, f64*, Allocator*);
extern template void svd_jacobi_inplace<c32>(usize, usize, c32*, usize, c32*, usize, f32*, Allocator*);
extern template void svd_jacobi_inplace<c64>(usize, usize, c64*, usize, c64*, usize, f64*, Allocator*);

extern template void qr_update<f32>(usize, usize, const f32*, isize, const f32*, isize, f32*, usize, f32*, usize, Allocator*);
extern template void qr_update<f64>(usize, usize, const f64*, isize, const f64*, isize, f64*, usize, f64*, usize, Allocator*);
extern template void qr_update<c32>(usize, usize, const c32*, isize, const c32*, isize, c32*, usize, c32*, usize, Allocator*);
extern template void qr_update<c64>(usize, usize, const c64*, isize, const c64*, isize, c64*, usize, c64*, usize, Allocator*);

extern template bool cholesky_update<f32>(usize, f32*, usize, const f32*, isize, bool, Allocator*);
extern template bool cholesky_update<f64>(usize, f64*, usize, const f64*, isize, bool, Allocator*);
extern template bool cholesky_update<c32>(usize, c32*, usize, const c32*, isize, bool, Allocator*);
extern template bool cholesky_update<c64>(usize, c64*, usize, const c64*, isize, bool, Allocator*);

extern template usize rref<f32>(usize, usize, f32*, usize, f32, usize*) noexcept;
extern template usize rref<f64>(usize, usize, f64*, usize, f64, usize*) noexcept;
extern template usize rref<c32>(usize, usize, c32*, usize, f32, usize*) noexcept;
extern template usize rref<c64>(usize, usize, c64*, usize, f64, usize*) noexcept;

} // namespace keel::linalg::lapack

namespace keel::linalg::detail {

template <LinalgScalar T>
void qr_householder(const T* a, usize m, usize n, T* q, T* r_out, Allocator* alloc = nullptr);

template <LinalgScalar T>
void qr_pivoted(const T* a, usize m, usize n, T* q, T* r_out, usize* perm, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool lstsq_packed(const T* a, usize m, usize n, const T* b, usize nrhs, T* x, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool lstsq_pivoted_packed(
    const T* a,
    usize m,
    usize n,
    const T* b,
    usize nrhs,
    T* x,
    RealOf<T> rcond = as<RealOf<T>>(-1),
    usize* rank_out = nullptr,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool lstsq_svd_packed(
    const T* a,
    usize m,
    usize n,
    const T* b,
    usize nrhs,
    T* x,
    RealOf<T> rcond = as<RealOf<T>>(-1),
    usize* rank_out = nullptr,
    RealOf<T>* singular_values = nullptr,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool svd_packed(
    SvdJob job,
    const T* a,
    usize m,
    usize n,
    T* u,
    RealOf<T>* s,
    T* v,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void svd_jacobi_inplace(T* a, usize m, usize n, T* v, RealOf<T>* s, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool gsvd_values(
    const T* a,
    usize m,
    const T* b,
    usize p,
    usize n,
    RealOf<T>* sigmas,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool gsvd_full(
    const T* a,
    usize m,
    const T* b,
    usize p,
    usize n,
    T* u,
    T* v,
    T* x,
    RealOf<T>* c,
    RealOf<T>* s,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void qr_update(usize m, usize n, const T* u, const T* v, T* q, T* r_mat, Allocator* alloc = nullptr);

template <LinalgScalar T>
void qr_insert_col(
    const T* q_in,
    const T* r_in,
    usize m,
    usize n,
    usize col,
    const T* x,
    T* q_out,
    T* r_out,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void qr_delete_col(const T* q_in, const T* r_in, usize m, usize n, usize col, T* q_out, T* r_out) noexcept;

template <LinalgScalar T>
void qr_insert_row(
    const T* q_in,
    const T* r_in,
    usize m,
    usize n,
    usize row,
    const T* x,
    T* q_out,
    T* r_out
) noexcept;

template <LinalgScalar T>
void qr_delete_row(
    const T* q_in,
    const T* r_in,
    usize m,
    usize n,
    usize row,
    T* q_out,
    T* r_out,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool cholesky_update(T* r_mat, usize n, const T* x, bool downdate, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] usize rref(T* a, usize m, usize n, RealOf<T> tol = as<RealOf<T>>(-1), usize* pivot_cols = nullptr) noexcept;

template <RealScalar R>
[[nodiscard]] NnlsStats lsqnonneg(
    const R* c,
    usize m,
    usize n,
    const R* d,
    R* x,
    R* residual = nullptr,
    Allocator* alloc = nullptr
);

extern template void qr_householder<f32>(const f32*, usize, usize, f32*, f32*, Allocator*);
extern template void qr_householder<f64>(const f64*, usize, usize, f64*, f64*, Allocator*);
extern template void qr_householder<c32>(const c32*, usize, usize, c32*, c32*, Allocator*);
extern template void qr_householder<c64>(const c64*, usize, usize, c64*, c64*, Allocator*);

extern template void qr_pivoted<f32>(const f32*, usize, usize, f32*, f32*, usize*, Allocator*);
extern template void qr_pivoted<f64>(const f64*, usize, usize, f64*, f64*, usize*, Allocator*);
extern template void qr_pivoted<c32>(const c32*, usize, usize, c32*, c32*, usize*, Allocator*);
extern template void qr_pivoted<c64>(const c64*, usize, usize, c64*, c64*, usize*, Allocator*);

extern template bool lstsq_packed<f32>(const f32*, usize, usize, const f32*, usize, f32*, Allocator*);
extern template bool lstsq_packed<f64>(const f64*, usize, usize, const f64*, usize, f64*, Allocator*);
extern template bool lstsq_packed<c32>(const c32*, usize, usize, const c32*, usize, c32*, Allocator*);
extern template bool lstsq_packed<c64>(const c64*, usize, usize, const c64*, usize, c64*, Allocator*);

extern template bool lstsq_pivoted_packed<f32>(const f32*, usize, usize, const f32*, usize, f32*, f32, usize*, Allocator*);
extern template bool lstsq_pivoted_packed<f64>(const f64*, usize, usize, const f64*, usize, f64*, f64, usize*, Allocator*);
extern template bool lstsq_pivoted_packed<c32>(const c32*, usize, usize, const c32*, usize, c32*, f32, usize*, Allocator*);
extern template bool lstsq_pivoted_packed<c64>(const c64*, usize, usize, const c64*, usize, c64*, f64, usize*, Allocator*);

extern template bool lstsq_svd_packed<f32>(const f32*, usize, usize, const f32*, usize, f32*, f32, usize*, f32*, Allocator*);
extern template bool lstsq_svd_packed<f64>(const f64*, usize, usize, const f64*, usize, f64*, f64, usize*, f64*, Allocator*);
extern template bool lstsq_svd_packed<c32>(const c32*, usize, usize, const c32*, usize, c32*, f32, usize*, f32*, Allocator*);
extern template bool lstsq_svd_packed<c64>(const c64*, usize, usize, const c64*, usize, c64*, f64, usize*, f64*, Allocator*);

extern template bool svd_packed<f32>(SvdJob, const f32*, usize, usize, f32*, f32*, f32*, Allocator*);
extern template bool svd_packed<f64>(SvdJob, const f64*, usize, usize, f64*, f64*, f64*, Allocator*);
extern template bool svd_packed<c32>(SvdJob, const c32*, usize, usize, c32*, f32*, c32*, Allocator*);
extern template bool svd_packed<c64>(SvdJob, const c64*, usize, usize, c64*, f64*, c64*, Allocator*);

extern template void svd_jacobi_inplace<f32>(f32*, usize, usize, f32*, f32*, Allocator*);
extern template void svd_jacobi_inplace<f64>(f64*, usize, usize, f64*, f64*, Allocator*);
extern template void svd_jacobi_inplace<c32>(c32*, usize, usize, c32*, f32*, Allocator*);
extern template void svd_jacobi_inplace<c64>(c64*, usize, usize, c64*, f64*, Allocator*);

extern template bool gsvd_values<f32>(const f32*, usize, const f32*, usize, usize, f32*, Allocator*);
extern template bool gsvd_values<f64>(const f64*, usize, const f64*, usize, usize, f64*, Allocator*);
extern template bool gsvd_values<c32>(const c32*, usize, const c32*, usize, usize, f32*, Allocator*);
extern template bool gsvd_values<c64>(const c64*, usize, const c64*, usize, usize, f64*, Allocator*);

extern template bool gsvd_full<f32>(const f32*, usize, const f32*, usize, usize, f32*, f32*, f32*, f32*, f32*, Allocator*);
extern template bool gsvd_full<f64>(const f64*, usize, const f64*, usize, usize, f64*, f64*, f64*, f64*, f64*, Allocator*);
extern template bool gsvd_full<c32>(const c32*, usize, const c32*, usize, usize, c32*, c32*, c32*, f32*, f32*, Allocator*);
extern template bool gsvd_full<c64>(const c64*, usize, const c64*, usize, usize, c64*, c64*, c64*, f64*, f64*, Allocator*);

extern template void qr_update<f32>(usize, usize, const f32*, const f32*, f32*, f32*, Allocator*);
extern template void qr_update<f64>(usize, usize, const f64*, const f64*, f64*, f64*, Allocator*);
extern template void qr_update<c32>(usize, usize, const c32*, const c32*, c32*, c32*, Allocator*);
extern template void qr_update<c64>(usize, usize, const c64*, const c64*, c64*, c64*, Allocator*);

extern template void qr_insert_col<f32>(const f32*, const f32*, usize, usize, usize, const f32*, f32*, f32*, Allocator*);
extern template void qr_insert_col<f64>(const f64*, const f64*, usize, usize, usize, const f64*, f64*, f64*, Allocator*);
extern template void qr_insert_col<c32>(const c32*, const c32*, usize, usize, usize, const c32*, c32*, c32*, Allocator*);
extern template void qr_insert_col<c64>(const c64*, const c64*, usize, usize, usize, const c64*, c64*, c64*, Allocator*);

extern template void qr_delete_col<f32>(const f32*, const f32*, usize, usize, usize, f32*, f32*) noexcept;
extern template void qr_delete_col<f64>(const f64*, const f64*, usize, usize, usize, f64*, f64*) noexcept;
extern template void qr_delete_col<c32>(const c32*, const c32*, usize, usize, usize, c32*, c32*) noexcept;
extern template void qr_delete_col<c64>(const c64*, const c64*, usize, usize, usize, c64*, c64*) noexcept;

extern template void qr_insert_row<f32>(const f32*, const f32*, usize, usize, usize, const f32*, f32*, f32*) noexcept;
extern template void qr_insert_row<f64>(const f64*, const f64*, usize, usize, usize, const f64*, f64*, f64*) noexcept;
extern template void qr_insert_row<c32>(const c32*, const c32*, usize, usize, usize, const c32*, c32*, c32*) noexcept;
extern template void qr_insert_row<c64>(const c64*, const c64*, usize, usize, usize, const c64*, c64*, c64*) noexcept;

extern template void qr_delete_row<f32>(const f32*, const f32*, usize, usize, usize, f32*, f32*, Allocator*);
extern template void qr_delete_row<f64>(const f64*, const f64*, usize, usize, usize, f64*, f64*, Allocator*);
extern template void qr_delete_row<c32>(const c32*, const c32*, usize, usize, usize, c32*, c32*, Allocator*);
extern template void qr_delete_row<c64>(const c64*, const c64*, usize, usize, usize, c64*, c64*, Allocator*);

extern template bool cholesky_update<f32>(f32*, usize, const f32*, bool, Allocator*);
extern template bool cholesky_update<f64>(f64*, usize, const f64*, bool, Allocator*);
extern template bool cholesky_update<c32>(c32*, usize, const c32*, bool, Allocator*);
extern template bool cholesky_update<c64>(c64*, usize, const c64*, bool, Allocator*);

extern template usize rref<f32>(f32*, usize, usize, f32, usize*) noexcept;
extern template usize rref<f64>(f64*, usize, usize, f64, usize*) noexcept;
extern template usize rref<c32>(c32*, usize, usize, f32, usize*) noexcept;
extern template usize rref<c64>(c64*, usize, usize, f64, usize*) noexcept;

extern template NnlsStats lsqnonneg<f32>(const f32*, usize, usize, const f32*, f32*, f32*, Allocator*);
extern template NnlsStats lsqnonneg<f64>(const f64*, usize, usize, const f64*, f64*, f64*, Allocator*);

} // namespace keel::linalg::detail

namespace keel::linalg {

// ============================================================================
// Safe Application-Level Orthogonal Decompositions, Least Squares & SVD
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline HouseholderReflector<T> householder_gen(ScalarOf<T> alpha, MutArrayRef<T> x) noexcept {
    HouseholderReflector<T> out{alpha, T{}};
    lapack::householder_gen(x.size() + 1, out.beta, x.data(), 1, out.tau);
    return out;
}

template <LinalgScalar T>
[[nodiscard]] inline HouseholderReflector<T> householder_gen(ScalarOf<T> alpha, MutStridedVecRef<T> x) noexcept {
    HouseholderReflector<T> out{alpha, T{}};
    const isize incx = x.empty() ? isize{1} : as<isize>(x.stride(0));
    lapack::householder_gen(x.size() + 1, out.beta, x.data(), incx, out.tau);
    return out;
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_factor(MutMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    lapack::qr_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_factor(MutStridedMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qr_factor(a.rows(), a.cols(), a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    if (k > a.cols() || a.cols() > a.rows() || tau.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qr_generate(a.rows(), a.cols(), k, a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (k > a.cols() || a.cols() > a.rows() || tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qr_generate(a.rows(), a.cols(), k, a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (a.rows() != q_dim || a.cols() < k || k > q_dim) return Error{ErrorCode::InvalidArgument};
    lapack::qr_multiply(side, trans, c.rows(), c.cols(), k, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    usize lda = 1;
    usize ldc = 1;
    if (a.rows() != q_dim || a.cols() < k || k > q_dim || !detail::extract_col_major_lda(a, lda) ||
        !detail::extract_col_major_lda(c.as_ref(), ldc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qr_multiply(side, trans, c.rows(), c.cols(), k, a.data(), lda, tau.data(), c.data(), ldc, alloc);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error qr_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return qr_multiply<T>(StridedMatRef<T>(a), tau, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_factor(MutMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    lapack::lq_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_factor(MutStridedMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::lq_factor(a.rows(), a.cols(), a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    if (k > a.rows() || a.rows() > a.cols() || tau.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::lq_generate(a.rows(), a.cols(), k, a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (k > a.rows() || a.rows() > a.cols() || tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::lq_generate(a.rows(), a.cols(), k, a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (a.cols() != q_dim || a.rows() < k || k > q_dim) return Error{ErrorCode::InvalidArgument};
    lapack::lq_multiply(side, trans, c.rows(), c.cols(), k, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lq_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    usize lda = 1;
    usize ldc = 1;
    if (a.cols() != q_dim || a.rows() < k || k > q_dim || !detail::extract_col_major_lda(a, lda) ||
        !detail::extract_col_major_lda(c.as_ref(), ldc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::lq_multiply(side, trans, c.rows(), c.cols(), k, a.data(), lda, tau.data(), c.data(), ldc, alloc);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error lq_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lq_multiply<T>(StridedMatRef<T>(a), tau, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_factor(MutMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    lapack::ql_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_factor(MutStridedMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ql_factor(a.rows(), a.cols(), a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    if (k > a.cols() || a.cols() > a.rows() || tau.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ql_generate(a.rows(), a.cols(), k, a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (k > a.cols() || a.cols() > a.rows() || tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ql_generate(a.rows(), a.cols(), k, a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (a.rows() != q_dim || a.cols() < k || k > q_dim) return Error{ErrorCode::InvalidArgument};
    lapack::ql_multiply(side, trans, c.rows(), c.cols(), k, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ql_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    usize lda = 1;
    usize ldc = 1;
    if (a.rows() != q_dim || a.cols() < k || k > q_dim || !detail::extract_col_major_lda(a, lda) ||
        !detail::extract_col_major_lda(c.as_ref(), ldc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::ql_multiply(side, trans, c.rows(), c.cols(), k, a.data(), lda, tau.data(), c.data(), ldc, alloc);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ql_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return ql_multiply<T>(StridedMatRef<T>(a), tau, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_factor(MutMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (tau.size() < k) return Error{ErrorCode::InvalidArgument};
    lapack::rq_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_factor(MutStridedMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::rq_factor(a.rows(), a.cols(), a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    if (k > a.rows() || a.rows() > a.cols() || tau.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::rq_generate(a.rows(), a.cols(), k, a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_generate(
    ArrayRef<ScalarOf<T>> tau,
    usize k,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (k > a.rows() || a.rows() > a.cols() || tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::rq_generate(a.rows(), a.cols(), k, a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (a.cols() != q_dim || a.rows() < k || k > q_dim) return Error{ErrorCode::InvalidArgument};
    lapack::rq_multiply(side, trans, c.rows(), c.cols(), k, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rq_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize q_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    usize lda = 1;
    usize ldc = 1;
    if (a.cols() != q_dim || a.rows() < k || k > q_dim || !detail::extract_col_major_lda(a, lda) ||
        !detail::extract_col_major_lda(c.as_ref(), ldc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::rq_multiply(side, trans, c.rows(), c.cols(), k, a.data(), lda, tau.data(), c.data(), ldc, alloc);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error rq_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return rq_multiply<T>(StridedMatRef<T>(a), tau, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_factor(MutMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    if (a.rows() > a.cols() || tau.size() < a.rows()) return Error{ErrorCode::InvalidArgument};
    lapack::rz_factor(a.rows(), a.cols(), a.data(), a.rows(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_factor(MutStridedMatRef<T> a, MutArrayRef<ScalarOf<T>> tau, Allocator* alloc = nullptr) {
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (a.rows() > a.cols() || tau.size() < a.rows() || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::rz_factor(a.rows(), a.cols(), a.data(), lda, tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    usize l,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize z_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    if (k + l > z_dim || a.rows() < k || a.cols() < z_dim) return Error{ErrorCode::InvalidArgument};
    lapack::rz_multiply(side, trans, c.rows(), c.cols(), k, l, a.data(), a.rows(), tau.data(), c.data(), c.rows(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_multiply(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize z_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    if (tau.size() > z_dim) return Error{ErrorCode::InvalidArgument};
    return rz_multiply(a, tau, z_dim - tau.size(), side, trans, c, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    usize l,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize z_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    const usize k = tau.size();
    usize lda = 1;
    usize ldc = 1;
    if (k + l > z_dim || a.rows() < k || a.cols() < z_dim || !detail::extract_col_major_lda(a, lda) ||
        !detail::extract_col_major_lda(c.as_ref(), ldc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::rz_multiply(side, trans, c.rows(), c.cols(), k, l, a.data(), lda, tau.data(), c.data(), ldc, alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error rz_multiply(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> c,
    Allocator* alloc = nullptr
) {
    if (c.empty()) return Error::ok();
    const usize z_dim = (side == MatrixSide::Left) ? c.rows() : c.cols();
    if (tau.size() > z_dim) return Error{ErrorCode::InvalidArgument};
    return rz_multiply(a, tau, z_dim - tau.size(), side, trans, c, alloc);
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error rz_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    usize l,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return rz_multiply<T>(StridedMatRef<T>(a), tau, l, side, trans, MutStridedMatRef<T>(c), alloc);
}

template <AnyMatView MA, AnyMutMatView MC>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MC>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MC, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error rz_multiply(
    MA a,
    ArrayRef<MatScalarOf<MA>> tau,
    MatrixSide side,
    MatrixTranspose trans,
    MC c,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return rz_multiply<T>(StridedMatRef<T>(a), tau, side, trans, MutStridedMatRef<T>(c), alloc);
}

/// Full Householder QR decomposition `A = Q * R` (`Q` is `m x m`, `R` is `m x n`).
template <LinalgScalar T>
[[nodiscard]] inline Error qr_householder(
    MatRef<T> a,
    MutMatRef<ScalarOf<T>> q_out,
    MutMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (r_out.rows() != m || r_out.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (!q_out.empty() && (q_out.rows() != m || q_out.cols() != m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    detail::qr_householder(a.data(), m, n, q_out.empty() ? nullptr : q_out.data(), r_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_householder(
    StridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> q_out,
    MutStridedMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (r_out.rows() != m || r_out.cols() != n || !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!q_out.empty() && (q_out.rows() != m || q_out.cols() != m || !detail::is_valid_mut_strided_mat(q_out))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && (q_out.empty() || detail::is_contiguous_col_major(q_out)) &&
        detail::is_contiguous_col_major(r_out)) {
        detail::qr_householder(a.data(), m, n, q_out.empty() ? nullptr : q_out.data(), r_out.data(), alloc);
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> r_tmp;
    MutArrayRef<T> q_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, m, n, r_tmp) ||
        (!q_out.empty() && !detail::try_scratch_mat(scratch, m, m, q_tmp))) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::qr_householder(a_tmp.data(), m, n, q_out.empty() ? nullptr : q_tmp.data(), r_tmp.data(), alloc);
    if (!q_out.empty()) detail::unpack_col_major(q_tmp.data(), q_out);
    detail::unpack_col_major(r_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MQ = MutStridedMatRef<MatScalarOf<MA>>, AnyMutMatView MR = MutStridedMatRef<MatScalarOf<MA>>>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MQ>> && IsSame<MatScalarOf<MA>, MatScalarOf<MR>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MR>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error qr_householder(MA a, MQ q_out, MR r_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return qr_householder<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(q_out), MutStridedMatRef<T>(r_out), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_pivoted_factor(
    MutMatRef<T> a,
    MutArrayRef<usize> perm,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (perm.size() < a.cols() || tau.size() < k) return Error{ErrorCode::InvalidArgument};
    lapack::qr_pivoted_factor(a.rows(), a.cols(), a.data(), a.rows(), perm.data(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_pivoted_factor(
    MutStridedMatRef<T> a,
    MutArrayRef<usize> perm,
    MutArrayRef<ScalarOf<T>> tau,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (perm.size() < a.cols() || tau.size() < k || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::qr_pivoted_factor(a.rows(), a.cols(), a.data(), lda, perm.data(), tau.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_pivoted(
    MatRef<T> a,
    MutMatRef<ScalarOf<T>> q_out,
    MutMatRef<ScalarOf<T>> r_out,
    MutArrayRef<usize> perm,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (q_out.rows() != m || q_out.cols() != m || r_out.rows() != m || r_out.cols() != n || perm.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    detail::qr_pivoted(a.data(), m, n, q_out.data(), r_out.data(), perm.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_pivoted(
    StridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> q_out,
    MutStridedMatRef<ScalarOf<T>> r_out,
    MutArrayRef<usize> perm,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (q_out.rows() != m || q_out.cols() != m || r_out.rows() != m || r_out.cols() != n || perm.size() < n ||
        !detail::is_valid_mut_strided_mat(q_out) || !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(q_out) &&
        detail::is_contiguous_col_major(r_out)) {
        detail::qr_pivoted(a.data(), m, n, q_out.data(), r_out.data(), perm.data(), alloc);
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> q_tmp;
    MutArrayRef<T> r_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, m, m, q_tmp) ||
        !detail::try_scratch_mat(scratch, m, n, r_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::qr_pivoted(a_tmp.data(), m, n, q_tmp.data(), r_tmp.data(), perm.data(), alloc);
    detail::unpack_col_major(q_tmp.data(), q_out);
    detail::unpack_col_major(r_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MQ, AnyMutMatView MR>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MQ>> && IsSame<MatScalarOf<MA>, MatScalarOf<MR>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MR>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error qr_pivoted(
    MA a,
    MQ q_out,
    MR r_out,
    MutArrayRef<usize> perm,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return qr_pivoted<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(q_out), MutStridedMatRef<T>(r_out), perm, alloc);
}

/// Linear least-squares solver `min_X ||A * X - B||_F`.
template <LinalgScalar T>
[[nodiscard]] inline Error lstsq(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MutMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || b.cols() == 0) return Error::ok();
    if (!detail::lstsq_packed(a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lstsq(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutStridedMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize nrhs = b.cols();
    if (b.rows() != m || x.rows() != n || x.cols() != nrhs) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || nrhs == 0) return Error::ok();
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, m, nrhs, b_tmp) ||
        !detail::try_scratch_mat(scratch, n, nrhs, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) a_tmp[i + j * m] = a(i, j);
    }
    for (usize j = 0; j < nrhs; ++j) {
        for (usize i = 0; i < m; ++i) b_tmp[i + j * m] = b(i, j);
    }
    if (!detail::lstsq_packed(a_tmp.data(), m, n, b_tmp.data(), nrhs, x_tmp.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    for (usize j = 0; j < nrhs; ++j) {
        for (usize i = 0; i < n; ++i) x(i, j) = x_tmp[i + j * n];
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MX, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error lstsq(MA a, MB b, MX x, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return lstsq<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), MutStridedMatRef<T>(x), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lstsq(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    MutArrayRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (!detail::lstsq_packed(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lstsq(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    MutArrayRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (b.size() != m || x.size() != n) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp)) return Error{ErrorCode::Overflow};
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) a_tmp[i + j * m] = a(i, j);
    }
    if (!detail::lstsq_packed(a_tmp.data(), m, n, b.data(), 1, x.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error lstsq(
    MA a,
    ArrayRef<MatScalarOf<MA>> b,
    MutArrayRef<MatScalarOf<MA>> x,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq<T>(StridedMatRef<T>(a), b, x, alloc);
}

/// Rank-revealing QRCP least-squares solver; returns effective numerical rank.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || b.cols() == 0) return usize{0};
    usize rank = 0;
    if (!detail::lstsq_pivoted_packed(a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), rcond, &rank, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MutMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    return lstsq_pivoted(a, b, as<RealOf<T>>(-1), x, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutArrayRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return usize{0};
    usize rank = 0;
    if (!detail::lstsq_pivoted_packed(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), rcond, &rank, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    MutArrayRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    return lstsq_pivoted(a, b, as<RealOf<T>>(-1), x, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutStridedMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize nrhs = b.cols();
    if (b.rows() != m || x.rows() != n || x.cols() != nrhs || !detail::is_valid_mut_strided_mat(x)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || nrhs == 0) return usize{0};
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b) &&
        detail::is_contiguous_col_major(x)) {
        usize rank = 0;
        if (!detail::lstsq_pivoted_packed(a.data(), m, n, b.data(), nrhs, x.data(), rcond, &rank, alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return rank;
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, m, nrhs, b_tmp) ||
        !detail::try_scratch_mat(scratch, n, nrhs, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    usize rank = 0;
    if (!detail::lstsq_pivoted_packed(a_tmp.data(), m, n, b_tmp.data(), nrhs, x_tmp.data(), rcond, &rank, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_col_major(x_tmp.data(), x);
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutStridedMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    return lstsq_pivoted(a, b, as<RealOf<T>>(-1), x, alloc);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MA a,
    MB b,
    RealOf<MatScalarOf<MA>> rcond,
    MX x,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq_pivoted<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), rcond, MutStridedMatRef<T>(x), alloc);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_pivoted(MA a, MB b, MX x, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return lstsq_pivoted<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), as<RealOf<T>>(-1), MutStridedMatRef<T>(x), alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutStridedVecRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    if (b.size() != m || x.size() != n || !detail::is_valid_mut_strided_vec(x)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return usize{0};
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_vec(b) && detail::is_contiguous_vec(x)) {
        usize rank = 0;
        if (!detail::lstsq_pivoted_packed(a.data(), m, n, b.data(), 1, x.data(), rcond, &rank, alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return rank;
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_slice(scratch, m, b_tmp) ||
        !detail::try_scratch_slice(scratch, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_vec(b, b_tmp.data());
    usize rank = 0;
    if (!detail::lstsq_pivoted_packed(a_tmp.data(), m, n, b_tmp.data(), 1, x_tmp.data(), rcond, &rank, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_vec(x_tmp.data(), x);
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> b,
    MutStridedVecRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    return lstsq_pivoted(a, b, as<RealOf<T>>(-1), x, alloc);
}

template <AnyMatView MA, AnyVecView VB, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VB>> && IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<VB, ArrayRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<VX>, MutArrayRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_pivoted(
    MA a,
    VB b,
    RealOf<MatScalarOf<MA>> rcond,
    VX x,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq_pivoted<T>(StridedMatRef<T>(a), StridedVecRef<T>(b), rcond, MutStridedVecRef<T>(x), alloc);
}

template <AnyMatView MA, AnyVecView VB, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VB>> && IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<VB, ArrayRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<VX>, MutArrayRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_pivoted(MA a, VB b, VX x, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return lstsq_pivoted<T>(
        StridedMatRef<T>(a), StridedVecRef<T>(b), as<RealOf<T>>(-1), MutStridedVecRef<T>(x), alloc
    );
}

/// Minimum-norm SVD least-squares solver; returns effective numerical rank.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutMatRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!singular_values.empty() && singular_values.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || b.cols() == 0) return usize{0};
    usize rank = 0;
    RealOf<T>* s_ptr = singular_values.empty() ? nullptr : singular_values.data();
    if (!detail::lstsq_svd_packed(
            a.data(), a.rows(), a.cols(), b.data(), b.cols(), x.data(), rcond, &rank, s_ptr, alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MutMatRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    return lstsq_svd(a, b, as<RealOf<T>>(-1), x, singular_values, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutArrayRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    if (b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (!singular_values.empty() && singular_values.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return usize{0};
    usize rank = 0;
    RealOf<T>* s_ptr = singular_values.empty() ? nullptr : singular_values.data();
    if (!detail::lstsq_svd_packed(a.data(), a.rows(), a.cols(), b.data(), 1, x.data(), rcond, &rank, s_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    MutArrayRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    return lstsq_svd(a, b, as<RealOf<T>>(-1), x, singular_values, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutStridedMatRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize nrhs = b.cols();
    const usize min_mn = (m < n) ? m : n;
    if (b.rows() != m || x.rows() != n || x.cols() != nrhs || !detail::is_valid_mut_strided_mat(x)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!singular_values.empty() && singular_values.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || nrhs == 0) return usize{0};
    RealOf<T>* s_ptr = singular_values.empty() ? nullptr : singular_values.data();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b) &&
        detail::is_contiguous_col_major(x)) {
        usize rank = 0;
        if (!detail::lstsq_svd_packed(a.data(), m, n, b.data(), nrhs, x.data(), rcond, &rank, s_ptr, alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return rank;
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, m, nrhs, b_tmp) ||
        !detail::try_scratch_mat(scratch, n, nrhs, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    usize rank = 0;
    if (!detail::lstsq_svd_packed(a_tmp.data(), m, n, b_tmp.data(), nrhs, x_tmp.data(), rcond, &rank, s_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_col_major(x_tmp.data(), x);
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutStridedMatRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    return lstsq_svd(a, b, as<RealOf<T>>(-1), x, singular_values, alloc);
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_svd(
    MA a,
    MB b,
    RealOf<MatScalarOf<MA>> rcond,
    MX x,
    MutArrayRef<RealOf<MatScalarOf<MA>>> singular_values = {},
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq_svd<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), rcond, MutStridedMatRef<T>(x), singular_values, alloc
    );
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_svd(
    MA a,
    MB b,
    MX x,
    MutArrayRef<RealOf<MatScalarOf<MA>>> singular_values = {},
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq_svd<T>(
        StridedMatRef<T>(a), StridedMatRef<T>(b), as<RealOf<T>>(-1), MutStridedMatRef<T>(x), singular_values, alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> b,
    RealOf<T> rcond,
    MutStridedVecRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize min_mn = (m < n) ? m : n;
    if (b.size() != m || x.size() != n || !detail::is_valid_mut_strided_vec(x)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!singular_values.empty() && singular_values.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return usize{0};
    RealOf<T>* s_ptr = singular_values.empty() ? nullptr : singular_values.data();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_vec(b) && detail::is_contiguous_vec(x)) {
        usize rank = 0;
        if (!detail::lstsq_svd_packed(a.data(), m, n, b.data(), 1, x.data(), rcond, &rank, s_ptr, alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return rank;
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> x_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_slice(scratch, m, b_tmp) ||
        !detail::try_scratch_slice(scratch, n, x_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_vec(b, b_tmp.data());
    usize rank = 0;
    if (!detail::lstsq_svd_packed(a_tmp.data(), m, n, b_tmp.data(), 1, x_tmp.data(), rcond, &rank, s_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_vec(x_tmp.data(), x);
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> lstsq_svd(
    StridedMatRef<T> a,
    StridedVecRef<ScalarOf<T>> b,
    MutStridedVecRef<ScalarOf<T>> x,
    MutArrayRef<RealOf<T>> singular_values = {},
    Allocator* alloc = nullptr
) {
    return lstsq_svd(a, b, as<RealOf<T>>(-1), x, singular_values, alloc);
}

template <AnyMatView MA, AnyVecView VB, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VB>> && IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<VB, ArrayRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<VX>, MutArrayRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_svd(
    MA a,
    VB b,
    RealOf<MatScalarOf<MA>> rcond,
    VX x,
    MutArrayRef<RealOf<MatScalarOf<MA>>> singular_values = {},
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq_svd<T>(
        StridedMatRef<T>(a), StridedVecRef<T>(b), rcond, MutStridedVecRef<T>(x), singular_values, alloc
    );
}

template <AnyMatView MA, AnyVecView VB, AnyMutVecView VX>
    requires IsSame<MatScalarOf<MA>, VecScalarOf<VB>> && IsSame<MatScalarOf<MA>, VecScalarOf<VX>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<VB, ArrayRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<VX>, MutArrayRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> lstsq_svd(
    MA a,
    VB b,
    VX x,
    MutArrayRef<RealOf<MatScalarOf<MA>>> singular_values = {},
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return lstsq_svd<T>(
        StridedMatRef<T>(a), StridedVecRef<T>(b), as<RealOf<T>>(-1), MutStridedVecRef<T>(x), singular_values, alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error bidiag_factor(
    MutMatRef<T> a,
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<RealOf<T>> e,
    MutArrayRef<ScalarOf<T>> tauq,
    MutArrayRef<ScalarOf<T>> taup,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    const usize sub = (k > 1) ? (k - 1) : 0;
    if (d.size() < k || e.size() < sub || tauq.size() < k || taup.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::bidiag_factor(a.rows(), a.cols(), a.data(), a.rows(), d.data(), e.data(), tauq.data(), taup.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error bidiag_factor(
    MutStridedMatRef<T> a,
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<RealOf<T>> e,
    MutArrayRef<ScalarOf<T>> tauq,
    MutArrayRef<ScalarOf<T>> taup,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return Error::ok();
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    const usize sub = (k > 1) ? (k - 1) : 0;
    usize lda = 1;
    if (d.size() < k || e.size() < sub || tauq.size() < k || taup.size() < k ||
        !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::bidiag_factor(a.rows(), a.cols(), a.data(), lda, d.data(), e.data(), tauq.data(), taup.data(), alloc);
    return Error::ok();
}

/// Singular Value Decomposition `A = U * diag(S) * V^H` (columns of `V` are right singular vectors).
template <LinalgScalar T>
[[nodiscard]] inline Error svd(
    MatRef<T> a,
    SvdJob job,
    MutMatRef<ScalarOf<T>> u_out,
    MutArrayRef<RealOf<T>> s_out,
    MutMatRef<ScalarOf<T>> v_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize k = (m < n) ? m : n;
    if (s_out.size() < k) return Error{ErrorCode::InvalidArgument};
    if (job == SvdJob::All) {
        if (u_out.rows() != m || u_out.cols() != m || v_out.rows() != n || v_out.cols() != n) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else if (job == SvdJob::Thin) {
        if (u_out.rows() != m || u_out.cols() != k || v_out.rows() != n || v_out.cols() != k) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    if (m == 0 || n == 0) return Error::ok();
    T* u_ptr = (job == SvdJob::None) ? nullptr : u_out.data();
    T* v_ptr = (job == SvdJob::None) ? nullptr : v_out.data();
    if (!detail::svd_packed(job, a.data(), m, n, u_ptr, s_out.data(), v_ptr, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error svd(
    StridedMatRef<T> a,
    SvdJob job,
    MutStridedMatRef<ScalarOf<T>> u_out,
    MutArrayRef<RealOf<T>> s_out,
    MutStridedMatRef<ScalarOf<T>> v_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize k = (m < n) ? m : n;
    if (s_out.size() < k) return Error{ErrorCode::InvalidArgument};
    usize ldu = 1;
    usize ldv = 1;
    if (job == SvdJob::All) {
        if (u_out.rows() != m || u_out.cols() != m || v_out.rows() != n || v_out.cols() != n) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!detail::extract_col_major_lda(u_out.as_ref(), ldu) ||
            !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else if (job == SvdJob::Thin) {
        if (u_out.rows() != m || u_out.cols() != k || v_out.rows() != n || v_out.cols() != k) {
            return Error{ErrorCode::InvalidArgument};
        }
        if (!detail::extract_col_major_lda(u_out.as_ref(), ldu) ||
            !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    if (m == 0 || n == 0) return Error::ok();
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp)) return Error{ErrorCode::Overflow};
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) a_tmp[i + j * m] = a(i, j);
    }
    T* u_ptr = (job == SvdJob::None) ? nullptr : u_out.data();
    T* v_ptr = (job == SvdJob::None) ? nullptr : v_out.data();
    if (!lapack::svd(job, m, n, a_tmp.data(), m, s_out.data(), u_ptr, ldu, v_ptr, ldv, alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MU, AnyMutMatView MV>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MU>> && IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MU, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<MV, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error svd(
    MA a,
    SvdJob job,
    MU u_out,
    MutArrayRef<RealOf<MatScalarOf<MA>>> s_out,
    MV v_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return svd<T>(StridedMatRef<T>(a), job, MutStridedMatRef<T>(u_out), s_out, MutStridedMatRef<T>(v_out), alloc);
}

/// Singular values only (`SvdJob::None`).
template <LinalgScalar T>
[[nodiscard]] inline Error svd_values(
    MatRef<T> a,
    MutArrayRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (s_out.size() < k) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (!detail::svd_packed(
            SvdJob::None, a.data(), a.rows(), a.cols(), static_cast<T*>(nullptr), s_out.data(), static_cast<T*>(nullptr), alloc
        )) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error svd_values(
    StridedMatRef<T> a,
    MutArrayRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    return svd<T>(a, SvdJob::None, MutStridedMatRef<T>{}, s_out, MutStridedMatRef<T>{}, alloc);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error svd_values(
    MA a,
    MutArrayRef<RealOf<MatScalarOf<MA>>> s_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return svd_values<T>(StridedMatRef<T>(a), s_out, alloc);
}

/// Full Singular Value Decomposition `A = U * diag(S) * V^H` (`U` is `m x m`, `V` is `n x n`).
template <LinalgScalar T>
[[nodiscard]] inline Error svd_full(
    MatRef<T> a,
    MutMatRef<ScalarOf<T>> u_out,
    MutArrayRef<RealOf<T>> s_out,
    MutMatRef<ScalarOf<T>> v_out,
    Allocator* alloc = nullptr
) {
    return svd(a, SvdJob::All, u_out, s_out, v_out, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error svd_full(
    StridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> u_out,
    MutArrayRef<RealOf<T>> s_out,
    MutStridedMatRef<ScalarOf<T>> v_out,
    Allocator* alloc = nullptr
) {
    return svd(a, SvdJob::All, u_out, s_out, v_out, alloc);
}

template <AnyMatView MA, AnyMutMatView MU, AnyMutMatView MV>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MU>> && IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MU, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<MV, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error svd_full(
    MA a,
    MU u_out,
    MutArrayRef<RealOf<MatScalarOf<MA>>> s_out,
    MV v_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return svd<T>(StridedMatRef<T>(a), SvdJob::All, MutStridedMatRef<T>(u_out), s_out, MutStridedMatRef<T>(v_out), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error svd_jacobi_inplace(
    MutMatRef<T> a,
    MutMatRef<ScalarOf<T>> v_out,
    MutArrayRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize k = (m < n) ? m : n;
    if (v_out.rows() != n || v_out.cols() != n || s_out.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    lapack::svd_jacobi_inplace(m, n, a.data(), m, v_out.data(), n, s_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error svd_jacobi_inplace(
    MutStridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> v_out,
    MutArrayRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize n = a.cols();
    const usize k = (m < n) ? m : n;
    if (v_out.rows() != n || v_out.cols() != n || s_out.size() < k) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || n == 0) return Error::ok();
    usize lda = 1;
    usize ldv = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda) || !detail::extract_col_major_lda(v_out.as_ref(), ldv)) {
        return Error{ErrorCode::InvalidArgument};
    }
    lapack::svd_jacobi_inplace(m, n, a.data(), lda, v_out.data(), ldv, s_out.data(), alloc);
    return Error::ok();
}

template <AnyMutMatView MA, AnyMutMatView MV>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MV>> &&
             (!(IsSame<RemoveCvRef<MA>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MV>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error svd_jacobi_inplace(
    MA a,
    MV v_out,
    MutArrayRef<RealOf<MatScalarOf<MA>>> s_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return svd_jacobi_inplace<T>(MutStridedMatRef<T>(a), MutStridedMatRef<T>(v_out), s_out, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gsvd_values(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MutArrayRef<RealOf<T>> sigmas,
    Allocator* alloc = nullptr
) {
    if (a.cols() != b.cols()) return Error{ErrorCode::InvalidArgument};
    const usize k = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (sigmas.size() < k) return Error{ErrorCode::InvalidArgument};
    if (a.empty() || b.empty()) return Error::ok();
    if (!detail::gsvd_values(a.data(), a.rows(), b.data(), b.rows(), a.cols(), sigmas.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gsvd_values(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutArrayRef<RealOf<T>> sigmas,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize p = b.rows();
    const usize n = a.cols();
    if (b.cols() != n) return Error{ErrorCode::InvalidArgument};
    const usize k = (m < n) ? m : n;
    if (sigmas.size() < k) return Error{ErrorCode::InvalidArgument};
    if (m == 0 || p == 0 || n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b)) {
        if (!detail::gsvd_values(a.data(), m, b.data(), p, n, sigmas.data(), alloc)) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, p, n, b_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    if (!detail::gsvd_values(a_tmp.data(), m, b_tmp.data(), p, n, sigmas.data(), alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gsvd_values(
    MA a,
    MB b,
    MutArrayRef<RealOf<MatScalarOf<MA>>> sigmas,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return gsvd_values<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), sigmas, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error gsvd_full(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MutMatRef<ScalarOf<T>> u_out,
    MutMatRef<ScalarOf<T>> v_out,
    MutMatRef<ScalarOf<T>> x_out,
    MutMatRef<RealOf<T>> c_out,
    MutMatRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    const usize m = a.rows();
    const usize p = b.rows();
    const usize n = a.cols();
    if (b.cols() != n || u_out.rows() != m || u_out.cols() != m || v_out.rows() != p || v_out.cols() != n ||
        x_out.rows() != n || x_out.cols() != n || c_out.rows() != m || c_out.cols() != n || s_out.rows() != p ||
        s_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || p == 0 || n == 0) return Error::ok();
    if (!detail::gsvd_full(
            a.data(),
            m,
            b.data(),
            p,
            n,
            u_out.data(),
            v_out.data(),
            x_out.data(),
            c_out.data(),
            s_out.data(),
            alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error gsvd_full(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutStridedMatRef<ScalarOf<T>> u_out,
    MutStridedMatRef<ScalarOf<T>> v_out,
    MutStridedMatRef<ScalarOf<T>> x_out,
    MutStridedMatRef<RealOf<T>> c_out,
    MutStridedMatRef<RealOf<T>> s_out,
    Allocator* alloc = nullptr
) {
    using R = RealOf<T>;
    const usize m = a.rows();
    const usize p = b.rows();
    const usize n = a.cols();
    if (b.cols() != n || u_out.rows() != m || u_out.cols() != m || v_out.rows() != p || v_out.cols() != n ||
        x_out.rows() != n || x_out.cols() != n || c_out.rows() != m || c_out.cols() != n || s_out.rows() != p ||
        s_out.cols() != n || !detail::is_valid_mut_strided_mat(u_out) || !detail::is_valid_mut_strided_mat(v_out) ||
        !detail::is_valid_mut_strided_mat(x_out) || !detail::is_valid_mut_strided_mat(c_out) ||
        !detail::is_valid_mut_strided_mat(s_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0 || p == 0 || n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(b) &&
        detail::is_contiguous_col_major(u_out) && detail::is_contiguous_col_major(v_out) &&
        detail::is_contiguous_col_major(x_out) && detail::is_contiguous_col_major(c_out) &&
        detail::is_contiguous_col_major(s_out)) {
        if (!detail::gsvd_full(
                a.data(), m, b.data(), p, n, u_out.data(), v_out.data(), x_out.data(), c_out.data(), s_out.data(), alloc
            )) {
            return Error{ErrorCode::NotConverged};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> b_tmp;
    MutArrayRef<T> u_tmp;
    MutArrayRef<T> v_tmp;
    MutArrayRef<T> x_tmp;
    MutArrayRef<R> c_tmp;
    MutArrayRef<R> s_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, a_tmp) || !detail::try_scratch_mat(scratch, p, n, b_tmp) ||
        !detail::try_scratch_mat(scratch, m, m, u_tmp) || !detail::try_scratch_mat(scratch, p, n, v_tmp) ||
        !detail::try_scratch_mat(scratch, n, n, x_tmp) || !detail::try_scratch_mat(scratch, m, n, c_tmp) ||
        !detail::try_scratch_mat(scratch, p, n, s_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    detail::pack_col_major(b, b_tmp.data());
    if (!detail::gsvd_full(
            a_tmp.data(), m, b_tmp.data(), p, n, u_tmp.data(), v_tmp.data(), x_tmp.data(), c_tmp.data(), s_tmp.data(),
            alloc)) {
        return Error{ErrorCode::NotConverged};
    }
    detail::unpack_col_major(u_tmp.data(), u_out);
    detail::unpack_col_major(v_tmp.data(), v_out);
    detail::unpack_col_major(x_tmp.data(), x_out);
    detail::unpack_col_major(c_tmp.data(), c_out);
    detail::unpack_col_major(s_tmp.data(), s_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MU, AnyMutMatView MV, AnyMutMatView MX, AnyMutMatView MC, AnyMutMatView MS>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MU>> &&
             IsSame<MatScalarOf<MA>, MatScalarOf<MV>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             IsSame<RealOf<MatScalarOf<MA>>, MatScalarOf<MC>> && IsSame<RealOf<MatScalarOf<MA>>, MatScalarOf<MS>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                detail::ConvertibleTo<MB, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MU>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MV>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MX>, MutMatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MC>, MutMatRef<RealOf<MatScalarOf<MA>>>> &&
                IsSame<RemoveCvRef<MS>, MutMatRef<RealOf<MatScalarOf<MA>>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error gsvd_full(
    MA a,
    MB b,
    MU u_out,
    MV v_out,
    MX x_out,
    MC c_out,
    MS s_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    using R = RealOf<T>;
    return gsvd_full<T>(
        StridedMatRef<T>(a),
        StridedMatRef<T>(b),
        MutStridedMatRef<T>(u_out),
        MutStridedMatRef<T>(v_out),
        MutStridedMatRef<T>(x_out),
        MutStridedMatRef<R>(c_out),
        MutStridedMatRef<R>(s_out),
        alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_update(
    ArrayRef<ScalarOf<T>> u,
    ArrayRef<ScalarOf<T>> v,
    MutMatRef<T> q,
    MutMatRef<ScalarOf<T>> r_mat,
    Allocator* alloc = nullptr
) {
    const usize m = r_mat.rows();
    const usize n = r_mat.cols();
    if (q.rows() != m || q.cols() != m || u.size() != m || v.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    lapack::qr_update(m, n, u.data(), 1, v.data(), 1, q.data(), m, r_mat.data(), m, alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_update(
    StridedVecRef<ScalarOf<T>> u,
    StridedVecRef<ScalarOf<T>> v,
    MutStridedMatRef<T> q,
    MutStridedMatRef<ScalarOf<T>> r_mat,
    Allocator* alloc = nullptr
) {
    const usize m = r_mat.rows();
    const usize n = r_mat.cols();
    if (q.rows() != m || q.cols() != m || u.size() != m || v.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    usize ldq = 1;
    usize ldr = 1;
    if (!detail::extract_col_major_lda(q.as_ref(), ldq) || !detail::extract_col_major_lda(r_mat.as_ref(), ldr)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const isize incu = u.empty() ? isize{1} : as<isize>(u.stride(0));
    const isize incv = v.empty() ? isize{1} : as<isize>(v.stride(0));
    lapack::qr_update(m, n, u.data(), incu, v.data(), incv, q.data(), ldq, r_mat.data(), ldr, alloc);
    return Error::ok();
}

template <AnyVecView VU, AnyVecView VV, AnyMutMatView MQ, AnyMutMatView MR>
    requires IsSame<VecScalarOf<VU>, MatScalarOf<MQ>> && IsSame<VecScalarOf<VV>, MatScalarOf<MQ>> &&
             IsSame<MatScalarOf<MR>, MatScalarOf<MQ>> &&
             (!(IsSame<RemoveCvRef<MQ>, MutMatRef<MatScalarOf<MQ>>> &&
                IsSame<RemoveCvRef<MR>, MutMatRef<MatScalarOf<MQ>>> &&
                detail::ConvertibleTo<VU, ArrayRef<MatScalarOf<MQ>>> &&
                detail::ConvertibleTo<VV, ArrayRef<MatScalarOf<MQ>>>)) &&
             (!IsSame<RemoveCvRef<MQ>, MutStridedMatRef<MatScalarOf<MQ>>>)
[[nodiscard]] inline Error qr_update(VU u, VV v, MQ q, MR r_mat, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MQ>;
    return qr_update<T>(
        StridedVecRef<T>(u), StridedVecRef<T>(v), MutStridedMatRef<T>(q), MutStridedMatRef<T>(r_mat), alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_insert_col(
    MatRef<T> q_in,
    MatRef<ScalarOf<T>> r_in,
    usize col,
    ArrayRef<ScalarOf<T>> x,
    MutMatRef<ScalarOf<T>> q_out,
    MutMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = q_in.rows();
    if (q_in.cols() != m || x.size() != m || q_out.rows() != m || q_out.cols() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) {
        if (col != 0 || !r_in.empty() || !r_out.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        return Error::ok();
    }
    const usize n = r_in.empty() ? usize{0} : r_in.cols();
    if (n == Limits<usize>::kMax) return Error{ErrorCode::Overflow};
    if ((!r_in.empty() && r_in.rows() != m) || col > n || r_out.rows() != m || r_out.cols() != (n + 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    detail::qr_insert_col(q_in.data(), r_in.data(), m, n, col, x.data(), q_out.data(), r_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_insert_col(
    StridedMatRef<T> q_in,
    StridedMatRef<ScalarOf<T>> r_in,
    usize col,
    StridedVecRef<ScalarOf<T>> x,
    MutStridedMatRef<ScalarOf<T>> q_out,
    MutStridedMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (n == Limits<usize>::kMax) return Error{ErrorCode::Overflow};
    if (col > n || q_in.rows() != m || q_in.cols() != m || x.size() != m || q_out.rows() != m ||
        q_out.cols() != m || r_out.rows() != m || r_out.cols() != (n + 1) ||
        !detail::is_valid_mut_strided_mat(q_out) || !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    if (detail::is_contiguous_col_major(q_in) && detail::is_contiguous_col_major(r_in) &&
        detail::is_contiguous_vec(x) && detail::is_contiguous_col_major(q_out) &&
        detail::is_contiguous_col_major(r_out)) {
        detail::qr_insert_col(q_in.data(), r_in.data(), m, n, col, x.data(), q_out.data(), r_out.data(), alloc);
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> qi_tmp;
    MutArrayRef<T> ri_tmp;
    MutArrayRef<T> x_tmp;
    MutArrayRef<T> qo_tmp;
    MutArrayRef<T> ro_tmp;
    if (!detail::try_scratch_mat(scratch, m, m, qi_tmp) || !detail::try_scratch_mat(scratch, m, n, ri_tmp) ||
        !detail::try_scratch_slice(scratch, m, x_tmp) || !detail::try_scratch_mat(scratch, m, m, qo_tmp) ||
        !detail::try_scratch_mat(scratch, m, n + 1, ro_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(q_in, qi_tmp.data());
    detail::pack_col_major(r_in, ri_tmp.data());
    detail::pack_vec(x, x_tmp.data());
    detail::qr_insert_col(qi_tmp.data(), ri_tmp.data(), m, n, col, x_tmp.data(), qo_tmp.data(), ro_tmp.data(), alloc);
    detail::unpack_col_major(qo_tmp.data(), q_out);
    detail::unpack_col_major(ro_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MQIn, AnyMatView MRIn, AnyVecView VX, AnyMutMatView MQOut, AnyMutMatView MROut>
    requires IsSame<MatScalarOf<MQIn>, MatScalarOf<MRIn>> && IsSame<MatScalarOf<MQIn>, VecScalarOf<VX>> &&
             IsSame<MatScalarOf<MQIn>, MatScalarOf<MQOut>> && IsSame<MatScalarOf<MQIn>, MatScalarOf<MROut>> &&
             (!(IsSame<RemoveCvRef<MQIn>, MatRef<MatScalarOf<MQIn>>> &&
                detail::ConvertibleTo<MRIn, MatRef<MatScalarOf<MQIn>>> &&
                detail::ConvertibleTo<VX, ArrayRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MQOut>, MutMatRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MROut>, MutMatRef<MatScalarOf<MQIn>>>)) &&
             (!IsSame<RemoveCvRef<MQIn>, StridedMatRef<MatScalarOf<MQIn>>>)
[[nodiscard]] inline Error qr_insert_col(
    MQIn q_in,
    MRIn r_in,
    usize col,
    VX x,
    MQOut q_out,
    MROut r_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MQIn>;
    return qr_insert_col<T>(
        StridedMatRef<T>(q_in),
        StridedMatRef<T>(r_in),
        col,
        StridedVecRef<T>(x),
        MutStridedMatRef<T>(q_out),
        MutStridedMatRef<T>(r_out),
        alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_delete_col(
    MatRef<T> q_in,
    MatRef<ScalarOf<T>> r_in,
    usize col,
    MutMatRef<ScalarOf<T>> q_out,
    MutMatRef<ScalarOf<T>> r_out
) noexcept {
    if (r_in.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (col >= n || q_in.rows() != m || q_in.cols() != m || q_out.rows() != m || q_out.cols() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 1) {
        if (!r_out.empty()) return Error{ErrorCode::InvalidArgument};
    } else if (r_out.rows() != m || r_out.cols() != (n - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    detail::qr_delete_col(q_in.data(), r_in.data(), m, n, col, q_out.data(), r_out.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_delete_col(
    StridedMatRef<T> q_in,
    StridedMatRef<ScalarOf<T>> r_in,
    usize col,
    MutStridedMatRef<ScalarOf<T>> q_out,
    MutStridedMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (n == 0 || col >= n || q_in.rows() != m || q_in.cols() != m || q_out.rows() != m || q_out.cols() != m ||
        r_out.rows() != m || r_out.cols() != (n - 1) || !detail::is_valid_mut_strided_mat(q_out) ||
        !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0) return Error::ok();
    if (detail::is_contiguous_col_major(q_in) && detail::is_contiguous_col_major(r_in) &&
        detail::is_contiguous_col_major(q_out) && detail::is_contiguous_col_major(r_out)) {
        detail::qr_delete_col(q_in.data(), r_in.data(), m, n, col, q_out.data(), r_out.data());
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> qi_tmp;
    MutArrayRef<T> ri_tmp;
    MutArrayRef<T> qo_tmp;
    MutArrayRef<T> ro_tmp;
    if (!detail::try_scratch_mat(scratch, m, m, qi_tmp) || !detail::try_scratch_mat(scratch, m, n, ri_tmp) ||
        !detail::try_scratch_mat(scratch, m, m, qo_tmp) || !detail::try_scratch_mat(scratch, m, n - 1, ro_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(q_in, qi_tmp.data());
    detail::pack_col_major(r_in, ri_tmp.data());
    detail::qr_delete_col(qi_tmp.data(), ri_tmp.data(), m, n, col, qo_tmp.data(), ro_tmp.data());
    detail::unpack_col_major(qo_tmp.data(), q_out);
    detail::unpack_col_major(ro_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MQIn, AnyMatView MRIn, AnyMutMatView MQOut, AnyMutMatView MROut>
    requires IsSame<MatScalarOf<MQIn>, MatScalarOf<MRIn>> && IsSame<MatScalarOf<MQIn>, MatScalarOf<MQOut>> &&
             IsSame<MatScalarOf<MQIn>, MatScalarOf<MROut>> &&
             (!(IsSame<RemoveCvRef<MQIn>, MatRef<MatScalarOf<MQIn>>> &&
                detail::ConvertibleTo<MRIn, MatRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MQOut>, MutMatRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MROut>, MutMatRef<MatScalarOf<MQIn>>>)) &&
             (!IsSame<RemoveCvRef<MQIn>, StridedMatRef<MatScalarOf<MQIn>>>)
[[nodiscard]] inline Error qr_delete_col(
    MQIn q_in,
    MRIn r_in,
    usize col,
    MQOut q_out,
    MROut r_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MQIn>;
    return qr_delete_col<T>(
        StridedMatRef<T>(q_in), StridedMatRef<T>(r_in), col, MutStridedMatRef<T>(q_out), MutStridedMatRef<T>(r_out),
        alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_insert_row(
    MatRef<T> q_in,
    MatRef<ScalarOf<T>> r_in,
    usize row,
    ArrayRef<ScalarOf<T>> x,
    MutMatRef<ScalarOf<T>> q_out,
    MutMatRef<ScalarOf<T>> r_out
) noexcept {
    const usize m1 = q_out.rows();
    if (m1 == 0 || q_out.cols() != m1) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize m = m1 - 1;
    const usize n = x.size();
    if (row > m) return Error{ErrorCode::InvalidArgument};
    if (m == 0 ? !q_in.empty() : (q_in.rows() != m || q_in.cols() != m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((m == 0 || n == 0) ? !r_in.empty() : (r_in.rows() != m || r_in.cols() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((n == 0) ? !r_out.empty() : (r_out.rows() != m1 || r_out.cols() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    detail::qr_insert_row(q_in.data(), r_in.data(), m, n, row, x.data(), q_out.data(), r_out.data());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_insert_row(
    StridedMatRef<T> q_in,
    StridedMatRef<ScalarOf<T>> r_in,
    usize row,
    StridedVecRef<ScalarOf<T>> x,
    MutStridedMatRef<ScalarOf<T>> q_out,
    MutStridedMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (m == Limits<usize>::kMax) return Error{ErrorCode::Overflow};
    if (row > m || q_in.rows() != m || q_in.cols() != m || x.size() != n || q_out.rows() != (m + 1) ||
        q_out.cols() != (m + 1) || r_out.rows() != (m + 1) || r_out.cols() != n ||
        !detail::is_valid_mut_strided_mat(q_out) || !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (detail::is_contiguous_col_major(q_in) && detail::is_contiguous_col_major(r_in) &&
        detail::is_contiguous_vec(x) && detail::is_contiguous_col_major(q_out) &&
        detail::is_contiguous_col_major(r_out)) {
        detail::qr_insert_row(q_in.data(), r_in.data(), m, n, row, x.data(), q_out.data(), r_out.data());
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> qi_tmp;
    MutArrayRef<T> ri_tmp;
    MutArrayRef<T> x_tmp;
    MutArrayRef<T> qo_tmp;
    MutArrayRef<T> ro_tmp;
    if (!detail::try_scratch_mat(scratch, m, m, qi_tmp) || !detail::try_scratch_mat(scratch, m, n, ri_tmp) ||
        !detail::try_scratch_slice(scratch, n, x_tmp) || !detail::try_scratch_mat(scratch, m + 1, m + 1, qo_tmp) ||
        !detail::try_scratch_mat(scratch, m + 1, n, ro_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(q_in, qi_tmp.data());
    detail::pack_col_major(r_in, ri_tmp.data());
    detail::pack_vec(x, x_tmp.data());
    detail::qr_insert_row(qi_tmp.data(), ri_tmp.data(), m, n, row, x_tmp.data(), qo_tmp.data(), ro_tmp.data());
    detail::unpack_col_major(qo_tmp.data(), q_out);
    detail::unpack_col_major(ro_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MQIn, AnyMatView MRIn, AnyVecView VX, AnyMutMatView MQOut, AnyMutMatView MROut>
    requires IsSame<MatScalarOf<MQIn>, MatScalarOf<MRIn>> && IsSame<MatScalarOf<MQIn>, VecScalarOf<VX>> &&
             IsSame<MatScalarOf<MQIn>, MatScalarOf<MQOut>> && IsSame<MatScalarOf<MQIn>, MatScalarOf<MROut>> &&
             (!(IsSame<RemoveCvRef<MQIn>, MatRef<MatScalarOf<MQIn>>> &&
                detail::ConvertibleTo<MRIn, MatRef<MatScalarOf<MQIn>>> &&
                detail::ConvertibleTo<VX, ArrayRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MQOut>, MutMatRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MROut>, MutMatRef<MatScalarOf<MQIn>>>)) &&
             (!IsSame<RemoveCvRef<MQIn>, StridedMatRef<MatScalarOf<MQIn>>>)
[[nodiscard]] inline Error qr_insert_row(
    MQIn q_in,
    MRIn r_in,
    usize row,
    VX x,
    MQOut q_out,
    MROut r_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MQIn>;
    return qr_insert_row<T>(
        StridedMatRef<T>(q_in),
        StridedMatRef<T>(r_in),
        row,
        StridedVecRef<T>(x),
        MutStridedMatRef<T>(q_out),
        MutStridedMatRef<T>(r_out),
        alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_delete_row(
    MatRef<T> q_in,
    MatRef<ScalarOf<T>> r_in,
    usize row,
    MutMatRef<ScalarOf<T>> q_out,
    MutMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = q_in.rows();
    if (m == 0 || row >= m || q_in.cols() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = r_in.empty() ? usize{0} : r_in.cols();
    if (!r_in.empty() && r_in.rows() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 1) {
        if (!q_out.empty() || !r_out.empty()) return Error{ErrorCode::InvalidArgument};
        return Error::ok();
    }
    if (q_out.rows() != (m - 1) || q_out.cols() != (m - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((n == 0) ? !r_out.empty() : (r_out.rows() != (m - 1) || r_out.cols() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    detail::qr_delete_row(q_in.data(), r_in.data(), m, n, row, q_out.data(), r_out.data(), alloc);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error qr_delete_row(
    StridedMatRef<T> q_in,
    StridedMatRef<ScalarOf<T>> r_in,
    usize row,
    MutStridedMatRef<ScalarOf<T>> q_out,
    MutStridedMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize m = r_in.rows();
    const usize n = r_in.cols();
    if (m == 0 || row >= m || q_in.rows() != m || q_in.cols() != m || q_out.rows() != (m - 1) ||
        q_out.cols() != (m - 1) || r_out.rows() != (m - 1) || r_out.cols() != n ||
        !detail::is_valid_mut_strided_mat(q_out) || !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (detail::is_contiguous_col_major(q_in) && detail::is_contiguous_col_major(r_in) &&
        detail::is_contiguous_col_major(q_out) && detail::is_contiguous_col_major(r_out)) {
        detail::qr_delete_row(q_in.data(), r_in.data(), m, n, row, q_out.data(), r_out.data(), alloc);
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> qi_tmp;
    MutArrayRef<T> ri_tmp;
    MutArrayRef<T> qo_tmp;
    MutArrayRef<T> ro_tmp;
    if (!detail::try_scratch_mat(scratch, m, m, qi_tmp) || !detail::try_scratch_mat(scratch, m, n, ri_tmp) ||
        !detail::try_scratch_mat(scratch, m - 1, m - 1, qo_tmp) || !detail::try_scratch_mat(scratch, m - 1, n, ro_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(q_in, qi_tmp.data());
    detail::pack_col_major(r_in, ri_tmp.data());
    detail::qr_delete_row(qi_tmp.data(), ri_tmp.data(), m, n, row, qo_tmp.data(), ro_tmp.data(), alloc);
    detail::unpack_col_major(qo_tmp.data(), q_out);
    detail::unpack_col_major(ro_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MQIn, AnyMatView MRIn, AnyMutMatView MQOut, AnyMutMatView MROut>
    requires IsSame<MatScalarOf<MQIn>, MatScalarOf<MRIn>> && IsSame<MatScalarOf<MQIn>, MatScalarOf<MQOut>> &&
             IsSame<MatScalarOf<MQIn>, MatScalarOf<MROut>> &&
             (!(IsSame<RemoveCvRef<MQIn>, MatRef<MatScalarOf<MQIn>>> &&
                detail::ConvertibleTo<MRIn, MatRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MQOut>, MutMatRef<MatScalarOf<MQIn>>> &&
                IsSame<RemoveCvRef<MROut>, MutMatRef<MatScalarOf<MQIn>>>)) &&
             (!IsSame<RemoveCvRef<MQIn>, StridedMatRef<MatScalarOf<MQIn>>>)
[[nodiscard]] inline Error qr_delete_row(
    MQIn q_in,
    MRIn r_in,
    usize row,
    MQOut q_out,
    MROut r_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MQIn>;
    return qr_delete_row<T>(
        StridedMatRef<T>(q_in), StridedMatRef<T>(r_in), row, MutStridedMatRef<T>(q_out), MutStridedMatRef<T>(r_out),
        alloc
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_update(
    ArrayRef<ScalarOf<T>> x,
    bool downdate,
    MutMatRef<T> r_mat,
    Allocator* alloc = nullptr
) {
    const usize n = r_mat.rows();
    if (r_mat.cols() != n || x.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!lapack::cholesky_update(n, r_mat.data(), n, x.data(), 1, downdate, alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_update(
    StridedVecRef<ScalarOf<T>> x,
    bool downdate,
    MutStridedMatRef<T> r_mat,
    Allocator* alloc = nullptr
) {
    const usize n = r_mat.rows();
    if (r_mat.cols() != n || x.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize ldr = 1;
    if (!detail::extract_col_major_lda(r_mat.as_ref(), ldr)) return Error{ErrorCode::InvalidArgument};
    const isize incx = x.empty() ? isize{1} : as<isize>(x.stride(0));
    if (!lapack::cholesky_update(n, r_mat.data(), ldr, x.data(), incx, downdate, alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <AnyVecView VX, AnyMutMatView MR>
    requires IsSame<VecScalarOf<VX>, MatScalarOf<MR>> &&
             (!(IsSame<RemoveCvRef<MR>, MutMatRef<MatScalarOf<MR>>> &&
                detail::ConvertibleTo<VX, ArrayRef<MatScalarOf<MR>>>)) &&
             (!IsSame<RemoveCvRef<MR>, MutStridedMatRef<MatScalarOf<MR>>>)
[[nodiscard]] inline Error cholesky_update(VX x, bool downdate, MR r_mat, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MR>;
    return cholesky_update<T>(StridedVecRef<T>(x), downdate, MutStridedMatRef<T>(r_mat), alloc);
}

/// Reduced row echelon form in place; returns rank and optionally fills 0-based `pivot_cols`.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> rref(
    MutMatRef<T> a,
    RealOf<T> tol = as<RealOf<T>>(-1),
    MutArrayRef<usize> pivot_cols = {}
) noexcept {
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (!pivot_cols.empty() && pivot_cols.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return usize{0};
    usize* piv_ptr = pivot_cols.empty() ? nullptr : pivot_cols.data();
    return lapack::rref(a.rows(), a.cols(), a.data(), a.rows(), tol, piv_ptr);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> rref(
    MutStridedMatRef<T> a,
    RealOf<T> tol = as<RealOf<T>>(-1),
    MutArrayRef<usize> pivot_cols = {}
) noexcept {
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (!pivot_cols.empty() && pivot_cols.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return usize{0};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize* piv_ptr = pivot_cols.empty() ? nullptr : pivot_cols.data();
    return lapack::rref(a.rows(), a.cols(), a.data(), lda, tol, piv_ptr);
}

template <AnyMutMatView MA>
    requires(!IsSame<RemoveCvRef<MA>, MutMatRef<MatScalarOf<MA>>>) &&
            (!IsSame<RemoveCvRef<MA>, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<usize> rref(
    MA a,
    RealOf<MatScalarOf<MA>> tol = as<RealOf<MatScalarOf<MA>>>(-1),
    MutArrayRef<usize> pivot_cols = {}
) noexcept {
    using T = MatScalarOf<MA>;
    return rref<T>(MutStridedMatRef<T>(a), tol, pivot_cols);
}

/// Lawson-Hanson non-negative least squares `min_{x >= 0} ||C * x - d||_2^2`.
template <RealScalar R>
[[nodiscard]] inline Result<NnlsStats> lsqnonneg(
    MatRef<R> c,
    ArrayRef<ScalarOf<R>> d,
    MutArrayRef<ScalarOf<R>> x,
    MutArrayRef<ScalarOf<R>> residual = {},
    Allocator* alloc = nullptr
) {
    if (d.size() != c.rows() || x.size() != c.cols()) return Error{ErrorCode::InvalidArgument};
    if (!residual.empty() && residual.size() < c.rows()) return Error{ErrorCode::InvalidArgument};
    R* res_ptr = residual.empty() ? nullptr : residual.data();
    return detail::lsqnonneg(c.data(), c.rows(), c.cols(), d.data(), x.data(), res_ptr, alloc);
}

template <RealScalar R>
[[nodiscard]] inline Result<NnlsStats> lsqnonneg(
    StridedMatRef<R> c,
    StridedVecRef<ScalarOf<R>> d,
    MutStridedVecRef<ScalarOf<R>> x,
    MutStridedVecRef<ScalarOf<R>> residual = {},
    Allocator* alloc = nullptr
) {
    const usize m = c.rows();
    const usize n = c.cols();
    if (d.size() != m || x.size() != n || !detail::is_valid_mut_strided_vec(x)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!residual.empty() && (residual.size() < m || !detail::is_valid_mut_strided_vec(residual))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (detail::is_contiguous_col_major(c) && detail::is_contiguous_vec(d) && detail::is_contiguous_vec(x) &&
        (residual.empty() || detail::is_contiguous_vec(residual))) {
        R* res_ptr = residual.empty() ? nullptr : residual.data();
        return detail::lsqnonneg(c.data(), m, n, d.data(), x.data(), res_ptr, alloc);
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<R> c_tmp;
    MutArrayRef<R> d_tmp;
    MutArrayRef<R> x_tmp;
    MutArrayRef<R> res_tmp;
    if (!detail::try_scratch_mat(scratch, m, n, c_tmp) || !detail::try_scratch_slice(scratch, m, d_tmp) ||
        !detail::try_scratch_slice(scratch, n, x_tmp) ||
        (!residual.empty() && !detail::try_scratch_slice(scratch, m, res_tmp))) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(c, c_tmp.data());
    detail::pack_vec(d, d_tmp.data());
    NnlsStats stats = detail::lsqnonneg(
        c_tmp.data(), m, n, d_tmp.data(), x_tmp.data(), residual.empty() ? nullptr : res_tmp.data(), alloc
    );
    detail::unpack_vec(x_tmp.data(), x);
    if (!residual.empty()) {
        for (usize i = 0; i < m; ++i) residual[i] = res_tmp[i];
    }
    return stats;
}

template <AnyMatView MC, AnyVecView VD, AnyMutVecView VX, AnyMutVecView VRES = MutStridedVecRef<MatScalarOf<MC>>>
    requires RealScalar<MatScalarOf<MC>> && IsSame<MatScalarOf<MC>, VecScalarOf<VD>> &&
             IsSame<MatScalarOf<MC>, VecScalarOf<VX>> && IsSame<MatScalarOf<MC>, VecScalarOf<VRES>> &&
             (!(IsSame<RemoveCvRef<MC>, MatRef<MatScalarOf<MC>>> &&
                detail::ConvertibleTo<VD, ArrayRef<MatScalarOf<MC>>> &&
                IsSame<RemoveCvRef<VX>, MutArrayRef<MatScalarOf<MC>>> &&
                IsSame<RemoveCvRef<VRES>, MutArrayRef<MatScalarOf<MC>>>)) &&
             (!IsSame<RemoveCvRef<MC>, StridedMatRef<MatScalarOf<MC>>>)
[[nodiscard]] inline Result<NnlsStats> lsqnonneg(
    MC c,
    VD d,
    VX x,
    VRES residual = {},
    Allocator* alloc = nullptr
) {
    using R = MatScalarOf<MC>;
    return lsqnonneg<R>(
        StridedMatRef<R>(c), StridedVecRef<R>(d), MutStridedVecRef<R>(x), MutStridedVecRef<R>(residual), alloc
    );
}

/// Randomized low-rank SVD approximation `A ~= U(:, 0:r) * diag(S(0:r)) * V(:, 0:r)^T`
/// given an `n x l` probe matrix `omega` (`l <= min(m, n)`). Returns the truncated rank `r` (`1 <= r <= l`).
[[nodiscard]] Result<usize> svd_sketch(
    MatRef<f64> a,
    MatRef<f64> omega,
    f64 tol,
    MutMatRef<f64> u_out,
    MutArrayRef<f64> s_out,
    MutMatRef<f64> v_out,
    Allocator* alloc = nullptr
);

/// Brand's incremental SVD update of `[U, S, V]` (`m x k`, `k x k`, `n x k`) by appending columns `a_new` (`m x p`, `m >= p`).
[[nodiscard]] Error svd_append(
    MatRef<f64> u,
    MatRef<f64> s_mat,
    MatRef<f64> v,
    MatRef<f64> a_new,
    MutMatRef<f64> u_out,
    MutArrayRef<f64> s_out,
    MutMatRef<f64> v_out,
    Allocator* alloc = nullptr
);

/// Symmetric Reverse Cuthill-McKee bandwidth-reducing permutation (0-based) for an `n x n` boolean nonzero pattern.
[[nodiscard]] Error symrcm_order(
    MatRef<u8> adj_mask,
    MutArrayRef<usize> order_out,
    Allocator* alloc = nullptr
);

} // namespace keel::linalg
