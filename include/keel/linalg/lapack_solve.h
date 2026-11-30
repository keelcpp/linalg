#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace keel::linalg::lapack {

// ============================================================================
// Low-Level Column-Major LAPACK Solvers, Matrix Norms & Factorizations
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] RealOf<T> matrix_norm(
    MatrixNorm norm,
    usize m,
    usize n,
    const T* a,
    usize lda,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] RealOf<T> sym_norm(
    MatrixNorm norm,
    MatrixUplo uplo,
    usize n,
    const T* a,
    usize lda,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] RealOf<T> herm_norm(
    MatrixNorm norm,
    MatrixUplo uplo,
    usize n,
    const T* a,
    usize lda,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] RealOf<T> tri_norm(
    MatrixNorm norm,
    MatrixUplo uplo,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
void row_permute(usize n, T* a, usize lda, usize k1, usize k2, const i32* piv, isize incx = 1) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool lu_factor(usize m, usize n, T* a, usize lda, i32* piv) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool lu_factor_general(usize m, usize n, T* a, usize lda, i32* piv) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool lu_solve(
    MatrixTranspose trans,
    usize n,
    usize nrhs,
    const T* lu,
    usize ldlu,
    const i32* piv,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
[[nodiscard]] inline bool lu_solve(
    usize n,
    usize nrhs,
    const T* lu,
    usize ldlu,
    const i32* piv,
    T* b,
    usize ldb
) noexcept {
    return lu_solve(MatrixTranspose::NoTrans, n, nrhs, lu, ldlu, piv, b, ldb);
}

template <LinalgScalar T>
[[nodiscard]] bool lu_inv(usize n, T* lu, usize ldlu, const i32* piv, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool lu_rcond(
    MatrixNorm norm,
    usize n,
    const T* lu,
    usize ldlu,
    RealOf<T> anorm,
    RealOf<T>* rcond,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] isize equilibrate(
    usize m,
    usize n,
    const T* a,
    usize lda,
    RealOf<T>* r,
    RealOf<T>* c,
    RealOf<T>* rowcnd,
    RealOf<T>* colcnd,
    RealOf<T>* amax
) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool la_solve(
    usize m,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    T* x,
    usize ldx,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] usize cholesky_factor(MatrixUplo uplo, usize n, T* a, usize lda) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool cholesky_solve(
    MatrixUplo uplo,
    usize n,
    usize nrhs,
    const T* l_or_u,
    usize lda,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool cholesky_inv(MatrixUplo uplo, usize n, T* l_or_u, usize lda) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool cholesky_rcond(
    MatrixUplo uplo,
    usize n,
    const T* l_or_u,
    usize lda,
    RealOf<T> anorm,
    RealOf<T>* rcond,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] usize cholesky_pivoted(
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    i32* piv,
    usize* rank_out,
    RealOf<T> tol = as<RealOf<T>>(-1),
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] usize ldl_bunch_kaufman(MatrixUplo uplo, usize n, T* a, usize lda, i32* ipiv, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool ldl_bunch_kaufman_solve(
    MatrixUplo uplo,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    const i32* ipiv,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool ldl_bunch_kaufman_inv(
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    const i32* ipiv,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] usize sym_bunch_kaufman(MatrixUplo uplo, usize n, T* a, usize lda, i32* ipiv, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] bool sym_bunch_kaufman_solve(
    MatrixUplo uplo,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    const i32* ipiv,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool sym_bunch_kaufman_inv(
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    const i32* ipiv,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool tri_solve(
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool tri_inv(MatrixUplo uplo, MatrixDiag diag, usize n, T* a, usize lda) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool tri_rcond(
    MatrixNorm norm,
    MatrixUplo uplo,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    RealOf<T>* rcond,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] bool tridiag_solve(usize n, usize nrhs, T* dl, T* d, T* du, T* b, usize ldb) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool spd_tridiag_solve(usize n, usize nrhs, RealOf<T>* d, T* e, T* b, usize ldb) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool band_lu_factor(usize m, usize n, usize kl, usize ku, T* ab, usize ldab, i32* piv) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool band_lu_solve(
    MatrixTranspose trans,
    usize n,
    usize kl,
    usize ku,
    usize nrhs,
    const T* ab,
    usize ldab,
    const i32* piv,
    T* b,
    usize ldb
) noexcept;

template <LinalgScalar T>
[[nodiscard]] inline bool band_lu_solve(
    usize n,
    usize kl,
    usize ku,
    usize nrhs,
    const T* ab,
    usize ldab,
    const i32* piv,
    T* b,
    usize ldb
) noexcept {
    return band_lu_solve(MatrixTranspose::NoTrans, n, kl, ku, nrhs, ab, ldab, piv, b, ldb);
}

template <LinalgScalar T>
[[nodiscard]] usize band_cholesky_factor(MatrixUplo uplo, usize n, usize kd, T* ab, usize ldab) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool band_cholesky_solve(
    MatrixUplo uplo,
    usize n,
    usize kd,
    usize nrhs,
    const T* ab,
    usize ldab,
    T* b,
    usize ldb
) noexcept;

extern template f32 matrix_norm<f32>(MatrixNorm, usize, usize, const f32*, usize, Allocator*);
extern template f64 matrix_norm<f64>(MatrixNorm, usize, usize, const f64*, usize, Allocator*);
extern template f32 matrix_norm<c32>(MatrixNorm, usize, usize, const c32*, usize, Allocator*);
extern template f64 matrix_norm<c64>(MatrixNorm, usize, usize, const c64*, usize, Allocator*);

extern template f32 sym_norm<f32>(MatrixNorm, MatrixUplo, usize, const f32*, usize, Allocator*);
extern template f64 sym_norm<f64>(MatrixNorm, MatrixUplo, usize, const f64*, usize, Allocator*);
extern template f32 sym_norm<c32>(MatrixNorm, MatrixUplo, usize, const c32*, usize, Allocator*);
extern template f64 sym_norm<c64>(MatrixNorm, MatrixUplo, usize, const c64*, usize, Allocator*);

extern template f32 herm_norm<f32>(MatrixNorm, MatrixUplo, usize, const f32*, usize, Allocator*);
extern template f64 herm_norm<f64>(MatrixNorm, MatrixUplo, usize, const f64*, usize, Allocator*);
extern template f32 herm_norm<c32>(MatrixNorm, MatrixUplo, usize, const c32*, usize, Allocator*);
extern template f64 herm_norm<c64>(MatrixNorm, MatrixUplo, usize, const c64*, usize, Allocator*);

extern template f32 tri_norm<f32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f32*, usize, Allocator*);
extern template f64 tri_norm<f64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f64*, usize, Allocator*);
extern template f32 tri_norm<c32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c32*, usize, Allocator*);
extern template f64 tri_norm<c64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c64*, usize, Allocator*);

extern template void row_permute<f32>(usize, f32*, usize, usize, usize, const i32*, isize) noexcept;
extern template void row_permute<f64>(usize, f64*, usize, usize, usize, const i32*, isize) noexcept;
extern template void row_permute<c32>(usize, c32*, usize, usize, usize, const i32*, isize) noexcept;
extern template void row_permute<c64>(usize, c64*, usize, usize, usize, const i32*, isize) noexcept;

extern template bool lu_factor<f32>(usize, usize, f32*, usize, i32*) noexcept;
extern template bool lu_factor<f64>(usize, usize, f64*, usize, i32*) noexcept;
extern template bool lu_factor<c32>(usize, usize, c32*, usize, i32*) noexcept;
extern template bool lu_factor<c64>(usize, usize, c64*, usize, i32*) noexcept;

extern template bool lu_factor_general<f32>(usize, usize, f32*, usize, i32*) noexcept;
extern template bool lu_factor_general<f64>(usize, usize, f64*, usize, i32*) noexcept;
extern template bool lu_factor_general<c32>(usize, usize, c32*, usize, i32*) noexcept;
extern template bool lu_factor_general<c64>(usize, usize, c64*, usize, i32*) noexcept;

extern template bool lu_solve<f32>(MatrixTranspose, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
extern template bool lu_solve<f64>(MatrixTranspose, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
extern template bool lu_solve<c32>(MatrixTranspose, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
extern template bool lu_solve<c64>(MatrixTranspose, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

extern template bool lu_inv<f32>(usize, f32*, usize, const i32*, Allocator*);
extern template bool lu_inv<f64>(usize, f64*, usize, const i32*, Allocator*);
extern template bool lu_inv<c32>(usize, c32*, usize, const i32*, Allocator*);
extern template bool lu_inv<c64>(usize, c64*, usize, const i32*, Allocator*);

extern template bool lu_rcond<f32>(MatrixNorm, usize, const f32*, usize, f32, f32*, Allocator*);
extern template bool lu_rcond<f64>(MatrixNorm, usize, const f64*, usize, f64, f64*, Allocator*);
extern template bool lu_rcond<c32>(MatrixNorm, usize, const c32*, usize, f32, f32*, Allocator*);
extern template bool lu_rcond<c64>(MatrixNorm, usize, const c64*, usize, f64, f64*, Allocator*);

extern template isize equilibrate<f32>(usize, usize, const f32*, usize, f32*, f32*, f32*, f32*, f32*) noexcept;
extern template isize equilibrate<f64>(usize, usize, const f64*, usize, f64*, f64*, f64*, f64*, f64*) noexcept;
extern template isize equilibrate<c32>(usize, usize, const c32*, usize, f32*, f32*, f32*, f32*, f32*) noexcept;
extern template isize equilibrate<c64>(usize, usize, const c64*, usize, f64*, f64*, f64*, f64*, f64*) noexcept;

extern template bool la_solve<f32>(usize, usize, usize, const f32*, usize, const f32*, usize, f32*, usize, Allocator*);
extern template bool la_solve<f64>(usize, usize, usize, const f64*, usize, const f64*, usize, f64*, usize, Allocator*);
extern template bool la_solve<c32>(usize, usize, usize, const c32*, usize, const c32*, usize, c32*, usize, Allocator*);
extern template bool la_solve<c64>(usize, usize, usize, const c64*, usize, const c64*, usize, c64*, usize, Allocator*);

extern template usize cholesky_factor<f32>(MatrixUplo, usize, f32*, usize) noexcept;
extern template usize cholesky_factor<f64>(MatrixUplo, usize, f64*, usize) noexcept;
extern template usize cholesky_factor<c32>(MatrixUplo, usize, c32*, usize) noexcept;
extern template usize cholesky_factor<c64>(MatrixUplo, usize, c64*, usize) noexcept;

extern template bool cholesky_solve<f32>(MatrixUplo, usize, usize, const f32*, usize, f32*, usize) noexcept;
extern template bool cholesky_solve<f64>(MatrixUplo, usize, usize, const f64*, usize, f64*, usize) noexcept;
extern template bool cholesky_solve<c32>(MatrixUplo, usize, usize, const c32*, usize, c32*, usize) noexcept;
extern template bool cholesky_solve<c64>(MatrixUplo, usize, usize, const c64*, usize, c64*, usize) noexcept;

extern template bool cholesky_inv<f32>(MatrixUplo, usize, f32*, usize) noexcept;
extern template bool cholesky_inv<f64>(MatrixUplo, usize, f64*, usize) noexcept;
extern template bool cholesky_inv<c32>(MatrixUplo, usize, c32*, usize) noexcept;
extern template bool cholesky_inv<c64>(MatrixUplo, usize, c64*, usize) noexcept;

extern template bool cholesky_rcond<f32>(MatrixUplo, usize, const f32*, usize, f32, f32*, Allocator*);
extern template bool cholesky_rcond<f64>(MatrixUplo, usize, const f64*, usize, f64, f64*, Allocator*);
extern template bool cholesky_rcond<c32>(MatrixUplo, usize, const c32*, usize, f32, f32*, Allocator*);
extern template bool cholesky_rcond<c64>(MatrixUplo, usize, const c64*, usize, f64, f64*, Allocator*);

extern template usize cholesky_pivoted<f32>(MatrixUplo, usize, f32*, usize, i32*, usize*, f32, Allocator*);
extern template usize cholesky_pivoted<f64>(MatrixUplo, usize, f64*, usize, i32*, usize*, f64, Allocator*);
extern template usize cholesky_pivoted<c32>(MatrixUplo, usize, c32*, usize, i32*, usize*, f32, Allocator*);
extern template usize cholesky_pivoted<c64>(MatrixUplo, usize, c64*, usize, i32*, usize*, f64, Allocator*);

extern template usize ldl_bunch_kaufman<f32>(MatrixUplo, usize, f32*, usize, i32*, Allocator*);
extern template usize ldl_bunch_kaufman<f64>(MatrixUplo, usize, f64*, usize, i32*, Allocator*);
extern template usize ldl_bunch_kaufman<c32>(MatrixUplo, usize, c32*, usize, i32*, Allocator*);
extern template usize ldl_bunch_kaufman<c64>(MatrixUplo, usize, c64*, usize, i32*, Allocator*);

extern template bool ldl_bunch_kaufman_solve<f32>(MatrixUplo, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
extern template bool ldl_bunch_kaufman_solve<f64>(MatrixUplo, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
extern template bool ldl_bunch_kaufman_solve<c32>(MatrixUplo, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
extern template bool ldl_bunch_kaufman_solve<c64>(MatrixUplo, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

extern template bool ldl_bunch_kaufman_inv<f32>(MatrixUplo, usize, f32*, usize, const i32*, Allocator*);
extern template bool ldl_bunch_kaufman_inv<f64>(MatrixUplo, usize, f64*, usize, const i32*, Allocator*);
extern template bool ldl_bunch_kaufman_inv<c32>(MatrixUplo, usize, c32*, usize, const i32*, Allocator*);
extern template bool ldl_bunch_kaufman_inv<c64>(MatrixUplo, usize, c64*, usize, const i32*, Allocator*);

extern template usize sym_bunch_kaufman<f32>(MatrixUplo, usize, f32*, usize, i32*, Allocator*);
extern template usize sym_bunch_kaufman<f64>(MatrixUplo, usize, f64*, usize, i32*, Allocator*);
extern template usize sym_bunch_kaufman<c32>(MatrixUplo, usize, c32*, usize, i32*, Allocator*);
extern template usize sym_bunch_kaufman<c64>(MatrixUplo, usize, c64*, usize, i32*, Allocator*);

extern template bool sym_bunch_kaufman_solve<f32>(MatrixUplo, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
extern template bool sym_bunch_kaufman_solve<f64>(MatrixUplo, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
extern template bool sym_bunch_kaufman_solve<c32>(MatrixUplo, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
extern template bool sym_bunch_kaufman_solve<c64>(MatrixUplo, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

extern template bool sym_bunch_kaufman_inv<f32>(MatrixUplo, usize, f32*, usize, const i32*, Allocator*);
extern template bool sym_bunch_kaufman_inv<f64>(MatrixUplo, usize, f64*, usize, const i32*, Allocator*);
extern template bool sym_bunch_kaufman_inv<c32>(MatrixUplo, usize, c32*, usize, const i32*, Allocator*);
extern template bool sym_bunch_kaufman_inv<c64>(MatrixUplo, usize, c64*, usize, const i32*, Allocator*);

extern template bool tri_solve<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, usize) noexcept;
extern template bool tri_solve<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, usize) noexcept;
extern template bool tri_solve<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, usize) noexcept;
extern template bool tri_solve<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, usize) noexcept;

extern template bool tri_inv<f32>(MatrixUplo, MatrixDiag, usize, f32*, usize) noexcept;
extern template bool tri_inv<f64>(MatrixUplo, MatrixDiag, usize, f64*, usize) noexcept;
extern template bool tri_inv<c32>(MatrixUplo, MatrixDiag, usize, c32*, usize) noexcept;
extern template bool tri_inv<c64>(MatrixUplo, MatrixDiag, usize, c64*, usize) noexcept;

extern template bool tri_rcond<f32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f32*, usize, f32*, Allocator*);
extern template bool tri_rcond<f64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f64*, usize, f64*, Allocator*);
extern template bool tri_rcond<c32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c32*, usize, f32*, Allocator*);
extern template bool tri_rcond<c64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c64*, usize, f64*, Allocator*);

extern template bool tridiag_solve<f32>(usize, usize, f32*, f32*, f32*, f32*, usize) noexcept;
extern template bool tridiag_solve<f64>(usize, usize, f64*, f64*, f64*, f64*, usize) noexcept;
extern template bool tridiag_solve<c32>(usize, usize, c32*, c32*, c32*, c32*, usize) noexcept;
extern template bool tridiag_solve<c64>(usize, usize, c64*, c64*, c64*, c64*, usize) noexcept;

extern template bool spd_tridiag_solve<f32>(usize, usize, f32*, f32*, f32*, usize) noexcept;
extern template bool spd_tridiag_solve<f64>(usize, usize, f64*, f64*, f64*, usize) noexcept;
extern template bool spd_tridiag_solve<c32>(usize, usize, f32*, c32*, c32*, usize) noexcept;
extern template bool spd_tridiag_solve<c64>(usize, usize, f64*, c64*, c64*, usize) noexcept;

extern template bool band_lu_factor<f32>(usize, usize, usize, usize, f32*, usize, i32*) noexcept;
extern template bool band_lu_factor<f64>(usize, usize, usize, usize, f64*, usize, i32*) noexcept;
extern template bool band_lu_factor<c32>(usize, usize, usize, usize, c32*, usize, i32*) noexcept;
extern template bool band_lu_factor<c64>(usize, usize, usize, usize, c64*, usize, i32*) noexcept;

extern template bool band_lu_solve<f32>(MatrixTranspose, usize, usize, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
extern template bool band_lu_solve<f64>(MatrixTranspose, usize, usize, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
extern template bool band_lu_solve<c32>(MatrixTranspose, usize, usize, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
extern template bool band_lu_solve<c64>(MatrixTranspose, usize, usize, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

extern template usize band_cholesky_factor<f32>(MatrixUplo, usize, usize, f32*, usize) noexcept;
extern template usize band_cholesky_factor<f64>(MatrixUplo, usize, usize, f64*, usize) noexcept;
extern template usize band_cholesky_factor<c32>(MatrixUplo, usize, usize, c32*, usize) noexcept;
extern template usize band_cholesky_factor<c64>(MatrixUplo, usize, usize, c64*, usize) noexcept;

extern template bool band_cholesky_solve<f32>(MatrixUplo, usize, usize, usize, const f32*, usize, f32*, usize) noexcept;
extern template bool band_cholesky_solve<f64>(MatrixUplo, usize, usize, usize, const f64*, usize, f64*, usize) noexcept;
extern template bool band_cholesky_solve<c32>(MatrixUplo, usize, usize, usize, const c32*, usize, c32*, usize) noexcept;
extern template bool band_cholesky_solve<c64>(MatrixUplo, usize, usize, usize, const c64*, usize, c64*, usize) noexcept;

} // namespace keel::linalg::lapack

namespace keel::linalg::detail {

template <LinalgScalar T>
[[nodiscard]] bool matrix_inv(const T* a, usize n, T* a_inv, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] usize cholesky_upper(const T* a, T* r_out, usize n) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize ldl_factor(const T* a, usize n, T* l, RealOf<T>* d, Allocator* alloc = nullptr);

extern template bool matrix_inv<f32>(const f32*, usize, f32*, Allocator*);
extern template bool matrix_inv<f64>(const f64*, usize, f64*, Allocator*);
extern template bool matrix_inv<c32>(const c32*, usize, c32*, Allocator*);
extern template bool matrix_inv<c64>(const c64*, usize, c64*, Allocator*);

extern template usize cholesky_upper<f32>(const f32*, f32*, usize) noexcept;
extern template usize cholesky_upper<f64>(const f64*, f64*, usize) noexcept;
extern template usize cholesky_upper<c32>(const c32*, c32*, usize) noexcept;
extern template usize cholesky_upper<c64>(const c64*, c64*, usize) noexcept;

extern template usize ldl_factor<f32>(const f32*, usize, f32*, f32*, Allocator*);
extern template usize ldl_factor<f64>(const f64*, usize, f64*, f64*, Allocator*);
extern template usize ldl_factor<c32>(const c32*, usize, c32*, f32*, Allocator*);
extern template usize ldl_factor<c64>(const c64*, usize, c64*, f64*, Allocator*);

} // namespace keel::linalg::detail

namespace keel::linalg {

// ============================================================================
// Safe Application-Level Linear Solvers, Matrix Norms & Factorizations
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> matrix_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return RealOf<T>{0};
    return lapack::matrix_norm(norm, a.rows(), a.cols(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> sym_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    return lapack::sym_norm(norm, uplo, a.rows(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> herm_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    return lapack::herm_norm(norm, uplo, a.rows(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> tri_norm(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    return lapack::tri_norm(norm, uplo, diag, a.rows(), a.data(), a.rows(), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error row_permute(
    ArrayRef<i32> piv,
    usize k1,
    usize k2,
    isize incx,
    MutMatRef<T> a
) noexcept {
    if (a.empty() || k2 > a.rows() || piv.size() < k2) return Error{ErrorCode::InvalidArgument};
    lapack::row_permute(a.cols(), a.data(), a.rows(), k1, k2, piv.data(), incx);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error row_permute(ArrayRef<i32> piv, usize k1, usize k2, MutMatRef<T> a) noexcept {
    return row_permute(piv, k1, k2, isize{1}, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_factor(MutMatRef<T> a, MutArrayRef<i32> piv) noexcept {
    if (a.empty()) return Error::ok();
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (piv.size() < min_mn) return Error{ErrorCode::InvalidArgument};
    if (!lapack::lu_factor(a.rows(), a.cols(), a.data(), a.rows(), piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_factor_general(MutMatRef<T> a, MutArrayRef<i32> piv) noexcept {
    if (a.empty()) return Error::ok();
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    if (piv.size() < min_mn) return Error{ErrorCode::InvalidArgument};
    if (!lapack::lu_factor_general(a.rows(), a.cols(), a.data(), a.rows(), piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    MatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutMatRef<T> b
) noexcept {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (piv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!lapack::lu_solve(trans, n, b.cols(), lu.data(), n, piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(MatRef<T> lu, ArrayRef<i32> piv, MutMatRef<T> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    MatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutArrayRef<T> b
) noexcept {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0) return Error::ok();
    if (piv.size() < n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (!lapack::lu_solve(trans, n, 1, lu.data(), n, piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(MatRef<T> lu, ArrayRef<i32> piv, MutArrayRef<T> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_inv(ArrayRef<i32> piv, MutMatRef<T> lu, Allocator* alloc = nullptr) {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0) return Error::ok();
    if (piv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (!lapack::lu_inv(n, lu.data(), n, piv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> lu_rcond(
    MatRef<T> lu,
    RealOf<T> anorm,
    MatrixNorm norm = MatrixNorm::One,
    Allocator* alloc = nullptr
) {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!lapack::lu_rcond(norm, lu.rows(), lu.data(), lu.rows(), anorm, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<EquilibrateInfo<RealOf<T>>> equilibrate(
    MatRef<T> a,
    MutArrayRef<RealOf<T>> r,
    MutArrayRef<RealOf<T>> c
) noexcept {
    using R = RealOf<T>;
    if (r.size() < a.rows() || c.size() < a.cols()) return Error{ErrorCode::InvalidArgument};
    EquilibrateInfo<R> info{};
    const isize code = lapack::equilibrate(
        a.rows(),
        a.cols(),
        a.data(),
        a.rows(),
        r.data(),
        c.data(),
        &info.row_cond,
        &info.col_cond,
        &info.max_abs
    );
    if (code > 0) {
        info.zero_row = as<usize>(code - 1);
    } else if (code < 0) {
        info.zero_col = as<usize>(-code - 1);
    }
    return info;
}

/// Linear system / overdetermined least-squares solver `A * X = B`.
template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.empty() || x.empty()) return Error{ErrorCode::InvalidArgument};
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::la_solve(
            a.rows(), a.cols(), b.cols(), a.data(), a.rows(), b.data(), b.rows(), x.data(), x.rows(), alloc
        )) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Single-RHS linear system solver `A * x = b`.
template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    MatRef<T> a,
    ArrayRef<T> b,
    MutArrayRef<T> x,
    Allocator* alloc = nullptr
) {
    if (a.empty() || b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::la_solve(a.rows(), a.cols(), 1, a.data(), a.rows(), b.data(), b.size(), x.data(), x.size(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Matrix inverse `A_inv = A^{-1}`.
template <LinalgScalar T>
[[nodiscard]] inline Error inv(MatRef<T> a, MutMatRef<T> a_inv, Allocator* alloc = nullptr) {
    if (a.rows() != a.cols() || a_inv.rows() != a.rows() || a_inv.cols() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (!detail::matrix_inv(a.data(), a.rows(), a_inv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// In-place matrix inverse `A <- A^{-1}`.
template <LinalgScalar T>
[[nodiscard]] inline Error inv(MutMatRef<T> a, Allocator* alloc = nullptr) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (!detail::matrix_inv(a.data(), a.rows(), a.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_factor(MatrixUplo uplo, MutMatRef<T> a) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (lapack::cholesky_factor(uplo, a.rows(), a.data(), a.rows()) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_factor(MutMatRef<T> a) noexcept {
    return cholesky_factor(MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_upper(MatRef<T> a, MutMatRef<T> r_out) noexcept {
    if (a.rows() != a.cols() || r_out.rows() != a.rows() || r_out.cols() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (detail::cholesky_upper(a.data(), r_out.data(), a.rows()) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MatrixUplo uplo, MutMatRef<T> b) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = factor.rows();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!lapack::cholesky_solve(uplo, n, b.cols(), factor.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MutMatRef<T> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MatrixUplo uplo, MutArrayRef<T> b) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = factor.rows();
    if (n == 0) return Error::ok();
    if (b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (!lapack::cholesky_solve(uplo, n, 1, factor.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MutArrayRef<T> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_inv(MatrixUplo uplo, MutMatRef<T> factor) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    if (factor.empty()) return Error::ok();
    if (!lapack::cholesky_inv(uplo, factor.rows(), factor.data(), factor.rows())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_inv(MutMatRef<T> factor) noexcept {
    return cholesky_inv(MatrixUplo::Lower, factor);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> cholesky_rcond(
    MatRef<T> factor,
    RealOf<T> anorm,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!lapack::cholesky_rcond(uplo, factor.rows(), factor.data(), factor.rows(), anorm, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

/// Pivoted Cholesky factorization `P^T * A * P = U^H * U` or `L * L^H`; returns numerical rank.
template <LinalgScalar T>
[[nodiscard]] inline Result<usize> cholesky_pivoted(
    MatrixUplo uplo,
    RealOf<T> tol,
    MutMatRef<T> a,
    MutArrayRef<i32> piv,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols() || piv.size() < a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return usize{0};
    usize rank = 0;
    (void)lapack::cholesky_pivoted(uplo, a.rows(), a.data(), a.rows(), piv.data(), &rank, tol, alloc);
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> cholesky_pivoted(
    MutMatRef<T> a,
    MutArrayRef<i32> piv,
    Allocator* alloc = nullptr
) {
    return cholesky_pivoted(MatrixUplo::Upper, as<RealOf<T>>(-1), a, piv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_factor(
    MatRef<T> a,
    MutMatRef<T> l_out,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || l_out.rows() != n || l_out.cols() != n || d_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::ldl_factor(a.data(), n, l_out.data(), d_out.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

/// Bunch-Kaufman factorization with 0-based `ipiv` (`ipiv[k] >= 0` for 1x1 pivot `kp = ipiv[k]`,
/// `ipiv[k] < 0` for 2x2 pivot `kp = ~ipiv[k]`).
template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman(
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (lapack::ldl_bunch_kaufman(uplo, n, a.data(), n, ipiv.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman(
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    return ldl_bunch_kaufman(MatrixUplo::Lower, a, ipiv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (!lapack::ldl_bunch_kaufman_solve(uplo, n, b.cols(), a.data(), n, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(MatRef<T> a, ArrayRef<i32> ipiv, MutMatRef<T> b) noexcept {
    return ldl_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_inv(
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!lapack::ldl_bunch_kaufman_inv(uplo, n, a.data(), n, ipiv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_inv(ArrayRef<i32> ipiv, MutMatRef<T> a, Allocator* alloc = nullptr) {
    return ldl_bunch_kaufman_inv(ipiv, MatrixUplo::Lower, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman(
    MatrixUplo uplo,
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (lapack::sym_bunch_kaufman(uplo, n, a.data(), n, ipiv.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman(
    MutMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    return sym_bunch_kaufman(MatrixUplo::Lower, a, ipiv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (!lapack::sym_bunch_kaufman_solve(uplo, n, b.cols(), a.data(), n, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(MatRef<T> a, ArrayRef<i32> ipiv, MutMatRef<T> b) noexcept {
    return sym_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_inv(
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!lapack::sym_bunch_kaufman_inv(uplo, n, a.data(), n, ipiv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_inv(ArrayRef<i32> ipiv, MutMatRef<T> a, Allocator* alloc = nullptr) {
    return sym_bunch_kaufman_inv(ipiv, MatrixUplo::Lower, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutMatRef<T> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (!lapack::tri_solve(uplo, trans, diag, n, b.cols(), a.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(MatRef<T> a, MutMatRef<T> b) noexcept {
    return tri_solve(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_inv(MatrixUplo uplo, MatrixDiag diag, MutMatRef<T> a) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    if (!lapack::tri_inv(uplo, diag, a.rows(), a.data(), a.rows())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_inv(MutMatRef<T> a) noexcept {
    return tri_inv(MatrixUplo::Upper, MatrixDiag::NonUnit, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> tri_rcond(
    MatRef<T> a,
    MatrixNorm norm = MatrixNorm::One,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!lapack::tri_rcond(norm, uplo, diag, a.rows(), a.data(), a.rows(), &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_solve(
    MutArrayRef<T> dl,
    MutArrayRef<T> d,
    MutArrayRef<T> du,
    MutMatRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (b.rows() != n || dl.size() < (n - 1) || du.size() < (n - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::tridiag_solve(n, b.cols(), dl.data(), d.data(), du.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_solve(
    MutArrayRef<T> dl,
    MutArrayRef<T> d,
    MutArrayRef<T> du,
    MutArrayRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0) return Error::ok();
    if (b.size() != n || dl.size() < (n - 1) || du.size() < (n - 1)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::tridiag_solve(n, 1, dl.data(), d.data(), du.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error spd_tridiag_solve(
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<T> e,
    MutMatRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (b.rows() != n || e.size() < (n - 1)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::spd_tridiag_solve(n, b.cols(), d.data(), e.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error spd_tridiag_solve(
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<T> e,
    MutArrayRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0) return Error::ok();
    if (b.size() != n || e.size() < (n - 1)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::spd_tridiag_solve(n, 1, d.data(), e.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_factor(
    usize m,
    usize kl,
    usize ku,
    MutMatRef<T> ab,
    MutArrayRef<i32> piv
) noexcept {
    const usize n = ab.cols();
    const usize min_mn = (m < n) ? m : n;
    if (m == 0 || n == 0) return Error::ok();
    if (ab.rows() < (2 * kl + ku + 1) || piv.size() < min_mn) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::band_lu_factor(m, n, kl, ku, ab.data(), ab.rows(), piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_solve(
    MatRef<T> ab,
    usize kl,
    usize ku,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutMatRef<T> b
) noexcept {
    const usize n = ab.cols();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (ab.rows() < (2 * kl + ku + 1) || piv.size() < n || b.rows() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::band_lu_solve(trans, n, kl, ku, b.cols(), ab.data(), ab.rows(), piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_solve(
    MatRef<T> ab,
    usize kl,
    usize ku,
    ArrayRef<i32> piv,
    MutMatRef<T> b
) noexcept {
    return band_lu_solve(ab, kl, ku, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_factor(
    usize kd,
    MatrixUplo uplo,
    MutMatRef<T> ab
) noexcept {
    const usize n = ab.cols();
    if (n == 0) return Error::ok();
    if (ab.rows() < (kd + 1)) return Error{ErrorCode::InvalidArgument};
    if (lapack::band_cholesky_factor(uplo, n, kd, ab.data(), ab.rows()) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_factor(usize kd, MutMatRef<T> ab) noexcept {
    return band_cholesky_factor(kd, MatrixUplo::Upper, ab);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(
    MatRef<T> ab,
    usize kd,
    MatrixUplo uplo,
    MutMatRef<T> b
) noexcept {
    const usize n = ab.cols();
    if (n == 0 || b.cols() == 0) return Error::ok();
    if (ab.rows() < (kd + 1) || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!lapack::band_cholesky_solve(uplo, n, kd, b.cols(), ab.data(), ab.rows(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(MatRef<T> ab, usize kd, MutMatRef<T> b) noexcept {
    return band_cholesky_solve(ab, kd, MatrixUplo::Upper, b);
}

} // namespace keel::linalg
