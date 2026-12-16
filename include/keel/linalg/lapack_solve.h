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
[[nodiscard]] bool lu_panel(usize m, usize n, T* a, usize lda, i32* piv, usize offset_row = 0) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool lu_factor(usize m, usize n, T* a, usize lda, i32* piv) noexcept;

template <LinalgScalar T>
[[nodiscard]] bool lu_factor_general(usize m, usize n, T* a, usize lda, i32* piv) noexcept;

template <typename R>
inline void scatter_diag_rect(const R* diag_vals, usize k, R* dst, usize rows, usize cols) noexcept {
    const usize mn = (rows < cols) ? rows : cols;
    const usize lim = (k < mn) ? k : mn;
    for (usize i = 0u; i < lim; ++i) {
        dst[i + i * rows] = diag_vals[i];
    }
}

template <LinalgScalar T>
void lu_unpack(
    usize m,
    usize n,
    const T* lu,
    usize ldlu,
    const i32* piv,
    i32 perm_mode,
    T* l_out,
    usize ldl,
    T* u_out,
    usize ldu,
    usize* perm_scratch,
    f64* p_vec_1based,
    RealOf<T>* p_mat
) noexcept;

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
void la_solve_square_ieee(
    const T* a,
    usize lda,
    const T* b,
    usize ldb,
    T* x,
    usize ldx,
    usize n,
    usize nrhs,
    Allocator* alloc = nullptr
) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize cholesky_factor(MatrixUplo uplo, usize n, T* a, usize lda) noexcept;

template <LinalgScalar T>
[[nodiscard]] usize cholesky_hermitian_diag_fail(usize n, const T* a, usize lda) noexcept;

template <LinalgScalar T>
void copy_triangle_zero_other(
    MatrixUplo uplo,
    usize n,
    const T* src,
    usize lds,
    T* dst,
    usize ldd
) noexcept;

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

extern template bool lu_panel<f32>(usize, usize, f32*, usize, i32*, usize) noexcept;
extern template bool lu_panel<f64>(usize, usize, f64*, usize, i32*, usize) noexcept;
extern template bool lu_panel<c32>(usize, usize, c32*, usize, i32*, usize) noexcept;
extern template bool lu_panel<c64>(usize, usize, c64*, usize, i32*, usize) noexcept;

extern template bool lu_factor<f32>(usize, usize, f32*, usize, i32*) noexcept;
extern template bool lu_factor<f64>(usize, usize, f64*, usize, i32*) noexcept;
extern template bool lu_factor<c32>(usize, usize, c32*, usize, i32*) noexcept;
extern template bool lu_factor<c64>(usize, usize, c64*, usize, i32*) noexcept;

extern template bool lu_factor_general<f32>(usize, usize, f32*, usize, i32*) noexcept;
extern template bool lu_factor_general<f64>(usize, usize, f64*, usize, i32*) noexcept;
extern template bool lu_factor_general<c32>(usize, usize, c32*, usize, i32*) noexcept;
extern template bool lu_factor_general<c64>(usize, usize, c64*, usize, i32*) noexcept;

extern template void lu_unpack<f32>(usize, usize, const f32*, usize, const i32*, i32, f32*, usize, f32*, usize, usize*, f64*, f32*) noexcept;
extern template void lu_unpack<f64>(usize, usize, const f64*, usize, const i32*, i32, f64*, usize, f64*, usize, usize*, f64*, f64*) noexcept;
extern template void lu_unpack<c32>(usize, usize, const c32*, usize, const i32*, i32, c32*, usize, c32*, usize, usize*, f64*, f32*) noexcept;
extern template void lu_unpack<c64>(usize, usize, const c64*, usize, const i32*, i32, c64*, usize, c64*, usize, usize*, f64*, f64*) noexcept;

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

extern template void la_solve_square_ieee<f32>(const f32*, usize, const f32*, usize, f32*, usize, usize, usize, Allocator*) noexcept;
extern template void la_solve_square_ieee<f64>(const f64*, usize, const f64*, usize, f64*, usize, usize, usize, Allocator*) noexcept;
extern template void la_solve_square_ieee<c32>(const c32*, usize, const c32*, usize, c32*, usize, usize, usize, Allocator*) noexcept;
extern template void la_solve_square_ieee<c64>(const c64*, usize, const c64*, usize, c64*, usize, usize, usize, Allocator*) noexcept;

extern template usize cholesky_factor<f32>(MatrixUplo, usize, f32*, usize) noexcept;
extern template usize cholesky_factor<f64>(MatrixUplo, usize, f64*, usize) noexcept;
extern template usize cholesky_factor<c32>(MatrixUplo, usize, c32*, usize) noexcept;
extern template usize cholesky_factor<c64>(MatrixUplo, usize, c64*, usize) noexcept;

extern template usize cholesky_hermitian_diag_fail<f32>(usize, const f32*, usize) noexcept;
extern template usize cholesky_hermitian_diag_fail<f64>(usize, const f64*, usize) noexcept;
extern template usize cholesky_hermitian_diag_fail<c32>(usize, const c32*, usize) noexcept;
extern template usize cholesky_hermitian_diag_fail<c64>(usize, const c64*, usize) noexcept;

extern template void copy_triangle_zero_other<f32>(MatrixUplo, usize, const f32*, usize, f32*, usize) noexcept;
extern template void copy_triangle_zero_other<f64>(MatrixUplo, usize, const f64*, usize, f64*, usize) noexcept;
extern template void copy_triangle_zero_other<c32>(MatrixUplo, usize, const c32*, usize, c32*, usize) noexcept;
extern template void copy_triangle_zero_other<c64>(MatrixUplo, usize, const c64*, usize, c64*, usize) noexcept;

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
[[nodiscard]] inline Result<RealOf<T>> matrix_norm(
    StridedMatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    Allocator* alloc = nullptr
) {
    if (a.empty()) return RealOf<T>{0};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    return lapack::matrix_norm(norm, a.rows(), a.cols(), a.data(), lda, alloc);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MA>>> matrix_norm(
    MA a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return matrix_norm<T>(StridedMatRef<T>(a), norm, alloc);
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
[[nodiscard]] inline Result<RealOf<T>> sym_norm(
    StridedMatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    return lapack::sym_norm(norm, uplo, a.rows(), a.data(), lda, alloc);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MA>>> sym_norm(
    MA a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return sym_norm<T>(StridedMatRef<T>(a), norm, uplo, alloc);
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
[[nodiscard]] inline Result<RealOf<T>> herm_norm(
    StridedMatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    return lapack::herm_norm(norm, uplo, a.rows(), a.data(), lda, alloc);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MA>>> herm_norm(
    MA a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return herm_norm<T>(StridedMatRef<T>(a), norm, uplo, alloc);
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
[[nodiscard]] inline Result<RealOf<T>> tri_norm(
    StridedMatRef<T> a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return RealOf<T>{0};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    return lapack::tri_norm(norm, uplo, diag, a.rows(), a.data(), lda, alloc);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MA>>> tri_norm(
    MA a,
    MatrixNorm norm = MatrixNorm::Frobenius,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return tri_norm<T>(StridedMatRef<T>(a), norm, uplo, diag, alloc);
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
[[nodiscard]] inline Error row_permute(
    ArrayRef<i32> piv,
    usize k1,
    usize k2,
    isize incx,
    MutStridedMatRef<T> a
) noexcept {
    if (a.empty() || k2 > a.rows() || piv.size() < k2) return Error{ErrorCode::InvalidArgument};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    lapack::row_permute(a.cols(), a.data(), lda, k1, k2, piv.data(), incx);
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error row_permute(ArrayRef<i32> piv, usize k1, usize k2, MutStridedMatRef<T> a) noexcept {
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
[[nodiscard]] inline Error lu_factor(MutStridedMatRef<T> a, MutArrayRef<i32> piv) noexcept {
    if (a.empty()) return Error::ok();
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (piv.size() < min_mn || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::lu_factor(a.rows(), a.cols(), a.data(), lda, piv.data())) {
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
[[nodiscard]] inline Error lu_factor_general(MutStridedMatRef<T> a, MutArrayRef<i32> piv) noexcept {
    if (a.empty()) return Error::ok();
    const usize min_mn = (a.rows() < a.cols()) ? a.rows() : a.cols();
    usize lda = 1;
    if (piv.size() < min_mn || !detail::extract_col_major_lda(a.as_ref(), lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::lu_factor_general(a.rows(), a.cols(), a.data(), lda, piv.data())) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    MatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutMatRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error lu_solve(MatRef<T> lu, ArrayRef<i32> piv, MutMatRef<ScalarOf<T>> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    StridedMatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize ldlu = 1;
    usize ldb = 1;
    if (piv.size() < n || b.rows() != n || !detail::extract_col_major_lda(lu, ldlu) ||
        !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::lu_solve(trans, n, b.cols(), lu.data(), ldlu, piv.data(), b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    StridedMatRef<T> lu,
    ArrayRef<i32> piv,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <AnyMatView MLU, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MLU>, MatScalarOf<MB>> &&
             (!(IsSame<MLU, MatRef<MatScalarOf<MLU>>> && IsSame<MB, MutMatRef<MatScalarOf<MLU>>>)) &&
             (!IsSame<MLU, StridedMatRef<MatScalarOf<MLU>>>)
[[nodiscard]] inline Error lu_solve(MLU lu, ArrayRef<i32> piv, MatrixTranspose trans, MB b) noexcept {
    using T = MatScalarOf<MLU>;
    return lu_solve<T>(StridedMatRef<T>(lu), piv, trans, MutStridedMatRef<T>(b));
}

template <AnyMatView MLU, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MLU>, MatScalarOf<MB>> &&
             (!(IsSame<MLU, MatRef<MatScalarOf<MLU>>> && IsSame<MB, MutMatRef<MatScalarOf<MLU>>>)) &&
             (!IsSame<MLU, StridedMatRef<MatScalarOf<MLU>>>)
[[nodiscard]] inline Error lu_solve(MLU lu, ArrayRef<i32> piv, MB b) noexcept {
    using T = MatScalarOf<MLU>;
    return lu_solve<T>(StridedMatRef<T>(lu), piv, MatrixTranspose::NoTrans, MutStridedMatRef<T>(b));
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    MatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutArrayRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error lu_solve(MatRef<T> lu, ArrayRef<i32> piv, MutArrayRef<ScalarOf<T>> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(
    StridedMatRef<T> lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0) return Error::ok();
    usize ldlu = 1;
    if (piv.size() < n || b.size() != n || !detail::extract_col_major_lda(lu, ldlu)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::lu_solve(trans, n, 1, lu.data(), ldlu, piv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error lu_solve(StridedMatRef<T> lu, ArrayRef<i32> piv, MutArrayRef<ScalarOf<T>> b) noexcept {
    return lu_solve(lu, piv, MatrixTranspose::NoTrans, b);
}

template <AnyMatView MLU>
    requires(!IsSame<MLU, MatRef<MatScalarOf<MLU>>>) && (!IsSame<MLU, StridedMatRef<MatScalarOf<MLU>>>)
[[nodiscard]] inline Error lu_solve(
    MLU lu,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutArrayRef<MatScalarOf<MLU>> b
) noexcept {
    using T = MatScalarOf<MLU>;
    return lu_solve<T>(StridedMatRef<T>(lu), piv, trans, b);
}

template <AnyMatView MLU>
    requires(!IsSame<MLU, MatRef<MatScalarOf<MLU>>>) && (!IsSame<MLU, StridedMatRef<MatScalarOf<MLU>>>)
[[nodiscard]] inline Error lu_solve(MLU lu, ArrayRef<i32> piv, MutArrayRef<MatScalarOf<MLU>> b) noexcept {
    using T = MatScalarOf<MLU>;
    return lu_solve<T>(StridedMatRef<T>(lu), piv, MatrixTranspose::NoTrans, b);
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
[[nodiscard]] inline Error lu_inv(ArrayRef<i32> piv, MutStridedMatRef<T> lu, Allocator* alloc = nullptr) {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = lu.rows();
    if (n == 0) return Error::ok();
    usize ldlu = 1;
    if (piv.size() < n || !detail::extract_col_major_lda(lu.as_ref(), ldlu)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::lu_inv(n, lu.data(), ldlu, piv.data(), alloc)) {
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
[[nodiscard]] inline Result<RealOf<T>> lu_rcond(
    StridedMatRef<T> lu,
    RealOf<T> anorm,
    MatrixNorm norm = MatrixNorm::One,
    Allocator* alloc = nullptr
) {
    if (lu.rows() != lu.cols()) return Error{ErrorCode::InvalidArgument};
    usize ldlu = 1;
    if (!detail::extract_col_major_lda(lu, ldlu)) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!lapack::lu_rcond(norm, lu.rows(), lu.data(), ldlu, anorm, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <AnyMatView MLU>
    requires(!IsSame<MLU, MatRef<MatScalarOf<MLU>>>) && (!IsSame<MLU, StridedMatRef<MatScalarOf<MLU>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MLU>>> lu_rcond(
    MLU lu,
    RealOf<MatScalarOf<MLU>> anorm,
    MatrixNorm norm = MatrixNorm::One,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MLU>;
    return lu_rcond<T>(StridedMatRef<T>(lu), anorm, norm, alloc);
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
        a.rows(), a.cols(), a.data(), a.rows(), r.data(), c.data(), &info.row_cond, &info.col_cond, &info.max_abs
    );
    if (code > 0) {
        info.zero_row = as<usize>(code - 1);
    } else if (code < 0) {
        info.zero_col = as<usize>(-code - 1);
    }
    return info;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<EquilibrateInfo<RealOf<T>>> equilibrate(
    StridedMatRef<T> a,
    MutArrayRef<RealOf<T>> r,
    MutArrayRef<RealOf<T>> c
) noexcept {
    using R = RealOf<T>;
    usize lda = 1;
    if (r.size() < a.rows() || c.size() < a.cols() || !detail::extract_col_major_lda(a, lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    EquilibrateInfo<R> info{};
    const isize code = lapack::equilibrate(
        a.rows(), a.cols(), a.data(), lda, r.data(), c.data(), &info.row_cond, &info.col_cond, &info.max_abs
    );
    if (code > 0) {
        info.zero_row = as<usize>(code - 1);
    } else if (code < 0) {
        info.zero_col = as<usize>(-code - 1);
    }
    return info;
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<EquilibrateInfo<RealOf<MatScalarOf<MA>>>> equilibrate(
    MA a,
    MutArrayRef<RealOf<MatScalarOf<MA>>> r,
    MutArrayRef<RealOf<MatScalarOf<MA>>> c
) noexcept {
    using T = MatScalarOf<MA>;
    return equilibrate<T>(StridedMatRef<T>(a), r, c);
}

/// Linear system / overdetermined least-squares solver `A * X = B`.
template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    MatRef<T> a,
    MatRef<ScalarOf<T>> b,
    MutMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || b.cols() == 0) return Error::ok();
    if (!lapack::la_solve(
            a.rows(), a.cols(), b.cols(), a.data(), a.rows(), b.data(), b.rows(), x.data(), x.rows(), alloc
        )) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    StridedMatRef<T> a,
    StridedMatRef<ScalarOf<T>> b,
    MutStridedMatRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.rows() != a.rows() || x.rows() != a.cols() || x.cols() != b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty() || b.cols() == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    usize ldx = 1;
    if (!detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(b, ldb) ||
        !detail::extract_col_major_lda(x.as_ref(), ldx)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::la_solve(a.rows(), a.cols(), b.cols(), a.data(), lda, b.data(), ldb, x.data(), ldx, alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <AnyMatView MA, AnyMatView MB, AnyMutMatView MX>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> && IsSame<MatScalarOf<MA>, MatScalarOf<MX>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && !detail::kIsStridedMdRef<RemoveCvRef<MB>> &&
                IsSame<MX, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error solve(MA a, MB b, MX x, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return solve<T>(StridedMatRef<T>(a), StridedMatRef<T>(b), MutStridedMatRef<T>(x), alloc);
}

/// Single-RHS linear system solver `A * x = b`.
template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    MatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    MutArrayRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (!lapack::la_solve(a.rows(), a.cols(), 1, a.data(), a.rows(), b.data(), b.size(), x.data(), x.size(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error solve(
    StridedMatRef<T> a,
    ArrayRef<ScalarOf<T>> b,
    MutArrayRef<ScalarOf<T>> x,
    Allocator* alloc = nullptr
) {
    if (b.size() != a.rows() || x.size() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::la_solve(a.rows(), a.cols(), 1, a.data(), lda, b.data(), b.size(), x.data(), x.size(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error solve(
    MA a,
    ArrayRef<MatScalarOf<MA>> b,
    MutArrayRef<MatScalarOf<MA>> x,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return solve<T>(StridedMatRef<T>(a), b, x, alloc);
}

/// Matrix inverse `A_inv = A^{-1}`.
template <LinalgScalar T>
[[nodiscard]] inline Error inv(MatRef<T> a, MutMatRef<ScalarOf<T>> a_inv, Allocator* alloc = nullptr) {
    if (a.rows() != a.cols() || a_inv.rows() != a.rows() || a_inv.cols() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (a.empty()) return Error::ok();
    if (!detail::matrix_inv(a.data(), a.rows(), a_inv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error inv(StridedMatRef<T> a, MutStridedMatRef<ScalarOf<T>> a_inv, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || a_inv.rows() != n || a_inv.cols() != n || !detail::is_valid_mut_strided_mat(a_inv)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(a_inv)) {
        if (!detail::matrix_inv(a.data(), n, a_inv.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> inv_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, inv_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (!detail::matrix_inv(a_tmp.data(), n, inv_tmp.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(inv_tmp.data(), a_inv);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MINV>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MINV>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MINV>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error inv(MA a, MINV a_inv, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return inv<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(a_inv), alloc);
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
[[nodiscard]] inline Error inv(MutStridedMatRef<T> a, Allocator* alloc = nullptr) {
    const usize n = a.rows();
    if (a.cols() != n || !detail::is_valid_mut_strided_mat(a)) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a)) {
        if (!detail::matrix_inv(a.data(), n, a.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    usize lda = 1;
    if (detail::extract_col_major_lda(a, lda)) {
        if (n > as<usize>(Limits<i32>::kMax)) return Error{ErrorCode::Overflow};
        ArenaTemp scratch = get_scratch(alloc);
        MutArrayRef<i32> piv;
        if (!detail::try_scratch_slice(scratch, n, piv)) return Error{ErrorCode::Overflow};
        if (!lapack::lu_factor(n, n, a.data(), lda, piv.data())) {
            return Error{ErrorCode::Singular};
        }
        if (!lapack::lu_inv(n, a.data(), lda, piv.data(), alloc)) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp)) return Error{ErrorCode::Overflow};
    detail::pack_col_major(a.as_ref(), a_tmp.data());
    if (!detail::matrix_inv(a_tmp.data(), n, a_tmp.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(a_tmp.data(), a);
    return Error::ok();
}

template <AnyMutMatView MA>
    requires(!IsSame<RemoveCvRef<MA>, MutMatRef<MatScalarOf<MA>>>) &&
            (!IsSame<RemoveCvRef<MA>, MutStridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error inv(MA a, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return inv<T>(MutStridedMatRef<T>(a), alloc);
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
[[nodiscard]] inline Error cholesky_factor(MatrixUplo uplo, MutStridedMatRef<T> a) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (lapack::cholesky_factor(uplo, a.rows(), a.data(), lda) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_factor(MutStridedMatRef<T> a) noexcept {
    return cholesky_factor(MatrixUplo::Lower, a);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_upper(MatRef<T> a, MutMatRef<ScalarOf<T>> r_out) noexcept {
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
[[nodiscard]] inline Error cholesky_upper(
    StridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> r_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || r_out.rows() != n || r_out.cols() != n || !detail::is_valid_mut_strided_mat(r_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(r_out)) {
        if (detail::cholesky_upper(a.data(), r_out.data(), n) != 0) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> r_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, r_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (detail::cholesky_upper(a_tmp.data(), r_tmp.data(), n) != 0) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(r_tmp.data(), r_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView MR>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MR>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<MR>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error cholesky_upper(MA a, MR r_out, Allocator* alloc = nullptr) {
    using T = MatScalarOf<MA>;
    return cholesky_upper<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(r_out), alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MatrixUplo uplo, MutMatRef<ScalarOf<T>> b) noexcept {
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
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MutMatRef<ScalarOf<T>> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(
    StridedMatRef<T> factor,
    MatrixUplo uplo,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = factor.rows();
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    if (b.rows() != n || !detail::extract_col_major_lda(factor, lda) ||
        !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::cholesky_solve(uplo, n, b.cols(), factor.data(), lda, b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(StridedMatRef<T> factor, MutStridedMatRef<ScalarOf<T>> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <AnyMatView MF, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MF>, MatScalarOf<MB>> &&
             (!(IsSame<MF, MatRef<MatScalarOf<MF>>> && IsSame<MB, MutMatRef<MatScalarOf<MF>>>)) &&
             (!IsSame<MF, StridedMatRef<MatScalarOf<MF>>>)
[[nodiscard]] inline Error cholesky_solve(MF factor, MatrixUplo uplo, MB b) noexcept {
    using T = MatScalarOf<MF>;
    return cholesky_solve<T>(StridedMatRef<T>(factor), uplo, MutStridedMatRef<T>(b));
}

template <AnyMatView MF, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MF>, MatScalarOf<MB>> &&
             (!(IsSame<MF, MatRef<MatScalarOf<MF>>> && IsSame<MB, MutMatRef<MatScalarOf<MF>>>)) &&
             (!IsSame<MF, StridedMatRef<MatScalarOf<MF>>>)
[[nodiscard]] inline Error cholesky_solve(MF factor, MB b) noexcept {
    using T = MatScalarOf<MF>;
    return cholesky_solve<T>(StridedMatRef<T>(factor), MatrixUplo::Lower, MutStridedMatRef<T>(b));
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MatrixUplo uplo, MutArrayRef<ScalarOf<T>> b) noexcept {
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
[[nodiscard]] inline Error cholesky_solve(MatRef<T> factor, MutArrayRef<ScalarOf<T>> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(
    StridedMatRef<T> factor,
    MatrixUplo uplo,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = factor.rows();
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (b.size() != n || !detail::extract_col_major_lda(factor, lda)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::cholesky_solve(uplo, n, 1, factor.data(), lda, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_solve(StridedMatRef<T> factor, MutArrayRef<ScalarOf<T>> b) noexcept {
    return cholesky_solve(factor, MatrixUplo::Lower, b);
}

template <AnyMatView MF>
    requires(!IsSame<MF, MatRef<MatScalarOf<MF>>>) && (!IsSame<MF, StridedMatRef<MatScalarOf<MF>>>)
[[nodiscard]] inline Error cholesky_solve(MF factor, MatrixUplo uplo, MutArrayRef<MatScalarOf<MF>> b) noexcept {
    using T = MatScalarOf<MF>;
    return cholesky_solve<T>(StridedMatRef<T>(factor), uplo, b);
}

template <AnyMatView MF>
    requires(!IsSame<MF, MatRef<MatScalarOf<MF>>>) && (!IsSame<MF, StridedMatRef<MatScalarOf<MF>>>)
[[nodiscard]] inline Error cholesky_solve(MF factor, MutArrayRef<MatScalarOf<MF>> b) noexcept {
    using T = MatScalarOf<MF>;
    return cholesky_solve<T>(StridedMatRef<T>(factor), MatrixUplo::Lower, b);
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
[[nodiscard]] inline Error cholesky_inv(MatrixUplo uplo, MutStridedMatRef<T> factor) noexcept {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    if (factor.empty()) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(factor.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::cholesky_inv(uplo, factor.rows(), factor.data(), lda)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error cholesky_inv(MutStridedMatRef<T> factor) noexcept {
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

template <LinalgScalar T>
[[nodiscard]] inline Result<RealOf<T>> cholesky_rcond(
    StridedMatRef<T> factor,
    RealOf<T> anorm,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    if (factor.rows() != factor.cols()) return Error{ErrorCode::InvalidArgument};
    usize lda = 1;
    if (!detail::extract_col_major_lda(factor, lda)) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!lapack::cholesky_rcond(uplo, factor.rows(), factor.data(), lda, anorm, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <AnyMatView MF>
    requires(!IsSame<MF, MatRef<MatScalarOf<MF>>>) && (!IsSame<MF, StridedMatRef<MatScalarOf<MF>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MF>>> cholesky_rcond(
    MF factor,
    RealOf<MatScalarOf<MF>> anorm,
    MatrixUplo uplo = MatrixUplo::Lower,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MF>;
    return cholesky_rcond<T>(StridedMatRef<T>(factor), anorm, uplo, alloc);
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
    keel::discard(lapack::cholesky_pivoted(uplo, a.rows(), a.data(), a.rows(), piv.data(), &rank, tol, alloc));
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
[[nodiscard]] inline Result<usize> cholesky_pivoted(
    MatrixUplo uplo,
    RealOf<T> tol,
    MutStridedMatRef<T> a,
    MutArrayRef<i32> piv,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols() || piv.size() < a.rows()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return usize{0};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    usize rank = 0;
    keel::discard(lapack::cholesky_pivoted(uplo, a.rows(), a.data(), lda, piv.data(), &rank, tol, alloc));
    return rank;
}

template <LinalgScalar T>
[[nodiscard]] inline Result<usize> cholesky_pivoted(
    MutStridedMatRef<T> a,
    MutArrayRef<i32> piv,
    Allocator* alloc = nullptr
) {
    return cholesky_pivoted(MatrixUplo::Upper, as<RealOf<T>>(-1), a, piv, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_factor(
    MatRef<T> a,
    MutMatRef<ScalarOf<T>> l_out,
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

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_factor(
    StridedMatRef<T> a,
    MutStridedMatRef<ScalarOf<T>> l_out,
    MutArrayRef<RealOf<T>> d_out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || l_out.rows() != n || l_out.cols() != n || d_out.size() < n ||
        !detail::is_valid_mut_strided_mat(l_out)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (detail::is_contiguous_col_major(a) && detail::is_contiguous_col_major(l_out)) {
        if (detail::ldl_factor(a.data(), n, l_out.data(), d_out.data(), alloc) != 0) {
            return Error{ErrorCode::Singular};
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<T> a_tmp;
    MutArrayRef<T> l_tmp;
    if (!detail::try_scratch_mat(scratch, n, n, a_tmp) || !detail::try_scratch_mat(scratch, n, n, l_tmp)) {
        return Error{ErrorCode::Overflow};
    }
    detail::pack_col_major(a, a_tmp.data());
    if (detail::ldl_factor(a_tmp.data(), n, l_tmp.data(), d_out.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    detail::unpack_col_major(l_tmp.data(), l_out);
    return Error::ok();
}

template <AnyMatView MA, AnyMutMatView ML>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<ML>> &&
             (!(IsSame<RemoveCvRef<MA>, MatRef<MatScalarOf<MA>>> &&
                IsSame<RemoveCvRef<ML>, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<RemoveCvRef<MA>, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ldl_factor(
    MA a,
    ML l_out,
    MutArrayRef<RealOf<MatScalarOf<MA>>> d_out,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return ldl_factor<T>(StridedMatRef<T>(a), MutStridedMatRef<T>(l_out), d_out, alloc);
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
[[nodiscard]] inline Error ldl_bunch_kaufman(
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (lapack::ldl_bunch_kaufman(uplo, n, a.data(), lda, ipiv.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman(
    MutStridedMatRef<T> a,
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
    MutMatRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MutMatRef<ScalarOf<T>> b
) noexcept {
    return ldl_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::ldl_bunch_kaufman_solve(uplo, n, b.cols(), a.data(), lda, ipiv.data(), b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    return ldl_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(MA a, ArrayRef<i32> ipiv, MatrixUplo uplo, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return ldl_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, uplo, MutStridedMatRef<T>(b));
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(MA a, ArrayRef<i32> ipiv, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return ldl_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, MatrixUplo::Lower, MutStridedMatRef<T>(b));
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!lapack::ldl_bunch_kaufman_solve(uplo, n, 1, a.data(), n, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    return ldl_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::ldl_bunch_kaufman_solve(uplo, n, 1, a.data(), lda, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    return ldl_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MA a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutArrayRef<MatScalarOf<MA>> b
) noexcept {
    using T = MatScalarOf<MA>;
    return ldl_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, uplo, b);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error ldl_bunch_kaufman_solve(
    MA a,
    ArrayRef<i32> ipiv,
    MutArrayRef<MatScalarOf<MA>> b
) noexcept {
    using T = MatScalarOf<MA>;
    return ldl_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, MatrixUplo::Lower, b);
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
[[nodiscard]] inline Error ldl_bunch_kaufman_inv(
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::ldl_bunch_kaufman_inv(uplo, n, a.data(), lda, ipiv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error ldl_bunch_kaufman_inv(ArrayRef<i32> ipiv, MutStridedMatRef<T> a, Allocator* alloc = nullptr) {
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
[[nodiscard]] inline Error sym_bunch_kaufman(
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    MutArrayRef<i32> ipiv,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (lapack::sym_bunch_kaufman(uplo, n, a.data(), lda, ipiv.data(), alloc) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman(
    MutStridedMatRef<T> a,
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
    MutMatRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MutMatRef<ScalarOf<T>> b
) noexcept {
    return sym_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::sym_bunch_kaufman_solve(uplo, n, b.cols(), a.data(), lda, ipiv.data(), b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    return sym_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error sym_bunch_kaufman_solve(MA a, ArrayRef<i32> ipiv, MatrixUplo uplo, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return sym_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, uplo, MutStridedMatRef<T>(b));
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error sym_bunch_kaufman_solve(MA a, ArrayRef<i32> ipiv, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return sym_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, MatrixUplo::Lower, MutStridedMatRef<T>(b));
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!lapack::sym_bunch_kaufman_solve(uplo, n, 1, a.data(), n, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MatRef<T> a,
    ArrayRef<i32> ipiv,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    return sym_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::sym_bunch_kaufman_solve(uplo, n, 1, a.data(), lda, ipiv.data(), b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    StridedMatRef<T> a,
    ArrayRef<i32> ipiv,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    return sym_bunch_kaufman_solve(a, ipiv, MatrixUplo::Lower, b);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MA a,
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutArrayRef<MatScalarOf<MA>> b
) noexcept {
    using T = MatScalarOf<MA>;
    return sym_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, uplo, b);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error sym_bunch_kaufman_solve(
    MA a,
    ArrayRef<i32> ipiv,
    MutArrayRef<MatScalarOf<MA>> b
) noexcept {
    using T = MatScalarOf<MA>;
    return sym_bunch_kaufman_solve<T>(StridedMatRef<T>(a), ipiv, MatrixUplo::Lower, b);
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
[[nodiscard]] inline Error sym_bunch_kaufman_inv(
    ArrayRef<i32> ipiv,
    MatrixUplo uplo,
    MutStridedMatRef<T> a,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || ipiv.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::sym_bunch_kaufman_inv(uplo, n, a.data(), lda, ipiv.data(), alloc)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error sym_bunch_kaufman_inv(ArrayRef<i32> ipiv, MutStridedMatRef<T> a, Allocator* alloc = nullptr) {
    return sym_bunch_kaufman_inv(ipiv, MatrixUplo::Lower, a, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutMatRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error tri_solve(MatRef<T> a, MutMatRef<ScalarOf<T>> b) noexcept {
    return tri_solve(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize lda = 1;
    usize ldb = 1;
    if (!detail::extract_col_major_lda(a, lda) || !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::tri_solve(uplo, trans, diag, n, b.cols(), a.data(), lda, b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(StridedMatRef<T> a, MutStridedMatRef<ScalarOf<T>> b) noexcept {
    return tri_solve(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error tri_solve(
    MA a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MB b
) noexcept {
    using T = MatScalarOf<MA>;
    return tri_solve<T>(StridedMatRef<T>(a), uplo, trans, diag, MutStridedMatRef<T>(b));
}

template <AnyMatView MA, AnyMutMatView MB>
    requires IsSame<MatScalarOf<MA>, MatScalarOf<MB>> &&
             (!(IsSame<MA, MatRef<MatScalarOf<MA>>> && IsSame<MB, MutMatRef<MatScalarOf<MA>>>)) &&
             (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error tri_solve(MA a, MB b) noexcept {
    using T = MatScalarOf<MA>;
    return tri_solve<T>(
        StridedMatRef<T>(a), MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, MutStridedMatRef<T>(b)
    );
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(
    MatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    if (!lapack::tri_solve(uplo, trans, diag, n, 1, a.data(), n, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(MatRef<T> a, MutArrayRef<ScalarOf<T>> b) noexcept {
    return tri_solve(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(
    StridedMatRef<T> a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<ScalarOf<T>> b
) noexcept {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::tri_solve(uplo, trans, diag, n, 1, a.data(), lda, b.data(), n)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_solve(StridedMatRef<T> a, MutArrayRef<ScalarOf<T>> b) noexcept {
    return tri_solve(a, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error tri_solve(
    MA a,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    MutArrayRef<MatScalarOf<MA>> b
) noexcept {
    using T = MatScalarOf<MA>;
    return tri_solve<T>(StridedMatRef<T>(a), uplo, trans, diag, b);
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Error tri_solve(MA a, MutArrayRef<MatScalarOf<MA>> b) noexcept {
    using T = MatScalarOf<MA>;
    return tri_solve<T>(StridedMatRef<T>(a), MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, b);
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
[[nodiscard]] inline Error tri_inv(MatrixUplo uplo, MatrixDiag diag, MutStridedMatRef<T> a) noexcept {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    if (a.empty()) return Error::ok();
    usize lda = 1;
    if (!detail::extract_col_major_lda(a.as_ref(), lda)) return Error{ErrorCode::InvalidArgument};
    if (!lapack::tri_inv(uplo, diag, a.rows(), a.data(), lda)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tri_inv(MutStridedMatRef<T> a) noexcept {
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
[[nodiscard]] inline Result<RealOf<T>> tri_rcond(
    StridedMatRef<T> a,
    MatrixNorm norm = MatrixNorm::One,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    usize lda = 1;
    if (!detail::extract_col_major_lda(a, lda)) return Error{ErrorCode::InvalidArgument};
    RealOf<T> rc = RealOf<T>{0};
    if (!lapack::tri_rcond(norm, uplo, diag, a.rows(), a.data(), lda, &rc, alloc)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return rc;
}

template <AnyMatView MA>
    requires(!IsSame<MA, MatRef<MatScalarOf<MA>>>) && (!IsSame<MA, StridedMatRef<MatScalarOf<MA>>>)
[[nodiscard]] inline Result<RealOf<MatScalarOf<MA>>> tri_rcond(
    MA a,
    MatrixNorm norm = MatrixNorm::One,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixDiag diag = MatrixDiag::NonUnit,
    Allocator* alloc = nullptr
) {
    using T = MatScalarOf<MA>;
    return tri_rcond<T>(StridedMatRef<T>(a), norm, uplo, diag, alloc);
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_solve(
    MutArrayRef<ScalarOf<T>> dl,
    MutArrayRef<ScalarOf<T>> d,
    MutArrayRef<ScalarOf<T>> du,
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
    MutArrayRef<ScalarOf<T>> dl,
    MutArrayRef<ScalarOf<T>> d,
    MutArrayRef<ScalarOf<T>> du,
    MutStridedMatRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize ldb = 1;
    if (b.rows() != n || dl.size() < (n - 1) || du.size() < (n - 1) ||
        !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::tridiag_solve(n, b.cols(), dl.data(), d.data(), du.data(), b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error tridiag_solve(
    MutArrayRef<ScalarOf<T>> dl,
    MutArrayRef<ScalarOf<T>> d,
    MutArrayRef<ScalarOf<T>> du,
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
    MutArrayRef<ScalarOf<T>> e,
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
    MutArrayRef<ScalarOf<T>> e,
    MutStridedMatRef<T> b
) noexcept {
    const usize n = d.size();
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize ldb = 1;
    if (b.rows() != n || e.size() < (n - 1) || !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::spd_tridiag_solve(n, b.cols(), d.data(), e.data(), b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error spd_tridiag_solve(
    MutArrayRef<RealOf<T>> d,
    MutArrayRef<ScalarOf<T>> e,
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
[[nodiscard]] inline Error band_lu_factor(
    usize m,
    usize kl,
    usize ku,
    MutStridedMatRef<T> ab,
    MutArrayRef<i32> piv
) noexcept {
    const usize n = ab.cols();
    const usize min_mn = (m < n) ? m : n;
    if (m == 0 || n == 0) return Error::ok();
    usize ldab = 1;
    if (ab.rows() < (2 * kl + ku + 1) || piv.size() < min_mn || !detail::extract_col_major_lda(ab.as_ref(), ldab)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::band_lu_factor(m, n, kl, ku, ab.data(), ldab, piv.data())) {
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
    MutMatRef<ScalarOf<T>> b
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
    MutMatRef<ScalarOf<T>> b
) noexcept {
    return band_lu_solve(ab, kl, ku, piv, MatrixTranspose::NoTrans, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_solve(
    StridedMatRef<T> ab,
    usize kl,
    usize ku,
    ArrayRef<i32> piv,
    MatrixTranspose trans,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    const usize n = ab.cols();
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize ldab = 1;
    usize ldb = 1;
    if (ab.rows() < (2 * kl + ku + 1) || piv.size() < n || b.rows() != n ||
        !detail::extract_col_major_lda(ab, ldab) || !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::band_lu_solve(trans, n, kl, ku, b.cols(), ab.data(), ldab, piv.data(), b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_lu_solve(
    StridedMatRef<T> ab,
    usize kl,
    usize ku,
    ArrayRef<i32> piv,
    MutStridedMatRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error band_cholesky_factor(
    usize kd,
    MatrixUplo uplo,
    MutStridedMatRef<T> ab
) noexcept {
    const usize n = ab.cols();
    if (n == 0) return Error::ok();
    usize ldab = 1;
    if (ab.rows() < (kd + 1) || !detail::extract_col_major_lda(ab.as_ref(), ldab)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (lapack::band_cholesky_factor(uplo, n, kd, ab.data(), ldab) != 0) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_factor(usize kd, MutStridedMatRef<T> ab) noexcept {
    return band_cholesky_factor(kd, MatrixUplo::Upper, ab);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(
    MatRef<T> ab,
    usize kd,
    MatrixUplo uplo,
    MutMatRef<ScalarOf<T>> b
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
[[nodiscard]] inline Error band_cholesky_solve(MatRef<T> ab, usize kd, MutMatRef<ScalarOf<T>> b) noexcept {
    return band_cholesky_solve(ab, kd, MatrixUplo::Upper, b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(
    StridedMatRef<T> ab,
    usize kd,
    MatrixUplo uplo,
    MutStridedMatRef<ScalarOf<T>> b
) noexcept {
    const usize n = ab.cols();
    if (n == 0 || b.cols() == 0) return Error::ok();
    usize ldab = 1;
    usize ldb = 1;
    if (ab.rows() < (kd + 1) || b.rows() != n || !detail::extract_col_major_lda(ab, ldab) ||
        !detail::extract_col_major_lda(b.as_ref(), ldb)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!lapack::band_cholesky_solve(uplo, n, kd, b.cols(), ab.data(), ldab, b.data(), ldb)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error band_cholesky_solve(StridedMatRef<T> ab, usize kd, MutStridedMatRef<ScalarOf<T>> b) noexcept {
    return band_cholesky_solve(ab, kd, MatrixUplo::Upper, b);
}

/// Backward substitution on an `n x n` upper-triangular matrix `u` (column-major)
/// for `nrhs` right-hand side columns in `x` (`n x nrhs`), dividing by diagonal
/// pivots under IEEE-754 arithmetic even when `u(j, j) == 0`.
template <LinalgScalar T>
inline void solve_singular_upper_tri(const T* u, T* x, usize n, usize nrhs) noexcept {
    if (n == 0u || nrhs == 0u || u == nullptr || x == nullptr) return;
    for (usize r = 0u; r < nrhs; ++r) {
        T* x_col = x + r * n;
        for (usize j = n; j-- > 0u;) {
            x_col[j] /= u[j + j * n];
            const T xj = x_col[j];
            if (xj != T{}) {
                for (usize i = 0u; i < j; ++i) {
                    const T uij = u[i + j * n];
                    if (uij != T{}) {
                        x_col[i] -= uij * xj;
                    }
                }
            }
        }
    }
}

} // namespace keel::linalg
