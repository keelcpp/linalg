#pragma once

#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Linear Solvers, Matrix Norms, LU, Cholesky, Bunch-Kaufman & Banded LAPACK
// (Column-Major across f32, f64, c32, c64)
// ============================================================================

#define KEEL_LINALG_DECLARE_SOLVE_API(T, R)                                                                            \
    [[nodiscard]] R matrix_norm(MatrixNorm norm, usize m, usize n, const T* A, usize lda,                              \
                                Allocator* alloc = nullptr) noexcept;                                                  \
    [[nodiscard]] R sym_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* A, usize lda,                         \
                             Allocator* alloc = nullptr) noexcept;                                                     \
    [[nodiscard]] R herm_norm(MatrixNorm norm, MatrixUplo uplo, usize n, const T* A, usize lda,                        \
                              Allocator* alloc = nullptr) noexcept;                                                    \
    [[nodiscard]] R tri_norm(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda,        \
                             Allocator* alloc = nullptr) noexcept;                                                     \
                                                                                                                       \
    void row_permute(usize n, T* A, usize lda, usize k1, usize k2, const i32* piv, isize incx = 1) noexcept;           \
    [[nodiscard]] bool lu_factor(T* A, usize lda, i32* piv, usize m, usize n) noexcept;                                \
    bool lu_factor_general(T* A, usize m, usize n, i32* piv) noexcept;                                                 \
    bool lu_factor_general(T* A, usize lda, usize m, usize n, i32* piv) noexcept;                                      \
    [[nodiscard]] bool lu_solve(MatrixTranspose trans, usize n, usize nrhs, const T* LU, usize ldlu, const i32* piv,   \
                                T* B, usize ldb) noexcept;                                                             \
    [[nodiscard]] bool lu_solve(usize n, usize nrhs, const T* LU, usize ldlu, const i32* piv, T* B,                    \
                                usize ldb) noexcept;                                                                   \
    [[nodiscard]] bool lu_inv(usize n, T* LU, usize ldlu, const i32* piv, Allocator* alloc = nullptr) noexcept;        \
    [[nodiscard]] bool lu_rcond(MatrixNorm norm, usize n, const T* LU, usize ldlu, R anorm, R* rcond,                  \
                                Allocator* alloc = nullptr) noexcept;                                                  \
    [[nodiscard]] isize equilibrate(usize m, usize n, const T* A, usize lda, R* r, R* c, R* rowcnd, R* colcnd,         \
                                    R* amax) noexcept;                                                                 \
    [[nodiscard]] bool la_solve(const T* A, usize m, usize n, const T* B, usize nrhs, T* X,                            \
                                Allocator* alloc = nullptr) noexcept;                                                  \
    [[nodiscard]] bool matrix_inv(const T* A, usize n, T* A_inv, Allocator* alloc = nullptr) noexcept;                 \
                                                                                                                       \
    [[nodiscard]] usize cholesky_factor(MatrixUplo uplo, usize n, T* A, usize lda) noexcept;                           \
    [[nodiscard]] usize cholesky_upper(const T* A, T* R_out, usize n) noexcept;                                        \
    [[nodiscard]] bool cholesky_solve(MatrixUplo uplo, usize n, usize nrhs, const T* L_or_U, usize lda, T* B,          \
                                      usize ldb) noexcept;                                                             \
    [[nodiscard]] bool cholesky_inv(MatrixUplo uplo, usize n, T* L_or_U, usize lda) noexcept;                          \
    [[nodiscard]] bool cholesky_rcond(MatrixUplo uplo, usize n, const T* L_or_U, usize lda, R anorm, R* rcond,         \
                                      Allocator* alloc = nullptr) noexcept;                                            \
    [[nodiscard]] usize cholesky_pivoted(MatrixUplo uplo, usize n, T* A, usize lda, i32* piv, usize* rank_out,         \
                                         R tol = as<R>(-1), Allocator* alloc = nullptr) noexcept;                      \
                                                                                                                       \
    [[nodiscard]] usize ldl_factor(const T* A, usize n, T* L, R* D, Allocator* alloc = nullptr) noexcept;              \
    [[nodiscard]] usize ldl_bunch_kaufman(MatrixUplo uplo, usize n, T* A, usize lda, i32* ipiv,                        \
                                          Allocator* alloc = nullptr) noexcept;                                        \
    [[nodiscard]] bool ldl_bunch_kaufman_solve(MatrixUplo uplo, usize n, usize nrhs, const T* A, usize lda,            \
                                               const i32* ipiv, T* B, usize ldb) noexcept;                             \
    [[nodiscard]] bool ldl_bunch_kaufman_inv(MatrixUplo uplo, usize n, T* A, usize lda, const i32* ipiv,               \
                                             Allocator* alloc = nullptr) noexcept;                                     \
    [[nodiscard]] usize sym_bunch_kaufman(MatrixUplo uplo, usize n, T* A, usize lda, i32* ipiv,                        \
                                          Allocator* alloc = nullptr) noexcept;                                        \
    [[nodiscard]] bool sym_bunch_kaufman_solve(MatrixUplo uplo, usize n, usize nrhs, const T* A, usize lda,            \
                                               const i32* ipiv, T* B, usize ldb) noexcept;                             \
    [[nodiscard]] bool sym_bunch_kaufman_inv(MatrixUplo uplo, usize n, T* A, usize lda, const i32* ipiv,               \
                                             Allocator* alloc = nullptr) noexcept;                                     \
                                                                                                                       \
    [[nodiscard]] bool tri_solve(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize nrhs,         \
                                 const T* A, usize lda, T* B, usize ldb) noexcept;                                     \
    [[nodiscard]] bool tri_inv(MatrixUplo uplo, MatrixDiag diag, usize n, T* A, usize lda) noexcept;                   \
    [[nodiscard]] bool tri_rcond(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda,    \
                                 R* rcond, Allocator* alloc = nullptr) noexcept;                                       \
                                                                                                                       \
    [[nodiscard]] bool tridiag_solve(usize n, usize nrhs, T* dl, T* d, T* du, T* B, usize ldb) noexcept;               \
    [[nodiscard]] bool spd_tridiag_solve(usize n, usize nrhs, R* d, T* e, T* B, usize ldb) noexcept;                   \
                                                                                                                       \
    [[nodiscard]] bool band_lu_factor(usize m, usize n, usize kl, usize ku, T* AB, usize ldab, i32* piv) noexcept;     \
    [[nodiscard]] bool band_lu_solve(MatrixTranspose trans, usize n, usize kl, usize ku, usize nrhs, const T* AB,      \
                                     usize ldab, const i32* piv, T* B, usize ldb) noexcept;                            \
    [[nodiscard]] bool band_lu_solve(usize n, usize kl, usize ku, usize nrhs, const T* AB, usize ldab, const i32* piv, \
                                     T* B, usize ldb) noexcept;                                                        \
    [[nodiscard]] usize band_cholesky_factor(MatrixUplo uplo, usize n, usize kd, T* AB, usize ldab) noexcept;          \
    [[nodiscard]] bool band_cholesky_solve(MatrixUplo uplo, usize n, usize kd, usize nrhs, const T* AB, usize ldab,    \
                                           T* B, usize ldb) noexcept;

KEEL_LINALG_DECLARE_SOLVE_API(f32, f32)
KEEL_LINALG_DECLARE_SOLVE_API(f64, f64)
KEEL_LINALG_DECLARE_SOLVE_API(c32, f32)
KEEL_LINALG_DECLARE_SOLVE_API(c64, f64)

#undef KEEL_LINALG_DECLARE_SOLVE_API

} // namespace keel::linalg
