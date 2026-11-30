#pragma once

#include "keel/error.h"
#include "keel/linalg/types.h"
#include "keel/md_ref.h"

namespace keel::linalg::blas {

// ============================================================================
// Low-Level BLAS Level 3 Kernels (Raw Pointers & Leading Dimensions)
// ============================================================================

void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f32 alpha, const f32* A, usize lda,
          const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f64 alpha, const f64* A, usize lda,
          const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c32 alpha, const c32* A, usize lda,
          const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void gemm(MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c64 alpha, const c64* A, usize lda,
          const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f32 alpha,
          const f32* A, usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, f64 alpha,
          const f64* A, usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c32 alpha,
          const c32* A, usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, usize m, usize n, usize k, c64 alpha,
          const c64* A, usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, f32 alpha,
          const f32* A, usize lda, f32* B, usize ldb) noexcept;
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, f64 alpha,
          const f64* A, usize lda, f64* B, usize ldb) noexcept;
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, c32 alpha,
          const c32* A, usize lda, c32* B, usize ldb) noexcept;
void trsm(MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m, usize n, c64 alpha,
          const c64* A, usize lda, c64* B, usize ldb) noexcept;

void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept;
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept;
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept;
void trsm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize m,
          usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept;

void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, f32 alpha,
          const f32* A, usize lda, f32* B, usize ldb) noexcept;
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, f64 alpha,
          const f64* A, usize lda, f64* B, usize ldb) noexcept;
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, c32 alpha,
          const c32* A, usize lda, c32* B, usize ldb) noexcept;
void trmm(MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m, usize n, c64 alpha,
          const c64* A, usize lda, c64* B, usize ldb) noexcept;

void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, f32 alpha, const f32* A, usize lda, f32* B, usize ldb) noexcept;
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, f64 alpha, const f64* A, usize lda, f64* B, usize ldb) noexcept;
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, c32 alpha, const c32* A, usize lda, c32* B, usize ldb) noexcept;
void trmm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, MatrixTranspose transa, MatrixDiag diag, usize m,
          usize n, c64 alpha, const c64* A, usize lda, c64* B, usize ldb) noexcept;

void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, f32 beta,
          f32* C, usize ldc) noexcept;
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, f64 beta,
          f64* C, usize ldc) noexcept;
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A, usize lda, c32 beta,
          c32* C, usize ldc) noexcept;
void syrk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, c64 beta,
          c64* C, usize ldc) noexcept;

void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
          usize lda, f32 beta, f32* C, usize ldc) noexcept;
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
          usize lda, f64 beta, f64* C, usize ldc) noexcept;
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
          usize lda, c32 beta, c32* C, usize ldc) noexcept;
void syrk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
          usize lda, c64 beta, c64* C, usize ldc) noexcept;

void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, f32 beta,
          f32* C, usize ldc) noexcept;
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, f64 beta,
          f64* C, usize ldc) noexcept;
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const c32* A, usize lda, f32 beta,
          c32* C, usize ldc) noexcept;
void herk(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const c64* A, usize lda, f64 beta,
          c64* C, usize ldc) noexcept;

void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
          usize lda, f32 beta, f32* C, usize ldc) noexcept;
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
          usize lda, f64 beta, f64* C, usize ldc) noexcept;
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const c32* A,
          usize lda, f32 beta, c32* C, usize ldc) noexcept;
void herk(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const c64* A,
          usize lda, f64 beta, c64* C, usize ldc) noexcept;

void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* B,
           usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* B,
           usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* B,
           usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void syr2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* B,
           usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
           usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
           usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
           usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void syr2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
           usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A, usize lda, const f32* B,
           usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A, usize lda, const f64* B,
           usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A, usize lda, const c32* B,
           usize ldb, f32 beta, c32* C, usize ldc) noexcept;
void her2k(MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A, usize lda, const c64* B,
           usize ldb, f64 beta, c64* C, usize ldc) noexcept;

void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f32 alpha, const f32* A,
           usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, f64 alpha, const f64* A,
           usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c32 alpha, const c32* A,
           usize lda, const c32* B, usize ldb, f32 beta, c32* C, usize ldc) noexcept;
void her2k(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, usize n, usize k, c64 alpha, const c64* A,
           usize lda, const c64* B, usize ldb, f64 beta, c64* C, usize ldc) noexcept;

void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* B,
          usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* B,
          usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* B,
          usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void symm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* B,
          usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda,
          const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda,
          const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda,
          const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void symm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda,
          const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda, const f32* B,
          usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda, const f64* B,
          usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda, const c32* B,
          usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void hemm(MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda, const c64* B,
          usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f32 alpha, const f32* A, usize lda,
          const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, f64 alpha, const f64* A, usize lda,
          const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c32 alpha, const c32* A, usize lda,
          const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void hemm(MatrixLayout layout, MatrixSide side, MatrixUplo uplo, usize m, usize n, c64 alpha, const c64* A, usize lda,
          const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, f32 alpha, const f32* A,
           usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, f64 alpha, const f64* A,
           usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, c32 alpha, const c32* A,
           usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void gemmt(MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k, c64 alpha, const c64* A,
           usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           f32 alpha, const f32* A, usize lda, const f32* B, usize ldb, f32 beta, f32* C, usize ldc) noexcept;
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           f64 alpha, const f64* A, usize lda, const f64* B, usize ldb, f64 beta, f64* C, usize ldc) noexcept;
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           c32 alpha, const c32* A, usize lda, const c32* B, usize ldb, c32 beta, c32* C, usize ldc) noexcept;
void gemmt(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose transa, MatrixTranspose transb, usize n, usize k,
           c64 alpha, const c64* A, usize lda, const c64* B, usize ldb, c64 beta, c64* C, usize ldc) noexcept;

[[nodiscard]] bool lu_panel(f32* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;
[[nodiscard]] bool lu_panel(f64* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;
[[nodiscard]] bool lu_panel(c32* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;
[[nodiscard]] bool lu_panel(c64* A, usize lda, i32* piv, usize m, usize n, usize offset_row = 0) noexcept;

} // namespace keel::linalg::blas

namespace keel::linalg {

// ============================================================================
// Safe Application-Level BLAS Level 3 (MatRef / MutMatRef, Column-Major)
// ============================================================================

template <LinalgScalar T>
[[nodiscard]] inline Error gemm(
    MatRef<T> a,
    MatRef<T> b,
    T alpha,
    T beta,
    MutMatRef<T> c,
    MatrixTranspose trans_a = MatrixTranspose::NoTrans,
    MatrixTranspose trans_b = MatrixTranspose::NoTrans
) noexcept {
    if (a.empty() || b.empty() || c.empty()) return Error{ErrorCode::InvalidArgument};
    const usize m = (trans_a == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k_a = (trans_a == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    const usize k_b = (trans_b == MatrixTranspose::NoTrans) ? b.rows() : b.cols();
    const usize n = (trans_b == MatrixTranspose::NoTrans) ? b.cols() : b.rows();
    if (k_a != k_b || c.rows() != m || c.cols() != n) return Error{ErrorCode::InvalidArgument};
    blas::gemm(trans_a, trans_b, m, n, k_a, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

/// Matrix-matrix product `C = op(A) * op(B)`.
template <LinalgScalar T>
[[nodiscard]] inline Error matmul(
    MatRef<T> a,
    MatRef<T> b,
    MutMatRef<T> c,
    MatrixTranspose trans_a = MatrixTranspose::NoTrans,
    MatrixTranspose trans_b = MatrixTranspose::NoTrans
) noexcept {
    return gemm(a, b, T{1}, T{0}, c, trans_a, trans_b);
}

template <LinalgScalar T>
[[nodiscard]] inline Error trsm(
    MatRef<T> a,
    T alpha,
    MutMatRef<T> b,
    MatrixSide side = MatrixSide::Left,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixTranspose trans = MatrixTranspose::NoTrans,
    MatrixDiag diag = MatrixDiag::NonUnit
) noexcept {
    if (a.empty() || b.empty() || a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize expected = (side == MatrixSide::Left) ? b.rows() : b.cols();
    if (a.rows() != expected) return Error{ErrorCode::InvalidArgument};
    blas::trsm(side, uplo, trans, diag, b.rows(), b.cols(), alpha, a.data(), a.rows(), b.data(), b.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error trmm(
    MatRef<T> a,
    T alpha,
    MutMatRef<T> b,
    MatrixSide side = MatrixSide::Left,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixTranspose trans = MatrixTranspose::NoTrans,
    MatrixDiag diag = MatrixDiag::NonUnit
) noexcept {
    if (a.empty() || b.empty() || a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize expected = (side == MatrixSide::Left) ? b.rows() : b.cols();
    if (a.rows() != expected) return Error{ErrorCode::InvalidArgument};
    blas::trmm(side, uplo, trans, diag, b.rows(), b.cols(), alpha, a.data(), a.rows(), b.data(), b.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error syrk(
    MatRef<T> a,
    T alpha,
    T beta,
    MutMatRef<T> c,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixTranspose trans = MatrixTranspose::NoTrans
) noexcept {
    if (a.empty() || c.empty() || c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    blas::syrk(uplo, trans, n, k, alpha, a.data(), a.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error herk(
    MatRef<T> a,
    RealOf<T> alpha,
    RealOf<T> beta,
    MutMatRef<T> c,
    MatrixUplo uplo = MatrixUplo::Upper,
    MatrixTranspose trans = MatrixTranspose::NoTrans
) noexcept {
    if (a.empty() || c.empty() || c.rows() != c.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = (trans == MatrixTranspose::NoTrans) ? a.rows() : a.cols();
    const usize k = (trans == MatrixTranspose::NoTrans) ? a.cols() : a.rows();
    if (c.rows() != n) return Error{ErrorCode::InvalidArgument};
    blas::herk(uplo, trans, n, k, alpha, a.data(), a.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error symm(
    MatRef<T> a,
    MatRef<T> b,
    T alpha,
    T beta,
    MutMatRef<T> c,
    MatrixSide side = MatrixSide::Left,
    MatrixUplo uplo = MatrixUplo::Lower
) noexcept {
    if (a.empty() || b.empty() || c.empty() || a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize m = b.rows();
    const usize n = b.cols();
    const usize expected = (side == MatrixSide::Left) ? m : n;
    if (a.rows() != expected || c.rows() != m || c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::symm(side, uplo, m, n, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

template <LinalgScalar T>
[[nodiscard]] inline Error hemm(
    MatRef<T> a,
    MatRef<T> b,
    T alpha,
    T beta,
    MutMatRef<T> c,
    MatrixSide side = MatrixSide::Left,
    MatrixUplo uplo = MatrixUplo::Lower
) noexcept {
    if (a.empty() || b.empty() || c.empty() || a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize m = b.rows();
    const usize n = b.cols();
    const usize expected = (side == MatrixSide::Left) ? m : n;
    if (a.rows() != expected || c.rows() != m || c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    blas::hemm(side, uplo, m, n, alpha, a.data(), a.rows(), b.data(), b.rows(), beta, c.data(), c.rows());
    return Error::ok();
}

} // namespace keel::linalg
