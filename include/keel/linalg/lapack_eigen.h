#pragma once

#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Balancing, Eigenvalue Problems, Hessenberg, Schur, and Generalized Schur (QZ)
// ============================================================================

/// Parlett-Reinsch diagonal-similarity balancing (EISPACK balanc) for n x n matrix `B` in place (f64).
///   permute : if true, isolates rows/columns first and writes 0-based swap history to `perm` (length n, optional)
///   scale   : length-n output diagonal scaling factors
///   low_out, high_out : optional 0-based active submatrix bounds [low, high]
void balance_matrix(f64* B, usize n, bool permute, f64* scale, usize* perm = nullptr, usize* low_out = nullptr,
                    usize* high_out = nullptr) noexcept;

/// Parlett-Reinsch diagonal-similarity balancing for n x n matrix `B` in place (c64).
void balance_matrix(c64* B, usize n, bool permute, f64* scale, usize* perm = nullptr, usize* low_out = nullptr,
                    usize* high_out = nullptr) noexcept;

/// Symmetric eigendecomposition A = V * diag(D) * V^T (f64, column-major n x n).
/// Uses classical Jacobi for n <= 16 and Householder tridiagonalization + implicit QL for n > 16.
/// Eigenvalues in `D[0..n-1]` are sorted in ascending order; columns of `V` are orthonormal.
void eig_sym(const f64* A, usize n, f64* V, f64* D, Allocator* alloc = nullptr) noexcept;

/// Symmetric generalized eigendecomposition A * V = B * V * diag(D) via Cholesky reduction (f64).
/// Succeeds when B is SPD (standard reduction, B-orthonormal V) or when A is SPD and B is
/// singular/indefinite (reciprocal reduction, max-entry normalized V, Inf for zero eigenvalues of B).
/// Returns true if handled via symmetric Cholesky reduction, false if neither A nor B is SPD
/// (caller should fall back to general `qz_factor`).
[[nodiscard]] bool eig_sym_generalized(const f64* A, const f64* B, usize n, f64* V, f64* D,
                                       Allocator* alloc = nullptr) noexcept;

/// Compute the `k` smallest-magnitude generalized eigenpairs of symmetric `(A, B)` with SPD `A`
/// via skyline Cholesky + reorthogonalized Lanczos on H = R_A^{-T} B R_A^{-1}.
///   V : n x k column-major eigenvectors
///   D : length k eigenvalues sorted in ascending algebraic order
/// Returns true on success, false if `A` is not SPD or the Krylov subspace has dimension < k.
[[nodiscard]] bool eigs_sym_generalized_smallest_abs(const f64* A, const f64* B, usize n, usize k, f64* V, f64* D,
                                                     Allocator* alloc = nullptr) noexcept;

/// In-place upper-Hessenberg reduction H_out = P^T * H_in * P via Householder reflectors (f64).
/// `H` is overwritten with the upper Hessenberg matrix; `P` (n x n) receives the orthogonal transform.
void hess_reduce(f64* H, usize n, f64* P, Allocator* alloc = nullptr) noexcept;

/// In-place upper-Hessenberg reduction H_out = P^H * H_in * P via Householder reflectors (c64).
void hess_reduce(c64* H, usize n, c64* P, Allocator* alloc = nullptr) noexcept;

/// Real quasi-upper-triangular Schur decomposition A = U * T * U^T (f64).
/// Uses Hessenberg reduction + Francis double-shift implicit QR + LAPACK dlanv2 2x2 standardization.
void schur_real(const f64* A, usize n, f64* U, f64* T, Allocator* alloc = nullptr) noexcept;

/// Complex upper-triangular Schur decomposition A = U * T * U^H (c64).
/// Uses Hessenberg reduction + Wilkinson-shifted complex QR.
/// Returns false if QR iteration fails to converge.
[[nodiscard]] bool schur_complex(const c64* A, usize n, c64* U, c64* T, Allocator* alloc = nullptr) noexcept;

/// Compute unit-norm right eigenvectors `V` (n x n) and eigenvalues `evals` (length n) from a
/// complex upper-triangular Schur decomposition A = U * T * U^H via triangular back-substitution.
void schur_eigenvectors(const c64* U, const c64* T, usize n, c64* V, c64* evals, Allocator* alloc = nullptr) noexcept;

/// Reorder a complex Schur decomposition A = U * T * U^H in place so eigenvalues with `select[i] != 0`
/// are moved to the top-left diagonal block.
void ordschur_complex(c64* U, c64* T, usize n, const u8* select, Allocator* alloc = nullptr) noexcept;

/// Convert a real quasi-upper-triangular Schur form (UR, TR) to complex upper-triangular form (UC, TC).
void rsf2csf(const f64* UR, const f64* TR, usize n, c64* UC, c64* TC) noexcept;

/// Convert a complex diagonalized pair (V, D) with adjacent conjugate pairs into real block-diagonal
/// form (VR, DR). Returns false if a complex eigenvalue is dangling or lacks its conjugate partner.
[[nodiscard]] bool cdf2rdf(const c64* V, const c64* D, usize n, f64* VR, f64* DR) noexcept;

/// Complex generalized Schur (QZ) decomposition of square pencil (A, B):
///   Q * A * Z = AA,  Q * B * Z = BB   (AA, BB upper triangular; Q, Z unitary).
/// Returns false if QZ iteration fails to converge.
[[nodiscard]] bool qz_factor(const c64* A, const c64* B, usize n, c64* AA, c64* BB, c64* Q, c64* Z) noexcept;

/// Reorder a complex generalized Schur pencil (AA, BB, Q, Z) in place so entries with `select[i] != 0`
/// appear in the top-left block.
void ordqz_complex(c64* AA, c64* BB, c64* Q, c64* Z, usize n, const u8* select, Allocator* alloc = nullptr) noexcept;

/// Compute unit-norm right generalized eigenvectors `V` (n x n) and eigenvalues `evals` (length n)
/// from an upper-triangular complex QZ decomposition (AA, BB, Z).
void qz_eigenvectors(const c64* AA, const c64* BB, const c64* Z, usize n, c64* V, c64* evals,
                     Allocator* alloc = nullptr) noexcept;

} // namespace keel::linalg
