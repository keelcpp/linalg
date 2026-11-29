#pragma once

#include "keel/linalg/types.h"
#include "keel/memory.h"

namespace keel::linalg {

// ============================================================================
// Balancing, Symmetric/Hermitian & General Eigenvalue Problems,
// Hessenberg, Schur, and Generalized Schur (QZ) across f32/f64/c32/c64
// ============================================================================

#define KEEL_LINALG_DECLARE_EIGEN_COMMON_API(T, R)                                                                     \
    void balance_matrix(T* B, usize n, bool permute, R* scale, usize* perm = nullptr, usize* low_out = nullptr,        \
                        usize* high_out = nullptr) noexcept;                                                           \
                                                                                                                       \
    void tridiag_factor(MatrixUplo uplo, usize n, T* A, usize lda, R* d, R* e, T* tau,                                 \
                        Allocator* alloc = nullptr) noexcept;                                                          \
    [[nodiscard]] bool eig_herm(EigJob job, MatrixUplo uplo, usize n, T* A, usize lda, R* D,                           \
                                Allocator* alloc = nullptr) noexcept;                                                  \
    void eig_herm(const T* A, usize n, T* V, R* D, Allocator* alloc = nullptr) noexcept;                               \
    [[nodiscard]] bool eig_herm_select(EigJob job, EigRange range, MatrixUplo uplo, usize n, const T* A, usize lda,    \
                                       R vl, R vu, usize il, usize iu, R abstol, usize* m_out, R* D, T* V, usize ldv,  \
                                       Allocator* alloc = nullptr) noexcept;                                           \
    [[nodiscard]] bool eig_herm_generalized(GenEigType itype, EigJob job, MatrixUplo uplo, usize n, T* A, usize lda,   \
                                            T* B, usize ldb, R* D, Allocator* alloc = nullptr) noexcept;               \
                                                                                                                       \
    void hess_factor(usize n, usize ilo, usize ihi, T* A, usize lda, T* tau, Allocator* alloc = nullptr) noexcept;     \
    void hess_generate(usize n, usize ilo, usize ihi, T* A, usize lda, const T* tau,                                   \
                       Allocator* alloc = nullptr) noexcept;                                                           \
    void hess_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize ilo, usize ihi, const T* A,     \
                       usize lda, const T* tau, T* C, usize ldc, Allocator* alloc = nullptr) noexcept;                 \
    void hess_reduce(T* H, usize n, T* P, Allocator* alloc = nullptr) noexcept;

KEEL_LINALG_DECLARE_EIGEN_COMMON_API(f32, f32)
KEEL_LINALG_DECLARE_EIGEN_COMMON_API(f64, f64)
KEEL_LINALG_DECLARE_EIGEN_COMMON_API(c32, f32)
KEEL_LINALG_DECLARE_EIGEN_COMMON_API(c64, f64)

#undef KEEL_LINALG_DECLARE_EIGEN_COMMON_API

#define KEEL_LINALG_DECLARE_EIGEN_REAL_API(R, C)                                                                       \
    [[nodiscard]] bool tridiag_eig(EigJob job, usize n, R* d, R* e, R* Z, usize ldz,                                   \
                                   Allocator* alloc = nullptr) noexcept;                                               \
    [[nodiscard]] bool eig_sym(EigJob job, MatrixUplo uplo, usize n, R* A, usize lda, R* D,                            \
                               Allocator* alloc = nullptr) noexcept;                                                   \
    void eig_sym(const R* A, usize n, R* V, R* D, Allocator* alloc = nullptr) noexcept;                                \
    [[nodiscard]] bool eig_sym_select(EigJob job, EigRange range, MatrixUplo uplo, usize n, const R* A, usize lda,     \
                                      R vl, R vu, usize il, usize iu, R abstol, usize* m_out, R* D, R* V, usize ldv,   \
                                      Allocator* alloc = nullptr) noexcept;                                            \
    [[nodiscard]] bool eig_sym_generalized(const R* A, const R* B, usize n, R* V, R* D,                                \
                                           Allocator* alloc = nullptr) noexcept;                                       \
    [[nodiscard]] bool eigs_sym_generalized_smallest_abs(const R* A, const R* B, usize n, usize k, R* V, R* D,         \
                                                         Allocator* alloc = nullptr) noexcept;                         \
                                                                                                                       \
    void schur_real(const R* A, usize n, R* U, R* T, Allocator* alloc = nullptr) noexcept;                             \
    [[nodiscard]] bool schur_real(EigJob job, usize n, R* T, usize ldt, R* U, usize ldu, C* evals = nullptr,           \
                                  Allocator* alloc = nullptr) noexcept;                                                \
    void ordschur_real(R* U, R* T, usize n, const u8* select, Allocator* alloc = nullptr) noexcept;                    \
    void schur_eigenvectors_real(const R* U, const R* T, usize n, C* VL, C* VR, C* evals,                              \
                                 Allocator* alloc = nullptr) noexcept;                                                 \
    void rsf2csf(const R* UR, const R* TR, usize n, C* UC, C* TC) noexcept;                                            \
    [[nodiscard]] bool cdf2rdf(const C* V, const C* D, usize n, R* VR, R* DR) noexcept;                                \
    [[nodiscard]] bool eig_general(const R* A, usize n, C* evals, C* VL = nullptr, C* VR = nullptr,                    \
                                   Allocator* alloc = nullptr) noexcept;                                               \
                                                                                                                       \
    [[nodiscard]] bool qz_real(const R* A, const R* B, usize n, R* AA, R* BB, R* Q, R* Z,                              \
                               Allocator* alloc = nullptr) noexcept;                                                   \
    void ordqz_real(R* AA, R* BB, R* Q, R* Z, usize n, const u8* select, Allocator* alloc = nullptr) noexcept;         \
    void qz_real_eigenvectors(const R* AA, const R* BB, const R* Z, usize n, C* V, C* evals,                           \
                              Allocator* alloc = nullptr) noexcept;

KEEL_LINALG_DECLARE_EIGEN_REAL_API(f32, c32)
KEEL_LINALG_DECLARE_EIGEN_REAL_API(f64, c64)

#undef KEEL_LINALG_DECLARE_EIGEN_REAL_API

#define KEEL_LINALG_DECLARE_EIGEN_COMPLEX_API(C)                                                                       \
    [[nodiscard]] bool schur_complex(const C* A, usize n, C* U, C* T, Allocator* alloc = nullptr) noexcept;            \
    [[nodiscard]] bool schur_complex(EigJob job, usize n, C* T, usize ldt, C* U, usize ldu, C* evals = nullptr,        \
                                     Allocator* alloc = nullptr) noexcept;                                             \
    void ordschur_complex(C* U, C* T, usize n, const u8* select, Allocator* alloc = nullptr) noexcept;                 \
    void schur_eigenvectors(const C* U, const C* T, usize n, C* V, C* evals, Allocator* alloc = nullptr) noexcept;     \
    void schur_eigenvectors(const C* U, const C* T, usize n, C* VL, C* VR, C* evals,                                   \
                            Allocator* alloc = nullptr) noexcept;                                                      \
    [[nodiscard]] bool eig_general(const C* A, usize n, C* evals, C* VL = nullptr, C* VR = nullptr,                    \
                                   Allocator* alloc = nullptr) noexcept;                                               \
                                                                                                                       \
    [[nodiscard]] bool qz_factor(const C* A, const C* B, usize n, C* AA, C* BB, C* Q, C* Z,                            \
                                 Allocator* alloc = nullptr) noexcept;                                                 \
    void ordqz_complex(C* AA, C* BB, C* Q, C* Z, usize n, const u8* select, Allocator* alloc = nullptr) noexcept;      \
    void qz_eigenvectors(const C* AA, const C* BB, const C* Z, usize n, C* V, C* evals,                                \
                         Allocator* alloc = nullptr) noexcept;

KEEL_LINALG_DECLARE_EIGEN_COMPLEX_API(c32)
KEEL_LINALG_DECLARE_EIGEN_COMPLEX_API(c64)

#undef KEEL_LINALG_DECLARE_EIGEN_COMPLEX_API

} // namespace keel::linalg
