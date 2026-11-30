# Changelog

All notable changes to `keelcpp/linalg` are documented in this file.

## [1.1.0] - 2026-11-30

### Changed & Cleaned Up
- **Macro-free C++20 LAPACK & Matrix Function headers (`lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `matfun.h`)**:
  - Removed all `#define KEEL_LINALG_DECLARE_*` and `#define KEEL_LINALG_DEFINE_*` macros, replacing them with C++20 constrained function templates (`template <LinalgScalar T>`, `template <RealScalar R>`, `template <ComplexScalar C>`) backed by `extern template` declarations and explicit instantiations in `src/*.cpp`.
- **Clean namespace separation (`blas` vs `lapack` vs `keel::linalg`)**:
  - `namespace keel::linalg::blas` now contains strictly BLAS Level 1/2/3 routines (`blas1.h`, `blas2.h`, `blas3.h`).
  - Strided leading-dimension LAPACK kernels live in `namespace keel::linalg::lapack` with consistent dimensions/inputs-first parameter order (`lapack::la_solve(m, n, nrhs, a, lda, b, ldb, x, ldx, alloc)` supporting arbitrary leading dimensions `lda >= m`, `ldb >= m`, `ldx >= n`).
  - Packed internal helper kernels live in `namespace keel::linalg::detail` (with `detail::qr_update` standardized to `(m, n, u, v, q, r_mat, alloc)`), while safe `MatRef` / `MutMatRef` wrappers remain in `namespace keel::linalg`.
  - Removed legacy `void` / duplicate raw-pointer overloads (`void svd_full`, `void eig_herm`, `void eig_sym`, `void schur_real`, 4-arg `lu_factor_general`, 6-arg `schur_eigenvectors_complex`, packed `schur_complex`).
- **Real Schur convergence checking (`lapack_eigen.h`, `src/eig_schur.cpp`, `src/matrix_functions.cpp`)**:
  - `lapack::schur_real` now returns `[[nodiscard]] bool` and propagates Francis QR / AED non-convergence or non-finite input as `ErrorCode::NotConverged` in `keel::linalg::schur_real` and `keel::linalg::sylvester`.
