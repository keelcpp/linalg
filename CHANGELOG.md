# Changelog

All notable changes to `keelcpp/linalg` are documented in this file.

## [1.2.0] - 2026-11-30

### Added
- **Zero-copy `StridedVecRef` / `MutStridedVecRef` BLAS Level 1 wrappers (`blas1.h`)**:
  - Full strided 1D vector overloads (plus `AnyVecView` / `AnyMutVecView` forwarding from matrix rows, columns, and diagonals) across all BLAS-1 operations: `swap`, `copy`, `scal(T)`, `scal(RealOf<C>)`, `axpy`, `axpyc`, `axpby`, `dot`, `dsdot`, `sdsdot`, `dotc`, `dotu`, `nrm2`, `asum`, `sum`, `iamax`, `iamin`, `amax`, `amin`, `rot`, and `rotm`.
- **Zero-copy `StridedMatRef` / `MutStridedMatRef` & `RowMatRef` BLAS-2/3 and LAPACK support (`blas2.h`, `blas3.h`, `lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `types.h`)**:
  - Zero-copy support for strided 2D submatrices (`submatrix(...)`, `RowMatRef` / `MutRowMatRef` in BLAS-2/3, and leading-dimension `ColMajor` submatrices in LAPACK) without copying or manual raw-pointer extraction.
- **Additional safe BLAS & LAPACK wrappers**:
  - BLAS-2: `syr2`, `her2` (`blas2.h`).
  - BLAS-3: `syr2k`, `her2k`, `gemmt` (`blas3.h`).
  - LAPACK solve (`lapack_solve.h`): single-RHS `MutArrayRef` overloads for `ldl_bunch_kaufman_solve`, `sym_bunch_kaufman_solve`, and `tri_solve`.
  - LAPACK decompositions & eigen (`lapack_decomp.h`, `lapack_eigen.h`): `ql_generate`, `ql_multiply`, `rq_generate`, `rq_multiply`, `rz_multiply`, `bidiag_factor`, `hess_factor`, `hess_generate`, and `hess_multiply`.

### Changed & Cleaned Up
- **Macro-free C++20 BLAS Level 1/2/3 templates (`blas1.h`, `blas2.h`, `blas3.h`, `src/blas*.cpp`, `src/trsm_syrk_*.cpp`)**:
  - Replaced all manual 4-scalar (`f32`, `f64`, `c32`, `c64`) raw-pointer overload repetition and `#define` instantiation macros with C++20 constrained function templates (`template <LinalgScalar T>`, `template <RealScalar R>`, `template <ComplexScalar C>`), `snake_case` parameter names, `extern template` declarations, and explicit instantiations in `src/*.cpp` (`0` `#define KEEL_LINALG_*` macros remain across the entire repository).
- **Clean `lapack::lu_panel` placement (`lapack_solve.h`, `src/lu.cpp`)**:
  - Moved `lu_panel` from `blas3.h` (`namespace keel::linalg::blas`) to `lapack_solve.h` (`namespace keel::linalg::lapack`) with canonical dimensions-first signature `(m, n, a, lda, piv, offset_row = 0)`.
- **Consistent empty (`0`-sized) matrix semantics**:
  - Standardized safe BLAS-2/3 and LAPACK wrappers to treat `0`-sized matrices with matching dimensions as valid no-ops (`Error::ok()`) while returning `ErrorCode::InvalidArgument` on dimension mismatch.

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
