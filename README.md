# keel::linalg

Production dense linear algebra (BLAS Level 1/2/3, linear solvers, orthogonal & spectral decompositions, Schur/QZ, and matrix functions) for the [keel](https://github.com/keelcpp/keel) C++20 ecosystem — full `f32`, `f64`, `c32`, `c64` support, zero-copy `StridedVecRef` / `StridedMatRef` / `RowMatRef` views, Google Highway SIMD acceleration + physical-core multi-threading across BLAS-1/2/3 and LAPACK, zero STL or C stdlib headers, `-fno-exceptions -fno-rtti` compatible.

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **Unified View & Slice API (`types.h`)**:
  - Every `keel::linalg::*` routine accepts contiguous `MatRef<T>` / `MutMatRef<T>`, strided submatrices `A.submatrix(...)` (`StridedMatRef<T>` / `MutStridedMatRef<T>`), row-major views (`RowMatRef<T>` / `MutRowMatRef<T>`), and strided 1D slices (`A.row(i)`, `A.col(j)`, `A.diag(k)`), with automatic `ScalarOf<T>` template deduction across mixed mutable and const views.
- **BLAS Level 1 (`blas1.h`)**: `swap`, `copy`, `scal`, `axpy`, `axpyc`, `axpby`, `dot`, `dsdot`, `sdsdot`, `dotc`, `dotu`, `nrm2`, `asum`, `sum`, `iamax`, `iamin`, `amax`, `amin`, `rotg`, `rot`, `rotmg`, `rotm` (SIMD + multi-threaded for large vectors).
- **BLAS Level 2 (`blas2.h`)**: `gemv`, `symv`, `hemv`, `trmv`, `trsv`, `ger`, `geru`, `gerc`, `syr`, `her`, `syr2`, `her2`, plus banded (`gbmv`, `sbmv`, `hbmv`, `tbmv`, `tbsv`) and packed (`spmv`, `hpmv`, `tpmv`, `tpsv`, `spr`, `hpr`, `spr2`, `hpr2`) routines.
- **BLAS Level 3 (`blas3.h`)**: BLIS-blocked Highway SIMD + multi-threaded `gemm`, `matmul`, `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `gemmt`, `trmm`, `trsm` (with portable scalar fallback).
- **Linear Solvers & Core Factorizations (`lapack_solve.h`)**:
  - `solve` / `la_solve`, `inv` (in-place & out-of-place), `matrix_norm`, `sym_norm`, `herm_norm`, `tri_norm`, `equilibrate`.
  - Blocked & recursive `lu_factor`, `lu_factor_general`, `lu_solve`, `lu_inv`, `lu_rcond`, `row_permute`.
  - Blocked multi-threaded `cholesky_factor`, `cholesky_upper`, `cholesky_solve`, `cholesky_inv`, `cholesky_rcond`, `cholesky_pivoted`.
  - `ldl_factor`, 0-based `ldl_bunch_kaufman` & `sym_bunch_kaufman` (`_solve`, `_inv`), `tri_solve`, `tri_inv`, `tri_rcond`, `tridiag_solve`, `spd_tridiag_solve`, `band_lu_factor`/`_solve`, `band_cholesky_factor`/`_solve`.
- **Orthogonal Decompositions, Least Squares & SVD (`lapack_decomp.h`)**:
  - Blocked `qr_factor`/`_generate`/`_multiply`, `lq_*`, `ql_*`, `rq_*`, `rz_*`, `qr_householder`, `qr_pivoted_factor`, `qr_pivoted`.
  - `lstsq`, `lstsq_pivoted` (QRCP), `lstsq_svd` (divide-and-conquer SVD), `lsqnonneg` (Lawson–Hanson NNLS), `rref`.
  - Divide-and-conquer `svd`, `svd_full`, `svd_values`, `svd_jacobi_inplace`, `bidiag_factor`, `gsvd_values`, `gsvd_full`.
  - Factorization updates: `cholesky_update`, `qr_update`, `qr_insert_col`, `qr_delete_col`, `qr_insert_row`, `qr_delete_row`.
- **Eigenvalues, Hessenberg, Schur & QZ (`lapack_eigen.h`)**:
  - Divide-and-conquer `eig_sym`, `eig_herm`, `eig_sym_select`, `eig_herm_select`, `eig_herm_generalized`, `eig_sym_generalized`, `eigs_sym_generalized_smallest_abs`, `tridiag_factor`, `tridiag_eig`.
  - `balance_matrix`, `hess_factor`/`_generate`/`_multiply`, `hess_reduce`, AED multi-shift `schur_real` & `schur_complex`, `ordschur_real`/`_complex`, `schur_eigenvectors_real`/`_complex`, `rsf2csf`, `cdf2rdf`, `eig_general`.
  - Generalized Schur (Moler–Stewart QZ): `qz_real`/`_complex`, `ordqz_real`/`_complex`, `qz_real_eigenvectors`/`qz_complex_eigenvectors`.
- **Matrix Functions (`matfun.h`)**:
  - `expm` (Higham Padé-3/5/7/9/13 scaling & squaring), `sqrtm` (blocked Schur–Björck–Hammarling), `logm` (Schur + inverse scaling & squaring + Gauss–Legendre Padé), `funm` (Davies–Higham Schur–Parlett), `sylvester` (Bartels–Stewart), `expmv` (Krylov–Arnoldi).

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 tests/verify_reference.py build/test_linalg
```

`tests/verify_reference.py` validates `keel::linalg` across BLAS Level 1/2/3, LAPACK solvers/decompositions/eigensolvers, Schur/QZ, and matrix functions against NumPy, SciPy (`scipy.linalg`, `scipy.optimize.nnls`), and MATLAB reference data.
