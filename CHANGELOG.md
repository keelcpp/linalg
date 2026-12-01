# Changelog

All notable changes to `keelcpp/linalg` are documented in this file.

## [1.3.3] - 2026-12-02

### Changed & Cleaned Up
- **Delegated CPU topology & SPMD team execution to `keel` `1.4.0` (`src/blas_common.cpp`, `src/linalg_internal.h`, `CMakeLists.txt`)**:
  - Replaced internal OS CPU-topology queries (`<windows.h>`, `<sys/sysctl.h>`, `/proc/cpuinfo`), inline spin-wait assembly, and `LinalgTeamPool` (~600 lines) with `keel::sys_physical_cpu_count()`, `keel::TeamBarrier`, `keel::parallel_team()`, and `keel::in_parallel_region()`, eliminating all direct OS/intrinsic headers from `keel_linalg` and respecting process affinity and Linux cgroup container CPU quotas automatically.

## [1.3.2] - 2026-12-01

### Fixed & Hardened
- **Process-exit thread-pool safety (`src/blas_common.cpp`)**:
  - Placed `LinalgTeamPool` in immortal static storage with an explicit `LinalgPoolExitHook` (`detach` on Windows to avoid loader-lock deadlocks during `ExitProcess`/`FreeLibrary`, clean `join` on POSIX) and single-threaded fallback if user static destructors invoke `keel::linalg` after pool shutdown.
- **Wide-SVE stack buffer & boundary scratch overflow guards (`src/trsm_trmm_highway.cpp`, `include/keel/linalg/types.h`, `lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `matfun.h`)**:
  - Clamped `Left`-side diagonal block step in `TrsmRealKernel` (`diag_step <= 64`) to prevent stack buffer overruns on SVE vectors wider than 512 bits (`mr > 48`).
  - Replaced unchecked `rows * cols` `ArenaTemp::alloc_slice` calls across all 34 non-contiguous strided LAPACK/matrix-function boundary wrappers with `detail::try_scratch_mat` / `detail::try_scratch_slice`, returning `ErrorCode::Overflow` instead of wrapping `usize` or aborting on unallocatable dimensions.

### Changed & Cleaned Up
- **Split Highway BLAS-3 triangular/symmetric TU (`src/symm_syrk_highway.cpp`, `src/trsm_trmm_highway.cpp`, `src/blas3_layout_inl.h`)**:
  - Split `src/trsm_syrk_highway.cpp` (`6074` lines across 7 Highway ISA targets) into `src/symm_syrk_highway.cpp` (`gemmt`, `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`) and `src/trsm_trmm_highway.cpp` (`trmm`, `trsm`, `potf2`), hoisted `DualPackBuffer` out of per-target `HWY_NAMESPACE`, and removed dead `Syr2kRealMtWorker` code in favor of `gemmt`-backed multi-threading.

## [1.3.1] - 2026-12-01

### Performance
- **Eliminated AVX2/SIMD register spills & L1/L2 cache thrashing in `trmm` and `trsm` (`src/blas3_microkernels_inl.h`, `src/trsm_syrk_highway.cpp`)**:
  - Isolated register allocation (`MicrokernelRealIsolated`) in `TrmmRealKernel` and `TrsmRealKernel` and pre-packed `Left`-side diagonal blocks in `trmm` with `jr`-outer / `ir`-inner L1-resident panel reuse (`2.6x–2.9x` faster `dtrmm` across `1T` and `12T`).
  - Tuned `f32` `trsm` panel blocking (`kc = 256` for `m > 512`) and `nr`-aligned multi-threaded column partitioning (`strsm(1024)` `12T` improved to `103%` of OpenBLAS).
- **Accelerated `syr2k` / `her2k` and matrix inversions (`src/trsm_syrk_highway.cpp`, `src/band_tridiag.cpp`, `src/cholesky_ldl.cpp`, `src/lu.cpp`)**:
  - Added mirror-paired L2-blocked multi-threaded scheduling and `gemmt`-backed rank-2k execution (`dsyr2k(512)` `2.7x` faster, `dsyr2k(1024)` `262%` of OpenBLAS).
  - Replaced unblocked `tri_inv` / `lauum` leaf strided loops with contiguous stride-1 updates and widened blocked `lu_inv` panels to `nb = 128` (`dtrtri`, `dpotri`, and `dgetri` improved by `1.4x–2.5x` to `114%–138%` of OpenBLAS).
- **Refined small-matrix unpacked paths & multi-threading floors (`src/blas3_microkernels_inl.h`, `src/blas3_highway.cpp`, `src/blas2_highway.cpp`)**:
  - Extended zero-allocation unpacked `gemm` fast paths up to `64x64` (`f64`, `c32`, `c64`) and `128x128` (`f32`), and enforced strict `N > 64` / bandwidth floors across BLAS-2/3 multi-threaded dispatch.

## [1.3.0] - 2026-12-01

### Added
- **Complete `StridedMatRef` / `MutStridedMatRef`, `AnyMatView`, and `ScalarOf<T>` API coverage (`matfun.h`, `lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `types.h`)**:
  - Promoted strided in-place kernels to `namespace keel::linalg::lapack` with explicit leading dimensions: `cholesky_update`, `qr_update`, `rref`, `svd_jacobi_inplace`, `balance_matrix`, `hess_reduce`, `ordschur_real`, `ordschur_complex`, `qz_real`, `ordqz_real`, `qz_real_eigenvectors`, `qz_complex`, `ordqz_complex`, and `qz_complex_eigenvectors`.
  - Added zero-copy contiguous `ColMajor` fast paths and automatic `ArenaTemp` boundary pack/unpack overloads (`submatrix(...)`, `RowMatRef`, `MutRowMatRef`, `StridedVecRef`, `MutStridedVecRef`) for `expm`, `sqrtm`, `logm`, `funm`, `sylvester`, `expmv`, `inv` (in-place and out-of-place), `cholesky_upper`, `ldl_factor`, `qr_householder`, `qr_pivoted`, `lstsq_pivoted`, `lstsq_svd`, `gsvd_values`, `gsvd_full`, `qr_insert_col`, `qr_delete_col`, `qr_insert_row`, `qr_delete_row`, `lsqnonneg`, `eig_sym_generalized`, `eigs_sym_generalized_smallest_abs`, `schur_eigenvectors_real`, `schur_eigenvectors_complex`, `rsf2csf`, `cdf2rdf`, and `eig_general`.
  - Unified `ScalarOf<T>` deduction across mixed `MutMatRef<T>` and `MatRef<T>` arguments without requiring `.as_ref()` or explicit template arguments.

### Performance
- **Physical CPU topology & thread-pool dispatch (`src/blas_common.cpp`, `src/linalg_internal.h`)**:
  - Cross-platform physical core detection (`Linux` sysfs `core_id`, `Windows` `GetLogicalProcessorInformationEx`, `macOS` `hw.physicalcpu`), selective worker wakeup for sub-team parallel jobs, and calibrated FLOP/bandwidth multi-threading thresholds.
- **Single-threaded (`1T`) & Multi-threaded (`MT`) BLAS Level 1/2/3 (`src/blas1_highway.cpp`, `src/blas2_highway.cpp`, `src/blas3_highway.cpp`, `src/trsm_syrk_highway.cpp`)**:
  - Parallelized large-vector BLAS-1 kernels (`dot`, `dsdot`, `dotc`, `dotu`, `axpy`, `axpby`, `nrm2`, `asum`, `iamax`, `rot`) and column-partitioned BLAS-2 kernels (`gemv`, `symv`, `hemv`, `ger`, `gerc`, `syr2`, `her2`).
  - Added DTLB-friendly `A`/`B` panel packing, fast `Right`-side `trmm`/`trsm` panels, collaborative multi-threaded `A` slab packing in `gemm`/`symm`/`hemm`, shared-`A` parallel `trmm`, blocked complex `trsm`, and snake column-strip L2-blocked parallel `syrk`/`herk`/`gemmt`.
- **Multi-threaded LAPACK factorizations & eigensolvers (`src/cholesky_ldl.cpp`, `src/lu.cpp`, `src/qr_lq.cpp`, `src/band_tridiag.cpp`, `src/eig_sym.cpp`, `src/svd.cpp`)**:
  - Added blocked right-looking multi-threaded `cholesky_factor`, cache-blocked parallel `row_permute` in `lu_factor`, pure BLAS-3 `qr_generate` (`orgqr`/`ungqr`), `gemv + gerc` row reflectors in `lq_factor`/`rq_factor`, parallel recursive `tri_inv`, and full-team divide-and-conquer merges in `eig_sym`/`eig_herm` (`stedc`) and `svd` (`bdsdc`).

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
