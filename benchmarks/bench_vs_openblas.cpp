#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/dynlib.h"
#include "keel/env.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/number.h"
#include "keel/string.h"
#include "keel/sysinfo.h"
#include "keel/time.h"

namespace {

using namespace keel;
using namespace keel::linalg;
using namespace keel::linalg::blas;

constexpr i32 kCblasColMajor = 102;
constexpr i32 kCblasNoTrans = 111;
constexpr i32 kCblasTrans = 112;
constexpr i32 kCblasConjTrans = 113;
constexpr i32 kCblasUpper = 121;
constexpr i32 kCblasLower = 122;
constexpr i32 kCblasNonUnit = 131;
constexpr i32 kCblasLeft = 141;
constexpr i32 kCblasRight = 142;

struct OpenBlasApi {
    DynLib lib{};
    String loaded_path{};

    void (*set_num_threads)(i32) = nullptr;
    f32 (*cblas_sdot)(i32 n, const f32* x, i32 incx, const f32* y, i32 incy) = nullptr;
    f64 (*cblas_ddot)(i32 n, const f64* x, i32 incx, const f64* y, i32 incy) = nullptr;
    f64 (*cblas_dsdot)(i32 n, const f32* x, i32 incx, const f32* y, i32 incy) = nullptr;
    void (*cblas_cdotc_sub)(i32 n, const void* x, i32 incx, const void* y, i32 incy, void* ret) = nullptr;
    void (*cblas_zdotc_sub)(i32 n, const void* x, i32 incx, const void* y, i32 incy, void* ret) = nullptr;
    void (*cblas_saxpy)(i32 n, f32 alpha, const f32* x, i32 incx, f32* y, i32 incy) = nullptr;
    void (*cblas_daxpy)(i32 n, f64 alpha, const f64* x, i32 incx, f64* y, i32 incy) = nullptr;
    void (*cblas_zaxpy)(i32 n, const void* alpha, const void* x, i32 incx, void* y, i32 incy) = nullptr;
    void (*cblas_daxpby)(i32 n, f64 alpha, const f64* x, i32 incx, f64 beta, f64* y, i32 incy) = nullptr;
    f32 (*cblas_snrm2)(i32 n, const f32* x, i32 incx) = nullptr;
    f64 (*cblas_dnrm2)(i32 n, const f64* x, i32 incx) = nullptr;
    f32 (*cblas_scnrm2)(i32 n, const void* x, i32 incx) = nullptr;
    f64 (*cblas_dznrm2)(i32 n, const void* x, i32 incx) = nullptr;
    f32 (*cblas_sasum)(i32 n, const f32* x, i32 incx) = nullptr;
    f64 (*cblas_dasum)(i32 n, const f64* x, i32 incx) = nullptr;
    f64 (*cblas_dzasum)(i32 n, const void* x, i32 incx) = nullptr;
    usize (*cblas_idamax)(i32 n, const f64* x, i32 incx) = nullptr;
    usize (*cblas_izamax)(i32 n, const void* x, i32 incx) = nullptr;
    void (*cblas_drot)(i32 n, f64* x, i32 incx, f64* y, i32 incy, f64 c, f64 s) = nullptr;
    void (*cblas_zdrot)(i32 n, void* x, i32 incx, void* y, i32 incy, f64 c, f64 s) = nullptr;
    void (*cblas_sgemv)(i32 order, i32 trans, i32 m, i32 n, f32 alpha, const f32* a, i32 lda, const f32* x,
                        i32 incx, f32 beta, f32* y, i32 incy) = nullptr;
    void (*cblas_dgemv)(i32 order, i32 trans, i32 m, i32 n, f64 alpha, const f64* a, i32 lda, const f64* x,
                        i32 incx, f64 beta, f64* y, i32 incy) = nullptr;
    void (*cblas_cgemv)(i32 order, i32 trans, i32 m, i32 n, const void* alpha, const void* a, i32 lda, const void* x,
                        i32 incx, const void* beta, void* y, i32 incy) = nullptr;
    void (*cblas_zgemv)(i32 order, i32 trans, i32 m, i32 n, const void* alpha, const void* a, i32 lda, const void* x,
                        i32 incx, const void* beta, void* y, i32 incy) = nullptr;
    void (*cblas_dsymv)(i32 order, i32 uplo, i32 n, f64 alpha, const f64* a, i32 lda, const f64* x, i32 incx, f64 beta,
                        f64* y, i32 incy) = nullptr;
    void (*cblas_zhemv)(i32 order, i32 uplo, i32 n, const void* alpha, const void* a, i32 lda, const void* x, i32 incx,
                        const void* beta, void* y, i32 incy) = nullptr;
    void (*cblas_dtrmv)(i32 order, i32 uplo, i32 trans, i32 diag, i32 n, const f64* a, i32 lda, f64* x,
                        i32 incx) = nullptr;
    void (*cblas_dtrsv)(i32 order, i32 uplo, i32 trans, i32 diag, i32 n, const f64* a, i32 lda, f64* x,
                        i32 incx) = nullptr;
    void (*cblas_ztrsv)(i32 order, i32 uplo, i32 trans, i32 diag, i32 n, const void* a, i32 lda, void* x,
                        i32 incx) = nullptr;
    void (*cblas_dger)(i32 order, i32 m, i32 n, f64 alpha, const f64* x, i32 incx, const f64* y, i32 incy, f64* a,
                       i32 lda) = nullptr;
    void (*cblas_zgerc)(i32 order, i32 m, i32 n, const void* alpha, const void* x, i32 incx, const void* y, i32 incy,
                        void* a, i32 lda) = nullptr;
    void (*cblas_dsyr)(i32 order, i32 uplo, i32 n, f64 alpha, const f64* x, i32 incx, f64* a, i32 lda) = nullptr;
    void (*cblas_dsyr2)(i32 order, i32 uplo, i32 n, f64 alpha, const f64* x, i32 incx, const f64* y, i32 incy, f64* a,
                        i32 lda) = nullptr;
    void (*cblas_zher2)(i32 order, i32 uplo, i32 n, const void* alpha, const void* x, i32 incx, const void* y, i32 incy,
                        void* a, i32 lda) = nullptr;
    void (*cblas_dgbmv)(i32 order, i32 trans, i32 m, i32 n, i32 kl, i32 ku, f64 alpha, const f64* a, i32 lda,
                        const f64* x, i32 incx, f64 beta, f64* y, i32 incy) = nullptr;
    void (*cblas_dspmv)(i32 order, i32 uplo, i32 n, f64 alpha, const f64* ap, const f64* x, i32 incx, f64 beta, f64* y,
                        i32 incy) = nullptr;
    void (*cblas_dtpsv)(i32 order, i32 uplo, i32 trans, i32 diag, i32 n, const f64* ap, f64* x, i32 incx) = nullptr;
    void (*cblas_sgemm)(i32 order, i32 ta, i32 tb, i32 m, i32 n, i32 k, f32 alpha, const f32* a, i32 lda,
                        const f32* b, i32 ldb, f32 beta, f32* c, i32 ldc) = nullptr;
    void (*cblas_dgemm)(i32 order, i32 ta, i32 tb, i32 m, i32 n, i32 k, f64 alpha, const f64* a, i32 lda,
                        const f64* b, i32 ldb, f64 beta, f64* c, i32 ldc) = nullptr;
    void (*cblas_cgemm)(i32 order, i32 ta, i32 tb, i32 m, i32 n, i32 k, const void* alpha, const void* a, i32 lda,
                        const void* b, i32 ldb, const void* beta, void* c, i32 ldc) = nullptr;
    void (*cblas_zgemm)(i32 order, i32 ta, i32 tb, i32 m, i32 n, i32 k, const void* alpha, const void* a, i32 lda,
                        const void* b, i32 ldb, const void* beta, void* c, i32 ldc) = nullptr;
    void (*cblas_strsm)(i32 order, i32 side, i32 uplo, i32 ta, i32 diag, i32 m, i32 n, f32 alpha, const f32* a,
                        i32 lda, f32* b, i32 ldb) = nullptr;
    void (*cblas_dtrsm)(i32 order, i32 side, i32 uplo, i32 ta, i32 diag, i32 m, i32 n, f64 alpha, const f64* a,
                        i32 lda, f64* b, i32 ldb) = nullptr;
    void (*cblas_ztrsm)(i32 order, i32 side, i32 uplo, i32 ta, i32 diag, i32 m, i32 n, const void* alpha, const void* a,
                        i32 lda, void* b, i32 ldb) = nullptr;
    void (*cblas_dtrmm)(i32 order, i32 side, i32 uplo, i32 ta, i32 diag, i32 m, i32 n, f64 alpha, const f64* a,
                        i32 lda, f64* b, i32 ldb) = nullptr;
    void (*cblas_ztrmm)(i32 order, i32 side, i32 uplo, i32 ta, i32 diag, i32 m, i32 n, const void* alpha, const void* a,
                        i32 lda, void* b, i32 ldb) = nullptr;
    void (*cblas_ssyrk)(i32 order, i32 uplo, i32 trans, i32 n, i32 k, f32 alpha, const f32* a, i32 lda, f32 beta,
                        f32* c, i32 ldc) = nullptr;
    void (*cblas_dsyrk)(i32 order, i32 uplo, i32 trans, i32 n, i32 k, f64 alpha, const f64* a, i32 lda, f64 beta,
                        f64* c, i32 ldc) = nullptr;
    void (*cblas_zherk)(i32 order, i32 uplo, i32 trans, i32 n, i32 k, f64 alpha, const void* a, i32 lda, f64 beta,
                        void* c, i32 ldc) = nullptr;
    void (*cblas_dsyr2k)(i32 order, i32 uplo, i32 trans, i32 n, i32 k, f64 alpha, const f64* a, i32 lda, const f64* b,
                         i32 ldb, f64 beta, f64* c, i32 ldc) = nullptr;
    void (*cblas_zher2k)(i32 order, i32 uplo, i32 trans, i32 n, i32 k, const void* alpha, const void* a, i32 lda,
                         const void* b, i32 ldb, f64 beta, void* c, i32 ldc) = nullptr;
    void (*cblas_dsymm)(i32 order, i32 side, i32 uplo, i32 m, i32 n, f64 alpha, const f64* a, i32 lda, const f64* b,
                        i32 ldb, f64 beta, f64* c, i32 ldc) = nullptr;
    void (*cblas_zhemm)(i32 order, i32 side, i32 uplo, i32 m, i32 n, const void* alpha, const void* a, i32 lda,
                        const void* b, i32 ldb, const void* beta, void* c, i32 ldc) = nullptr;
    void (*cblas_dgemmt)(i32 order, i32 uplo, i32 ta, i32 tb, i32 n, i32 k, f64 alpha, const f64* a, i32 lda,
                         const f64* b, i32 ldb, f64 beta, f64* c, i32 ldc) = nullptr;

    void (*dgesv)(const i32* n, const i32* nrhs, f64* a, const i32* lda, i32* ipiv, f64* b, const i32* ldb,
                  i32* info) = nullptr;
    void (*spotrf)(const char* uplo, const i32* n, f32* a, const i32* lda, i32* info, usize uplo_len) = nullptr;
    void (*dpotrf)(const char* uplo, const i32* n, f64* a, const i32* lda, i32* info, usize uplo_len) = nullptr;
    void (*zpotrf)(const char* uplo, const i32* n, void* a, const i32* lda, i32* info, usize uplo_len) = nullptr;
    void (*sgetrf)(const i32* m, const i32* n, f32* a, const i32* lda, i32* ipiv, i32* info) = nullptr;
    void (*dgetrf)(const i32* m, const i32* n, f64* a, const i32* lda, i32* ipiv, i32* info) = nullptr;
    void (*zgetrf)(const i32* m, const i32* n, void* a, const i32* lda, i32* ipiv, i32* info) = nullptr;
    void (*dgetri)(const i32* n, f64* a, const i32* lda, const i32* ipiv, f64* work, const i32* lwork,
                   i32* info) = nullptr;
    void (*dpotri)(const char* uplo, const i32* n, f64* a, const i32* lda, i32* info, usize uplo_len) = nullptr;
    void (*dtrtri)(const char* uplo, const char* diag, const i32* n, f64* a, const i32* lda, i32* info,
                   usize uplo_len, usize diag_len) = nullptr;
    void (*dsytrf)(const char* uplo, const i32* n, f64* a, const i32* lda, i32* ipiv, f64* work, const i32* lwork,
                   i32* info, usize uplo_len) = nullptr;
    void (*zhetrf)(const char* uplo, const i32* n, void* a, const i32* lda, i32* ipiv, void* work, const i32* lwork,
                   i32* info, usize uplo_len) = nullptr;
    void (*dgtsv)(const i32* n, const i32* nrhs, f64* dl, f64* d, f64* du, f64* b, const i32* ldb,
                  i32* info) = nullptr;
    void (*dptsv)(const i32* n, const i32* nrhs, f64* d, f64* e, f64* b, const i32* ldb, i32* info) = nullptr;
    void (*dgbtrf)(const i32* m, const i32* n, const i32* kl, const i32* ku, f64* ab, const i32* ldab, i32* ipiv,
                   i32* info) = nullptr;
    void (*dpbtrf)(const char* uplo, const i32* n, const i32* kd, f64* ab, const i32* ldab, i32* info,
                   usize uplo_len) = nullptr;
    void (*dgeqrf)(const i32* m, const i32* n, f64* a, const i32* lda, f64* tau, f64* work, const i32* lwork,
                   i32* info) = nullptr;
    void (*sgeqrf)(const i32* m, const i32* n, f32* a, const i32* lda, f32* tau, f32* work, const i32* lwork,
                   i32* info) = nullptr;
    void (*zgeqrf)(const i32* m, const i32* n, void* a, const i32* lda, void* tau, void* work, const i32* lwork,
                   i32* info) = nullptr;
    void (*dorgqr)(const i32* m, const i32* n, const i32* k, f64* a, const i32* lda, const f64* tau, f64* work,
                   const i32* lwork, i32* info) = nullptr;
    void (*zungqr)(const i32* m, const i32* n, const i32* k, void* a, const i32* lda, const void* tau, void* work,
                   const i32* lwork, i32* info) = nullptr;
    void (*dormqr)(const char* side, const char* trans, const i32* m, const i32* n, const i32* k, const f64* a,
                   const i32* lda, const f64* tau, f64* c, const i32* ldc, f64* work, const i32* lwork, i32* info,
                   usize side_len, usize trans_len) = nullptr;
    void (*dgelqf)(const i32* m, const i32* n, f64* a, const i32* lda, f64* tau, f64* work, const i32* lwork,
                   i32* info) = nullptr;
    void (*zgelqf)(const i32* m, const i32* n, void* a, const i32* lda, void* tau, void* work, const i32* lwork,
                   i32* info) = nullptr;
    void (*dgeqp3)(const i32* m, const i32* n, f64* a, const i32* lda, i32* jpvt, f64* tau, f64* work,
                   const i32* lwork, i32* info) = nullptr;
    void (*zgeqp3)(const i32* m, const i32* n, void* a, const i32* lda, i32* jpvt, void* tau, void* work,
                   const i32* lwork, f64* rwork, i32* info) = nullptr;
    void (*dgels)(const char* trans, const i32* m, const i32* n, const i32* nrhs, f64* a, const i32* lda, f64* b,
                  const i32* ldb, f64* work, const i32* lwork, i32* info, usize trans_len) = nullptr;
    void (*zgels)(const char* trans, const i32* m, const i32* n, const i32* nrhs, void* a, const i32* lda, void* b,
                  const i32* ldb, void* work, const i32* lwork, i32* info, usize trans_len) = nullptr;
    void (*dgelsy)(const i32* m, const i32* n, const i32* nrhs, f64* a, const i32* lda, f64* b, const i32* ldb,
                   i32* jpvt, const f64* rcond, i32* rank, f64* work, const i32* lwork, i32* info) = nullptr;
    void (*dsyevd)(const char* jobz, const char* uplo, const i32* n, f64* a, const i32* lda, f64* w, f64* work,
                   const i32* lwork, i32* iwork, const i32* liwork, i32* info, usize jobz_len,
                   usize uplo_len) = nullptr;
    void (*dgesdd)(const char* jobz, const i32* m, const i32* n, f64* a, const i32* lda, f64* s, f64* u,
                   const i32* ldu, f64* vt, const i32* ldvt, f64* work, const i32* lwork, i32* iwork, i32* info,
                   usize jobz_len) = nullptr;
    void (*ssyevd)(const char* jobz, const char* uplo, const i32* n, f32* a, const i32* lda, f32* w, f32* work,
                   const i32* lwork, i32* iwork, const i32* liwork, i32* info, usize jobz_len,
                   usize uplo_len) = nullptr;
    void (*zheevd)(const char* jobz, const char* uplo, const i32* n, void* a, const i32* lda, f64* w, void* work,
                   const i32* lwork, f64* rwork, const i32* lrwork, i32* iwork, const i32* liwork, i32* info,
                   usize jobz_len, usize uplo_len) = nullptr;
    void (*dsygvd)(const i32* itype, const char* jobz, const char* uplo, const i32* n, f64* a, const i32* lda, f64* b,
                   const i32* ldb, f64* w, f64* work, const i32* lwork, i32* iwork, const i32* liwork, i32* info,
                   usize jobz_len, usize uplo_len) = nullptr;
    void (*zhegvd)(const i32* itype, const char* jobz, const char* uplo, const i32* n, void* a, const i32* lda, void* b,
                   const i32* ldb, f64* w, void* work, const i32* lwork, f64* rwork, const i32* lrwork, i32* iwork,
                   const i32* liwork, i32* info, usize jobz_len, usize uplo_len) = nullptr;
    void (*sgesdd)(const char* jobz, const i32* m, const i32* n, f32* a, const i32* lda, f32* s, f32* u,
                   const i32* ldu, f32* vt, const i32* ldvt, f32* work, const i32* lwork, i32* iwork, i32* info,
                   usize jobz_len) = nullptr;
    void (*zgesdd)(const char* jobz, const i32* m, const i32* n, void* a, const i32* lda, f64* s, void* u,
                   const i32* ldu, void* vt, const i32* ldvt, void* work, const i32* lwork, f64* rwork, i32* iwork,
                   i32* info, usize jobz_len) = nullptr;
    void (*dgehrd)(const i32* n, const i32* ilo, const i32* ihi, f64* a, const i32* lda, f64* tau, f64* work,
                   const i32* lwork, i32* info) = nullptr;
    void (*zgehrd)(const i32* n, const i32* ilo, const i32* ihi, void* a, const i32* lda, void* tau, void* work,
                   const i32* lwork, i32* info) = nullptr;
    void (*dgees)(const char* jobvs, const char* sort, const void* select, const i32* n, f64* a, const i32* lda,
                  i32* sdim, f64* wr, f64* wi, f64* vs, const i32* ldvs, f64* work, const i32* lwork, i32* bwork,
                  i32* info, usize jobvs_len, usize sort_len) = nullptr;
    void (*zgees)(const char* jobvs, const char* sort, const void* select, const i32* n, void* a, const i32* lda,
                  i32* sdim, void* w, void* vs, const i32* ldvs, void* work, const i32* lwork, f64* rwork, i32* bwork,
                  i32* info, usize jobvs_len, usize sort_len) = nullptr;
    void (*dgeev)(const char* jobvl, const char* jobvr, const i32* n, f64* a, const i32* lda, f64* wr, f64* wi,
                  f64* vl, const i32* ldvl, f64* vr, const i32* ldvr, f64* work, const i32* lwork, i32* info,
                  usize jobvl_len, usize jobvr_len) = nullptr;
    void (*zgeev)(const char* jobvl, const char* jobvr, const i32* n, void* a, const i32* lda, void* w, void* vl,
                  const i32* ldvl, void* vr, const i32* ldvr, void* work, const i32* lwork, f64* rwork, i32* info,
                  usize jobvl_len, usize jobvr_len) = nullptr;
    void (*dgges)(const char* jobvsl, const char* jobvsr, const char* sort, const void* selctg, const i32* n, f64* a,
                  const i32* lda, f64* b, const i32* ldb, i32* sdim, f64* alphar, f64* alphai, f64* beta, f64* vsl,
                  const i32* ldvsl, f64* vsr, const i32* ldvsr, f64* work, const i32* lwork, i32* bwork, i32* info,
                  usize j1_len, usize j2_len, usize sort_len) = nullptr;
    void (*zgges)(const char* jobvsl, const char* jobvsr, const char* sort, const void* selctg, const i32* n, void* a,
                  const i32* lda, void* b, const i32* ldb, i32* sdim, void* alpha, void* beta, void* vsl,
                  const i32* ldvsl, void* vsr, const i32* ldvsr, void* work, const i32* lwork, f64* rwork, i32* bwork,
                  i32* info, usize j1_len, usize j2_len, usize sort_len) = nullptr;
    void (*dtrsyl)(const char* trana, const char* tranb, const i32* isgn, const i32* m, const i32* n, const f64* a,
                   const i32* lda, const f64* b, const i32* ldb, f64* c, const i32* ldc, f64* scale, i32* info,
                   usize trana_len, usize tranb_len) = nullptr;
    void (*ztrsyl)(const char* trana, const char* tranb, const i32* isgn, const i32* m, const i32* n, const void* a,
                   const i32* lda, const void* b, const i32* ldb, void* c, const i32* ldc, f64* scale, i32* info,
                   usize trana_len, usize tranb_len) = nullptr;

    [[nodiscard]] bool available() const noexcept { return lib.is_open() && cblas_dgemm != nullptr; }
};

template <typename FnPtr>
FnPtr resolve_sym(const DynLib& lib, StringRef name) {
    if (FnPtr fn = lib.symbol<FnPtr>(name)) {
        return fn;
    }
    SmallString<128> prefixed;
    format_into(prefixed, "scipy_{}", name);
    return lib.symbol<FnPtr>(prefixed.as_ref());
}

void scan_scipy_libs_in_root(StringRef lib_root, Array<String>& candidates) {
    if (!fs_is_dir(lib_root)) return;
    keel::discard(fs_read_dir(lib_root, [&](const DirEntry& py_entry) -> bool {
        if (!py_entry.is_dir || !py_entry.name.starts_with("python")) return true;
        String scipy_libs = path_join(py_entry.full_path, "site-packages", "scipy.libs");
        if (!fs_is_dir(scipy_libs.as_ref())) return true;
        keel::discard(fs_read_dir(scipy_libs.as_ref(), [&](const DirEntry& so_entry) -> bool {
            if (!so_entry.is_file) return true;
            if (so_entry.name.starts_with("libscipy_openblas-") && so_entry.name.contains(".so")) {
                candidates.push_back(String(so_entry.full_path));
            }
            return true;
        }));
        return true;
    }));
}

bool try_load_openblas(OpenBlasApi& api, StringRef explicit_path, u32 threads) {
    SmallString<32> env_thr;
    format_into(env_thr, "{}", threads);
    keel::discard(env_set("OPENBLAS_NUM_THREADS", env_thr.as_ref()));
    keel::discard(env_set("OMP_NUM_THREADS", env_thr.as_ref()));
    keel::discard(env_set("OPENBLAS_THREAD_TIMEOUT", "18"));

    Array<String> candidates;
    if (!explicit_path.empty()) {
        candidates.push_back(String(explicit_path));
    }
    if (Optional<String> env_lib = env_get("KEEL_OPENBLAS_LIB"); env_lib.has_value() && !env_lib->empty()) {
        candidates.push_back(keel::move(*env_lib));
    }

    const StringRef std_names[] = {
        "libopenblas.so.0",
        "libopenblas.so",
        "libopenblas.dylib",
        "libopenblas.dll",
        "openblas.dll",
        "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
        "/usr/lib/libopenblas.so.0",
    };
    for (usize i = 0; i < sizeof(std_names) / sizeof(std_names[0]); ++i) {
        candidates.push_back(String(std_names[i]));
    }

    if (Result<String> home = fs_home_dir(); home.is_ok()) {
        String local_lib = path_join(home.value().as_ref(), ".local", "lib");
        scan_scipy_libs_in_root(local_lib.as_ref(), candidates);
    }
    scan_scipy_libs_in_root("/usr/local/lib", candidates);
    scan_scipy_libs_in_root("/usr/lib", candidates);

    for (usize i = 0; i < candidates.size(); ++i) {
        Result<DynLib> res = DynLib::open(candidates[i].as_ref());
        if (res.is_err()) continue;

        DynLib& lib = res.value();
        auto p_dgemm = resolve_sym<decltype(api.cblas_dgemm)>(lib, "cblas_dgemm");
        if (!p_dgemm) continue;

        api.lib = keel::move(lib);
        api.loaded_path = String(candidates[i].as_ref());
        api.set_num_threads = resolve_sym<decltype(api.set_num_threads)>(api.lib, "openblas_set_num_threads");
        api.cblas_sdot = resolve_sym<decltype(api.cblas_sdot)>(api.lib, "cblas_sdot");
        api.cblas_ddot = resolve_sym<decltype(api.cblas_ddot)>(api.lib, "cblas_ddot");
        api.cblas_dsdot = resolve_sym<decltype(api.cblas_dsdot)>(api.lib, "cblas_dsdot");
        api.cblas_cdotc_sub = resolve_sym<decltype(api.cblas_cdotc_sub)>(api.lib, "cblas_cdotc_sub");
        api.cblas_zdotc_sub = resolve_sym<decltype(api.cblas_zdotc_sub)>(api.lib, "cblas_zdotc_sub");
        api.cblas_saxpy = resolve_sym<decltype(api.cblas_saxpy)>(api.lib, "cblas_saxpy");
        api.cblas_daxpy = resolve_sym<decltype(api.cblas_daxpy)>(api.lib, "cblas_daxpy");
        api.cblas_zaxpy = resolve_sym<decltype(api.cblas_zaxpy)>(api.lib, "cblas_zaxpy");
        api.cblas_daxpby = resolve_sym<decltype(api.cblas_daxpby)>(api.lib, "cblas_daxpby");
        api.cblas_snrm2 = resolve_sym<decltype(api.cblas_snrm2)>(api.lib, "cblas_snrm2");
        api.cblas_dnrm2 = resolve_sym<decltype(api.cblas_dnrm2)>(api.lib, "cblas_dnrm2");
        api.cblas_scnrm2 = resolve_sym<decltype(api.cblas_scnrm2)>(api.lib, "cblas_scnrm2");
        api.cblas_dznrm2 = resolve_sym<decltype(api.cblas_dznrm2)>(api.lib, "cblas_dznrm2");
        api.cblas_sasum = resolve_sym<decltype(api.cblas_sasum)>(api.lib, "cblas_sasum");
        api.cblas_dasum = resolve_sym<decltype(api.cblas_dasum)>(api.lib, "cblas_dasum");
        api.cblas_dzasum = resolve_sym<decltype(api.cblas_dzasum)>(api.lib, "cblas_dzasum");
        api.cblas_idamax = resolve_sym<decltype(api.cblas_idamax)>(api.lib, "cblas_idamax");
        api.cblas_izamax = resolve_sym<decltype(api.cblas_izamax)>(api.lib, "cblas_izamax");
        api.cblas_drot = resolve_sym<decltype(api.cblas_drot)>(api.lib, "cblas_drot");
        api.cblas_zdrot = resolve_sym<decltype(api.cblas_zdrot)>(api.lib, "cblas_zdrot");
        api.cblas_sgemv = resolve_sym<decltype(api.cblas_sgemv)>(api.lib, "cblas_sgemv");
        api.cblas_dgemv = resolve_sym<decltype(api.cblas_dgemv)>(api.lib, "cblas_dgemv");
        api.cblas_cgemv = resolve_sym<decltype(api.cblas_cgemv)>(api.lib, "cblas_cgemv");
        api.cblas_zgemv = resolve_sym<decltype(api.cblas_zgemv)>(api.lib, "cblas_zgemv");
        api.cblas_dsymv = resolve_sym<decltype(api.cblas_dsymv)>(api.lib, "cblas_dsymv");
        api.cblas_zhemv = resolve_sym<decltype(api.cblas_zhemv)>(api.lib, "cblas_zhemv");
        api.cblas_dtrmv = resolve_sym<decltype(api.cblas_dtrmv)>(api.lib, "cblas_dtrmv");
        api.cblas_dtrsv = resolve_sym<decltype(api.cblas_dtrsv)>(api.lib, "cblas_dtrsv");
        api.cblas_ztrsv = resolve_sym<decltype(api.cblas_ztrsv)>(api.lib, "cblas_ztrsv");
        api.cblas_dger = resolve_sym<decltype(api.cblas_dger)>(api.lib, "cblas_dger");
        api.cblas_zgerc = resolve_sym<decltype(api.cblas_zgerc)>(api.lib, "cblas_zgerc");
        api.cblas_dsyr = resolve_sym<decltype(api.cblas_dsyr)>(api.lib, "cblas_dsyr");
        api.cblas_dsyr2 = resolve_sym<decltype(api.cblas_dsyr2)>(api.lib, "cblas_dsyr2");
        api.cblas_zher2 = resolve_sym<decltype(api.cblas_zher2)>(api.lib, "cblas_zher2");
        api.cblas_dgbmv = resolve_sym<decltype(api.cblas_dgbmv)>(api.lib, "cblas_dgbmv");
        api.cblas_dspmv = resolve_sym<decltype(api.cblas_dspmv)>(api.lib, "cblas_dspmv");
        api.cblas_dtpsv = resolve_sym<decltype(api.cblas_dtpsv)>(api.lib, "cblas_dtpsv");
        api.cblas_sgemm = resolve_sym<decltype(api.cblas_sgemm)>(api.lib, "cblas_sgemm");
        api.cblas_dgemm = p_dgemm;
        api.cblas_cgemm = resolve_sym<decltype(api.cblas_cgemm)>(api.lib, "cblas_cgemm");
        api.cblas_zgemm = resolve_sym<decltype(api.cblas_zgemm)>(api.lib, "cblas_zgemm");
        api.cblas_strsm = resolve_sym<decltype(api.cblas_strsm)>(api.lib, "cblas_strsm");
        api.cblas_dtrsm = resolve_sym<decltype(api.cblas_dtrsm)>(api.lib, "cblas_dtrsm");
        api.cblas_ztrsm = resolve_sym<decltype(api.cblas_ztrsm)>(api.lib, "cblas_ztrsm");
        api.cblas_dtrmm = resolve_sym<decltype(api.cblas_dtrmm)>(api.lib, "cblas_dtrmm");
        api.cblas_ztrmm = resolve_sym<decltype(api.cblas_ztrmm)>(api.lib, "cblas_ztrmm");
        api.cblas_ssyrk = resolve_sym<decltype(api.cblas_ssyrk)>(api.lib, "cblas_ssyrk");
        api.cblas_dsyrk = resolve_sym<decltype(api.cblas_dsyrk)>(api.lib, "cblas_dsyrk");
        api.cblas_zherk = resolve_sym<decltype(api.cblas_zherk)>(api.lib, "cblas_zherk");
        api.cblas_dsyr2k = resolve_sym<decltype(api.cblas_dsyr2k)>(api.lib, "cblas_dsyr2k");
        api.cblas_zher2k = resolve_sym<decltype(api.cblas_zher2k)>(api.lib, "cblas_zher2k");
        api.cblas_dsymm = resolve_sym<decltype(api.cblas_dsymm)>(api.lib, "cblas_dsymm");
        api.cblas_zhemm = resolve_sym<decltype(api.cblas_zhemm)>(api.lib, "cblas_zhemm");
        api.cblas_dgemmt = resolve_sym<decltype(api.cblas_dgemmt)>(api.lib, "cblas_dgemmt");
        api.dgesv = resolve_sym<decltype(api.dgesv)>(api.lib, "dgesv_");
        api.spotrf = resolve_sym<decltype(api.spotrf)>(api.lib, "spotrf_");
        api.dpotrf = resolve_sym<decltype(api.dpotrf)>(api.lib, "dpotrf_");
        api.zpotrf = resolve_sym<decltype(api.zpotrf)>(api.lib, "zpotrf_");
        api.sgetrf = resolve_sym<decltype(api.sgetrf)>(api.lib, "sgetrf_");
        api.dgetrf = resolve_sym<decltype(api.dgetrf)>(api.lib, "dgetrf_");
        api.zgetrf = resolve_sym<decltype(api.zgetrf)>(api.lib, "zgetrf_");
        api.dgetri = resolve_sym<decltype(api.dgetri)>(api.lib, "dgetri_");
        api.dpotri = resolve_sym<decltype(api.dpotri)>(api.lib, "dpotri_");
        api.dtrtri = resolve_sym<decltype(api.dtrtri)>(api.lib, "dtrtri_");
        api.dsytrf = resolve_sym<decltype(api.dsytrf)>(api.lib, "dsytrf_");
        api.zhetrf = resolve_sym<decltype(api.zhetrf)>(api.lib, "zhetrf_");
        api.dgtsv = resolve_sym<decltype(api.dgtsv)>(api.lib, "dgtsv_");
        api.dptsv = resolve_sym<decltype(api.dptsv)>(api.lib, "dptsv_");
        api.dgbtrf = resolve_sym<decltype(api.dgbtrf)>(api.lib, "dgbtrf_");
        api.dpbtrf = resolve_sym<decltype(api.dpbtrf)>(api.lib, "dpbtrf_");
        api.sgeqrf = resolve_sym<decltype(api.sgeqrf)>(api.lib, "sgeqrf_");
        api.dgeqrf = resolve_sym<decltype(api.dgeqrf)>(api.lib, "dgeqrf_");
        api.zgeqrf = resolve_sym<decltype(api.zgeqrf)>(api.lib, "zgeqrf_");
        api.dorgqr = resolve_sym<decltype(api.dorgqr)>(api.lib, "dorgqr_");
        api.zungqr = resolve_sym<decltype(api.zungqr)>(api.lib, "zungqr_");
        api.dormqr = resolve_sym<decltype(api.dormqr)>(api.lib, "dormqr_");
        api.dgelqf = resolve_sym<decltype(api.dgelqf)>(api.lib, "dgelqf_");
        api.zgelqf = resolve_sym<decltype(api.zgelqf)>(api.lib, "zgelqf_");
        api.dgeqp3 = resolve_sym<decltype(api.dgeqp3)>(api.lib, "dgeqp3_");
        api.zgeqp3 = resolve_sym<decltype(api.zgeqp3)>(api.lib, "zgeqp3_");
        api.dgels = resolve_sym<decltype(api.dgels)>(api.lib, "dgels_");
        api.zgels = resolve_sym<decltype(api.zgels)>(api.lib, "zgels_");
        api.dgelsy = resolve_sym<decltype(api.dgelsy)>(api.lib, "dgelsy_");
        api.dsyevd = resolve_sym<decltype(api.dsyevd)>(api.lib, "dsyevd_");
        api.dgesdd = resolve_sym<decltype(api.dgesdd)>(api.lib, "dgesdd_");
        api.ssyevd = resolve_sym<decltype(api.ssyevd)>(api.lib, "ssyevd_");
        api.zheevd = resolve_sym<decltype(api.zheevd)>(api.lib, "zheevd_");
        api.dsygvd = resolve_sym<decltype(api.dsygvd)>(api.lib, "dsygvd_");
        api.zhegvd = resolve_sym<decltype(api.zhegvd)>(api.lib, "zhegvd_");
        api.sgesdd = resolve_sym<decltype(api.sgesdd)>(api.lib, "sgesdd_");
        api.zgesdd = resolve_sym<decltype(api.zgesdd)>(api.lib, "zgesdd_");
        api.dgehrd = resolve_sym<decltype(api.dgehrd)>(api.lib, "dgehrd_");
        api.zgehrd = resolve_sym<decltype(api.zgehrd)>(api.lib, "zgehrd_");
        api.dgees = resolve_sym<decltype(api.dgees)>(api.lib, "dgees_");
        api.zgees = resolve_sym<decltype(api.zgees)>(api.lib, "zgees_");
        api.dgeev = resolve_sym<decltype(api.dgeev)>(api.lib, "dgeev_");
        api.zgeev = resolve_sym<decltype(api.zgeev)>(api.lib, "zgeev_");
        api.dgges = resolve_sym<decltype(api.dgges)>(api.lib, "dgges_");
        api.zgges = resolve_sym<decltype(api.zgges)>(api.lib, "zgges_");
        api.dtrsyl = resolve_sym<decltype(api.dtrsyl)>(api.lib, "dtrsyl_");
        api.ztrsyl = resolve_sym<decltype(api.ztrsyl)>(api.lib, "ztrsyl_");

        if (api.set_num_threads) {
            api.set_num_threads(as<i32>(threads));
        }
        return true;
    }
    return false;
}

void fill_rand_f64(f64* dst, usize count, u64 seed) {
    u64 s = seed;
    for (usize i = 0; i < count; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const u64 mant = (s >> 11) & 0x1FFFFFFFFFFFFFULL;
        dst[i] = (as<f64>(mant) / as<f64>(1ULL << 53)) - 0.5;
    }
}

void fill_diag_dom_f64(f64* dst, usize n, u64 seed) {
    fill_rand_f64(dst, n * n, seed);
    for (usize i = 0; i < n; ++i) {
        dst[i + i * n] += as<f64>(n) + 2.0;
    }
}

void fill_spd_f64(f64* dst, usize n, u64 seed) {
    fill_rand_f64(dst, n * n, seed);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < j; ++i) {
            const f64 v = 0.5 * (dst[i + j * n] + dst[j + i * n]);
            dst[i + j * n] = v;
            dst[j + i * n] = v;
        }
        dst[j + j * n] += as<f64>(n) + 4.0;
    }
}

void fill_rand_f32(f32* dst, usize count, u64 seed) {
    u64 s = seed;
    for (usize i = 0; i < count; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const u64 mant = (s >> 11) & 0x1FFFFFFFFFFFFFULL;
        dst[i] = as<f32>((as<f64>(mant) / as<f64>(1ULL << 53)) - 0.5);
    }
}

void fill_cmat(c64* dst, usize n, u64 seed) {
    u64 s = seed;
    for (usize i = 0; i < n * n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const f64 re = (as<f64>((s >> 11) & 0x1FFFFFFFFFFFFFULL) / as<f64>(1ULL << 53)) - 0.5;
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const f64 im = (as<f64>((s >> 11) & 0x1FFFFFFFFFFFFFULL) / as<f64>(1ULL << 53)) - 0.5;
        dst[i] = c64(re, im);
    }
    for (usize i = 0; i < n; ++i) {
        dst[i + i * n] += c64(as<f64>(n) + 2.0, 0.0);
    }
}

void fill_diag_dom_c64(c64* dst, usize n, u64 seed) {
    fill_cmat(dst, n, seed);
    for (usize i = 0; i < n; ++i) {
        dst[i + i * n] += c64(as<f64>(n) + 2.0, 0.5);
    }
}

void fill_hpd_c64(c64* dst, usize n, u64 seed) {
    fill_cmat(dst, n, seed);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < j; ++i) {
            const c64 v = 0.5 * (dst[i + j * n] + keel::conj(dst[j + i * n]));
            dst[i + j * n] = v;
            dst[j + i * n] = keel::conj(v);
        }
        dst[j + j * n] = c64(dst[j + j * n].real() + as<f64>(n) + 4.0, 0.0);
    }
}

void fill_c32_mat(c32* dst, usize n, u64 seed) {
    u64 s = seed;
    for (usize i = 0; i < n * n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const f32 re = as<f32>((as<f64>((s >> 11) & 0x1FFFFFFFFFFFFFULL) / as<f64>(1ULL << 53)) - 0.5);
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const f32 im = as<f32>((as<f64>((s >> 11) & 0x1FFFFFFFFFFFFFULL) / as<f64>(1ULL << 53)) - 0.5);
        dst[i] = c32(re, im);
    }
    for (usize i = 0; i < n; ++i) {
        dst[i + i * n] += c32(as<f32>(n) + 2.0f, 0.0f);
    }
}

f64 max_abs_diff_f32(const f32* a, const f32* b, usize count) {
    f64 m = 0.0;
    for (usize i = 0; i < count; ++i) {
        const f64 d = keel::abs(as<f64>(a[i]) - as<f64>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

f64 max_abs_diff_f64(const f64* a, const f64* b, usize count) {
    f64 m = 0.0;
    for (usize i = 0; i < count; ++i) {
        const f64 d = keel::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

f64 max_abs_diff_c32(const c32* a, const c32* b, usize count) {
    f64 m = 0.0;
    for (usize i = 0; i < count; ++i) {
        const f64 dr = as<f64>(a[i].real()) - as<f64>(b[i].real());
        const f64 di = as<f64>(a[i].imag()) - as<f64>(b[i].imag());
        const f64 d = keel::hypot(dr, di);
        if (d > m) m = d;
    }
    return m;
}

f64 max_abs_diff_c64(const c64* a, const c64* b, usize count) {
    f64 m = 0.0;
    for (usize i = 0; i < count; ++i) {
        const f64 d = keel::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

String pad_left(StringRef s, usize width) {
    String out;
    if (s.size() < width) {
        for (usize i = 0; i < width - s.size(); ++i) out.push_back(' ');
    }
    out.append(s);
    return out;
}

String pad_right(StringRef s, usize width) {
    String out(s);
    if (s.size() < width) {
        for (usize i = 0; i < width - s.size(); ++i) out.push_back(' ');
    }
    return out;
}

String fmt_fixed(f64 v, i32 prec) {
    char buf[64];
    StringRef sv = format_f64_fixed_to(v, prec, MutStringRef(buf, sizeof(buf)));
    return String(sv);
}

String fmt_sci(f64 v) {
    char buf[64];
    StringRef sv = format_f64_scientific_to(v, 1, MutStringRef(buf, sizeof(buf)));
    return String(sv);
}

void print_row(StringRef op, usize n, f64 keel_ms, f64 keel_gf, bool has_ob, f64 ob_ms, f64 ob_gf, f64 err) {
    SmallString<32> n_str;
    format_into(n_str, "{}", n);

    String k_ms_s = fmt_fixed(keel_ms, 3);
    String k_gf_s = (keel_gf > 0.0) ? fmt_fixed(keel_gf, 1) : String("-");
    String o_ms_s = has_ob ? fmt_fixed(ob_ms, 3) : String("-");
    String o_gf_s = (has_ob && ob_gf > 0.0) ? fmt_fixed(ob_gf, 1) : String("-");

    String ratio_s("-");
    if (has_ob && keel_ms > 0.0 && ob_ms > 0.0) {
        const f64 pct = (ob_ms / keel_ms) * 100.0;
        ratio_s = fmt_fixed(pct, 1);
        ratio_s.push_back('%');
    }

    String err_s = has_ob ? fmt_sci(err) : String("-");

    println("{} | {} | {} | {} | {} | {} | {} | {}",
            pad_right(op, 18),
            pad_left(n_str.as_ref(), 7),
            pad_left(k_ms_s.as_ref(), 9),
            pad_left(k_gf_s.as_ref(), 9),
            pad_left(o_ms_s.as_ref(), 10),
            pad_left(o_gf_s.as_ref(), 10),
            pad_left(ratio_s.as_ref(), 10),
            pad_left(err_s.as_ref(), 9));
}

template <typename Fn>
f64 measure_sec(Fn&& fn, u32 reps) {
    if (reps >= 9u) {
        const u32 sub = reps / 3u;
        const u32 rem = reps - 3u * sub;
        const u32 warmup = sub + rem;
        for (u32 w = 0; w < warmup; ++w) {
            fn();
        }
        f64 t[3]{};
        for (u32 k = 0; k < 3u; ++k) {
            const u64 t0 = monotonic_ns();
            for (u32 r = 0; r < sub; ++r) {
                fn();
            }
            const u64 dt = monotonic_ns() - t0;
            t[k] = as<f64>(dt) * 1e-9 / as<f64>(sub);
        }
        if (t[0] > t[1]) keel::swap(t[0], t[1]);
        if (t[1] > t[2]) keel::swap(t[1], t[2]);
        if (t[0] > t[1]) keel::swap(t[0], t[1]);
        return t[1];
    }
    fn(); // warmup
    const u64 t0 = monotonic_ns();
    for (u32 r = 0; r < reps; ++r) {
        fn();
    }
    const u64 dt = monotonic_ns() - t0;
    return as<f64>(dt) * 1e-9 / as<f64>(reps);
}

void run_blas1_bench(const OpenBlasApi& ob, bool quick) {
    const usize sizes_full[] = {4096, 1048576};
    const usize count = quick ? 1 : 2;
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes_full[si];
        const u32 reps = (n <= 4096) ? 9000u : 36u;
        const i32 ni = as<i32>(n);

        f64 k_sdot_t = 0.0, o_sdot_t = 0.0, err_sdot = 0.0;
        f64 k_dsdot_t = 0.0, o_dsdot_t = 0.0, err_dsdot = 0.0;
        f64 k_saxpy_t = 0.0, o_saxpy_t = 0.0, err_saxpy = 0.0;
        f64 k_snrm_t = 0.0, o_snrm_t = 0.0, err_snrm = 0.0;
        {
            Array<f32> sx(n), sy(n), sy_ob(n);
            fill_rand_f32(sx.data(), n, 11 + si);
            fill_rand_f32(sy.data(), n, 22 + si);
            mem_copy(sy_ob.data(), sy.data(), n * sizeof(f32));

            volatile f32 k_s32 = 0.0f, o_s32 = 0.0f;
            volatile f64 k_ds = 0.0, o_ds = 0.0;

            if (ob.cblas_sdot) keel::discard(ob.cblas_sdot(ni, sx.data(), 1, sy.data(), 1));
            k_sdot_t = measure_sec([&]() { k_s32 = keel::linalg::blas::dot(n, sx.data(), sy.data()); }, reps);
            if (ob.cblas_sdot) {
                o_sdot_t = measure_sec([&]() { o_s32 = ob.cblas_sdot(ni, sx.data(), 1, sy.data(), 1); }, reps);
                err_sdot = keel::abs(as<f64>(k_s32) - as<f64>(o_s32)) / (1.0 + keel::abs(as<f64>(o_s32)));
            }

            k_dsdot_t = measure_sec([&]() { k_ds = keel::linalg::blas::dsdot(n, sx.data(), sy.data()); }, reps);
            if (ob.cblas_dsdot) {
                o_dsdot_t = measure_sec([&]() { o_ds = ob.cblas_dsdot(ni, sx.data(), 1, sy.data(), 1); }, reps);
                err_dsdot = keel::abs(k_ds - o_ds) / (1.0 + keel::abs(o_ds));
            }

            k_snrm_t = measure_sec([&]() { k_s32 = keel::linalg::blas::nrm2(n, sx.data()); }, reps);
            if (ob.cblas_snrm2) {
                o_snrm_t = measure_sec([&]() { o_s32 = ob.cblas_snrm2(ni, sx.data(), 1); }, reps);
                err_snrm = keel::abs(as<f64>(k_s32) - as<f64>(o_s32)) / (1.0 + keel::abs(as<f64>(o_s32)));
            }

            k_saxpy_t = measure_sec([&]() { keel::linalg::blas::axpy(n, 1.25f, sx.data(), sy.data()); }, reps);
            if (ob.cblas_saxpy) {
                o_saxpy_t = measure_sec([&]() { ob.cblas_saxpy(ni, 1.25f, sx.data(), 1, sy_ob.data(), 1); }, reps);
                f32 max_d = 0.0f;
                for (usize i = 0; i < n; ++i) {
                    const f32 d = keel::abs(sy[i] - sy_ob[i]);
                    if (d > max_d) max_d = d;
                }
                err_saxpy = as<f64>(max_d);
            }
        }

        f64 k_dot_t = 0.0, o_dot_t = 0.0, err_dot = 0.0;
        f64 k_axpy_t = 0.0, o_axpy_t = 0.0, err_axpy = 0.0;
        f64 k_axpby_t = 0.0, o_axpby_t = 0.0, err_axpby = 0.0;
        f64 k_nrm_t = 0.0, o_nrm_t = 0.0, err_nrm = 0.0;
        f64 k_asum_t = 0.0, o_asum_t = 0.0, err_asum = 0.0;
        f64 k_idamax_t = 0.0, o_idamax_t = 0.0, err_idamax = 0.0;
        f64 k_rot_t = 0.0, o_rot_t = 0.0, err_rot = 0.0;
        {
            Array<f64> x(n), y(n), y_ob(n);
            fill_rand_f64(x.data(), n, 11 + si);
            fill_rand_f64(y.data(), n, 22 + si);
            mem_copy(y_ob.data(), y.data(), n * sizeof(f64));

            volatile f64 k_sink = 0.0, o_sink = 0.0;
            if (ob.cblas_ddot) keel::discard(ob.cblas_ddot(ni, x.data(), 1, y.data(), 1));
            k_dot_t = measure_sec([&]() { k_sink = keel::linalg::blas::dot(n, x.data(), y.data()); }, reps);
            if (ob.cblas_ddot) {
                o_dot_t = measure_sec([&]() { o_sink = ob.cblas_ddot(ni, x.data(), 1, y.data(), 1); }, reps);
                err_dot = keel::abs(k_sink - o_sink) / (1.0 + keel::abs(o_sink));
            }

            k_nrm_t = measure_sec([&]() { k_sink = keel::linalg::blas::nrm2(n, x.data()); }, reps);
            if (ob.cblas_dnrm2) {
                o_nrm_t = measure_sec([&]() { o_sink = ob.cblas_dnrm2(ni, x.data(), 1); }, reps);
                err_nrm = keel::abs(k_sink - o_sink) / (1.0 + keel::abs(o_sink));
            }

            k_asum_t = measure_sec([&]() { k_sink = keel::linalg::blas::asum(n, x.data()); }, reps);
            if (ob.cblas_dasum) {
                o_asum_t = measure_sec([&]() { o_sink = ob.cblas_dasum(ni, x.data(), 1); }, reps);
                err_asum = keel::abs(k_sink - o_sink) / (1.0 + keel::abs(o_sink));
            }

            volatile usize k_idx = 0, o_idx = 0;
            k_idamax_t = measure_sec([&]() { k_idx = keel::linalg::blas::iamax(n, x.data()); }, reps);
            if (ob.cblas_idamax) {
                o_idamax_t = measure_sec([&]() { o_idx = ob.cblas_idamax(ni, x.data(), 1); }, reps);
                err_idamax = (k_idx == o_idx) ? 0.0 : 1.0;
            }

            k_axpy_t = measure_sec([&]() { keel::linalg::blas::axpy(n, 1.25, x.data(), y.data()); }, reps);
            if (ob.cblas_daxpy) {
                o_axpy_t = measure_sec([&]() { ob.cblas_daxpy(ni, 1.25, x.data(), 1, y_ob.data(), 1); }, reps);
                err_axpy = max_abs_diff_f64(y.data(), y_ob.data(), n);
            }

            fill_rand_f64(y.data(), n, 25 + si);
            mem_copy(y_ob.data(), y.data(), n * sizeof(f64));
            k_axpby_t = measure_sec([&]() { keel::linalg::blas::axpby(n, 1.25, x.data(), 0.75, y.data()); }, reps);
            if (ob.cblas_daxpby) {
                o_axpby_t = measure_sec([&]() { ob.cblas_daxpby(ni, 1.25, x.data(), 1, 0.75, y_ob.data(), 1); }, reps);
                err_axpby = max_abs_diff_f64(y.data(), y_ob.data(), n);
            }

            fill_rand_f64(y.data(), n, 29 + si);
            mem_copy(y_ob.data(), y.data(), n * sizeof(f64));
            Array<f64> x_rot(n), x_rot_ob(n);
            mem_copy(x_rot.data(), x.data(), n * sizeof(f64));
            mem_copy(x_rot_ob.data(), x.data(), n * sizeof(f64));
            k_rot_t = measure_sec([&]() { keel::linalg::blas::rot(n, x_rot.data(), y.data(), 0.6, 0.8); }, reps);
            if (ob.cblas_drot) {
                o_rot_t = measure_sec([&]() { ob.cblas_drot(ni, x_rot_ob.data(), 1, y_ob.data(), 1, 0.6, 0.8); }, reps);
                err_rot = max_abs_diff_f64(x_rot.data(), x_rot_ob.data(), n);
            }
        }

        f64 k_zdc_t = 0.0, o_zdc_t = 0.0, err_zdc = 0.0;
        f64 k_zaxpy_t = 0.0, o_zaxpy_t = 0.0, err_zaxpy = 0.0;
        f64 k_znrm_t = 0.0, o_znrm_t = 0.0, err_znrm = 0.0;
        {
            Array<c64> zx(n), zy(n), zy_ob(n);
            u64 s = 33 + si;
            for (usize i = 0; i < n; ++i) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                const f64 re = (as<f64>((s >> 11) & 0x1FFFFFFFFFFFFFULL) / as<f64>(1ULL << 53)) - 0.5;
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                const f64 im = (as<f64>((s >> 11) & 0x1FFFFFFFFFFFFFULL) / as<f64>(1ULL << 53)) - 0.5;
                zx[i] = c64(re, im);
                zy[i] = c64(im, -re);
            }
            mem_copy(zy_ob.data(), zy.data(), n * sizeof(c64));

            c64 k_zc(0.0, 0.0), o_zc(0.0, 0.0);
            if (ob.cblas_zdotc_sub) ob.cblas_zdotc_sub(ni, zx.data(), 1, zy.data(), 1, &o_zc);
            k_zdc_t = measure_sec([&]() { k_zc = keel::linalg::blas::dotc(n, zx.data(), zy.data()); }, reps);
            if (ob.cblas_zdotc_sub) {
                o_zdc_t = measure_sec([&]() { ob.cblas_zdotc_sub(ni, zx.data(), 1, zy.data(), 1, &o_zc); }, reps);
                err_zdc = keel::abs(k_zc - o_zc) / (1.0 + keel::abs(o_zc));
            }

            volatile f64 k_sink = 0.0, o_sink = 0.0;
            k_znrm_t = measure_sec([&]() { k_sink = keel::linalg::blas::nrm2(n, zx.data()); }, reps);
            if (ob.cblas_dznrm2) {
                o_znrm_t = measure_sec([&]() { o_sink = ob.cblas_dznrm2(ni, zx.data(), 1); }, reps);
                err_znrm = keel::abs(k_sink - o_sink) / (1.0 + keel::abs(o_sink));
            }

            const c64 zalpha(1.25, -0.75);
            k_zaxpy_t = measure_sec([&]() { keel::linalg::blas::axpy(n, zalpha, zx.data(), zy.data()); }, reps);
            if (ob.cblas_zaxpy) {
                o_zaxpy_t = measure_sec([&]() { ob.cblas_zaxpy(ni, &zalpha, zx.data(), 1, zy_ob.data(), 1); }, reps);
                err_zaxpy = max_abs_diff_c64(zy.data(), zy_ob.data(), n);
            }
        }

        print_row("sdot", n, k_sdot_t * 1e3, (2.0 * as<f64>(n)) / k_sdot_t * 1e-9, ob.cblas_sdot != nullptr,
                  o_sdot_t * 1e3, (o_sdot_t > 0.0) ? (2.0 * as<f64>(n)) / o_sdot_t * 1e-9 : 0.0, err_sdot);
        print_row("ddot", n, k_dot_t * 1e3, (2.0 * as<f64>(n)) / k_dot_t * 1e-9, ob.cblas_ddot != nullptr,
                  o_dot_t * 1e3, (o_dot_t > 0.0) ? (2.0 * as<f64>(n)) / o_dot_t * 1e-9 : 0.0, err_dot);
        print_row("dsdot", n, k_dsdot_t * 1e3, (2.0 * as<f64>(n)) / k_dsdot_t * 1e-9, ob.cblas_dsdot != nullptr,
                  o_dsdot_t * 1e3, (o_dsdot_t > 0.0) ? (2.0 * as<f64>(n)) / o_dsdot_t * 1e-9 : 0.0, err_dsdot);
        print_row("zdotc", n, k_zdc_t * 1e3, (8.0 * as<f64>(n)) / k_zdc_t * 1e-9, ob.cblas_zdotc_sub != nullptr,
                  o_zdc_t * 1e3, (o_zdc_t > 0.0) ? (8.0 * as<f64>(n)) / o_zdc_t * 1e-9 : 0.0, err_zdc);
        print_row("saxpy", n, k_saxpy_t * 1e3, (2.0 * as<f64>(n)) / k_saxpy_t * 1e-9, ob.cblas_saxpy != nullptr,
                  o_saxpy_t * 1e3, (o_saxpy_t > 0.0) ? (2.0 * as<f64>(n)) / o_saxpy_t * 1e-9 : 0.0, err_saxpy);
        print_row("daxpy", n, k_axpy_t * 1e3, (2.0 * as<f64>(n)) / k_axpy_t * 1e-9, ob.cblas_daxpy != nullptr,
                  o_axpy_t * 1e3, (o_axpy_t > 0.0) ? (2.0 * as<f64>(n)) / o_axpy_t * 1e-9 : 0.0, err_axpy);
        print_row("zaxpy", n, k_zaxpy_t * 1e3, (8.0 * as<f64>(n)) / k_zaxpy_t * 1e-9, ob.cblas_zaxpy != nullptr,
                  o_zaxpy_t * 1e3, (o_zaxpy_t > 0.0) ? (8.0 * as<f64>(n)) / o_zaxpy_t * 1e-9 : 0.0, err_zaxpy);
        print_row("daxpby", n, k_axpby_t * 1e3, (3.0 * as<f64>(n)) / k_axpby_t * 1e-9, ob.cblas_daxpby != nullptr,
                  o_axpby_t * 1e3, (o_axpby_t > 0.0) ? (3.0 * as<f64>(n)) / o_axpby_t * 1e-9 : 0.0, err_axpby);
        print_row("snrm2", n, k_snrm_t * 1e3, (2.0 * as<f64>(n)) / k_snrm_t * 1e-9, ob.cblas_snrm2 != nullptr,
                  o_snrm_t * 1e3, (o_snrm_t > 0.0) ? (2.0 * as<f64>(n)) / o_snrm_t * 1e-9 : 0.0, err_snrm);
        print_row("dnrm2", n, k_nrm_t * 1e3, (2.0 * as<f64>(n)) / k_nrm_t * 1e-9, ob.cblas_dnrm2 != nullptr,
                  o_nrm_t * 1e3, (o_nrm_t > 0.0) ? (2.0 * as<f64>(n)) / o_nrm_t * 1e-9 : 0.0, err_nrm);
        print_row("dznrm2", n, k_znrm_t * 1e3, (4.0 * as<f64>(n)) / k_znrm_t * 1e-9, ob.cblas_dznrm2 != nullptr,
                  o_znrm_t * 1e3, (o_znrm_t > 0.0) ? (4.0 * as<f64>(n)) / o_znrm_t * 1e-9 : 0.0, err_znrm);
        print_row("dasum", n, k_asum_t * 1e3, as<f64>(n) / k_asum_t * 1e-9, ob.cblas_dasum != nullptr,
                  o_asum_t * 1e3, (o_asum_t > 0.0) ? as<f64>(n) / o_asum_t * 1e-9 : 0.0, err_asum);
        print_row("idamax", n, k_idamax_t * 1e3, as<f64>(n) / k_idamax_t * 1e-9, ob.cblas_idamax != nullptr,
                  o_idamax_t * 1e3, (o_idamax_t > 0.0) ? as<f64>(n) / o_idamax_t * 1e-9 : 0.0, err_idamax);
        print_row("drot", n, k_rot_t * 1e3, (6.0 * as<f64>(n)) / k_rot_t * 1e-9, ob.cblas_drot != nullptr,
                  o_rot_t * 1e3, (o_rot_t > 0.0) ? (6.0 * as<f64>(n)) / o_rot_t * 1e-9 : 0.0, err_rot);
    }
}

void run_gemv_bench(const OpenBlasApi& ob, bool quick) {
    const usize sizes[] = {64, 256, 1024};
    const usize count = quick ? 2 : 3;

    // sgemv
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 2500u : (n <= 256) ? 600u : 60u;
        Array<f32> A(n * n), x(n), y(n, 0.0f), y_ob(n, 0.0f);
        fill_rand_f32(A.data(), n * n, 21 + si);
        fill_rand_f32(x.data(), n, 22 + si);
        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::gemv(n, n, 1.0f, A.data(), n, x.data(), 1, 0.0f, y.data(), 1); }, reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_sgemv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_sgemv(kCblasColMajor, kCblasNoTrans, ni, ni, 1.0f, A.data(), ni, x.data(), 1, 0.0f,
                                   y_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_f32(y.data(), y_ob.data(), n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n);
        print_row("sgemv", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_sgemv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dgemv (NoTrans)
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 2000u : (n <= 256) ? 400u : 40u;
        Array<f64> A(n * n), x(n), y(n), y_ob(n);
        fill_rand_f64(A.data(), n * n, 31 + si);
        fill_rand_f64(x.data(), n, 32 + si);
        fill_rand_f64(y.data(), n, 33 + si);
        mem_copy(y_ob.data(), y.data(), n * sizeof(f64));

        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::gemv(n, n, 1.0, A.data(), n, x.data(), 1, 0.0, y.data(), 1); }, reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_dgemv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dgemv(kCblasColMajor, kCblasNoTrans, ni, ni, 1.0, A.data(), ni, x.data(), 1, 0.0,
                                   y_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_f64(y.data(), y_ob.data(), n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n);
        print_row("dgemv", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dgemv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dgemv (Trans)
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 2000u : (n <= 256) ? 400u : 40u;
        Array<f64> A(n * n), x(n), y(n, 0.0), y_ob(n, 0.0);
        fill_rand_f64(A.data(), n * n, 34 + si);
        fill_rand_f64(x.data(), n, 35 + si);
        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::gemv(MatrixTranspose::Trans, n, n, 1.0, A.data(), n, x.data(), 1, 0.0, y.data(), 1); },
            reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_dgemv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dgemv(kCblasColMajor, kCblasTrans, ni, ni, 1.0, A.data(), ni, x.data(), 1, 0.0,
                                   y_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_f64(y.data(), y_ob.data(), n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n);
        print_row("dgemv(T)", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dgemv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // zgemv (NoTrans) & zgemv(ConjTrans)
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 1000u : (n <= 256) ? 200u : 20u;
        Array<c64> A(n * n), x(n), y(n, c64(0.0, 0.0)), y_ob(n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 36 + si);
        for (usize i = 0; i < n; ++i) x[i] = c64(A[i].real(), A[i].imag());
        const c64 one(1.0, 0.0), zero(0.0, 0.0);

        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::gemv(MatrixTranspose::NoTrans, n, n, one, A.data(), n, x.data(), 1, zero, y.data(), 1); },
            reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_zgemv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zgemv(kCblasColMajor, kCblasNoTrans, ni, ni, &one, A.data(), ni, x.data(), 1, &zero,
                                   y_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_c64(y.data(), y_ob.data(), n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n);
        print_row("zgemv", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zgemv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 1000u : (n <= 256) ? 200u : 20u;
        Array<c64> A(n * n), x(n), y(n, c64(0.0, 0.0)), y_ob(n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 37 + si);
        for (usize i = 0; i < n; ++i) x[i] = c64(A[i].real(), A[i].imag());
        const c64 one(1.0, 0.0), zero(0.0, 0.0);

        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::gemv(MatrixTranspose::ConjTrans, n, n, one, A.data(), n, x.data(), 1, zero, y.data(), 1); },
            reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_zgemv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zgemv(kCblasColMajor, kCblasConjTrans, ni, ni, &one, A.data(), ni, x.data(), 1, &zero,
                                   y_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_c64(y.data(), y_ob.data(), n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n);
        print_row("zgemv(C)", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zgemv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dsymv & zhemv
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 2000u : (n <= 256) ? 400u : 40u;
        Array<f64> A(n * n), x(n), y(n, 0.0), y_ob(n, 0.0);
        fill_rand_f64(A.data(), n * n, 41 + si);
        fill_rand_f64(x.data(), n, 42 + si);
        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::symv(MatrixUplo::Upper, n, 1.0, A.data(), n, x.data(), 1, 0.0, y.data(), 1); },
            reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_dsymv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() { ob.cblas_dsymv(kCblasColMajor, kCblasUpper, ni, 1.0, A.data(), ni, x.data(), 1, 0.0, y_ob.data(), 1); },
                reps);
            err = max_abs_diff_f64(y.data(), y_ob.data(), n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n);
        print_row("dsymv", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dsymv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 1000u : (n <= 256) ? 200u : 20u;
        Array<c64> A(n * n), x(n), y(n, c64(0.0, 0.0)), y_ob(n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 43 + si);
        for (usize i = 0; i < n; ++i) x[i] = c64(A[i].real(), A[i].imag());
        const c64 one(1.0, 0.0), zero(0.0, 0.0);

        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::hemv(MatrixUplo::Lower, n, one, A.data(), n, x.data(), 1, zero, y.data(), 1); },
            reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_zhemv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zhemv(kCblasColMajor, kCblasLower, ni, &one, A.data(), ni, x.data(), 1, &zero,
                                   y_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_c64(y.data(), y_ob.data(), n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n);
        print_row("zhemv", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zhemv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dtrmv, dtrsv, ztrsv
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 2000u : (n <= 256) ? 400u : 40u;
        Array<f64> A(n * n), x0(n), xk(n), x_ob(n);
        fill_diag_dom_f64(A.data(), n, 44 + si);
        fill_rand_f64(x0.data(), n, 45 + si);

        const f64 kt_mv = measure_sec(
            [&]() {
                mem_copy(xk.data(), x0.data(), n * sizeof(f64));
                keel::linalg::blas::trmv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A.data(), n,
                                   xk.data(), 1);
            },
            reps);
        f64 ot_mv = 0.0, err_mv = 0.0;
        if (ob.cblas_dtrmv) {
            const i32 ni = as<i32>(n);
            ot_mv = measure_sec(
                [&]() {
                    mem_copy(x_ob.data(), x0.data(), n * sizeof(f64));
                    ob.cblas_dtrmv(kCblasColMajor, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, A.data(), ni,
                                   x_ob.data(), 1);
                },
                reps);
            err_mv = max_abs_diff_f64(xk.data(), x_ob.data(), n);
        }
        const f64 flops = as<f64>(n) * as<f64>(n);
        print_row("dtrmv", n, kt_mv * 1e3, flops / kt_mv * 1e-9, ob.cblas_dtrmv != nullptr, ot_mv * 1e3,
                  (ot_mv > 0.0) ? flops / ot_mv * 1e-9 : 0.0, err_mv);

        const f64 kt_sv = measure_sec(
            [&]() {
                mem_copy(xk.data(), x0.data(), n * sizeof(f64));
                keel::linalg::blas::trsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A.data(), n,
                                   xk.data(), 1);
            },
            reps);
        f64 ot_sv = 0.0, err_sv = 0.0;
        if (ob.cblas_dtrsv) {
            const i32 ni = as<i32>(n);
            ot_sv = measure_sec(
                [&]() {
                    mem_copy(x_ob.data(), x0.data(), n * sizeof(f64));
                    ob.cblas_dtrsv(kCblasColMajor, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, A.data(), ni,
                                   x_ob.data(), 1);
                },
                reps);
            err_sv = max_abs_diff_f64(xk.data(), x_ob.data(), n);
        }
        print_row("dtrsv", n, kt_sv * 1e3, flops / kt_sv * 1e-9, ob.cblas_dtrsv != nullptr, ot_sv * 1e3,
                  (ot_sv > 0.0) ? flops / ot_sv * 1e-9 : 0.0, err_sv);
    }

    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 1000u : (n <= 256) ? 200u : 20u;
        Array<c64> A(n * n), x0(n), xk(n), x_ob(n);
        fill_cmat(A.data(), n, 46 + si);
        for (usize i = 0; i < n; ++i) x0[i] = c64(A[i].real(), A[i].imag());

        const f64 kt = measure_sec(
            [&]() {
                mem_copy(xk.data(), x0.data(), n * sizeof(c64));
                keel::linalg::blas::trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, A.data(), n,
                                   xk.data(), 1);
            },
            reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_ztrsv) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    mem_copy(x_ob.data(), x0.data(), n * sizeof(c64));
                    ob.cblas_ztrsv(kCblasColMajor, kCblasLower, kCblasNoTrans, kCblasNonUnit, ni, A.data(), ni,
                                   x_ob.data(), 1);
                },
                reps);
            err = max_abs_diff_c64(xk.data(), x_ob.data(), n);
        }
        const f64 flops = 4.0 * as<f64>(n) * as<f64>(n);
        print_row("ztrsv", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_ztrsv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dger, zgerc, dsyr2, zher2
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 2000u : (n <= 256) ? 300u : 30u;
        Array<f64> Ak(n * n, 0.0), A_ob(n * n, 0.0), x(n), y(n);
        fill_rand_f64(x.data(), n, 47 + si);
        fill_rand_f64(y.data(), n, 48 + si);

        const f64 kt_g = measure_sec([&]() { keel::linalg::blas::ger(n, n, 1.0, x.data(), 1, y.data(), 1, Ak.data(), n); }, reps);
        f64 ot_g = 0.0, err_g = 0.0;
        if (ob.cblas_dger) {
            const i32 ni = as<i32>(n);
            ot_g = measure_sec([&]() { ob.cblas_dger(kCblasColMajor, ni, ni, 1.0, x.data(), 1, y.data(), 1, A_ob.data(), ni); },
                               reps);
            err_g = max_abs_diff_f64(Ak.data(), A_ob.data(), n * n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n);
        print_row("dger", n, kt_g * 1e3, flops / kt_g * 1e-9, ob.cblas_dger != nullptr, ot_g * 1e3,
                  (ot_g > 0.0) ? flops / ot_g * 1e-9 : 0.0, err_g);

        Array<f64> Sk(n * n, 0.0), S_ob(n * n, 0.0);
        const f64 kt_s2 = measure_sec(
            [&]() { keel::linalg::blas::syr2(MatrixUplo::Upper, n, 1.0, x.data(), 1, y.data(), 1, Sk.data(), n); }, reps);
        f64 ot_s2 = 0.0, err_s2 = 0.0;
        if (ob.cblas_dsyr2) {
            const i32 ni = as<i32>(n);
            ot_s2 = measure_sec(
                [&]() { ob.cblas_dsyr2(kCblasColMajor, kCblasUpper, ni, 1.0, x.data(), 1, y.data(), 1, S_ob.data(), ni); },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    const f64 d = keel::abs(Sk[i + j * n] - S_ob[i + j * n]);
                    if (d > err_s2) err_s2 = d;
                }
            }
        }
        print_row("dsyr2", n, kt_s2 * 1e3, flops / kt_s2 * 1e-9, ob.cblas_dsyr2 != nullptr, ot_s2 * 1e3,
                  (ot_s2 > 0.0) ? flops / ot_s2 * 1e-9 : 0.0, err_s2);
    }

    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 64) ? 1000u : (n <= 256) ? 150u : 15u;
        Array<c64> Ak(n * n, c64(0.0, 0.0)), A_ob(n * n, c64(0.0, 0.0)), x(n), y(n);
        fill_cmat(Ak.data(), n, 49 + si);
        mem_copy(A_ob.data(), Ak.data(), n * n * sizeof(c64));
        for (usize i = 0; i < n; ++i) {
            x[i] = Ak[i];
            y[i] = Ak[n + i];
        }
        const c64 one(1.0, 0.0);
        const f64 kt = measure_sec(
            [&]() { keel::linalg::blas::gerc(n, n, one, x.data(), 1, y.data(), 1, Ak.data(), n); }, reps);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_zgerc) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() { ob.cblas_zgerc(kCblasColMajor, ni, ni, &one, x.data(), 1, y.data(), 1, A_ob.data(), ni); },
                reps);
            err = max_abs_diff_c64(Ak.data(), A_ob.data(), n * n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n);
        print_row("zgerc", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zgerc != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dgbmv, dspmv, dtpsv @ N = 1024
    if (!quick) {
        const usize n = 1024;
        const usize k = 8;
        const u32 reps = 80u;
        Array<f64> Ab((2 * k + 1) * n), Ap(n * (n + 1) / 2), Tp(n * (n + 1) / 2), x(n), y(n, 0.0), y_ob(n, 0.0);
        fill_rand_f64(Ab.data(), Ab.size(), 50);
        fill_rand_f64(Ap.data(), Ap.size(), 51);
        fill_rand_f64(Tp.data(), Tp.size(), 52);
        for (usize j = 0, p = 0; j < n; ++j) {
            Tp[p + j] += as<f64>(n) + 4.0;
            p += j + 1;
        }
        fill_rand_f64(x.data(), n, 53);

        const f64 kt_gb = measure_sec(
            [&]() { keel::linalg::blas::gbmv(MatrixTranspose::NoTrans, n, n, k, k, 1.0, Ab.data(), 2 * k + 1, x.data(), 1, 0.0, y.data(), 1); },
            reps);
        f64 ot_gb = 0.0, err_gb = 0.0;
        if (ob.cblas_dgbmv) {
            const i32 ni = as<i32>(n), ki = as<i32>(k);
            ot_gb = measure_sec(
                [&]() { ob.cblas_dgbmv(kCblasColMajor, kCblasNoTrans, ni, ni, ki, ki, 1.0, Ab.data(), 2 * ki + 1, x.data(), 1, 0.0, y_ob.data(), 1); },
                reps);
            err_gb = max_abs_diff_f64(y.data(), y_ob.data(), n);
        }
        const f64 flops_gb = 2.0 * as<f64>(n) * as<f64>(2 * k + 1);
        print_row("dgbmv(bw=8)", n, kt_gb * 1e3, flops_gb / kt_gb * 1e-9, ob.cblas_dgbmv != nullptr, ot_gb * 1e3,
                  (ot_gb > 0.0) ? flops_gb / ot_gb * 1e-9 : 0.0, err_gb);

        const f64 kt_sp = measure_sec(
            [&]() { keel::linalg::blas::spmv(MatrixUplo::Upper, n, 1.0, Ap.data(), x.data(), 1, 0.0, y.data(), 1); }, 40u);
        f64 ot_sp = 0.0, err_sp = 0.0;
        if (ob.cblas_dspmv) {
            const i32 ni = as<i32>(n);
            ot_sp = measure_sec(
                [&]() { ob.cblas_dspmv(kCblasColMajor, kCblasUpper, ni, 1.0, Ap.data(), x.data(), 1, 0.0, y_ob.data(), 1); },
                40u);
            err_sp = max_abs_diff_f64(y.data(), y_ob.data(), n);
        }
        const f64 flops_d = 2.0 * as<f64>(n) * as<f64>(n);
        print_row("dspmv", n, kt_sp * 1e3, flops_d / kt_sp * 1e-9, ob.cblas_dspmv != nullptr, ot_sp * 1e3,
                  (ot_sp > 0.0) ? flops_d / ot_sp * 1e-9 : 0.0, err_sp);

        Array<f64> xt0(n), xtk(n), xt_ob(n);
        fill_rand_f64(xt0.data(), n, 54);
        const f64 kt_tp = measure_sec(
            [&]() {
                mem_copy(xtk.data(), xt0.data(), n * sizeof(f64));
                keel::linalg::blas::tpsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, Tp.data(), xtk.data(), 1);
            },
            40u);
        f64 ot_tp = 0.0, err_tp = 0.0;
        if (ob.cblas_dtpsv) {
            const i32 ni = as<i32>(n);
            ot_tp = measure_sec(
                [&]() {
                    mem_copy(xt_ob.data(), xt0.data(), n * sizeof(f64));
                    ob.cblas_dtpsv(kCblasColMajor, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, Tp.data(), xt_ob.data(), 1);
                },
                40u);
            err_tp = max_abs_diff_f64(xtk.data(), xt_ob.data(), n);
        }
        const f64 flops_t = as<f64>(n) * as<f64>(n);
        print_row("dtpsv", n, kt_tp * 1e3, flops_t / kt_tp * 1e-9, ob.cblas_dtpsv != nullptr, ot_tp * 1e3,
                  (ot_tp > 0.0) ? flops_t / ot_tp * 1e-9 : 0.0, err_tp);
    }
}

void run_blas3_bench(const OpenBlasApi& ob, bool quick) {
    const usize sizes[] = {8, 32, 64, 128, 256, 512, 1024};
    const usize count = quick ? 6 : 7;

    // sgemm
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 32) ? 3000u : (n <= 64) ? 800u : (n <= 128) ? 200u : (n <= 256) ? 50u : (n <= 512) ? 12u : 3u;
        Array<f32> A(n * n), B(n * n), C(n * n, 0.0f), C_ob(n * n, 0.0f);
        fill_rand_f32(A.data(), n * n, 37 + si);
        fill_rand_f32(B.data(), n * n, 38 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0f, A.data(), n,
                                   B.data(), n, 0.0f, C.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_sgemm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_sgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, 1.0f, A.data(), ni,
                                   B.data(), ni, 0.0f, C_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_f32(C.data(), C_ob.data(), n * n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("sgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_sgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dgemm
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 32) ? 2000u : (n <= 64) ? 500u : (n <= 128) ? 100u : (n <= 256) ? 25u : (n <= 512) ? 6u : 2u;
        Array<f64> A(n * n), B(n * n), C(n * n, 0.0), C_ob(n * n, 0.0);
        fill_rand_f64(A.data(), n * n, 41 + si);
        fill_rand_f64(B.data(), n * n, 42 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0, A.data(), n,
                                   B.data(), n, 0.0, C.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dgemm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, 1.0, A.data(), ni,
                                   B.data(), ni, 0.0, C_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_f64(C.data(), C_ob.data(), n * n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dgemm (NoTrans x Trans)
    {
        const usize nt_sizes[] = {256, 512};
        for (usize si = 0; si < 2; ++si) {
            const usize n = nt_sizes[si];
            const u32 reps = (n <= 256) ? 25u : 6u;
            Array<f64> A(n * n), B(n * n), C(n * n, 0.0), C_ob(n * n, 0.0);
            fill_rand_f64(A.data(), n * n, 45 + si);
            fill_rand_f64(B.data(), n * n, 46 + si);

            const f64 kt = measure_sec(
                [&]() {
                    keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::Trans, n, n, n, 1.0, A.data(), n,
                                       B.data(), n, 0.0, C.data(), n);
                },
                reps);
            f64 ot = 0.0;
            f64 err = 0.0;
            if (ob.cblas_dgemm) {
                const i32 ni = as<i32>(n);
                ot = measure_sec(
                    [&]() {
                        ob.cblas_dgemm(kCblasColMajor, kCblasNoTrans, kCblasTrans, ni, ni, ni, 1.0, A.data(), ni,
                                       B.data(), ni, 0.0, C_ob.data(), ni);
                    },
                    reps);
                err = max_abs_diff_f64(C.data(), C_ob.data(), n * n);
            }
            const f64 flops = 2.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
            print_row("dgemm(NT)", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dgemm != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }
    }

    // cgemm
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 32) ? 1500u : (n <= 64) ? 400u : (n <= 128) ? 80u : (n <= 256) ? 20u : (n <= 512) ? 5u : 2u;
        Array<c32> A(n * n), B(n * n), C(n * n, c32(0.0f, 0.0f)), C_ob(n * n, c32(0.0f, 0.0f));
        fill_c32_mat(A.data(), n, 49 + si);
        fill_c32_mat(B.data(), n, 50 + si);
        const c32 one(1.0f, 0.0f);
        const c32 zero(0.0f, 0.0f);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one, A.data(), n,
                                   B.data(), n, zero, C.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_cgemm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_cgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, &one, A.data(), ni,
                                   B.data(), ni, &zero, C_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_c32(C.data(), C_ob.data(), n * n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("cgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_cgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // zgemm
    for (usize si = 0; si < count; ++si) {
        const usize n = sizes[si];
        const u32 reps = (n <= 32) ? 1000u : (n <= 64) ? 250u : (n <= 128) ? 50u : (n <= 256) ? 12u : (n <= 512) ? 3u : 1u;
        Array<c64> A(n * n), B(n * n), C(n * n, c64(0.0, 0.0)), C_ob(n * n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 51 + si);
        fill_cmat(B.data(), n, 52 + si);
        const c64 one(1.0, 0.0);
        const c64 zero(0.0, 0.0);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one, A.data(), n,
                                   B.data(), n, zero, C.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_zgemm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, &one, A.data(), ni,
                                   B.data(), ni, &zero, C_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_c64(C.data(), C_ob.data(), n * n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("zgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // zgemm (ConjTrans x NoTrans)
    {
        const usize nt_sizes[] = {256, 512};
        for (usize si = 0; si < 2; ++si) {
            const usize n = nt_sizes[si];
            const u32 reps = (n <= 256) ? 12u : 3u;
            Array<c64> A(n * n), B(n * n), C(n * n, c64(0.0, 0.0)), C_ob(n * n, c64(0.0, 0.0));
            fill_cmat(A.data(), n, 55 + si);
            fill_cmat(B.data(), n, 56 + si);
            const c64 one(1.0, 0.0);
            const c64 zero(0.0, 0.0);

            const f64 kt = measure_sec(
                [&]() {
                    keel::linalg::blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, one, A.data(),
                                       n, B.data(), n, zero, C.data(), n);
                },
                reps);
            f64 ot = 0.0;
            f64 err = 0.0;
            if (ob.cblas_zgemm) {
                const i32 ni = as<i32>(n);
                ot = measure_sec(
                    [&]() {
                        ob.cblas_zgemm(kCblasColMajor, kCblasConjTrans, kCblasNoTrans, ni, ni, ni, &one, A.data(), ni,
                                       B.data(), ni, &zero, C_ob.data(), ni);
                    },
                    reps);
                err = max_abs_diff_c64(C.data(), C_ob.data(), n * n);
            }
            const f64 flops = 8.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
            print_row("zgemm(CN)", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zgemm != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }
    }

    // dtrsm & dsyrk
    const usize l3_sizes[] = {64, 256, 512, 1024};
    const usize l3_count = quick ? 3 : 4;
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 200u : (n <= 256) ? 20u : (n <= 512) ? 6u : 2u;
        Array<f64> A(n * n), B(n * n), B_k(n * n), B_ob(n * n);
        fill_diag_dom_f64(A.data(), n, 61 + si);
        fill_rand_f64(B.data(), n * n, 62 + si);

        const f64 kt = measure_sec(
            [&]() {
                mem_copy(B_k.data(), B.data(), n * n * sizeof(f64));
                keel::linalg::blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                                   n, n, 1.0, A.data(), n, B_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dtrsm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    mem_copy(B_ob.data(), B.data(), n * n * sizeof(f64));
                    ob.cblas_dtrsm(kCblasColMajor, kCblasLeft, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, ni, 1.0,
                                   A.data(), ni, B_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_f64(B_k.data(), B_ob.data(), n * n);
        }
        const f64 flops = as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dtrsm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dtrsm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 200u : (n <= 256) ? 20u : (n <= 512) ? 6u : 2u;
        Array<f64> A(n * n), C_k(n * n, 0.0), C_ob(n * n, 0.0);
        fill_rand_f64(A.data(), n * n, 71 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::syrk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n, n, 1.0, A.data(), n, 0.0,
                                   C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dsyrk) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dsyrk(kCblasColMajor, kCblasUpper, kCblasNoTrans, ni, ni, 1.0, A.data(), ni, 0.0,
                                   C_ob.data(), ni);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    const f64 d = keel::abs(C_k[i + j * n] - C_ob[i + j * n]);
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dsyrk", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dsyrk != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // strsm
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 250u : (n <= 256) ? 30u : (n <= 512) ? 8u : 3u;
        Array<f32> A(n * n), B(n * n), B_k(n * n), B_ob(n * n);
        fill_rand_f32(A.data(), n * n, 101 + si);
        for (usize i = 0; i < n; ++i) A[i + i * n] += as<f32>(n) + 2.0f;
        fill_rand_f32(B.data(), n * n, 102 + si);

        const f64 kt = measure_sec(
            [&]() {
                mem_copy(B_k.data(), B.data(), n * n * sizeof(f32));
                keel::linalg::blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                                   n, n, 1.0f, A.data(), n, B_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_strsm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    mem_copy(B_ob.data(), B.data(), n * n * sizeof(f32));
                    ob.cblas_strsm(kCblasColMajor, kCblasLeft, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, ni, 1.0f,
                                   A.data(), ni, B_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_f32(B_k.data(), B_ob.data(), n * n);
        }
        const f64 flops = as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("strsm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_strsm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // ztrsm
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 100u : (n <= 256) ? 10u : (n <= 512) ? 3u : 1u;
        Array<c64> A(n * n), B(n * n), B_k(n * n), B_ob(n * n);
        fill_cmat(A.data(), n, 111 + si);
        fill_cmat(B.data(), n, 112 + si);
        const c64 one(1.0, 0.0);

        const f64 kt = measure_sec(
            [&]() {
                mem_copy(B_k.data(), B.data(), n * n * sizeof(c64));
                keel::linalg::blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                                   n, n, one, A.data(), n, B_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_ztrsm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    mem_copy(B_ob.data(), B.data(), n * n * sizeof(c64));
                    ob.cblas_ztrsm(kCblasColMajor, kCblasLeft, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, ni, &one,
                                   A.data(), ni, B_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_c64(B_k.data(), B_ob.data(), n * n);
        }
        const f64 flops = 4.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("ztrsm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_ztrsm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dtrmm & ztrmm
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 200u : (n <= 256) ? 20u : (n <= 512) ? 6u : 2u;
        Array<f64> A(n * n), B(n * n), B_k(n * n), B_ob(n * n);
        fill_rand_f64(A.data(), n * n, 121 + si);
        fill_rand_f64(B.data(), n * n, 122 + si);

        const f64 kt = measure_sec(
            [&]() {
                mem_copy(B_k.data(), B.data(), n * n * sizeof(f64));
                keel::linalg::blas::trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                                   n, n, 1.0, A.data(), n, B_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dtrmm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    mem_copy(B_ob.data(), B.data(), n * n * sizeof(f64));
                    ob.cblas_dtrmm(kCblasColMajor, kCblasLeft, kCblasUpper, kCblasNoTrans, kCblasNonUnit, ni, ni, 1.0,
                                   A.data(), ni, B_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_f64(B_k.data(), B_ob.data(), n * n);
        }
        const f64 flops = as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dtrmm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dtrmm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 100u : (n <= 256) ? 10u : (n <= 512) ? 3u : 1u;
        Array<c64> A(n * n), B(n * n), B_k(n * n), B_ob(n * n);
        fill_cmat(A.data(), n, 131 + si);
        fill_cmat(B.data(), n, 132 + si);
        const c64 one(1.0, 0.0);

        const f64 kt = measure_sec(
            [&]() {
                mem_copy(B_k.data(), B.data(), n * n * sizeof(c64));
                keel::linalg::blas::trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                                   n, n, one, A.data(), n, B_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_ztrmm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    mem_copy(B_ob.data(), B.data(), n * n * sizeof(c64));
                    ob.cblas_ztrmm(kCblasColMajor, kCblasRight, kCblasLower, kCblasNoTrans, kCblasNonUnit, ni, ni, &one,
                                   A.data(), ni, B_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_c64(B_k.data(), B_ob.data(), n * n);
        }
        const f64 flops = 4.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("ztrmm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_ztrmm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // ssyrk & zherk
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 250u : (n <= 256) ? 30u : (n <= 512) ? 8u : 3u;
        Array<f32> A(n * n), C_k(n * n, 0.0f), C_ob(n * n, 0.0f);
        fill_rand_f32(A.data(), n * n, 141 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::syrk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n, n, 1.0f, A.data(), n, 0.0f,
                                   C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_ssyrk) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_ssyrk(kCblasColMajor, kCblasUpper, kCblasNoTrans, ni, ni, 1.0f, A.data(), ni, 0.0f,
                                   C_ob.data(), ni);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    const f64 d = keel::abs(as<f64>(C_k[i + j * n]) - as<f64>(C_ob[i + j * n]));
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("ssyrk", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_ssyrk != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 100u : (n <= 256) ? 10u : (n <= 512) ? 3u : 1u;
        Array<c64> A(n * n), C_k(n * n, c64(0.0, 0.0)), C_ob(n * n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 151 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::herk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n, n, 1.0, A.data(), n, 0.0,
                                   C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_zherk) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zherk(kCblasColMajor, kCblasUpper, kCblasNoTrans, ni, ni, 1.0, A.data(), ni, 0.0,
                                   C_ob.data(), ni);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    const c64 df = C_k[i + j * n] - C_ob[i + j * n];
                    const f64 d = keel::hypot(df.real(), df.imag());
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = 4.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("zherk", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zherk != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dsyr2k & zher2k
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 150u : (n <= 256) ? 15u : (n <= 512) ? 4u : 1u;
        Array<f64> A(n * n), B(n * n), C_k(n * n, 0.0), C_ob(n * n, 0.0);
        fill_rand_f64(A.data(), n * n, 161 + si);
        fill_rand_f64(B.data(), n * n, 162 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::syr2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, n, n, 1.0, A.data(), n, B.data(), n,
                                    0.0, C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dsyr2k) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dsyr2k(kCblasColMajor, kCblasLower, kCblasNoTrans, ni, ni, 1.0, A.data(), ni, B.data(),
                                    ni, 0.0, C_ob.data(), ni);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = j; i < n; ++i) {
                    const f64 d = keel::abs(C_k[i + j * n] - C_ob[i + j * n]);
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dsyr2k", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dsyr2k != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 60u : (n <= 256) ? 6u : (n <= 512) ? 2u : 1u;
        Array<c64> A(n * n), B(n * n), C_k(n * n, c64(0.0, 0.0)), C_ob(n * n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 171 + si);
        fill_cmat(B.data(), n, 172 + si);
        const c64 one(1.0, 0.0);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::her2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, n, n, one, A.data(), n, B.data(), n,
                                    0.0, C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_zher2k) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zher2k(kCblasColMajor, kCblasLower, kCblasNoTrans, ni, ni, &one, A.data(), ni, B.data(),
                                    ni, 0.0, C_ob.data(), ni);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = j; i < n; ++i) {
                    const c64 df = C_k[i + j * n] - C_ob[i + j * n];
                    const f64 d = keel::hypot(df.real(), df.imag());
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("zher2k", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zher2k != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dsymm & zhemm
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 150u : (n <= 256) ? 15u : (n <= 512) ? 4u : 1u;
        Array<f64> A(n * n), B(n * n), C_k(n * n, 0.0), C_ob(n * n, 0.0);
        fill_rand_f64(A.data(), n * n, 181 + si);
        fill_rand_f64(B.data(), n * n, 182 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::symm(MatrixSide::Left, MatrixUplo::Upper, n, n, 1.0, A.data(), n, B.data(), n, 0.0,
                                   C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dsymm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dsymm(kCblasColMajor, kCblasLeft, kCblasUpper, ni, ni, 1.0, A.data(), ni, B.data(), ni,
                                   0.0, C_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_f64(C_k.data(), C_ob.data(), n * n);
        }
        const f64 flops = 2.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dsymm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dsymm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 60u : (n <= 256) ? 6u : (n <= 512) ? 2u : 1u;
        Array<c64> A(n * n), B(n * n), C_k(n * n, c64(0.0, 0.0)), C_ob(n * n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 191 + si);
        fill_cmat(B.data(), n, 192 + si);
        const c64 one(1.0, 0.0);
        const c64 zero(0.0, 0.0);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::hemm(MatrixSide::Left, MatrixUplo::Lower, n, n, one, A.data(), n, B.data(), n, zero,
                                   C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_zhemm) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_zhemm(kCblasColMajor, kCblasLeft, kCblasLower, ni, ni, &one, A.data(), ni, B.data(), ni,
                                   &zero, C_ob.data(), ni);
                },
                reps);
            err = max_abs_diff_c64(C_k.data(), C_ob.data(), n * n);
        }
        const f64 flops = 8.0 * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("zhemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zhemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dgemmt
    for (usize si = 0; si < l3_count; ++si) {
        const usize n = l3_sizes[si];
        const u32 reps = (n <= 64) ? 200u : (n <= 256) ? 20u : (n <= 512) ? 6u : 2u;
        Array<f64> A(n * n), B(n * n), C_k(n * n, 0.0), C_ob(n * n, 0.0);
        fill_rand_f64(A.data(), n * n, 201 + si);
        fill_rand_f64(B.data(), n * n, 202 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::linalg::blas::gemmt(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, 1.0,
                                    A.data(), n, B.data(), n, 0.0, C_k.data(), n);
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.cblas_dgemmt) {
            const i32 ni = as<i32>(n);
            ot = measure_sec(
                [&]() {
                    ob.cblas_dgemmt(kCblasColMajor, kCblasUpper, kCblasNoTrans, kCblasNoTrans, ni, ni, 1.0, A.data(),
                                    ni, B.data(), ni, 0.0, C_ob.data(), ni);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    const f64 d = keel::abs(C_k[i + j * n] - C_ob[i + j * n]);
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("dgemmt", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dgemmt != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }
}

void run_lapack_bench(const OpenBlasApi& ob, bool quick) {
    // LU solve (nrhs=1)
    const usize lu_sizes[] = {8, 32, 64, 256, 512, 1024};
    const usize lu_count = quick ? 5 : 6;
    for (usize si = 0; si < lu_count; ++si) {
        const usize n = lu_sizes[si];
        const u32 reps = (n <= 32) ? 2000u : (n <= 64) ? 400u : (n <= 256) ? 30u : (n <= 512) ? 8u : 2u;
        Array<f64> A(n * n), A_ob(n * n), b(n), x_k(n), x_ob(n);
        Array<i32> ipiv(n);
        fill_diag_dom_f64(A.data(), n, 81 + si);
        fill_rand_f64(b.data(), n, 82 + si);

        const f64 kt = measure_sec(
            [&]() { keel::discard(keel::linalg::lapack::la_solve(n, n, 1, A.data(), n, b.data(), n, x_k.data(), n)); }, reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.dgesv) {
            const i32 ni = as<i32>(n);
            const i32 nrhs = 1;
            i32 info = 0;
            ot = measure_sec(
                [&]() {
                    mem_copy(A_ob.data(), A.data(), n * n * sizeof(f64));
                    mem_copy(x_ob.data(), b.data(), n * sizeof(f64));
                    ob.dgesv(&ni, &nrhs, A_ob.data(), &ni, ipiv.data(), x_ob.data(), &ni, &info);
                },
                reps);
            err = max_abs_diff_f64(x_k.data(), x_ob.data(), n);
        }
        const f64 flops = (2.0 / 3.0) * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("la_solve(LU)", n, kt * 1e3, flops / kt * 1e-9, ob.dgesv != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // Cholesky
    const usize chol_sizes[] = {64, 256, 512, 1024};
    const usize chol_count = quick ? 3 : 4;
    for (usize si = 0; si < chol_count; ++si) {
        const usize n = chol_sizes[si];
        const u32 reps = (n <= 64) ? 400u : (n <= 256) ? 30u : (n <= 512) ? 8u : 2u;
        Array<f64> A(n * n), R_k(n * n), R_ob(n * n);
        fill_spd_f64(A.data(), n, 91 + si);

        const f64 kt = measure_sec(
            [&]() {
                keel::discard(keel::linalg::cholesky_upper(
                    MatRef<f64>(A.as_ref(), n, n), MutMatRef<f64>(R_k.as_mut_ref(), n, n)
                ));
            },
            reps);
        f64 ot = 0.0;
        f64 err = 0.0;
        if (ob.dpotrf) {
            const i32 ni = as<i32>(n);
            i32 info = 0;
            ot = measure_sec(
                [&]() {
                    mem_copy(R_ob.data(), A.data(), n * n * sizeof(f64));
                    ob.dpotrf("U", &ni, R_ob.data(), &ni, &info, 1);
                },
                reps);
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    const f64 d = keel::abs(R_k[i + j * n] - R_ob[i + j * n]);
                    if (d > err) err = d;
                }
            }
        }
        const f64 flops = (1.0 / 3.0) * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("cholesky_upper", n, kt * 1e3, flops / kt * 1e-9, ob.dpotrf != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // Stage 5 in-place Cholesky (spotrf, dpotrf_L, zpotrf) & LU (sgetrf, dgetrf, zgetrf)
    for (usize si = 0; si < chol_count; ++si) {
        const usize n = chol_sizes[si];
        const i32 ni = as<i32>(n);
        const u32 reps = (n <= 64) ? 400u : (n <= 256) ? 30u : (n <= 512) ? 8u : 2u;
        const f64 dn = as<f64>(n);

        // spotrf(L)
        {
            Array<f32> A(n * n), Ak(n * n), Ao(n * n);
            Array<f64> Ad(n * n);
            fill_spd_f64(Ad.data(), n, 92 + si);
            for (usize i = 0; i < n * n; ++i) A[i] = as<f32>(Ad[i]);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f32));
                    keel::discard(keel::linalg::lapack::cholesky_factor(keel::linalg::MatrixUplo::Lower, n, Ak.data(), n));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.spotrf) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f32));
                        ob.spotrf("L", &ni, Ao.data(), &ni, &info, 1);
                    },
                    reps);
                for (usize j = 0; j < n; ++j)
                    for (usize i = j; i < n; ++i) {
                        const f64 d = keel::abs(as<f64>(Ak[i + j * n] - Ao[i + j * n]));
                        if (d > err) err = d;
                    }
            }
            const f64 flops = (1.0 / 3.0) * dn * dn * dn;
            print_row("spotrf(L)", n, kt * 1e3, flops / kt * 1e-9, ob.spotrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dpotrf(L)
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n);
            fill_spd_f64(A.data(), n, 93 + si);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::cholesky_factor(keel::linalg::MatrixUplo::Lower, n, Ak.data(), n));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dpotrf) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dpotrf("L", &ni, Ao.data(), &ni, &info, 1);
                    },
                    reps);
                for (usize j = 0; j < n; ++j)
                    for (usize i = j; i < n; ++i) {
                        const f64 d = keel::abs(Ak[i + j * n] - Ao[i + j * n]);
                        if (d > err) err = d;
                    }
            }
            const f64 flops = (1.0 / 3.0) * dn * dn * dn;
            print_row("dpotrf(L)", n, kt * 1e3, flops / kt * 1e-9, ob.dpotrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // zpotrf(U)
        {
            Array<c64> A(n * n), Ak(n * n), Ao(n * n);
            fill_hpd_c64(A.data(), n, 94 + si);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(c64));
                    keel::discard(keel::linalg::lapack::cholesky_factor(keel::linalg::MatrixUplo::Upper, n, Ak.data(), n));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.zpotrf) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(c64));
                        ob.zpotrf("U", &ni, Ao.data(), &ni, &info, 1);
                    },
                    reps);
                for (usize j = 0; j < n; ++j)
                    for (usize i = 0; i <= j; ++i) {
                        const f64 d = keel::abs(Ak[i + j * n] - Ao[i + j * n]);
                        if (d > err) err = d;
                    }
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("zpotrf(U)", n, kt * 1e3, flops / kt * 1e-9, ob.zpotrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // sgetrf
        {
            Array<f32> A(n * n), Ak(n * n), Ao(n * n);
            Array<f64> Ad(n * n);
            fill_diag_dom_f64(Ad.data(), n, 95 + si);
            for (usize i = 0; i < n * n; ++i) A[i] = as<f32>(Ad[i]);
            Array<i32> piv_k(n), piv_o(n);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f32));
                    keel::discard(keel::linalg::lapack::lu_factor(n, n, Ak.data(), n, piv_k.data()));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.sgetrf) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f32));
                        ob.sgetrf(&ni, &ni, Ao.data(), &ni, piv_o.data(), &info);
                    },
                    reps);
                err = as<f64>(max_abs_diff_f32(Ak.data(), Ao.data(), n * n));
            }
            const f64 flops = (2.0 / 3.0) * dn * dn * dn;
            print_row("sgetrf", n, kt * 1e3, flops / kt * 1e-9, ob.sgetrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dgetrf
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n);
            fill_diag_dom_f64(A.data(), n, 96 + si);
            Array<i32> piv_k(n), piv_o(n);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::lu_factor(n, n, Ak.data(), n, piv_k.data()));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgetrf) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dgetrf(&ni, &ni, Ao.data(), &ni, piv_o.data(), &info);
                    },
                    reps);
                err = max_abs_diff_f64(Ak.data(), Ao.data(), n * n);
            }
            const f64 flops = (2.0 / 3.0) * dn * dn * dn;
            print_row("dgetrf", n, kt * 1e3, flops / kt * 1e-9, ob.dgetrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // zgetrf
        {
            Array<c64> A(n * n), Ak(n * n), Ao(n * n);
            fill_diag_dom_c64(A.data(), n, 97 + si);
            Array<i32> piv_k(n), piv_o(n);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(c64));
                    keel::discard(keel::linalg::lapack::lu_factor(n, n, Ak.data(), n, piv_k.data()));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.zgetrf) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(c64));
                        ob.zgetrf(&ni, &ni, Ao.data(), &ni, piv_o.data(), &info);
                    },
                    reps);
                err = max_abs_diff_c64(Ak.data(), Ao.data(), n * n);
            }
            const f64 flops = (8.0 / 3.0) * dn * dn * dn;
            print_row("zgetrf", n, kt * 1e3, flops / kt * 1e-9, ob.zgetrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }
    }

    // Stage 5: dgetri, dpotri, dtrtri, dsytrf, zhetrf, dgtsv, dptsv, dgbtrf, dpbtrf (n=256/1024 or 4096)
    {
        const usize n = quick ? 256 : 1024;
        const i32 ni = as<i32>(n);
        const u32 reps = quick ? 20u : 2u;
        const f64 dn = as<f64>(n);

        // dgetri
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n);
            fill_diag_dom_f64(A.data(), n, 110);
            Array<i32> piv_k(n), piv_o(n);
            keel::discard(keel::linalg::lapack::lu_factor(n, n, A.data(), n, piv_k.data()));
            for (usize i = 0; i < n; ++i) piv_o[i] = piv_k[i] + 1;
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::lu_inv(n, Ak.data(), n, piv_k.data()));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgetri) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dgetri(&ni, Ao.data(), &ni, piv_o.data(), &wopt, &q_lw, &info);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dgetri(&ni, Ao.data(), &ni, piv_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                err = max_abs_diff_f64(Ak.data(), Ao.data(), n * n);
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("dgetri", n, kt * 1e3, flops / kt * 1e-9, ob.dgetri != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dpotri(U)
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n);
            fill_spd_f64(A.data(), n, 111);
            keel::discard(keel::linalg::lapack::cholesky_factor(keel::linalg::MatrixUplo::Upper, n, A.data(), n));
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::cholesky_inv(keel::linalg::MatrixUplo::Upper, n, Ak.data(), n));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dpotri) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dpotri("U", &ni, Ao.data(), &ni, &info, 1);
                    },
                    reps);
                for (usize j = 0; j < n; ++j)
                    for (usize i = 0; i <= j; ++i) {
                        const f64 d = keel::abs(Ak[i + j * n] - Ao[i + j * n]);
                        if (d > err) err = d;
                    }
            }
            const f64 flops = (2.0 / 3.0) * dn * dn * dn;
            print_row("dpotri(U)", n, kt * 1e3, flops / kt * 1e-9, ob.dpotri != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dtrtri(U, N)
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n);
            fill_spd_f64(A.data(), n, 112);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::tri_inv(keel::linalg::MatrixUplo::Upper, keel::linalg::MatrixDiag::NonUnit, n,
                                                Ak.data(), n));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dtrtri) {
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dtrtri("U", "N", &ni, Ao.data(), &ni, &info, 1, 1);
                    },
                    reps);
                for (usize j = 0; j < n; ++j)
                    for (usize i = 0; i <= j; ++i) {
                        const f64 d = keel::abs(Ak[i + j * n] - Ao[i + j * n]);
                        if (d > err) err = d;
                    }
            }
            const f64 flops = (1.0 / 3.0) * dn * dn * dn;
            print_row("dtrtri(U)", n, kt * 1e3, flops / kt * 1e-9, ob.dtrtri != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dsytrf(L)
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n);
            fill_spd_f64(A.data(), n, 113);
            for (usize i = 0; i < n; ++i) A[i + i * n] = (i % 2 == 0) ? 4.0 : -4.0;
            Array<i32> piv_k(n), piv_o(n);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::ldl_bunch_kaufman(keel::linalg::MatrixUplo::Lower, n, Ak.data(), n,
                                                          piv_k.data()));
                },
                reps);
            f64 ot = 0.0;
            if (ob.dsytrf) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dsytrf("L", &ni, Ao.data(), &ni, piv_o.data(), &wopt, &q_lw, &info, 1);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dsytrf("L", &ni, Ao.data(), &ni, piv_o.data(), work.data(), &lw, &info, 1);
                    },
                    reps);
            }
            const f64 flops = (1.0 / 3.0) * dn * dn * dn;
            print_row("dsytrf(L)", n, kt * 1e3, flops / kt * 1e-9, ob.dsytrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, 0.0);
        }

        // zhetrf(U)
        {
            Array<c64> A(n * n), Ak(n * n), Ao(n * n);
            fill_hpd_c64(A.data(), n, 114);
            for (usize i = 0; i < n; ++i) A[i + i * n] = c64((i % 2 == 0) ? 5.0 : -5.0, 0.0);
            Array<i32> piv_k(n), piv_o(n);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(c64));
                    keel::discard(keel::linalg::lapack::ldl_bunch_kaufman(keel::linalg::MatrixUplo::Upper, n, Ak.data(), n,
                                                          piv_k.data()));
                },
                reps);
            f64 ot = 0.0;
            if (ob.zhetrf) {
                i32 info = 0, q_lw = -1;
                c64 wopt(0.0, 0.0);
                ob.zhetrf("U", &ni, Ao.data(), &ni, piv_o.data(), &wopt, &q_lw, &info, 1);
                Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(c64));
                        ob.zhetrf("U", &ni, Ao.data(), &ni, piv_o.data(), work.data(), &lw, &info, 1);
                    },
                    reps);
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("zhetrf(U)", n, kt * 1e3, flops / kt * 1e-9, ob.zhetrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, 0.0);
        }

        // dgtsv & dptsv (N=4096)
        {
            const usize nt = 4096;
            const i32 nti = as<i32>(nt), nrhs1 = 1;
            Array<f64> dl(nt - 1, 0.25), d(nt, 4.0), du(nt - 1, -0.2), B(nt);
            Array<f64> dlw(nt - 1), dw(nt), duw(nt - 1), Xk(nt), Xo(nt);
            fill_rand_f64(B.data(), nt, 115);
            const f64 kt_g = measure_sec(
                [&]() {
                    mem_copy(dlw.data(), dl.data(), (nt - 1) * sizeof(f64));
                    mem_copy(dw.data(), d.data(), nt * sizeof(f64));
                    mem_copy(duw.data(), du.data(), (nt - 1) * sizeof(f64));
                    mem_copy(Xk.data(), B.data(), nt * sizeof(f64));
                    keel::discard(keel::linalg::lapack::tridiag_solve(nt, 1, dlw.data(), dw.data(), duw.data(), Xk.data(), nt));
                },
                300u);
            f64 ot_g = 0.0, err_g = 0.0;
            if (ob.dgtsv) {
                i32 info = 0;
                ot_g = measure_sec(
                    [&]() {
                        mem_copy(dlw.data(), dl.data(), (nt - 1) * sizeof(f64));
                        mem_copy(dw.data(), d.data(), nt * sizeof(f64));
                        mem_copy(duw.data(), du.data(), (nt - 1) * sizeof(f64));
                        mem_copy(Xo.data(), B.data(), nt * sizeof(f64));
                        ob.dgtsv(&nti, &nrhs1, dlw.data(), dw.data(), duw.data(), Xo.data(), &nti, &info);
                    },
                    300u);
                err_g = max_abs_diff_f64(Xk.data(), Xo.data(), nt);
            }
            print_row("dgtsv", nt, kt_g * 1e3, (9.0 * as<f64>(nt)) / kt_g * 1e-9, ob.dgtsv != nullptr, ot_g * 1e3,
                      (ot_g > 0.0) ? (9.0 * as<f64>(nt)) / ot_g * 1e-9 : 0.0, err_g);

            const f64 kt_p = measure_sec(
                [&]() {
                    mem_copy(dw.data(), d.data(), nt * sizeof(f64));
                    mem_copy(dlw.data(), dl.data(), (nt - 1) * sizeof(f64));
                    mem_copy(Xk.data(), B.data(), nt * sizeof(f64));
                    keel::discard(keel::linalg::lapack::spd_tridiag_solve(nt, 1, dw.data(), dlw.data(), Xk.data(), nt));
                },
                300u);
            f64 ot_p = 0.0, err_p = 0.0;
            if (ob.dptsv) {
                i32 info = 0;
                ot_p = measure_sec(
                    [&]() {
                        mem_copy(dw.data(), d.data(), nt * sizeof(f64));
                        mem_copy(dlw.data(), dl.data(), (nt - 1) * sizeof(f64));
                        mem_copy(Xo.data(), B.data(), nt * sizeof(f64));
                        ob.dptsv(&nti, &nrhs1, dw.data(), dlw.data(), Xo.data(), &nti, &info);
                    },
                    300u);
                err_p = max_abs_diff_f64(Xk.data(), Xo.data(), nt);
            }
            print_row("dptsv", nt, kt_p * 1e3, (8.0 * as<f64>(nt)) / kt_p * 1e-9, ob.dptsv != nullptr, ot_p * 1e3,
                      (ot_p > 0.0) ? (8.0 * as<f64>(nt)) / ot_p * 1e-9 : 0.0, err_p);
        }

        // dgbtrf(kl=8, ku=8, n) & dpbtrf(kd=8, n)
        {
            const usize kl = 8, ku = 8, ldab_g = 2 * kl + ku + 1;
            Array<f64> AB(ldab_g * n, 0.1), ABk(ldab_g * n), ABo(ldab_g * n);
            for (usize j = 0; j < n; ++j) AB[kl + ku + j * ldab_g] = 20.0;
            Array<i32> piv_k(n), piv_o(n);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(ABk.data(), AB.data(), ldab_g * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::band_lu_factor(n, n, kl, ku, ABk.data(), ldab_g, piv_k.data()));
                },
                200u);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgbtrf) {
                const i32 kli = as<i32>(kl), kui = as<i32>(ku), ldabi = as<i32>(ldab_g);
                i32 info = 0;
                ot = measure_sec(
                    [&]() {
                        mem_copy(ABo.data(), AB.data(), ldab_g * n * sizeof(f64));
                        ob.dgbtrf(&ni, &ni, &kli, &kui, ABo.data(), &ldabi, piv_o.data(), &info);
                    },
                    200u);
                err = max_abs_diff_f64(ABk.data(), ABo.data(), ldab_g * n);
            }
            const f64 flops = 2.0 * dn * as<f64>(kl * (kl + ku));
            print_row("dgbtrf(bw=8)", n, kt * 1e3, flops / kt * 1e-9, ob.dgbtrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);

            const usize kd = 8, ldab_p = kd + 1;
            Array<f64> PB(ldab_p * n, 0.1), PBk(ldab_p * n), PBo(ldab_p * n);
            for (usize j = 0; j < n; ++j) PB[0 + j * ldab_p] = 20.0;
            const f64 kt_p = measure_sec(
                [&]() {
                    mem_copy(PBk.data(), PB.data(), ldab_p * n * sizeof(f64));
                    keel::discard(keel::linalg::lapack::band_cholesky_factor(keel::linalg::MatrixUplo::Lower, n, kd, PBk.data(),
                                                             ldab_p));
                },
                200u);
            f64 ot_p = 0.0, err_p = 0.0;
            if (ob.dpbtrf) {
                const i32 kdi = as<i32>(kd), ldabi = as<i32>(ldab_p);
                i32 info = 0;
                ot_p = measure_sec(
                    [&]() {
                        mem_copy(PBo.data(), PB.data(), ldab_p * n * sizeof(f64));
                        ob.dpbtrf("L", &ni, &kdi, PBo.data(), &ldabi, &info, 1);
                    },
                    200u);
                err_p = max_abs_diff_f64(PBk.data(), PBo.data(), ldab_p * n);
            }
            const f64 flops_p = dn * as<f64>(kd * kd);
            print_row("dpbtrf(kd=8)", n, kt_p * 1e3, flops_p / kt_p * 1e-9, ob.dpbtrf != nullptr, ot_p * 1e3,
                      (ot_p > 0.0) ? flops_p / ot_p * 1e-9 : 0.0, err_p);
        }
    }

    // QR, eig_sym, SVD
    const usize decomp_sizes[] = {64, 128, 256};
    const usize decomp_count = quick ? 2 : 3;
    for (usize si = 0; si < decomp_count; ++si) {
        const usize n = decomp_sizes[si];
        const u32 reps = (n <= 64) ? 30u : (n <= 128) ? 8u : 2u;
        Array<f64> A(n * n), Q_k(n * n), R_k(n * n), Q_ob(n * n), tau(n);
        fill_spd_f64(A.data(), n, 101 + si);

        // QR
        const f64 kt_qr = measure_sec(
            [&]() {
                keel::discard(keel::linalg::qr_householder(
                    MatRef<f64>(A.as_ref(), n, n),
                    MutMatRef<f64>(Q_k.as_mut_ref(), n, n),
                    MutMatRef<f64>(R_k.as_mut_ref(), n, n)
                ));
            },
            reps);
        f64 ot_qr = 0.0;
        f64 err_qr = 0.0;
        if (ob.dgeqrf && ob.dorgqr) {
            const i32 ni = as<i32>(n);
            const i32 q_lwork = -1;
            f64 work_opt = 0.0;
            i32 info = 0;
            ob.dgeqrf(&ni, &ni, Q_ob.data(), &ni, tau.data(), &work_opt, &q_lwork, &info);
            usize lw = as<usize>(work_opt);
            ob.dorgqr(&ni, &ni, &ni, Q_ob.data(), &ni, tau.data(), &work_opt, &q_lwork, &info);
            if (as<usize>(work_opt) > lw) lw = as<usize>(work_opt);
            Array<f64> work(lw > 0 ? lw : 1);
            const i32 lwork = as<i32>(work.size());

            ot_qr = measure_sec(
                [&]() {
                    mem_copy(Q_ob.data(), A.data(), n * n * sizeof(f64));
                    ob.dgeqrf(&ni, &ni, Q_ob.data(), &ni, tau.data(), work.data(), &lwork, &info);
                    ob.dorgqr(&ni, &ni, &ni, Q_ob.data(), &ni, tau.data(), work.data(), &lwork, &info);
                },
                reps);
            // Compare |R_ii| on diagonal against upper triangular R from dgeqrf
            Array<f64> A_tmp(n * n);
            mem_copy(A_tmp.data(), A.data(), n * n * sizeof(f64));
            ob.dgeqrf(&ni, &ni, A_tmp.data(), &ni, tau.data(), work.data(), &lwork, &info);
            for (usize i = 0; i < n; ++i) {
                const f64 d = keel::abs(keel::abs(R_k[i + i * n]) - keel::abs(A_tmp[i + i * n]));
                if (d > err_qr) err_qr = d;
            }
        }
        const f64 qr_flops = (8.0 / 3.0) * as<f64>(n) * as<f64>(n) * as<f64>(n);
        print_row("qr_householder", n, kt_qr * 1e3, qr_flops / kt_qr * 1e-9,
                  ob.dgeqrf != nullptr && ob.dorgqr != nullptr, ot_qr * 1e3,
                  (ot_qr > 0.0) ? qr_flops / ot_qr * 1e-9 : 0.0, err_qr);

        // eig_sym
        Array<f64> V_k(n * n), D_k(n), A_eig(n * n), D_ob(n);
        const f64 kt_eig = measure_sec(
            [&]() {
                keel::discard(keel::linalg::eig_sym(
                    MatRef<f64>(A.as_ref(), n, n), MutMatRef<f64>(V_k.as_mut_ref(), n, n), D_k.as_mut_ref()
                ));
            },
            reps);
        f64 ot_eig = 0.0;
        f64 err_eig = 0.0;
        if (ob.dsyevd) {
            const i32 ni = as<i32>(n);
            const i32 q_lwork = -1;
            f64 work_opt = 0.0;
            i32 iwork_opt = 0;
            i32 info = 0;
            ob.dsyevd("V", "U", &ni, A_eig.data(), &ni, D_ob.data(), &work_opt, &q_lwork, &iwork_opt, &q_lwork,
                      &info, 1, 1);
            Array<f64> work(as<usize>(work_opt) > 0 ? as<usize>(work_opt) : 1);
            Array<i32> iwork(iwork_opt > 0 ? as<usize>(iwork_opt) : 1);
            const i32 lw = as<i32>(work.size());
            const i32 liw = as<i32>(iwork.size());

            ot_eig = measure_sec(
                [&]() {
                    mem_copy(A_eig.data(), A.data(), n * n * sizeof(f64));
                    ob.dsyevd("V", "U", &ni, A_eig.data(), &ni, D_ob.data(), work.data(), &lw, iwork.data(), &liw,
                              &info, 1, 1);
                },
                reps);
            err_eig = max_abs_diff_f64(D_k.data(), D_ob.data(), n);
        }
        print_row("eig_sym", n, kt_eig * 1e3, 0.0, ob.dsyevd != nullptr, ot_eig * 1e3, 0.0, err_eig);

        // svd_full
        Array<f64> U_k(n * n), S_k(n), Vt_k(n * n), A_svd(n * n), U_ob(n * n), S_ob(n), Vt_ob(n * n);
        const f64 kt_svd = measure_sec(
            [&]() {
                keel::discard(keel::linalg::svd_full(
                    MatRef<f64>(A.as_ref(), n, n),
                    MutMatRef<f64>(U_k.as_mut_ref(), n, n),
                    S_k.as_mut_ref(),
                    MutMatRef<f64>(Vt_k.as_mut_ref(), n, n)
                ));
            },
            reps);
        f64 ot_svd = 0.0;
        f64 err_svd = 0.0;
        if (ob.dgesdd) {
            const i32 ni = as<i32>(n);
            const i32 q_lwork = -1;
            f64 work_opt = 0.0;
            i32 info = 0;
            Array<i32> iwork(8 * n);
            ob.dgesdd("A", &ni, &ni, A_svd.data(), &ni, S_ob.data(), U_ob.data(), &ni, Vt_ob.data(), &ni, &work_opt,
                      &q_lwork, iwork.data(), &info, 1);
            Array<f64> work(as<usize>(work_opt) > 0 ? as<usize>(work_opt) : 1);
            const i32 lw = as<i32>(work.size());

            ot_svd = measure_sec(
                [&]() {
                    mem_copy(A_svd.data(), A.data(), n * n * sizeof(f64));
                    ob.dgesdd("A", &ni, &ni, A_svd.data(), &ni, S_ob.data(), U_ob.data(), &ni, Vt_ob.data(), &ni,
                              work.data(), &lw, iwork.data(), &info, 1);
                },
                reps);
            err_svd = max_abs_diff_f64(S_k.data(), S_ob.data(), n);
        }
        print_row("svd_full", n, kt_svd * 1e3, 0.0, ob.dgesdd != nullptr, ot_svd * 1e3, 0.0, err_svd);
    }

    // Stage 6: sgeqrf / dgeqrf / zgeqrf across {64, 256, 512, 1024} + dorgqr/zungqr/dormqr/gelqf/geqp3/gels/gelsy
    const usize qr_sizes[] = {64, 256, 512, 1024};
    const usize qr_count = quick ? 3 : 4;
    for (usize si = 0; si < qr_count; ++si) {
        const usize n = qr_sizes[si];
        const u32 reps = (n <= 64) ? 200u : (n <= 256) ? 20u : (n <= 512) ? 6u : 2u;
        const i32 ni = as<i32>(n);
        const f64 dn = as<f64>(n);

        // sgeqrf
        {
            Array<f32> A(n * n), Ak(n * n), Ao(n * n), tau_k(n), tau_o(n);
            Array<f64> Ad(n * n);
            fill_rand_f64(Ad.data(), n * n, 120 + si);
            for (usize i = 0; i < n * n; ++i) A[i] = as<f32>(Ad[i]);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f32));
                    keel::linalg::lapack::qr_factor(n, n, Ak.data(), n, tau_k.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.sgeqrf) {
                i32 info = 0, q_lw = -1;
                f32 wopt = 0.0f;
                ob.sgeqrf(&ni, &ni, Ao.data(), &ni, tau_o.data(), &wopt, &q_lw, &info);
                Array<f32> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f32));
                        ob.sgeqrf(&ni, &ni, Ao.data(), &ni, tau_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                for (usize i = 0; i < n; ++i) {
                    const f64 d = keel::abs(as<f64>(Ak[i + i * n] - Ao[i + i * n]));
                    if (d > err) err = d;
                }
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("sgeqrf", n, kt * 1e3, flops / kt * 1e-9, ob.sgeqrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dgeqrf
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n), tau_k(n), tau_o(n);
            fill_rand_f64(A.data(), n * n, 121 + si);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::linalg::lapack::qr_factor(n, n, Ak.data(), n, tau_k.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgeqrf) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dgeqrf(&ni, &ni, Ao.data(), &ni, tau_o.data(), &wopt, &q_lw, &info);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dgeqrf(&ni, &ni, Ao.data(), &ni, tau_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                err = max_abs_diff_f64(Ak.data(), Ao.data(), n * n);
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("dgeqrf", n, kt * 1e3, flops / kt * 1e-9, ob.dgeqrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // zgeqrf
        {
            Array<c64> A(n * n), Ak(n * n), Ao(n * n), tau_k(n), tau_o(n);
            fill_cmat(A.data(), n, 122 + si);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(c64));
                    keel::linalg::lapack::qr_factor(n, n, Ak.data(), n, tau_k.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.zgeqrf) {
                i32 info = 0, q_lw = -1;
                c64 wopt(0.0, 0.0);
                ob.zgeqrf(&ni, &ni, Ao.data(), &ni, tau_o.data(), &wopt, &q_lw, &info);
                Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(c64));
                        ob.zgeqrf(&ni, &ni, Ao.data(), &ni, tau_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                err = max_abs_diff_c64(Ak.data(), Ao.data(), n * n);
            }
            const f64 flops = (16.0 / 3.0) * dn * dn * dn;
            print_row("zgeqrf", n, kt * 1e3, flops / kt * 1e-9, ob.zgeqrf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }
    }

    // Stage 6 single-size benchmarks (N = 1024, or 256 in quick mode)
    {
        const usize n = quick ? 256 : 1024;
        const i32 ni = as<i32>(n);
        const u32 reps = quick ? 10u : 2u;
        const f64 dn = as<f64>(n);

        // dorgqr
        {
            Array<f64> A(n * n), Qk(n * n), Qo(n * n), tau(n);
            fill_rand_f64(A.data(), n * n, 130);
            keel::linalg::lapack::qr_factor(n, n, A.data(), n, tau.data());
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Qk.data(), A.data(), n * n * sizeof(f64));
                    keel::linalg::lapack::qr_generate(n, n, n, Qk.data(), n, tau.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dorgqr) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dorgqr(&ni, &ni, &ni, Qo.data(), &ni, tau.data(), &wopt, &q_lw, &info);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Qo.data(), A.data(), n * n * sizeof(f64));
                        ob.dorgqr(&ni, &ni, &ni, Qo.data(), &ni, tau.data(), work.data(), &lw, &info);
                    },
                    reps);
                err = max_abs_diff_f64(Qk.data(), Qo.data(), n * n);
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("dorgqr", n, kt * 1e3, flops / kt * 1e-9, ob.dorgqr != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // zungqr
        {
            Array<c64> A(n * n), Qk(n * n), Qo(n * n), tau(n);
            fill_cmat(A.data(), n, 131);
            keel::linalg::lapack::qr_factor(n, n, A.data(), n, tau.data());
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Qk.data(), A.data(), n * n * sizeof(c64));
                    keel::linalg::lapack::qr_generate(n, n, n, Qk.data(), n, tau.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.zungqr) {
                i32 info = 0, q_lw = -1;
                c64 wopt(0.0, 0.0);
                ob.zungqr(&ni, &ni, &ni, Qo.data(), &ni, tau.data(), &wopt, &q_lw, &info);
                Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Qo.data(), A.data(), n * n * sizeof(c64));
                        ob.zungqr(&ni, &ni, &ni, Qo.data(), &ni, tau.data(), work.data(), &lw, &info);
                    },
                    reps);
                err = max_abs_diff_c64(Qk.data(), Qo.data(), n * n);
            }
            const f64 flops = (16.0 / 3.0) * dn * dn * dn;
            print_row("zungqr", n, kt * 1e3, flops / kt * 1e-9, ob.zungqr != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dormqr(L, T)
        {
            Array<f64> A(n * n), C0(n * n), Ck(n * n), Co(n * n), tau(n);
            fill_rand_f64(A.data(), n * n, 132);
            fill_rand_f64(C0.data(), n * n, 133);
            keel::linalg::lapack::qr_factor(n, n, A.data(), n, tau.data());
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ck.data(), C0.data(), n * n * sizeof(f64));
                    keel::linalg::lapack::qr_multiply(MatrixSide::Left, MatrixTranspose::Trans, n, n, n, A.data(), n,
                                              tau.data(), Ck.data(), n);
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dormqr) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dormqr("L", "T", &ni, &ni, &ni, A.data(), &ni, tau.data(), Co.data(), &ni, &wopt, &q_lw, &info, 1, 1);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Co.data(), C0.data(), n * n * sizeof(f64));
                        ob.dormqr("L", "T", &ni, &ni, &ni, A.data(), &ni, tau.data(), Co.data(), &ni, work.data(), &lw,
                                  &info, 1, 1);
                    },
                    reps);
                err = max_abs_diff_f64(Ck.data(), Co.data(), n * n);
            }
            const f64 flops = 2.0 * dn * dn * dn;
            print_row("dormqr(L,T)", n, kt * 1e3, flops / kt * 1e-9, ob.dormqr != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dgelqf & zgelqf
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n), tau_k(n), tau_o(n);
            fill_rand_f64(A.data(), n * n, 134);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::linalg::lapack::lq_factor(n, n, Ak.data(), n, tau_k.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgelqf) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dgelqf(&ni, &ni, Ao.data(), &ni, tau_o.data(), &wopt, &q_lw, &info);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        ob.dgelqf(&ni, &ni, Ao.data(), &ni, tau_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                err = max_abs_diff_f64(Ak.data(), Ao.data(), n * n);
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("dgelqf", n, kt * 1e3, flops / kt * 1e-9, ob.dgelqf != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);

            Array<c64> Z(n * n), Zk(n * n), Zo(n * n), ztau_k(n), ztau_o(n);
            fill_cmat(Z.data(), n, 135);
            const f64 kt_z = measure_sec(
                [&]() {
                    mem_copy(Zk.data(), Z.data(), n * n * sizeof(c64));
                    keel::linalg::lapack::lq_factor(n, n, Zk.data(), n, ztau_k.data());
                },
                reps);
            f64 ot_z = 0.0, err_z = 0.0;
            if (ob.zgelqf) {
                i32 info = 0, q_lw = -1;
                c64 wopt(0.0, 0.0);
                ob.zgelqf(&ni, &ni, Zo.data(), &ni, ztau_o.data(), &wopt, &q_lw, &info);
                Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot_z = measure_sec(
                    [&]() {
                        mem_copy(Zo.data(), Z.data(), n * n * sizeof(c64));
                        ob.zgelqf(&ni, &ni, Zo.data(), &ni, ztau_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                err_z = max_abs_diff_c64(Zk.data(), Zo.data(), n * n);
            }
            const f64 zflops = (16.0 / 3.0) * dn * dn * dn;
            print_row("zgelqf", n, kt_z * 1e3, zflops / kt_z * 1e-9, ob.zgelqf != nullptr, ot_z * 1e3,
                      (ot_z > 0.0) ? zflops / ot_z * 1e-9 : 0.0, err_z);
        }

        // dgeqp3 & zgeqp3 (zero jpvt on EVERY repetition!)
        {
            Array<f64> A(n * n), Ak(n * n), Ao(n * n), tau_k(n), tau_o(n);
            Array<usize> perm(n);
            Array<i32> jpvt(n, 0);
            fill_rand_f64(A.data(), n * n, 136);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                    keel::linalg::lapack::qr_pivoted_factor(n, n, Ak.data(), n, perm.data(), tau_k.data());
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgeqp3) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dgeqp3(&ni, &ni, Ao.data(), &ni, jpvt.data(), tau_o.data(), &wopt, &q_lw, &info);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                        for (usize i = 0; i < n; ++i) jpvt[i] = 0;
                        ob.dgeqp3(&ni, &ni, Ao.data(), &ni, jpvt.data(), tau_o.data(), work.data(), &lw, &info);
                    },
                    reps);
                for (usize i = 0; i < n; ++i) {
                    const f64 d = keel::abs(Ak[i + i * n] - Ao[i + i * n]);
                    if (d > err) err = d;
                }
            }
            const f64 flops = (4.0 / 3.0) * dn * dn * dn;
            print_row("dgeqp3", n, kt * 1e3, flops / kt * 1e-9, ob.dgeqp3 != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);

            Array<c64> Z(n * n), Zk(n * n), Zo(n * n), ztau_k(n), ztau_o(n);
            fill_cmat(Z.data(), n, 137);
            const f64 kt_z = measure_sec(
                [&]() {
                    mem_copy(Zk.data(), Z.data(), n * n * sizeof(c64));
                    keel::linalg::lapack::qr_pivoted_factor(n, n, Zk.data(), n, perm.data(), ztau_k.data());
                },
                reps);
            f64 ot_z = 0.0, err_z = 0.0;
            if (ob.zgeqp3) {
                i32 info = 0, q_lw = -1;
                c64 wopt(0.0, 0.0);
                Array<f64> rwork(2 * n);
                ob.zgeqp3(&ni, &ni, Zo.data(), &ni, jpvt.data(), ztau_o.data(), &wopt, &q_lw, rwork.data(), &info);
                Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                const i32 lw = as<i32>(work.size());
                ot_z = measure_sec(
                    [&]() {
                        mem_copy(Zo.data(), Z.data(), n * n * sizeof(c64));
                        for (usize i = 0; i < n; ++i) jpvt[i] = 0;
                        ob.zgeqp3(&ni, &ni, Zo.data(), &ni, jpvt.data(), ztau_o.data(), work.data(), &lw, rwork.data(),
                                  &info);
                    },
                    reps);
                for (usize i = 0; i < n; ++i) {
                    const f64 d = keel::abs(Zk[i + i * n] - Zo[i + i * n]);
                    if (d > err_z) err_z = d;
                }
            }
            const f64 zflops = (16.0 / 3.0) * dn * dn * dn;
            print_row("zgeqp3", n, kt_z * 1e3, zflops / kt_z * 1e-9, ob.zgeqp3 != nullptr, ot_z * 1e3,
                      (ot_z > 0.0) ? zflops / ot_z * 1e-9 : 0.0, err_z);
        }

        // dgels(1024x512, nrhs=8) & zgels(512x256, nrhs=4) & dgelsy(512, nrhs=4)
        {
            const usize mg = n, ng = n / 2, nr = 8;
            const i32 mgi = as<i32>(mg), ngi = as<i32>(ng), nri = as<i32>(nr);
            Array<f64> A(mg * ng), Ak(mg * ng), Ao(mg * ng), B(mg * nr), Bk(mg * nr), Bo(mg * nr);
            fill_rand_f64(A.data(), mg * ng, 138);
            fill_rand_f64(B.data(), mg * nr, 139);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), A.size() * sizeof(f64));
                    mem_copy(Bk.data(), B.data(), B.size() * sizeof(f64));
                    keel::discard(keel::linalg::lapack::lstsq(MatrixTranspose::NoTrans, mg, ng, nr, Ak.data(), mg, Bk.data(), mg));
                },
                reps);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgels) {
                i32 info = 0, q_lw = -1;
                f64 wopt = 0.0;
                ob.dgels("N", &mgi, &ngi, &nri, Ao.data(), &mgi, Bo.data(), &mgi, &wopt, &q_lw, &info, 1);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : mg * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), A.size() * sizeof(f64));
                        mem_copy(Bo.data(), B.data(), B.size() * sizeof(f64));
                        ob.dgels("N", &mgi, &ngi, &nri, Ao.data(), &mgi, Bo.data(), &mgi, work.data(), &lw, &info, 1);
                    },
                    reps);
                for (usize j = 0; j < nr; ++j)
                    for (usize i = 0; i < ng; ++i) {
                        const f64 d = keel::abs(Bk[i + j * mg] - Bo[i + j * mg]);
                        if (d > err) err = d;
                    }
            }
            const f64 flops = 2.0 * as<f64>(ng) * as<f64>(ng) * (as<f64>(mg) - as<f64>(ng) / 3.0);
            print_row("dgels", ng, kt * 1e3, flops / kt * 1e-9, ob.dgels != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        {
            const usize mz = quick ? 256 : 512, nz = mz / 2, nr = 4;
            const i32 mzi = as<i32>(mz), nzi = as<i32>(nz), nri = as<i32>(nr);
            Array<c64> A(mz * nz), Ak(mz * nz), Ao(mz * nz), B(mz * nr), Bk(mz * nr), Bo(mz * nr);
            fill_cmat(A.data(), mz * nz / mz, 140);
            Array<f64> rnd_re(mz * nz), rnd_im(mz * nz);
            fill_rand_f64(rnd_re.data(), mz * nz, 140);
            fill_rand_f64(rnd_im.data(), mz * nz, 141);
            for (usize i = 0; i < mz * nz; ++i) {
                A[i] = c64(rnd_re[i], rnd_im[i]);
            }
            for (usize i = 0; i < mz * nr; ++i) B[i] = c64(as<f64>(i % 29) * 0.03, as<f64>(i % 19) * -0.02);
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), A.size() * sizeof(c64));
                    mem_copy(Bk.data(), B.data(), B.size() * sizeof(c64));
                    keel::discard(keel::linalg::lapack::lstsq(MatrixTranspose::NoTrans, mz, nz, nr, Ak.data(), mz, Bk.data(), mz));
                },
                reps * 2u);
            f64 ot = 0.0, err = 0.0;
            if (ob.zgels) {
                i32 info = 0, q_lw = -1;
                c64 wopt(0.0, 0.0);
                ob.zgels("N", &mzi, &nzi, &nri, Ao.data(), &mzi, Bo.data(), &mzi, &wopt, &q_lw, &info, 1);
                Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : mz * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), A.size() * sizeof(c64));
                        mem_copy(Bo.data(), B.data(), B.size() * sizeof(c64));
                        ob.zgels("N", &mzi, &nzi, &nri, Ao.data(), &mzi, Bo.data(), &mzi, work.data(), &lw, &info, 1);
                    },
                    reps * 2u);
                for (usize j = 0; j < nr; ++j)
                    for (usize i = 0; i < nz; ++i) {
                        const f64 d = keel::abs(Bk[i + j * mz] - Bo[i + j * mz]);
                        if (d > err) err = d;
                    }
            }
            const f64 flops = 8.0 * as<f64>(nz) * as<f64>(nz) * (as<f64>(mz) - as<f64>(nz) / 3.0);
            print_row("zgels", nz, kt * 1e3, flops / kt * 1e-9, ob.zgels != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }

        // dgelsy(512, nrhs=4) - zero jpvt every rep!
        {
            const usize ny = quick ? 256 : 512, nr = 4;
            const i32 nyi = as<i32>(ny), nri = as<i32>(nr);
            Array<f64> A(ny * ny), Ak(ny * ny), Ao(ny * ny), B(ny * nr), Bk(ny * nr), Bo(ny * nr);
            Array<i32> jpvt(ny, 0);
            fill_rand_f64(A.data(), ny * ny, 141);
            fill_rand_f64(B.data(), ny * nr, 142);
            const f64 rcond = 1e-12;
            const f64 kt = measure_sec(
                [&]() {
                    mem_copy(Ak.data(), A.data(), A.size() * sizeof(f64));
                    mem_copy(Bk.data(), B.data(), B.size() * sizeof(f64));
                    usize rnk = 0;
                    keel::discard(keel::linalg::lapack::lstsq_pivoted(ny, ny, nr, Ak.data(), ny, Bk.data(), ny, rcond, &rnk));
                },
                reps * 2u);
            f64 ot = 0.0, err = 0.0;
            if (ob.dgelsy) {
                i32 info = 0, q_lw = -1, rnk_o = 0;
                f64 wopt = 0.0;
                ob.dgelsy(&nyi, &nyi, &nri, Ao.data(), &nyi, Bo.data(), &nyi, jpvt.data(), &rcond, &rnk_o, &wopt,
                          &q_lw, &info);
                Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : ny * 64);
                const i32 lw = as<i32>(work.size());
                ot = measure_sec(
                    [&]() {
                        mem_copy(Ao.data(), A.data(), A.size() * sizeof(f64));
                        mem_copy(Bo.data(), B.data(), B.size() * sizeof(f64));
                        for (usize i = 0; i < ny; ++i) jpvt[i] = 0;
                        ob.dgelsy(&nyi, &nyi, &nri, Ao.data(), &nyi, Bo.data(), &nyi, jpvt.data(), &rcond, &rnk_o,
                                  work.data(), &lw, &info);
                    },
                    reps * 2u);
                err = max_abs_diff_f64(Bk.data(), Bo.data(), ny * nr);
            }
            const f64 flops = (4.0 / 3.0) * as<f64>(ny) * as<f64>(ny) * as<f64>(ny);
            print_row("dgelsy", ny, kt * 1e3, flops / kt * 1e-9, ob.dgelsy != nullptr, ot * 1e3,
                      (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
        }
    }

    // Stage 7: Eigensolvers (D&C), Generalized Eig, SVD (D&C), Hessenberg, Schur, QZ, Sylvester, Expm (1T)
    {
        const usize s7_sizes[] = {64, 128, 256, 512};
        const usize s7_cnt = quick ? 3 : 4;
        for (usize si = 0; si < s7_cnt; ++si) {
            const usize n = s7_sizes[si];
            const i32 ni = as<i32>(n);
            const u32 reps = (n <= 64) ? 50u : (n <= 128) ? 16u : (n <= 256) ? 4u : 2u;

            // ssyevd (f32 D&C eig_sym)
            {
                Array<f64> Ad(n * n);
                fill_rand_f64(Ad.data(), n * n, 200 + si);
                Array<f32> A(n * n), Ak(n * n), Ao(n * n), Dk(n), Do(n);
                for (usize j = 0; j < n; ++j)
                    for (usize i = 0; i <= j; ++i) {
                        const f32 v = as<f32>(0.5 * (Ad[i + j * n] + Ad[j + i * n])) + ((i == j) ? 2.0f : 0.0f);
                        A[i + j * n] = A[j + i * n] = v;
                    }
                const f64 kt = measure_sec(
                    [&]() {
                        mem_copy(Ak.data(), A.data(), n * n * sizeof(f32));
                        keel::discard(keel::linalg::lapack::eig_sym(EigJob::Vec, MatrixUplo::Lower, n, Ak.data(), n, Dk.data()));
                    },
                    reps);
                f64 ot = 0.0, err = 0.0;
                if (ob.ssyevd) {
                    i32 info = 0, q = -1, iwopt = 0;
                    f32 wopt = 0.0f;
                    ob.ssyevd("V", "L", &ni, Ao.data(), &ni, Do.data(), &wopt, &q, &iwopt, &q, &info, 1, 1);
                    Array<f32> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    Array<i32> iwork(iwopt > 0 ? as<usize>(iwopt) : n * 8);
                    const i32 lw = as<i32>(work.size()), liw = as<i32>(iwork.size());
                    ot = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f32));
                            ob.ssyevd("V", "L", &ni, Ao.data(), &ni, Do.data(), work.data(), &lw, iwork.data(), &liw,
                                      &info, 1, 1);
                        },
                        reps);
                    for (usize i = 0; i < n; ++i) {
                        const f64 d = keel::abs(as<f64>(Dk[i] - Do[i]));
                        if (d > err) err = d;
                    }
                }
                print_row("ssyevd", n, kt * 1e3, 0.0, ob.ssyevd != nullptr, ot * 1e3, 0.0, err);
            }

            // dsyevd (f64 D&C eig_sym)
            {
                Array<f64> A(n * n), Ak(n * n), Ao(n * n), Dk(n), Do(n);
                fill_rand_f64(A.data(), n * n, 205 + si);
                for (usize j = 0; j < n; ++j)
                    for (usize i = 0; i <= j; ++i) {
                        const f64 v = 0.5 * (A[i + j * n] + A[j + i * n]) + ((i == j) ? 2.0 : 0.0);
                        A[i + j * n] = A[j + i * n] = v;
                    }
                const f64 kt = measure_sec(
                    [&]() {
                        mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                        keel::discard(keel::linalg::lapack::eig_sym(EigJob::Vec, MatrixUplo::Lower, n, Ak.data(), n, Dk.data()));
                    },
                    reps);
                f64 ot = 0.0, err = 0.0;
                if (ob.dsyevd) {
                    i32 info = 0, q = -1, iwopt = 0;
                    f64 wopt = 0.0;
                    ob.dsyevd("V", "L", &ni, Ao.data(), &ni, Do.data(), &wopt, &q, &iwopt, &q, &info, 1, 1);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    Array<i32> iwork(iwopt > 0 ? as<usize>(iwopt) : n * 8);
                    const i32 lw = as<i32>(work.size()), liw = as<i32>(iwork.size());
                    ot = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                            ob.dsyevd("V", "L", &ni, Ao.data(), &ni, Do.data(), work.data(), &lw, iwork.data(), &liw,
                                      &info, 1, 1);
                        },
                        reps);
                    err = max_abs_diff_f64(Dk.data(), Do.data(), n);
                }
                print_row("dsyevd", n, kt * 1e3, 0.0, ob.dsyevd != nullptr, ot * 1e3, 0.0, err);
            }

            // zheevd (c64 D&C eig_herm)
            {
                Array<c64> A(n * n), Ak(n * n), Ao(n * n);
                fill_cmat(A.data(), n, 210 + si);
                for (usize j = 0; j < n; ++j) {
                    for (usize i = 0; i < j; ++i) A[j + i * n] = keel::conj(A[i + j * n]);
                    A[j + j * n] = c64(A[j + j * n].real() + 2.0, 0.0);
                }
                Array<f64> Dk(n), Do(n);
                const f64 kt = measure_sec(
                    [&]() {
                        mem_copy(Ak.data(), A.data(), n * n * sizeof(c64));
                        keel::discard(keel::linalg::lapack::eig_herm(EigJob::Vec, MatrixUplo::Lower, n, Ak.data(), n, Dk.data()));
                    },
                    reps);
                f64 ot = 0.0, err = 0.0;
                if (ob.zheevd) {
                    i32 info = 0, q = -1, iwopt = 0;
                    c64 wopt(0.0, 0.0);
                    f64 rwopt = 0.0;
                    ob.zheevd("V", "L", &ni, Ao.data(), &ni, Do.data(), &wopt, &q, &rwopt, &q, &iwopt, &q, &info, 1, 1);
                    Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                    Array<f64> rwork(as<usize>(rwopt) > 0 ? as<usize>(rwopt) : n * n * 2 + 8 * n);
                    Array<i32> iwork(iwopt > 0 ? as<usize>(iwopt) : n * 8);
                    const i32 lw = as<i32>(work.size()), lrw = as<i32>(rwork.size()), liw = as<i32>(iwork.size());
                    ot = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(c64));
                            ob.zheevd("V", "L", &ni, Ao.data(), &ni, Do.data(), work.data(), &lw, rwork.data(), &lrw,
                                      iwork.data(), &liw, &info, 1, 1);
                        },
                        reps);
                    err = max_abs_diff_f64(Dk.data(), Do.data(), n);
                }
                print_row("zheevd", n, kt * 1e3, 0.0, ob.zheevd != nullptr, ot * 1e3, 0.0, err);
            }

            // dsygvd (Type 1 generalized f64 D&C)
            {
                Array<f64> A(n * n), B(n * n), Ak(n * n), Bk(n * n), Ao(n * n), Bo(n * n), Dk(n), Do(n);
                fill_rand_f64(A.data(), n * n, 215 + si);
                fill_rand_f64(B.data(), n * n, 216 + si);
                for (usize j = 0; j < n; ++j)
                    for (usize i = 0; i <= j; ++i) {
                        A[i + j * n] = A[j + i * n] = 0.5 * (A[i + j * n] + A[j + i * n]);
                        B[i + j * n] = B[j + i * n] = (i == j) ? as<f64>(n) + 4.0 : 0.05 * (B[i + j * n] + B[j + i * n]);
                    }
                const f64 kt = measure_sec(
                    [&]() {
                        mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                        mem_copy(Bk.data(), B.data(), n * n * sizeof(f64));
                        keel::discard(keel::linalg::lapack::eig_herm_generalized(GenEigType::Type1, EigJob::Vec, MatrixUplo::Lower, n,
                                                                 Ak.data(), n, Bk.data(), n, Dk.data()));
                    },
                    reps);
                f64 ot = 0.0, err = 0.0;
                if (ob.dsygvd) {
                    const i32 itype = 1;
                    i32 info = 0, q = -1, iwopt = 0;
                    f64 wopt = 0.0;
                    ob.dsygvd(&itype, "V", "L", &ni, Ao.data(), &ni, Bo.data(), &ni, Do.data(), &wopt, &q, &iwopt, &q,
                              &info, 1, 1);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    Array<i32> iwork(iwopt > 0 ? as<usize>(iwopt) : n * 8);
                    const i32 lw = as<i32>(work.size()), liw = as<i32>(iwork.size());
                    ot = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                            mem_copy(Bo.data(), B.data(), n * n * sizeof(f64));
                            ob.dsygvd(&itype, "V", "L", &ni, Ao.data(), &ni, Bo.data(), &ni, Do.data(), work.data(),
                                      &lw, iwork.data(), &liw, &info, 1, 1);
                        },
                        reps);
                    err = max_abs_diff_f64(Dk.data(), Do.data(), n);
                }
                print_row("dsygvd", n, kt * 1e3, 0.0, ob.dsygvd != nullptr, ot * 1e3, 0.0, err);
            }

            // sgesdd, dgesdd, zgesdd (SVD Thin D&C)
            {
                Array<f64> Ad(n * n);
                fill_rand_f64(Ad.data(), n * n, 220 + si);
                Array<f32> A32(n * n), A32k(n * n), A32o(n * n), U32(n * n), Vt32(n * n), S32k(n), S32o(n);
                for (usize i = 0; i < n * n; ++i) A32[i] = as<f32>(Ad[i]);
                const f64 kt32 = measure_sec(
                    [&]() {
                        mem_copy(A32k.data(), A32.data(), n * n * sizeof(f32));
                        keel::discard(keel::linalg::lapack::svd(SvdJob::Thin, n, n, A32k.data(), n, S32k.data(), U32.data(), n,
                                                Vt32.data(), n));
                    },
                    reps);
                f64 ot32 = 0.0, err32 = 0.0;
                if (ob.sgesdd) {
                    i32 info = 0, q = -1;
                    f32 wopt = 0.0f;
                    Array<i32> iwork(8 * n);
                    ob.sgesdd("S", &ni, &ni, A32o.data(), &ni, S32o.data(), U32.data(), &ni, Vt32.data(), &ni, &wopt,
                              &q, iwork.data(), &info, 1);
                    Array<f32> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot32 = measure_sec(
                        [&]() {
                            mem_copy(A32o.data(), A32.data(), n * n * sizeof(f32));
                            ob.sgesdd("S", &ni, &ni, A32o.data(), &ni, S32o.data(), U32.data(), &ni, Vt32.data(), &ni,
                                      work.data(), &lw, iwork.data(), &info, 1);
                        },
                        reps);
                    for (usize i = 0; i < n; ++i) {
                        const f64 d = keel::abs(as<f64>(S32k[i] - S32o[i]));
                        if (d > err32) err32 = d;
                    }
                }
                print_row("sgesdd", n, kt32 * 1e3, 0.0, ob.sgesdd != nullptr, ot32 * 1e3, 0.0, err32);

                Array<f64> Ak(n * n), Ao(n * n), Uk(n * n), Vk(n * n), Sk(n), So(n);
                const f64 kt64 = measure_sec(
                    [&]() {
                        mem_copy(Ak.data(), Ad.data(), n * n * sizeof(f64));
                        keel::discard(keel::linalg::lapack::svd(SvdJob::Thin, n, n, Ak.data(), n, Sk.data(), Uk.data(), n, Vk.data(),
                                                n));
                    },
                    reps);
                f64 ot64 = 0.0, err64 = 0.0;
                if (ob.dgesdd) {
                    i32 info = 0, q = -1;
                    f64 wopt = 0.0;
                    Array<i32> iwork(8 * n);
                    ob.dgesdd("S", &ni, &ni, Ao.data(), &ni, So.data(), Uk.data(), &ni, Vk.data(), &ni, &wopt, &q,
                              iwork.data(), &info, 1);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot64 = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), Ad.data(), n * n * sizeof(f64));
                            ob.dgesdd("S", &ni, &ni, Ao.data(), &ni, So.data(), Uk.data(), &ni, Vk.data(), &ni,
                                      work.data(), &lw, iwork.data(), &info, 1);
                        },
                        reps);
                    err64 = max_abs_diff_f64(Sk.data(), So.data(), n);
                }
                print_row("dgesdd", n, kt64 * 1e3, 0.0, ob.dgesdd != nullptr, ot64 * 1e3, 0.0, err64);

                Array<c64> Z(n * n), Zk(n * n), Zo(n * n), ZU(n * n), ZVt(n * n);
                fill_cmat(Z.data(), n, 225 + si);
                const f64 ktz = measure_sec(
                    [&]() {
                        mem_copy(Zk.data(), Z.data(), n * n * sizeof(c64));
                        keel::discard(keel::linalg::lapack::svd(SvdJob::Thin, n, n, Zk.data(), n, Sk.data(), ZU.data(), n, ZVt.data(),
                                                n));
                    },
                    reps);
                f64 otz = 0.0, errz = 0.0;
                if (ob.zgesdd) {
                    i32 info = 0, q = -1;
                    c64 wopt(0.0, 0.0);
                    Array<f64> rwork(5 * n * n + 7 * n);
                    Array<i32> iwork(8 * n);
                    ob.zgesdd("S", &ni, &ni, Zo.data(), &ni, So.data(), ZU.data(), &ni, ZVt.data(), &ni, &wopt, &q,
                              rwork.data(), iwork.data(), &info, 1);
                    Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    otz = measure_sec(
                        [&]() {
                            mem_copy(Zo.data(), Z.data(), n * n * sizeof(c64));
                            ob.zgesdd("S", &ni, &ni, Zo.data(), &ni, So.data(), ZU.data(), &ni, ZVt.data(), &ni,
                                      work.data(), &lw, rwork.data(), iwork.data(), &info, 1);
                        },
                        reps);
                    errz = max_abs_diff_f64(Sk.data(), So.data(), n);
                }
                print_row("zgesdd", n, ktz * 1e3, 0.0, ob.zgesdd != nullptr, otz * 1e3, 0.0, errz);
            }

            // dgehrd & zgehrd
            {
                Array<f64> A(n * n), Ak(n * n), Ao(n * n), tauk(n), tauo(n);
                fill_rand_f64(A.data(), n * n, 230 + si);
                const f64 kt = measure_sec(
                    [&]() {
                        mem_copy(Ak.data(), A.data(), n * n * sizeof(f64));
                        keel::linalg::lapack::hess_factor(n, 0, n - 1, Ak.data(), n, tauk.data());
                    },
                    reps);
                f64 ot = 0.0, err = 0.0;
                if (ob.dgehrd) {
                    const i32 ilo = 1, ihi = ni;
                    i32 info = 0, q = -1;
                    f64 wopt = 0.0;
                    ob.dgehrd(&ni, &ilo, &ihi, Ao.data(), &ni, tauo.data(), &wopt, &q, &info);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                            ob.dgehrd(&ni, &ilo, &ihi, Ao.data(), &ni, tauo.data(), work.data(), &lw, &info);
                        },
                        reps);
                    err = max_abs_diff_f64(Ak.data(), Ao.data(), n * n);
                }
                const f64 flops = (10.0 / 3.0) * as<f64>(n) * as<f64>(n) * as<f64>(n);
                print_row("dgehrd", n, kt * 1e3, flops / kt * 1e-9, ob.dgehrd != nullptr, ot * 1e3,
                          (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
            }

            // Schur (dgees/zgees), Eig_general (dgeev/zgeev), QZ (dgges/zgges), Sylvester (dtrsyl/ztrsyl), Expm up to N=256
            if (n <= 256) {
                Array<f64> A(n * n), B(n * n), Tk(n * n), Uk(n * n), Ao(n * n), Bo(n * n), Vso(n * n), Qk(n * n),
                    Zk(n * n), Qo(n * n), Zo(n * n);
                fill_rand_f64(A.data(), n * n, 240 + si);
                fill_rand_f64(B.data(), n * n, 241 + si);
                for (usize j = 0; j < n; ++j) B[j + j * n] += 6.0;

                // dgees
                Array<c64> evk(n);
                const f64 kt_es = measure_sec(
                    [&]() {
                        mem_copy(Tk.data(), A.data(), n * n * sizeof(f64));
                        keel::discard(keel::linalg::lapack::schur_real(EigJob::Vec, n, Tk.data(), n, Uk.data(), n, evk.data()));
                    },
                    reps);
                f64 ot_es = 0.0;
                if (ob.dgees) {
                    i32 sdim = 0, info = 0, q = -1, bw = 0;
                    f64 wopt = 0.0;
                    Array<f64> wr(n), wi(n);
                    ob.dgees("V", "N", nullptr, &ni, Ao.data(), &ni, &sdim, wr.data(), wi.data(), Vso.data(), &ni,
                             &wopt, &q, &bw, &info, 1, 1);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot_es = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                            ob.dgees("V", "N", nullptr, &ni, Ao.data(), &ni, &sdim, wr.data(), wi.data(), Vso.data(),
                                     &ni, work.data(), &lw, &bw, &info, 1, 1);
                        },
                        reps);
                }
                print_row("dgees", n, kt_es * 1e3, 0.0, ob.dgees != nullptr, ot_es * 1e3, 0.0, 0.0);

                // zgees
                Array<c64> ZA(n * n), ZB(n * n), ZTk(n * n), ZUk(n * n), ZAo(n * n), ZBo(n * n), ZVso(n * n);
                fill_cmat(ZA.data(), n, 242 + si);
                fill_cmat(ZB.data(), n, 243 + si);
                for (usize j = 0; j < n; ++j) ZB[j + j * n] += c64(6.0, 0.2);
                const f64 kt_zes = measure_sec(
                    [&]() {
                        mem_copy(ZTk.data(), ZA.data(), n * n * sizeof(c64));
                        keel::discard(keel::linalg::lapack::schur_complex(EigJob::Vec, n, ZTk.data(), n, ZUk.data(), n, evk.data()));
                    },
                    reps);
                f64 ot_zes = 0.0;
                if (ob.zgees) {
                    i32 sdim = 0, info = 0, q = -1, bw = 0;
                    c64 wopt(0.0, 0.0);
                    Array<f64> rw(n);
                    ob.zgees("V", "N", nullptr, &ni, ZAo.data(), &ni, &sdim, evk.data(), ZVso.data(), &ni, &wopt, &q,
                             rw.data(), &bw, &info, 1, 1);
                    Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot_zes = measure_sec(
                        [&]() {
                            mem_copy(ZAo.data(), ZA.data(), n * n * sizeof(c64));
                            ob.zgees("V", "N", nullptr, &ni, ZAo.data(), &ni, &sdim, evk.data(), ZVso.data(), &ni,
                                     work.data(), &lw, rw.data(), &bw, &info, 1, 1);
                        },
                        reps);
                }
                print_row("zgees", n, kt_zes * 1e3, 0.0, ob.zgees != nullptr, ot_zes * 1e3, 0.0, 0.0);

                // dgeev
                Array<c64> Vrk(n * n);
                const f64 kt_ev = measure_sec(
                    [&]() {
                        keel::discard(keel::linalg::eig_general(
                            MatRef<f64>(A.as_ref(), n, n),
                            evk.as_mut_ref(),
                            MutMatRef<c64>{},
                            MutMatRef<c64>(Vrk.as_mut_ref(), n, n)
                        ));
                    },
                    reps);
                f64 ot_ev = 0.0;
                if (ob.dgeev) {
                    i32 info = 0, q = -1;
                    f64 wopt = 0.0;
                    Array<f64> wr(n), wi(n);
                    ob.dgeev("N", "V", &ni, Ao.data(), &ni, wr.data(), wi.data(), nullptr, &ni, Vso.data(), &ni,
                             &wopt, &q, &info, 1, 1);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot_ev = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                            ob.dgeev("N", "V", &ni, Ao.data(), &ni, wr.data(), wi.data(), nullptr, &ni, Vso.data(), &ni,
                                     work.data(), &lw, &info, 1, 1);
                        },
                        reps);
                }
                print_row("dgeev", n, kt_ev * 1e3, 0.0, ob.dgeev != nullptr, ot_ev * 1e3, 0.0, 0.0);

                // dgges & zgges
                const f64 kt_qz = measure_sec(
                    [&]() {
                        keel::discard(keel::linalg::qz_real(
                            MatRef<f64>(A.as_ref(), n, n),
                            MatRef<f64>(B.as_ref(), n, n),
                            MutMatRef<f64>(Tk.as_mut_ref(), n, n),
                            MutMatRef<f64>(Uk.as_mut_ref(), n, n),
                            MutMatRef<f64>(Qk.as_mut_ref(), n, n),
                            MutMatRef<f64>(Zk.as_mut_ref(), n, n)
                        ));
                    },
                    reps);
                f64 ot_qz = 0.0;
                if (ob.dgges) {
                    i32 sdim = 0, info = 0, q = -1, bw = 0;
                    f64 wopt = 0.0;
                    Array<f64> ar(n), ai(n), bt(n);
                    ob.dgges("V", "V", "N", nullptr, &ni, Ao.data(), &ni, Bo.data(), &ni, &sdim, ar.data(), ai.data(),
                             bt.data(), Qo.data(), &ni, Zo.data(), &ni, &wopt, &q, &bw, &info, 1, 1, 1);
                    Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot_qz = measure_sec(
                        [&]() {
                            mem_copy(Ao.data(), A.data(), n * n * sizeof(f64));
                            mem_copy(Bo.data(), B.data(), n * n * sizeof(f64));
                            ob.dgges("V", "V", "N", nullptr, &ni, Ao.data(), &ni, Bo.data(), &ni, &sdim, ar.data(),
                                     ai.data(), bt.data(), Qo.data(), &ni, Zo.data(), &ni, work.data(), &lw, &bw, &info,
                                     1, 1, 1);
                        },
                        reps);
                }
                print_row("dgges", n, kt_qz * 1e3, 0.0, ob.dgges != nullptr, ot_qz * 1e3, 0.0, 0.0);

                Array<c64> ZAA(n * n), ZBB(n * n), ZQ(n * n), ZZ(n * n);
                const f64 kt_zqz = measure_sec(
                    [&]() {
                        keel::discard(keel::linalg::qz_complex(
                            MatRef<c64>(ZA.as_ref(), n, n),
                            MatRef<c64>(ZB.as_ref(), n, n),
                            MutMatRef<c64>(ZAA.as_mut_ref(), n, n),
                            MutMatRef<c64>(ZBB.as_mut_ref(), n, n),
                            MutMatRef<c64>(ZQ.as_mut_ref(), n, n),
                            MutMatRef<c64>(ZZ.as_mut_ref(), n, n)
                        ));
                    },
                    reps);
                f64 ot_zqz = 0.0;
                if (ob.zgges) {
                    i32 sdim = 0, info = 0, q = -1, bw = 0;
                    c64 wopt(0.0, 0.0);
                    Array<c64> al(n), bt(n);
                    Array<f64> rw(8 * n);
                    ob.zgges("V", "V", "N", nullptr, &ni, ZAo.data(), &ni, ZBo.data(), &ni, &sdim, al.data(), bt.data(),
                             ZUk.data(), &ni, Vrk.data(), &ni, &wopt, &q, rw.data(), &bw, &info, 1, 1, 1);
                    Array<c64> work(as<usize>(wopt.real()) > 0 ? as<usize>(wopt.real()) : n * 64);
                    const i32 lw = as<i32>(work.size());
                    ot_zqz = measure_sec(
                        [&]() {
                            mem_copy(ZAo.data(), ZA.data(), n * n * sizeof(c64));
                            mem_copy(ZBo.data(), ZB.data(), n * n * sizeof(c64));
                            ob.zgges("V", "V", "N", nullptr, &ni, ZAo.data(), &ni, ZBo.data(), &ni, &sdim, al.data(),
                                     bt.data(), ZUk.data(), &ni, Vrk.data(), &ni, work.data(), &lw, rw.data(), &bw,
                                     &info, 1, 1, 1);
                        },
                        reps);
                }
                print_row("zgges", n, kt_zqz * 1e3, 0.0, ob.zgges != nullptr, ot_zqz * 1e3, 0.0, 0.0);

                // sylvester (full Sylvester: A*X + X*B = C vs 2*dgees + dtrsyl on OpenBLAS)
                {
                    Array<f64> As(n * n), Bs(n * n), C(n * n), Xk(n * n), Co(n * n), Ta(n * n), Tb(n * n), Ua(n * n),
                        Ub(n * n);
                    mem_copy(As.data(), A.data(), n * n * sizeof(f64));
                    mem_copy(Bs.data(), B.data(), n * n * sizeof(f64));
                    for (usize j = 0; j < n; ++j) {
                        As[j + j * n] += 5.0;
                        Bs[j + j * n] += 6.0;
                    }
                    fill_rand_f64(C.data(), n * n, 245 + si);
                    const f64 kt_sy = measure_sec(
                        [&]() {
                            keel::discard(keel::linalg::sylvester(
                                MatRef<f64>(As.as_ref(), n, n),
                                MatRef<f64>(Bs.as_ref(), n, n),
                                MatRef<f64>(C.as_ref(), n, n),
                                MutMatRef<f64>(Xk.as_mut_ref(), n, n)
                            ));
                        },
                        reps);
                    f64 ot_sy = 0.0;
                    if (ob.dtrsyl && ob.dgees) {
                        i32 sdim = 0, info = 0, q = -1, bw = 0;
                        const i32 isgn = 1;
                        f64 wopt = 0.0, scl = 1.0;
                        Array<f64> wr(n), wi(n);
                        ob.dgees("V", "N", nullptr, &ni, Ta.data(), &ni, &sdim, wr.data(), wi.data(), Ua.data(), &ni,
                                 &wopt, &q, &bw, &info, 1, 1);
                        Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
                        const i32 lw = as<i32>(work.size());
                        ot_sy = measure_sec(
                            [&]() {
                                mem_copy(Ta.data(), As.data(), n * n * sizeof(f64));
                                mem_copy(Tb.data(), Bs.data(), n * n * sizeof(f64));
                                mem_copy(Co.data(), C.data(), n * n * sizeof(f64));
                                ob.dgees("V", "N", nullptr, &ni, Ta.data(), &ni, &sdim, wr.data(), wi.data(),
                                         Ua.data(), &ni, work.data(), &lw, &bw, &info, 1, 1);
                                ob.dgees("V", "N", nullptr, &ni, Tb.data(), &ni, &sdim, wr.data(), wi.data(),
                                         Ub.data(), &ni, work.data(), &lw, &bw, &info, 1, 1);
                                ob.dtrsyl("N", "N", &isgn, &ni, &ni, Ta.data(), &ni, Tb.data(), &ni, Co.data(), &ni,
                                          &scl, &info, 1, 1);
                            },
                            reps);
                    }
                    print_row("sylvester", n, kt_sy * 1e3, 0.0, ob.dtrsyl && ob.dgees, ot_sy * 1e3, 0.0, 0.0);
                }
                {
                    Array<f64> Ae(n * n), Xe(n * n);
                    fill_rand_f64(Ae.data(), n * n, 246 + si);
                    for (usize i = 0; i < n * n; ++i) Ae[i] *= 0.1;
                    const f64 kt_ex = measure_sec(
                        [&]() {
                            keel::discard(keel::linalg::expm(
                                MatRef<f64>(Ae.as_ref(), n, n), MutMatRef<f64>(Xe.as_mut_ref(), n, n)
                            ));
                        },
                        reps);
                    print_row("expm_f64", n, kt_ex * 1e3, 0.0, false, 0.0, 0.0, 0.0);
                }
            }
        }
    }
}

void run_mt_large_bench(const OpenBlasApi& ob) {
    const usize n = 2048;
    const i32 ni = as<i32>(n);
    const f64 dn = as<f64>(n);

    // sgemm, dgemm, cgemm, zgemm @ N=2048
    {
        Array<f32> A(n * n), B(n * n), Ck(n * n, 0.0f), Co(n * n, 0.0f);
        fill_rand_f32(A.data(), n * n, 301);
        fill_rand_f32(B.data(), n * n, 302);
        const f64 kt = measure_sec([&]() {
            keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0f, A.data(), n,
                               B.data(), n, 0.0f, Ck.data(), n);
        }, 2u);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_sgemm) {
            ot = measure_sec([&]() {
                ob.cblas_sgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, 1.0f, A.data(), ni,
                               B.data(), ni, 0.0f, Co.data(), ni);
            }, 2u);
            err = max_abs_diff_f32(Ck.data(), Co.data(), n * n);
        }
        const f64 flops = 2.0 * dn * dn * dn;
        print_row("sgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_sgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }
    {
        Array<f64> A(n * n), B(n * n), Ck(n * n, 0.0), Co(n * n, 0.0);
        fill_rand_f64(A.data(), n * n, 303);
        fill_rand_f64(B.data(), n * n, 304);
        const f64 kt = measure_sec([&]() {
            keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0, A.data(), n,
                               B.data(), n, 0.0, Ck.data(), n);
        }, 2u);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_dgemm) {
            ot = measure_sec([&]() {
                ob.cblas_dgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, 1.0, A.data(), ni,
                               B.data(), ni, 0.0, Co.data(), ni);
            }, 2u);
            err = max_abs_diff_f64(Ck.data(), Co.data(), n * n);
        }
        const f64 flops = 2.0 * dn * dn * dn;
        print_row("dgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_dgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);

        // dtrsm & dsyrk @ N=2048
        Array<f64> T(n * n), Xk(n * n), Xo(n * n);
        fill_diag_dom_f64(T.data(), n, 305);
        for (usize j = 0; j < n; ++j) T[j + j * n] += 8.0;
        const f64 kt_trsm = measure_sec([&]() {
            mem_copy(Xk.data(), B.data(), n * n * sizeof(f64));
            keel::linalg::blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                               n, n, 1.0, T.data(), n, Xk.data(), n);
        }, 2u);
        f64 ot_trsm = 0.0, err_trsm = 0.0;
        if (ob.cblas_dtrsm) {
            ot_trsm = measure_sec([&]() {
                mem_copy(Xo.data(), B.data(), n * n * sizeof(f64));
                ob.cblas_dtrsm(kCblasColMajor, kCblasLeft, kCblasLower, kCblasNoTrans, kCblasNonUnit, ni, ni, 1.0,
                               T.data(), ni, Xo.data(), ni);
            }, 2u);
            err_trsm = max_abs_diff_f64(Xk.data(), Xo.data(), n * n);
        }
        print_row("dtrsm", n, kt_trsm * 1e3, (dn * dn * dn) / kt_trsm * 1e-9, ob.cblas_dtrsm != nullptr,
                  ot_trsm * 1e3, (ot_trsm > 0.0) ? (dn * dn * dn) / ot_trsm * 1e-9 : 0.0, err_trsm);

        const f64 kt_syrk = measure_sec([&]() {
            keel::linalg::blas::syrk(MatrixUplo::Lower, MatrixTranspose::NoTrans, n, n, 1.0, A.data(), n, 0.0, Xk.data(), n);
        }, 2u);
        f64 ot_syrk = 0.0, err_syrk = 0.0;
        if (ob.cblas_dsyrk) {
            ot_syrk = measure_sec([&]() {
                ob.cblas_dsyrk(kCblasColMajor, kCblasLower, kCblasNoTrans, ni, ni, 1.0, A.data(), ni, 0.0, Xo.data(),
                               ni);
            }, 2u);
            for (usize j = 0; j < n; ++j)
                for (usize i = j; i < n; ++i) {
                    const f64 df = keel::abs(Xk[i + j * n] - Xo[i + j * n]);
                    if (df > err_syrk) err_syrk = df;
                }
        }
        print_row("dsyrk", n, kt_syrk * 1e3, (dn * dn * dn) / kt_syrk * 1e-9, ob.cblas_dsyrk != nullptr,
                  ot_syrk * 1e3, (ot_syrk > 0.0) ? (dn * dn * dn) / ot_syrk * 1e-9 : 0.0, err_syrk);

        // dpotrf, dgetrf, dgeqrf @ N=2048
        Array<f64> Spd(n * n);
        fill_spd_f64(Spd.data(), n, 306);
        const f64 kt_po = measure_sec([&]() {
            mem_copy(Xk.data(), Spd.data(), n * n * sizeof(f64));
            keel::discard(keel::linalg::lapack::cholesky_factor(MatrixUplo::Lower, n, Xk.data(), n));
        }, 2u);
        f64 ot_po = 0.0, err_po = 0.0;
        if (ob.dpotrf) {
            i32 info = 0;
            ot_po = measure_sec([&]() {
                mem_copy(Xo.data(), Spd.data(), n * n * sizeof(f64));
                ob.dpotrf("L", &ni, Xo.data(), &ni, &info, 1);
            }, 2u);
            for (usize j = 0; j < n; ++j)
                for (usize i = j; i < n; ++i) {
                    const f64 df = keel::abs(Xk[i + j * n] - Xo[i + j * n]);
                    if (df > err_po) err_po = df;
                }
        }
        print_row("dpotrf(L)", n, kt_po * 1e3, (dn * dn * dn / 3.0) / kt_po * 1e-9, ob.dpotrf != nullptr,
                  ot_po * 1e3, (ot_po > 0.0) ? (dn * dn * dn / 3.0) / ot_po * 1e-9 : 0.0, err_po);

        Array<i32> ipiv(n);
        Array<i32> piv_k(n);
        const f64 kt_ge = measure_sec([&]() {
            mem_copy(Xk.data(), T.data(), n * n * sizeof(f64));
            keel::discard(keel::linalg::lapack::lu_factor(n, n, Xk.data(), n, piv_k.data()));
        }, 2u);
        f64 ot_ge = 0.0, err_ge = 0.0;
        if (ob.dgetrf) {
            i32 info = 0;
            ot_ge = measure_sec([&]() {
                mem_copy(Xo.data(), T.data(), n * n * sizeof(f64));
                ob.dgetrf(&ni, &ni, Xo.data(), &ni, ipiv.data(), &info);
            }, 2u);
            err_ge = max_abs_diff_f64(Xk.data(), Xo.data(), n * n);
        }
        print_row("dgetrf", n, kt_ge * 1e3, (2.0 / 3.0 * dn * dn * dn) / kt_ge * 1e-9, ob.dgetrf != nullptr,
                  ot_ge * 1e3, (ot_ge > 0.0) ? (2.0 / 3.0 * dn * dn * dn) / ot_ge * 1e-9 : 0.0, err_ge);

        Array<f64> tau(n), to(n);
        const f64 kt_qr = measure_sec([&]() {
            mem_copy(Xk.data(), A.data(), n * n * sizeof(f64));
            keel::linalg::lapack::qr_factor(n, n, Xk.data(), n, tau.data());
        }, 1u);
        f64 ot_qr = 0.0, err_qr = 0.0;
        if (ob.dgeqrf) {
            i32 info = 0, q = -1;
            f64 wopt = 0.0;
            ob.dgeqrf(&ni, &ni, Xo.data(), &ni, to.data(), &wopt, &q, &info);
            Array<f64> work(as<usize>(wopt) > 0 ? as<usize>(wopt) : n * 64);
            const i32 lw = as<i32>(work.size());
            ot_qr = measure_sec([&]() {
                mem_copy(Xo.data(), A.data(), n * n * sizeof(f64));
                ob.dgeqrf(&ni, &ni, Xo.data(), &ni, to.data(), work.data(), &lw, &info);
            }, 1u);
            for (usize j = 0; j < n; ++j)
                for (usize i = 0; i <= j; ++i) {
                    const f64 df = keel::abs(Xk[i + j * n] - Xo[i + j * n]);
                    if (df > err_qr) err_qr = df;
                }
        }
        print_row("dgeqrf", n, kt_qr * 1e3, (4.0 / 3.0 * dn * dn * dn) / kt_qr * 1e-9, ob.dgeqrf != nullptr,
                  ot_qr * 1e3, (ot_qr > 0.0) ? (4.0 / 3.0 * dn * dn * dn) / ot_qr * 1e-9 : 0.0, err_qr);
    }
    {
        Array<c32> A(n * n), B(n * n), Ck(n * n, c32(0.0f, 0.0f)), Co(n * n, c32(0.0f, 0.0f));
        fill_c32_mat(A.data(), n, 307);
        fill_c32_mat(B.data(), n, 308);
        const c32 one(1.0f, 0.0f), zero(0.0f, 0.0f);
        const f64 kt = measure_sec([&]() {
            keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one, A.data(), n,
                               B.data(), n, zero, Ck.data(), n);
        }, 1u);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_cgemm) {
            ot = measure_sec([&]() {
                ob.cblas_cgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, &one, A.data(), ni,
                               B.data(), ni, &zero, Co.data(), ni);
            }, 1u);
            err = max_abs_diff_c32(Ck.data(), Co.data(), n * n);
        }
        const f64 flops = 8.0 * dn * dn * dn;
        print_row("cgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_cgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }
    {
        Array<c64> A(n * n), B(n * n), Ck(n * n, c64(0.0, 0.0)), Co(n * n, c64(0.0, 0.0));
        fill_cmat(A.data(), n, 309);
        fill_cmat(B.data(), n, 310);
        const c64 one(1.0, 0.0), zero(0.0, 0.0);
        const f64 kt = measure_sec([&]() {
            keel::linalg::blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one, A.data(), n,
                               B.data(), n, zero, Ck.data(), n);
        }, 1u);
        f64 ot = 0.0, err = 0.0;
        if (ob.cblas_zgemm) {
            ot = measure_sec([&]() {
                ob.cblas_zgemm(kCblasColMajor, kCblasNoTrans, kCblasNoTrans, ni, ni, ni, &one, A.data(), ni,
                               B.data(), ni, &zero, Co.data(), ni);
            }, 1u);
            err = max_abs_diff_c64(Ck.data(), Co.data(), n * n);
        }
        const f64 flops = 8.0 * dn * dn * dn;
        print_row("zgemm", n, kt * 1e3, flops / kt * 1e-9, ob.cblas_zgemm != nullptr, ot * 1e3,
                  (ot > 0.0) ? flops / ot * 1e-9 : 0.0, err);
    }

    // dsyevd & dgesdd @ N=1024
    {
        const usize ne = 1024;
        const i32 nei = as<i32>(ne);
        Array<f64> A(ne * ne), Ak(ne * ne), Ao(ne * ne), wk(ne), wo(ne);
        fill_rand_f64(A.data(), ne * ne, 311);
        for (usize j = 0; j < ne; ++j)
            for (usize i = 0; i <= j; ++i) {
                const f64 v = (i == j) ? (10.0 + A[i + j * ne]) : A[i + j * ne];
                A[i + j * ne] = v;
                A[j + i * ne] = v;
            }
        const f64 kt_ev = measure_sec([&]() {
            mem_copy(Ak.data(), A.data(), ne * ne * sizeof(f64));
            keel::discard(keel::linalg::lapack::eig_herm(EigJob::Vec, MatrixUplo::Lower, ne, Ak.data(), ne, wk.data()));
        }, 1u);
        f64 ot_ev = 0.0, err_ev = 0.0;
        if (ob.dsyevd) {
            i32 info = 0, q = -1, liw = 0;
            f64 lw = 0.0;
            ob.dsyevd("V", "U", &nei, Ao.data(), &nei, wo.data(), &lw, &q, &liw, &q, &info, 1, 1);
            Array<f64> work(as<usize>(lw) > 0 ? as<usize>(lw) : ne * 64);
            Array<i32> iwork(liw > 0 ? as<usize>(liw) : ne * 8);
            const i32 lwi = as<i32>(work.size()), liwi = as<i32>(iwork.size());
            ot_ev = measure_sec([&]() {
                mem_copy(Ao.data(), A.data(), ne * ne * sizeof(f64));
                ob.dsyevd("V", "U", &nei, Ao.data(), &nei, wo.data(), work.data(), &lwi, iwork.data(), &liwi,
                          &info, 1, 1);
            }, 1u);
            err_ev = max_abs_diff_f64(wk.data(), wo.data(), ne);
        }
        print_row("dsyevd", ne, kt_ev * 1e3, 0.0, ob.dsyevd != nullptr, ot_ev * 1e3, 0.0, err_ev);

        Array<f64> M(ne * ne), U(ne * ne), Vt(ne * ne), sk(ne), so(ne);
        fill_rand_f64(M.data(), ne * ne, 312);
        const f64 kt_sv = measure_sec([&]() {
            mem_copy(Ak.data(), M.data(), ne * ne * sizeof(f64));
            keel::discard(keel::linalg::lapack::svd(SvdJob::Thin, ne, ne, Ak.data(), ne, sk.data(), U.data(), ne, Vt.data(), ne));
        }, 1u);
        f64 ot_sv = 0.0, err_sv = 0.0;
        if (ob.dgesdd) {
            i32 info = 0, q = -1;
            f64 lw = 0.0;
            Array<i32> iwork(8 * ne);
            ob.dgesdd("S", &nei, &nei, Ao.data(), &nei, so.data(), U.data(), &nei, Vt.data(), &nei, &lw, &q,
                      iwork.data(), &info, 1);
            Array<f64> work(as<usize>(lw) > 0 ? as<usize>(lw) : ne * 64);
            const i32 lwi = as<i32>(work.size());
            ot_sv = measure_sec([&]() {
                mem_copy(Ao.data(), M.data(), ne * ne * sizeof(f64));
                ob.dgesdd("S", &nei, &nei, Ao.data(), &nei, so.data(), U.data(), &nei, Vt.data(), &nei,
                          work.data(), &lwi, iwork.data(), &info, 1);
            }, 1u);
            err_sv = max_abs_diff_f64(sk.data(), so.data(), ne);
        }
        print_row("dgesdd", ne, kt_sv * 1e3, 0.0, ob.dgesdd != nullptr, ot_sv * 1e3, 0.0, err_sv);
    }
}

} // namespace

int main(int argc, char** argv) {
    u32 threads = 1u;
    StringRef openblas_path;
    StringRef suite("all");
    bool quick = false;

    for (i32 i = 1; i < as<i32>(argc); ++i) {
        StringRef arg(argv[i]);
        if (arg == "--threads" && i + 1 < as<i32>(argc)) {
            Result<u64, ParseError> parsed = parse_u64(StringRef(argv[++i]));
            if (parsed.is_ok()) {
                threads = as<u32>(parsed.value());
            }
        } else if (arg == "--openblas" && i + 1 < as<i32>(argc)) {
            openblas_path = StringRef(argv[++i]);
        } else if (arg == "--suite" && i + 1 < as<i32>(argc)) {
            suite = StringRef(argv[++i]);
        } else if (arg == "--quick") {
            quick = true;
        }
    }

    keel::linalg::set_num_threads(threads);
    const u32 eff_threads = keel::linalg::get_num_threads();

    OpenBlasApi ob;
    keel::discard(try_load_openblas(ob, openblas_path, eff_threads));
    if (ob.set_num_threads) {
        ob.set_num_threads(as<i32>(eff_threads));
    }

    println("=== keel::linalg vs OpenBLAS Benchmark ===");
    println("CPU arch: {} | keel threads: {} | OpenBLAS: {}",
            sys_cpu_arch(),
            eff_threads,
            ob.available() ? ob.loaded_path.as_ref() : StringRef("not found (keel-only mode)"));
    println("Operation          |       N | keel (ms) | keel GF/s | OBLAS (ms) | OBLAS GF/s | keel/OBLAS |   max_err");
    println("-------------------+---------+-----------+-----------+------------+------------+------------+----------");

    const bool run_all = (suite == "all");
    if (run_all || suite == "blas1") run_blas1_bench(ob, quick);
    if (run_all || suite == "blas2") run_gemv_bench(ob, quick);
    if (run_all || suite == "blas3") run_blas3_bench(ob, quick);
    if (run_all || suite == "lapack") run_lapack_bench(ob, quick);
    if (!quick && eff_threads > 1u && (run_all || suite == "mt")) {
        run_mt_large_bench(ob);
    }
    return 0;
}
