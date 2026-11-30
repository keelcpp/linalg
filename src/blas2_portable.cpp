#include "blas2_layout_inl.h"
#include "keel/linalg/blas2.h"

namespace keel::linalg::blas {

#define KEEL_DEFINE_BLAS2_PORTABLE_SET(T, R)                                                                           \
    void gemv(usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,                  \
              isize incy) noexcept {                                                                                   \
        blas2_detail::gemv_portable(false, false, m, n, alpha, A, lda, x, incx, beta, y, incy);                        \
    }                                                                                                                  \
    void gemv(MatrixTranspose trans, usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, \
              T* y, isize incy) noexcept {                                                                             \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::gemv_portable(ta, ca, m, n, alpha, A, lda, x, incx, beta, y, incy);                              \
    }                                                                                                                  \
    void gemv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, T alpha, const T* A, usize lda,            \
              const T* x, isize incx, T beta, T* y, isize incy) noexcept {                                             \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        const usize rm = (layout == MatrixLayout::ColMajor) ? m : n;                                                   \
        const usize rn = (layout == MatrixLayout::ColMajor) ? n : m;                                                   \
        blas2_detail::gemv_portable(ta, ca, rm, rn, alpha, A, lda, x, incx, beta, y, incy);                            \
    }                                                                                                                  \
    void symv(MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,          \
              isize incy) noexcept {                                                                                   \
        blas2_detail::symv_hemv_portable(uplo, false, false, n, alpha, A, lda, x, incx, beta, y, incy);                \
    }                                                                                                                  \
    void symv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx,   \
              T beta, T* y, isize incy) noexcept {                                                                     \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::symv_hemv_portable(eu, false, false, n, alpha, A, lda, x, incx, beta, y, incy);                  \
    }                                                                                                                  \
    void hemv(MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y,          \
              isize incy) noexcept {                                                                                   \
        blas2_detail::symv_hemv_portable(uplo, ComplexScalar<T>, false, n, alpha, A, lda, x, incx, beta, y, incy);     \
    }                                                                                                                  \
    void hemv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* A, usize lda, const T* x, isize incx,   \
              T beta, T* y, isize incy) noexcept {                                                                     \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::symv_hemv_portable(eu, ComplexScalar<T>, rm, n, alpha, A, lda, x, incx, beta, y, incy);          \
    }                                                                                                                  \
    void trmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A, usize lda, T* x,           \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::trmv_portable(uplo, ta, ca, diag, n, A, lda, x, incx);                                           \
    }                                                                                                                  \
    void trmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A,       \
              usize lda, T* x, isize incx) noexcept {                                                                  \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::trmv_portable(eu, ta, ca, diag, n, A, lda, x, incx);                                             \
    }                                                                                                                  \
    void trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A, usize lda, T* x,           \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::trsv_portable(uplo, ta, ca, diag, n, A, lda, x, incx);                                           \
    }                                                                                                                  \
    void trsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A,       \
              usize lda, T* x, isize incx) noexcept {                                                                  \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::trsv_portable(eu, ta, ca, diag, n, A, lda, x, incx);                                             \
    }                                                                                                                  \
    void ger(usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A, usize lda) noexcept {    \
        blas2_detail::ger_portable(false, false, m, n, alpha, x, incx, y, incy, A, lda);                               \
    }                                                                                                                  \
    void ger(MatrixLayout layout, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,     \
             usize lda) noexcept {                                                                                     \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            blas2_detail::ger_portable(false, false, m, n, alpha, x, incx, y, incy, A, lda);                           \
        } else {                                                                                                       \
            blas2_detail::ger_portable(false, false, n, m, alpha, y, incy, x, incx, A, lda);                           \
        }                                                                                                              \
    }                                                                                                                  \
    void geru(usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A, usize lda) noexcept {   \
        ger(m, n, alpha, x, incx, y, incy, A, lda);                                                                    \
    }                                                                                                                  \
    void geru(MatrixLayout layout, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,    \
              usize lda) noexcept {                                                                                    \
        ger(layout, m, n, alpha, x, incx, y, incy, A, lda);                                                            \
    }                                                                                                                  \
    void gerc(usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A, usize lda) noexcept {   \
        blas2_detail::ger_portable(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, A, lda);                    \
    }                                                                                                                  \
    void gerc(MatrixLayout layout, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,    \
              usize lda) noexcept {                                                                                    \
        if (layout == MatrixLayout::ColMajor) {                                                                        \
            blas2_detail::ger_portable(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, A, lda);                \
        } else {                                                                                                       \
            blas2_detail::ger_portable(ComplexScalar<T>, false, n, m, alpha, y, incy, x, incx, A, lda);                \
        }                                                                                                              \
    }                                                                                                                  \
    void syr(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* A, usize lda) noexcept {                    \
        blas2_detail::syr_her_portable(uplo, false, false, n, alpha, x, incx, A, lda);                                 \
    }                                                                                                                  \
    void syr(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* A, usize lda) noexcept { \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::syr_her_portable(eu, false, false, n, alpha, x, incx, A, lda);                                   \
    }                                                                                                                  \
    void her(MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* A, usize lda) noexcept {                    \
        blas2_detail::syr_her_portable(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, A, lda);                   \
    }                                                                                                                  \
    void her(MatrixLayout layout, MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* A, usize lda) noexcept { \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::syr_her_portable(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, A, lda);                        \
    }                                                                                                                  \
    void syr2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,                 \
              usize lda) noexcept {                                                                                    \
        blas2_detail::syr2_her2_portable(uplo, false, false, n, alpha, x, incx, y, incy, A, lda);                      \
    }                                                                                                                  \
    void syr2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* A, usize lda) noexcept {                                                                              \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::syr2_her2_portable(eu, false, false, n, alpha, x, incx, y, incy, A, lda);                        \
    }                                                                                                                  \
    void her2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* A,                 \
              usize lda) noexcept {                                                                                    \
        blas2_detail::syr2_her2_portable(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, A, lda);           \
    }                                                                                                                  \
    void her2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* A, usize lda) noexcept {                                                                              \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::syr2_her2_portable(eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), \
                                         x, incx, y, incy, A, lda);                                                    \
    }                                                                                                                  \
    void gbmv(MatrixTranspose trans, usize m, usize n, usize kl, usize ku, T alpha, const T* A, usize lda, const T* x, \
              isize incx, T beta, T* y, isize incy) noexcept {                                                         \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::gbmv_portable(ta, ca, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);                      \
    }                                                                                                                  \
    void gbmv(MatrixLayout layout, MatrixTranspose trans, usize m, usize n, usize kl, usize ku, T alpha, const T* A,   \
              usize lda, const T* x, isize incx, T beta, T* y, isize incy) noexcept {                                  \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::gbmv_portable(ta, ca, rm ? n : m, rm ? m : n, rm ? ku : kl, rm ? kl : ku, alpha, A, lda, x,      \
                                    incx, beta, y, incy);                                                              \
    }                                                                                                                  \
    void sbmv(MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y, \
              isize incy) noexcept {                                                                                   \
        blas2_detail::sbmv_hbmv_portable(uplo, false, false, n, k, alpha, A, lda, x, incx, beta, y, incy);             \
    }                                                                                                                  \
    void sbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x,      \
              isize incx, T beta, T* y, isize incy) noexcept {                                                         \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::sbmv_hbmv_portable(eu, false, false, n, k, alpha, A, lda, x, incx, beta, y, incy);               \
    }                                                                                                                  \
    void hbmv(MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x, isize incx, T beta, T* y, \
              isize incy) noexcept {                                                                                   \
        blas2_detail::sbmv_hbmv_portable(uplo, ComplexScalar<T>, false, n, k, alpha, A, lda, x, incx, beta, y, incy);  \
    }                                                                                                                  \
    void hbmv(MatrixLayout layout, MatrixUplo uplo, usize n, usize k, T alpha, const T* A, usize lda, const T* x,      \
              isize incx, T beta, T* y, isize incy) noexcept {                                                         \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::sbmv_hbmv_portable(eu, ComplexScalar<T>, rm, n, k, alpha, A, lda, x, incx, beta, y, incy);       \
    }                                                                                                                  \
    void tbmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* A, usize lda, T* x,  \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::tbmv_portable(uplo, ta, ca, diag, n, k, A, lda, x, incx);                                        \
    }                                                                                                                  \
    void tbmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k,          \
              const T* A, usize lda, T* x, isize incx) noexcept {                                                      \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::tbmv_portable(eu, ta, ca, diag, n, k, A, lda, x, incx);                                          \
    }                                                                                                                  \
    void tbsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* A, usize lda, T* x,  \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::tbsv_portable(uplo, ta, ca, diag, n, k, A, lda, x, incx);                                        \
    }                                                                                                                  \
    void tbsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k,          \
              const T* A, usize lda, T* x, isize incx) noexcept {                                                      \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::tbsv_portable(eu, ta, ca, diag, n, k, A, lda, x, incx);                                          \
    }                                                                                                                  \
    void spmv(MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta, T* y,                    \
              isize incy) noexcept {                                                                                   \
        blas2_detail::spmv_hpmv_portable(uplo, false, false, n, alpha, Ap, x, incx, beta, y, incy);                    \
    }                                                                                                                  \
    void spmv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta,     \
              T* y, isize incy) noexcept {                                                                             \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::spmv_hpmv_portable(eu, false, false, n, alpha, Ap, x, incx, beta, y, incy);                      \
    }                                                                                                                  \
    void hpmv(MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta, T* y,                    \
              isize incy) noexcept {                                                                                   \
        blas2_detail::spmv_hpmv_portable(uplo, ComplexScalar<T>, false, n, alpha, Ap, x, incx, beta, y, incy);         \
    }                                                                                                                  \
    void hpmv(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* Ap, const T* x, isize incx, T beta,     \
              T* y, isize incy) noexcept {                                                                             \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::spmv_hpmv_portable(eu, ComplexScalar<T>, rm, n, alpha, Ap, x, incx, beta, y, incy);              \
    }                                                                                                                  \
    void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap, T* x,                     \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::tpmv_portable(uplo, ta, ca, diag, n, Ap, x, incx);                                               \
    }                                                                                                                  \
    void tpmv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap,      \
              T* x, isize incx) noexcept {                                                                             \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::tpmv_portable(eu, ta, ca, diag, n, Ap, x, incx);                                                 \
    }                                                                                                                  \
    void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap, T* x,                     \
              isize incx) noexcept {                                                                                   \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);                           \
        blas2_detail::tpsv_portable(uplo, ta, ca, diag, n, Ap, x, incx);                                               \
    }                                                                                                                  \
    void tpsv(MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* Ap,      \
              T* x, isize incx) noexcept {                                                                             \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        bool ta = false, ca = false;                                                                                   \
        blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);                                           \
        blas2_detail::tpsv_portable(eu, ta, ca, diag, n, Ap, x, incx);                                                 \
    }                                                                                                                  \
    void spr(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* Ap) noexcept {                              \
        blas2_detail::spr_hpr_portable(uplo, false, false, n, alpha, x, incx, Ap);                                     \
    }                                                                                                                  \
    void spr(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, T* Ap) noexcept {         \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::spr_hpr_portable(eu, false, false, n, alpha, x, incx, Ap);                                       \
    }                                                                                                                  \
    void hpr(MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* Ap) noexcept {                              \
        blas2_detail::spr_hpr_portable(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, Ap);                       \
    }                                                                                                                  \
    void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, R alpha, const T* x, isize incx, T* Ap) noexcept {         \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::spr_hpr_portable(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, Ap);                            \
    }                                                                                                                  \
    void spr2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* Ap) noexcept {     \
        blas2_detail::spr2_hpr2_portable(uplo, false, false, n, alpha, x, incx, y, incy, Ap);                          \
    }                                                                                                                  \
    void spr2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* Ap) noexcept {                                                                                        \
        const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);               \
        blas2_detail::spr2_hpr2_portable(eu, false, false, n, alpha, x, incx, y, incy, Ap);                            \
    }                                                                                                                  \
    void hpr2(MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy, T* Ap) noexcept {     \
        blas2_detail::spr2_hpr2_portable(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, Ap);               \
    }                                                                                                                  \
    void hpr2(MatrixLayout layout, MatrixUplo uplo, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,  \
              T* Ap) noexcept {                                                                                        \
        const bool rm = (layout == MatrixLayout::RowMajor);                                                            \
        const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;                                               \
        blas2_detail::spr2_hpr2_portable(eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), \
                                         x, incx, y, incy, Ap);                                                        \
    }

KEEL_DEFINE_BLAS2_PORTABLE_SET(f32, f32)
KEEL_DEFINE_BLAS2_PORTABLE_SET(f64, f64)
KEEL_DEFINE_BLAS2_PORTABLE_SET(c32, f32)
KEEL_DEFINE_BLAS2_PORTABLE_SET(c64, f64)

#undef KEEL_DEFINE_BLAS2_PORTABLE_SET

} // namespace keel::linalg::blas
