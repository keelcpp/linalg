#include "blas2_layout_inl.h"
#include "keel/linalg/blas2.h"

namespace keel::linalg::blas {

template <LinalgScalar T>
void gemv(
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    blas2_detail::gemv_portable(false, false, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void gemv(
    MatrixTranspose trans,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::gemv_portable(ta, ca, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void gemv(
    MatrixLayout layout,
    MatrixTranspose trans,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    const usize rm = (layout == MatrixLayout::ColMajor) ? m : n;
    const usize rn = (layout == MatrixLayout::ColMajor) ? n : m;
    blas2_detail::gemv_portable(ta, ca, rm, rn, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void symv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    blas2_detail::symv_hemv_portable(uplo, false, false, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void symv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::symv_hemv_portable(eu, false, false, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hemv(
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    blas2_detail::symv_hemv_portable(uplo, ComplexScalar<T>, false, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hemv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::symv_hemv_portable(eu, ComplexScalar<T>, rm, n, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void trmv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::trmv_portable(uplo, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void trmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::trmv_portable(eu, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void trsv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::trsv_portable(uplo, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void trsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::trsv_portable(eu, ta, ca, diag, n, a, lda, x, incx);
}

template <LinalgScalar T>
void ger(
    usize m, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    blas2_detail::ger_portable(false, false, m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void ger(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        blas2_detail::ger_portable(false, false, m, n, alpha, x, incx, y, incy, a, lda);
    } else {
        blas2_detail::ger_portable(false, false, n, m, alpha, y, incy, x, incx, a, lda);
    }
}

template <LinalgScalar T>
void geru(
    usize m, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    ger(m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void geru(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    ger(layout, m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void gerc(
    usize m, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    blas2_detail::ger_portable(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void gerc(
    MatrixLayout layout,
    usize m,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        blas2_detail::ger_portable(false, ComplexScalar<T>, m, n, alpha, x, incx, y, incy, a, lda);
    } else {
        blas2_detail::ger_portable(ComplexScalar<T>, false, n, m, alpha, y, incy, x, incx, a, lda);
    }
}

template <LinalgScalar T>
void syr(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* a, usize lda) noexcept {
    blas2_detail::syr_her_portable(uplo, false, false, n, alpha, x, incx, a, lda);
}

template <LinalgScalar T>
void syr(
    MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* a, usize lda
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::syr_her_portable(eu, false, false, n, alpha, x, incx, a, lda);
}

template <LinalgScalar T>
void her(MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* a, usize lda) noexcept {
    blas2_detail::syr_her_portable(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, a, lda);
}

template <LinalgScalar T>
void her(
    MatrixLayout layout, MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* a, usize lda
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::syr_her_portable(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, a, lda);
}

template <LinalgScalar T>
void syr2(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    blas2_detail::syr2_her2_portable(uplo, false, false, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void syr2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::syr2_her2_portable(eu, false, false, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void her2(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* a, usize lda
) noexcept {
    blas2_detail::syr2_her2_portable(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, a, lda);
}

template <LinalgScalar T>
void her2(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* x,
    isize incx,
    const T* y,
    isize incy,
    T* a,
    usize lda
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::syr2_her2_portable(
        eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), x, incx, y, incy, a, lda
    );
}

template <LinalgScalar T>
void gbmv(
    MatrixTranspose trans,
    usize m,
    usize n,
    usize kl,
    usize ku,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::gbmv_portable(ta, ca, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void gbmv(
    MatrixLayout layout,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize kl,
    usize ku,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::gbmv_portable(
        ta, ca, rm ? n : m, rm ? m : n, rm ? ku : kl, rm ? kl : ku, alpha, a, lda, x, incx, beta, y, incy
    );
}

template <LinalgScalar T>
void sbmv(
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    blas2_detail::sbmv_hbmv_portable(uplo, false, false, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void sbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::sbmv_hbmv_portable(eu, false, false, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hbmv(
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    blas2_detail::sbmv_hbmv_portable(uplo, ComplexScalar<T>, false, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    usize k,
    ScalarOf<T> alpha,
    const T* a,
    usize lda,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::sbmv_hbmv_portable(eu, ComplexScalar<T>, rm, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void tbmv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tbmv_portable(uplo, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void tbmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tbmv_portable(eu, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void tbsv(
    MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize k, const T* a, usize lda, T* x, isize incx
) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tbsv_portable(uplo, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void tbsv(
    MatrixLayout layout,
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize k,
    const T* a,
    usize lda,
    T* x,
    isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tbsv_portable(eu, ta, ca, diag, n, k, a, lda, x, incx);
}

template <LinalgScalar T>
void spmv(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* ap, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy
) noexcept {
    blas2_detail::spmv_hpmv_portable(uplo, false, false, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void spmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::spmv_hpmv_portable(eu, false, false, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hpmv(
    MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* ap, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy
) noexcept {
    blas2_detail::spmv_hpmv_portable(uplo, ComplexScalar<T>, false, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void hpmv(
    MatrixLayout layout,
    MatrixUplo uplo,
    usize n,
    ScalarOf<T> alpha,
    const T* ap,
    const T* x,
    isize incx,
    ScalarOf<T> beta,
    T* y,
    isize incy
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::spmv_hpmv_portable(eu, ComplexScalar<T>, rm, n, alpha, ap, x, incx, beta, y, incy);
}

template <LinalgScalar T>
void tpmv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tpmv_portable(uplo, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void tpmv(
    MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tpmv_portable(eu, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void tpsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx) noexcept {
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(MatrixLayout::ColMajor, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tpsv_portable(uplo, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void tpsv(
    MatrixLayout layout, MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* ap, T* x, isize incx
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    bool ta = false;
    bool ca = false;
    blas2_detail::decode_trans(layout, trans, ComplexScalar<T>, ta, ca);
    blas2_detail::tpsv_portable(eu, ta, ca, diag, n, ap, x, incx);
}

template <LinalgScalar T>
void spr(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    blas2_detail::spr_hpr_portable(uplo, false, false, n, alpha, x, incx, ap);
}

template <LinalgScalar T>
void spr(MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::spr_hpr_portable(eu, false, false, n, alpha, x, incx, ap);
}

template <LinalgScalar T>
void hpr(MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    blas2_detail::spr_hpr_portable(uplo, ComplexScalar<T>, false, n, T(alpha), x, incx, ap);
}

template <LinalgScalar T>
void hpr(MatrixLayout layout, MatrixUplo uplo, usize n, RealOf<T> alpha, const T* x, isize incx, T* ap) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::spr_hpr_portable(eu, ComplexScalar<T>, rm, n, T(alpha), x, incx, ap);
}

template <LinalgScalar T>
void spr2(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap) noexcept {
    blas2_detail::spr2_hpr2_portable(uplo, false, false, n, alpha, x, incx, y, incy, ap);
}

template <LinalgScalar T>
void spr2(
    MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap
) noexcept {
    const MatrixUplo eu = (layout == MatrixLayout::ColMajor) ? uplo : blas2_detail::flip_uplo(uplo);
    blas2_detail::spr2_hpr2_portable(eu, false, false, n, alpha, x, incx, y, incy, ap);
}

template <LinalgScalar T>
void hpr2(MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap) noexcept {
    blas2_detail::spr2_hpr2_portable(uplo, ComplexScalar<T>, false, n, alpha, x, incx, y, incy, ap);
}

template <LinalgScalar T>
void hpr2(
    MatrixLayout layout, MatrixUplo uplo, usize n, ScalarOf<T> alpha, const T* x, isize incx, const T* y, isize incy, T* ap
) noexcept {
    const bool rm = (layout == MatrixLayout::RowMajor);
    const MatrixUplo eu = rm ? blas2_detail::flip_uplo(uplo) : uplo;
    blas2_detail::spr2_hpr2_portable(
        eu, ComplexScalar<T>, rm, n, blas2_detail::conj_if(alpha, rm && ComplexScalar<T>), x, incx, y, incy, ap
    );
}

template void gemv<f32>(usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gemv<f64>(usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gemv<c32>(usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gemv<c64>(usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void gemv<f32>(MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gemv<f64>(MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gemv<c32>(MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gemv<c64>(MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void gemv<f32>(MatrixLayout, MatrixTranspose, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gemv<f64>(MatrixLayout, MatrixTranspose, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gemv<c32>(MatrixLayout, MatrixTranspose, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gemv<c64>(MatrixLayout, MatrixTranspose, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void symv<f32>(MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void symv<f64>(MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void symv<c32>(MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void symv<c64>(MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void symv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void symv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void symv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void symv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hemv<f32>(MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hemv<f64>(MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hemv<c32>(MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hemv<c64>(MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hemv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hemv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hemv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hemv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void trmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void trmv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trmv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trmv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trmv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void trsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void trsv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, usize, f32*, isize) noexcept;
template void trsv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, usize, f64*, isize) noexcept;
template void trsv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, usize, c32*, isize) noexcept;
template void trsv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, usize, c64*, isize) noexcept;

template void ger<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void ger<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void ger<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void ger<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void ger<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void ger<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void ger<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void ger<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void geru<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void geru<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void geru<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void geru<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void geru<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void geru<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void geru<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void geru<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void gerc<f32>(usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void gerc<f64>(usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void gerc<c32>(usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void gerc<c64>(usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void gerc<f32>(MatrixLayout, usize, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void gerc<f64>(MatrixLayout, usize, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void gerc<c32>(MatrixLayout, usize, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void gerc<c64>(MatrixLayout, usize, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void syr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void syr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void syr<c32>(MatrixUplo, usize, c32, const c32*, isize, c32*, usize) noexcept;
template void syr<c64>(MatrixUplo, usize, c64, const c64*, isize, c64*, usize) noexcept;

template void syr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void syr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void syr<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, c32*, usize) noexcept;
template void syr<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, c64*, usize) noexcept;

template void her<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void her<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void her<c32>(MatrixUplo, usize, f32, const c32*, isize, c32*, usize) noexcept;
template void her<c64>(MatrixUplo, usize, f64, const c64*, isize, c64*, usize) noexcept;

template void her<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*, usize) noexcept;
template void her<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*, usize) noexcept;
template void her<c32>(MatrixLayout, MatrixUplo, usize, f32, const c32*, isize, c32*, usize) noexcept;
template void her<c64>(MatrixLayout, MatrixUplo, usize, f64, const c64*, isize, c64*, usize) noexcept;

template void syr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void syr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void syr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void syr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void syr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void syr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void syr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void syr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void her2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void her2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void her2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void her2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void her2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*, usize) noexcept;
template void her2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*, usize) noexcept;
template void her2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*, usize) noexcept;
template void her2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*, usize) noexcept;

template void gbmv<f32>(MatrixTranspose, usize, usize, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gbmv<f64>(MatrixTranspose, usize, usize, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gbmv<c32>(MatrixTranspose, usize, usize, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gbmv<c64>(MatrixTranspose, usize, usize, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void gbmv<f32>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void gbmv<f64>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void gbmv<c32>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void gbmv<c64>(MatrixLayout, MatrixTranspose, usize, usize, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void sbmv<f32>(MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void sbmv<f64>(MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void sbmv<c32>(MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void sbmv<c64>(MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void sbmv<f32>(MatrixLayout, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void sbmv<f64>(MatrixLayout, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void sbmv<c32>(MatrixLayout, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void sbmv<c64>(MatrixLayout, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hbmv<f32>(MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hbmv<f64>(MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hbmv<c32>(MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hbmv<c64>(MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void hbmv<f32>(MatrixLayout, MatrixUplo, usize, usize, f32, const f32*, usize, const f32*, isize, f32, f32*, isize) noexcept;
template void hbmv<f64>(MatrixLayout, MatrixUplo, usize, usize, f64, const f64*, usize, const f64*, isize, f64, f64*, isize) noexcept;
template void hbmv<c32>(MatrixLayout, MatrixUplo, usize, usize, c32, const c32*, usize, const c32*, isize, c32, c32*, isize) noexcept;
template void hbmv<c64>(MatrixLayout, MatrixUplo, usize, usize, c64, const c64*, usize, const c64*, isize, c64, c64*, isize) noexcept;

template void tbmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void tbmv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbmv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbmv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbmv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void tbsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void tbsv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, isize) noexcept;
template void tbsv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, isize) noexcept;
template void tbsv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, isize) noexcept;
template void tbsv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, isize) noexcept;

template void spmv<f32>(MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void spmv<f64>(MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void spmv<c32>(MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void spmv<c64>(MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void spmv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void spmv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void spmv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void spmv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void hpmv<f32>(MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void hpmv<f64>(MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void hpmv<c32>(MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void hpmv<c64>(MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void hpmv<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, const f32*, isize, f32, f32*, isize) noexcept;
template void hpmv<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, const f64*, isize, f64, f64*, isize) noexcept;
template void hpmv<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, const c32*, isize, c32, c32*, isize) noexcept;
template void hpmv<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, const c64*, isize, c64, c64*, isize) noexcept;

template void tpmv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpmv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpmv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpmv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void tpmv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpmv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpmv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpmv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void tpsv<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpsv<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpsv<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpsv<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void tpsv<f32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f32*, f32*, isize) noexcept;
template void tpsv<f64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const f64*, f64*, isize) noexcept;
template void tpsv<c32>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c32*, c32*, isize) noexcept;
template void tpsv<c64>(MatrixLayout, MatrixUplo, MatrixTranspose, MatrixDiag, usize, const c64*, c64*, isize) noexcept;

template void spr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void spr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void spr<c32>(MatrixUplo, usize, c32, const c32*, isize, c32*) noexcept;
template void spr<c64>(MatrixUplo, usize, c64, const c64*, isize, c64*) noexcept;

template void spr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void spr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void spr<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, c32*) noexcept;
template void spr<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, c64*) noexcept;

template void hpr<f32>(MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void hpr<f64>(MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void hpr<c32>(MatrixUplo, usize, f32, const c32*, isize, c32*) noexcept;
template void hpr<c64>(MatrixUplo, usize, f64, const c64*, isize, c64*) noexcept;

template void hpr<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, f32*) noexcept;
template void hpr<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, f64*) noexcept;
template void hpr<c32>(MatrixLayout, MatrixUplo, usize, f32, const c32*, isize, c32*) noexcept;
template void hpr<c64>(MatrixLayout, MatrixUplo, usize, f64, const c64*, isize, c64*) noexcept;

template void spr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void spr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void spr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void spr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

template void spr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void spr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void spr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void spr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

template void hpr2<f32>(MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void hpr2<f64>(MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void hpr2<c32>(MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void hpr2<c64>(MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

template void hpr2<f32>(MatrixLayout, MatrixUplo, usize, f32, const f32*, isize, const f32*, isize, f32*) noexcept;
template void hpr2<f64>(MatrixLayout, MatrixUplo, usize, f64, const f64*, isize, const f64*, isize, f64*) noexcept;
template void hpr2<c32>(MatrixLayout, MatrixUplo, usize, c32, const c32*, isize, const c32*, isize, c32*) noexcept;
template void hpr2<c64>(MatrixLayout, MatrixUplo, usize, c64, const c64*, isize, const c64*, isize, c64*) noexcept;

} // namespace keel::linalg::blas
