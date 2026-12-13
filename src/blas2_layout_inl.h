#pragma once

#include "blas1_scalar.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg/types.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg::blas2_detail {

[[nodiscard]] constexpr MatrixUplo flip_uplo(MatrixUplo u) noexcept {
    return (u == MatrixUplo::Upper) ? MatrixUplo::Lower : MatrixUplo::Upper;
}

[[nodiscard]] inline isize start_offset(usize n, isize inc) noexcept {
    return (n == 0 || inc >= 0) ? isize(0) : ((-inc) * (as<isize>(n) - 1));
}

template <typename T>
inline T conj_if(T val, bool do_conj) noexcept {
    if constexpr (ComplexScalar<T>) {
        return do_conj ? keel::conj(val) : val;
    } else {
        keel::unused(do_conj);
        return val;
    }
}

template <typename T>
inline void scale_vec(usize n, T beta, T* y, isize incy) noexcept {
    if (n == 0) return;
    const isize y_off = start_offset(n, incy);
    if (beta == T(0)) {
        if (incy == 1) {
            keel::mem_set(y, 0, n * sizeof(T));
        } else {
            for (usize i = 0; i < n; ++i) {
                y[y_off + as<isize>(i) * incy] = T(0);
            }
        }
        return;
    }
    if (beta == T(1)) return;
    if (incy == 1) {
        for (usize i = 0; i < n; ++i) y[i] *= beta;
    } else {
        for (usize i = 0; i < n; ++i) y[y_off + as<isize>(i) * incy] *= beta;
    }
}

inline void decode_trans(MatrixLayout layout, MatrixTranspose trans, bool is_complex, bool& trans_a,
                         bool& conj_a) noexcept {
    if (layout == MatrixLayout::ColMajor) {
        trans_a = (trans != MatrixTranspose::NoTrans);
        conj_a = is_complex && (trans == MatrixTranspose::ConjTrans);
    } else {
        trans_a = (trans == MatrixTranspose::NoTrans);
        conj_a = is_complex && (trans == MatrixTranspose::ConjTrans);
    }
}

// ============================================================================
// Portable Dense BLAS-2 Templates (Column-Major underlying view)
// ============================================================================

template <typename T>
void gemv_portable(bool trans_a, bool conj_a, usize m, usize n, T alpha, const T* A, usize lda, const T* x, isize incx,
                   T beta, T* y, isize incy) noexcept {
    const usize ylen = trans_a ? n : m;
    const usize xlen = trans_a ? m : n;
    if (ylen == 0) return;
    scale_vec(ylen, beta, y, incy);
    if (alpha == T(0) || xlen == 0) return;

    const isize x_off = start_offset(xlen, incx);
    const isize y_off = start_offset(ylen, incy);

    if (!trans_a) {
        for (usize j = 0; j < n; ++j) {
            const T xj = alpha * x[x_off + as<isize>(j) * incx];
            if (xj == T(0)) continue;
            const T* aj = A + j * lda;
            for (usize i = 0; i < m; ++i) {
                y[y_off + as<isize>(i) * incy] += conj_if(aj[i], conj_a) * xj;
            }
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const T* aj = A + j * lda;
            T sum = T(0);
            for (usize i = 0; i < m; ++i) {
                sum += conj_if(aj[i], conj_a) * x[x_off + as<isize>(i) * incx];
            }
            y[y_off + as<isize>(j) * incy] += alpha * sum;
        }
    }
}

template <typename T>
void symv_hemv_portable(MatrixUplo uplo, bool is_herm, bool conj_stored, usize n, T alpha, const T* A, usize lda,
                        const T* x, isize incx, T beta, T* y, isize incy) noexcept {
    if (n == 0) return;
    scale_vec(n, beta, y, incy);
    if (alpha == T(0)) return;

    const isize x_off = start_offset(n, incx);
    const isize y_off = start_offset(n, incy);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    for (usize j = 0; j < n; ++j) {
        const T temp1 = alpha * x[x_off + as<isize>(j) * incx];
        T temp2 = T(0);
        const T* aj = A + j * lda;
        const usize i_beg = is_upper ? 0 : (j + 1);
        const usize i_end = is_upper ? j : n;
        for (usize i = i_beg; i < i_end; ++i) {
            const T aij = conj_if(aj[i], is_herm && conj_stored);
            const T aji = is_herm ? conj_if(aij, true) : aij;
            y[y_off + as<isize>(i) * incy] += temp1 * aij;
            temp2 += aji * x[x_off + as<isize>(i) * incx];
        }
        T diag = aj[j];
        if constexpr (ComplexScalar<T>) {
            if (is_herm) diag = T(diag.real(), RealOf<T>(0));
        }
        y[y_off + as<isize>(j) * incy] += temp1 * diag + alpha * temp2;
    }
}

template <typename T>
void trmv_portable(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, usize n, const T* A, usize lda, T* x,
                   isize incx) noexcept {
    if (n == 0) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            for (usize j = 0; j < n; ++j) {
                const T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                for (usize i = 0; i < j; ++i) {
                    x[x_off + as<isize>(i) * incx] += temp * conj_if(aj[i], conj_a);
                }
                if (!is_unit) {
                    x[x_off + as<isize>(j) * incx] = temp * conj_if(aj[j], conj_a);
                }
            }
        } else {
            for (usize j = n; j-- > 0;) {
                const T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                for (usize i = n - 1; i > j; --i) {
                    x[x_off + as<isize>(i) * incx] += temp * conj_if(aj[i], conj_a);
                }
                if (!is_unit) {
                    x[x_off + as<isize>(j) * incx] = temp * conj_if(aj[j], conj_a);
                }
            }
        }
    } else {
        if (is_upper) {
            for (usize j = n; j-- > 0;) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                if (!is_unit) temp *= conj_if(aj[j], conj_a);
                for (usize i = j; i-- > 0;) {
                    temp += conj_if(aj[i], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                x[x_off + as<isize>(j) * incx] = temp;
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                if (!is_unit) temp *= conj_if(aj[j], conj_a);
                for (usize i = j + 1; i < n; ++i) {
                    temp += conj_if(aj[i], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                x[x_off + as<isize>(j) * incx] = temp;
            }
        }
    }
}

template <typename T>
void trsv_portable(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, usize n, const T* A, usize lda, T* x,
                   isize incx) noexcept {
    if (n == 0) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            for (usize j = n; j-- > 0;) {
                T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                if (!is_unit) temp /= conj_if(aj[j], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
                for (usize i = j; i-- > 0;) {
                    x[x_off + as<isize>(i) * incx] -= temp * conj_if(aj[i], conj_a);
                }
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                if (!is_unit) temp /= conj_if(aj[j], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
                for (usize i = j + 1; i < n; ++i) {
                    x[x_off + as<isize>(i) * incx] -= temp * conj_if(aj[i], conj_a);
                }
            }
        }
    } else {
        if (is_upper) {
            for (usize j = 0; j < n; ++j) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                for (usize i = 0; i < j; ++i) {
                    temp -= conj_if(aj[i], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                if (!is_unit) temp /= conj_if(aj[j], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
            }
        } else {
            for (usize j = n; j-- > 0;) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                for (usize i = j + 1; i < n; ++i) {
                    temp -= conj_if(aj[i], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                if (!is_unit) temp /= conj_if(aj[j], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
            }
        }
    }
}

template <typename T>
void ger_portable(bool conj_x, bool conj_y, usize m, usize n, T alpha, const T* x, isize incx, const T* y, isize incy,
                  T* A, usize lda) noexcept {
    if (m == 0 || n == 0 || alpha == T(0)) return;
    const isize x_off = start_offset(m, incx);
    const isize y_off = start_offset(n, incy);
    for (usize j = 0; j < n; ++j) {
        const T yj = alpha * conj_if(y[y_off + as<isize>(j) * incy], conj_y);
        if (yj == T(0)) continue;
        T* aj = A + j * lda;
        for (usize i = 0; i < m; ++i) {
            aj[i] += conj_if(x[x_off + as<isize>(i) * incx], conj_x) * yj;
        }
    }
}

template <typename T>
void syr_her_portable(MatrixUplo uplo, bool is_herm, bool conj_x, usize n, T alpha, const T* x, isize incx, T* A,
                      usize lda) noexcept {
    if (n == 0 || alpha == T(0)) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    for (usize j = 0; j < n; ++j) {
        const T xj_raw = conj_if(x[x_off + as<isize>(j) * incx], conj_x);
        if (xj_raw == T(0)) {
            if constexpr (ComplexScalar<T>) {
                if (is_herm) A[j + j * lda] = T(A[j + j * lda].real(), RealOf<T>(0));
            }
            continue;
        }
        const T scale = alpha * (is_herm ? conj_if(xj_raw, true) : xj_raw);
        T* aj = A + j * lda;
        if (is_upper) {
            for (usize i = 0; i < j; ++i) aj[i] += conj_if(x[x_off + as<isize>(i) * incx], conj_x) * scale;
        }
        if constexpr (ComplexScalar<T>) {
            if (is_herm) {
                const T prod = xj_raw * scale;
                aj[j] = T(aj[j].real() + prod.real(), RealOf<T>(0));
            } else {
                aj[j] += xj_raw * scale;
            }
        } else {
            aj[j] += xj_raw * scale;
        }
        if (!is_upper) {
            for (usize i = j + 1; i < n; ++i) aj[i] += conj_if(x[x_off + as<isize>(i) * incx], conj_x) * scale;
        }
    }
}

template <typename T>
void syr2_her2_portable(MatrixUplo uplo, bool is_herm, bool conj_xy, usize n, T alpha, const T* x, isize incx,
                        const T* y, isize incy, T* A, usize lda) noexcept {
    if (n == 0 || alpha == T(0)) return;
    const isize x_off = start_offset(n, incx);
    const isize y_off = start_offset(n, incy);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const T alpha_conj = is_herm ? conj_if(alpha, true) : alpha;

    for (usize j = 0; j < n; ++j) {
        const T xj = conj_if(x[x_off + as<isize>(j) * incx], conj_xy);
        const T yj = conj_if(y[y_off + as<isize>(j) * incy], conj_xy);
        if (xj == T(0) && yj == T(0)) {
            if constexpr (ComplexScalar<T>) {
                if (is_herm) A[j + j * lda] = T(A[j + j * lda].real(), RealOf<T>(0));
            }
            continue;
        }
        const T t1 = alpha * (is_herm ? conj_if(yj, true) : yj);
        const T t2 = alpha_conj * (is_herm ? conj_if(xj, true) : xj);
        T* aj = A + j * lda;
        if (is_upper) {
            for (usize i = 0; i < j; ++i) {
                const T xi = conj_if(x[x_off + as<isize>(i) * incx], conj_xy);
                const T yi = conj_if(y[y_off + as<isize>(i) * incy], conj_xy);
                aj[i] += xi * t1 + yi * t2;
            }
        }
        if constexpr (ComplexScalar<T>) {
            if (is_herm) {
                const T prod = xj * t1 + yj * t2;
                aj[j] = T(aj[j].real() + prod.real(), RealOf<T>(0));
            } else {
                aj[j] += xj * t1 + yj * t2;
            }
        } else {
            aj[j] += xj * t1 + yj * t2;
        }
        if (!is_upper) {
            for (usize i = j + 1; i < n; ++i) {
                const T xi = conj_if(x[x_off + as<isize>(i) * incx], conj_xy);
                const T yi = conj_if(y[y_off + as<isize>(i) * incy], conj_xy);
                aj[i] += xi * t1 + yi * t2;
            }
        }
    }
}

// ============================================================================
// Portable Banded BLAS-2 Templates
// ============================================================================

template <typename T>
void gbmv_portable(bool trans_a, bool conj_a, usize m, usize n, usize kl, usize ku, T alpha, const T* A, usize lda,
                   const T* x, isize incx, T beta, T* y, isize incy) noexcept {
    const usize ylen = trans_a ? n : m;
    const usize xlen = trans_a ? m : n;
    if (ylen == 0) return;
    scale_vec(ylen, beta, y, incy);
    if (alpha == T(0) || xlen == 0) return;

    const isize x_off = start_offset(xlen, incx);
    const isize y_off = start_offset(ylen, incy);

    if (!trans_a) {
        for (usize j = 0; j < n; ++j) {
            const T xj = alpha * x[x_off + as<isize>(j) * incx];
            if (xj == T(0)) continue;
            const T* aj = A + j * lda;
            const usize i_beg = (j > ku) ? (j - ku) : 0;
            const usize i_end = keel::min(m, j + kl + 1);
            for (usize i = i_beg; i < i_end; ++i) {
                y[y_off + as<isize>(i) * incy] += conj_if(aj[ku + i - j], conj_a) * xj;
            }
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const T* aj = A + j * lda;
            const usize i_beg = (j > ku) ? (j - ku) : 0;
            const usize i_end = keel::min(m, j + kl + 1);
            T sum = T(0);
            for (usize i = i_beg; i < i_end; ++i) {
                sum += conj_if(aj[ku + i - j], conj_a) * x[x_off + as<isize>(i) * incx];
            }
            y[y_off + as<isize>(j) * incy] += alpha * sum;
        }
    }
}

template <typename T>
void sbmv_hbmv_portable(MatrixUplo uplo, bool is_herm, bool conj_stored, usize n, usize k, T alpha, const T* A,
                        usize lda, const T* x, isize incx, T beta, T* y, isize incy) noexcept {
    if (n == 0) return;
    scale_vec(n, beta, y, incy);
    if (alpha == T(0)) return;

    const isize x_off = start_offset(n, incx);
    const isize y_off = start_offset(n, incy);
    const bool is_upper = (uplo == MatrixUplo::Upper);

    for (usize j = 0; j < n; ++j) {
        const T temp1 = alpha * x[x_off + as<isize>(j) * incx];
        T temp2 = T(0);
        const T* aj = A + j * lda;
        if (is_upper) {
            const usize i_beg = (j > k) ? (j - k) : 0;
            for (usize i = i_beg; i < j; ++i) {
                const T aij = conj_if(aj[k + i - j], is_herm && conj_stored);
                const T aji = is_herm ? conj_if(aij, true) : aij;
                y[y_off + as<isize>(i) * incy] += temp1 * aij;
                temp2 += aji * x[x_off + as<isize>(i) * incx];
            }
            T diag = aj[k];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            y[y_off + as<isize>(j) * incy] += temp1 * diag + alpha * temp2;
        } else {
            T diag = aj[0];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            const usize i_end = keel::min(n, j + k + 1);
            for (usize i = j + 1; i < i_end; ++i) {
                const T aij = conj_if(aj[i - j], is_herm && conj_stored);
                const T aji = is_herm ? conj_if(aij, true) : aij;
                y[y_off + as<isize>(i) * incy] += temp1 * aij;
                temp2 += aji * x[x_off + as<isize>(i) * incx];
            }
            y[y_off + as<isize>(j) * incy] += temp1 * diag + alpha * temp2;
        }
    }
}

template <typename T>
void tbmv_portable(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, usize n, usize k, const T* A, usize lda,
                   T* x, isize incx) noexcept {
    if (n == 0) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            for (usize j = 0; j < n; ++j) {
                const T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                const usize i_beg = (j > k) ? (j - k) : 0;
                for (usize i = i_beg; i < j; ++i) {
                    x[x_off + as<isize>(i) * incx] += temp * conj_if(aj[k + i - j], conj_a);
                }
                if (!is_unit) x[x_off + as<isize>(j) * incx] = temp * conj_if(aj[k], conj_a);
            }
        } else {
            for (usize j = n; j-- > 0;) {
                const T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                const usize i_end = keel::min(n, j + k + 1);
                for (usize i = i_end; --i > j;) {
                    x[x_off + as<isize>(i) * incx] += temp * conj_if(aj[i - j], conj_a);
                }
                if (!is_unit) x[x_off + as<isize>(j) * incx] = temp * conj_if(aj[0], conj_a);
            }
        }
    } else {
        if (is_upper) {
            for (usize j = n; j-- > 0;) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                if (!is_unit) temp *= conj_if(aj[k], conj_a);
                const usize i_beg = (j > k) ? (j - k) : 0;
                for (usize i = j; i-- > i_beg;) {
                    temp += conj_if(aj[k + i - j], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                x[x_off + as<isize>(j) * incx] = temp;
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                if (!is_unit) temp *= conj_if(aj[0], conj_a);
                const usize i_end = keel::min(n, j + k + 1);
                for (usize i = j + 1; i < i_end; ++i) {
                    temp += conj_if(aj[i - j], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                x[x_off + as<isize>(j) * incx] = temp;
            }
        }
    }
}

template <typename T>
void tbsv_portable(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, usize n, usize k, const T* A, usize lda,
                   T* x, isize incx) noexcept {
    if (n == 0) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            for (usize j = n; j-- > 0;) {
                T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                if (!is_unit) temp /= conj_if(aj[k], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
                const usize i_beg = (j > k) ? (j - k) : 0;
                for (usize i = j; i-- > i_beg;) {
                    x[x_off + as<isize>(i) * incx] -= temp * conj_if(aj[k + i - j], conj_a);
                }
            }
        } else {
            for (usize j = 0; j < n; ++j) {
                T temp = x[x_off + as<isize>(j) * incx];
                if (temp == T(0)) continue;
                const T* aj = A + j * lda;
                if (!is_unit) temp /= conj_if(aj[0], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
                const usize i_end = keel::min(n, j + k + 1);
                for (usize i = j + 1; i < i_end; ++i) {
                    x[x_off + as<isize>(i) * incx] -= temp * conj_if(aj[i - j], conj_a);
                }
            }
        }
    } else {
        if (is_upper) {
            for (usize j = 0; j < n; ++j) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                const usize i_beg = (j > k) ? (j - k) : 0;
                for (usize i = i_beg; i < j; ++i) {
                    temp -= conj_if(aj[k + i - j], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                if (!is_unit) temp /= conj_if(aj[k], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
            }
        } else {
            for (usize j = n; j-- > 0;) {
                const T* aj = A + j * lda;
                T temp = x[x_off + as<isize>(j) * incx];
                const usize i_end = keel::min(n, j + k + 1);
                for (usize i = j + 1; i < i_end; ++i) {
                    temp -= conj_if(aj[i - j], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                if (!is_unit) temp /= conj_if(aj[0], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
            }
        }
    }
}

// ============================================================================
// Portable Packed BLAS-2 Templates
// ============================================================================

template <typename T>
void spmv_hpmv_portable(MatrixUplo uplo, bool is_herm, bool conj_stored, usize n, T alpha, const T* Ap, const T* x,
                        isize incx, T beta, T* y, isize incy) noexcept {
    if (n == 0) return;
    scale_vec(n, beta, y, incy);
    if (alpha == T(0)) return;

    const isize x_off = start_offset(n, incx);
    const isize y_off = start_offset(n, incy);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    usize p = 0;

    if (is_upper) {
        for (usize j = 0; j < n; ++j) {
            const T temp1 = alpha * x[x_off + as<isize>(j) * incx];
            T temp2 = T(0);
            for (usize i = 0; i < j; ++i) {
                const T aij = conj_if(Ap[p + i], is_herm && conj_stored);
                const T aji = is_herm ? conj_if(aij, true) : aij;
                y[y_off + as<isize>(i) * incy] += temp1 * aij;
                temp2 += aji * x[x_off + as<isize>(i) * incx];
            }
            T diag = Ap[p + j];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            y[y_off + as<isize>(j) * incy] += temp1 * diag + alpha * temp2;
            p += j + 1;
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const T temp1 = alpha * x[x_off + as<isize>(j) * incx];
            T temp2 = T(0);
            T diag = Ap[p];
            if constexpr (ComplexScalar<T>) {
                if (is_herm) diag = T(diag.real(), RealOf<T>(0));
            }
            for (usize i = j + 1; i < n; ++i) {
                const T aij = conj_if(Ap[p + (i - j)], is_herm && conj_stored);
                const T aji = is_herm ? conj_if(aij, true) : aij;
                y[y_off + as<isize>(i) * incy] += temp1 * aij;
                temp2 += aji * x[x_off + as<isize>(i) * incx];
            }
            y[y_off + as<isize>(j) * incy] += temp1 * diag + alpha * temp2;
            p += n - j;
        }
    }
}

template <typename T>
void tpmv_portable(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, usize n, const T* Ap, T* x,
                   isize incx) noexcept {
    if (n == 0) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            usize p = 0;
            for (usize j = 0; j < n; ++j) {
                const T temp = x[x_off + as<isize>(j) * incx];
                if (temp != T(0)) {
                    for (usize i = 0; i < j; ++i) {
                        x[x_off + as<isize>(i) * incx] += temp * conj_if(Ap[p + i], conj_a);
                    }
                    if (!is_unit) x[x_off + as<isize>(j) * incx] = temp * conj_if(Ap[p + j], conj_a);
                }
                p += j + 1;
            }
        } else {
            usize p = n * (n + 1) / 2;
            for (usize j = n; j-- > 0;) {
                p -= n - j;
                const T temp = x[x_off + as<isize>(j) * incx];
                if (temp != T(0)) {
                    for (usize i = n; --i > j;) {
                        x[x_off + as<isize>(i) * incx] += temp * conj_if(Ap[p + (i - j)], conj_a);
                    }
                    if (!is_unit) x[x_off + as<isize>(j) * incx] = temp * conj_if(Ap[p], conj_a);
                }
            }
        }
    } else {
        if (is_upper) {
            usize p = n * (n + 1) / 2;
            for (usize j = n; j-- > 0;) {
                p -= j + 1;
                T temp = x[x_off + as<isize>(j) * incx];
                if (!is_unit) temp *= conj_if(Ap[p + j], conj_a);
                for (usize i = j; i-- > 0;) {
                    temp += conj_if(Ap[p + i], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                x[x_off + as<isize>(j) * incx] = temp;
            }
        } else {
            usize p = 0;
            for (usize j = 0; j < n; ++j) {
                T temp = x[x_off + as<isize>(j) * incx];
                if (!is_unit) temp *= conj_if(Ap[p], conj_a);
                for (usize i = j + 1; i < n; ++i) {
                    temp += conj_if(Ap[p + (i - j)], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                x[x_off + as<isize>(j) * incx] = temp;
                p += n - j;
            }
        }
    }
}

template <typename T>
void tpsv_portable(MatrixUplo uplo, bool trans_a, bool conj_a, MatrixDiag diag, usize n, const T* Ap, T* x,
                   isize incx) noexcept {
    if (n == 0) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);

    if (!trans_a) {
        if (is_upper) {
            usize p = n * (n + 1) / 2;
            for (usize j = n; j-- > 0;) {
                p -= j + 1;
                T temp = x[x_off + as<isize>(j) * incx];
                if (temp != T(0)) {
                    if (!is_unit) temp /= conj_if(Ap[p + j], conj_a);
                    x[x_off + as<isize>(j) * incx] = temp;
                    for (usize i = j; i-- > 0;) {
                        x[x_off + as<isize>(i) * incx] -= temp * conj_if(Ap[p + i], conj_a);
                    }
                }
            }
        } else {
            usize p = 0;
            for (usize j = 0; j < n; ++j) {
                T temp = x[x_off + as<isize>(j) * incx];
                if (temp != T(0)) {
                    if (!is_unit) temp /= conj_if(Ap[p], conj_a);
                    x[x_off + as<isize>(j) * incx] = temp;
                    for (usize i = j + 1; i < n; ++i) {
                        x[x_off + as<isize>(i) * incx] -= temp * conj_if(Ap[p + (i - j)], conj_a);
                    }
                }
                p += n - j;
            }
        }
    } else {
        if (is_upper) {
            usize p = 0;
            for (usize j = 0; j < n; ++j) {
                T temp = x[x_off + as<isize>(j) * incx];
                for (usize i = 0; i < j; ++i) {
                    temp -= conj_if(Ap[p + i], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                if (!is_unit) temp /= conj_if(Ap[p + j], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
                p += j + 1;
            }
        } else {
            usize p = n * (n + 1) / 2;
            for (usize j = n; j-- > 0;) {
                p -= n - j;
                T temp = x[x_off + as<isize>(j) * incx];
                for (usize i = j + 1; i < n; ++i) {
                    temp -= conj_if(Ap[p + (i - j)], conj_a) * x[x_off + as<isize>(i) * incx];
                }
                if (!is_unit) temp /= conj_if(Ap[p], conj_a);
                x[x_off + as<isize>(j) * incx] = temp;
            }
        }
    }
}

template <typename T>
void spr_hpr_portable(MatrixUplo uplo, bool is_herm, bool conj_x, usize n, T alpha, const T* x, isize incx,
                      T* Ap) noexcept {
    if (n == 0 || alpha == T(0)) return;
    const isize x_off = start_offset(n, incx);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    usize p = 0;

    if (is_upper) {
        for (usize j = 0; j < n; ++j) {
            const T xj = conj_if(x[x_off + as<isize>(j) * incx], conj_x);
            if (xj != T(0)) {
                const T scale = alpha * (is_herm ? conj_if(xj, true) : xj);
                for (usize i = 0; i < j; ++i) {
                    Ap[p + i] += conj_if(x[x_off + as<isize>(i) * incx], conj_x) * scale;
                }
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * scale;
                        Ap[p + j] = T(Ap[p + j].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p + j] += xj * scale;
                    }
                } else {
                    Ap[p + j] += xj * scale;
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p + j] = T(Ap[p + j].real(), RealOf<T>(0));
            }
            p += j + 1;
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const T xj = conj_if(x[x_off + as<isize>(j) * incx], conj_x);
            if (xj != T(0)) {
                const T scale = alpha * (is_herm ? conj_if(xj, true) : xj);
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * scale;
                        Ap[p] = T(Ap[p].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p] += xj * scale;
                    }
                } else {
                    Ap[p] += xj * scale;
                }
                for (usize i = j + 1; i < n; ++i) {
                    Ap[p + (i - j)] += conj_if(x[x_off + as<isize>(i) * incx], conj_x) * scale;
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p] = T(Ap[p].real(), RealOf<T>(0));
            }
            p += n - j;
        }
    }
}

template <typename T>
void spr2_hpr2_portable(MatrixUplo uplo, bool is_herm, bool conj_xy, usize n, T alpha, const T* x, isize incx,
                        const T* y, isize incy, T* Ap) noexcept {
    if (n == 0 || alpha == T(0)) return;
    const isize x_off = start_offset(n, incx);
    const isize y_off = start_offset(n, incy);
    const bool is_upper = (uplo == MatrixUplo::Upper);
    const T alpha_conj = is_herm ? conj_if(alpha, true) : alpha;
    usize p = 0;

    if (is_upper) {
        for (usize j = 0; j < n; ++j) {
            const T xj = conj_if(x[x_off + as<isize>(j) * incx], conj_xy);
            const T yj = conj_if(y[y_off + as<isize>(j) * incy], conj_xy);
            if (xj != T(0) || yj != T(0)) {
                const T t1 = alpha * (is_herm ? conj_if(yj, true) : yj);
                const T t2 = alpha_conj * (is_herm ? conj_if(xj, true) : xj);
                for (usize i = 0; i < j; ++i) {
                    const T xi = conj_if(x[x_off + as<isize>(i) * incx], conj_xy);
                    const T yi = conj_if(y[y_off + as<isize>(i) * incy], conj_xy);
                    Ap[p + i] += xi * t1 + yi * t2;
                }
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * t1 + yj * t2;
                        Ap[p + j] = T(Ap[p + j].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p + j] += xj * t1 + yj * t2;
                    }
                } else {
                    Ap[p + j] += xj * t1 + yj * t2;
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p + j] = T(Ap[p + j].real(), RealOf<T>(0));
            }
            p += j + 1;
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const T xj = conj_if(x[x_off + as<isize>(j) * incx], conj_xy);
            const T yj = conj_if(y[y_off + as<isize>(j) * incy], conj_xy);
            if (xj != T(0) || yj != T(0)) {
                const T t1 = alpha * (is_herm ? conj_if(yj, true) : yj);
                const T t2 = alpha_conj * (is_herm ? conj_if(xj, true) : xj);
                if constexpr (ComplexScalar<T>) {
                    if (is_herm) {
                        const T prod = xj * t1 + yj * t2;
                        Ap[p] = T(Ap[p].real() + prod.real(), RealOf<T>(0));
                    } else {
                        Ap[p] += xj * t1 + yj * t2;
                    }
                } else {
                    Ap[p] += xj * t1 + yj * t2;
                }
                for (usize i = j + 1; i < n; ++i) {
                    const T xi = conj_if(x[x_off + as<isize>(i) * incx], conj_xy);
                    const T yi = conj_if(y[y_off + as<isize>(i) * incy], conj_xy);
                    Ap[p + (i - j)] += xi * t1 + yi * t2;
                }
            } else if constexpr (ComplexScalar<T>) {
                if (is_herm) Ap[p] = T(Ap[p].real(), RealOf<T>(0));
            }
            p += n - j;
        }
    }
}

} // namespace keel::linalg::blas2_detail
