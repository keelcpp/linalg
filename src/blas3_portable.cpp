#include "keel/array.h"
#include "keel/core.h"
#include "keel/complex.h"
#include "keel/math.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg {

template <typename T>
static constexpr bool is_complex_type_v = false;
template <typename U>
constexpr bool is_complex_type_v<keel::Complex<U>> = true;

// Basic portable GEMM implementation
template <typename T>
void gemm_portable(MatrixTranspose transa, MatrixTranspose transb,
                   keel::usize m, keel::usize n, keel::usize k,
                   T alpha, const T *A, keel::usize lda,
                   const T *B, keel::usize ldb,
                   T beta, T *C, keel::usize ldc)
{
    if (m == 0 || n == 0) return;

    if (k == 0 || alpha == T(0)) {
        if (beta == T(0)) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) C[i + j * ldc] = T(0);
            }
        } else if (beta != T(1)) {
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < m; ++i) C[i + j * ldc] *= beta;
            }
        }
        return;
    }

    const bool notransa = (transa == MatrixTranspose::NoTrans);
    const bool notransb = (transb == MatrixTranspose::NoTrans);
    const bool conj_a   = (transa == MatrixTranspose::ConjTrans);
    const bool conj_b   = (transb == MatrixTranspose::ConjTrans);

    constexpr keel::usize kParallelThreshold = 32;
    const keel::usize work_units = keel::linalg::linalg_detail::gemm_work_units<T>(m, n, k);
    const keel::u32 req_t = (work_units >= 2000000) ? keel::linalg::linalg_detail::effective_threads(n, kParallelThreshold) : 1u;
    keel::Atomic<keel::usize> active_threads{0};
    auto eval_cols = [&](keel::usize j_start, keel::usize j_end) {
        active_threads.fetch_add(1, keel::MemoryOrder::Relaxed);
        for (keel::usize j = j_start; j < j_end; ++j) {
            for (keel::usize i = 0; i < m; ++i) {
                T sum = T(0);
                if (notransa && notransb) {
                    for (keel::usize p = 0; p < k; ++p) sum += A[i + p * lda] * B[p + j * ldb];
                } else if (!notransa && notransb) {
                    for (keel::usize p = 0; p < k; ++p) {
                        T a_val = A[p + i * lda];
                        if constexpr (is_complex_type_v<T>) { if (conj_a) a_val = keel::conj(a_val); }
                        sum += a_val * B[p + j * ldb];
                    }
                } else if (notransa && !notransb) {
                    for (keel::usize p = 0; p < k; ++p) {
                        T b_val = B[j + p * ldb];
                        if constexpr (is_complex_type_v<T>) { if (conj_b) b_val = keel::conj(b_val); }
                        sum += A[i + p * lda] * b_val;
                    }
                } else {
                    for (keel::usize p = 0; p < k; ++p) {
                        T a_val = A[p + i * lda];
                        T b_val = B[j + p * ldb];
                        if constexpr (is_complex_type_v<T>) {
                            if (conj_a) a_val = keel::conj(a_val);
                            if (conj_b) b_val = keel::conj(b_val);
                        }
                        sum += a_val * b_val;
                    }
                }
                if (beta == T(0)) {
                    C[i + j * ldc] = alpha * sum;
                } else {
                    C[i + j * ldc] = beta * C[i + j * ldc] + alpha * sum;
                }
            }
        }
    };
    if (req_t > 1u) {
        keel::linalg::linalg_detail::parallel_for(n, kParallelThreshold, eval_cols);
    } else {
        eval_cols(0, n);
    }

    // Update global atomic for test determinism check
    keel::linalg::linalg_detail::g_last_gemm_threads_used.store(active_threads.load());
}

namespace blas {

void gemm(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
          f32 alpha, const f32 *A, keel::usize lda,
          const f32 *B, keel::usize ldb,
          f32 beta, f32 *C, keel::usize ldc) noexcept
{
    gemm_portable(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
          f64 alpha, const f64 *A, keel::usize lda,
          const f64 *B, keel::usize ldb,
          f64 beta, f64 *C, keel::usize ldc) noexcept
{
    gemm_portable(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
          keel::c32 alpha, const keel::c32 *A, keel::usize lda,
          const keel::c32 *B, keel::usize ldb,
          keel::c32 beta, keel::c32 *C, keel::usize ldc) noexcept
{
    gemm_portable(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
          keel::c64 alpha, const keel::c64 *A, keel::usize lda,
          const keel::c64 *B, keel::usize ldb,
          keel::c64 beta, keel::c64 *C, keel::usize ldc) noexcept
{
    gemm_portable(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
static void gemm_layout_portable(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb,
                                 keel::usize m, keel::usize n, keel::usize k,
                                 T alpha, const T *A, keel::usize lda,
                                 const T *B, keel::usize ldb,
                                 T beta, T *C, keel::usize ldc) noexcept
{
    if (layout == MatrixLayout::ColMajor) {
        gemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        gemm(transb, transa, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc);
    }
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
          keel::usize k, f32 alpha, const f32 *A, keel::usize lda, const f32 *B, keel::usize ldb, f32 beta, f32 *C,
          keel::usize ldc) noexcept
{
    gemm_layout_portable(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
          keel::usize k, f64 alpha, const f64 *A, keel::usize lda, const f64 *B, keel::usize ldb, f64 beta, f64 *C,
          keel::usize ldc) noexcept
{
    gemm_layout_portable(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
          keel::usize k, keel::c32 alpha, const keel::c32 *A, keel::usize lda, const keel::c32 *B, keel::usize ldb,
          keel::c32 beta, keel::c32 *C, keel::usize ldc) noexcept
{
    gemm_layout_portable(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

void gemm(MatrixLayout layout, MatrixTranspose transa, MatrixTranspose transb, keel::usize m, keel::usize n,
          keel::usize k, keel::c64 alpha, const keel::c64 *A, keel::usize lda, const keel::c64 *B, keel::usize ldb,
          keel::c64 beta, keel::c64 *C, keel::usize ldc) noexcept
{
    gemm_layout_portable(layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename C>
static bool lu_panel_cplx_portable(C *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    using R = RealOf<C>;
    const auto cabs1 = [](const C& z) noexcept { return keel::abs(z.real()) + keel::abs(z.imag()); };
    const keel::usize k_lim = linalg_detail::linalg_min(m, n);
    for (keel::usize j = 0; j < k_lim; ++j) {
        keel::usize pivot = j;
        R pmax = cabs1(A[j + j * lda]);

        for (keel::usize i = j + 1; i < m; ++i) {
            const R v = cabs1(A[i + j * lda]);
            if (v > pmax) { pmax = v; pivot = i; }
        }

        if (pmax == R(0)) return false;
        piv[j] = as<keel::i32>(pivot + offset_row);
        if (pivot != j) {
            for (keel::usize col = 0; col < n; ++col) {
                keel::swap(A[j + col * lda], A[pivot + col * lda]);
            }
        }

        const C diag = A[j + j * lda];
        const C inv_pivot = C(R(1), R(0)) / diag;
        for (keel::usize i = j + 1; i < m; ++i) {
            A[i + j * lda] *= inv_pivot;
        }

        for (keel::usize col = j + 1; col < n; ++col) {
            const C f = A[j + col * lda];
            if (f.real() == R(0) && f.imag() == R(0)) continue;

            C *col_ptr = A + col * lda;
            const C *l_col = A + j * lda;

            keel::usize i = j + 1;
            for (; i + 4 <= m; i += 4) {
                col_ptr[i + 0] -= l_col[i + 0] * f;
                col_ptr[i + 1] -= l_col[i + 1] * f;
                col_ptr[i + 2] -= l_col[i + 2] * f;
                col_ptr[i + 3] -= l_col[i + 3] * f;
            }
            for (; i < m; ++i) {
                col_ptr[i] -= l_col[i] * f;
            }
        }
    }
    return true;
}

template <typename R>
static bool lu_panel_real_portable(R *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    const keel::usize k_lim = linalg_detail::linalg_min(m, n);
    for (keel::usize j = 0; j < k_lim; ++j) {
        keel::usize pivot = j;
        R pmax = keel::abs(A[j + j * lda]);

        for (keel::usize i = j + 1; i < m; ++i) {
            const R v = keel::abs(A[i + j * lda]);
            if (v > pmax) {
                pmax = v;
                pivot = i;
            }
        }

        if (pmax == R(0)) return false;

        piv[j] = as<keel::i32>(pivot + offset_row);

        if (pivot != j) {
            for (keel::usize col = 0; col < n; ++col) {
                keel::swap(A[j + col * lda], A[pivot + col * lda]);
            }
        }

        const R inv_pivot = R(1) / A[j + j * lda];
        for (keel::usize i = j + 1; i < m; ++i) {
            A[i + j * lda] *= inv_pivot;
            const R f = A[i + j * lda];
            for (keel::usize col = j + 1; col < n; ++col) {
                A[i + col * lda] -= f * A[j + col * lda];
            }
        }
    }
    return true;
}

bool lu_panel(keel::f32 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    return lu_panel_real_portable(A, lda, piv, m, n, offset_row);
}

bool lu_panel(keel::f64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    return lu_panel_real_portable(A, lda, piv, m, n, offset_row);
}

bool lu_panel(keel::c32 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    return lu_panel_cplx_portable(A, lda, piv, m, n, offset_row);
}

bool lu_panel(keel::c64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n, keel::usize offset_row) noexcept
{
    return lu_panel_cplx_portable(A, lda, piv, m, n, offset_row);
}

} // namespace blas

namespace linalg_detail {

void solve_lu_tiny_complex(usize n, usize nrhs, const c64 *LU, const c64 *inv_diag, const usize *perm,
                           const c64 *B, usize ldb, c64 *X, usize ldx) noexcept
{
    c64 col_buf[8];
    for (usize j = 0; j < nrhs; ++j) {
        const c64 *bcol = B + j * ldb;
        for (usize r = 0; r < n; ++r) {
            col_buf[r] = bcol[perm[r]];
        }
        for (usize k = 0; k < n; ++k) {
            const c64 xk = col_buf[k];
            for (usize i = k + 1; i < n; ++i) {
                col_buf[i] -= LU[i + k * n] * xk;
            }
        }
        for (usize k = n; k-- > 0;) {
            const c64 xk = col_buf[k] * inv_diag[k];
            col_buf[k] = xk;
            for (usize i = 0; i < k; ++i) {
                col_buf[i] -= LU[i + k * n] * xk;
            }
        }
        c64 *xcol = X + j * ldx;
        for (usize r = 0; r < n; ++r) {
            xcol[r] = col_buf[r];
        }
    }
}

} // namespace linalg_detail

} // namespace keel::linalg