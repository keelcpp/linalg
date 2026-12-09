#include "keel/algo.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/sysinfo.h"
#include "blas1_scalar.h"
#include "linalg_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;

void set_num_threads(u32 num_threads) noexcept {
    linalg_detail::g_configured_threads.store(num_threads, MemoryOrder::Relaxed);
}

u32 get_num_threads() noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    const u32 cfg = linalg_detail::g_configured_threads.load(MemoryOrder::Relaxed);
    return (cfg == 0u) ? keel::sys_physical_cpu_count() : cfg;
#else
    return 1u;
#endif
}

usize last_gemm_threads_used() noexcept {
    return linalg_detail::g_last_gemm_threads_used.load();
}

namespace blas {

// ============================================================================
// BLAS Level 1: Strided Dispatch & Givens Generators
// ============================================================================

template <LinalgScalar T>
void swap(usize n, T* x, isize incx, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { swap(n, x, y); return; }
    blas1_scalar::swap_strided(n, x, incx, y, incy);
}

template <LinalgScalar T>
void copy(usize n, const T* x, isize incx, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { copy(n, x, y); return; }
    blas1_scalar::copy_strided(n, x, incx, y, incy);
}

template <LinalgScalar T>
void scal(usize n, T alpha, T* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, isize incx, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpy(n, alpha, x, y); return; }
    blas1_scalar::axpy_strided(n, alpha, x, incx, y, incy);
}

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, isize incx, C* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpyc(n, alpha, x, y); return; }
    blas1_scalar::axpyc_strided(n, alpha, x, incx, y, incy);
}

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpby(n, alpha, x, beta, y); return; }
    blas1_scalar::axpby_strided(n, alpha, x, incx, beta, y, incy);
}

template <RealScalar R>
R dot(usize n, const R* x, isize incx, const R* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dot(n, x, y);
    return blas1_scalar::dot_strided(n, x, incx, y, incy);
}

f64 dsdot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dsdot(n, x, y);
    return blas1_scalar::dsdot_strided(n, x, incx, y, incy);
}

f32 sdsdot(usize n, f32 sb, const f32* x, const f32* y) noexcept {
    return as<f32>(as<f64>(sb) + dsdot(n, x, y));
}

f32 sdsdot(usize n, f32 sb, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    return as<f32>(as<f64>(sb) + dsdot(n, x, incx, y, incy));
}

template <ComplexScalar C>
C dotc(usize n, const C* x, isize incx, const C* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotc(n, x, y);
    return blas1_scalar::dot_complex_strided<C, true>(n, x, incx, y, incy);
}

template <ComplexScalar C>
C dotu(usize n, const C* x, isize incx, const C* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotu(n, x, y);
    return blas1_scalar::dot_complex_strided<C, false>(n, x, incx, y, incy);
}

template <LinalgScalar T>
RealOf<T> nrm2(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return nrm2(n, x);
    return blas1_scalar::nrm2_strided(n, x, incx);
}

template <LinalgScalar T>
RealOf<T> asum(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return asum(n, x);
    return blas1_scalar::asum_strided(n, x, incx);
}

template <LinalgScalar T>
RealOf<T> sum(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return sum(n, x);
    return blas1_scalar::sum_strided(n, x, incx);
}

template <LinalgScalar T>
usize iamax(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return iamax(n, x);
    return blas1_scalar::iamax_strided(n, x, incx);
}

template <LinalgScalar T>
usize iamin(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return iamin(n, x);
    return blas1_scalar::iamin_strided(n, x, incx);
}

template <LinalgScalar T>
RealOf<T> amax(usize n, const T* x) noexcept {
    return (n == 0) ? RealOf<T>{0} : blas1_scalar::norm1(x[iamax(n, x)]);
}

template <LinalgScalar T>
RealOf<T> amax(usize n, const T* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return RealOf<T>{0};
    return blas1_scalar::norm1(x[as<isize>(iamax(n, x, incx)) * incx]);
}

template <LinalgScalar T>
RealOf<T> amin(usize n, const T* x) noexcept {
    return (n == 0) ? RealOf<T>{0} : blas1_scalar::norm1(x[iamin(n, x)]);
}

template <LinalgScalar T>
RealOf<T> amin(usize n, const T* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return RealOf<T>{0};
    return blas1_scalar::norm1(x[as<isize>(iamin(n, x, incx)) * incx]);
}

template <RealScalar R>
void rotg(R& a, R& b, R& c, R& s) noexcept {
    blas1_scalar::rotg_real(a, b, c, s);
}

template <ComplexScalar C>
void rotg(C& a, C b, RealOf<C>& c, C& s) noexcept {
    blas1_scalar::rotg_complex(a, b, c, s);
}

template <LinalgScalar T>
void rot(usize n, T* x, isize incx, T* y, isize incy, RealOf<T> c, T s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

template <ComplexScalar C>
void rot(usize n, C* x, isize incx, C* y, isize incy, RealOf<C> c, RealOf<C> s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

template <RealScalar R>
void rotmg(R& d1, R& d2, R& x1, R y1, R* param) noexcept {
    blas1_scalar::rotmg_real(d1, d2, x1, y1, param);
}

template <RealScalar R>
void rotm(usize n, R* x, isize incx, R* y, isize incy, const R* param) noexcept {
    if (incx == 1 && incy == 1) { rotm(n, x, y, param); return; }
    blas1_scalar::rotm_strided(n, x, incx, y, incy, param);
}

template void swap<f32>(usize, f32*, isize, f32*, isize) noexcept;
template void swap<f64>(usize, f64*, isize, f64*, isize) noexcept;
template void swap<c32>(usize, c32*, isize, c32*, isize) noexcept;
template void swap<c64>(usize, c64*, isize, c64*, isize) noexcept;

template void copy<f32>(usize, const f32*, isize, f32*, isize) noexcept;
template void copy<f64>(usize, const f64*, isize, f64*, isize) noexcept;
template void copy<c32>(usize, const c32*, isize, c32*, isize) noexcept;
template void copy<c64>(usize, const c64*, isize, c64*, isize) noexcept;

template void scal<f32>(usize, f32, f32*, isize) noexcept;
template void scal<f64>(usize, f64, f64*, isize) noexcept;
template void scal<c32>(usize, c32, c32*, isize) noexcept;
template void scal<c64>(usize, c64, c64*, isize) noexcept;
template void scal<c32>(usize, f32, c32*, isize) noexcept;
template void scal<c64>(usize, f64, c64*, isize) noexcept;

template void axpy<f32>(usize, f32, const f32*, isize, f32*, isize) noexcept;
template void axpy<f64>(usize, f64, const f64*, isize, f64*, isize) noexcept;
template void axpy<c32>(usize, c32, const c32*, isize, c32*, isize) noexcept;
template void axpy<c64>(usize, c64, const c64*, isize, c64*, isize) noexcept;

template void axpyc<c32>(usize, c32, const c32*, isize, c32*, isize) noexcept;
template void axpyc<c64>(usize, c64, const c64*, isize, c64*, isize) noexcept;

template void axpby<f32>(usize, f32, const f32*, isize, f32, f32*, isize) noexcept;
template void axpby<f64>(usize, f64, const f64*, isize, f64, f64*, isize) noexcept;
template void axpby<c32>(usize, c32, const c32*, isize, c32, c32*, isize) noexcept;
template void axpby<c64>(usize, c64, const c64*, isize, c64, c64*, isize) noexcept;

template f32 dot<f32>(usize, const f32*, isize, const f32*, isize) noexcept;
template f64 dot<f64>(usize, const f64*, isize, const f64*, isize) noexcept;

template c32 dotc<c32>(usize, const c32*, isize, const c32*, isize) noexcept;
template c64 dotc<c64>(usize, const c64*, isize, const c64*, isize) noexcept;

template c32 dotu<c32>(usize, const c32*, isize, const c32*, isize) noexcept;
template c64 dotu<c64>(usize, const c64*, isize, const c64*, isize) noexcept;

template f32 nrm2<f32>(usize, const f32*, isize) noexcept;
template f64 nrm2<f64>(usize, const f64*, isize) noexcept;
template f32 nrm2<c32>(usize, const c32*, isize) noexcept;
template f64 nrm2<c64>(usize, const c64*, isize) noexcept;

template f32 asum<f32>(usize, const f32*, isize) noexcept;
template f64 asum<f64>(usize, const f64*, isize) noexcept;
template f32 asum<c32>(usize, const c32*, isize) noexcept;
template f64 asum<c64>(usize, const c64*, isize) noexcept;

template f32 sum<f32>(usize, const f32*, isize) noexcept;
template f64 sum<f64>(usize, const f64*, isize) noexcept;
template f32 sum<c32>(usize, const c32*, isize) noexcept;
template f64 sum<c64>(usize, const c64*, isize) noexcept;

template usize iamax<f32>(usize, const f32*, isize) noexcept;
template usize iamax<f64>(usize, const f64*, isize) noexcept;
template usize iamax<c32>(usize, const c32*, isize) noexcept;
template usize iamax<c64>(usize, const c64*, isize) noexcept;

template usize iamin<f32>(usize, const f32*, isize) noexcept;
template usize iamin<f64>(usize, const f64*, isize) noexcept;
template usize iamin<c32>(usize, const c32*, isize) noexcept;
template usize iamin<c64>(usize, const c64*, isize) noexcept;

template f32 amax<f32>(usize, const f32*) noexcept;
template f64 amax<f64>(usize, const f64*) noexcept;
template f32 amax<c32>(usize, const c32*) noexcept;
template f64 amax<c64>(usize, const c64*) noexcept;

template f32 amax<f32>(usize, const f32*, isize) noexcept;
template f64 amax<f64>(usize, const f64*, isize) noexcept;
template f32 amax<c32>(usize, const c32*, isize) noexcept;
template f64 amax<c64>(usize, const c64*, isize) noexcept;

template f32 amin<f32>(usize, const f32*) noexcept;
template f64 amin<f64>(usize, const f64*) noexcept;
template f32 amin<c32>(usize, const c32*) noexcept;
template f64 amin<c64>(usize, const c64*) noexcept;

template f32 amin<f32>(usize, const f32*, isize) noexcept;
template f64 amin<f64>(usize, const f64*, isize) noexcept;
template f32 amin<c32>(usize, const c32*, isize) noexcept;
template f64 amin<c64>(usize, const c64*, isize) noexcept;

template void rotg<f32>(f32&, f32&, f32&, f32&) noexcept;
template void rotg<f64>(f64&, f64&, f64&, f64&) noexcept;
template void rotg<c32>(c32&, c32, f32&, c32&) noexcept;
template void rotg<c64>(c64&, c64, f64&, c64&) noexcept;

template void rot<f32>(usize, f32*, isize, f32*, isize, f32, f32) noexcept;
template void rot<f64>(usize, f64*, isize, f64*, isize, f64, f64) noexcept;
template void rot<c32>(usize, c32*, isize, c32*, isize, f32, c32) noexcept;
template void rot<c64>(usize, c64*, isize, c64*, isize, f64, c64) noexcept;
template void rot<c32>(usize, c32*, isize, c32*, isize, f32, f32) noexcept;
template void rot<c64>(usize, c64*, isize, c64*, isize, f64, f64) noexcept;

template void rotmg<f32>(f32&, f32&, f32&, f32, f32*) noexcept;
template void rotmg<f64>(f64&, f64&, f64&, f64, f64*) noexcept;

template void rotm<f32>(usize, f32*, isize, f32*, isize, const f32*) noexcept;
template void rotm<f64>(usize, f64*, isize, f64*, isize, const f64*) noexcept;

void transpose_pages_bytes_3d(
    const void* src,
    void* dst,
    usize rows,
    usize cols,
    usize pages,
    usize elem_size
) noexcept {
    if (src == nullptr || dst == nullptr || rows == 0u || cols == 0u || pages == 0u || elem_size == 0u) {
        return;
    }
    if (pages == 1u) {
        transpose_bytes_2d(src, dst, rows, cols, elem_size);
        return;
    }
    const auto* s = static_cast<const u8*>(src);
    auto* d = static_cast<u8*>(dst);
    const usize page_elems = rows * cols;
    const usize page_bytes = page_elems * elem_size;
    const usize thresh = (pages >= 2u && pages * page_elems >= 16384u) ? usize{1} : (pages + usize{1});
    linalg_detail::parallel_for(pages, thresh, [=](usize p0, usize p1) noexcept {
        for (usize p = p0; p < p1; ++p) {
            transpose_bytes_2d(s + p * page_bytes, d + p * page_bytes, rows, cols, elem_size);
        }
    });
}

template <ComplexScalar C>
void transpose_pages_complex_3d(
    const C* src,
    C* dst,
    usize rows,
    usize cols,
    usize pages,
    bool conjugate
) noexcept {
    if (src == nullptr || dst == nullptr || rows == 0u || cols == 0u || pages == 0u) {
        return;
    }
    if (pages == 1u) {
        transpose_complex_2d<C>(src, dst, rows, cols, conjugate);
        return;
    }
    const usize page_elems = rows * cols;
    const usize thresh = (pages >= 2u && page_elems * pages >= 16384u) ? usize{1} : (pages + usize{1});
    linalg_detail::parallel_for(pages, thresh, [=](usize p0, usize p1) noexcept {
        for (usize p = p0; p < p1; ++p) {
            transpose_complex_2d<C>(src + p * page_elems, dst + p * page_elems, rows, cols, conjugate);
        }
    });
}

template void transpose_pages_complex_3d<c32>(const c32*, c32*, usize, usize, usize, bool) noexcept;
template void transpose_pages_complex_3d<c64>(const c64*, c64*, usize, usize, usize, bool) noexcept;

namespace {

template <LinalgScalar T>
constexpr T unit_val(u32 v) noexcept {
    using R = RealOf<T>;
    if constexpr (ComplexScalar<T>) {
        return T(as<R>(v), as<R>(0));
    } else {
        return as<T>(v);
    }
}

template <LinalgScalar T>
inline T dot_batched_scalar(
    const T* xp,
    isize incx,
    MatrixTranspose trans_a,
    const T* yp,
    isize incy,
    MatrixTranspose trans_b,
    usize k
) noexcept {
    if constexpr (ComplexScalar<T>) {
        const bool conj_x = (trans_a == MatrixTranspose::ConjTrans);
        const bool conj_y = (trans_b == MatrixTranspose::ConjTrans);
        if (!conj_x && !conj_y) return blas::dotu<T>(k, xp, incx, yp, incy);
        if (conj_x && !conj_y) return blas::dotc<T>(k, xp, incx, yp, incy);
        if (!conj_x && conj_y) return blas::dotc<T>(k, yp, incy, xp, incx);
        return keel::conj(blas::dotu<T>(k, xp, incx, yp, incy));
    } else {
        (void)trans_a;
        (void)trans_b;
        return blas::dot<T>(k, xp, incx, yp, incy);
    }
}

template <LinalgScalar T>
void run_batched_page_matmul(
    const T* xp,
    usize lda,
    MatrixTranspose trans_a,
    const T* yp,
    usize ldb,
    MatrixTranspose trans_b,
    T* zp,
    usize ldc,
    usize m,
    usize n,
    usize k
) noexcept {
    const isize incx = as<isize>((trans_a == MatrixTranspose::NoTrans) ? lda : usize{1});
    const isize incy = as<isize>((trans_b == MatrixTranspose::NoTrans) ? usize{1} : ldb);
    if (m == 1u && n == 1u) {
        zp[0] = dot_batched_scalar<T>(xp, incx, trans_a, yp, incy, trans_b, k);
        return;
    }
    const T one = unit_val<T>(1u);
    const T zero = unit_val<T>(0u);
    if (m == 1u && trans_b == MatrixTranspose::NoTrans && ldc == 1u) {
        if constexpr (ComplexScalar<T>) {
            if (trans_a == MatrixTranspose::ConjTrans) {
                keel::ArenaTemp scratch = keel::get_scratch();
                auto x_conj = scratch.alloc_slice<T>(k);
                for (usize i = 0u; i < k; ++i) {
                    x_conj[i] = keel::conj(xp[i * as<usize>(incx)]);
                }
                blas::gemv<T>(MatrixTranspose::Trans, k, n, one, yp, ldb, x_conj.data(), 1, zero, zp, 1);
                return;
            }
        }
        blas::gemv<T>(MatrixTranspose::Trans, k, n, one, yp, ldb, xp, incx, zero, zp, 1);
        return;
    }
    if (n == 1u && trans_b != MatrixTranspose::ConjTrans) {
        const usize a_rows = (trans_a == MatrixTranspose::NoTrans) ? m : k;
        const usize a_cols = (trans_a == MatrixTranspose::NoTrans) ? k : m;
        blas::gemv<T>(trans_a, a_rows, a_cols, one, xp, lda, yp, incy, zero, zp, 1);
        return;
    }
    blas::gemm<T>(trans_a, trans_b, m, n, k, one, xp, lda, yp, ldb, zero, zp, ldc);
}

} // namespace

template <LinalgScalar T>
void gemm_batched_nd(
    MatrixTranspose trans_a,
    MatrixTranspose trans_b,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    ArrayRef<usize> a_batch,
    const T* b,
    usize ldb,
    ArrayRef<usize> b_batch,
    T* c,
    usize ldc,
    ArrayRef<usize> out_batch
) noexcept {
    constexpr usize kMaxBatchRank = 32u;
    if (a == nullptr || b == nullptr || c == nullptr || m == 0u || n == 0u) {
        return;
    }
    const usize nb = out_batch.size();
    if (a_batch.size() != nb || b_batch.size() != nb || nb > kMaxBatchRank) {
        return;
    }

    usize batch_n = 1u;
    for (usize i = 0u; i < nb; ++i) {
        batch_n *= out_batch[i];
    }
    if (batch_n == 0u) {
        return;
    }

    const usize c_page_stride = ldc * n;
    if (k == 0u) {
        const T zero = unit_val<T>(0u);
        for (usize p = 0u; p < batch_n; ++p) {
            T* cp = c + p * c_page_stride;
            for (usize j = 0u; j < n; ++j) {
                keel::fill_n(cp + j * ldc, m, zero);
            }
        }
        return;
    }

    if (nb == 0u) {
        run_batched_page_matmul<T>(a, lda, trans_a, b, ldb, trans_b, c, ldc, m, n, k);
        return;
    }

    const usize a_col_dim = (trans_a == MatrixTranspose::NoTrans) ? k : m;
    const usize b_col_dim = (trans_b == MatrixTranspose::NoTrans) ? n : k;
    const usize a_page_stride = lda * a_col_dim;
    const usize b_page_stride = ldb * b_col_dim;

    usize a_batch_stride[kMaxBatchRank]{};
    usize b_batch_stride[kMaxBatchRank]{};
    usize sa = 1u;
    usize sb = 1u;
    for (usize i = 0u; i < nb; ++i) {
        a_batch_stride[i] = sa;
        b_batch_stride[i] = sb;
        sa *= a_batch[i];
        sb *= b_batch[i];
    }

    const usize per_page_work = m * n * k;
    const usize elem_scale = ComplexScalar<T> ? usize{4} : usize{1};
    const bool inner_parallel = (n >= 32u && per_page_work * elem_scale >= 131072u);
    const bool parallel_pages = (batch_n >= 2u) &&
        (batch_n * per_page_work * elem_scale >= 8192u) &&
        (batch_n >= 8u || !inner_parallel);

    auto exec_range = [&](usize p0, usize p1) noexcept {
        for (usize p = p0; p < p1; ++p) {
            usize tmp = p;
            usize a_off = 0u;
            usize b_off = 0u;
            for (usize i = 0u; i < nb; ++i) {
                const usize ob = out_batch[i];
                const usize coord = tmp % ob;
                tmp /= ob;
                if (a_batch[i] != 1u) a_off += coord * a_batch_stride[i];
                if (b_batch[i] != 1u) b_off += coord * b_batch_stride[i];
            }
            run_batched_page_matmul<T>(
                a + a_off * a_page_stride, lda, trans_a,
                b + b_off * b_page_stride, ldb, trans_b,
                c + p * c_page_stride, ldc,
                m, n, k);
        }
    };

    if (parallel_pages) {
        linalg_detail::parallel_for(batch_n, 1u, exec_range);
    } else {
        exec_range(0u, batch_n);
    }
}

template void gemm_batched_nd<f32>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const f32*, usize, ArrayRef<usize>, const f32*, usize, ArrayRef<usize>, f32*, usize, ArrayRef<usize>
) noexcept;
template void gemm_batched_nd<f64>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const f64*, usize, ArrayRef<usize>, const f64*, usize, ArrayRef<usize>, f64*, usize, ArrayRef<usize>
) noexcept;
template void gemm_batched_nd<c32>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const c32*, usize, ArrayRef<usize>, const c32*, usize, ArrayRef<usize>, c32*, usize, ArrayRef<usize>
) noexcept;
template void gemm_batched_nd<c64>(
    MatrixTranspose, MatrixTranspose, usize, usize, usize,
    const c64*, usize, ArrayRef<usize>, const c64*, usize, ArrayRef<usize>, c64*, usize, ArrayRef<usize>
) noexcept;

template <LinalgScalar T>
void matmul_mul_sum_dim(
    const T* a,
    const T* b,
    const T* c,
    T* out,
    usize m,
    usize k,
    usize n,
    i32 dim
) noexcept {
    if (a == nullptr || b == nullptr || c == nullptr || out == nullptr || m == 0u || n == 0u) {
        return;
    }
    const T one = unit_val<T>(1u);
    const T zero = unit_val<T>(0u);
    if (k == 0u) {
        const usize out_len = (dim == 2) ? m : n;
        keel::fill_n(out, out_len, zero);
        return;
    }

    if (dim == 2) {
        const usize row_blk = keel::min<usize>(m, keel::clamp<usize>((m + 7u) / 8u, usize{1024}, usize{4096}));
        const usize num_blocks = (m + row_blk - 1u) / row_blk;
        linalg_detail::parallel_for(num_blocks, 1u, [&](usize b0, usize b1) noexcept {
            keel::ArenaTemp scratch = keel::get_scratch();
            auto panel = scratch.alloc_slice<T>(row_blk * n);
            for (usize bi = b0; bi < b1; ++bi) {
                const usize r0 = bi * row_blk;
                const usize blk_m = keel::min<usize>(row_blk, m - r0);
                blas::gemm<T>(
                    MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                    blk_m, n, k,
                    one, a + r0, m, b, k, zero, panel.data(), blk_m);
                keel::fill_n(out + r0, blk_m, zero);
                for (usize j = 0u; j < n; ++j) {
                    const T* pj = panel.data() + j * blk_m;
                    const T* cj = c + j * m + r0;
                    for (usize i = 0u; i < blk_m; ++i) {
                        out[r0 + i] += pj[i] * cj[i];
                    }
                }
            }
        });
        return;
    }

    const usize col_blk = keel::min<usize>(n, usize{32});
    const usize num_blocks = (n + col_blk - 1u) / col_blk;
    linalg_detail::parallel_for(num_blocks, 1u, [&](usize b0, usize b1) noexcept {
        keel::ArenaTemp scratch = keel::get_scratch();
        auto panel = scratch.alloc_slice<T>(m * col_blk);
        for (usize bi = b0; bi < b1; ++bi) {
            const usize c0 = bi * col_blk;
            const usize blk_n = keel::min<usize>(col_blk, n - c0);
            blas::gemm<T>(
                MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                m, blk_n, k,
                one, a, m, b + c0 * k, k, zero, panel.data(), m);
            for (usize j = 0u; j < blk_n; ++j) {
                const T* pj = panel.data() + j * m;
                const T* cj = c + (c0 + j) * m;
                T s = zero;
                for (usize i = 0u; i < m; ++i) {
                    s += pj[i] * cj[i];
                }
                out[c0 + j] = s;
            }
        }
    });
}

template void matmul_mul_sum_dim<f32>(
    const f32*, const f32*, const f32*, f32*, usize, usize, usize, i32
) noexcept;
template void matmul_mul_sum_dim<f64>(
    const f64*, const f64*, const f64*, f64*, usize, usize, usize, i32
) noexcept;
template void matmul_mul_sum_dim<c32>(
    const c32*, const c32*, const c32*, c32*, usize, usize, usize, i32
) noexcept;
template void matmul_mul_sum_dim<c64>(
    const c64*, const c64*, const c64*, c64*, usize, usize, usize, i32
) noexcept;

} // namespace blas

} // namespace keel::linalg
