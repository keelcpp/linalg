#include "eigen_internal.h"
#include "keel/algo.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;

namespace {

using eig_detail::conj_val;
using eig_detail::kIsComplex;
using eig_detail::one_val;
using eig_detail::zero_val;

[[nodiscard]] [[maybe_unused]] bool is_finite_scalar(f64 v) noexcept {
    return keel::is_finite(v);
}

[[nodiscard]] bool is_finite_scalar(const c64& v) noexcept {
    return keel::is_finite(v.real()) && keel::is_finite(v.imag());
}

[[nodiscard]] f64 det_sign_from_piv(ArrayRef<i32> piv, usize n) noexcept {
    i32 sign = 1;
    for (usize k = 0u; k < n; ++k) {
        if (piv[k] != as<i32>(k)) sign = -sign;
    }
    return as<f64>(sign);
}

[[nodiscard]] f64 default_rank_tol_val(usize m, usize n, f64 sigma_max, bool want_single) noexcept {
    const f64 u = want_single ? as<f64>(keel::ulp(as<f32>(sigma_max))) : keel::ulp(sigma_max);
    return as<f64>(linalg_detail::linalg_max(m, n)) * u;
}

struct EigsOrderItem {
    c64 val;
    usize idx;
};

void sort_eigs_indices(Array<EigsOrderItem>& items, usize k, EigsSigmaMode mode, c64 shift) {
    keel::stable_sort(items.begin(), items.end(), [&](const EigsOrderItem& a, const EigsOrderItem& b) {
        const bool fa = is_finite_scalar(a.val);
        const bool fb = is_finite_scalar(b.val);
        if (fa != fb) return fa;
        if (!fa) return false;
        switch (mode) {
        case EigsSigmaMode::LargestAbs:
            return keel::abs(a.val) > keel::abs(b.val);
        case EigsSigmaMode::SmallestAbs:
            return keel::abs(a.val) < keel::abs(b.val);
        case EigsSigmaMode::LargestReal:
        case EigsSigmaMode::BothEndsReal:
            return a.val.real() > b.val.real();
        case EigsSigmaMode::SmallestReal:
            return a.val.real() < b.val.real();
        case EigsSigmaMode::Shift:
            return keel::abs(a.val - shift) < keel::abs(b.val - shift);
        }
        return keel::abs(a.val) > keel::abs(b.val);
    });

    if (mode == EigsSigmaMode::BothEndsReal && k > 1u && items.size() > 1u) {
        usize num_finite = 0u;
        while (num_finite < items.size() && is_finite_scalar(items[num_finite].val)) {
            ++num_finite;
        }
        if (num_finite > 1u) {
            SmallArray<EigsOrderItem, 64> reordered;
            reordered.reserve(items.size());
            usize lo = 0u;
            usize hi = num_finite - 1u;
            while (lo <= hi && reordered.size() < k) {
                reordered.push_back(items[lo++]);
                if (lo <= hi && reordered.size() < k) {
                    reordered.push_back(items[hi--]);
                }
            }
            for (usize i = 0u; i < reordered.size(); ++i) {
                items[i] = reordered[i];
            }
        }
    }
}

template <typename T>
void polyeig_build_companion_impl(
    ArrayRef<T> packed_coeffs,
    usize n,
    usize degree,
    MatRef<T> ak_inv,
    MutMatRef<T> companion_out
) noexcept {
    const usize N = degree * n;
    T* Ld = companion_out.data();
    keel::fill_n(Ld, N * N, zero_val<T>());

    for (usize i = 0u; i + 1u < degree; ++i) {
        for (usize r = 0u; r < n; ++r) {
            Ld[(i * n + r) + ((i + 1u) * n + r) * N] = one_val<T>();
        }
    }
    const usize nn = n * n;
    const T* Akid = ak_inv.data();
    for (usize i = 0u; i < degree; ++i) {
        const T* Aid = packed_coeffs.data() + i * nn;
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                   n, n, n, T(-1.0), Akid, n, Aid, n, zero_val<T>(),
                   Ld + (degree - 1u) * n + (i * n) * N, N);
    }
}

template <typename T>
void polyeig_extract_ve_impl(MatRef<T> v_big, MatRef<T> d_big, usize n,
                             MutMatRef<T> v_out, MutArrayRef<T> e_out) noexcept {
    const usize N = d_big.rows();
    T* Vd = v_out.data();
    T* ed = e_out.data();
    const T* Vbd = v_big.data();
    const T* Dbd = d_big.data();
    for (usize j = 0u; j < N; ++j) {
        ed[j] = Dbd[j + j * N];
        keel::copy_n(Vbd + j * N, n, Vd + j * n);
    }
}

template <typename T>
void dot_2d_impl(MatRef<T> a, MatRef<T> b, usize axis, MutArrayRef<T> out) noexcept {
    const usize H = a.rows();
    const usize W = a.cols();
    const T* av = a.data();
    const T* bv = b.data();
    T* od = out.data();
    if (axis == 0u) {
        const usize thresh = (H * W >= 32768u && W >= 2u) ? 2u : (W + 1u);
        linalg_detail::parallel_for(W, thresh, [=](usize j0, usize j1) {
            for (usize j = j0; j < j1; ++j) {
                T s = zero_val<T>();
                for (usize i = 0u; i < H; ++i) {
                    s += conj_val(av[j * H + i]) * bv[j * H + i];
                }
                od[j] = s;
            }
        });
    } else {
        for (usize i = 0u; i < H; ++i) {
            T s = zero_val<T>();
            for (usize j = 0u; j < W; ++j) {
                s += conj_val(av[j * H + i]) * bv[j * H + i];
            }
            od[i] = s;
        }
    }
}

template <typename T>
void cross_2d_impl(MatRef<T> a, MatRef<T> b, usize axis, MutMatRef<T> out) noexcept {
    const usize nr = a.rows();
    const usize nc = a.cols();
    const T* ad = a.data();
    const T* bd = b.data();
    T* od = out.data();
    if (axis == 0u) {
        for (usize c = 0u; c < nc; ++c) {
            const usize base = c * 3u;
            const T a0 = ad[base], a1 = ad[base + 1u], a2 = ad[base + 2u];
            const T b0 = bd[base], b1 = bd[base + 1u], b2 = bd[base + 2u];
            od[base]      = a1 * b2 - a2 * b1;
            od[base + 1u] = a2 * b0 - a0 * b2;
            od[base + 2u] = a0 * b1 - a1 * b0;
        }
    } else {
        for (usize r = 0u; r < nr; ++r) {
            const T a0 = ad[r], a1 = ad[r + nr], a2 = ad[r + 2u * nr];
            const T b0 = bd[r], b1 = bd[r + nr], b2 = bd[r + 2u * nr];
            od[r]           = a1 * b2 - a2 * b1;
            od[r + nr]      = a2 * b0 - a0 * b2;
            od[r + 2u * nr] = a0 * b1 - a1 * b0;
        }
    }
}

template <typename T>
Error batch_mldivide_impl(
    ArrayRef<T> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<T> b_pages,
    usize nrhs,
    usize pages_b,
    MutArrayRef<T> out_pages,
    Allocator* alloc
) {
    const usize pages = (pages_a > pages_b) ? pages_a : pages_b;
    const usize a_stride = m * n;
    const usize b_stride = m * nrhs;
    const usize o_stride = n * nrhs;
    if (pages == 0u || n == 0u || nrhs == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    for (usize p = 0u; p < pages; ++p) {
        const T* ap = a_pages.data() + ((pages_a == 1u) ? 0u : p) * a_stride;
        const T* bp = b_pages.data() + ((pages_b == 1u) ? 0u : p) * b_stride;
        T* xp = out_pages.data() + p * o_stride;
        if (!lapack::la_solve(m, n, nrhs, ap, m, bp, m, xp, n, scratch.allocator())) {
            return Error{ErrorCode::Singular};
        }
    }
    return Error::ok();
}

template <typename T>
Error batch_mrdivide_impl(
    ArrayRef<T> a_pages,
    usize ma,
    usize na,
    usize pages_a,
    ArrayRef<T> b_pages,
    usize mb,
    usize pages_b,
    MutArrayRef<T> out_pages,
    Allocator* alloc
) {
    const usize pages = (pages_a > pages_b) ? pages_a : pages_b;
    const usize a_stride = ma * na;
    const usize b_stride = mb * na;
    const usize o_stride = ma * mb;
    if (pages == 0u || ma == 0u || mb == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> ap_t(na * ma, zero_val<T>(), scratch.allocator());
    Array<T> bp_t(na * mb, zero_val<T>(), scratch.allocator());
    Array<T> x_t(mb * ma, zero_val<T>(), scratch.allocator());

    for (usize p = 0u; p < pages; ++p) {
        const T* ap = a_pages.data() + ((pages_a == 1u) ? 0u : p) * a_stride;
        const T* bp = b_pages.data() + ((pages_b == 1u) ? 0u : p) * b_stride;
        for (usize j = 0u; j < na; ++j) {
            for (usize i = 0u; i < ma; ++i) ap_t[j + i * na] = ap[i + j * ma];
            for (usize i = 0u; i < mb; ++i) bp_t[j + i * na] = bp[i + j * mb];
        }
        if (!lapack::la_solve(na, mb, ma, bp_t.data(), na, ap_t.data(), na, x_t.data(), mb, scratch.allocator())) {
            return Error{ErrorCode::Singular};
        }
        T* op = out_pages.data() + p * o_stride;
        for (usize j = 0u; j < mb; ++j) {
            for (usize i = 0u; i < ma; ++i) op[i + j * ma] = x_t[j + i * mb];
        }
    }
    return Error::ok();
}

template <typename T>
Error batch_pagenorm_impl(
    ArrayRef<T> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 p,
    bool is_fro,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    const usize stride = m * n;
    ArenaTemp scratch = get_scratch(alloc);
    const usize min_mn = linalg_detail::linalg_min(m, n);
    Array<T> u_tmp(m * m, zero_val<T>(), scratch.allocator());
    Array<T> v_tmp(n * n, zero_val<T>(), scratch.allocator());
    Array<f64> sigma(min_mn, 0.0, scratch.allocator());

    for (usize pp = 0u; pp < pages; ++pp) {
        if (m == 0u || n == 0u) {
            out_pages[pp] = 0.0;
            continue;
        }
        const MatRef<T> pg({a_pages.data() + pp * stride, stride}, m, n);
        if (!is_fro && (m == 1u || n == 1u)) {
            out_pages[pp] = vector_p_norm(ArrayRef<T>(pg.data(), stride), p);
            continue;
        }
        if (is_fro) {
            out_pages[pp] = matrix_norm_fro(pg);
        } else if (keel::is_inf(p) && p > 0.0) {
            out_pages[pp] = matrix_norm_inf(pg);
        } else if (p == 1.0) {
            out_pages[pp] = matrix_norm_1(pg);
        } else if (p == 2.0) {
            keel::discard(svd_full(pg, MutMatRef<T>({u_tmp.data(), m * m}, m, m),
                                   MutArrayRef<f64>(sigma.data(), min_mn),
                                   MutMatRef<T>({v_tmp.data(), n * n}, n, n),
                                   scratch.allocator()));
            out_pages[pp] = sigma[0];
        } else {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    return Error::ok();
}

} // namespace

bool sym_matfun_reconstruct(
    MatRef<f64> v,
    MatRef<f64> d_mat,
    FunctionRef<f64(f64)> fn,
    MutMatRef<f64> out,
    f64& bad_eig_out,
    Allocator* alloc
) {
    const usize n = d_mat.rows();
    if (n == 0u) return true;
    const f64* vd = v.data();
    const f64* dd = d_mat.data();
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> vfd(n * n, 0.0, scratch.allocator());
    for (usize k = 0u; k < n; ++k) {
        const f64 e = dd[k + k * n];
        const f64 fe = fn(e);
        if (!keel::is_finite(fe)) {
            bad_eig_out = e;
            return false;
        }
        for (usize i = 0u; i < n; ++i) {
            vfd[i + k * n] = vd[i + k * n] * fe;
        }
    }
    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::Trans,
               n, n, n, 1.0, vfd.data(), n, vd, n, 0.0, out.data(), n);
    return true;
}

bool try_sqrtm_2x2_real(MatRef<f64> a, MutMatRef<f64> out) noexcept {
    if (a.rows() != 2u || a.cols() != 2u || out.rows() != 2u || out.cols() != 2u) {
        return false;
    }
    const f64* ad = a.data();
    const f64 a00 = ad[0], a10 = ad[1], a01 = ad[2], a11 = ad[3];
    if (!keel::is_finite(a00) || !keel::is_finite(a01) || !keel::is_finite(a10) || !keel::is_finite(a11)) {
        return false;
    }
    const f64 det = a00 * a11 - a01 * a10;
    if (det < 0.0) return false;
    const f64 s = keel::sqrt(det);
    const f64 tau = a00 + a11 + 2.0 * s;
    if (!(tau > 0.0)) return false;
    const f64 inv_t = 1.0 / keel::sqrt(tau);
    f64* o = out.data();
    o[0] = (a00 + s) * inv_t;
    o[1] = a10 * inv_t;
    o[2] = a01 * inv_t;
    o[3] = (a11 + s) * inv_t;
    return true;
}

bool is_all_finite(ArrayRef<f64> a) noexcept {
    for (usize i = 0u; i < a.size(); ++i) {
        if (!keel::is_finite(a[i])) return false;
    }
    return true;
}

bool is_all_finite(ArrayRef<c64> a) noexcept {
    for (usize i = 0u; i < a.size(); ++i) {
        if (!is_finite_scalar(a[i])) return false;
    }
    return true;
}

f64 matrix_trace(MatRef<f64> a) noexcept {
    const usize m = a.rows();
    const usize k = linalg_detail::linalg_min(m, a.cols());
    const f64* p = a.data();
    f64 s = 0.0;
    for (usize i = 0u; i < k; ++i) s += p[i + i * m];
    return s;
}

c64 matrix_trace(MatRef<c64> a) noexcept {
    const usize m = a.rows();
    const usize k = linalg_detail::linalg_min(m, a.cols());
    const c64* p = a.data();
    c64 s(0.0, 0.0);
    for (usize i = 0u; i < k; ++i) s += p[i + i * m];
    return s;
}

f64 det_from_lu(MatRef<f64> lu, ArrayRef<i32> piv) noexcept {
    const usize n = lu.rows();
    const f64* d = lu.data();
    f64 prod = det_sign_from_piv(piv, n);
    for (usize i = 0u; i < n; ++i) prod *= d[i + i * n];
    return prod;
}

c64 det_from_lu(MatRef<c64> lu, ArrayRef<i32> piv) noexcept {
    const usize n = lu.rows();
    const c64* d = lu.data();
    c64 prod(det_sign_from_piv(piv, n), 0.0);
    for (usize i = 0u; i < n; ++i) prod *= d[i + i * n];
    return prod;
}

usize count_above(ArrayRef<f64> vals, f64 cutoff) noexcept {
    usize r = 0u;
    for (usize i = 0u; i < vals.size(); ++i) {
        if (vals[i] > cutoff) ++r;
    }
    return r;
}

void conj_transpose_square(MatRef<f64> a, MutMatRef<f64> out) noexcept {
    const usize k = a.rows();
    const f64* s = a.data();
    f64* d = out.data();
    for (usize col = 0u; col < k; ++col) {
        for (usize row = 0u; row < k; ++row) d[row + col * k] = s[col + row * k];
    }
}

void conj_transpose_square(MatRef<c64> a, MutMatRef<c64> out) noexcept {
    const usize k = a.rows();
    const c64* s = a.data();
    c64* d = out.data();
    for (usize col = 0u; col < k; ++col) {
        for (usize row = 0u; row < k; ++row) d[row + col * k] = keel::conj(s[col + row * k]);
    }
}

usize cholesky_upper_checked(MatRef<f64> a, MutMatRef<f64> r_out) noexcept {
    const usize n = a.rows();
    return detail::cholesky_upper(a.data(), r_out.data(), n);
}

usize cholesky_upper_checked(MatRef<c64> a, MutMatRef<c64> r_out) noexcept {
    const usize n = a.rows();
    const c64* ad = a.data();
    c64* r = r_out.data();
    keel::fill_n(r, n * n, c64(0.0, 0.0));
    for (usize j = 0u; j < n; ++j) {
        c64 s = ad[j + j * n];
        for (usize k = 0u; k < j; ++k) s -= keel::norm(r[k + j * n]);
        if (s.real() <= 0.0 || keel::abs(s.imag()) > 1e-12 * (1.0 + keel::abs(s.real()))) {
            return j + 1u;
        }
        const f64 diag = keel::sqrt(s.real());
        r[j + j * n] = c64(diag, 0.0);
        const c64 inv_diag = c64(1.0 / diag, 0.0);
        for (usize i = j + 1u; i < n; ++i) {
            c64 t = ad[j + i * n];
            const c64 a_ji = ad[i + j * n];
            if (keel::abs(t - keel::conj(a_ji)) > 1e-12 * (1.0 + keel::abs(t))) {
                return j + 1u;
            }
            for (usize k = 0u; k < j; ++k) {
                t -= keel::conj(r[k + j * n]) * r[k + i * n];
            }
            r[j + i * n] = t * inv_diag;
        }
    }
    return 0u;
}

void cross_2d(MatRef<f64> a, MatRef<f64> b, usize axis, MutMatRef<f64> out) noexcept {
    cross_2d_impl(a, b, axis, out);
}

void cross_2d(MatRef<c64> a, MatRef<c64> b, usize axis, MutMatRef<c64> out) noexcept {
    cross_2d_impl(a, b, axis, out);
}

void cross_2d_saturating(MatRef<f64> a, MatRef<f64> b, usize axis, f64 lo, f64 hi, MutMatRef<f64> out) noexcept {
    const usize nr = a.rows();
    const usize nc = a.cols();
    const f64* ad = a.data();
    const f64* bd = b.data();
    f64* od = out.data();
    auto sat = [lo, hi](f64 v) noexcept {
        v = keel::round(v);
        return v < lo ? lo : (v > hi ? hi : v);
    };
    auto comp = [&](f64 p, f64 q, f64 r, f64 s) noexcept {
        return sat(sat(p * q) - sat(r * s));
    };
    if (axis == 0u) {
        for (usize c = 0u; c < nc; ++c) {
            const usize base = c * 3u;
            const f64 a0 = ad[base], a1 = ad[base + 1u], a2 = ad[base + 2u];
            const f64 b0 = bd[base], b1 = bd[base + 1u], b2 = bd[base + 2u];
            od[base]      = comp(a1, b2, a2, b1);
            od[base + 1u] = comp(a2, b0, a0, b2);
            od[base + 2u] = comp(a0, b1, a1, b0);
        }
    } else {
        for (usize r = 0u; r < nr; ++r) {
            const f64 a0 = ad[r], a1 = ad[r + nr], a2 = ad[r + 2u * nr];
            const f64 b0 = bd[r], b1 = bd[r + nr], b2 = bd[r + 2u * nr];
            od[r]           = comp(a1, b2, a2, b1);
            od[r + nr]      = comp(a2, b0, a0, b2);
            od[r + 2u * nr] = comp(a0, b1, a1, b0);
        }
    }
}

void dot_2d(MatRef<f64> a, MatRef<f64> b, usize axis, MutArrayRef<f64> out) noexcept {
    dot_2d_impl(a, b, axis, out);
}

void dot_2d(MatRef<c64> a, MatRef<c64> b, usize axis, MutArrayRef<c64> out) noexcept {
    dot_2d_impl(a, b, axis, out);
}

bool sylvester_diag_divide(MatRef<f64> da, MatRef<f64> db, MutMatRef<f64> y) noexcept {
    const usize n = da.rows();
    const usize m = db.rows();
    const f64* dad = da.data();
    const f64* dbd = db.data();
    f64* yd = y.data();
    for (usize i = 0u; i < n; ++i) {
        const f64 dai = dad[i + i * n];
        for (usize j = 0u; j < m; ++j) {
            const f64 denom = dai + dbd[j + j * m];
            if (keel::abs(denom) < 1e-300) return false;
            yd[i + j * n] /= denom;
        }
    }
    return true;
}

void polyeig_build_companion(
    ArrayRef<f64> packed_coeffs,
    usize n,
    usize degree,
    MatRef<f64> ak_inv,
    MutMatRef<f64> companion_out
) noexcept {
    polyeig_build_companion_impl(packed_coeffs, n, degree, ak_inv, companion_out);
}

void polyeig_build_companion(
    ArrayRef<c64> packed_coeffs,
    usize n,
    usize degree,
    MatRef<c64> ak_inv,
    MutMatRef<c64> companion_out
) noexcept {
    polyeig_build_companion_impl(packed_coeffs, n, degree, ak_inv, companion_out);
}

void polyeig_extract_ve(MatRef<f64> v_big, MatRef<f64> d_big, usize n,
                        MutMatRef<f64> v_out, MutArrayRef<f64> e_out) noexcept {
    polyeig_extract_ve_impl(v_big, d_big, n, v_out, e_out);
}

void polyeig_extract_ve(MatRef<c64> v_big, MatRef<c64> d_big, usize n,
                        MutMatRef<c64> v_out, MutArrayRef<c64> e_out) noexcept {
    polyeig_extract_ve_impl(v_big, d_big, n, v_out, e_out);
}

void sort_hermitian_schur_eigenpairs(
    MatRef<c64> uc,
    MatRef<c64> tc,
    MutMatRef<c64> v_out,
    MutMatRef<f64> d_out,
    Allocator* alloc
) {
    const usize n = uc.rows();
    if (n == 0u) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> order(n, scratch.allocator());
    for (usize i = 0u; i < n; ++i) order[i] = i;
    const c64* tc_ptr = tc.data();
    const c64* uc_ptr = uc.data();
    keel::sort(order.begin(), order.end(), [&](usize a, usize b) {
        return tc_ptr[a + a * n].real() < tc_ptr[b + b * n].real();
    });
    c64* vd = v_out.data();
    f64* dd = d_out.data();
    keel::fill_n(dd, n * n, 0.0);
    for (usize k = 0u; k < n; ++k) {
        const usize src = order[k];
        dd[k + k * n] = tc_ptr[src + src * n].real();
        keel::copy_n(uc_ptr + src * n, n, vd + k * n);
    }
}

void match_and_normalize_left_eigvecs(
    MatRef<f64> vl,
    ArrayRef<f64> d_right,
    ArrayRef<f64> d_left,
    MutMatRef<f64> w_out,
    Allocator* alloc
) {
    const usize n = vl.rows();
    if (n == 0u) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> used(n, u8{0}, scratch.allocator());
    const f64* vld = vl.data();
    f64* wd = w_out.data();
    for (usize k = 0u; k < n; ++k) {
        usize best = n;
        f64 best_err = Limits<f64>::infinity();
        for (usize j = 0u; j < n; ++j) {
            if (used[j]) continue;
            const f64 e = keel::abs(d_left[j] - d_right[k]);
            if (e < best_err) {
                best_err = e;
                best = j;
            }
        }
        used[best] = 1u;
        f64 nrm = 0.0;
        for (usize i = 0u; i < n; ++i) nrm += vld[i + best * n] * vld[i + best * n];
        nrm = keel::sqrt(nrm);
        for (usize i = 0u; i < n; ++i) {
            wd[i + k * n] = (nrm > 0.0) ? (vld[i + best * n] / nrm) : vld[i + best * n];
        }
    }
}

bool parse_eigs_sigma_mode(StringRef s, EigsSigmaMode& out) noexcept {
    if (s.equals_ignore_ascii_case("largestabs") || s.equals_ignore_ascii_case("lm")) {
        out = EigsSigmaMode::LargestAbs;
        return true;
    }
    if (s.equals_ignore_ascii_case("smallestabs") || s.equals_ignore_ascii_case("sm")) {
        out = EigsSigmaMode::SmallestAbs;
        return true;
    }
    if (s.equals_ignore_ascii_case("largestreal") || s.equals_ignore_ascii_case("lr") ||
        s.equals_ignore_ascii_case("la")) {
        out = EigsSigmaMode::LargestReal;
        return true;
    }
    if (s.equals_ignore_ascii_case("smallestreal") || s.equals_ignore_ascii_case("sr") ||
        s.equals_ignore_ascii_case("sa")) {
        out = EigsSigmaMode::SmallestReal;
        return true;
    }
    if (s.equals_ignore_ascii_case("bothendsreal") || s.equals_ignore_ascii_case("be")) {
        out = EigsSigmaMode::BothEndsReal;
        return true;
    }
    return false;
}

void select_eigs_values(
    ArrayRef<c64> evals,
    usize k,
    EigsSigmaMode mode,
    c64 shift,
    MutArrayRef<c64> out,
    Allocator* alloc
) {
    const usize num_eig = evals.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<EigsOrderItem> items(num_eig, scratch.allocator());
    for (usize i = 0u; i < num_eig; ++i) {
        items[i] = EigsOrderItem{evals[i], i};
    }
    sort_eigs_indices(items, k, mode, shift);
    for (usize i = 0u; i < k; ++i) {
        out[i] = items[i].val;
    }
}

void select_eigs_pairs(
    MatRef<c64> v,
    ArrayRef<c64> d_diag,
    usize k,
    EigsSigmaMode mode,
    c64 shift,
    MutMatRef<c64> vk_out,
    MutMatRef<c64> dk_out,
    Allocator* alloc
) {
    const usize n = v.rows();
    ArenaTemp scratch = get_scratch(alloc);
    Array<EigsOrderItem> items(n, scratch.allocator());
    for (usize i = 0u; i < n; ++i) {
        items[i] = EigsOrderItem{d_diag[i], i};
    }
    sort_eigs_indices(items, k, mode, shift);
    c64* vkd = vk_out.data();
    c64* dkd = dk_out.data();
    keel::fill_n(dkd, k * k, c64(0.0, 0.0));
    const c64* vd = v.data();
    for (usize col = 0u; col < k; ++col) {
        const usize orig_col = items[col].idx;
        dkd[col + col * k] = items[col].val;
        keel::copy_n(vd + orig_col * n, n, vkd + col * n);
    }
}

bool batch_inv(
    ArrayRef<f64> a_pages,
    usize n,
    usize page_begin,
    usize page_end,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    if (page_begin >= page_end || n == 0u) return true;
    const usize stride = n * n;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> a_buf(stride, 0.0, scratch.allocator());
    Array<f64> i_buf(stride, 0.0, scratch.allocator());
    for (usize p = page_begin; p < page_end; ++p) {
        const f64* src = a_pages.data() + p * stride;
        keel::copy_n(src, stride, a_buf.data());
        keel::fill_n(i_buf.data(), stride, 0.0);
        for (usize i = 0u; i < n; ++i) i_buf[i + i * n] = 1.0;
        if (!lapack::la_solve(n, n, n, a_buf.data(), n, i_buf.data(), n, out_pages.data() + p * stride, n,
                              scratch.allocator())) {
            return false;
        }
    }
    return true;
}

Error batch_eig_values(
    ArrayRef<f64> a_pages,
    usize n,
    usize pages,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    if (n == 0u || pages == 0u) return Error::ok();
    const usize stride = n * n;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> v_tmp(stride, 0.0, scratch.allocator());
    Array<f64> u_tmp(stride, 0.0, scratch.allocator());
    Array<f64> t_tmp(stride, 0.0, scratch.allocator());
    Array<c64> cevals(n, c64(0.0, 0.0), scratch.allocator());

    for (usize p = 0u; p < pages; ++p) {
        const MatRef<f64> pg({a_pages.data() + p * stride, stride}, n, n);
        f64* od = out_pages.data() + p * n;
        if (is_symmetric_approx(pg, 1e-10)) {
            keel::discard(eig_sym(pg, MutMatRef<f64>({v_tmp.data(), stride}, n, n), MutArrayRef<f64>(od, n),
                                  scratch.allocator()));
        } else {
            const Error err = schur_real(pg, MutMatRef<f64>({u_tmp.data(), stride}, n, n),
                                         MutMatRef<f64>({t_tmp.data(), stride}, n, n),
                                         scratch.allocator());
            if (!err.is_ok()) return err;
            if (schur_quasi_tri_eigvals(MatRef<f64>({t_tmp.data(), stride}, n, n),
                                        MutArrayRef<c64>(cevals.data(), n), 0.0)) {
                return Error{ErrorCode::NotSupported};
            }
            for (usize i = 0u; i < n; ++i) od[i] = cevals[i].real();
        }
    }
    return Error::ok();
}

Error batch_eig_vd(
    ArrayRef<f64> a_pages,
    usize n,
    usize pages,
    MutArrayRef<f64> v_pages,
    MutArrayRef<f64> d_pages,
    Allocator* alloc
) {
    if (n == 0u || pages == 0u) return Error::ok();
    const usize stride = n * n;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> evals_r(n, 0.0, scratch.allocator());
    Array<c64> ac(stride, c64(0.0, 0.0), scratch.allocator());
    Array<c64> uc(stride, c64(0.0, 0.0), scratch.allocator());
    Array<c64> tc(stride, c64(0.0, 0.0), scratch.allocator());
    Array<c64> vc(stride, c64(0.0, 0.0), scratch.allocator());
    Array<c64> dc(stride, c64(0.0, 0.0), scratch.allocator());
    Array<c64> cevals(n, c64(0.0, 0.0), scratch.allocator());

    for (usize p = 0u; p < pages; ++p) {
        const MatRef<f64> pg({a_pages.data() + p * stride, stride}, n, n);
        f64* Vd = v_pages.data() + p * stride;
        f64* Dd = d_pages.data() + p * stride;
        keel::fill_n(Dd, stride, 0.0);
        if (is_symmetric_approx(pg, 1e-10)) {
            keel::discard(eig_sym(pg, MutMatRef<f64>({Vd, stride}, n, n), MutArrayRef<f64>(evals_r.data(), n),
                                  scratch.allocator()));
            for (usize i = 0u; i < n; ++i) Dd[i + i * n] = evals_r[i];
        } else {
            const f64* src = pg.data();
            f64 a_max = 0.0;
            for (usize i = 0u; i < stride; ++i) {
                ac[i] = c64(src[i], 0.0);
                const f64 av = keel::abs(src[i]);
                if (av > a_max) a_max = av;
            }
            const Error err = schur_complex(
                MatRef<c64>({ac.data(), stride}, n, n),
                MutMatRef<c64>({uc.data(), stride}, n, n),
                MutMatRef<c64>({tc.data(), stride}, n, n),
                scratch.allocator());
            if (!err.is_ok()) return err;
            keel::fill_n(dc.data(), stride, c64(0.0, 0.0));
            keel::discard(schur_eigenvectors_complex(
                MatRef<c64>({uc.data(), stride}, n, n),
                MatRef<c64>({tc.data(), stride}, n, n),
                MutArrayRef<c64>(cevals.data(), n),
                MutMatRef<c64>{},
                MutMatRef<c64>({vc.data(), stride}, n, n),
                scratch.allocator()));
            for (usize i = 0u; i < n; ++i) dc[i + i * n] = cevals[i];
            const f64 tol = 64.0 * as<f64>(n) * Limits<f64>::kEpsilon * (1.0 + a_max);
            if (!clean_real_spectrum(MutMatRef<c64>({vc.data(), stride}, n, n),
                                     MutMatRef<c64>({dc.data(), stride}, n, n),
                                     tol, false)) {
                return Error{ErrorCode::NotSupported};
            }
            for (usize i = 0u; i < stride; ++i) {
                Vd[i] = vc[i].real();
                Dd[i] = dc[i].real();
            }
        }
    }
    return Error::ok();
}

Error batch_svd_values(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    MutArrayRef<f64> s_pages,
    Allocator* alloc
) {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k == 0u || pages == 0u) return Error::ok();
    const usize stride = m * n;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> u_tmp(m * m, 0.0, scratch.allocator());
    Array<f64> v_tmp(n * n, 0.0, scratch.allocator());
    for (usize p = 0u; p < pages; ++p) {
        keel::discard(svd_full(
            MatRef<f64>({a_pages.data() + p * stride, stride}, m, n),
            MutMatRef<f64>({u_tmp.data(), m * m}, m, m),
            MutArrayRef<f64>(s_pages.data() + p * k, k),
            MutMatRef<f64>({v_tmp.data(), n * n}, n, n),
            scratch.allocator()));
    }
    return Error::ok();
}

Error batch_svd_full(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    MutArrayRef<f64> u_pages,
    MutArrayRef<f64> s_pages,
    MutArrayRef<f64> v_pages,
    Allocator* alloc
) {
    if (pages == 0u) return Error::ok();
    const usize k = linalg_detail::linalg_min(m, n);
    const usize a_stride = m * n;
    const usize u_stride = m * m;
    const usize v_stride = n * n;
    keel::fill_n(s_pages.data(), pages * a_stride, 0.0);
    if (m == 0u || n == 0u) {
        for (usize p = 0u; p < pages; ++p) {
            f64* up = u_pages.data() + p * u_stride;
            f64* vp = v_pages.data() + p * v_stride;
            keel::fill_n(up, u_stride, 0.0);
            keel::fill_n(vp, v_stride, 0.0);
            for (usize i = 0u; i < m; ++i) up[i + i * m] = 1.0;
            for (usize i = 0u; i < n; ++i) vp[i + i * n] = 1.0;
        }
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sigma(k, 0.0, scratch.allocator());
    for (usize p = 0u; p < pages; ++p) {
        keel::discard(svd_full(
            MatRef<f64>({a_pages.data() + p * a_stride, a_stride}, m, n),
            MutMatRef<f64>({u_pages.data() + p * u_stride, u_stride}, m, m),
            MutArrayRef<f64>(sigma.data(), k),
            MutMatRef<f64>({v_pages.data() + p * v_stride, v_stride}, n, n),
            scratch.allocator()));
        f64* sp = s_pages.data() + p * a_stride;
        for (usize i = 0u; i < k; ++i) sp[i + i * m] = sigma[i];
    }
    return Error::ok();
}

Error batch_pinv(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 tol,
    bool want_single,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    if (pages == 0u) return Error::ok();
    const usize k = linalg_detail::linalg_min(m, n);
    const usize a_stride = m * n;
    const usize o_stride = n * m;
    if (k == 0u) {
        keel::fill_n(out_pages.data(), pages * o_stride, 0.0);
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> u_tmp(m * m, 0.0, scratch.allocator());
    Array<f64> v_tmp(n * n, 0.0, scratch.allocator());
    Array<f64> sigma(k, 0.0, scratch.allocator());

    for (usize p = 0u; p < pages; ++p) {
        keel::discard(svd_full(
            MatRef<f64>({a_pages.data() + p * a_stride, a_stride}, m, n),
            MutMatRef<f64>({u_tmp.data(), m * m}, m, m),
            MutArrayRef<f64>(sigma.data(), k),
            MutMatRef<f64>({v_tmp.data(), n * n}, n, n),
            scratch.allocator()));
        const f64 cutoff = (tol < 0.0) ? default_rank_tol_val(m, n, sigma[0], want_single) : tol;
        const Error err = pinv_from_svd(
            MatRef<f64>({u_tmp.data(), m * m}, m, m),
            ArrayRef<f64>(sigma.data(), k),
            MatRef<f64>({v_tmp.data(), n * n}, n, n),
            cutoff,
            MutMatRef<f64>({out_pages.data() + p * o_stride, o_stride}, n, m),
            scratch.allocator());
        if (!err.is_ok()) return err;
    }
    return Error::ok();
}

Error batch_pagenorm(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 p,
    bool is_fro,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    return batch_pagenorm_impl(a_pages, m, n, pages, p, is_fro, out_pages, alloc);
}

Error batch_pagenorm(
    ArrayRef<c64> a_pages,
    usize m,
    usize n,
    usize pages,
    f64 p,
    bool is_fro,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    return batch_pagenorm_impl(a_pages, m, n, pages, p, is_fro, out_pages, alloc);
}

Error batch_mldivide(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<f64> b_pages,
    usize nrhs,
    usize pages_b,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    return batch_mldivide_impl(a_pages, m, n, pages_a, b_pages, nrhs, pages_b, out_pages, alloc);
}

Error batch_mldivide(
    ArrayRef<c64> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<c64> b_pages,
    usize nrhs,
    usize pages_b,
    MutArrayRef<c64> out_pages,
    Allocator* alloc
) {
    return batch_mldivide_impl(a_pages, m, n, pages_a, b_pages, nrhs, pages_b, out_pages, alloc);
}

Error batch_mrdivide(
    ArrayRef<f64> a_pages,
    usize ma,
    usize na,
    usize pages_a,
    ArrayRef<f64> b_pages,
    usize mb,
    usize pages_b,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    return batch_mrdivide_impl(a_pages, ma, na, pages_a, b_pages, mb, pages_b, out_pages, alloc);
}

Error batch_mrdivide(
    ArrayRef<c64> a_pages,
    usize ma,
    usize na,
    usize pages_a,
    ArrayRef<c64> b_pages,
    usize mb,
    usize pages_b,
    MutArrayRef<c64> out_pages,
    Allocator* alloc
) {
    return batch_mrdivide_impl(a_pages, ma, na, pages_a, b_pages, mb, pages_b, out_pages, alloc);
}

Error batch_lsqminnorm(
    ArrayRef<f64> a_pages,
    usize m,
    usize n,
    usize pages_a,
    ArrayRef<f64> b_pages,
    usize nrhs,
    usize pages_b,
    bool have_tol,
    f64 tol_user,
    bool want_single,
    MutArrayRef<f64> out_pages,
    Allocator* alloc
) {
    const usize pages = (pages_a > pages_b) ? pages_a : pages_b;
    const usize k = linalg_detail::linalg_min(m, n);
    const usize a_stride = m * n;
    const usize b_stride = m * nrhs;
    const usize o_stride = n * nrhs;
    if (pages == 0u || n == 0u || nrhs == 0u) return Error::ok();
    if (m == 0u) {
        keel::fill_n(out_pages.data(), pages * o_stride, 0.0);
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> u_tmp(m * m, 0.0, scratch.allocator());
    Array<f64> v_tmp(n * n, 0.0, scratch.allocator());
    Array<f64> sigma(k, 0.0, scratch.allocator());
    Array<f64> ap(n * m, 0.0, scratch.allocator());

    for (usize p = 0u; p < pages; ++p) {
        const f64* a_src = a_pages.data() + ((pages_a == 1u) ? 0u : p) * a_stride;
        const f64* b_src = b_pages.data() + ((pages_b == 1u) ? 0u : p) * b_stride;
        keel::discard(svd_full(
            MatRef<f64>({a_src, a_stride}, m, n),
            MutMatRef<f64>({u_tmp.data(), m * m}, m, m),
            MutArrayRef<f64>(sigma.data(), k),
            MutMatRef<f64>({v_tmp.data(), n * n}, n, n),
            scratch.allocator()));
        const f64 cutoff = have_tol ? tol_user : default_rank_tol_val(m, n, sigma[0], want_single);
        const Error err = pinv_from_svd(
            MatRef<f64>({u_tmp.data(), m * m}, m, m),
            ArrayRef<f64>(sigma.data(), k),
            MatRef<f64>({v_tmp.data(), n * n}, n, n),
            cutoff,
            MutMatRef<f64>({ap.data(), n * m}, n, m),
            scratch.allocator());
        if (!err.is_ok()) return err;
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                   n, nrhs, m, 1.0, ap.data(), n, b_src, m,
                   0.0, out_pages.data() + p * o_stride, n);
    }
    return Error::ok();
}

Error matpow_general(
    MatRef<c64> a,
    c64 exp_c,
    bool real_operands,
    MutMatRef<c64> out,
    bool& out_is_real,
    Allocator* alloc
) {
    const usize n = a.rows();
    if (a.cols() != n || out.rows() != n || out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) {
        out_is_real = real_operands;
        return Error::ok();
    }

    const c64* ad = a.data();
    c64* od = out.data();
    const bool exp_is_real = real_operands && (exp_c.imag() == 0.0);
    const f64 exp_re = exp_c.real();

    bool is_diag = true;
    for (usize j = 0u; j < n && is_diag; ++j) {
        for (usize i = 0u; i < n; ++i) {
            if (i == j) continue;
            const c64 v = ad[i + j * n];
            if (v.real() != 0.0 || v.imag() != 0.0) {
                is_diag = false;
                break;
            }
        }
    }
    if (is_diag) {
        keel::fill_n(od, n * n, c64(0.0, 0.0));
        bool any_imag = false;
        for (usize i = 0u; i < n; ++i) {
            const c64 d = ad[i + i * n];
            const c64 dp = (exp_is_real && d.imag() == 0.0 && d.real() >= 0.0)
                               ? c64(keel::pow(d.real(), exp_re), 0.0)
                               : keel::pow(d, exp_c);
            od[i + i * n] = dp;
            if (dp.imag() != 0.0) any_imag = true;
        }
        out_is_real = exp_is_real && !any_imag;
        return Error::ok();
    }

    const bool is_hermitian = is_hermitian_exact(a);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<c64> uc(n * n, c64(0.0, 0.0), sa);
    Array<c64> tc(n * n, c64(0.0, 0.0), sa);
    const Error schur_err = schur_complex(
        a,
        MutMatRef<c64>({uc.data(), n * n}, n, n),
        MutMatRef<c64>({tc.data(), n * n}, n, n),
        alloc);
    if (!schur_err.is_ok()) {
        return Error{ErrorCode::NotConverged};
    }

    if (is_hermitian) {
        Array<c64> vd(n * n, c64(0.0, 0.0), sa);
        for (usize j = 0u; j < n; ++j) {
            const f64 lam = tc[j + j * n].real();
            const c64 dp = (exp_is_real && lam >= 0.0)
                               ? c64(keel::pow(lam, exp_re), 0.0)
                               : keel::pow(c64(lam, 0.0), exp_c);
            for (usize i = 0u; i < n; ++i) {
                vd[i + j * n] = uc[i + j * n] * dp;
            }
        }
        blas::gemm(
            MatrixTranspose::NoTrans,
            MatrixTranspose::ConjTrans,
            n, n, n, c64(1.0, 0.0),
            vd.data(), n, uc.data(), n,
            c64(0.0, 0.0), od, n);
    } else {
        Array<c64> v(n * n, c64(0.0, 0.0), sa);
        Array<c64> vc(n * n, c64(0.0, 0.0), sa);
        Array<c64> evals(n, c64(0.0, 0.0), sa);
        const Error eig_err = schur_eigenvectors_complex(
            MatRef<c64>(uc.as_ref(), n, n),
            MatRef<c64>(tc.as_ref(), n, n),
            MutArrayRef<c64>(evals.data(), n),
            MutMatRef<c64>{},
            MutMatRef<c64>({v.data(), n * n}, n, n),
            alloc);
        if (!eig_err.is_ok()) {
            return eig_err;
        }
        for (usize j = 0u; j < n; ++j) {
            const c64 dj = evals[j];
            const c64 dp = (exp_is_real && dj.imag() == 0.0 && dj.real() >= 0.0)
                               ? c64(keel::pow(dj.real(), exp_re), 0.0)
                               : keel::pow(dj, exp_c);
            for (usize i = 0u; i < n; ++i) {
                vc[i + j * n] = v[i + j * n] * dp;
            }
        }
        const Error solve_err = batch_mrdivide(
            ArrayRef<c64>(vc.data(), n * n), n, n, 1u,
            ArrayRef<c64>(v.data(), n * n), n, 1u,
            MutArrayRef<c64>(od, n * n), alloc);
        if (!solve_err.is_ok()) {
            return solve_err;
        }
    }

    out_is_real = false;
    if (exp_is_real) {
        f64 max_re = 0.0;
        f64 max_im = 0.0;
        for (usize k = 0u; k < n * n; ++k) {
            max_re = keel::max(max_re, keel::abs(od[k].real()));
            max_im = keel::max(max_im, keel::abs(od[k].imag()));
        }
        if (max_im <= 1e-12 * keel::max(1.0, max_re)) {
            for (usize k = 0u; k < n * n; ++k) {
                od[k] = c64(od[k].real(), 0.0);
            }
            out_is_real = true;
        }
    }
    return Error::ok();
}

namespace {

template <typename T>
Error null_rational_from_rref_impl(
    MatRef<T> r_mat,
    ArrayRef<usize> piv_cols,
    MutMatRef<T> z_out,
    Allocator* alloc
) {
    if (r_mat.empty()) {
        if (!piv_cols.empty()) return Error{ErrorCode::InvalidArgument};
        if (z_out.empty()) return Error::ok();
        const usize n = z_out.rows();
        if (z_out.cols() != n) return Error{ErrorCode::InvalidArgument};
        T* zd = z_out.data();
        keel::fill_n(zd, n * n, zero_val<T>());
        for (usize i = 0u; i < n; ++i) {
            zd[i + i * n] = one_val<T>();
        }
        return Error::ok();
    }

    const usize rm = r_mat.rows();
    const usize n = r_mat.cols();
    const usize r = piv_cols.size();
    if (r > n || r > rm) return Error{ErrorCode::InvalidArgument};

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<u8> is_piv(n, u8{0}, sa);
    for (usize i = 0u; i < r; ++i) {
        const usize pc = piv_cols[i];
        if (pc >= n || is_piv[pc] != 0u) return Error{ErrorCode::InvalidArgument};
        is_piv[pc] = u8{1};
    }

    const usize n_free = n - r;
    if (n_free == 0u) {
        return z_out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (z_out.rows() != n || z_out.cols() != n_free) {
        return Error{ErrorCode::InvalidArgument};
    }

    Array<usize> free_cols(n_free, usize{0}, sa);
    usize free_pos = 0u;
    for (usize j = 0u; j < n; ++j) {
        if (is_piv[j] == 0u) {
            free_cols[free_pos++] = j;
        }
    }

    const T* rd = r_mat.data();
    T* zd = z_out.data();
    keel::fill_n(zd, n * n_free, zero_val<T>());
    for (usize k = 0u; k < n_free; ++k) {
        const usize fc = free_cols[k];
        zd[fc + k * n] = one_val<T>();
        for (usize i = 0u; i < r; ++i) {
            zd[piv_cols[i] + k * n] = -rd[i + fc * rm];
        }
    }
    return Error::ok();
}

template <typename T>
Result<f64> subspace_angle_impl(MatRef<T> qa, MatRef<T> qb, Allocator* alloc) {
    if (qa.empty() || qb.empty()) return 0.0;
    const usize m = qa.rows();
    if (qb.rows() != m) return Error{ErrorCode::InvalidArgument};
    const usize na = qa.cols();
    const usize nb = qb.cols();

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> m_mat(na * nb, zero_val<T>(), sa);
    const MatrixTranspose trans_a = kIsComplex<T> ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    blas::gemm(trans_a, MatrixTranspose::NoTrans,
               na, nb, m, one_val<T>(),
               qa.data(), m,
               qb.data(), m,
               zero_val<T>(), m_mat.data(), na);

    const usize k = linalg_detail::linalg_min(na, nb);
    Array<f64> s(k, 0.0, sa);
    const Error err = svd_values(MatRef<T>(m_mat.as_ref(), na, nb), s.as_mut_ref(), sa);
    if (!err.is_ok()) return err;
    const f64 smin = clamped_min_sv(s.as_ref());
    return keel::acos(smin);
}

template <typename T>
Result<f64> sqrtm_rel_residual_1_impl(MatRef<T> a, MatRef<T> x, Allocator* alloc) {
    if (a.empty() && x.empty()) return 0.0;
    const usize n = a.rows();
    if (a.cols() != n || x.rows() != n || x.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> diff(n * n, zero_val<T>(), scratch.allocator());
    keel::copy_n(a.data(), n * n, diff.data());
    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
               n, n, n, -one_val<T>(),
               x.data(), n, x.data(), n,
               one_val<T>(), diff.data(), n);

    const f64 na = matrix_norm_1(a);
    const f64 nr = matrix_norm_1(MatRef<T>(diff.as_ref(), n, n));
    return nr / keel::max(na, Limits<f64>::kEpsilon);
}

template <typename T>
Result<f64> rcond_1_impl(MatRef<T> a, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0u) return Limits<f64>::infinity();

    const f64 anorm = matrix_norm_1(a);
    if (keel::is_nan(anorm)) return Limits<f64>::quiet_nan();
    if (anorm == 0.0 || !keel::is_finite(anorm)) return 0.0;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> lu(n * n, zero_val<T>(), sa);
    Array<i32> piv(n, i32{0}, sa);
    keel::copy_n(a.data(), n * n, lu.data());
    if (!lapack::lu_factor(n, n, lu.data(), n, piv.data())) {
        return 0.0;
    }

    if (n <= 64u) {
        if (!lapack::lu_inv(n, lu.data(), n, piv.data(), sa)) {
            return 0.0;
        }
        const f64 inv_norm = matrix_norm_1(MatRef<T>(lu.as_ref(), n, n));
        if (keel::is_nan(inv_norm)) return Limits<f64>::quiet_nan();
        if (!keel::is_finite(inv_norm) || inv_norm == 0.0) return 0.0;
        const f64 rc = 1.0 / (anorm * inv_norm);
        return keel::is_finite(rc) ? rc : 0.0;
    }

    f64 rc = 0.0;
    if (!lapack::lu_rcond(MatrixNorm::One, n, lu.data(), n, anorm, &rc, sa)) {
        return 0.0;
    }
    return rc;
}

template <typename T>
Result<f64> condest_1_impl(MatRef<T> a, MutArrayRef<T> v_out, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n) return Error{ErrorCode::InvalidArgument};
    if (!v_out.empty() && v_out.size() != n) return Error{ErrorCode::InvalidArgument};
    if (n == 0u) return 0.0;

    const auto emit_e1 = [&](f64 val) noexcept -> f64 {
        if (!v_out.empty()) {
            keel::fill_n(v_out.data(), n, zero_val<T>());
            v_out[0] = one_val<T>();
        }
        return val;
    };

    const f64 anorm = matrix_norm_1(a);
    if (keel::is_nan(anorm)) return emit_e1(Limits<f64>::quiet_nan());
    if (anorm == 0.0 || !keel::is_finite(anorm)) return emit_e1(Limits<f64>::infinity());

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> lu(n * n, zero_val<T>(), sa);
    Array<i32> piv(n, i32{0}, sa);
    keel::copy_n(a.data(), n * n, lu.data());
    if (!lapack::lu_factor(n, n, lu.data(), n, piv.data())) {
        return emit_e1(Limits<f64>::infinity());
    }

    if (n <= 64u) {
        if (!lapack::lu_inv(n, lu.data(), n, piv.data(), sa)) {
            return emit_e1(Limits<f64>::infinity());
        }
        f64 inv_norm = 0.0;
        usize j_max = 0u;
        for (usize j = 0u; j < n; ++j) {
            f64 col_sum = 0.0;
            for (usize i = 0u; i < n; ++i) {
                col_sum += keel::abs(lu[i + j * n]);
            }
            if (keel::is_nan(col_sum)) {
                inv_norm = col_sum;
                break;
            }
            if (col_sum > inv_norm) {
                inv_norm = col_sum;
                j_max = j;
            }
        }
        if (keel::is_nan(inv_norm)) return emit_e1(Limits<f64>::quiet_nan());
        if (!keel::is_finite(inv_norm) || inv_norm == 0.0) return emit_e1(Limits<f64>::infinity());
        if (!v_out.empty()) {
            for (usize i = 0u; i < n; ++i) {
                v_out[i] = lu[i + j_max * n] / inv_norm;
            }
        }
        return anorm * inv_norm;
    }

    // Large n (> 64): Hager-Higham 1-norm estimator on LU factors tracking best column v.
    Array<T> x(n, zero_val<T>(), sa);
    Array<T> xi(n, zero_val<T>(), sa);
    Array<T> best_v(n, zero_val<T>(), sa);

    const f64 inv_n = 1.0 / as<f64>(n);
    for (usize i = 0u; i < n; ++i) {
        x[i] = one_val<T>() * inv_n;
    }
    if (!lapack::lu_solve(MatrixTranspose::NoTrans, n, 1u, lu.data(), n, piv.data(), x.data(), n)) {
        return emit_e1(Limits<f64>::infinity());
    }
    f64 ainvnm = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 av = keel::abs(x[i]);
        if (!keel::is_finite(av)) return emit_e1(Limits<f64>::infinity());
        ainvnm += av;
    }
    if (!keel::is_finite(ainvnm) || ainvnm == 0.0) {
        return emit_e1(Limits<f64>::infinity());
    }
    keel::copy_n(x.data(), n, best_v.data());

    const MatrixTranspose adj_op = kIsComplex<T> ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    Array<i32> isgn(n, i32{0}, sa);
    usize last_j = n;
    for (usize iter = 0u; iter < 5u; ++iter) {
        bool all_same = (iter > 0u);
        for (usize i = 0u; i < n; ++i) {
            if constexpr (kIsComplex<T>) {
                const f64 av = keel::abs(x[i]);
                xi[i] = (av > 0.0) ? (x[i] / av) : one_val<T>();
                all_same = false;
            } else {
                const i32 s_new = (x[i] >= 0.0) ? i32{1} : i32{-1};
                if (s_new != isgn[i]) all_same = false;
                isgn[i] = s_new;
                xi[i] = as<f64>(s_new);
            }
        }
        if (all_same) break;

        if (!lapack::lu_solve(adj_op, n, 1u, lu.data(), n, piv.data(), xi.data(), n)) {
            return emit_e1(Limits<f64>::infinity());
        }
        usize max_j = 0u;
        f64 max_z = -1.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 az = keel::abs(xi[i]);
            if (!keel::is_finite(az)) return emit_e1(Limits<f64>::infinity());
            if (az > max_z) {
                max_z = az;
                max_j = i;
            }
        }
        if (iter > 0u && max_j == last_j) break;
        last_j = max_j;

        keel::fill_n(x.data(), n, zero_val<T>());
        x[max_j] = one_val<T>();
        if (!lapack::lu_solve(MatrixTranspose::NoTrans, n, 1u, lu.data(), n, piv.data(), x.data(), n)) {
            return emit_e1(Limits<f64>::infinity());
        }
        f64 new_est = 0.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 av = keel::abs(x[i]);
            if (!keel::is_finite(av)) return emit_e1(Limits<f64>::infinity());
            new_est += av;
        }
        if (!keel::is_finite(new_est)) return emit_e1(Limits<f64>::infinity());
        if (new_est <= ainvnm) break;
        ainvnm = new_est;
        keel::copy_n(x.data(), n, best_v.data());
    }

    const f64 denom = as<f64>(n - 1u);
    for (usize i = 0u; i < n; ++i) {
        const f64 sgn = (i % 2u == 0u) ? 1.0 : -1.0;
        x[i] = one_val<T>() * (sgn * (1.0 + as<f64>(i) / denom));
    }
    if (!lapack::lu_solve(MatrixTranspose::NoTrans, n, 1u, lu.data(), n, piv.data(), x.data(), n)) {
        return emit_e1(Limits<f64>::infinity());
    }
    f64 alt_sum = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 av = keel::abs(x[i]);
        if (!keel::is_finite(av)) return emit_e1(Limits<f64>::infinity());
        alt_sum += av;
    }
    const f64 alt_est = (2.0 * alt_sum) / (3.0 * as<f64>(n));
    if (alt_est > ainvnm) {
        ainvnm = alt_est;
        keel::copy_n(x.data(), n, best_v.data());
    }

    if (!v_out.empty()) {
        f64 v_norm1 = 0.0;
        for (usize i = 0u; i < n; ++i) {
            v_norm1 += keel::abs(best_v[i]);
        }
        if (v_norm1 > 0.0 && keel::is_finite(v_norm1)) {
            for (usize i = 0u; i < n; ++i) {
                v_out[i] = best_v[i] / v_norm1;
            }
        } else {
            keel::fill_n(v_out.data(), n, zero_val<T>());
            v_out[0] = one_val<T>();
        }
    }
    return anorm * ainvnm;
}

template <typename T>
Error matpow_int_impl(MatRef<T> a, i64 exp, MutMatRef<T> out, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n || out.rows() != n || out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();

    if (exp == 0) {
        T* od = out.data();
        keel::fill_n(od, n * n, zero_val<T>());
        for (usize i = 0u; i < n; ++i) {
            od[i + i * n] = one_val<T>();
        }
        return Error::ok();
    }
    if (exp == 1) {
        if (a.data() != out.data()) {
            keel::copy_n(a.data(), n * n, out.data());
        }
        return Error::ok();
    }

    const u64 exp_abs = (exp > 0) ? as<u64>(exp) : (as<u64>(-(exp + 1)) + 1ULL);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> base(n * n, zero_val<T>(), sa);
    Array<T> acc(n * n, zero_val<T>(), sa);
    Array<T> tmp(n * n, zero_val<T>(), sa);
    keel::copy_n(a.data(), n * n, base.data());
    keel::copy_n(base.data(), n * n, acc.data());

    u32 msb = 0u;
    for (u32 b = 63u; b > 0u; --b) {
        if (((exp_abs >> b) & 1ULL) != 0ULL) {
            msb = b;
            break;
        }
    }

    T* cur = acc.data();
    T* nxt = tmp.data();
    for (i32 bit = as<i32>(msb) - 1; bit >= 0; --bit) {
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                   n, n, n, one_val<T>(), cur, n, cur, n, zero_val<T>(), nxt, n);
        keel::swap(cur, nxt);
        if (((exp_abs >> as<u64>(bit)) & 1ULL) != 0ULL) {
            blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                       n, n, n, one_val<T>(), cur, n, base.data(), n, zero_val<T>(), nxt, n);
            keel::swap(cur, nxt);
        }
    }

    if (exp > 0) {
        keel::copy_n(cur, n * n, out.data());
        return Error::ok();
    }
    if (!detail::matrix_inv(cur, n, out.data(), sa)) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

} // namespace

Error null_rational_from_rref(
    MatRef<f64> r_mat,
    ArrayRef<usize> piv_cols,
    MutMatRef<f64> z_out,
    Allocator* alloc
) {
    return null_rational_from_rref_impl(r_mat, piv_cols, z_out, alloc);
}

Error null_rational_from_rref(
    MatRef<c64> r_mat,
    ArrayRef<usize> piv_cols,
    MutMatRef<c64> z_out,
    Allocator* alloc
) {
    return null_rational_from_rref_impl(r_mat, piv_cols, z_out, alloc);
}

Result<f64> subspace_angle(MatRef<f64> qa, MatRef<f64> qb, Allocator* alloc) {
    return subspace_angle_impl(qa, qb, alloc);
}

Result<f64> subspace_angle(MatRef<c64> qa, MatRef<c64> qb, Allocator* alloc) {
    return subspace_angle_impl(qa, qb, alloc);
}

Error planerot(ArrayRef<f64> x, MutMatRef<f64> g_out, MutArrayRef<f64> y_out) noexcept {
    if (x.size() != 2u || g_out.rows() != 2u || g_out.cols() != 2u || (!y_out.empty() && y_out.size() != 2u)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const f64 x0 = x[0];
    const f64 x1 = x[1];
    f64* gd = g_out.data();
    if (x0 == 0.0 && x1 == 0.0) {
        gd[0] = 1.0;
        gd[1] = 0.0;
        gd[2] = 0.0;
        gd[3] = 1.0;
        if (!y_out.empty()) {
            y_out[0] = 0.0;
            y_out[1] = 0.0;
        }
    } else {
        const f64 r = keel::hypot(x0, x1);
        const f64 c = x0 / r;
        const f64 s = x1 / r;
        gd[0] = c;
        gd[1] = -s;
        gd[2] = s;
        gd[3] = c;
        if (!y_out.empty()) {
            y_out[0] = r;
            y_out[1] = 0.0;
        }
    }
    return Error::ok();
}

Result<f64> sqrtm_rel_residual_1(MatRef<f64> a, MatRef<f64> x, Allocator* alloc) {
    return sqrtm_rel_residual_1_impl(a, x, alloc);
}

Result<f64> sqrtm_rel_residual_1(MatRef<c64> a, MatRef<c64> x, Allocator* alloc) {
    return sqrtm_rel_residual_1_impl(a, x, alloc);
}

Result<f64> rcond_1(MatRef<f64> a, Allocator* alloc) {
    return rcond_1_impl(a, alloc);
}

Result<f64> rcond_1(MatRef<c64> a, Allocator* alloc) {
    return rcond_1_impl(a, alloc);
}

Result<f64> condest_1(MatRef<f64> a, MutArrayRef<f64> v_out, Allocator* alloc) {
    return condest_1_impl(a, v_out, alloc);
}

Result<f64> condest_1(MatRef<c64> a, MutArrayRef<c64> v_out, Allocator* alloc) {
    return condest_1_impl(a, v_out, alloc);
}

Error matpow_int(MatRef<f64> a, i64 exp, MutMatRef<f64> out, Allocator* alloc) {
    return matpow_int_impl(a, exp, out, alloc);
}

Error matpow_int(MatRef<c64> a, i64 exp, MutMatRef<c64> out, Allocator* alloc) {
    return matpow_int_impl(a, exp, out, alloc);
}

Error scalar_matpow(f64 a, MatRef<f64> b, MutMatRef<f64> out, Allocator* alloc) {
    const usize n = b.rows();
    if (b.cols() != n || out.rows() != n || out.cols() != n || !(a > 0.0) || !keel::is_finite(a)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();
    const f64 lna = keel::log(a);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> scaled(n * n, 0.0, sa);
    const f64* bd = b.data();
    for (usize i = 0u; i < n * n; ++i) {
        scaled[i] = lna * bd[i];
    }
    return expm(MatRef<f64>(scaled.as_ref(), n, n), out, sa);
}

Error scalar_matpow(c64 a, MatRef<c64> b, MutMatRef<c64> out, Allocator* alloc) {
    const usize n = b.rows();
    if (b.cols() != n || out.rows() != n || out.cols() != n || !is_finite_scalar(a)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();
    const c64 lna = keel::log(a);
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<c64> scaled(n * n, c64(0.0, 0.0), sa);
    const c64* bd = b.data();
    for (usize i = 0u; i < n * n; ++i) {
        scaled[i] = lna * bd[i];
    }
    return expm(MatRef<c64>(scaled.as_ref(), n, n), out, sa);
}

} // namespace keel::linalg
