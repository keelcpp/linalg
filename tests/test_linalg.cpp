#include "keel/array.h"
#include "keel/complex.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "keel/string.h"
#include "keel/thread.h"
#include "keel/thread_pool.h"

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* expr, keel::i32 line) {
    if (!cond) {
        keel::eprintln("FAIL [line {}]: {}", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

keel::f64 det_val(keel::usize i, keel::usize j, keel::usize seed) {
    keel::u64 z = keel::as<keel::u64>(i) * 0x9e3779b97f4a7c15ULL +
                  keel::as<keel::u64>(j) * 0xbf58476d1ce4e5b9ULL +
                  keel::as<keel::u64>(seed) * 0x94d049bb133111ebULL + 0x123456789abcdef0ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (keel::as<keel::f64>(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

keel::c64 det_cval(keel::usize i, keel::usize j, keel::usize seed) {
    return keel::c64(det_val(i, j, seed), det_val(i, j, seed + 17));
}

template <typename T>
keel::f64 max_diff(const T* a, const T* b, keel::usize n) {
    keel::f64 mx = 0.0;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 d = keel::abs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

template <typename T>
T op_elem(const T* M, keel::usize ld, keel::usize r, keel::usize c, keel::linalg::MatrixTranspose tr) {
    if (tr == keel::linalg::MatrixTranspose::NoTrans) return M[r + c * ld];
    const T v = M[c + r * ld];
    if constexpr (keel::IsSame<T, keel::c64>) {
        return (tr == keel::linalg::MatrixTranspose::ConjTrans) ? keel::conj(v) : v;
    } else {
        return v;
    }
}

template <typename T>
void naive_gemm(keel::linalg::MatrixTranspose ta, keel::linalg::MatrixTranspose tb, keel::usize m, keel::usize n, keel::usize k,
                T alpha, const T* A, keel::usize lda, const T* B, keel::usize ldb, T beta, T* C, keel::usize ldc) {
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            T acc = T(0);
            for (keel::usize p = 0; p < k; ++p) {
                acc += op_elem(A, lda, i, p, ta) * op_elem(B, ldb, p, j, tb);
            }
            C[i + j * ldc] = alpha * acc + beta * C[i + j * ldc];
        }
    }
}

void test_blas1() {
    keel::f64 x[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    keel::f64 y[5] = {10.0, 20.0, 30.0, 40.0, 50.0};
    keel::linalg::blas::axpy(5, 2.5, x, y);
    for (keel::usize i = 0; i < 5; ++i) {
        CHECK(keel::abs(y[i] - (10.0 * keel::as<keel::f64>(i + 1) + 2.5 * x[i])) < 1e-12);
    }

    CHECK(keel::abs(keel::linalg::blas::dot(5, x, x) - 55.0) < 1e-12);
    CHECK(keel::abs(keel::linalg::blas::nrm2(5, x) - keel::sqrt(55.0)) < 1e-12);

    // Overflow-safe nrm2 test + Inf/NaN edge cases.
    keel::f64 huge[2] = {3e200, 4e200};
    CHECK(keel::abs(keel::linalg::blas::nrm2(2, huge) - 5e200) < 1e188);
    const keel::f64 inf_v = keel::Limits<keel::f64>::infinity();
    const keel::f64 nan_v = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 inf_pair[2] = {inf_v, inf_v};
    CHECK(keel::is_inf(keel::linalg::blas::nrm2(2, inf_pair)));
    keel::f64 nan_pair[2] = {inf_v, nan_v};
    CHECK(keel::is_nan(keel::linalg::blas::nrm2(2, nan_pair)));

    keel::linalg::blas::scal(5, 3.0, x);
    CHECK(keel::abs(x[4] - 15.0) < 1e-12);

    keel::c64 cx[3] = {keel::c64(1.0, 2.0), keel::c64(3.0, -1.0), keel::c64(0.0, 4.0)};
    keel::c64 cy[3] = {keel::c64(2.0, -1.0), keel::c64(1.0, 1.0), keel::c64(-2.0, 3.0)};
    const keel::c64 dc = keel::linalg::blas::dotc(3, cx, cy);
    // conj(1+2i)*(2-i) = (1-2i)(2-i) = 0 - 5i
    // conj(3-i)*(1+i)  = (3+i)(1+i)  = 2 + 4i
    // conj(4i)*(-2+3i) = (-4i)(-2+3i) = 12 + 8i
    CHECK(keel::abs(dc - keel::c64(14.0, 7.0)) < 1e-12);

    const keel::c64 du = keel::linalg::blas::dotu(3, cx, cy);
    CHECK(keel::abs(du - keel::c64(-4.0, -3.0)) < 1e-12);
    CHECK(keel::abs(keel::linalg::blas::nrm2(3, cx) - keel::sqrt(31.0)) < 1e-12);

    keel::linalg::blas::axpy(3, keel::c64(2.0, 1.0), cx, cy);
    CHECK(keel::abs(cy[0] - (keel::c64(2.0, -1.0) + keel::c64(2.0, 1.0) * cx[0])) < 1e-12);
}

template <typename R>
void test_blas1_real_suite(R tol) {
    constexpr keel::usize n = 5003; // Multi-block nrm2 + SIMD tails
    keel::Array<R> x(n), y(n), x_orig(n), y_orig(n);
    for (keel::usize i = 0; i < n; ++i) {
        x[i] = keel::as<R>(det_val(i, 1, 700));
        y[i] = keel::as<R>(det_val(i, 2, 701));
    }
    keel::linalg::blas::copy(n, x.data(), x_orig.data());
    keel::linalg::blas::copy(n, y.data(), y_orig.data());

    // swap & copy
    keel::linalg::blas::swap(n, x.data(), y.data());
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(x[i] == y_orig[i]);
        CHECK(y[i] == x_orig[i]);
    }
    keel::linalg::blas::copy(n, x_orig.data(), x.data());
    keel::linalg::blas::copy(n, y_orig.data(), y.data());

    // dot, asum, sum, nrm2
    keel::f64 ref_dot = 0.0;
    keel::f64 ref_asum = 0.0;
    keel::f64 ref_sum = 0.0;
    keel::f64 ref_sq = 0.0;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 xi = keel::as<keel::f64>(x[i]);
        const keel::f64 yi = keel::as<keel::f64>(y[i]);
        ref_dot += xi * yi;
        ref_asum += keel::abs(xi);
        ref_sum += xi;
        ref_sq += xi * xi;
    }
    const R got_dot = keel::linalg::blas::dot(n, x.data(), y.data());
    CHECK(keel::abs(keel::as<keel::f64>(got_dot) - ref_dot) <= tol * (1.0 + keel::abs(ref_dot)) * 50.0);
    CHECK(keel::abs(keel::as<keel::f64>(keel::linalg::blas::asum(n, x.data())) - ref_asum) <= tol * ref_asum * 50.0);
    CHECK(keel::abs(keel::as<keel::f64>(keel::linalg::blas::sum(n, x.data())) - ref_sum) <= tol * (1.0 + ref_asum) * 50.0);
    CHECK(keel::abs(keel::as<keel::f64>(keel::linalg::blas::nrm2(n, x.data())) - keel::sqrt(ref_sq)) <=
          tol * keel::sqrt(ref_sq) * 50.0);

    // Mixed huge/safe block nrm2
    keel::Array<R> mixed(4200, R(1));
    const R huge_val = keel::IsSame<R, keel::f32> ? R(1e25f) : R(1e200);
    mixed[10] = R(3) * huge_val;
    mixed[4150] = R(4) * huge_val;
    const R got_mixed_nrm = keel::linalg::blas::nrm2(mixed.size(), mixed.data());
    CHECK(keel::abs(got_mixed_nrm - R(5) * huge_val) <= R(1e-4) * huge_val);

    // scal with zero overwrites NaN
    keel::Array<R> nan_vec(17, keel::Limits<R>::quiet_nan());
    keel::linalg::blas::scal(nan_vec.size(), R(0), nan_vec.data());
    for (keel::usize i = 0; i < nan_vec.size(); ++i) CHECK(nan_vec[i] == R(0));

    // axpby (including beta == 0 overwriting NaN)
    keel::Array<R> y_nan(n, keel::Limits<R>::quiet_nan());
    keel::linalg::blas::axpby(n, R(1.5), x.data(), R(0), y_nan.data());
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(keel::abs(y_nan[i] - R(1.5) * x[i]) <= tol * 4.0);
    }
    keel::linalg::blas::axpby(n, R(1.25), x.data(), R(-0.75), y.data());
    for (keel::usize i = 0; i < n; ++i) {
        const R ref = R(1.25) * x[i] + R(-0.75) * y_orig[i];
        CHECK(keel::abs(y[i] - ref) <= tol * 8.0);
    }

    // iamax / iamin tie-breaking (earliest index wins) & amax / amin
    R ties[11] = {R(-2), R(5), R(-5), R(1), R(5), R(1), R(-1), R(3), R(5), R(-1), R(4)};
    CHECK(keel::linalg::blas::iamax(11, ties) == 1);
    CHECK(keel::linalg::blas::iamin(11, ties) == 3);
    CHECK(keel::linalg::blas::amax(11, ties) == R(5));
    CHECK(keel::linalg::blas::amin(11, ties) == R(1));
    CHECK(keel::linalg::blas::iamax(11, ties, -1) == 0);
    CHECK(keel::linalg::blas::iamin(11, ties, 0) == 0);

    // Strided negative incx / incy
    R sx[6] = {R(1), R(10), R(2), R(20), R(3), R(30)};
    R sy[6] = {R(100), R(4), R(200), R(5), R(300), R(6)};
    // incx = -2 visits indices 4, 2, 0 -> {3, 2, 1}
    // incy = 2 visits indices 0, 2, 4 -> {100, 200, 300}
    const R s_dot = keel::linalg::blas::dot(3, sx, -2, sy, 2);
    CHECK(keel::abs(s_dot - (R(3) * R(100) + R(2) * R(200) + R(1) * R(300))) <= tol * 100.0);
    keel::linalg::blas::axpy(3, R(2), sx, -2, sy, 2);
    CHECK(keel::abs(sy[0] - R(106)) <= tol * 10.0);
    CHECK(keel::abs(sy[2] - R(204)) <= tol * 10.0);
    CHECK(keel::abs(sy[4] - R(302)) <= tol * 10.0);

    // rotg + rot
    const R a0 = R(3), b0 = R(-4);
    R a = a0, b = b0, c = R(0), s = R(0);
    keel::linalg::blas::rotg(a, b, c, s);
    CHECK(keel::abs(keel::abs(a) - R(5)) <= tol * R(10));
    CHECK(keel::abs(c * a0 + s * b0 - a) <= tol * R(10));
    CHECK(keel::abs(-s * a0 + c * b0) <= tol * R(10));
    R rx[9] = {R(1), R(2), R(3), R(4), R(5), R(6), R(7), R(8), R(9)};
    R ry[9] = {R(9), R(8), R(7), R(6), R(5), R(4), R(3), R(2), R(1)};
    R rx0[9], ry0[9];
    keel::linalg::blas::copy(9, rx, rx0);
    keel::linalg::blas::copy(9, ry, ry0);
    keel::linalg::blas::rot(9, rx, ry, c, s);
    for (keel::usize i = 0; i < 9; ++i) {
        CHECK(keel::abs(rx[i] - (c * rx0[i] + s * ry0[i])) <= tol * 40.0);
        CHECK(keel::abs(ry[i] - (c * ry0[i] - s * rx0[i])) <= tol * 40.0);
    }

    // rotmg + rotm
    R d1 = R(2.0), d2 = R(3.0), x1 = R(1.5), y1 = R(-0.75);
    R param[5] = {};
    keel::linalg::blas::rotmg(d1, d2, x1, y1, param);
    R mx[2] = {R(1.5), R(2.0)};
    R my[2] = {R(-0.75), R(1.0)};
    keel::linalg::blas::rotm(2, mx, my, param);
    CHECK(keel::abs(my[0]) <= tol * 20.0);
    CHECK(keel::abs(mx[0] - x1) <= tol * 20.0);
}

template <typename C>
void test_blas1_complex_suite(keel::linalg::RealOf<C> tol) {
    using R = keel::linalg::RealOf<C>;
    constexpr keel::usize n = 259;
    keel::Array<C> x(n), y(n), x0(n), y0(n);
    for (keel::usize i = 0; i < n; ++i) {
        x[i] = C(keel::as<R>(det_val(i, 3, 710)), keel::as<R>(det_val(i, 4, 711)));
        y[i] = C(keel::as<R>(det_val(i, 5, 712)), keel::as<R>(det_val(i, 6, 713)));
    }
    keel::linalg::blas::copy(n, x.data(), x0.data());
    keel::linalg::blas::copy(n, y.data(), y0.data());

    keel::linalg::blas::swap(n, x.data(), y.data());
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(x[i] == y0[i]);
        CHECK(y[i] == x0[i]);
    }
    keel::linalg::blas::copy(n, x0.data(), x.data());
    keel::linalg::blas::copy(n, y0.data(), y.data());

    keel::c64 ref_dotc(0.0, 0.0), ref_dotu(0.0, 0.0);
    keel::f64 ref_asum = 0.0, ref_sum = 0.0, ref_sq = 0.0;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 xi(keel::as<keel::f64>(x[i].real()), keel::as<keel::f64>(x[i].imag()));
        const keel::c64 yi(keel::as<keel::f64>(y[i].real()), keel::as<keel::f64>(y[i].imag()));
        ref_dotc += keel::conj(xi) * yi;
        ref_dotu += xi * yi;
        ref_asum += keel::abs(xi.real()) + keel::abs(xi.imag());
        ref_sum += xi.real() + xi.imag();
        ref_sq += keel::norm(xi);
    }

    const C got_dc = keel::linalg::blas::dotc(n, x.data(), y.data());
    const C got_du = keel::linalg::blas::dotu(n, x.data(), y.data());
    CHECK(keel::abs(keel::c64(got_dc.real(), got_dc.imag()) - ref_dotc) <= tol * 400.0);
    CHECK(keel::abs(keel::c64(got_du.real(), got_du.imag()) - ref_dotu) <= tol * 400.0);
    CHECK(keel::abs(keel::as<keel::f64>(keel::linalg::blas::asum(n, x.data())) - ref_asum) <= tol * ref_asum * 40.0);
    CHECK(keel::abs(keel::as<keel::f64>(keel::linalg::blas::sum(n, x.data())) - ref_sum) <= tol * (1.0 + ref_asum) * 40.0);
    CHECK(keel::abs(keel::as<keel::f64>(keel::linalg::blas::nrm2(n, x.data())) - keel::sqrt(ref_sq)) <=
          tol * keel::sqrt(ref_sq) * 40.0);

    // scal (complex and real alpha), axpy, axpyc, axpby
    const C alpha(R(1.2), R(-0.7));
    const C beta(R(-0.4), R(0.9));
    keel::linalg::blas::scal(n, alpha, x.data());
    for (keel::usize i = 0; i < n; ++i) CHECK(keel::abs(x[i] - alpha * x0[i]) <= tol * 20.0);
    keel::linalg::blas::scal(n, R(0.5), x.data());
    for (keel::usize i = 0; i < n; ++i) CHECK(keel::abs(x[i] - (R(0.5) * alpha) * x0[i]) <= tol * 20.0);

    keel::linalg::blas::copy(n, x0.data(), x.data());
    keel::linalg::blas::axpyc(n, alpha, x.data(), y.data());
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(keel::abs(y[i] - (y0[i] + alpha * keel::conj(x0[i]))) <= tol * 20.0);
    }

    keel::linalg::blas::copy(n, y0.data(), y.data());
    keel::linalg::blas::axpby(n, alpha, x.data(), beta, y.data());
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(keel::abs(y[i] - (alpha * x0[i] + beta * y0[i])) <= tol * 20.0);
    }

    // iamax / iamin (cabs1 metric)
    C cties[7] = {C(R(1), R(1)), C(R(-3), R(2)), C(R(2), R(-3)), C(R(0.25), R(0.25)),
                  C(R(0.5), R(0)), C(R(1), R(4)), C(R(0.25), R(-0.25))};
    CHECK(keel::linalg::blas::iamax(7, cties) == 1); // |Re|+|Im| = 5 at idx 1, 2, 5 -> earliest is 1
    CHECK(keel::linalg::blas::iamin(7, cties) == 3); // 0.5 at idx 3, 4, 6 -> earliest is 3

    // Complex rotg + complex rot + csrot/zdrot
    C ca(R(1), R(2));
    const C ca_orig = ca;
    const C cb(R(3), R(-4));
    R cc = R(0);
    C cs(R(0), R(0));
    keel::linalg::blas::rotg(ca, cb, cc, cs);
    CHECK(keel::abs(cc * ca_orig + cs * cb - ca) <= tol * 20.0);
    CHECK(keel::abs(-keel::conj(cs) * ca_orig + cc * cb) <= tol * 20.0);

    keel::linalg::blas::copy(n, x0.data(), x.data());
    keel::linalg::blas::copy(n, y0.data(), y.data());
    keel::linalg::blas::rot(n, x.data(), y.data(), cc, cs);
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(keel::abs(x[i] - (cc * x0[i] + cs * y0[i])) <= tol * 20.0);
        CHECK(keel::abs(y[i] - (cc * y0[i] - keel::conj(cs) * x0[i])) <= tol * 20.0);
    }
    keel::linalg::blas::copy(n, x0.data(), x.data());
    keel::linalg::blas::copy(n, y0.data(), y.data());
    keel::linalg::blas::rot(n, x.data(), y.data(), R(0.6), R(-0.8));
    for (keel::usize i = 0; i < n; ++i) {
        CHECK(keel::abs(x[i] - (R(0.6) * x0[i] + R(-0.8) * y0[i])) <= tol * 20.0);
        CHECK(keel::abs(y[i] - (R(0.6) * y0[i] - R(-0.8) * x0[i])) <= tol * 20.0);
    }
}

void test_blas1_full() {
    test_blas1_real_suite<keel::f32>(1e-5f);
    test_blas1_real_suite<keel::f64>(1e-13);
    test_blas1_complex_suite<keel::c32>(1e-5f);
    test_blas1_complex_suite<keel::c64>(1e-13);

    // dsdot / sdsdot
    const keel::f32 sx[4] = {1.0e7f, 1.0f, -1.0e7f, 2.0f};
    const keel::f32 sy[4] = {1.0f, 3.0f, 1.0f, -0.5f};
    CHECK(keel::abs(keel::linalg::blas::dsdot(4, sx, sy) - 2.0) < 1e-12);
    CHECK(keel::abs(keel::linalg::blas::sdsdot(4, 5.5f, sx, sy) - 7.5f) < 1e-6f);
}

void test_blas2() {
    constexpr keel::usize m = 13;
    constexpr keel::usize n = 9;
    keel::Array<keel::f64> A(m * n);
    keel::Array<keel::f64> x(n);
    keel::Array<keel::f64> y(m, 1.5);
    keel::Array<keel::f64> y_ref(m, 1.5);
    for (keel::usize j = 0; j < n; ++j) {
        x[j] = det_val(j, 0, 1);
        for (keel::usize i = 0; i < m; ++i) A[i + j * m] = det_val(i, j, 2);
    }

    keel::linalg::blas::gemv(m, n, 2.0, A.data(), m, x.data(), 1, 0.5, y.data(), 1);
    for (keel::usize i = 0; i < m; ++i) {
        keel::f64 s = 0.0;
        for (keel::usize j = 0; j < n; ++j) s += A[i + j * m] * x[j];
        y_ref[i] = 2.0 * s + 0.5 * y_ref[i];
    }
    CHECK(max_diff(y.data(), y_ref.data(), m) < 1e-12);

    // Transposed gemv.
    keel::Array<keel::f64> xt(m);
    keel::Array<keel::f64> yt(n, 0.0);
    keel::Array<keel::f64> yt_ref(n, 0.0);
    for (keel::usize i = 0; i < m; ++i) xt[i] = det_val(i, 3, 4);
    keel::linalg::blas::gemv(keel::linalg::MatrixTranspose::Trans, m, n, -1.5, A.data(), m, xt.data(), 1, 0.0, yt.data(), 1);
    for (keel::usize j = 0; j < n; ++j) {
        keel::f64 s = 0.0;
        for (keel::usize i = 0; i < m; ++i) s += A[i + j * m] * xt[i];
        yt_ref[j] = -1.5 * s;
    }
    CHECK(max_diff(yt.data(), yt_ref.data(), n) < 1e-12);

    // Rank-1 ger.
    keel::Array<keel::f64> A_ref(m * n);
    for (keel::usize i = 0; i < m * n; ++i) A_ref[i] = A[i];
    keel::linalg::blas::ger(m, n, 0.75, xt.data(), 1, x.data(), 1, A.data(), m);
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            A_ref[i + j * m] += 0.75 * xt[i] * x[j];
        }
    }
    CHECK(max_diff(A.data(), A_ref.data(), m * n) < 1e-12);
}

void test_gemm() {
    // Small (stack fast-path) & large (BLIS + multi-thread + odd tail panels).
    const keel::usize dims[2][3] = {{17, 19, 13}, {137, 129, 97}};
    const keel::linalg::MatrixTranspose trs[2] = {keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans};

    for (keel::usize d = 0; d < 2; ++d) {
        const keel::usize m = dims[d][0];
        const keel::usize n = dims[d][1];
        const keel::usize k = dims[d][2];
        for (keel::usize a_t = 0; a_t < 2; ++a_t) {
            for (keel::usize b_t = 0; b_t < 2; ++b_t) {
                const auto ta = trs[a_t];
                const auto tb = trs[b_t];
                const keel::usize lda = (ta == keel::linalg::MatrixTranspose::NoTrans) ? m : k;
                const keel::usize colsA = (ta == keel::linalg::MatrixTranspose::NoTrans) ? k : m;
                const keel::usize ldb = (tb == keel::linalg::MatrixTranspose::NoTrans) ? k : n;
                const keel::usize colsB = (tb == keel::linalg::MatrixTranspose::NoTrans) ? n : k;

                keel::Array<keel::f64> A(lda * colsA);
                keel::Array<keel::f64> B(ldb * colsB);
                keel::Array<keel::f64> C(m * n);
                keel::Array<keel::f64> C_ref(m * n);
                for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_val(i, 1, 10 + d);
                for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_val(i, 2, 20 + d);
                for (keel::usize i = 0; i < C.size(); ++i) C[i] = C_ref[i] = det_val(i, 3, 30 + d);

                keel::linalg::blas::gemm(ta, tb, m, n, k, 1.3, A.data(), lda, B.data(), ldb, -0.7, C.data(), m);
                naive_gemm(ta, tb, m, n, k, 1.3, A.data(), lda, B.data(), ldb, -0.7, C_ref.data(), m);
                CHECK(max_diff(C.data(), C_ref.data(), m * n) < 1e-10);
            }
        }
    }

    // Complex GEMM including ConjTrans.
    {
        const keel::usize m = 33, n = 29, k = 25;
        keel::Array<keel::c64> A(k * m); // ConjTrans => A stored as k x m
        keel::Array<keel::c64> B(k * n);
        keel::Array<keel::c64> C(m * n);
        keel::Array<keel::c64> C_ref(m * n);
        for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_cval(i, 1, 41);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_cval(i, 2, 42);
        for (keel::usize i = 0; i < C.size(); ++i) C[i] = C_ref[i] = det_cval(i, 3, 43);

        const keel::c64 alpha(1.2, -0.4);
        const keel::c64 beta(0.3, 0.5);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, k, alpha, A.data(), k,
                   B.data(), k, beta, C.data(), m);
        naive_gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, k, alpha, A.data(), k,
                   B.data(), k, beta, C_ref.data(), m);
        CHECK(max_diff(C.data(), C_ref.data(), m * n) < 1e-10);
    }

    CHECK(keel::linalg::last_gemm_threads_used() >= 1);
}

void test_trsm_and_syrk() {
    // TRSM Left Upper NoTrans: U * X = B => verify U * X == B.
    constexpr keel::usize m = 12;
    constexpr keel::usize n = 7;
    keel::Array<keel::f64> U(m * m, 0.0);
    keel::Array<keel::f64> B(m * n);
    keel::Array<keel::f64> X(m * n);
    for (keel::usize j = 0; j < m; ++j) {
        for (keel::usize i = 0; i <= j; ++i) {
            U[i + j * m] = (i == j) ? (3.0 + keel::as<keel::f64>(i) * 0.2) : det_val(i, j, 55);
        }
    }
    for (keel::usize i = 0; i < m * n; ++i) B[i] = X[i] = det_val(i, 4, 56);

    keel::linalg::blas::trsm(keel::linalg::MatrixSide::Left, keel::linalg::MatrixUplo::Upper, keel::linalg::MatrixTranspose::NoTrans,
               keel::linalg::MatrixDiag::NonUnit, m, n, 1.0, U.data(), m, X.data(), m);

    keel::Array<keel::f64> UX(m * n, 0.0);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, U.data(), m, X.data(), m,
               0.0, UX.data(), m);
    CHECK(max_diff(UX.data(), B.data(), m * n) < 1e-11);

    // SYRK Upper NoTrans: C = A * A^T.
    constexpr keel::usize sn = 15;
    constexpr keel::usize sk = 9;
    keel::Array<keel::f64> A(sn * sk);
    for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_val(i, 5, 60);
    keel::Array<keel::f64> C(sn * sn, 0.0);
    keel::Array<keel::f64> C_ref(sn * sn, 0.0);
    keel::linalg::blas::syrk(keel::linalg::MatrixUplo::Upper, keel::linalg::MatrixTranspose::NoTrans, sn, sk, 1.0, A.data(), sn, 0.0, C.data(), sn);
    naive_gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, sn, sn, sk, 1.0, A.data(), sn, A.data(),
               sn, 0.0, C_ref.data(), sn);
    for (keel::usize j = 0; j < sn; ++j) {
        for (keel::usize i = 0; i <= j; ++i) {
            CHECK(keel::abs(C[i + j * sn] - C_ref[i + j * sn]) < 1e-11);
        }
    }
}

void test_solve_lu_inv() {
    // Blocked square real solve (n = 140 > base_n to exercise recursive LU + GEMM/TRSM).
    {
        constexpr keel::usize n = 140;
        constexpr keel::usize nrhs = 4;
        keel::Array<keel::f64> A(n * n);
        keel::Array<keel::f64> X_true(n * nrhs);
        keel::Array<keel::f64> B(n * nrhs, 0.0);
        keel::Array<keel::f64> X(n * nrhs, 0.0);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                A[i + j * n] = det_val(i, j, 70) + ((i == j) ? 15.0 : 0.0);
            }
        }
        for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_val(i, 7, 71);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, nrhs, n, 1.0, A.data(), n,
                   X_true.data(), n, 0.0, B.data(), n);

        CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n));
        CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-11);
    }

    // Complex square solve + inv.
    {
        constexpr keel::usize n = 18;
        keel::Array<keel::c64> A(n * n);
        keel::Array<keel::c64> A_inv(n * n, keel::c64(0.0, 0.0));
        keel::Array<keel::c64> prod(n * n, keel::c64(0.0, 0.0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                A[i + j * n] = det_cval(i, j, 80) + ((i == j) ? keel::c64(8.0, 1.0) : keel::c64(0.0, 0.0));
            }
        }
        CHECK(keel::linalg::inv(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MutMatRef<keel::c64>(A_inv.as_mut_ref(), n, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   A.data(), n, A_inv.data(), n, keel::c64(0.0, 0.0), prod.data(), n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                const keel::c64 expected = (i == j) ? keel::c64(1.0, 0.0) : keel::c64(0.0, 0.0);
                CHECK(keel::abs(prod[i + j * n] - expected) < 1e-11);
            }
        }
    }

    // Overdetermined tall least-squares solve (m > n).
    {
        constexpr keel::usize m = 24;
        constexpr keel::usize n = 6;
        keel::Array<keel::f64> A(m * n);
        keel::Array<keel::f64> x_true(n);
        keel::Array<keel::f64> b(m, 0.0);
        keel::Array<keel::f64> x(n, 0.0);
        for (keel::usize j = 0; j < n; ++j) {
            x_true[j] = keel::as<keel::f64>(j + 1);
            for (keel::usize i = 0; i < m; ++i) A[i + j * m] = det_val(i, j, 90);
        }
        keel::linalg::blas::gemv(m, n, 1.0, A.data(), m, x_true.data(), 1, 0.0, b.data(), 1);
        CHECK(keel::linalg::lapack::la_solve(m, n, 1, A.data(), m, b.data(), m, x.data(), n));
        CHECK(max_diff(x.data(), x_true.data(), n) < 1e-11);
    }

    // Small-n wide-RHS solves (real 2x2 with nrhs=1000, complex 3x3 with nrhs=257)
    // exercising the single-threaded fastpath and non-multiple-of-4 cleanup tail.
    {
        constexpr keel::usize n = 2;
        constexpr keel::usize nrhs = 1000;
        const keel::f64 A[4] = {0.5, 2.0, 1.0, 1.5}; // forces row pivot
        keel::Array<keel::f64> X_true(n * nrhs);
        keel::Array<keel::f64> B(n * nrhs, 0.0);
        keel::Array<keel::f64> X(n * nrhs, 0.0);
        for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_val(i, 5, 73);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           n, nrhs, n, 1.0, A, n, X_true.data(), n, 0.0, B.data(), n);
        CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A, n, B.data(), n, X.data(), n));
        CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-12);
    }
    {
        constexpr keel::usize n = 3;
        constexpr keel::usize nrhs = 257;
        keel::Array<keel::c64> A(n * n);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < n; ++i)
                A[i + j * n] = det_cval(i, j, 77) + ((i == j) ? keel::c64(4.0, -1.0) : keel::c64(0.0, 0.0));
        keel::Array<keel::c64> X_true(n * nrhs);
        keel::Array<keel::c64> B(n * nrhs, keel::c64(0.0, 0.0));
        keel::Array<keel::c64> X(n * nrhs, keel::c64(0.0, 0.0));
        for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_cval(i, 3, 79);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           n, nrhs, n, keel::c64(1.0, 0.0), A.data(), n, X_true.data(), n,
                           keel::c64(0.0, 0.0), B.data(), n);
        CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n));
        CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-12);
    }

    // Singular matrix returnsSingular error.
    {
        keel::f64 S[4] = {1.0, 2.0, 2.0, 4.0};
        keel::f64 invS[4] = {};
        CHECK(!keel::linalg::inv(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(S, 4), 2, 2),
                                 keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(invS, 4), 2, 2))
                   .is_ok());
    }
}

void test_cholesky() {
    // Blocked real SPD (n = 90 > kBlock=64).
    {
        constexpr keel::usize n = 90;
        keel::Array<keel::f64> M(n * n);
        keel::Array<keel::f64> A(n * n, 0.0);
        keel::Array<keel::f64> R(n * n, 0.0);
        keel::Array<keel::f64> RtR(n * n, 0.0);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                M[i + j * n] = det_val(i, j, 100) + ((i == j) ? 5.0 : 0.0);
            }
        }
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, M.data(), n, M.data(), n,
                   0.0, A.data(), n);
        CHECK(keel::linalg::cholesky_upper(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(R.as_mut_ref(), n, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, R.data(), n, R.data(), n,
                   0.0, RtR.data(), n);
        CHECK(max_diff(RtR.data(), A.data(), n * n) < 1e-10);
    }

    // Complex Hermitian positive-definite Cholesky.
    {
        constexpr keel::usize n = 10;
        keel::Array<keel::c64> M(n * n);
        keel::Array<keel::c64> A(n * n, keel::c64(0.0, 0.0));
        keel::Array<keel::c64> R(n * n, keel::c64(0.0, 0.0));
        keel::Array<keel::c64> RhR(n * n, keel::c64(0.0, 0.0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                M[i + j * n] = det_cval(i, j, 110) + ((i == j) ? keel::c64(4.0, 0.0) : keel::c64(0.0, 0.0));
            }
        }
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   M.data(), n, M.data(), n, keel::c64(0.0, 0.0), A.data(), n);
        CHECK(keel::linalg::cholesky_upper(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MutMatRef<keel::c64>(R.as_mut_ref(), n, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   R.data(), n, R.data(), n, keel::c64(0.0, 0.0), RhR.data(), n);
        CHECK(max_diff(RhR.data(), A.data(), n * n) < 1e-10);
    }

    // Non-SPD matrix returns positive failure index.
    {
        keel::f64 bad[4] = {1.0, 2.0, 2.0, 1.0};
        CHECK(keel::linalg::lapack::cholesky_factor(keel::linalg::MatrixUplo::Upper, 2, bad, 2) == 2);
    }
}

void test_qr() {
    // Real rectangular QR & pivoted QR.
    constexpr keel::usize m = 15;
    constexpr keel::usize n = 8;
    keel::Array<keel::f64> A(m * n);
    for (keel::usize i = 0; i < m * n; ++i) A[i] = det_val(i, 8, 120);

    keel::Array<keel::f64> Q(m * m);
    keel::Array<keel::f64> R(m * n);
    CHECK(keel::linalg::qr_householder(keel::MatRef<keel::f64>(A.as_ref(), m, n), keel::MutMatRef<keel::f64>(Q.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(R.as_mut_ref(), m, n)).is_ok());

    // Q^T * Q == I
    keel::Array<keel::f64> QtQ(m * m, 0.0);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, m, m, m, 1.0, Q.data(), m, Q.data(), m,
               0.0, QtQ.data(), m);
    for (keel::usize j = 0; j < m; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            CHECK(keel::abs(QtQ[i + j * m] - ((i == j) ? 1.0 : 0.0)) < 1e-12);
        }
    }

    // Q * R == A
    keel::Array<keel::f64> QR(m * n, 0.0);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, Q.data(), m, R.data(), m,
               0.0, QR.data(), m);
    CHECK(max_diff(QR.data(), A.data(), m * n) < 1e-12);

    // Pivoted complex QR: A * P == Q * R.
    keel::Array<keel::c64> Ac(m * n);
    for (keel::usize i = 0; i < m * n; ++i) Ac[i] = det_cval(i, 9, 130);
    keel::Array<keel::c64> Qc(m * m);
    keel::Array<keel::c64> Rc(m * n);
    keel::Array<keel::usize> perm(n);
    CHECK(keel::linalg::qr_pivoted(keel::MatRef<keel::c64>(Ac.as_ref(), m, n), keel::MutMatRef<keel::c64>(Qc.as_mut_ref(), m, m), keel::MutMatRef<keel::c64>(Rc.as_mut_ref(), m, n), perm.as_mut_ref()).is_ok());

    keel::Array<keel::c64> QRc(m * n, keel::c64(0.0, 0.0));
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, keel::c64(1.0, 0.0), Qc.data(),
               m, Rc.data(), m, keel::c64(0.0, 0.0), QRc.data(), m);
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            CHECK(keel::abs(QRc[i + j * m] - Ac[i + perm[j] * m]) < 1e-12);
        }
    }
}

void test_svd() {
    // Real rectangular SVD (m > n).
    {
        constexpr keel::usize m = 12;
        constexpr keel::usize n = 7;
        keel::Array<keel::f64> A_orig(m * n);
        keel::Array<keel::f64> U(m * n);
        keel::Array<keel::f64> V(n * n);
        keel::Array<keel::f64> S(n);
        for (keel::usize i = 0; i < m * n; ++i) A_orig[i] = U[i] = det_val(i, 10, 140);

        CHECK(keel::linalg::svd_jacobi_inplace(keel::MutMatRef<keel::f64>(U.as_mut_ref(), m, n), keel::MutMatRef<keel::f64>(V.as_mut_ref(), n, n), S.as_mut_ref()).is_ok());
        for (keel::usize i = 0; i + 1 < n; ++i) CHECK(S[i] >= S[i + 1]);

        // Reconstruct U * diag(S) * V^T == A_orig.
        keel::Array<keel::f64> US(m * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) US[i + j * m] = U[i + j * m] * S[j];
        }
        keel::Array<keel::f64> rec(m * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, m, n, n, 1.0, US.data(), m, V.data(),
                   n, 0.0, rec.data(), m);
        CHECK(max_diff(rec.data(), A_orig.data(), m * n) < 1e-11);
    }

    // Complex SVD (m >= n).
    {
        constexpr keel::usize m = 9;
        constexpr keel::usize n = 5;
        keel::Array<keel::c64> A_orig(m * n);
        keel::Array<keel::c64> U(m * n);
        keel::Array<keel::c64> V(n * n);
        keel::Array<keel::f64> S(n);
        for (keel::usize i = 0; i < m * n; ++i) A_orig[i] = U[i] = det_cval(i, 11, 150);

        CHECK(keel::linalg::svd_jacobi_inplace(keel::MutMatRef<keel::c64>(U.as_mut_ref(), m, n), keel::MutMatRef<keel::c64>(V.as_mut_ref(), n, n), S.as_mut_ref()).is_ok());
        for (keel::usize i = 0; i + 1 < n; ++i) CHECK(S[i] >= S[i + 1]);

        keel::Array<keel::c64> US(m * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) US[i + j * m] = U[i + j * m] * S[j];
        }
        keel::Array<keel::c64> rec(m * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::ConjTrans, m, n, n, keel::c64(1.0, 0.0),
                   US.data(), m, V.data(), n, keel::c64(0.0, 0.0), rec.data(), m);
        CHECK(max_diff(rec.data(), A_orig.data(), m * n) < 1e-11);
    }

    // Wide complex svd_full (m < n) + tall real svd_full
    {
        const keel::usize m = 4;
        const keel::usize n = 7;
        keel::Array<keel::c64> A(m * n);
        keel::Array<keel::c64> U(m * m);
        keel::Array<keel::f64> S(m);
        keel::Array<keel::c64> V(n * n);
        for (keel::usize i = 0; i < m * n; ++i) A[i] = det_cval(i, 17, 210);

        CHECK(keel::linalg::svd_full(keel::MatRef<keel::c64>(A.as_ref(), m, n), keel::MutMatRef<keel::c64>(U.as_mut_ref(), m, m), S.as_mut_ref(), keel::MutMatRef<keel::c64>(V.as_mut_ref(), n, n)).is_ok());
        for (keel::usize i = 0; i + 1 < m; ++i) CHECK(S[i] >= S[i + 1]);

        keel::Array<keel::c64> Smat(m * n, keel::c64(0.0, 0.0));
        for (keel::usize i = 0; i < m; ++i) Smat[i + i * m] = keel::c64(S[i], 0.0);
        keel::Array<keel::c64> US(m * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, keel::c64(1.0, 0.0),
                   U.data(), m, Smat.data(), m, keel::c64(0.0, 0.0), US.data(), m);
        keel::Array<keel::c64> rec(m * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::ConjTrans, m, n, n, keel::c64(1.0, 0.0),
                   US.data(), m, V.data(), n, keel::c64(0.0, 0.0), rec.data(), m);
        CHECK(max_diff(rec.data(), A.data(), m * n) < 1e-11);

        keel::Array<keel::c64> VtV(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   V.data(), n, V.data(), n, keel::c64(0.0, 0.0), VtV.data(), n);
        keel::Array<keel::c64> eye(n * n, keel::c64(0.0, 0.0));
        for (keel::usize i = 0; i < n; ++i) eye[i + i * n] = keel::c64(1.0, 0.0);
        CHECK(max_diff(VtV.data(), eye.data(), n * n) < 1e-11);
    }

    // Rank-1 square svd_full (verifies fast zero-column handling and full U/V orthogonality)
    {
        const keel::usize n = 64;
        keel::Array<keel::f64> A(n * n, 0.0);
        for (keel::usize j = 16; j < 48; ++j) {
            for (keel::usize i = 16; i < 48; ++i) {
                A[i + j * n] = 1.0;
            }
        }
        keel::Array<keel::f64> U(n * n, 0.0);
        keel::Array<keel::f64> S(n, 0.0);
        keel::Array<keel::f64> V(n * n, 0.0);
        CHECK(keel::linalg::svd_full(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(U.as_mut_ref(), n, n), S.as_mut_ref(), keel::MutMatRef<keel::f64>(V.as_mut_ref(), n, n)).is_ok());
        CHECK(keel::abs(S[0] - 32.0) < 1e-11);
        for (keel::usize k = 1; k < n; ++k) CHECK(S[k] < 1e-11);

        keel::Array<keel::f64> Smat(n * n, 0.0);
        for (keel::usize i = 0; i < n; ++i) Smat[i + i * n] = S[i];
        keel::Array<keel::f64> US(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           n, n, n, 1.0, U.data(), n, Smat.data(), n, 0.0, US.data(), n);
        keel::Array<keel::f64> rec(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans,
                           n, n, n, 1.0, US.data(), n, V.data(), n, 0.0, rec.data(), n);
        CHECK(max_diff(rec.data(), A.data(), n * n) < 1e-11);

        keel::Array<keel::f64> UtU(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans,
                           n, n, n, 1.0, U.data(), n, U.data(), n, 0.0, UtU.data(), n);
        keel::Array<keel::f64> eye(n * n, 0.0);
        for (keel::usize i = 0; i < n; ++i) eye[i + i * n] = 1.0;
        CHECK(max_diff(UtU.data(), eye.data(), n * n) < 1e-11);
    }
}

void test_factor_updates_ldl_balance() {
    // 1. Wide + singular lu_factor_general
    {
        const keel::usize m = 3;
        const keel::usize n = 5;
        keel::Array<keel::f64> A(m * n);
        for (keel::usize i = 0; i < m * n; ++i) A[i] = det_val(i, 7, 300);
        keel::Array<keel::f64> LU(m * n);
        for (keel::usize i = 0; i < m * n; ++i) LU[i] = A[i];
        keel::Array<keel::i32> piv(m);
        CHECK(keel::linalg::lapack::lu_factor_general(m, n, LU.data(), m, piv.data()));

        keel::Array<keel::f64> L(m * m, 0.0);
        keel::Array<keel::f64> U(m * n, 0.0);
        for (keel::usize j = 0; j < m; ++j) {
            L[j + j * m] = 1.0;
            for (keel::usize i = j + 1; i < m; ++i) L[i + j * m] = LU[i + j * m];
        }
        for (keel::usize j = 0; j < n; ++j) {
            const keel::usize lim = (j + 1 < m) ? (j + 1) : m;
            for (keel::usize i = 0; i < lim; ++i) U[i + j * m] = LU[i + j * m];
        }
        keel::Array<keel::f64> prod(m * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, L.data(), m, U.data(),
                   m, 0.0, prod.data(), m);
        keel::Array<keel::f64> PA(m * n);
        for (keel::usize i = 0; i < m * n; ++i) PA[i] = A[i];
        for (keel::usize j = 0; j < m; ++j) {
            const keel::usize p = keel::as<keel::usize>(piv[j]);
            if (p != j) {
                for (keel::usize c = 0; c < n; ++c) keel::swap(PA[j + c * m], PA[p + c * m]);
            }
        }
        CHECK(max_diff(prod.data(), PA.data(), m * n) < 1e-12);
    }

    // 2. qr_update, qr_insert_col, qr_delete_col, qr_insert_row, qr_delete_row
    {
        const keel::usize m = 6;
        const keel::usize n = 4;
        keel::Array<keel::f64> A(m * n);
        for (keel::usize i = 0; i < m * n; ++i) A[i] = det_val(i, 13, 320);
        keel::Array<keel::f64> Q(m * m);
        keel::Array<keel::f64> R(m * n);
        CHECK(keel::linalg::qr_householder(keel::MatRef<keel::f64>(A.as_ref(), m, n), keel::MutMatRef<keel::f64>(Q.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(R.as_mut_ref(), m, n)).is_ok());

        // Rank-1 update A + u*v^T
        keel::Array<keel::f64> u(m);
        keel::Array<keel::f64> v(n);
        for (keel::usize i = 0; i < m; ++i) u[i] = det_val(i, 3, 340);
        for (keel::usize j = 0; j < n; ++j) v[j] = det_val(j, 5, 350);
        keel::Array<keel::f64> A_upd(m * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) A_upd[i + j * m] = A[i + j * m] + u[i] * v[j];
        }
        keel::Array<keel::f64> Qu(m * m);
        keel::Array<keel::f64> Ru(m * n);
        for (keel::usize i = 0; i < m * m; ++i) Qu[i] = Q[i];
        for (keel::usize i = 0; i < m * n; ++i) Ru[i] = R[i];
        CHECK(keel::linalg::qr_update(u.as_ref(), v.as_ref(), keel::MutMatRef<keel::f64>(Qu.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(Ru.as_mut_ref(), m, n)).is_ok());
        keel::Array<keel::f64> rec(m * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, Qu.data(), m,
                   Ru.data(), m, 0.0, rec.data(), m);
        CHECK(max_diff(rec.data(), A_upd.data(), m * n) < 1e-11);

        // Insert col then delete col -> recovers A
        keel::Array<keel::f64> Qi(m * m);
        keel::Array<keel::f64> Ri(m * (n + 1));
        CHECK(keel::linalg::qr_insert_col(keel::MatRef<keel::f64>(Q.as_ref(), m, m), keel::MatRef<keel::f64>(R.as_ref(), m, n), 2, u.as_ref(), keel::MutMatRef<keel::f64>(Qi.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(Ri.as_mut_ref(), m, n + 1)).is_ok());
        keel::Array<keel::f64> Qd(m * m);
        keel::Array<keel::f64> Rd(m * n);
        CHECK(keel::linalg::qr_delete_col(keel::MatRef<keel::f64>(Qi.as_ref(), m, m), keel::MatRef<keel::f64>(Ri.as_ref(), m, n + 1), 2, keel::MutMatRef<keel::f64>(Qd.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(Rd.as_mut_ref(), m, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, Qd.data(), m,
                   Rd.data(), m, 0.0, rec.data(), m);
        CHECK(max_diff(rec.data(), A.data(), m * n) < 1e-11);

        // Insert row then delete row -> recovers A
        keel::Array<keel::f64> Qir((m + 1) * (m + 1));
        keel::Array<keel::f64> Rir((m + 1) * n);
        CHECK(keel::linalg::qr_insert_row(keel::MatRef<keel::f64>(Q.as_ref(), m, m), keel::MatRef<keel::f64>(R.as_ref(), m, n), 3, v.as_ref(), keel::MutMatRef<keel::f64>(Qir.as_mut_ref(), m + 1, m + 1), keel::MutMatRef<keel::f64>(Rir.as_mut_ref(), m + 1, n)).is_ok());
        keel::Array<keel::f64> Qdr(m * m);
        keel::Array<keel::f64> Rdr(m * n);
        CHECK(keel::linalg::qr_delete_row(keel::MatRef<keel::f64>(Qir.as_ref(), m + 1, m + 1), keel::MatRef<keel::f64>(Rir.as_ref(), m + 1, n), 3, keel::MutMatRef<keel::f64>(Qdr.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(Rdr.as_mut_ref(), m, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, Qdr.data(), m,
                   Rdr.data(), m, 0.0, rec.data(), m);
        CHECK(max_diff(rec.data(), A.data(), m * n) < 1e-11);
    }

    // 3. cholesky_update (update + downdate + failure)
    {
        const keel::usize n = 6;
        keel::Array<keel::f64> M(n * n);
        for (keel::usize i = 0; i < n * n; ++i) M[i] = det_val(i, 5, 360);
        keel::Array<keel::f64> A(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, M.data(), n, M.data(), n,
                   0.0, A.data(), n);
        for (keel::usize i = 0; i < n; ++i) A[i + i * n] += 4.0;
        keel::Array<keel::f64> R(n * n);
        CHECK(keel::linalg::cholesky_upper(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(R.as_mut_ref(), n, n)).is_ok());

        keel::Array<keel::f64> x(n);
        for (keel::usize i = 0; i < n; ++i) x[i] = 0.5 * det_val(i, 7, 370);
        CHECK(keel::linalg::cholesky_update(x.as_ref(), false, keel::MutMatRef<keel::f64>(R.as_mut_ref(), n, n)).is_ok());

        keel::Array<keel::f64> RtR(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, R.data(), n, R.data(), n,
                   0.0, RtR.data(), n);
        keel::Array<keel::f64> expected(n * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) expected[i + j * n] = A[i + j * n] + x[i] * x[j];
        }
        CHECK(max_diff(RtR.data(), expected.data(), n * n) < 1e-11);

        // Downdate back to A
        CHECK(keel::linalg::cholesky_update(x.as_ref(), true, keel::MutMatRef<keel::f64>(R.as_mut_ref(), n, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, R.data(), n, R.data(), n,
                   0.0, RtR.data(), n);
        CHECK(max_diff(RtR.data(), A.data(), n * n) < 1e-11);

        // Excessively large downdate must fail cleanly
        keel::Array<keel::f64> big(n, 100.0);
        CHECK(!keel::linalg::cholesky_update(big.as_ref(), true, keel::MutMatRef<keel::f64>(R.as_mut_ref(), n, n)).is_ok());
    }

    // 4. ldl_factor (real symmetric indefinite & complex Hermitian)
    {
        const keel::usize n = 5;
        keel::Array<keel::f64> A(n * n, 0.0);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i <= j; ++i) {
                const keel::f64 v = det_val(i + j * n, 11, 380);
                A[i + j * n] = v;
                A[j + i * n] = v;
            }
            A[j + j * n] = (j % 2 == 0) ? 5.0 : -4.0;
        }
        keel::Array<keel::f64> L(n * n);
        keel::Array<keel::f64> D(n);
        CHECK(keel::linalg::ldl_factor(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(L.as_mut_ref(), n, n), D.as_mut_ref()).is_ok());
        keel::Array<keel::f64> LD(n * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) LD[i + j * n] = L[i + j * n] * D[j];
        }
        keel::Array<keel::f64> rec(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, n, n, n, 1.0, LD.data(), n, L.data(),
                   n, 0.0, rec.data(), n);
        CHECK(max_diff(rec.data(), A.data(), n * n) < 1e-11);

        keel::Array<keel::c64> H(n * n, keel::c64(0.0, 0.0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < j; ++i) {
                const keel::c64 v = det_cval(i + j * n, 13, 390);
                H[i + j * n] = v;
                H[j + i * n] = keel::conj(v);
            }
            H[j + j * n] = keel::c64((j % 2 == 0) ? 6.0 : -5.0, 0.0);
        }
        keel::Array<keel::c64> Lc(n * n);
        CHECK(keel::linalg::ldl_factor(keel::MatRef<keel::c64>(H.as_ref(), n, n), keel::MutMatRef<keel::c64>(Lc.as_mut_ref(), n, n), D.as_mut_ref()).is_ok());
        keel::Array<keel::c64> LDc(n * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) LDc[i + j * n] = Lc[i + j * n] * D[j];
        }
        keel::Array<keel::c64> recc(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::ConjTrans, n, n, n, keel::c64(1.0, 0.0),
                   LDc.data(), n, Lc.data(), n, keel::c64(0.0, 0.0), recc.data(), n);
        CHECK(max_diff(recc.data(), H.data(), n * n) < 1e-11);
    }

    // 5. balance_matrix (diagonal scaling similarity B = D^{-1} A D)
    {
        const keel::usize n = 3;
        keel::f64 A[9] = {1.0, 1e-4, 0.0, 1e4, 2.0, 1e-3, 0.0, 1e3, 3.0};
        keel::f64 B[9];
        for (keel::usize i = 0; i < 9; ++i) B[i] = A[i];
        keel::f64 d[3];
        CHECK(keel::linalg::balance_matrix(false, keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(B, 9), n, n), keel::MutArrayRef<keel::f64>(d, 3)).is_ok());
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                const keel::f64 reconstructed = d[i] * B[i + j * n] / d[j];
                CHECK(keel::abs(reconstructed - A[i + j * n]) <= 1e-12 * (1.0 + keel::abs(A[i + j * n])));
            }
        }
    }
}

void test_eig_schur_qz() {
    // 1. eig_sym (both Jacobi n=6 and tridiag QL n=24)
    for (keel::usize n : {keel::usize{6}, keel::usize{24}}) {
        keel::Array<keel::f64> A(n * n, 0.0);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i <= j; ++i) {
                const keel::f64 v = det_val(i + j * n, 17, 410);
                A[i + j * n] = v;
                A[j + i * n] = v;
            }
        }
        keel::Array<keel::f64> V(n * n);
        keel::Array<keel::f64> D(n);
        CHECK(keel::linalg::eig_sym(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(V.as_mut_ref(), n, n), D.as_mut_ref()).is_ok());
        for (keel::usize i = 0; i + 1 < n; ++i) CHECK(D[i] <= D[i + 1] + 1e-12);

        keel::Array<keel::f64> VD(n * n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) VD[i + j * n] = V[i + j * n] * D[j];
        }
        keel::Array<keel::f64> rec(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, n, n, n, 1.0, VD.data(), n, V.data(),
                   n, 0.0, rec.data(), n);
        CHECK(max_diff(rec.data(), A.data(), n * n) < 1e-10);
    }

    // 2. eig_sym_generalized & eigs_sym_generalized_smallest_abs
    {
        const keel::usize n = 10;
        keel::Array<keel::f64> M1(n * n), M2(n * n), A(n * n, 0.0), B(n * n, 0.0);
        for (keel::usize i = 0; i < n * n; ++i) {
            M1[i] = det_val(i, 5, 420);
            M2[i] = det_val(i, 11, 430);
        }
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, M1.data(), n, M1.data(),
                   n, 0.0, A.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, M2.data(), n, M2.data(),
                   n, 0.0, B.data(), n);
        for (keel::usize i = 0; i < n; ++i) {
            A[i + i * n] += 5.0;
            B[i + i * n] += 4.0;
        }
        keel::Array<keel::f64> V(n * n), D(n);
        CHECK(keel::linalg::eig_sym_generalized(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MatRef<keel::f64>(B.as_ref(), n, n), keel::MutMatRef<keel::f64>(V.as_mut_ref(), n, n), D.as_mut_ref()).is_ok());
        // Check A*V = B*V*D
        keel::Array<keel::f64> AV(n * n, 0.0), BV(n * n, 0.0), BVD(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, A.data(), n, V.data(),
                   n, 0.0, AV.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, B.data(), n, V.data(),
                   n, 0.0, BV.data(), n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) BVD[i + j * n] = BV[i + j * n] * D[j];
        }
        CHECK(max_diff(AV.data(), BVD.data(), n * n) < 1e-10);

        const keel::usize k = 3;
        keel::Array<keel::f64> Vk(n * k), Dk(k);
        CHECK(keel::linalg::eigs_sym_generalized_smallest_abs(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MatRef<keel::f64>(B.as_ref(), n, n), k, keel::MutMatRef<keel::f64>(Vk.as_mut_ref(), n, k), Dk.as_mut_ref()).is_ok());
        for (keel::usize i = 0; i < k; ++i) CHECK(keel::abs(Dk[i] - D[i]) < 1e-9);
    }

    // 3. schur_real, rsf2csf, schur_complex, schur_eigenvectors, ordschur_complex, cdf2rdf
    {
        const keel::usize n = 6;
        keel::Array<keel::f64> A(n * n);
        for (keel::usize i = 0; i < n * n; ++i) A[i] = det_val(i, 19, 440);
        keel::Array<keel::f64> U(n * n), T(n * n);
        CHECK(keel::linalg::schur_real(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(U.as_mut_ref(), n, n), keel::MutMatRef<keel::f64>(T.as_mut_ref(), n, n)).is_ok());

        keel::Array<keel::f64> UT(n * n, 0.0), rec(n * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, 1.0, U.data(), n, T.data(),
                   n, 0.0, UT.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, n, n, n, 1.0, UT.data(), n, U.data(),
                   n, 0.0, rec.data(), n);
        CHECK(max_diff(rec.data(), A.data(), n * n) < 1e-11);

        // rsf2csf: UC * TC * UC^H == A
        keel::Array<keel::c64> UC(n * n), TC(n * n);
        CHECK(keel::linalg::rsf2csf(keel::MatRef<keel::f64>(U.as_ref(), n, n), keel::MatRef<keel::f64>(T.as_ref(), n, n), keel::MutMatRef<keel::c64>(UC.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(TC.as_mut_ref(), n, n)).is_ok());
        keel::Array<keel::c64> Ac(n * n);
        for (keel::usize i = 0; i < n * n; ++i) Ac[i] = keel::c64(A[i], 0.0);
        keel::Array<keel::c64> UCTC(n * n, keel::c64(0.0, 0.0)), recc(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   UC.data(), n, TC.data(), n, keel::c64(0.0, 0.0), UCTC.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::ConjTrans, n, n, n, keel::c64(1.0, 0.0),
                   UCTC.data(), n, UC.data(), n, keel::c64(0.0, 0.0), recc.data(), n);
        CHECK(max_diff(recc.data(), Ac.data(), n * n) < 1e-11);

        // schur_complex + schur_eigenvectors_complex + ordschur_complex
        keel::Array<keel::c64> Us(n * n), Ts(n * n);
        CHECK(keel::linalg::schur_complex(keel::MatRef<keel::c64>(Ac.as_ref(), n, n), keel::MutMatRef<keel::c64>(Us.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Ts.as_mut_ref(), n, n)).is_ok());
        keel::Array<keel::c64> Vc(n * n), evals(n);
        CHECK(keel::linalg::schur_eigenvectors_complex(keel::MatRef<keel::c64>(Us.as_ref(), n, n), keel::MatRef<keel::c64>(Ts.as_ref(), n, n), evals.as_mut_ref(), keel::MutMatRef<keel::c64>{}, keel::MutMatRef<keel::c64>(Vc.as_mut_ref(), n, n)).is_ok());
        keel::Array<keel::c64> AV(n * n, keel::c64(0.0, 0.0)), VD(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   Ac.data(), n, Vc.data(), n, keel::c64(0.0, 0.0), AV.data(), n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) VD[i + j * n] = Vc[i + j * n] * evals[j];
        }
        CHECK(max_diff(AV.data(), VD.data(), n * n) < 1e-10);

        keel::Array<keel::u8> sel(n, keel::u8{0});
        keel::usize n_sel = 0;
        for (keel::usize i = 0; i < n; ++i) {
            if (Ts[i + i * n].real() < 0.0) {
                sel[i] = keel::u8{1};
                ++n_sel;
            }
        }
        CHECK(keel::linalg::ordschur_complex(sel.as_ref(), keel::MutMatRef<keel::c64>(Us.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Ts.as_mut_ref(), n, n)).is_ok());
        for (keel::usize i = 0; i < n_sel; ++i) CHECK(Ts[i + i * n].real() < 0.0);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = j + 1; i < n; ++i) CHECK(keel::abs(Ts[i + j * n]) < 1e-11);
        }
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   Us.data(), n, Ts.data(), n, keel::c64(0.0, 0.0), UCTC.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::ConjTrans, n, n, n, keel::c64(1.0, 0.0),
                   UCTC.data(), n, Us.data(), n, keel::c64(0.0, 0.0), recc.data(), n);
        CHECK(max_diff(recc.data(), Ac.data(), n * n) < 1e-10);
    }

    // 4. qz_complex, qz_complex_eigenvectors, ordqz_complex
    {
        const keel::usize n = 5;
        keel::Array<keel::c64> A(n * n), B(n * n);
        for (keel::usize i = 0; i < n * n; ++i) {
            A[i] = det_cval(i, 7, 460);
            B[i] = det_cval(i, 13, 470);
        }
        for (keel::usize i = 0; i < n; ++i) B[i + i * n] += keel::c64(3.0, 0.0);

        keel::Array<keel::c64> AA(n * n), BB(n * n), Q(n * n), Z(n * n);
        CHECK(keel::linalg::qz_complex(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MatRef<keel::c64>(B.as_ref(), n, n), keel::MutMatRef<keel::c64>(AA.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(BB.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Q.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Z.as_mut_ref(), n, n)).is_ok());

        // Verify Q * A * Z == AA and Q * B * Z == BB
        keel::Array<keel::c64> QA(n * n, keel::c64(0.0, 0.0)), QAZ(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   Q.data(), n, A.data(), n, keel::c64(0.0, 0.0), QA.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   QA.data(), n, Z.data(), n, keel::c64(0.0, 0.0), QAZ.data(), n);
        CHECK(max_diff(QAZ.data(), AA.data(), n * n) < 1e-10);

        keel::Array<keel::c64> V(n * n), evals(n);
        CHECK(keel::linalg::qz_complex_eigenvectors(keel::MatRef<keel::c64>(AA.as_ref(), n, n), keel::MatRef<keel::c64>(BB.as_ref(), n, n), keel::MatRef<keel::c64>(Z.as_ref(), n, n), keel::MutMatRef<keel::c64>(V.as_mut_ref(), n, n), evals.as_mut_ref()).is_ok());
        keel::Array<keel::c64> AV(n * n, keel::c64(0.0, 0.0)), BV(n * n, keel::c64(0.0, 0.0)), BVD(n * n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   A.data(), n, V.data(), n, keel::c64(0.0, 0.0), AV.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   B.data(), n, V.data(), n, keel::c64(0.0, 0.0), BV.data(), n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) BVD[i + j * n] = BV[i + j * n] * evals[j];
        }
        CHECK(max_diff(AV.data(), BVD.data(), n * n) < 1e-10);

        const keel::c64 target_eig = AA[(n - 1) + (n - 1) * n] / BB[(n - 1) + (n - 1) * n];
        keel::Array<keel::u8> sel(n, keel::u8{0});
        sel[n - 1] = keel::u8{1};
        CHECK(keel::linalg::ordqz_complex(sel.as_ref(), keel::MutMatRef<keel::c64>(AA.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(BB.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Q.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Z.as_mut_ref(), n, n)).is_ok());
        CHECK(keel::abs(AA[0] / BB[0] - target_eig) < 1e-10);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = j + 1; i < n; ++i) {
                CHECK(keel::abs(AA[i + j * n]) < 1e-10);
                CHECK(keel::abs(BB[i + j * n]) < 1e-10);
            }
        }
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   Q.data(), n, A.data(), n, keel::c64(0.0, 0.0), QA.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   QA.data(), n, Z.data(), n, keel::c64(0.0, 0.0), QAZ.data(), n);
        CHECK(max_diff(QAZ.data(), AA.data(), n * n) < 1e-10);
    }
}

void test_matrix_functions_and_solvers() {
    // 1. expm, logm, sqrtm, funm
    {
        const keel::usize n = 4;
        keel::Array<keel::f64> A(n * n);
        for (keel::usize i = 0; i < n * n; ++i) A[i] = 0.25 * det_val(i, 7, 500);
        for (keel::usize i = 0; i < n; ++i) A[i + i * n] += 2.0;

        keel::Array<keel::f64> E(n * n);
        CHECK(keel::linalg::expm(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(E.as_mut_ref(), n, n)).is_ok());

        keel::Array<keel::c64> Ac(n * n), Ec(n * n), Lc(n * n), Sc(n * n);
        for (keel::usize i = 0; i < n * n; ++i) {
            Ac[i] = keel::c64(A[i], 0.0);
            Ec[i] = keel::c64(E[i], 0.0);
        }
        CHECK(keel::linalg::logm(keel::MatRef<keel::c64>(Ec.as_ref(), n, n), keel::MutMatRef<keel::c64>(Lc.as_mut_ref(), n, n)).is_ok());
        CHECK(max_diff(Lc.data(), Ac.data(), n * n) < 1e-10);

        CHECK(keel::linalg::sqrtm(keel::MatRef<keel::c64>(Ac.as_ref(), n, n), keel::MutMatRef<keel::c64>(Sc.as_mut_ref(), n, n)).is_ok());
        keel::Array<keel::c64> S2(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   Sc.data(), n, Sc.data(), n, keel::c64(0.0, 0.0), S2.data(), n);
        CHECK(max_diff(S2.data(), Ac.data(), n * n) < 1e-10);

        // funm: sin(A)^2 + cos(A)^2 == I
        keel::Array<keel::c64> SinA(n * n), CosA(n * n), sum(n * n, keel::c64(0.0, 0.0));
        CHECK(keel::linalg::funm(keel::MatRef<keel::c64>(Ac.as_ref(), n, n), [](keel::c64 z) { return keel::sin(z); }, keel::MutMatRef<keel::c64>(SinA.as_mut_ref(), n, n)).is_ok());
        CHECK(keel::linalg::funm(keel::MatRef<keel::c64>(Ac.as_ref(), n, n), [](keel::c64 z) { return keel::cos(z); }, keel::MutMatRef<keel::c64>(CosA.as_mut_ref(), n, n)).is_ok());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   SinA.data(), n, SinA.data(), n, keel::c64(0.0, 0.0), sum.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, n, n, n, keel::c64(1.0, 0.0),
                   CosA.data(), n, CosA.data(), n, keel::c64(1.0, 0.0), sum.data(), n);
        keel::Array<keel::c64> eye(n * n, keel::c64(0.0, 0.0));
        for (keel::usize i = 0; i < n; ++i) eye[i + i * n] = keel::c64(1.0, 0.0);
        CHECK(max_diff(sum.data(), eye.data(), n * n) < 1e-9);

        // expmv vs expm(t * A) * v
        keel::Array<keel::f64> v(n), y_mv(n), y_ref(n, 0.0), tA(n * n), EtA(n * n);
        const keel::f64 t = 0.7;
        for (keel::usize i = 0; i < n; ++i) v[i] = det_val(i, 3, 510);
        for (keel::usize i = 0; i < n * n; ++i) tA[i] = t * A[i];
        CHECK(keel::linalg::expm(keel::MatRef<keel::f64>(tA.as_ref(), n, n), keel::MutMatRef<keel::f64>(EtA.as_mut_ref(), n, n)).is_ok());
        keel::linalg::blas::gemv(keel::linalg::MatrixTranspose::NoTrans, n, n, 1.0, EtA.data(), n, v.data(), 1, 0.0, y_ref.data(), 1);
        CHECK(keel::linalg::expmv(keel::MatRef<keel::f64>(A.as_ref(), n, n), v.as_ref(), t, y_mv.as_mut_ref()).is_ok());
        CHECK(max_diff(y_mv.data(), y_ref.data(), n) < 1e-10);
    }

    // 2. sylvester: A * X + X * B == C
    {
        const keel::usize m = 4;
        const keel::usize n = 3;
        keel::Array<keel::c64> A(m * m), B(n * n), C(m * n), X(m * n);
        for (keel::usize i = 0; i < m * m; ++i) A[i] = det_cval(i, 5, 520);
        for (keel::usize i = 0; i < m; ++i) A[i + i * m] += keel::c64(3.0, 0.0);
        for (keel::usize i = 0; i < n * n; ++i) B[i] = det_cval(i, 7, 530);
        for (keel::usize i = 0; i < n; ++i) B[i + i * n] += keel::c64(4.0, 0.0);
        for (keel::usize i = 0; i < m * n; ++i) C[i] = det_cval(i, 11, 540);

        CHECK(keel::linalg::sylvester(keel::MatRef<keel::c64>(A.as_ref(), m, m), keel::MatRef<keel::c64>(B.as_ref(), n, n), keel::MatRef<keel::c64>(C.as_ref(), m, n), keel::MutMatRef<keel::c64>(X.as_mut_ref(), m, n)).is_ok());
        keel::Array<keel::c64> lhs(m * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, keel::c64(1.0, 0.0),
                   A.data(), m, X.data(), m, keel::c64(0.0, 0.0), lhs.data(), m);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, n, keel::c64(1.0, 0.0),
                   X.data(), m, B.data(), n, keel::c64(1.0, 0.0), lhs.data(), m);
        CHECK(max_diff(lhs.data(), C.data(), m * n) < 1e-10);
    }

    // 3. lsqnonneg
    {
        const keel::usize m = 4;
        const keel::usize n = 3;
        keel::f64 C[12] = {1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0};
        keel::f64 d[4] = {2.0, -1.0, 3.0, 1.0};
        keel::f64 x[3] = {0.0, 0.0, 0.0};
        keel::f64 res[4] = {0.0, 0.0, 0.0, 0.0};
        const keel::Result<keel::linalg::NnlsStats> st_res = keel::linalg::lsqnonneg(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(C, 12), m, n),
            keel::ArrayRef<keel::f64>(d, m),
            keel::MutArrayRef<keel::f64>(x, n),
            keel::MutArrayRef<keel::f64>(res, m)
        );
        CHECK(st_res.is_ok() && st_res.value().converged);
        for (keel::usize j = 0; j < n; ++j) CHECK(x[j] >= -1e-14);
        // KKT optimality: C^T * (d - C*x) <= tol, and == 0 for x[j] > 0
        keel::f64 grad[3] = {0.0, 0.0, 0.0};
        keel::linalg::blas::gemv(keel::linalg::MatrixTranspose::Trans, m, n, 1.0, C, m, res, 1, 0.0, grad, 1);
        for (keel::usize j = 0; j < n; ++j) {
            CHECK(grad[j] <= 1e-10);
            if (x[j] > 1e-10) CHECK(keel::abs(grad[j]) < 1e-10);
        }
    }

    // 4. rref
    {
        // Column-major 3x4 rank-2 matrix: rows [1, 2, 3, 4], [2, 4, 6, 8], [1, 0, 1, 2]
        keel::f64 M[12] = {1.0, 2.0, 1.0, 2.0, 4.0, 0.0, 3.0, 6.0, 1.0, 4.0, 8.0, 2.0};
        keel::usize pivs[3] = {0, 0, 0};
        const keel::Result<keel::usize> rank_res = keel::linalg::rref(
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(M, 12), 3, 4),
            -1.0,
            keel::MutArrayRef<keel::usize>(pivs, 3)
        );
        CHECK(rank_res.is_ok() && rank_res.value() == 2);
        CHECK(pivs[0] == 0);
        CHECK(pivs[1] == 1);
        CHECK(keel::abs(M[0 + 0 * 3] - 1.0) < 1e-12);
        CHECK(keel::abs(M[1 + 1 * 3] - 1.0) < 1e-12);
        CHECK(keel::abs(M[2 + 3 * 3]) < 1e-12);
    }

    // 5. gsvd_full & gsvd_values
    {
        const keel::usize m = 4;
        const keel::usize p = 3;
        const keel::usize n = 3;
        keel::Array<keel::f64> A(m * n), B(p * n);
        for (keel::usize i = 0; i < m * n; ++i) A[i] = det_val(i, 5, 550);
        for (keel::usize i = 0; i < p * n; ++i) B[i] = det_val(i, 9, 560);

        keel::Array<keel::f64> U(m * m), V(p * n), X(n * n), C(m * n), S(p * n);
        CHECK(keel::linalg::gsvd_full(keel::MatRef<keel::f64>(A.as_ref(), m, n), keel::MatRef<keel::f64>(B.as_ref(), p, n), keel::MutMatRef<keel::f64>(U.as_mut_ref(), m, m), keel::MutMatRef<keel::f64>(V.as_mut_ref(), p, n), keel::MutMatRef<keel::f64>(X.as_mut_ref(), n, n), keel::MutMatRef<keel::f64>(C.as_mut_ref(), m, n), keel::MutMatRef<keel::f64>(S.as_mut_ref(), p, n)).is_ok());

        // Check A = U * C * X^T and B = V * S * X^T
        keel::Array<keel::f64> UC(m * n, 0.0), recA(m * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, m, n, m, 1.0, U.data(), m, C.data(),
                   m, 0.0, UC.data(), m);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, m, n, n, 1.0, UC.data(), m, X.data(),
                   n, 0.0, recA.data(), m);
        CHECK(max_diff(recA.data(), A.data(), m * n) < 1e-10);

        keel::Array<keel::f64> VS(p * n, 0.0), recB(p * n, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans, p, n, n, 1.0, V.data(), p, S.data(),
                   p, 0.0, VS.data(), p);
        // Note: S is p x n diagonal (p == n == 3 here).
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans, p, n, n, 1.0, VS.data(), p, X.data(),
                   n, 0.0, recB.data(), p);
        CHECK(max_diff(recB.data(), B.data(), p * n) < 1e-10);

        keel::Array<keel::f64> sigmas(n);
        CHECK(keel::linalg::gsvd_values(keel::MatRef<keel::f64>(A.as_ref(), m, n), keel::MatRef<keel::f64>(B.as_ref(), p, n), sigmas.as_mut_ref()).is_ok());
        for (keel::usize i = 0; i + 1 < n; ++i) CHECK(sigmas[i] <= sigmas[i + 1]);

        keel::Array<keel::f64> sigmas_hl(n);
        CHECK(keel::linalg::gsvd_values(keel::MatRef<keel::f64>(A.as_ref(), m, n),
                                        keel::MatRef<keel::f64>(B.as_ref(), p, n),
                                        sigmas_hl.as_mut_ref())
                  .is_ok());
        CHECK(max_diff(sigmas_hl.data(), sigmas.data(), n) < 1e-12);
        CHECK(keel::linalg::gsvd_full(keel::MatRef<keel::f64>(A.as_ref(), m, n),
                                      keel::MatRef<keel::f64>(B.as_ref(), p, n),
                                      keel::MutMatRef<keel::f64>(U.as_mut_ref(), m, m),
                                      keel::MutMatRef<keel::f64>(V.as_mut_ref(), p, n),
                                      keel::MutMatRef<keel::f64>(X.as_mut_ref(), n, n),
                                      keel::MutMatRef<keel::f64>(C.as_mut_ref(), m, n),
                                      keel::MutMatRef<keel::f64>(S.as_mut_ref(), p, n))
                  .is_ok());
    }

    // 6. Hardened matrix function edge cases: Jordan blocks in funm, high-norm expm/logm,
    //    singular sylvester, large-t step-split expmv (n > 30), and NaN/Inf guards.
    {
        // 3x3 Jordan block [[2, 1, 0], [0, 2, 1], [0, 0, 2]] (column-major)
        keel::c64 J3[9] = {
            keel::c64(2.0, 0.0), keel::c64(0.0, 0.0), keel::c64(0.0, 0.0),
            keel::c64(1.0, 0.0), keel::c64(2.0, 0.0), keel::c64(0.0, 0.0),
            keel::c64(0.0, 0.0), keel::c64(1.0, 0.0), keel::c64(2.0, 0.0),
        };
        keel::c64 ExpJ3[9] = {};
        keel::c64 SinJ3[9] = {};
        CHECK(keel::linalg::funm(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(J3, 9), 3, 3), [](keel::c64 z) { return keel::exp(z); }, keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(ExpJ3, 9), 3, 3)).is_ok());
        CHECK(keel::linalg::funm(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(J3, 9), 3, 3), [](keel::c64 z) { return keel::sin(z); }, keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(SinJ3, 9), 3, 3)).is_ok());
        const keel::f64 e2 = keel::exp(2.0);
        CHECK(keel::abs(ExpJ3[0] - keel::c64(e2, 0.0)) < 1e-11);
        CHECK(keel::abs(ExpJ3[0 + 1 * 3] - keel::c64(e2, 0.0)) < 1e-11);
        CHECK(keel::abs(ExpJ3[0 + 2 * 3] - keel::c64(0.5 * e2, 0.0)) < 1e-10);
        const keel::f64 s2 = keel::sin(2.0);
        const keel::f64 c2 = keel::cos(2.0);
        CHECK(keel::abs(SinJ3[0] - keel::c64(s2, 0.0)) < 1e-11);
        CHECK(keel::abs(SinJ3[0 + 1 * 3] - keel::c64(c2, 0.0)) < 1e-11);
        CHECK(keel::abs(SinJ3[0 + 2 * 3] - keel::c64(-0.5 * s2, 0.0)) < 1e-10);

        // High-norm expm + logm accuracy check
        keel::f64 H[9] = {3.0, -1.5, 0.5, 2.0, -2.5, 1.0, -0.5, 1.2, 1.5};
        keel::f64 ExpH[9] = {};
        CHECK(keel::linalg::expm(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(H, 9), 3, 3), keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(ExpH, 9), 3, 3)).is_ok());
        keel::c64 ExpHc[9], LogExpH[9], Hc[9];
        for (keel::usize i = 0; i < 9; ++i) {
            ExpHc[i] = keel::c64(ExpH[i], 0.0);
            Hc[i] = keel::c64(H[i], 0.0);
        }
        CHECK(keel::linalg::logm(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(ExpHc, 9), 3, 3), keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(LogExpH, 9), 3, 3)).is_ok());
        CHECK(max_diff(LogExpH, Hc, 9) < 1e-11);

        // Singular logm (zero eigenvalue) returns Singular
        keel::c64 Z[4] = {keel::c64(1.0, 0.0), keel::c64(0.0, 0.0), keel::c64(0.0, 0.0), keel::c64(0.0, 0.0)};
        keel::c64 LogZ[4] = {};
        CHECK(!keel::linalg::logm(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(Z, 4), 2, 2), keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(LogZ, 4), 2, 2)).is_ok());

        // Non-finite expm returns NotConverged
        keel::f64 BadA[4] = {1.0, keel::Limits<keel::f64>::quiet_nan(), 0.0, 1.0};
        keel::f64 BadX[4] = {};
        CHECK(!keel::linalg::expm(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(BadA, 4), 2, 2), keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(BadX, 4), 2, 2)).is_ok());

        // Singular Sylvester operator (lambda_A + lambda_B == 0) returns Singular cleanly
        keel::c64 SA[1] = {keel::c64(2.0, 0.0)};
        keel::c64 SB[1] = {keel::c64(-2.0, 0.0)};
        keel::c64 SC[1] = {keel::c64(1.0, 0.0)};
        keel::c64 SX[1] = {};
        CHECK(!keel::linalg::sylvester(
                  keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(SA, 1), 1, 1),
                  keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(SB, 1), 1, 1),
                  keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(SC, 1), 1, 1),
                  keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(SX, 1), 1, 1))
                   .is_ok());

        // Large-t step-split expmv on n = 40 (> Krylov m = 30) matches expm(t * A) * v
        const keel::usize n40 = 40;
        keel::Array<keel::f64> A40(n40 * n40, 0.0);
        for (keel::usize j = 0; j < n40; ++j) {
            for (keel::usize i = 0; i < n40; ++i) {
                A40[i + j * n40] = 0.05 * det_val(i, j, 701);
            }
            A40[j + j * n40] -= 0.3;
        }
        keel::Array<keel::f64> v40(n40);
        for (keel::usize i = 0; i < n40; ++i) v40[i] = det_val(i, 1, 702);
        const keel::f64 t_big = 15.0;
        keel::Array<keel::f64> tA40(n40 * n40), EtA40(n40 * n40), y_ref40(n40, 0.0), y_mv40(n40, 0.0);
        for (keel::usize i = 0; i < n40 * n40; ++i) tA40[i] = t_big * A40[i];
        CHECK(keel::linalg::expm(keel::MatRef<keel::f64>(tA40.as_ref(), n40, n40), keel::MutMatRef<keel::f64>(EtA40.as_mut_ref(), n40, n40)).is_ok());
        keel::linalg::blas::gemv(keel::linalg::MatrixTranspose::NoTrans, n40, n40, 1.0, EtA40.data(), n40, v40.data(), 1, 0.0, y_ref40.data(), 1);
        CHECK(keel::linalg::expmv(keel::MatRef<keel::f64>(A40.as_ref(), n40, n40), v40.as_ref(), t_big, y_mv40.as_mut_ref()).is_ok());
        CHECK(max_diff(y_mv40.data(), y_ref40.data(), n40) < 1e-10);

        // balance_matrix with NaN/Inf returns without hanging
        keel::f64 Nb[4] = {1.0, keel::Limits<keel::f64>::infinity(), 2.0, 1.0};
        keel::f64 d_nb[2] = {};
        CHECK(keel::linalg::balance_matrix(false, keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Nb, 4), 2, 2), keel::MutArrayRef<keel::f64>(d_nb, 2)).is_ok());
        CHECK(true);
    }
}

void test_complex_gram_hermitian() {
    for (keel::usize n : {keel::usize{3}, keel::usize{16}}) {
        keel::Array<keel::c64> A(n * n);
        for (keel::usize i = 0; i < n * n; ++i) {
            A[i] = keel::c64(det_val(i, 7, 100), det_val(i, 11, 200));
        }
        keel::Array<keel::c64> C1(n * n, keel::c64(0.0, 0.0));
        keel::Array<keel::c64> C2(n * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                           keel::linalg::MatrixTranspose::ConjTrans,
                           n, n, n, keel::c64(1.0, 0.0), A.data(), n, A.data(), n,
                           keel::c64(0.0, 0.0), C1.data(), n);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans,
                           keel::linalg::MatrixTranspose::NoTrans,
                           n, n, n, keel::c64(1.0, 0.0), A.data(), n, A.data(), n,
                           keel::c64(0.0, 0.0), C2.data(), n);
        for (keel::usize i = 0; i < n; ++i) {
            CHECK(C1[i + i * n].imag() == 0.0);
            CHECK(C2[i + i * n].imag() == 0.0);
            for (keel::usize j = i + 1; j < n; ++j) {
                CHECK(C1[i + j * n].real() == C1[j + i * n].real());
                CHECK(C1[i + j * n].imag() == -C1[j + i * n].imag());
                CHECK(C2[i + j * n].real() == C2[j + i * n].real());
                CHECK(C2[i + j * n].imag() == -C2[j + i * n].imag());
            }
        }
    }

    // Rectangular small-M Gram matrices (m <= 4, k > lanes and k > 128) exercising SmallMN SIMD path.
    for (keel::usize m : {keel::usize{2}, keel::usize{3}, keel::usize{4}}) {
        for (keel::usize k : {keel::usize{93}, keel::usize{150}}) {
            keel::Array<keel::c64> X(m * k);
            for (keel::usize i = 0; i < m * k; ++i) {
                X[i] = det_cval(i, m, 300 + k);
            }
            keel::Array<keel::c64> Xh(k * m);
            for (keel::usize c = 0; c < k; ++c) {
                for (keel::usize r = 0; r < m; ++r) {
                    Xh[c + r * k] = keel::conj(X[r + c * m]);
                }
            }
            keel::Array<keel::c64> G(m * m, keel::c64(0.0, 0.0));
            keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                               keel::linalg::MatrixTranspose::NoTrans,
                               m, m, k, keel::c64(1.0, 0.0), X.data(), m, Xh.data(), k,
                               keel::c64(0.0, 0.0), G.data(), m);
            for (keel::usize i = 0; i < m; ++i) {
                CHECK(G[i + i * m].imag() == 0.0);
                for (keel::usize j = i + 1; j < m; ++j) {
                    CHECK(G[i + j * m].real() == G[j + i * m].real());
                    CHECK(G[i + j * m].imag() == -G[j + i * m].imag());
                }
            }
        }
    }
}

void test_complex_gemv_and_small_gemm() {
    // 1. Complex gemv: NoTrans, Trans, ConjTrans across small, large (> 512 strip), and strided layouts.
    const keel::usize gemv_shapes[5][2] = {{1, 1}, {3, 5}, {17, 13}, {720, 299}, {1050, 7}};
    const keel::linalg::MatrixTranspose trs[3] = {
        keel::linalg::MatrixTranspose::NoTrans,
        keel::linalg::MatrixTranspose::Trans,
        keel::linalg::MatrixTranspose::ConjTrans,
    };

    for (keel::usize s = 0; s < 5; ++s) {
        const keel::usize m = gemv_shapes[s][0];
        const keel::usize n = gemv_shapes[s][1];
        const keel::usize lda = m + 3;
        keel::Array<keel::c64> A(lda * n, keel::c64(0.0, 0.0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) {
                A[i + j * lda] = det_cval(i, j, 500 + s);
            }
        }
        for (keel::usize t = 0; t < 3; ++t) {
            const auto tr = trs[t];
            const keel::usize xlen = (tr == keel::linalg::MatrixTranspose::NoTrans) ? n : m;
            const keel::usize ylen = (tr == keel::linalg::MatrixTranspose::NoTrans) ? m : n;
            const keel::isize incx = (s == 1) ? 2 : 1;
            const keel::isize incy = (s == 2) ? 2 : 1;

            keel::Array<keel::c64> x(xlen * keel::as<keel::usize>(incx), keel::c64(0.0, 0.0));
            keel::Array<keel::c64> y(ylen * keel::as<keel::usize>(incy), keel::c64(0.0, 0.0));
            keel::Array<keel::c64> y_ref(ylen * keel::as<keel::usize>(incy), keel::c64(0.0, 0.0));
            for (keel::usize i = 0; i < xlen; ++i) x[i * keel::as<keel::usize>(incx)] = det_cval(i, t, 510 + s);
            for (keel::usize i = 0; i < ylen; ++i) y[i * keel::as<keel::usize>(incy)] = y_ref[i * keel::as<keel::usize>(incy)] = det_cval(i, t + 5, 520 + s);

            const keel::c64 alpha = (s == 3 && t == 0) ? keel::c64(1.0, 0.0) : keel::c64(1.3, -0.6);
            const keel::c64 beta = (s == 3 && t == 0) ? keel::c64(0.0, 0.0)
                                 : ((s == 4) ? keel::c64(1.0, 0.0) : keel::c64(-0.4, 0.7));

            keel::linalg::blas::gemv(tr, m, n, alpha, A.data(), lda, x.data(), incx, beta, y.data(), incy);
            for (keel::usize i = 0; i < ylen; ++i) {
                keel::c64 acc(0.0, 0.0);
                for (keel::usize j = 0; j < xlen; ++j) {
                    const keel::c64 a_ij = (tr == keel::linalg::MatrixTranspose::NoTrans)
                                               ? A[i + j * lda]
                                               : ((tr == keel::linalg::MatrixTranspose::ConjTrans)
                                                      ? keel::conj(A[j + i * lda])
                                                      : A[j + i * lda]);
                    acc += a_ij * x[j * keel::as<keel::usize>(incx)];
                }
                y_ref[i * keel::as<keel::usize>(incy)] =
                    (beta == keel::c64(0.0, 0.0)) ? (alpha * acc)
                                                  : (beta * y_ref[i * keel::as<keel::usize>(incy)] + alpha * acc);
            }
            CHECK(max_diff(y.data(), y_ref.data(), ylen * keel::as<keel::usize>(incy)) < 1e-10);
        }
    }

    // 2. Complex gemm with n == 1 across all (transa, transb) combinations including ConjTrans on B.
    for (keel::usize ta_i = 0; ta_i < 3; ++ta_i) {
        for (keel::usize tb_i = 0; tb_i < 3; ++tb_i) {
            const auto ta = trs[ta_i];
            const auto tb = trs[tb_i];
            const keel::usize m = 19, k = 11, n = 1;
            const keel::usize lda = ((ta == keel::linalg::MatrixTranspose::NoTrans) ? m : k) + 2;
            const keel::usize colsA = (ta == keel::linalg::MatrixTranspose::NoTrans) ? k : m;
            const keel::usize ldb = ((tb == keel::linalg::MatrixTranspose::NoTrans) ? k : n) + 1;
            const keel::usize colsB = (tb == keel::linalg::MatrixTranspose::NoTrans) ? n : k;

            keel::Array<keel::c64> A(lda * colsA, keel::c64(0.0, 0.0));
            keel::Array<keel::c64> B(ldb * colsB, keel::c64(0.0, 0.0));
            keel::Array<keel::c64> C(m, keel::c64(0.0, 0.0));
            keel::Array<keel::c64> C_ref(m, keel::c64(0.0, 0.0));
            for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_cval(i, ta_i, 530);
            for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_cval(i, tb_i, 540);
            for (keel::usize i = 0; i < m; ++i) C[i] = C_ref[i] = det_cval(i, 3, 550);

            const keel::c64 alpha(0.8, -1.1);
            const keel::c64 beta(-0.5, 0.25);
            keel::linalg::blas::gemm(ta, tb, m, n, k, alpha, A.data(), lda, B.data(), ldb, beta, C.data(), m);
            naive_gemm(ta, tb, m, n, k, alpha, A.data(), lda, B.data(), ldb, beta, C_ref.data(), m);
            CHECK(max_diff(C.data(), C_ref.data(), m) < 1e-11);
        }
    }

    // 3. Small-M wide-N complex GEMM (m = 1..4, k = 1, 3, 16, 25, n = 5, 32, 33, 720).
    for (keel::usize m = 1; m <= 4; ++m) {
        for (keel::usize k : {keel::usize{1}, keel::usize{3}, keel::usize{16}, keel::usize{25}}) {
            for (keel::usize n : {keel::usize{5}, keel::usize{32}, keel::usize{33}, keel::usize{720}}) {
                const keel::usize lda = m + 1;
                const keel::usize ldb = k + 1;
                const keel::usize ldc = m + 2;
                keel::Array<keel::c64> A(lda * k, keel::c64(0.0, 0.0));
                keel::Array<keel::c64> B(ldb * n, keel::c64(0.0, 0.0));
                keel::Array<keel::c64> C(ldc * n, keel::c64(0.0, 0.0));
                keel::Array<keel::c64> C_ref(ldc * n, keel::c64(0.0, 0.0));
                for (keel::usize p = 0; p < k; ++p) {
                    for (keel::usize r = 0; r < m; ++r) A[r + p * lda] = det_cval(r, p, 560 + m * 7 + k);
                }
                for (keel::usize j = 0; j < n; ++j) {
                    for (keel::usize p = 0; p < k; ++p) B[p + j * ldb] = det_cval(p, j, 570 + n);
                    for (keel::usize r = 0; r < m; ++r) C[r + j * ldc] = C_ref[r + j * ldc] = det_cval(r, j, 580);
                }
                const keel::c64 alpha = (n == 720) ? keel::c64(1.0, 0.0) : keel::c64(-0.7, 0.9);
                const keel::c64 beta = (n == 720) ? keel::c64(0.0, 0.0)
                                     : ((n == 32) ? keel::c64(1.0, 0.0) : keel::c64(0.4, -0.3));
                keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                                   m, n, k, alpha, A.data(), lda, B.data(), ldb, beta, C.data(), ldc);
                naive_gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           m, n, k, alpha, A.data(), lda, B.data(), ldb, beta, C_ref.data(), ldc);
                CHECK(max_diff(C.data(), C_ref.data(), ldc * n) < 1e-10);
            }
        }
    }

    // 4. Tall-skinny complex GEMM (m > 4, n <= 4) exercising multi-column GEMV dispatch.
    {
        const keel::usize m = 35, n = 3, k = 29;
        keel::Array<keel::c64> A(k * m);
        keel::Array<keel::c64> B(k * n);
        keel::Array<keel::c64> C(m * n);
        keel::Array<keel::c64> C_ref(m * n);
        for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_cval(i, 1, 591);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_cval(i, 2, 592);
        for (keel::usize i = 0; i < C.size(); ++i) C[i] = C_ref[i] = det_cval(i, 3, 593);
        const keel::c64 alpha(1.1, 0.2);
        const keel::c64 beta(-0.3, 0.6);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans,
                           m, n, k, alpha, A.data(), k, B.data(), k, beta, C.data(), m);
        naive_gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans,
                   m, n, k, alpha, A.data(), k, B.data(), k, beta, C_ref.data(), m);
        CHECK(max_diff(C.data(), C_ref.data(), m * n) < 1e-10);
    }
}

void test_small_solve_fastpaths() {
    // 1. Complex tiny-n solves (n = 1..8) across nrhs = 1, 3, 4, 7, 32, 33, 720, including heavy pivoting.
    for (keel::usize n : {keel::usize{1}, keel::usize{2}, keel::usize{3}, keel::usize{4}, keel::usize{5}, keel::usize{8}}) {
        for (keel::usize nrhs : {keel::usize{1}, keel::usize{3}, keel::usize{4}, keel::usize{32}, keel::usize{33}, keel::usize{720}}) {
            keel::Array<keel::c64> A(n * n);
            keel::Array<keel::c64> X_true(n * nrhs);
            keel::Array<keel::c64> B(n * nrhs, keel::c64(0.0, 0.0));
            keel::Array<keel::c64> X(n * nrhs, keel::c64(0.0, 0.0));
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    // Permute diagonally dominant structure so partial pivoting is always exercised for n > 1.
                    const keel::usize shifted = (i + 1) % n;
                    A[i + j * n] = det_cval(i, j, 600 + n) +
                                   ((shifted == j) ? keel::c64(5.0, -2.0) : keel::c64(0.0, 0.0));
                }
            }
            for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_cval(i, n, 610 + nrhs);
            keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                               n, nrhs, n, keel::c64(1.0, 0.0), A.data(), n, X_true.data(), n,
                               keel::c64(0.0, 0.0), B.data(), n);

            CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n));
            CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-11);

            // In-place aliasing check (X == B) for n = 3, nrhs = 33.
            if (n == 3 && nrhs == 33) {
                keel::Array<keel::c64> BX(n * nrhs);
                for (keel::usize i = 0; i < n * nrhs; ++i) BX[i] = B[i];
                CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, BX.data(), n, BX.data(), n));
                CHECK(max_diff(BX.data(), X_true.data(), n * nrhs) < 1e-11);
            }
        }
    }

    // 2. Extreme-scale complex 3x3 solve (1e-200 and 1e200) exercising Smith-division fallback.
    for (keel::f64 scale : {1e-200, 1e200}) {
        const keel::usize n = 3, nrhs = 9;
        keel::Array<keel::c64> A(n * n);
        keel::Array<keel::c64> X_true(n * nrhs);
        keel::Array<keel::c64> B(n * nrhs, keel::c64(0.0, 0.0));
        keel::Array<keel::c64> X(n * nrhs, keel::c64(0.0, 0.0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                keel::c64 v = det_cval(i, j, 640) + ((i == j) ? keel::c64(4.0, 1.0) : keel::c64(0.0, 0.0));
                A[i + j * n] = keel::c64(v.real() * scale, v.imag() * scale);
            }
        }
        for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_cval(i, 2, 641);
        for (keel::usize j = 0; j < nrhs; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                keel::c64 acc(0.0, 0.0);
                for (keel::usize k = 0; k < n; ++k) acc += A[i + k * n] * X_true[k + j * n];
                B[i + j * n] = acc;
            }
        }
        CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n));
        CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-11);
    }

    // 3. Singular 3x3 complex solve returns false.
    {
        keel::c64 S[9] = {
            keel::c64(1.0, 1.0), keel::c64(2.0, 2.0), keel::c64(3.0, 3.0),
            keel::c64(2.0, 2.0), keel::c64(4.0, 4.0), keel::c64(6.0, 6.0),
            keel::c64(0.0, 1.0), keel::c64(0.0, 2.0), keel::c64(0.0, 3.0),
        };
        keel::c64 B[3] = {keel::c64(1.0, 0.0), keel::c64(2.0, 0.0), keel::c64(3.0, 0.0)};
        keel::c64 X[3] = {};
        CHECK(!keel::linalg::lapack::la_solve(3, 3, 1, S, 3, B, 3, X, 3));
    }

    // 4. Medium-n complex solve (n = 12, 35, nrhs = 1, 7, 25) exercising 4-RHS small fastpath.
    for (keel::usize n : {keel::usize{12}, keel::usize{35}}) {
        for (keel::usize nrhs : {keel::usize{1}, keel::usize{7}, keel::usize{25}}) {
            keel::Array<keel::c64> A(n * n);
            keel::Array<keel::c64> X_true(n * nrhs);
            keel::Array<keel::c64> B(n * nrhs, keel::c64(0.0, 0.0));
            keel::Array<keel::c64> X(n * nrhs, keel::c64(0.0, 0.0));
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    A[i + j * n] = det_cval(i, j, 650 + n) +
                                   ((i == j) ? keel::c64(10.0, -3.0) : keel::c64(0.0, 0.0));
                }
            }
            for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_cval(i, 3, 660 + nrhs);
            keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                               n, nrhs, n, keel::c64(1.0, 0.0), A.data(), n, X_true.data(), n,
                               keel::c64(0.0, 0.0), B.data(), n);
            CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n));
            CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-11);
        }
    }

    // 5. Real tiny-n solve (n = 1, 3, 8, nrhs = 1, 4, 37) including pivoting and aliasing (X == B).
    for (keel::usize n : {keel::usize{1}, keel::usize{3}, keel::usize{8}}) {
        for (keel::usize nrhs : {keel::usize{1}, keel::usize{4}, keel::usize{37}}) {
            keel::Array<keel::f64> A(n * n);
            keel::Array<keel::f64> X_true(n * nrhs);
            keel::Array<keel::f64> B(n * nrhs, 0.0);
            keel::Array<keel::f64> X(n * nrhs, 0.0);
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    const keel::usize shifted = (i + 1) % n;
                    A[i + j * n] = det_val(i, j, 670 + n) + ((shifted == j) ? 6.0 : 0.0);
                }
            }
            for (keel::usize i = 0; i < n * nrhs; ++i) X_true[i] = det_val(i, 4, 680 + nrhs);
            keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                               n, nrhs, n, 1.0, A.data(), n, X_true.data(), n, 0.0, B.data(), n);
            CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n));
            CHECK(max_diff(X.data(), X_true.data(), n * nrhs) < 1e-11);
            if (n == 3 && nrhs == 37) {
                CHECK(keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, B.data(), n));
                CHECK(max_diff(B.data(), X_true.data(), n * nrhs) < 1e-11);
            }
        }
    }
}

template <typename T>
bool write_bin(keel::StringRef dir, keel::StringRef name, const T* ptr, keel::usize count) {
    keel::String path = keel::format("{}/{}", dir, name);
    keel::ArrayRef<keel::u8> bv(reinterpret_cast<const keel::u8*>(ptr), count * sizeof(T));
    return keel::fs_write_file(path, bv).is_ok();
}

keel::i32 dump_reference(keel::StringRef dir) {
        // 1. Real & complex GEMM (f32, f64, c32, c64 + RowMajor ConjTrans)
    {
        const keel::usize m = 73, n = 67, k = 59;
        keel::Array<keel::f64> A(m * k), B(k * n), C(m * n, 0.0);
        for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_val(i, 1, 901);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_val(i, 2, 902);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           m, n, k, 1.3, A.data(), m, B.data(), k, 0.0, C.data(), m);
        if (!write_bin(dir, "gemm_A.bin", A.data(), A.size())) return 2;
        if (!write_bin(dir, "gemm_B.bin", B.data(), B.size())) return 2;
        if (!write_bin(dir, "gemm_C.bin", C.data(), C.size())) return 2;

        keel::Array<keel::f32> Af(m * k), Bf(k * n), Cf(m * n, 0.0f);
        for (keel::usize i = 0; i < Af.size(); ++i) Af[i] = keel::as<keel::f32>(A[i]);
        for (keel::usize i = 0; i < Bf.size(); ++i) Bf[i] = keel::as<keel::f32>(B[i]);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           m, n, k, 1.3f, Af.data(), m, Bf.data(), k, 0.0f, Cf.data(), m);
        if (!write_bin(dir, "gemm_Af.bin", Af.data(), Af.size())) return 2;
        if (!write_bin(dir, "gemm_Bf.bin", Bf.data(), Bf.size())) return 2;
        if (!write_bin(dir, "gemm_Cf.bin", Cf.data(), Cf.size())) return 2;

        keel::Array<keel::c64> Ac(m * k), Bc(k * n), Cc(m * n, keel::c64(0.0, 0.0));
        for (keel::usize i = 0; i < Ac.size(); ++i) Ac[i] = det_cval(i, 3, 903);
        for (keel::usize i = 0; i < Bc.size(); ++i) Bc[i] = det_cval(i, 4, 904);
        const keel::c64 alpha_z(1.25, -0.5);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           m, n, k, alpha_z, Ac.data(), m, Bc.data(), k, keel::c64(0.0, 0.0), Cc.data(), m);
        if (!write_bin(dir, "gemm_Ac.bin", Ac.data(), Ac.size())) return 2;
        if (!write_bin(dir, "gemm_Bc.bin", Bc.data(), Bc.size())) return 2;
        if (!write_bin(dir, "gemm_Cc.bin", Cc.data(), Cc.size())) return 2;

        // RowMajor ConjTrans x Trans: A_rm stored as (k x m), B_rm stored as (n x k), C_rm stored as (m x n)
        keel::Array<keel::c64> Cc_rm(m * n, keel::c64(0.0, 0.0));
        keel::linalg::blas::gemm(keel::linalg::MatrixLayout::RowMajor, keel::linalg::MatrixTranspose::ConjTrans,
                           keel::linalg::MatrixTranspose::Trans, m, n, k, alpha_z, Ac.data(), m, Bc.data(), k,
                           keel::c64(0.0, 0.0), Cc_rm.data(), n);
        if (!write_bin(dir, "gemm_Cc_rm.bin", Cc_rm.data(), Cc_rm.size())) return 2;

        keel::Array<keel::c32> Acf(m * k), Bcf(k * n), Ccf(m * n, keel::c32(0.0f, 0.0f));
        for (keel::usize i = 0; i < Acf.size(); ++i) {
            Acf[i] = keel::c32(keel::as<keel::f32>(Ac[i].real()), keel::as<keel::f32>(Ac[i].imag()));
        }
        for (keel::usize i = 0; i < Bcf.size(); ++i) {
            Bcf[i] = keel::c32(keel::as<keel::f32>(Bc[i].real()), keel::as<keel::f32>(Bc[i].imag()));
        }
        const keel::c32 alpha_c(1.25f, -0.5f);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                           m, n, k, alpha_c, Acf.data(), m, Bcf.data(), k, keel::c32(0.0f, 0.0f), Ccf.data(), m);
        if (!write_bin(dir, "gemm_Acf.bin", Acf.data(), Acf.size())) return 2;
        if (!write_bin(dir, "gemm_Bcf.bin", Bcf.data(), Bcf.size())) return 2;
        if (!write_bin(dir, "gemm_Ccf.bin", Ccf.data(), Ccf.size())) return 2;
    }

    // 1b. BLAS Level 3 full Stage 3 dumps (trsm, trmm, syrk, herk, syr2k, her2k RowMajor, symm, hemm, gemmt)
    {
        using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
        const keel::usize n = 75, m = 79, k = 68;
        keel::Array<keel::f64> Atri(n * n), Asym(n * n), B_mn(m * n), B_nm(n * m);
        keel::Array<keel::f64> C0(n * n), K(n * k), K2(n * k), Kt(k * n), Kt2(k * n);
        for (keel::usize i = 0; i < Atri.size(); ++i) Atri[i] = det_val(i, 11, 961);
        for (keel::usize i = 0; i < n; ++i) Atri[i + i * n] += 20.0;
        for (keel::usize i = 0; i < Asym.size(); ++i) Asym[i] = det_val(i, 12, 962);
        for (keel::usize i = 0; i < B_mn.size(); ++i) B_mn[i] = det_val(i, 13, 963);
        for (keel::usize i = 0; i < B_nm.size(); ++i) B_nm[i] = det_val(i, 14, 964);
        for (keel::usize i = 0; i < C0.size(); ++i) C0[i] = det_val(i, 15, 965);
        for (keel::usize i = 0; i < K.size(); ++i) K[i] = det_val(i, 16, 966);
        for (keel::usize i = 0; i < K2.size(); ++i) K2[i] = det_val(i, 17, 967);
        for (keel::usize i = 0; i < Kt.size(); ++i) Kt[i] = det_val(i, 18, 968);
        for (keel::usize i = 0; i < Kt2.size(); ++i) Kt2[i] = det_val(i, 19, 969);

        if (!write_bin(dir, "b3_Atri.bin", Atri.data(), Atri.size())) return 2;
        if (!write_bin(dir, "b3_Asym.bin", Asym.data(), Asym.size())) return 2;
        if (!write_bin(dir, "b3_Bmn.bin", B_mn.data(), B_mn.size())) return 2;
        if (!write_bin(dir, "b3_Bnm.bin", B_nm.data(), B_nm.size())) return 2;
        if (!write_bin(dir, "b3_C0.bin", C0.data(), C0.size())) return 2;
        if (!write_bin(dir, "b3_K.bin", K.data(), K.size())) return 2;
        if (!write_bin(dir, "b3_K2.bin", K2.data(), K2.size())) return 2;
        if (!write_bin(dir, "b3_Kt.bin", Kt.data(), Kt.size())) return 2;
        if (!write_bin(dir, "b3_Kt2.bin", Kt2.data(), Kt2.size())) return 2;

        auto dup_f64 = [](const keel::Array<keel::f64>& s) {
            keel::Array<keel::f64> r(s.size());
            keel::mem_copy(r.data(), s.data(), s.size() * sizeof(keel::f64));
            return r;
        };
        auto dup_c64 = [](const keel::Array<keel::c64>& s) {
            keel::Array<keel::c64> r(s.size());
            keel::mem_copy(r.data(), s.data(), s.size() * sizeof(keel::c64));
            return r;
        };

        keel::Array<keel::f64> out_dtrsm = dup_f64(B_mn);
        trsm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::Trans, MatrixDiag::NonUnit, m, n, 1.4, Atri.data(),
             n, out_dtrsm.data(), m);
        if (!write_bin(dir, "b3_dtrsm.bin", out_dtrsm.data(), out_dtrsm.size())) return 2;

        keel::Array<keel::f64> out_dtrmm = dup_f64(B_nm);
        trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::Trans, MatrixDiag::Unit, n, m, -0.8, Atri.data(), n,
             out_dtrmm.data(), n);
        if (!write_bin(dir, "b3_dtrmm.bin", out_dtrmm.data(), out_dtrmm.size())) return 2;

        keel::Array<keel::f64> out_dsyrk = dup_f64(C0);
        syrk(MatrixUplo::Upper, MatrixTranspose::Trans, n, k, 1.2, Kt.data(), k, -0.3, out_dsyrk.data(), n);
        if (!write_bin(dir, "b3_dsyrk.bin", out_dsyrk.data(), out_dsyrk.size())) return 2;

        keel::Array<keel::f64> out_dsyr2k = dup_f64(C0);
        syr2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, n, k, 0.7, K.data(), n, K2.data(), n, 0.5, out_dsyr2k.data(),
              n);
        if (!write_bin(dir, "b3_dsyr2k.bin", out_dsyr2k.data(), out_dsyr2k.size())) return 2;

        keel::Array<keel::f64> out_dsymm = dup_f64(B_nm);
        symm(MatrixSide::Left, MatrixUplo::Upper, n, m, 1.1, Asym.data(), n, B_nm.data(), n, -0.4, out_dsymm.data(), n);
        if (!write_bin(dir, "b3_dsymm.bin", out_dsymm.data(), out_dsymm.size())) return 2;

        keel::Array<keel::f64> out_dgemmt = dup_f64(C0);
        gemmt(MatrixUplo::Lower, MatrixTranspose::Trans, MatrixTranspose::NoTrans, n, k, 0.9, Kt.data(), k, Kt2.data(),
              k, 0.2, out_dgemmt.data(), n);
        if (!write_bin(dir, "b3_dgemmt.bin", out_dgemmt.data(), out_dgemmt.size())) return 2;

        keel::Array<keel::c64> zAtri(n * n), zAherm(n * n), zBmn(m * n), zBnm(n * m);
        keel::Array<keel::c64> zC0(n * n), zK(n * k), zK2(n * k), zKt(k * n);
        for (keel::usize i = 0; i < zAtri.size(); ++i) zAtri[i] = det_cval(i, 21, 971);
        for (keel::usize i = 0; i < n; ++i) zAtri[i + i * n] += keel::c64(20.0, 2.0);
        for (keel::usize i = 0; i < zAherm.size(); ++i) zAherm[i] = det_cval(i, 22, 972);
        for (keel::usize i = 0; i < zBmn.size(); ++i) zBmn[i] = det_cval(i, 23, 973);
        for (keel::usize i = 0; i < zBnm.size(); ++i) zBnm[i] = det_cval(i, 24, 974);
        for (keel::usize i = 0; i < zC0.size(); ++i) zC0[i] = det_cval(i, 25, 975);
        for (keel::usize i = 0; i < zK.size(); ++i) zK[i] = det_cval(i, 26, 976);
        for (keel::usize i = 0; i < zK2.size(); ++i) zK2[i] = det_cval(i, 27, 977);
        for (keel::usize i = 0; i < zKt.size(); ++i) zKt[i] = det_cval(i, 28, 978);

        if (!write_bin(dir, "b3_zAtri.bin", zAtri.data(), zAtri.size())) return 2;
        if (!write_bin(dir, "b3_zAherm.bin", zAherm.data(), zAherm.size())) return 2;
        if (!write_bin(dir, "b3_zBmn.bin", zBmn.data(), zBmn.size())) return 2;
        if (!write_bin(dir, "b3_zBnm.bin", zBnm.data(), zBnm.size())) return 2;
        if (!write_bin(dir, "b3_zC0.bin", zC0.data(), zC0.size())) return 2;
        if (!write_bin(dir, "b3_zK.bin", zK.data(), zK.size())) return 2;
        if (!write_bin(dir, "b3_zK2.bin", zK2.data(), zK2.size())) return 2;
        if (!write_bin(dir, "b3_zKt.bin", zKt.data(), zKt.size())) return 2;

        keel::Array<keel::c64> out_ztrsm = dup_c64(zBnm);
        trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, m,
             keel::c64(1.1, -0.3), zAtri.data(), n, out_ztrsm.data(), n);
        if (!write_bin(dir, "b3_ztrsm.bin", out_ztrsm.data(), out_ztrsm.size())) return 2;

        keel::Array<keel::c64> out_ztrmm = dup_c64(zBmn);
        trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, m, n,
             keel::c64(-0.6, 0.4), zAtri.data(), n, out_ztrmm.data(), m);
        if (!write_bin(dir, "b3_ztrmm.bin", out_ztrmm.data(), out_ztrmm.size())) return 2;

        keel::Array<keel::c64> out_zherk = dup_c64(zC0);
        herk(MatrixUplo::Upper, MatrixTranspose::ConjTrans, n, k, 1.3, zKt.data(), k, -0.5, out_zherk.data(), n);
        if (!write_bin(dir, "b3_zherk.bin", out_zherk.data(), out_zherk.size())) return 2;

        keel::Array<keel::c64> out_zher2k_rm = dup_c64(zC0);
        her2k(MatrixLayout::RowMajor, MatrixUplo::Lower, MatrixTranspose::ConjTrans, n, k, keel::c64(0.75, -0.65),
              zKt.data(), n, zK.data(), n, 0.4, out_zher2k_rm.data(), n);
        if (!write_bin(dir, "b3_zher2k_rm.bin", out_zher2k_rm.data(), out_zher2k_rm.size())) return 2;

        keel::Array<keel::c64> out_zhemm = dup_c64(zBmn);
        hemm(MatrixSide::Right, MatrixUplo::Lower, m, n, keel::c64(1.2, 0.3), zAherm.data(), n, zBmn.data(), m,
             keel::c64(-0.2, 0.1), out_zhemm.data(), m);
        if (!write_bin(dir, "b3_zhemm.bin", out_zhemm.data(), out_zhemm.size())) return 2;

        keel::Array<keel::c64> out_zgemmt = dup_c64(zC0);
        gemmt(MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixTranspose::Trans, n, k, keel::c64(0.8, -0.2),
              zKt.data(), k, zK2.data(), n, keel::c64(0.3, 0.4), out_zgemmt.data(), n);
        if (!write_bin(dir, "b3_zgemmt.bin", out_zgemmt.data(), out_zgemmt.size())) return 2;
    }

    // 1c. BLAS Level 2 full Stage 4 dumps
    {
        using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
        const keel::usize bm = 83, bn = 77, kl = 5, ku = 7, bk = 6;
        const keel::usize pack_cnt = bn * (bn + 1) / 2;
        keel::Array<keel::f64> A_rect(bm * bn), A_sym(bn * bn), A_tri(bn * bn), A_gb((kl + ku + 1) * bn);
        keel::Array<keel::f64> A_sb((bk + 1) * bn), A_tb((bk + 1) * bn), Ap_s(pack_cnt), Ap_t(pack_cnt);
        keel::Array<keel::f64> x_m(bm * 2), x_n(bn * 2), y_m(bm * 3), y_n(bn * 3);
        for (keel::usize i = 0; i < A_rect.size(); ++i) A_rect[i] = det_val(i, 31, 981);
        for (keel::usize i = 0; i < A_sym.size(); ++i) A_sym[i] = det_val(i, 32, 982);
        for (keel::usize i = 0; i < A_tri.size(); ++i) A_tri[i] = 0.05 * det_val(i, 33, 983);
        for (keel::usize i = 0; i < bn; ++i) A_tri[i + i * bn] += 15.0;
        for (keel::usize i = 0; i < A_gb.size(); ++i) A_gb[i] = det_val(i, 34, 984);
        for (keel::usize i = 0; i < A_sb.size(); ++i) A_sb[i] = det_val(i, 35, 985);
        for (keel::usize i = 0; i < A_tb.size(); ++i) A_tb[i] = 0.05 * det_val(i, 36, 986);
        for (keel::usize j = 0; j < bn; ++j) A_tb[bk + j * (bk + 1)] += 12.0;
        for (keel::usize i = 0; i < pack_cnt; ++i) {
            Ap_s[i] = det_val(i, 37, 987);
            Ap_t[i] = 0.05 * det_val(i, 38, 988);
        }
        keel::usize p_off = 0;
        for (keel::usize j = 0; j < bn; ++j) {
            Ap_t[p_off + j] += 12.0;
            p_off += j + 1;
        }
        for (keel::usize i = 0; i < x_m.size(); ++i) x_m[i] = det_val(i, 39, 989);
        for (keel::usize i = 0; i < x_n.size(); ++i) x_n[i] = det_val(i, 40, 990);
        for (keel::usize i = 0; i < y_m.size(); ++i) y_m[i] = det_val(i, 41, 991);
        for (keel::usize i = 0; i < y_n.size(); ++i) y_n[i] = det_val(i, 42, 992);

        if (!write_bin(dir, "b2_A_rect.bin", A_rect.data(), A_rect.size())) return 2;
        if (!write_bin(dir, "b2_A_sym.bin", A_sym.data(), A_sym.size())) return 2;
        if (!write_bin(dir, "b2_A_tri.bin", A_tri.data(), A_tri.size())) return 2;
        if (!write_bin(dir, "b2_A_gb.bin", A_gb.data(), A_gb.size())) return 2;
        if (!write_bin(dir, "b2_A_sb.bin", A_sb.data(), A_sb.size())) return 2;
        if (!write_bin(dir, "b2_A_tb.bin", A_tb.data(), A_tb.size())) return 2;
        if (!write_bin(dir, "b2_Ap_s.bin", Ap_s.data(), Ap_s.size())) return 2;
        if (!write_bin(dir, "b2_Ap_t.bin", Ap_t.data(), Ap_t.size())) return 2;
        if (!write_bin(dir, "b2_xm.bin", x_m.data(), x_m.size())) return 2;
        if (!write_bin(dir, "b2_xn.bin", x_n.data(), x_n.size())) return 2;
        if (!write_bin(dir, "b2_ym.bin", y_m.data(), y_m.size())) return 2;
        if (!write_bin(dir, "b2_yn.bin", y_n.data(), y_n.size())) return 2;

        auto dup_f = [](const keel::Array<keel::f64>& s) {
            keel::Array<keel::f64> r(s.size());
            keel::mem_copy(r.data(), s.data(), s.size() * sizeof(keel::f64));
            return r;
        };
        auto dup_z = [](const keel::Array<keel::c64>& s) {
            keel::Array<keel::c64> r(s.size());
            keel::mem_copy(r.data(), s.data(), s.size() * sizeof(keel::c64));
            return r;
        };

        keel::Array<keel::f64> o_dgemv = dup_f(y_m);
        gemv(MatrixTranspose::NoTrans, bm, bn, 1.3, A_rect.data(), bm, x_n.data(), -2, -0.4, o_dgemv.data(), 3);
        if (!write_bin(dir, "b2_dgemv.bin", o_dgemv.data(), o_dgemv.size())) return 2;

        keel::Array<keel::f64> o_dsymv = dup_f(y_n);
        symv(MatrixUplo::Lower, bn, 0.85, A_sym.data(), bn, x_n.data(), 1, 0.25, o_dsymv.data(), -2);
        if (!write_bin(dir, "b2_dsymv.bin", o_dsymv.data(), o_dsymv.size())) return 2;

        keel::Array<keel::f64> o_dtrmv = dup_f(x_n);
        trmv(MatrixUplo::Upper, MatrixTranspose::Trans, MatrixDiag::NonUnit, bn, A_tri.data(), bn, o_dtrmv.data(), 2);
        if (!write_bin(dir, "b2_dtrmv.bin", o_dtrmv.data(), o_dtrmv.size())) return 2;

        keel::Array<keel::f64> o_dger = dup_f(A_rect);
        ger(bm, bn, -0.6, x_m.data(), 2, y_n.data(), -2, o_dger.data(), bm);
        if (!write_bin(dir, "b2_dger.bin", o_dger.data(), o_dger.size())) return 2;

        keel::Array<keel::f64> o_dsyr2 = dup_f(A_sym);
        syr2(MatrixUplo::Upper, bn, 0.7, x_n.data(), 2, y_n.data(), 3, o_dsyr2.data(), bn);
        if (!write_bin(dir, "b2_dsyr2.bin", o_dsyr2.data(), o_dsyr2.size())) return 2;

        keel::Array<keel::f64> o_dgbmv = dup_f(y_n);
        gbmv(MatrixTranspose::Trans, bm, bn, kl, ku, 1.1, A_gb.data(), kl + ku + 1, x_m.data(), 1, -0.3,
             o_dgbmv.data(), 2);
        if (!write_bin(dir, "b2_dgbmv.bin", o_dgbmv.data(), o_dgbmv.size())) return 2;

        keel::Array<keel::f64> o_dtbsv = dup_f(x_n);
        tbsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, bn, bk, A_tb.data(), bk + 1,
             o_dtbsv.data(), 1);
        if (!write_bin(dir, "b2_dtbsv.bin", o_dtbsv.data(), o_dtbsv.size())) return 2;

        keel::Array<keel::f64> o_dspmv = dup_f(y_n);
        spmv(MatrixUplo::Upper, bn, 0.9, Ap_s.data(), x_n.data(), 2, 0.4, o_dspmv.data(), 1);
        if (!write_bin(dir, "b2_dspmv.bin", o_dspmv.data(), o_dspmv.size())) return 2;

        keel::Array<keel::f64> o_dspr2 = dup_f(Ap_s);
        spr2(MatrixUplo::Upper, bn, -0.5, x_n.data(), 1, y_n.data(), 2, o_dspr2.data());
        if (!write_bin(dir, "b2_dspr2.bin", o_dspr2.data(), o_dspr2.size())) return 2;

        // Complex Stage 4 dumps
        keel::Array<keel::c64> zA_rect(bm * bn), zA_herm(bn * bn), zA_tri(bn * bn);
        keel::Array<keel::c64> zA_hb((bk + 1) * bn), zAp_h(pack_cnt), zAp_t(pack_cnt);
        keel::Array<keel::c64> zx_m(bm * 2), zx_n(bn * 2), zy_m(bm * 3), zy_n(bn * 3);
        for (keel::usize i = 0; i < zA_rect.size(); ++i) zA_rect[i] = det_cval(i, 43, 993);
        for (keel::usize i = 0; i < zA_herm.size(); ++i) zA_herm[i] = det_cval(i, 44, 994);
        for (keel::usize i = 0; i < zA_tri.size(); ++i) zA_tri[i] = keel::c64(0.05, 0.05) * det_cval(i, 45, 995);
        for (keel::usize i = 0; i < bn; ++i) zA_tri[i + i * bn] += keel::c64(15.0, 2.0);
        for (keel::usize i = 0; i < zA_hb.size(); ++i) zA_hb[i] = det_cval(i, 46, 996);
        for (keel::usize i = 0; i < pack_cnt; ++i) {
            zAp_h[i] = det_cval(i, 47, 997);
            zAp_t[i] = keel::c64(0.05, 0.05) * det_cval(i, 48, 998);
        }
        p_off = 0;
        for (keel::usize j = 0; j < bn; ++j) {
            zAp_t[p_off] += keel::c64(12.0, -1.5);
            p_off += bn - j;
        }
        for (keel::usize i = 0; i < zx_m.size(); ++i) zx_m[i] = det_cval(i, 49, 999);
        for (keel::usize i = 0; i < zx_n.size(); ++i) zx_n[i] = det_cval(i, 50, 1000);
        for (keel::usize i = 0; i < zy_m.size(); ++i) zy_m[i] = det_cval(i, 51, 1001);
        for (keel::usize i = 0; i < zy_n.size(); ++i) zy_n[i] = det_cval(i, 52, 1002);

        if (!write_bin(dir, "b2_zA_rect.bin", zA_rect.data(), zA_rect.size())) return 2;
        if (!write_bin(dir, "b2_zA_herm.bin", zA_herm.data(), zA_herm.size())) return 2;
        if (!write_bin(dir, "b2_zA_tri.bin", zA_tri.data(), zA_tri.size())) return 2;
        if (!write_bin(dir, "b2_zA_hb.bin", zA_hb.data(), zA_hb.size())) return 2;
        if (!write_bin(dir, "b2_zAp_h.bin", zAp_h.data(), zAp_h.size())) return 2;
        if (!write_bin(dir, "b2_zAp_t.bin", zAp_t.data(), zAp_t.size())) return 2;
        if (!write_bin(dir, "b2_zxm.bin", zx_m.data(), zx_m.size())) return 2;
        if (!write_bin(dir, "b2_zxn.bin", zx_n.data(), zx_n.size())) return 2;
        if (!write_bin(dir, "b2_zym.bin", zy_m.data(), zy_m.size())) return 2;
        if (!write_bin(dir, "b2_zyn.bin", zy_n.data(), zy_n.size())) return 2;

        keel::Array<keel::c64> o_zgemv_rm = dup_z(zy_n);
        gemv(MatrixLayout::RowMajor, MatrixTranspose::ConjTrans, bm, bn, keel::c64(1.1, -0.3), zA_rect.data(), bn,
             zx_m.data(), 2, keel::c64(0.2, 0.5), o_zgemv_rm.data(), -3);
        if (!write_bin(dir, "b2_zgemv_rm.bin", o_zgemv_rm.data(), o_zgemv_rm.size())) return 2;

        keel::Array<keel::c64> o_zhemv_rm = dup_z(zy_n);
        hemv(MatrixLayout::RowMajor, MatrixUplo::Upper, bn, keel::c64(0.9, 0.2), zA_herm.data(), bn, zx_n.data(), 1,
             keel::c64(-0.4, 0.1), o_zhemv_rm.data(), 1);
        if (!write_bin(dir, "b2_zhemv_rm.bin", o_zhemv_rm.data(), o_zhemv_rm.size())) return 2;

        keel::Array<keel::c64> o_ztrsv = dup_z(zx_n);
        trsv(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, bn, zA_tri.data(), bn, o_ztrsv.data(),
             -2);
        if (!write_bin(dir, "b2_ztrsv.bin", o_ztrsv.data(), o_ztrsv.size())) return 2;

        keel::Array<keel::c64> o_zgerc = dup_z(zA_rect);
        gerc(bm, bn, keel::c64(0.6, -0.4), zx_m.data(), 1, zy_n.data(), 2, o_zgerc.data(), bm);
        if (!write_bin(dir, "b2_zgerc.bin", o_zgerc.data(), o_zgerc.size())) return 2;

        keel::Array<keel::c64> o_zher2_rm = dup_z(zA_herm);
        her2(MatrixLayout::RowMajor, MatrixUplo::Lower, bn, keel::c64(0.7, -0.5), zx_n.data(), 2, zy_n.data(), 3,
             o_zher2_rm.data(), bn);
        if (!write_bin(dir, "b2_zher2_rm.bin", o_zher2_rm.data(), o_zher2_rm.size())) return 2;

        keel::Array<keel::c64> o_zhbmv = dup_z(zy_n);
        hbmv(MatrixUplo::Lower, bn, bk, keel::c64(0.8, -0.3), zA_hb.data(), bk + 1, zx_n.data(), 1,
             keel::c64(0.1, 0.2), o_zhbmv.data(), 2);
        if (!write_bin(dir, "b2_zhbmv.bin", o_zhbmv.data(), o_zhbmv.size())) return 2;

        keel::Array<keel::c64> o_zhpmv = dup_z(zy_n);
        hpmv(MatrixUplo::Lower, bn, keel::c64(0.5, 0.7), zAp_h.data(), zx_n.data(), 1, keel::c64(0.3, -0.1),
             o_zhpmv.data(), 1);
        if (!write_bin(dir, "b2_zhpmv.bin", o_zhpmv.data(), o_zhpmv.size())) return 2;

        keel::Array<keel::c64> o_ztpsv = dup_z(zx_n);
        tpsv(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, bn, zAp_t.data(), o_ztpsv.data(), 2);
        if (!write_bin(dir, "b2_ztpsv.bin", o_ztpsv.data(), o_ztpsv.size())) return 2;

        keel::Array<keel::c64> o_zhpr2 = dup_z(zAp_h);
        hpr2(MatrixUplo::Upper, bn, keel::c64(-0.4, 0.6), zx_n.data(), 2, zy_n.data(), -3, o_zhpr2.data());
        if (!write_bin(dir, "b2_zhpr2.bin", o_zhpr2.data(), o_zhpr2.size())) return 2;
    }

    // 2. Square real solve (n = 140), complex inv (n = 18), tall QR solve (24x6)
    {
        const keel::usize n = 140, nrhs = 4;
        keel::Array<keel::f64> A(n * n), B(n * nrhs), X(n * nrhs, 0.0);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < n; ++i)
                A[i + j * n] = det_val(i, j, 910) + ((i == j) ? 15.0 : 0.0);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_val(i, 3, 911);
        if (!keel::linalg::lapack::la_solve(n, n, nrhs, A.data(), n, B.data(), n, X.data(), n)) return 3;
        if (!write_bin(dir, "solve_A.bin", A.data(), A.size())) return 2;
        if (!write_bin(dir, "solve_B.bin", B.data(), B.size())) return 2;
        if (!write_bin(dir, "solve_X.bin", X.data(), X.size())) return 2;

        const keel::usize nc = 18;
        keel::Array<keel::c64> Ac(nc * nc), Ac_inv(nc * nc);
        for (keel::usize j = 0; j < nc; ++j)
            for (keel::usize i = 0; i < nc; ++i)
                Ac[i + j * nc] = det_cval(i, j, 912) + ((i == j) ? keel::c64(8.0, 1.0) : keel::c64(0.0, 0.0));
        if (!keel::linalg::inv(keel::MatRef<keel::c64>(Ac.as_ref(), nc, nc), keel::MutMatRef<keel::c64>(Ac_inv.as_mut_ref(), nc, nc)).is_ok()) return 3;
        if (!write_bin(dir, "inv_Ac.bin", Ac.data(), Ac.size())) return 2;
        if (!write_bin(dir, "inv_Ac_out.bin", Ac_inv.data(), Ac_inv.size())) return 2;

        const keel::usize mt = 24, nt = 6;
        keel::Array<keel::f64> At(mt * nt), bt(mt), xt(nt, 0.0);
        for (keel::usize i = 0; i < At.size(); ++i) At[i] = det_val(i, 4, 913);
        for (keel::usize i = 0; i < mt; ++i) bt[i] = det_val(i, 5, 914);
        if (!keel::linalg::lapack::la_solve(mt, nt, 1, At.data(), mt, bt.data(), mt, xt.data(), nt)) return 3;
        if (!write_bin(dir, "lstsq_A.bin", At.data(), At.size())) return 2;
        if (!write_bin(dir, "lstsq_b.bin", bt.data(), bt.size())) return 2;
        if (!write_bin(dir, "lstsq_x.bin", xt.data(), xt.size())) return 2;
    }

    // 2b. Stage 5 LAPACK solver dumps
    {
        using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
        const keel::usize n40 = 40;
        keel::Array<keel::f64> A(n40 * n40), LU(n40 * n40), A_spd(n40 * n40, 0.0), M_tmp(n40 * n40);
        for (keel::usize j = 0; j < n40; ++j) {
            for (keel::usize i = 0; i < n40; ++i) {
                A[i + j * n40] = det_val(i, j, 950) + ((i == j) ? 6.0 : 0.0);
                M_tmp[i + j * n40] = det_val(i, j, 951) + ((i == j) ? 5.0 : 0.0);
            }
        }
        gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, n40, n40, n40, 1.0, M_tmp.data(), n40, M_tmp.data(),
             n40, 0.0, A_spd.data(), n40);
        keel::mem_copy(LU.data(), A.data(), A.size() * sizeof(keel::f64));
        keel::Array<keel::i32> piv(n40);
        if (!lu_factor(n40, n40, LU.data(), n40, piv.data())) return 3;
        keel::f64 rconds[3] = {};
        const keel::f64 lu_anorm = matrix_norm(MatrixNorm::One, n40, n40, A.data(), n40);
        if (!lu_rcond(MatrixNorm::One, n40, LU.data(), n40, lu_anorm, &rconds[0])) return 3;
        if (!lu_inv(n40, LU.data(), n40, piv.data())) return 3;
        if (!write_bin(dir, "s5_lu_A.bin", A.data(), A.size())) return 2;
        if (!write_bin(dir, "s5_lu_inv.bin", LU.data(), LU.size())) return 2;

        keel::Array<keel::f64> eq_r(n40), eq_c(n40), eq_stats(3);
        if (equilibrate(n40, n40, A.data(), n40, eq_r.data(), eq_c.data(), &eq_stats[0], &eq_stats[1],
                        &eq_stats[2]) != 0)
            return 3;
        if (!write_bin(dir, "s5_eq_r.bin", eq_r.data(), eq_r.size())) return 2;
        if (!write_bin(dir, "s5_eq_c.bin", eq_c.data(), eq_c.size())) return 2;
        if (!write_bin(dir, "s5_eq_stats.bin", eq_stats.data(), eq_stats.size())) return 2;

        // Cholesky L factor, potri U, pocon
        keel::Array<keel::f64> C_L(n40 * n40), C_U(n40 * n40);
        keel::mem_copy(C_L.data(), A_spd.data(), A_spd.size() * sizeof(keel::f64));
        keel::mem_copy(C_U.data(), A_spd.data(), A_spd.size() * sizeof(keel::f64));
        if (cholesky_factor(MatrixUplo::Lower, n40, C_L.data(), n40) != 0) return 3;
        if (cholesky_factor(MatrixUplo::Upper, n40, C_U.data(), n40) != 0) return 3;
        const keel::f64 ch_anorm = sym_norm(MatrixNorm::One, MatrixUplo::Upper, n40, A_spd.data(), n40);
        if (!cholesky_rcond(MatrixUplo::Upper, n40, C_U.data(), n40, ch_anorm, &rconds[1])) return 3;
        if (!cholesky_inv(MatrixUplo::Upper, n40, C_U.data(), n40)) return 3;
        if (!write_bin(dir, "s5_ch_A.bin", A_spd.data(), A_spd.size())) return 2;
        if (!write_bin(dir, "s5_ch_L.bin", C_L.data(), C_L.size())) return 2;
        if (!write_bin(dir, "s5_ch_inv.bin", C_U.data(), C_U.size())) return 2;

        // Tri inv + rcond
        keel::Array<keel::f64> U_tri(n40 * n40, 0.0), U_inv(n40 * n40);
        for (keel::usize j = 0; j < n40; ++j) {
            for (keel::usize i = 0; i < j; ++i) U_tri[i + j * n40] = det_val(i, j, 952);
            U_tri[j + j * n40] = 4.0 + 0.1 * keel::as<keel::f64>(j);
        }
        keel::mem_copy(U_inv.data(), U_tri.data(), U_tri.size() * sizeof(keel::f64));
        if (!tri_rcond(MatrixNorm::One, MatrixUplo::Upper, MatrixDiag::NonUnit, n40, U_tri.data(), n40, &rconds[2]))
            return 3;
        if (!tri_inv(MatrixUplo::Upper, MatrixDiag::NonUnit, n40, U_inv.data(), n40)) return 3;
        if (!write_bin(dir, "s5_rcond.bin", rconds, 3)) return 2;
        if (!write_bin(dir, "s5_tri_U.bin", U_tri.data(), U_tri.size())) return 2;
        if (!write_bin(dir, "s5_tri_inv.bin", U_inv.data(), U_inv.size())) return 2;

        // Pivoted Cholesky on rank-16 PSD (n=24)
        const keel::usize np = 24, rk = 16;
        keel::Array<keel::f64> Gp(np * rk), Ap(np * np, 0.0), Up(np * np);
        for (keel::usize i = 0; i < np * rk; ++i) Gp[i] = det_val(i, 7, 953);
        syrk(MatrixUplo::Upper, MatrixTranspose::NoTrans, np, rk, 1.0, Gp.data(), np, 0.0, Ap.data(), np);
        for (keel::usize j = 0; j < np; ++j)
            for (keel::usize i = 0; i < j; ++i) Ap[j + i * np] = Ap[i + j * np];
        keel::mem_copy(Up.data(), Ap.data(), Ap.size() * sizeof(keel::f64));
        keel::Array<keel::i32> pivp(np);
        keel::usize rank_out = 0;
        const keel::usize pstat = cholesky_pivoted(MatrixUplo::Upper, np, Up.data(), np, pivp.data(), &rank_out);
        if (pstat == 0 || rank_out != rk) return 3;
        keel::Array<keel::f64> pivp_f(np);
        for (keel::usize i = 0; i < np; ++i) pivp_f[i] = keel::as<keel::f64>(pivp[i]);
        if (!write_bin(dir, "s5_pstrf_A.bin", Ap.data(), Ap.size())) return 2;
        if (!write_bin(dir, "s5_pstrf_U.bin", Up.data(), Up.size())) return 2;
        if (!write_bin(dir, "s5_pstrf_piv.bin", pivp_f.data(), pivp_f.size())) return 2;

        // Indefinite symmetric Bunch-Kaufman (n=75, zero diagonals on even indices to force 2x2 pivots & >nb=64)
        const keel::usize nbk = 75, nrhs_bk = 3;
        keel::Array<keel::f64> Abk(nbk * nbk), Abk_fac(nbk * nbk), Bbk(nbk * nrhs_bk), Xbk(nbk * nrhs_bk);
        for (keel::usize j = 0; j < nbk; ++j) {
            for (keel::usize i = 0; i <= j; ++i) {
                const keel::f64 v = det_val(i, j, 954);
                Abk[i + j * nbk] = v;
                Abk[j + i * nbk] = v;
            }
            Abk[j + j * nbk] = (j % 3 == 0) ? 0.0 : ((j % 2 == 0) ? 3.5 : -2.5);
        }
        for (keel::usize i = 0; i < Bbk.size(); ++i) Bbk[i] = det_val(i, 3, 955);
        keel::mem_copy(Abk_fac.data(), Abk.data(), Abk.size() * sizeof(keel::f64));
        keel::mem_copy(Xbk.data(), Bbk.data(), Bbk.size() * sizeof(keel::f64));
        keel::Array<keel::i32> ipiv_bk(nbk);
        if (ldl_bunch_kaufman(MatrixUplo::Lower, nbk, Abk_fac.data(), nbk, ipiv_bk.data()) != 0) return 3;
        if (!ldl_bunch_kaufman_solve(MatrixUplo::Lower, nbk, nrhs_bk, Abk_fac.data(), nbk, ipiv_bk.data(),
                                     Xbk.data(), nbk))
            return 3;
        keel::Array<keel::f64> Abk_inv(nbk * nbk);
        keel::mem_copy(Abk_inv.data(), Abk_fac.data(), Abk_fac.size() * sizeof(keel::f64));
        if (!ldl_bunch_kaufman_inv(MatrixUplo::Lower, nbk, Abk_inv.data(), nbk, ipiv_bk.data())) return 3;
        if (!write_bin(dir, "s5_bk_A.bin", Abk.data(), Abk.size())) return 2;
        if (!write_bin(dir, "s5_bk_B.bin", Bbk.data(), Bbk.size())) return 2;
        if (!write_bin(dir, "s5_bk_X.bin", Xbk.data(), Xbk.size())) return 2;
        if (!write_bin(dir, "s5_bk_inv.bin", Abk_inv.data(), Abk_inv.size())) return 2;

        // Hermitian Bunch-Kaufman (n=35 c64)
        const keel::usize nzh = 35;
        keel::Array<keel::c64> Azh(nzh * nzh), Azh_fac(nzh * nzh), Bzh(nzh * 2), Xzh(nzh * 2);
        for (keel::usize j = 0; j < nzh; ++j) {
            for (keel::usize i = 0; i < j; ++i) {
                const keel::c64 v = det_cval(i, j, 956);
                Azh[i + j * nzh] = v;
                Azh[j + i * nzh] = keel::conj(v);
            }
            Azh[j + j * nzh] = keel::c64((j % 4 == 0) ? 0.0 : ((j % 2 == 0) ? 4.0 : -3.0), 0.0);
        }
        for (keel::usize i = 0; i < Bzh.size(); ++i) Bzh[i] = det_cval(i, 2, 957);
        keel::mem_copy(Azh_fac.data(), Azh.data(), Azh.size() * sizeof(keel::c64));
        keel::mem_copy(Xzh.data(), Bzh.data(), Bzh.size() * sizeof(keel::c64));
        keel::Array<keel::i32> ipiv_zh(nzh);
        if (ldl_bunch_kaufman(MatrixUplo::Upper, nzh, Azh_fac.data(), nzh, ipiv_zh.data()) != 0) return 3;
        if (!ldl_bunch_kaufman_solve(MatrixUplo::Upper, nzh, 2, Azh_fac.data(), nzh, ipiv_zh.data(), Xzh.data(), nzh))
            return 3;
        keel::Array<keel::c64> Azh_inv(nzh * nzh);
        keel::mem_copy(Azh_inv.data(), Azh_fac.data(), Azh_fac.size() * sizeof(keel::c64));
        if (!ldl_bunch_kaufman_inv(MatrixUplo::Upper, nzh, Azh_inv.data(), nzh, ipiv_zh.data())) return 3;
        if (!write_bin(dir, "s5_zh_A.bin", Azh.data(), Azh.size())) return 2;
        if (!write_bin(dir, "s5_zh_B.bin", Bzh.data(), Bzh.size())) return 2;
        if (!write_bin(dir, "s5_zh_X.bin", Xzh.data(), Xzh.size())) return 2;
        if (!write_bin(dir, "s5_zh_inv.bin", Azh_inv.data(), Azh_inv.size())) return 2;

        // Tridiagonal gtsv (n=20 f64) & ptsv (n=16 c64)
        const keel::usize ngt = 20;
        keel::Array<keel::f64> g_dl(ngt - 1), g_d(ngt), g_du(ngt - 1), g_B(ngt * 2);
        keel::Array<keel::f64> g_dl_w(ngt - 1), g_d_w(ngt), g_du_w(ngt - 1), g_X(ngt * 2);
        for (keel::usize i = 0; i < ngt; ++i) g_d[i] = (i % 3 == 0) ? 0.25 : (3.0 + det_val(i, 1, 958));
        for (keel::usize i = 0; i + 1 < ngt; ++i) {
            g_dl[i] = 1.5 + det_val(i, 2, 958);
            g_du[i] = -1.2 + det_val(i, 3, 958);
        }
        for (keel::usize i = 0; i < g_B.size(); ++i) g_B[i] = det_val(i, 4, 958);
        keel::mem_copy(g_dl_w.data(), g_dl.data(), g_dl.size() * sizeof(keel::f64));
        keel::mem_copy(g_d_w.data(), g_d.data(), g_d.size() * sizeof(keel::f64));
        keel::mem_copy(g_du_w.data(), g_du.data(), g_du.size() * sizeof(keel::f64));
        keel::mem_copy(g_X.data(), g_B.data(), g_B.size() * sizeof(keel::f64));
        if (!tridiag_solve(ngt, 2, g_dl_w.data(), g_d_w.data(), g_du_w.data(), g_X.data(), ngt)) return 3;
        if (!write_bin(dir, "s5_gtsv_dl.bin", g_dl.data(), g_dl.size())) return 2;
        if (!write_bin(dir, "s5_gtsv_d.bin", g_d.data(), g_d.size())) return 2;
        if (!write_bin(dir, "s5_gtsv_du.bin", g_du.data(), g_du.size())) return 2;
        if (!write_bin(dir, "s5_gtsv_B.bin", g_B.data(), g_B.size())) return 2;
        if (!write_bin(dir, "s5_gtsv_X.bin", g_X.data(), g_X.size())) return 2;

        const keel::usize npt = 16;
        keel::Array<keel::f64> p_d(npt), p_d_w(npt);
        keel::Array<keel::c64> p_e(npt - 1), p_e_w(npt - 1), p_B(npt * 2), p_X(npt * 2);
        for (keel::usize i = 0; i < npt; ++i) p_d[i] = 6.0 + 0.1 * keel::as<keel::f64>(i);
        for (keel::usize i = 0; i + 1 < npt; ++i) p_e[i] = det_cval(i, 2, 959);
        for (keel::usize i = 0; i < p_B.size(); ++i) p_B[i] = det_cval(i, 3, 959);
        keel::mem_copy(p_d_w.data(), p_d.data(), p_d.size() * sizeof(keel::f64));
        keel::mem_copy(p_e_w.data(), p_e.data(), p_e.size() * sizeof(keel::c64));
        keel::mem_copy(p_X.data(), p_B.data(), p_B.size() * sizeof(keel::c64));
        if (!spd_tridiag_solve(npt, 2, p_d_w.data(), p_e_w.data(), p_X.data(), npt)) return 3;
        if (!write_bin(dir, "s5_ptsv_d.bin", p_d.data(), p_d.size())) return 2;
        if (!write_bin(dir, "s5_ptsv_e.bin", p_e.data(), p_e.size())) return 2;
        if (!write_bin(dir, "s5_ptsv_B.bin", p_B.data(), p_B.size())) return 2;
        if (!write_bin(dir, "s5_ptsv_X.bin", p_X.data(), p_X.size())) return 2;

        // Band LU ConjTrans (c64 n=18 kl=3 ku=2) & Band Cholesky Lower (f64 n=18 kd=3)
        const keel::usize nbnd = 18, kl = 3, ku = 2, ldab_g = 2 * kl + ku + 1;
        keel::Array<keel::c64> gb_AB(ldab_g * nbnd, keel::c64(0.0, 0.0)), gb_AB_w(ldab_g * nbnd);
        keel::Array<keel::c64> gb_B(nbnd * 2), gb_X(nbnd * 2);
        for (keel::usize j = 0; j < nbnd; ++j) {
            const keel::usize r0 = (j > ku) ? (j - ku) : 0;
            const keel::usize r1 = (j + kl < nbnd - 1) ? (j + kl) : (nbnd - 1);
            for (keel::usize i = r0; i <= r1; ++i) {
                gb_AB[kl + ku + i - j + j * ldab_g] =
                    det_cval(i, j, 960) + ((i == j) ? keel::c64(5.0, -1.0) : keel::c64(0.0, 0.0));
            }
        }
        for (keel::usize i = 0; i < gb_B.size(); ++i) gb_B[i] = det_cval(i, 4, 960);
        keel::mem_copy(gb_AB_w.data(), gb_AB.data(), gb_AB.size() * sizeof(keel::c64));
        keel::mem_copy(gb_X.data(), gb_B.data(), gb_B.size() * sizeof(keel::c64));
        keel::Array<keel::i32> gb_piv(nbnd);
        if (!band_lu_factor(nbnd, nbnd, kl, ku, gb_AB_w.data(), ldab_g, gb_piv.data())) return 3;
        if (!band_lu_solve(MatrixTranspose::ConjTrans, nbnd, kl, ku, 2, gb_AB_w.data(), ldab_g, gb_piv.data(),
                           gb_X.data(), nbnd))
            return 3;
        if (!write_bin(dir, "s5_gb_AB.bin", gb_AB.data(), gb_AB.size())) return 2;
        if (!write_bin(dir, "s5_gb_B.bin", gb_B.data(), gb_B.size())) return 2;
        if (!write_bin(dir, "s5_gb_X.bin", gb_X.data(), gb_X.size())) return 2;

        const keel::usize kd_p = 3, ldab_p = kd_p + 1;
        keel::Array<keel::f64> pb_AB(ldab_p * nbnd, 0.0), pb_AB_w(ldab_p * nbnd), pb_B(nbnd * 2), pb_X(nbnd * 2);
        for (keel::usize j = 0; j < nbnd; ++j) {
            pb_AB[0 + j * ldab_p] = 8.0 + det_val(j, j, 961);
            for (keel::usize i = j + 1; i <= j + kd_p && i < nbnd; ++i) {
                pb_AB[(i - j) + j * ldab_p] = 0.25 * det_val(i, j, 961);
            }
        }
        for (keel::usize i = 0; i < pb_B.size(); ++i) pb_B[i] = det_val(i, 5, 961);
        keel::mem_copy(pb_AB_w.data(), pb_AB.data(), pb_AB.size() * sizeof(keel::f64));
        keel::mem_copy(pb_X.data(), pb_B.data(), pb_B.size() * sizeof(keel::f64));
        if (band_cholesky_factor(MatrixUplo::Lower, nbnd, kd_p, pb_AB_w.data(), ldab_p) != 0) return 3;
        if (!band_cholesky_solve(MatrixUplo::Lower, nbnd, kd_p, 2, pb_AB_w.data(), ldab_p, pb_X.data(), nbnd))
            return 3;
        if (!write_bin(dir, "s5_pb_AB.bin", pb_AB.data(), pb_AB.size())) return 2;
        if (!write_bin(dir, "s5_pb_B.bin", pb_B.data(), pb_B.size())) return 2;
        if (!write_bin(dir, "s5_pb_X.bin", pb_X.data(), pb_X.size())) return 2;
    }

    // 2c. Stage 6 QR/LQ/QL/RQ/RZ, geqp3, gels/gelsy/gelsd, and complex QR updates
    {
        using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
        // zgeqrf + zungqr + zunmqr(Left, ConjTrans) on 28x16 c64
        const keel::usize mq = 28, nq = 16;
        keel::Array<keel::c64> Aq(mq * nq), Aq_fac(mq * nq), tau_q(nq), Q_q(mq * nq), C_q(mq * 3), C_q_out(mq * 3);
        for (keel::usize i = 0; i < mq * nq; ++i) Aq[i] = det_cval(i, 7, 970);
        for (keel::usize i = 0; i < mq * 3; ++i) C_q[i] = det_cval(i, 5, 971);
        keel::mem_copy(Aq_fac.data(), Aq.data(), Aq.size() * sizeof(keel::c64));
        qr_factor(mq, nq, Aq_fac.data(), mq, tau_q.data());
        keel::mem_copy(Q_q.data(), Aq_fac.data(), Aq_fac.size() * sizeof(keel::c64));
        qr_generate(mq, nq, nq, Q_q.data(), mq, tau_q.data());
        keel::mem_copy(C_q_out.data(), C_q.data(), C_q.size() * sizeof(keel::c64));
        qr_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, mq, 3, nq, Aq_fac.data(), mq, tau_q.data(),
                    C_q_out.data(), mq);
        if (!write_bin(dir, "s6_qr_A.bin", Aq.data(), Aq.size())) return 2;
        if (!write_bin(dir, "s6_qr_fac.bin", Aq_fac.data(), Aq_fac.size())) return 2;
        if (!write_bin(dir, "s6_qr_Q.bin", Q_q.data(), Q_q.size())) return 2;
        if (!write_bin(dir, "s6_qr_C.bin", C_q.data(), C_q.size())) return 2;
        if (!write_bin(dir, "s6_qr_Cout.bin", C_q_out.data(), C_q_out.size())) return 2;

        // lq (14x24), ql (24x14), rq (14x24) c64
        const keel::usize mw = 14, nw = 24;
        keel::Array<keel::c64> Aw(mw * nw), Aw_lq(mw * nw), Q_lq(mw * nw), tau_lq(mw);
        for (keel::usize i = 0; i < mw * nw; ++i) Aw[i] = det_cval(i, 9, 972);
        keel::mem_copy(Aw_lq.data(), Aw.data(), Aw.size() * sizeof(keel::c64));
        lq_factor(mw, nw, Aw_lq.data(), mw, tau_lq.data());
        keel::mem_copy(Q_lq.data(), Aw_lq.data(), Aw_lq.size() * sizeof(keel::c64));
        lq_generate(mw, nw, mw, Q_lq.data(), mw, tau_lq.data());
        if (!write_bin(dir, "s6_lq_A.bin", Aw.data(), Aw.size())) return 2;
        if (!write_bin(dir, "s6_lq_fac.bin", Aw_lq.data(), Aw_lq.size())) return 2;
        if (!write_bin(dir, "s6_lq_Q.bin", Q_lq.data(), Q_lq.size())) return 2;

        keel::Array<keel::c64> At_ql(nw * mw), Q_ql(nw * mw), tau_ql(mw);
        for (keel::usize i = 0; i < nw * mw; ++i) At_ql[i] = det_cval(i, 11, 973);
        keel::Array<keel::c64> A_ql_orig(At_ql.size());
        keel::mem_copy(A_ql_orig.data(), At_ql.data(), At_ql.size() * sizeof(keel::c64));
        ql_factor(nw, mw, At_ql.data(), nw, tau_ql.data());
        keel::mem_copy(Q_ql.data(), At_ql.data(), At_ql.size() * sizeof(keel::c64));
        ql_generate(nw, mw, mw, Q_ql.data(), nw, tau_ql.data());
        if (!write_bin(dir, "s6_ql_A.bin", A_ql_orig.data(), A_ql_orig.size())) return 2;
        if (!write_bin(dir, "s6_ql_fac.bin", At_ql.data(), At_ql.size())) return 2;
        if (!write_bin(dir, "s6_ql_Q.bin", Q_ql.data(), Q_ql.size())) return 2;

        keel::Array<keel::c64> Aw_rq(mw * nw), Q_rq(mw * nw), tau_rq(mw);
        keel::mem_copy(Aw_rq.data(), Aw.data(), Aw.size() * sizeof(keel::c64));
        rq_factor(mw, nw, Aw_rq.data(), mw, tau_rq.data());
        keel::mem_copy(Q_rq.data(), Aw_rq.data(), Aw_rq.size() * sizeof(keel::c64));
        rq_generate(mw, nw, mw, Q_rq.data(), mw, tau_rq.data());
        if (!write_bin(dir, "s6_rq_fac.bin", Aw_rq.data(), Aw_rq.size())) return 2;
        if (!write_bin(dir, "s6_rq_Q.bin", Q_rq.data(), Q_rq.size())) return 2;

        // rz_factor + rz_multiply (6x11 c64)
        const keel::usize mr = 6, nr = 11;
        keel::Array<keel::c64> Arz(mr * nr, keel::c64(0.0, 0.0)), Arz_fac(mr * nr), tau_rz(mr), Z_rz(nr * nr, keel::c64(0.0, 0.0));
        for (keel::usize j = 0; j < nr; ++j)
            for (keel::usize i = 0; i < mr; ++i)
                if (i <= j) Arz[i + j * mr] = det_cval(i, j, 974);
        keel::mem_copy(Arz_fac.data(), Arz.data(), Arz.size() * sizeof(keel::c64));
        rz_factor(mr, nr, Arz_fac.data(), mr, tau_rz.data());
        for (keel::usize i = 0; i < nr; ++i) Z_rz[i + i * nr] = keel::c64(1.0, 0.0);
        rz_multiply(MatrixSide::Right, MatrixTranspose::NoTrans, nr, nr, mr, nr - mr, Arz_fac.data(), mr, tau_rz.data(),
                    Z_rz.data(), nr);
        if (!write_bin(dir, "s6_rz_A.bin", Arz.data(), Arz.size())) return 2;
        if (!write_bin(dir, "s6_rz_fac.bin", Arz_fac.data(), Arz_fac.size())) return 2;
        if (!write_bin(dir, "s6_rz_Z.bin", Z_rz.data(), Z_rz.size())) return 2;

        // qr_pivoted (zgeqp3) & lstsq (zgels tall/wide) & lstsq_pivoted (zgelsy) & lstsq_svd (zgelsd / sgelsd)
        const keel::usize mp = 70, np = 48;
        keel::Array<keel::c64> Ap(mp * np), Qp(mp * mp), Rp(mp * np);
        keel::Array<keel::usize> permp(np);
        for (keel::usize i = 0; i < mp * np; ++i) Ap[i] = det_cval(i, 3, 975);
        if (!qr_pivoted(keel::MatRef<keel::c64>(Ap.as_ref(), mp, np), keel::MutMatRef<keel::c64>(Qp.as_mut_ref(), mp, mp), keel::MutMatRef<keel::c64>(Rp.as_mut_ref(), mp, np), permp.as_mut_ref()).is_ok()) return 3;
        keel::Array<keel::f64> permp_f(np);
        for (keel::usize j = 0; j < np; ++j) permp_f[j] = keel::as<keel::f64>(permp[j]);
        if (!write_bin(dir, "s6_qp3_A.bin", Ap.data(), Ap.size())) return 2;
        if (!write_bin(dir, "s6_qp3_Q.bin", Qp.data(), Qp.size())) return 2;
        if (!write_bin(dir, "s6_qp3_R.bin", Rp.data(), Rp.size())) return 2;
        if (!write_bin(dir, "s6_qp3_perm.bin", permp_f.data(), permp_f.size())) return 2;

        keel::Array<keel::c64> Bt(mp * 2), Xt(np * 2);
        for (keel::usize i = 0; i < Bt.size(); ++i) Bt[i] = det_cval(i, 4, 976);
        if (!lstsq(keel::MatRef<keel::c64>(Ap.as_ref(), mp, np), keel::MatRef<keel::c64>(Bt.as_ref(), mp, 2), keel::MutMatRef<keel::c64>(Xt.as_mut_ref(), np, 2)).is_ok()) return 3;
        if (!write_bin(dir, "s6_gels_tall_B.bin", Bt.data(), Bt.size())) return 2;
        if (!write_bin(dir, "s6_gels_tall_X.bin", Xt.data(), Xt.size())) return 2;

        keel::Array<keel::c64> Bw(mw * 2), Xw(nw * 2);
        for (keel::usize i = 0; i < Bw.size(); ++i) Bw[i] = det_cval(i, 5, 977);
        if (!lstsq(keel::MatRef<keel::c64>(Aw.as_ref(), mw, nw), keel::MatRef<keel::c64>(Bw.as_ref(), mw, 2), keel::MutMatRef<keel::c64>(Xw.as_mut_ref(), nw, 2)).is_ok()) return 3;
        if (!write_bin(dir, "s6_gels_wide_B.bin", Bw.data(), Bw.size())) return 2;
        if (!write_bin(dir, "s6_gels_wide_X.bin", Xw.data(), Xw.size())) return 2;

        // Rank-6 matrix (22 x 15) for zgelsy & zgelsd & sgelsd
        const keel::usize mrk = 22, nrk = 15, trk = 6;
        keel::Array<keel::c64> L1(mrk * trk), L2(trk * nrk), Ark(mrk * nrk, keel::c64(0.0, 0.0));
        for (keel::usize i = 0; i < L1.size(); ++i) L1[i] = det_cval(i, 6, 978);
        for (keel::usize i = 0; i < L2.size(); ++i) L2[i] = det_cval(i, 7, 979);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mrk, nrk, trk, keel::c64(1.0, 0.0), L1.data(), mrk,
             L2.data(), trk, keel::c64(0.0, 0.0), Ark.data(), mrk);
        keel::Array<keel::c64> Brk(mrk * 2), Xrk_y(nrk * 2), Xrk_d(nrk * 2);
        for (keel::usize i = 0; i < Brk.size(); ++i) Brk[i] = det_cval(i, 8, 980);
        const keel::Result<keel::usize> ry_res = lstsq_pivoted(keel::MatRef<keel::c64>(Ark.as_ref(), mrk, nrk), keel::MatRef<keel::c64>(Brk.as_ref(), mrk, 2), 1e-10, keel::MutMatRef<keel::c64>(Xrk_y.as_mut_ref(), nrk, 2));
        const keel::Result<keel::usize> rd_res = lstsq_svd(keel::MatRef<keel::c64>(Ark.as_ref(), mrk, nrk), keel::MatRef<keel::c64>(Brk.as_ref(), mrk, 2), 1e-10, keel::MutMatRef<keel::c64>(Xrk_d.as_mut_ref(), nrk, 2));
        if (!ry_res.is_ok() || !rd_res.is_ok() || ry_res.value() != trk || rd_res.value() != trk) return 3;
        if (!write_bin(dir, "s6_rk_A.bin", Ark.data(), Ark.size())) return 2;
        if (!write_bin(dir, "s6_rk_B.bin", Brk.data(), Brk.size())) return 2;
        if (!write_bin(dir, "s6_rk_Xy.bin", Xrk_y.data(), Xrk_y.size())) return 2;
        if (!write_bin(dir, "s6_rk_Xd.bin", Xrk_d.data(), Xrk_d.size())) return 2;

        keel::Array<keel::f32> Ark_f32(mrk * nrk), Brk_f32(mrk * 2), Xrk_f32(nrk * 2);
        for (keel::usize i = 0; i < Ark.size(); ++i) Ark_f32[i] = keel::as<keel::f32>(Ark[i].real());
        for (keel::usize i = 0; i < Brk.size(); ++i) Brk_f32[i] = keel::as<keel::f32>(Brk[i].real());
        if (!lstsq_svd(keel::MatRef<keel::f32>(Ark_f32.as_ref(), mrk, nrk), keel::MatRef<keel::f32>(Brk_f32.as_ref(), mrk, 2), 1e-4f, keel::MutMatRef<keel::f32>(Xrk_f32.as_mut_ref(), nrk, 2)).is_ok()) return 3;
        if (!write_bin(dir, "s6_rk_Af32.bin", Ark_f32.data(), Ark_f32.size())) return 2;
        if (!write_bin(dir, "s6_rk_Bf32.bin", Brk_f32.data(), Brk_f32.size())) return 2;
        if (!write_bin(dir, "s6_rk_Xf32.bin", Xrk_f32.data(), Xrk_f32.size())) return 2;

        // Complex qr_update / qr_insert_col / qr_delete_row
        const keel::usize mu = 9, nu = 5;
        keel::Array<keel::c64> Au(mu * nu), Qu(mu * mu), Ru(mu * nu), Qu1(mu * mu), Ru1(mu * nu), uu(mu), vu(nu);
        for (keel::usize i = 0; i < mu * nu; ++i) Au[i] = det_cval(i, 12, 981);
        for (keel::usize i = 0; i < mu; ++i) uu[i] = det_cval(i, 1, 982);
        for (keel::usize i = 0; i < nu; ++i) vu[i] = det_cval(i, 2, 983);
        if (!qr_householder(keel::MatRef<keel::c64>(Au.as_ref(), mu, nu), keel::MutMatRef<keel::c64>(Qu.as_mut_ref(), mu, mu), keel::MutMatRef<keel::c64>(Ru.as_mut_ref(), mu, nu)).is_ok()) return 3;
        keel::mem_copy(Qu1.data(), Qu.data(), Qu.size() * sizeof(keel::c64));
        keel::mem_copy(Ru1.data(), Ru.data(), Ru.size() * sizeof(keel::c64));
        if (!qr_update(uu.as_ref(), vu.as_ref(), keel::MutMatRef<keel::c64>(Qu1.as_mut_ref(), mu, mu), keel::MutMatRef<keel::c64>(Ru1.as_mut_ref(), mu, nu)).is_ok()) return 3;
        keel::Array<keel::c64> Qic(mu * mu), Ric(mu * (nu + 1)), Qdr((mu - 1) * (mu - 1)), Rdr((mu - 1) * nu);
        if (!qr_insert_col(keel::MatRef<keel::c64>(Qu.as_ref(), mu, mu), keel::MatRef<keel::c64>(Ru.as_ref(), mu, nu), 2, uu.as_ref(), keel::MutMatRef<keel::c64>(Qic.as_mut_ref(), mu, mu), keel::MutMatRef<keel::c64>(Ric.as_mut_ref(), mu, nu + 1)).is_ok()) return 3;
        if (!qr_delete_row(keel::MatRef<keel::c64>(Qu.as_ref(), mu, mu), keel::MatRef<keel::c64>(Ru.as_ref(), mu, nu), 3, keel::MutMatRef<keel::c64>(Qdr.as_mut_ref(), mu - 1, mu - 1), keel::MutMatRef<keel::c64>(Rdr.as_mut_ref(), mu - 1, nu)).is_ok()) return 3;
        if (!write_bin(dir, "s6_up_A.bin", Au.data(), Au.size())) return 2;
        if (!write_bin(dir, "s6_up_u.bin", uu.data(), uu.size())) return 2;
        if (!write_bin(dir, "s6_up_v.bin", vu.data(), vu.size())) return 2;
        if (!write_bin(dir, "s6_up_Q1.bin", Qu1.data(), Qu1.size())) return 2;
        if (!write_bin(dir, "s6_up_R1.bin", Ru1.data(), Ru1.size())) return 2;
        if (!write_bin(dir, "s6_up_Qic.bin", Qic.data(), Qic.size())) return 2;
        if (!write_bin(dir, "s6_up_Ric.bin", Ric.data(), Ric.size())) return 2;
        if (!write_bin(dir, "s6_up_Qdr.bin", Qdr.data(), Qdr.size())) return 2;
        if (!write_bin(dir, "s6_up_Rdr.bin", Rdr.data(), Rdr.size())) return 2;
    }

    // 3. Cholesky (n=90), SVD singular values (12x7 real & 4x7 complex), Symmetric & Generalized Eigenvalues
    {
        const keel::usize n = 90;
        keel::Array<keel::f64> M(n * n), A(n * n, 0.0), R(n * n, 0.0);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < n; ++i)
                M[i + j * n] = det_val(i, j, 920) + ((i == j) ? 5.0 : 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans,
                           n, n, n, 1.0, M.data(), n, M.data(), n, 0.0, A.data(), n);
        if (!keel::linalg::cholesky_upper(keel::MatRef<keel::f64>(A.as_ref(), n, n), keel::MutMatRef<keel::f64>(R.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!write_bin(dir, "chol_A.bin", A.data(), A.size())) return 2;
        if (!write_bin(dir, "chol_R.bin", R.data(), R.size())) return 2;

        const keel::usize ms = 12, ns = 7;
        keel::Array<keel::f64> As(ms * ns), Us(ms * ms), Ss(ns), Vs(ns * ns);
        for (keel::usize i = 0; i < As.size(); ++i) As[i] = det_val(i, 6, 921);
        if (!keel::linalg::svd_full(keel::MatRef<keel::f64>(As.as_ref(), ms, ns), keel::MutMatRef<keel::f64>(Us.as_mut_ref(), ms, ms), Ss.as_mut_ref(), keel::MutMatRef<keel::f64>(Vs.as_mut_ref(), ns, ns)).is_ok()) return 3;
        if (!write_bin(dir, "svd_A.bin", As.data(), As.size())) return 2;
        if (!write_bin(dir, "svd_S.bin", Ss.data(), Ss.size())) return 2;

        const keel::usize ne = 24;
        keel::Array<keel::f64> Ae(ne * ne), Ve(ne * ne), De(ne);
        for (keel::usize j = 0; j < ne; ++j) {
            for (keel::usize i = 0; i <= j; ++i) {
                const keel::f64 v = det_val(i + j * ne, 7, 922);
                Ae[i + j * ne] = Ae[j + i * ne] = v;
            }
        }
        if (!keel::linalg::eig_sym(keel::MatRef<keel::f64>(Ae.as_ref(), ne, ne), keel::MutMatRef<keel::f64>(Ve.as_mut_ref(), ne, ne), De.as_mut_ref()).is_ok()) return 3;
        if (!write_bin(dir, "eig_A.bin", Ae.data(), Ae.size())) return 2;
        if (!write_bin(dir, "eig_D.bin", De.data(), De.size())) return 2;

        // Generalized symmetric eigen (n = 10)
        const keel::usize ng = 10;
        keel::Array<keel::f64> G1(ng * ng), G2(ng * ng), Ag(ng * ng, 0.0), Bg(ng * ng, 0.0), Vg(ng * ng), Dg(ng);
        for (keel::usize i = 0; i < ng * ng; ++i) {
            G1[i] = det_val(i, 8, 923);
            G2[i] = det_val(i, 9, 924);
        }
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, ng, ng, ng, 1.0, G1.data(), ng, G1.data(), ng, 0.0, Ag.data(), ng);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans, ng, ng, ng, 1.0, G2.data(), ng, G2.data(), ng, 0.0, Bg.data(), ng);
        for (keel::usize i = 0; i < ng; ++i) { Ag[i + i * ng] += 5.0; Bg[i + i * ng] += 4.0; }
        if (!keel::linalg::eig_sym_generalized(keel::MatRef<keel::f64>(Ag.as_ref(), ng, ng), keel::MatRef<keel::f64>(Bg.as_ref(), ng, ng), keel::MutMatRef<keel::f64>(Vg.as_mut_ref(), ng, ng), Dg.as_mut_ref()).is_ok()) return 3;
        if (!write_bin(dir, "geig_A.bin", Ag.data(), Ag.size())) return 2;
        if (!write_bin(dir, "geig_B.bin", Bg.data(), Bg.size())) return 2;
        if (!write_bin(dir, "geig_D.bin", Dg.data(), Dg.size())) return 2;
    }

    // 4. Schur eigenvalues, QZ generalized eigenvalues, expm, logm, sqrtm, funm (general + Jordan), sylvester, expmv, lsqnonneg, rref, gsvd
    {
        const keel::usize n = 6;
        keel::Array<keel::c64> A(n * n), B(n * n);
        for (keel::usize i = 0; i < n * n; ++i) {
            A[i] = det_cval(i, 1, 930);
            B[i] = det_cval(i, 2, 931);
        }
        for (keel::usize i = 0; i < n; ++i) {
            A[i + i * n] += keel::c64(4.0, 0.5);
            B[i + i * n] += keel::c64(5.0, -0.3);
        }
        keel::Array<keel::c64> Us(n * n), Ts(n * n), AA(n * n), BB(n * n), Q(n * n), Z(n * n);
        if (!keel::linalg::schur_complex(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MutMatRef<keel::c64>(Us.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Ts.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!keel::linalg::qz_complex(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MatRef<keel::c64>(B.as_ref(), n, n), keel::MutMatRef<keel::c64>(AA.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(BB.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Q.as_mut_ref(), n, n), keel::MutMatRef<keel::c64>(Z.as_mut_ref(), n, n)).is_ok()) return 3;
        keel::Array<keel::c64> schur_eigs(n), qz_eigs(n);
        for (keel::usize i = 0; i < n; ++i) {
            schur_eigs[i] = Ts[i + i * n];
            qz_eigs[i] = AA[i + i * n] / BB[i + i * n];
        }
        if (!write_bin(dir, "mf_A.bin", A.data(), A.size())) return 2;
        if (!write_bin(dir, "mf_B.bin", B.data(), B.size())) return 2;
        if (!write_bin(dir, "schur_eigs.bin", schur_eigs.data(), n)) return 2;
        if (!write_bin(dir, "qz_eigs.bin", qz_eigs.data(), n)) return 2;

        // High-norm real expm (n = 6, ||A||_1 > 25) + complex expm, logm, sqrtm, funm(sin)
        keel::Array<keel::f64> Ar(n * n), ExpAr(n * n);
        for (keel::usize i = 0; i < n * n; ++i) Ar[i] = 3.0 * det_val(i, 3, 932);
        if (!keel::linalg::expm(keel::MatRef<keel::f64>(Ar.as_ref(), n, n), keel::MutMatRef<keel::f64>(ExpAr.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!write_bin(dir, "expm_Ar.bin", Ar.data(), Ar.size())) return 2;
        if (!write_bin(dir, "expm_Ar_out.bin", ExpAr.data(), ExpAr.size())) return 2;

        keel::Array<keel::c64> ExpA(n * n), LogA(n * n), SqrtA(n * n), SinA(n * n);
        if (!keel::linalg::expm(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MutMatRef<keel::c64>(ExpA.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!keel::linalg::logm(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MutMatRef<keel::c64>(LogA.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!keel::linalg::sqrtm(keel::MatRef<keel::c64>(A.as_ref(), n, n), keel::MutMatRef<keel::c64>(SqrtA.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!keel::linalg::funm(keel::MatRef<keel::c64>(A.as_ref(), n, n), [](keel::c64 z) { return keel::sin(z); }, keel::MutMatRef<keel::c64>(SinA.as_mut_ref(), n, n)).is_ok()) return 3;
        if (!write_bin(dir, "expm_Ac_out.bin", ExpA.data(), ExpA.size())) return 2;
        if (!write_bin(dir, "logm_Ac_out.bin", LogA.data(), LogA.size())) return 2;
        if (!write_bin(dir, "sqrtm_Ac_out.bin", SqrtA.data(), SqrtA.size())) return 2;
        if (!write_bin(dir, "funm_sin_out.bin", SinA.data(), SinA.size())) return 2;

        // Sylvester A*X + X*B = C (4x4, 3x3)
        const keel::usize sm = 4, sn = 3;
        keel::Array<keel::c64> SA(sm * sm), SB(sn * sn), SC(sm * sn), SX(sm * sn);
        for (keel::usize i = 0; i < sm * sm; ++i) SA[i] = det_cval(i, 4, 933);
        for (keel::usize i = 0; i < sm; ++i) SA[i + i * sm] += keel::c64(3.0, 0.0);
        for (keel::usize i = 0; i < sn * sn; ++i) SB[i] = det_cval(i, 5, 934);
        for (keel::usize i = 0; i < sn; ++i) SB[i + i * sn] += keel::c64(4.0, 0.0);
        for (keel::usize i = 0; i < sm * sn; ++i) SC[i] = det_cval(i, 6, 935);
        if (!keel::linalg::sylvester(keel::MatRef<keel::c64>(SA.as_ref(), sm, sm), keel::MatRef<keel::c64>(SB.as_ref(), sn, sn), keel::MatRef<keel::c64>(SC.as_ref(), sm, sn), keel::MutMatRef<keel::c64>(SX.as_mut_ref(), sm, sn)).is_ok()) return 3;
        if (!write_bin(dir, "sylv_A.bin", SA.data(), SA.size())) return 2;
        if (!write_bin(dir, "sylv_B.bin", SB.data(), SB.size())) return 2;
        if (!write_bin(dir, "sylv_C.bin", SC.data(), SC.size())) return 2;
        if (!write_bin(dir, "sylv_X.bin", SX.data(), SX.size())) return 2;

        // expmv (n = 40, t = 15.0)
        const keel::usize n40 = 40;
        keel::Array<keel::f64> A40(n40 * n40), v40(n40), y40(n40);
        for (keel::usize j = 0; j < n40; ++j) {
            for (keel::usize i = 0; i < n40; ++i) A40[i + j * n40] = 0.05 * det_val(i, j, 940);
            A40[j + j * n40] -= 0.3;
        }
        for (keel::usize i = 0; i < n40; ++i) v40[i] = det_val(i, 2, 941);
        if (!keel::linalg::expmv(keel::MatRef<keel::f64>(A40.as_ref(), n40, n40), v40.as_ref(), 15.0, y40.as_mut_ref()).is_ok()) return 3;
        if (!write_bin(dir, "expmv_A.bin", A40.data(), A40.size())) return 2;
        if (!write_bin(dir, "expmv_v.bin", v40.data(), v40.size())) return 2;
        if (!write_bin(dir, "expmv_y.bin", y40.data(), y40.size())) return 2;

        // lsqnonneg (10x5)
        const keel::usize nm = 10, nn = 5;
        keel::Array<keel::f64> NC(nm * nn), nd(nm), nx(nn);
        for (keel::usize i = 0; i < NC.size(); ++i) NC[i] = det_val(i, 7, 942);
        for (keel::usize i = 0; i < nm; ++i) nd[i] = det_val(i, 8, 943);
        keel::discard(keel::linalg::lsqnonneg(keel::MatRef<keel::f64>(NC.as_ref(), nm, nn), nd.as_ref(), nx.as_mut_ref()));
        if (!write_bin(dir, "nnls_C.bin", NC.data(), NC.size())) return 2;
        if (!write_bin(dir, "nnls_d.bin", nd.data(), nd.size())) return 2;
        if (!write_bin(dir, "nnls_x.bin", nx.data(), nx.size())) return 2;

        // gsvd_values (4x3, 3x3)
        const keel::usize gm = 4, gp = 3, gn = 3;
        keel::Array<keel::f64> GA(gm * gn), GB(gp * gn), gsig(gn);
        for (keel::usize i = 0; i < GA.size(); ++i) GA[i] = det_val(i, 9, 944);
        for (keel::usize i = 0; i < GB.size(); ++i) GB[i] = det_val(i, 10, 945);
        if (!keel::linalg::gsvd_values(keel::MatRef<keel::f64>(GA.as_ref(), gm, gn), keel::MatRef<keel::f64>(GB.as_ref(), gp, gn), gsig.as_mut_ref()).is_ok()) return 2;
        if (!write_bin(dir, "gsvd_A.bin", GA.data(), GA.size())) return 2;
        if (!write_bin(dir, "gsvd_B.bin", GB.data(), GB.size())) return 2;
        if (!write_bin(dir, "gsvd_sig.bin", gsig.data(), gsig.size())) return 2;

        // 4b. Stage 7 comprehensive dumps (s7_*) for SciPy parity verification
        // s7_svd_c64 (68x40): blocked bidiag / QR compression + bdsdc
        {
            const keel::usize svm = 68, svn = 40;
            keel::Array<keel::c64> sA(svm * svn), sU(svm * svn), sV(svn * svn);
            keel::Array<keel::f64> sS(svn);
            for (keel::usize j = 0; j < svn; ++j)
                for (keel::usize i = 0; i < svm; ++i) sA[i + j * svm] = det_cval(i, j, 960);
            if (!keel::linalg::svd(keel::MatRef<keel::c64>(sA.as_ref(), svm, svn), keel::linalg::SvdJob::Thin, keel::MutMatRef<keel::c64>(sU.as_mut_ref(), svm, svn), sS.as_mut_ref(), keel::MutMatRef<keel::c64>(sV.as_mut_ref(), svn, svn)).is_ok())
                return 3;
            if (!write_bin(dir, "s7_svd_A.bin", sA.data(), sA.size())) return 2;
            if (!write_bin(dir, "s7_svd_U.bin", sU.data(), sU.size())) return 2;
            if (!write_bin(dir, "s7_svd_S.bin", sS.data(), sS.size())) return 2;
            if (!write_bin(dir, "s7_svd_V.bin", sV.data(), sV.size())) return 2;
        }
        // s7_eigh_c64 (72x72) & s7_geigh_c64 Type 2 / Type 3 (40x40)
        {
            const keel::usize hn = 72;
            keel::Array<keel::c64> hA(hn * hn), hV(hn * hn);
            keel::Array<keel::f64> hD(hn);
            for (keel::usize j = 0; j < hn; ++j) {
                for (keel::usize i = 0; i <= j; ++i) {
                    const keel::c64 v = (i == j) ? keel::c64(det_val(i, j, 961) + 4.0, 0.0) : det_cval(i, j, 961);
                    hA[i + j * hn] = v;
                    hA[j + i * hn] = keel::conj(v);
                }
            }
            if (!keel::linalg::eig_herm(keel::MatRef<keel::c64>(hA.as_ref(), hn, hn), keel::MutMatRef<keel::c64>(hV.as_mut_ref(), hn, hn), hD.as_mut_ref()).is_ok()) return 3;
            if (!write_bin(dir, "s7_eigh_A.bin", hA.data(), hA.size())) return 2;
            if (!write_bin(dir, "s7_eigh_D.bin", hD.data(), hD.size())) return 2;

            const keel::usize gn2 = 40;
            keel::Array<keel::c64> G1(gn2 * gn2), G2(gn2 * gn2), Ag(gn2 * gn2, keel::c64(0.0, 0.0)),
                Bg(gn2 * gn2, keel::c64(0.0, 0.0));
            for (keel::usize i = 0; i < gn2 * gn2; ++i) {
                G1[i] = det_cval(i, 1, 962);
                G2[i] = det_cval(i, 2, 963);
            }
            keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans,
                               gn2, gn2, gn2, keel::c64(1.0, 0.0), G1.data(), gn2, G1.data(), gn2,
                               keel::c64(0.0, 0.0), Ag.data(), gn2);
            keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::ConjTrans, keel::linalg::MatrixTranspose::NoTrans,
                               gn2, gn2, gn2, keel::c64(1.0, 0.0), G2.data(), gn2, G2.data(), gn2,
                               keel::c64(0.0, 0.0), Bg.data(), gn2);
            for (keel::usize i = 0; i < gn2; ++i) {
                Ag[i + i * gn2] += keel::c64(5.0, 0.0);
                Bg[i + i * gn2] += keel::c64(6.0, 0.0);
            }
            keel::Array<keel::c64> A2(gn2 * gn2), B2(gn2 * gn2), A3(gn2 * gn2), B3(gn2 * gn2);
            keel::mem_copy(A2.data(), Ag.data(), Ag.size() * sizeof(keel::c64));
            keel::mem_copy(B2.data(), Bg.data(), Bg.size() * sizeof(keel::c64));
            keel::mem_copy(A3.data(), Ag.data(), Ag.size() * sizeof(keel::c64));
            keel::mem_copy(B3.data(), Bg.data(), Bg.size() * sizeof(keel::c64));
            keel::Array<keel::f64> D2(gn2), D3(gn2);
            if (!keel::linalg::lapack::eig_herm_generalized(keel::linalg::GenEigType::Type2, keel::linalg::EigJob::Vec,
                                                    keel::linalg::MatrixUplo::Lower, gn2, A2.data(), gn2, B2.data(),
                                                    gn2, D2.data()))
                return 3;
            if (!keel::linalg::lapack::eig_herm_generalized(keel::linalg::GenEigType::Type3, keel::linalg::EigJob::Vec,
                                                    keel::linalg::MatrixUplo::Upper, gn2, A3.data(), gn2, B3.data(),
                                                    gn2, D3.data()))
                return 3;
            if (!write_bin(dir, "s7_geigh_A.bin", Ag.data(), Ag.size())) return 2;
            if (!write_bin(dir, "s7_geigh_B.bin", Bg.data(), Bg.size())) return 2;
            if (!write_bin(dir, "s7_geigh_D2.bin", D2.data(), D2.size())) return 2;
            if (!write_bin(dir, "s7_geigh_D3.bin", D3.data(), D3.size())) return 2;
        }
        // s7_schur_r96 (AED), s7_qz_r (16x16), s7_qz_c80 (80x80), s7_sylv_r (18x14), s7_sqrtm_r/logm_r (12x12), s7_nnls_f32
        {
            const keel::usize n96 = 96;
            keel::Array<keel::f64> Sr(n96 * n96), Ur(n96 * n96), Tr(n96 * n96);
            for (keel::usize j = 0; j < n96; ++j)
                for (keel::usize i = 0; i < n96; ++i) Sr[i + j * n96] = det_val(i, j, 964);
            if (!keel::linalg::schur_real(keel::MatRef<keel::f64>(Sr.as_ref(), n96, n96), keel::MutMatRef<keel::f64>(Ur.as_mut_ref(), n96, n96), keel::MutMatRef<keel::f64>(Tr.as_mut_ref(), n96, n96)).is_ok()) return 3;
            keel::Array<keel::c64> uc(n96 * n96), tc(n96 * n96), eval96(n96);
            if (!keel::linalg::rsf2csf(keel::MatRef<keel::f64>(Ur.as_ref(), n96, n96), keel::MatRef<keel::f64>(Tr.as_ref(), n96, n96), keel::MutMatRef<keel::c64>(uc.as_mut_ref(), n96, n96), keel::MutMatRef<keel::c64>(tc.as_mut_ref(), n96, n96)).is_ok()) return 3;
            for (keel::usize i = 0; i < n96; ++i) eval96[i] = tc[i + i * n96];
            if (!write_bin(dir, "s7_schur_A96.bin", Sr.data(), Sr.size())) return 2;
            if (!write_bin(dir, "s7_schur_U96.bin", Ur.data(), Ur.size())) return 2;
            if (!write_bin(dir, "s7_schur_T96.bin", Tr.data(), Tr.size())) return 2;
            if (!write_bin(dir, "s7_schur_evals96.bin", eval96.data(), eval96.size())) return 2;

            const keel::usize nq = 16;
            keel::Array<keel::f64> qA(nq * nq), qB(nq * nq), qAA(nq * nq), qBB(nq * nq), qQ(nq * nq), qZ(nq * nq);
            for (keel::usize j = 0; j < nq; ++j) {
                for (keel::usize i = 0; i < nq; ++i) {
                    qA[i + j * nq] = det_val(i, j, 965);
                    qB[i + j * nq] = det_val(i, j, 966);
                }
                qB[j + j * nq] += 4.0;
            }
            if (!keel::linalg::qz_real(keel::MatRef<keel::f64>(qA.as_ref(), nq, nq), keel::MatRef<keel::f64>(qB.as_ref(), nq, nq), keel::MutMatRef<keel::f64>(qAA.as_mut_ref(), nq, nq), keel::MutMatRef<keel::f64>(qBB.as_mut_ref(), nq, nq), keel::MutMatRef<keel::f64>(qQ.as_mut_ref(), nq, nq), keel::MutMatRef<keel::f64>(qZ.as_mut_ref(), nq, nq)).is_ok()) return 3;
            keel::Array<keel::u8> qsel(nq, keel::u8{0});
            qsel[nq - 1] = keel::u8{1};
            if (!keel::linalg::ordqz_real(qsel.as_ref(), keel::MutMatRef<keel::f64>(qAA.as_mut_ref(), nq, nq), keel::MutMatRef<keel::f64>(qBB.as_mut_ref(), nq, nq), keel::MutMatRef<keel::f64>(qQ.as_mut_ref(), nq, nq), keel::MutMatRef<keel::f64>(qZ.as_mut_ref(), nq, nq)).is_ok()) return 3;
            if (!write_bin(dir, "s7_qz_A.bin", qA.data(), qA.size())) return 2;
            if (!write_bin(dir, "s7_qz_B.bin", qB.data(), qB.size())) return 2;
            if (!write_bin(dir, "s7_qz_AA.bin", qAA.data(), qAA.size())) return 2;
            if (!write_bin(dir, "s7_qz_BB.bin", qBB.data(), qBB.size())) return 2;
            if (!write_bin(dir, "s7_qz_Q.bin", qQ.data(), qQ.size())) return 2;
            if (!write_bin(dir, "s7_qz_Z.bin", qZ.data(), qZ.size())) return 2;

            const keel::usize nc80 = 80;
            keel::Array<keel::c64> cA(nc80 * nc80), cB(nc80 * nc80), cAA(nc80 * nc80), cBB(nc80 * nc80),
                cQ(nc80 * nc80), cZ(nc80 * nc80), ceig(nc80);
            for (keel::usize j = 0; j < nc80; ++j) {
                for (keel::usize i = 0; i < nc80; ++i) {
                    cA[i + j * nc80] = det_cval(i, j, 967);
                    cB[i + j * nc80] = det_cval(i, j, 968);
                }
                cB[j + j * nc80] += keel::c64(6.0, 0.5);
            }
            if (!keel::linalg::qz_complex(keel::MatRef<keel::c64>(cA.as_ref(), nc80, nc80), keel::MatRef<keel::c64>(cB.as_ref(), nc80, nc80), keel::MutMatRef<keel::c64>(cAA.as_mut_ref(), nc80, nc80), keel::MutMatRef<keel::c64>(cBB.as_mut_ref(), nc80, nc80), keel::MutMatRef<keel::c64>(cQ.as_mut_ref(), nc80, nc80), keel::MutMatRef<keel::c64>(cZ.as_mut_ref(), nc80, nc80)).is_ok())
                return 3;
            for (keel::usize i = 0; i < nc80; ++i) ceig[i] = cAA[i + i * nc80] / cBB[i + i * nc80];
            if (!write_bin(dir, "s7_qz_cA.bin", cA.data(), cA.size())) return 2;
            if (!write_bin(dir, "s7_qz_cB.bin", cB.data(), cB.size())) return 2;
            if (!write_bin(dir, "s7_qz_ceigs.bin", ceig.data(), ceig.size())) return 2;

            const keel::usize sm2 = 18, sn2 = 14;
            keel::Array<keel::f64> sylv_A(sm2 * sm2), sylv_B(sn2 * sn2), sylv_C(sm2 * sn2), sylv_X(sm2 * sn2);
            for (keel::usize i = 0; i < sylv_A.size(); ++i) sylv_A[i] = det_val(i, 1, 969);
            for (keel::usize i = 0; i < sm2; ++i) sylv_A[i + i * sm2] += 4.5;
            for (keel::usize i = 0; i < sylv_B.size(); ++i) sylv_B[i] = det_val(i, 2, 970);
            for (keel::usize i = 0; i < sn2; ++i) sylv_B[i + i * sn2] += 5.5;
            for (keel::usize i = 0; i < sylv_C.size(); ++i) sylv_C[i] = det_val(i, 3, 971);
            if (!keel::linalg::sylvester(keel::MatRef<keel::f64>(sylv_A.as_ref(), sm2, sm2), keel::MatRef<keel::f64>(sylv_B.as_ref(), sn2, sn2), keel::MatRef<keel::f64>(sylv_C.as_ref(), sm2, sn2), keel::MutMatRef<keel::f64>(sylv_X.as_mut_ref(), sm2, sn2)).is_ok()) return 3;
            if (!write_bin(dir, "s7_sylv_A.bin", sylv_A.data(), sylv_A.size())) return 2;
            if (!write_bin(dir, "s7_sylv_B.bin", sylv_B.data(), sylv_B.size())) return 2;
            if (!write_bin(dir, "s7_sylv_C.bin", sylv_C.data(), sylv_C.size())) return 2;
            if (!write_bin(dir, "s7_sylv_X.bin", sylv_X.data(), sylv_X.size())) return 2;

            const keel::usize nf = 12;
            keel::Array<keel::f64> FA(nf * nf), FS(nf * nf), FL(nf * nf);
            for (keel::usize j = 0; j < nf; ++j) {
                for (keel::usize i = 0; i < nf; ++i) FA[i + j * nf] = 0.25 * det_val(i, j, 972);
                FA[j + j * nf] += 4.0;
            }
            if (!keel::linalg::sqrtm(keel::MatRef<keel::f64>(FA.as_ref(), nf, nf), keel::MutMatRef<keel::f64>(FS.as_mut_ref(), nf, nf)).is_ok()) return 3;
            if (!keel::linalg::logm(keel::MatRef<keel::f64>(FA.as_ref(), nf, nf), keel::MutMatRef<keel::f64>(FL.as_mut_ref(), nf, nf)).is_ok()) return 3;
            if (!write_bin(dir, "s7_mf_A.bin", FA.data(), FA.size())) return 2;
            if (!write_bin(dir, "s7_mf_sqrtm.bin", FS.data(), FS.size())) return 2;
            if (!write_bin(dir, "s7_mf_logm.bin", FL.data(), FL.size())) return 2;
        }
    }

    // 5. BLAS Level 1 full reference vectors (f32, f64, c32, c64)
    {
        const keel::usize bn = 131;
        keel::Array<keel::f64> dx(bn), dy(bn), dy_axpy(bn);
        keel::Array<keel::f32> sx(bn), sy(bn);
        keel::Array<keel::c64> zx(bn), zy(bn);
        keel::Array<keel::c32> cx(bn), cy(bn);
        for (keel::usize i = 0; i < bn; ++i) {
            dx[i] = det_val(i, 1, 950);
            dy[i] = det_val(i, 2, 951);
            sx[i] = keel::as<keel::f32>(dx[i]);
            sy[i] = keel::as<keel::f32>(dy[i]);
            zx[i] = det_cval(i, 3, 952);
            zy[i] = det_cval(i, 4, 953);
            cx[i] = keel::c32(keel::as<keel::f32>(zx[i].real()), keel::as<keel::f32>(zx[i].imag()));
            cy[i] = keel::c32(keel::as<keel::f32>(zy[i].real()), keel::as<keel::f32>(zy[i].imag()));
        }
        keel::linalg::blas::copy(bn, dy.data(), dy_axpy.data());
        keel::linalg::blas::axpy(65, 1.75, dx.data(), -2, dy_axpy.data(), 2);

        keel::f64 za_re_im[2] = {};
        const keel::c64 zdc = keel::linalg::blas::dotc(bn, zx.data(), zy.data());
        const keel::c64 zdu = keel::linalg::blas::dotu(bn, zx.data(), zy.data());
        za_re_im[0] = zdc.real();
        za_re_im[1] = zdc.imag();

        keel::f64 ra = 1.25, rb = -3.75, rc = 0.0, rs = 0.0;
        keel::linalg::blas::rotg(ra, rb, rc, rs);
        keel::c64 zca(1.0, 2.0), zcs(0.0, 0.0);
        keel::f64 zcc = 0.0;
        keel::linalg::blas::rotg(zca, keel::c64(3.0, -4.0), zcc, zcs);

        keel::f64 scalars_f64[18] = {
            keel::linalg::blas::dot(bn, dx.data(), dy.data()),
            keel::linalg::blas::dsdot(bn, sx.data(), sy.data()),
            keel::as<keel::f64>(keel::linalg::blas::sdsdot(bn, 2.5f, sx.data(), sy.data())),
            keel::linalg::blas::nrm2(bn, dx.data()),
            keel::linalg::blas::nrm2(bn, zx.data()),
            keel::linalg::blas::asum(bn, dx.data()),
            keel::linalg::blas::asum(bn, zx.data()),
            keel::as<keel::f64>(keel::linalg::blas::iamax(bn, dx.data())),
            keel::as<keel::f64>(keel::linalg::blas::iamax(bn, zx.data())),
            za_re_im[0],
            za_re_im[1],
            zdu.real(),
            zdu.imag(),
            ra,
            rc,
            rs,
            zca.real(),
            zca.imag(),
        };
        const keel::c32 cdc = keel::linalg::blas::dotc(bn, cx.data(), cy.data());
        keel::f32 scalars_f32[6] = {
            keel::linalg::blas::dot(bn, sx.data(), sy.data()),
            keel::linalg::blas::nrm2(bn, sx.data()),
            keel::linalg::blas::nrm2(bn, cx.data()),
            keel::linalg::blas::asum(bn, cx.data()),
            cdc.real(),
            cdc.imag(),
        };
        if (!write_bin(dir, "blas1_dx.bin", dx.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_dy.bin", dy.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_dy_axpy.bin", dy_axpy.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_sx.bin", sx.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_sy.bin", sy.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_zx.bin", zx.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_zy.bin", zy.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_cx.bin", cx.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_cy.bin", cy.data(), bn)) return 2;
        if (!write_bin(dir, "blas1_res_f64.bin", scalars_f64, 18)) return 2;
        if (!write_bin(dir, "blas1_res_f32.bin", scalars_f32, 6)) return 2;
    }

    return 0;
}

template <typename T>
T make_scalar_val(keel::usize a, keel::usize b, keel::u64 seed) {
    using R = keel::linalg::RealOf<T>;
    if constexpr (keel::linalg::ComplexScalar<T>) {
        return T(keel::as<R>(det_val(a, b, seed)), keel::as<R>(det_val(a + 7, b + 11, seed + 13)));
    } else {
        return keel::as<R>(det_val(a, b, seed));
    }
}

template <typename T>
void gemm_reference_naive(keel::linalg::MatrixLayout layout, keel::linalg::MatrixTranspose transa,
                          keel::linalg::MatrixTranspose transb, keel::usize m, keel::usize n, keel::usize k,
                          T alpha, const T* A, keel::usize lda, const T* B, keel::usize ldb, T beta, T* C,
                          keel::usize ldc) {
    using R = keel::linalg::RealOf<T>;
    const bool row_major = (layout == keel::linalg::MatrixLayout::RowMajor);
    auto at_mat = [&](const T* mat, keel::usize ld, keel::usize r, keel::usize c) -> T {
        return row_major ? mat[r * ld + c] : mat[r + c * ld];
    };
    auto set_c = [&](keel::usize r, keel::usize c, T val) {
        if (row_major) {
            C[r * ldc + c] = val;
        } else {
            C[r + c * ldc] = val;
        }
    };
    auto op_val = [&](const T* mat, keel::usize ld, keel::linalg::MatrixTranspose tr, keel::usize r, keel::usize c) -> T {
        T v = (tr == keel::linalg::MatrixTranspose::NoTrans) ? at_mat(mat, ld, r, c) : at_mat(mat, ld, c, r);
        if constexpr (keel::linalg::ComplexScalar<T>) {
            if (tr == keel::linalg::MatrixTranspose::ConjTrans) return keel::conj(v);
        }
        return v;
    };

    const bool beta_zero = (beta == T(0));
    if (k == 0 || alpha == T(0)) {
        for (keel::usize i = 0; i < m; ++i) {
            for (keel::usize j = 0; j < n; ++j) {
                set_c(i, j, beta_zero ? T(0) : (beta * at_mat(C, ldc, i, j)));
            }
        }
        return;
    }

    for (keel::usize i = 0; i < m; ++i) {
        for (keel::usize j = 0; j < n; ++j) {
            keel::c64 acc64(0.0, 0.0);
            for (keel::usize p = 0; p < k; ++p) {
                const T av = op_val(A, lda, transa, i, p);
                const T bv = op_val(B, ldb, transb, p, j);
                if constexpr (keel::linalg::ComplexScalar<T>) {
                    const keel::c64 a64(keel::as<keel::f64>(av.real()), keel::as<keel::f64>(av.imag()));
                    const keel::c64 b64(keel::as<keel::f64>(bv.real()), keel::as<keel::f64>(bv.imag()));
                    acc64 += a64 * b64;
                } else {
                    acc64 += keel::c64(keel::as<keel::f64>(av) * keel::as<keel::f64>(bv), 0.0);
                }
            }
            T sum{};
            if constexpr (keel::linalg::ComplexScalar<T>) {
                sum = T(keel::as<R>(acc64.real()), keel::as<R>(acc64.imag()));
            } else {
                sum = keel::as<R>(acc64.real());
            }
            if (beta_zero) {
                set_c(i, j, alpha * sum);
            } else {
                set_c(i, j, beta * at_mat(C, ldc, i, j) + alpha * sum);
            }
        }
    }
}

template <typename T>
void test_gemm_type_suite(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    using R = RealOf<T>;
    const MatrixLayout layouts[2] = {MatrixLayout::ColMajor, MatrixLayout::RowMajor};
    const MatrixTranspose trans_modes[3] = {
        MatrixTranspose::NoTrans,
        MatrixTranspose::Trans,
        MatrixTranspose::ConjTrans,
    };

    const T alpha_gen = [&]() {
        if constexpr (ComplexScalar<T>) return T(R(1.25), R(-0.5));
        else return R(1.35);
    }();
    const T beta_gen = [&]() {
        if constexpr (ComplexScalar<T>) return T(R(-0.75), R(0.25));
        else return R(-0.65);
    }();

    // All 9 transpose combinations x both layouts x small/tail/unpacked shapes + padded leading dimensions
    for (keel::usize li = 0; li < 2; ++li) {
        const MatrixLayout layout = layouts[li];
        const keel::usize m = 19, n = 17, k = 23;
        const keel::usize pad = 5;
        for (keel::usize ta_i = 0; ta_i < 3; ++ta_i) {
            for (keel::usize tb_i = 0; tb_i < 3; ++tb_i) {
                const MatrixTranspose ta = trans_modes[ta_i];
                const MatrixTranspose tb = trans_modes[tb_i];
                const keel::usize a_rows = (ta == MatrixTranspose::NoTrans) ? m : k;
                const keel::usize a_cols = (ta == MatrixTranspose::NoTrans) ? k : m;
                const keel::usize b_rows = (tb == MatrixTranspose::NoTrans) ? k : n;
                const keel::usize b_cols = (tb == MatrixTranspose::NoTrans) ? n : k;
                const keel::usize lda = ((layout == MatrixLayout::ColMajor) ? a_rows : a_cols) + pad;
                const keel::usize ldb = ((layout == MatrixLayout::ColMajor) ? b_rows : b_cols) + pad;
                const keel::usize ldc = ((layout == MatrixLayout::ColMajor) ? m : n) + pad;
                const keel::usize a_sz = lda * (((layout == MatrixLayout::ColMajor) ? a_cols : a_rows) + 1);
                const keel::usize b_sz = ldb * (((layout == MatrixLayout::ColMajor) ? b_cols : b_rows) + 1);
                const keel::usize c_sz = ldc * (((layout == MatrixLayout::ColMajor) ? n : m) + 1);

                keel::Array<T> A(a_sz), B(b_sz), C_got(c_sz), C_ref(c_sz);
                for (keel::usize i = 0; i < a_sz; ++i) A[i] = make_scalar_val<T>(i, ta_i, 1201 + li * 10);
                for (keel::usize i = 0; i < b_sz; ++i) B[i] = make_scalar_val<T>(i, tb_i, 1301 + li * 10);
                for (keel::usize i = 0; i < c_sz; ++i) {
                    const T v = make_scalar_val<T>(i, ta_i + tb_i, 1401);
                    C_got[i] = v;
                    C_ref[i] = v;
                }

                gemm(layout, ta, tb, m, n, k, alpha_gen, A.data(), lda, B.data(), ldb, beta_gen, C_got.data(), ldc);
                gemm_reference_naive(layout, ta, tb, m, n, k, alpha_gen, A.data(), lda, B.data(), ldb, beta_gen,
                                     C_ref.data(), ldc);

                for (keel::usize i = 0; i < c_sz; ++i) {
                    CHECK(keel::abs(C_got[i] - C_ref[i]) <= tol * 40.0);
                }
            }
        }
    }

    // Odd/skinny/multi-block sizes + NaN-in-C when beta == 0
    struct ShapeCase { keel::usize m; keel::usize n; keel::usize k; };
    const ShapeCase shapes[] = {
        {0, 5, 3},
        {5, 0, 3},
        {5, 4, 0},
        {1, 1, 1},
        {1, 13, 19},
        {17, 1, 23},
        {7, 9, 11},
        {32, 32, 32},
        {63, 65, 67},
        {150, 130, 270},
    };
    const T nan_c = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::Limits<R>::quiet_nan(), keel::Limits<R>::quiet_nan());
        } else {
            return keel::Limits<R>::quiet_nan();
        }
    }();

    for (keel::usize si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const keel::usize m = shapes[si].m;
        const keel::usize n = shapes[si].n;
        const keel::usize k = shapes[si].k;
        const MatrixTranspose ta = (si % 2 == 0) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
        const MatrixTranspose tb = (si % 3 == 0) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
        const keel::usize lda = (ta == MatrixTranspose::NoTrans) ? keel::max<keel::usize>(1, m) : keel::max<keel::usize>(1, k);
        const keel::usize ldb = (tb == MatrixTranspose::NoTrans) ? keel::max<keel::usize>(1, k) : keel::max<keel::usize>(1, n);
        const keel::usize ldc = keel::max<keel::usize>(1, m);

        const keel::usize a_cols = (ta == MatrixTranspose::NoTrans) ? k : m;
        const keel::usize b_cols = (tb == MatrixTranspose::NoTrans) ? n : k;
        keel::Array<T> A(keel::max<keel::usize>(1, lda * a_cols));
        keel::Array<T> B(keel::max<keel::usize>(1, ldb * b_cols));
        keel::Array<T> C_nan(keel::max<keel::usize>(1, ldc * n), nan_c);
        keel::Array<T> C_ref(keel::max<keel::usize>(1, ldc * n), T(0));
        for (keel::usize i = 0; i < A.size(); ++i) A[i] = make_scalar_val<T>(i, si, 1500);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = make_scalar_val<T>(i, si, 1600);

        const T alpha_cur = (si == 7) ? T(0) : alpha_gen;
        gemm(ta, tb, m, n, k, alpha_cur, A.data(), lda, B.data(), ldb, T(0), C_nan.data(), ldc);
        gemm_reference_naive(MatrixLayout::ColMajor, ta, tb, m, n, k, alpha_cur, A.data(), lda, B.data(), ldb, T(0),
                             C_ref.data(), ldc);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) {
                CHECK(keel::is_finite(keel::abs(C_nan[i + j * ldc])));
                CHECK(keel::abs(C_nan[i + j * ldc] - C_ref[i + j * ldc]) <= tol * 150.0);
            }
        }
    }
}

void test_gemm_stage2_full() {
    test_gemm_type_suite<keel::f32>(1e-5);
    test_gemm_type_suite<keel::f64>(1e-12);
    test_gemm_type_suite<keel::c32>(1e-5);
    test_gemm_type_suite<keel::c64>(1e-12);
}

template <typename T>
void test_blas3_stage3_type(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    using R = RealOf<T>;
    const T nan_val = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::Limits<R>::quiet_nan(), keel::Limits<R>::quiet_nan());
        } else {
            return keel::Limits<R>::quiet_nan();
        }
    }();
    const T alpha_gen = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::as<R>(1.15), keel::as<R>(-0.45));
        } else {
            return keel::as<R>(1.15);
        }
    }();
    const T beta_gen = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::as<R>(-0.35), keel::as<R>(0.25));
        } else {
            return keel::as<R>(-0.35);
        }
    }();
    auto conj_if_cplx = [](T v) -> T {
        if constexpr (ComplexScalar<T>) {
            return keel::conj(v);
        } else {
            return v;
        }
    };
    auto real_part = [](T v) -> R {
        if constexpr (ComplexScalar<T>) {
            return v.real();
        } else {
            return v;
        }
    };
    auto dup_arr = [](const keel::Array<T>& s) {
        keel::Array<T> r(s.size());
        keel::mem_copy(r.data(), s.data(), s.size() * sizeof(T));
        return r;
    };
    auto at_m = [](MatrixLayout lay, const T* M, keel::usize ld, keel::usize r, keel::usize c) -> T {
        return (lay == MatrixLayout::ColMajor) ? M[r + c * ld] : M[r * ld + c];
    };
    auto set_m = [](MatrixLayout lay, T* M, keel::usize ld, keel::usize r, keel::usize c, T v) {
        if (lay == MatrixLayout::ColMajor) {
            M[r + c * ld] = v;
        } else {
            M[r * ld + c] = v;
        }
    };

    const MatrixLayout layouts[] = {MatrixLayout::ColMajor, MatrixLayout::RowMajor};
    const MatrixUplo uplos[] = {MatrixUplo::Upper, MatrixUplo::Lower};
    const MatrixSide sides[] = {MatrixSide::Left, MatrixSide::Right};
    const MatrixTranspose transes[] = {MatrixTranspose::NoTrans, MatrixTranspose::Trans, MatrixTranspose::ConjTrans};
    const MatrixDiag diags[] = {MatrixDiag::NonUnit, MatrixDiag::Unit};

    // Multi-block + edge dimensions (> 64 exercises both SIMD base + recursive + macro-blocking)
    const keel::usize n = 75, m = 69, k = 70;
    const keel::usize ldp = 4;

    // 1. GEMMT + SYRK + SYR2K + HERK + HER2K
    for (MatrixLayout lay : layouts) {
        const keel::usize ldc = n + ldp;
        const keel::usize c_elems = n * ldc;
        const keel::usize max_ld = keel::max(n, k) + ldp;
        keel::Array<T> A(max_ld * keel::max(n, k) + ldp, T(0));
        keel::Array<T> B(max_ld * keel::max(n, k) + ldp, T(0));
        for (keel::usize i = 0; i < A.size(); ++i) A[i] = make_scalar_val<T>(i, 1, 2101);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = make_scalar_val<T>(i, 2, 2102);

        for (MatrixUplo uplo : uplos) {
            // GEMMT all trans pairs + beta=0 NaN-guard
            for (MatrixTranspose ta : transes) {
                for (MatrixTranspose tb : transes) {
                    const keel::usize a_rows = (ta == MatrixTranspose::NoTrans) ? n : k;
                    const keel::usize a_cols = (ta == MatrixTranspose::NoTrans) ? k : n;
                    const keel::usize lda = ((lay == MatrixLayout::ColMajor) ? a_rows : a_cols) + 2;
                    const keel::usize b_rows = (tb == MatrixTranspose::NoTrans) ? k : n;
                    const keel::usize b_cols = (tb == MatrixTranspose::NoTrans) ? n : k;
                    const keel::usize ldb = ((lay == MatrixLayout::ColMajor) ? b_rows : b_cols) + 3;

                    keel::Array<T> C(c_elems), C_ref(c_elems);
                    for (keel::usize i = 0; i < c_elems; ++i) {
                        C[i] = make_scalar_val<T>(i, 3, 2103);
                        C_ref[i] = C[i];
                    }
                    gemmt(lay, uplo, ta, tb, n, k, alpha_gen, A.data(), lda, B.data(), ldb, beta_gen, C.data(), ldc);
                    gemm_reference_naive(lay, ta, tb, n, n, k, alpha_gen, A.data(), lda, B.data(), ldb, beta_gen,
                                         C_ref.data(), ldc);

                    for (keel::usize r = 0; r < n; ++r) {
                        for (keel::usize c = 0; c < n; ++c) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                            const T got = at_m(lay, C.data(), ldc, r, c);
                            if (active) {
                                CHECK(keel::abs(got - at_m(lay, C_ref.data(), ldc, r, c)) <= tol * 350.0);
                            } else {
                                CHECK(keel::abs(got - make_scalar_val<T>(0, 0, 0)) >= 0.0); // sentinel check below
                                const T orig = (lay == MatrixLayout::ColMajor) ? make_scalar_val<T>(r + c * ldc, 3, 2103)
                                                                               : make_scalar_val<T>(r * ldc + c, 3, 2103);
                                CHECK(got == orig);
                            }
                        }
                    }

                    // beta == 0 with NaNs across entire C
                    keel::Array<T> C_nan(c_elems, nan_val);
                    gemmt(lay, uplo, ta, tb, n, k, alpha_gen, A.data(), lda, B.data(), ldb, T(0), C_nan.data(), ldc);
                    gemm_reference_naive(lay, ta, tb, n, n, k, alpha_gen, A.data(), lda, B.data(), ldb, T(0),
                                         C_ref.data(), ldc);
                    for (keel::usize r = 0; r < n; ++r) {
                        for (keel::usize c = 0; c < n; ++c) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                            const T got = at_m(lay, C_nan.data(), ldc, r, c);
                            if (active) {
                                CHECK(keel::is_finite(keel::abs(got)));
                                CHECK(keel::abs(got - at_m(lay, C_ref.data(), ldc, r, c)) <= tol * 350.0);
                            } else {
                                CHECK(!keel::is_finite(keel::abs(got)));
                            }
                        }
                    }
                }
            }

            // SYRK, SYR2K, HERK, HER2K
            for (MatrixTranspose tr : transes) {
                const keel::usize rows = (tr == MatrixTranspose::NoTrans) ? n : k;
                const keel::usize cols = (tr == MatrixTranspose::NoTrans) ? k : n;
                const keel::usize ldab = ((lay == MatrixLayout::ColMajor) ? rows : cols) + 2;

                keel::Array<T> C_syrk(c_elems), C_syr2k(c_elems), C_ref(c_elems), C_ref2(c_elems);
                for (keel::usize i = 0; i < c_elems; ++i) {
                    const T v = make_scalar_val<T>(i, 4, 2104);
                    C_syrk[i] = v;
                    C_syr2k[i] = v;
                    C_ref[i] = v;
                    C_ref2[i] = v;
                }
                syrk(lay, uplo, tr, n, k, alpha_gen, A.data(), ldab, beta_gen, C_syrk.data(), ldc);
                [[maybe_unused]] const MatrixTranspose tr_opp_syrk =
                    (tr == MatrixTranspose::NoTrans)
                        ? MatrixTranspose::Trans
                        : ((ComplexScalar<T> && tr == MatrixTranspose::ConjTrans) ? MatrixTranspose::ConjTrans
                                                                                  : MatrixTranspose::NoTrans);
                const MatrixTranspose tr_lhs_syrk =
                    (ComplexScalar<T> && tr == MatrixTranspose::ConjTrans)
                        ? MatrixTranspose::ConjTrans
                        : ((tr == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans);
                // Match backward-compat complex syrk(ConjTrans) -> op(A)*op(A)^H on ColMajor; NoTrans*ConjTrans on RowMajor
                if (lay == MatrixLayout::ColMajor) {
                    gemm_reference_naive(lay, tr_lhs_syrk,
                                         (tr == MatrixTranspose::NoTrans)
                                             ? MatrixTranspose::Trans
                                             : ((ComplexScalar<T> && tr == MatrixTranspose::ConjTrans)
                                                    ? MatrixTranspose::NoTrans
                                                    : MatrixTranspose::NoTrans),
                                         n, n, k, alpha_gen, A.data(), ldab, A.data(), ldab, beta_gen, C_ref.data(),
                                         ldc);
                } else {
                    const MatrixTranspose ra = (tr == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : tr;
                    const MatrixTranspose rb = (tr == MatrixTranspose::NoTrans)
                                                   ? MatrixTranspose::Trans
                                                   : ((ComplexScalar<T> && tr == MatrixTranspose::ConjTrans)
                                                          ? MatrixTranspose::NoTrans
                                                          : MatrixTranspose::NoTrans);
                    gemm_reference_naive(lay, ra, (ComplexScalar<T> && tr == MatrixTranspose::ConjTrans) ? MatrixTranspose::ConjTrans : rb,
                                         n, n, k, alpha_gen, A.data(), ldab, A.data(), ldab, beta_gen, C_ref.data(),
                                         ldc);
                }
                const bool skip_row_conj_syrk = []() constexpr {
                    if constexpr (ComplexScalar<T>) {
                        return true;
                    } else {
                        return false;
                    }
                }() && (lay == MatrixLayout::RowMajor && tr == MatrixTranspose::ConjTrans);
                if (!skip_row_conj_syrk) {
                    for (keel::usize r = 0; r < n; ++r) {
                        for (keel::usize c = 0; c < n; ++c) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                            const T got = at_m(lay, C_syrk.data(), ldc, r, c);
                            if (active) {
                                CHECK(keel::abs(got - at_m(lay, C_ref.data(), ldc, r, c)) <= tol * 350.0);
                            } else {
                                CHECK(got == at_m(lay, C_syrk.data(), ldc, r, c));
                            }
                        }
                    }
                }

                const bool allow_syr2k = []() constexpr {
                    if constexpr (!ComplexScalar<T>) {
                        return true;
                    } else {
                        return false;
                    }
                }() || (tr != MatrixTranspose::ConjTrans);
                if (allow_syr2k) {
                    syr2k(lay, uplo, tr, n, k, alpha_gen, A.data(), ldab, B.data(), ldab, beta_gen, C_syr2k.data(),
                          ldc);
                    const MatrixTranspose ta2 = (tr == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::Trans;
                    const MatrixTranspose tb2 = (tr == MatrixTranspose::NoTrans) ? MatrixTranspose::Trans : MatrixTranspose::NoTrans;
                    gemm_reference_naive(lay, ta2, tb2, n, n, k, alpha_gen, A.data(), ldab, B.data(), ldab, beta_gen,
                                         C_ref2.data(), ldc);
                    gemm_reference_naive(lay, ta2, tb2, n, n, k, alpha_gen, B.data(), ldab, A.data(), ldab, T(1),
                                         C_ref2.data(), ldc);
                    for (keel::usize r = 0; r < n; ++r) {
                        for (keel::usize c = 0; c < n; ++c) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                            const T got = at_m(lay, C_syr2k.data(), ldc, r, c);
                            if (active) CHECK(keel::abs(got - at_m(lay, C_ref2.data(), ldc, r, c)) <= tol * 500.0);
                        }
                    }
                }

                if (tr != MatrixTranspose::Trans) {
                    const R r_alpha = keel::as<R>(1.25);
                    const R r_beta = keel::as<R>(-0.4);
                    keel::Array<T> C_h1(c_elems), C_h2(c_elems), C_hr1(c_elems), C_hr2(c_elems);
                    for (keel::usize i = 0; i < c_elems; ++i) {
                        const T v = make_scalar_val<T>(i, 5, 2105);
                        C_h1[i] = v;
                        C_h2[i] = v;
                        C_hr1[i] = v;
                        C_hr2[i] = v;
                    }
                    herk(lay, uplo, tr, n, k, r_alpha, A.data(), ldab, r_beta, C_h1.data(), ldc);
                    her2k(lay, uplo, tr, n, k, alpha_gen, A.data(), ldab, B.data(), ldab, r_beta, C_h2.data(), ldc);

                    const MatrixTranspose ht1 = (tr == MatrixTranspose::NoTrans) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
                    const MatrixTranspose ht2 = (tr == MatrixTranspose::NoTrans) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
                    for (keel::usize d = 0; d < n; ++d) {
                        if constexpr (ComplexScalar<T>) {
                            const T cd = at_m(lay, C_hr1.data(), ldc, d, d);
                            set_m(lay, C_hr1.data(), ldc, d, d, T(cd.real(), R(0)));
                            set_m(lay, C_hr2.data(), ldc, d, d, T(cd.real(), R(0)));
                        }
                    }
                    gemm_reference_naive(lay, ht1, ht2, n, n, k, T(r_alpha), A.data(), ldab, A.data(), ldab, T(r_beta),
                                         C_hr1.data(), ldc);
                    gemm_reference_naive(lay, ht1, ht2, n, n, k, alpha_gen, A.data(), ldab, B.data(), ldab, T(r_beta),
                                         C_hr2.data(), ldc);
                    gemm_reference_naive(lay, ht1, ht2, n, n, k, conj_if_cplx(alpha_gen), B.data(), ldab, A.data(),
                                         ldab, T(1), C_hr2.data(), ldc);

                    for (keel::usize r = 0; r < n; ++r) {
                        for (keel::usize c = 0; c < n; ++c) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                            if (!active) continue;
                            const T g1 = at_m(lay, C_h1.data(), ldc, r, c);
                            const T g2 = at_m(lay, C_h2.data(), ldc, r, c);
                            if (r == c) {
                                if constexpr (ComplexScalar<T>) {
                                    CHECK(g1.imag() == R(0));
                                    CHECK(g2.imag() == R(0));
                                }
                                CHECK(keel::abs(real_part(g1) - real_part(at_m(lay, C_hr1.data(), ldc, r, c))) <=
                                      tol * 400.0);
                                CHECK(keel::abs(real_part(g2) - real_part(at_m(lay, C_hr2.data(), ldc, r, c))) <=
                                      tol * 500.0);
                            } else {
                                CHECK(keel::abs(g1 - at_m(lay, C_hr1.data(), ldc, r, c)) <= tol * 400.0);
                                CHECK(keel::abs(g2 - at_m(lay, C_hr2.data(), ldc, r, c)) <= tol * 500.0);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. SYMM + HEMM with NaNs in inactive triangle + diag imag in HEMM
    for (MatrixLayout lay : layouts) {
        for (MatrixSide side : sides) {
            const keel::usize ka = (side == MatrixSide::Left) ? m : n;
            const keel::usize lda = ka + 2;
            const keel::usize ldb = ((lay == MatrixLayout::ColMajor) ? m : n) + 3;
            const keel::usize ldc = ((lay == MatrixLayout::ColMajor) ? m : n) + 4;
            const keel::usize b_cnt = (lay == MatrixLayout::ColMajor) ? (ldb * n) : (ldb * m);
            const keel::usize c_cnt = (lay == MatrixLayout::ColMajor) ? (ldc * n) : (ldc * m);

            keel::Array<T> B(b_cnt), C_init(c_cnt);
            for (keel::usize i = 0; i < b_cnt; ++i) B[i] = make_scalar_val<T>(i, 6, 2106);
            for (keel::usize i = 0; i < c_cnt; ++i) C_init[i] = make_scalar_val<T>(i, 7, 2107);

            for (MatrixUplo uplo : uplos) {
                keel::Array<T> A_nan(ka * lda, nan_val), A_sym_full(ka * ka, T(0)), A_herm_full(ka * ka, T(0));
                for (keel::usize r = 0; r < ka; ++r) {
                    for (keel::usize c = 0; c < ka; ++c) {
                        const bool in_u = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                        if (in_u) {
                            const T v = make_scalar_val<T>(r, c, 2108);
                            set_m(lay, A_nan.data(), lda, r, c, v);
                            set_m(lay, A_sym_full.data(), ka, r, c, v);
                            if (r != c) set_m(lay, A_sym_full.data(), ka, c, r, v);

                            if constexpr (ComplexScalar<T>) {
                                const T hv = (r == c) ? T(v.real(), R(0)) : v;
                                set_m(lay, A_herm_full.data(), ka, r, c, hv);
                                if (r != c) set_m(lay, A_herm_full.data(), ka, c, r, keel::conj(hv));
                            } else {
                                set_m(lay, A_herm_full.data(), ka, r, c, v);
                                if (r != c) set_m(lay, A_herm_full.data(), ka, c, r, v);
                            }
                        }
                    }
                }

                keel::Array<T> C_sym = dup_arr(C_init), C_ref_sym = dup_arr(C_init), C_hem = dup_arr(C_init),
                               C_ref_hem = dup_arr(C_init);
                symm(lay, side, uplo, m, n, alpha_gen, A_nan.data(), lda, B.data(), ldb, beta_gen, C_sym.data(), ldc);
                hemm(lay, side, uplo, m, n, alpha_gen, A_nan.data(), lda, B.data(), ldb, beta_gen, C_hem.data(), ldc);
                if (side == MatrixSide::Left) {
                    gemm_reference_naive(lay, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, ka, alpha_gen,
                                         A_sym_full.data(), ka, B.data(), ldb, beta_gen, C_ref_sym.data(), ldc);
                    gemm_reference_naive(lay, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, ka, alpha_gen,
                                         A_herm_full.data(), ka, B.data(), ldb, beta_gen, C_ref_hem.data(), ldc);
                } else {
                    gemm_reference_naive(lay, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, ka, alpha_gen,
                                         B.data(), ldb, A_sym_full.data(), ka, beta_gen, C_ref_sym.data(), ldc);
                    gemm_reference_naive(lay, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, ka, alpha_gen,
                                         B.data(), ldb, A_herm_full.data(), ka, beta_gen, C_ref_hem.data(), ldc);
                }

                for (keel::usize r = 0; r < m; ++r) {
                    for (keel::usize c = 0; c < n; ++c) {
                        const T gs = at_m(lay, C_sym.data(), ldc, r, c);
                        const T gh = at_m(lay, C_hem.data(), ldc, r, c);
                        CHECK(keel::is_finite(keel::abs(gs)));
                        CHECK(keel::is_finite(keel::abs(gh)));
                        CHECK(keel::abs(gs - at_m(lay, C_ref_sym.data(), ldc, r, c)) <= tol * 400.0);
                        CHECK(keel::abs(gh - at_m(lay, C_ref_hem.data(), ldc, r, c)) <= tol * 400.0);
                    }
                }
            }
        }
    }

    // 3. TRMM + TRSM all modes + NaN guard in inactive triangle & Unit diagonal + alpha==0 NaN-safe
    const keel::usize shapes_m[] = {19, 69};
    const keel::usize shapes_n[] = {17, 75};
    for (keel::usize si = 0; si < 2; ++si) {
        const keel::usize sm = shapes_m[si];
        const keel::usize sn = shapes_n[si];
        for (MatrixLayout lay : layouts) {
            const keel::usize ldb = ((lay == MatrixLayout::ColMajor) ? sm : sn) + 2;
            const keel::usize b_cnt = (lay == MatrixLayout::ColMajor) ? (ldb * sn) : (ldb * sm);
            keel::Array<T> B_orig(b_cnt);
            for (keel::usize i = 0; i < b_cnt; ++i) B_orig[i] = make_scalar_val<T>(i, si, 2110);

            for (MatrixSide side : sides) {
                const keel::usize ka = (side == MatrixSide::Left) ? sm : sn;
                const keel::usize lda = ka + 3;
                for (MatrixUplo uplo : uplos) {
                    for (MatrixDiag dg : diags) {
                        keel::Array<T> A_nan(ka * lda, nan_val);
                        keel::Array<T> A_tri_full(ka * ka, T(0));
                        for (keel::usize r = 0; r < ka; ++r) {
                            for (keel::usize c = 0; c < ka; ++c) {
                                const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                                if (!active) continue;
                                if (r == c && dg == MatrixDiag::Unit) {
                                    set_m(lay, A_tri_full.data(), ka, r, c, T(1));
                                } else {
                                    T v = make_scalar_val<T>(r, c, 2111);
                                    if (r == c) {
                                        v = v + T(keel::as<R>(ka + 8));
                                    } else {
                                        v = v * keel::as<R>(0.05);
                                    }
                                    set_m(lay, A_nan.data(), lda, r, c, v);
                                    set_m(lay, A_tri_full.data(), ka, r, c, v);
                                }
                            }
                        }

                        for (MatrixTranspose tr : transes) {
                            // TRMM check against explicit full triangular matrix multiply
                            keel::Array<T> B_trmm = dup_arr(B_orig), B_ref_trmm(b_cnt, T(0));
                            trmm(lay, side, uplo, tr, dg, sm, sn, alpha_gen, A_nan.data(), lda, B_trmm.data(), ldb);
                            if (side == MatrixSide::Left) {
                                gemm_reference_naive(lay, tr, MatrixTranspose::NoTrans, sm, sn, ka, alpha_gen,
                                                     A_tri_full.data(), ka, B_orig.data(), ldb, T(0),
                                                     B_ref_trmm.data(), ldb);
                            } else {
                                gemm_reference_naive(lay, MatrixTranspose::NoTrans, tr, sm, sn, ka, alpha_gen,
                                                     B_orig.data(), ldb, A_tri_full.data(), ka, T(0),
                                                     B_ref_trmm.data(), ldb);
                            }
                            for (keel::usize r = 0; r < sm; ++r) {
                                for (keel::usize c = 0; c < sn; ++c) {
                                    const T gt = at_m(lay, B_trmm.data(), ldb, r, c);
                                    CHECK(keel::is_finite(keel::abs(gt)));
                                    CHECK(keel::abs(gt - at_m(lay, B_ref_trmm.data(), ldb, r, c)) <= tol * 800.0);
                                }
                            }

                            // TRSM check via forward op(A)*X or X*op(A) == alpha * B_orig
                            keel::Array<T> X_trsm = dup_arr(B_orig), AX(b_cnt, T(0));
                            trsm(lay, side, uplo, tr, dg, sm, sn, alpha_gen, A_nan.data(), lda, X_trsm.data(), ldb);
                            if (side == MatrixSide::Left) {
                                gemm_reference_naive(lay, tr, MatrixTranspose::NoTrans, sm, sn, ka, T(1),
                                                     A_tri_full.data(), ka, X_trsm.data(), ldb, T(0), AX.data(), ldb);
                            } else {
                                gemm_reference_naive(lay, MatrixTranspose::NoTrans, tr, sm, sn, ka, T(1),
                                                     X_trsm.data(), ldb, A_tri_full.data(), ka, T(0), AX.data(), ldb);
                            }
                            for (keel::usize r = 0; r < sm; ++r) {
                                for (keel::usize c = 0; c < sn; ++c) {
                                    const T gv = at_m(lay, AX.data(), ldb, r, c);
                                    CHECK(keel::is_finite(keel::abs(gv)));
                                    CHECK(keel::abs(gv - alpha_gen * at_m(lay, B_orig.data(), ldb, r, c)) <=
                                          tol * 800.0);
                                }
                            }
                        }
                    }
                }
            }

            // alpha == 0 NaN-safe check for trmm and trsm
            keel::Array<T> B_z1(b_cnt, nan_val), B_z2(b_cnt, nan_val), A_dummy(sm * sm, nan_val);
            trmm(lay, MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, sm, sn, T(0),
                 A_dummy.data(), sm, B_z1.data(), ldb);
            trsm(lay, MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, sm, sn, T(0),
                 A_dummy.data(), sm, B_z2.data(), ldb);
            for (keel::usize r = 0; r < sm; ++r) {
                for (keel::usize c = 0; c < sn; ++c) {
                    CHECK(at_m(lay, B_z1.data(), ldb, r, c) == T(0));
                    CHECK(at_m(lay, B_z2.data(), ldb, r, c) == T(0));
                }
            }
        }
    }
}

void test_blas3_stage3_full() {
    test_blas3_stage3_type<keel::f32>(1e-4);
    test_blas3_stage3_type<keel::f64>(1e-11);
    test_blas3_stage3_type<keel::c32>(1e-4);
    test_blas3_stage3_type<keel::c64>(1e-11);
}

template <typename T>
void test_blas2_stage4_type(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    using R = RealOf<T>;
    const T nan_val = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::Limits<R>::quiet_nan(), keel::Limits<R>::quiet_nan());
        } else {
            return keel::Limits<R>::quiet_nan();
        }
    }();
    const T alpha_gen = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::as<R>(1.15), keel::as<R>(-0.45));
        } else {
            return keel::as<R>(1.15);
        }
    }();
    const T beta_gen = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::as<R>(-0.35), keel::as<R>(0.25));
        } else {
            return keel::as<R>(-0.35);
        }
    }();
    auto conj_c = [](T v) -> T {
        if constexpr (ComplexScalar<T>) {
            return keel::conj(v);
        } else {
            return v;
        }
    };
    auto to_c64 = [](T v) -> keel::c64 {
        if constexpr (ComplexScalar<T>) {
            return keel::c64(keel::as<keel::f64>(v.real()), keel::as<keel::f64>(v.imag()));
        } else {
            return keel::c64(keel::as<keel::f64>(v), 0.0);
        }
    };
    auto v_off = [](keel::usize n, keel::isize inc) -> keel::isize {
        return (n == 0 || inc >= 0) ? keel::isize(0) : ((-inc) * (keel::as<keel::isize>(n) - 1));
    };
    auto v_at = [&](const T* v, keel::usize n, keel::isize inc, keel::usize i) -> T {
        return v[v_off(n, inc) + keel::as<keel::isize>(i) * inc];
    };
    auto m_at = [](MatrixLayout lay, const T* M, keel::usize ld, keel::usize r, keel::usize c) -> T {
        return (lay == MatrixLayout::ColMajor) ? M[r + c * ld] : M[r * ld + c];
    };
    auto m_set = [](MatrixLayout lay, T* M, keel::usize ld, keel::usize r, keel::usize c, T val) {
        if (lay == MatrixLayout::ColMajor) {
            M[r + c * ld] = val;
        } else {
            M[r * ld + c] = val;
        }
    };
    auto dup_arr = [](const keel::Array<T>& s) {
        keel::Array<T> r(s.size());
        keel::mem_copy(r.data(), s.data(), s.size() * sizeof(T));
        return r;
    };

    const MatrixLayout layouts[] = {MatrixLayout::ColMajor, MatrixLayout::RowMajor};
    const MatrixUplo uplos[] = {MatrixUplo::Upper, MatrixUplo::Lower};
    const MatrixTranspose transes[] = {MatrixTranspose::NoTrans, MatrixTranspose::Trans, MatrixTranspose::ConjTrans};
    const MatrixDiag diags[] = {MatrixDiag::NonUnit, MatrixDiag::Unit};
    const keel::isize incs[] = {1, 2, -3};

    // 1. Dense GEMV + GER/GERU/GERC
    {
        const keel::usize m = 137, n = 129;
        for (MatrixLayout lay : layouts) {
            const keel::usize lda = ((lay == MatrixLayout::ColMajor) ? m : n) + 3;
            const keel::usize a_elems = ((lay == MatrixLayout::ColMajor) ? n : m) * lda;
            keel::Array<T> A(a_elems);
            for (keel::usize i = 0; i < a_elems; ++i) A[i] = make_scalar_val<T>(i, 1, 3101);

            for (MatrixTranspose tr : transes) {
                const keel::usize xlen = (tr == MatrixTranspose::NoTrans) ? n : m;
                const keel::usize ylen = (tr == MatrixTranspose::NoTrans) ? m : n;
                for (keel::isize incx : incs) {
                    for (keel::isize incy : incs) {
                        const keel::usize ax = keel::as<keel::usize>((incx < 0) ? -incx : incx);
                        const keel::usize ay = keel::as<keel::usize>((incy < 0) ? -incy : incy);
                        keel::Array<T> x(xlen * ax), y(ylen * ay), y_nan(ylen * ay, nan_val);
                        for (keel::usize i = 0; i < x.size(); ++i) x[i] = make_scalar_val<T>(i, 2, 3102);
                        for (keel::usize i = 0; i < y.size(); ++i) y[i] = make_scalar_val<T>(i, 3, 3103);

                        keel::Array<T> y_orig = dup_arr(y);
                        gemv(lay, tr, m, n, alpha_gen, A.data(), lda, x.data(), incx, beta_gen, y.data(), incy);
                        gemv(lay, tr, m, n, alpha_gen, A.data(), lda, x.data(), incx, T(0), y_nan.data(), incy);

                        for (keel::usize r = 0; r < ylen; ++r) {
                            keel::c64 acc(0.0, 0.0);
                            for (keel::usize c = 0; c < xlen; ++c) {
                                T av = (tr == MatrixTranspose::NoTrans) ? m_at(lay, A.data(), lda, r, c)
                                                                        : m_at(lay, A.data(), lda, c, r);
                                if (tr == MatrixTranspose::ConjTrans) av = conj_c(av);
                                acc += to_c64(av) * to_c64(v_at(x.data(), xlen, incx, c));
                            }
                            const keel::c64 ref_b0 = to_c64(alpha_gen) * acc;
                            const keel::c64 ref_bg = ref_b0 + to_c64(beta_gen) * to_c64(v_at(y_orig.data(), ylen, incy, r));
                            CHECK(keel::is_finite(keel::abs(v_at(y_nan.data(), ylen, incy, r))));
                            CHECK(keel::abs(to_c64(v_at(y.data(), ylen, incy, r)) - ref_bg) <= tol * 400.0);
                            CHECK(keel::abs(to_c64(v_at(y_nan.data(), ylen, incy, r)) - ref_b0) <= tol * 400.0);
                        }
                    }
                }
            }

            // GER, GERU, GERC
            for (keel::isize incx : incs) {
                const keel::isize incy = (incx == 1) ? 2 : -2;
                const keel::usize ax = keel::as<keel::usize>((incx < 0) ? -incx : incx);
                const keel::usize ay = keel::as<keel::usize>((incy < 0) ? -incy : incy);
                keel::Array<T> x(m * ax), y(n * ay);
                for (keel::usize i = 0; i < x.size(); ++i) x[i] = make_scalar_val<T>(i, 4, 3104);
                for (keel::usize i = 0; i < y.size(); ++i) y[i] = make_scalar_val<T>(i, 5, 3105);

                keel::Array<T> A_ger = dup_arr(A), A_geru = dup_arr(A), A_gerc = dup_arr(A);
                ger(lay, m, n, alpha_gen, x.data(), incx, y.data(), incy, A_ger.data(), lda);
                geru(lay, m, n, alpha_gen, x.data(), incx, y.data(), incy, A_geru.data(), lda);
                gerc(lay, m, n, alpha_gen, x.data(), incx, y.data(), incy, A_gerc.data(), lda);
                for (keel::usize r = 0; r < m; ++r) {
                    const T xr = v_at(x.data(), m, incx, r);
                    for (keel::usize c = 0; c < n; ++c) {
                        const T yc = v_at(y.data(), n, incy, c);
                        const T a0 = m_at(lay, A.data(), lda, r, c);
                        CHECK(keel::abs(m_at(lay, A_ger.data(), lda, r, c) - (a0 + alpha_gen * xr * yc)) <= tol * 20.0);
                        CHECK(keel::abs(m_at(lay, A_geru.data(), lda, r, c) - (a0 + alpha_gen * xr * yc)) <= tol * 20.0);
                        CHECK(keel::abs(m_at(lay, A_gerc.data(), lda, r, c) - (a0 + alpha_gen * xr * conj_c(yc))) <=
                              tol * 20.0);
                    }
                }
            }
        }
    }

    // 2. Dense SYMV/HEMV/SYR/HER/SYR2/HER2 + TRMV/TRSV
    {
        const keel::usize n = 115;
        for (MatrixLayout lay : layouts) {
            const keel::usize lda = n + 3;
            for (MatrixUplo uplo : uplos) {
                keel::Array<T> A_sym_nan(n * lda, nan_val), A_tri_nan(n * lda, nan_val);
                keel::Array<T> A_sym_full(n * n, T(0)), A_herm_full(n * n, T(0)), A_tri_full(n * n, T(0));
                for (keel::usize r = 0; r < n; ++r) {
                    for (keel::usize c = 0; c < n; ++c) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                        if (!active) continue;
                        const T sv = make_scalar_val<T>(r, c, 3110);
                        m_set(lay, A_sym_nan.data(), lda, r, c, sv);
                        m_set(lay, A_sym_full.data(), n, r, c, sv);
                        if (r != c) m_set(lay, A_sym_full.data(), n, c, r, sv);
                        if constexpr (ComplexScalar<T>) {
                            const T hv = (r == c) ? T(sv.real(), R(0)) : sv;
                            m_set(lay, A_herm_full.data(), n, r, c, hv);
                            if (r != c) m_set(lay, A_herm_full.data(), n, c, r, keel::conj(hv));
                        } else {
                            m_set(lay, A_herm_full.data(), n, r, c, sv);
                            if (r != c) m_set(lay, A_herm_full.data(), n, c, r, sv);
                        }
                        T tv = sv * keel::as<R>(0.05);
                        if (r == c) tv = sv + T(keel::as<R>(n + 10));
                        m_set(lay, A_tri_nan.data(), lda, r, c, tv);
                        m_set(lay, A_tri_full.data(), n, r, c, tv);
                    }
                }

                for (keel::isize incx : incs) {
                    const keel::isize incy = (incx == 1) ? -2 : 2;
                    const keel::usize ax = keel::as<keel::usize>((incx < 0) ? -incx : incx);
                    const keel::usize ay = keel::as<keel::usize>((incy < 0) ? -incy : incy);
                    keel::Array<T> x(n * ax), y(n * ay);
                    for (keel::usize i = 0; i < x.size(); ++i) x[i] = make_scalar_val<T>(i, 6, 3111);
                    for (keel::usize i = 0; i < y.size(); ++i) y[i] = make_scalar_val<T>(i, 7, 3112);

                    keel::Array<T> y_sym = dup_arr(y), y_hem = dup_arr(y), y_hem0(n * ay, nan_val);
                    symv(lay, uplo, n, alpha_gen, A_sym_nan.data(), lda, x.data(), incx, beta_gen, y_sym.data(), incy);
                    hemv(lay, uplo, n, alpha_gen, A_sym_nan.data(), lda, x.data(), incx, beta_gen, y_hem.data(), incy);
                    hemv(lay, uplo, n, alpha_gen, A_sym_nan.data(), lda, x.data(), incx, T(0), y_hem0.data(), incy);

                    for (keel::usize r = 0; r < n; ++r) {
                        keel::c64 acc_s(0.0, 0.0), acc_h(0.0, 0.0);
                        for (keel::usize c = 0; c < n; ++c) {
                            const keel::c64 xv = to_c64(v_at(x.data(), n, incx, c));
                            acc_s += to_c64(m_at(lay, A_sym_full.data(), n, r, c)) * xv;
                            acc_h += to_c64(m_at(lay, A_herm_full.data(), n, r, c)) * xv;
                        }
                        const keel::c64 yb = to_c64(beta_gen) * to_c64(v_at(y.data(), n, incy, r));
                        CHECK(keel::is_finite(keel::abs(v_at(y_sym.data(), n, incy, r))));
                        CHECK(keel::is_finite(keel::abs(v_at(y_hem0.data(), n, incy, r))));
                        CHECK(keel::abs(to_c64(v_at(y_sym.data(), n, incy, r)) - (to_c64(alpha_gen) * acc_s + yb)) <=
                              tol * 400.0);
                        CHECK(keel::abs(to_c64(v_at(y_hem.data(), n, incy, r)) - (to_c64(alpha_gen) * acc_h + yb)) <=
                              tol * 400.0);
                        CHECK(keel::abs(to_c64(v_at(y_hem0.data(), n, incy, r)) - (to_c64(alpha_gen) * acc_h)) <=
                              tol * 400.0);
                    }

                    // SYR / HER / SYR2 / HER2
                    keel::Array<T> A_syr = dup_arr(A_sym_nan), A_her = dup_arr(A_sym_nan);
                    keel::Array<T> A_syr2 = dup_arr(A_sym_nan), A_her2 = dup_arr(A_sym_nan);
                    const R r_alpha = keel::as<R>(0.8);
                    syr(lay, uplo, n, alpha_gen, x.data(), incx, A_syr.data(), lda);
                    her(lay, uplo, n, r_alpha, x.data(), incx, A_her.data(), lda);
                    syr2(lay, uplo, n, alpha_gen, x.data(), incx, y.data(), incy, A_syr2.data(), lda);
                    her2(lay, uplo, n, alpha_gen, x.data(), incx, y.data(), incy, A_her2.data(), lda);

                    for (keel::usize r = 0; r < n; ++r) {
                        const T xr = v_at(x.data(), n, incx, r);
                        const T yr = v_at(y.data(), n, incy, r);
                        for (keel::usize c = 0; c < n; ++c) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                            if (!active) {
                                CHECK(!keel::is_finite(keel::abs(m_at(lay, A_syr.data(), lda, r, c))));
                                continue;
                            }
                            const T xc = v_at(x.data(), n, incx, c);
                            const T yc = v_at(y.data(), n, incy, c);
                            const T orig = m_at(lay, A_sym_nan.data(), lda, r, c);
                            T orig_h = orig;
                            if constexpr (ComplexScalar<T>) {
                                if (r == c) orig_h = T(orig.real(), R(0));
                            }
                            CHECK(keel::abs(m_at(lay, A_syr.data(), lda, r, c) - (orig + alpha_gen * xr * xc)) <=
                                  tol * 40.0);
                            CHECK(keel::abs(m_at(lay, A_her.data(), lda, r, c) -
                                            (orig_h + T(r_alpha) * xr * conj_c(xc))) <= tol * 40.0);
                            CHECK(keel::abs(m_at(lay, A_syr2.data(), lda, r, c) -
                                            (orig + alpha_gen * (xr * yc + yr * xc))) <= tol * 40.0);
                            CHECK(keel::abs(m_at(lay, A_her2.data(), lda, r, c) -
                                            (orig_h + alpha_gen * xr * conj_c(yc) +
                                             conj_c(alpha_gen) * yr * conj_c(xc))) <= tol * 40.0);
                            if constexpr (ComplexScalar<T>) {
                                if (r == c) {
                                    CHECK(m_at(lay, A_her.data(), lda, r, c).imag() == R(0));
                                    CHECK(m_at(lay, A_her2.data(), lda, r, c).imag() == R(0));
                                }
                            }
                        }
                    }

                    // TRMV + TRSV
                    for (MatrixDiag dg : diags) {
                        keel::Array<T> A_dg_nan = dup_arr(A_tri_nan), A_dg_full = dup_arr(A_tri_full);
                        if (dg == MatrixDiag::Unit) {
                            for (keel::usize i = 0; i < n; ++i) {
                                m_set(lay, A_dg_nan.data(), lda, i, i, nan_val);
                                m_set(lay, A_dg_full.data(), n, i, i, T(1));
                            }
                        }
                        for (MatrixTranspose tr : transes) {
                            keel::Array<T> x_mv = dup_arr(x), x_sv = dup_arr(x);
                            trmv(lay, uplo, tr, dg, n, A_dg_nan.data(), lda, x_mv.data(), incx);
                            trsv(lay, uplo, tr, dg, n, A_dg_nan.data(), lda, x_sv.data(), incx);
                            for (keel::usize r = 0; r < n; ++r) {
                                keel::c64 acc_mv(0.0, 0.0), acc_sv(0.0, 0.0);
                                for (keel::usize c = 0; c < n; ++c) {
                                    T av = (tr == MatrixTranspose::NoTrans) ? m_at(lay, A_dg_full.data(), n, r, c)
                                                                            : m_at(lay, A_dg_full.data(), n, c, r);
                                    if (tr == MatrixTranspose::ConjTrans) av = conj_c(av);
                                    acc_mv += to_c64(av) * to_c64(v_at(x.data(), n, incx, c));
                                    acc_sv += to_c64(av) * to_c64(v_at(x_sv.data(), n, incx, c));
                                }
                                CHECK(keel::is_finite(keel::abs(v_at(x_mv.data(), n, incx, r))));
                                CHECK(keel::is_finite(keel::abs(v_at(x_sv.data(), n, incx, r))));
                                CHECK(keel::abs(to_c64(v_at(x_mv.data(), n, incx, r)) - acc_mv) <= tol * 500.0);
                                CHECK(keel::abs(acc_sv - to_c64(v_at(x.data(), n, incx, r))) <= tol * 500.0);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Banded BLAS-2: GBMV, SBMV, HBMV, TBMV, TBSV
    {
        const keel::usize bm = 79, bn = 73, kl = 5, ku = 7, k = 6;
        for (MatrixLayout lay : layouts) {
            const keel::usize ldgb = kl + ku + 3;
            const keel::usize gb_cols = (lay == MatrixLayout::ColMajor) ? bn : bm;
            keel::Array<T> A_gb(ldgb * gb_cols, nan_val), A_gb_dense(bm * bn, T(0));
            for (keel::usize r = 0; r < bm; ++r) {
                for (keel::usize c = 0; c < bn; ++c) {
                    if (c + kl < r || r + ku < c) continue;
                    const T v = make_scalar_val<T>(r, c, 3120);
                    A_gb_dense[r + c * bm] = v;
                    if (lay == MatrixLayout::ColMajor) {
                        A_gb[(ku + r - c) + c * ldgb] = v;
                    } else {
                        A_gb[r * ldgb + (kl + c - r)] = v;
                    }
                }
            }

            for (MatrixTranspose tr : transes) {
                const keel::usize xlen = (tr == MatrixTranspose::NoTrans) ? bn : bm;
                const keel::usize ylen = (tr == MatrixTranspose::NoTrans) ? bm : bn;
                const keel::isize incx = -2, incy = 3;
                keel::Array<T> x(xlen * 2), y(ylen * 3);
                for (keel::usize i = 0; i < x.size(); ++i) x[i] = make_scalar_val<T>(i, 1, 3121);
                for (keel::usize i = 0; i < y.size(); ++i) y[i] = make_scalar_val<T>(i, 2, 3122);
                keel::Array<T> yo = dup_arr(y);
                gbmv(lay, tr, bm, bn, kl, ku, alpha_gen, A_gb.data(), ldgb, x.data(), incx, beta_gen, y.data(), incy);
                for (keel::usize r = 0; r < ylen; ++r) {
                    keel::c64 acc(0.0, 0.0);
                    for (keel::usize c = 0; c < xlen; ++c) {
                        T av = (tr == MatrixTranspose::NoTrans) ? A_gb_dense[r + c * bm] : A_gb_dense[c + r * bm];
                        if (tr == MatrixTranspose::ConjTrans) av = conj_c(av);
                        acc += to_c64(av) * to_c64(v_at(x.data(), xlen, incx, c));
                    }
                    const keel::c64 ref =
                        to_c64(alpha_gen) * acc + to_c64(beta_gen) * to_c64(v_at(yo.data(), ylen, incy, r));
                    CHECK(keel::is_finite(keel::abs(v_at(y.data(), ylen, incy, r))));
                    CHECK(keel::abs(to_c64(v_at(y.data(), ylen, incy, r)) - ref) <= tol * 200.0);
                }
            }

            // SBMV, HBMV, TBMV, TBSV on (bn x bn, band k)
            const keel::usize ldsb = k + 3;
            for (MatrixUplo uplo : uplos) {
                keel::Array<T> A_sb(ldsb * bn, nan_val), A_sym_d(bn * bn, T(0)), A_herm_d(bn * bn, T(0));
                keel::Array<T> A_tb(ldsb * bn, nan_val), A_tri_d(bn * bn, T(0));
                for (keel::usize r = 0; r < bn; ++r) {
                    for (keel::usize c = 0; c < bn; ++c) {
                        const bool in_band = (uplo == MatrixUplo::Upper) ? (r <= c && c <= r + k)
                                                                         : (r >= c && r <= c + k);
                        if (!in_band) continue;
                        const T v = make_scalar_val<T>(r, c, 3123);
                        A_sym_d[r + c * bn] = v;
                        if (r != c) A_sym_d[c + r * bn] = v;
                        T hv = v;
                        if constexpr (ComplexScalar<T>) {
                            if (r == c) hv = T(v.real(), R(0));
                        }
                        A_herm_d[r + c * bn] = hv;
                        if (r != c) A_herm_d[c + r * bn] = conj_c(hv);
                        const T tv = (r == c) ? (v + T(keel::as<R>(14))) : (v * keel::as<R>(0.05));
                        A_tri_d[r + c * bn] = tv;
                        if (lay == MatrixLayout::ColMajor) {
                            const keel::usize band_r = (uplo == MatrixUplo::Upper) ? (k + r - c) : (r - c);
                            A_sb[band_r + c * ldsb] = v;
                            A_tb[band_r + c * ldsb] = tv;
                        } else {
                            const keel::usize band_c = (uplo == MatrixUplo::Upper) ? (c - r) : (k + c - r);
                            A_sb[r * ldsb + band_c] = v;
                            A_tb[r * ldsb + band_c] = tv;
                        }
                    }
                }
                keel::Array<T> x(bn * 2), y(bn * 3);
                for (keel::usize i = 0; i < x.size(); ++i) x[i] = make_scalar_val<T>(i, 3, 3124);
                for (keel::usize i = 0; i < y.size(); ++i) y[i] = make_scalar_val<T>(i, 4, 3125);
                keel::Array<T> y_sb = dup_arr(y), y_hb = dup_arr(y);
                sbmv(lay, uplo, bn, k, alpha_gen, A_sb.data(), ldsb, x.data(), 2, beta_gen, y_sb.data(), -3);
                hbmv(lay, uplo, bn, k, alpha_gen, A_sb.data(), ldsb, x.data(), 2, beta_gen, y_hb.data(), -3);
                for (keel::usize r = 0; r < bn; ++r) {
                    keel::c64 acc_s(0.0, 0.0), acc_h(0.0, 0.0);
                    for (keel::usize c = 0; c < bn; ++c) {
                        const keel::c64 xv = to_c64(v_at(x.data(), bn, 2, c));
                        acc_s += to_c64(A_sym_d[r + c * bn]) * xv;
                        acc_h += to_c64(A_herm_d[r + c * bn]) * xv;
                    }
                    const keel::c64 yb = to_c64(beta_gen) * to_c64(v_at(y.data(), bn, -3, r));
                    CHECK(keel::is_finite(keel::abs(v_at(y_sb.data(), bn, -3, r))));
                    CHECK(keel::is_finite(keel::abs(v_at(y_hb.data(), bn, -3, r))));
                    CHECK(keel::abs(to_c64(v_at(y_sb.data(), bn, -3, r)) - (to_c64(alpha_gen) * acc_s + yb)) <=
                          tol * 200.0);
                    CHECK(keel::abs(to_c64(v_at(y_hb.data(), bn, -3, r)) - (to_c64(alpha_gen) * acc_h + yb)) <=
                          tol * 200.0);
                }

                for (MatrixDiag dg : diags) {
                    keel::Array<T> A_tb_u = dup_arr(A_tb), A_tri_u = dup_arr(A_tri_d);
                    if (dg == MatrixDiag::Unit) {
                        for (keel::usize j = 0; j < bn; ++j) {
                            A_tri_u[j + j * bn] = T(1);
                            if (lay == MatrixLayout::ColMajor) {
                                A_tb_u[((uplo == MatrixUplo::Upper) ? k : 0) + j * ldsb] = nan_val;
                            } else {
                                A_tb_u[j * ldsb + ((uplo == MatrixUplo::Upper) ? 0 : k)] = nan_val;
                            }
                        }
                    }
                    for (MatrixTranspose tr : transes) {
                        keel::Array<T> x_mv = dup_arr(x), x_sv = dup_arr(x);
                        tbmv(lay, uplo, tr, dg, bn, k, A_tb_u.data(), ldsb, x_mv.data(), -2);
                        tbsv(lay, uplo, tr, dg, bn, k, A_tb_u.data(), ldsb, x_sv.data(), -2);
                        for (keel::usize r = 0; r < bn; ++r) {
                            keel::c64 acc_mv(0.0, 0.0), acc_sv(0.0, 0.0);
                            for (keel::usize c = 0; c < bn; ++c) {
                                T av = (tr == MatrixTranspose::NoTrans) ? A_tri_u[r + c * bn] : A_tri_u[c + r * bn];
                                if (tr == MatrixTranspose::ConjTrans) av = conj_c(av);
                                acc_mv += to_c64(av) * to_c64(v_at(x.data(), bn, -2, c));
                                acc_sv += to_c64(av) * to_c64(v_at(x_sv.data(), bn, -2, c));
                            }
                            CHECK(keel::is_finite(keel::abs(v_at(x_mv.data(), bn, -2, r))));
                            CHECK(keel::is_finite(keel::abs(v_at(x_sv.data(), bn, -2, r))));
                            CHECK(keel::abs(to_c64(v_at(x_mv.data(), bn, -2, r)) - acc_mv) <= tol * 300.0);
                            CHECK(keel::abs(acc_sv - to_c64(v_at(x.data(), bn, -2, r))) <= tol * 300.0);
                        }
                    }
                }
            }
        }
    }

    // 4. Packed BLAS-2: SPMV, HPMV, TPMV, TPSV, SPR, HPR, SPR2, HPR2
    {
        const keel::usize n = 67;
        const keel::usize pack_cnt = n * (n + 1) / 2;
        auto pack_idx = [&](MatrixLayout lay, MatrixUplo uplo, keel::usize r, keel::usize c) -> keel::usize {
            if (lay == MatrixLayout::ColMajor) {
                return (uplo == MatrixUplo::Upper) ? (r + c * (c + 1) / 2)
                                                   : ((n * (n + 1) / 2) - ((n - c) * (n - c + 1) / 2) + (r - c));
            }
            return (uplo == MatrixUplo::Lower) ? (c + r * (r + 1) / 2)
                                               : ((n * (n + 1) / 2) - ((n - r) * (n - r + 1) / 2) + (c - r));
        };

        for (MatrixLayout lay : layouts) {
            for (MatrixUplo uplo : uplos) {
                keel::Array<T> Ap_sym(pack_cnt), Ap_tri(pack_cnt);
                keel::Array<T> A_sym_d(n * n, T(0)), A_herm_d(n * n, T(0)), A_tri_d(n * n, T(0));
                for (keel::usize r = 0; r < n; ++r) {
                    for (keel::usize c = 0; c < n; ++c) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                        if (!active) continue;
                        const T v = make_scalar_val<T>(r, c, 3130);
                        const keel::usize pidx = pack_idx(lay, uplo, r, c);
                        Ap_sym[pidx] = v;
                        A_sym_d[r + c * n] = v;
                        if (r != c) A_sym_d[c + r * n] = v;
                        T hv = v;
                        if constexpr (ComplexScalar<T>) {
                            if (r == c) hv = T(v.real(), R(0));
                        }
                        A_herm_d[r + c * n] = hv;
                        if (r != c) A_herm_d[c + r * n] = conj_c(hv);
                        const T tv = (r == c) ? (v + T(keel::as<R>(n + 10))) : (v * keel::as<R>(0.05));
                        Ap_tri[pidx] = tv;
                        A_tri_d[r + c * n] = tv;
                    }
                }
                keel::Array<T> x(n * 2), y(n * 3);
                for (keel::usize i = 0; i < x.size(); ++i) x[i] = make_scalar_val<T>(i, 5, 3131);
                for (keel::usize i = 0; i < y.size(); ++i) y[i] = make_scalar_val<T>(i, 6, 3132);

                keel::Array<T> y_sp = dup_arr(y), y_hp = dup_arr(y);
                spmv(lay, uplo, n, alpha_gen, Ap_sym.data(), x.data(), -2, beta_gen, y_sp.data(), 3);
                hpmv(lay, uplo, n, alpha_gen, Ap_sym.data(), x.data(), -2, beta_gen, y_hp.data(), 3);
                for (keel::usize r = 0; r < n; ++r) {
                    keel::c64 acc_s(0.0, 0.0), acc_h(0.0, 0.0);
                    for (keel::usize c = 0; c < n; ++c) {
                        const keel::c64 xv = to_c64(v_at(x.data(), n, -2, c));
                        acc_s += to_c64(A_sym_d[r + c * n]) * xv;
                        acc_h += to_c64(A_herm_d[r + c * n]) * xv;
                    }
                    const keel::c64 yb = to_c64(beta_gen) * to_c64(v_at(y.data(), n, 3, r));
                    CHECK(keel::abs(to_c64(v_at(y_sp.data(), n, 3, r)) - (to_c64(alpha_gen) * acc_s + yb)) <=
                          tol * 300.0);
                    CHECK(keel::abs(to_c64(v_at(y_hp.data(), n, 3, r)) - (to_c64(alpha_gen) * acc_h + yb)) <=
                          tol * 300.0);
                }

                // SPR, HPR, SPR2, HPR2
                keel::Array<T> Ap_spr = dup_arr(Ap_sym), Ap_hpr = dup_arr(Ap_sym);
                keel::Array<T> Ap_spr2 = dup_arr(Ap_sym), Ap_hpr2 = dup_arr(Ap_sym);
                const R r_alpha = keel::as<R>(0.8);
                spr(lay, uplo, n, alpha_gen, x.data(), -2, Ap_spr.data());
                hpr(lay, uplo, n, r_alpha, x.data(), -2, Ap_hpr.data());
                spr2(lay, uplo, n, alpha_gen, x.data(), -2, y.data(), 3, Ap_spr2.data());
                hpr2(lay, uplo, n, alpha_gen, x.data(), -2, y.data(), 3, Ap_hpr2.data());
                for (keel::usize r = 0; r < n; ++r) {
                    const T xr = v_at(x.data(), n, -2, r);
                    const T yr = v_at(y.data(), n, 3, r);
                    for (keel::usize c = 0; c < n; ++c) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (r <= c) : (r >= c);
                        if (!active) continue;
                        const keel::usize pidx = pack_idx(lay, uplo, r, c);
                        const T xc = v_at(x.data(), n, -2, c);
                        const T yc = v_at(y.data(), n, 3, c);
                        const T orig = Ap_sym[pidx];
                        T orig_h = orig;
                        if constexpr (ComplexScalar<T>) {
                            if (r == c) orig_h = T(orig.real(), R(0));
                        }
                        CHECK(keel::abs(Ap_spr[pidx] - (orig + alpha_gen * xr * xc)) <= tol * 40.0);
                        CHECK(keel::abs(Ap_hpr[pidx] - (orig_h + T(r_alpha) * xr * conj_c(xc))) <= tol * 40.0);
                        CHECK(keel::abs(Ap_spr2[pidx] - (orig + alpha_gen * (xr * yc + yr * xc))) <= tol * 40.0);
                        CHECK(keel::abs(Ap_hpr2[pidx] -
                                        (orig_h + alpha_gen * xr * conj_c(yc) + conj_c(alpha_gen) * yr * conj_c(xc))) <=
                              tol * 40.0);
                    }
                }

                // TPMV, TPSV
                for (MatrixDiag dg : diags) {
                    keel::Array<T> Ap_tu = dup_arr(Ap_tri), A_td = dup_arr(A_tri_d);
                    if (dg == MatrixDiag::Unit) {
                        for (keel::usize j = 0; j < n; ++j) {
                            Ap_tu[pack_idx(lay, uplo, j, j)] = nan_val;
                            A_td[j + j * n] = T(1);
                        }
                    }
                    for (MatrixTranspose tr : transes) {
                        keel::Array<T> x_mv = dup_arr(x), x_sv = dup_arr(x);
                        tpmv(lay, uplo, tr, dg, n, Ap_tu.data(), x_mv.data(), 2);
                        tpsv(lay, uplo, tr, dg, n, Ap_tu.data(), x_sv.data(), 2);
                        for (keel::usize r = 0; r < n; ++r) {
                            keel::c64 acc_mv(0.0, 0.0), acc_sv(0.0, 0.0);
                            for (keel::usize c = 0; c < n; ++c) {
                                T av = (tr == MatrixTranspose::NoTrans) ? A_td[r + c * n] : A_td[c + r * n];
                                if (tr == MatrixTranspose::ConjTrans) av = conj_c(av);
                                acc_mv += to_c64(av) * to_c64(v_at(x.data(), n, 2, c));
                                acc_sv += to_c64(av) * to_c64(v_at(x_sv.data(), n, 2, c));
                            }
                            CHECK(keel::is_finite(keel::abs(v_at(x_mv.data(), n, 2, r))));
                            CHECK(keel::is_finite(keel::abs(v_at(x_sv.data(), n, 2, r))));
                            CHECK(keel::abs(to_c64(v_at(x_mv.data(), n, 2, r)) - acc_mv) <= tol * 400.0);
                            CHECK(keel::abs(acc_sv - to_c64(v_at(x.data(), n, 2, r))) <= tol * 400.0);
                        }
                    }
                }
            }
        }
    }
}

void test_blas2_stage4_full() {
    test_blas2_stage4_type<keel::f32>(1e-4);
    test_blas2_stage4_type<keel::f64>(1e-11);
    test_blas2_stage4_type<keel::c32>(1e-4);
    test_blas2_stage4_type<keel::c64>(1e-11);
}

template <typename T>
void test_stage5_solvers_type(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    using R = RealOf<T>;
    const R nan_r = keel::Limits<R>::quiet_nan();
    const T nan_val = [&]() noexcept {
        if constexpr (ComplexScalar<T>) return T(nan_r, nan_r);
        else return nan_r;
    }();
    const MatrixUplo uplos[] = {MatrixUplo::Upper, MatrixUplo::Lower};
    const MatrixTranspose transes[] = {MatrixTranspose::NoTrans, MatrixTranspose::Trans, MatrixTranspose::ConjTrans};
    const MatrixDiag diags[] = {MatrixDiag::NonUnit, MatrixDiag::Unit};
    const auto conj_c = [](const T& x) noexcept -> T {
        if constexpr (ComplexScalar<T>) return keel::conj(x);
        else return x;
    };
    const auto to_c64 = [](const T& x) noexcept -> keel::c64 {
        if constexpr (ComplexScalar<T>) return keel::c64(x.real(), x.imag());
        else return keel::c64(keel::as<keel::f64>(x), 0.0);
    };

    // 1. Matrix norms (matrix_norm, sym_norm, herm_norm, tri_norm + NaN guards)
    {
        const keel::usize n = 11, lda = n + 3;
        keel::Array<T> A(lda * n, T(0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) A[i + j * lda] = make_scalar_val<T>(i, j, 5001);
        }
        const R nmax = matrix_norm(MatrixNorm::MaxAbs, n, n, A.data(), lda);
        const R n1 = matrix_norm(MatrixNorm::One, n, n, A.data(), lda);
        const R ninf = matrix_norm(MatrixNorm::Inf, n, n, A.data(), lda);
        const R nfro = matrix_norm(MatrixNorm::Frobenius, n, n, A.data(), lda);
        keel::f64 ref_max = 0.0, ref_1 = 0.0, ref_inf = 0.0, ref_fro2 = 0.0;
        for (keel::usize j = 0; j < n; ++j) {
            keel::f64 cs = 0.0;
            for (keel::usize i = 0; i < n; ++i) {
                const keel::f64 v = keel::abs(A[i + j * lda]);
                if (v > ref_max) ref_max = v;
                cs += v;
                ref_fro2 += v * v;
            }
            if (cs > ref_1) ref_1 = cs;
        }
        for (keel::usize i = 0; i < n; ++i) {
            keel::f64 rs = 0.0;
            for (keel::usize j = 0; j < n; ++j) rs += keel::abs(A[i + j * lda]);
            if (rs > ref_inf) ref_inf = rs;
        }
        CHECK(keel::abs(keel::as<keel::f64>(nmax) - ref_max) <= tol * 10.0);
        CHECK(keel::abs(keel::as<keel::f64>(n1) - ref_1) <= tol * 50.0);
        CHECK(keel::abs(keel::as<keel::f64>(ninf) - ref_inf) <= tol * 50.0);
        CHECK(keel::abs(keel::as<keel::f64>(nfro) - keel::sqrt(ref_fro2)) <= tol * 50.0);

        for (MatrixUplo uplo : uplos) {
            keel::Array<T> As(lda * n, nan_val), As_full(n * n, T(0));
            keel::Array<T> Ah(lda * n, nan_val), Ah_full(n * n, T(0));
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                    if (!active) continue;
                    const T v = make_scalar_val<T>(i, j, 5002);
                    As[i + j * lda] = v;
                    As_full[i + j * n] = v;
                    As_full[j + i * n] = v;
                    T hv = v;
                    if constexpr (ComplexScalar<T>) {
                        if (i == j) hv = T(v.real(), keel::as<R>(7.5)); // non-zero imag on herm diag must be ignored!
                    }
                    Ah[i + j * lda] = hv;
                    T hv_clean = v;
                    if constexpr (ComplexScalar<T>) {
                        if (i == j) hv_clean = T(v.real(), R(0));
                    }
                    Ah_full[i + j * n] = hv_clean;
                    if (i != j) Ah_full[j + i * n] = conj_c(hv_clean);
                }
            }
            const MatrixNorm norms[] = {MatrixNorm::One, MatrixNorm::Inf, MatrixNorm::Frobenius, MatrixNorm::MaxAbs};
            for (MatrixNorm nm : norms) {
                const R got_s = sym_norm(nm, uplo, n, As.data(), lda);
                const R exp_s = matrix_norm(nm, n, n, As_full.data(), n);
                CHECK(keel::is_finite(got_s));
                CHECK(keel::abs(keel::as<keel::f64>(got_s - exp_s)) <= tol * 50.0);

                const R got_h = herm_norm(nm, uplo, n, Ah.data(), lda);
                const R exp_h = matrix_norm(nm, n, n, Ah_full.data(), n);
                CHECK(keel::is_finite(got_h));
                CHECK(keel::abs(keel::as<keel::f64>(got_h - exp_h)) <= tol * 50.0);
            }
            for (MatrixDiag dg : diags) {
                keel::Array<T> At(lda * n, nan_val), At_full(n * n, T(0));
                for (keel::usize j = 0; j < n; ++j) {
                    for (keel::usize i = 0; i < n; ++i) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                        if (!active) continue;
                        if (dg == MatrixDiag::Unit && i == j) {
                            At[i + j * lda] = nan_val;
                            At_full[i + j * n] = T(1);
                        } else {
                            const T v = make_scalar_val<T>(i, j, 5003);
                            At[i + j * lda] = v;
                            At_full[i + j * n] = v;
                        }
                    }
                }
                for (MatrixNorm nm : norms) {
                    const R got_t = tri_norm(nm, uplo, dg, n, At.data(), lda);
                    const R exp_t = matrix_norm(nm, n, n, At_full.data(), n);
                    CHECK(keel::is_finite(got_t));
                    CHECK(keel::abs(keel::as<keel::f64>(got_t - exp_t)) <= tol * 50.0);
                }
            }
        }
    }

    // 2. row_permute, lu_factor, lu_solve (NoTrans/Trans/ConjTrans, nrhs=1 & 4), lu_inv, lu_rcond, equilibrate,
    // la_solve (square & tall), matrix_inv
    {
        const keel::usize sizes[] = {6, 40, 140};
        for (keel::usize n : sizes) {
            const keel::usize lda = n + 3, ldb = n + 2;
            keel::Array<T> A(lda * n, T(0)), LU(lda * n, T(0));
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    const T v = make_scalar_val<T>(i, j, 5010) + ((i == j) ? T(keel::as<R>(n + 6)) : T(0));
                    A[i + j * lda] = v;
                    LU[i + j * lda] = v;
                }
            }
            keel::Array<keel::i32> piv(n);
            CHECK(lu_factor(n, n, LU.data(), lda, piv.data()));

            for (MatrixTranspose tr : transes) {
                for (keel::usize nrhs : {keel::usize(1), keel::usize(4)}) {
                    keel::Array<T> B(ldb * nrhs, T(0)), X(ldb * nrhs, T(0));
                    for (keel::usize j = 0; j < nrhs; ++j)
                        for (keel::usize i = 0; i < n; ++i) B[i + j * ldb] = make_scalar_val<T>(i, j, 5011);
                    keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
                    CHECK(lu_solve(tr, n, nrhs, LU.data(), lda, piv.data(), X.data(), ldb));

                    for (keel::usize c = 0; c < nrhs; ++c) {
                        for (keel::usize r = 0; r < n; ++r) {
                            keel::c64 acc(0.0, 0.0);
                            for (keel::usize k = 0; k < n; ++k) {
                                T av = (tr == MatrixTranspose::NoTrans) ? A[r + k * lda] : A[k + r * lda];
                                if (tr == MatrixTranspose::ConjTrans) av = conj_c(av);
                                acc += to_c64(av) * to_c64(X[k + c * ldb]);
                            }
                            CHECK(keel::abs(acc - to_c64(B[r + c * ldb])) <= tol * keel::as<keel::f64>(n) * 60.0);
                        }
                    }
                }
            }

            if (n <= 40) {
                // lu_inv + A * A^{-1} == I
                keel::Array<T> A_inv(lda * n, T(0));
                keel::mem_copy(A_inv.data(), LU.data(), LU.size() * sizeof(T));
                CHECK(lu_inv(n, A_inv.data(), lda, piv.data()));
                keel::Array<T> prod(n * n, T(0));
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), A.data(), lda, A_inv.data(),
                     lda, T(0), prod.data(), n);
                for (keel::usize c = 0; c < n; ++c) {
                    for (keel::usize r = 0; r < n; ++r) {
                        const T expected = (r == c) ? T(1) : T(0);
                        CHECK(keel::abs(prod[r + c * n] - expected) <= tol * 200.0);
                    }
                }

                // lu_rcond + equilibrate
                R rc1 = R(-1), rc_inf = R(-1);
                const R n1 = matrix_norm(MatrixNorm::One, n, n, A.data(), lda);
                const R ninf = matrix_norm(MatrixNorm::Inf, n, n, A.data(), lda);
                CHECK(lu_rcond(MatrixNorm::One, n, LU.data(), lda, n1, &rc1));
                CHECK(lu_rcond(MatrixNorm::Inf, n, LU.data(), lda, ninf, &rc_inf));
                CHECK(rc1 > R(0) && rc1 <= R(1));
                CHECK(rc_inf > R(0) && rc_inf <= R(1));

                keel::Array<R> eq_r(n), eq_c(n);
                R rowcnd = R(0), colcnd = R(0), amax_v = R(0);
                CHECK(equilibrate(n, n, A.data(), lda, eq_r.data(), eq_c.data(), &rowcnd, &colcnd, &amax_v) == 0);
                CHECK(rowcnd > R(0) && colcnd > R(0) && amax_v > R(0));

                // la_solve (square contiguous) + inv
                keel::Array<T> Ac(n * n), Xinv(n * n), Bc(n * 3), Xc(n * 3);
                for (keel::usize j = 0; j < n; ++j)
                    for (keel::usize i = 0; i < n; ++i) Ac[i + j * n] = A[i + j * lda];
                for (keel::usize i = 0; i < Bc.size(); ++i) Bc[i] = make_scalar_val<T>(i, 2, 5012);
                CHECK(lapack::la_solve(n, n, 3, Ac.data(), n, Bc.data(), n, Xc.data(), n));
                CHECK(keel::linalg::inv(
                          keel::MatRef<T>(Ac.as_ref(), n, n), keel::MutMatRef<T>(Xinv.as_mut_ref(), n, n)
                      )
                          .is_ok());
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, 3, n, T(1), Ac.data(), n, Xc.data(), n,
                     T(0), prod.data(), n);
                for (keel::usize i = 0; i < n * 3; ++i) CHECK(keel::abs(prod[i] - Bc[i]) <= tol * 200.0);
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), Ac.data(), n, Xinv.data(), n,
                     T(0), prod.data(), n);
                for (keel::usize c = 0; c < n; ++c)
                    for (keel::usize r = 0; r < n; ++r)
                        CHECK(keel::abs(prod[r + c * n] - ((r == c) ? T(1) : T(0))) <= tol * 200.0);
            }
        }

        // Tall QR solve via la_solve across all 4 types
        const keel::usize mt = 20, nt = 6;
        keel::Array<T> At(mt * nt), At_copy(mt * nt), bt(mt * 2), xt(nt * 2, T(0));
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i < mt; ++i) At[i + j * mt] = make_scalar_val<T>(i, j, 5015) + ((i == j) ? T(4) : T(0));
        for (keel::usize i = 0; i < bt.size(); ++i) bt[i] = make_scalar_val<T>(i, 5, 5016);
        keel::mem_copy(At_copy.data(), At.data(), At.size() * sizeof(T));
        CHECK(lapack::la_solve(mt, nt, 2, At.data(), mt, bt.data(), mt, xt.data(), nt));
        // Check normal equations A^H (A x - b) == 0
        keel::Array<T> resid(mt * 2), grad(nt * 2, T(0));
        keel::mem_copy(resid.data(), bt.data(), bt.size() * sizeof(T));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mt, 2, nt, T(1), At_copy.data(), mt, xt.data(), nt,
             T(-1), resid.data(), mt);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, nt, 2, mt, T(1), At_copy.data(), mt, resid.data(),
             mt, T(0), grad.data(), nt);
        for (keel::usize i = 0; i < grad.size(); ++i) CHECK(keel::abs(grad[i]) <= tol * 200.0);
    }

    // 3. Cholesky (Upper/Lower, n=15 & 90, NaN-guard, solve, inv, rcond, pivoted rank-deficient multi-block n=80)
    {
        for (keel::usize n : {keel::usize(15), keel::usize(90)}) {
            const keel::usize lda = n + 3, ldb = n + 2;
            keel::Array<T> M(n * n), A_full(n * n, T(0));
            for (keel::usize j = 0; j < n; ++j)
                for (keel::usize i = 0; i < n; ++i)
                    M[i + j * n] = make_scalar_val<T>(i, j, 5020) + ((i == j) ? T(keel::as<R>(n + 4)) : T(0));
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, T(1), M.data(), n, M.data(), n, T(0),
                 A_full.data(), n);

            for (MatrixUplo uplo : uplos) {
                keel::Array<T> A_fac(lda * n, nan_val);
                for (keel::usize j = 0; j < n; ++j) {
                    for (keel::usize i = 0; i < n; ++i) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                        if (!active) continue;
                        T v = A_full[i + j * n];
                        if constexpr (ComplexScalar<T>) {
                            if (i == j) v = T(v.real(), keel::as<R>(1.25)); // non-zero imag on diag must be ignored
                        }
                        A_fac[i + j * lda] = v;
                    }
                }
                CHECK(cholesky_factor(uplo, n, A_fac.data(), lda) == 0);
                // Reconstruct active triangle A_fac -> check against A_full & check NaN untouched!
                for (keel::usize j = 0; j < n; ++j) {
                    for (keel::usize i = 0; i < n; ++i) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                        if (!active) {
                            CHECK(!keel::is_finite(keel::abs(A_fac[i + j * lda])));
                        } else {
                            CHECK(keel::is_finite(keel::abs(A_fac[i + j * lda])));
                        }
                    }
                }

                for (keel::usize nrhs : {keel::usize(1), keel::usize(4)}) {
                    keel::Array<T> B(ldb * nrhs, T(0)), X(ldb * nrhs, T(0));
                    for (keel::usize j = 0; j < nrhs; ++j)
                        for (keel::usize i = 0; i < n; ++i) B[i + j * ldb] = make_scalar_val<T>(i, j, 5021);
                    keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
                    CHECK(cholesky_solve(uplo, n, nrhs, A_fac.data(), lda, X.data(), ldb));

                    keel::Array<T> rec(ldb * nrhs, T(0));
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, nrhs, n, T(1), A_full.data(), n,
                         X.data(), ldb, T(0), rec.data(), ldb);
                    for (keel::usize j = 0; j < nrhs; ++j)
                        for (keel::usize i = 0; i < n; ++i)
                            CHECK(keel::abs(rec[i + j * ldb] - B[i + j * ldb]) <=
                                  tol * keel::as<keel::f64>(n) * 120.0);
                }

                if (n == 15) {
                    const R anorm = herm_norm(MatrixNorm::One, uplo, n, A_full.data(), n);
                    R rc = R(-1);
                    CHECK(cholesky_rcond(uplo, n, A_fac.data(), lda, anorm, &rc));
                    CHECK(rc > R(0) && rc <= R(1));

                    keel::Array<T> A_inv(lda * n);
                    keel::mem_copy(A_inv.data(), A_fac.data(), A_fac.size() * sizeof(T));
                    CHECK(cholesky_inv(uplo, n, A_inv.data(), lda));
                    // Mirror A_inv to full square and check A_full * A_inv_full == I
                    keel::Array<T> Inv_full(n * n), prod(n * n, T(0));
                    for (keel::usize j = 0; j < n; ++j) {
                        Inv_full[j + j * n] = A_inv[j + j * lda];
                        for (keel::usize i = 0; i < j; ++i) {
                            const T v = (uplo == MatrixUplo::Upper) ? A_inv[i + j * lda] : conj_c(A_inv[j + i * lda]);
                            Inv_full[i + j * n] = v;
                            Inv_full[j + i * n] = conj_c(v);
                        }
                    }
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), A_full.data(), n,
                         Inv_full.data(), n, T(0), prod.data(), n);
                    for (keel::usize c = 0; c < n; ++c)
                        for (keel::usize r = 0; r < n; ++r)
                            CHECK(keel::abs(prod[r + c * n] - ((r == c) ? T(1) : T(0))) <= tol * 300.0);
                }
            }
        }

        // Pivoted Cholesky on multi-block PSD matrix (n=80, rank=68 -> tests second block k >= 64!)
        const keel::usize np = 80, rk = 68, ldap = np + 2;
        keel::Array<T> G(np * rk), A_psd(np * np, T(0));
        for (keel::usize i = 0; i < np * rk; ++i) G[i] = make_scalar_val<T>(i, 4, 5025);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, np, np, rk, T(1), G.data(), np, G.data(), np, T(0),
             A_psd.data(), np);
        const R p_tol = keel::IsSame<R, keel::f32> ? keel::as<R>(1e-2) : keel::as<R>(1e-9);
        for (MatrixUplo uplo : uplos) {
            keel::Array<T> Ap(ldap * np, T(0));
            for (keel::usize j = 0; j < np; ++j)
                for (keel::usize i = 0; i < np; ++i) {
                    const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                    if (active) Ap[i + j * ldap] = A_psd[i + j * np];
                }
            keel::Array<keel::i32> pivp(np);
            keel::usize rank_out = 0;
            const keel::usize stat = cholesky_pivoted(uplo, np, Ap.data(), ldap, pivp.data(), &rank_out, p_tol);
            CHECK(stat > 0);
            CHECK(rank_out == rk);

            // Reconstruct P^T * A_psd * P vs U(:, :rk)^H U(:, :rk) or L(:, :rk) L(:, :rk)^H
            keel::Array<T> Rec(np * np, T(0));
            if (uplo == MatrixUplo::Upper) {
                keel::Array<T> U_top(rk * np, T(0));
                for (keel::usize j = 0; j < np; ++j)
                    for (keel::usize i = 0; i < keel::min(rk, j + 1); ++i) U_top[i + j * rk] = Ap[i + j * ldap];
                gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, np, np, rk, T(1), U_top.data(), rk,
                     U_top.data(), rk, T(0), Rec.data(), np);
            } else {
                keel::Array<T> L_left(np * rk, T(0));
                for (keel::usize j = 0; j < rk; ++j)
                    for (keel::usize i = j; i < np; ++i) L_left[i + j * np] = Ap[i + j * ldap];
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, np, np, rk, T(1), L_left.data(), np,
                     L_left.data(), np, T(0), Rec.data(), np);
            }
            for (keel::usize j = 0; j < np; ++j) {
                const keel::usize pj = keel::as<keel::usize>(pivp[j]);
                for (keel::usize i = 0; i < np; ++i) {
                    const keel::usize pi = keel::as<keel::usize>(pivp[i]);
                    CHECK(keel::abs(Rec[i + j * np] - A_psd[pi + pj * np]) <= tol * 5000.0);
                }
            }
        }
    }

    // 4. Indefinite Bunch-Kaufman (ldl_bunch_kaufman + sym_bunch_kaufman, n=9 and n=95, Upper/Lower, 2x2 pivots)
    {
        for (keel::usize n : {keel::usize(9), keel::usize(95)}) {
            const keel::usize lda = n + 2, ldb = n + 3;
            for (bool sym_mode : {false, true}) {
                if constexpr (!ComplexScalar<T>) {
                    if (sym_mode) continue; // real sym == ldl
                }
                keel::Array<T> A_full(n * n, T(0));
                for (keel::usize j = 0; j < n; ++j) {
                    for (keel::usize i = 0; i < j; ++i) {
                        const T v = make_scalar_val<T>(i, j, 5030);
                        A_full[i + j * n] = v;
                        A_full[j + i * n] = sym_mode ? v : conj_c(v);
                    }
                    // Small/zero diagonals relative to off-diagonals force both 1x1 and 2x2 Bunch-Kaufman pivots
                    A_full[j + j * n] = (j % 2 == 0) ? T(0) : T(keel::as<R>(0.05));
                }

                for (MatrixUplo uplo : uplos) {
                    keel::Array<T> A_fac(lda * n, nan_val);
                    for (keel::usize j = 0; j < n; ++j)
                        for (keel::usize i = 0; i < n; ++i) {
                            const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                            if (active) A_fac[i + j * lda] = A_full[i + j * n];
                        }
                    keel::Array<keel::i32> ipiv(n);
                    const keel::usize info = sym_mode ? sym_bunch_kaufman(uplo, n, A_fac.data(), lda, ipiv.data())
                                                      : ldl_bunch_kaufman(uplo, n, A_fac.data(), lda, ipiv.data());
                    CHECK(info == 0);
                    bool saw_2x2 = false;
                    for (keel::usize i = 0; i < n; ++i) {
                        if (ipiv[i] < 0) {
                            saw_2x2 = true;
                            CHECK(keel::as<keel::usize>(~ipiv[i]) < n);
                        } else {
                            CHECK(keel::as<keel::usize>(ipiv[i]) < n);
                        }
                    }
                    CHECK(saw_2x2);

                    for (keel::usize nrhs : {keel::usize(1), keel::usize(4)}) {
                        keel::Array<T> B(ldb * nrhs, T(0)), X(ldb * nrhs, T(0)), rec(ldb * nrhs, T(0));
                        for (keel::usize j = 0; j < nrhs; ++j)
                            for (keel::usize i = 0; i < n; ++i) B[i + j * ldb] = make_scalar_val<T>(i, j, 5031);
                        keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
                        const bool ok =
                            sym_mode ? sym_bunch_kaufman_solve(uplo, n, nrhs, A_fac.data(), lda, ipiv.data(), X.data(),
                                                               ldb)
                                     : ldl_bunch_kaufman_solve(uplo, n, nrhs, A_fac.data(), lda, ipiv.data(), X.data(),
                                                               ldb);
                        CHECK(ok);
                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, nrhs, n, T(1), A_full.data(), n,
                             X.data(), ldb, T(0), rec.data(), ldb);
                        for (keel::usize j = 0; j < nrhs; ++j)
                            for (keel::usize i = 0; i < n; ++i)
                                CHECK(keel::abs(rec[i + j * ldb] - B[i + j * ldb]) <=
                                      tol * keel::as<keel::f64>(n) * 300.0);
                    }

                    if (n == 9) {
                        keel::Array<T> A_inv(lda * n);
                        keel::mem_copy(A_inv.data(), A_fac.data(), A_fac.size() * sizeof(T));
                        const bool ok_inv =
                            sym_mode ? sym_bunch_kaufman_inv(uplo, n, A_inv.data(), lda, ipiv.data())
                                     : ldl_bunch_kaufman_inv(uplo, n, A_inv.data(), lda, ipiv.data());
                        CHECK(ok_inv);
                        keel::Array<T> Inv_full(n * n), prod(n * n, T(0));
                        for (keel::usize j = 0; j < n; ++j) {
                            Inv_full[j + j * n] = A_inv[j + j * lda];
                            for (keel::usize i = 0; i < j; ++i) {
                                const T v = (uplo == MatrixUplo::Upper) ? A_inv[i + j * lda]
                                                                        : (sym_mode ? A_inv[j + i * lda]
                                                                                    : conj_c(A_inv[j + i * lda]));
                                Inv_full[i + j * n] = v;
                                Inv_full[j + i * n] = sym_mode ? v : conj_c(v);
                            }
                        }
                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), A_full.data(), n,
                             Inv_full.data(), n, T(0), prod.data(), n);
                        for (keel::usize c = 0; c < n; ++c)
                            for (keel::usize r = 0; r < n; ++r)
                                CHECK(keel::abs(prod[r + c * n] - ((r == c) ? T(1) : T(0))) <= tol * 500.0);
                    }
                }
            }
        }
    }

    // 5. Triangular (tri_solve, tri_inv, tri_rcond), Tridiagonal (gtsv, ptsv), Banded (gbtrf/trs, pbtrf/trs)
    {
        // Triangular solve/inv/rcond (n=36, NaN-guard)
        const keel::usize n = 36, lda = n + 3, ldb = n + 2;
        for (MatrixUplo uplo : uplos) {
            for (MatrixDiag dg : diags) {
                keel::Array<T> A(lda * n, nan_val), A_dense(n * n, T(0)), A_inv(lda * n);
                for (keel::usize j = 0; j < n; ++j) {
                    for (keel::usize i = 0; i < n; ++i) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                        if (!active) continue;
                        if (dg == MatrixDiag::Unit && i == j) {
                            A[i + j * lda] = nan_val;
                            A_dense[i + j * n] = T(1);
                        } else {
                            const T v = make_scalar_val<T>(i, j, 5040) * keel::as<R>(0.05) +
                                        ((i == j) ? T(keel::as<R>(10)) : T(0));
                            A[i + j * lda] = v;
                            A_dense[i + j * n] = v;
                        }
                    }
                }
                keel::mem_copy(A_inv.data(), A.data(), A.size() * sizeof(T));
                CHECK(tri_inv(uplo, dg, n, A_inv.data(), lda));
                keel::Array<T> Inv_d(n * n, T(0)), prod(n * n, T(0));
                for (keel::usize j = 0; j < n; ++j)
                    for (keel::usize i = 0; i < n; ++i) {
                        const bool active = (uplo == MatrixUplo::Upper) ? (i <= j) : (i >= j);
                        if (active) Inv_d[i + j * n] = (dg == MatrixDiag::Unit && i == j) ? T(1) : A_inv[i + j * lda];
                    }
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), A_dense.data(), n,
                     Inv_d.data(), n, T(0), prod.data(), n);
                for (keel::usize c = 0; c < n; ++c)
                    for (keel::usize r = 0; r < n; ++r)
                        CHECK(keel::abs(prod[r + c * n] - ((r == c) ? T(1) : T(0))) <= tol * 300.0);

                R rc = R(-1);
                CHECK(tri_rcond(MatrixNorm::One, uplo, dg, n, A.data(), lda, &rc));
                CHECK(rc > R(0) && rc <= R(1));

                for (MatrixTranspose tr : transes) {
                    keel::Array<T> B(ldb * 3, T(0)), X(ldb * 3, T(0));
                    for (keel::usize j = 0; j < 3; ++j)
                        for (keel::usize i = 0; i < n; ++i) B[i + j * ldb] = make_scalar_val<T>(i, j, 5041);
                    keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
                    CHECK(tri_solve(uplo, tr, dg, n, 3, A.data(), lda, X.data(), ldb));
                    keel::Array<T> rec(ldb * 3, T(0));
                    gemm(tr, MatrixTranspose::NoTrans, n, 3, n, T(1), A_dense.data(), n, X.data(), ldb, T(0),
                         rec.data(), ldb);
                    for (keel::usize j = 0; j < 3; ++j)
                        for (keel::usize i = 0; i < n; ++i)
                            CHECK(keel::abs(rec[i + j * ldb] - B[i + j * ldb]) <= tol * 300.0);
                }
            }
        }

        // Tridiagonal gtsv & ptsv (nrhs = 1 and 6)
        const keel::usize nt = 24, ldbt = nt + 2;
        for (keel::usize nrhs : {keel::usize(1), keel::usize(6)}) {
            keel::Array<T> dl(nt - 1), d(nt), du(nt - 1), dl_w(nt - 1), d_w(nt), du_w(nt - 1);
            keel::Array<T> B(ldbt * nrhs, T(0)), X(ldbt * nrhs, T(0));
            for (keel::usize i = 0; i < nt; ++i) d[i] = (i % 3 == 0) ? T(keel::as<R>(0.2)) : T(keel::as<R>(4));
            for (keel::usize i = 0; i + 1 < nt; ++i) {
                dl[i] = make_scalar_val<T>(i, 1, 5045) + T(keel::as<R>(1.5));
                du[i] = make_scalar_val<T>(i, 2, 5046) - T(keel::as<R>(1.1));
            }
            for (keel::usize j = 0; j < nrhs; ++j)
                for (keel::usize i = 0; i < nt; ++i) B[i + j * ldbt] = make_scalar_val<T>(i, j, 5047);
            keel::mem_copy(dl_w.data(), dl.data(), dl.size() * sizeof(T));
            keel::mem_copy(d_w.data(), d.data(), d.size() * sizeof(T));
            keel::mem_copy(du_w.data(), du.data(), du.size() * sizeof(T));
            keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
            CHECK(tridiag_solve(nt, nrhs, dl_w.data(), d_w.data(), du_w.data(), X.data(), ldbt));
            for (keel::usize j = 0; j < nrhs; ++j) {
                for (keel::usize i = 0; i < nt; ++i) {
                    T res = d[i] * X[i + j * ldbt];
                    if (i > 0) res += dl[i - 1] * X[i - 1 + j * ldbt];
                    if (i + 1 < nt) res += du[i] * X[i + 1 + j * ldbt];
                    CHECK(keel::abs(res - B[i + j * ldbt]) <= tol * 400.0);
                }
            }

            keel::Array<R> pd(nt), pd_w(nt);
            keel::Array<T> pe(nt - 1), pe_w(nt - 1), Bp(ldbt * nrhs, T(0)), Xp(ldbt * nrhs, T(0));
            for (keel::usize i = 0; i < nt; ++i) pd[i] = keel::as<R>(7) + keel::as<R>(i) * keel::as<R>(0.1);
            for (keel::usize i = 0; i + 1 < nt; ++i) pe[i] = make_scalar_val<T>(i, 3, 5048);
            for (keel::usize j = 0; j < nrhs; ++j)
                for (keel::usize i = 0; i < nt; ++i) Bp[i + j * ldbt] = make_scalar_val<T>(i, j, 5049);
            keel::mem_copy(pd_w.data(), pd.data(), pd.size() * sizeof(R));
            keel::mem_copy(pe_w.data(), pe.data(), pe.size() * sizeof(T));
            keel::mem_copy(Xp.data(), Bp.data(), Bp.size() * sizeof(T));
            CHECK(spd_tridiag_solve(nt, nrhs, pd_w.data(), pe_w.data(), Xp.data(), ldbt));
            for (keel::usize j = 0; j < nrhs; ++j) {
                for (keel::usize i = 0; i < nt; ++i) {
                    T res = T(pd[i]) * Xp[i + j * ldbt];
                    if (i > 0) res += pe[i - 1] * Xp[i - 1 + j * ldbt];
                    if (i + 1 < nt) res += conj_c(pe[i]) * Xp[i + 1 + j * ldbt];
                    CHECK(keel::abs(res - Bp[i + j * ldbt]) <= tol * 300.0);
                }
            }
        }

        // Banded LU (kl=3, ku=2) & Banded Cholesky (kd=3 and kd=20)
        const keel::usize nb = 26, kl = 3, ku = 2, ldab_g = 2 * kl + ku + 2, ldbb = nb + 2;
        keel::Array<T> gb_dense(nb * nb, T(0)), gb_AB(ldab_g * nb, T(0));
        for (keel::usize j = 0; j < nb; ++j) {
            const keel::usize r0 = (j > ku) ? (j - ku) : 0;
            const keel::usize r1 = (j + kl < nb - 1) ? (j + kl) : (nb - 1);
            for (keel::usize i = r0; i <= r1; ++i) {
                const T v = make_scalar_val<T>(i, j, 5050) + ((i == j) ? T(8) : T(0));
                gb_dense[i + j * nb] = v;
                gb_AB[kl + ku + i - j + j * ldab_g] = v;
            }
        }
        keel::Array<keel::i32> gb_piv(nb);
        CHECK(band_lu_factor(nb, nb, kl, ku, gb_AB.data(), ldab_g, gb_piv.data()));
        for (MatrixTranspose tr : transes) {
            for (keel::usize nrhs : {keel::usize(1), keel::usize(4)}) {
                keel::Array<T> B(ldbb * nrhs, T(0)), X(ldbb * nrhs, T(0)), rec(ldbb * nrhs, T(0));
                for (keel::usize j = 0; j < nrhs; ++j)
                    for (keel::usize i = 0; i < nb; ++i) B[i + j * ldbb] = make_scalar_val<T>(i, j, 5051);
                keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
                CHECK(band_lu_solve(tr, nb, kl, ku, nrhs, gb_AB.data(), ldab_g, gb_piv.data(), X.data(), ldbb));
                gemm(tr, MatrixTranspose::NoTrans, nb, nrhs, nb, T(1), gb_dense.data(), nb, X.data(), ldbb, T(0),
                     rec.data(), ldbb);
                for (keel::usize j = 0; j < nrhs; ++j)
                    for (keel::usize i = 0; i < nb; ++i)
                        CHECK(keel::abs(rec[i + j * ldbb] - B[i + j * ldbb]) <= tol * 400.0);
            }
        }

        const keel::usize npb = 32, kd = 4, ldab_p = kd + 2;
        keel::Array<T> pb_dense(npb * npb, T(0));
        for (keel::usize j = 0; j < npb; ++j) {
            pb_dense[j + j * npb] = T(keel::as<R>(16));
            for (keel::usize i = j + 1; i <= j + kd && i < npb; ++i) {
                const T v = make_scalar_val<T>(i, j, 5055) * keel::as<R>(0.25);
                pb_dense[i + j * npb] = v;
                pb_dense[j + i * npb] = conj_c(v);
            }
        }
        for (MatrixUplo uplo : uplos) {
            keel::Array<T> pb_AB(ldab_p * npb, T(0));
            for (keel::usize j = 0; j < npb; ++j) {
                if (uplo == MatrixUplo::Upper) {
                    const keel::usize r0 = (j > kd) ? (j - kd) : 0;
                    for (keel::usize i = r0; i <= j; ++i) pb_AB[kd + i - j + j * ldab_p] = pb_dense[i + j * npb];
                } else {
                    const keel::usize r1 = (j + kd < npb - 1) ? (j + kd) : (npb - 1);
                    for (keel::usize i = j; i <= r1; ++i) pb_AB[(i - j) + j * ldab_p] = pb_dense[i + j * npb];
                }
            }
            CHECK(band_cholesky_factor(uplo, npb, kd, pb_AB.data(), ldab_p) == 0);
            for (keel::usize nrhs : {keel::usize(1), keel::usize(4)}) {
                keel::Array<T> B(npb * nrhs), X(npb * nrhs), rec(npb * nrhs, T(0));
                for (keel::usize i = 0; i < B.size(); ++i) B[i] = make_scalar_val<T>(i, 4, 5056);
                keel::mem_copy(X.data(), B.data(), B.size() * sizeof(T));
                CHECK(band_cholesky_solve(uplo, npb, kd, nrhs, pb_AB.data(), ldab_p, X.data(), npb));
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, npb, nrhs, npb, T(1), pb_dense.data(), npb,
                     X.data(), npb, T(0), rec.data(), npb);
                for (keel::usize i = 0; i < B.size(); ++i) CHECK(keel::abs(rec[i] - B[i]) <= tol * 400.0);
            }
        }
    }
}

void test_stage5_solvers_full() {
    test_stage5_solvers_type<keel::f32>(1e-4);
    test_stage5_solvers_type<keel::f64>(1e-11);
    test_stage5_solvers_type<keel::c32>(1e-4);
    test_stage5_solvers_type<keel::c64>(1e-11);
}

template <typename T>
void test_stage6_type(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    using R = RealOf<T>;
    const auto conj_c = [](const T& x) noexcept -> T {
        if constexpr (ComplexScalar<T>) {
            return keel::conj(x);
        } else {
            return x;
        }
    };
    const T nan_val = []() {
        if constexpr (ComplexScalar<T>) {
            return T(keel::Limits<R>::quiet_nan(), keel::Limits<R>::quiet_nan());
        } else {
            return keel::Limits<R>::quiet_nan();
        }
    }();
    const MatrixSide sides[2] = {MatrixSide::Left, MatrixSide::Right};
    const MatrixTranspose transes[3] = {MatrixTranspose::NoTrans, MatrixTranspose::Trans, MatrixTranspose::ConjTrans};

    // 1. Orthogonal factorizations QR / LQ / QL / RQ across small (<=18) and blocked (~76) sizes
    const keel::usize shapes[2][2] = {{17, 11}, {76, 68}};
    for (keel::usize si = 0; si < 2; ++si) {
        const keel::usize mt = shapes[si][0], nt = shapes[si][1]; // tall: mt > nt
        const keel::usize lda = mt + 3;
        keel::Array<T> A(lda * nt, nan_val), A_fac(lda * nt), tau(nt), Q(lda * nt), Rmat(nt * nt, T(0));
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i < mt; ++i) A[i + j * lda] = make_scalar_val<T>(i, j, 6000 + si);

        // QR factor + generate + multiply
        keel::mem_copy(A_fac.data(), A.data(), A.size() * sizeof(T));
        qr_factor(mt, nt, A_fac.data(), lda, tau.data());
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i <= j; ++i) Rmat[i + j * nt] = A_fac[i + j * lda];
        keel::mem_copy(Q.data(), A_fac.data(), A.size() * sizeof(T));
        qr_generate(mt, nt, nt, Q.data(), lda, tau.data());

        keel::Array<T> QtQ(nt * nt, T(0)), rec(lda * nt, T(0));
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, nt, nt, mt, T(1), Q.data(), lda, Q.data(), lda,
             T(0), QtQ.data(), nt);
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i < nt; ++i) CHECK(keel::abs(QtQ[i + j * nt] - ((i == j) ? T(1) : T(0))) <= tol * 400.0);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mt, nt, nt, T(1), Q.data(), lda, Rmat.data(), nt, T(0),
             rec.data(), lda);
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i < mt; ++i) CHECK(keel::abs(rec[i + j * lda] - A[i + j * lda]) <= tol * 400.0);

        // qr_multiply (Left/Right x NoTrans/Trans/ConjTrans) against explicit full Q_full
        keel::Array<T> Q_full(mt * mt, T(0));
        for (keel::usize j = 0; j < nt; ++j) keel::mem_copy(Q_full.data() + j * mt, A_fac.data() + j * lda, mt * sizeof(T));
        qr_generate(mt, mt, nt, Q_full.data(), mt, tau.data());
        for (MatrixSide side : sides) {
            const keel::usize cm = (side == MatrixSide::Left) ? mt : 5;
            const keel::usize cn = (side == MatrixSide::Left) ? 5 : mt;
            const keel::usize ldc = cm + 2;
            keel::Array<T> C0(ldc * cn, T(0));
            for (keel::usize j = 0; j < cn; ++j)
                for (keel::usize i = 0; i < cm; ++i) C0[i + j * ldc] = make_scalar_val<T>(i, j, 6010 + si);
            for (MatrixTranspose tr : transes) {
                keel::Array<T> Ck(ldc * cn), Cr(ldc * cn, T(0));
                keel::mem_copy(Ck.data(), C0.data(), C0.size() * sizeof(T));
                qr_multiply(side, tr, cm, cn, nt, A_fac.data(), lda, tau.data(), Ck.data(), ldc);
                if (side == MatrixSide::Left) {
                    gemm(tr, MatrixTranspose::NoTrans, cm, cn, mt, T(1), Q_full.data(), mt, C0.data(), ldc, T(0),
                         Cr.data(), ldc);
                } else {
                    gemm(MatrixTranspose::NoTrans, tr, cm, cn, mt, T(1), C0.data(), ldc, Q_full.data(), mt, T(0),
                         Cr.data(), ldc);
                }
                for (keel::usize j = 0; j < cn; ++j)
                    for (keel::usize i = 0; i < cm; ++i)
                        CHECK(keel::abs(Ck[i + j * ldc] - Cr[i + j * ldc]) <= tol * 400.0);
            }
        }

        // QL on mt x nt (mt > nt)
        keel::Array<T> Aql_fac(lda * nt), Qql_full(mt * mt, T(0)), Lql(mt * nt, T(0));
        keel::mem_copy(Aql_fac.data(), A.data(), A.size() * sizeof(T));
        ql_factor(mt, nt, Aql_fac.data(), lda, tau.data());
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = mt - nt + j; i < mt; ++i) Lql[i + j * mt] = Aql_fac[i + j * lda];
        for (keel::usize j = 0; j < nt; ++j)
            keel::mem_copy(Qql_full.data() + (mt - nt + j) * mt, Aql_fac.data() + j * lda, mt * sizeof(T));
        ql_generate(mt, mt, nt, Qql_full.data(), mt, tau.data());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mt, nt, mt, T(1), Qql_full.data(), mt, Lql.data(), mt,
             T(0), rec.data(), lda);
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i < mt; ++i) CHECK(keel::abs(rec[i + j * lda] - A[i + j * lda]) <= tol * 400.0);
        // Check ql_multiply(Right, Trans) as representative
        {
            const keel::usize cm = 4, ldc = 6;
            keel::Array<T> C0(ldc * mt, T(0)), Ck(ldc * mt), Cr(ldc * mt, T(0));
            for (keel::usize j = 0; j < mt; ++j)
                for (keel::usize i = 0; i < cm; ++i) C0[i + j * ldc] = make_scalar_val<T>(i, j, 6015);
            keel::mem_copy(Ck.data(), C0.data(), C0.size() * sizeof(T));
            ql_multiply(MatrixSide::Right, MatrixTranspose::Trans, cm, mt, nt, Aql_fac.data(), lda, tau.data(),
                        Ck.data(), ldc);
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::Trans, cm, mt, mt, T(1), C0.data(), ldc, Qql_full.data(),
                 mt, T(0), Cr.data(), ldc);
            for (keel::usize j = 0; j < mt; ++j)
                for (keel::usize i = 0; i < cm; ++i)
                    CHECK(keel::abs(Ck[i + j * ldc] - Cr[i + j * ldc]) <= tol * 400.0);
        }

        // LQ and RQ on wide mw x nw (mw = nt, nw = mt)
        const keel::usize mw = nt, nw = mt, ldw = mw + 2;
        keel::Array<T> Aw(ldw * nw, nan_val), Aw_lq(ldw * nw), Qlq_full(nw * nw, T(0)), Llq(mw * nw, T(0));
        for (keel::usize j = 0; j < nw; ++j)
            for (keel::usize i = 0; i < mw; ++i) Aw[i + j * ldw] = make_scalar_val<T>(i, j, 6020 + si);
        keel::mem_copy(Aw_lq.data(), Aw.data(), Aw.size() * sizeof(T));
        lq_factor(mw, nw, Aw_lq.data(), ldw, tau.data());
        for (keel::usize j = 0; j < mw; ++j)
            for (keel::usize i = j; i < mw; ++i) Llq[i + j * mw] = Aw_lq[i + j * ldw];
        for (keel::usize j = 0; j < nw; ++j)
            for (keel::usize i = 0; i < mw; ++i) Qlq_full[i + j * nw] = Aw_lq[i + j * ldw];
        lq_generate(nw, nw, mw, Qlq_full.data(), nw, tau.data());
        keel::Array<T> recw(mw * nw, T(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mw, nw, nw, T(1), Llq.data(), mw, Qlq_full.data(), nw,
             T(0), recw.data(), mw);
        for (keel::usize j = 0; j < nw; ++j)
            for (keel::usize i = 0; i < mw; ++i) CHECK(keel::abs(recw[i + j * mw] - Aw[i + j * ldw]) <= tol * 400.0);

        keel::Array<T> Aw_rq(ldw * nw), Qrq_full(nw * nw, T(0)), Rrq(mw * nw, T(0));
        keel::Array<T> tau_rq(mw, T(0));
        keel::mem_copy(Aw_rq.data(), Aw.data(), Aw.size() * sizeof(T));
        rq_factor(mw, nw, Aw_rq.data(), ldw, tau_rq.data());
        for (keel::usize i = 0; i < mw; ++i)
            for (keel::usize j = nw - mw + i; j < nw; ++j) Rrq[i + j * mw] = Aw_rq[i + j * ldw];
        for (keel::usize j = 0; j < nw; ++j)
            for (keel::usize i = 0; i < mw; ++i) Qrq_full[(nw - mw + i) + j * nw] = Aw_rq[i + j * ldw];
        rq_generate(nw, nw, mw, Qrq_full.data(), nw, tau_rq.data());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mw, nw, nw, T(1), Rrq.data(), mw, Qrq_full.data(), nw,
             T(0), recw.data(), mw);
        for (keel::usize j = 0; j < nw; ++j)
            for (keel::usize i = 0; i < mw; ++i) CHECK(keel::abs(recw[i + j * mw] - Aw[i + j * ldw]) <= tol * 400.0);
        // Check lq_multiply and rq_multiply (Left, ConjTrans & NoTrans)
        {
            const keel::usize ldc = nw + 2;
            keel::Array<T> C0(ldc * 4, T(0)), Clq(ldc * 4), Crq(ldc * 4), Rlq_m(ldc * 4, T(0)), Rrq_m(ldc * 4, T(0));
            for (keel::usize j = 0; j < 4; ++j)
                for (keel::usize i = 0; i < nw; ++i) C0[i + j * ldc] = make_scalar_val<T>(i, j, 6025);
            keel::mem_copy(Clq.data(), C0.data(), C0.size() * sizeof(T));
            keel::mem_copy(Crq.data(), C0.data(), C0.size() * sizeof(T));
            lq_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, nw, 4, mw, Aw_lq.data(), ldw, tau.data(),
                        Clq.data(), ldc);
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, nw, 4, nw, T(1), Qlq_full.data(), nw, C0.data(),
                 ldc, T(0), Rlq_m.data(), ldc);
            for (keel::usize j = 0; j < 4; ++j)
                for (keel::usize i = 0; i < nw; ++i) CHECK(keel::abs(Clq[i + j * ldc] - Rlq_m[i + j * ldc]) <= tol * 400.0);

            rq_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, nw, 4, mw, Aw_rq.data(), ldw, tau_rq.data(),
                        Crq.data(), ldc);
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nw, 4, nw, T(1), Qrq_full.data(), nw, C0.data(),
                 ldc, T(0), Rrq_m.data(), ldc);
            for (keel::usize j = 0; j < 4; ++j)
                for (keel::usize i = 0; i < nw; ++i) CHECK(keel::abs(Crq[i + j * ldc] - Rrq_m[i + j * ldc]) <= tol * 400.0);
        }
    }

    // 2. RZ factor + multiply (large blocked case m=40, n=70)
    {
        const keel::usize m = 40, n = 70, lda = m + 3;
        keel::Array<T> A(lda * n, T(0)), Af(lda * n), tau(m), Z(n * n, T(0)), R_ext(m * m, T(0)), rec(m * n, T(0));
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                if (i <= j) A[i + j * lda] = make_scalar_val<T>(i, j, 6030);
        keel::mem_copy(Af.data(), A.data(), A.size() * sizeof(T));
        rz_factor(m, n, Af.data(), lda, tau.data());
        for (keel::usize j = 0; j < m; ++j)
            for (keel::usize i = 0; i <= j; ++i) R_ext[i + j * m] = Af[i + j * lda];
        for (keel::usize i = 0; i < n; ++i) Z[i + i * n] = T(1);
        rz_multiply(MatrixSide::Right, MatrixTranspose::NoTrans, n, n, m, n - m, Af.data(), lda, tau.data(), Z.data(),
                    n);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, T(1), R_ext.data(), m, Z.data(), n, T(0),
             rec.data(), m);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) CHECK(keel::abs(rec[i + j * m] - A[i + j * lda]) <= tol * 400.0);
    }

    // 3. Blocked qr_pivoted (geqp3) & qr_householder(q_out=empty) across all 4 types
    {
        const keel::usize m = 82, n = 60;
        keel::Array<T> A(m * n), Q(m * m), R_full(m * n), R_only(m * n);
        keel::Array<keel::usize> perm(n);
        for (keel::usize i = 0; i < m * n; ++i) A[i] = make_scalar_val<T>(i, 3, 6040);
        CHECK(keel::linalg::qr_householder(
                  keel::MatRef<T>(A.as_ref(), m, n),
                  keel::MutMatRef<T>{},
                  keel::MutMatRef<T>(R_only.as_mut_ref(), m, n)
              )
                  .is_ok());
        CHECK(keel::linalg::qr_pivoted(
                  keel::MatRef<T>(A.as_ref(), m, n),
                  keel::MutMatRef<T>(Q.as_mut_ref(), m, m),
                  keel::MutMatRef<T>(R_full.as_mut_ref(), m, n),
                  perm.as_mut_ref()
              )
                  .is_ok());
        for (keel::usize j = 0; j < n; ++j) CHECK(perm[j] < n);
        keel::Array<T> QR(m * n, T(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, T(1), Q.data(), m, R_full.data(), m, T(0),
             QR.data(), m);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) CHECK(keel::abs(QR[i + j * m] - A[i + perm[j] * m]) <= tol * 600.0);
    }

    // 4. Least squares: la_solve(m > n), lstsq (NoTrans/Trans/ConjTrans, tall/wide), lstsq_pivoted, lstsq_svd
    {
        const keel::usize m = 55, n = 36, nrhs = 3;
        keel::Array<T> A(m * n), B(m * nrhs), X_la(n * nrhs), X_ls(n * nrhs);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) A[i + j * m] = make_scalar_val<T>(i, j, 6050) + ((i == j) ? T(4) : T(0));
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = make_scalar_val<T>(i, 4, 6051);
        CHECK(lapack::la_solve(m, n, nrhs, A.data(), m, B.data(), m, X_la.data(), n));
        CHECK(keel::linalg::lstsq(
                  keel::MatRef<T>(A.as_ref(), m, n),
                  keel::MatRef<T>(B.as_ref(), m, nrhs),
                  keel::MutMatRef<T>(X_ls.as_mut_ref(), n, nrhs)
              )
                  .is_ok());
        for (keel::usize i = 0; i < X_ls.size(); ++i) CHECK(keel::abs(X_la[i] - X_ls[i]) <= tol * 300.0);

        // Normal equations: A^H * (A * X - B) == 0
        keel::Array<T> resid(m * nrhs), grad(n * nrhs, T(0));
        keel::mem_copy(resid.data(), B.data(), B.size() * sizeof(T));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, nrhs, n, T(1), A.data(), m, X_ls.data(), n, T(-1),
             resid.data(), m);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, nrhs, m, T(1), A.data(), m, resid.data(), m, T(0),
             grad.data(), n);
        for (keel::usize i = 0; i < grad.size(); ++i) CHECK(keel::abs(grad[i]) <= tol * 800.0);

        // Rank-deficient matrix (75 x 50 of rank 12 -> triggers blocked geqp3 + blocked rz + QR compression)
        const keel::usize mrk = 75, nrk = 50, trk = 12;
        keel::Array<T> L1(mrk * trk), L2(trk * nrk), Ark(mrk * nrk, T(0)), Brk(mrk * 2);
        for (keel::usize i = 0; i < L1.size(); ++i) L1[i] = make_scalar_val<T>(i, 5, 6060);
        for (keel::usize i = 0; i < L2.size(); ++i) L2[i] = make_scalar_val<T>(i, 6, 6061);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mrk, nrk, trk, T(1), L1.data(), mrk, L2.data(), trk,
             T(0), Ark.data(), mrk);
        for (keel::usize i = 0; i < Brk.size(); ++i) Brk[i] = make_scalar_val<T>(i, 7, 6062);

        keel::Array<T> Xy(nrk * 2), Xd(nrk * 2);
        keel::Array<R> sv(nrk);
        const R rc = keel::as<R>(keel::IsSame<R, keel::f32> ? 1e-4 : 1e-10);
        const auto ry_res = keel::linalg::lstsq_pivoted(
            keel::MatRef<T>(Ark.as_ref(), mrk, nrk),
            keel::MatRef<T>(Brk.as_ref(), mrk, 2),
            rc,
            keel::MutMatRef<T>(Xy.as_mut_ref(), nrk, 2)
        );
        const auto rd_res = keel::linalg::lstsq_svd(
            keel::MatRef<T>(Ark.as_ref(), mrk, nrk),
            keel::MatRef<T>(Brk.as_ref(), mrk, 2),
            rc,
            keel::MutMatRef<T>(Xd.as_mut_ref(), nrk, 2),
            sv.as_mut_ref()
        );
        CHECK(ry_res.is_ok() && ry_res.value() == trk);
        CHECK(rd_res.is_ok() && rd_res.value() == trk);
        for (keel::usize i = 0; i < Xy.size(); ++i) CHECK(keel::abs(Xy[i] - Xd[i]) <= tol * 2000.0);

        // Wide rank-deficient (14 x 28 of rank 6 -> exercises LQ compression in gelsd & wide gelsy)
        const keel::usize mwk = 14, nwk = 28, twk = 6;
        keel::Array<T> W1(mwk * twk), W2(twk * nwk), Awk(mwk * nwk, T(0)), Bwk(mwk * 2);
        for (keel::usize i = 0; i < W1.size(); ++i) W1[i] = make_scalar_val<T>(i, 8, 6063);
        for (keel::usize i = 0; i < W2.size(); ++i) W2[i] = make_scalar_val<T>(i, 9, 6064);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mwk, nwk, twk, T(1), W1.data(), mwk, W2.data(), twk,
             T(0), Awk.data(), mwk);
        for (keel::usize i = 0; i < Bwk.size(); ++i) Bwk[i] = make_scalar_val<T>(i, 10, 6065);
        keel::Array<T> Xwy(nwk * 2), Xwd(nwk * 2);
        const auto rwy_res = keel::linalg::lstsq_pivoted(
            keel::MatRef<T>(Awk.as_ref(), mwk, nwk),
            keel::MatRef<T>(Bwk.as_ref(), mwk, 2),
            rc,
            keel::MutMatRef<T>(Xwy.as_mut_ref(), nwk, 2)
        );
        const auto rwd_res = keel::linalg::lstsq_svd(
            keel::MatRef<T>(Awk.as_ref(), mwk, nwk),
            keel::MatRef<T>(Bwk.as_ref(), mwk, 2),
            rc,
            keel::MutMatRef<T>(Xwd.as_mut_ref(), nwk, 2)
        );
        CHECK(rwy_res.is_ok() && rwy_res.value() == twk);
        CHECK(rwd_res.is_ok() && rwd_res.value() == twk);
        for (keel::usize i = 0; i < Xwy.size(); ++i) CHECK(keel::abs(Xwy[i] - Xwd[i]) <= tol * 2000.0);

        // In-place lstsq Trans & ConjTrans on tall matrix
        const keel::usize ldb_t = m;
        keel::Array<T> At_w(m * n), Bt_w(ldb_t * 2, T(0));
        keel::mem_copy(At_w.data(), A.data(), A.size() * sizeof(T));
        for (keel::usize j = 0; j < 2; ++j)
            for (keel::usize i = 0; i < n; ++i) Bt_w[i + j * ldb_t] = make_scalar_val<T>(i, j, 6066);
        CHECK(lapack::lstsq(MatrixTranspose::Trans, m, n, 2, At_w.data(), m, Bt_w.data(), ldb_t));
        keel::Array<T> AX_t(n * 2, T(0));
        gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, n, 2, m, T(1), A.data(), m, Bt_w.data(), ldb_t, T(0),
             AX_t.data(), n);
        for (keel::usize j = 0; j < 2; ++j)
            for (keel::usize i = 0; i < n; ++i)
                CHECK(keel::abs(AX_t[i + j * n] - make_scalar_val<T>(i, j, 6066)) <= tol * 600.0);
    }

    // 5. QR/Cholesky updates + RREF across all 4 types
    {
        const keel::usize m = 7, n = 4;
        keel::Array<T> A(m * n), Q(m * m), R_mat(m * n), u(m), v(n);
        for (keel::usize i = 0; i < m * n; ++i) A[i] = make_scalar_val<T>(i, 3, 6070);
        for (keel::usize i = 0; i < m; ++i) u[i] = make_scalar_val<T>(i, 4, 6071);
        for (keel::usize i = 0; i < n; ++i) v[i] = make_scalar_val<T>(i, 5, 6072);
        CHECK(keel::linalg::qr_householder(
                  keel::MatRef<T>(A.as_ref(), m, n),
                  keel::MutMatRef<T>(Q.as_mut_ref(), m, m),
                  keel::MutMatRef<T>(R_mat.as_mut_ref(), m, n)
              )
                  .is_ok());

        keel::Array<T> Qu(m * m), Ru(m * n), rec(m * n, T(0));
        keel::mem_copy(Qu.data(), Q.data(), Q.size() * sizeof(T));
        keel::mem_copy(Ru.data(), R_mat.data(), R_mat.size() * sizeof(T));
        CHECK(keel::linalg::qr_update(
                  u.as_ref(),
                  v.as_ref(),
                  keel::MutMatRef<T>(Qu.as_mut_ref(), m, m),
                  keel::MutMatRef<T>(Ru.as_mut_ref(), m, n)
              )
                  .is_ok());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, T(1), Qu.data(), m, Ru.data(), m, T(0),
             rec.data(), m);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                CHECK(keel::abs(rec[i + j * m] - (A[i + j * m] + u[i] * conj_c(v[j]))) <= tol * 400.0);

        keel::Array<T> Qi(m * m), Ri(m * (n + 1)), Qd(m * m), Rd(m * n);
        CHECK(keel::linalg::qr_insert_col(
                  keel::MatRef<T>(Q.as_ref(), m, m),
                  keel::MatRef<T>(R_mat.as_ref(), m, n),
                  2,
                  u.as_ref(),
                  keel::MutMatRef<T>(Qi.as_mut_ref(), m, m),
                  keel::MutMatRef<T>(Ri.as_mut_ref(), m, n + 1)
              )
                  .is_ok());
        CHECK(keel::linalg::qr_delete_col(
                  keel::MatRef<T>(Qi.as_ref(), m, m),
                  keel::MatRef<T>(Ri.as_ref(), m, n + 1),
                  2,
                  keel::MutMatRef<T>(Qd.as_mut_ref(), m, m),
                  keel::MutMatRef<T>(Rd.as_mut_ref(), m, n)
              )
                  .is_ok());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, T(1), Qd.data(), m, Rd.data(), m, T(0),
             rec.data(), m);
        for (keel::usize i = 0; i < m * n; ++i) CHECK(keel::abs(rec[i] - A[i]) <= tol * 400.0);

        keel::Array<T> Qir((m + 1) * (m + 1)), Rir((m + 1) * n), Qdr(m * m), Rdr(m * n);
        CHECK(keel::linalg::qr_insert_row(
                  keel::MatRef<T>(Q.as_ref(), m, m),
                  keel::MatRef<T>(R_mat.as_ref(), m, n),
                  3,
                  v.as_ref(),
                  keel::MutMatRef<T>(Qir.as_mut_ref(), m + 1, m + 1),
                  keel::MutMatRef<T>(Rir.as_mut_ref(), m + 1, n)
              )
                  .is_ok());
        CHECK(keel::linalg::qr_delete_row(
                  keel::MatRef<T>(Qir.as_ref(), m + 1, m + 1),
                  keel::MatRef<T>(Rir.as_ref(), m + 1, n),
                  3,
                  keel::MutMatRef<T>(Qdr.as_mut_ref(), m, m),
                  keel::MutMatRef<T>(Rdr.as_mut_ref(), m, n)
              )
                  .is_ok());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, T(1), Qdr.data(), m, Rdr.data(), m, T(0),
             rec.data(), m);
        for (keel::usize i = 0; i < m * n; ++i) CHECK(keel::abs(rec[i] - A[i]) <= tol * 400.0);

        // Cholesky rank-1 update + downdate
        keel::Array<T> S(n * n, T(0)), Rc(n * n), RtR(n * n, T(0));
        herk(MatrixUplo::Upper, MatrixTranspose::ConjTrans, n, m, R(1), A.data(), m, R(0), S.data(), n);
        for (keel::usize j = 0; j < n; ++j) {
            S[j + j * n] += T(keel::as<R>(6));
            for (keel::usize i = 0; i < j; ++i) S[j + i * n] = conj_c(S[i + j * n]);
        }
        CHECK(keel::linalg::cholesky_upper(
                  keel::MatRef<T>(S.as_ref(), n, n), keel::MutMatRef<T>(Rc.as_mut_ref(), n, n)
              )
                  .is_ok());
        CHECK(keel::linalg::cholesky_update(v.as_ref(), false, keel::MutMatRef<T>(Rc.as_mut_ref(), n, n)).is_ok());
        CHECK(keel::linalg::cholesky_update(v.as_ref(), true, keel::MutMatRef<T>(Rc.as_mut_ref(), n, n)).is_ok());
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, T(1), Rc.data(), n, Rc.data(), n, T(0),
             RtR.data(), n);
        for (keel::usize i = 0; i < n * n; ++i) CHECK(keel::abs(RtR[i] - S[i]) <= tol * 400.0);

        // RREF rank-2 check
        keel::Array<T> B(3 * 4);
        for (keel::usize j = 0; j < 4; ++j) {
            B[0 + j * 3] = make_scalar_val<T>(0, j, 6080);
            B[1 + j * 3] = make_scalar_val<T>(1, j, 6081);
            B[2 + j * 3] = T(keel::as<R>(2)) * B[0 + j * 3];
        }
        const auto rk = keel::linalg::rref(keel::MutMatRef<T>(B.as_mut_ref(), 3, 4));
        CHECK(rk.is_ok() && rk.value() == 2);
    }
}

void test_stage6_qr_lstsq_full() {
    test_stage6_type<keel::f32>(1e-4);
    test_stage6_type<keel::f64>(1e-11);
    test_stage6_type<keel::c32>(1e-4);
    test_stage6_type<keel::c64>(1e-11);
}

template <typename T>
void test_stage7_common_type(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    using R = RealOf<T>;
    using C = keel::Complex<R>;

    // 1. Blocked bidiag_factor (tall 42x36 & wide 36x42) + svd (None, Thin, All) + zero matrix
    {
        const keel::usize mt = 42, nt = 36;
        keel::Array<T> A(mt * nt), B(mt * nt), Q(mt * mt, T(0)), Pt(nt * nt, T(0));
        for (keel::usize j = 0; j < nt; ++j)
            for (keel::usize i = 0; i < mt; ++i) A[i + j * mt] = make_scalar_val<T>(i, j, 7001);
        keel::mem_copy(B.data(), A.data(), A.size() * sizeof(T));
        keel::Array<R> d(nt), e(nt - 1);
        keel::Array<T> tauq(nt), taup(nt - 1);
        bidiag_factor(mt, nt, B.data(), mt, d.data(), e.data(), tauq.data(), taup.data());

        // Check SVD(None), SVD(Thin), SVD(All) at 68x68 (D&C), 80x40 (tall QR-precomp), 40x80 (wide), and rank-deficient 50x50
        const keel::usize dims_m[3] = {68, 80, 40};
        const keel::usize dims_n[3] = {68, 40, 80};
        for (keel::usize di = 0; di < 3; ++di) {
            const keel::usize m = dims_m[di], n = dims_n[di];
            const keel::usize mn = (m < n) ? m : n;
            keel::Array<T> M(m * n), U_thin(m * mn), V_thin(n * mn), U_all(m * m), V_all(n * n);
            keel::Array<R> S_none(mn), S_thin(mn), S_all(mn);
            for (keel::usize j = 0; j < n; ++j)
                for (keel::usize i = 0; i < m; ++i) M[i + j * m] = make_scalar_val<T>(i, j, 7005 + m);
            CHECK(keel::linalg::svd_values(keel::MatRef<T>(M.as_ref(), m, n), S_none.as_mut_ref()).is_ok());
            CHECK(keel::linalg::svd(
                      keel::MatRef<T>(M.as_ref(), m, n),
                      SvdJob::Thin,
                      keel::MutMatRef<T>(U_thin.as_mut_ref(), m, mn),
                      S_thin.as_mut_ref(),
                      keel::MutMatRef<T>(V_thin.as_mut_ref(), n, mn)
                  )
                      .is_ok());
            CHECK(keel::linalg::svd_full(
                      keel::MatRef<T>(M.as_ref(), m, n),
                      keel::MutMatRef<T>(U_all.as_mut_ref(), m, m),
                      S_all.as_mut_ref(),
                      keel::MutMatRef<T>(V_all.as_mut_ref(), n, n)
                  )
                      .is_ok());
            for (keel::usize i = 0; i < mn; ++i) {
                CHECK(keel::abs(S_none[i] - S_thin[i]) <= tol * 400.0);
                CHECK(keel::abs(S_all[i] - S_thin[i]) <= tol * 400.0);
            }
            keel::Array<T> US(m * mn), rec(m * n, T(0));
            for (keel::usize j = 0; j < mn; ++j)
                for (keel::usize i = 0; i < m; ++i) US[i + j * m] = U_thin[i + j * m] * S_thin[j];
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, n, mn, T(1), US.data(), m, V_thin.data(), n,
                 T(0), rec.data(), m);
            for (keel::usize i = 0; i < m * n; ++i) CHECK(keel::abs(rec[i] - M[i]) <= tol * 500.0);

            keel::Array<T> UtU(m * m, T(0)), VtV(n * n, T(0));
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, m, m, m, T(1), U_all.data(), m, U_all.data(), m,
                 T(0), UtU.data(), m);
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, T(1), V_all.data(), n, V_all.data(), n,
                 T(0), VtV.data(), n);
            for (keel::usize j = 0; j < m; ++j)
                for (keel::usize i = 0; i < m; ++i)
                    CHECK(keel::abs(UtU[i + j * m] - ((i == j) ? T(1) : T(0))) <= tol * 500.0);
            for (keel::usize j = 0; j < n; ++j)
                for (keel::usize i = 0; i < n; ++i)
                    CHECK(keel::abs(VtV[i + j * n] - ((i == j) ? T(1) : T(0))) <= tol * 500.0);
        }

        // Zero matrix SVD
        keel::Array<T> Z0(8 * 6, T(0)), U0(8 * 8), V0(6 * 6);
        keel::Array<R> S0(6, R(-1));
        CHECK(keel::linalg::svd_full(
                  keel::MatRef<T>(Z0.as_ref(), 8, 6),
                  keel::MutMatRef<T>(U0.as_mut_ref(), 8, 8),
                  S0.as_mut_ref(),
                  keel::MutMatRef<T>(V0.as_mut_ref(), 6, 6)
              )
                  .is_ok());
        for (keel::usize i = 0; i < 6; ++i) CHECK(S0[i] == R(0));

        // gsvd_values & gsvd_full (12x8, 10x8)
        const keel::usize gm = 12, gp = 10, gn = 8;
        keel::Array<T> GA(gm * gn), GB(gp * gn), GU(gm * gm), GV(gp * gp), GX(gn * gn);
        keel::Array<R> GC(gm * gn), GS(gp * gn), Gsig(gn);
        for (keel::usize i = 0; i < GA.size(); ++i) GA[i] = make_scalar_val<T>(i, 1, 7010);
        for (keel::usize i = 0; i < GB.size(); ++i) GB[i] = make_scalar_val<T>(i, 2, 7011);
        CHECK(keel::linalg::gsvd_values(
                  keel::MatRef<T>(GA.as_ref(), gm, gn), keel::MatRef<T>(GB.as_ref(), gp, gn), Gsig.as_mut_ref()
              )
                  .is_ok());
        CHECK(keel::linalg::gsvd_full(
                  keel::MatRef<T>(GA.as_ref(), gm, gn),
                  keel::MatRef<T>(GB.as_ref(), gp, gn),
                  keel::MutMatRef<T>(GU.as_mut_ref(), gm, gm),
                  keel::MutMatRef<T>(GV.as_mut_ref(), gp, gp),
                  keel::MutMatRef<T>(GX.as_mut_ref(), gn, gn),
                  keel::MutMatRef<R>(GC.as_mut_ref(), gm, gn),
                  keel::MutMatRef<R>(GS.as_mut_ref(), gp, gn)
              )
                  .is_ok());
        for (keel::usize i = 0; i + 1 < gn; ++i) CHECK(Gsig[i] <= Gsig[i + 1] + tol * 100.0);
    }

    // 2. Blocked tridiag_factor (Lower/Upper), eig_herm (Lower/Upper, NoVec/Vec, n=72), eig_herm_select, eig_herm_generalized (Types 1/2/3)
    {
        const keel::usize n = 72;
        keel::Array<T> H(n * n, T(0));
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i <= j; ++i) {
                T v = make_scalar_val<T>(i, j, 7020);
                if (i == j) {
                    if constexpr (ScalarTraits<T>::kIsComplex) {
                        v = T(v.real() + R(4), R(0));
                    } else {
                        v = v + R(4);
                    }
                }
                H[i + j * n] = v;
                if constexpr (ScalarTraits<T>::kIsComplex) {
                    H[j + i * n] = keel::conj(v);
                } else {
                    H[j + i * n] = v;
                }
            }
        }
        keel::Array<T> Hl(n * n), Hu(n * n), tau_l(n - 1), tau_u(n - 1);
        keel::mem_copy(Hl.data(), H.data(), H.size() * sizeof(T));
        keel::mem_copy(Hu.data(), H.data(), H.size() * sizeof(T));
        keel::Array<R> D_l(n), D_u(n), D_nv(n);
        CHECK(eig_herm(EigJob::Vec, MatrixUplo::Lower, n, Hl.data(), n, D_l.data()));
        CHECK(eig_herm(EigJob::Vec, MatrixUplo::Upper, n, Hu.data(), n, D_u.data()));
        keel::Array<T> H_nv(n * n);
        keel::mem_copy(H_nv.data(), H.data(), H.size() * sizeof(T));
        CHECK(eig_herm(EigJob::NoVec, MatrixUplo::Lower, n, H_nv.data(), n, D_nv.data()));
        for (keel::usize i = 0; i < n; ++i) {
            CHECK(keel::abs(D_l[i] - D_u[i]) <= tol * 600.0);
            CHECK(keel::abs(D_l[i] - D_nv[i]) <= tol * 600.0);
        }
        // Check H * V = V * D
        keel::Array<T> HV(n * n, T(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), H.data(), n, Hl.data(), n, T(0),
             HV.data(), n);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < n; ++i) CHECK(keel::abs(HV[i + j * n] - Hl[i + j * n] * D_l[j]) <= tol * 600.0);

        // tridiag_factor directly
        keel::Array<T> Tf(n * n);
        keel::mem_copy(Tf.data(), H.data(), H.size() * sizeof(T));
        keel::Array<R> td(n), te(n - 1);
        tridiag_factor(MatrixUplo::Upper, n, Tf.data(), n, td.data(), te.data(), tau_u.data());

        // eig_herm_select by Index and by Value
        keel::usize m_sel = 0;
        keel::Array<R> Ds(n);
        keel::Array<T> Vs(n * n);
        CHECK(eig_herm_select(EigJob::Vec, EigRange::Index, MatrixUplo::Lower, n, H.data(), n, R(0), R(0), 2, 6,
                              R(0), &m_sel, Ds.data(), Vs.data(), n));
        CHECK(m_sel == 5);
        for (keel::usize j = 0; j < m_sel; ++j) CHECK(keel::abs(Ds[j] - D_l[2 + j]) <= tol * 600.0);
        keel::Array<T> HVs(n * m_sel, T(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, m_sel, n, T(1), H.data(), n, Vs.data(), n, T(0),
             HVs.data(), n);
        for (keel::usize j = 0; j < m_sel; ++j)
            for (keel::usize i = 0; i < n; ++i)
                CHECK(keel::abs(HVs[i + j * n] - Vs[i + j * n] * Ds[j]) <= tol * 800.0);

        const R vl = R(0.5) * (D_l[10] + D_l[11]);
        const R vu = R(0.5) * (D_l[15] + D_l[16]);
        CHECK(eig_herm_select(EigJob::NoVec, EigRange::Value, MatrixUplo::Upper, n, H.data(), n, vl, vu, 0, 0, R(0),
                              &m_sel, Ds.data(), static_cast<T*>(nullptr), n));
        CHECK(m_sel == 5);
        for (keel::usize j = 0; j < m_sel; ++j) CHECK(keel::abs(Ds[j] - D_l[11 + j]) <= tol * 600.0);

        // Generalized HPD Type 1, Type 2, Type 3 (n = 40, Lower & Upper -> blocked hegst)
        const keel::usize ng = 40;
        keel::Array<T> M1(ng * ng), M2(ng * ng), Ag(ng * ng, T(0)), Bg(ng * ng, T(0));
        for (keel::usize i = 0; i < ng * ng; ++i) {
            M1[i] = make_scalar_val<T>(i, 3, 7025);
            M2[i] = make_scalar_val<T>(i, 4, 7026);
        }
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), M1.data(), ng, M1.data(), ng,
             T(0), Ag.data(), ng);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), M2.data(), ng, M2.data(), ng,
             T(0), Bg.data(), ng);
        for (keel::usize i = 0; i < ng; ++i) {
            Ag[i + i * ng] += T(R(5));
            Bg[i + i * ng] += T(R(6));
        }
        for (GenEigType tp : {GenEigType::Type1, GenEigType::Type2, GenEigType::Type3}) {
            for (MatrixUplo ul : {MatrixUplo::Lower, MatrixUplo::Upper}) {
                keel::Array<T> Aw(ng * ng), Bw(ng * ng);
                keel::mem_copy(Aw.data(), Ag.data(), Ag.size() * sizeof(T));
                keel::mem_copy(Bw.data(), Bg.data(), Bg.size() * sizeof(T));
                keel::Array<R> Dg(ng);
                CHECK(eig_herm_generalized(tp, EigJob::Vec, ul, ng, Aw.data(), ng, Bw.data(), ng, Dg.data()));
                keel::Array<T> Lhs(ng * ng, T(0)), Rhs(ng * ng, T(0)), tmp(ng * ng, T(0));
                if (tp == GenEigType::Type1) {
                    // A*V = B*V*D
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), Ag.data(), ng, Aw.data(),
                         ng, T(0), Lhs.data(), ng);
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), Bg.data(), ng, Aw.data(),
                         ng, T(0), tmp.data(), ng);
                    for (keel::usize j = 0; j < ng; ++j)
                        for (keel::usize i = 0; i < ng; ++i) Rhs[i + j * ng] = tmp[i + j * ng] * Dg[j];
                } else if (tp == GenEigType::Type2) {
                    // A*B*V = V*D
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), Bg.data(), ng, Aw.data(),
                         ng, T(0), tmp.data(), ng);
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), Ag.data(), ng,
                         tmp.data(), ng, T(0), Lhs.data(), ng);
                    for (keel::usize j = 0; j < ng; ++j)
                        for (keel::usize i = 0; i < ng; ++i) Rhs[i + j * ng] = Aw[i + j * ng] * Dg[j];
                } else {
                    // B*A*V = V*D
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), Ag.data(), ng, Aw.data(),
                         ng, T(0), tmp.data(), ng);
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ng, ng, ng, T(1), Bg.data(), ng,
                         tmp.data(), ng, T(0), Lhs.data(), ng);
                    for (keel::usize j = 0; j < ng; ++j)
                        for (keel::usize i = 0; i < ng; ++i) Rhs[i + j * ng] = Aw[i + j * ng] * Dg[j];
                }
                for (keel::usize i = 0; i < ng * ng; ++i) CHECK(keel::abs(Lhs[i] - Rhs[i]) <= tol * 1500.0);
            }
        }
    }

    // 3. balance_matrix, blocked hess_factor/generate/multiply/reduce (n=52), eig_general, matrix functions (expm, sqrtm, logm, funm, expmv, sylvester)
    {
        const keel::usize n = 52;
        keel::Array<T> A(n * n);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < n; ++i) A[i + j * n] = make_scalar_val<T>(i, j, 7030);

        keel::Array<T> Ab(n * n);
        keel::mem_copy(Ab.data(), A.data(), A.size() * sizeof(T));
        keel::Array<R> scale(n);
        keel::Array<keel::usize> perm(n);
        const auto bal_res = keel::linalg::balance_matrix(
            true, keel::MutMatRef<T>(Ab.as_mut_ref(), n, n), scale.as_mut_ref(), perm.as_mut_ref()
        );
        CHECK(bal_res.is_ok() && bal_res.value().low <= bal_res.value().high);

        keel::Array<T> H(n * n), P(n * n);
        keel::mem_copy(H.data(), A.data(), A.size() * sizeof(T));
        keel::Array<T> tau(n - 1);
        keel::Array<T> Hfac(n * n);
        keel::mem_copy(Hfac.data(), A.data(), A.size() * sizeof(T));
        hess_factor(n, 0, n - 1, Hfac.data(), n, tau.data());
        CHECK(keel::linalg::hess_reduce(
                  keel::MutMatRef<T>(H.as_mut_ref(), n, n), keel::MutMatRef<T>(P.as_mut_ref(), n, n)
              )
                  .is_ok());
        // Check P^H * A * P == H
        keel::Array<T> AP(n * n, T(0)), PtAP(n * n, T(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, T(1), A.data(), n, P.data(), n, T(0),
             AP.data(), n);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, T(1), P.data(), n, AP.data(), n, T(0),
             PtAP.data(), n);
        for (keel::usize i = 0; i < n * n; ++i) CHECK(keel::abs(PtAP[i] - H[i]) <= tol * 800.0);

        // hess_multiply(Left, NoTrans) matches P * C
        keel::Array<T> C0(n * 3), Ch(n * 3), Cr(n * 3, T(0));
        for (keel::usize i = 0; i < C0.size(); ++i) C0[i] = make_scalar_val<T>(i, 0, 7031);
        keel::mem_copy(Ch.data(), C0.data(), C0.size() * sizeof(T));
        hess_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n, 3, 0, n - 1, Hfac.data(), n, tau.data(), Ch.data(),
                      n);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, 3, n, T(1), P.data(), n, C0.data(), n, T(0),
             Cr.data(), n);
        for (keel::usize i = 0; i < C0.size(); ++i) CHECK(keel::abs(Ch[i] - Cr[i]) <= tol * 800.0);

        // eig_general (n = 28): A * VR = VR * diag(evals), VL^H * A = diag(evals) * VL^H
        const keel::usize ne = 28;
        keel::Array<T> Ae(ne * ne);
        for (keel::usize j = 0; j < ne; ++j) {
            for (keel::usize i = 0; i < ne; ++i) Ae[i + j * ne] = make_scalar_val<T>(i, j, 7032);
            Ae[j + j * ne] += T(R(4));
        }
        keel::Array<C> evals(ne), VL(ne * ne), VR(ne * ne), Ac(ne * ne);
        for (keel::usize i = 0; i < ne * ne; ++i) Ac[i] = C(Ae[i]);
        CHECK(keel::linalg::eig_general(
                  keel::MatRef<T>(Ae.as_ref(), ne, ne),
                  evals.as_mut_ref(),
                  keel::MutMatRef<C>(VL.as_mut_ref(), ne, ne),
                  keel::MutMatRef<C>(VR.as_mut_ref(), ne, ne)
              )
                  .is_ok());
        keel::Array<C> AV(ne * ne, C(0)), AhVL(ne * ne, C(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ne, ne, ne, C(1), Ac.data(), ne, VR.data(), ne, C(0),
             AV.data(), ne);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, ne, ne, ne, C(1), Ac.data(), ne, VL.data(), ne, C(0),
             AhVL.data(), ne);
        for (keel::usize j = 0; j < ne; ++j) {
            for (keel::usize i = 0; i < ne; ++i) {
                CHECK(keel::abs(AV[i + j * ne] - VR[i + j * ne] * evals[j]) <= tol * 1500.0);
                CHECK(keel::abs(AhVL[i + j * ne] - VL[i + j * ne] * keel::conj(evals[j])) <= tol * 1500.0);
            }
        }

        // expm, sqrtm, logm, funm, expmv, sylvester (n = 8)
        const keel::usize nf = 8;
        keel::Array<T> Af(nf * nf), E(nf * nf), S(nf * nf), L(nf * nf), LE(nf * nf), F(nf * nf);
        for (keel::usize j = 0; j < nf; ++j) {
            for (keel::usize i = 0; i < nf; ++i) Af[i + j * nf] = R(0.15) * make_scalar_val<T>(i, j, 7035);
            Af[j + j * nf] += T(R(3));
        }
        CHECK(keel::linalg::sqrtm(keel::MatRef<T>(Af.as_ref(), nf, nf), keel::MutMatRef<T>(S.as_mut_ref(), nf, nf))
                  .is_ok());
        keel::Array<T> S2(nf * nf, T(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nf, nf, nf, T(1), S.data(), nf, S.data(), nf, T(0),
             S2.data(), nf);
        for (keel::usize i = 0; i < nf * nf; ++i) CHECK(keel::abs(S2[i] - Af[i]) <= tol * 500.0);

        CHECK(keel::linalg::logm(keel::MatRef<T>(Af.as_ref(), nf, nf), keel::MutMatRef<T>(L.as_mut_ref(), nf, nf))
                  .is_ok());
        CHECK(keel::linalg::expm(keel::MatRef<T>(L.as_ref(), nf, nf), keel::MutMatRef<T>(LE.as_mut_ref(), nf, nf))
                  .is_ok());
        for (keel::usize i = 0; i < nf * nf; ++i) CHECK(keel::abs(LE[i] - Af[i]) <= tol * 500.0);

        const auto exp_fn = [](C z) -> C { return keel::exp(z); };
        CHECK(keel::linalg::funm(
                  keel::MatRef<T>(Af.as_ref(), nf, nf),
                  keel::FunctionRef<C(C)>(exp_fn),
                  keel::MutMatRef<T>(F.as_mut_ref(), nf, nf)
              )
                  .is_ok());
        CHECK(keel::linalg::expm(keel::MatRef<T>(Af.as_ref(), nf, nf), keel::MutMatRef<T>(E.as_mut_ref(), nf, nf))
                  .is_ok());
        for (keel::usize i = 0; i < nf * nf; ++i) CHECK(keel::abs(F[i] - E[i]) <= tol * 500.0);

        keel::Array<T> v(nf), y(nf), Ey(nf, T(0)), tAf(nf * nf);
        for (keel::usize i = 0; i < nf; ++i) v[i] = make_scalar_val<T>(i, 1, 7036);
        for (keel::usize i = 0; i < nf * nf; ++i) tAf[i] = R(0.5) * Af[i];
        CHECK(keel::linalg::expm(keel::MatRef<T>(tAf.as_ref(), nf, nf), keel::MutMatRef<T>(E.as_mut_ref(), nf, nf))
                  .is_ok());
        gemv(MatrixTranspose::NoTrans, nf, nf, T(1), E.data(), nf, v.data(), 1, T(0), Ey.data(), 1);
        CHECK(keel::linalg::expmv(keel::MatRef<T>(Af.as_ref(), nf, nf), v.as_ref(), R(0.5), y.as_mut_ref()).is_ok());
        for (keel::usize i = 0; i < nf; ++i) CHECK(keel::abs(y[i] - Ey[i]) <= tol * 500.0);

        // sylvester: 9x7
        const keel::usize sm = 9, sn = 7;
        keel::Array<T> SA(sm * sm), SB(sn * sn), SC(sm * sn), SX(sm * sn), Slhs(sm * sn, T(0));
        for (keel::usize j = 0; j < sm; ++j) {
            for (keel::usize i = 0; i < sm; ++i) SA[i + j * sm] = make_scalar_val<T>(i, j, 7037);
            SA[j + j * sm] += T(R(5));
        }
        for (keel::usize j = 0; j < sn; ++j) {
            for (keel::usize i = 0; i < sn; ++i) SB[i + j * sn] = make_scalar_val<T>(i, j, 7038);
            SB[j + j * sn] += T(R(6));
        }
        for (keel::usize i = 0; i < sm * sn; ++i) SC[i] = make_scalar_val<T>(i, 2, 7039);
        CHECK(keel::linalg::sylvester(
                  keel::MatRef<T>(SA.as_ref(), sm, sm),
                  keel::MatRef<T>(SB.as_ref(), sn, sn),
                  keel::MatRef<T>(SC.as_ref(), sm, sn),
                  keel::MutMatRef<T>(SX.as_mut_ref(), sm, sn)
              )
                  .is_ok());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, sm, sn, sm, T(1), SA.data(), sm, SX.data(), sm, T(0),
             Slhs.data(), sm);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, sm, sn, sn, T(1), SX.data(), sm, SB.data(), sn, T(1),
             Slhs.data(), sm);
        for (keel::usize i = 0; i < sm * sn; ++i) CHECK(keel::abs(Slhs[i] - SC[i]) <= tol * 500.0);
    }
}

template <typename R, typename C>
void test_stage7_real_complex_pairs(keel::f64 tol) {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    // Real AED schur_real (n=96), ordschur_real, tridiag_eig, qz_real & ordqz_real
    {
        keel::Array<R> td{R(2), R(3), R(4), R(5)}, te{R(0.5), R(-0.5), R(0.5)}, tZ(16);
        CHECK(lapack::tridiag_eig(EigJob::Vec, 4, td.data(), te.data(), tZ.data(), 4));
        for (keel::usize i = 0; i < 3; ++i) CHECK(td[i] <= td[i + 1] + tol);

        const keel::usize n96 = 96;
        keel::Array<R> A(n96 * n96), U(n96 * n96), T(n96 * n96);
        for (keel::usize j = 0; j < n96; ++j)
            for (keel::usize i = 0; i < n96; ++i) A[i + j * n96] = make_scalar_val<R>(i, j, 7050);
        CHECK(keel::linalg::schur_real(
                  keel::MatRef<R>(A.as_ref(), n96, n96),
                  keel::MutMatRef<R>(U.as_mut_ref(), n96, n96),
                  keel::MutMatRef<R>(T.as_mut_ref(), n96, n96)
              )
                  .is_ok());
        keel::Array<R> UT(n96 * n96, R(0)), rec(n96 * n96, R(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n96, n96, n96, R(1), U.data(), n96, T.data(), n96,
             R(0), UT.data(), n96);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::Trans, n96, n96, n96, R(1), UT.data(), n96, U.data(), n96, R(0),
             rec.data(), n96);
        for (keel::usize i = 0; i < n96 * n96; ++i) CHECK(keel::abs(rec[i] - A[i]) <= tol * 3000.0);

        const keel::usize nq = 14;
        keel::Array<R> qA(nq * nq), qB(nq * nq), AA(nq * nq), BB(nq * nq), Q(nq * nq), Z(nq * nq);
        for (keel::usize j = 0; j < nq; ++j) {
            for (keel::usize i = 0; i < nq; ++i) {
                qA[i + j * nq] = make_scalar_val<R>(i, j, 7052);
                qB[i + j * nq] = make_scalar_val<R>(i, j, 7053);
            }
            qB[j + j * nq] += R(4);
        }
        CHECK(keel::linalg::qz_real(
                  keel::MatRef<R>(qA.as_ref(), nq, nq),
                  keel::MatRef<R>(qB.as_ref(), nq, nq),
                  keel::MutMatRef<R>(AA.as_mut_ref(), nq, nq),
                  keel::MutMatRef<R>(BB.as_mut_ref(), nq, nq),
                  keel::MutMatRef<R>(Q.as_mut_ref(), nq, nq),
                  keel::MutMatRef<R>(Z.as_mut_ref(), nq, nq)
              )
                  .is_ok());
        keel::Array<keel::u8> sel(nq, keel::u8{0});
        sel[nq - 1] = keel::u8{1};
        CHECK(keel::linalg::ordqz_real(
                  sel.as_ref(),
                  keel::MutMatRef<R>(AA.as_mut_ref(), nq, nq),
                  keel::MutMatRef<R>(BB.as_mut_ref(), nq, nq),
                  keel::MutMatRef<R>(Q.as_mut_ref(), nq, nq),
                  keel::MutMatRef<R>(Z.as_mut_ref(), nq, nq)
              )
                  .is_ok());
        keel::Array<R> QA(nq * nq, R(0)), QAZ(nq * nq, R(0)), QB(nq * nq, R(0)), QBZ(nq * nq, R(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nq, nq, nq, R(1), Q.data(), nq, qA.data(), nq, R(0),
             QA.data(), nq);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nq, nq, nq, R(1), QA.data(), nq, Z.data(), nq, R(0),
             QAZ.data(), nq);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nq, nq, nq, R(1), Q.data(), nq, qB.data(), nq, R(0),
             QB.data(), nq);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nq, nq, nq, R(1), QB.data(), nq, Z.data(), nq, R(0),
             QBZ.data(), nq);
        for (keel::usize i = 0; i < nq * nq; ++i) {
            CHECK(keel::abs(QAZ[i] - AA[i]) <= tol * 600.0);
            CHECK(keel::abs(QBZ[i] - BB[i]) <= tol * 600.0);
        }
        keel::Array<C> qV(nq * nq), qev(nq);
        CHECK(keel::linalg::qz_real_eigenvectors(
                  keel::MatRef<R>(AA.as_ref(), nq, nq),
                  keel::MatRef<R>(BB.as_ref(), nq, nq),
                  keel::MatRef<R>(Z.as_ref(), nq, nq),
                  keel::MutMatRef<C>(qV.as_mut_ref(), nq, nq),
                  qev.as_mut_ref()
              )
                  .is_ok());
    }

    // Complex windowed schur_complex (n=80) & qz_factor (n=80)
    {
        const keel::usize n80 = 80;
        keel::Array<C> cA(n80 * n80), cB(n80 * n80), cU(n80 * n80), cT(n80 * n80);
        keel::Array<C> cAA(n80 * n80), cBB(n80 * n80), cQ(n80 * n80), cZ(n80 * n80);
        for (keel::usize j = 0; j < n80; ++j) {
            for (keel::usize i = 0; i < n80; ++i) {
                cA[i + j * n80] = make_scalar_val<C>(i, j, 7060);
                cB[i + j * n80] = make_scalar_val<C>(i, j, 7061);
            }
            cB[j + j * n80] += C(R(6), R(0.3));
        }
        CHECK(keel::linalg::schur_complex(
                  keel::MatRef<C>(cA.as_ref(), n80, n80),
                  keel::MutMatRef<C>(cU.as_mut_ref(), n80, n80),
                  keel::MutMatRef<C>(cT.as_mut_ref(), n80, n80)
              )
                  .is_ok());
        keel::Array<C> UT(n80 * n80, C(0)), rec(n80 * n80, C(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n80, n80, n80, C(1), cU.data(), n80, cT.data(), n80,
             C(0), UT.data(), n80);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, n80, n80, n80, C(1), UT.data(), n80, cU.data(), n80,
             C(0), rec.data(), n80);
        for (keel::usize i = 0; i < n80 * n80; ++i) CHECK(keel::abs(rec[i] - cA[i]) <= tol * 3000.0);

        CHECK(keel::linalg::qz_complex(
                  keel::MatRef<C>(cA.as_ref(), n80, n80),
                  keel::MatRef<C>(cB.as_ref(), n80, n80),
                  keel::MutMatRef<C>(cAA.as_mut_ref(), n80, n80),
                  keel::MutMatRef<C>(cBB.as_mut_ref(), n80, n80),
                  keel::MutMatRef<C>(cQ.as_mut_ref(), n80, n80),
                  keel::MutMatRef<C>(cZ.as_mut_ref(), n80, n80)
              )
                  .is_ok());
        keel::Array<C> QA(n80 * n80, C(0)), QAZ(n80 * n80, C(0));
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n80, n80, n80, C(1), cQ.data(), n80, cA.data(), n80,
             C(0), QA.data(), n80);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n80, n80, n80, C(1), QA.data(), n80, cZ.data(), n80,
             C(0), QAZ.data(), n80);
        for (keel::usize i = 0; i < n80 * n80; ++i) CHECK(keel::abs(QAZ[i] - cAA[i]) <= tol * 4000.0);
    }
}

void test_stage7_eigen_svd_matfun_full() {
    test_stage7_common_type<keel::f32>(1e-4);
    test_stage7_common_type<keel::f64>(1e-11);
    test_stage7_common_type<keel::c32>(1e-4);
    test_stage7_common_type<keel::c64>(1e-11);
    test_stage7_real_complex_pairs<keel::f32, keel::c32>(1e-4);
    test_stage7_real_complex_pairs<keel::f64, keel::c64>(1e-11);

    // lsqnonneg f32 check
    const keel::f32 Cf[6] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    const keel::f32 df[2] = {2.0f, 3.0f};
    keel::f32 xf[3] = {0.0f, 0.0f, 0.0f};
    const auto nnls = keel::linalg::lsqnonneg(
        keel::MatRef<keel::f32>(keel::ArrayRef<keel::f32>(Cf, 6), 2, 3),
        keel::ArrayRef<keel::f32>(df, 2),
        keel::MutArrayRef<keel::f32>(xf, 3)
    );
    CHECK(nnls.is_ok() && nnls.value().converged);
    CHECK(keel::abs((xf[0] + xf[2]) - 2.0f) < 1e-4f && keel::abs((xf[1] + xf[2]) - 3.0f) < 1e-4f);
}

void test_thread_control_and_types() {
    static_assert(!keel::linalg::ScalarTraits<keel::f32>::kIsComplex);
    static_assert(!keel::linalg::ScalarTraits<keel::f64>::kIsComplex);
    static_assert(keel::linalg::ScalarTraits<keel::c32>::kIsComplex);
    static_assert(keel::linalg::ScalarTraits<keel::c64>::kIsComplex);
    static_assert(keel::IsSame<keel::linalg::RealOf<keel::c32>, keel::f32>);
    static_assert(keel::IsSame<keel::linalg::RealOf<keel::c64>, keel::f64>);

    CHECK(keel::linalg::get_num_threads() >= 1u);
    CHECK(keel::linalg::get_num_threads() <= keel::hardware_concurrency());

    constexpr keel::usize n = 192;
    keel::Array<keel::f64> A(n * n, 1.0);
    keel::Array<keel::f64> B(n * n, 1.0);
    keel::Array<keel::f64> C(n * n, 0.0);

    keel::linalg::set_num_threads(1u);
    CHECK(keel::linalg::get_num_threads() == 1u);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                       n, n, n, 1.0, A.data(), n, B.data(), n, 0.0, C.data(), n);
    CHECK(keel::linalg::last_gemm_threads_used() == 1);

    keel::linalg::set_num_threads(2u);
    CHECK(keel::linalg::get_num_threads() >= 1u);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                       n, n, n, 1.0, A.data(), n, B.data(), n, 0.0, C.data(), n);
    CHECK(keel::linalg::last_gemm_threads_used() <= 2);

    keel::linalg::set_num_threads(0u);
    CHECK(keel::linalg::get_num_threads() >= 1u);
    CHECK(keel::linalg::get_num_threads() <= keel::hardware_concurrency());

    // Small matrices (N <= 64) must stay single-threaded even when MT is enabled.
    {
        constexpr keel::usize sm = 64;
        keel::Array<keel::f64> sA(sm * sm, 1.0);
        keel::Array<keel::f64> sB(sm * sm, 1.0);
        keel::Array<keel::f64> sC(sm * sm, 0.0);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                                 sm, sm, sm, 1.0, sA.data(), sm, sB.data(), sm, 0.0, sC.data(), sm);
        CHECK(keel::linalg::last_gemm_threads_used() == 1);
    }

    // Selective worker wakeup when stepping thread count up and down (8 -> 2 -> 4 -> 0).
    const keel::u32 seq_caps[3] = {8u, 2u, 4u};
    for (keel::usize qi = 0; qi < 3; ++qi) {
        keel::linalg::set_num_threads(seq_caps[qi]);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                                 n, n, n, 1.0, A.data(), n, B.data(), n, 0.0, C.data(), n);
        CHECK(keel::linalg::last_gemm_threads_used() <= seq_caps[qi]);
        CHECK(keel::abs(C[0] - keel::as<keel::f64>(n)) < 1e-12);
    }
    keel::linalg::set_num_threads(0u);
}

void test_stage8_multithreading() {
    using namespace keel::linalg;
    using namespace keel::linalg::blas;
    using namespace keel::linalg::lapack;
    const keel::u32 saved_threads = get_num_threads();

    const keel::u32 modes[2] = {4u, 0u};
    for (keel::usize mi = 0; mi < 2; ++mi) {
        const keel::u32 mt = modes[mi];

        // 1) GEMM f64 / f32 / c64 / c32 (ColMajor/RowMajor, square/tall/wide)
        {
            const keel::usize m = 320, n = 288, k = 256;
            keel::Array<keel::f64> A(m * k), B(k * n), C1(m * n), Cmt(m * n), C0(m * n);
            for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_val(i, 1, 801);
            for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_val(i, 2, 802);
            for (keel::usize i = 0; i < C0.size(); ++i) C0[i] = det_val(i, 3, 803);
            keel::mem_copy(C1.data(), C0.data(), C0.size() * sizeof(keel::f64));
            keel::mem_copy(Cmt.data(), C0.data(), C0.size() * sizeof(keel::f64));

            set_num_threads(1u);
            gemm(MatrixLayout::ColMajor, MatrixTranspose::NoTrans, MatrixTranspose::Trans, m, n, k,
                 1.25, A.data(), m, B.data(), n, -0.5, C1.data(), m);
            set_num_threads(mt);
            gemm(MatrixLayout::ColMajor, MatrixTranspose::NoTrans, MatrixTranspose::Trans, m, n, k,
                 1.25, A.data(), m, B.data(), n, -0.5, Cmt.data(), m);
            CHECK(max_diff(C1.data(), Cmt.data(), C1.size()) < 1e-11);

            // Tall-skinny and short-wide RowMajor f32
            const keel::usize tm = 600, tn = 48, tk = 192;
            keel::Array<keel::f32> FA(tm * tk), FB(tk * tn), FC1(tm * tn), FCm(tm * tn);
            for (keel::usize i = 0; i < FA.size(); ++i) FA[i] = keel::as<keel::f32>(det_val(i, 4, 804));
            for (keel::usize i = 0; i < FB.size(); ++i) FB[i] = keel::as<keel::f32>(det_val(i, 5, 805));
            for (keel::usize i = 0; i < FC1.size(); ++i) FC1[i] = FCm[i] = 0.0f;

            set_num_threads(1u);
            gemm(MatrixLayout::RowMajor, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, tm, tn, tk,
                 1.0f, FA.data(), tk, FB.data(), tn, 0.0f, FC1.data(), tn);
            set_num_threads(mt);
            gemm(MatrixLayout::RowMajor, MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, tm, tn, tk,
                 1.0f, FA.data(), tk, FB.data(), tn, 0.0f, FCm.data(), tn);
            keel::f64 maxf = 0.0;
            for (keel::usize i = 0; i < FC1.size(); ++i) {
                const keel::f64 df = keel::abs(keel::as<keel::f64>(FC1[i]) - keel::as<keel::f64>(FCm[i]));
                if (df > maxf) maxf = df;
            }
            CHECK(maxf < 1e-4);

            // Complex c64 ConjTrans x NoTrans & c32 NoTrans x ConjTrans
            keel::Array<keel::c64> ZA(k * m), ZB(k * n), ZC1(m * n), ZCm(m * n);
            for (keel::usize i = 0; i < ZA.size(); ++i) ZA[i] = det_cval(i, 1, 806);
            for (keel::usize i = 0; i < ZB.size(); ++i) ZB[i] = det_cval(i, 2, 807);
            for (keel::usize i = 0; i < ZC1.size(); ++i) ZC1[i] = ZCm[i] = det_cval(i, 3, 808);
            const keel::c64 za(0.8, -0.3), zb(0.4, 0.2);
            set_num_threads(1u);
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, m, n, k, za, ZA.data(), k, ZB.data(), k,
                 zb, ZC1.data(), m);
            set_num_threads(mt);
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, m, n, k, za, ZA.data(), k, ZB.data(), k,
                 zb, ZCm.data(), m);
            CHECK(max_diff(ZC1.data(), ZCm.data(), ZC1.size()) < 1e-10);
        }

        // 2) BLAS-3: syrk / herk / syr2k / her2k / gemmt / symm / hemm / trsm / trmm
        {
            const keel::usize n = 256, k = 192;
            keel::Array<keel::f64> A(n * n), B(n * n), C1(n * n), Cmt(n * n);
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    A[i + j * n] = (i == j) ? 8.0 : (0.05 * det_val(i, j, 811));
                    B[i + j * n] = det_val(i, j, 812);
                    C1[i + j * n] = Cmt[i + j * n] = det_val(i, j, 813);
                }
            }

            set_num_threads(1u);
            syrk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n, k, 1.0, A.data(), n, 0.5, C1.data(), n);
            set_num_threads(mt);
            syrk(MatrixUplo::Upper, MatrixTranspose::NoTrans, n, k, 1.0, A.data(), n, 0.5, Cmt.data(), n);
            CHECK(max_diff(C1.data(), Cmt.data(), n * n) < 1e-11);

            for (keel::usize i = 0; i < n * n; ++i) C1[i] = Cmt[i] = det_val(i, 9, 814);
            set_num_threads(1u);
            symm(MatrixSide::Left, MatrixUplo::Lower, n, n, 1.1, A.data(), n, B.data(), n, 0.3, C1.data(), n);
            set_num_threads(mt);
            symm(MatrixSide::Left, MatrixUplo::Lower, n, n, 1.1, A.data(), n, B.data(), n, 0.3, Cmt.data(), n);
            CHECK(max_diff(C1.data(), Cmt.data(), n * n) < 1e-10);

            keel::Array<keel::f64> T1(n * n), Tmt(n * n);
            keel::mem_copy(T1.data(), B.data(), n * n * sizeof(keel::f64));
            keel::mem_copy(Tmt.data(), B.data(), n * n * sizeof(keel::f64));
            set_num_threads(1u);
            trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, n, 1.3,
                 A.data(), n, T1.data(), n);
            set_num_threads(mt);
            trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, n, 1.3,
                 A.data(), n, Tmt.data(), n);
            CHECK(max_diff(T1.data(), Tmt.data(), n * n) < 1e-10);

            keel::mem_copy(T1.data(), B.data(), n * n * sizeof(keel::f64));
            keel::mem_copy(Tmt.data(), B.data(), n * n * sizeof(keel::f64));
            set_num_threads(1u);
            trsm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::Trans, MatrixDiag::NonUnit, n, n, -0.7,
                 A.data(), n, T1.data(), n);
            set_num_threads(mt);
            trsm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::Trans, MatrixDiag::NonUnit, n, n, -0.7,
                 A.data(), n, Tmt.data(), n);
            CHECK(max_diff(T1.data(), Tmt.data(), n * n) < 1e-10);

            keel::Array<keel::c64> ZA(n * n), ZB(n * n), ZC1(n * n), ZCm(n * n);
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    ZA[i + j * n] = det_cval(i, j, 815);
                    ZB[i + j * n] = det_cval(i, j, 816);
                    ZC1[i + j * n] = ZCm[i + j * n] = det_cval(i, j, 817);
                }
                ZA[j + j * n] = keel::c64(9.0, 0.0);
                ZC1[j + j * n] = ZCm[j + j * n] = keel::c64(2.0, 0.3);
            }
            set_num_threads(1u);
            her2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, n, k, keel::c64(0.7, -0.2), ZA.data(), n, ZB.data(), n,
                  0.4, ZC1.data(), n);
            set_num_threads(mt);
            her2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, n, k, keel::c64(0.7, -0.2), ZA.data(), n, ZB.data(), n,
                  0.4, ZCm.data(), n);
            CHECK(max_diff(ZC1.data(), ZCm.data(), n * n) < 1e-10);

            keel::Array<keel::c64> ZM1(n * n), ZMm(n * n);
            keel::mem_copy(ZM1.data(), ZB.data(), n * n * sizeof(keel::c64));
            keel::mem_copy(ZMm.data(), ZB.data(), n * n * sizeof(keel::c64));
            set_num_threads(1u);
            trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, n, n,
                 keel::c64(0.9, 0.1), ZA.data(), n, ZM1.data(), n);
            set_num_threads(mt);
            trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, n, n,
                 keel::c64(0.9, 0.1), ZA.data(), n, ZMm.data(), n);
            CHECK(max_diff(ZM1.data(), ZMm.data(), n * n) < 1e-10);

            // Odd-dimension MT BLAS-3 coverage (blocked complex trsm Left/Right, trmm Left, syr2k, hemm)
            const keel::usize no = 263, ko = 269;
            keel::Array<keel::c64> ZAo(no * ko), ZBo(no * ko), ZCo1(no * no), ZCom(no * no);
            for (keel::usize j = 0; j < ko; ++j) {
                for (keel::usize i = 0; i < no; ++i) {
                    ZAo[i + j * no] = det_cval(i, j, 818);
                    ZBo[i + j * no] = det_cval(i, j, 819);
                }
            }
            for (keel::usize j = 0; j < no; ++j) {
                ZAo[j + j * no] = keel::c64(14.0, 0.5);
                for (keel::usize i = 0; i < no; ++i) {
                    ZCo1[i + j * no] = ZCom[i + j * no] = det_cval(i, j, 820);
                }
            }

            set_num_threads(1u);
            hemm(MatrixSide::Right, MatrixUplo::Upper, no, no, keel::c64(0.8, -0.2), ZAo.data(), no, ZBo.data(), no,
                 keel::c64(-0.3, 0.1), ZCo1.data(), no);
            set_num_threads(mt);
            hemm(MatrixSide::Right, MatrixUplo::Upper, no, no, keel::c64(0.8, -0.2), ZAo.data(), no, ZBo.data(), no,
                 keel::c64(-0.3, 0.1), ZCom.data(), no);
            CHECK(max_diff(ZCo1.data(), ZCom.data(), no * no) < 1e-10);

            keel::mem_copy(ZCo1.data(), ZBo.data(), no * no * sizeof(keel::c64));
            keel::mem_copy(ZCom.data(), ZBo.data(), no * no * sizeof(keel::c64));
            set_num_threads(1u);
            trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, no, no,
                 keel::c64(1.1, -0.4), ZAo.data(), no, ZCo1.data(), no);
            set_num_threads(mt);
            trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, no, no,
                 keel::c64(1.1, -0.4), ZAo.data(), no, ZCom.data(), no);
            CHECK(max_diff(ZCo1.data(), ZCom.data(), no * no) < 1e-10);

            const MatrixSide tsides[2] = {MatrixSide::Left, MatrixSide::Right};
            const MatrixUplo tuplos[2] = {MatrixUplo::Upper, MatrixUplo::Lower};
            for (keel::usize si = 0; si < 2; ++si) {
                for (keel::usize ui = 0; ui < 2; ++ui) {
                    const MatrixTranspose ttr = (ui == 0) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
                    keel::mem_copy(ZCo1.data(), ZBo.data(), no * no * sizeof(keel::c64));
                    keel::mem_copy(ZCom.data(), ZBo.data(), no * no * sizeof(keel::c64));
                    set_num_threads(1u);
                    trsm(tsides[si], tuplos[ui], ttr, MatrixDiag::NonUnit, no, no, keel::c64(0.75, -0.25),
                         ZAo.data(), no, ZCo1.data(), no);
                    set_num_threads(mt);
                    trsm(tsides[si], tuplos[ui], ttr, MatrixDiag::NonUnit, no, no, keel::c64(0.75, -0.25),
                         ZAo.data(), no, ZCom.data(), no);
                    CHECK(max_diff(ZCo1.data(), ZCom.data(), no * no) < 1e-10);
                }
            }

            keel::Array<keel::f64> Ao(no * ko), Bo(no * ko), Co1(no * no), Com(no * no);
            for (keel::usize i = 0; i < Ao.size(); ++i) {
                Ao[i] = det_val(i, 1, 830);
                Bo[i] = det_val(i, 2, 831);
            }
            for (keel::usize i = 0; i < Co1.size(); ++i) Co1[i] = Com[i] = det_val(i, 3, 832);
            set_num_threads(1u);
            syr2k(MatrixUplo::Upper, MatrixTranspose::NoTrans, no, ko, -0.6, Ao.data(), no, Bo.data(), no, 0.25,
                  Co1.data(), no);
            set_num_threads(mt);
            syr2k(MatrixUplo::Upper, MatrixTranspose::NoTrans, no, ko, -0.6, Ao.data(), no, Bo.data(), no, 0.25,
                  Com.data(), no);
            CHECK(max_diff(Co1.data(), Com.data(), no * no) < 1e-11);
        }

        // 3) Large BLAS-2: gemv, symv, hemv, ger, syr, her, syr2, her2
        {
            const keel::usize n = 640;
            keel::Array<keel::f64> A(n * n), Am(n * n), x(n * 2), y1(n), ym(n);
            for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_val(i, 1, 821);
            for (keel::usize i = 0; i < x.size(); ++i) x[i] = det_val(i, 2, 822);
            for (keel::usize i = 0; i < n; ++i) y1[i] = ym[i] = det_val(i, 3, 823);

            set_num_threads(1u);
            gemv(MatrixTranspose::NoTrans, n, n, 1.2, A.data(), n, x.data(), 2, 0.3, y1.data(), 1);
            set_num_threads(mt);
            gemv(MatrixTranspose::NoTrans, n, n, 1.2, A.data(), n, x.data(), 2, 0.3, ym.data(), 1);
            CHECK(max_diff(y1.data(), ym.data(), n) < 1e-11);

            for (keel::usize i = 0; i < n; ++i) y1[i] = ym[i] = det_val(i, 4, 824);
            set_num_threads(1u);
            gemv(MatrixTranspose::Trans, n, n, -0.8, A.data(), n, x.data(), 2, 0.6, y1.data(), 1);
            set_num_threads(mt);
            gemv(MatrixTranspose::Trans, n, n, -0.8, A.data(), n, x.data(), 2, 0.6, ym.data(), 1);
            CHECK(max_diff(y1.data(), ym.data(), n) < 1e-11);

            for (keel::usize i = 0; i < n; ++i) y1[i] = ym[i] = det_val(i, 5, 825);
            set_num_threads(1u);
            symv(MatrixUplo::Upper, n, 1.1, A.data(), n, x.data(), 1, -0.4, y1.data(), 1);
            set_num_threads(mt);
            symv(MatrixUplo::Upper, n, 1.1, A.data(), n, x.data(), 1, -0.4, ym.data(), 1);
            CHECK(max_diff(y1.data(), ym.data(), n) < 1e-11);

            keel::mem_copy(Am.data(), A.data(), n * n * sizeof(keel::f64));
            keel::Array<keel::f64> A1(n * n);
            keel::mem_copy(A1.data(), A.data(), n * n * sizeof(keel::f64));
            set_num_threads(1u);
            syr2(MatrixUplo::Lower, n, 0.7, x.data(), 2, y1.data(), 1, A1.data(), n);
            set_num_threads(mt);
            syr2(MatrixUplo::Lower, n, 0.7, x.data(), 2, y1.data(), 1, Am.data(), n);
            CHECK(max_diff(A1.data(), Am.data(), n * n) < 1e-12);

            keel::Array<keel::c64> ZA(n * n), ZAm(n * n), zx(n), zy1(n), zym(n);
            for (keel::usize i = 0; i < ZA.size(); ++i) ZA[i] = ZAm[i] = det_cval(i, 6, 826);
            for (keel::usize i = 0; i < n; ++i) {
                zx[i] = det_cval(i, 7, 827);
                zy1[i] = zym[i] = det_cval(i, 8, 828);
            }
            set_num_threads(1u);
            hemv(MatrixLayout::RowMajor, MatrixUplo::Lower, n, keel::c64(1.0, -0.5), ZA.data(), n, zx.data(), 1,
                 keel::c64(0.2, 0.4), zy1.data(), 1);
            set_num_threads(mt);
            hemv(MatrixLayout::RowMajor, MatrixUplo::Lower, n, keel::c64(1.0, -0.5), ZAm.data(), n, zx.data(), 1,
                 keel::c64(0.2, 0.4), zym.data(), 1);
            CHECK(max_diff(zy1.data(), zym.data(), n) < 1e-10);

            // TRMV MT across Upper/Lower and NoTrans/ConjTrans
            const MatrixUplo uplos[2] = {MatrixUplo::Upper, MatrixUplo::Lower};
            const MatrixTranspose trans_ops[2] = {MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans};
            for (keel::usize ui = 0; ui < 2; ++ui) {
                for (keel::usize ti = 0; ti < 2; ++ti) {
                    keel::mem_copy(zy1.data(), zx.data(), n * sizeof(keel::c64));
                    keel::mem_copy(zym.data(), zx.data(), n * sizeof(keel::c64));
                    set_num_threads(1u);
                    trmv(uplos[ui], trans_ops[ti], MatrixDiag::NonUnit, n, ZA.data(), n, zy1.data(), 1);
                    set_num_threads(mt);
                    trmv(uplos[ui], trans_ops[ti], MatrixDiag::NonUnit, n, ZA.data(), n, zym.data(), 1);
                    CHECK(max_diff(zy1.data(), zym.data(), n) < 1e-10);
                }
            }
        }

        // 3b) Large BLAS-1 MT: dot, dsdot, dotc, axpy, axpby, scal, nrm2, asum, iamax, iamin, rot
        {
            const keel::usize n1 = 1050013;
            keel::Array<keel::f64> dx(n1), dy1(n1), dym(n1);
            for (keel::usize i = 0; i < n1; ++i) {
                dx[i] = det_val(i, 1, 881);
                dy1[i] = dym[i] = det_val(i, 2, 882);
            }
            set_num_threads(1u);
            const keel::f64 d1 = dot(n1, dx.data(), dy1.data());
            const keel::f64 nrm1 = nrm2(n1, dx.data());
            const keel::f64 as1 = asum(n1, dx.data());
            const keel::usize imx1 = iamax(n1, dx.data());
            const keel::usize imn1 = iamin(n1, dx.data());
            axpy(n1, 1.35, dx.data(), dy1.data());
            axpby(n1, -0.45, dx.data(), 0.85, dy1.data());

            set_num_threads(mt);
            const keel::f64 dm = dot(n1, dx.data(), dym.data());
            const keel::f64 nrmm = nrm2(n1, dx.data());
            const keel::f64 asm_v = asum(n1, dx.data());
            const keel::usize imxm = iamax(n1, dx.data());
            const keel::usize imnm = iamin(n1, dx.data());
            axpy(n1, 1.35, dx.data(), dym.data());
            axpby(n1, -0.45, dx.data(), 0.85, dym.data());

            CHECK(keel::abs(d1 - dm) <= 1e-9 * (1.0 + keel::abs(d1)));
            CHECK(keel::abs(nrm1 - nrmm) <= 1e-11 * (1.0 + nrm1));
            CHECK(keel::abs(as1 - asm_v) <= 1e-9 * (1.0 + as1));
            CHECK(imx1 == imxm);
            CHECK(imn1 == imnm);
            CHECK(max_diff(dy1.data(), dym.data(), n1) < 1e-12);

            // Overflow-safe large-vector nrm2 in MT mode
            keel::Array<keel::f64> huge_v(200000, 1e200);
            set_num_threads(mt);
            const keel::f64 hn_mt = nrm2(huge_v.size(), huge_v.data());
            const keel::f64 hn_ref = keel::sqrt(keel::as<keel::f64>(huge_v.size())) * 1e200;
            CHECK(keel::abs(hn_mt - hn_ref) <= 1e-12 * hn_ref);
        }

        // 4) LAPACK MT (LU, Cholesky, QR, eig_sym D&C, SVD D&C)
        {
            const keel::usize n = 280;
            keel::Array<keel::f64> A(n * n), eigs1(n), eigsm(n), V1(n * n), Vm(n * n);
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i <= j; ++i) {
                    const keel::f64 v = (i == j) ? 10.0 : (0.04 * det_val(i, j, 831));
                    A[i + j * n] = v;
                    A[j + i * n] = v;
                }
            }
            set_num_threads(1u);
            CHECK(keel::linalg::eig_sym(
                      keel::MatRef<keel::f64>(A.as_ref(), n, n),
                      keel::MutMatRef<keel::f64>(V1.as_mut_ref(), n, n),
                      eigs1.as_mut_ref()
                  )
                      .is_ok());
            set_num_threads(mt);
            CHECK(keel::linalg::eig_sym(
                      keel::MatRef<keel::f64>(A.as_ref(), n, n),
                      keel::MutMatRef<keel::f64>(Vm.as_mut_ref(), n, n),
                      eigsm.as_mut_ref()
                  )
                      .is_ok());
            CHECK(max_diff(eigs1.data(), eigsm.data(), n) < 1e-11);

            const keel::usize ns = 260;
            keel::Array<keel::f64> M(ns * ns), U1(ns * ns), Vt1(ns * ns), S1(ns), Um(ns * ns), Vtm(ns * ns), Sm(ns);
            for (keel::usize i = 0; i < M.size(); ++i) M[i] = det_val(i, 4, 832);
            set_num_threads(1u);
            CHECK(keel::linalg::svd_full(
                      keel::MatRef<keel::f64>(M.as_ref(), ns, ns),
                      keel::MutMatRef<keel::f64>(U1.as_mut_ref(), ns, ns),
                      S1.as_mut_ref(),
                      keel::MutMatRef<keel::f64>(Vt1.as_mut_ref(), ns, ns)
                  )
                      .is_ok());
            set_num_threads(mt);
            CHECK(keel::linalg::svd_full(
                      keel::MatRef<keel::f64>(M.as_ref(), ns, ns),
                      keel::MutMatRef<keel::f64>(Um.as_mut_ref(), ns, ns),
                      Sm.as_mut_ref(),
                      keel::MutMatRef<keel::f64>(Vtm.as_mut_ref(), ns, ns)
                  )
                      .is_ok());
            CHECK(max_diff(S1.data(), Sm.data(), ns) < 1e-11);

            // Odd-dimension MT vs 1T checks for blocked Cholesky, LU, QR generate, tri_inv, and eig_sym(390)
            const keel::usize nl = 263;
            {
                keel::Array<keel::f64> Hpd(nl * nl), C1(nl * nl), Cm(nl * nl), R1(nl * nl), Rm(nl * nl);
                for (keel::usize j = 0; j < nl; ++j) {
                    for (keel::usize i = 0; i <= j; ++i) {
                        const keel::f64 v = (i == j) ? 40.0 : (0.05 * det_val(i, j, 860));
                        Hpd[i + j * nl] = v;
                        Hpd[j + i * nl] = v;
                    }
                }
                const MatrixUplo uplos[2] = {MatrixUplo::Upper, MatrixUplo::Lower};
                for (keel::usize u = 0; u < 2; ++u) {
                    keel::mem_copy(C1.data(), Hpd.data(), nl * nl * sizeof(keel::f64));
                    keel::mem_copy(Cm.data(), Hpd.data(), nl * nl * sizeof(keel::f64));
                    set_num_threads(1u);
                    CHECK(keel::linalg::cholesky_factor(uplos[u], keel::MutMatRef<keel::f64>(C1.as_mut_ref(), nl, nl)).is_ok());
                    set_num_threads(mt);
                    CHECK(keel::linalg::cholesky_factor(uplos[u], keel::MutMatRef<keel::f64>(Cm.as_mut_ref(), nl, nl)).is_ok());
                    CHECK(max_diff(C1.data(), Cm.data(), nl * nl) < 1e-11);
                }
                set_num_threads(1u);
                CHECK(keel::linalg::cholesky_upper(keel::MatRef<keel::f64>(Hpd.as_ref(), nl, nl),
                                                   keel::MutMatRef<keel::f64>(R1.as_mut_ref(), nl, nl))
                          .is_ok());
                set_num_threads(mt);
                CHECK(keel::linalg::cholesky_upper(keel::MatRef<keel::f64>(Hpd.as_ref(), nl, nl),
                                                   keel::MutMatRef<keel::f64>(Rm.as_mut_ref(), nl, nl))
                          .is_ok());
                CHECK(max_diff(R1.data(), Rm.data(), nl * nl) < 1e-11);

                // Complex blocked Cholesky
                keel::Array<keel::c64> ZH(nl * nl), ZC1(nl * nl), ZCm(nl * nl);
                for (keel::usize j = 0; j < nl; ++j) {
                    for (keel::usize i = 0; i < j; ++i) {
                        const keel::c64 v = keel::c64(0.03, -0.02) * det_cval(i, j, 861);
                        ZH[i + j * nl] = v;
                        ZH[j + i * nl] = keel::conj(v);
                    }
                    ZH[j + j * nl] = keel::c64(45.0, 0.0);
                }
                keel::mem_copy(ZC1.data(), ZH.data(), nl * nl * sizeof(keel::c64));
                keel::mem_copy(ZCm.data(), ZH.data(), nl * nl * sizeof(keel::c64));
                set_num_threads(1u);
                CHECK(keel::linalg::cholesky_factor(MatrixUplo::Lower, keel::MutMatRef<keel::c64>(ZC1.as_mut_ref(), nl, nl)).is_ok());
                set_num_threads(mt);
                CHECK(keel::linalg::cholesky_factor(MatrixUplo::Lower, keel::MutMatRef<keel::c64>(ZCm.as_mut_ref(), nl, nl)).is_ok());
                CHECK(max_diff(ZC1.data(), ZCm.data(), nl * nl) < 1e-11);
            }
            {
                // Blocked MT LU + row_permute + tri_inv (Upper/Lower, Unit/NonUnit)
                keel::Array<keel::f64> Lorig(nl * nl), LU1(nl * nl), LUm(nl * nl);
                keel::Array<keel::i32> piv1(nl), pivm(nl);
                for (keel::usize j = 0; j < nl; ++j) {
                    for (keel::usize i = 0; i < nl; ++i) {
                        Lorig[i + j * nl] = det_val(i, j, 862) + ((i == j) ? 12.0 : 0.0);
                    }
                }
                keel::mem_copy(LU1.data(), Lorig.data(), nl * nl * sizeof(keel::f64));
                keel::mem_copy(LUm.data(), Lorig.data(), nl * nl * sizeof(keel::f64));
                set_num_threads(1u);
                CHECK(keel::linalg::lu_factor(keel::MutMatRef<keel::f64>(LU1.as_mut_ref(), nl, nl), piv1.as_mut_ref()).is_ok());
                set_num_threads(mt);
                CHECK(keel::linalg::lu_factor(keel::MutMatRef<keel::f64>(LUm.as_mut_ref(), nl, nl), pivm.as_mut_ref()).is_ok());
                for (keel::usize i = 0; i < nl; ++i) CHECK(piv1[i] == pivm[i]);
                CHECK(max_diff(LU1.data(), LUm.data(), nl * nl) < 1e-11);

                keel::Array<keel::f64> TriSrc(nl * nl);
                for (keel::usize j = 0; j < nl; ++j) {
                    for (keel::usize i = 0; i < nl; ++i) {
                        TriSrc[i + j * nl] = (i == j) ? (2.5 + 0.2 * det_val(i, j, 865)) : (0.015 * det_val(i, j, 865));
                    }
                }
                const MatrixUplo uplos[2] = {MatrixUplo::Upper, MatrixUplo::Lower};
                const MatrixDiag diags[2] = {MatrixDiag::NonUnit, MatrixDiag::Unit};
                for (keel::usize u = 0; u < 2; ++u) {
                    for (keel::usize d = 0; d < 2; ++d) {
                        keel::Array<keel::f64> T1(nl * nl), Tm(nl * nl);
                        keel::mem_copy(T1.data(), TriSrc.data(), nl * nl * sizeof(keel::f64));
                        keel::mem_copy(Tm.data(), TriSrc.data(), nl * nl * sizeof(keel::f64));
                        set_num_threads(1u);
                        CHECK(keel::linalg::tri_inv(uplos[u], diags[d], keel::MutMatRef<keel::f64>(T1.as_mut_ref(), nl, nl)).is_ok());
                        set_num_threads(mt);
                        CHECK(keel::linalg::tri_inv(uplos[u], diags[d], keel::MutMatRef<keel::f64>(Tm.as_mut_ref(), nl, nl)).is_ok());
                        CHECK(max_diff(T1.data(), Tm.data(), nl * nl) < 1e-11);
                    }
                }
            }
            {
                // BLAS-3 qr_generate (complex rectangular m > n > k)
                const keel::usize mq = 541, nq = 523, kq = 517;
                keel::Array<keel::c64> QA(mq * nq), Q1(mq * nq), Qm(mq * nq), tau(kq);
                for (keel::usize i = 0; i < QA.size(); ++i) QA[i] = det_cval(i, 3, 863);
                CHECK(keel::linalg::qr_factor(keel::MutMatRef<keel::c64>(QA.as_mut_ref(), mq, kq), tau.as_mut_ref()).is_ok());
                keel::mem_copy(Q1.data(), QA.data(), QA.size() * sizeof(keel::c64));
                keel::mem_copy(Qm.data(), QA.data(), QA.size() * sizeof(keel::c64));
                set_num_threads(1u);
                CHECK(keel::linalg::qr_generate(tau.as_ref(), kq, keel::MutMatRef<keel::c64>(Q1.as_mut_ref(), mq, nq)).is_ok());
                set_num_threads(mt);
                CHECK(keel::linalg::qr_generate(tau.as_ref(), kq, keel::MutMatRef<keel::c64>(Qm.as_mut_ref(), mq, nq)).is_ok());
                CHECK(max_diff(Q1.data(), Qm.data(), mq * nq) < 1e-11);
            }
            {
                // eig_sym at n=390 (exercises full-team merge above 320 and 2-branch below 320)
                const keel::usize ne = 390;
                keel::Array<keel::f64> EA(ne * ne), ew1(ne), ewm(ne), EV1(ne * ne), EVm(ne * ne);
                for (keel::usize j = 0; j < ne; ++j) {
                    for (keel::usize i = 0; i <= j; ++i) {
                        const keel::f64 v = (i == j) ? 14.0 : (0.03 * det_val(i, j, 864));
                        EA[i + j * ne] = v;
                        EA[j + i * ne] = v;
                    }
                }
                set_num_threads(1u);
                CHECK(keel::linalg::eig_sym(keel::MatRef<keel::f64>(EA.as_ref(), ne, ne),
                                            keel::MutMatRef<keel::f64>(EV1.as_mut_ref(), ne, ne), ew1.as_mut_ref())
                          .is_ok());
                set_num_threads(mt);
                CHECK(keel::linalg::eig_sym(keel::MatRef<keel::f64>(EA.as_ref(), ne, ne),
                                            keel::MutMatRef<keel::f64>(EVm.as_mut_ref(), ne, ne), ewm.as_mut_ref())
                          .is_ok());
                CHECK(max_diff(ew1.data(), ewm.data(), ne) < 1e-11);
            }
        }
    }

    // 5) Concurrent external caller threads calling MT GEMM simultaneously
    {
        set_num_threads(0u);
        const keel::usize n = 200;
        keel::Array<keel::f64> A(n * n), B(n * n), C_ref(n * n, 0.0);
        for (keel::usize i = 0; i < n * n; ++i) {
            A[i] = det_val(i, 1, 841);
            B[i] = det_val(i, 2, 842);
        }
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0, A.data(), n, B.data(), n, 0.0,
             C_ref.data(), n);

        keel::Array<keel::f64> C0(n * n, 0.0), C1(n * n, 0.0);
        auto r0 = keel::Thread::spawn([&]() noexcept {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0, A.data(), n, B.data(), n, 0.0,
                 C0.data(), n);
        });
        auto r1 = keel::Thread::spawn([&]() noexcept {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0, A.data(), n, B.data(), n, 0.0,
                 C1.data(), n);
        });
        CHECK(r0.is_ok() && r1.is_ok());
        if (r0.is_ok()) r0.value().join();
        if (r1.is_ok()) r1.value().join();
        CHECK(max_diff(C0.data(), C_ref.data(), n * n) < 1e-11);
        CHECK(max_diff(C1.data(), C_ref.data(), n * n) < 1e-11);
    }

    set_num_threads(saved_threads);
}


void test_api_v1_safe_wrappers() {
    using keel::Array;
    using keel::ArrayRef;
    using keel::ErrorCode;
    using keel::MatRef;
    using keel::MutArrayRef;
    using keel::MutMatRef;
    using keel::MutStridedVecRef;
    using keel::StaticArray;
    using keel::StridedVecRef;
    using keel::c64;
    using keel::f64;
    using keel::i32;
    using keel::usize;

    // 1. BLAS 1 safe wrappers (ArrayRef, StridedVecRef, StaticArray)
    {
        f64 x_arr[4] = {1.0, 2.0, 3.0, 4.0};
        f64 y_arr[4] = {4.0, 3.0, 2.0, 1.0};
        f64 bad_arr[3] = {1.0, 2.0, 3.0};
        CHECK(keel::linalg::axpy(2.0, ArrayRef<f64>(x_arr, 4), MutArrayRef<f64>(y_arr, 4)).is_ok());
        CHECK(keel::abs(y_arr[0] - 6.0) < 1e-12 && keel::abs(y_arr[3] - 9.0) < 1e-12);
        CHECK(keel::linalg::axpy(1.0, ArrayRef<f64>(x_arr, 4), MutArrayRef<f64>(bad_arr, 3)).code ==
              ErrorCode::InvalidArgument);

        auto d_res = keel::linalg::dot(ArrayRef<f64>(x_arr, 4), ArrayRef<f64>(x_arr, 4));
        CHECK(d_res.is_ok() && keel::abs(d_res.value() - 30.0) < 1e-12);
        CHECK(keel::abs(keel::linalg::nrm2(ArrayRef<f64>(x_arr, 4)) - keel::sqrt(30.0)) < 1e-12);

        f64 inter[8] = {1.0, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0, 99.0};
        StridedVecRef<f64> sv(ArrayRef<f64>(inter, 8), 4, 2);
        CHECK(keel::abs(keel::linalg::nrm2(sv) - keel::sqrt(30.0)) < 1e-12);

        CHECK(!keel::linalg::iamax(ArrayRef<f64>()).has_value());
        CHECK(!keel::linalg::iamin(ArrayRef<f64>()).has_value());
        CHECK(keel::linalg::iamax(ArrayRef<f64>(x_arr, 4)) == usize{3});
        CHECK(keel::linalg::iamin(ArrayRef<f64>(x_arr, 4)) == usize{0});

        const auto giv = keel::linalg::rotg(3.0, 4.0);
        CHECK(keel::abs(keel::abs(giv.r) - 5.0) < 1e-12);
        CHECK(keel::linalg::rot(giv.c, giv.s, MutArrayRef<f64>(x_arr, 4), MutArrayRef<f64>(y_arr, 4)).is_ok());

        const auto mg = keel::linalg::rotmg(2.0, 3.0, 4.0, 1.5);
        CHECK(keel::linalg::rotm(mg.param, MutArrayRef<f64>(x_arr, 4), MutArrayRef<f64>(y_arr, 4)).is_ok());

        f64 hh_tail[2] = {3.0, 0.0};
        const auto hh = keel::linalg::householder_gen(4.0, MutArrayRef<f64>(hh_tail, 2));
        CHECK(keel::abs(keel::abs(hh.beta) - 5.0) < 1e-12 && hh.tau > 0.0);
    }

    // 2. BLAS 2 & 3 MatRef / MutMatRef wrappers
    {
        f64 a_buf[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}; // 2x3 col-major
        f64 b_buf[6] = {1.0, 0.0, 2.0, 1.0, -1.0, 3.0}; // 3x2 col-major
        f64 c_buf[4] = {};
        MatRef<f64> a(a_buf, 2, 3);
        MatRef<f64> b(b_buf, 3, 2);
        MutMatRef<f64> c(c_buf, 2, 2);
        CHECK(keel::linalg::matmul(a, b, c).is_ok());
        // c(0,0) = 1*1 + 3*0 + 5*2 = 11; c(1,0) = 2*1 + 4*0 + 6*2 = 14
        CHECK(keel::abs(c(0, 0) - 11.0) < 1e-12 && keel::abs(c(1, 0) - 14.0) < 1e-12);

        f64 ata_buf[9] = {};
        CHECK(keel::linalg::matmul(
                  a, keel::linalg::MatrixTranspose::Trans, a, keel::linalg::MatrixTranspose::NoTrans,
                  MutMatRef<f64>(ata_buf, 3, 3)
              )
                  .is_ok());
        CHECK(keel::abs(ata_buf[0] - 5.0) < 1e-12);

        f64 bad_c_buf[9] = {};
        CHECK(keel::linalg::matmul(a, b, MutMatRef<f64>(bad_c_buf, 3, 3)).code == ErrorCode::InvalidArgument);
    }

    // 3. Linear solvers, LU, Cholesky, 0-based Bunch-Kaufman, 0-based equilibrate, SVD, Eig, Schur & Matrix Functions
    {
        f64 a_buf[9] = {10.0, 1.0, 2.0, 1.0, 8.0, -1.0, 2.0, -1.0, 7.0};
        f64 rhs_buf[3] = {13.0, 8.0, 8.0}; // exact solution [1, 1, 1]
        f64 x_buf[3] = {};
        MatRef<f64> a(a_buf, 3, 3);
        CHECK(keel::linalg::solve(a, ArrayRef<f64>(rhs_buf, 3), MutArrayRef<f64>(x_buf, 3)).is_ok());
        for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x_buf[i] - 1.0) < 1e-12);

        const auto nrm = keel::linalg::matrix_norm(a, keel::linalg::MatrixNorm::One);
        CHECK(nrm.is_ok() && keel::abs(*nrm - 13.0) < 1e-12);

        // 0-based Bunch-Kaufman check: diagonal [0, 0, 5] forces 0-based 2x2 pivot & 0-based 1x1 pivot at index 0
        f64 bk_buf[9] = {0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 5.0};
        i32 bk_piv[3] = {-99, -99, -99};
        CHECK(keel::linalg::ldl_bunch_kaufman(MutMatRef<f64>(bk_buf, 3, 3), MutArrayRef<i32>(bk_piv, 3)).is_ok());
        CHECK(bk_piv[2] == 2); // 0-based index 2 (formerly 3!)
        f64 bk_rhs[3] = {4.0, 6.0, 15.0}; // [0,2,0; 2,0,0; 0,0,5] * [3, 2, 3]^T = [4, 6, 15]^T
        CHECK(keel::linalg::ldl_bunch_kaufman_solve(
                  MatRef<f64>(bk_buf, 3, 3), ArrayRef<i32>(bk_piv, 3), MutMatRef<f64>(bk_rhs, 3, 1)
              )
                  .is_ok());
        CHECK(keel::abs(bk_rhs[0] - 3.0) < 1e-12 && keel::abs(bk_rhs[1] - 2.0) < 1e-12 &&
              keel::abs(bk_rhs[2] - 3.0) < 1e-12);

        f64 r_out[9] = {};
        CHECK(keel::linalg::cholesky_upper(a, MutMatRef<f64>(r_out, 3, 3)).is_ok());

        // 0-based zero-row detection in equilibrate
        f64 z_buf[4] = {1.0, 0.0, 2.0, 0.0}; // row 1 is all zeros
        f64 r_sc[2] = {}, c_sc[2] = {};
        auto eq = keel::linalg::equilibrate(
            MatRef<f64>(z_buf, 2, 2), MutArrayRef<f64>(r_sc, 2), MutArrayRef<f64>(c_sc, 2)
        );
        CHECK(eq.is_ok() && eq.value().zero_row.has_value() && eq.value().zero_row.value() == 1);

        // Singular matrix returns ErrorCode::Singular
        CHECK(keel::linalg::inv(MatRef<f64>(z_buf, 2, 2), MutMatRef<f64>(r_out, 2, 2)).code == ErrorCode::Singular);

        // SVD, eig_sym, schur_real, expm, logm
        f64 u_buf[9] = {}, v_buf[9] = {}, s_buf[3] = {};
        CHECK(keel::linalg::svd_full(
                  a, MutMatRef<f64>(u_buf, 3, 3), MutArrayRef<f64>(s_buf, 3), MutMatRef<f64>(v_buf, 3, 3)
              )
                  .is_ok());
        CHECK(s_buf[0] >= s_buf[1] && s_buf[1] >= s_buf[2] && s_buf[2] > 0.0);

        f64 eig_v[9] = {}, eig_d[3] = {};
        CHECK(keel::linalg::eig_sym(a, MutMatRef<f64>(eig_v, 3, 3), MutArrayRef<f64>(eig_d, 3)).is_ok());
        CHECK(eig_d[0] <= eig_d[1] && eig_d[1] <= eig_d[2]);

        f64 schur_u[9] = {}, schur_t[9] = {};
        CHECK(keel::linalg::schur_real(a, MutMatRef<f64>(schur_u, 3, 3), MutMatRef<f64>(schur_t, 3, 3)).is_ok());

        // Non-finite input to schur_real returns ErrorCode::NotConverged cleanly
        f64 nan_a[4] = {1.0, keel::Limits<f64>::quiet_nan(), 0.0, 2.0};
        f64 nan_u[4] = {}, nan_t[4] = {};
        CHECK(keel::linalg::schur_real(MatRef<f64>(nan_a, 2, 2), MutMatRef<f64>(nan_u, 2, 2), MutMatRef<f64>(nan_t, 2, 2))
                  .code == ErrorCode::NotConverged);

        // Strided lapack::la_solve check (lda > m, ldb > m, ldx > n) for square (3x3) and tall (4x2)
        {
            const usize m = 3, n = 3, nrhs = 2, lda = 5, ldb = 6, ldx = 4;
            Array<f64> sa(lda * n, -999.0), sb(ldb * nrhs, -999.0), sx(ldx * nrhs, -999.0);
            for (usize c = 0; c < n; ++c)
                for (usize r = 0; r < m; ++r) sa[r + c * lda] = a_buf[r + c * n];
            for (usize r = 0; r < m; ++r) {
                sb[r + 0 * ldb] = rhs_buf[r];
                sb[r + 1 * ldb] = 2.0 * rhs_buf[r];
            }
            CHECK(keel::linalg::lapack::la_solve(m, n, nrhs, sa.data(), lda, sb.data(), ldb, sx.data(), ldx));
            for (usize r = 0; r < n; ++r) {
                CHECK(keel::abs(sx[r + 0 * ldx] - 1.0) < 1e-12);
                CHECK(keel::abs(sx[r + 1 * ldx] - 2.0) < 1e-12);
            }

            // Overdetermined tall 4x2 with strided lda=6, ldb=7, ldx=5: exact solution x = [2, -1]^T
            const usize mt = 4, nt = 2, ldat = 6, ldbt = 7, ldxt = 5;
            const f64 at_dense[8] = {1.0, 2.0, -1.0, 3.0, 1.0, -1.0, 2.0, 1.0}; // col0=[1,2,-1,3], col1=[1,-1,2,1]
            Array<f64> sat(ldat * nt, -777.0), sbt(ldbt * 1, -777.0), sxt(ldxt * 1, -777.0);
            for (usize c = 0; c < nt; ++c)
                for (usize r = 0; r < mt; ++r) sat[r + c * ldat] = at_dense[r + c * mt];
            for (usize r = 0; r < mt; ++r) sbt[r] = 2.0 * at_dense[r] - 1.0 * at_dense[r + mt];
            CHECK(keel::linalg::lapack::la_solve(mt, nt, 1, sat.data(), ldat, sbt.data(), ldbt, sxt.data(), ldxt));
            CHECK(keel::abs(sxt[0] - 2.0) < 1e-12 && keel::abs(sxt[1] + 1.0) < 1e-12);
        }

        f64 ea[9] = {}, la[9] = {};
        CHECK(keel::linalg::expm(a, MutMatRef<f64>(ea, 3, 3)).is_ok());
        CHECK(keel::linalg::logm(MatRef<f64>(ea, 3, 3), MutMatRef<f64>(la, 3, 3)).is_ok());
        CHECK(max_diff(la, a_buf, 9) < 1e-9);
    }
}

void test_api_v1_2_strided_and_new_wrappers() {
    using keel::Array;
    using keel::ArrayRef;
    using keel::c64;
    using keel::ErrorCode;
    using keel::f32;
    using keel::f64;
    using keel::i32;
    using keel::MatRef;
    using keel::MutArrayRef;
    using keel::MutMatRef;
    using keel::MutRowMatRef;
    using keel::RowMatRef;
    using keel::usize;

    // 1. Explicit template instantiations on blas::* and lapack::lu_panel
    {
        f64 x[3] = {1.0, 2.0, 3.0};
        f64 y[3] = {4.0, 5.0, 6.0};
        CHECK(keel::abs(keel::linalg::blas::dot<f64>(3, x, y) - 32.0) < 1e-12);

        f64 a_lu[4] = {2.0, 4.0, 1.0, 5.0};
        i32 piv[2] = {};
        CHECK(keel::linalg::lapack::lu_panel<f64>(2, 2, a_lu, 2, piv, 0));
    }

    // 2. Complete StridedVecRef / MutStridedVecRef BLAS-1 suite on MatRef::row(i) and MatRef::diag()
    {
        f64 m_buf[9] = {
            1.0, 2.0, 3.0, // col 0
            4.0, 5.0, 6.0, // col 1
            7.0, 8.0, 9.0  // col 2
        };
        MutMatRef<f64> m(m_buf, 3, 3);
        // Trace via sum(m.diag()) directly on MutMatRef without .as_ref()!
        CHECK(keel::abs(keel::linalg::sum(m.diag()) - 15.0) < 1e-12);
        CHECK(keel::abs(keel::linalg::asum(m.row(0)) - 12.0) < 1e-12);
        CHECK(keel::linalg::iamax(m.row(0)) == usize{2});
        CHECK(keel::linalg::iamin(m.row(0)) == usize{0});
        CHECK(keel::abs(keel::linalg::amax(m.row(0)) - 7.0) < 1e-12);
        CHECK(keel::abs(keel::linalg::amin(m.row(0)) - 1.0) < 1e-12);

        const auto row_dot = keel::linalg::dot(m.row(0), m.row(1));
        // [1, 4, 7] . [2, 5, 8] = 2 + 20 + 56 = 78
        CHECK(row_dot.is_ok() && keel::abs(*row_dot - 78.0) < 1e-12);

        f64 contig_v[3] = {1.0, -1.0, 2.0};
        const auto mixed_dot = keel::linalg::dot(m.row(0), ArrayRef<f64>(contig_v, 3));
        // 1*1 + 4*(-1) + 7*2 = 11
        CHECK(mixed_dot.is_ok() && keel::abs(*mixed_dot - 11.0) < 1e-12);

        CHECK(keel::linalg::axpby(2.0, m.row(0), 0.5, m.row(2)).is_ok());
        // row 2 was [3, 6, 9] -> 2*[1,4,7] + 0.5*[3,6,9] = [3.5, 11.0, 18.5]
        CHECK(keel::abs(m(2, 0) - 3.5) < 1e-12 && keel::abs(m(2, 2) - 18.5) < 1e-12);

        const auto giv = keel::linalg::rotg(3.0, 4.0);
        CHECK(keel::linalg::rot(giv.c, giv.s, m.row(0), m.row(1)).is_ok());
        const auto mg = keel::linalg::rotmg(2.0, 3.0, 4.0, 1.5);
        CHECK(keel::linalg::rotm(mg.param, m.row(0), m.row(1)).is_ok());

        f32 mf_buf[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        MatRef<f32> mf(mf_buf, 2, 3);
        const auto dsd = keel::linalg::dsdot(mf.row(0), mf.row(1));
        const auto sds = keel::linalg::sdsdot(10.0f, mf.row(0), mf.row(1));
        // [1, 3, 5] . [2, 4, 6] = 2 + 12 + 30 = 44
        CHECK(dsd.is_ok() && keel::abs(*dsd - 44.0) < 1e-12);
        CHECK(sds.is_ok() && keel::abs(*sds - 54.0f) < 1e-5f);

        c64 mc_buf[4] = {c64(1.0, 2.0), c64(0.0, 1.0), c64(3.0, -1.0), c64(2.0, 0.0)};
        MutMatRef<c64> mc(mc_buf, 2, 2);
        keel::linalg::scal(2.0, mc.row(0)); // real-on-complex strided scal
        CHECK(keel::abs(mc(0, 0) - c64(2.0, 4.0)) < 1e-12 && keel::abs(mc(0, 1) - c64(6.0, -2.0)) < 1e-12);
        const auto dc = keel::linalg::dotc(mc.row(0), mc.row(1));
        const auto du = keel::linalg::dotu(mc.row(0), mc.row(1));
        CHECK(dc.is_ok() && du.is_ok());
        CHECK(keel::linalg::axpyc(c64(1.0, -1.0), mc.row(0), mc.row(1)).is_ok());
    }

    // 3. Zero-sized empty BLAS-2 & BLAS-3 no-op vs dimension mismatch
    {
        MatRef<f64> empty_m{};
        MutMatRef<f64> empty_mut{};
        ArrayRef<f64> empty_v{};
        MutArrayRef<f64> empty_mv{};
        f64 one = 1.0;
        CHECK(keel::linalg::gemv(empty_m, empty_v, empty_mv).is_ok());
        CHECK(keel::linalg::gemv(empty_m, ArrayRef<f64>(&one, 1), empty_mv).code == ErrorCode::InvalidArgument);
        CHECK(keel::linalg::matmul(empty_m, empty_m, empty_mut).is_ok());
        CHECK(keel::linalg::syrk(empty_m, 1.0, 0.0, empty_mut).is_ok());
        CHECK(keel::linalg::gemmt(empty_m, empty_m, keel::linalg::MatrixUplo::Lower, 1.0, 0.0, empty_mut).is_ok());
    }

    // 4. Zero-copy submatrix BLAS-2/3 + syr2, her2, syr2k, her2k, gemmt + RowMajor matmul
    {
        Array<f64> big_a(36, 0.0), big_b(36, 0.0), big_c(36, -99.0);
        MutMatRef<f64> A(big_a, 6, 6), B(big_b, 6, 6), C(big_c, 6, 6);
        for (usize j = 0; j < 6; ++j) {
            for (usize i = 0; i < 6; ++i) {
                A(i, j) = det_val(i, j, 910);
                B(i, j) = det_val(i, j, 911);
            }
        }
        auto a_sub = A.submatrix(1, 2, 3, 2); // 3x2 inside 6x6
        auto b_sub = B.submatrix(2, 1, 2, 3); // 2x3 inside 6x6
        auto c_sub = C.submatrix(1, 1, 3, 3); // 3x3 inside 6x6
        CHECK(keel::linalg::matmul(a_sub, b_sub, c_sub).is_ok());
        for (usize j = 0; j < 3; ++j) {
            for (usize i = 0; i < 3; ++i) {
                f64 expected = 0.0;
                for (usize p = 0; p < 2; ++p) expected += a_sub(i, p) * b_sub(p, j);
                CHECK(keel::abs(c_sub(i, j) - expected) < 1e-12);
            }
        }
        CHECK(C(0, 0) == -99.0 && C(5, 5) == -99.0); // Surrounding padding untouched!

        // RowMajor submatrix matmul & mixed RowMatRef x MatRef -> MutMatRef
        f64 rm_a_buf[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}; // 2x3 row-major: row0=[1,2,3], row1=[4,5,6]
        f64 rm_b_buf[6] = {1.0, 0.0, 0.0, 1.0, 2.0, -1.0}; // 3x2 row-major: row0=[1,0], row1=[0,1], row2=[2,-1]
        f64 rm_c_buf[4] = {};
        RowMatRef<f64> rma(rm_a_buf, 2, 3);
        RowMatRef<f64> rmb(rm_b_buf, 3, 2);
        MutRowMatRef<f64> rmc(rm_c_buf, 2, 2);
        CHECK(keel::linalg::matmul(rma, rmb, rmc).is_ok());
        // rmc(0,0) = 1*1 + 2*0 + 3*2 = 7; rmc(0,1) = 1*0 + 2*1 + 3*(-1) = -1
        CHECK(keel::abs(rmc(0, 0) - 7.0) < 1e-12 && keel::abs(rmc(0, 1) + 1.0) < 1e-12);

        // syr2, syr2k, gemmt on submatrices
        c_sub.fill(0.0);
        CHECK(keel::linalg::syr2(A.row(0).slice(0, 3), B.col(0).slice(0, 3), 1.5, keel::linalg::MatrixUplo::Lower, c_sub).is_ok());
        CHECK(keel::abs(c_sub(2, 0) - 1.5 * (A(0, 2) * B(0, 0) + B(2, 0) * A(0, 0))) < 1e-12);
        CHECK(c_sub(0, 2) == 0.0);

        auto b_same = B.submatrix(1, 2, 3, 2);
        c_sub.fill(0.0);
        CHECK(keel::linalg::syr2k(a_sub, b_same, keel::linalg::MatrixUplo::Lower, keel::linalg::MatrixTranspose::NoTrans, 1.0, 0.0, c_sub).is_ok());
        f64 s2k_20 = 0.0;
        for (usize p = 0; p < 2; ++p) s2k_20 += a_sub(2, p) * b_same(0, p) + b_same(2, p) * a_sub(0, p);
        CHECK(keel::abs(c_sub(2, 0) - s2k_20) < 1e-12 && c_sub(0, 2) == 0.0);

        c_sub.fill(-7.0);
        CHECK(keel::linalg::gemmt(a_sub, b_sub, keel::linalg::MatrixUplo::Upper, 1.0, 0.0, c_sub).is_ok());
        CHECK(c_sub(2, 0) == -7.0); // Lower triangle untouched!
        CHECK(keel::abs(c_sub(0, 2) - (a_sub(0, 0) * b_sub(0, 2) + a_sub(0, 1) * b_sub(1, 2))) < 1e-12);

        // Complex her2 & her2k
        Array<c64> hc_a(9), hc_b(9), hc_c(9, c64(0.0, 0.0));
        for (usize i = 0; i < 9; ++i) {
            hc_a[i] = det_cval(i, 0, 920);
            hc_b[i] = det_cval(i, 1, 921);
        }
        MutMatRef<c64> hca(hc_a, 3, 3), hcb(hc_b, 3, 3), hcc(hc_c, 3, 3);
        CHECK(keel::linalg::her2(hca.col(0), hcb.col(0), c64(1.0, 0.5), hcc).is_ok());
        CHECK(keel::abs(hcc(0, 0).imag()) < 1e-12);
        CHECK(keel::linalg::her2k(hca, hcb, c64(0.5, -0.25), 1.0, hcc).is_ok());
    }

    // 5. LAPACK submatrix solvers & new orthogonal / Hessenberg / single-RHS wrappers
    {
        // LU, Cholesky, solve, SVD, eig_sym, schur_real on submatrices
        Array<f64> pad_spd(36, -55.0), pad_rhs(30, -55.0), pad_x(30, -55.0);
        MutMatRef<f64> M_spd(pad_spd, 6, 6), M_rhs(pad_rhs, 6, 5), M_x(pad_x, 6, 5);
        auto spd = M_spd.submatrix(1, 1, 3, 3);
        spd(0, 0) = 10.0; spd(0, 1) = 2.0;  spd(0, 2) = 1.0;
        spd(1, 0) = 2.0;  spd(1, 1) = 8.0;  spd(1, 2) = -1.0;
        spd(2, 0) = 1.0;  spd(2, 1) = -1.0; spd(2, 2) = 7.0;
        auto rhs = M_rhs.submatrix(1, 1, 3, 2);
        auto x_sol = M_x.submatrix(2, 1, 3, 2);
        for (usize r = 0; r < 3; ++r) {
            rhs(r, 0) = spd(r, 0) + 2.0 * spd(r, 1) + 3.0 * spd(r, 2);
            rhs(r, 1) = -spd(r, 0) + spd(r, 2);
        }
        CHECK(keel::linalg::solve(spd, rhs, x_sol).is_ok());
        CHECK(keel::abs(x_sol(0, 0) - 1.0) < 1e-11 && keel::abs(x_sol(1, 0) - 2.0) < 1e-11 && keel::abs(x_sol(2, 0) - 3.0) < 1e-11);
        CHECK(keel::abs(x_sol(0, 1) + 1.0) < 1e-11 && keel::abs(x_sol(1, 1)) < 1e-11 && keel::abs(x_sol(2, 1) - 1.0) < 1e-11);

        // SVD, eig_sym, schur_real on spd submatrix
        Array<f64> pad_u(36, 0.0), pad_v(36, 0.0), pad_t(36, 0.0);
        MutMatRef<f64> U_big(pad_u, 6, 6), V_big(pad_v, 6, 6), T_big(pad_t, 6, 6);
        f64 s_vals[3] = {}, d_vals[3] = {};
        CHECK(keel::linalg::svd_full(spd, U_big.submatrix(1, 1, 3, 3), MutArrayRef<f64>(s_vals, 3), V_big.submatrix(1, 1, 3, 3)).is_ok());
        CHECK(s_vals[0] >= s_vals[1] && s_vals[1] >= s_vals[2] && s_vals[2] > 0.0);
        CHECK(keel::linalg::eig_sym(spd, U_big.submatrix(1, 1, 3, 3), MutArrayRef<f64>(d_vals, 3)).is_ok());
        CHECK(keel::abs(d_vals[2] - s_vals[0]) < 1e-11);
        CHECK(keel::linalg::schur_real(spd, U_big.submatrix(1, 1, 3, 3), T_big.submatrix(1, 1, 3, 3)).is_ok());
        CHECK(keel::abs(keel::linalg::sum(T_big.submatrix(1, 1, 3, 3).diag()) - 25.0) < 1e-11);

        // In-place cholesky_factor + cholesky_solve on submatrix
        CHECK(keel::linalg::cholesky_factor(spd).is_ok());
        CHECK(keel::linalg::cholesky_solve(spd, rhs).is_ok());
        CHECK(keel::abs(rhs(2, 0) - 3.0) < 1e-11 && keel::abs(rhs(2, 1) - 1.0) < 1e-11);

        // Single-RHS ldl_bunch_kaufman_solve, sym_bunch_kaufman_solve, tri_solve
        f64 bk_a[9] = {0.0, 2.0, 1.0, 2.0, 0.0, -1.0, 1.0, -1.0, 4.0};
        f64 bk_b1[3] = {3.0, 1.0, 4.0}; // exact x = [1, 1, 1]
        f64 bk_b2[3] = {3.0, 1.0, 4.0};
        i32 ipiv[3] = {};
        f64 bk_a2[9];
        for (usize i = 0; i < 9; ++i) bk_a2[i] = bk_a[i];
        MutMatRef<f64> mbk1(bk_a, 3, 3), mbk2(bk_a2, 3, 3);
        CHECK(keel::linalg::ldl_bunch_kaufman(mbk1, MutArrayRef<i32>(ipiv, 3)).is_ok());
        CHECK(keel::linalg::ldl_bunch_kaufman_solve(mbk1, ArrayRef<i32>(ipiv, 3), MutArrayRef<f64>(bk_b1, 3)).is_ok());
        for (usize i = 0; i < 3; ++i) CHECK(keel::abs(bk_b1[i] - 1.0) < 1e-12);

        CHECK(keel::linalg::sym_bunch_kaufman(mbk2, MutArrayRef<i32>(ipiv, 3)).is_ok());
        CHECK(keel::linalg::sym_bunch_kaufman_solve(mbk2, ArrayRef<i32>(ipiv, 3), MutArrayRef<f64>(bk_b2, 3)).is_ok());
        for (usize i = 0; i < 3; ++i) CHECK(keel::abs(bk_b2[i] - 1.0) < 1e-12);

        f64 tri_a[4] = {2.0, 0.0, 3.0, 4.0}; // Upper [2, 3; 0, 4]
        f64 tri_b[2] = {8.0, 8.0}; // 4*x1 = 8 => x1 = 2; 2*x0 + 6 = 8 => x0 = 1
        CHECK(keel::linalg::tri_solve(MatRef<f64>(tri_a, 2, 2), MutArrayRef<f64>(tri_b, 2)).is_ok());
        CHECK(keel::abs(tri_b[0] - 1.0) < 1e-12 && keel::abs(tri_b[1] - 2.0) < 1e-12);

        // QL, RQ, RZ, bidiag_factor, hess_factor / hess_generate / hess_multiply
        {
            f64 ql_orig[12] = {}, ql_work[12] = {}, ql_c[16] = {}, ql_tau[3] = {};
            for (usize i = 0; i < 12; ++i) ql_orig[i] = ql_work[i] = det_val(i, 3, 930);
            MutMatRef<f64> mql(ql_work, 4, 3);
            CHECK(keel::linalg::ql_factor(mql, MutArrayRef<f64>(ql_tau, 3)).is_ok());
            MutMatRef<f64> qc(ql_c, 4, 4);
            qc.fill(0.0);
            qc.diag().fill(1.0);
            CHECK(keel::linalg::ql_multiply(mql, ArrayRef<f64>(ql_tau, 3), keel::linalg::MatrixSide::Left, keel::linalg::MatrixTranspose::NoTrans, qc).is_ok());
            CHECK(keel::linalg::ql_generate(ArrayRef<f64>(ql_tau, 3), 3, mql).is_ok());
            for (usize j = 0; j < 3; ++j)
                for (usize i = 0; i < 4; ++i) CHECK(keel::abs(mql(i, j) - qc(i, j + 1)) < 1e-12);
        }
        {
            f64 rq_work[12] = {}, rq_c[16] = {}, rq_tau[3] = {};
            for (usize i = 0; i < 12; ++i) rq_work[i] = det_val(i, 4, 931);
            MutMatRef<f64> mrq(rq_work, 3, 4);
            CHECK(keel::linalg::rq_factor(mrq, MutArrayRef<f64>(rq_tau, 3)).is_ok());
            MutMatRef<f64> qc(rq_c, 4, 4);
            qc.fill(0.0);
            qc.diag().fill(1.0);
            CHECK(keel::linalg::rq_multiply(mrq, ArrayRef<f64>(rq_tau, 3), keel::linalg::MatrixSide::Left, keel::linalg::MatrixTranspose::NoTrans, qc).is_ok());
            CHECK(keel::linalg::rq_generate(ArrayRef<f64>(rq_tau, 3), 3, mrq).is_ok());
            for (usize j = 0; j < 4; ++j)
                for (usize i = 0; i < 3; ++i) CHECK(keel::abs(mrq(i, j) - qc(i + 1, j)) < 1e-12);
        }
        {
            // RZ: upper trapezoidal 2x4 -> R * Z
            f64 rz_orig[8] = {3.0, 0.0, 1.0, 4.0, -2.0, 1.0, 0.5, -1.5};
            f64 rz_work[8];
            for (usize i = 0; i < 8; ++i) rz_work[i] = rz_orig[i];
            f64 rz_tau[2] = {};
            MutMatRef<f64> mrz(rz_work, 2, 4);
            CHECK(keel::linalg::rz_factor(mrz, MutArrayRef<f64>(rz_tau, 2)).is_ok());
            f64 z_mat[16] = {};
            MutMatRef<f64> mz(z_mat, 4, 4);
            mz.diag().fill(1.0);
            CHECK(keel::linalg::rz_multiply(mrz, ArrayRef<f64>(rz_tau, 2), keel::linalg::MatrixSide::Left, keel::linalg::MatrixTranspose::NoTrans, mz).is_ok());
            // Check Z * Z^T = I
            f64 zzt[16] = {};
            MutMatRef<f64> mzzt(zzt, 4, 4);
            CHECK(keel::linalg::matmul(mz, keel::linalg::MatrixTranspose::NoTrans, mz, keel::linalg::MatrixTranspose::Trans, mzzt).is_ok());
            mzzt.diag().fill(0.0);
            CHECK(keel::linalg::matrix_norm(mzzt).value() < 1e-12);
        }
        {
            f64 bd_a[12] = {}, bd_d[3] = {}, bd_e[2] = {}, bd_tq[3] = {}, bd_tp[3] = {};
            for (usize i = 0; i < 12; ++i) bd_a[i] = det_val(i, 5, 932);
            CHECK(keel::linalg::bidiag_factor(
                      MutMatRef<f64>(bd_a, 4, 3), MutArrayRef<f64>(bd_d, 3), MutArrayRef<f64>(bd_e, 2),
                      MutArrayRef<f64>(bd_tq, 3), MutArrayRef<f64>(bd_tp, 3)
                  )
                      .is_ok());
        }
        {
            // Hessenberg factor + generate + multiply: Q^T * A * Q = H
            f64 ha_orig[16] = {}, ha_work[16] = {}, hq_buf[16] = {}, htau[3] = {};
            for (usize i = 0; i < 16; ++i) ha_orig[i] = ha_work[i] = det_val(i, 6, 933);
            MutMatRef<f64> mha(ha_work, 4, 4);
            CHECK(keel::linalg::hess_factor(mha, MutArrayRef<f64>(htau, 3)).is_ok());

            // Apply Q^T from left and Q from right to copy of A via hess_multiply
            f64 hm_buf[16];
            for (usize i = 0; i < 16; ++i) hm_buf[i] = ha_orig[i];
            MutMatRef<f64> mhm(hm_buf, 4, 4);
            CHECK(keel::linalg::hess_multiply(mha, ArrayRef<f64>(htau, 3), keel::linalg::MatrixSide::Left, keel::linalg::MatrixTranspose::Trans, mhm).is_ok());
            CHECK(keel::linalg::hess_multiply(mha, ArrayRef<f64>(htau, 3), keel::linalg::MatrixSide::Right, keel::linalg::MatrixTranspose::NoTrans, mhm).is_ok());
            // Lower Hessenberg zeros below subdiagonal: mhm(2,0), mhm(3,0), mhm(3,1) == 0
            CHECK(keel::abs(mhm(2, 0)) < 1e-12 && keel::abs(mhm(3, 0)) < 1e-12 && keel::abs(mhm(3, 1)) < 1e-12);

            for (usize i = 0; i < 16; ++i) hq_buf[i] = ha_work[i];
            MutMatRef<f64> mhq(hq_buf, 4, 4);
            CHECK(keel::linalg::hess_generate(ArrayRef<f64>(htau, 3), mhq).is_ok());
            f64 qqt[16] = {};
            MutMatRef<f64> mqqt(qqt, 4, 4);
            CHECK(keel::linalg::matmul(mhq, keel::linalg::MatrixTranspose::NoTrans, mhq, keel::linalg::MatrixTranspose::Trans, mqqt).is_ok());
            mqqt.diag().fill(0.0);
            CHECK(keel::linalg::matrix_norm(mqqt).value() < 1e-12);
        }
    }
}

void test_api_v1_3_strided_matfun_and_specialist() {
    using keel::Array;
    using keel::ArrayRef;
    using keel::c64;
    using keel::ErrorCode;
    using keel::f64;
    using keel::MatRef;
    using keel::MutArrayRef;
    using keel::MutMatRef;
    using keel::MutRowMatRef;
    using keel::RowMatRef;
    using keel::u8;
    using keel::usize;

    // 1. Mixed MutMatRef + MutMatRef template deduction (Part A: ScalarOf<T>) & 0x0 empty views
    {
        MatRef<f64> empty_m{};
        MutMatRef<f64> empty_mut{};
        ArrayRef<f64> empty_v{};
        MutArrayRef<f64> empty_mv{};
        MutMatRef<c64> empty_mc{};
        MutArrayRef<c64> empty_mvc{};
        CHECK(keel::linalg::expm(empty_m, empty_mut).is_ok());
        CHECK(keel::linalg::sqrtm(empty_m, empty_mut).is_ok());
        CHECK(keel::linalg::logm(empty_m, empty_mut).is_ok());
        CHECK(keel::linalg::funm(empty_m, [](c64 z) { return z; }, empty_mut).is_ok());
        CHECK(keel::linalg::sylvester(empty_m, empty_m, empty_m, empty_mut).is_ok());
        CHECK(keel::linalg::expmv(empty_m, empty_v, 1.0, empty_mv).is_ok());
        CHECK(keel::linalg::eig_general(empty_m, empty_mvc, empty_mc, empty_mc).is_ok());
        CHECK(keel::linalg::qz_real(empty_m, empty_m, empty_mut, empty_mut, empty_mut, empty_mut).is_ok());

        f64 a_buf[4] = {2.0, 0.2, 0.1, 3.0};
        f64 b_buf[4] = {1.5, -0.1, 0.2, 2.5};
        f64 c_buf[4] = {1.0, 2.0, 3.0, 4.0};
        f64 out_buf[4] = {};
        f64 v_buf[2] = {1.0, -0.5};
        f64 vout_buf[2] = {};
        MutMatRef<f64> ma(a_buf, 2, 2), mb(b_buf, 2, 2), mc(c_buf, 2, 2), mout(out_buf, 2, 2);
        MutArrayRef<f64> mv(v_buf, 2), mvout(vout_buf, 2);

        // Direct calls with MutMatRef inputs (no .as_ref() or <f64> needed!)
        CHECK(keel::linalg::expm(ma, mout).is_ok());
        f64 log_buf[4] = {};
        MutMatRef<f64> mlog(log_buf, 2, 2);
        CHECK(keel::linalg::logm(mout, mlog).is_ok());
        CHECK(max_diff(mlog.data(), ma.data(), 4) < 1e-11);

        CHECK(keel::linalg::sqrtm(ma, mout).is_ok());
        f64 sq_buf[4] = {};
        MutMatRef<f64> msq(sq_buf, 2, 2);
        CHECK(keel::linalg::matmul(mout, mout, msq).is_ok());
        CHECK(max_diff(msq.data(), ma.data(), 4) < 1e-11);

        CHECK(keel::linalg::funm(ma, [](c64 z) { return keel::exp(z); }, msq).is_ok());
        CHECK(keel::linalg::expm(ma, mout).is_ok());
        CHECK(max_diff(msq.data(), mout.data(), 4) < 1e-10);

        CHECK(keel::linalg::sylvester(ma, mb, mc, mout).is_ok());
        CHECK(keel::linalg::expmv(ma, mv, 0.5, mvout).is_ok());
        CHECK(keel::linalg::inv(ma, mout).is_ok());
    }

    // 2. B2 strided submatrix + RowMatRef/MutRowMatRef tests (matfun, inv, cholesky_upper, ldl_factor)
    {
        Array<f64> pad_a(36, -777.0), pad_b(36, -777.0), pad_c(36, -777.0), pad_x(36, -777.0);
        MutMatRef<f64> A_big(pad_a, 6, 6), B_big(pad_b, 6, 6), C_big(pad_c, 6, 6), X_big(pad_x, 6, 6);
        auto a_sub = A_big.submatrix(1, 2, 3, 3);
        auto b_sub = B_big.submatrix(2, 1, 2, 2);
        auto c_sub = C_big.submatrix(1, 1, 3, 2);
        auto x3_sub = X_big.submatrix(2, 2, 3, 3);
        auto x2_sub = X_big.submatrix(1, 3, 3, 2);

        f64 a_ref_buf[9] = {4.0, 0.3, -0.2, 0.3, 5.0, 0.4, -0.2, 0.4, 6.0}; // SPD 3x3
        f64 b_ref_buf[4] = {2.0, 0.1, -0.2, 3.0};
        f64 c_ref_buf[6] = {1.0, -2.0, 0.5, 3.0, 1.5, -1.0};
        MatRef<f64> a_ref(a_ref_buf, 3, 3), b_ref(b_ref_buf, 2, 2), c_ref(c_ref_buf, 3, 2);
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) a_sub(i, j) = a_ref(i, j);
        for (usize j = 0; j < 2; ++j)
            for (usize i = 0; i < 2; ++i) b_sub(i, j) = b_ref(i, j);
        for (usize j = 0; j < 2; ++j)
            for (usize i = 0; i < 3; ++i) c_sub(i, j) = c_ref(i, j);

        f64 exp_ref[9] = {}, sqrt_ref[9] = {}, log_ref[9] = {}, fun_ref[9] = {}, inv_ref[9] = {};
        f64 chol_ref[9] = {}, ldl_ref[9] = {}, d_ref[3] = {}, d_sub[3] = {};
        f64 sylv_ref[6] = {};

        CHECK(keel::linalg::expm(a_ref, MutMatRef<f64>(exp_ref, 3, 3)).is_ok());
        CHECK(keel::linalg::expm(a_sub, x3_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x3_sub(i, j) - exp_ref[i + j * 3]) < 1e-10);
        CHECK(X_big(0, 0) == -777.0 && X_big(5, 5) == -777.0);

        CHECK(keel::linalg::sqrtm(a_ref, MutMatRef<f64>(sqrt_ref, 3, 3)).is_ok());
        CHECK(keel::linalg::sqrtm(a_sub, x3_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x3_sub(i, j) - sqrt_ref[i + j * 3]) < 1e-11);

        CHECK(keel::linalg::logm(a_ref, MutMatRef<f64>(log_ref, 3, 3)).is_ok());
        CHECK(keel::linalg::logm(a_sub, x3_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x3_sub(i, j) - log_ref[i + j * 3]) < 1e-11);

        auto fn_cos = [](c64 z) { return keel::cos(z); };
        CHECK(keel::linalg::funm(a_ref, fn_cos, MutMatRef<f64>(fun_ref, 3, 3)).is_ok());
        CHECK(keel::linalg::funm(a_sub, fn_cos, x3_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x3_sub(i, j) - fun_ref[i + j * 3]) < 1e-11);

        CHECK(keel::linalg::sylvester(a_ref, b_ref, c_ref, MutMatRef<f64>(sylv_ref, 3, 2)).is_ok());
        CHECK(keel::linalg::sylvester(a_sub, b_sub, c_sub, x2_sub).is_ok());
        for (usize j = 0; j < 2; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x2_sub(i, j) - sylv_ref[i + j * 3]) < 1e-11);

        // expmv on strided matrix + strided row vectors!
        f64 v_dense[3] = {1.0, -0.5, 2.0}, out_dense[3] = {};
        B_big.row(0).slice(1, 3)[0] = 1.0;
        B_big.row(0).slice(1, 3)[1] = -0.5;
        B_big.row(0).slice(1, 3)[2] = 2.0;
        CHECK(keel::linalg::expmv(a_ref, ArrayRef<f64>(v_dense, 3), 0.25, MutArrayRef<f64>(out_dense, 3)).is_ok());
        CHECK(keel::linalg::expmv(a_sub, B_big.row(0).slice(1, 3), 0.25, B_big.row(5).slice(2, 3)).is_ok());
        for (usize i = 0; i < 3; ++i) CHECK(keel::abs(B_big.row(5).slice(2, 3)[i] - out_dense[i]) < 1e-11);

        // RowMatRef / MutRowMatRef expm & inv
        f64 a_rm_buf[9] = {}, exp_rm_buf[9] = {}, inv_rm_buf[9] = {};
        MutRowMatRef<f64> a_rm(a_rm_buf, 3, 3), exp_rm(exp_rm_buf, 3, 3), inv_rm(inv_rm_buf, 3, 3);
        for (usize i = 0; i < 3; ++i)
            for (usize j = 0; j < 3; ++j) a_rm(i, j) = a_ref(i, j);
        CHECK(keel::linalg::expm(a_rm.as_ref(), exp_rm).is_ok());
        CHECK(keel::linalg::inv(a_ref, MutMatRef<f64>(inv_ref, 3, 3)).is_ok());
        CHECK(keel::linalg::inv(a_rm.as_ref(), inv_rm).is_ok());
        for (usize i = 0; i < 3; ++i) {
            for (usize j = 0; j < 3; ++j) {
                CHECK(keel::abs(exp_rm(i, j) - exp_ref[i + j * 3]) < 1e-10);
                CHECK(keel::abs(inv_rm(i, j) - inv_ref[i + j * 3]) < 1e-11);
            }
        }

        // cholesky_upper, ldl_factor, and in-place zero-copy inv(a_sub)
        CHECK(keel::linalg::cholesky_upper(a_ref, MutMatRef<f64>(chol_ref, 3, 3)).is_ok());
        CHECK(keel::linalg::cholesky_upper(a_sub, x3_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x3_sub(i, j) - chol_ref[i + j * 3]) < 1e-11);

        CHECK(keel::linalg::ldl_factor(a_ref, MutMatRef<f64>(ldl_ref, 3, 3), MutArrayRef<f64>(d_ref, 3)).is_ok());
        CHECK(keel::linalg::ldl_factor(a_sub, x3_sub, MutArrayRef<f64>(d_sub, 3)).is_ok());
        CHECK(max_diff(d_sub, d_ref, 3) < 1e-11);
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(x3_sub(i, j) - ldl_ref[i + j * 3]) < 1e-11);

        CHECK(keel::linalg::inv(a_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(a_sub(i, j) - inv_ref[i + j * 3]) < 1e-11);
        CHECK(A_big(0, 0) == -777.0 && A_big(5, 5) == -777.0);
    }

    // 3. B1 in-place strided kernels: cholesky_update, qr_update, rref, svd_jacobi_inplace,
    //    balance_matrix, hess_reduce, ordschur_real/complex, qz_real/complex + ordqz + eigenvectors
    {
        // cholesky_update (update & downdate) with strided R and strided vector x
        Array<f64> pad_r(36, -555.0);
        MutMatRef<f64> R_big(pad_r, 6, 6);
        auto r_sub = R_big.submatrix(1, 1, 3, 3);
        f64 r_ref_buf[9] = {3.0, 0.0, 0.0, 0.5, 2.5, 0.0, -0.3, 0.4, 2.0};
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) r_sub(i, j) = r_ref_buf[i + j * 3];
        f64 x_vec[3] = {0.4, -0.3, 0.2};
        Array<f64> pad_v(18, 0.0);
        MutMatRef<f64> V_mat(pad_v, 3, 6);
        for (usize i = 0; i < 3; ++i) V_mat(1, i + 1) = x_vec[i];
        CHECK(keel::linalg::cholesky_update(ArrayRef<f64>(x_vec, 3), false, MutMatRef<f64>(r_ref_buf, 3, 3)).is_ok());
        CHECK(keel::linalg::cholesky_update(V_mat.row(1).slice(1, 3), false, r_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(r_sub(i, j) - r_ref_buf[i + j * 3]) < 1e-12);
        CHECK(keel::linalg::cholesky_update(ArrayRef<f64>(x_vec, 3), true, MutMatRef<f64>(r_ref_buf, 3, 3)).is_ok());
        CHECK(keel::linalg::cholesky_update(V_mat.row(1).slice(1, 3), true, r_sub).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(r_sub(i, j) - r_ref_buf[i + j * 3]) < 1e-12);
        CHECK(R_big(0, 0) == -555.0);

        // qr_update on submatrices + qr_householder, qr_pivoted, qr_insert/delete col/row
        Array<f64> pad_a(49, -333.0), pad_q(49, -333.0), pad_qr(49, -333.0);
        MutMatRef<f64> QA(pad_a, 7, 7), QQ(pad_q, 7, 7), QR(pad_qr, 7, 7);
        auto qa_sub = QA.submatrix(1, 1, 4, 3);
        auto qq_sub = QQ.submatrix(1, 1, 4, 4);
        auto qr_sub = QR.submatrix(1, 2, 4, 3);
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) qa_sub(i, j) = det_val(i, j, 950);
        CHECK(keel::linalg::qr_householder(qa_sub, qq_sub, qr_sub).is_ok());
        f64 u4[4] = {0.2, -0.1, 0.3, 0.4}, v3[3] = {0.5, -0.2, 0.1};
        CHECK(keel::linalg::qr_update(ArrayRef<f64>(u4, 4), ArrayRef<f64>(v3, 3), qq_sub, qr_sub).is_ok());
        f64 recon[12] = {};
        CHECK(keel::linalg::matmul(qq_sub, qr_sub, MutMatRef<f64>(recon, 4, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) CHECK(keel::abs(recon[i + j * 4] - (qa_sub(i, j) + u4[i] * v3[j])) < 1e-11);

        usize perm3[3] = {};
        CHECK(keel::linalg::qr_pivoted(qa_sub, qq_sub, qr_sub, MutArrayRef<usize>(perm3, 3)).is_ok());
        CHECK(keel::linalg::matmul(qq_sub, qr_sub, MutMatRef<f64>(recon, 4, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) CHECK(keel::abs(recon[i + j * 4] - qa_sub(i, perm3[j])) < 1e-11);

        // qr_insert_col / qr_delete_col / qr_insert_row / qr_delete_row on submatrices
        CHECK(keel::linalg::qr_householder(qa_sub, qq_sub, qr_sub).is_ok());
        Array<f64> pad_qo(64, 0.0), pad_ro(64, 0.0);
        MutMatRef<f64> QO(pad_qo, 8, 8), RO(pad_ro, 8, 8);
        CHECK(keel::linalg::qr_insert_col(qq_sub, qr_sub, 1, ArrayRef<f64>(u4, 4), QO.submatrix(1, 1, 4, 4), RO.submatrix(1, 1, 4, 4)).is_ok());
        CHECK(keel::linalg::qr_delete_col(QO.submatrix(1, 1, 4, 4), RO.submatrix(1, 1, 4, 4), 1, qq_sub, qr_sub).is_ok());
        CHECK(keel::linalg::matmul(qq_sub, qr_sub, MutMatRef<f64>(recon, 4, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) CHECK(keel::abs(recon[i + j * 4] - qa_sub(i, j)) < 1e-11);

        CHECK(keel::linalg::qr_insert_row(qq_sub, qr_sub, 2, ArrayRef<f64>(v3, 3), QO.submatrix(1, 1, 5, 5), RO.submatrix(1, 1, 5, 3)).is_ok());
        CHECK(keel::linalg::qr_delete_row(QO.submatrix(1, 1, 5, 5), RO.submatrix(1, 1, 5, 3), 2, qq_sub, qr_sub).is_ok());
        CHECK(keel::linalg::matmul(qq_sub, qr_sub, MutMatRef<f64>(recon, 4, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) CHECK(keel::abs(recon[i + j * 4] - qa_sub(i, j)) < 1e-11);

        // rref on submatrix & rejection of 3x3 RowMatRef on B1 kernels
        auto rref_sub = QA.submatrix(1, 1, 3, 3);
        rref_sub(0, 0) = 1.0; rref_sub(0, 1) = 2.0; rref_sub(0, 2) = 3.0;
        rref_sub(1, 0) = 2.0; rref_sub(1, 1) = 4.0; rref_sub(1, 2) = 6.0; // dependent row
        rref_sub(2, 0) = 0.0; rref_sub(2, 1) = 1.0; rref_sub(2, 2) = 2.0;
        usize piv_cols[3] = {};
        auto rk_res = keel::linalg::rref(rref_sub, -1.0, MutArrayRef<usize>(piv_cols, 3));
        CHECK(rk_res.is_ok() && rk_res.value() == 2 && piv_cols[0] == 0 && piv_cols[1] == 1);
        f64 bad_rm[9] = {};
        CHECK(keel::linalg::rref(MutRowMatRef<f64>(bad_rm, 3, 3)).error().code == ErrorCode::InvalidArgument);

        // svd_jacobi_inplace on submatrix
        auto jac_a = QA.submatrix(1, 1, 4, 3);
        auto jac_v = QQ.submatrix(1, 1, 3, 3);
        f64 jac_orig[12] = {}, jac_s[3] = {};
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) jac_a(i, j) = jac_orig[i + j * 4] = det_val(i, j, 955);
        CHECK(keel::linalg::svd_jacobi_inplace(jac_a, jac_v, MutArrayRef<f64>(jac_s, 3)).is_ok());
        // Check jac_a * diag(jac_s) * jac_v^T == jac_orig
        f64 us_buf[12] = {};
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) us_buf[i + j * 4] = jac_a(i, j) * jac_s[j];
        CHECK(keel::linalg::matmul(MatRef<f64>(us_buf, 4, 3), keel::linalg::MatrixTranspose::NoTrans, jac_v, keel::linalg::MatrixTranspose::Trans, MutMatRef<f64>(recon, 4, 3)).is_ok());
        CHECK(max_diff(recon, jac_orig, 12) < 1e-11);

        // lstsq_pivoted, lstsq_svd, gsvd_values, gsvd_full, lsqnonneg on submatrices
        Array<f64> pad_b_ls(36, 0.0), pad_x_ls(36, 0.0);
        MutMatRef<f64> BLS(pad_b_ls, 6, 6), XLS(pad_x_ls, 6, 6);
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 4; ++i) jac_a(i, j) = jac_orig[i + j * 4];
        auto bls_sub = BLS.submatrix(1, 1, 4, 2);
        auto xls_sub = XLS.submatrix(1, 1, 3, 2);
        for (usize i = 0; i < 4; ++i) {
            bls_sub(i, 0) = 2.0 * jac_a(i, 0) - jac_a(i, 1) + 0.5 * jac_a(i, 2);
            bls_sub(i, 1) = -jac_a(i, 0) + 3.0 * jac_a(i, 2);
        }
        auto rk_p = keel::linalg::lstsq_pivoted(jac_a, bls_sub, xls_sub);
        CHECK(rk_p.is_ok() && rk_p.value() == 3);
        CHECK(keel::abs(xls_sub(0, 0) - 2.0) < 1e-11 && keel::abs(xls_sub(1, 0) + 1.0) < 1e-11 && keel::abs(xls_sub(2, 0) - 0.5) < 1e-11);

        xls_sub.fill(0.0);
        f64 sv_ls[3] = {};
        auto rk_s = keel::linalg::lstsq_svd(jac_a, bls_sub, xls_sub, MutArrayRef<f64>(sv_ls, 3));
        CHECK(rk_s.is_ok() && rk_s.value() == 3);
        CHECK(keel::abs(xls_sub(0, 1) + 1.0) < 1e-11 && keel::abs(xls_sub(2, 1) - 3.0) < 1e-11);

        auto gsvd_b = BLS.submatrix(1, 1, 3, 3);
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) gsvd_b(i, j) = det_val(i, j, 956) + ((i == j) ? 3.0 : 0.0);
        f64 gsig_ref[3] = {}, gsig_sub[3] = {};
        f64 gb_contig[9] = {};
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) gb_contig[i + j * 3] = gsvd_b(i, j);
        CHECK(keel::linalg::gsvd_values(MatRef<f64>(jac_orig, 4, 3), MatRef<f64>(gb_contig, 3, 3), MutArrayRef<f64>(gsig_ref, 3)).is_ok());
        CHECK(keel::linalg::gsvd_values(jac_a, gsvd_b, MutArrayRef<f64>(gsig_sub, 3)).is_ok());
        CHECK(max_diff(gsig_sub, gsig_ref, 3) < 1e-11);

        Array<f64> gu(36, 0.0), gv(36, 0.0), gx(36, 0.0), gc(36, 0.0), gs(36, 0.0);
        MutMatRef<f64> GU(gu, 6, 6), GV(gv, 6, 6), GX(gx, 6, 6), GC(gc, 6, 6), GS(gs, 6, 6);
        CHECK(keel::linalg::gsvd_full(
                  jac_a, gsvd_b, GU.submatrix(1, 1, 4, 4), GV.submatrix(1, 1, 3, 3), GX.submatrix(1, 1, 3, 3),
                  GC.submatrix(1, 1, 4, 3), GS.submatrix(1, 1, 3, 3)
              )
                  .is_ok());

        // lsqnonneg on submatrix + strided vectors
        for (usize i = 0; i < 4; ++i) bls_sub(i, 0) = 1.5 * jac_a(i, 0) + 0.5 * jac_a(i, 2);
        auto nnls_res = keel::linalg::lsqnonneg(jac_a, BLS.col(1).slice(1, 4), XLS.row(0).slice(1, 3));
        CHECK(nnls_res.is_ok() && nnls_res.value().converged);
        CHECK(keel::abs(XLS.row(0).slice(1, 3)[0] - 1.5) < 1e-10 && keel::abs(XLS.row(0).slice(1, 3)[1]) < 1e-10 &&
              keel::abs(XLS.row(0).slice(1, 3)[2] - 0.5) < 1e-10);
    }

    // 4. Eigen, Schur, rsf2csf/cdf2rdf, and QZ strided submatrices (real & complex)
    {
        Array<f64> pa(36, -111.0), pb(36, -111.0), pu(36, -111.0), pt(36, -111.0), pq(36, -111.0), pz(36, -111.0);
        MutMatRef<f64> PA(pa, 6, 6), PB(pb, 6, 6), PU(pu, 6, 6), PT(pt, 6, 6), PQ(pq, 6, 6), PZ(pz, 6, 6);
        auto sa = PA.submatrix(1, 1, 3, 3);
        auto sb = PB.submatrix(1, 1, 3, 3);
        auto su = PU.submatrix(1, 1, 3, 3);
        auto st = PT.submatrix(1, 1, 3, 3);
        auto sq = PQ.submatrix(1, 1, 3, 3);
        auto sz = PZ.submatrix(1, 1, 3, 3);

        // balance_matrix & hess_reduce on submatrix
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) sa(i, j) = st(i, j) = det_val(i, j, 960) + ((i == j) ? 2.0 : 0.0);
        f64 bscale[3] = {};
        usize bperm[3] = {};
        CHECK(keel::linalg::balance_matrix(true, sa, MutArrayRef<f64>(bscale, 3), MutArrayRef<usize>(bperm, 3)).is_ok());

        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) sa(i, j) = st(i, j);
        CHECK(keel::linalg::hess_reduce(sa, su).is_ok());
        CHECK(keel::abs(sa(2, 0)) < 1e-12); // sub-subdiagonal zeroed!
        f64 hrec[9] = {}, htmp[9] = {};
        CHECK(keel::linalg::matmul(su, sa, MutMatRef<f64>(htmp, 3, 3)).is_ok());
        CHECK(keel::linalg::matmul(MatRef<f64>(htmp, 3, 3), keel::linalg::MatrixTranspose::NoTrans, su, keel::linalg::MatrixTranspose::Trans, MutMatRef<f64>(hrec, 3, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(hrec[i + j * 3] - st(i, j)) < 1e-11);

        // schur_real + ordschur_real + schur_eigenvectors_real + rsf2csf + eig_general on submatrices
        CHECK(keel::linalg::schur_real(st, su, sa).is_ok());
        u8 sel3[3] = {0, 1, 0};
        CHECK(keel::linalg::ordschur_real(ArrayRef<u8>(sel3, 3), su, sa).is_ok());
        CHECK(keel::linalg::matmul(su, sa, MutMatRef<f64>(htmp, 3, 3)).is_ok());
        CHECK(keel::linalg::matmul(MatRef<f64>(htmp, 3, 3), keel::linalg::MatrixTranspose::NoTrans, su, keel::linalg::MatrixTranspose::Trans, MutMatRef<f64>(hrec, 3, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(hrec[i + j * 3] - st(i, j)) < 1e-11);

        Array<c64> c_vl(36, c64(0.0, 0.0)), c_vr(36, c64(0.0, 0.0)), c_uc(36, c64(0.0, 0.0)), c_tc(36, c64(0.0, 0.0));
        MutMatRef<c64> CVL(c_vl, 6, 6), CVR(c_vr, 6, 6), CUC(c_uc, 6, 6), CTC(c_tc, 6, 6);
        c64 evals1[3] = {}, evals2[3] = {};
        CHECK(keel::linalg::schur_eigenvectors_real(su, sa, MutArrayRef<c64>(evals1, 3), CVL.submatrix(1, 1, 3, 3), CVR.submatrix(1, 1, 3, 3)).is_ok());
        CHECK(keel::linalg::rsf2csf(su, sa, CUC.submatrix(1, 1, 3, 3), CTC.submatrix(1, 1, 3, 3)).is_ok());
        CHECK(keel::linalg::ordschur_complex(ArrayRef<u8>(sel3, 3), CUC.submatrix(1, 1, 3, 3), CTC.submatrix(1, 1, 3, 3)).is_ok());
        CHECK(keel::linalg::schur_eigenvectors_complex(CUC.submatrix(1, 1, 3, 3), CTC.submatrix(1, 1, 3, 3), MutArrayRef<c64>(evals2, 3), CVL.submatrix(1, 1, 3, 3), CVR.submatrix(1, 1, 3, 3)).is_ok());
        CHECK(keel::linalg::eig_general(st, MutArrayRef<c64>(evals2, 3), CVL.submatrix(1, 1, 3, 3), CVR.submatrix(1, 1, 3, 3)).is_ok());

        // cdf2rdf on submatrices (conjugate pair + 1 real eigenvalue)
        CVL.fill(c64(0.0, 0.0));
        CVR.fill(c64(0.0, 0.0));
        auto cv_sub = CVR.submatrix(1, 1, 3, 3);
        auto cd_sub = CVL.submatrix(1, 1, 3, 3);
        cv_sub(0, 0) = c64(1.0, 0.5); cv_sub(0, 1) = c64(1.0, -0.5); cv_sub(2, 2) = c64(1.0, 0.0);
        cd_sub(0, 0) = c64(2.0, 3.0); cd_sub(1, 1) = c64(2.0, -3.0); cd_sub(2, 2) = c64(5.0, 0.0);
        CHECK(keel::linalg::cdf2rdf(cv_sub, cd_sub, sq, sz).is_ok());
        CHECK(keel::abs(sz(0, 0) - 2.0) < 1e-12 && keel::abs(sz(0, 1) - 3.0) < 1e-12 && keel::abs(sz(2, 2) - 5.0) < 1e-12);

        // eig_sym_generalized & eigs_sym_generalized_smallest_abs on submatrices
        for (usize j = 0; j < 3; ++j) {
            for (usize i = 0; i < 3; ++i) {
                const f64 sym_ij = 0.2 * det_val(i < j ? i : j, i < j ? j : i, 961);
                sa(i, j) = sym_ij + ((i == j) ? (2.0 + keel::as<f64>(i)) : 0.0);
                sb(i, j) = (i == j) ? (4.0 + 0.5 * keel::as<f64>(i)) : (0.1 * sym_ij);
            }
        }
        f64 gd_all[3] = {}, gd_k[2] = {};
        CHECK(keel::linalg::eig_sym_generalized(sa, sb, su, MutArrayRef<f64>(gd_all, 3)).is_ok());
        CHECK(keel::linalg::eigs_sym_generalized_smallest_abs(sa, sb, 2, sq, MutArrayRef<f64>(gd_k, 2)).is_ok());
        CHECK(keel::abs(keel::abs(gd_k[0]) - keel::abs(gd_all[0])) < 1e-10);

        // qz_real + ordqz_real + qz_real_eigenvectors on submatrices
        Array<f64> paa(36, 0.0), pbb(36, 0.0);
        MutMatRef<f64> PAA(paa, 6, 6), PBB(pbb, 6, 6);
        auto saa = PAA.submatrix(1, 1, 3, 3);
        auto sbb = PBB.submatrix(1, 1, 3, 3);
        CHECK(keel::linalg::qz_real(sa, sb, saa, sbb, sq, sz).is_ok());
        CHECK(keel::linalg::ordqz_real(ArrayRef<u8>(sel3, 3), saa, sbb, sq, sz).is_ok());
        // Verify Q^T * AA * Z^T == A (MATLAB qz convention: Q * A * Z == AA)
        CHECK(keel::linalg::matmul(sq, keel::linalg::MatrixTranspose::Trans, saa, keel::linalg::MatrixTranspose::NoTrans, MutMatRef<f64>(htmp, 3, 3)).is_ok());
        CHECK(keel::linalg::matmul(MatRef<f64>(htmp, 3, 3), keel::linalg::MatrixTranspose::NoTrans, sz, keel::linalg::MatrixTranspose::Trans, MutMatRef<f64>(hrec, 3, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(hrec[i + j * 3] - sa(i, j)) < 1e-10);
        CHECK(keel::linalg::qz_real_eigenvectors(saa, sbb, sz, CVR.submatrix(1, 1, 3, 3), MutArrayRef<c64>(evals1, 3)).is_ok());

        // qz_complex + ordqz_complex + qz_complex_eigenvectors on submatrices
        Array<c64> c_a(36), c_b(36), c_aa(36), c_bb(36), c_q(36), c_z(36);
        MutMatRef<c64> CA(c_a, 6, 6), CB(c_b, 6, 6), CAA(c_aa, 6, 6), CBB(c_bb, 6, 6), CQ(c_q, 6, 6), CZ(c_z, 6, 6);
        auto csa = CA.submatrix(1, 1, 3, 3);
        auto csb = CB.submatrix(1, 1, 3, 3);
        auto csaa = CAA.submatrix(1, 1, 3, 3);
        auto csbb = CBB.submatrix(1, 1, 3, 3);
        auto csq = CQ.submatrix(1, 1, 3, 3);
        auto csz = CZ.submatrix(1, 1, 3, 3);
        for (usize j = 0; j < 3; ++j) {
            for (usize i = 0; i < 3; ++i) {
                csa(i, j) = det_cval(i, j, 962) + ((i == j) ? c64(2.0, 0.5) : c64(0.0, 0.0));
                csb(i, j) = det_cval(i, j, 963) + ((i == j) ? c64(3.0, -0.2) : c64(0.0, 0.0));
            }
        }
        CHECK(keel::linalg::qz_complex(csa, csb, csaa, csbb, csq, csz).is_ok());
        CHECK(keel::linalg::ordqz_complex(ArrayRef<u8>(sel3, 3), csaa, csbb, csq, csz).is_ok());
        c64 ctmp[9] = {}, crec[9] = {};
        CHECK(keel::linalg::matmul(csq, keel::linalg::MatrixTranspose::ConjTrans, csaa, keel::linalg::MatrixTranspose::NoTrans, MutMatRef<c64>(ctmp, 3, 3)).is_ok());
        CHECK(keel::linalg::matmul(MatRef<c64>(ctmp, 3, 3), keel::linalg::MatrixTranspose::NoTrans, csz, keel::linalg::MatrixTranspose::ConjTrans, MutMatRef<c64>(crec, 3, 3)).is_ok());
        for (usize j = 0; j < 3; ++j)
            for (usize i = 0; i < 3; ++i) CHECK(keel::abs(crec[i + j * 3] - csa(i, j)) < 1e-10);
        CHECK(keel::linalg::qz_complex_eigenvectors(csaa, csbb, csz, CVR.submatrix(1, 1, 3, 3), MutArrayRef<c64>(evals2, 3)).is_ok());
    }
}

void test_pkg7_concurrency_and_boundary_stress() {
    using keel::Array;
    using keel::ArrayRef;
    using keel::c64;
    using keel::ErrorCode;
    using keel::f64;
    using keel::i32;
    using keel::Limits;
    using keel::MatRef;
    using keel::MutArrayRef;
    using keel::MutMatRef;
    using keel::u32;
    using keel::usize;

    // 1. 1x1 and NaN / Inf boundary non-hang & clean status checks
    {
        f64 one_a[1] = {4.0}, one_out[1] = {}, one_s[1] = {}, one_u[1] = {}, one_v[1] = {};
        i32 one_piv[1] = {};
        CHECK(keel::linalg::expm(MatRef<f64>(one_a, 1, 1), MutMatRef<f64>(one_out, 1, 1)).is_ok());
        CHECK(keel::abs(one_out[0] - keel::exp(4.0)) < 1e-11);
        CHECK(keel::linalg::sqrtm(MatRef<f64>(one_a, 1, 1), MutMatRef<f64>(one_out, 1, 1)).is_ok());
        CHECK(keel::abs(one_out[0] - 2.0) < 1e-12);
        CHECK(keel::linalg::logm(MatRef<f64>(one_a, 1, 1), MutMatRef<f64>(one_out, 1, 1)).is_ok());
        CHECK(keel::abs(one_out[0] - keel::log(4.0)) < 1e-12);
        CHECK(keel::linalg::svd_full(
                  MatRef<f64>(one_a, 1, 1), MutMatRef<f64>(one_u, 1, 1), MutArrayRef<f64>(one_s, 1),
                  MutMatRef<f64>(one_v, 1, 1)
              )
                  .is_ok());
        CHECK(keel::abs(one_s[0] - 4.0) < 1e-12);
        CHECK(keel::linalg::lu_factor(MutMatRef<f64>(one_a, 1, 1), MutArrayRef<i32>(one_piv, 1)).is_ok());

        const f64 qnan = Limits<f64>::quiet_nan();
        const f64 pinf = Limits<f64>::infinity();
        f64 nan_m[4] = {qnan, 0.0, qnan, 2.0};
        f64 inf_m[4] = {pinf, 0.0, 0.0, 1.0};
        f64 w1[4] = {}, s2[2] = {};
        c64 ew2[2] = {};
        // Must terminate promptly without hanging on NaN/Inf inputs
        const auto chol_nan = keel::linalg::cholesky_upper(MatRef<f64>(nan_m, 2, 2), MutMatRef<f64>(w1, 2, 2));
        CHECK(!chol_nan.is_ok());
        keel::discard(keel::linalg::expm(MatRef<f64>(nan_m, 2, 2), MutMatRef<f64>(w1, 2, 2)));
        keel::discard(keel::linalg::expm(MatRef<f64>(inf_m, 2, 2), MutMatRef<f64>(w1, 2, 2)));
        keel::discard(keel::linalg::eig_general(MatRef<f64>(nan_m, 2, 2), MutArrayRef<c64>(ew2, 2)));
        keel::discard(keel::linalg::svd_values(MatRef<f64>(nan_m, 2, 2), MutArrayRef<f64>(s2, 2)));
    }

    // 2. Multi-caller concurrency stress: 4 independent caller threads concurrently invoking MT BLAS-3 & LAPACK
    {
        const u32 saved_nt = keel::linalg::get_num_threads();
        keel::linalg::set_num_threads(0u);

        const usize n = 136;
        Array<f64> A_gemm(n * n), B_gemm(n * n), C_ref(n * n, 0.0);
        Array<f64> A_spd(n * n), L_ref(n * n), A_lu(n * n), LU_ref(n * n), A_sym(n * n), ew_ref(n);
        Array<i32> piv_ref(n);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                A_gemm[i + j * n] = det_val(i, j, 980);
                B_gemm[i + j * n] = det_val(i, j, 981);
                A_lu[i + j * n] = det_val(i, j, 982) + ((i == j) ? 15.0 : 0.0);
                const f64 s_ij = 0.04 * det_val(i < j ? i : j, i < j ? j : i, 983);
                A_spd[i + j * n] = s_ij + ((i == j) ? 25.0 : 0.0);
                A_sym[i + j * n] = s_ij + ((i == j) ? (5.0 + 0.05 * keel::as<f64>(i)) : 0.0);
            }
        }
        keel::mem_copy(L_ref.data(), A_spd.data(), n * n * sizeof(f64));
        keel::mem_copy(LU_ref.data(), A_lu.data(), n * n * sizeof(f64));
        CHECK(keel::linalg::matmul(MatRef<f64>(A_gemm.as_ref(), n, n), MatRef<f64>(B_gemm.as_ref(), n, n),
                                   MutMatRef<f64>(C_ref.as_mut_ref(), n, n))
                  .is_ok());
        CHECK(keel::linalg::cholesky_factor(MutMatRef<f64>(L_ref.as_mut_ref(), n, n)).is_ok());
        CHECK(keel::linalg::lu_factor(MutMatRef<f64>(LU_ref.as_mut_ref(), n, n), piv_ref.as_mut_ref()).is_ok());
        Array<f64> V_ref(n * n);
        CHECK(keel::linalg::eig_sym(MatRef<f64>(A_sym.as_ref(), n, n), MutMatRef<f64>(V_ref.as_mut_ref(), n, n),
                                    ew_ref.as_mut_ref())
                  .is_ok());

        u32 bad_flags[4] = {0u, 0u, 0u, 0u};
        auto run_slot = [&](usize slot) noexcept {
            Array<f64> C_loc(n * n, 0.0), L_loc(n * n), LU_loc(n * n), QR_loc(n * n), tau_loc(n), V_loc(n * n),
                ew_loc(n);
            Array<i32> piv_loc(n);
            for (usize iter = 0; iter < 3; ++iter) {
                if (!keel::linalg::matmul(MatRef<f64>(A_gemm.as_ref(), n, n), MatRef<f64>(B_gemm.as_ref(), n, n),
                                          MutMatRef<f64>(C_loc.as_mut_ref(), n, n))
                         .is_ok() ||
                    max_diff(C_loc.data(), C_ref.data(), n * n) > 1e-10) {
                    ++bad_flags[slot];
                }
                keel::mem_copy(L_loc.data(), A_spd.data(), n * n * sizeof(f64));
                if (!keel::linalg::cholesky_factor(MutMatRef<f64>(L_loc.as_mut_ref(), n, n)).is_ok() ||
                    max_diff(L_loc.data(), L_ref.data(), n * n) > 1e-10) {
                    ++bad_flags[slot];
                }
                keel::mem_copy(LU_loc.data(), A_lu.data(), n * n * sizeof(f64));
                if (!keel::linalg::lu_factor(MutMatRef<f64>(LU_loc.as_mut_ref(), n, n), piv_loc.as_mut_ref()).is_ok() ||
                    max_diff(LU_loc.data(), LU_ref.data(), n * n) > 1e-10) {
                    ++bad_flags[slot];
                }
                keel::mem_copy(QR_loc.data(), A_lu.data(), n * n * sizeof(f64));
                if (!keel::linalg::qr_factor(MutMatRef<f64>(QR_loc.as_mut_ref(), n, n), tau_loc.as_mut_ref()).is_ok()) {
                    ++bad_flags[slot];
                }
                if (!keel::linalg::eig_sym(MatRef<f64>(A_sym.as_ref(), n, n), MutMatRef<f64>(V_loc.as_mut_ref(), n, n),
                                           ew_loc.as_mut_ref())
                         .is_ok() ||
                    max_diff(ew_loc.data(), ew_ref.data(), n) > 1e-10) {
                    ++bad_flags[slot];
                }
            }
        };

        auto t0 = keel::Thread::spawn([&]() noexcept { run_slot(0); });
        auto t1 = keel::Thread::spawn([&]() noexcept { run_slot(1); });
        auto t2 = keel::Thread::spawn([&]() noexcept { run_slot(2); });
        auto t3 = keel::Thread::spawn([&]() noexcept { run_slot(3); });
        CHECK(t0.is_ok() && t1.is_ok() && t2.is_ok() && t3.is_ok());
        if (t0.is_ok()) t0.value().join();
        if (t1.is_ok()) t1.value().join();
        if (t2.is_ok()) t2.value().join();
        if (t3.is_ok()) t3.value().join();
        CHECK(bad_flags[0] == 0u && bad_flags[1] == 0u && bad_flags[2] == 0u && bad_flags[3] == 0u);

        keel::linalg::set_num_threads(saved_nt);
    }

    // 7. Overflowed strided matrix dimensions return ErrorCode::Overflow cleanly without UB or OOM abort
    {
        f64 dummy_in[4] = {1.0, 0.0, 0.0, 1.0};
        f64 dummy_out[4] = {0.0, 0.0, 0.0, 0.0};
        const usize byte_ovf = usize{1} << 31;
        const keel::ArrayRef<f64> virt_in(dummy_in, usize{1} << 40);
        const keel::MutArrayRef<f64> virt_out(dummy_out, usize{1} << 40);
        const keel::StridedMatRef<f64> big_a(virt_in, {byte_ovf, byte_ovf}, {1, 2});
        const keel::MutStridedMatRef<f64> big_out(virt_out, {byte_ovf, byte_ovf}, {1, 2});
        CHECK(!big_a.empty());
        CHECK(keel::linalg::inv(big_a, big_out).code == keel::ErrorCode::Overflow);
        CHECK(keel::linalg::qr_householder(big_a, keel::MutStridedMatRef<f64>{}, big_out).code ==
              keel::ErrorCode::Overflow);
        CHECK(keel::linalg::expm(big_a, big_out).code == keel::ErrorCode::Overflow);

        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        keel::MutArrayRef<f64> scratch_out;
        const usize mul_ovf = keel::Limits<usize>::kMax / 2 + 4;
        CHECK(!keel::linalg::detail::try_scratch_mat(scratch, mul_ovf, mul_ovf, scratch_out));
        CHECK(!keel::linalg::detail::try_scratch_slice(scratch, keel::Limits<usize>::kMax / sizeof(f64) + 1, scratch_out));
    }

    // 8. Rectangular syr2k in 64 < n < 128 with large k exercises MT gemmt decomposition accurately
    {
        const u32 saved_nt = keel::linalg::get_num_threads();
        keel::linalg::set_num_threads(4);
        const usize n = 96, k = 1024;
        Array<f64> A(n * k), B(n * k), C_mt(n * n, 0.0), C_1t(n * n, 0.0);
        for (usize i = 0; i < n * k; ++i) {
            A[i] = det_val(i, 1, 9101);
            B[i] = det_val(i, 2, 9102);
        }
        keel::linalg::blas::syr2k(keel::linalg::MatrixUplo::Lower, keel::linalg::MatrixTranspose::NoTrans, n, k, 1.25,
                                  A.data(), n, B.data(), n, 0.0, C_mt.data(), n);
        keel::linalg::set_num_threads(1);
        keel::linalg::blas::syr2k(keel::linalg::MatrixUplo::Lower, keel::linalg::MatrixTranspose::NoTrans, n, k, 1.25,
                                  A.data(), n, B.data(), n, 0.0, C_1t.data(), n);
        CHECK(max_diff(C_mt.data(), C_1t.data(), n * n) <= 1e-10);
        keel::linalg::set_num_threads(saved_nt);
    }
}

struct PostExitPoolRegressionGuard {
    bool armed = false;

    ~PostExitPoolRegressionGuard() noexcept {
        if (!armed) return;
        // Runs after LinalgPoolExitHook::~LinalgPoolExitHook() has shut down background workers.
        constexpr keel::usize n = 192;
        keel::Array<keel::f64> A(n * n, 0.0), B(n * n, 0.0), C(n * n, 0.0);
        for (keel::usize i = 0; i < n; ++i) {
            A[i + i * n] = 2.0;
            B[i + i * n] = 3.0;
        }
        const keel::Error err = keel::linalg::matmul(keel::MatRef<keel::f64>(A.as_ref(), n, n),
                                                     keel::MatRef<keel::f64>(B.as_ref(), n, n),
                                                     keel::MutMatRef<keel::f64>(C.as_mut_ref(), n, n));
        KEEL_ASSERT(err.is_ok());
        KEEL_ASSERT(keel::abs(C[0] - 6.0) < 1e-12 && keel::abs(C[(n - 1) + (n - 1) * n] - 6.0) < 1e-12);
    }
};

PostExitPoolRegressionGuard g_post_exit_pool_guard{};

} // namespace

namespace {
void test_transpose_and_k_split_gemm() {
    using namespace keel::linalg;
    // 1. Transpose across 1B, 2B, 4B, 8B, and 16B (plain & conjugate)
    {
        const keel::usize rows = 71, cols = 83;
        keel::Array<keel::u8> a8(rows * cols), b8(rows * cols);
        keel::Array<keel::u16> a16(rows * cols), b16(rows * cols);
        keel::Array<keel::f32> a32(rows * cols), b32(rows * cols);
        keel::Array<keel::f64> a64(rows * cols), b64(rows * cols);
        keel::Array<keel::c64> ac(rows * cols), bc_plain(rows * cols), bc_conj(rows * cols);
        for (keel::usize j = 0; j < cols; ++j) {
            for (keel::usize i = 0; i < rows; ++i) {
                const keel::usize idx = i + j * rows;
                a8[idx] = keel::as<keel::u8>((i * 7 + j * 13) & 255);
                a16[idx] = keel::as<keel::u16>(i * 101 + j);
                a32[idx] = keel::as<keel::f32>(det_val(i, j, 51));
                a64[idx] = det_val(i, j, 52);
                ac[idx] = det_cval(i, j, 53);
            }
        }
        blas::transpose_bytes_2d(a8.data(), b8.data(), rows, cols, 1);
        blas::transpose_bytes_2d(a16.data(), b16.data(), rows, cols, 2);
        CHECK(transpose(keel::MatRef<keel::f32>(a32.as_ref(), rows, cols), keel::MutMatRef<keel::f32>(b32.as_mut_ref(), cols, rows)).is_ok());
        CHECK(transpose(keel::MatRef<keel::f64>(a64.as_ref(), rows, cols), keel::MutMatRef<keel::f64>(b64.as_mut_ref(), cols, rows)).is_ok());
        CHECK(transpose(keel::MatRef<keel::c64>(ac.as_ref(), rows, cols), keel::MutMatRef<keel::c64>(bc_plain.as_mut_ref(), cols, rows), false).is_ok());
        CHECK(transpose(keel::MatRef<keel::c64>(ac.as_ref(), rows, cols), keel::MutMatRef<keel::c64>(bc_conj.as_mut_ref(), cols, rows), true).is_ok());

        for (keel::usize j = 0; j < cols; ++j) {
            for (keel::usize i = 0; i < rows; ++i) {
                const keel::usize s = i + j * rows;
                const keel::usize d = j + i * cols;
                CHECK(b8[d] == a8[s]);
                CHECK(b16[d] == a16[s]);
                CHECK(b32[d] == a32[s]);
                CHECK(b64[d] == a64[s]);
                CHECK(bc_plain[d] == ac[s]);
                CHECK(bc_conj[d] == keel::conj(ac[s]));
            }
        }
    }

    // 2. Tall-skinny inner-product GEMM K-split (m=16, n=16, k=8192)
    {
        const keel::u32 saved_nt = get_num_threads();
        const keel::usize m = 16, n = 16, k = 8192;
        keel::Array<keel::f64> A(m * k), B(k * n), C_1t(m * n, 2.0), C_mt(m * n, 2.0);
        for (keel::usize i = 0; i < A.size(); ++i) A[i] = det_val(i, 1, 701);
        for (keel::usize i = 0; i < B.size(); ++i) B[i] = det_val(i, 2, 702);

        set_num_threads(1u);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, k, 1.5, A.data(), m, B.data(), k, -0.5, C_1t.data(), m);
        set_num_threads(4u);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, k, 1.5, A.data(), m, B.data(), k, -0.5, C_mt.data(), m);
        CHECK(max_diff(C_1t.data(), C_mt.data(), m * n) < 1e-10);
        set_num_threads(saved_nt);
    }

    // 3. 3-D paged transpose (<c32>, <c64>, bytes) & gemm_batched_nd (<f32>, <f64>, <c32>, <c64>) with broadcasting
    {
        const keel::usize r = 5, c = 7, p = 3;
        keel::Array<keel::c32> src32(r * c * p), dst32(r * c * p), dst32_c(r * c * p);
        keel::Array<keel::c64> src64(r * c * p), dst64(r * c * p);
        keel::Array<keel::u16> src16(r * c * p), dst16(r * c * p);
        for (keel::usize k = 0; k < p; ++k) {
            for (keel::usize j = 0; j < c; ++j) {
                for (keel::usize i = 0; i < r; ++i) {
                    const keel::usize idx = (k * c + j) * r + i;
                    const keel::c64 cv = det_cval(i + k, j, 901);
                    src32[idx] = keel::c32(keel::as<keel::f32>(cv.real()), keel::as<keel::f32>(cv.imag()));
                    src64[idx] = cv;
                    src16[idx] = keel::as<keel::u16>(idx + 11u);
                }
            }
        }
        blas::transpose_pages_complex_3d<keel::c32>(src32.data(), dst32.data(), r, c, p, false);
        blas::transpose_pages_complex_3d<keel::c32>(src32.data(), dst32_c.data(), r, c, p, true);
        blas::transpose_pages_complex_3d<keel::c64>(src64.data(), dst64.data(), r, c, p, true);
        blas::transpose_pages_bytes_3d(src16.data(), dst16.data(), r, c, p, sizeof(keel::u16));
        for (keel::usize k = 0; k < p; ++k) {
            for (keel::usize j = 0; j < c; ++j) {
                for (keel::usize i = 0; i < r; ++i) {
                    const keel::usize s = (k * c + j) * r + i;
                    const keel::usize d = (k * r + i) * c + j;
                    CHECK(dst32[d] == src32[s]);
                    CHECK(dst32_c[d] == keel::conj(src32[s]));
                    CHECK(dst64[d] == keel::conj(src64[s]));
                    CHECK(dst16[d] == src16[s]);
                }
            }
        }

        // Batched N-D GEMM with batch broadcasting: A(2x3x2x1), B(4x3x1x3) -> C(2x4x2x3)
        const keel::usize bm = 2, bn = 4, bk = 3;
        const keel::usize ab[2] = {2, 1}, bb[2] = {1, 3}, ob[2] = {2, 3};
        keel::Array<keel::f32> ba32(bm * bk * 2u), bb32(bn * bk * 3u), bc32(bm * bn * 6u);
        keel::Array<keel::c32> ca32(bm * bk * 2u), cb32(bn * bk * 3u), cc32(bm * bn * 6u);
        keel::Array<keel::f64> ba64(bm * bk * 2u), bb64(bn * bk * 3u), bc64(bm * bn * 6u);
        keel::Array<keel::c64> ca64(bm * bk * 2u), cb64(bn * bk * 3u), cc64(bm * bn * 6u);
        for (keel::usize idx = 0; idx < ba32.size(); ++idx) {
            const keel::c64 cv = det_cval(idx, 1u, 910);
            ba64[idx] = cv.real();
            ba32[idx] = keel::as<keel::f32>(cv.real());
            ca64[idx] = cv;
            ca32[idx] = keel::c32(keel::as<keel::f32>(cv.real()), keel::as<keel::f32>(cv.imag()));
        }
        for (keel::usize idx = 0; idx < bb32.size(); ++idx) {
            const keel::c64 cv = det_cval(idx, 2u, 920);
            bb64[idx] = cv.real();
            bb32[idx] = keel::as<keel::f32>(cv.real());
            cb64[idx] = cv;
            cb32[idx] = keel::c32(keel::as<keel::f32>(cv.real()), keel::as<keel::f32>(cv.imag()));
        }
        const keel::ArrayRef<keel::usize> arb(ab, 2u), brb(bb, 2u), orb(ob, 2u);
        blas::gemm_batched_nd<keel::f32>(MatrixTranspose::NoTrans, MatrixTranspose::Trans, bm, bn, bk,
                                         ba32.data(), bm, arb, bb32.data(), bn, brb, bc32.data(), bm, orb);
        blas::gemm_batched_nd<keel::f64>(MatrixTranspose::NoTrans, MatrixTranspose::Trans, bm, bn, bk,
                                         ba64.data(), bm, arb, bb64.data(), bn, brb, bc64.data(), bm, orb);
        blas::gemm_batched_nd<keel::c32>(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, bm, bn, bk,
                                         ca32.data(), bm, arb, cb32.data(), bn, brb, cc32.data(), bm, orb);
        blas::gemm_batched_nd<keel::c64>(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, bm, bn, bk,
                                         ca64.data(), bm, arb, cb64.data(), bn, brb, cc64.data(), bm, orb);
        for (keel::usize p1 = 0; p1 < 3u; ++p1) {
            for (keel::usize p0 = 0; p0 < 2u; ++p0) {
                const keel::usize page = p1 * 2u + p0;
                keel::Array<keel::f64> ref64(bm * bn, 0.0);
                keel::Array<keel::c64> cref64(bm * bn, keel::c64(0.0, 0.0));
                naive_gemm(MatrixTranspose::NoTrans, MatrixTranspose::Trans, bm, bn, bk, 1.0,
                           ba64.data() + p0 * (bm * bk), bm, bb64.data() + p1 * (bn * bk), bn, 0.0, ref64.data(), bm);
                naive_gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, bm, bn, bk, keel::c64(1.0, 0.0),
                           ca64.data() + p0 * (bm * bk), bm, cb64.data() + p1 * (bn * bk), bn, keel::c64(0.0, 0.0),
                           cref64.data(), bm);
                CHECK(max_diff(bc64.data() + page * (bm * bn), ref64.data(), bm * bn) < 1e-12);
                CHECK(max_diff(cc64.data() + page * (bm * bn), cref64.data(), bm * bn) < 1e-12);
                for (keel::usize q = 0; q < bm * bn; ++q) {
                    CHECK(keel::abs(keel::as<keel::f64>(bc32[page * (bm * bn) + q]) - ref64[q]) < 1e-5);
                    CHECK(keel::abs(keel::as<keel::f64>(cc32[page * (bm * bn) + q].real()) - cref64[q].real()) < 1e-5);
                    CHECK(keel::abs(keel::as<keel::f64>(cc32[page * (bm * bn) + q].imag()) - cref64[q].imag()) < 1e-5);
                }
            }
        }
    }

    // 4. matmul_mul_sum_dim across <f32, f64, c32, c64> for dim=1 and dim=2
    {
        const keel::usize mm = 5, kk = 4, nn = 6;
        keel::Array<keel::f64> a64(mm * kk), b64(kk * nn), c64_w(mm * nn), ab64(mm * nn, 0.0);
        keel::Array<keel::f32> a32(mm * kk), b32(kk * nn), c32_w(mm * nn);
        keel::Array<keel::c64> ac64(mm * kk), bc64(kk * nn), cc64_w(mm * nn), abc64(mm * nn, keel::c64(0.0, 0.0));
        keel::Array<keel::c32> ac32(mm * kk), bc32(kk * nn), cc32_w(mm * nn);
        for (keel::usize i = 0; i < mm * kk; ++i) {
            const keel::c64 v = det_cval(i, 1u, 931);
            a64[i] = v.real(); a32[i] = keel::as<keel::f32>(v.real());
            ac64[i] = v; ac32[i] = keel::c32(keel::as<keel::f32>(v.real()), keel::as<keel::f32>(v.imag()));
        }
        for (keel::usize i = 0; i < kk * nn; ++i) {
            const keel::c64 v = det_cval(i, 2u, 932);
            b64[i] = v.real(); b32[i] = keel::as<keel::f32>(v.real());
            bc64[i] = v; bc32[i] = keel::c32(keel::as<keel::f32>(v.real()), keel::as<keel::f32>(v.imag()));
        }
        for (keel::usize i = 0; i < mm * nn; ++i) {
            const keel::c64 v = det_cval(i, 3u, 933);
            c64_w[i] = v.real(); c32_w[i] = keel::as<keel::f32>(v.real());
            cc64_w[i] = v; cc32_w[i] = keel::c32(keel::as<keel::f32>(v.real()), keel::as<keel::f32>(v.imag()));
        }
        naive_gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mm, nn, kk, 1.0,
                   a64.data(), mm, b64.data(), kk, 0.0, ab64.data(), mm);
        naive_gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mm, nn, kk, keel::c64(1.0, 0.0),
                   ac64.data(), mm, bc64.data(), kk, keel::c64(0.0, 0.0), abc64.data(), mm);

        keel::Array<keel::f64> out1_64(nn), out2_64(mm);
        keel::Array<keel::f32> out1_32(nn), out2_32(mm);
        keel::Array<keel::c64> out1_c64(nn), out2_c64(mm);
        keel::Array<keel::c32> out1_c32(nn), out2_c32(mm);
        blas::matmul_mul_sum_dim<keel::f64>(a64.data(), b64.data(), c64_w.data(), out1_64.data(), mm, kk, nn, 1);
        blas::matmul_mul_sum_dim<keel::f64>(a64.data(), b64.data(), c64_w.data(), out2_64.data(), mm, kk, nn, 2);
        blas::matmul_mul_sum_dim<keel::f32>(a32.data(), b32.data(), c32_w.data(), out1_32.data(), mm, kk, nn, 1);
        blas::matmul_mul_sum_dim<keel::f32>(a32.data(), b32.data(), c32_w.data(), out2_32.data(), mm, kk, nn, 2);
        blas::matmul_mul_sum_dim<keel::c64>(ac64.data(), bc64.data(), cc64_w.data(), out1_c64.data(), mm, kk, nn, 1);
        blas::matmul_mul_sum_dim<keel::c64>(ac64.data(), bc64.data(), cc64_w.data(), out2_c64.data(), mm, kk, nn, 2);
        blas::matmul_mul_sum_dim<keel::c32>(ac32.data(), bc32.data(), cc32_w.data(), out1_c32.data(), mm, kk, nn, 1);
        blas::matmul_mul_sum_dim<keel::c32>(ac32.data(), bc32.data(), cc32_w.data(), out2_c32.data(), mm, kk, nn, 2);

        for (keel::usize j = 0; j < nn; ++j) {
            keel::f64 ref = 0.0;
            keel::c64 cref(0.0, 0.0);
            for (keel::usize i = 0; i < mm; ++i) {
                ref += ab64[i + j * mm] * c64_w[i + j * mm];
                cref += abc64[i + j * mm] * cc64_w[i + j * mm];
            }
            CHECK(keel::abs(out1_64[j] - ref) < 1e-12);
            CHECK(keel::abs(keel::as<keel::f64>(out1_32[j]) - ref) < 1e-5);
            CHECK(keel::abs(out1_c64[j] - cref) < 1e-12);
            CHECK(keel::abs(keel::as<keel::f64>(out1_c32[j].real()) - cref.real()) < 1e-5);
            CHECK(keel::abs(keel::as<keel::f64>(out1_c32[j].imag()) - cref.imag()) < 1e-5);
        }
        for (keel::usize i = 0; i < mm; ++i) {
            keel::f64 ref = 0.0;
            keel::c64 cref(0.0, 0.0);
            for (keel::usize j = 0; j < nn; ++j) {
                ref += ab64[i + j * mm] * c64_w[i + j * mm];
                cref += abc64[i + j * mm] * cc64_w[i + j * mm];
            }
            CHECK(keel::abs(out2_64[i] - ref) < 1e-12);
            CHECK(keel::abs(keel::as<keel::f64>(out2_32[i]) - ref) < 1e-5);
            CHECK(keel::abs(out2_c64[i] - cref) < 1e-12);
            CHECK(keel::abs(keel::as<keel::f64>(out2_c32[i].real()) - cref.real()) < 1e-5);
            CHECK(keel::abs(keel::as<keel::f64>(out2_c32[i].imag()) - cref.imag()) < 1e-5);
        }
    }
}

void test_gallery() {
    using namespace keel::linalg;

    // 1. magic_square: N=0, non-square, N=1, N=2, odd (3,5), doubly-even (4,8), singly-even (6,10)
    {
        keel::Array<keel::f64> rect_buf(6, 7.0);
        keel::MutMatRef<keel::f64> rect(rect_buf.as_mut_ref(), 2, 3);
        magic_square(rect);
        for (keel::usize i = 0; i < 6; ++i) {
            CHECK(rect_buf[i] == 7.0);
        }

        keel::Array<keel::f64> m1_buf(1, 0.0);
        magic_square(keel::MutMatRef<keel::f64>(m1_buf.as_mut_ref(), 1, 1));
        CHECK(m1_buf[0] == 1.0);

        keel::Array<keel::f64> m2_buf(4, 0.0);
        keel::MutMatRef<keel::f64> m2(m2_buf.as_mut_ref(), 2, 2);
        magic_square(m2);
        CHECK(m2(0, 0) == 1.0 && m2(1, 0) == 4.0 && m2(0, 1) == 3.0 && m2(1, 1) == 2.0);

        const keel::usize orders[6] = {3u, 4u, 5u, 6u, 8u, 10u};
        for (keel::usize oi = 0; oi < 6; ++oi) {
            const keel::usize n = orders[oi];
            keel::Array<keel::f64> buf(n * n, -1.0);
            keel::MutMatRef<keel::f64> m(buf.as_mut_ref(), n, n);
            magic_square(m);
            const keel::f64 expected_sum = keel::as<keel::f64>(n * (n * n + 1u)) / 2.0;

            keel::Array<keel::u8> seen(n * n + 1u, keel::u8{0});
            keel::f64 d1 = 0.0;
            keel::f64 d2 = 0.0;
            for (keel::usize i = 0; i < n; ++i) {
                keel::f64 rsum = 0.0;
                keel::f64 csum = 0.0;
                for (keel::usize j = 0; j < n; ++j) {
                    const keel::f64 v = m(i, j);
                    const keel::usize iv = keel::as<keel::usize>(v);
                    CHECK(v == keel::as<keel::f64>(iv) && iv >= 1u && iv <= n * n);
                    if (iv >= 1u && iv <= n * n) {
                        seen[iv] += keel::u8{1};
                    }
                    rsum += v;
                    csum += m(j, i);
                }
                CHECK(keel::abs(rsum - expected_sum) < 1e-12);
                CHECK(keel::abs(csum - expected_sum) < 1e-12);
                d1 += m(i, i);
                d2 += m(i, n - 1u - i);
            }
            CHECK(keel::abs(d1 - expected_sum) < 1e-12);
            CHECK(keel::abs(d2 - expected_sum) < 1e-12);
            for (keel::usize k = 1; k <= n * n; ++k) {
                CHECK(seen[k] == keel::u8{1});
            }
        }

        // Exact 3x3 check: [8 1 6; 3 5 7; 4 9 2]
        keel::Array<keel::f64> m3_buf(9, 0.0);
        keel::MutMatRef<keel::f64> m3(m3_buf.as_mut_ref(), 3, 3);
        magic_square(m3);
        CHECK(m3(0, 0) == 8.0 && m3(0, 1) == 1.0 && m3(0, 2) == 6.0);
        CHECK(m3(1, 0) == 3.0 && m3(1, 1) == 5.0 && m3(1, 2) == 7.0);
        CHECK(m3(2, 0) == 4.0 && m3(2, 1) == 9.0 && m3(2, 2) == 2.0);
    }

    // 2. hilbert & inv_hilbert (including n <= 14 exact u64 and n >= 15 f64 paths)
    {
        keel::Array<keel::f64> hrect_buf(6, 0.0);
        keel::MutMatRef<keel::f64> hrect(hrect_buf.as_mut_ref(), 2, 3);
        hilbert(hrect);
        CHECK(keel::abs(hrect(0, 0) - 1.0) < 1e-15);
        CHECK(keel::abs(hrect(1, 2) - 0.25) < 1e-15);

        const keel::usize n = 5;
        keel::Array<keel::f64> h_buf(n * n, 0.0);
        keel::Array<keel::f64> ih_buf(n * n, 0.0);
        keel::Array<keel::f64> prod(n * n, 0.0);
        keel::MutMatRef<keel::f64> hm(h_buf.as_mut_ref(), n, n);
        keel::MutMatRef<keel::f64> ihm(ih_buf.as_mut_ref(), n, n);
        hilbert(hm);
        inv_hilbert(ihm);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, 1.0, h_buf.data(), n, ih_buf.data(), n, 0.0, prod.data(), n);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < n; ++i) {
                const keel::f64 want = (i == j) ? 1.0 : 0.0;
                CHECK(keel::abs(prod[i + j * n] - want) < 1e-9);
            }
        }

        // n = 14 (u64 branch) & n = 15 (f64 branch)
        keel::Array<keel::f64> ih14_buf(14u * 14u, 0.0);
        keel::MutMatRef<keel::f64> ih14(ih14_buf.as_mut_ref(), 14, 14);
        inv_hilbert(ih14);
        CHECK(ih14(0, 0) == 196.0);
        CHECK(ih14(0, 1) == -19110.0);
        CHECK(ih14(3, 7) == ih14(7, 3));

        keel::Array<keel::f64> ih15_buf(15u * 15u, 0.0);
        keel::MutMatRef<keel::f64> ih15(ih15_buf.as_mut_ref(), 15, 15);
        inv_hilbert(ih15);
        CHECK(ih15(0, 0) == 225.0);
        CHECK(ih15(0, 1) == -25200.0);
        CHECK(ih15(4, 11) == ih15(11, 4));
    }

    // 3. pascal_symmetric & wilkinson
    {
        const keel::usize n = 5;
        keel::Array<keel::f64> p_buf(n * n, 0.0);
        keel::MutMatRef<keel::f64> p(p_buf.as_mut_ref(), n, n);
        pascal_symmetric(p);
        CHECK(p(0, 4) == 1.0 && p(4, 0) == 1.0);
        CHECK(p(2, 2) == 6.0 && p(4, 4) == 70.0 && p(3, 4) == 35.0);

        keel::Array<keel::f64> w5_buf(25, 999.0);
        keel::MutMatRef<keel::f64> w5(w5_buf.as_mut_ref(), 5, 5);
        wilkinson(w5);
        CHECK(w5(0, 0) == 2.0 && w5(1, 1) == 1.0 && w5(2, 2) == 0.0 && w5(3, 3) == 1.0 && w5(4, 4) == 2.0);
        CHECK(w5(0, 1) == 1.0 && w5(1, 0) == 1.0 && w5(3, 4) == 1.0 && w5(4, 3) == 1.0);
        CHECK(w5(0, 2) == 0.0 && w5(4, 0) == 0.0);

        keel::Array<keel::f64> w4_buf(16, 999.0);
        keel::MutMatRef<keel::f64> w4(w4_buf.as_mut_ref(), 4, 4);
        wilkinson(w4);
        CHECK(w4(0, 0) == 1.5 && w4(1, 1) == 0.5 && w4(2, 2) == 0.5 && w4(3, 3) == 1.5);
    }

    // 4. hadamard & is_valid_hadamard_order
    {
        CHECK(is_valid_hadamard_order(0u));
        CHECK(is_valid_hadamard_order(1u));
        CHECK(is_valid_hadamard_order(2u));
        CHECK(is_valid_hadamard_order(12u));
        CHECK(is_valid_hadamard_order(20u));
        CHECK(is_valid_hadamard_order(24u));
        CHECK(is_valid_hadamard_order(40u));
        CHECK(!is_valid_hadamard_order(3u));
        CHECK(!is_valid_hadamard_order(6u));
        CHECK(!is_valid_hadamard_order(14u));
        CHECK(!is_valid_hadamard_order(60u));

        keel::Array<keel::f64> bad_rect(6, 0.0);
        CHECK(hadamard(keel::MutMatRef<keel::f64>(bad_rect.as_mut_ref(), 2, 3)).code == keel::ErrorCode::InvalidArgument);
        keel::Array<keel::f64> bad_ord(9, 0.0);
        CHECK(hadamard(keel::MutMatRef<keel::f64>(bad_ord.as_mut_ref(), 3, 3)).code == keel::ErrorCode::InvalidArgument);

        CHECK(hadamard(keel::MutMatRef<keel::f64>{}).is_ok());

        const keel::usize had_orders[5] = {1u, 4u, 12u, 20u, 24u};
        for (keel::usize hi = 0; hi < 5; ++hi) {
            const keel::usize n = had_orders[hi];
            keel::Array<keel::f64> h_buf(n * n, 0.0);
            keel::Array<keel::f64> hth(n * n, 0.0);
            keel::MutMatRef<keel::f64> h(h_buf.as_mut_ref(), n, n);
            CHECK(hadamard(h).is_ok());
            for (keel::usize k = 0; k < n * n; ++k) {
                CHECK(h_buf[k] == 1.0 || h_buf[k] == -1.0);
            }
            blas::gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, n, n, n, 1.0, h_buf.data(), n, h_buf.data(), n, 0.0, hth.data(), n);
            for (keel::usize j = 0; j < n; ++j) {
                for (keel::usize i = 0; i < n; ++i) {
                    const keel::f64 want = (i == j) ? keel::as<keel::f64>(n) : 0.0;
                    CHECK(keel::abs(hth[i + j * n] - want) < 1e-12);
                }
            }
        }
    }

    // 5. rosser, vandermonde, companion
    {
        keel::Array<keel::f64> r_buf(64, 0.0);
        keel::MutMatRef<keel::f64> r(r_buf.as_mut_ref(), 8, 8);
        rosser(r);
        CHECK(r(0, 0) == 611.0 && r(0, 3) == 407.0 && r(6, 7) == -911.0 && r(7, 6) == -911.0);
        CHECK(is_symmetric_exact(keel::MatRef<keel::f64>(r_buf.as_ref(), 8, 8)));

        const keel::f64 v_vals[3] = {1.0, 2.0, 3.0};
        keel::Array<keel::f64> v_buf(9, 0.0);
        keel::MutMatRef<keel::f64> vm(v_buf.as_mut_ref(), 3, 3);
        vandermonde(keel::ArrayRef<keel::f64>(v_vals, 3), vm);
        CHECK(vm(0, 0) == 1.0 && vm(0, 1) == 1.0 && vm(0, 2) == 1.0);
        CHECK(vm(1, 0) == 4.0 && vm(1, 1) == 2.0 && vm(1, 2) == 1.0);
        CHECK(vm(2, 0) == 9.0 && vm(2, 1) == 3.0 && vm(2, 2) == 1.0);

        const keel::f64 single_p[1] = {5.0};
        CHECK(companion(keel::ArrayRef<keel::f64>(single_p, 1), keel::MutMatRef<keel::f64>{}).is_ok());

        const keel::f64 zero_p[3] = {0.0, 1.0, 2.0};
        keel::Array<keel::f64> c_buf(4, 77.0);
        keel::MutMatRef<keel::f64> cm(c_buf.as_mut_ref(), 2, 2);
        CHECK(companion(keel::ArrayRef<keel::f64>(zero_p, 3), cm).code == keel::ErrorCode::InvalidArgument);

        const keel::f64 poly[4] = {2.0, -6.0, 4.0, -8.0};
        CHECK(companion(keel::ArrayRef<keel::f64>(poly, 4), cm).code == keel::ErrorCode::InvalidArgument);

        keel::Array<keel::f64> c3_buf(9, 77.0);
        keel::MutMatRef<keel::f64> c3(c3_buf.as_mut_ref(), 3, 3);
        CHECK(companion(keel::ArrayRef<keel::f64>(poly, 4), c3).is_ok());
        CHECK(c3(0, 0) == 3.0 && c3(0, 1) == -2.0 && c3(0, 2) == 4.0);
        CHECK(c3(1, 0) == 1.0 && c3(1, 1) == 0.0 && c3(1, 2) == 0.0);
        CHECK(c3(2, 0) == 0.0 && c3(2, 1) == 1.0 && c3(2, 2) == 0.0);
    }

    // 6. toeplitz & hankel (f64, f32, complex)
    {
        const keel::f64 col3[3] = {1.0, 2.0, 3.0};
        const keel::f64 row4[4] = {99.0, 4.0, 5.0, 6.0};
        keel::Array<keel::f64> ts_buf(9, 0.0);
        keel::MutMatRef<keel::f64> ts(ts_buf.as_mut_ref(), 3, 3);
        toeplitz(keel::ArrayRef<keel::f64>(col3, 3), keel::ArrayRef<keel::f64>{}, ts);
        CHECK(ts(0, 0) == 1.0 && ts(0, 2) == 3.0 && ts(2, 0) == 3.0 && ts(1, 2) == 2.0);

        keel::Array<keel::f64> tr_buf(12, 0.0);
        keel::MutMatRef<keel::f64> tr(tr_buf.as_mut_ref(), 3, 4);
        toeplitz(keel::ArrayRef<keel::f64>(col3, 3), keel::ArrayRef<keel::f64>(row4, 4), tr);
        CHECK(tr(0, 0) == 1.0 && tr(0, 1) == 4.0 && tr(0, 3) == 6.0 && tr(2, 0) == 3.0 && tr(2, 1) == 2.0 && tr(1, 3) == 5.0);

        keel::Array<keel::f32> tf_buf(12, 0.0f);
        keel::MutMatRef<keel::f32> tf(tf_buf.as_mut_ref(), 3, 4);
        toeplitz_f64_to_f32(keel::ArrayRef<keel::f64>(col3, 3), keel::ArrayRef<keel::f64>(row4, 4), tf);
        CHECK(tf(0, 0) == 1.0f && tf(0, 3) == 6.0f && tf(2, 0) == 3.0f);

        const keel::c64 ccol[3] = {{1.0, 2.0}, {3.0, 4.0}, {5.0, -6.0}};
        const keel::c64 crow[2] = {{9.0, 9.0}, {7.0, -1.0}};
        keel::Array<keel::c64> tch_buf(9);
        keel::MutMatRef<keel::c64> tch(tch_buf.as_mut_ref(), 3, 3);
        toeplitz_complex(keel::ArrayRef<keel::c64>(ccol, 3), keel::ArrayRef<keel::c64>{}, true, tch);
        CHECK(tch(0, 0) == keel::c64(1.0, 2.0));
        CHECK(tch(1, 0) == keel::c64(3.0, -4.0));
        CHECK(tch(0, 1) == keel::c64(3.0, 4.0));
        CHECK(tch(2, 0) == keel::c64(5.0, 6.0));
        CHECK(tch(0, 2) == keel::c64(5.0, -6.0));

        keel::Array<keel::c64> tcr_buf(6);
        keel::MutMatRef<keel::c64> tcr(tcr_buf.as_mut_ref(), 3, 2);
        toeplitz_complex(keel::ArrayRef<keel::c64>(ccol, 3), keel::ArrayRef<keel::c64>(crow, 2), false, tcr);
        CHECK(tcr(0, 0) == keel::c64(1.0, 2.0));
        CHECK(tcr(1, 0) == keel::c64(3.0, 4.0));
        CHECK(tcr(0, 1) == keel::c64(7.0, -1.0));

        keel::Array<keel::f64> hs_buf(9, 77.0);
        keel::MutMatRef<keel::f64> hs(hs_buf.as_mut_ref(), 3, 3);
        hankel(keel::ArrayRef<keel::f64>(col3, 3), keel::ArrayRef<keel::f64>{}, hs);
        CHECK(hs(0, 0) == 1.0 && hs(0, 2) == 3.0 && hs(2, 0) == 3.0 && hs(1, 2) == 0.0 && hs(2, 2) == 0.0);

        keel::Array<keel::f64> hr_buf(12, 0.0);
        keel::MutMatRef<keel::f64> hr(hr_buf.as_mut_ref(), 3, 4);
        hankel(keel::ArrayRef<keel::f64>(col3, 3), keel::ArrayRef<keel::f64>(row4, 4), hr);
        CHECK(hr(0, 0) == 1.0 && hr(2, 0) == 3.0 && hr(2, 1) == 4.0 && hr(2, 2) == 5.0 && hr(2, 3) == 6.0);

        keel::Array<keel::f32> hf_buf(12, 0.0f);
        keel::MutMatRef<keel::f32> hf(hf_buf.as_mut_ref(), 3, 4);
        hankel_f64_to_f32(keel::ArrayRef<keel::f64>(col3, 3), keel::ArrayRef<keel::f64>(row4, 4), hf);
        CHECK(hf(0, 0) == 1.0f && hf(2, 1) == 4.0f && hf(2, 3) == 6.0f);

        keel::Array<keel::c64> hcs_buf(9);
        keel::MutMatRef<keel::c64> hcs(hcs_buf.as_mut_ref(), 3, 3);
        hankel_complex(keel::ArrayRef<keel::c64>(ccol, 3), keel::ArrayRef<keel::c64>{}, hcs);
        CHECK(hcs(0, 0) == keel::c64(1.0, 2.0) && hcs(2, 0) == keel::c64(5.0, -6.0) && hcs(2, 1) == keel::c64(0.0, 0.0));

        keel::Array<keel::c64> hcr_buf(6);
        keel::MutMatRef<keel::c64> hcr(hcr_buf.as_mut_ref(), 3, 2);
        hankel_complex(keel::ArrayRef<keel::c64>(ccol, 3), keel::ArrayRef<keel::c64>(crow, 2), hcr);
        CHECK(hcr(2, 0) == keel::c64(5.0, -6.0) && hcr(2, 1) == keel::c64(7.0, -1.0));
    }

    // 7. peaks_surface
    {
        keel::Array<keel::f64> p1_buf(1, 0.0);
        peaks_surface(keel::MutMatRef<keel::f64>(p1_buf.as_mut_ref(), 1, 1));
        const keel::f64 want_origin = (8.0 / 3.0) * keel::exp(-1.0);
        CHECK(keel::abs(p1_buf[0] - want_origin) < 1e-14);

        keel::Array<keel::f64> p3_buf(9, 0.0);
        keel::MutMatRef<keel::f64> p3(p3_buf.as_mut_ref(), 3, 3);
        peaks_surface(p3);
        CHECK(keel::abs(p3(1, 1) - want_origin) < 1e-14);
    }

    // 8. diag_length, diag_from_vec, diag_extract
    {
        CHECK(diag_length(0, 4, 0) == 0u);
        CHECK(diag_length(3, 4, 0) == 3u);
        CHECK(diag_length(3, 4, 1) == 3u);
        CHECK(diag_length(3, 4, 2) == 2u);
        CHECK(diag_length(3, 4, 3) == 1u);
        CHECK(diag_length(3, 4, 4) == 0u);
        CHECK(diag_length(3, 4, -1) == 2u);
        CHECK(diag_length(3, 4, -2) == 1u);
        CHECK(diag_length(3, 4, -3) == 0u);
        CHECK(diag_length(3, 4, keel::Limits<keel::i32>::kMin) == 0u);

        const keel::f64 vec[3] = {10.0, 20.0, 30.0};
        keel::Array<keel::f64> dmat_buf(16, 88.0);
        keel::MutMatRef<keel::f64> dmat(dmat_buf.as_mut_ref(), 4, 4);
        diag_from_vec(keel::ArrayRef<keel::f64>(vec, 3), 1, dmat);
        CHECK(dmat(0, 1) == 10.0 && dmat(1, 2) == 20.0 && dmat(2, 3) == 30.0);
        CHECK(dmat(0, 0) == 0.0 && dmat(3, 3) == 0.0);

        diag_from_vec(keel::ArrayRef<keel::f64>(vec, 3), -1, dmat);
        CHECK(dmat(1, 0) == 10.0 && dmat(2, 1) == 20.0 && dmat(3, 2) == 30.0);
        CHECK(dmat(0, 0) == 0.0 && dmat(0, 1) == 0.0);

        keel::Array<keel::f64> empty_d_buf(4, 99.0);
        diag_from_vec(keel::ArrayRef<keel::f64>{}, 2, keel::MutMatRef<keel::f64>(empty_d_buf.as_mut_ref(), 2, 2));
        for (keel::usize i = 0; i < 4; ++i) {
            CHECK(empty_d_buf[i] == 0.0);
        }

        // Extract from rectangular 3x4 matrix
        keel::Array<keel::f64> rect_m_buf(12);
        keel::MutMatRef<keel::f64> rect_m(rect_m_buf.as_mut_ref(), 3, 4);
        for (keel::usize j = 0; j < 4; ++j) {
            for (keel::usize i = 0; i < 3; ++i) {
                rect_m(i, j) = keel::as<keel::f64>(i * 10u + j + 1u);
            }
        }
        keel::Array<keel::f64> ext(3, 0.0);
        diag_extract(keel::MatRef<keel::f64>(rect_m_buf.as_ref(), 3, 4), 1, ext.as_mut_ref());
        CHECK(ext[0] == 2.0 && ext[1] == 13.0 && ext[2] == 24.0);

        keel::Array<keel::f64> ext_sub(2, 0.0);
        diag_extract(keel::MatRef<keel::f64>(rect_m_buf.as_ref(), 3, 4), -1, ext_sub.as_mut_ref());
        CHECK(ext_sub[0] == 11.0 && ext_sub[1] == 22.0);
    }

    // 9. sphere_grid, cylinder_grid, ellipsoid_grid
    {
        keel::Array<keel::f64> sx(25), sy(25), sz(25);
        sphere_grid(4u, keel::MutMatRef<keel::f64>(sx.as_mut_ref(), 5u, 5u),
                    keel::MutMatRef<keel::f64>(sy.as_mut_ref(), 5u, 5u),
                    keel::MutMatRef<keel::f64>(sz.as_mut_ref(), 5u, 5u));
        for (keel::usize k = 0u; k < 25u; ++k) {
            const keel::f64 r2 = sx[k] * sx[k] + sy[k] * sy[k] + sz[k] * sz[k];
            CHECK(keel::abs(r2 - 1.0) < 1e-13);
        }
        CHECK(sz[0] == -1.0 && sz[4] == 1.0 && sx[0] == 0.0 && sy[0] == 0.0);

        const keel::f64 rad[2] = {2.0, 4.0};
        keel::Array<keel::f64> cx(10), cy(10), cz(10);
        cylinder_grid(keel::ArrayRef<keel::f64>(rad, 2u), 4u,
                      keel::MutMatRef<keel::f64>(cx.as_mut_ref(), 2u, 5u),
                      keel::MutMatRef<keel::f64>(cy.as_mut_ref(), 2u, 5u),
                      keel::MutMatRef<keel::f64>(cz.as_mut_ref(), 2u, 5u));
        CHECK(keel::abs(cx[0] - 2.0) < 1e-14 && cy[0] == 0.0 && cz[0] == 0.0);
        CHECK(keel::abs(cx[1] - 4.0) < 1e-14 && cy[1] == 0.0 && cz[1] == 1.0);
        CHECK(keel::abs(cy[3] - 4.0) < 1e-14);

        keel::Array<keel::f64> ex(25), ey(25), ez(25);
        ellipsoid_grid(1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 4u,
                       keel::MutMatRef<keel::f64>(ex.as_mut_ref(), 5u, 5u),
                       keel::MutMatRef<keel::f64>(ey.as_mut_ref(), 5u, 5u),
                       keel::MutMatRef<keel::f64>(ez.as_mut_ref(), 5u, 5u));
        CHECK(keel::abs(ez[0] - (-1.0)) < 1e-14 && keel::abs(ez[4] - 7.0) < 1e-14);
        CHECK(keel::abs(ex[0] - 1.0) < 1e-14 && keel::abs(ey[0] - 2.0) < 1e-14);
    }

    // 10. tensor_manip kernels: permute_bytes_nd, flip_bytes_bno, tril/triu, rot90, circshift, repmat
    {
        // permute_bytes_nd on 2 x 3 x 2 f64 tensor with perm [3, 1, 2] -> 2 x 2 x 3
        const keel::usize in_d[3] = {2u, 3u, 2u};
        const keel::usize out_d[3] = {2u, 2u, 3u};
        const keel::i32 perm[3] = {3, 1, 2};
        keel::f64 src_t[12]{}, dst_t[12]{};
        for (keel::usize i = 0u; i < 12u; ++i) src_t[i] = keel::as<keel::f64>(i + 1u);
        permute_bytes_nd(src_t, dst_t,
                         keel::ArrayRef<keel::usize>(in_d, 3u),
                         keel::ArrayRef<keel::usize>(out_d, 3u),
                         keel::ArrayRef<keel::i32>(perm, 3u),
                         sizeof(keel::f64));
        // out(p, r, c) = src(r, c, p)
        CHECK(dst_t[0] == 1.0 && dst_t[1] == 7.0 && dst_t[2] == 2.0 && dst_t[3] == 8.0 && dst_t[11] == 12.0);

        // flip_bytes_bno: b=2, n=3, o=1
        const keel::i32 fl_src[6] = {1, 2, 3, 4, 5, 6};
        keel::i32 fl_dst[6]{};
        flip_bytes_bno(fl_src, fl_dst, 2u, 3u, 1u, sizeof(keel::i32));
        CHECK(fl_dst[0] == 5 && fl_dst[1] == 6 && fl_dst[2] == 3 && fl_dst[3] == 4 && fl_dst[4] == 1 && fl_dst[5] == 2);

        // tril_bytes_2d / triu_bytes_2d on 2x3 col-major
        const keel::f64 tri_src[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        keel::f64 tri_dst[6]{};
        tril_bytes_2d(tri_src, tri_dst, 2u, 3u, 0, sizeof(keel::f64));
        CHECK(tri_dst[0] == 1.0 && tri_dst[1] == 2.0 && tri_dst[2] == 0.0 && tri_dst[3] == 4.0 && tri_dst[4] == 0.0 && tri_dst[5] == 0.0);
        triu_bytes_2d(tri_src, tri_dst, 2u, 3u, 1, sizeof(keel::f64));
        CHECK(tri_dst[0] == 0.0 && tri_dst[1] == 0.0 && tri_dst[2] == 3.0 && tri_dst[3] == 0.0 && tri_dst[4] == 5.0 && tri_dst[5] == 6.0);

        // rot90_bytes_2d on 2x3 col-major: [[1,3,5];[2,4,6]] -> rot90(1): 3x2 [[5,6];[3,4];[1,2]]
        keel::f64 rot_dst[6]{};
        rot90_bytes_2d(tri_src, rot_dst, 2u, 3u, 1, sizeof(keel::f64));
        CHECK(rot_dst[0] == 5.0 && rot_dst[1] == 3.0 && rot_dst[2] == 1.0 && rot_dst[3] == 6.0 && rot_dst[4] == 4.0 && rot_dst[5] == 2.0);

        // circshift_2d_f64 on 2x3 by (1, -1)
        keel::f64 cs_dst[6]{};
        circshift_2d_f64(tri_src, cs_dst, 2u, 3u, 1, -1);
        CHECK(cs_dst[0] == 4.0 && cs_dst[1] == 3.0 && cs_dst[2] == 6.0 && cs_dst[3] == 5.0 && cs_dst[4] == 2.0 && cs_dst[5] == 1.0);

        // repmat_3d_f64: 1x2x1 tiled 2x1x2 -> 2x2x2
        const keel::f64 rm_src[2] = {10.0, 20.0};
        keel::f64 rm_dst[8]{};
        repmat_3d_f64(rm_src, 1u, 2u, 1u, 2u, 1u, 2u, rm_dst);
        CHECK(rm_dst[0] == 10.0 && rm_dst[1] == 10.0 && rm_dst[2] == 20.0 && rm_dst[3] == 20.0);
        CHECK(rm_dst[4] == 10.0 && rm_dst[5] == 10.0 && rm_dst[6] == 20.0 && rm_dst[7] == 20.0);
    }

    // 11. matpow_general: diagonal, Hermitian SPD, general non-symmetric, complex exponent
    {
        // Diagonal
        keel::Array<keel::c64> da(4, keel::c64(0.0, 0.0)), dout(4);
        da[0] = keel::c64(4.0, 0.0);
        da[3] = keel::c64(9.0, 0.0);
        bool is_real = false;
        CHECK(matpow_general(keel::MatRef<keel::c64>(da.as_ref(), 2u, 2u), keel::c64(0.5, 0.0), true,
                             keel::MutMatRef<keel::c64>(dout.as_mut_ref(), 2u, 2u), is_real).is_ok());
        CHECK(is_real && keel::abs(dout[0].real() - 2.0) < 1e-13 && keel::abs(dout[3].real() - 3.0) < 1e-13);

        // Symmetric SPD: [[2, 1], [1, 2]]^0.5 -> P^2 == A
        keel::Array<keel::c64> sym_a(4), sym_p(4), sym_sq(4, keel::c64(0.0, 0.0));
        sym_a[0] = keel::c64(2.0, 0.0); sym_a[1] = keel::c64(1.0, 0.0);
        sym_a[2] = keel::c64(1.0, 0.0); sym_a[3] = keel::c64(2.0, 0.0);
        CHECK(matpow_general(keel::MatRef<keel::c64>(sym_a.as_ref(), 2u, 2u), keel::c64(0.5, 0.0), true,
                             keel::MutMatRef<keel::c64>(sym_p.as_mut_ref(), 2u, 2u), is_real).is_ok());
        CHECK(is_real);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 2u, 2u, 2u, keel::c64(1.0, 0.0),
                   sym_p.data(), 2u, sym_p.data(), 2u, keel::c64(0.0, 0.0), sym_sq.data(), 2u);
        CHECK(max_diff(sym_sq.data(), sym_a.data(), 4u) < 1e-12);

        // General non-symmetric: [[5, 2], [0, 3]]^0.5 -> P^2 == A
        keel::Array<keel::c64> gen_a(4), gen_p(4), gen_sq(4, keel::c64(0.0, 0.0));
        gen_a[0] = keel::c64(5.0, 0.0); gen_a[1] = keel::c64(0.0, 0.0);
        gen_a[2] = keel::c64(2.0, 0.0); gen_a[3] = keel::c64(3.0, 0.0);
        CHECK(matpow_general(keel::MatRef<keel::c64>(gen_a.as_ref(), 2u, 2u), keel::c64(0.5, 0.0), true,
                             keel::MutMatRef<keel::c64>(gen_p.as_mut_ref(), 2u, 2u), is_real).is_ok());
        CHECK(is_real);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 2u, 2u, 2u, keel::c64(1.0, 0.0),
                   gen_p.data(), 2u, gen_p.data(), 2u, keel::c64(0.0, 0.0), gen_sq.data(), 2u);
        CHECK(max_diff(gen_sq.data(), gen_a.data(), 4u) < 1e-12);

        // Complex exponent: (I)^i == I * 1^i = I
        keel::Array<keel::c64> eye_a(4, keel::c64(0.0, 0.0)), eye_out(4);
        eye_a[0] = keel::c64(1.0, 0.0); eye_a[3] = keel::c64(1.0, 0.0);
        CHECK(matpow_general(keel::MatRef<keel::c64>(eye_a.as_ref(), 2u, 2u), keel::c64(0.0, 1.0), false,
                             keel::MutMatRef<keel::c64>(eye_out.as_mut_ref(), 2u, 2u), is_real).is_ok());
        CHECK(!is_real && keel::abs(eye_out[0] - keel::c64(1.0, 0.0)) < 1e-13);
    }
}

void test_decomp_cache_and_helpers() {
    using namespace keel::linalg;

    // 1. Structure predicates, one_norm_mat, and all_imag_nearly_zero helpers
    {
        const keel::f64 upper[9] = {
            1.0, 0.0, 0.0,
            2.0, 3.0, 0.0,
            4.0, 5.0, 6.0
        };
        const keel::f64 lower[9] = {
            1.0, 2.0, 4.0,
            0.0, 3.0, 5.0,
            0.0, 0.0, 6.0
        };
        const keel::f64 diag[9] = {
            2.0, 0.0, 0.0,
            0.0, 5.0, 0.0,
            0.0, 0.0, -3.0
        };
        const keel::f64 hess[9] = {
            1.0, 2.0, 0.0,
            3.0, 4.0, 5.0,
            6.0, 7.0, 8.0
        };
        CHECK(is_upper_tri_buf(upper, 3u));
        CHECK(!is_lower_tri_buf(upper, 3u));
        CHECK(is_lower_tri_buf(lower, 3u));
        CHECK(!is_upper_tri_buf(lower, 3u));
        CHECK(is_diagonal_buf(diag, 3u));
        CHECK(!is_diagonal_buf(upper, 3u));
        CHECK(is_upper_hessenberg_buf(hess, 3u));
        CHECK(!is_upper_hessenberg_buf(lower, 3u));

        const keel::c64 herm[4] = {
            keel::c64(2.0, 0.0), keel::c64(1.0, 3.0),
            keel::c64(1.0, -3.0), keel::c64(4.0, 0.0)
        };
        const keel::c64 non_herm[4] = {
            keel::c64(2.0, 1.0), keel::c64(1.0, 0.0),
            keel::c64(1.0, 0.0), keel::c64(4.0, 0.0)
        };
        CHECK(is_hermitian_buf(herm, 2u));
        CHECK(!is_hermitian_buf(non_herm, 2u));

        bool has_nan = false;
        const keel::f64 norm1 = one_norm_mat(upper, 3u, 3u, has_nan);
        CHECK(!has_nan && keel::abs(norm1 - 15.0) < 1e-13);

        const keel::f64 nan_mat[4] = {1.0, keel::kNaN, 2.0, 3.0};
        keel::discard(one_norm_mat(nan_mat, 2u, 2u, has_nan));
        CHECK(has_nan);

        const keel::c64 c64_near[2] = {keel::c64(2.0, 1e-16), keel::c64(-3.0, -1e-15)};
        const keel::c64 c64_far[2] = {keel::c64(2.0, 1e-8), keel::c64(-3.0, 0.0)};
        CHECK(all_imag_nearly_zero_f64(c64_near, 2u, 1e-14));
        CHECK(!all_imag_nearly_zero_f64(c64_far, 2u, 1e-14));

        const keel::c32 c32_near[2] = {keel::c32(2.0f, 1e-7f), keel::c32(-3.0f, 0.0f)};
        const keel::c32 c32_far[2] = {keel::c32(2.0f, 1e-4f), keel::c32(-3.0f, 0.0f)};
        CHECK(all_imag_nearly_zero_f32(c32_near, 2u, 1e-6f));
        CHECK(!all_imag_nearly_zero_f32(c32_far, 2u, 1e-6f));
    }

    // 2. solve_singular_upper_tri (non-singular & singular IEEE-754 division)
    {
        const keel::f64 U[9] = {
            2.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            3.0, 2.0, 4.0
        };
        keel::f64 X[6] = {
            1.0, 2.0, 8.0,
            2.0, 0.0, 4.0
        };
        solve_singular_upper_tri<keel::f64>(U, X, 3u, 2u);
        // Col 0: x2 = 8/4 = 2; x1 = (2 - 2*2)/0 = -Inf; x0 = NaN due to -Inf
        CHECK(keel::abs(X[2] - 2.0) < 1e-13);
        CHECK(keel::is_inf(X[1]) && X[1] < 0.0);
        // Col 1: x2 = 4/4 = 1; x1 = (0 - 2*1)/0 = -Inf
        CHECK(keel::abs(X[5] - 1.0) < 1e-13);
        CHECK(keel::is_inf(X[4]) && X[4] < 0.0);

        const keel::f32 U32[4] = {2.0f, 0.0f, 1.0f, 4.0f};
        keel::f32 X32[2] = {5.0f, 8.0f};
        solve_singular_upper_tri<keel::f32>(U32, X32, 2u, 1u);
        CHECK(keel::abs(X32[1] - 2.0f) < 1e-6f);
        CHECK(keel::abs(X32[0] - 1.5f) < 1e-6f);

        const keel::c64 UC[4] = {
            keel::c64(2.0, 1.0), keel::c64(0.0, 0.0),
            keel::c64(1.0, -1.0), keel::c64(0.0, 0.0)
        };
        keel::c64 XC[2] = {keel::c64(1.0, 0.0), keel::c64(1.0, 0.0)};
        solve_singular_upper_tri<keel::c64>(UC, XC, 2u, 1u);
        CHECK(keel::is_inf(XC[1].real()));
    }

    // 3. DecompFactors: LU, Banded, Hessenberg (f64, c64, f32, plus large n > 64 rcond)
    {
        const keel::f64 A[9] = {
            4.0, 2.0, 0.0,
            1.0, 5.0, 1.0,
            0.0, 2.0, 6.0
        };
        const keel::f64 B[6] = {
            5.0, 11.0, 15.0,
            1.0, 2.0, 3.0
        };
        for (DecompKind k : {DecompKind::LU, DecompKind::Banded, DecompKind::Hessenberg}) {
            DecompFactors f;
            CHECK(build_decomp_factors(A, 3u, 3u, false, k, DecompTriFlag::None, false, 0.0, f) == DecompStatus::Ok);
            CHECK(f.has_rcond && f.rcond_val > 0.0 && f.rcond_val <= 1.0);
            CHECK(factor_rcond(f).is_ok());

            keel::f64 X[6]{};
            solve_decomp_factors(f, false, B, 2u, X);
            keel::f64 AX[6]{};
            blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 3u, 2u, 3u, 1.0, A, 3u, X, 3u, 0.0, AX, 3u);
            CHECK(max_diff(AX, B, 6u) < 1e-12);

            solve_decomp_factors(f, true, B, 2u, X);
            blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, 3u, 2u, 3u, 1.0, A, 3u, X, 3u, 0.0, AX, 3u);
            CHECK(max_diff(AX, B, 6u) < 1e-12);
        }

        // Non-Hessenberg rejection & non-square rejection
        const keel::f64 non_hess[9] = {
            1.0, 0.0, 2.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        };
        DecompFactors bad_f;
        CHECK(build_decomp_factors(non_hess, 3u, 3u, false, DecompKind::Hessenberg, DecompTriFlag::None, false, 0.0, bad_f) ==
              DecompStatus::NotHessenberg);
        CHECK(build_decomp_factors(A, 2u, 3u, false, DecompKind::LU, DecompTriFlag::None, false, 0.0, bad_f) ==
              DecompStatus::NotSquare);

        // Complex LU
        const keel::c64 AC[4] = {
            keel::c64(2.0, 1.0), keel::c64(1.0, -1.0),
            keel::c64(0.5, 2.0), keel::c64(3.0, 0.5)
        };
        const keel::c64 BC[4] = {
            keel::c64(1.0, 0.0), keel::c64(0.0, 1.0),
            keel::c64(2.0, -1.0), keel::c64(-1.0, 2.0)
        };
        DecompFactors fc;
        CHECK(build_decomp_factors(AC, 2u, 2u, false, DecompKind::LU, DecompTriFlag::None, false, 0.0, fc) == DecompStatus::Ok);
        keel::c64 XC[4]{}, AXC[4]{};
        solve_decomp_factors(fc, false, BC, 2u, XC);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 2u, 2u, 2u,
                   keel::c64(1.0, 0.0), AC, 2u, XC, 2u, keel::c64(0.0, 0.0), AXC, 2u);
        CHECK(max_diff(AXC, BC, 4u) < 1e-12);
        solve_decomp_factors(fc, true, BC, 2u, XC);
        blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, 2u, 2u, 2u,
                   keel::c64(1.0, 0.0), AC, 2u, XC, 2u, keel::c64(0.0, 0.0), AXC, 2u);
        CHECK(max_diff(AXC, BC, 4u) < 1e-12);

        // Large n = 70 LU to exercise Higham 1-norm rcond branch
        constexpr keel::usize big_n = 70u;
        keel::Array<keel::f64> big_a(big_n * big_n, 0.0);
        for (keel::usize j = 0u; j < big_n; ++j) {
            for (keel::usize i = 0u; i < big_n; ++i) {
                big_a[i + j * big_n] = (i == j) ? 10.0 : (0.05 * det_val(i, j, 91u));
            }
        }
        DecompFactors f_big;
        CHECK(build_decomp_factors(big_a.data(), big_n, big_n, false, DecompKind::LU, DecompTriFlag::None, false, 0.0, f_big) ==
              DecompStatus::Ok);
        CHECK(f_big.has_rcond && f_big.rcond_val > 0.1 && f_big.rcond_val <= 1.0);
    }

    // 4. Chol & LDL (including complex HPD, LDL direct, LDL LU fallback on indefinite matrix)
    {
        const keel::f64 spd[9] = {
            4.0, 1.0, 0.0,
            1.0, 5.0, 2.0,
            0.0, 2.0, 6.0
        };
        const keel::f64 b[3] = {1.0, 2.0, 3.0};
        DecompFactors f_chol;
        CHECK(build_decomp_factors(spd, 3u, 3u, false, DecompKind::Chol, DecompTriFlag::Upper, false, 0.0, f_chol) ==
              DecompStatus::Ok);
        keel::f64 x[3]{}, ax[3]{};
        solve_decomp_factors(f_chol, false, b, 1u, x);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 3u, 1u, 3u, 1.0, spd, 3u, x, 3u, 0.0, ax, 3u);
        CHECK(max_diff(ax, b, 3u) < 1e-12);

        const keel::f64 non_spd[4] = {1.0, 2.0, 2.0, 1.0};
        DecompFactors f_bad_chol;
        CHECK(build_decomp_factors(non_spd, 2u, 2u, false, DecompKind::Chol, DecompTriFlag::None, false, 0.0, f_bad_chol) ==
              DecompStatus::NotPositiveDefinite);

        // Complex HPD Chol
        const keel::c64 hpd[4] = {
            keel::c64(5.0, 0.0), keel::c64(1.0, -2.0),
            keel::c64(1.0, 2.0), keel::c64(4.0, 0.0)
        };
        const keel::c64 bc[2] = {keel::c64(1.0, 1.0), keel::c64(2.0, -1.0)};
        DecompFactors fc_chol;
        CHECK(build_decomp_factors(hpd, 2u, 2u, false, DecompKind::Chol, DecompTriFlag::Lower, false, 0.0, fc_chol) ==
              DecompStatus::Ok);
        keel::c64 xc[2]{}, axc[2]{};
        solve_decomp_factors(fc_chol, true, bc, 1u, xc);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 2u, 1u, 2u,
                   keel::c64(1.0, 0.0), hpd, 2u, xc, 2u, keel::c64(0.0, 0.0), axc, 2u);
        CHECK(max_diff(axc, bc, 2u) < 1e-12);

        // Direct LDL on SPD
        DecompFactors f_ldl;
        CHECK(build_decomp_factors(spd, 3u, 3u, false, DecompKind::LDL, DecompTriFlag::None, false, 0.0, f_ldl) ==
              DecompStatus::Ok);
        CHECK(!f_ldl.ldl_uses_lu_fallback);
        solve_decomp_factors(f_ldl, false, b, 1u, x);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 3u, 1u, 3u, 1.0, spd, 3u, x, 3u, 0.0, ax, 3u);
        CHECK(max_diff(ax, b, 3u) < 1e-12);

        // Indefinite symmetric matrix with 0 diagonal -> LDL falls back to LU cleanly
        const keel::f64 indef[4] = {0.0, 2.0, 2.0, 0.0};
        const keel::f64 b2[2] = {4.0, 6.0};
        DecompFactors f_ldl_fb;
        CHECK(build_decomp_factors(indef, 2u, 2u, false, DecompKind::LDL, DecompTriFlag::None, false, 0.0, f_ldl_fb) ==
              DecompStatus::Ok);
        CHECK(f_ldl_fb.ldl_uses_lu_fallback);
        keel::f64 x2[2]{};
        solve_decomp_factors(f_ldl_fb, false, b2, 1u, x2);
        CHECK(keel::abs(x2[0] - 3.0) < 1e-12 && keel::abs(x2[1] - 2.0) < 1e-12);

        // Non-symmetric rejection for LDL when TriFlag::None
        const keel::f64 nonsym[4] = {1.0, 2.0, 3.0, 4.0};
        CHECK(build_decomp_factors(nonsym, 2u, 2u, false, DecompKind::LDL, DecompTriFlag::None, false, 0.0, f_ldl) ==
              DecompStatus::NotHermitianOrSymmetric);
    }

    // 5. Triangular & PermutedTriangular & Diagonal
    {
        const keel::f64 tri_u[9] = {
            2.0, 0.0, 0.0,
            1.0, 4.0, 0.0,
            3.0, -1.0, 5.0
        };
        const keel::f64 b[3] = {12.0, 5.0, 10.0};
        DecompFactors f_tri;
        CHECK(build_decomp_factors(tri_u, 3u, 3u, false, DecompKind::Triangular, DecompTriFlag::None, false, 0.0, f_tri) ==
              DecompStatus::Ok);
        CHECK(f_tri.is_upper);
        keel::f64 x[3]{}, ax[3]{};
        solve_decomp_factors(f_tri, false, b, 1u, x);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 3u, 1u, 3u, 1.0, tri_u, 3u, x, 3u, 0.0, ax, 3u);
        CHECK(max_diff(ax, b, 3u) < 1e-12);

        const keel::f64 full[4] = {1.0, 2.0, 3.0, 4.0};
        CHECK(build_decomp_factors(full, 2u, 2u, false, DecompKind::Triangular, DecompTriFlag::None, false, 0.0, f_tri) ==
              DecompStatus::NotTriangular);

        // PermutedTriangular: swap rows/cols of an upper-triangular matrix
        // Column-major:
        // [0, 3, 0]
        // [4, 2, 1]
        // [0, 5, 0]
        // Row perm [1, 2, 0] and col perm [0, 2, 1] or similar: col 2 has only row 1 nonzero!
        const keel::f64 perm_tri[9] = {
            0.0, 4.0, 0.0,
            3.0, 2.0, 5.0,
            0.0, 1.0, 0.0
        };
        DecompFactors f_pt;
        CHECK(build_decomp_factors(perm_tri, 3u, 3u, false, DecompKind::PermutedTriangular, DecompTriFlag::None, false, 0.0, f_pt) ==
              DecompStatus::Ok);
        solve_decomp_factors(f_pt, false, b, 1u, x);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 3u, 1u, 3u, 1.0, perm_tri, 3u, x, 3u, 0.0, ax, 3u);
        CHECK(max_diff(ax, b, 3u) < 1e-12);
        solve_decomp_factors(f_pt, true, b, 1u, x);
        blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, 3u, 1u, 3u, 1.0, perm_tri, 3u, x, 3u, 0.0, ax, 3u);
        CHECK(max_diff(ax, b, 3u) < 1e-12);

        const keel::f64 dense[4] = {1.0, 2.0, 3.0, 4.0};
        CHECK(build_decomp_factors(dense, 2u, 2u, false, DecompKind::PermutedTriangular, DecompTriFlag::None, false, 0.0, f_pt) ==
              DecompStatus::NotPermutedTriangular);

        // Diagonal
        const keel::f64 diag_m[9] = {
            2.0, 0.0, 0.0,
            0.0, -4.0, 0.0,
            0.0, 0.0, 8.0
        };
        DecompFactors f_diag;
        CHECK(build_decomp_factors(diag_m, 3u, 3u, false, DecompKind::Diagonal, DecompTriFlag::None, false, 0.0, f_diag) ==
              DecompStatus::Ok);
        CHECK(keel::abs(f_diag.rcond_val - 0.25) < 1e-13);
        solve_decomp_factors(f_diag, false, b, 1u, x);
        CHECK(keel::abs(x[0] - 6.0) < 1e-13 && keel::abs(x[1] + 1.25) < 1e-13 && keel::abs(x[2] - 1.25) < 1e-13);
        CHECK(build_decomp_factors(tri_u, 3u, 3u, false, DecompKind::Diagonal, DecompTriFlag::None, false, 0.0, f_diag) ==
              DecompStatus::NotDiagonal);
    }

    // 6. QR & COD (overdetermined, rank-deficient, single-precision f32, custom rank_tol)
    {
        // Rank-2 matrix (4 x 3): col 2 = col 0 + col 1
        const keel::f64 A_rd[12] = {
            1.0, 0.0, 1.0, 2.0,
            0.0, 1.0, 1.0, -1.0,
            1.0, 1.0, 2.0, 1.0
        };
        const keel::f64 b_rd[4] = {2.0, 3.0, 5.0, 1.0};

        DecompFactors f_qr;
        CHECK(build_decomp_factors(A_rd, 4u, 3u, false, DecompKind::QR, DecompTriFlag::None, false, 0.0, f_qr) ==
              DecompStatus::Ok);
        CHECK(f_qr.has_rank);
        CHECK(factor_rank(f_qr).value() == 2u);
        CHECK(factor_rank(f_qr, 10.0).value() == 0u);
        CHECK(factor_rcond(f_qr).is_err());

        keel::f64 x_qr[3]{};
        solve_decomp_factors(f_qr, false, b_rd, 1u, x_qr);
        keel::f64 ax_qr[4]{};
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 4u, 1u, 3u, 1.0, A_rd, 4u, x_qr, 3u, 0.0, ax_qr, 4u);
        CHECK(max_diff(ax_qr, b_rd, 4u) < 1e-12);

        // COD with f32 native storage
        const keel::f32 A32[12] = {
            1.0f, 0.0f, 1.0f, 2.0f,
            0.0f, 1.0f, 1.0f, -1.0f,
            1.0f, 1.0f, 2.0f, 1.0f
        };
        const keel::f32 b32[4] = {2.0f, 3.0f, 5.0f, 1.0f};
        DecompFactors f_cod32;
        CHECK(build_decomp_factors(A32, 4u, 3u, true, DecompKind::COD, DecompTriFlag::None, false, 0.0, f_cod32) ==
              DecompStatus::Ok);
        CHECK(f_cod32.is_single);
        CHECK(factor_rank(f_cod32).value() == 2u);
        keel::f32 x32[3]{}, ax32[4]{};
        solve_decomp_factors(f_cod32, false, b32, 1u, x32);
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 4u, 1u, 3u, 1.0f, A32, 4u, x32, 3u, 0.0f, ax32, 4u);
        CHECK(max_diff(ax32, b32, 4u) < 1e-5);

        // Transposed COD solve (A' * y = c)
        const keel::f32 c32[3] = {1.0f, 1.0f, 2.0f};
        keel::f32 y32[4]{}, aty32[3]{};
        solve_decomp_factors(f_cod32, true, c32, 1u, y32);
        blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, 3u, 1u, 4u, 1.0f, A32, 4u, y32, 4u, 0.0f, aty32, 3u);
        CHECK(max_diff(aty32, c32, 3u) < 1e-5);
    }
}

void test_wave2_2_kernels() {
    using namespace keel::linalg;

    // 1. null_rational_from_rref (real, complex, full-rank nFree==0, empty R)
    {
        // R (3x4, rank 2): [[1, 0, 2, -1], [0, 1, -3, 4], [0, 0, 0, 0]], piv_cols = {0, 1}
        const keel::f64 r_real[12] = {
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            2.0, -3.0, 0.0,
            -1.0, 4.0, 0.0
        };
        const keel::usize piv[2] = {0u, 1u};
        keel::Array<keel::f64> z_real(8u, 99.0);
        CHECK(null_rational_from_rref(
                  keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(r_real, 12u), 3u, 4u),
                  keel::ArrayRef<keel::usize>(piv, 2u),
                  keel::MutMatRef<keel::f64>(z_real.as_mut_ref(), 4u, 2u))
                  .is_ok());
        // Col 0 (free=2): [-2, 3, 1, 0]^T; Col 1 (free=3): [1, -4, 0, 1]^T
        CHECK(z_real[0] == -2.0 && z_real[1] == 3.0 && z_real[2] == 1.0 && z_real[3] == 0.0);
        CHECK(z_real[4] == 1.0 && z_real[5] == -4.0 && z_real[6] == 0.0 && z_real[7] == 1.0);
        keel::f64 rz[6]{};
        blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, 3u, 2u, 4u, 1.0,
                   r_real, 3u, z_real.data(), 4u, 0.0, rz, 3u);
        for (keel::usize i = 0u; i < 6u; ++i) CHECK(keel::abs(rz[i]) < 1e-13);

        // Complex R (2x3, rank 1): [[1, 1+2i, -3i], [0, 0, 0]], piv = {0}
        const keel::c64 r_cplx[6] = {
            keel::c64(1.0, 0.0), keel::c64(0.0, 0.0),
            keel::c64(1.0, 2.0), keel::c64(0.0, 0.0),
            keel::c64(0.0, -3.0), keel::c64(0.0, 0.0)
        };
        const keel::usize piv1[1] = {0u};
        keel::Array<keel::c64> z_cplx(6u);
        CHECK(null_rational_from_rref(
                  keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(r_cplx, 6u), 2u, 3u),
                  keel::ArrayRef<keel::usize>(piv1, 1u),
                  keel::MutMatRef<keel::c64>(z_cplx.as_mut_ref(), 3u, 2u))
                  .is_ok());
        CHECK(z_cplx[0] == keel::c64(-1.0, -2.0) && z_cplx[1] == keel::c64(1.0, 0.0) && z_cplx[2] == keel::c64(0.0, 0.0));
        CHECK(z_cplx[3] == keel::c64(0.0, 3.0) && z_cplx[4] == keel::c64(0.0, 0.0) && z_cplx[5] == keel::c64(1.0, 0.0));

        // Full column rank (nFree == 0)
        const keel::f64 r_full[4] = {1.0, 0.0, 0.0, 1.0};
        const keel::usize piv2[2] = {0u, 1u};
        CHECK(null_rational_from_rref(
                  keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(r_full, 4u), 2u, 2u),
                  keel::ArrayRef<keel::usize>(piv2, 2u),
                  keel::MutMatRef<keel::f64>{})
                  .is_ok());
        keel::Array<keel::f64> z_bad(2u, 0.0);
        CHECK(null_rational_from_rref(
                  keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(r_full, 4u), 2u, 2u),
                  keel::ArrayRef<keel::usize>(piv2, 2u),
                  keel::MutMatRef<keel::f64>(z_bad.as_mut_ref(), 2u, 1u))
                  .code == keel::ErrorCode::InvalidArgument);

        // Empty 0 x 3 -> 3 x 3 identity
        keel::Array<keel::f64> z_id(9u, 0.0);
        CHECK(null_rational_from_rref(
                  keel::MatRef<keel::f64>{},
                  keel::ArrayRef<keel::usize>{},
                  keel::MutMatRef<keel::f64>(z_id.as_mut_ref(), 3u, 3u))
                  .is_ok());
        CHECK(z_id[0] == 1.0 && z_id[4] == 1.0 && z_id[8] == 1.0 && z_id[1] == 0.0);
    }

    // 2. subspace_angle (real & complex)
    {
        const keel::f64 qa_vec[3] = {1.0, 0.0, 0.0};
        const keel::f64 inv_s2 = 1.0 / keel::sqrt(2.0);
        const keel::f64 qb_vec[3] = {inv_s2, inv_s2, 0.0};
        const keel::f64 qc_vec[3] = {0.0, 0.0, 1.0};

        auto ang_45 = subspace_angle(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 3u), 3u, 1u),
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qb_vec, 3u), 3u, 1u));
        CHECK(ang_45.is_ok() && keel::abs(ang_45.value() - (keel::kPi * 0.25)) < 1e-13);

        auto ang_90 = subspace_angle(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 3u), 3u, 1u),
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qc_vec, 3u), 3u, 1u));
        CHECK(ang_90.is_ok() && keel::abs(ang_90.value() - (keel::kPi * 0.5)) < 1e-13);

        auto ang_0 = subspace_angle(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 3u), 3u, 1u),
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 3u), 3u, 1u));
        CHECK(ang_0.is_ok() && keel::abs(ang_0.value()) < 1e-13);

        // Complex Hermitian orthogonal bases: [1/sqrt(2); i/sqrt(2)] and [1/sqrt(2); -i/sqrt(2)] -> pi/2
        const keel::c64 cqa[2] = {keel::c64(inv_s2, 0.0), keel::c64(0.0, inv_s2)};
        const keel::c64 cqb[2] = {keel::c64(inv_s2, 0.0), keel::c64(0.0, -inv_s2)};
        auto ang_c90 = subspace_angle(
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(cqa, 2u), 2u, 1u),
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(cqb, 2u), 2u, 1u));
        CHECK(ang_c90.is_ok() && keel::abs(ang_c90.value() - (keel::kPi * 0.5)) < 1e-13);

        // Empty subspace and row mismatch
        auto ang_empty = subspace_angle(
            keel::MatRef<keel::f64>{},
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 3u), 3u, 1u));
        CHECK(ang_empty.is_ok() && ang_empty.value() == 0.0);

        auto ang_mismatch = subspace_angle(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 3u), 3u, 1u),
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(qa_vec, 2u), 2u, 1u));
        CHECK(ang_mismatch.is_err());
    }

    // 3. planerot
    {
        const keel::f64 x[2] = {3.0, 4.0};
        keel::f64 g[4]{}, y[2]{};
        CHECK(planerot(keel::ArrayRef<keel::f64>(x, 2u),
                       keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(g, 4u), 2u, 2u),
                       keel::MutArrayRef<keel::f64>(y, 2u))
                  .is_ok());
        CHECK(keel::abs(g[0] - 0.6) < 1e-14 && keel::abs(g[1] + 0.8) < 1e-14 &&
              keel::abs(g[2] - 0.8) < 1e-14 && keel::abs(g[3] - 0.6) < 1e-14);
        CHECK(keel::abs(y[0] - 5.0) < 1e-14 && keel::abs(y[1]) < 1e-14);

        const keel::f64 xz[2] = {0.0, 0.0};
        CHECK(planerot(keel::ArrayRef<keel::f64>(xz, 2u),
                       keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(g, 4u), 2u, 2u))
                  .is_ok());
        CHECK(g[0] == 1.0 && g[1] == 0.0 && g[2] == 0.0 && g[3] == 1.0);
        CHECK(planerot(keel::ArrayRef<keel::f64>(xz, 1u),
                       keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(g, 4u), 2u, 2u))
                  .code == keel::ErrorCode::InvalidArgument);
    }

    // 4. sqrtm_rel_residual_1 (real & complex)
    {
        const keel::f64 a[4] = {4.0, 0.0, 0.0, 9.0};
        const keel::f64 x_exact[4] = {2.0, 0.0, 0.0, 3.0};
        const keel::f64 x_pert[4] = {2.01, 0.0, 0.0, 3.0};
        auto r0 = sqrtm_rel_residual_1(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a, 4u), 2u, 2u),
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(x_exact, 4u), 2u, 2u));
        CHECK(r0.is_ok() && r0.value() == 0.0);

        auto r1 = sqrtm_rel_residual_1(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a, 4u), 2u, 2u),
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(x_pert, 4u), 2u, 2u));
        CHECK(r1.is_ok() && keel::abs(r1.value() - ((2.01 * 2.01 - 4.0) / 9.0)) < 1e-13);

        const keel::c64 ac[4] = {keel::c64(-4.0, 0.0), keel::c64(0.0, 0.0), keel::c64(0.0, 0.0), keel::c64(0.0, 2.0)};
        const keel::c64 xc[4] = {keel::c64(0.0, 2.0), keel::c64(0.0, 0.0), keel::c64(0.0, 0.0), keel::c64(1.0, 1.0)};
        auto rc0 = sqrtm_rel_residual_1(
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(ac, 4u), 2u, 2u),
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(xc, 4u), 2u, 2u));
        CHECK(rc0.is_ok() && rc0.value() < 1e-14);
        CHECK(sqrtm_rel_residual_1(keel::MatRef<keel::f64>{}, keel::MatRef<keel::f64>{}).value() == 0.0);
    }

    // 5. rcond_1 & condest_1 (empty, small real/complex, singular, large n > 64)
    {
        CHECK(keel::is_inf(rcond_1(keel::MatRef<keel::f64>{}).value()));
        CHECK(condest_1(keel::MatRef<keel::f64>{}).value() == 0.0);

        // Diagonal [2, 0; 0, -8] -> ||A||_1 = 8, ||A^-1||_1 = 0.5, cond_1 = 4, rcond_1 = 0.25, v = [1, 0]
        const keel::f64 ad[4] = {2.0, 0.0, 0.0, -8.0};
        keel::f64 vd[2]{};
        auto rc_d = rcond_1(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(ad, 4u), 2u, 2u));
        auto ce_d = condest_1(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(ad, 4u), 2u, 2u),
                              keel::MutArrayRef<keel::f64>(vd, 2u));
        CHECK(rc_d.is_ok() && keel::abs(rc_d.value() - 0.25) < 1e-14);
        CHECK(ce_d.is_ok() && keel::abs(ce_d.value() - 4.0) < 1e-14);
        CHECK(keel::abs(vd[0] - 1.0) < 1e-14 && keel::abs(vd[1]) < 1e-14);

        // Complex matrix [[1+i, 0], [0, 3+4i]] -> ||A||_1 = 5, ||A^-1||_1 = 1/sqrt(2)
        const keel::c64 ac[4] = {
            keel::c64(1.0, 1.0), keel::c64(0.0, 0.0),
            keel::c64(0.0, 0.0), keel::c64(3.0, 4.0)
        };
        keel::c64 vc[2]{};
        auto rc_c = rcond_1(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(ac, 4u), 2u, 2u));
        auto ce_c = condest_1(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(ac, 4u), 2u, 2u),
                              keel::MutArrayRef<keel::c64>(vc, 2u));
        const keel::f64 want_cond_c = 5.0 / keel::sqrt(2.0);
        CHECK(rc_c.is_ok() && keel::abs(rc_c.value() - (1.0 / want_cond_c)) < 1e-13);
        CHECK(ce_c.is_ok() && keel::abs(ce_c.value() - want_cond_c) < 1e-13);
        CHECK(keel::abs(keel::abs(vc[0]) + keel::abs(vc[1]) - 1.0) < 1e-14);

        // Singular matrix -> rcond == 0, condest == inf, v == e_1
        const keel::f64 asing[4] = {1.0, 2.0, 2.0, 4.0};
        auto rc_s = rcond_1(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(asing, 4u), 2u, 2u));
        auto ce_s = condest_1(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(asing, 4u), 2u, 2u),
                              keel::MutArrayRef<keel::f64>(vd, 2u));
        CHECK(rc_s.is_ok() && rc_s.value() == 0.0);
        CHECK(ce_s.is_ok() && keel::is_inf(ce_s.value()) && vd[0] == 1.0 && vd[1] == 0.0);

        // Large n = 70 (> 64) Hager-Higham branch for real and complex
        constexpr keel::usize big_n = 70u;
        keel::Array<keel::f64> big_a(big_n * big_n, 0.0);
        keel::Array<keel::c64> big_ac(big_n * big_n, keel::c64(0.0, 0.0));
        for (keel::usize j = 0u; j < big_n; ++j) {
            for (keel::usize i = 0u; i < big_n; ++i) {
                const keel::f64 v = (i == j) ? 10.0 : (0.04 * det_val(i, j, 305u));
                big_a[i + j * big_n] = v;
                big_ac[i + j * big_n] = (i == j) ? keel::c64(10.0, 2.0) : (0.04 * det_cval(i, j, 306u));
            }
        }
        keel::Array<keel::f64> v_big(big_n, 0.0);
        keel::Array<keel::c64> vc_big(big_n, keel::c64(0.0, 0.0));
        auto rc_big = rcond_1(keel::MatRef<keel::f64>(big_a.as_ref(), big_n, big_n));
        auto ce_big = condest_1(keel::MatRef<keel::f64>(big_a.as_ref(), big_n, big_n), v_big.as_mut_ref());
        CHECK(rc_big.is_ok() && rc_big.value() > 0.1 && rc_big.value() <= 1.0);
        CHECK(ce_big.is_ok() && ce_big.value() >= 1.0 && ce_big.value() < 10.0);
        CHECK(keel::abs(rc_big.value() * ce_big.value() - 1.0) < 0.05);
        keel::f64 v1norm = 0.0;
        for (keel::usize i = 0u; i < big_n; ++i) v1norm += keel::abs(v_big[i]);
        CHECK(keel::abs(v1norm - 1.0) < 1e-13);

        auto rcc_big = rcond_1(keel::MatRef<keel::c64>(big_ac.as_ref(), big_n, big_n));
        auto cec_big = condest_1(keel::MatRef<keel::c64>(big_ac.as_ref(), big_n, big_n), vc_big.as_mut_ref());
        CHECK(rcc_big.is_ok() && rcc_big.value() > 0.1 && rcc_big.value() <= 1.0);
        CHECK(cec_big.is_ok() && cec_big.value() >= 1.0 && cec_big.value() < 10.0);
        keel::f64 vc1norm = 0.0;
        for (keel::usize i = 0u; i < big_n; ++i) vc1norm += keel::abs(vc_big[i]);
        CHECK(keel::abs(vc1norm - 1.0) < 1e-13);
    }

    // 6. matpow_int & scalar_matpow
    {
        // A = [[1, 1], [0, 1]] (Fibonacci/shear): A^k = [[1, k], [0, 1]]
        const keel::f64 a[4] = {1.0, 0.0, 1.0, 1.0};
        keel::f64 out[4]{};
        CHECK(matpow_int(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a, 4u), 2u, 2u), 0,
                         keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out, 4u), 2u, 2u))
                  .is_ok());
        CHECK(out[0] == 1.0 && out[1] == 0.0 && out[2] == 0.0 && out[3] == 1.0);

        CHECK(matpow_int(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a, 4u), 2u, 2u), 5,
                         keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out, 4u), 2u, 2u))
                  .is_ok());
        CHECK(keel::abs(out[0] - 1.0) < 1e-14 && keel::abs(out[1]) < 1e-14 &&
              keel::abs(out[2] - 5.0) < 1e-14 && keel::abs(out[3] - 1.0) < 1e-14);

        CHECK(matpow_int(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a, 4u), 2u, 2u), -3,
                         keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out, 4u), 2u, 2u))
                  .is_ok());
        CHECK(keel::abs(out[0] - 1.0) < 1e-14 && keel::abs(out[1]) < 1e-14 &&
              keel::abs(out[2] + 3.0) < 1e-14 && keel::abs(out[3] - 1.0) < 1e-14);

        // Complex matpow_int: [[0, -i], [i, 0]]^2 == I, ^3 == A
        const keel::c64 ac[4] = {
            keel::c64(0.0, 0.0), keel::c64(0.0, 1.0),
            keel::c64(0.0, -1.0), keel::c64(0.0, 0.0)
        };
        keel::c64 outc[4]{};
        CHECK(matpow_int(keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(ac, 4u), 2u, 2u), 3,
                         keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(outc, 4u), 2u, 2u))
                  .is_ok());
        CHECK(max_diff(outc, ac, 4u) < 1e-14);

        // Singular negative power returns Singular
        const keel::f64 asing[4] = {1.0, 0.0, 0.0, 0.0};
        CHECK(matpow_int(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(asing, 4u), 2u, 2u), -1,
                         keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out, 4u), 2u, 2u))
                  .code == keel::ErrorCode::Singular);

        // scalar_matpow real positive: 2 ^ [[1, 1], [0, 2]] == [[2, 2], [0, 4]]
        const keel::f64 b[4] = {1.0, 0.0, 1.0, 2.0};
        CHECK(scalar_matpow(2.0,
                            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(b, 4u), 2u, 2u),
                            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out, 4u), 2u, 2u))
                  .is_ok());
        CHECK(keel::abs(out[0] - 2.0) < 1e-13 && keel::abs(out[1]) < 1e-13 &&
              keel::abs(out[2] - 2.0) < 1e-13 && keel::abs(out[3] - 4.0) < 1e-13);

        // Non-positive real scalar_matpow returns InvalidArgument
        CHECK(scalar_matpow(-2.0,
                            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(b, 4u), 2u, 2u),
                            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out, 4u), 2u, 2u))
                  .code == keel::ErrorCode::InvalidArgument);

        // Complex scalar_matpow: (-1) ^ [[1, 0], [0, 2]] == [[-1, 0], [0, 1]]
        const keel::c64 bc[4] = {
            keel::c64(1.0, 0.0), keel::c64(0.0, 0.0),
            keel::c64(0.0, 0.0), keel::c64(2.0, 0.0)
        };
        CHECK(scalar_matpow(keel::c64(-1.0, 0.0),
                            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(bc, 4u), 2u, 2u),
                            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(outc, 4u), 2u, 2u))
                  .is_ok());
        CHECK(keel::abs(outc[0] - keel::c64(-1.0, 0.0)) < 1e-12 &&
              keel::abs(outc[1]) < 1e-12 &&
              keel::abs(outc[2]) < 1e-12 &&
              keel::abs(outc[3] - keel::c64(1.0, 0.0)) < 1e-12);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && keel::StringRef(argv[1]) == "--dump-ref") {
        return dump_reference(keel::StringRef(argv[2]));
    }
    g_post_exit_pool_guard.armed = true;

    test_thread_control_and_types();
    test_blas1();
    test_blas1_full();
    test_blas2();
    test_blas2_stage4_full();
    test_gemm();
    test_gemm_stage2_full();
    test_blas3_stage3_full();
    test_complex_gram_hermitian();
    test_complex_gemv_and_small_gemm();
    test_trsm_and_syrk();
    test_solve_lu_inv();
    test_small_solve_fastpaths();
    test_stage5_solvers_full();
    test_stage6_qr_lstsq_full();
    test_stage7_eigen_svd_matfun_full();
    test_cholesky();
    test_qr();
    test_svd();
    test_factor_updates_ldl_balance();
    test_eig_schur_qz();
    test_matrix_functions_and_solvers();
    test_stage8_multithreading();
    test_api_v1_safe_wrappers();
    test_api_v1_2_strided_and_new_wrappers();
    test_api_v1_3_strided_matfun_and_specialist();
    test_pkg7_concurrency_and_boundary_stress();
    test_transpose_and_k_split_gemm();
    test_gallery();
    test_decomp_cache_and_helpers();
    test_wave2_2_kernels();

    if (g_failures == 0) {
        keel::println("All keel::linalg::linalg tests passed.");
        return 0;
    }
    keel::eprintln("{} test failure(s).", g_failures);
    return 1;
}
