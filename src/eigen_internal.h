#pragma once

#include "qr_internal.h"

namespace keel::linalg::eig_detail {

using qr_detail::abs_mod;
using qr_detail::abs_sq;
using qr_detail::conj_val;
using qr_detail::copy_rect;
using qr_detail::dot_contig;
using qr_detail::imag_part;
using qr_detail::is_zero_val;
using qr_detail::kIsComplex;
using qr_detail::larfb_impl;
using qr_detail::larfg_impl;
using qr_detail::larft_impl;
using qr_detail::one_val;
using qr_detail::real_part;
using qr_detail::ReflectorDirect;
using qr_detail::ReflectorStore;
using qr_detail::zero_val;

template <typename T>
inline void apply_scale_matrix(usize m, usize n, RealOf<T> from, RealOf<T> to, T* A, usize lda) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0 || from == to) return;
    const R factor = to / from;
    if (keel::is_finite(factor) && factor != R(0)) {
        qr_detail::scale_block_inplace(m, n, factor, A, lda);
        return;
    }
    const R smlnum = Limits<R>::kMinPositive / Limits<R>::kEpsilon;
    const R bignum = R(1) / smlnum;
    R cfrom = from;
    R cto = to;
    for (;;) {
        const R cfrom1 = cfrom * smlnum;
        R mul = R(1);
        bool done = false;
        if (cfrom1 == cfrom) {
            mul = cto / cfrom;
            done = true;
        } else {
            const R cto1 = cto / bignum;
            if (keel::abs(cfrom1) > keel::abs(cto) && cto != R(0)) {
                mul = smlnum;
                cfrom = cfrom1;
            } else if (keel::abs(cto1) > keel::abs(cfrom)) {
                mul = bignum;
                cto = cto1;
            } else {
                mul = cto / cfrom;
                done = true;
            }
        }
        qr_detail::scale_block_inplace(m, n, mul, A, lda);
        if (done) break;
    }
}

// Small dense Gaussian elimination with complete pivoting for n <= MaxN (used by lasy2 / tgsy2).
// Solves M * x = rhs in place; `M` is n x n column-major, `rhs` has length n.
template <typename R, usize MaxN>
inline void solve_small_ge_cp(usize n, R* M, R* rhs, R& scale) noexcept {
    scale = R(1);
    if (n == 0) return;

    usize col_perm[MaxN];
    for (usize i = 0; i < n; ++i) col_perm[i] = i;

    const R smin = Limits<R>::kMinPositive * R(16) / Limits<R>::kEpsilon;

    for (usize k = 0; k < n; ++k) {
        usize pr = k, pc = k;
        R best = R(0);
        for (usize j = k; j < n; ++j) {
            for (usize i = k; i < n; ++i) {
                const R v = keel::abs(M[i + j * n]);
                if (v > best) {
                    best = v;
                    pr = i;
                    pc = j;
                }
            }
        }
        if (pr != k) {
            for (usize j = k; j < n; ++j) keel::swap(M[k + j * n], M[pr + j * n]);
            keel::swap(rhs[k], rhs[pr]);
        }
        if (pc != k) {
            for (usize i = 0; i < n; ++i) keel::swap(M[i + k * n], M[i + pc * n]);
            keel::swap(col_perm[k], col_perm[pc]);
        }

        R piv = M[k + k * n];
        if (keel::abs(piv) < smin) {
            piv = (piv >= R(0)) ? smin : -smin;
            M[k + k * n] = piv;
        }
        const R inv_piv = R(1) / piv;
        for (usize i = k + 1; i < n; ++i) {
            const R f = M[i + k * n] * inv_piv;
            M[i + k * n] = R(0);
            for (usize j = k + 1; j < n; ++j) {
                M[i + j * n] -= f * M[k + j * n];
            }
            rhs[i] -= f * rhs[k];
        }
    }

    R x_perm[MaxN];
    for (usize ii = n; ii > 0; --ii) {
        const usize i = ii - 1;
        R s = rhs[i];
        for (usize j = i + 1; j < n; ++j) s -= M[i + j * n] * x_perm[j];
        const R d = keel::abs(M[i + i * n]);
        if (d < R(1) && keel::abs(s) > d * R(0.25) / Limits<R>::kMinPositive) {
            const R fac = R(0.5) * d / keel::abs(s);
            for (usize q = i + 1; q < n; ++q) x_perm[q] *= fac;
            s *= fac;
            scale *= fac;
        }
        x_perm[i] = s / M[i + i * n];
    }

    for (usize i = 0; i < n; ++i) rhs[col_perm[i]] = x_perm[i];
}

// Solves op(TL) * X + isgn * X * op(TR) = scale * B for 1<=n1,n2<=2 (column-major).
template <typename R>
inline void lasy2_impl(bool trl, bool trr, i32 isgn, usize n1, usize n2, const R* TL, usize ldtl, const R* TR,
                       usize ldtr, const R* B, usize ldb, R& scale, R* X, usize ldx) noexcept {
    scale = R(1);
    if (n1 == 0 || n2 == 0) return;
    const R sgn = as<R>(isgn);
    auto tl = [&](usize i, usize j) noexcept -> R { return trl ? TL[j + i * ldtl] : TL[i + j * ldtl]; };
    auto tr = [&](usize i, usize j) noexcept -> R { return trr ? TR[j + i * ldtr] : TR[i + j * ldtr]; };

    if (n1 == 1 && n2 == 1) {
        R denom = tl(0, 0) + sgn * tr(0, 0);
        const R smin = Limits<R>::kMinPositive * R(16) / Limits<R>::kEpsilon;
        if (keel::abs(denom) < smin) denom = (denom >= R(0)) ? smin : -smin;
        X[0] = B[0] / denom;
        return;
    }

    const usize k = n1 * n2;
    R M[16]{};
    R rhs[4]{};
    for (usize j = 0; j < n2; ++j) {
        for (usize i = 0; i < n1; ++i) {
            const usize row = i + j * n1;
            rhs[row] = B[i + j * ldb];
            // (I_n2 kron op(TL)) * vec(X)
            for (usize p = 0; p < n1; ++p) {
                M[row + (p + j * n1) * k] += tl(i, p);
            }
            // sgn * (op(TR)^T kron I_n1) * vec(X)
            for (usize q = 0; q < n2; ++q) {
                M[row + (i + q * n1) * k] += sgn * tr(q, j);
            }
        }
    }

    solve_small_ge_cp<R, 4>(k, M, rhs, scale);
    for (usize j = 0; j < n2; ++j) {
        for (usize i = 0; i < n1; ++i) {
            X[i + j * ldx] = rhs[i + j * n1];
        }
    }
}

// LAPACK *lanv2: standardizes 2x2 real block [[a, b], [c, d]] via orthogonal rotation [[cs, -sn], [sn, cs]]^T.
template <typename R>
inline void lanv2_impl(R& a, R& b, R& c, R& d, R& rt1r, R& rt1i, R& rt2r, R& rt2i, R& cs, R& sn) noexcept {
    cs = R(1);
    sn = R(0);
    if (c == R(0)) {
        rt1r = a;
        rt2r = d;
        rt1i = R(0);
        rt2i = R(0);
        return;
    }
    if (b == R(0)) {
        cs = R(0);
        sn = R(1);
        const R tmp = d;
        d = a;
        a = tmp;
        b = -c;
        c = R(0);
        rt1r = a;
        rt2r = d;
        rt1i = R(0);
        rt2i = R(0);
        return;
    }
    if (a == d && ((b >= R(0)) != (c >= R(0)))) {
        rt1r = a;
        rt2r = a;
        rt1i = keel::sqrt(-b * c);
        rt2i = -rt1i;
        return;
    }
    const R tmp = a - d;
    const R p = R(0.5) * tmp;
    const R bcmax = linalg_detail::linalg_max(keel::abs(b), keel::abs(c));
    const R bcmis =
        linalg_detail::linalg_min(keel::abs(b), keel::abs(c)) * ((b >= R(0)) ? R(1) : R(-1)) * ((c >= R(0)) ? R(1) : R(-1));
    const R scale = linalg_detail::linalg_max(keel::abs(p), bcmax);
    const R z = (p / scale) * p + (bcmax / scale) * bcmis;
    if (z >= R(4) * Limits<R>::kEpsilon) {
        const R zr = p + ((p >= R(0)) ? R(1) : R(-1)) * keel::sqrt(scale) * keel::sqrt(z);
        a = d + zr;
        d -= (bcmax / zr) * bcmis;
        const R tau = keel::hypot(c, zr);
        cs = zr / tau;
        sn = c / tau;
        b -= c;
        c = R(0);
        const R bb = b;
        const R cc = c;
        const R aa = a;
        const R dd = d;
        b = bb;
        c = cc;
        a = aa;
        d = dd;
    } else {
        const R sigma = b + c;
        const R tau = keel::hypot(sigma, tmp);
        cs = keel::sqrt(R(0.5) * (R(1) + keel::abs(sigma) / tau));
        sn = -(p / (tau * cs)) * ((sigma >= R(0)) ? R(1) : R(-1));
        const R aa = a * cs + b * sn;
        const R bb = -a * sn + b * cs;
        const R cc = c * cs + d * sn;
        const R dd = -c * sn + d * cs;
        a = aa * cs + cc * sn;
        b = bb * cs + dd * sn;
        c = -aa * sn + cc * cs;
        d = -bb * sn + dd * cs;
        const R sab = R(0.5) * (a + d);
        a = sab;
        d = sab;
        if (c != R(0)) {
            if (b != R(0)) {
                if ((b >= R(0)) == (c >= R(0))) {
                    const R sab1 = keel::sqrt(keel::abs(b + c));
                    const R sab2 = keel::sqrt(keel::abs(b - c));
                    const R p1 = (sigma >= R(0)) ? (sab1 * sab2) : -(sab1 * sab2);
                    const R cs1 = R(1) / keel::sqrt(R(2) * keel::abs(b + c) * sab2);
                    (void)p1;
                    (void)cs1;
                }
            } else {
                b = -c;
                c = R(0);
                keel::swap(cs, sn);
                sn = -sn;
            }
        }
    }
    rt1r = a;
    rt2r = d;
    if (c == R(0)) {
        rt1i = R(0);
        rt2i = R(0);
    } else {
        rt1i = keel::sqrt(keel::abs(b)) * keel::sqrt(keel::abs(c));
        rt2i = -rt1i;
    }
}

// Solves symmetric tridiagonal secular equation in f64:
//   f(lam) = 1 + rho * sum_{k=0}^{K-1} z[k]^2 / (d[k] - lam) = 0
// with strictly increasing d[0] < ... < d[K-1], z[k] > 0, rho > 0.
// Outputs lambdas[j] (ascending) and exact pole shifts deltas[i + j * K] = d[i] - lambdas[j],
// plus log-product Gu-Eisenstat z_hat[0..K-1] > 0.
inline void solve_secular_trid_f64(usize K, f64 rho, const f64* d, const f64* z, f64* lambdas, f64* deltas,
                                   f64* z_hat, Allocator* alloc) noexcept {
    if (K == 0) return;
    if (K == 1) {
        const f64 shift = rho * z[0] * z[0];
        lambdas[0] = d[0] + shift;
        deltas[0] = -shift;
        z_hat[0] = z[0];
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> z2(K, 0.0, scratch.allocator());
    f64 znorm2 = 0.0;
    for (usize i = 0; i < K; ++i) {
        z2[i] = z[i] * z[i];
        znorm2 += z2[i];
    }

    constexpr f64 eps = Limits<f64>::kEpsilon;
    auto solve_j = [&](usize j) noexcept {
        f64 orig = 0.0;
        f64 lo = 0.0;
        f64 hi = 0.0;
        if (j + 1 < K) {
            const f64 mid = 0.5 * (d[j] + d[j + 1]);
            f64 f_mid = 1.0;
            for (usize k = 0; k < K; ++k) f_mid += (rho * z2[k]) / (d[k] - mid);
            if (f_mid <= 0.0) {
                orig = d[j + 1];
                lo = mid - orig;
                hi = 0.0;
            } else {
                orig = d[j];
                lo = 0.0;
                hi = mid - orig;
            }
        } else {
            orig = d[K - 1];
            lo = 0.0;
            hi = rho * znorm2 + 16.0 * eps * (keel::abs(orig) + rho * znorm2);
        }

        f64 tau = 0.5 * (lo + hi);
        for (usize it = 0; it < 60; ++it) {
            f64 psi = 0.0;
            f64 phi = 0.0;
            f64 dpsi = 0.0;
            f64 dphi = 0.0;
            for (usize k = 0; k <= j; ++k) {
                const f64 dk = (d[k] - orig) - tau;
                const f64 inv_dk = 1.0 / dk;
                const f64 t = (rho * z2[k]) * inv_dk;
                psi += t;
                dpsi += t * inv_dk;
            }
            for (usize k = j + 1; k < K; ++k) {
                const f64 dk = (d[k] - orig) - tau;
                const f64 inv_dk = 1.0 / dk;
                const f64 t = (rho * z2[k]) * inv_dk;
                phi += t;
                dphi += t * inv_dk;
            }
            const f64 f = 1.0 + psi + phi;
            const f64 err_bnd = 4.0 * eps * (1.0 + keel::abs(psi) + keel::abs(phi));
            if (keel::abs(f) <= err_bnd) break;

            if (f < 0.0) {
                if (tau > lo) lo = tau;
            } else {
                if (tau < hi) hi = tau;
            }

            f64 dtau = 0.0;
            if (j + 1 < K) {
                const f64 del_L = (d[j] - orig) - tau;     // < 0
                const f64 del_R = (d[j + 1] - orig) - tau; // > 0
                const f64 c0 = f - del_L * dpsi - del_R * dphi;
                const f64 aq = c0;
                const f64 C1 = dpsi * (del_L * del_L);
                const f64 C2 = dphi * (del_R * del_R);
                const f64 bq = -aq * (del_L + del_R) - C1 - C2;
                const f64 cq = f * del_L * del_R;
                const f64 disc = linalg_detail::linalg_max(0.0, bq * bq - 4.0 * aq * cq);
                const f64 sdisc = keel::sqrt(disc);
                if (bq <= 0.0) {
                    dtau = (bq - sdisc != 0.0) ? ((2.0 * cq) / (-bq + sdisc)) : (-f / (dpsi + dphi));
                } else {
                    dtau = (aq != 0.0) ? ((-bq - sdisc) / (2.0 * aq)) : (-f / (dpsi + dphi));
                }
            } else {
                const f64 df = dpsi + dphi;
                const f64 del_L = (d[K - 1] - orig) - tau; // < 0
                const f64 C1 = df * (del_L * del_L);
                const f64 c0 = f - C1 / del_L;
                dtau = (c0 != 0.0) ? ((f * del_L) / c0) : (-f / df);
            }

            f64 tau_new = tau + dtau;
            if (!(tau_new > lo && tau_new < hi)) {
                tau_new = 0.5 * (lo + hi);
            }
            const f64 step = keel::abs(tau_new - tau);
            tau = tau_new;
            if (step <= 2.0 * eps * linalg_detail::linalg_max(keel::abs(tau), keel::abs(hi - lo))) break;
        }

        lambdas[j] = orig + tau;
        for (usize i = 0; i < K; ++i) {
            deltas[i + j * K] = (d[i] - orig) - tau;
        }
    };
    linalg_detail::parallel_for(K, 48, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) solve_j(j);
    });

    constexpr f64 kTwoP512 = __builtin_bit_cast(f64, u64{1023 + 512} << 52);
    constexpr f64 kTwoM512 = __builtin_bit_cast(f64, u64{1023 - 512} << 52);
    constexpr f64 kTwoP256 = __builtin_bit_cast(f64, u64{1023 + 256} << 52);
    constexpr f64 kTwoM256 = __builtin_bit_cast(f64, u64{1023 - 256} << 52);
    auto rescale_prod = [&](f64& prod, i64& st) noexcept {
        if (prod <= 0.0) {
            prod = 0.0;
            st = i64{0};
            return;
        }
        while (prod < kTwoM512) {
            prod *= kTwoP512;
            st -= i64{1};
        }
        while (prod > kTwoP512) {
            prod *= kTwoM512;
            st += i64{1};
        }
    };

    // Gu-Eisenstat z_hat via exponent-rescaled product (no log/exp overhead)
    auto calc_zhat_i = [&](usize i) noexcept {
        f64 prod = -deltas[i + i * K] / rho;
        if (prod <= 0.0) {
            z_hat[i] = 0.0;
            return;
        }
        i64 st = i64{0};
        usize cnt = 0;
        for (usize j = 0; j < K; ++j) {
            if (j == i) continue;
            const f64 ratio = (-deltas[i + j * K]) / (d[j] - d[i]);
            if (ratio <= 0.0) {
                z_hat[i] = 0.0;
                return;
            }
            prod *= ratio;
            if ((++cnt & usize{7}) == usize{0}) rescale_prod(prod, st);
        }
        rescale_prod(prod, st);
        f64 zh = (prod > 0.0) ? keel::sqrt(prod) : 0.0;
        while (st > i64{0}) {
            zh *= kTwoP256;
            st -= i64{1};
        }
        while (st < i64{0}) {
            zh *= kTwoM256;
            st += i64{1};
        }
        z_hat[i] = zh;
    };
    linalg_detail::parallel_for(K, 64, [&](usize ib, usize ie) noexcept {
        for (usize i = ib; i < ie; ++i) calc_zhat_i(i);
    });
}

// Solves SVD secular equation in f64:
//   f(sig) = 1 + sum_{k=0}^{K-1} z[k]^2 / (ds[k]^2 - sig^2) = 0
// with 0 <= ds[0] < ds[1] < ... < ds[K-1], z[k] > 0.
// Outputs sigmas[j] (ascending) and deltas[i + j * K] = ds[i] - sigmas[j], plus Gu-Eisenstat z_hat.
inline void solve_secular_svd_f64(usize K, const f64* ds, const f64* z, f64* sigmas, f64* deltas, f64* z_hat,
                                  Allocator* alloc) noexcept {
    if (K == 0) return;
    if (K == 1) {
        const f64 sig = keel::hypot(ds[0], z[0]);
        sigmas[0] = sig;
        deltas[0] = ds[0] - sig;
        z_hat[0] = z[0];
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> z2(K, 0.0, scratch.allocator());
    f64 znorm2 = 0.0;
    for (usize i = 0; i < K; ++i) {
        z2[i] = z[i] * z[i];
        znorm2 += z2[i];
    }
    const f64 znorm = keel::sqrt(znorm2);
    constexpr f64 eps = Limits<f64>::kEpsilon;

    auto solve_j = [&](usize j) noexcept {
        f64 orig = 0.0;
        f64 lo = 0.0;
        f64 hi = 0.0;
        if (j + 1 < K) {
            const f64 mid = 0.5 * (ds[j] + ds[j + 1]);
            f64 f_mid = 1.0;
            for (usize k = 0; k < K; ++k) f_mid += z2[k] / ((ds[k] - mid) * (ds[k] + mid));
            if (f_mid <= 0.0) {
                orig = ds[j + 1];
                lo = mid - orig;
                hi = 0.0;
            } else {
                orig = ds[j];
                lo = 0.0;
                hi = mid - orig;
            }
        } else {
            orig = ds[K - 1];
            lo = 0.0;
            hi = keel::hypot(orig, znorm) - orig + keel::abs(z[K - 1]) + 16.0 * eps * linalg_detail::linalg_max(1.0, orig);
        }

        f64 tau = 0.5 * (lo + hi);
        for (usize it = 0; it < 60; ++it) {
            const f64 sig_cur = orig + tau;
            f64 psi = 0.0;
            f64 phi = 0.0;
            f64 dpsi_x = 0.0;
            f64 dphi_x = 0.0;
            for (usize k = 0; k <= j; ++k) {
                const f64 dm = (ds[k] - orig) - tau;
                const f64 dp = ds[k] + sig_cur;
                const f64 inv_den = 1.0 / (dm * dp);
                const f64 t = z2[k] * inv_den;
                psi += t;
                dpsi_x += t * inv_den;
            }
            for (usize k = j + 1; k < K; ++k) {
                const f64 dm = (ds[k] - orig) - tau;
                const f64 dp = ds[k] + sig_cur;
                const f64 inv_den = 1.0 / (dm * dp);
                const f64 t = z2[k] * inv_den;
                phi += t;
                dphi_x += t * inv_den;
            }
            const f64 f = 1.0 + psi + phi;
            if (keel::abs(f) <= 4.0 * eps * (1.0 + keel::abs(psi) + keel::abs(phi))) break;

            if (f < 0.0) {
                if (tau > lo) lo = tau;
            } else {
                if (tau < hi) hi = tau;
            }

            f64 tau_new = 0.0;
            if (j + 1 < K) {
                const f64 del_L = -(((ds[j] - orig) - tau) * (ds[j] + sig_cur));
                const f64 del_R = (((ds[j + 1] - orig) - tau) * (ds[j + 1] + sig_cur));
                const f64 C1 = dpsi_x * (del_L * del_L);
                const f64 C2 = dphi_x * (del_R * del_R);
                const f64 c0 = f + C1 / del_L - C2 / del_R;
                const f64 aq = c0;
                const f64 bq = c0 * (del_R - del_L) + C1 + C2;
                const f64 cq = f * del_L * del_R;
                const f64 disc = linalg_detail::linalg_max(0.0, bq * bq + 4.0 * aq * cq);
                const f64 sdisc = keel::sqrt(disc);
                f64 dx = 0.0;
                if (bq >= 0.0) {
                    dx = (bq + sdisc != 0.0) ? ((-2.0 * cq) / (bq + sdisc)) : 0.0;
                } else {
                    dx = (aq != 0.0) ? ((bq - sdisc) / (2.0 * aq)) : 0.0;
                }
                const f64 s2_new = sig_cur * sig_cur + dx;
                if (s2_new > 0.0) {
                    tau_new = tau + dx / (sig_cur + keel::sqrt(s2_new));
                } else {
                    const f64 df = (dpsi_x + dphi_x) * (2.0 * sig_cur);
                    tau_new = tau - f / df;
                }
            } else {
                const f64 del_L = -(((ds[K - 1] - orig) - tau) * (ds[K - 1] + sig_cur));
                const f64 d_all_x = dpsi_x + dphi_x;
                const f64 C1 = d_all_x * (del_L * del_L);
                const f64 c0 = f + C1 / del_L;
                const f64 dx = (c0 > 0.0) ? ((-f * del_L) / c0) : 0.0;
                const f64 s2_new = sig_cur * sig_cur + dx;
                if (c0 > 0.0 && s2_new > 0.0) {
                    tau_new = tau + dx / (sig_cur + keel::sqrt(s2_new));
                } else {
                    const f64 df = d_all_x * (2.0 * sig_cur);
                    tau_new = tau - f / df;
                }
            }

            if (!(tau_new > lo && tau_new < hi)) {
                tau_new = 0.5 * (lo + hi);
            }
            const f64 step = keel::abs(tau_new - tau);
            tau = tau_new;
            if (step <= 2.0 * eps * linalg_detail::linalg_max(keel::abs(tau), keel::abs(hi - lo))) break;
        }

        sigmas[j] = orig + tau;
        for (usize i = 0; i < K; ++i) {
            deltas[i + j * K] = (ds[i] - orig) - tau;
        }
    };
    linalg_detail::parallel_for(K, 48, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) solve_j(j);
    });

    constexpr f64 kTwoP512 = __builtin_bit_cast(f64, u64{1023 + 512} << 52);
    constexpr f64 kTwoM512 = __builtin_bit_cast(f64, u64{1023 - 512} << 52);
    constexpr f64 kTwoP256 = __builtin_bit_cast(f64, u64{1023 + 256} << 52);
    constexpr f64 kTwoM256 = __builtin_bit_cast(f64, u64{1023 - 256} << 52);
    auto rescale_prod = [&](f64& prod, i64& st) noexcept {
        if (prod <= 0.0) {
            prod = 0.0;
            st = i64{0};
            return;
        }
        while (prod < kTwoM512) {
            prod *= kTwoP512;
            st -= i64{1};
        }
        while (prod > kTwoP512) {
            prod *= kTwoM512;
            st += i64{1};
        }
    };

    auto calc_zhat_i = [&](usize i) noexcept {
        f64 prod = (-deltas[i + i * K]) * (ds[i] + sigmas[i]);
        if (prod <= 0.0) {
            z_hat[i] = 0.0;
            return;
        }
        i64 st = i64{0};
        usize cnt = 0;
        for (usize j = 0; j < K; ++j) {
            if (j == i) continue;
            const f64 num = (-deltas[i + j * K]) * (ds[i] + sigmas[j]);
            const f64 den = (ds[j] - ds[i]) * (ds[j] + ds[i]);
            const f64 ratio = num / den;
            if (ratio <= 0.0) {
                z_hat[i] = 0.0;
                return;
            }
            prod *= ratio;
            if ((++cnt & usize{7}) == usize{0}) rescale_prod(prod, st);
        }
        rescale_prod(prod, st);
        f64 zh = (prod > 0.0) ? keel::sqrt(prod) : 0.0;
        while (st > i64{0}) {
            zh *= kTwoP256;
            st -= i64{1};
        }
        while (st < i64{0}) {
            zh *= kTwoM256;
            st += i64{1};
        }
        z_hat[i] = zh;
    };
    linalg_detail::parallel_for(K, 64, [&](usize ib, usize ie) noexcept {
        for (usize i = ib; i < ie; ++i) calc_zhat_i(i);
    });
}

template <typename R>
inline void secular_trid_um_portable(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, R* d_final, R* UM,
                                     f64* work_f64, Allocator* alloc) noexcept {
    if (K == 0) return;
    f64* deltas = work_f64;
    f64* lambdas = deltas + K * K;
    f64* z_hat = lambdas + K;
    solve_secular_trid_f64(K, rho, d, z, lambdas, deltas, z_hat, alloc);
    if (K == 1) {
        d_final[0] = as<R>(lambdas[0] * orgnrm);
        UM[0] = R(-1);
        return;
    }
    linalg_detail::parallel_for(K, 64, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) {
            f64* dcol = deltas + j * K;
            f64 nsq = 0.0;
            for (usize i = 0; i < K; ++i) {
                const f64 val = z_hat[i] / dcol[i];
                dcol[i] = val;
                nsq += val * val;
            }
            const f64 inv_nrm = (nsq > 0.0) ? (1.0 / keel::sqrt(nsq)) : 0.0;
            R* um_col = UM + j * K;
            for (usize i = 0; i < K; ++i) {
                um_col[i] = as<R>(dcol[i] * inv_nrm);
            }
            d_final[j] = as<R>(lambdas[j] * orgnrm);
        }
    });
}

template <typename R>
inline void secular_svd_uvm_portable(usize K, f64 orgnrm, const f64* ds, const f64* z, R* s_final, R* UM, R* VM,
                                     f64* work_f64, Allocator* alloc) noexcept {
    if (K == 0) return;
    f64* deltas = work_f64;
    f64* sigmas = deltas + K * K;
    f64* z_hat = sigmas + K;
    solve_secular_svd_f64(K, ds, z, sigmas, deltas, z_hat, alloc);
    if (K == 1) {
        s_final[0] = as<R>(sigmas[0] * orgnrm);
        UM[0] = R(-1);
        VM[0] = R(-1);
        return;
    }
    linalg_detail::parallel_for(K, 64, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) {
            f64* dcol = deltas + j * K;
            const f64 sigj = sigmas[j];
            const f64 u0 = z_hat[0] / (dcol[0] * (ds[0] + sigj));
            dcol[0] = u0;
            f64 unrm_sq = u0 * u0;
            f64 vnrm_sq = 1.0;
            for (usize i = 1; i < K; ++i) {
                const f64 uval = z_hat[i] / (dcol[i] * (ds[i] + sigj));
                dcol[i] = uval;
                unrm_sq += uval * uval;
                const f64 vval = ds[i] * uval;
                vnrm_sq += vval * vval;
            }
            const f64 inv_unrm = (unrm_sq > 0.0) ? (1.0 / keel::sqrt(unrm_sq)) : 0.0;
            const f64 inv_vnrm = 1.0 / keel::sqrt(vnrm_sq);
            R* um_col = UM + j * K;
            R* vm_col = VM + j * K;
            um_col[0] = as<R>(u0 * inv_unrm);
            vm_col[0] = as<R>(-inv_vnrm);
            for (usize i = 1; i < K; ++i) {
                const f64 uv = dcol[i];
                um_col[i] = as<R>(uv * inv_unrm);
                vm_col[i] = as<R>((ds[i] * uv) * inv_vnrm);
            }
            s_final[j] = as<R>(sigj * orgnrm);
        }
    });
}

template <typename R>
inline void compute_secular_trid_um(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, R* d_final, R* UM,
                                    Allocator* alloc) noexcept {
    if (K == 0) return;
    ArenaTemp scratch = get_scratch(alloc);
    const usize ld_del = linalg_detail::secular_ld(K);
    f64* work_f64 = scratch.alloc_slice<f64>(K * ld_del + 3 * K, 64).data();
#if defined(KEEL_LINALG_WITH_HIGHWAY)
    if constexpr (sizeof(R) == 4) {
        linalg_detail::secular_trid_um_highway_f32(K, rho, orgnrm, d, z, d_final, UM, work_f64);
    } else {
        linalg_detail::secular_trid_um_highway_f64(K, rho, orgnrm, d, z, d_final, UM, work_f64);
    }
#else
    secular_trid_um_portable(K, rho, orgnrm, d, z, d_final, UM, work_f64, scratch.allocator());
#endif
}

template <typename R>
inline void compute_secular_svd_uvm(usize K, f64 orgnrm, const f64* ds, const f64* z, R* s_final, R* UM, R* VM,
                                    Allocator* alloc) noexcept {
    if (K == 0) return;
    ArenaTemp scratch = get_scratch(alloc);
    const usize ld_del = linalg_detail::secular_ld(K);
    f64* work_f64 = scratch.alloc_slice<f64>(K * ld_del + 3 * K, 64).data();
#if defined(KEEL_LINALG_WITH_HIGHWAY)
    if constexpr (sizeof(R) == 4) {
        linalg_detail::secular_svd_uvm_highway_f32(K, orgnrm, ds, z, s_final, UM, VM, work_f64);
    } else {
        linalg_detail::secular_svd_uvm_highway_f64(K, orgnrm, ds, z, s_final, UM, VM, work_f64);
    }
#else
    secular_svd_uvm_portable(K, orgnrm, ds, z, s_final, UM, VM, work_f64, scratch.allocator());
#endif
}

} // namespace keel::linalg::eig_detail
