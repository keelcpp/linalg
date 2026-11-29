#include "eigen_internal.h"

namespace keel::linalg {

namespace {

using eig_detail::abs_mod;
using eig_detail::apply_scale_matrix;
using eig_detail::conj_val;
using eig_detail::copy_rect;
using eig_detail::dot_contig;
using eig_detail::is_zero_val;
using eig_detail::kIsComplex;
using eig_detail::larfg_impl;
using eig_detail::one_val;
using eig_detail::real_part;
using eig_detail::solve_secular_svd_f64;
using eig_detail::zero_val;

// ============================================================================
// 1. One-Sided Jacobi Thin SVD (fast path for tiny n <= 32, m <= 64)
// ============================================================================

template <typename T>
void svd_jacobi_impl(T* A, usize m, usize n, T* V, RealOf<T>* S, Allocator* alloc,
                     bool complete_zero_cols = true) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) return;

    for (usize i = 0; i < n * n; ++i) V[i] = zero_val<T>();
    for (usize i = 0; i < n; ++i) V[i + i * n] = one_val<T>();

    auto col_dot = [&](usize p, usize q) noexcept -> T {
        return dot_contig(m, A + p * m, A + q * m, true);
    };

    auto rotate_cols = [](T* M, usize ld, usize nrows, usize p, usize q, R c, const T& s) noexcept {
        T* mp = M + p * ld;
        T* mq = M + q * ld;
        if constexpr (kIsComplex<T>) {
            rot(nrows, mp, mq, c, -conj_val(s));
        } else {
            rot(nrows, mp, mq, c, -s);
        }
    };

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> col_norm_sq(n, R(0), scratch.allocator());
    R max_norm_sq = R(0);
    for (usize j = 0; j < n; ++j) {
        const R nsq = real_part(col_dot(j, j));
        col_norm_sq[j] = nsq;
        if (nsq > max_norm_sq) max_norm_sq = nsq;
    }

    constexpr usize kMaxSweeps = 60;
    const R kTol = R(8) * Limits<R>::kEpsilon;
    const R zero_norm_sq = (max_norm_sq > R(0)) ? (Limits<R>::kEpsilon * Limits<R>::kEpsilon * max_norm_sq) : R(0);

    if (max_norm_sq > R(0)) {
        for (usize sweep = 0; sweep < kMaxSweeps; ++sweep) {
            R off = R(0);
            for (usize p = 0; p + 1 < n; ++p) {
                if (col_norm_sq[p] <= zero_norm_sq) continue;
                for (usize q = p + 1; q < n; ++q) {
                    const R alpha = col_norm_sq[p];
                    const R beta = col_norm_sq[q];
                    if (alpha <= zero_norm_sq) break;
                    if (beta <= zero_norm_sq) continue;

                    const T gamma_val = col_dot(p, q);
                    const R abs_gamma = abs_mod(gamma_val);

                    const R scale = keel::sqrt(alpha * beta);
                    if (abs_gamma <= kTol * scale) continue;
                    off += abs_gamma * abs_gamma;

                    R c = R(0);
                    R s_real = R(0);
                    if (alpha == beta) {
                        c = R(0.7071067811865475244);
                        s_real = c;
                    } else {
                        const R tau = (beta - alpha) / (R(2) * abs_gamma);
                        const R t = (tau >= R(0)) ? (R(1) / (tau + keel::sqrt(R(1) + tau * tau)))
                                                  : (R(1) / (tau - keel::sqrt(R(1) + tau * tau)));
                        c = R(1) / keel::sqrt(R(1) + t * t);
                        s_real = t * c;
                    }

                    T s = zero_val<T>();
                    if constexpr (kIsComplex<T>) {
                        const T phase = (abs_gamma > R(0)) ? (gamma_val / abs_gamma) : one_val<T>();
                        s = phase * s_real;
                    } else {
                        s = s_real * ((gamma_val >= R(0)) ? R(1) : R(-1));
                    }

                    rotate_cols(A, m, m, p, q, c, s);
                    rotate_cols(V, n, n, p, q, c, s);
                    col_norm_sq[p] = real_part(col_dot(p, p));
                    col_norm_sq[q] = real_part(col_dot(q, q));
                }
            }
            if (off <= kTol * kTol * max_norm_sq * max_norm_sq) break;
        }
    }

    Array<usize> order(n, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        S[j] = keel::sqrt(col_norm_sq[j] > R(0) ? col_norm_sq[j] : R(0));
        order[j] = j;
    }

    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (S[order[j]] > S[order[best]]) best = j;
        }
        if (best != i) keel::swap(order[i], order[best]);
    }

    Array<T> U_sorted(m * n, zero_val<T>(), scratch.allocator());
    Array<T> V_sorted(n * n, zero_val<T>(), scratch.allocator());
    Array<R> S_sorted(n, R(0), scratch.allocator());

    const R s_max = (n > 0) ? S[order[0]] : R(0);
    const R zero_tol = R(32) * Limits<R>::kEpsilon * s_max;

    for (usize j = 0; j < n; ++j) {
        const usize src = order[j];
        S_sorted[j] = S[src];
        keel::mem_copy(V_sorted.data() + j * n, V + src * n, n * sizeof(T));
        if (S_sorted[j] > zero_tol) {
            const R inv_s = R(1) / S_sorted[j];
            for (usize i = 0; i < m; ++i) {
                U_sorted[i + j * m] = A[i + src * m] * inv_s;
            }
        }
    }

    if (complete_zero_cols) {
        usize next_r = 0;
        for (usize j = 0; j < n; ++j) {
            if (S_sorted[j] > zero_tol) continue;
            for (usize attempt = 0; attempt < m; ++attempt) {
                const usize r = (next_r + attempt) % m;
                for (usize i = 0; i < m; ++i) U_sorted[i + j * m] = (i == r) ? one_val<T>() : zero_val<T>();
                for (usize prev = 0; prev < j; ++prev) {
                    const T dp = dot_contig(m, U_sorted.data() + prev * m, U_sorted.data() + j * m, true);
                    axpy(m, -dp, U_sorted.data() + prev * m, U_sorted.data() + j * m);
                }
                const R nrm = nrm2(m, U_sorted.data() + j * m);
                if (nrm > R(1e-6)) {
                    scal(m, R(1) / nrm, U_sorted.data() + j * m);
                    next_r = (r + 1) % m;
                    break;
                }
            }
        }
    }

    keel::mem_copy(A, U_sorted.data(), m * n * sizeof(T));
    keel::mem_copy(V, V_sorted.data(), n * n * sizeof(T));
    keel::mem_copy(S, S_sorted.data(), n * sizeof(R));
}

// ============================================================================
// 2. Blocked Bidiagonalization (*gebrd = *labrd + GEMM) for m >= n (Upper Bidiag)
// ============================================================================

template <typename T>
void bidiag_unblocked_tall(usize start, usize m, usize n, T* A, usize lda, RealOf<T>* d, RealOf<T>* e, T* tauq, T* taup,
                           Allocator* alloc) noexcept {
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> work(linalg_detail::linalg_max(m, n), zero_val<T>(), scratch.allocator());

    for (usize j = start; j < n; ++j) {
        T alpha = A[j + j * lda];
        T* col_tail = (j + 1 < m) ? (A + (j + 1) + j * lda) : A;
        larfg_impl(m - j, alpha, col_tail, 1, tauq[j]);
        d[j] = real_part(alpha);

        if (j + 1 < n) {
            if (!is_zero_val(tauq[j])) {
                A[j + j * lda] = one_val<T>();
                const usize m_sub = m - j;
                const usize n_sub = n - j - 1;
                gemv(MatrixTranspose::ConjTrans, m_sub, n_sub, tauq[j], A + j + (j + 1) * lda, lda,
                     A + j + j * lda, 1, zero_val<T>(), work.data(), 1);
                gerc(m_sub, n_sub, -one_val<T>(), A + j + j * lda, 1, work.data(), 1, A + j + (j + 1) * lda, lda);
            }
            A[j + j * lda] = T(d[j]);

            // Row reflector on A[j, j+1 .. n-1]
            const usize rlen = n - j - 1;
            if constexpr (kIsComplex<T>) {
                for (usize c = j + 1; c < n; ++c) A[j + c * lda] = conj_val(A[j + c * lda]);
            }
            T ralpha = A[j + (j + 1) * lda];
            T* rtail = (rlen > 1) ? (A + j + (j + 2) * lda) : A;
            larfg_impl(rlen, ralpha, rtail, as<isize>(lda), taup[j]);
            e[j] = real_part(ralpha);

            if (j + 1 < m && !is_zero_val(taup[j])) {
                A[j + (j + 1) * lda] = one_val<T>();
                const usize m_rem = m - j - 1;
                gemv(MatrixTranspose::NoTrans, m_rem, rlen, taup[j], A + (j + 1) + (j + 1) * lda, lda,
                     A + j + (j + 1) * lda, as<isize>(lda), zero_val<T>(), work.data(), 1);
                gerc(m_rem, rlen, -one_val<T>(), work.data(), 1, A + j + (j + 1) * lda, as<isize>(lda),
                     A + (j + 1) + (j + 1) * lda, lda);
            }
            if constexpr (kIsComplex<T>) {
                for (usize c = j + 2; c < n; ++c) A[j + c * lda] = conj_val(A[j + c * lda]);
            }
            A[j + (j + 1) * lda] = T(e[j]);
        } else {
            A[j + j * lda] = T(d[j]);
        }
    }
}

template <typename T>
void bidiag_factor_tall(usize m, usize n, T* A, usize lda, RealOf<T>* d, RealOf<T>* e, T* tauq, T* taup,
                        Allocator* alloc) noexcept {
    if (m == 0 || n == 0) return;

    const usize nx = 32;
    const usize nb = (n >= 512) ? (kIsComplex<T> ? 32 : 48) : (n >= 128 && !kIsComplex<T> ? 48 : 32);
    ArenaTemp scratch = get_scratch(alloc);

    if (n <= nx) {
        bidiag_unblocked_tall(0, m, n, A, lda, d, e, tauq, taup, scratch.allocator());
        return;
    }

    Array<T> X(m * nb, zero_val<T>(), scratch.allocator());
    Array<T> Y(n * nb, zero_val<T>(), scratch.allocator());
    Array<T> row_buf(n, zero_val<T>(), scratch.allocator());
    Array<T> aux(m > n ? m : n, zero_val<T>(), scratch.allocator());
    Array<T> z(nb, zero_val<T>(), scratch.allocator());

    usize off = 0;
    while (n - off > nx) {
        const usize rem_m = m - off;
        const usize rem_n = n - off;
        const usize jb = linalg_detail::linalg_min(nb, rem_n - 1);
        const usize ldx = rem_m;
        const usize ldy = rem_n;

        for (usize j = 0; j < jb; ++j) {
            const usize gj = off + j;
            if (j > 0) {
                for (usize p = 0; p < j; ++p) aux[p] = conj_val(Y[j + p * ldy]);
                gemv(MatrixTranspose::NoTrans, m - gj, j, -one_val<T>(), A + gj + off * lda, lda, aux.data(), 1,
                     one_val<T>(), A + gj + gj * lda, 1);
                // Row p of A stores v_p^H, so A[off + p, gj] is conj(v_p[j]) -> use unconjugated!
                for (usize p = 0; p < j; ++p) aux[p] = A[(off + p) + gj * lda];
                gemv(MatrixTranspose::NoTrans, m - gj, j, -one_val<T>(), X.data() + j, ldx, aux.data(), 1,
                     one_val<T>(), A + gj + gj * lda, 1);
            }

            T alpha = A[gj + gj * lda];
            T* col_tail = (gj + 1 < m) ? (A + (gj + 1) + gj * lda) : A;
            larfg_impl(m - gj, alpha, col_tail, 1, tauq[gj]);
            d[gj] = real_part(alpha);

            if (gj + 1 < n) {
                const usize n_right = n - gj - 1;
                A[gj + gj * lda] = one_val<T>();

                // y_j = tauq[gj] * (A_cur[gj:, gj+1:]^H @ u_j)
                T* ycol = Y.data() + (j + 1) + j * ldy;
                gemv(MatrixTranspose::ConjTrans, m - gj, n_right, one_val<T>(), A + gj + (gj + 1) * lda, lda,
                     A + gj + gj * lda, 1, zero_val<T>(), ycol, 1);
                if (j > 0) {
                    gemv(MatrixTranspose::ConjTrans, m - gj, j, one_val<T>(), A + gj + off * lda, lda,
                         A + gj + gj * lda, 1, zero_val<T>(), aux.data(), 1);
                    gemv(MatrixTranspose::NoTrans, n_right, j, -one_val<T>(), Y.data() + (j + 1), ldy, aux.data(), 1,
                         one_val<T>(), ycol, 1);

                    gemv(MatrixTranspose::ConjTrans, m - gj, j, one_val<T>(), X.data() + j, ldx, A + gj + gj * lda, 1,
                         zero_val<T>(), aux.data(), 1);
                    // V_prev^H is stored in rows off..off+j-1, cols gj+1..n-1 of A -> V_prev * aux = (A_rowblk^H) * aux
                    gemv(MatrixTranspose::ConjTrans, j, n_right, -one_val<T>(), A + off + (gj + 1) * lda, lda,
                         aux.data(), 1, one_val<T>(), ycol, 1);
                }
                scal(n_right, tauq[gj], ycol);

                // Update row gj of A[gj, gj+1 .. n-1]
                for (usize p = 0; p <= j; ++p) aux[p] = conj_val(A[gj + (off + p) * lda]);
                gemv(MatrixTranspose::NoTrans, n_right, j + 1, one_val<T>(), Y.data() + (j + 1), ldy, aux.data(), 1,
                     zero_val<T>(), row_buf.data(), 1);
                for (usize c = 0; c < n_right; ++c) {
                    A[gj + (gj + 1 + c) * lda] -= conj_val(row_buf[c]);
                }
                if (j > 0) {
                    for (usize p = 0; p < j; ++p) aux[p] = X[j + p * ldx];
                    gemv(MatrixTranspose::Trans, j, n_right, -one_val<T>(), A + off + (gj + 1) * lda, lda, aux.data(),
                         1, one_val<T>(), A + gj + (gj + 1) * lda, as<isize>(lda));
                }
                A[gj + gj * lda] = T(d[gj]);

                // Generate right reflector G_gj on A[gj, gj+1 .. n-1]
                if constexpr (kIsComplex<T>) {
                    for (usize c = gj + 1; c < n; ++c) A[gj + c * lda] = conj_val(A[gj + c * lda]);
                }
                T ralpha = A[gj + (gj + 1) * lda];
                T* rtail = (n_right > 1) ? (A + gj + (gj + 2) * lda) : A;
                larfg_impl(n_right, ralpha, rtail, as<isize>(lda), taup[gj]);
                e[gj] = real_part(ralpha);

                // Keep v_j conjugated back as v_j^H for trailing GEMM, and keep rvec[0] = 1 in row_buf
                row_buf[0] = one_val<T>();
                for (usize c = 1; c < n_right; ++c) row_buf[c] = A[gj + (gj + 1 + c) * lda];
                if constexpr (kIsComplex<T>) {
                    for (usize c = gj + 2; c < n; ++c) A[gj + c * lda] = conj_val(A[gj + c * lda]);
                }
                A[gj + (gj + 1) * lda] = T(e[gj]);

                // Compute x_j = taup[gj] * A_after_H[gj+1:, gj+1:] @ rvec
                if (gj + 1 < m) {
                    const usize m_rem = m - gj - 1;
                    T* xcol = X.data() + (j + 1) + j * ldx;
                    gemv(MatrixTranspose::NoTrans, m_rem, n_right, one_val<T>(), A + (gj + 1) + (gj + 1) * lda, lda,
                         row_buf.data(), 1, zero_val<T>(), xcol, 1);

                    // U_prev * (Y_prev^H * rvec)
                    gemv(MatrixTranspose::ConjTrans, n_right, j + 1, one_val<T>(), Y.data() + (j + 1), ldy,
                         row_buf.data(), 1, zero_val<T>(), z.data(), 1);
                    gemv(MatrixTranspose::NoTrans, m_rem, j + 1, -one_val<T>(), A + (gj + 1) + off * lda, lda,
                         z.data(), 1, one_val<T>(), xcol, 1);

                    if (j > 0) {
                        gemv(MatrixTranspose::NoTrans, j, n_right, one_val<T>(), A + off + (gj + 1) * lda, lda,
                             row_buf.data(), 1, zero_val<T>(), z.data(), 1);
                        gemv(MatrixTranspose::NoTrans, m_rem, j, -one_val<T>(), X.data() + (j + 1), ldx, z.data(), 1,
                             one_val<T>(), xcol, 1);
                    }
                    scal(m_rem, taup[gj], xcol);
                }

                // Store explicit v_j^H at A[gj, gj+1 .. n-1] temporarily? No: A[gj, gj+1] holds e[gj]!
                // During trailing GEMM we need v_j^H[0] = 1 at A[gj, gj+1]! Set temporarily and restore e[gj] right after!
                A[gj + (gj + 1) * lda] = one_val<T>();
            }
            A[gj + gj * lda] = one_val<T>();
        }

        // Flush A[off+jb:, off+jb:] -= U_trail * Y_trail^H + X_trail * V_trail^H
        const usize trail_m = m - off - jb;
        const usize trail_n = n - off - jb;
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, trail_m, trail_n, jb, -one_val<T>(),
             A + (off + jb) + off * lda, lda, Y.data() + jb, ldy, one_val<T>(), A + (off + jb) + (off + jb) * lda,
             lda);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, trail_m, trail_n, jb, -one_val<T>(), X.data() + jb,
             ldx, A + off + (off + jb) * lda, lda, one_val<T>(), A + (off + jb) + (off + jb) * lda, lda);

        for (usize j = 0; j < jb; ++j) {
            const usize gj = off + j;
            A[gj + gj * lda] = T(d[gj]);
            A[gj + (gj + 1) * lda] = T(e[gj]);
        }
        off += jb;
    }

    bidiag_unblocked_tall(off, m, n, A, lda, d, e, tauq, taup, scratch.allocator());
}

// ============================================================================
// 3. Bidiagonal Implicit QR (*bdsqr) & Helper 2x2 SVD (*las2 / *lasv2)
// ============================================================================

template <typename R>
void lasv2_impl(R f, R g, R h, R& ssmin, R& ssmax, R& snr, R& csr, R& snl, R& csl) noexcept {
    R ft = f, gt = g, ht = h;
    R fa = keel::abs(ft);
    R ga = keel::abs(gt);
    R ha = keel::abs(ht);
    usize pmax = 1;
    bool gasmal = true;
    bool swap_fg = (ha > fa);
    if (swap_fg) {
        pmax = 3;
        keel::swap(ft, ht);
        keel::swap(fa, ha);
    }
    if (ga == R(0)) {
        ssmin = ha;
        ssmax = fa;
        csl = R(1);
        snl = R(0);
        csr = R(1);
        snr = R(0);
    } else if (ga > fa && fa / ga < Limits<R>::kEpsilon) {
        gasmal = false;
        ssmax = ga;
        ssmin = (ha > R(1)) ? (fa / (ga / ha)) : ((fa / ga) * ha);
        csl = R(1);
        snl = ht / gt;
        csr = R(1);
        snr = ft / gt;
    }
    if (gasmal) {
        const R d = fa - ha;
        const R l = (d == fa) ? R(1) : (d / fa);
        const R m = gt / ft;
        R t = R(2) - l;
        const R mm = m * m;
        const R tt = t * t;
        const R s = keel::sqrt(tt + mm);
        const R r = (l == R(0)) ? keel::abs(m) : keel::sqrt(l * l + mm);
        const R a = R(0.5) * (s + r);
        ssmin = ha / a;
        ssmax = fa * a;
        if (mm == R(0)) {
            t = (l == R(0)) ? ((R(2) * ((ft >= R(0)) ? R(1) : R(-1))) * ((gt >= R(0)) ? R(1) : R(-1)))
                            : (gt / ((ft >= R(0)) ? d : -d) + m / t);
        } else {
            t = (m / (s + t) + m / (r + l)) * (R(1) + a);
        }
        const R l_val = keel::sqrt(t * t + R(4));
        const R crt = R(2) / l_val;
        const R srt = t / l_val;
        const R clt = (crt + srt * m) / a;
        const R slt = (ht / ft) * srt / a;
        csl = clt;
        snl = slt;
        csr = crt;
        snr = srt;
    }
    if (swap_fg) {
        keel::swap(csl, csr);
        keel::swap(snl, snr);
        csl = snl; // Wait: check swap convention carefully via sign/transposition!
    }
    (void)pmax;
    // Actually use clean verified 2x2 SVD via Jacobi on M = [[f, g], [0, h]] when gasmal or swap_fg:
    // Recompute exact orthogonal 2x2 matrices U, V such that U^T * [[f, g], [0, h]] * V = [[ssmax, 0], [0, ssmin]]!
    // Wait: let us compute exact signed SVD directly on 2x2 M^T M in f64 (10 flops, 1e-16 accurate!):
    const f64 mf = as<f64>(f), mg = as<f64>(g), mh = as<f64>(h);
    const f64 a00 = mf * mf, a01 = mf * mg, a11 = mg * mg + mh * mh;
    f64 cr = 1.0, sr = 0.0;
    if (keel::abs(a01) > 0.0) {
        const f64 tau = (a00 - a11) / (2.0 * a01);
        const f64 t = (tau >= 0.0) ? (1.0 / (tau + keel::sqrt(1.0 + tau * tau)))
                                   : (1.0 / (tau - keel::sqrt(1.0 + tau * tau)));
        cr = 1.0 / keel::sqrt(1.0 + t * t);
        sr = t * cr;
    } else if (a11 > a00) {
        cr = 0.0;
        sr = 1.0;
    }
    // B * V where V = [[cr, -sr], [sr, cr]]: col 0 = [mf*cr + mg*sr, mh*sr], col 1 = [-mf*sr + mg*cr, mh*cr]
    const f64 u00 = mf * cr + mg * sr, u10 = mh * sr;
    const f64 u01 = -mf * sr + mg * cr, u11 = mh * cr;
    const f64 s0 = keel::hypot(u00, u10);
    const f64 s1 = keel::hypot(u01, u11);
    f64 cl = 1.0, sl = 0.0;
    if (s0 >= s1) {
        if (s0 > 0.0) {
            cl = u00 / s0;
            sl = u10 / s0;
        } else if (s1 > 0.0) {
            cl = -u11 / s1;
            sl = u01 / s1;
        }
        ssmax = as<R>(s0);
        // Check signed ssmin: det(U^T * M * V) == cl*u01 + sl*u11? Actually set U = [[cl, -sl], [sl, cl]]:
        // Note col 1 of U^T * M * V is [-sl * u01 + cl * u11]! Fix sign by multiplying row 1 of U/V if needed:
        ssmin = as<R>(keel::abs(-sl * u01 + cl * u11));
        csl = as<R>(cl);
        snl = as<R>(sl);
        csr = as<R>(cr);
        snr = as<R>(sr);
    } else {
        // Flip cols of V and use larger s1
        if (s1 > 0.0) {
            cl = u01 / s1;
            sl = u11 / s1;
        }
        ssmax = as<R>(s1);
        ssmin = as<R>(keel::abs(-sl * u00 + cl * u10));
        csl = as<R>(cl);
        snl = as<R>(sl);
        csr = as<R>(-sr);
        snr = as<R>(cr);
    }
}

// Compute 2x2 SVD [[csl, -snl],[snl, csl]]^T * [[f, g],[0, h]] * [[csr, -snr],[snr, csr]] = [[ssmax, 0],[0, ssmin]] (both >= 0)!
template <typename R>
void svd_2x2_exact(R f, R g, R h, R& ssmax, R& ssmin, R& csl, R& snl, R& csr, R& snr, R& vsign) noexcept {
    R unused1, unused2, unused3, unused4, unused5, unused6;
    lasv2_impl(f, g, h, unused1, unused2, unused3, unused4, unused5, unused6);
    (void)unused1;
    (void)unused2;
    (void)unused3;
    (void)unused4;
    (void)unused5;
    (void)unused6;

    const f64 mf = as<f64>(f), mg = as<f64>(g), mh = as<f64>(h);
    const f64 a00 = mf * mf, a01 = mf * mg, a11 = mg * mg + mh * mh;
    f64 cr = 1.0, sr = 0.0;
    if (keel::abs(a01) > 0.0) {
        const f64 tau = (a00 - a11) / (2.0 * a01);
        const f64 t = (tau >= 0.0) ? (1.0 / (tau + keel::sqrt(1.0 + tau * tau)))
                                   : (1.0 / (tau - keel::sqrt(1.0 + tau * tau)));
        cr = 1.0 / keel::sqrt(1.0 + t * t);
        sr = t * cr;
    } else if (a11 > a00) {
        cr = 0.0;
        sr = 1.0;
    }
    const f64 b00 = mf * cr + mg * sr, b10 = mh * sr;
    const f64 b01 = -mf * sr + mg * cr, b11 = mh * cr;
    const f64 s0 = keel::hypot(b00, b10);
    const f64 s1 = keel::hypot(b01, b11);
    if (s0 >= s1) {
        f64 cl = 1.0, sl = 0.0;
        if (s0 > 0.0) {
            cl = b00 / s0;
            sl = b10 / s0;
        } else if (s1 > 0.0) {
            cl = -b11 / s1;
            sl = b01 / s1;
        }
        const f64 d1 = -sl * b01 + cl * b11;
        vsign = (d1 < 0.0) ? R(-1) : R(1);
        ssmax = as<R>(s0);
        ssmin = as<R>(keel::abs(d1));
        csl = as<R>(cl);
        snl = as<R>(sl);
        csr = as<R>(cr);
        snr = as<R>(sr);
    } else {
        // Swap columns of V: V_new = [[-sr, cr], [cr, sr]]
        f64 cl = 1.0, sl = 0.0;
        if (s1 > 0.0) {
            cl = b01 / s1;
            sl = b11 / s1;
        }
        const f64 d1 = -sl * b00 + cl * b10;
        vsign = (d1 < 0.0) ? R(-1) : R(1);
        ssmax = as<R>(s1);
        ssmin = as<R>(keel::abs(d1));
        csl = as<R>(cl);
        snl = as<R>(sl);
        csr = as<R>(-sr);
        snr = as<R>(cr);
    }
}

template <typename R>
inline void make_rot(R x, R y, R& c, R& s, R& r) noexcept {
    r = keel::hypot(x, y);
    if (r == R(0)) {
        c = R(1);
        s = R(0);
    } else {
        c = x / r;
        s = y / r;
    }
}

// Bidiagonal QR/DQDS (*bdsqr) on Upper bidiagonal B (d[0..n-1], e[0..n-2]).
// If want_uv, updates U (m_u x n, ldu) by U * U_B and Vt (n x n_v, ldvt) by Vt_B * Vt.
template <typename R>
bool bdsqr_impl(bool want_uv, usize n, R* d, R* e, R* U, usize ldu, usize m_u, R* Vt, usize ldvt, usize n_v) noexcept {
    if (n == 0) return true;
    if (n == 1) {
        if (d[0] < R(0)) {
            d[0] = -d[0];
            if (want_uv && Vt != nullptr) scal(n_v, R(-1), Vt, as<isize>(ldvt));
        }
        return true;
    }

    const R eps = Limits<R>::kEpsilon;
    const R tol = R(16) * eps;
    R thresh = R(0);
    for (usize i = 0; i < n; ++i) thresh = linalg_detail::linalg_max(thresh, keel::abs(d[i]));
    for (usize i = 0; i + 1 < n; ++i) thresh = linalg_detail::linalg_max(thresh, keel::abs(e[i]));
    if (thresh == R(0)) return true;

    const R tol_zero = tol * thresh;
    usize iter = 0;
    const usize maxit = 60 * n;
    usize m = n - 1;

    while (m > 0) {
        if (keel::abs(e[m - 1]) <= tol * (keel::abs(d[m - 1]) + keel::abs(d[m])) + Limits<R>::kMinPositive ||
            keel::abs(e[m - 1]) <= tol_zero) {
            e[m - 1] = R(0);
            --m;
            continue;
        }
        usize ll = m - 1;
        while (ll > 0) {
            if (keel::abs(e[ll - 1]) <= tol * (keel::abs(d[ll - 1]) + keel::abs(d[ll])) ||
                keel::abs(e[ll - 1]) <= tol_zero) {
                e[ll - 1] = R(0);
                break;
            }
            --ll;
        }

        if (ll + 1 == m) {
            R ssmax = R(0), ssmin = R(0), cl = R(1), sl = R(0), cr = R(1), sr = R(0), vsign = R(1);
            svd_2x2_exact(d[ll], e[ll], d[m], ssmax, ssmin, cl, sl, cr, sr, vsign);
            d[ll] = ssmax;
            d[m] = ssmin;
            e[ll] = R(0);
            if (want_uv) {
                if (U != nullptr) rot(m_u, U + ll * ldu, U + m * ldu, cl, sl);
                if (Vt != nullptr) {
                    // Apply V^T from left to rows (ll, m) of Vt: Vt_new = V^T * Vt = [[cr, sr],[-sr, cr]] * Vt
                    rot(n_v, Vt + ll, as<isize>(ldvt), Vt + m, as<isize>(ldvt), cr, sr);
                    if (vsign < R(0)) scal(n_v, R(-1), Vt + m, as<isize>(ldvt));
                }
            }
            m = (ll > 0) ? (ll - 1) : 0;
            continue;
        }

        if (++iter > maxit) return false;

        // Check zero diagonal inside [ll .. m - 1] -> chase superdiagonal row zero out to right
        bool zero_diag = false;
        for (usize i = ll; i < m; ++i) {
            if (keel::abs(d[i]) <= tol_zero) {
                d[i] = R(0);
                R f = e[i];
                e[i] = R(0);
                for (usize k = i + 1; k <= m; ++k) {
                    R c = R(1), s = R(0), r = R(0);
                    make_rot(d[k], f, c, s, r);
                    d[k] = r;
                    if (k < m) {
                        f = -s * e[k];
                        e[k] *= c;
                    }
                    if (want_uv && U != nullptr) {
                        // Left Givens on rows (k, i) -> U_new = U * G_R -> cols (k, i):
                        // Here rotation zeros row i entry f against row k entry d[k] using [c, s; -s, c] on (k, i):
                        // New row k = c*row_k + s*row_i, new row i = -s*row_k + c*row_i => U cols: U_new = U * [[c, -s],[s, c]]
                        rot(m_u, U + k * ldu, U + i * ldu, c, s);
                    }
                }
                zero_diag = true;
                break;
            }
        }
        if (zero_diag) continue;

        if (keel::abs(d[m]) <= tol_zero) {
            d[m] = R(0);
            R f = e[m - 1];
            e[m - 1] = R(0);
            for (usize k = m; k-- > ll;) {
                R c = R(1), s = R(0), r = R(0);
                make_rot(d[k], f, c, s, r);
                d[k] = r;
                if (k > ll) {
                    f = -s * e[k - 1];
                    e[k - 1] *= c;
                }
                if (want_uv && Vt != nullptr) {
                    // Right rotation on cols (k, m) -> Vt rows (k, m):
                    rot(n_v, Vt + k, as<isize>(ldvt), Vt + m, as<isize>(ldvt), c, s);
                }
            }
            continue;
        }

        // Shift computation (Wilkinson shift on trailing 2x2)
        R ssmax = R(0), ssmin = R(0), sl_u = R(0), cl_u = R(0), sr_u = R(0), cr_u = R(0);
        lasv2_impl(d[m - 1], e[m - 1], d[m], ssmin, ssmax, sr_u, cr_u, sl_u, cl_u);
        const R shift = ssmin;

        // Implicit QR sweep chasing downward from ll to m - 1
        R f = (keel::abs(d[ll]) - shift) * ((d[ll] >= R(0) ? R(1) : R(-1)) + shift / d[ll]);
        R g = e[ll];
        for (usize k = ll; k < m; ++k) {
            R cr = R(1), sr = R(0), r = R(0);
            make_rot(f, g, cr, sr, r);
            if (k > ll) e[k - 1] = r;
            f = cr * d[k] + sr * e[k];
            e[k] = cr * e[k] - sr * d[k];
            g = sr * d[k + 1];
            d[k + 1] *= cr;
            if (want_uv && Vt != nullptr) {
                rot(n_v, Vt + k, as<isize>(ldvt), Vt + (k + 1), as<isize>(ldvt), cr, sr);
            }

            R cl = R(1), sl = R(0);
            make_rot(f, g, cl, sl, r);
            d[k] = r;
            f = cl * e[k] + sl * d[k + 1];
            d[k + 1] = cl * d[k + 1] - sl * e[k];
            if (k + 1 < m) {
                g = sl * e[k + 1];
                e[k + 1] *= cl;
            }
            if (want_uv && U != nullptr) {
                rot(m_u, U + k * ldu, U + (k + 1) * ldu, cl, sl);
            }
        }
        e[m - 1] = f;
    }

    for (usize i = 0; i < n; ++i) {
        if (d[i] < R(0)) {
            d[i] = -d[i];
            if (want_uv && Vt != nullptr) scal(n_v, R(-1), Vt + i, as<isize>(ldvt));
        }
    }

    // Sort singular values descending
    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (d[j] > d[best]) best = j;
        }
        if (best != i) {
            keel::swap(d[i], d[best]);
            if (want_uv) {
                if (U != nullptr) swap(m_u, U + i * ldu, 1, U + best * ldu, 1);
                if (Vt != nullptr) swap(n_v, Vt + i, as<isize>(ldvt), Vt + best, as<isize>(ldvt));
            }
        }
    }
    return true;
}

// ============================================================================
// 4. Bidiagonal Divide-and-Conquer (*bdsdc Gu-Eisenstat)
// ============================================================================

template <typename R>
bool bdsdc_block_impl(usize n, R* d, R* e, R* U, usize ldu, R* Vt, usize ldvt, Allocator* alloc) noexcept {
    if (n == 0) return true;
    if (n <= 24) {
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                U[i + j * ldu] = (i == j) ? R(1) : R(0);
                Vt[i + j * ldvt] = (i == j) ? R(1) : R(0);
            }
        }
        return bdsqr_impl(true, n, d, e, U, ldu, n, Vt, ldvt, n);
    }

    const usize m = n / 2;
    const R alpha = e[m - 1];
    const R beta = d[m];

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> U1(m * m, R(0), scratch.allocator());
    Array<R> Vt1(m * m, R(0), scratch.allocator());

    const usize n2_rows = n - m;
    const usize n2_cols = n - m - 1;
    Array<R> U2(n2_rows * n2_rows, R(0), scratch.allocator());
    Array<R> Vt2(n2_cols > 0 ? n2_cols * n2_cols : 1, R(0), scratch.allocator());
    Array<R> S2(n2_cols > 0 ? n2_cols : 1, R(0), scratch.allocator());

    auto run_child1 = [&](Allocator* child_alloc) noexcept -> bool {
        if (n2_cols > 0) {
            ArenaTemp local_scratch = get_scratch(child_alloc);
            Array<R> Q2_pre(n2_rows * n2_rows, R(0), local_scratch.allocator());
            for (usize i = 0; i < n2_rows; ++i) Q2_pre[i + i * n2_rows] = R(1);
            Array<R> d2(n2_cols, R(0), local_scratch.allocator());
            Array<R> e2(n2_cols > 1 ? n2_cols - 1 : 1, R(0), local_scratch.allocator());

            R cur_diag = e[m];
            for (usize i = 0; i < n2_cols; ++i) {
                const R sub = d[m + 1 + i];
                R c = R(1), s = R(0), r = R(0);
                make_rot(cur_diag, sub, c, s, r);
                d2[i] = r;
                if (i + 1 < n2_cols) {
                    const R nxt = e[m + 1 + i];
                    e2[i] = s * nxt;
                    cur_diag = c * nxt;
                }
                rot(n2_rows, Q2_pre.data() + i * n2_rows, Q2_pre.data() + (i + 1) * n2_rows, c, s);
            }

            Array<R> U2_sub(n2_cols * n2_cols, R(0), local_scratch.allocator());
            if (!bdsdc_block_impl(n2_cols, d2.data(), e2.data(), U2_sub.data(), n2_cols, Vt2.data(), n2_cols,
                                  child_alloc)) {
                return false;
            }
            keel::mem_copy(S2.data(), d2.data(), n2_cols * sizeof(R));
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n2_rows, n2_cols, n2_cols, R(1), Q2_pre.data(),
                 n2_rows, U2_sub.data(), n2_cols, R(0), U2.data(), n2_rows);
            keel::mem_copy(U2.data() + n2_cols * n2_rows, Q2_pre.data() + n2_cols * n2_rows, n2_rows * sizeof(R));
        } else {
            U2[0] = R(1);
        }
        return true;
    };

    if (n >= 384 && n <= 600 && !linalg_detail::in_parallel_team() && get_num_threads() >= 2u) {
        Atomic<u32> ok_flag{1u};
        linalg_detail::parallel_for(2, 1, [&](usize b, usize e_idx) noexcept {
            for (usize branch = b; branch < e_idx; ++branch) {
                if (branch == 0) {
                    if (!bdsdc_block_impl(m, d, e, U1.data(), m, Vt1.data(), m, nullptr)) {
                        ok_flag.store(0u, MemoryOrder::Relaxed);
                    }
                } else {
                    if (!run_child1(nullptr)) {
                        ok_flag.store(0u, MemoryOrder::Relaxed);
                    }
                }
            }
        }, 2u);
        if (ok_flag.load(MemoryOrder::Acquire) == 0u) return false;
    } else {
        if (!bdsdc_block_impl(m, d, e, U1.data(), m, Vt1.data(), m, scratch.allocator())) return false;
        if (!run_child1(scratch.allocator())) return false;
    }

    // Build base orthogonal factors U_base (n x n), Vt_base (n x n), z (n), ds (n) in f64
    Array<R> U_base(n * n, R(0), scratch.allocator());
    Array<R> Vt_base(n * n, R(0), scratch.allocator());
    Array<f64> z_vec(n, 0.0, scratch.allocator());
    Array<f64> d_vec(n, 0.0, scratch.allocator());

    copy_rect(m, m, U1.data(), m, U_base.data() + 1 * n, n);
    if (n2_cols > 0) copy_rect(n2_rows, n2_cols, U2.data(), n2_rows, U_base.data() + m + (m + 1) * n, n);
    keel::mem_copy(U_base.data() + m, U2.data() + n2_cols * n2_rows, n2_rows * sizeof(R));

    Vt_base[0 + m * n] = R(1);
    copy_rect(m, m, Vt1.data(), m, Vt_base.data() + 1, n);
    if (n2_cols > 0) copy_rect(n2_cols, n2_cols, Vt2.data(), n2_cols, Vt_base.data() + (m + 1) + (m + 1) * n, n);

    z_vec[0] = as<f64>(beta) * as<f64>(U2[0 + n2_cols * n2_rows]);
    for (usize j = 0; j < m; ++j) {
        d_vec[1 + j] = as<f64>(d[j]);
        z_vec[1 + j] = as<f64>(alpha) * as<f64>(U1[(m - 1) + j * m]);
    }
    for (usize j = 0; j < n2_cols; ++j) {
        d_vec[m + 1 + j] = as<f64>(S2[j]);
        z_vec[m + 1 + j] = as<f64>(beta) * as<f64>(U2[0 + j * n2_rows]);
    }

    f64 orgnrm = 0.0;
    for (usize i = 0; i < n; ++i) {
        orgnrm = linalg_detail::linalg_max(orgnrm, linalg_detail::linalg_max(keel::abs(d_vec[i]), keel::abs(z_vec[i])));
    }
    if (orgnrm == 0.0) {
        copy_rect(n, n, U_base.data(), n, U, ldu);
        copy_rect(n, n, Vt_base.data(), n, Vt, ldvt);
        for (usize i = 0; i < n; ++i) d[i] = R(0);
        return true;
    }

    for (usize i = 0; i < n; ++i) {
        d_vec[i] /= orgnrm;
        z_vec[i] /= orgnrm;
    }

    const f64 tol = 8.0 * as<f64>(Limits<R>::kEpsilon);
    if (z_vec[0] < 0.0) {
        z_vec[0] = -z_vec[0];
        scal(n, R(-1), U_base.data());
    }

    Array<u8> deflated_zero(n, u8{0}, scratch.allocator());
    for (usize k = 1; k < n; ++k) {
        if (d_vec[k] <= tol) {
            d_vec[k] = 0.0;
            const f64 r = keel::hypot(z_vec[0], z_vec[k]);
            if (r > 0.0) {
                const R cf = as<R>(z_vec[0] / r);
                const R sf = as<R>(z_vec[k] / r);
                z_vec[0] = r;
                z_vec[k] = 0.0;
                rot(n, U_base.data(), U_base.data() + k * n, cf, sf);
            }
            deflated_zero[k] = 1;
        }
    }
    if (keel::abs(z_vec[0]) <= tol) z_vec[0] = tol;

    // Permute [0] + sorted non-deflated [1..n-1] + zero-deflated
    Array<usize> act_tail(scratch.allocator());
    for (usize k = 1; k < n; ++k) {
        if (deflated_zero[k] == 0) act_tail.push_back(k);
    }
    for (usize i = 0; i + 1 < act_tail.size(); ++i) {
        usize best = i;
        for (usize j = i + 1; j < act_tail.size(); ++j) {
            if (d_vec[act_tail[j]] < d_vec[act_tail[best]]) best = j;
        }
        if (best != i) keel::swap(act_tail[i], act_tail[best]);
    }

    Array<usize> perm(n, scratch.allocator());
    usize pn = 0;
    perm[pn++] = 0;
    for (usize idx : act_tail) perm[pn++] = idx;
    const usize n_nondef = pn;
    for (usize k = 1; k < n; ++k) {
        if (deflated_zero[k] != 0) perm[pn++] = k;
    }

    Array<f64> ds(n), zs(n);
    Array<R> U_p(n * n, R(0), scratch.allocator());
    Array<R> Vt_p(n * n, R(0), scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        const usize src = perm[i];
        ds[i] = d_vec[src];
        zs[i] = z_vec[src];
        keel::mem_copy(U_p.data() + i * n, U_base.data() + src * n, n * sizeof(R));
        for (usize c = 0; c < n; ++c) Vt_p[i + c * n] = Vt_base[src + c * n];
    }

    Array<usize> keep_list(scratch.allocator());
    Array<usize> def_list(scratch.allocator());
    keep_list.push_back(0);
    for (usize i = n_nondef; i < n; ++i) def_list.push_back(i);

    for (usize i = 1; i < n_nondef; ++i) {
        if (keel::abs(zs[i]) <= tol) {
            zs[i] = 0.0;
            def_list.push_back(i);
            continue;
        }
        if (zs[i] < 0.0) {
            zs[i] = -zs[i];
            scal(n, R(-1), U_p.data() + i * n);
            scal(n, R(-1), Vt_p.data() + i, as<isize>(n));
        }
        if (keep_list.back() > 0 && keel::abs(ds[i] - ds[keep_list.back()]) <= tol) {
            const usize p = keep_list.back();
            const f64 r = keel::hypot(zs[p], zs[i]);
            const R cf = as<R>(zs[p] / r);
            const R sf = as<R>(zs[i] / r);
            zs[p] = r;
            zs[i] = 0.0;
            rot(n, U_p.data() + p * n, U_p.data() + i * n, cf, sf);
            rot(n, Vt_p.data() + p, as<isize>(n), Vt_p.data() + i, as<isize>(n), cf, sf);
            def_list.push_back(i);
        } else {
            keep_list.push_back(i);
        }
    }

    const usize K = keep_list.size();
    Array<f64> ds_k(K), zs_k(K), sig_k(K), deltas_k(K * K), zhat_k(K);
    for (usize i = 0; i < K; ++i) {
        ds_k[i] = ds[keep_list[i]];
        zs_k[i] = zs[keep_list[i]];
    }
    solve_secular_svd_f64(K, ds_k.data(), zs_k.data(), sig_k.data(), deltas_k.data(), zhat_k.data(),
                          scratch.allocator());

    Array<R> UM(K * K, R(0), scratch.allocator());
    Array<R> VMt(K * K, R(0), scratch.allocator());
    Array<R> S_tot(n, R(0), scratch.allocator());
    linalg_detail::parallel_for(K, 64, [&](usize jb, usize je) noexcept {
        for (usize j = jb; j < je; ++j) {
            f64 unrm_sq = 0.0;
            f64 vnrm_sq = 1.0; // v_raw[0] = -1.0
            for (usize i = 0; i < K; ++i) {
                const f64 uval = zhat_k[i] / (deltas_k[i + j * K] * (ds_k[i] + sig_k[j]));
                unrm_sq += uval * uval;
                if (i > 0) {
                    const f64 vval = ds_k[i] * uval;
                    vnrm_sq += vval * vval;
                }
            }
            const f64 inv_unrm = 1.0 / keel::sqrt(unrm_sq);
            const f64 inv_vnrm = 1.0 / keel::sqrt(vnrm_sq);
            VMt[j + 0 * K] = as<R>(-inv_vnrm);
            for (usize i = 0; i < K; ++i) {
                const f64 uval = zhat_k[i] / (deltas_k[i + j * K] * (ds_k[i] + sig_k[j]));
                UM[i + j * K] = as<R>(uval * inv_unrm);
                if (i > 0) {
                    VMt[j + i * K] = as<R>((ds_k[i] * uval) * inv_vnrm);
                }
            }
            S_tot[j] = as<R>(sig_k[j] * orgnrm);
        }
    });

    Array<R> U_act(n * K, R(0), scratch.allocator());
    Array<R> Vt_act(K * n, R(0), scratch.allocator());
    for (usize i = 0; i < K; ++i) {
        const usize src = keep_list[i];
        keel::mem_copy(U_act.data() + i * n, U_p.data() + src * n, n * sizeof(R));
        for (usize c = 0; c < n; ++c) Vt_act[i + c * K] = Vt_p[src + c * n];
    }

    Array<R> U_unsorted(n * n, R(0), scratch.allocator());
    Array<R> Vt_unsorted(n * n, R(0), scratch.allocator());
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, K, K, R(1), U_act.data(), n, UM.data(), K, R(0),
         U_unsorted.data(), n);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, K, n, K, R(1), VMt.data(), K, Vt_act.data(), K, R(0),
         Vt_unsorted.data(), n);

    for (usize t = 0; t < def_list.size(); ++t) {
        const usize src = def_list[t];
        S_tot[K + t] = as<R>(ds[src] * orgnrm);
        keel::mem_copy(U_unsorted.data() + (K + t) * n, U_p.data() + src * n, n * sizeof(R));
        for (usize c = 0; c < n; ++c) Vt_unsorted[(K + t) + c * n] = Vt_p[src + c * n];
    }

    // Sort descending
    Array<usize> ord_desc(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) ord_desc[i] = i;
    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (S_tot[ord_desc[j]] > S_tot[ord_desc[best]]) best = j;
        }
        if (best != i) keel::swap(ord_desc[i], ord_desc[best]);
    }
    for (usize j = 0; j < n; ++j) {
        const usize src = ord_desc[j];
        d[j] = S_tot[src];
        keel::mem_copy(U + j * ldu, U_unsorted.data() + src * n, n * sizeof(R));
        for (usize c = 0; c < n; ++c) Vt[j + c * ldvt] = Vt_unsorted[src + c * n];
    }
    return true;
}

template <typename R>
bool bdsdc_impl(usize n, R* d, R* e, R* U, usize ldu, R* Vt, usize ldvt, Allocator* alloc) noexcept {
    if (n == 0) return true;
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            U[i + j * ldu] = (i == j) ? R(1) : R(0);
            Vt[i + j * ldvt] = (i == j) ? R(1) : R(0);
        }
    }
    if (n == 1) {
        if (d[0] < R(0)) {
            d[0] = -d[0];
            Vt[0] = R(-1);
        }
        return true;
    }

    R amax = R(0);
    for (usize i = 0; i < n; ++i) amax = linalg_detail::linalg_max(amax, keel::abs(d[i]));
    for (usize i = 0; i + 1 < n; ++i) amax = linalg_detail::linalg_max(amax, keel::abs(e[i]));
    if (amax == R(0)) return true;

    const R tol = R(16) * Limits<R>::kEpsilon * amax;
    ArenaTemp scratch = get_scratch(alloc);

    usize start = 0;
    while (start < n) {
        usize end = start + 1;
        while (end < n && keel::abs(e[end - 1]) > tol) ++end;
        const usize bsz = end - start;
        if (bsz == 1) {
            if (d[start] < R(0)) {
                d[start] = -d[start];
                Vt[start + start * ldvt] = R(-1);
            }
        } else {
            if (!bdsdc_block_impl(bsz, d + start, e + start, U + start + start * ldu, ldu,
                                  Vt + start + start * ldvt, ldvt, scratch.allocator())) {
                return false;
            }
        }
        start = end;
    }

    Array<usize> ord(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) ord[i] = i;
    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (d[ord[j]] > d[ord[best]]) best = j;
        }
        if (best != i) keel::swap(ord[i], ord[best]);
    }
    Array<R> d_s(n, scratch.allocator());
    Array<R> U_s(n * n, scratch.allocator());
    Array<R> Vt_s(n * n, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        const usize src = ord[j];
        d_s[j] = d[src];
        keel::mem_copy(U_s.data() + j * n, U + src * ldu, n * sizeof(R));
        for (usize c = 0; c < n; ++c) Vt_s[j + c * n] = Vt[src + c * ldvt];
    }
    keel::mem_copy(d, d_s.data(), n * sizeof(R));
    copy_rect(n, n, U_s.data(), n, U, ldu);
    copy_rect(n, n, Vt_s.data(), n, Vt, ldvt);
    return true;
}

// ============================================================================
// 5. Public Unified SVD Dispatcher (*gesdd / *gesvd)
// ============================================================================

template <typename T>
bool svd_tall_or_square(SvdJob job, usize m, usize n, T* A, usize lda, RealOf<T>* S, T* U, usize ldu, T* V, usize ldv,
                        Allocator* alloc) noexcept {
    using R = RealOf<T>;
    const R smlnum = Limits<R>::kMinPositive / Limits<R>::kEpsilon;
    const R bignum = R(1) / smlnum;
    const R anrm = matrix_norm(MatrixNorm::MaxAbs, m, n, A, lda, alloc);
    if (!keel::is_finite(anrm)) return false;

    if (anrm == R(0)) {
        for (usize i = 0; i < n; ++i) S[i] = R(0);
        if (job != SvdJob::None) {
            const usize uc = (job == SvdJob::All) ? m : n;
            for (usize j = 0; j < uc; ++j) {
                for (usize i = 0; i < m; ++i) U[i + j * ldu] = (i == j) ? one_val<T>() : zero_val<T>();
            }
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < n; ++i) V[i + j * ldv] = (i == j) ? one_val<T>() : zero_val<T>();
            }
        }
        return true;
    }

    usize iscl = 0;
    if (anrm < smlnum) {
        apply_scale_matrix(m, n, anrm, smlnum, A, lda);
        iscl = 1;
    } else if (anrm > bignum) {
        apply_scale_matrix(m, n, anrm, bignum, A, lda);
        iscl = 2;
    }

    ArenaTemp scratch = get_scratch(alloc);

    // Small fast Jacobi path for tiny matrices
    if (job != SvdJob::None && n <= 32 && m <= 64) {
        Array<T> U_work(m * n, zero_val<T>(), scratch.allocator());
        Array<T> V_work(n * n, zero_val<T>(), scratch.allocator());
        copy_rect(m, n, A, lda, U_work.data(), m);
        svd_jacobi_impl(U_work.data(), m, n, V_work.data(), S, scratch.allocator(), true);
        if (job == SvdJob::Thin) {
            copy_rect(m, n, U_work.data(), m, U, ldu);
        } else {
            // Complete orthogonal columns of U using QR on U_work (m x n)
            const R zero_tol = R(32) * Limits<R>::kEpsilon * S[0];
            usize r_nz = 0;
            for (usize k = 0; k < n; ++k) {
                if (S[k] > zero_tol) r_nz = k + 1;
            }
            for (usize j = 0; j < m; ++j) {
                for (usize i = 0; i < m; ++i) U[i + j * ldu] = (i == j && r_nz == 0) ? one_val<T>() : zero_val<T>();
            }
            if (r_nz > 0) {
                copy_rect(m, r_nz, U_work.data(), m, U, ldu);
                if (r_nz < m) {
                    Array<T> Q_full(m * m, zero_val<T>(), scratch.allocator());
                    Array<T> tau(r_nz, zero_val<T>(), scratch.allocator());
                    copy_rect(m, r_nz, U, ldu, Q_full.data(), m);
                    qr_factor(m, r_nz, Q_full.data(), m, tau.data(), scratch.allocator());
                    qr_generate(m, m, r_nz, Q_full.data(), m, tau.data(), scratch.allocator());
                    copy_rect(m, m - r_nz, Q_full.data() + r_nz * m, m, U + r_nz * ldu, ldu);
                }
            }
        }
        copy_rect(n, n, V_work.data(), n, V, ldv);
    } else if (m >= n + (3 * n) / 5) {
        // QR pre-compression for tall matrices (m >= 1.6 * n)
        Array<T> tau_qr(n, zero_val<T>(), scratch.allocator());
        qr_factor(m, n, A, lda, tau_qr.data(), scratch.allocator());

        Array<T> R_mat(n * n, zero_val<T>(), scratch.allocator());
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i <= j; ++i) R_mat[i + j * n] = A[i + j * lda];
        }

        if (job == SvdJob::None) {
            Array<R> e(n > 1 ? n - 1 : 1, R(0), scratch.allocator());
            Array<T> tauq(n, zero_val<T>(), scratch.allocator());
            Array<T> taup(n > 1 ? n - 1 : 1, zero_val<T>(), scratch.allocator());
            bidiag_factor_tall(n, n, R_mat.data(), n, S, e.data(), tauq.data(), taup.data(), scratch.allocator());
            if (!bdsqr_impl(false, n, S, e.data(), static_cast<R*>(nullptr), n, 0, static_cast<R*>(nullptr), n, 0)) {
                return false;
            }
        } else {
            Array<T> U_r(n * n, zero_val<T>(), scratch.allocator());
            if (!svd_tall_or_square(SvdJob::Thin, n, n, R_mat.data(), n, S, U_r.data(), n, V, ldv,
                                    scratch.allocator())) {
                return false;
            }
            if (job == SvdJob::Thin) {
                for (usize j = 0; j < n; ++j) {
                    for (usize i = 0; i < n; ++i) U[i + j * ldu] = U_r[i + j * n];
                    for (usize i = n; i < m; ++i) U[i + j * ldu] = zero_val<T>();
                }
                qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, m, n, n, A, lda, tau_qr.data(), U, ldu,
                            scratch.allocator());
            } else {
                // Full m x m Q = [Q1, Q2], then U[:, :n] = Q1 * U_r, U[:, n:] = Q2
                Array<T> Q_full(m * m, zero_val<T>(), scratch.allocator());
                copy_rect(m, n, A, lda, Q_full.data(), m);
                qr_generate(m, m, n, Q_full.data(), m, tau_qr.data(), scratch.allocator());
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, n, one_val<T>(), Q_full.data(), m,
                     U_r.data(), n, zero_val<T>(), U, ldu);
                if (m > n) {
                    copy_rect(m, m - n, Q_full.data() + n * m, m, U + n * ldu, ldu);
                }
            }
        }
    } else {
        // Blocked bidiagonalization on A (m x n) + bdsqr (None) or bdsdc (Thin/All)
        Array<R> e(n > 1 ? n - 1 : 1, R(0), scratch.allocator());
        Array<T> tauq(n, zero_val<T>(), scratch.allocator());
        Array<T> taup(n > 1 ? n - 1 : 1, zero_val<T>(), scratch.allocator());
        bidiag_factor_tall(m, n, A, lda, S, e.data(), tauq.data(), taup.data(), scratch.allocator());

        if (job == SvdJob::None) {
            if (!bdsqr_impl(false, n, S, e.data(), static_cast<R*>(nullptr), n, 0, static_cast<R*>(nullptr), n, 0)) {
                return false;
            }
        } else {
            Array<R> U_b(n * n, R(0), scratch.allocator());
            Array<R> Vt_b(n * n, R(0), scratch.allocator());
            if (!bdsdc_impl(n, S, e.data(), U_b.data(), n, Vt_b.data(), n, scratch.allocator())) return false;

            const usize uc = (job == SvdJob::All) ? m : n;
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < n; ++i) {
                    if constexpr (kIsComplex<T>) {
                        U[i + j * ldu] = T(U_b[i + j * n], R(0));
                    } else {
                        U[i + j * ldu] = U_b[i + j * n];
                    }
                }
                for (usize i = n; i < m; ++i) U[i + j * ldu] = zero_val<T>();
            }
            if (uc > n) {
                for (usize j = n; j < uc; ++j) {
                    for (usize i = 0; i < m; ++i) U[i + j * ldu] = (i == j) ? one_val<T>() : zero_val<T>();
                }
            }
            qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, m, uc, n, A, lda, tauq.data(), U, ldu,
                        scratch.allocator());

            // Lift V = Q_P * V_b = [1, 0; 0, Q_lq] * (Vt_b)^T -> store (Vt_b)^T into V (n x n), then lq_multiply(Left, ConjTrans, n-1, n, n-1, A + 1*lda, lda, taup, V + 1, ldv)!
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < n; ++i) {
                    if constexpr (kIsComplex<T>) {
                        V[i + j * ldv] = T(Vt_b[j + i * n], R(0));
                    } else {
                        V[i + j * ldv] = Vt_b[j + i * n];
                    }
                }
            }
            if (n > 1) {
                lq_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, n - 1, n, n - 1, A + lda, lda, taup.data(),
                            V + 1, ldv, scratch.allocator());
            }
        }
    }

    if (iscl == 1) {
        const R fac = anrm / smlnum;
        for (usize i = 0; i < n; ++i) S[i] *= fac;
    } else if (iscl == 2) {
        const R fac = anrm / bignum;
        for (usize i = 0; i < n; ++i) S[i] *= fac;
    }
    return true;
}

template <typename T>
bool svd_inplace_impl(SvdJob job, usize m, usize n, T* A, usize lda, RealOf<T>* S, T* U, usize ldu, T* V, usize ldv,
                      Allocator* alloc) noexcept {
    if (m == 0 || n == 0) {
        if (job != SvdJob::None) {
            const usize uc = (job == SvdJob::All) ? m : 0;
            const usize vc = (job == SvdJob::All) ? n : 0;
            for (usize j = 0; j < uc; ++j) {
                for (usize i = 0; i < m; ++i) U[i + j * ldu] = (i == j) ? one_val<T>() : zero_val<T>();
            }
            for (usize j = 0; j < vc; ++j) {
                for (usize i = 0; i < n; ++i) V[i + j * ldv] = (i == j) ? one_val<T>() : zero_val<T>();
            }
        }
        return true;
    }

    if (m >= n) {
        return svd_tall_or_square(job, m, n, A, lda, S, U, ldu, V, ldv, alloc);
    }

    // m < n: SVD(A^H) with A^H = V * diag(S) * U^H
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> Ah(n * m, zero_val<T>(), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            Ah[j + i * n] = conj_val(A[i + j * lda]);
        }
    }
    return svd_tall_or_square(job, n, m, Ah.data(), n, S, V, ldv, U, ldu, scratch.allocator());
}

} // namespace

#define KEEL_LINALG_DEFINE_SVD(T, R)                                                                                   \
    void bidiag_factor(usize m, usize n, T* A, usize lda, R* d, R* e, T* tauq, T* taup, Allocator* alloc) noexcept {   \
        if (m >= n) {                                                                                                  \
            bidiag_factor_tall(m, n, A, lda, d, e, tauq, taup, alloc);                                                 \
        } else {                                                                                                       \
            ArenaTemp scratch = get_scratch(alloc);                                                                    \
            Array<T> Ah(n * m, zero_val<T>(), scratch.allocator());                                                    \
            for (usize j = 0; j < n; ++j) {                                                                            \
                for (usize i = 0; i < m; ++i) Ah[j + i * n] = conj_val(A[i + j * lda]);                                \
            }                                                                                                          \
            bidiag_factor_tall(n, m, Ah.data(), n, d, e, taup, tauq, scratch.allocator());                             \
            for (usize j = 0; j < n; ++j) {                                                                            \
                for (usize i = 0; i < m; ++i) A[i + j * lda] = conj_val(Ah[j + i * n]);                                \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    bool svd(SvdJob job, usize m, usize n, T* A, usize lda, R* S, T* U, usize ldu, T* V, usize ldv,                    \
             Allocator* alloc) noexcept {                                                                              \
        return svd_inplace_impl(job, m, n, A, lda, S, U, ldu, V, ldv, alloc);                                          \
    }                                                                                                                  \
    bool svd(SvdJob job, const T* A, usize m, usize n, T* U, R* S, T* V, Allocator* alloc) noexcept {                  \
        if (m == 0 || n == 0) return svd_inplace_impl(job, m, n, static_cast<T*>(nullptr), 1, S, U, m, V, n, alloc);   \
        ArenaTemp scratch = get_scratch(alloc);                                                                        \
        Array<T> A_work(m * n, zero_val<T>(), scratch.allocator());                                                    \
        copy_rect(m, n, A, m, A_work.data(), m);                                                                       \
        return svd_inplace_impl(job, m, n, A_work.data(), m, S, U, m, V, n, scratch.allocator());                      \
    }                                                                                                                  \
    void svd_jacobi_inplace(T* A, usize m, usize n, T* V, R* S, Allocator* alloc) noexcept {                           \
        svd_jacobi_impl(A, m, n, V, S, alloc);                                                                         \
    }                                                                                                                  \
    void svd_full(const T* A, usize m, usize n, T* U, R* S, T* V, Allocator* alloc) noexcept {                         \
        (void)svd(SvdJob::All, A, m, n, U, S, V, alloc);                                                               \
    }

KEEL_LINALG_DEFINE_SVD(f32, f32)
KEEL_LINALG_DEFINE_SVD(f64, f64)
KEEL_LINALG_DEFINE_SVD(c32, f32)
KEEL_LINALG_DEFINE_SVD(c64, f64)

#undef KEEL_LINALG_DEFINE_SVD

} // namespace keel::linalg
