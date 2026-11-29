#include "eigen_internal.h"

namespace keel::linalg {

namespace {

using eig_detail::abs_mod;
using eig_detail::abs_sq;
using eig_detail::conj_val;
using eig_detail::copy_rect;
using eig_detail::dot_contig;
using eig_detail::is_zero_val;
using eig_detail::kIsComplex;
using eig_detail::lanv2_impl;
using eig_detail::larfb_impl;
using eig_detail::larfg_impl;
using eig_detail::larft_impl;
using eig_detail::lasy2_impl;
using eig_detail::one_val;
using eig_detail::real_part;
using eig_detail::ReflectorDirect;
using eig_detail::ReflectorStore;
using eig_detail::zero_val;

// ============================================================================
// 1. Blocked Hessenberg Reduction (*gehrd = *lahr2 + *larfb + GEMM)
// ============================================================================

template <typename T>
void hess_unblocked(usize n, usize ilo, usize ihi, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    if (ihi <= ilo + 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> work(n, zero_val<T>(), scratch.allocator());

    for (usize gj = ilo; gj + 1 <= ihi - 1; ++gj) {
        const usize vlen = ihi - gj;
        T alpha = A[(gj + 1) + gj * lda];
        T* tail = (vlen > 1) ? (A + (gj + 2) + gj * lda) : A;
        larfg_impl(vlen, alpha, tail, 1, tau[gj]);
        A[(gj + 1) + gj * lda] = one_val<T>();

        if (!is_zero_val(tau[gj])) {
            const usize cols_r = n - gj - 1;
            const usize rows_l = ihi + 1;
            // Right: A[:ihi+1, gj+1:ihi+1] <- A * (I - tau * v * v^H)
            gemv(MatrixTranspose::NoTrans, rows_l, vlen, tau[gj], A + (gj + 1) * lda, lda, A + (gj + 1) + gj * lda, 1,
                 zero_val<T>(), work.data(), 1);
            gerc(rows_l, vlen, -one_val<T>(), work.data(), 1, A + (gj + 1) + gj * lda, 1, A + (gj + 1) * lda, lda);

            // Left: A[gj+1:ihi+1, gj+1:n] <- (I - conj(tau) * v * v^H) * A
            // Wait: gerc computes A += alpha * v * work^H; to apply (I - conj(tau) * v * v^H) * A,
            // we need work^H = conj(tau) * v^H * A, so work = tau * A^H * v!
            gemv(MatrixTranspose::ConjTrans, vlen, cols_r, tau[gj], A + (gj + 1) + (gj + 1) * lda, lda,
                 A + (gj + 1) + gj * lda, 1, zero_val<T>(), work.data(), 1);
            gerc(vlen, cols_r, -one_val<T>(), A + (gj + 1) + gj * lda, 1, work.data(), 1,
                 A + (gj + 1) + (gj + 1) * lda, lda);
        }
        A[(gj + 1) + gj * lda] = alpha;
    }
}

template <typename T>
void hess_factor_impl(usize n, usize ilo, usize ihi_in, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    if (n == 0) return;
    const usize ihi = linalg_detail::linalg_min(ihi_in, n - 1);
    for (usize i = 0; i + 1 < n; ++i) {
        if (i < ilo || i >= ihi) tau[i] = zero_val<T>();
    }
    if (ihi <= ilo + 1) return;

    const usize nx = 32;
    const usize nb = (ihi - ilo >= 256) ? (kIsComplex<T> ? 32 : 48) : 32;
    ArenaTemp scratch = get_scratch(alloc);

    if (ihi - ilo <= nx) {
        hess_unblocked(n, ilo, ihi, A, lda, tau, scratch.allocator());
        return;
    }

    const usize ldw = ihi + 1;
    const usize ldv = ihi - ilo;
    Array<T> V(ldv * nb, zero_val<T>(), scratch.allocator());
    Array<T> Tmat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> W(ldw * nb, zero_val<T>(), scratch.allocator());
    Array<T> Y(ldw * nb, zero_val<T>(), scratch.allocator());
    Array<T> Z(nb * n, zero_val<T>(), scratch.allocator());
    Array<T> zR(nb, zero_val<T>(), scratch.allocator());
    Array<T> zL(nb, zero_val<T>(), scratch.allocator());

    usize off = ilo;
    while (off + 1 < ihi) {
        const usize rem = ihi - off;
        if (rem <= nx) {
            hess_unblocked(n, off, ihi, A, lda, tau, scratch.allocator());
            break;
        }
        const usize jb = linalg_detail::linalg_min(nb, rem - 1);
        const usize mv = ihi - off;
        for (usize c = 0; c < jb; ++c) {
            for (usize r = 0; r < mv; ++r) V[r + c * ldv] = zero_val<T>();
            for (usize r = 0; r < jb; ++r) Tmat[r + c * nb] = zero_val<T>();
        }

        for (usize j = 0; j < jb; ++j) {
            const usize gj = off + j;
            if (j > 0) {
                for (usize p = 0; p < j; ++p) zR[p] = conj_val(V[(j - 1) + p * ldv]);
                trmv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, j, Tmat.data(), nb, zR.data(), 1);
                gemv(MatrixTranspose::NoTrans, ihi + 1, j, -one_val<T>(), W.data(), ldw, zR.data(), 1, one_val<T>(),
                     A + gj * lda, 1);

                gemv(MatrixTranspose::ConjTrans, mv, j, one_val<T>(), V.data(), ldv, A + (off + 1) + gj * lda, 1,
                     zero_val<T>(), zL.data(), 1);
                trmv(MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, j, Tmat.data(), nb, zL.data(),
                     1);
                gemv(MatrixTranspose::NoTrans, mv, j, -one_val<T>(), V.data(), ldv, zL.data(), 1, one_val<T>(),
                     A + (off + 1) + gj * lda, 1);
            }

            const usize vlen = ihi - gj;
            T alpha = A[(gj + 1) + gj * lda];
            T* tail = (vlen > 1) ? (A + (gj + 2) + gj * lda) : A;
            larfg_impl(vlen, alpha, tail, 1, tau[gj]);
            A[(gj + 1) + gj * lda] = alpha;

            V[j + j * ldv] = one_val<T>();
            for (usize r = 1; r < vlen; ++r) V[(j + r) + j * ldv] = A[(gj + 1 + r) + gj * lda];

            if (!is_zero_val(tau[gj])) {
                if (j > 0) {
                    gemv(MatrixTranspose::ConjTrans, vlen, j, -tau[gj], V.data() + j, ldv, V.data() + j + j * ldv, 1,
                         zero_val<T>(), Tmat.data() + j * nb, 1);
                    trmv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, j, Tmat.data(), nb,
                         Tmat.data() + j * nb, 1);
                }
                Tmat[j + j * nb] = tau[gj];
                gemv(MatrixTranspose::NoTrans, ihi + 1, vlen, one_val<T>(), A + (gj + 1) * lda, lda,
                     V.data() + j + j * ldv, 1, zero_val<T>(), W.data() + j * ldw, 1);
            } else {
                for (usize r = 0; r <= ihi; ++r) W[r + j * ldw] = zero_val<T>();
            }
        }

        // Y = W * Tmat
        copy_rect(ihi + 1, jb, W.data(), ldw, Y.data(), ldw);
        trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, ihi + 1, jb,
             one_val<T>(), Tmat.data(), nb, Y.data(), ldw);

        // Right flush on cols off+jb .. ihi (corresponding to rows jb-1 .. mv-1 of V)
        const usize rcols = ihi - (off + jb) + 1;
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, ihi + 1, rcols, jb, -one_val<T>(), Y.data(), ldw,
             V.data() + (jb - 1), ldv, one_val<T>(), A + (off + jb) * lda, lda);

        // Left flush on rows off+1..ihi, cols off+jb .. n-1: A_sub <- (I - V * T^H * V^H) * A_sub
        const usize lcols = n - (off + jb);
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, jb, lcols, mv, one_val<T>(), V.data(), ldv,
             A + (off + 1) + (off + jb) * lda, lda, zero_val<T>(), Z.data(), nb);
        trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, jb, lcols,
             one_val<T>(), Tmat.data(), nb, Z.data(), nb);
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, mv, lcols, jb, -one_val<T>(), V.data(), ldv, Z.data(),
             nb, one_val<T>(), A + (off + 1) + (off + jb) * lda, lda);

        off += jb;
    }
}

template <typename T>
void hess_generate_impl(usize n, usize ilo, usize ihi_in, T* A, usize lda, const T* tau, Allocator* alloc) noexcept {
    if (n == 0) return;
    const usize ihi = linalg_detail::linalg_min(ihi_in, n - 1);
    const usize nh = (ihi > ilo) ? (ihi - ilo) : 0;

    // Shift reflectors from cols [ilo .. ihi - 2] one column right into [ilo + 1 .. ihi - 1]
    if (nh > 1) {
        for (usize j = nh - 1; j-- > 0;) {
            const usize col = ilo + 1 + j;
            for (usize i = 0; i <= ilo; ++i) A[i + col * lda] = zero_val<T>();
            for (usize i = col + 1; i <= ihi; ++i) A[i + col * lda] = A[i + (col - 1) * lda];
            for (usize i = ihi + 1; i < n; ++i) A[i + col * lda] = zero_val<T>();
        }
    }
    // Set columns outside [ilo + 1 .. ihi] to identity
    for (usize j = 0; j <= ilo && j < n; ++j) {
        for (usize i = 0; i < n; ++i) A[i + j * lda] = (i == j) ? one_val<T>() : zero_val<T>();
    }
    for (usize j = ihi + 1; j < n; ++j) {
        for (usize i = 0; i < n; ++i) A[i + j * lda] = (i == j) ? one_val<T>() : zero_val<T>();
    }
    if (nh > 1) {
        for (usize j = ilo + 1; j <= ihi; ++j) {
            for (usize i = 0; i <= ilo; ++i) A[i + j * lda] = zero_val<T>();
            for (usize i = ihi + 1; i < n; ++i) A[i + j * lda] = zero_val<T>();
        }
        qr_generate(nh, nh, nh - 1, A + (ilo + 1) + (ilo + 1) * lda, lda, tau + ilo, alloc);
    } else if (nh == 1) {
        for (usize i = 0; i < n; ++i) A[i + ihi * lda] = (i == ihi) ? one_val<T>() : zero_val<T>();
    }
}

template <typename T>
void hess_multiply_impl(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize ilo, usize ihi_in, const T* A,
                        usize lda, const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {
    if (m == 0 || n == 0 || ihi_in <= ilo + 1) return;
    const usize dim = (side == MatrixSide::Left) ? m : n;
    const usize ihi = linalg_detail::linalg_min(ihi_in, dim - 1);
    if (ihi <= ilo + 1) return;
    const usize nh = ihi - ilo;
    if (side == MatrixSide::Left) {
        qr_multiply(MatrixSide::Left, trans, nh, n, nh - 1, A + (ilo + 1) + ilo * lda, lda, tau + ilo, C + (ilo + 1),
                    ldc, alloc);
    } else {
        qr_multiply(MatrixSide::Right, trans, m, nh, nh - 1, A + (ilo + 1) + ilo * lda, lda, tau + ilo,
                    C + (ilo + 1) * ldc, ldc, alloc);
    }
}

template <typename T>
void hess_reduce_impl(T* H, usize n, T* P, Allocator* alloc) noexcept {
    if (n == 0) return;
    if (n < 3) {
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) P[i + j * n] = (i == j) ? one_val<T>() : zero_val<T>();
        }
        return;
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> tau(n - 1, zero_val<T>(), scratch.allocator());
    hess_factor_impl(n, 0, n - 1, H, n, tau.data(), scratch.allocator());
    copy_rect(n, n, H, n, P, n);
    hess_generate_impl(n, 0, n - 1, P, n, tau.data(), scratch.allocator());
    for (usize j = 0; j + 2 < n; ++j) {
        for (usize i = j + 2; i < n; ++i) H[i + j * n] = zero_val<T>();
    }
}

// ============================================================================
// 2. Unblocked Double-Shift Real QR (*lahqr) + AED Multi-Shift Real QR (*laqr0)
// ============================================================================

template <typename R>
void lahqr_real_sub(bool want_t, bool want_z, usize n, usize ilo, usize ihi, R* H, usize ldh, R* Z, usize ldz,
                    usize iloz, usize ihiz) noexcept {
    auto h = [&](isize i, isize j) noexcept -> R& { return H[as<usize>(i) + as<usize>(j) * ldh]; };
    auto z = [&](isize i, isize j) noexcept -> R& { return Z[as<usize>(i) + as<usize>(j) * ldz]; };

    const R eps = Limits<R>::kEpsilon;
    const R smlnum = Limits<R>::kMinPositive * (as<R>(n) / eps);

    const usize col_top = want_t ? 0 : ilo;
    const usize row_bot = want_t ? n : (ihi + 1);
    const isize N_col_end = as<isize>(row_bot);

    R hnorm = R(0);
    for (usize j = ilo; j <= ihi; ++j) {
        R cs = R(0);
        const usize ie = linalg_detail::linalg_min(ihi + 1, j + 2);
        for (usize i = ilo; i < ie; ++i) cs += keel::abs(H[i + j * ldh]);
        if (cs > hnorm) hnorm = cs;
    }
    if (hnorm == R(0)) hnorm = R(1);

    isize p = as<isize>(ihi);
    i32 iter = 0;
    while (p >= as<isize>(ilo)) {
        isize l = p;
        while (l > as<isize>(ilo)) {
            R s = keel::abs(h(l - 1, l - 1)) + keel::abs(h(l, l));
            if (s == R(0)) s = hnorm;
            if (keel::abs(h(l, l - 1)) <= linalg_detail::linalg_max(eps * s, smlnum)) {
                h(l, l - 1) = R(0);
                break;
            }
            --l;
        }
        if (l == p) {
            p -= 1;
            iter = 0;
            continue;
        }
        if (l == p - 1) {
            R a = h(p - 1, p - 1), b = h(p - 1, p), c = h(p, p - 1), d = h(p, p);
            R rt1r = R(0), rt1i = R(0), rt2r = R(0), rt2i = R(0), cs = R(1), sn = R(0);
            lanv2_impl(a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn);
            h(p - 1, p - 1) = a;
            h(p - 1, p) = b;
            h(p, p - 1) = c;
            h(p, p) = d;
            for (isize j = p + 1; j < N_col_end; ++j) {
                const R t1 = h(p - 1, j), t2 = h(p, j);
                h(p - 1, j) = cs * t1 + sn * t2;
                h(p, j) = -sn * t1 + cs * t2;
            }
            for (isize i = as<isize>(col_top); i < p - 1; ++i) {
                const R t1 = h(i, p - 1), t2 = h(i, p);
                h(i, p - 1) = cs * t1 + sn * t2;
                h(i, p) = -sn * t1 + cs * t2;
            }
            if (want_z) {
                for (usize i = iloz; i <= ihiz; ++i) {
                    const R t1 = Z[i + as<usize>(p - 1) * ldz], t2 = Z[i + as<usize>(p) * ldz];
                    Z[i + as<usize>(p - 1) * ldz] = cs * t1 + sn * t2;
                    Z[i + as<usize>(p) * ldz] = -sn * t1 + cs * t2;
                }
            }
            p -= 2;
            iter = 0;
            continue;
        }
        if (++iter > 300) {
            p -= 2;
            iter = 0;
            continue;
        }

        R s = h(p - 1, p - 1) + h(p, p);
        R t = h(p - 1, p - 1) * h(p, p) - h(p - 1, p) * h(p, p - 1);
        if (iter % 10 == 0) {
            const R e = keel::abs(h(p, p - 1)) + (p >= as<isize>(ilo) + 2 ? keel::abs(h(p - 1, p - 2)) : R(0));
            const R d1 = h(p, p) + R(0.75) * e;
            s = R(2) * d1;
            t = d1 * d1 - R(0.4375) * e * e;
        }

        // Choose largest k in [l .. p - 2] with consecutive tiny subdiagonals to localize bulge start
        isize m_start = l;
        for (isize mm = p - 2; mm > l; --mm) {
            const R h11 = h(mm, mm), h22 = h(mm + 1, mm + 1);
            const R v0t = h11 * (h11 - s) + t + h(mm, mm + 1) * h(mm + 1, mm);
            const R v1t = h(mm + 1, mm) * (h11 + h22 - s);
            const R v2t = h(mm + 1, mm) * h(mm + 2, mm + 1);
            const R scl = keel::abs(v0t) + keel::abs(v1t) + keel::abs(v2t);
            if (scl > R(0)) {
                const R tst = keel::abs(h(mm, mm - 1)) * (keel::abs(v1t) + keel::abs(v2t)) / scl;
                const R rhs_t = eps * (keel::abs(h(mm - 1, mm - 1)) + keel::abs(h11) + keel::abs(h22));
                if (tst <= rhs_t) {
                    m_start = mm;
                    break;
                }
            }
        }

        R x = h(m_start, m_start) * (h(m_start, m_start) - s) + t + h(m_start, m_start + 1) * h(m_start + 1, m_start);
        R y = h(m_start + 1, m_start) * (h(m_start, m_start) + h(m_start + 1, m_start + 1) - s);
        R w = (m_start + 2 <= p) ? h(m_start + 1, m_start) * h(m_start + 2, m_start + 1) : R(0);

        for (isize k = m_start; k <= p - 1; ++k) {
            const isize r = (k <= p - 2) ? 3 : 2;
            const R scale = keel::abs(x) + keel::abs(y) + (r == 3 ? keel::abs(w) : R(0));
            if (scale == R(0)) continue;
            const R xs = x / scale, ys = y / scale, ws = (r == 3) ? (w / scale) : R(0);
            R alpha = keel::sqrt(xs * xs + ys * ys + ws * ws);
            if (xs < R(0)) alpha = -alpha;
            const R v0 = xs + alpha, v1 = ys, v2 = ws;
            const R vn2 = v0 * v0 + v1 * v1 + v2 * v2;
            if (vn2 == R(0)) continue;
            const R tau = R(2) / vn2;

            const isize col0 = (k > m_start) ? (k - 1) : l;
            if (r == 3) {
                if (k > m_start) {
                    const R d = v0 * h(k, k - 1) + v1 * h(k + 1, k - 1) + v2 * h(k + 2, k - 1);
                    h(k, k - 1) -= d * (tau * v0);
                    h(k + 1, k - 1) = R(0);
                    h(k + 2, k - 1) = R(0);
                    if (N_col_end > k) {
                        eig_detail::apply_h3_left(as<usize>(N_col_end - k), &h(k, k), ldh, tau, v0, v1, v2);
                    }
                } else {
                    eig_detail::apply_h3_left(as<usize>(N_col_end - col0), &h(k, col0), ldh, tau, v0, v1, v2);
                }
                const isize row_end = linalg_detail::linalg_min(k + 3, p);
                const usize m_r = as<usize>(row_end - as<isize>(col_top) + 1);
                eig_detail::apply_h3_right(m_r, &h(as<isize>(col_top), k), &h(as<isize>(col_top), k + 1),
                                           &h(as<isize>(col_top), k + 2), tau, v0, v1, v2);
                if (want_z) {
                    const usize mz = ihiz - iloz + 1;
                    eig_detail::apply_h3_right(mz, Z + iloz + as<usize>(k) * ldz, Z + iloz + as<usize>(k + 1) * ldz,
                                               Z + iloz + as<usize>(k + 2) * ldz, tau, v0, v1, v2);
                }
            } else {
                for (isize j = col0; j < N_col_end; ++j) {
                    const R d = (v0 * h(k, j) + v1 * h(k + 1, j)) * tau;
                    h(k, j) -= d * v0;
                    h(k + 1, j) -= d * v1;
                }
                if (k > m_start) h(k + 1, k - 1) = R(0);
                const isize row_end = linalg_detail::linalg_min(k + 2, p);
                for (isize i = as<isize>(col_top); i <= row_end; ++i) {
                    const R d = (v0 * h(i, k) + v1 * h(i, k + 1)) * tau;
                    h(i, k) -= d * v0;
                    h(i, k + 1) -= d * v1;
                }
                if (want_z) {
                    for (usize i = iloz; i <= ihiz; ++i) {
                        const isize ui = as<isize>(i);
                        const R d = (v0 * z(ui, k) + v1 * z(ui, k + 1)) * tau;
                        z(ui, k) -= d * v0;
                        z(ui, k + 1) -= d * v1;
                    }
                }
            }
            x = h(k + 1, k);
            y = h(k + 2, k);
            w = (k + 3 <= p) ? h(k + 3, k) : R(0);
        }
    }
}

// Reorder adjacent 1x1 or 2x2 real Schur blocks at indices (j1, n1, n2) via *laexc
template <typename R>
bool laexc_swap_real(usize n, R* T, usize ldt, R* U, usize ldu, usize j1, usize n1, usize n2) noexcept {
    if (n1 == 0 || n2 == 0) return true;
    const usize j2 = j1 + 1;
    const usize j3 = j1 + 2;
    const usize m = n1 + n2;

    if (n1 == 1 && n2 == 1) {
        const R t11 = T[j1 + j1 * ldt], t12 = T[j1 + j2 * ldt], t22 = T[j2 + j2 * ldt];
        R x_val = R(0), scale = R(1);
        lasy2_impl(false, false, -1, 1, 1, &t11, 1, &t22, 1, T + j1 + j2 * ldt, ldt, scale, &x_val, 1);
        const R r = keel::hypot(x_val, scale);
        const R cs = (r > R(0)) ? (scale / r) : R(1);
        const R sn = (r > R(0)) ? (-x_val / r) : R(0);
        const R tnorm = linalg_detail::linalg_max(keel::abs(t11), linalg_detail::linalg_max(keel::abs(t12), keel::abs(t22)));
        const R thresh = linalg_detail::linalg_max(R(20) * Limits<R>::kEpsilon * tnorm,
                                                   Limits<R>::kMinPositive / Limits<R>::kEpsilon);
        const R r10 = (sn * t11) * cs + (sn * t12 + cs * t22) * (-sn);
        if (keel::abs(r10) > thresh) return false;
        // Apply G^T from left on rows (j1, j2), cols j1..n-1 and G from right on cols (j1, j2), rows 0..j2
        for (usize j = j1; j < n; ++j) {
            const R a = T[j1 + j * ldt], b = T[j2 + j * ldt];
            T[j1 + j * ldt] = cs * a - sn * b;
            T[j2 + j * ldt] = sn * a + cs * b;
        }
        for (usize i = 0; i <= j2; ++i) {
            const R a = T[i + j1 * ldt], b = T[i + j2 * ldt];
            T[i + j1 * ldt] = cs * a - sn * b;
            T[i + j2 * ldt] = sn * a + cs * b;
        }
        T[j2 + j1 * ldt] = R(0);
        if (U != nullptr) {
            for (usize i = 0; i < n; ++i) {
                const R a = U[i + j1 * ldu], b = U[i + j2 * ldu];
                U[i + j1 * ldu] = cs * a - sn * b;
                U[i + j2 * ldu] = sn * a + cs * b;
            }
        }
        return true;
    }

    // General (1,2), (2,1), (2,2): form D = [[-X; scale*I_n2]] via lasy2: T11*X - X*T22 = scale*T12
    R X[4]{};
    R scale = R(1);
    lasy2_impl(false, false, -1, n1, n2, T + j1 + j1 * ldt, ldt, T + j1 + n1 + (j1 + n1) * ldt, ldt,
               T + j1 + (j1 + n1) * ldt, ldt, scale, X, n1);

    R M[16]{}; // m x n2 stored in col-major stride m
    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) M[r + c * m] = -X[r + c * n1];
        for (usize r = 0; r < n2; ++r) M[(n1 + r) + c * m] = (r == c) ? scale : R(0);
    }
    R Q[16]{};
    for (usize j = 0; j < m; ++j)
        for (usize i = 0; i < m; ++i) Q[i + j * m] = (i == j) ? R(1) : R(0);
    for (usize k = 0; k < n2; ++k) {
        R tau_k = R(0);
        larfg_impl(m - k, M[k + k * m], M + (k + 1) + k * m, 1, tau_k);
        M[k + k * m] = R(1);
        for (usize j = k + 1; j < n2; ++j) {
            R dp = R(0);
            for (usize i = k; i < m; ++i) dp += M[i + k * m] * M[i + j * m];
            for (usize i = k; i < m; ++i) M[i + j * m] -= tau_k * dp * M[i + k * m];
        }
        for (usize i = 0; i < m; ++i) {
            R dp = R(0);
            for (usize j = k; j < m; ++j) dp += Q[i + j * m] * M[j + k * m];
            for (usize j = k; j < m; ++j) Q[i + j * m] -= tau_k * dp * M[j + k * m];
        }
    }

    R T_loc[16]{};
    R tnorm = R(0);
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < m; ++i) {
            const R v = T[(j1 + i) + (j1 + j) * ldt];
            T_loc[i + j * m] = v;
            tnorm = linalg_detail::linalg_max(tnorm, keel::abs(v));
        }
    }
    R T_mid[16]{}, T_new[16]{};
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < m; ++i) {
            R s = R(0);
            for (usize r = 0; r < m; ++r) s += Q[r + i * m] * T_loc[r + j * m];
            T_mid[i + j * m] = s;
        }
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < m; ++i) {
            R s = R(0);
            for (usize c = 0; c < m; ++c) s += T_mid[i + c * m] * Q[c + j * m];
            T_new[i + j * m] = s;
        }
    }
    const R thresh = linalg_detail::linalg_max(R(20) * Limits<R>::kEpsilon * tnorm,
                                               Limits<R>::kMinPositive / Limits<R>::kEpsilon);
    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) {
            if (keel::abs(T_new[(n2 + r) + c * m]) > thresh) return false;
        }
    }

    // Update rest of T and U using BLAS-like small stack loops
    R tmp_r[4]{};
    for (usize j = j1; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            R s = R(0);
            for (usize r = 0; r < m; ++r) s += Q[r + i * m] * T[(j1 + r) + j * ldt];
            tmp_r[i] = s;
        }
        for (usize i = 0; i < m; ++i) T[(j1 + i) + j * ldt] = tmp_r[i];
    }
    for (usize i = 0; i < j1 + m; ++i) {
        for (usize j = 0; j < m; ++j) {
            R s = R(0);
            for (usize c = 0; c < m; ++c) s += T[i + (j1 + c) * ldt] * Q[c + j * m];
            tmp_r[j] = s;
        }
        for (usize j = 0; j < m; ++j) T[i + (j1 + j) * ldt] = tmp_r[j];
    }
    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) T[(j1 + n2 + r) + (j1 + c) * ldt] = R(0);
    }
    if (U != nullptr) {
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < m; ++j) {
                R s = R(0);
                for (usize c = 0; c < m; ++c) s += U[i + (j1 + c) * ldu] * Q[c + j * m];
                tmp_r[j] = s;
            }
            for (usize j = 0; j < m; ++j) U[i + (j1 + j) * ldu] = tmp_r[j];
        }
    }

    // Standardize resulting diagonal blocks [j1, j1+n2) and [j1+n2, j1+m) if size == 2
    auto std_block = [&](usize b0, usize bsz) noexcept {
        if (bsz != 2) return;
        R a = T[b0 + b0 * ldt], b = T[b0 + (b0 + 1) * ldt], c = T[(b0 + 1) + b0 * ldt], d = T[(b0 + 1) + (b0 + 1) * ldt];
        R r1r, r1i, r2r, r2i, cs, sn;
        lanv2_impl(a, b, c, d, r1r, r1i, r2r, r2i, cs, sn);
        T[b0 + b0 * ldt] = a;
        T[b0 + (b0 + 1) * ldt] = b;
        T[(b0 + 1) + b0 * ldt] = c;
        T[(b0 + 1) + (b0 + 1) * ldt] = d;
        for (usize j = b0 + 2; j < n; ++j) {
            const R t1 = T[b0 + j * ldt], t2 = T[(b0 + 1) + j * ldt];
            T[b0 + j * ldt] = cs * t1 + sn * t2;
            T[(b0 + 1) + j * ldt] = -sn * t1 + cs * t2;
        }
        for (usize i = 0; i < b0; ++i) {
            const R t1 = T[i + b0 * ldt], t2 = T[i + (b0 + 1) * ldt];
            T[i + b0 * ldt] = cs * t1 + sn * t2;
            T[i + (b0 + 1) * ldt] = -sn * t1 + cs * t2;
        }
        if (U != nullptr) {
            for (usize i = 0; i < n; ++i) {
                const R t1 = U[i + b0 * ldu], t2 = U[i + (b0 + 1) * ldu];
                U[i + b0 * ldu] = cs * t1 + sn * t2;
                U[i + (b0 + 1) * ldu] = -sn * t1 + cs * t2;
            }
        }
    };
    std_block(j1, n2);
    std_block(j1 + n2, n1);
    (void)j3;
    (void)T_loc;
    return true;
}

template <typename R>
void ordschur_real_impl(R* U, R* T, usize ldt, usize ldu, usize n, const u8* select, Allocator* alloc) noexcept {
    if (n <= 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> sel(n, u8{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) sel[i] = (select[i] != 0) ? u8{1} : u8{0};

    // Walk block starts, move selected blocks cleanly toward `here`
    usize here = 0;
    usize k = 0;
    while (k < n) {
        const usize nbf = (k + 1 < n && T[(k + 1) + k * ldt] != R(0)) ? 2 : 1;
        bool want = (sel[k] != 0) || (nbf == 2 && sel[k + 1] != 0);
        if (want) {
            usize cur = k;
            while (cur > here) {
                const usize prev_len = (cur >= 2 && T[(cur - 1) + (cur - 2) * ldt] != R(0)) ? 2 : 1;
                const usize prev = cur - prev_len;
                (void)laexc_swap_real(n, T, ldt, U, ldu, prev, prev_len, nbf);
                cur = prev;
            }
            here += nbf;
        }
        k += nbf;
    }
}

// Aggressive Early Deflation (*laqr2/*laqr3) + Windowed Multi-Shift Sweep (*laqr0/*laqr5)
template <typename R>
void laqr0_real_impl(bool want_t, bool want_z, usize n, usize ilo, usize ihi, R* H, usize ldh, R* Z, usize ldz,
                     Allocator* alloc) noexcept {
    if (n == 0 || ihi <= ilo) return;
    constexpr usize kLaqrMinSize = 96;
    if (ihi - ilo + 1 <= kLaqrMinSize) {
        lahqr_real_sub(want_t, want_z, n, ilo, ihi, H, ldh, Z, ldz, 0, n - 1);
        return;
    }

    const R eps = Limits<R>::kEpsilon;
    const R smlnum = Limits<R>::kMinPositive * (as<R>(n) / eps);
    ArenaTemp scratch = get_scratch(alloc);

    constexpr usize kMaxNw = 36;
    constexpr usize kSlabSz = 64;
    Array<R> Tw(kMaxNw * kMaxNw, R(0), scratch.allocator());
    Array<R> Vw(kMaxNw * kMaxNw, R(0), scratch.allocator());
    Array<R> H_w(kSlabSz * kSlabSz, R(0), scratch.allocator());
    Array<R> Q_w(kSlabSz * kSlabSz, R(0), scratch.allocator());
    Array<R> Wtmp(n * kSlabSz, R(0), scratch.allocator());

    usize p = ihi;
    usize iter = 0;
    usize stagnant_sweeps = 0;
    const usize maxit = 40 * (ihi - ilo + 1);

    while (p > ilo) {
        if (p - ilo + 1 <= kLaqrMinSize || ++iter > maxit) {
            lahqr_real_sub(want_t, want_z, n, ilo, p, H, ldh, Z, ldz, 0, n - 1);
            break;
        }

        // Deflate bottom tiny subdiagonals
        while (p > ilo) {
            const R s = keel::abs(H[(p - 1) + (p - 1) * ldh]) + keel::abs(H[p + p * ldh]);
            if (keel::abs(H[p + (p - 1) * ldh]) <= linalg_detail::linalg_max(eps * s, smlnum)) {
                H[p + (p - 1) * ldh] = R(0);
                --p;
                stagnant_sweeps = 0;
            } else {
                break;
            }
        }
        if (p <= ilo) break;

        usize l = p;
        while (l > ilo) {
            const R s = keel::abs(H[(l - 1) + (l - 1) * ldh]) + keel::abs(H[l + l * ldh]);
            if (keel::abs(H[l + (l - 1) * ldh]) <= linalg_detail::linalg_max(eps * s, smlnum)) {
                H[l + (l - 1) * ldh] = R(0);
                break;
            }
            --l;
        }
        const usize act = p - l + 1;
        if (act <= kLaqrMinSize) {
            lahqr_real_sub(want_t, want_z, n, l, p, H, ldh, Z, ldz, 0, n - 1);
            if (l <= ilo + 1) break;
            p = l - 1;
            stagnant_sweeps = 0;
            continue;
        }

        // --- Full AED step (*laqr2/*laqr3) on trailing window W of size nw ---
        usize nw = (act < 150) ? usize{16} : (act < 300) ? usize{24} : usize{36};
        if (nw >= act) nw = act - 1;
        const usize kwtop = p + 1 - nw; // strictly > l
        const R s_spike = H[kwtop + (kwtop - 1) * ldh];

        for (usize j = 0; j < nw; ++j) {
            for (usize i = 0; i < nw; ++i) {
                Vw[i + j * nw] = (i == j) ? R(1) : R(0);
                Tw[i + j * nw] = H[(kwtop + i) + (kwtop + j) * ldh];
            }
        }
        lahqr_real_sub(true, true, nw, 0, nw - 1, Tw.data(), nw, Vw.data(), nw, 0, nw - 1);

        // Deflate + swap undeflatable blocks upward to expose all deflatable tail blocks
        usize ilast = nw;
        usize ifst_sorted = 0;
        usize nd = 0;
        while (ilast > ifst_sorted) {
            const usize blk_sz = (ilast >= ifst_sorted + 2 && Tw[(ilast - 1) + (ilast - 2) * nw] != R(0)) ? 2 : 1;
            const usize pos = ilast - blk_sz;
            R foo = keel::abs(Tw[pos + pos * nw]);
            if (blk_sz == 2) {
                foo += keel::abs(Tw[(pos + 1) + (pos + 1) * nw]) + keel::abs(Tw[pos + (pos + 1) * nw]) +
                       keel::abs(Tw[(pos + 1) + pos * nw]);
            }
            if (foo == R(0)) foo = keel::abs(s_spike);
            R v_max = keel::abs(Vw[0 + pos * nw]);
            if (blk_sz == 2) v_max = linalg_detail::linalg_max(v_max, keel::abs(Vw[0 + (pos + 1) * nw]));

            if (keel::abs(s_spike) * v_max <= linalg_detail::linalg_max(smlnum, eps * foo)) {
                ilast -= blk_sz;
                nd += blk_sz;
            } else {
                usize cur_pos = pos;
                bool swapped_ok = true;
                while (cur_pos > ifst_sorted) {
                    const usize prev_len =
                        (cur_pos >= ifst_sorted + 2 && Tw[(cur_pos - 1) + (cur_pos - 2) * nw] != R(0)) ? 2 : 1;
                    const usize prev = cur_pos - prev_len;
                    if (!laexc_swap_real(nw, Tw.data(), nw, Vw.data(), nw, prev, prev_len, blk_sz)) {
                        swapped_ok = false;
                        break;
                    }
                    cur_pos = prev;
                }
                if (!swapped_ok) break;
                ifst_sorted += blk_sz;
            }
        }

        const usize ns = nw - nd;

        // Collect unconverged quadratic shift pairs from Tw[0..ns-1, 0..ns-1] before re-Hessenbergizing
        R s_sh[8]{}, t_sh[8]{};
        usize m_bulges = 0;
        {
            const usize target_bulges = (act >= 180) ? usize{8} : (act >= 110) ? usize{6} : usize{4};
            usize idx = ns;
            bool has_pending = false;
            R pending_val = R(0);
            while (idx > 0 && m_bulges < target_bulges) {
                if (idx >= 2 && Tw[(idx - 1) + (idx - 2) * nw] != R(0)) {
                    const usize i0 = idx - 2, i1 = idx - 1;
                    const R a00 = Tw[i0 + i0 * nw], a01 = Tw[i0 + i1 * nw];
                    const R a10 = Tw[i1 + i0 * nw], a11 = Tw[i1 + i1 * nw];
                    s_sh[m_bulges] = a00 + a11;
                    t_sh[m_bulges] = a00 * a11 - a01 * a10;
                    ++m_bulges;
                    idx -= 2;
                } else {
                    const R rval = Tw[(idx - 1) + (idx - 1) * nw];
                    if (!has_pending) {
                        pending_val = rval;
                        has_pending = true;
                    } else {
                        s_sh[m_bulges] = pending_val + rval;
                        t_sh[m_bulges] = pending_val * rval;
                        ++m_bulges;
                        has_pending = false;
                    }
                    idx -= 1;
                }
            }
        }

        const usize col_top = want_t ? 0 : l;
        const usize row_bot = want_t ? n : (p + 1);

        if (nd > 0) {
            // Re-Hessenbergize upper `ns` rows and fold P_sub directly into Tw_12 & Vw -> only 3 GEMM flushes!
            if (ns == 0) {
                for (usize i = 0; i < nw; ++i) H[(kwtop + i) + (kwtop - 1) * ldh] = R(0);
            } else if (ns == 1) {
                H[kwtop + (kwtop - 1) * ldh] = s_spike * Vw[0];
                for (usize i = 1; i < nw; ++i) H[(kwtop + i) + (kwtop - 1) * ldh] = R(0);
            } else {
                const usize sub_sz = ns + 1;
                Array<R> M_hess(sub_sz * sub_sz, R(0), scratch.allocator());
                Array<R> P_loc(sub_sz * sub_sz, R(0), scratch.allocator());
                for (usize i = 0; i < ns; ++i) M_hess[(1 + i) + 0 * sub_sz] = s_spike * Vw[0 + i * nw];
                for (usize j = 0; j < ns; ++j) {
                    for (usize i = 0; i < ns; ++i) M_hess[(1 + i) + (1 + j) * sub_sz] = Tw[i + j * nw];
                }
                hess_reduce_impl(M_hess.data(), sub_sz, P_loc.data(), scratch.allocator());

                for (usize j = 0; j < ns; ++j) {
                    for (usize i = 0; i < ns; ++i) Tw[i + j * nw] = M_hess[(1 + i) + (1 + j) * sub_sz];
                }
                // Tw[0..ns-1, ns..nw-1] <- P_sub^T * Tw[0..ns-1, ns..nw-1]
                gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, ns, nd, ns, R(1), P_loc.data() + 1 + sub_sz,
                     sub_sz, Tw.data() + ns * nw, nw, R(0), Wtmp.data(), ns);
                copy_rect(ns, nd, Wtmp.data(), ns, Tw.data() + ns * nw, nw);
                // Vw[:, 0..ns-1] <- Vw[:, 0..ns-1] * P_sub
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nw, ns, ns, R(1), Vw.data(), nw,
                     P_loc.data() + 1 + sub_sz, sub_sz, R(0), Wtmp.data(), nw);
                copy_rect(nw, ns, Wtmp.data(), nw, Vw.data(), nw);
                H[kwtop + (kwtop - 1) * ldh] = M_hess[1];
                for (usize i = 1; i < nw; ++i) H[(kwtop + i) + (kwtop - 1) * ldh] = R(0);
            }

            copy_rect(nw, nw, Tw.data(), nw, H + kwtop + kwtop * ldh, ldh);
            // Flush Vw onto above-window (including row kwtop - 1 if > col_top), right-of-window, and Z!
            if (kwtop > col_top) {
                const usize m_up = kwtop - col_top;
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m_up, nw, nw, R(1),
                     H + col_top + kwtop * ldh, ldh, Vw.data(), nw, R(0), Wtmp.data(), m_up);
                copy_rect(m_up, nw, Wtmp.data(), m_up, H + col_top + kwtop * ldh, ldh);
            }
            if (p + 1 < row_bot) {
                const usize n_right = row_bot - (p + 1);
                gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, nw, n_right, nw, R(1), Vw.data(), nw,
                     H + kwtop + (p + 1) * ldh, ldh, R(0), Wtmp.data(), nw);
                copy_rect(nw, n_right, Wtmp.data(), nw, H + kwtop + (p + 1) * ldh, ldh);
            }
            if (want_z && Z != nullptr) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, nw, nw, R(1), Z + kwtop * ldz, ldz,
                     Vw.data(), nw, R(0), Wtmp.data(), n);
                copy_rect(n, nw, Wtmp.data(), n, Z + kwtop * ldz, ldz);
            }
            p -= nd;
            stagnant_sweeps = 0;
            if (usize{100} * nd >= usize{14} * nw || p <= ilo || (p - l + 1) <= kLaqrMinSize) continue;
        } else {
            ++stagnant_sweeps;
        }

        const usize act_now = p - l + 1;
        while (m_bulges > 1 && 3 * m_bulges + 6 > act_now) --m_bulges;
        if (m_bulges == 0 || (stagnant_sweeps > 0 && stagnant_sweeps % 10 == 0)) {
            m_bulges = 1;
            R s_w = H[(p - 1) + (p - 1) * ldh] + H[p + p * ldh];
            R t_w = H[(p - 1) + (p - 1) * ldh] * H[p + p * ldh] - H[(p - 1) + p * ldh] * H[p + (p - 1) * ldh];
            if (stagnant_sweeps > 0 && stagnant_sweeps % 10 == 0) {
                const R e = keel::abs(H[p + (p - 1) * ldh]) + keel::abs(H[(p - 1) + (p - 2) * ldh]);
                const R d1 = H[p + p * ldh] + R(0.75) * e;
                s_w = R(2) * d1;
                t_w = d1 * d1 - R(0.4375) * e * e;
            }
            s_sh[0] = s_w;
            t_sh[0] = t_w;
        }

        // --- Tightly-Coupled Multi-Shift Bulge Chase (*laqr5) across 64x64 L1 slabs ---
        usize pos[8]{};
        bool started[8]{};
        bool all_started = false;

        usize cur = l;
        while (cur < p) {
            const usize win_end = linalg_detail::linalg_min(p, cur + kSlabSz - 1);
            const usize bdim = win_end - cur + 1;

            copy_rect(bdim, bdim, H + cur + cur * ldh, ldh, H_w.data(), bdim);
            for (usize j = 0; j < bdim; ++j) {
                for (usize i = 0; i < bdim; ++i) Q_w[i + j * bdim] = (i == j) ? R(1) : R(0);
            }

            for (;;) {
                if (cur == l && !all_started) {
                    usize b_next = 0;
                    while (b_next < m_bulges && started[b_next]) ++b_next;
                    if (b_next < m_bulges && (b_next == 0 || pos[b_next - 1] >= l + 3)) {
                        started[b_next] = true;
                        pos[b_next] = l;
                        if (b_next + 1 == m_bulges) all_started = true;
                    }
                }
                if (win_end < p) {
                    if (all_started && pos[0] > win_end - 3) break;
                } else {
                    if (all_started && pos[m_bulges - 1] >= p) break;
                }

                bool progressed = false;
                for (usize b = 0; b < m_bulges; ++b) {
                    if (!started[b] || pos[b] >= p) continue;
                    const usize gk = pos[b];
                    if (win_end < p && gk > win_end - 3) continue;
                    progressed = true;

                    const usize k = gk - cur;
                    const usize r = (gk <= p - 2) ? 3 : 2;
                    R x = R(0), y = R(0), w = R(0);
                    if (gk == l) {
                        const R h00 = H_w[0 + 0 * bdim], h01 = H_w[0 + 1 * bdim];
                        const R h10 = H_w[1 + 0 * bdim], h11 = H_w[1 + 1 * bdim];
                        const R h21 = H_w[2 + 1 * bdim];
                        x = h00 * (h00 - s_sh[b]) + t_sh[b] + h01 * h10;
                        y = h10 * (h00 + h11 - s_sh[b]);
                        w = h10 * h21;
                    } else {
                        x = H_w[k + (k - 1) * bdim];
                        y = H_w[(k + 1) + (k - 1) * bdim];
                        w = (r == 3) ? H_w[(k + 2) + (k - 1) * bdim] : R(0);
                    }

                    const R scl = keel::abs(x) + keel::abs(y) + (r == 3 ? keel::abs(w) : R(0));
                    if (scl > R(0)) {
                        const R xs = x / scl, ys = y / scl, ws = (r == 3) ? (w / scl) : R(0);
                        R alpha = keel::sqrt(xs * xs + ys * ys + ws * ws);
                        if (xs < R(0)) alpha = -alpha;
                        const R v0 = xs + alpha, v1 = ys, v2 = ws;
                        const R vn2 = v0 * v0 + v1 * v1 + v2 * v2;
                        if (vn2 > R(0)) {
                            const R tau = R(2) / vn2;
                            if (r == 3) {
                                if (gk > l) {
                                    const R t0 = tau * v0;
                                    const R d = v0 * H_w[k + (k - 1) * bdim] + v1 * H_w[(k + 1) + (k - 1) * bdim] +
                                                v2 * H_w[(k + 2) + (k - 1) * bdim];
                                    H_w[k + (k - 1) * bdim] -= d * t0;
                                    H_w[(k + 1) + (k - 1) * bdim] = R(0);
                                    H_w[(k + 2) + (k - 1) * bdim] = R(0);
                                    eig_detail::apply_h3_left(bdim - k, H_w.data() + k + k * bdim, bdim, tau, v0, v1,
                                                              v2);
                                } else {
                                    eig_detail::apply_h3_left(bdim, H_w.data() + k, bdim, tau, v0, v1, v2);
                                }
                                const usize m_r = linalg_detail::linalg_min(k + 4, bdim);
                                eig_detail::apply_h3_right(m_r, H_w.data() + k * bdim, H_w.data() + (k + 1) * bdim,
                                                           H_w.data() + (k + 2) * bdim, tau, v0, v1, v2);
                                eig_detail::apply_h3_right(bdim, Q_w.data() + k * bdim, Q_w.data() + (k + 1) * bdim,
                                                           Q_w.data() + (k + 2) * bdim, tau, v0, v1, v2);
                            } else {
                                const usize j0 = (gk > l) ? (k - 1) : k;
                                for (usize j = j0; j < bdim; ++j) {
                                    const R d = (v0 * H_w[k + j * bdim] + v1 * H_w[(k + 1) + j * bdim]) * tau;
                                    H_w[k + j * bdim] -= d * v0;
                                    H_w[(k + 1) + j * bdim] -= d * v1;
                                }
                                if (gk > l) H_w[(k + 1) + (k - 1) * bdim] = R(0);
                                const usize ie = linalg_detail::linalg_min(k + 3, bdim);
                                for (usize i = 0; i < ie; ++i) {
                                    const R d = (v0 * H_w[i + k * bdim] + v1 * H_w[i + (k + 1) * bdim]) * tau;
                                    H_w[i + k * bdim] -= d * v0;
                                    H_w[i + (k + 1) * bdim] -= d * v1;
                                }
                                for (usize i = 0; i < bdim; ++i) {
                                    const R d = (v0 * Q_w[i + k * bdim] + v1 * Q_w[i + (k + 1) * bdim]) * tau;
                                    Q_w[i + k * bdim] -= d * v0;
                                    Q_w[i + (k + 1) * bdim] -= d * v1;
                                }
                            }
                        }
                    }
                    ++pos[b];
                }
                if (!progressed) break;
            }

            copy_rect(bdim, bdim, H_w.data(), bdim, H + cur + cur * ldh, ldh);
            if (cur > col_top) {
                const usize m_up = cur - col_top;
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m_up, bdim, bdim, R(1),
                     H + col_top + cur * ldh, ldh, Q_w.data(), bdim, R(0), Wtmp.data(), m_up);
                copy_rect(m_up, bdim, Wtmp.data(), m_up, H + col_top + cur * ldh, ldh);
            }
            if (win_end + 1 < row_bot) {
                const usize n_r = row_bot - win_end - 1;
                gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, bdim, n_r, bdim, R(1), Q_w.data(), bdim,
                     H + cur + (win_end + 1) * ldh, ldh, R(0), Wtmp.data(), bdim);
                copy_rect(bdim, n_r, Wtmp.data(), bdim, H + cur + (win_end + 1) * ldh, ldh);
            }
            if (want_z && Z != nullptr) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, R(1), Z + cur * ldz, ldz,
                     Q_w.data(), bdim, R(0), Wtmp.data(), n);
                copy_rect(n, bdim, Wtmp.data(), n, Z + cur * ldz, ldz);
            }
            if (win_end == p) break;
            cur = pos[m_bulges - 1] - 1;
        }
    }

    for (usize j = ilo; j + 2 <= ihi; ++j) {
        for (usize i = j + 2; i <= ihi; ++i) H[i + j * ldh] = R(0);
    }
}

// ============================================================================
// 3. Complex Schur (*lahqr / *laqr0) & Complex Ordschur
// ============================================================================

template <typename C>
bool complex_schur_qr_sub(bool want_t, bool want_z, usize n, usize ilo, usize ihi, C* H, usize ldh, C* Z,
                          usize ldz) noexcept {
    using R = RealOf<C>;
    if (ihi <= ilo) return true;
    const R eps = Limits<R>::kEpsilon;
    const R smlnum = Limits<R>::kMinPositive * (as<R>(n) / eps);

    R hnorm = R(0);
    for (usize j = ilo; j <= ihi; ++j) {
        R cs = R(0);
        const usize ie = linalg_detail::linalg_min(ihi + 1, j + 2);
        for (usize i = ilo; i < ie; ++i) cs += eig_detail::cabs1(H[i + j * ldh]);
        if (cs > hnorm) hnorm = cs;
    }
    if (hnorm == R(0)) hnorm = R(1);

    const usize col_top = want_t ? 0 : ilo;
    const usize row_bot = want_t ? n : (ihi + 1);

    isize p = as<isize>(ihi);
    isize iter = 0;
    const isize maxit = 60 * as<isize>(n + 1);

    while (p > as<isize>(ilo)) {
        isize l = p;
        while (l > as<isize>(ilo)) {
            R s = eig_detail::cabs1(H[as<usize>(l - 1) + as<usize>(l - 1) * ldh]) +
                  eig_detail::cabs1(H[as<usize>(l) + as<usize>(l) * ldh]);
            if (s == R(0)) s = hnorm;
            if (eig_detail::cabs1(H[as<usize>(l) + as<usize>(l - 1) * ldh]) <=
                linalg_detail::linalg_max(eps * s, smlnum)) {
                H[as<usize>(l) + as<usize>(l - 1) * ldh] = zero_val<C>();
                break;
            }
            --l;
        }
        if (l == p) {
            p -= 1;
            iter = 0;
            continue;
        }
        if (++iter > maxit) return false;

        const usize pm1 = as<usize>(p - 1);
        const usize up = as<usize>(p);
        const C c_blk = H[up + pm1 * ldh];
        C shift = eig_detail::wilkinson_shift_c(H[pm1 + pm1 * ldh], H[pm1 + up * ldh], c_blk, H[up + up * ldh]);
        if (iter % 20 == 0) {
            const usize prev = (p >= as<isize>(ilo) + 2) ? as<usize>(p - 2) : ilo;
            shift += C(eig_detail::cabs1(c_blk), eig_detail::cabs1(H[pm1 + prev * ldh]));
        }

        const usize ul = as<usize>(l);
        usize m_start = up - 1;
        while (m_start > ul) {
            const R h00s = eig_detail::cabs1(H[m_start + m_start * ldh] - shift);
            const R h10 = eig_detail::cabs1(H[(m_start + 1) + m_start * ldh]);
            const R sc = h00s + h10;
            if (sc > R(0)) {
                R tst = eig_detail::cabs1(H[(m_start - 1) + (m_start - 1) * ldh]) +
                        eig_detail::cabs1(H[m_start + m_start * ldh]) +
                        eig_detail::cabs1(H[(m_start + 1) + (m_start + 1) * ldh]);
                if (tst == R(0)) tst = hnorm;
                if (eig_detail::cabs1(H[m_start + (m_start - 1) * ldh]) * (h10 / sc) <= eps * tst) {
                    break;
                }
            }
            --m_start;
        }

        for (usize k = m_start; k < up; ++k) {
            const C f = (k == m_start) ? (H[k + k * ldh] - shift) : H[k + (k - 1) * ldh];
            const C g = (k == m_start) ? H[(k + 1) + k * ldh] : H[(k + 1) + (k - 1) * ldh];
            R c = R(1);
            C s = zero_val<C>();
            if (!eig_detail::make_givens_c(f, g, c, s)) continue;
            const C s_conj = keel::conj(s);

            const usize c0 = (k > m_start) ? (k - 1) : m_start;
            eig_detail::apply_g2_left_c(row_bot - c0, H + k + c0 * ldh, ldh, c, s);
            if (k > m_start) {
                H[(k + 1) + (k - 1) * ldh] = zero_val<C>();
            } else if (m_start > ul) {
                H[k + (k - 1) * ldh] *= c;
            }
            const usize r1 = linalg_detail::linalg_min(k + 2, up);
            if (r1 >= col_top) {
                const usize clen = r1 - col_top + 1;
                C* hk_ptr = H + col_top + k * ldh;
                C* hk1_ptr = H + col_top + (k + 1) * ldh;
                if (clen >= 8) {
                    rot(clen, hk_ptr, hk1_ptr, c, s_conj);
                } else {
                    for (usize i = 0; i < clen; ++i) {
                        const C x = hk_ptr[i], y = hk1_ptr[i];
                        hk_ptr[i] = c * x + s_conj * y;
                        hk1_ptr[i] = -s * x + c * y;
                    }
                }
            }
            if (want_z && Z != nullptr) {
                rot(n, Z + k * ldz, Z + (k + 1) * ldz, c, s_conj);
            }
        }
    }
    return true;
}

template <typename C>
bool swap_adjacent_schur_c(C* T, C* U, usize n, usize j) noexcept {
    using R = RealOf<C>;
    const C d1 = T[j + j * n];
    const C d2 = T[(j + 1) + (j + 1) * n];
    const C t12 = T[j + (j + 1) * n];
    const C a = t12, b = d2 - d1;
    R c = R(1);
    C s = zero_val<C>();
    if (!eig_detail::make_givens_c(a, b, c, s)) return true;
    const C g00(c, R(0)), g01 = s, g10 = -keel::conj(s), g11(c, R(0));
    const C gh00 = keel::conj(g00), gh01 = keel::conj(g10), gh10 = keel::conj(g01), gh11 = keel::conj(g11);

    const R tnorm = linalg_detail::linalg_max(eig_detail::cabs1(d1),
                                              linalg_detail::linalg_max(eig_detail::cabs1(d2), eig_detail::cabs1(t12)));
    const R thresh = linalg_detail::linalg_max(R(20) * Limits<R>::kEpsilon * tnorm,
                                               Limits<R>::kMinPositive / Limits<R>::kEpsilon);
    const C r10 = (g10 * d1) * gh00 + (g10 * t12 + g11 * d2) * gh10;
    if (eig_detail::cabs1(r10) > thresh) return false;

    for (usize k = j; k < n; ++k) {
        const C r0 = T[j + k * n], r1 = T[(j + 1) + k * n];
        T[j + k * n] = g00 * r0 + g01 * r1;
        T[(j + 1) + k * n] = g10 * r0 + g11 * r1;
    }
    for (usize i = 0; i <= j + 1; ++i) {
        const C c0 = T[i + j * n], c1 = T[i + (j + 1) * n];
        T[i + j * n] = c0 * gh00 + c1 * gh10;
        T[i + (j + 1) * n] = c0 * gh01 + c1 * gh11;
    }
    T[(j + 1) + j * n] = zero_val<C>();
    if (U != nullptr) {
        for (usize i = 0; i < n; ++i) {
            const C c0 = U[i + j * n], c1 = U[i + (j + 1) * n];
            U[i + j * n] = c0 * gh00 + c1 * gh10;
            U[i + (j + 1) * n] = c0 * gh01 + c1 * gh11;
        }
    }
    return true;
}

template <typename C>
bool complex_schur_aed_impl(bool want_t, bool want_z, usize n, usize ilo, usize ihi, C* H, usize ldh, C* Z, usize ldz,
                            C* evals, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return true;
    const usize min_laqr = (n > 128) ? usize{75} : usize{128};
    if (ihi <= ilo) {
        if (evals != nullptr) {
            for (usize i = 0; i < n; ++i) evals[i] = H[i + i * ldh];
        }
        return true;
    }
    if (ihi - ilo + 1 <= min_laqr) {
        if (!complex_schur_qr_sub(want_t, want_z, n, ilo, ihi, H, ldh, Z, ldz)) return false;
        for (usize j = ilo; j + 1 <= ihi; ++j) {
            for (usize i = j + 1; i <= ihi; ++i) H[i + j * ldh] = zero_val<C>();
        }
        if (evals != nullptr) {
            for (usize i = 0; i < n; ++i) evals[i] = H[i + i * ldh];
        }
        return true;
    }

    const R eps = Limits<R>::kEpsilon;
    const R smlnum = Limits<R>::kMinPositive * (as<R>(n) / eps);
    ArenaTemp scratch = get_scratch(alloc);

    constexpr usize kMaxNw = 32;
    constexpr usize kSlabSz = 96;
    Array<C> Tw(kMaxNw * kMaxNw, zero_val<C>(), scratch.allocator());
    Array<C> Vw(kMaxNw * kMaxNw, zero_val<C>(), scratch.allocator());
    Array<C> H_w(kSlabSz * kSlabSz, zero_val<C>(), scratch.allocator());
    Array<C> Q_w(kSlabSz * kSlabSz, zero_val<C>(), scratch.allocator());
    Array<C> Wtmp(n * kSlabSz, zero_val<C>(), scratch.allocator());

    usize p = ihi;
    usize iter = 0;
    usize stagnant_sweeps = 0;
    const usize maxit = 40 * (ihi - ilo + 1);
    while (p > ilo) {
        if (p - ilo + 1 <= min_laqr || ++iter > maxit) {
            if (!complex_schur_qr_sub(want_t, want_z, n, ilo, p, H, ldh, Z, ldz)) return false;
            break;
        }
        while (p > ilo) {
            const R s = eig_detail::cabs1(H[(p - 1) + (p - 1) * ldh]) + eig_detail::cabs1(H[p + p * ldh]);
            if (eig_detail::cabs1(H[p + (p - 1) * ldh]) <= linalg_detail::linalg_max(eps * s, smlnum)) {
                H[p + (p - 1) * ldh] = zero_val<C>();
                --p;
                stagnant_sweeps = 0;
            } else {
                break;
            }
        }
        if (p <= ilo) break;

        usize l = p;
        while (l > ilo) {
            const R s = eig_detail::cabs1(H[(l - 1) + (l - 1) * ldh]) + eig_detail::cabs1(H[l + l * ldh]);
            if (eig_detail::cabs1(H[l + (l - 1) * ldh]) <= linalg_detail::linalg_max(eps * s, smlnum)) {
                H[l + (l - 1) * ldh] = zero_val<C>();
                break;
            }
            --l;
        }
        const usize act = p - l + 1;
        if (act <= min_laqr) {
            if (!complex_schur_qr_sub(want_t, want_z, n, l, p, H, ldh, Z, ldz)) return false;
            if (l <= ilo + 1) break;
            p = l - 1;
            stagnant_sweeps = 0;
            continue;
        }

        // --- Full Complex AED (*laqr2) on trailing window W of size nw ---
        usize nw = (act < 150) ? usize{14} : (act < 220) ? usize{24} : usize{32};
        if (nw >= act) nw = act - 1;
        const usize kwtop = p + 1 - nw; // strictly > l
        const C s_spike = H[kwtop + (kwtop - 1) * ldh];
        const R s_spike_abs = eig_detail::cabs1(s_spike);

        for (usize j = 0; j < nw; ++j) {
            for (usize i = 0; i < nw; ++i) {
                Vw[i + j * nw] = (i == j) ? one_val<C>() : zero_val<C>();
                Tw[i + j * nw] = H[(kwtop + i) + (kwtop + j) * ldh];
            }
        }
        if (!complex_schur_qr_sub(true, true, nw, 0, nw - 1, Tw.data(), nw, Vw.data(), nw)) return false;

        // Deflate + swap undeflatable 1x1 entries upward
        usize ilast = nw;
        usize ifst_sorted = 0;
        usize nd = 0;
        while (ilast > ifst_sorted) {
            const usize pos = ilast - 1;
            R foo = eig_detail::cabs1(Tw[pos + pos * nw]);
            if (foo == R(0)) foo = s_spike_abs;
            const R v_max = eig_detail::cabs1(Vw[0 + pos * nw]);
            if (s_spike_abs * v_max <= linalg_detail::linalg_max(smlnum, eps * foo)) {
                --ilast;
                ++nd;
            } else {
                usize cur_pos = pos;
                bool swapped_ok = true;
                while (cur_pos > ifst_sorted) {
                    if (!swap_adjacent_schur_c(Tw.data(), Vw.data(), nw, cur_pos - 1)) {
                        swapped_ok = false;
                        break;
                    }
                    --cur_pos;
                }
                if (!swapped_ok) break;
                ++ifst_sorted;
            }
        }

        const usize ns = nw - nd;
        C sh1[16]{}, sh2[16]{};
        usize m_bulges = 0;
        {
            const usize target_bulges = (act < 150) ? usize{6} : (act < 220) ? usize{12} : usize{16};
            m_bulges = linalg_detail::linalg_min(target_bulges, ns / 2);
            for (usize b = 0; b < m_bulges; ++b) {
                const usize i1 = ns - 1 - 2 * b;
                sh1[b] = Tw[(i1 - 1) + (i1 - 1) * nw];
                sh2[b] = Tw[i1 + i1 * nw];
            }
        }

        const usize col_top = want_t ? 0 : l;
        const usize row_bot = want_t ? n : (p + 1);

        if (nd > 0) {
            if (ns == 0) {
                for (usize i = 0; i < nw; ++i) H[(kwtop + i) + (kwtop - 1) * ldh] = zero_val<C>();
            } else if (ns == 1) {
                H[kwtop + (kwtop - 1) * ldh] = s_spike * keel::conj(Vw[0]);
                for (usize i = 1; i < nw; ++i) H[(kwtop + i) + (kwtop - 1) * ldh] = zero_val<C>();
            } else {
                const usize sub_sz = ns + 1;
                Array<C> M_hess(sub_sz * sub_sz, zero_val<C>(), scratch.allocator());
                Array<C> P_loc(sub_sz * sub_sz, zero_val<C>(), scratch.allocator());
                for (usize i = 0; i < ns; ++i) {
                    M_hess[(1 + i) + 0 * sub_sz] = s_spike * keel::conj(Vw[0 + i * nw]);
                }
                for (usize j = 0; j < ns; ++j) {
                    for (usize i = 0; i < ns; ++i) M_hess[(1 + i) + (1 + j) * sub_sz] = Tw[i + j * nw];
                }
                hess_reduce_impl(M_hess.data(), sub_sz, P_loc.data(), scratch.allocator());

                for (usize j = 0; j < ns; ++j) {
                    for (usize i = 0; i < ns; ++i) Tw[i + j * nw] = M_hess[(1 + i) + (1 + j) * sub_sz];
                }
                // Tw[0..ns-1, ns..nw-1] <- P_sub^H * Tw[0..ns-1, ns..nw-1]
                gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, ns, nd, ns, one_val<C>(),
                     P_loc.data() + 1 + sub_sz, sub_sz, Tw.data() + ns * nw, nw, zero_val<C>(), Wtmp.data(), ns);
                copy_rect(ns, nd, Wtmp.data(), ns, Tw.data() + ns * nw, nw);
                // Vw[:, 0..ns-1] <- Vw[:, 0..ns-1] * P_sub
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nw, ns, ns, one_val<C>(), Vw.data(), nw,
                     P_loc.data() + 1 + sub_sz, sub_sz, zero_val<C>(), Wtmp.data(), nw);
                copy_rect(nw, ns, Wtmp.data(), nw, Vw.data(), nw);
                H[kwtop + (kwtop - 1) * ldh] = M_hess[1];
                for (usize i = 1; i < nw; ++i) H[(kwtop + i) + (kwtop - 1) * ldh] = zero_val<C>();
            }

            copy_rect(nw, nw, Tw.data(), nw, H + kwtop + kwtop * ldh, ldh);
            if (kwtop > col_top) {
                const usize m_up = kwtop - col_top;
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m_up, nw, nw, one_val<C>(),
                     H + col_top + kwtop * ldh, ldh, Vw.data(), nw, zero_val<C>(), Wtmp.data(), m_up);
                copy_rect(m_up, nw, Wtmp.data(), m_up, H + col_top + kwtop * ldh, ldh);
            }
            if (p + 1 < row_bot) {
                const usize n_right = row_bot - (p + 1);
                gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, nw, n_right, nw, one_val<C>(), Vw.data(),
                     nw, H + kwtop + (p + 1) * ldh, ldh, zero_val<C>(), Wtmp.data(), nw);
                copy_rect(nw, n_right, Wtmp.data(), nw, H + kwtop + (p + 1) * ldh, ldh);
            }
            if (want_z && Z != nullptr) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, nw, nw, one_val<C>(), Z + kwtop * ldz,
                     ldz, Vw.data(), nw, zero_val<C>(), Wtmp.data(), n);
                copy_rect(n, nw, Wtmp.data(), n, Z + kwtop * ldz, ldz);
            }
            p -= nd;
            stagnant_sweeps = 0;
            if (usize{100} * nd >= usize{14} * nw || p <= ilo || (p - l + 1) <= min_laqr) continue;
        } else {
            ++stagnant_sweeps;
        }

        const usize act_now = p - l + 1;
        while (m_bulges > 1 && 3 * m_bulges + 4 > act_now) --m_bulges;
        if (m_bulges == 0 || (stagnant_sweeps > 0 && stagnant_sweeps % 10 == 0)) {
            m_bulges = 1;
            const usize pm1 = p - 1;
            if (stagnant_sweeps > 0 && stagnant_sweeps % 10 == 0) {
                const R mag = eig_detail::cabs1(H[p + pm1 * ldh]) +
                              ((p >= l + 2) ? eig_detail::cabs1(H[pm1 + (p - 2) * ldh]) : R(0));
                sh1[0] = H[p + p * ldh] + C(R(0.75) * mag, R(0));
                sh2[0] = H[p + p * ldh] + C(R(-0.4375) * mag, R(0));
            } else {
                const C a = H[pm1 + pm1 * ldh], b = H[pm1 + p * ldh], c_blk = H[p + pm1 * ldh], d = H[p + p * ldh];
                sh2[0] = eig_detail::wilkinson_shift_c(a, b, c_blk, d);
                sh1[0] = (a + d) - sh2[0];
            }
        }

        // --- Tightly-Coupled Double-Shift 3x3 Complex Bulge Chase (*laqr5) in 96x96 L1/L2 slabs ---
        usize pos[16]{};
        bool started[16]{};
        bool all_started = false;

        usize cur = l;
        while (cur < p) {
            const usize win_end = linalg_detail::linalg_min(p, cur + kSlabSz - 1);
            const usize bdim = win_end - cur + 1;

            copy_rect(bdim, bdim, H + cur + cur * ldh, ldh, H_w.data(), bdim);
            for (usize j = 0; j < bdim; ++j) {
                for (usize i = 0; i < bdim; ++i) Q_w[i + j * bdim] = (i == j) ? one_val<C>() : zero_val<C>();
            }

            eig_detail::zlaqr5_slab_chase(bdim, cur, win_end, l, p, m_bulges, sh1, sh2, pos, started, all_started,
                                          H_w.data(), Q_w.data());

            copy_rect(bdim, bdim, H_w.data(), bdim, H + cur + cur * ldh, ldh);
            if (cur > col_top) {
                const usize m_up = cur - col_top;
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m_up, bdim, bdim, one_val<C>(),
                     H + col_top + cur * ldh, ldh, Q_w.data(), bdim, zero_val<C>(), Wtmp.data(), m_up);
                copy_rect(m_up, bdim, Wtmp.data(), m_up, H + col_top + cur * ldh, ldh);
            }
            if (win_end + 1 < row_bot) {
                const usize n_r = row_bot - win_end - 1;
                gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, bdim, n_r, bdim, one_val<C>(), Q_w.data(),
                     bdim, H + cur + (win_end + 1) * ldh, ldh, zero_val<C>(), Wtmp.data(), bdim);
                copy_rect(bdim, n_r, Wtmp.data(), bdim, H + cur + (win_end + 1) * ldh, ldh);
            }
            if (want_z && Z != nullptr) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, one_val<C>(), Z + cur * ldz,
                     ldz, Q_w.data(), bdim, zero_val<C>(), Wtmp.data(), n);
                copy_rect(n, bdim, Wtmp.data(), n, Z + cur * ldz, ldz);
            }
            if (win_end == p) break;
            cur = pos[m_bulges - 1] - 1;
        }
    }

    for (usize j = ilo; j + 1 <= ihi; ++j) {
        for (usize i = j + 1; i <= ihi; ++i) H[i + j * ldh] = zero_val<C>();
    }
    if (evals != nullptr) {
        for (usize i = 0; i < n; ++i) evals[i] = H[i + i * ldh];
    }
    return true;
}

template <typename C>
void ordschur_complex_impl(C* U, C* T, usize n, const u8* select, Allocator* alloc) noexcept {
    if (n <= 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> sel(n, u8{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) sel[i] = (select[i] != 0) ? u8{1} : u8{0};
    for (usize i = 0; i < n; ++i) {
        for (isize j = as<isize>(n) - 2; j >= as<isize>(i); --j) {
            const usize uj = as<usize>(j);
            if (sel[uj + 1] != 0 && sel[uj] == 0) {
                swap_adjacent_schur_c(T, U, n, uj);
                keel::swap(sel[uj], sel[uj + 1]);
            }
        }
    }
}

// ============================================================================
// 4. Blocked Schur Eigenvectors (*trevc3) & Full General Eigensolver (*geev)
// ============================================================================

template <typename C>
void schur_eigenvectors_c_impl(const C* U, const C* T, usize n, C* VL, C* VR, C* evals, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;

    R t_max = R(0);
    for (usize i = 0; i < n * n; ++i) t_max = linalg_detail::linalg_max(t_max, keel::abs(T[i]));
    const R eps = Limits<R>::kEpsilon;
    const R back_tol = R(64) * as<R>(n) * eps * linalg_detail::linalg_max(R(1), t_max);
    const R smin = linalg_detail::linalg_max(eps * linalg_detail::linalg_max(R(1), t_max),
                                             Limits<R>::kMinPositive * (as<R>(n) / eps));

    if (evals != nullptr) {
        for (usize k = 0; k < n; ++k) evals[k] = T[k + k * n];
    }

    ArenaTemp scratch = get_scratch(alloc);
    if (VR != nullptr) {
        Array<C> Y(n * n, zero_val<C>(), scratch.allocator());
        for (usize k = 0; k < n; ++k) {
            const C lam = T[k + k * n];
            Y[k + k * n] = one_val<C>();
            R max_y = R(1);
            for (isize i = as<isize>(k) - 1; i >= 0; --i) {
                const usize ui = as<usize>(i);
                C sum = zero_val<C>();
                for (usize j = ui + 1; j <= k; ++j) sum += T[ui + j * n] * Y[j + k * n];
                C denom = T[ui + ui * n] - lam;
                if (keel::abs(denom) <= back_tol && keel::abs(sum) <= back_tol * max_y) {
                    Y[ui + k * n] = zero_val<C>();
                } else {
                    if (keel::abs(denom) < smin) denom = C(smin, R(0));
                    Y[ui + k * n] = -sum / denom;
                    max_y = linalg_detail::linalg_max(max_y, keel::abs(Y[ui + k * n]));
                }
            }
        }
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), U, n, Y.data(), n,
             zero_val<C>(), VR, n);
        for (usize k = 0; k < n; ++k) {
            const R nrm = nrm2(n, VR + k * n);
            if (nrm > R(0)) scal(n, R(1) / nrm, VR + k * n);
        }
    }

    if (VL != nullptr) {
        // Left eigenvector v^H A = lam v^H  <=>  T^H y = conj(lam) y,  v = U * y
        Array<C> Y(n * n, zero_val<C>(), scratch.allocator());
        for (usize k = 0; k < n; ++k) {
            const C lam_c = keel::conj(T[k + k * n]);
            Y[k + k * n] = one_val<C>();
            R max_y = R(1);
            for (usize i = k + 1; i < n; ++i) {
                C sum = zero_val<C>();
                for (usize j = k; j < i; ++j) sum += keel::conj(T[j + i * n]) * Y[j + k * n];
                C denom = keel::conj(T[i + i * n]) - lam_c;
                if (keel::abs(denom) <= back_tol && keel::abs(sum) <= back_tol * max_y) {
                    Y[i + k * n] = zero_val<C>();
                } else {
                    if (keel::abs(denom) < smin) denom = C(smin, R(0));
                    Y[i + k * n] = -sum / denom;
                    max_y = linalg_detail::linalg_max(max_y, keel::abs(Y[i + k * n]));
                }
            }
        }
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), U, n, Y.data(), n,
             zero_val<C>(), VL, n);
        for (usize k = 0; k < n; ++k) {
            const R nrm = nrm2(n, VL + k * n);
            if (nrm > R(0)) scal(n, R(1) / nrm, VL + k * n);
        }
    }
}

template <typename R>
void schur_eigenvectors_real_impl(const R* U, const R* T, usize n, Complex<R>* VL, Complex<R>* VR,
                                  Complex<R>* evals, Allocator* alloc) noexcept {
    if (n == 0) return;

    // Fill eigenvalues from 1x1 and standardized 2x2 blocks of real Schur T
    usize k = 0;
    while (k < n) {
        if (k + 1 < n && T[(k + 1) + k * n] != R(0)) {
            const R a = T[k + k * n], b = T[k + (k + 1) * n], c = T[(k + 1) + k * n], d = T[(k + 1) + (k + 1) * n];
            const R wr = R(0.5) * (a + d);
            const R wi = keel::sqrt(keel::abs(b * c));
            if (evals != nullptr) {
                evals[k] = Complex<R>(wr, wi);
                evals[k + 1] = Complex<R>(wr, -wi);
            }
            k += 2;
        } else {
            if (evals != nullptr) evals[k] = Complex<R>(T[k + k * n], R(0));
            k += 1;
        }
    }
    if (VL == nullptr && VR == nullptr) return;

    R t_max = R(0);
    for (usize i = 0; i < n * n; ++i) t_max = linalg_detail::linalg_max(t_max, keel::abs(T[i]));
    const R eps = Limits<R>::kEpsilon;
    const R smin = linalg_detail::linalg_max(eps * linalg_detail::linalg_max(R(1), t_max),
                                             Limits<R>::kMinPositive * (as<R>(n) / eps));

    ArenaTemp scratch = get_scratch(alloc);

    if (VR != nullptr) {
        Array<R> Y(n * n, R(0), scratch.allocator());
        usize ki = 0;
        while (ki < n) {
            const bool pair = (ki + 1 < n && T[(ki + 1) + ki * n] != R(0));
            if (!pair) {
                const R lam = T[ki + ki * n];
                Y[ki + ki * n] = R(1);
                isize bi = as<isize>(ki) - 1;
                while (bi >= 0) {
                    const usize ui = as<usize>(bi);
                    const bool blk2 = (bi >= 1 && T[ui + (ui - 1) * n] != R(0));
                    if (!blk2) {
                        R rhs = R(0);
                        for (usize j = ui + 1; j <= ki; ++j) rhs -= T[ui + j * n] * Y[j + ki * n];
                        R denom = T[ui + ui * n] - lam;
                        if (keel::abs(denom) < smin) denom = (denom >= R(0)) ? smin : -smin;
                        Y[ui + ki * n] = rhs / denom;
                        bi -= 1;
                    } else {
                        const usize r0 = ui - 1;
                        R rhs[2]{R(0), R(0)};
                        for (usize j = ui + 1; j <= ki; ++j) {
                            rhs[0] -= T[r0 + j * n] * Y[j + ki * n];
                            rhs[1] -= T[ui + j * n] * Y[j + ki * n];
                        }
                        R M2[4] = {T[r0 + r0 * n] - lam, T[ui + r0 * n], T[r0 + ui * n], T[ui + ui * n] - lam};
                        R scl = R(1);
                        eig_detail::solve_small_ge_cp<R, 2>(2, M2, rhs, scl);
                        Y[r0 + ki * n] = rhs[0];
                        Y[ui + ki * n] = rhs[1];
                        bi -= 2;
                    }
                }
                ki += 1;
            } else {
                // Complex conjugate eigenpair (wr + i*wi) in columns (ki, ki+1): real part Y[:, ki], imag part Y[:, ki+1]
                const R wr = R(0.5) * (T[ki + ki * n] + T[(ki + 1) + (ki + 1) * n]);
                const R b = T[ki + (ki + 1) * n];
                const R c = T[(ki + 1) + ki * n];
                const R wi = keel::sqrt(keel::abs(b * c));
                // (a - (wr + i wi)) x0 + b x1 = 0 => (a - wr) - i wi = -c? Choose x0 = 1 (real), x1 = (wr - a + i*wi)/b!
                // Actually if |b| >= |c|, x0 = b, x1 = wr - a + i*wi; else x1 = c, x0 = wr - d + i*wi:
                if (keel::abs(b) >= keel::abs(c)) {
                    Y[ki + ki * n] = b;
                    Y[ki + (ki + 1) * n] = R(0);
                    Y[(ki + 1) + ki * n] = wr - T[ki + ki * n];
                    Y[(ki + 1) + (ki + 1) * n] = wi;
                } else {
                    Y[ki + ki * n] = wr - T[(ki + 1) + (ki + 1) * n];
                    Y[ki + (ki + 1) * n] = wi;
                    Y[(ki + 1) + ki * n] = c;
                    Y[(ki + 1) + (ki + 1) * n] = R(0);
                }
                isize bi = as<isize>(ki) - 1;
                while (bi >= 0) {
                    const usize ui = as<usize>(bi);
                    const bool blk2 = (bi >= 1 && T[ui + (ui - 1) * n] != R(0));
                    if (!blk2) {
                        R rhs_r = R(0), rhs_i = R(0);
                        for (usize j = ui + 1; j <= ki + 1; ++j) {
                            rhs_r -= T[ui + j * n] * Y[j + ki * n];
                            rhs_i -= T[ui + j * n] * Y[j + (ki + 1) * n];
                        }
                        const Complex<R> val = Complex<R>(rhs_r, rhs_i) / Complex<R>(T[ui + ui * n] - wr, -wi);
                        Y[ui + ki * n] = val.real();
                        Y[ui + (ki + 1) * n] = val.imag();
                        bi -= 1;
                    } else {
                        const usize r0 = ui - 1;
                        R rhs[4]{}; // [re0, re1, im0, im1]
                        for (usize j = ui + 1; j <= ki + 1; ++j) {
                            rhs[0] -= T[r0 + j * n] * Y[j + ki * n];
                            rhs[1] -= T[ui + j * n] * Y[j + ki * n];
                            rhs[2] -= T[r0 + j * n] * Y[j + (ki + 1) * n];
                            rhs[3] -= T[ui + j * n] * Y[j + (ki + 1) * n];
                        }
                        // (T_blk - wr*I) yr + wi*yi = rhs_r,  -wi*yr + (T_blk - wr*I) yi = rhs_i
                        const R a00 = T[r0 + r0 * n] - wr, a01 = T[r0 + ui * n], a10 = T[ui + r0 * n],
                                a11 = T[ui + ui * n] - wr;
                        R M4[16] = {
                            a00, a10, -wi, R(0), a01, a11, R(0), -wi, wi, R(0), a00, a10, R(0), wi, a01, a11,
                        };
                        R scl = R(1);
                        eig_detail::solve_small_ge_cp<R, 4>(4, M4, rhs, scl);
                        Y[r0 + ki * n] = rhs[0];
                        Y[ui + ki * n] = rhs[1];
                        Y[r0 + (ki + 1) * n] = rhs[2];
                        Y[ui + (ki + 1) * n] = rhs[3];
                        bi -= 2;
                    }
                }
                ki += 2;
            }
        }

        Array<R> W(n * n, R(0), scratch.allocator());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, R(1), U, n, Y.data(), n, R(0), W.data(), n);
        ki = 0;
        while (ki < n) {
            if (ki + 1 < n && T[(ki + 1) + ki * n] != R(0)) {
                for (usize i = 0; i < n; ++i) {
                    const Complex<R> v(W[i + ki * n], W[i + (ki + 1) * n]);
                    VR[i + ki * n] = v;
                    VR[i + (ki + 1) * n] = keel::conj(v);
                }
                const R nrm = nrm2(n, VR + ki * n);
                if (nrm > R(0)) {
                    scal(n, R(1) / nrm, VR + ki * n);
                    scal(n, R(1) / nrm, VR + (ki + 1) * n);
                }
                ki += 2;
            } else {
                for (usize i = 0; i < n; ++i) VR[i + ki * n] = Complex<R>(W[i + ki * n], R(0));
                const R nrm = nrm2(n, VR + ki * n);
                if (nrm > R(0)) scal(n, R(1) / nrm, VR + ki * n);
                ki += 1;
            }
        }
    }

    if (VL != nullptr) {
        // Solve T^T * y = lam * y from top-left to bottom-right
        Array<R> Y(n * n, R(0), scratch.allocator());
        usize ki = 0;
        while (ki < n) {
            const bool pair = (ki + 1 < n && T[(ki + 1) + ki * n] != R(0));
            if (!pair) {
                const R lam = T[ki + ki * n];
                Y[ki + ki * n] = R(1);
                usize bi = ki + 1;
                while (bi < n) {
                    const bool blk2 = (bi + 1 < n && T[(bi + 1) + bi * n] != R(0));
                    if (!blk2) {
                        R rhs = R(0);
                        for (usize j = ki; j < bi; ++j) rhs -= T[j + bi * n] * Y[j + ki * n];
                        R denom = T[bi + bi * n] - lam;
                        if (keel::abs(denom) < smin) denom = (denom >= R(0)) ? smin : -smin;
                        Y[bi + ki * n] = rhs / denom;
                        bi += 1;
                    } else {
                        R rhs[2]{R(0), R(0)};
                        for (usize j = ki; j < bi; ++j) {
                            rhs[0] -= T[j + bi * n] * Y[j + ki * n];
                            rhs[1] -= T[j + (bi + 1) * n] * Y[j + ki * n];
                        }
                        R M2[4] = {T[bi + bi * n] - lam, T[bi + (bi + 1) * n], T[(bi + 1) + bi * n],
                                   T[(bi + 1) + (bi + 1) * n] - lam};
                        R scl = R(1);
                        eig_detail::solve_small_ge_cp<R, 2>(2, M2, rhs, scl);
                        Y[bi + ki * n] = rhs[0];
                        Y[(bi + 1) + ki * n] = rhs[1];
                        bi += 2;
                    }
                }
                ki += 1;
            } else {
                const R wr = R(0.5) * (T[ki + ki * n] + T[(ki + 1) + (ki + 1) * n]);
                const R b = T[ki + (ki + 1) * n], c = T[(ki + 1) + ki * n];
                const R wi = keel::sqrt(keel::abs(b * c));
                // (T2^T - (wr - i*wi) I) [y0; y1] = 0 => (a - wr + i wi) y0 + c y1 = 0
                if (keel::abs(c) >= keel::abs(b)) {
                    Y[ki + ki * n] = c;
                    Y[ki + (ki + 1) * n] = R(0);
                    Y[(ki + 1) + ki * n] = wr - T[ki + ki * n];
                    Y[(ki + 1) + (ki + 1) * n] = -wi;
                } else {
                    Y[ki + ki * n] = wr - T[(ki + 1) + (ki + 1) * n];
                    Y[ki + (ki + 1) * n] = -wi;
                    Y[(ki + 1) + ki * n] = b;
                    Y[(ki + 1) + (ki + 1) * n] = R(0);
                }
                usize bi = ki + 2;
                while (bi < n) {
                    const bool blk2 = (bi + 1 < n && T[(bi + 1) + bi * n] != R(0));
                    if (!blk2) {
                        R rhs_r = R(0), rhs_i = R(0);
                        for (usize j = ki; j < bi; ++j) {
                            rhs_r -= T[j + bi * n] * Y[j + ki * n];
                            rhs_i -= T[j + bi * n] * Y[j + (ki + 1) * n];
                        }
                        const Complex<R> val = Complex<R>(rhs_r, rhs_i) / Complex<R>(T[bi + bi * n] - wr, wi);
                        Y[bi + ki * n] = val.real();
                        Y[bi + (ki + 1) * n] = val.imag();
                        bi += 1;
                    } else {
                        R rhs[4]{};
                        for (usize j = ki; j < bi; ++j) {
                            rhs[0] -= T[j + bi * n] * Y[j + ki * n];
                            rhs[1] -= T[j + (bi + 1) * n] * Y[j + ki * n];
                            rhs[2] -= T[j + bi * n] * Y[j + (ki + 1) * n];
                            rhs[3] -= T[j + (bi + 1) * n] * Y[j + (ki + 1) * n];
                        }
                        const R a00 = T[bi + bi * n] - wr, a01 = T[(bi + 1) + bi * n], a10 = T[bi + (bi + 1) * n],
                                a11 = T[(bi + 1) + (bi + 1) * n] - wr;
                        R M4[16] = {
                            a00, a10, wi, R(0), a01, a11, R(0), wi, -wi, R(0), a00, a10, R(0), -wi, a01, a11,
                        };
                        R scl = R(1);
                        eig_detail::solve_small_ge_cp<R, 4>(4, M4, rhs, scl);
                        Y[bi + ki * n] = rhs[0];
                        Y[(bi + 1) + ki * n] = rhs[1];
                        Y[bi + (ki + 1) * n] = rhs[2];
                        Y[(bi + 1) + (ki + 1) * n] = rhs[3];
                        bi += 2;
                    }
                }
                ki += 2;
            }
        }
        Array<R> W(n * n, R(0), scratch.allocator());
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, R(1), U, n, Y.data(), n, R(0), W.data(), n);
        ki = 0;
        while (ki < n) {
            if (ki + 1 < n && T[(ki + 1) + ki * n] != R(0)) {
                for (usize i = 0; i < n; ++i) {
                    const Complex<R> v(W[i + ki * n], W[i + (ki + 1) * n]);
                    VL[i + ki * n] = v;
                    VL[i + (ki + 1) * n] = keel::conj(v);
                }
                const R nrm = nrm2(n, VL + ki * n);
                if (nrm > R(0)) {
                    scal(n, R(1) / nrm, VL + ki * n);
                    scal(n, R(1) / nrm, VL + (ki + 1) * n);
                }
                ki += 2;
            } else {
                for (usize i = 0; i < n; ++i) VL[i + ki * n] = Complex<R>(W[i + ki * n], R(0));
                const R nrm = nrm2(n, VL + ki * n);
                if (nrm > R(0)) scal(n, R(1) / nrm, VL + ki * n);
                ki += 1;
            }
        }
    }
}

template <typename R>
void extract_real_schur_evals(usize n, const R* T, usize ldt, Complex<R>* evals) noexcept {
    usize i = 0;
    while (i < n) {
        if (i + 1 < n && T[(i + 1) + i * ldt] != R(0)) {
            const R wr = R(0.5) * (T[i + i * ldt] + T[(i + 1) + (i + 1) * ldt]);
            const R wi = keel::sqrt(keel::abs(T[i + (i + 1) * ldt] * T[(i + 1) + i * ldt]));
            evals[i] = Complex<R>(wr, wi);
            evals[i + 1] = Complex<R>(wr, -wi);
            i += 2;
        } else {
            evals[i] = Complex<R>(T[i + i * ldt], R(0));
            i += 1;
        }
    }
}

template <typename T>
void backbalance_eigvecs(usize n, usize low, usize high, const RealOf<T>* scale, const usize* perm, T* V) noexcept {
    using R = RealOf<T>;
    if (V == nullptr || n == 0) return;
    if (high > low) {
        for (usize j = 0; j < n; ++j) {
            for (usize i = low; i <= high; ++i) V[i + j * n] *= scale[i];
        }
    }
    // Undo permutations applied during balancing:
    // high -> low down-isolation then 0 .. low-1 up-isolation
    for (isize ii = as<isize>(low) - 1; ii >= 0; --ii) {
        const usize i = as<usize>(ii);
        const usize k = perm[i];
        if (k != i) swap(n, V + i, as<isize>(n), V + k, as<isize>(n));
    }
    for (usize i = high + 1; i < n; ++i) {
        const usize k = perm[i];
        if (k != i) swap(n, V + i, as<isize>(n), V + k, as<isize>(n));
    }
    for (usize j = 0; j < n; ++j) {
        const R nrm = nrm2(n, V + j * n);
        if (nrm > R(0)) scal(n, R(1) / nrm, V + j * n);
    }
}

template <typename R>
bool eig_general_real_impl(const R* A, usize n, Complex<R>* evals, Complex<R>* VL, Complex<R>* VR,
                           Allocator* alloc) noexcept {
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);
    Array<R> B(n * n, R(0), scratch.allocator());
    copy_rect(n, n, A, n, B.data(), n);

    Array<R> scale(n, R(1), scratch.allocator());
    Array<usize> perm(n, usize{0}, scratch.allocator());
    usize low = 0, high = n - 1;
    balance_matrix(B.data(), n, true, scale.data(), perm.data(), &low, &high);

    Array<R> tau(n > 1 ? n - 1 : 1, R(0), scratch.allocator());
    hess_factor_impl(n, low, high, B.data(), n, tau.data(), scratch.allocator());

    const bool want_vec = (VL != nullptr || VR != nullptr);
    Array<R> U(want_vec ? n * n : 1, R(0), scratch.allocator());
    if (want_vec) {
        copy_rect(n, n, B.data(), n, U.data(), n);
        hess_generate_impl(n, low, high, U.data(), n, tau.data(), scratch.allocator());
    }
    for (usize j = 0; j + 2 < n; ++j) {
        for (usize i = j + 2; i < n; ++i) B[i + j * n] = R(0);
    }

    laqr0_real_impl(want_vec, want_vec, n, low, high, B.data(), n, want_vec ? U.data() : static_cast<R*>(nullptr), n,
                    scratch.allocator());
    extract_real_schur_evals(n, B.data(), n, evals);

    if (want_vec) {
        schur_eigenvectors_real_impl(U.data(), B.data(), n, VL, VR, evals, scratch.allocator());
        // Note backbalance for VL uses 1 / scale[i] (left vecs scale inversely)!
        if (VR != nullptr) backbalance_eigvecs(n, low, high, scale.data(), perm.data(), VR);
        if (VL != nullptr) {
            Array<R> inv_scale(n, R(1), scratch.allocator());
            for (usize i = 0; i < n; ++i) inv_scale[i] = R(1) / scale[i];
            backbalance_eigvecs(n, low, high, inv_scale.data(), perm.data(), VL);
        }
    }
    return true;
}

template <typename C>
bool eig_general_complex_impl(const C* A, usize n, C* evals, C* VL, C* VR, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);
    Array<C> B(n * n, zero_val<C>(), scratch.allocator());
    copy_rect(n, n, A, n, B.data(), n);

    Array<R> scale(n, R(1), scratch.allocator());
    Array<usize> perm(n, usize{0}, scratch.allocator());
    usize low = 0, high = n - 1;
    balance_matrix(B.data(), n, true, scale.data(), perm.data(), &low, &high);

    Array<C> tau(n > 1 ? n - 1 : 1, zero_val<C>(), scratch.allocator());
    hess_factor_impl(n, low, high, B.data(), n, tau.data(), scratch.allocator());

    const bool want_vec = (VL != nullptr || VR != nullptr);
    Array<C> U(want_vec ? n * n : 1, zero_val<C>(), scratch.allocator());
    if (want_vec) {
        copy_rect(n, n, B.data(), n, U.data(), n);
        hess_generate_impl(n, low, high, U.data(), n, tau.data(), scratch.allocator());
    }
    for (usize j = 0; j + 2 < n; ++j) {
        for (usize i = j + 2; i < n; ++i) B[i + j * n] = zero_val<C>();
    }

    if (!complex_schur_aed_impl(want_vec, want_vec, n, low, high, B.data(), n,
                                want_vec ? U.data() : static_cast<C*>(nullptr), n, evals, scratch.allocator())) {
        return false;
    }

    if (want_vec) {
        schur_eigenvectors_c_impl(U.data(), B.data(), n, VL, VR, evals, scratch.allocator());
        if (VR != nullptr) backbalance_eigvecs(n, low, high, scale.data(), perm.data(), VR);
        if (VL != nullptr) {
            Array<R> inv_scale(n, R(1), scratch.allocator());
            for (usize i = 0; i < n; ++i) inv_scale[i] = R(1) / scale[i];
            backbalance_eigvecs(n, low, high, inv_scale.data(), perm.data(), VL);
        }
    }
    return true;
}

template <typename R>
inline bool is_approx_conj(Complex<R> a, Complex<R> b, R tol) noexcept {
    return keel::abs(a.real() - b.real()) <= tol * (R(1) + keel::abs(a.real())) &&
           keel::abs(a.imag() + b.imag()) <= tol * (R(1) + keel::abs(a.imag()));
}

template <typename R>
void rsf2csf_impl(const R* UR, const R* TR, usize n, Complex<R>* UC, Complex<R>* TC) noexcept {
    using C = Complex<R>;
    if (n == 0) return;
    const R kPairTol = R(64) * Limits<R>::kEpsilon;

    for (usize i = 0; i < n * n; ++i) {
        TC[i] = C(TR[i], R(0));
        UC[i] = C(UR[i], R(0));
    }

    usize i = 0;
    while (i + 1 < n) {
        const C sub = TC[(i + 1) + i * n];
        if (keel::abs(sub) <= kPairTol * (R(1) + keel::abs(TC[i + i * n]))) {
            TC[(i + 1) + i * n] = zero_val<C>();
            ++i;
            continue;
        }
        const C a = TC[i + i * n], ap = TC[(i + 1) + (i + 1) * n];
        const C c = TC[i + (i + 1) * n], d = sub;
        const C disc = keel::sqrt((a - ap) * (a - ap) + R(4) * c * d);
        const C lam1 = R(0.5) * (a + ap + disc);

        C x0 = c, x1 = lam1 - a;
        if (keel::abs(x0) < keel::abs(x1) * R(1e-20)) {
            x0 = lam1 - ap;
            x1 = d;
        }
        const R nrm = keel::sqrt(keel::norm(x0) + keel::norm(x1));
        if (nrm == R(0)) {
            ++i;
            continue;
        }
        x0 /= nrm;
        x1 /= nrm;
        const C y0 = -keel::conj(x1), y1 = keel::conj(x0);

        for (usize r = 0; r < n; ++r) {
            const C t0 = TC[r + i * n], t1 = TC[r + (i + 1) * n];
            TC[r + i * n] = t0 * x0 + t1 * x1;
            TC[r + (i + 1) * n] = t0 * y0 + t1 * y1;
        }
        for (usize k = 0; k < n; ++k) {
            const C t0 = TC[i + k * n], t1 = TC[(i + 1) + k * n];
            TC[i + k * n] = keel::conj(x0) * t0 + keel::conj(x1) * t1;
            TC[(i + 1) + k * n] = keel::conj(y0) * t0 + keel::conj(y1) * t1;
        }
        for (usize r = 0; r < n; ++r) {
            const C u0 = UC[r + i * n], u1 = UC[r + (i + 1) * n];
            UC[r + i * n] = u0 * x0 + u1 * x1;
            UC[r + (i + 1) * n] = u0 * y0 + u1 * y1;
        }
        TC[(i + 1) + i * n] = zero_val<C>();
        i += 2;
    }
}

template <typename R>
bool cdf2rdf_impl(const Complex<R>* V, const Complex<R>* D, usize n, R* VR, R* DR) noexcept {
    using C = Complex<R>;
    const R kPairTol = R(1e-6);
    for (usize i = 0; i < n * n; ++i) {
        VR[i] = R(0);
        DR[i] = R(0);
    }

    usize i = 0;
    while (i < n) {
        const C lam = D[i + i * n];
        if (keel::abs(lam.imag()) <= kPairTol * (R(1) + keel::abs(lam.real()))) {
            DR[i + i * n] = lam.real();
            for (usize r = 0; r < n; ++r) VR[r + i * n] = V[r + i * n].real();
            ++i;
            continue;
        }
        if (i + 1 >= n) return false;
        const C lam2 = D[(i + 1) + (i + 1) * n];
        if (!is_approx_conj(lam, lam2, kPairTol)) return false;

        const R a = lam.real(), b = lam.imag(), bb = (b >= R(0)) ? b : -b;
        DR[i + i * n] = a;
        DR[i + (i + 1) * n] = bb;
        DR[(i + 1) + i * n] = -bb;
        DR[(i + 1) + (i + 1) * n] = a;
        for (usize r = 0; r < n; ++r) {
            const C v = V[r + i * n];
            VR[r + i * n] = v.real();
            VR[r + (i + 1) * n] = (b >= R(0)) ? v.imag() : -v.imag();
        }
        i += 2;
    }
    return true;
}

} // namespace

// ============================================================================
// Public API Instantiations
// ============================================================================

#define KEEL_LINALG_DEFINE_HESS_COMMON(T)                                                                              \
    void hess_factor(usize n, usize ilo, usize ihi, T* A, usize lda, T* tau, Allocator* alloc) noexcept {              \
        hess_factor_impl(n, ilo, ihi, A, lda, tau, alloc);                                                             \
    }                                                                                                                  \
    void hess_generate(usize n, usize ilo, usize ihi, T* A, usize lda, const T* tau, Allocator* alloc) noexcept {      \
        hess_generate_impl(n, ilo, ihi, A, lda, tau, alloc);                                                           \
    }                                                                                                                  \
    void hess_multiply(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize ilo, usize ihi, const T* A,     \
                       usize lda, const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {                          \
        hess_multiply_impl(side, trans, m, n, ilo, ihi, A, lda, tau, C, ldc, alloc);                                   \
    }                                                                                                                  \
    void hess_reduce(T* H, usize n, T* P, Allocator* alloc) noexcept { hess_reduce_impl(H, n, P, alloc); }

KEEL_LINALG_DEFINE_HESS_COMMON(f32)
KEEL_LINALG_DEFINE_HESS_COMMON(f64)
KEEL_LINALG_DEFINE_HESS_COMMON(c32)
KEEL_LINALG_DEFINE_HESS_COMMON(c64)

#undef KEEL_LINALG_DEFINE_HESS_COMMON

#define KEEL_LINALG_DEFINE_SCHUR_REAL(R, C)                                                                            \
    void schur_real(const R* A, usize n, R* U, R* T, Allocator* alloc) noexcept {                                      \
        if (n == 0) return;                                                                                            \
        copy_rect(n, n, A, n, T, n);                                                                                   \
        hess_reduce_impl(T, n, U, alloc);                                                                              \
        laqr0_real_impl(true, true, n, 0, n - 1, T, n, U, n, alloc);                                                   \
    }                                                                                                                  \
    bool schur_real(EigJob job, usize n, R* T, usize ldt, R* U, usize ldu, C* evals, Allocator* alloc) noexcept {      \
        if (n == 0) return true;                                                                                       \
        const bool want_z = (job == EigJob::Vec);                                                                      \
        ArenaTemp scratch = get_scratch(alloc);                                                                        \
        Array<R> tau(n > 1 ? n - 1 : 1, R(0), scratch.allocator());                                                    \
        hess_factor_impl(n, 0, n - 1, T, ldt, tau.data(), scratch.allocator());                                        \
        if (want_z) {                                                                                                  \
            copy_rect(n, n, T, ldt, U, ldu);                                                                           \
            hess_generate_impl(n, 0, n - 1, U, ldu, tau.data(), scratch.allocator());                                  \
        }                                                                                                              \
        for (usize j = 0; j + 2 < n; ++j) {                                                                            \
            for (usize i = j + 2; i < n; ++i) T[i + j * ldt] = R(0);                                                  \
        }                                                                                                              \
        laqr0_real_impl(true, want_z, n, 0, n - 1, T, ldt, want_z ? U : static_cast<R*>(nullptr), ldu,                 \
                        scratch.allocator());                                                                          \
        if (evals != nullptr) extract_real_schur_evals(n, T, ldt, evals);                                              \
        return true;                                                                                                   \
    }                                                                                                                  \
    void ordschur_real(R* U, R* T, usize n, const u8* select, Allocator* alloc) noexcept {                             \
        ordschur_real_impl(U, T, n, n, n, select, alloc);                                                              \
    }                                                                                                                  \
    void schur_eigenvectors_real(const R* U, const R* T, usize n, C* VL, C* VR, C* evals,                              \
                                 Allocator* alloc) noexcept {                                                          \
        schur_eigenvectors_real_impl(U, T, n, VL, VR, evals, alloc);                                                   \
    }                                                                                                                  \
    void rsf2csf(const R* UR, const R* TR, usize n, C* UC, C* TC) noexcept { rsf2csf_impl(UR, TR, n, UC, TC); }        \
    bool cdf2rdf(const C* V, const C* D, usize n, R* VR, R* DR) noexcept { return cdf2rdf_impl(V, D, n, VR, DR); }     \
    bool eig_general(const R* A, usize n, C* evals, C* VL, C* VR, Allocator* alloc) noexcept {                         \
        return eig_general_real_impl(A, n, evals, VL, VR, alloc);                                                      \
    }

KEEL_LINALG_DEFINE_SCHUR_REAL(f32, c32)
KEEL_LINALG_DEFINE_SCHUR_REAL(f64, c64)

#undef KEEL_LINALG_DEFINE_SCHUR_REAL

#define KEEL_LINALG_DEFINE_SCHUR_COMPLEX(C)                                                                            \
    bool schur_complex(const C* A, usize n, C* U, C* T, Allocator* alloc) noexcept {                                   \
        if (n == 0) return true;                                                                                       \
        copy_rect(n, n, A, n, T, n);                                                                                   \
        hess_reduce_impl(T, n, U, alloc);                                                                              \
        return complex_schur_aed_impl(true, true, n, 0, n - 1, T, n, U, n, static_cast<C*>(nullptr), alloc);           \
    }                                                                                                                  \
    bool schur_complex(EigJob job, usize n, C* T, usize ldt, C* U, usize ldu, C* evals, Allocator* alloc) noexcept {   \
        if (n == 0) return true;                                                                                       \
        const bool want_z = (job == EigJob::Vec);                                                                      \
        ArenaTemp scratch = get_scratch(alloc);                                                                        \
        Array<C> tau(n > 1 ? n - 1 : 1, zero_val<C>(), scratch.allocator());                                           \
        hess_factor_impl(n, 0, n - 1, T, ldt, tau.data(), scratch.allocator());                                        \
        if (want_z) {                                                                                                  \
            copy_rect(n, n, T, ldt, U, ldu);                                                                           \
            hess_generate_impl(n, 0, n - 1, U, ldu, tau.data(), scratch.allocator());                                  \
        }                                                                                                              \
        for (usize j = 0; j + 2 < n; ++j) {                                                                            \
            for (usize i = j + 2; i < n; ++i) T[i + j * ldt] = zero_val<C>();                                          \
        }                                                                                                              \
        return complex_schur_aed_impl(true, want_z, n, 0, n - 1, T, ldt, want_z ? U : static_cast<C*>(nullptr), ldu,   \
                                      evals, scratch.allocator());                                                     \
    }                                                                                                                  \
    void ordschur_complex(C* U, C* T, usize n, const u8* select, Allocator* alloc) noexcept {                          \
        ordschur_complex_impl(U, T, n, select, alloc);                                                                 \
    }                                                                                                                  \
    void schur_eigenvectors(const C* U, const C* T, usize n, C* V, C* evals, Allocator* alloc) noexcept {              \
        schur_eigenvectors_c_impl(U, T, n, static_cast<C*>(nullptr), V, evals, alloc);                                 \
    }                                                                                                                  \
    void schur_eigenvectors(const C* U, const C* T, usize n, C* VL, C* VR, C* evals, Allocator* alloc) noexcept {      \
        schur_eigenvectors_c_impl(U, T, n, VL, VR, evals, alloc);                                                      \
    }                                                                                                                  \
    bool eig_general(const C* A, usize n, C* evals, C* VL, C* VR, Allocator* alloc) noexcept {                         \
        return eig_general_complex_impl(A, n, evals, VL, VR, alloc);                                                   \
    }

KEEL_LINALG_DEFINE_SCHUR_COMPLEX(c32)
KEEL_LINALG_DEFINE_SCHUR_COMPLEX(c64)

#undef KEEL_LINALG_DEFINE_SCHUR_COMPLEX

} // namespace keel::linalg
