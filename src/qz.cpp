#include "eigen_internal.h"

namespace keel::linalg {

namespace {

using eig_detail::abs_mod;
using eig_detail::conj_val;
using eig_detail::copy_rect;
using eig_detail::is_zero_val;
using eig_detail::kIsComplex;
using eig_detail::one_val;
using eig_detail::real_part;
using eig_detail::solve_small_ge_cp;
using eig_detail::zero_val;

// ============================================================================
// 1. Complex QZ (*gges / *hgeqz / *tgexc / *tgevc) across c32 / c64
// ============================================================================

template <typename C>
void make_givens_left_c(C x, C y, RealOf<C>& c, C& s) noexcept {
    using R = RealOf<C>;
    const R ny = keel::abs(y);
    if (ny == R(0)) {
        c = R(1);
        s = zero_val<C>();
        return;
    }
    const R nx = keel::abs(x);
    const R r = keel::hypot(nx, ny);
    c = nx / r;
    const C phase = (nx > R(0)) ? (x / nx) : one_val<C>();
    s = phase * keel::conj(y) / r;
}

template <typename C>
void make_givens_right_c(C x, C y, RealOf<C>& c, C& s) noexcept {
    using R = RealOf<C>;
    const R nx = keel::abs(x);
    if (nx == R(0)) {
        c = R(1);
        s = zero_val<C>();
        return;
    }
    const R ny = keel::abs(y);
    const R r = keel::hypot(nx, ny);
    c = ny / r;
    const C phase = (ny > R(0)) ? (y / ny) : one_val<C>();
    s = -phase * keel::conj(x) / r;
}

template <typename C>
inline void apply_givens_left_c(C* M, usize ldm, usize row1, usize row2, RealOf<C> c, C s, usize col_start,
                                usize col_end) noexcept {
    if (col_start >= col_end) return;
    rot(col_end - col_start, M + row1 + col_start * ldm, as<isize>(ldm), M + row2 + col_start * ldm, as<isize>(ldm), c,
        s);
}

template <typename C>
inline void apply_givens_right_c(C* M, usize ldm, usize col1, usize col2, RealOf<C> c, C s, usize row_start,
                                 usize row_end) noexcept {
    if (row_start >= row_end) return;
    // Right multiplication by [[c, -s], [conj(s), c]] matches rot(..., c, conj(s))!
    rot(row_end - row_start, M + row_start + col1 * ldm, M + row_start + col2 * ldm, c, keel::conj(s));
}

template <typename C>
void swap_adjacent_pencil_c(C* AA, C* BB, C* Q, C* Z, usize n, usize j) noexcept {
    using R = RealOf<C>;
    const C a11 = AA[j + j * n], a22 = AA[(j + 1) + (j + 1) * n], a12 = AA[j + (j + 1) * n];
    const C b11 = BB[j + j * n], b22 = BB[(j + 1) + (j + 1) * n], b12 = BB[j + (j + 1) * n];

    const C v1 = a11 * b22 - a22 * b11;
    const C v2 = a12 * b22 - b12 * a22;
    const R nv1 = keel::abs(v1), nv2 = keel::abs(v2);
    const R r_z = keel::hypot(nv2, nv1);
    if (r_z == R(0)) return;

    const R c_z = nv2 / r_z;
    const C ph_z = (nv2 > R(0)) ? (v2 / nv2) : one_val<C>();
    const C s_z = -ph_z * keel::conj(v1) / r_z;
    apply_givens_right_c(AA, n, j, j + 1, c_z, s_z, 0, n);
    apply_givens_right_c(BB, n, j, j + 1, c_z, s_z, 0, n);
    apply_givens_right_c(Z, n, j, j + 1, c_z, s_z, 0, n);

    const R a_nrm = keel::abs(AA[j + j * n]) + keel::abs(AA[(j + 1) + j * n]);
    const R b_nrm = keel::abs(BB[j + j * n]) + keel::abs(BB[(j + 1) + j * n]);
    R c_q = R(1);
    C s_q = zero_val<C>();
    if (b_nrm >= a_nrm) {
        make_givens_left_c(BB[j + j * n], BB[(j + 1) + j * n], c_q, s_q);
    } else {
        make_givens_left_c(AA[j + j * n], AA[(j + 1) + j * n], c_q, s_q);
    }
    apply_givens_left_c(AA, n, j, j + 1, c_q, s_q, 0, n);
    apply_givens_left_c(BB, n, j, j + 1, c_q, s_q, 0, n);
    apply_givens_left_c(Q, n, j, j + 1, c_q, s_q, 0, n);
    AA[(j + 1) + j * n] = zero_val<C>();
    BB[(j + 1) + j * n] = zero_val<C>();
}

template <typename C>
bool qz_factor_c_impl(const C* A, const C* B, usize n, C* AA, C* BB, C* Q, C* Z, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return true;

    copy_rect(n, n, B, n, BB, n);
    copy_rect(n, n, A, n, AA, n);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) Z[i + j * n] = (i == j) ? one_val<C>() : zero_val<C>();
    }

    ArenaTemp scratch = get_scratch(alloc);

    // Step 1: Blocked QR on B = Q_qr * R -> Q = Q_qr^H, BB = triu(R), AA = Q * A
    Array<C> tau(n, zero_val<C>(), scratch.allocator());
    qr_factor(n, n, BB, n, tau.data(), scratch.allocator());
    qr_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, n, n, n, BB, n, tau.data(), AA, n, scratch.allocator());
    copy_rect(n, n, BB, n, Q, n);
    qr_generate(n, n, n, Q, n, tau.data(), scratch.allocator());
    // Convert Q <- Q_qr^H in place
    for (usize j = 0; j < n; ++j) {
        Q[j + j * n] = keel::conj(Q[j + j * n]);
        for (usize i = j + 1; i < n; ++i) {
            const C a_ij = keel::conj(Q[i + j * n]);
            const C a_ji = keel::conj(Q[j + i * n]);
            Q[i + j * n] = a_ji;
            Q[j + i * n] = a_ij;
        }
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) BB[i + j * n] = zero_val<C>();
    }

    // Step 2: Hessenberg-Triangular reduction (AA -> Hess, BB stays Upper Tri)
    for (usize j = 0; j < n; ++j) {
        for (isize i = as<isize>(n) - 1; i >= as<isize>(j) + 2; --i) {
            const usize ui = as<usize>(i);
            if (!is_zero_val(AA[ui + j * n])) {
                R c = R(1);
                C s = zero_val<C>();
                make_givens_left_c(AA[(ui - 1) + j * n], AA[ui + j * n], c, s);
                apply_givens_left_c(AA, n, ui - 1, ui, c, s, j, n);
                apply_givens_left_c(BB, n, ui - 1, ui, c, s, ui - 1, n);
                apply_givens_left_c(Q, n, ui - 1, ui, c, s, 0, n);
                AA[ui + j * n] = zero_val<C>();

                if (!is_zero_val(BB[ui + (ui - 1) * n])) {
                    R cr = R(1);
                    C sr = zero_val<C>();
                    make_givens_right_c(BB[ui + (ui - 1) * n], BB[ui + ui * n], cr, sr);
                    apply_givens_right_c(BB, n, ui - 1, ui, cr, sr, 0, ui + 1);
                    apply_givens_right_c(AA, n, ui - 1, ui, cr, sr, 0, n);
                    apply_givens_right_c(Z, n, ui - 1, ui, cr, sr, 0, n);
                    BB[ui + (ui - 1) * n] = zero_val<C>();
                }
            }
        }
    }

    // Step 3: Moler-Stewart complex QZ bulge-chasing with L1 windowed updates for n > 64
    if (n > 1) {
        R norm_a = R(0), norm_b = R(0);
        for (usize i = 0; i < n * n; ++i) {
            norm_a = keel::hypot(norm_a, keel::abs(AA[i]));
            norm_b = keel::hypot(norm_b, keel::abs(BB[i]));
        }
        const R eps = Limits<R>::kEpsilon;
        const R a_zero_tol = R(4) * eps * linalg_detail::linalg_max(R(1), norm_a);
        const R b_zero_tol = R(4) * eps * linalg_detail::linalg_max(R(1), norm_b);

        usize ihi = n - 1;
        usize iter = 0, local_iter = 0;
        const usize max_iter = 200 * n;
        const usize w_sz = 48;

        while (ihi > 0 && iter < max_iter) {
            while (ihi > 0) {
                const R diag = keel::abs(AA[(ihi - 1) + (ihi - 1) * n]) + keel::abs(AA[ihi + ihi * n]);
                const R thresh = linalg_detail::linalg_max(a_zero_tol, R(4) * eps * diag);
                if (keel::abs(AA[ihi + (ihi - 1) * n]) <= thresh) {
                    AA[ihi + (ihi - 1) * n] = zero_val<C>();
                    --ihi;
                    local_iter = 0;
                } else {
                    break;
                }
            }
            if (ihi == 0) break;

            usize ilo = ihi;
            while (ilo > 0) {
                const R diag = keel::abs(AA[(ilo - 1) + (ilo - 1) * n]) + keel::abs(AA[ilo + ilo * n]);
                const R thresh = linalg_detail::linalg_max(a_zero_tol, R(4) * eps * diag);
                if (keel::abs(AA[ilo + (ilo - 1) * n]) <= thresh) {
                    AA[ilo + (ilo - 1) * n] = zero_val<C>();
                    break;
                }
                --ilo;
            }

            bool deflated_zero_b = false;
            for (usize p = ihi + 1; p > ilo; --p) {
                const usize idx = p - 1;
                if (keel::abs(BB[idx + idx * n]) <= b_zero_tol) {
                    BB[idx + idx * n] = zero_val<C>();
                    for (usize j = idx; j < ihi; ++j) {
                        R c = R(1);
                        C s = zero_val<C>();
                        make_givens_left_c(BB[j + (j + 1) * n], BB[(j + 1) + (j + 1) * n], c, s);
                        apply_givens_left_c(BB, n, j, j + 1, c, s, j + 1, n);
                        apply_givens_left_c(AA, n, j, j + 1, c, s, (j > ilo ? j - 1 : ilo), n);
                        apply_givens_left_c(Q, n, j, j + 1, c, s, 0, n);
                        BB[(j + 1) + (j + 1) * n] = zero_val<C>();
                        if (j > ilo) {
                            R cr = R(1);
                            C sr = zero_val<C>();
                            make_givens_right_c(AA[(j + 1) + (j - 1) * n], AA[(j + 1) + j * n], cr, sr);
                            apply_givens_right_c(AA, n, j - 1, j, cr, sr, 0, j + 2);
                            apply_givens_right_c(BB, n, j - 1, j, cr, sr, 0, j);
                            apply_givens_right_c(Z, n, j - 1, j, cr, sr, 0, n);
                            AA[(j + 1) + (j - 1) * n] = zero_val<C>();
                        }
                    }
                    R cr = R(1);
                    C sr = zero_val<C>();
                    make_givens_right_c(AA[ihi + (ihi - 1) * n], AA[ihi + ihi * n], cr, sr);
                    apply_givens_right_c(AA, n, ihi - 1, ihi, cr, sr, 0, ihi + 1);
                    apply_givens_right_c(BB, n, ihi - 1, ihi, cr, sr, 0, ihi);
                    apply_givens_right_c(Z, n, ihi - 1, ihi, cr, sr, 0, n);
                    AA[ihi + (ihi - 1) * n] = zero_val<C>();
                    BB[ihi + ihi * n] = zero_val<C>();
                    --ihi;
                    local_iter = 0;
                    deflated_zero_b = true;
                    break;
                }
            }
            if (deflated_zero_b) continue;

            ++iter;
            ++local_iter;
            const usize m1 = ihi - 1;
            const C a11 = AA[m1 + m1 * n] / BB[m1 + m1 * n];
            const C a21 = AA[ihi + m1 * n] / BB[m1 + m1 * n];
            const C a12 = (AA[m1 + ihi * n] - a11 * BB[m1 + ihi * n]) / BB[ihi + ihi * n];
            const C a22 = (AA[ihi + ihi * n] - a21 * BB[m1 + ihi * n]) / BB[ihi + ihi * n];

            C shift = zero_val<C>();
            if (local_iter % 15 == 0) {
                const R mag = keel::abs(a22) + keel::abs(a21) + R(1);
                const R ang = R(0.7) * as<R>(local_iter / 15);
                shift = a22 + keel::polar(R(0.75) * mag, ang);
            } else {
                const C half_diff = R(0.5) * (a11 - a22);
                const C disc = keel::sqrt(half_diff * half_diff + a12 * a21);
                const C r1 = a22 + half_diff + disc, r2 = a22 + half_diff - disc;
                shift = (keel::abs(r1 - a22) < keel::abs(r2 - a22)) ? r1 : r2;
            }

            if (ihi - ilo + 1 <= 256) {
                // Direct Givens sweep on active block
                {
                    const C x = AA[ilo + ilo * n] - shift * BB[ilo + ilo * n];
                    const C y = AA[(ilo + 1) + ilo * n];
                    R c = R(1);
                    C s = zero_val<C>();
                    make_givens_left_c(x, y, c, s);
                    apply_givens_left_c(AA, n, ilo, ilo + 1, c, s, ilo, n);
                    apply_givens_left_c(BB, n, ilo, ilo + 1, c, s, ilo, n);
                    apply_givens_left_c(Q, n, ilo, ilo + 1, c, s, 0, n);

                    R cr = R(1);
                    C sr = zero_val<C>();
                    make_givens_right_c(BB[(ilo + 1) + ilo * n], BB[(ilo + 1) + (ilo + 1) * n], cr, sr);
                    apply_givens_right_c(BB, n, ilo, ilo + 1, cr, sr, 0, ilo + 2);
                    apply_givens_right_c(AA, n, ilo, ilo + 1, cr, sr, 0, linalg_detail::linalg_min(n, ilo + 3));
                    apply_givens_right_c(Z, n, ilo, ilo + 1, cr, sr, 0, n);
                    BB[(ilo + 1) + ilo * n] = zero_val<C>();
                }
                for (usize k = ilo + 1; k < ihi; ++k) {
                    R c = R(1);
                    C s = zero_val<C>();
                    make_givens_left_c(AA[k + (k - 1) * n], AA[(k + 1) + (k - 1) * n], c, s);
                    apply_givens_left_c(AA, n, k, k + 1, c, s, k - 1, n);
                    apply_givens_left_c(BB, n, k, k + 1, c, s, k, n);
                    apply_givens_left_c(Q, n, k, k + 1, c, s, 0, n);
                    AA[(k + 1) + (k - 1) * n] = zero_val<C>();

                    R cr = R(1);
                    C sr = zero_val<C>();
                    make_givens_right_c(BB[(k + 1) + k * n], BB[(k + 1) + (k + 1) * n], cr, sr);
                    apply_givens_right_c(BB, n, k, k + 1, cr, sr, 0, k + 2);
                    apply_givens_right_c(AA, n, k, k + 1, cr, sr, 0, linalg_detail::linalg_min(n, k + 3));
                    apply_givens_right_c(Z, n, k, k + 1, cr, sr, 0, n);
                    BB[(k + 1) + k * n] = zero_val<C>();
                }
            } else {
                // Windowed L1 chase with Q_w/Z_w accumulation + GEMM off-diagonal flushes
                usize cur = ilo;
                while (cur < ihi) {
                    const usize win_end = linalg_detail::linalg_min(ihi, cur + w_sz - 1);
                    const usize bdim = win_end - cur + 1;
                    const usize chase_end = (win_end == ihi) ? (ihi - 1) : (win_end - 1);

                    Array<C> A_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                    Array<C> B_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                    Array<C> Q_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                    Array<C> Z_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                    copy_rect(bdim, bdim, AA + cur + cur * n, n, A_w.data(), bdim);
                    copy_rect(bdim, bdim, BB + cur + cur * n, n, B_w.data(), bdim);
                    for (usize i = 0; i < bdim; ++i) {
                        Q_w[i + i * bdim] = one_val<C>();
                        Z_w[i + i * bdim] = one_val<C>();
                    }

                    for (usize gk = cur; gk <= chase_end; ++gk) {
                        const usize k = gk - cur;
                        R c = R(1);
                        C s = zero_val<C>();
                        if (gk == ilo) {
                            make_givens_left_c(A_w[0] - shift * B_w[0], A_w[1], c, s);
                            apply_givens_left_c(A_w.data(), bdim, 0, 1, c, s, 0, bdim);
                            apply_givens_left_c(B_w.data(), bdim, 0, 1, c, s, 0, bdim);
                            apply_givens_left_c(Q_w.data(), bdim, 0, 1, c, s, 0, bdim);
                        } else {
                            // Note if k == 0 (handoff at window start), bulge entry lives at AA[gk+1, gk-1] -> read from AA if k==0!
                            const C ak0 = (k > 0) ? A_w[k + (k - 1) * bdim] : AA[gk + (gk - 1) * n];
                            const C ak1 = (k > 0) ? A_w[(k + 1) + (k - 1) * bdim] : AA[(gk + 1) + (gk - 1) * n];
                            make_givens_left_c(ak0, ak1, c, s);
                            apply_givens_left_c(A_w.data(), bdim, k, k + 1, c, s, (k > 0 ? k - 1 : 0), bdim);
                            apply_givens_left_c(B_w.data(), bdim, k, k + 1, c, s, k, bdim);
                            apply_givens_left_c(Q_w.data(), bdim, k, k + 1, c, s, 0, bdim);
                            if (k > 0) {
                                A_w[(k + 1) + (k - 1) * bdim] = zero_val<C>();
                            } else {
                                AA[gk + (gk - 1) * n] = C(c * ak0 + s * ak1);
                                AA[(gk + 1) + (gk - 1) * n] = zero_val<C>();
                            }
                        }

                        R cr = R(1);
                        C sr = zero_val<C>();
                        make_givens_right_c(B_w[(k + 1) + k * bdim], B_w[(k + 1) + (k + 1) * bdim], cr, sr);
                        apply_givens_right_c(B_w.data(), bdim, k, k + 1, cr, sr, 0, k + 2);
                        apply_givens_right_c(A_w.data(), bdim, k, k + 1, cr, sr, 0, linalg_detail::linalg_min(bdim, k + 3));
                        apply_givens_right_c(Z_w.data(), bdim, k, k + 1, cr, sr, 0, bdim);
                        B_w[(k + 1) + k * bdim] = zero_val<C>();
                    }

                    copy_rect(bdim, bdim, A_w.data(), bdim, AA + cur + cur * n, n);
                    copy_rect(bdim, bdim, B_w.data(), bdim, BB + cur + cur * n, n);

                    // Flush left Q_w on cols > win_end, and flush Q_w into Q[cur..win_end, :]!
                    if (win_end + 1 < n) {
                        const usize n_r = n - win_end - 1;
                        Array<C> Wtmp(bdim * n_r, zero_val<C>(), scratch.allocator());
                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, bdim, n_r, bdim, one_val<C>(),
                             Q_w.data(), bdim, AA + cur + (win_end + 1) * n, n, zero_val<C>(), Wtmp.data(), bdim);
                        copy_rect(bdim, n_r, Wtmp.data(), bdim, AA + cur + (win_end + 1) * n, n);

                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, bdim, n_r, bdim, one_val<C>(),
                             Q_w.data(), bdim, BB + cur + (win_end + 1) * n, n, zero_val<C>(), Wtmp.data(), bdim);
                        copy_rect(bdim, n_r, Wtmp.data(), bdim, BB + cur + (win_end + 1) * n, n);
                    }
                    {
                        Array<C> Wtmp(bdim * n, zero_val<C>(), scratch.allocator());
                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, bdim, n, bdim, one_val<C>(),
                             Q_w.data(), bdim, Q + cur, n, zero_val<C>(), Wtmp.data(), bdim);
                        copy_rect(bdim, n, Wtmp.data(), bdim, Q + cur, n);
                    }
                    // Flush right Z_w on rows 0..cur-1 of AA/BB and rows 0..n-1 of Z
                    if (cur > 0) {
                        Array<C> Wtmp(cur * bdim, zero_val<C>(), scratch.allocator());
                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, cur, bdim, bdim, one_val<C>(),
                             AA + cur * n, n, Z_w.data(), bdim, zero_val<C>(), Wtmp.data(), cur);
                        copy_rect(cur, bdim, Wtmp.data(), cur, AA + cur * n, n);

                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, cur, bdim, bdim, one_val<C>(),
                             BB + cur * n, n, Z_w.data(), bdim, zero_val<C>(), Wtmp.data(), cur);
                        copy_rect(cur, bdim, Wtmp.data(), cur, BB + cur * n, n);
                    }
                    {
                        Array<C> Wtmp(n * bdim, zero_val<C>(), scratch.allocator());
                        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, one_val<C>(),
                             Z + cur * n, n, Z_w.data(), bdim, zero_val<C>(), Wtmp.data(), n);
                        copy_rect(n, bdim, Wtmp.data(), n, Z + cur * n, n);
                    }

                    if (win_end == ihi) break;
                    // Check if last chase step pushed bulge into row cur + chase_end - cur + 1 (= win_end + 1):
                    // Actually note in QZ, at k = chase_end = win_end - 1, right rotation at cols (win_end-1, win_end)
                    // only touches rows 0..win_end (A_w height bdim)! So NOTHING spilled to row win_end + 1!
                    // Next window starts at chase_end + 1 = win_end, overlapping col win_end - 1! Wait: at gk = win_end,
                    // bulge entry is at AA[win_end, win_end - 1] & AA[win_end + 1, win_end - 1]!
                    // WAIT: when chase_end == win_end - 1, right rotation Z_w at cols (win_end - 1, win_end) creates nonzero AA[win_end + 1, win_end - 1]
                    // ONLY IF AA[win_end + 1, win_end] was ALREADY nonzero — which IT IS (Hessenberg subdiag)!
                    // Note AA[win_end + 1, win_end - 1] wasn't updated by Z_w if Z_w was only flushed to rows 0..cur-1!!
                    // FIX: Right-multiply Z_w on AA[win_end+1, cur..win_end] (1 row!) OR only overlap safely!
                    // Look: row win_end + 1 had col win_end nonzero (`Hessenberg subdiag`), and col win_end-1 was zero.
                    // Because Z_w only flushed rows `0..cur-1` (above window) and updated `A_w` (`cur..win_end`), row `win_end + 1` (1 row below window!) was NOT updated!
                    // Simply update row `win_end + 1` cols `cur..win_end`? Even cleaner: flush Z_w onto row `win_end + 1` (cols `win_end - 1 .. win_end`) via 2-row dot or 1-row GEMM!!
                    if (win_end + 1 < n) {
                        const C a_sub = AA[(win_end + 1) + win_end * n];
                        for (usize c = 0; c < bdim; ++c) {
                            AA[(win_end + 1) + (cur + c) * n] = a_sub * Z_w[(bdim - 1) + c * bdim];
                        }
                    }
                    cur = chase_end + 1;
                }
            }
        }
        if (ihi > 0) return false;
    }

    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) {
            AA[i + j * n] = zero_val<C>();
            BB[i + j * n] = zero_val<C>();
        }
    }
    return true;
}

template <typename C>
void ordqz_complex_impl(C* AA, C* BB, C* Q, C* Z, usize n, const u8* select, Allocator* alloc) noexcept {
    if (n <= 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> sel(n, u8{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) sel[i] = (select[i] != 0) ? u8{1} : u8{0};

    usize target = 0;
    for (usize i = 0; i < n; ++i) {
        if (sel[i] != 0) {
            for (usize j = i; j > target; --j) {
                swap_adjacent_pencil_c(AA, BB, Q, Z, n, j - 1);
                keel::swap(sel[j], sel[j - 1]);
            }
            ++target;
        }
    }
}

template <typename C>
void qz_eigenvectors_c_impl(const C* AA, const C* BB, const C* Z, usize n, C* V, C* evals,
                            Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;

    R a_max = R(0), b_max = R(0);
    for (usize i = 0; i < n * n; ++i) {
        a_max = linalg_detail::linalg_max(a_max, keel::abs(AA[i]));
        b_max = linalg_detail::linalg_max(b_max, keel::abs(BB[i]));
    }
    const R eps = Limits<R>::kEpsilon;
    const R ab_scale = linalg_detail::linalg_max(R(1), linalg_detail::linalg_max(a_max, b_max));
    const R back_tol = R(64) * as<R>(n) * eps * ab_scale;
    const R smin = linalg_detail::linalg_max(eps * ab_scale, Limits<R>::kMinPositive * (as<R>(n) / eps));
    const R b_zero_tol = R(64) * as<R>(n) * eps * linalg_detail::linalg_max(R(1), b_max);
    const R a_zero_tol = R(64) * as<R>(n) * eps * linalg_detail::linalg_max(R(1), a_max);

    ArenaTemp scratch = get_scratch(alloc);
    Array<C> Y(n * n, zero_val<C>(), scratch.allocator());

    for (usize k = 0; k < n; ++k) {
        C alpha = AA[k + k * n], beta = BB[k + k * n];
        const R ps = linalg_detail::linalg_max(keel::abs(alpha), keel::abs(beta));
        if (ps > R(0)) {
            alpha /= ps;
            beta /= ps;
        }
        Y[k + k * n] = one_val<C>();
        R max_y = R(1);
        for (isize i = as<isize>(k) - 1; i >= 0; --i) {
            const usize ui = as<usize>(i);
            C sum = zero_val<C>();
            for (usize j = ui + 1; j <= k; ++j) sum += (beta * AA[ui + j * n] - alpha * BB[ui + j * n]) * Y[j + k * n];
            C denom = beta * AA[ui + ui * n] - alpha * BB[ui + ui * n];
            if (keel::abs(denom) <= back_tol && keel::abs(sum) <= back_tol * max_y) {
                Y[ui + k * n] = zero_val<C>();
            } else {
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                Y[ui + k * n] = -sum / denom;
                max_y = linalg_detail::linalg_max(max_y, keel::abs(Y[ui + k * n]));
            }
        }
    }

    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), Z, n, Y.data(), n, zero_val<C>(),
         V, n);
    for (usize k = 0; k < n; ++k) {
        const C alpha = AA[k + k * n], beta = BB[k + k * n];
        if (keel::abs(beta) > b_zero_tol) {
            evals[k] = alpha / beta;
        } else if (keel::abs(alpha) > a_zero_tol) {
            evals[k] = C(Limits<R>::infinity(), R(0));
        } else {
            evals[k] = C(Limits<R>::quiet_nan(), R(0));
        }
        const R nrm = nrm2(n, V + k * n);
        if (nrm > R(0)) scal(n, R(1) / nrm, V + k * n);
    }
}

// ============================================================================
// 2. Real QZ (*gges / *hgeqz / *tgexc / *tgevc) across f32 / f64
// ============================================================================

template <typename R>
inline void h3_gen_r(R x0, R x1, R x2, R& tau, R& v0, R& v1, R& v2) noexcept {
    const R sc = keel::abs(x0) + keel::abs(x1) + keel::abs(x2);
    if (sc == R(0)) {
        tau = R(0);
        v0 = v1 = v2 = R(0);
        return;
    }
    const R u0 = x0 / sc, u1 = x1 / sc, u2 = x2 / sc;
    R nrm = keel::sqrt(u0 * u0 + u1 * u1 + u2 * u2);
    if (u0 >= R(0)) nrm = -nrm;
    v0 = u0 - nrm;
    v1 = u1;
    v2 = u2;
    const R vn2 = v0 * v0 + v1 * v1 + v2 * v2;
    tau = (vn2 > R(0)) ? (R(2) / vn2) : R(0);
}

template <typename R>
inline void apply_h3_left_r(R* M, usize n, usize r0, usize c_start, R tau, R v0, R v1, R v2) noexcept {
    if (tau == R(0)) return;
    for (usize j = c_start; j < n; ++j) {
        const R d = tau * (v0 * M[r0 + j * n] + v1 * M[(r0 + 1) + j * n] + v2 * M[(r0 + 2) + j * n]);
        M[r0 + j * n] -= d * v0;
        M[(r0 + 1) + j * n] -= d * v1;
        M[(r0 + 2) + j * n] -= d * v2;
    }
}

template <typename R>
inline void apply_h3_right_r(R* M, usize n, usize c0, usize r_end, R tau, R v0, R v1, R v2) noexcept {
    if (tau == R(0)) return;
    for (usize i = 0; i < r_end; ++i) {
        const R d = tau * (M[i + c0 * n] * v0 + M[i + (c0 + 1) * n] * v1 + M[i + (c0 + 2) * n] * v2);
        M[i + c0 * n] -= d * v0;
        M[i + (c0 + 1) * n] -= d * v1;
        M[i + (c0 + 2) * n] -= d * v2;
    }
}

template <typename R>
inline void apply_g2_left_r(R* M, usize n, usize r0, usize c_start, R c, R s) noexcept {
    if (c_start >= n) return;
    rot(n - c_start, M + r0 + c_start * n, as<isize>(n), M + (r0 + 1) + c_start * n, as<isize>(n), c, s);
}

template <typename R>
inline void apply_g2_right_r(R* M, usize n, usize c0, usize r_end, R c, R s) noexcept {
    if (r_end == 0) return;
    rot(r_end, M + c0 * n, M + (c0 + 1) * n, c, s);
}

template <typename R>
bool qz_real_impl(const R* A, const R* B, usize n, R* AA, R* BB, R* Q, R* Z, Allocator* alloc) noexcept {
    if (n == 0) return true;

    copy_rect(n, n, B, n, BB, n);
    copy_rect(n, n, A, n, AA, n);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) Z[i + j * n] = (i == j) ? R(1) : R(0);
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> tau(n, R(0), scratch.allocator());
    qr_factor(n, n, BB, n, tau.data(), scratch.allocator());
    qr_multiply(MatrixSide::Left, MatrixTranspose::Trans, n, n, n, BB, n, tau.data(), AA, n, scratch.allocator());
    copy_rect(n, n, BB, n, Q, n);
    qr_generate(n, n, n, Q, n, tau.data(), scratch.allocator());
    // Transpose Q <- Q_qr^T
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) keel::swap(Q[i + j * n], Q[j + i * n]);
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) BB[i + j * n] = R(0);
    }

    // Step 2: Hessenberg-Triangular reduction
    for (usize j = 0; j + 2 < n; ++j) {
        for (usize i = n - 1; i >= j + 2; --i) {
            const R r = keel::hypot(AA[(i - 1) + j * n], AA[i + j * n]);
            if (r > R(0)) {
                const R c = AA[(i - 1) + j * n] / r, s = AA[i + j * n] / r;
                apply_g2_left_r(AA, n, i - 1, j, c, s);
                apply_g2_left_r(BB, n, i - 1, i - 1, c, s);
                apply_g2_left_r(Q, n, i - 1, 0, c, s);
                AA[i + j * n] = R(0);

                const R rb = keel::hypot(BB[i + (i - 1) * n], BB[i + i * n]);
                if (rb > R(0)) {
                    const R cr = BB[i + i * n] / rb, sr = -BB[i + (i - 1) * n] / rb;
                    apply_g2_right_r(BB, n, i - 1, i + 1, cr, sr);
                    apply_g2_right_r(AA, n, i - 1, n, cr, sr);
                    apply_g2_right_r(Z, n, i - 1, n, cr, sr);
                    BB[i + (i - 1) * n] = R(0);
                }
            }
        }
    }

    // Step 3: Real Moler-Stewart double-shift QZ
    const R eps = Limits<R>::kEpsilon;
    R anorm = R(0), bnorm = R(0);
    for (usize i = 0; i < n * n; ++i) {
        anorm = linalg_detail::linalg_max(anorm, keel::abs(AA[i]));
        bnorm = linalg_detail::linalg_max(bnorm, keel::abs(BB[i]));
    }
    const R atol = R(4) * eps * linalg_detail::linalg_max(R(1), anorm * as<R>(n));
    const R btol = R(4) * eps * linalg_detail::linalg_max(R(1), bnorm * as<R>(n));

    isize ihi = as<isize>(n) - 1;
    usize iter = 0;
    const usize max_iter = 120 * n;

    while (ihi >= 0 && iter < max_iter) {
        const usize uihi = as<usize>(ihi);
        isize ilo = ihi;
        while (ilo > 0) {
            const usize uilo = as<usize>(ilo);
            const R s = keel::abs(AA[(uilo - 1) + (uilo - 1) * n]) + keel::abs(AA[uilo + uilo * n]);
            if (keel::abs(AA[uilo + (uilo - 1) * n]) <= linalg_detail::linalg_max(atol, R(4) * eps * s)) {
                AA[uilo + (uilo - 1) * n] = R(0);
                break;
            }
            --ilo;
        }
        const usize uilo = as<usize>(ilo);
        if (ilo == ihi) {
            --ihi;
            continue;
        }
        if (ilo + 1 == ihi) {
            if (BB[uihi + uilo * n] != R(0)) {
                const R rb = keel::hypot(BB[uihi + uilo * n], BB[uihi + uihi * n]);
                const R cr = BB[uihi + uihi * n] / rb, sr = -BB[uihi + uilo * n] / rb;
                apply_g2_right_r(BB, n, uilo, uihi + 1, cr, sr);
                apply_g2_right_r(AA, n, uilo, uihi + 1, cr, sr);
                apply_g2_right_r(Z, n, uilo, n, cr, sr);
                BB[uihi + uilo * n] = R(0);
            }
            const R a00 = AA[uilo + uilo * n], a01 = AA[uilo + uihi * n];
            const R a10 = AA[uihi + uilo * n], a11 = AA[uihi + uihi * n];
            const R b00 = BB[uilo + uilo * n], b01 = BB[uilo + uihi * n], b11 = BB[uihi + uihi * n];
            const R qa = b00 * b11;
            const R qb = -(a00 * b11 + a11 * b00 - a10 * b01);
            const R qc = a00 * a11 - a01 * a10;
            const R disc = qb * qb - R(4) * qa * qc;
            if (disc >= R(0) && keel::abs(qa) > R(0)) {
                const R sd = keel::sqrt(disc);
                const R lam = (-qb - ((qb >= R(0)) ? sd : -sd)) / (R(2) * qa);
                const R m00 = a00 - lam * b00, m01 = a01 - lam * b01;
                const R m10 = a10, m11 = a11 - lam * b11;
                R cr = R(1), sr = R(0);
                if (keel::abs(m00) + keel::abs(m01) >= keel::abs(m10) + keel::abs(m11)) {
                    const R rr = keel::hypot(m00, m01);
                    if (rr > R(0)) {
                        cr = m01 / rr;
                        sr = -m00 / rr;
                    }
                } else {
                    const R rr = keel::hypot(m10, m11);
                    if (rr > R(0)) {
                        cr = m11 / rr;
                        sr = -m10 / rr;
                    }
                }
                apply_g2_right_r(AA, n, uilo, uihi + 1, cr, sr);
                apply_g2_right_r(BB, n, uilo, uihi + 1, cr, sr);
                apply_g2_right_r(Z, n, uilo, n, cr, sr);
                R cl = R(1), sl = R(0);
                if (keel::abs(BB[uilo + uilo * n]) + keel::abs(BB[uihi + uilo * n]) >=
                    keel::abs(AA[uilo + uilo * n]) + keel::abs(AA[uihi + uilo * n])) {
                    const R rl = keel::hypot(BB[uilo + uilo * n], BB[uihi + uilo * n]);
                    if (rl > R(0)) {
                        cl = BB[uilo + uilo * n] / rl;
                        sl = BB[uihi + uilo * n] / rl;
                    }
                } else {
                    const R rl = keel::hypot(AA[uilo + uilo * n], AA[uihi + uilo * n]);
                    if (rl > R(0)) {
                        cl = AA[uilo + uilo * n] / rl;
                        sl = AA[uihi + uilo * n] / rl;
                    }
                }
                apply_g2_left_r(AA, n, uilo, uilo, cl, sl);
                apply_g2_left_r(BB, n, uilo, uilo, cl, sl);
                apply_g2_left_r(Q, n, uilo, 0, cl, sl);
                AA[uihi + uilo * n] = R(0);
                BB[uihi + uilo * n] = R(0);
            }
            ihi -= 2;
            continue;
        }

        // Zero-B deflation
        bool zero_b = false;
        for (isize idx = ihi; idx >= ilo; --idx) {
            const usize uidx = as<usize>(idx);
            if (keel::abs(BB[uidx + uidx * n]) <= btol) {
                BB[uidx + uidx * n] = R(0);
                for (usize j = uidx; j < uihi; ++j) {
                    const R rl = keel::hypot(BB[j + (j + 1) * n], BB[(j + 1) + (j + 1) * n]);
                    const R cl = (rl > R(0)) ? (BB[j + (j + 1) * n] / rl) : R(1);
                    const R sl = (rl > R(0)) ? (BB[(j + 1) + (j + 1) * n] / rl) : R(0);
                    apply_g2_left_r(BB, n, j, j + 1, cl, sl);
                    apply_g2_left_r(AA, n, j, (j > uilo ? j - 1 : uilo), cl, sl);
                    apply_g2_left_r(Q, n, j, 0, cl, sl);
                    BB[(j + 1) + (j + 1) * n] = R(0);
                    if (j > uilo) {
                        const R rr = keel::hypot(AA[(j + 1) + (j - 1) * n], AA[(j + 1) + j * n]);
                        const R cr = (rr > R(0)) ? (AA[(j + 1) + j * n] / rr) : R(1);
                        const R sr = (rr > R(0)) ? (-AA[(j + 1) + (j - 1) * n] / rr) : R(0);
                        apply_g2_right_r(AA, n, j - 1, j + 2, cr, sr);
                        apply_g2_right_r(BB, n, j - 1, j, cr, sr);
                        apply_g2_right_r(Z, n, j - 1, n, cr, sr);
                        AA[(j + 1) + (j - 1) * n] = R(0);
                    }
                }
                const R rr = keel::hypot(AA[uihi + (uihi - 1) * n], AA[uihi + uihi * n]);
                const R cr = (rr > R(0)) ? (AA[uihi + uihi * n] / rr) : R(1);
                const R sr = (rr > R(0)) ? (-AA[uihi + (uihi - 1) * n] / rr) : R(0);
                apply_g2_right_r(AA, n, uihi - 1, uihi + 1, cr, sr);
                apply_g2_right_r(BB, n, uihi - 1, uihi, cr, sr);
                apply_g2_right_r(Z, n, uihi - 1, n, cr, sr);
                AA[uihi + (uihi - 1) * n] = R(0);
                --ihi;
                zero_b = true;
                break;
            }
        }
        if (zero_b) continue;

        ++iter;
        const R b00 = BB[uilo + uilo * n], b01 = BB[uilo + (uilo + 1) * n], b11 = BB[(uilo + 1) + (uilo + 1) * n];
        const R m00 = AA[uilo + uilo * n] / b00, m10 = AA[(uilo + 1) + uilo * n] / b00;
        const R m01 = (AA[uilo + (uilo + 1) * n] - m00 * b01) / b11;
        const R m11 = (AA[(uilo + 1) + (uilo + 1) * n] - m10 * b01) / b11;
        const R m21 = AA[(uilo + 2) + (uilo + 1) * n] / b11;

        const usize p0 = uihi - 2, p1 = uihi - 1, p2 = uihi;
        const R inv_11 = R(1) / BB[p1 + p1 * n];
        const R inv_01 = -BB[p0 + p1 * n] / (BB[p0 + p0 * n] * BB[p1 + p1 * n]);
        const R inv_22 = R(1) / BB[p2 + p2 * n];
        const R inv_12 = -BB[p1 + p2 * n] / (BB[p1 + p1 * n] * BB[p2 + p2 * n]);
        const R inv_02 = -(BB[p0 + p1 * n] * inv_12 + BB[p0 + p2 * n] * inv_22) / BB[p0 + p0 * n];
        const R n00 = AA[p1 + p0 * n] * inv_01 + AA[p1 + p1 * n] * inv_11;
        const R n10 = AA[p2 + p1 * n] * inv_11;
        const R n01 = AA[p1 + p0 * n] * inv_02 + AA[p1 + p1 * n] * inv_12 + AA[p1 + p2 * n] * inv_22;
        const R n11 = AA[p2 + p1 * n] * inv_12 + AA[p2 + p2 * n] * inv_22;
        R tr = n00 + n11;
        R det = n00 * n11 - n01 * n10;
        if (iter % 15 == 0) {
            const R ad = keel::abs(n10) + keel::abs(AA[p1 + p0 * n] * inv_01);
            tr = R(2) * (n11 + R(0.75) * ad);
            det = (n11 + R(0.75) * ad) * (n11 + R(0.75) * ad) - R(0.4375) * ad * ad;
        }

        R v0 = m00 * m00 - tr * m00 + det + m01 * m10;
        R v1 = m10 * (m00 + m11 - tr);
        R v2 = m10 * m21;

        for (usize k = uilo; k + 1 < uihi; ++k) {
            R tau_h = R(0), u0 = R(0), u1 = R(0), u2 = R(0);
            h3_gen_r(v0, v1, v2, tau_h, u0, u1, u2);
            apply_h3_left_r(AA, n, k, (k > uilo ? k - 1 : uilo), tau_h, u0, u1, u2);
            apply_h3_left_r(BB, n, k, k, tau_h, u0, u1, u2);
            apply_h3_left_r(Q, n, k, 0, tau_h, u0, u1, u2);
            if (k > uilo) {
                AA[(k + 1) + (k - 1) * n] = R(0);
                AA[(k + 2) + (k - 1) * n] = R(0);
            }

            R tr3 = R(0), w2 = R(0), w1 = R(0), w0 = R(0);
            h3_gen_r(BB[(k + 2) + (k + 2) * n], BB[(k + 2) + (k + 1) * n], BB[(k + 2) + k * n], tr3, w2, w1, w0);
            const usize r_end_a = linalg_detail::linalg_min(uihi, k + 3) + 1;
            apply_h3_right_r(BB, n, k, k + 3, tr3, w0, w1, w2);
            apply_h3_right_r(AA, n, k, r_end_a, tr3, w0, w1, w2);
            apply_h3_right_r(Z, n, k, n, tr3, w0, w1, w2);
            BB[(k + 2) + k * n] = R(0);
            BB[(k + 2) + (k + 1) * n] = R(0);

            const R rb = keel::hypot(BB[(k + 1) + k * n], BB[(k + 1) + (k + 1) * n]);
            if (rb > R(0)) {
                const R cr = BB[(k + 1) + (k + 1) * n] / rb, sr = -BB[(k + 1) + k * n] / rb;
                apply_g2_right_r(BB, n, k, k + 2, cr, sr);
                apply_g2_right_r(AA, n, k, r_end_a, cr, sr);
                apply_g2_right_r(Z, n, k, n, cr, sr);
                BB[(k + 1) + k * n] = R(0);
            }

            if (k + 2 < uihi) {
                v0 = AA[(k + 1) + k * n];
                v1 = AA[(k + 2) + k * n];
                v2 = (k + 3 <= uihi) ? AA[(k + 3) + k * n] : R(0);
            }
        }
        // Final 2x2 cleanup at k = uihi - 1
        {
            const usize k = uihi - 1;
            const R rl = keel::hypot(AA[k + (k - 1) * n], AA[(k + 1) + (k - 1) * n]);
            if (rl > R(0)) {
                const R cl = AA[k + (k - 1) * n] / rl, sl = AA[(k + 1) + (k - 1) * n] / rl;
                apply_g2_left_r(AA, n, k, k - 1, cl, sl);
                apply_g2_left_r(BB, n, k, k, cl, sl);
                apply_g2_left_r(Q, n, k, 0, cl, sl);
                AA[(k + 1) + (k - 1) * n] = R(0);

                const R rb = keel::hypot(BB[(k + 1) + k * n], BB[(k + 1) + (k + 1) * n]);
                if (rb > R(0)) {
                    const R cr = BB[(k + 1) + (k + 1) * n] / rb, sr = -BB[(k + 1) + k * n] / rb;
                    apply_g2_right_r(BB, n, k, k + 2, cr, sr);
                    apply_g2_right_r(AA, n, k, uihi + 1, cr, sr);
                    apply_g2_right_r(Z, n, k, n, cr, sr);
                    BB[(k + 1) + k * n] = R(0);
                }
            }
        }
    }

    if (ihi >= 0) return false;
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 2; i < n; ++i) AA[i + j * n] = R(0);
        for (usize i = j + 1; i < n; ++i) BB[i + j * n] = R(0);
    }
    return true;
}

template <typename R>
void tgexc_swap_real(R* AA, R* BB, R* Q, R* Z, usize n, usize j1, usize n1, usize n2) noexcept {
    if (n1 == 0 || n2 == 0) return;
    const usize m = n1 + n2;
    const usize nv = n1 * n2;

    R Mat[64]{};
    R rhs[8]{};
    const usize K = 2 * nv;
    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) {
            const usize row = r + c * n1;
            rhs[row] = -AA[(j1 + r) + (j1 + n1 + c) * n];
            rhs[nv + row] = -BB[(j1 + r) + (j1 + n1 + c) * n];
            for (usize p = 0; p < n1; ++p) {
                Mat[row + (p + c * n1) * K] += AA[(j1 + r) + (j1 + p) * n];
                Mat[(nv + row) + (p + c * n1) * K] += BB[(j1 + r) + (j1 + p) * n];
            }
            for (usize q = 0; q < n2; ++q) {
                Mat[row + (nv + r + q * n1) * K] -= AA[(j1 + n1 + q) + (j1 + n1 + c) * n];
                Mat[(nv + row) + (nv + r + q * n1) * K] -= BB[(j1 + n1 + q) + (j1 + n1 + c) * n];
            }
        }
    }
    R scale = R(1);
    solve_small_ge_cp<R, 8>(K, Mat, rhs, scale);

    auto qr_of_tall = [&](const R* top_blk, R* Q_out) noexcept {
        R M[16]{};
        for (usize c = 0; c < n2; ++c) {
            for (usize r = 0; r < n1; ++r) M[r + c * m] = top_blk[r + c * n1];
            for (usize r = 0; r < n2; ++r) M[(n1 + r) + c * m] = (r == c) ? R(1) : R(0);
        }
        for (usize j = 0; j < m; ++j)
            for (usize i = 0; i < m; ++i) Q_out[i + j * m] = (i == j) ? R(1) : R(0);
        for (usize k = 0; k < n2; ++k) {
            R tau_k = R(0);
            eig_detail::larfg_impl(m - k, M[k + k * m], M + (k + 1) + k * m, 1, tau_k);
            M[k + k * m] = R(1);
            for (usize j = k + 1; j < n2; ++j) {
                R dp = R(0);
                for (usize i = k; i < m; ++i) dp += M[i + k * m] * M[i + j * m];
                for (usize i = k; i < m; ++i) M[i + j * m] -= tau_k * dp * M[i + k * m];
            }
            for (usize i = 0; i < m; ++i) {
                R dp = R(0);
                for (usize j = k; j < m; ++j) dp += Q_out[i + j * m] * M[j + k * m];
                for (usize j = k; j < m; ++j) Q_out[i + j * m] -= tau_k * dp * M[j + k * m];
            }
        }
    };

    R QZ_loc[16]{}, QL_loc[16]{};
    qr_of_tall(rhs, QZ_loc);
    qr_of_tall(rhs + nv, QL_loc);

    R tmpA[4]{}, tmpB[4]{}, tmpQ[4]{};
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            R sa = R(0), sb = R(0), sq = R(0);
            for (usize r = 0; r < m; ++r) {
                sa += QL_loc[r + i * m] * AA[(j1 + r) + j * n];
                sb += QL_loc[r + i * m] * BB[(j1 + r) + j * n];
                sq += QL_loc[r + i * m] * Q[(j1 + r) + j * n];
            }
            tmpA[i] = sa;
            tmpB[i] = sb;
            tmpQ[i] = sq;
        }
        for (usize i = 0; i < m; ++i) {
            AA[(j1 + i) + j * n] = tmpA[i];
            BB[(j1 + i) + j * n] = tmpB[i];
            Q[(j1 + i) + j * n] = tmpQ[i];
        }
    }
    R tmpZ[4]{};
    for (usize i = 0; i < n; ++i) {
        for (usize j = 0; j < m; ++j) {
            R sa = R(0), sb = R(0), sz = R(0);
            for (usize c = 0; c < m; ++c) {
                sa += AA[i + (j1 + c) * n] * QZ_loc[c + j * m];
                sb += BB[i + (j1 + c) * n] * QZ_loc[c + j * m];
                sz += Z[i + (j1 + c) * n] * QZ_loc[c + j * m];
            }
            tmpA[j] = sa;
            tmpB[j] = sb;
            tmpZ[j] = sz;
        }
        for (usize j = 0; j < m; ++j) {
            AA[i + (j1 + j) * n] = tmpA[j];
            BB[i + (j1 + j) * n] = tmpB[j];
            Z[i + (j1 + j) * n] = tmpZ[j];
        }
    }

    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) {
            AA[(j1 + n2 + r) + (j1 + c) * n] = R(0);
            BB[(j1 + n2 + r) + (j1 + c) * n] = R(0);
        }
    }
    auto tri_b = [&](usize b0, usize bsz) noexcept {
        if (bsz != 2) return;
        const R rb = keel::hypot(BB[b0 + b0 * n], BB[(b0 + 1) + b0 * n]);
        if (rb > R(0)) {
            const R c = BB[b0 + b0 * n] / rb, s = BB[(b0 + 1) + b0 * n] / rb;
            apply_g2_left_r(AA, n, b0, 0, c, s);
            apply_g2_left_r(BB, n, b0, 0, c, s);
            apply_g2_left_r(Q, n, b0, 0, c, s);
            BB[(b0 + 1) + b0 * n] = R(0);
        }
    };
    tri_b(j1, n2);
    tri_b(j1 + n2, n1);
}

template <typename R>
void ordqz_real_impl(R* AA, R* BB, R* Q, R* Z, usize n, const u8* select, Allocator* alloc) noexcept {
    if (n <= 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> sel(n, u8{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) sel[i] = (select[i] != 0) ? u8{1} : u8{0};

    usize here = 0;
    usize k = 0;
    while (k < n) {
        const usize nbf = (k + 1 < n && AA[(k + 1) + k * n] != R(0)) ? 2 : 1;
        const bool want = (sel[k] != 0) || (nbf == 2 && sel[k + 1] != 0);
        if (want) {
            usize cur = k;
            while (cur > here) {
                const usize prev_len = (cur >= 2 && AA[(cur - 1) + (cur - 2) * n] != R(0)) ? 2 : 1;
                const usize prev = cur - prev_len;
                tgexc_swap_real(AA, BB, Q, Z, n, prev, prev_len, nbf);
                cur = prev;
            }
            here += nbf;
        }
        k += nbf;
    }
}

template <typename R>
void qz_real_eigenvectors_impl(const R* AA, const R* BB, const R* Z, usize n, Complex<R>* V, Complex<R>* evals,
                               Allocator* alloc) noexcept {
    using C = Complex<R>;
    if (n == 0) return;

    R a_max = R(0), b_max = R(0);
    for (usize i = 0; i < n * n; ++i) {
        a_max = linalg_detail::linalg_max(a_max, keel::abs(AA[i]));
        b_max = linalg_detail::linalg_max(b_max, keel::abs(BB[i]));
    }
    const R eps = Limits<R>::kEpsilon;
    const R ab_scale = linalg_detail::linalg_max(R(1), linalg_detail::linalg_max(a_max, b_max));
    const R b_zero_tol = R(64) * as<R>(n) * eps * linalg_detail::linalg_max(R(1), b_max);
    const R a_zero_tol = R(64) * as<R>(n) * eps * linalg_detail::linalg_max(R(1), a_max);
    const R smin = linalg_detail::linalg_max(eps * ab_scale, Limits<R>::kMinPositive * (as<R>(n) / eps));

    ArenaTemp scratch = get_scratch(alloc);
    Array<C> Y(n * n, zero_val<C>(), scratch.allocator());

    usize k = 0;
    while (k < n) {
        if (k + 1 < n && AA[(k + 1) + k * n] != R(0)) {
            // 2x2 complex conjugate generalized eigenvalue block
            const R a00 = AA[k + k * n], a01 = AA[k + (k + 1) * n], a10 = AA[(k + 1) + k * n],
                    a11 = AA[(k + 1) + (k + 1) * n];
            const R b00 = BB[k + k * n], b01 = BB[k + (k + 1) * n], b11 = BB[(k + 1) + (k + 1) * n];
            const R qa = b00 * b11;
            const R qb = -(a00 * b11 + a11 * b00 - a10 * b01);
            const R qc = a00 * a11 - a01 * a10;
            const R disc = keel::abs(qb * qb - R(4) * qa * qc);
            const C lam1(-qb / (R(2) * qa), keel::sqrt(disc) / (R(2) * qa));
            evals[k] = lam1;
            evals[k + 1] = keel::conj(lam1);

            const C alpha = lam1, beta = C(R(1), R(0));
            const C m00 = beta * a00 - alpha * b00, m01 = beta * a01 - alpha * b01;
            const C m10 = beta * a10, m11 = beta * a11 - alpha * b11;
            if (keel::abs(m01) >= keel::abs(m10)) {
                Y[k + k * n] = m01;
                Y[(k + 1) + k * n] = -m00;
            } else {
                Y[k + k * n] = -m11;
                Y[(k + 1) + k * n] = m10;
            }
            for (isize i = as<isize>(k) - 1; i >= 0; --i) {
                const usize ui = as<usize>(i);
                C sum = zero_val<C>();
                for (usize j = ui + 1; j <= k + 1; ++j) sum += (beta * AA[ui + j * n] - alpha * BB[ui + j * n]) * Y[j + k * n];
                C denom = beta * AA[ui + ui * n] - alpha * BB[ui + ui * n];
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                Y[ui + k * n] = -sum / denom;
            }
            for (usize i = 0; i <= k + 1; ++i) Y[i + (k + 1) * n] = keel::conj(Y[i + k * n]);
            k += 2;
        } else {
            C alpha(AA[k + k * n], R(0)), beta(BB[k + k * n], R(0));
            if (keel::abs(beta) > b_zero_tol) {
                evals[k] = alpha / beta;
            } else if (keel::abs(alpha) > a_zero_tol) {
                evals[k] = C(Limits<R>::infinity(), R(0));
            } else {
                evals[k] = C(Limits<R>::quiet_nan(), R(0));
            }
            const R ps = linalg_detail::linalg_max(keel::abs(alpha), keel::abs(beta));
            if (ps > R(0)) {
                alpha /= ps;
                beta /= ps;
            }
            Y[k + k * n] = one_val<C>();
            for (isize i = as<isize>(k) - 1; i >= 0; --i) {
                const usize ui = as<usize>(i);
                C sum = zero_val<C>();
                for (usize j = ui + 1; j <= k; ++j) sum += (beta * AA[ui + j * n] - alpha * BB[ui + j * n]) * Y[j + k * n];
                C denom = beta * AA[ui + ui * n] - alpha * BB[ui + ui * n];
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                Y[ui + k * n] = -sum / denom;
            }
            k += 1;
        }
    }

    Array<C> Zc(n * n, zero_val<C>(), scratch.allocator());
    for (usize i = 0; i < n * n; ++i) Zc[i] = C(Z[i], R(0));
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), Zc.data(), n, Y.data(), n,
         zero_val<C>(), V, n);
    for (usize j = 0; j < n; ++j) {
        const R nrm = nrm2(n, V + j * n);
        if (nrm > R(0)) scal(n, R(1) / nrm, V + j * n);
    }
}

} // namespace

#define KEEL_LINALG_DEFINE_QZ_COMPLEX(C)                                                                               \
    bool qz_factor(const C* A, const C* B, usize n, C* AA, C* BB, C* Q, C* Z, Allocator* alloc) noexcept {             \
        return qz_factor_c_impl(A, B, n, AA, BB, Q, Z, alloc);                                                         \
    }                                                                                                                  \
    void ordqz_complex(C* AA, C* BB, C* Q, C* Z, usize n, const u8* select, Allocator* alloc) noexcept {               \
        ordqz_complex_impl(AA, BB, Q, Z, n, select, alloc);                                                            \
    }                                                                                                                  \
    void qz_eigenvectors(const C* AA, const C* BB, const C* Z, usize n, C* V, C* evals, Allocator* alloc) noexcept {   \
        qz_eigenvectors_c_impl(AA, BB, Z, n, V, evals, alloc);                                                         \
    }

KEEL_LINALG_DEFINE_QZ_COMPLEX(c32)
KEEL_LINALG_DEFINE_QZ_COMPLEX(c64)

#undef KEEL_LINALG_DEFINE_QZ_COMPLEX

#define KEEL_LINALG_DEFINE_QZ_REAL(R, C)                                                                               \
    bool qz_real(const R* A, const R* B, usize n, R* AA, R* BB, R* Q, R* Z, Allocator* alloc) noexcept {               \
        return qz_real_impl(A, B, n, AA, BB, Q, Z, alloc);                                                             \
    }                                                                                                                  \
    void ordqz_real(R* AA, R* BB, R* Q, R* Z, usize n, const u8* select, Allocator* alloc) noexcept {                  \
        ordqz_real_impl(AA, BB, Q, Z, n, select, alloc);                                                               \
    }                                                                                                                  \
    void qz_real_eigenvectors(const R* AA, const R* BB, const R* Z, usize n, C* V, C* evals,                           \
                              Allocator* alloc) noexcept {                                                             \
        qz_real_eigenvectors_impl(AA, BB, Z, n, V, evals, alloc);                                                      \
    }

KEEL_LINALG_DEFINE_QZ_REAL(f32, c32)
KEEL_LINALG_DEFINE_QZ_REAL(f64, c64)

#undef KEEL_LINALG_DEFINE_QZ_REAL

} // namespace keel::linalg
