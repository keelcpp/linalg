#include "eigen_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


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
inline void make_givens_left_c(C x, C y, RealOf<C>& c, C& s) noexcept {
    keel::discard(eig_detail::make_givens_c(x, y, c, s));
}

template <typename C>
inline void make_givens_right_c(C x, C y, RealOf<C>& c, C& s) noexcept {
    keel::discard(eig_detail::make_givens_c(y, -x, c, s));
}

template <typename C>
inline void apply_givens_left_c(C* M, usize ldm, usize row1, usize row2, RealOf<C> c, C s, usize col_start,
                                usize col_end) noexcept {
    if (col_start >= col_end) return;
    if (row2 == row1 + 1) {
        eig_detail::apply_g2_left_c(col_end - col_start, M + row1 + col_start * ldm, ldm, c, s);
        return;
    }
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
void swap_adjacent_pencil_c(C* AA, usize ldaa, C* BB, usize ldbb, C* Q, usize ldq, C* Z, usize ldz, usize n,
                            usize j) noexcept {
    using R = RealOf<C>;
    const C a11 = AA[j + j * ldaa], a22 = AA[(j + 1) + (j + 1) * ldaa], a12 = AA[j + (j + 1) * ldaa];
    const C b11 = BB[j + j * ldbb], b22 = BB[(j + 1) + (j + 1) * ldbb], b12 = BB[j + (j + 1) * ldbb];

    const C v1 = a11 * b22 - a22 * b11;
    const C v2 = a12 * b22 - b12 * a22;
    const R nv1 = keel::abs(v1), nv2 = keel::abs(v2);
    const R r_z = keel::hypot(nv2, nv1);
    if (r_z == R(0)) return;

    const R c_z = nv2 / r_z;
    const C ph_z = (nv2 > R(0)) ? (v2 / nv2) : one_val<C>();
    const C s_z = -ph_z * keel::conj(v1) / r_z;
    apply_givens_right_c(AA, ldaa, j, j + 1, c_z, s_z, 0, n);
    apply_givens_right_c(BB, ldbb, j, j + 1, c_z, s_z, 0, n);
    apply_givens_right_c(Z, ldz, j, j + 1, c_z, s_z, 0, n);

    const R a_nrm = keel::abs(AA[j + j * ldaa]) + keel::abs(AA[(j + 1) + j * ldaa]);
    const R b_nrm = keel::abs(BB[j + j * ldbb]) + keel::abs(BB[(j + 1) + j * ldbb]);
    R c_q = R(1);
    C s_q = zero_val<C>();
    if (b_nrm >= a_nrm) {
        make_givens_left_c(BB[j + j * ldbb], BB[(j + 1) + j * ldbb], c_q, s_q);
    } else {
        make_givens_left_c(AA[j + j * ldaa], AA[(j + 1) + j * ldaa], c_q, s_q);
    }
    apply_givens_left_c(AA, ldaa, j, j + 1, c_q, s_q, 0, n);
    apply_givens_left_c(BB, ldbb, j, j + 1, c_q, s_q, 0, n);
    apply_givens_left_c(Q, ldq, j, j + 1, c_q, s_q, 0, n);
    AA[(j + 1) + j * ldaa] = zero_val<C>();
    BB[(j + 1) + j * ldbb] = zero_val<C>();
}

template <typename C>
inline void swap_adjacent_pencil_c(C* AA, C* BB, C* Q, C* Z, usize n, usize j) noexcept {
    swap_adjacent_pencil_c(AA, n, BB, n, Q, n, Z, n, n, j);
}

template <typename C>
void gghrd_blocked_c(usize n, C* AA, C* BB, C* Q_adj, C* Z, Allocator* /*alloc*/) noexcept {
    using R = RealOf<C>;
    for (usize j = 0; j < n; ++j) {
        for (isize i = as<isize>(n) - 1; i >= as<isize>(j) + 2; --i) {
            const usize ui = as<usize>(i);
            if (!is_zero_val(AA[ui + j * n])) {
                R c = R(1);
                C s = zero_val<C>();
                make_givens_left_c(AA[(ui - 1) + j * n], AA[ui + j * n], c, s);
                apply_givens_left_c(AA, n, ui - 1, ui, c, s, j, n);
                apply_givens_left_c(BB, n, ui - 1, ui, c, s, ui - 1, n);
                apply_givens_right_c(Q_adj, n, ui - 1, ui, c, s, 0, n);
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
}

template <typename C>
bool hgeqz_complex_impl(usize n, C* AA, C* BB, C* Q_adj, C* Z, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n <= 1) return true;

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
                    if (Q_adj != nullptr) apply_givens_right_c(Q_adj, n, j, j + 1, c, s, 0, n);
                    BB[(j + 1) + (j + 1) * n] = zero_val<C>();
                    if (j > ilo) {
                        R cr = R(1);
                        C sr = zero_val<C>();
                        make_givens_right_c(AA[(j + 1) + (j - 1) * n], AA[(j + 1) + j * n], cr, sr);
                        apply_givens_right_c(AA, n, j - 1, j, cr, sr, 0, j + 2);
                        apply_givens_right_c(BB, n, j - 1, j, cr, sr, 0, j);
                        if (Z != nullptr) apply_givens_right_c(Z, n, j - 1, j, cr, sr, 0, n);
                        AA[(j + 1) + (j - 1) * n] = zero_val<C>();
                    }
                }
                R cr = R(1);
                C sr = zero_val<C>();
                make_givens_right_c(AA[ihi + (ihi - 1) * n], AA[ihi + ihi * n], cr, sr);
                apply_givens_right_c(AA, n, ihi - 1, ihi, cr, sr, 0, ihi + 1);
                apply_givens_right_c(BB, n, ihi - 1, ihi, cr, sr, 0, ihi);
                if (Z != nullptr) apply_givens_right_c(Z, n, ihi - 1, ihi, cr, sr, 0, n);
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
        const usize act = ihi - ilo + 1;
        const usize m1 = ihi - 1;
        const C a11 = AA[m1 + m1 * n] / BB[m1 + m1 * n];
        const C a21 = AA[ihi + m1 * n] / BB[m1 + m1 * n];
        const C a12 = (AA[m1 + ihi * n] - a11 * BB[m1 + ihi * n]) / BB[ihi + ihi * n];
        const C a22 = (AA[ihi + ihi * n] - a21 * BB[m1 + ihi * n]) / BB[ihi + ihi * n];

        C single_shift = zero_val<C>();
        if (local_iter % 15 == 0) {
            const R mag = keel::abs(a22) + keel::abs(a21) + R(1);
            const R ang = R(0.7) * as<R>(local_iter / 15);
            single_shift = a22 + keel::polar(R(0.75) * mag, ang);
        } else {
            const C half_diff = R(0.5) * (a11 - a22);
            const C disc = keel::sqrt(half_diff * half_diff + a12 * a21);
            const C r1 = a22 + half_diff + disc, r2 = a22 + half_diff - disc;
            single_shift = (keel::abs(r1 - a22) < keel::abs(r2 - a22)) ? r1 : r2;
        }

        if (act <= 64) {
            // Direct Givens sweep on small active block (unit-stride Q_adj & Z)
            {
                const C x = AA[ilo + ilo * n] - single_shift * BB[ilo + ilo * n];
                const C y = AA[(ilo + 1) + ilo * n];
                R c = R(1);
                C s = zero_val<C>();
                make_givens_left_c(x, y, c, s);
                apply_givens_left_c(AA, n, ilo, ilo + 1, c, s, ilo, n);
                apply_givens_left_c(BB, n, ilo, ilo + 1, c, s, ilo, n);
                if (Q_adj != nullptr) apply_givens_right_c(Q_adj, n, ilo, ilo + 1, c, s, 0, n);

                R cr = R(1);
                C sr = zero_val<C>();
                make_givens_right_c(BB[(ilo + 1) + ilo * n], BB[(ilo + 1) + (ilo + 1) * n], cr, sr);
                apply_givens_right_c(BB, n, ilo, ilo + 1, cr, sr, 0, ilo + 2);
                apply_givens_right_c(AA, n, ilo, ilo + 1, cr, sr, 0, linalg_detail::linalg_min(n, ilo + 3));
                if (Z != nullptr) apply_givens_right_c(Z, n, ilo, ilo + 1, cr, sr, 0, n);
                BB[(ilo + 1) + ilo * n] = zero_val<C>();
            }
            for (usize k = ilo + 1; k < ihi; ++k) {
                R c = R(1);
                C s = zero_val<C>();
                make_givens_left_c(AA[k + (k - 1) * n], AA[(k + 1) + (k - 1) * n], c, s);
                apply_givens_left_c(AA, n, k, k + 1, c, s, k - 1, n);
                apply_givens_left_c(BB, n, k, k + 1, c, s, k, n);
                if (Q_adj != nullptr) apply_givens_right_c(Q_adj, n, k, k + 1, c, s, 0, n);
                AA[(k + 1) + (k - 1) * n] = zero_val<C>();

                R cr = R(1);
                C sr = zero_val<C>();
                make_givens_right_c(BB[(k + 1) + k * n], BB[(k + 1) + (k + 1) * n], cr, sr);
                apply_givens_right_c(BB, n, k, k + 1, cr, sr, 0, k + 2);
                apply_givens_right_c(AA, n, k, k + 1, cr, sr, 0, linalg_detail::linalg_min(n, k + 3));
                if (Z != nullptr) apply_givens_right_c(Z, n, k, k + 1, cr, sr, 0, n);
                BB[(k + 1) + k * n] = zero_val<C>();
            }
        } else {
            // Windowed multi-bulge L1 chase + GEMM off-diagonal flushes
            ArenaTemp scratch = get_scratch(alloc);
            usize m_bulges = linalg_detail::linalg_min(usize{6}, act / 10);
            C shifts[6]{};
            shifts[0] = single_shift;

            if (m_bulges > 1 && (local_iter % 15 != 0)) {
                const usize ks = linalg_detail::linalg_min(2 * m_bulges, act);
                const usize k0 = ihi + 1 - ks;
                C As[144]{}, Bs[144]{};
                for (usize jc = 0; jc < ks; ++jc) {
                    for (usize ir = 0; ir < ks; ++ir) {
                        As[ir + jc * ks] = AA[(k0 + ir) + (k0 + jc) * n];
                        Bs[ir + jc * ks] = BB[(k0 + ir) + (k0 + jc) * n];
                    }
                }
                if (hgeqz_complex_impl(ks, As, Bs, static_cast<C*>(nullptr), static_cast<C*>(nullptr),
                                       scratch.allocator())) {
                    usize cnt = 0;
                    for (isize q = as<isize>(ks) - 1; q >= 0 && cnt < m_bulges; --q) {
                        const usize uq = as<usize>(q);
                        if (keel::abs(Bs[uq + uq * ks]) > b_zero_tol) {
                            shifts[cnt++] = As[uq + uq * ks] / Bs[uq + uq * ks];
                        }
                    }
                    if (cnt >= 2) {
                        m_bulges = cnt;
                    } else {
                        m_bulges = 1;
                    }
                } else {
                    m_bulges = 1;
                }
            } else {
                m_bulges = 1;
            }

            constexpr usize kWin = 60;
            usize pos[6]{};
            bool started[6]{};
            bool all_started = false;

            usize cur = ilo;
            while (cur < ihi) {
                const usize win_end = linalg_detail::linalg_min(ihi, cur + kWin - 1);
                const usize bdim = win_end - cur + 1;

                Array<C> A_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                Array<C> B_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                Array<C> Q_w_adj(bdim * bdim, zero_val<C>(), scratch.allocator());
                Array<C> Z_w(bdim * bdim, zero_val<C>(), scratch.allocator());
                copy_rect(bdim, bdim, AA + cur + cur * n, n, A_w.data(), bdim);
                copy_rect(bdim, bdim, BB + cur + cur * n, n, B_w.data(), bdim);
                for (usize i = 0; i < bdim; ++i) {
                    Q_w_adj[i + i * bdim] = one_val<C>();
                    Z_w[i + i * bdim] = one_val<C>();
                }

                for (;;) {
                    if (cur == ilo && !all_started) {
                        usize b_next = 0;
                        while (b_next < m_bulges && started[b_next]) ++b_next;
                        if (b_next < m_bulges && (b_next == 0 || pos[b_next - 1] >= ilo + 3)) {
                            started[b_next] = true;
                            pos[b_next] = ilo;
                            if (b_next + 1 == m_bulges) all_started = true;
                        }
                    }
                    if (win_end < ihi) {
                        if (all_started && pos[0] > win_end - 2) break;
                    } else {
                        if (all_started && pos[m_bulges - 1] >= ihi) break;
                    }

                    bool progressed = false;
                    for (usize b = 0; b < m_bulges; ++b) {
                        if (!started[b] || pos[b] >= ihi) continue;
                        const usize gk = pos[b];
                        if (win_end < ihi && gk > win_end - 2) continue;
                        progressed = true;

                        const usize k = gk - cur;
                        R c = R(1);
                        C s = zero_val<C>();
                        if (gk == ilo) {
                            make_givens_left_c(A_w[0] - shifts[b] * B_w[0], A_w[1], c, s);
                            apply_givens_left_c(A_w.data(), bdim, 0, 1, c, s, 0, bdim);
                            apply_givens_left_c(B_w.data(), bdim, 0, 1, c, s, 0, bdim);
                            apply_givens_right_c(Q_w_adj.data(), bdim, 0, 1, c, s, 0, bdim);
                        } else {
                            const C ak0 = A_w[k + (k - 1) * bdim];
                            const C ak1 = A_w[(k + 1) + (k - 1) * bdim];
                            make_givens_left_c(ak0, ak1, c, s);
                            apply_givens_left_c(A_w.data(), bdim, k, k + 1, c, s, k - 1, bdim);
                            apply_givens_left_c(B_w.data(), bdim, k, k + 1, c, s, k, bdim);
                            apply_givens_right_c(Q_w_adj.data(), bdim, k, k + 1, c, s, 0, bdim);
                            A_w[(k + 1) + (k - 1) * bdim] = zero_val<C>();
                        }

                        R cr = R(1);
                        C sr = zero_val<C>();
                        make_givens_right_c(B_w[(k + 1) + k * bdim], B_w[(k + 1) + (k + 1) * bdim], cr, sr);
                        apply_givens_right_c(B_w.data(), bdim, k, k + 1, cr, sr, 0, k + 2);
                        apply_givens_right_c(A_w.data(), bdim, k, k + 1, cr, sr, 0,
                                             linalg_detail::linalg_min(bdim, k + 3));
                        apply_givens_right_c(Z_w.data(), bdim, k, k + 1, cr, sr, 0, bdim);
                        B_w[(k + 1) + k * bdim] = zero_val<C>();

                        ++pos[b];
                    }
                    if (!progressed) break;
                }

                copy_rect(bdim, bdim, A_w.data(), bdim, AA + cur + cur * n, n);
                copy_rect(bdim, bdim, B_w.data(), bdim, BB + cur + cur * n, n);

                if (win_end + 1 < n) {
                    const usize n_r = n - win_end - 1;
                    Array<C> Wtmp(bdim * n_r, zero_val<C>(), scratch.allocator());
                    gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, bdim, n_r, bdim, one_val<C>(),
                         Q_w_adj.data(), bdim, AA + cur + (win_end + 1) * n, n, zero_val<C>(), Wtmp.data(), bdim);
                    copy_rect(bdim, n_r, Wtmp.data(), bdim, AA + cur + (win_end + 1) * n, n);

                    gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, bdim, n_r, bdim, one_val<C>(),
                         Q_w_adj.data(), bdim, BB + cur + (win_end + 1) * n, n, zero_val<C>(), Wtmp.data(), bdim);
                    copy_rect(bdim, n_r, Wtmp.data(), bdim, BB + cur + (win_end + 1) * n, n);
                }
                if (Q_adj != nullptr) {
                    Array<C> Wtmp(n * bdim, zero_val<C>(), scratch.allocator());
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, one_val<C>(),
                         Q_adj + cur * n, n, Q_w_adj.data(), bdim, zero_val<C>(), Wtmp.data(), n);
                    copy_rect(n, bdim, Wtmp.data(), n, Q_adj + cur * n, n);
                }
                if (cur > 0) {
                    Array<C> Wtmp(cur * bdim, zero_val<C>(), scratch.allocator());
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, cur, bdim, bdim, one_val<C>(),
                         AA + cur * n, n, Z_w.data(), bdim, zero_val<C>(), Wtmp.data(), cur);
                    copy_rect(cur, bdim, Wtmp.data(), cur, AA + cur * n, n);

                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, cur, bdim, bdim, one_val<C>(),
                         BB + cur * n, n, Z_w.data(), bdim, zero_val<C>(), Wtmp.data(), cur);
                    copy_rect(cur, bdim, Wtmp.data(), cur, BB + cur * n, n);
                }
                if (Z != nullptr) {
                    Array<C> Wtmp(n * bdim, zero_val<C>(), scratch.allocator());
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, one_val<C>(),
                         Z + cur * n, n, Z_w.data(), bdim, zero_val<C>(), Wtmp.data(), n);
                    copy_rect(n, bdim, Wtmp.data(), n, Z + cur * n, n);
                }

                if (win_end == ihi) break;
                cur = pos[m_bulges - 1] - 1;
            }
        }
    }
    if (ihi > 0) return false;

    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) {
            AA[i + j * n] = zero_val<C>();
            BB[i + j * n] = zero_val<C>();
        }
    }
    return true;
}

template <typename C>
bool qz_factor_c_strided_impl(const C* A, usize lda, const C* B, usize ldb, usize n, C* AA, usize ldaa, C* BB,
                              usize ldbb, C* Q, usize ldq, C* Z, usize ldz, Allocator* alloc) noexcept {
    if (n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    C* aa_work = AA;
    C* bb_work = BB;
    C* q_work = Q;
    C* z_work = Z;
    if (ldaa != n) aa_work = scratch.alloc_slice<C>(n * n).data();
    if (ldbb != n) bb_work = scratch.alloc_slice<C>(n * n).data();
    if (ldq != n) q_work = scratch.alloc_slice<C>(n * n).data();
    if (ldz != n) z_work = scratch.alloc_slice<C>(n * n).data();

    copy_rect(n, n, B, ldb, bb_work, n);
    copy_rect(n, n, A, lda, aa_work, n);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) z_work[i + j * n] = (i == j) ? one_val<C>() : zero_val<C>();
    }

    // Step 1: Blocked QR on B = Q_qr * R -> Q_adj = Q_qr (= Q_init^H), BB = triu(R), AA = Q_adj^H * A
    Array<C> tau(n, zero_val<C>(), scratch.allocator());
    qr_factor(n, n, bb_work, n, tau.data(), scratch.allocator());
    qr_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, n, n, n, bb_work, n, tau.data(), aa_work, n,
                scratch.allocator());
    copy_rect(n, n, bb_work, n, q_work, n);
    qr_generate(n, n, n, q_work, n, tau.data(), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) bb_work[i + j * n] = zero_val<C>();
    }

    // Step 2: Hessenberg-Triangular reduction (maintaining Q_adj = Q^H unit-stride)
    gghrd_blocked_c(n, aa_work, bb_work, q_work, z_work, scratch.allocator());

    // Step 3: Moler-Stewart complex QZ bulge-chasing
    if (!hgeqz_complex_impl(n, aa_work, bb_work, q_work, z_work, scratch.allocator())) return false;

    // Convert Q <- Q_adj^H once at the end!
    for (usize j = 0; j < n; ++j) {
        q_work[j + j * n] = keel::conj(q_work[j + j * n]);
        for (usize i = j + 1; i < n; ++i) {
            const C a_ij = keel::conj(q_work[i + j * n]);
            const C a_ji = keel::conj(q_work[j + i * n]);
            q_work[i + j * n] = a_ji;
            q_work[j + i * n] = a_ij;
        }
    }

    if (ldaa != n) copy_rect(n, n, aa_work, n, AA, ldaa);
    if (ldbb != n) copy_rect(n, n, bb_work, n, BB, ldbb);
    if (ldq != n) copy_rect(n, n, q_work, n, Q, ldq);
    if (ldz != n) copy_rect(n, n, z_work, n, Z, ldz);
    return true;
}

template <typename C>
inline bool qz_factor_c_impl(const C* A, const C* B, usize n, C* AA, C* BB, C* Q, C* Z, Allocator* alloc) noexcept {
    return qz_factor_c_strided_impl(A, n, B, n, n, AA, n, BB, n, Q, n, Z, n, alloc);
}

template <typename C>
void ordqz_complex_impl(C* AA, usize ldaa, C* BB, usize ldbb, C* Q, usize ldq, C* Z, usize ldz, usize n,
                        const u8* select, Allocator* alloc) noexcept {
    if (n <= 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> sel(n, u8{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) sel[i] = (select[i] != 0) ? u8{1} : u8{0};

    usize target = 0;
    for (usize i = 0; i < n; ++i) {
        if (sel[i] != 0) {
            for (usize j = i; j > target; --j) {
                swap_adjacent_pencil_c(AA, ldaa, BB, ldbb, Q, ldq, Z, ldz, n, j - 1);
                keel::swap(sel[j], sel[j - 1]);
            }
            ++target;
        }
    }
}

template <typename C>
void qz_eigenvectors_c_impl(const C* AA, usize ldaa, const C* BB, usize ldbb, const C* Z, usize ldz, usize n, C* V,
                            usize ldv, C* evals, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;

    R a_max = R(0), b_max = R(0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            a_max = linalg_detail::linalg_max(a_max, keel::abs(AA[i + j * ldaa]));
            b_max = linalg_detail::linalg_max(b_max, keel::abs(BB[i + j * ldbb]));
        }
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
        C alpha = AA[k + k * ldaa], beta = BB[k + k * ldbb];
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
            for (usize j = ui + 1; j <= k; ++j) {
                sum += (beta * AA[ui + j * ldaa] - alpha * BB[ui + j * ldbb]) * Y[j + k * n];
            }
            C denom = beta * AA[ui + ui * ldaa] - alpha * BB[ui + ui * ldbb];
            if (keel::abs(denom) <= back_tol && keel::abs(sum) <= back_tol * max_y) {
                Y[ui + k * n] = zero_val<C>();
            } else {
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                Y[ui + k * n] = -sum / denom;
                max_y = linalg_detail::linalg_max(max_y, keel::abs(Y[ui + k * n]));
            }
        }
    }

    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), Z, ldz, Y.data(), n, zero_val<C>(),
         V, ldv);
    for (usize k = 0; k < n; ++k) {
        const C alpha = AA[k + k * ldaa], beta = BB[k + k * ldbb];
        if (keel::abs(beta) > b_zero_tol) {
            evals[k] = alpha / beta;
        } else if (keel::abs(alpha) > a_zero_tol) {
            evals[k] = C(Limits<R>::infinity(), R(0));
        } else {
            evals[k] = C(Limits<R>::quiet_nan(), R(0));
        }
        const R nrm = nrm2(n, V + k * ldv);
        if (nrm > R(0)) scal(n, R(1) / nrm, V + k * ldv);
    }
}

template <typename C>
void qz_left_eigenvectors_c_impl(const C* AA, usize ldaa, const C* BB, usize ldbb, const C* Q, usize ldq, usize n,
                                 C* W, usize ldw, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return;

    R a_max = R(0), b_max = R(0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            a_max = linalg_detail::linalg_max(a_max, keel::abs(AA[i + j * ldaa]));
            b_max = linalg_detail::linalg_max(b_max, keel::abs(BB[i + j * ldbb]));
        }
    }
    const R eps = Limits<R>::kEpsilon;
    const R ab_scale = linalg_detail::linalg_max(R(1), linalg_detail::linalg_max(a_max, b_max));
    const R back_tol = R(64) * as<R>(n) * eps * ab_scale;
    const R smin = linalg_detail::linalg_max(eps * ab_scale, Limits<R>::kMinPositive * (as<R>(n) / eps));

    ArenaTemp scratch = get_scratch(alloc);
    Array<C> U(n * n, zero_val<C>(), scratch.allocator());

    for (usize k = 0; k < n; ++k) {
        C alpha = AA[k + k * ldaa], beta = BB[k + k * ldbb];
        const R ps = linalg_detail::linalg_max(keel::abs(alpha), keel::abs(beta));
        if (ps > R(0)) {
            alpha /= ps;
            beta /= ps;
        }
        U[k + k * n] = one_val<C>();
        R max_u = R(1);
        for (usize j = k + 1; j < n; ++j) {
            C sum = zero_val<C>();
            for (usize i = k; i < j; ++i) {
                sum += keel::conj(U[i + k * n]) * (beta * AA[i + j * ldaa] - alpha * BB[i + j * ldbb]);
            }
            C denom = beta * AA[j + j * ldaa] - alpha * BB[j + j * ldbb];
            if (keel::abs(denom) <= back_tol && keel::abs(sum) <= back_tol * max_u) {
                U[j + k * n] = zero_val<C>();
            } else {
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                U[j + k * n] = keel::conj(-sum / denom);
                max_u = linalg_detail::linalg_max(max_u, keel::abs(U[j + k * n]));
            }
        }
    }

    gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), Q, ldq, U.data(), n,
         zero_val<C>(), W, ldw);
    for (usize k = 0; k < n; ++k) {
        const R nrm = nrm2(n, W + k * ldw);
        if (nrm > R(0)) scal(n, R(1) / nrm, W + k * ldw);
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
inline void apply_h3_left_r(R* M, usize n, usize r0, usize c_start, usize c_end, R tau, R v0, R v1, R v2) noexcept {
    if (tau == R(0) || c_start >= c_end) return;
    eig_detail::apply_h3_left(c_end - c_start, M + r0 + c_start * n, n, tau, v0, v1, v2);
}

template <typename R>
inline void apply_h3_right_r(R* M, usize n, usize c0, usize r_end, R tau, R v0, R v1, R v2) noexcept {
    if (tau == R(0) || r_end == 0) return;
    eig_detail::apply_h3_right(r_end, M + c0 * n, M + (c0 + 1) * n, M + (c0 + 2) * n, tau, v0, v1, v2);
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
void gghrd_blocked_r(usize n, R* AA, R* BB, R* Q_adj, R* Z, Allocator* /*alloc*/) noexcept {
    for (usize j = 0; j + 2 < n; ++j) {
        for (usize i = n - 1; i >= j + 2; --i) {
            const R r = keel::hypot(AA[(i - 1) + j * n], AA[i + j * n]);
            if (r > R(0)) {
                const R c = AA[(i - 1) + j * n] / r, s = AA[i + j * n] / r;
                apply_g2_left_r(AA, n, i - 1, j, c, s);
                apply_g2_left_r(BB, n, i - 1, i - 1, c, s);
                apply_g2_right_r(Q_adj, n, i - 1, n, c, s);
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
}

template <typename R>
bool hgeqz_real_impl(usize n, R* AA, R* BB, R* Q_adj, R* Z, Allocator* alloc) noexcept {
    if (n <= 1) return true;

    const R eps = Limits<R>::kEpsilon;
    R anorm = R(0), bnorm = R(0);
    for (usize i = 0; i < n * n; ++i) {
        anorm = linalg_detail::linalg_max(anorm, keel::abs(AA[i]));
        bnorm = linalg_detail::linalg_max(bnorm, keel::abs(BB[i]));
    }
    const R atol = R(4) * eps * linalg_detail::linalg_max(R(1), anorm * as<R>(n));
    const R btol = R(4) * eps * linalg_detail::linalg_max(R(1), bnorm * as<R>(n));

    isize ihi = as<isize>(n) - 1;
    usize iter = 0, local_iter = 0;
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
            local_iter = 0;
            continue;
        }
        if (ilo + 1 == ihi) {
            if (BB[uihi + uilo * n] != R(0)) {
                const R rb = keel::hypot(BB[uihi + uilo * n], BB[uihi + uihi * n]);
                const R cr = BB[uihi + uihi * n] / rb, sr = -BB[uihi + uilo * n] / rb;
                apply_g2_right_r(BB, n, uilo, uihi + 1, cr, sr);
                apply_g2_right_r(AA, n, uilo, uihi + 1, cr, sr);
                if (Z != nullptr) apply_g2_right_r(Z, n, uilo, n, cr, sr);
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
                if (Z != nullptr) apply_g2_right_r(Z, n, uilo, n, cr, sr);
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
                if (Q_adj != nullptr) apply_g2_right_r(Q_adj, n, uilo, n, cl, sl);
                AA[uihi + uilo * n] = R(0);
                BB[uihi + uilo * n] = R(0);
            }
            ihi -= 2;
            local_iter = 0;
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
                    if (Q_adj != nullptr) apply_g2_right_r(Q_adj, n, j, n, cl, sl);
                    BB[(j + 1) + (j + 1) * n] = R(0);
                    if (j > uilo) {
                        const R rr = keel::hypot(AA[(j + 1) + (j - 1) * n], AA[(j + 1) + j * n]);
                        const R cr = (rr > R(0)) ? (AA[(j + 1) + j * n] / rr) : R(1);
                        const R sr = (rr > R(0)) ? (-AA[(j + 1) + (j - 1) * n] / rr) : R(0);
                        apply_g2_right_r(AA, n, j - 1, j + 2, cr, sr);
                        apply_g2_right_r(BB, n, j - 1, j, cr, sr);
                        if (Z != nullptr) apply_g2_right_r(Z, n, j - 1, n, cr, sr);
                        AA[(j + 1) + (j - 1) * n] = R(0);
                    }
                }
                const R rr = keel::hypot(AA[uihi + (uihi - 1) * n], AA[uihi + uihi * n]);
                const R cr = (rr > R(0)) ? (AA[uihi + uihi * n] / rr) : R(1);
                const R sr = (rr > R(0)) ? (-AA[uihi + (uihi - 1) * n] / rr) : R(0);
                apply_g2_right_r(AA, n, uihi - 1, uihi + 1, cr, sr);
                apply_g2_right_r(BB, n, uihi - 1, uihi, cr, sr);
                if (Z != nullptr) apply_g2_right_r(Z, n, uihi - 1, n, cr, sr);
                AA[uihi + (uihi - 1) * n] = R(0);
                --ihi;
                zero_b = true;
                local_iter = 0;
                break;
            }
        }
        if (zero_b) continue;

        ++iter;
        ++local_iter;
        const usize act = uihi - uilo + 1;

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
        R single_tr = n00 + n11;
        R single_det = n00 * n11 - n01 * n10;
        if (local_iter % 15 == 0) {
            const R ad = keel::abs(n10) + keel::abs(AA[p1 + p0 * n] * inv_01);
            single_tr = R(2) * (n11 + R(0.75) * ad);
            single_det = (n11 + R(0.75) * ad) * (n11 + R(0.75) * ad) - R(0.4375) * ad * ad;
        }

        if (act <= 64) {
            const R b00 = BB[uilo + uilo * n], b01 = BB[uilo + (uilo + 1) * n],
                    b11 = BB[(uilo + 1) + (uilo + 1) * n];
            const R m00 = AA[uilo + uilo * n] / b00, m10 = AA[(uilo + 1) + uilo * n] / b00;
            const R m01 = (AA[uilo + (uilo + 1) * n] - m00 * b01) / b11;
            const R m11 = (AA[(uilo + 1) + (uilo + 1) * n] - m10 * b01) / b11;
            const R m21 = AA[(uilo + 2) + (uilo + 1) * n] / b11;

            R v0 = m00 * m00 - single_tr * m00 + single_det + m01 * m10;
            R v1 = m10 * (m00 + m11 - single_tr);
            R v2 = m10 * m21;

            for (usize k = uilo; k + 1 < uihi; ++k) {
                R tau_h = R(0), u0 = R(0), u1 = R(0), u2 = R(0);
                h3_gen_r(v0, v1, v2, tau_h, u0, u1, u2);
                apply_h3_left_r(AA, n, k, (k > uilo ? k - 1 : uilo), n, tau_h, u0, u1, u2);
                apply_h3_left_r(BB, n, k, k, n, tau_h, u0, u1, u2);
                if (Q_adj != nullptr) apply_h3_right_r(Q_adj, n, k, n, tau_h, u0, u1, u2);
                if (k > uilo) {
                    AA[(k + 1) + (k - 1) * n] = R(0);
                    AA[(k + 2) + (k - 1) * n] = R(0);
                }

                R tr3 = R(0), w2 = R(0), w1 = R(0), w0 = R(0);
                h3_gen_r(BB[(k + 2) + (k + 2) * n], BB[(k + 2) + (k + 1) * n], BB[(k + 2) + k * n], tr3, w2, w1, w0);
                const usize r_end_a = linalg_detail::linalg_min(uihi, k + 3) + 1;
                apply_h3_right_r(BB, n, k, k + 3, tr3, w0, w1, w2);
                apply_h3_right_r(AA, n, k, r_end_a, tr3, w0, w1, w2);
                if (Z != nullptr) apply_h3_right_r(Z, n, k, n, tr3, w0, w1, w2);
                BB[(k + 2) + k * n] = R(0);
                BB[(k + 2) + (k + 1) * n] = R(0);

                const R rb = keel::hypot(BB[(k + 1) + k * n], BB[(k + 1) + (k + 1) * n]);
                if (rb > R(0)) {
                    const R cr = BB[(k + 1) + (k + 1) * n] / rb, sr = -BB[(k + 1) + k * n] / rb;
                    apply_g2_right_r(BB, n, k, k + 2, cr, sr);
                    apply_g2_right_r(AA, n, k, r_end_a, cr, sr);
                    if (Z != nullptr) apply_g2_right_r(Z, n, k, n, cr, sr);
                    BB[(k + 1) + k * n] = R(0);
                }

                if (k + 2 < uihi) {
                    v0 = AA[(k + 1) + k * n];
                    v1 = AA[(k + 2) + k * n];
                    v2 = (k + 3 <= uihi) ? AA[(k + 3) + k * n] : R(0);
                }
            }
            {
                const usize k = uihi - 1;
                const R rl = keel::hypot(AA[k + (k - 1) * n], AA[(k + 1) + (k - 1) * n]);
                if (rl > R(0)) {
                    const R cl = AA[k + (k - 1) * n] / rl, sl = AA[(k + 1) + (k - 1) * n] / rl;
                    apply_g2_left_r(AA, n, k, k - 1, cl, sl);
                    apply_g2_left_r(BB, n, k, k, cl, sl);
                    if (Q_adj != nullptr) apply_g2_right_r(Q_adj, n, k, n, cl, sl);
                    AA[(k + 1) + (k - 1) * n] = R(0);

                    const R rb = keel::hypot(BB[(k + 1) + k * n], BB[(k + 1) + (k + 1) * n]);
                    if (rb > R(0)) {
                        const R cr = BB[(k + 1) + (k + 1) * n] / rb, sr = -BB[(k + 1) + k * n] / rb;
                        apply_g2_right_r(BB, n, k, k + 2, cr, sr);
                        apply_g2_right_r(AA, n, k, uihi + 1, cr, sr);
                        if (Z != nullptr) apply_g2_right_r(Z, n, k, n, cr, sr);
                        BB[(k + 1) + k * n] = R(0);
                    }
                }
            }
        } else {
            // Windowed multi-bulge real QZ chase + GEMM off-diagonal flushes
            ArenaTemp scratch = get_scratch(alloc);
            usize m_bulges = linalg_detail::linalg_min(usize{4}, act / 14);
            R tr_sh[4]{}, det_sh[4]{};
            tr_sh[0] = single_tr;
            det_sh[0] = single_det;

            if (m_bulges > 1 && (local_iter % 15 != 0)) {
                const usize ks = linalg_detail::linalg_min(2 * m_bulges + 2, act);
                const usize k0 = uihi + 1 - ks;
                R As[100]{}, Bs[100]{};
                for (usize jc = 0; jc < ks; ++jc) {
                    for (usize ir = 0; ir < ks; ++ir) {
                        As[ir + jc * ks] = AA[(k0 + ir) + (k0 + jc) * n];
                        Bs[ir + jc * ks] = BB[(k0 + ir) + (k0 + jc) * n];
                    }
                }
                if (hgeqz_real_impl(ks, As, Bs, static_cast<R*>(nullptr), static_cast<R*>(nullptr),
                                    scratch.allocator())) {
                    usize cnt = 0;
                    bool has_pending = false;
                    R pending_lam = R(0);
                    isize q = as<isize>(ks) - 1;
                    while (q >= 0 && cnt < m_bulges) {
                        const usize uq = as<usize>(q);
                        if (q >= 1 && As[uq + (uq - 1) * ks] != R(0)) {
                            const usize q0 = uq - 1, q1 = uq;
                            const R sb00 = Bs[q0 + q0 * ks], sb01 = Bs[q0 + q1 * ks], sb11 = Bs[q1 + q1 * ks];
                            if (keel::abs(sb00) > btol && keel::abs(sb11) > btol) {
                                const R sa00 = As[q0 + q0 * ks], sa01 = As[q0 + q1 * ks];
                                const R sa10 = As[q1 + q0 * ks], sa11 = As[q1 + q1 * ks];
                                const R m00 = sa00 / sb00, m10 = sa10 / sb00;
                                const R m01 = (sa01 - m00 * sb01) / sb11;
                                const R m11 = (sa11 - m10 * sb01) / sb11;
                                tr_sh[cnt] = m00 + m11;
                                det_sh[cnt] = m00 * m11 - m01 * m10;
                                ++cnt;
                            }
                            q -= 2;
                        } else {
                            if (keel::abs(Bs[uq + uq * ks]) > btol) {
                                const R lam = As[uq + uq * ks] / Bs[uq + uq * ks];
                                if (!has_pending) {
                                    pending_lam = lam;
                                    has_pending = true;
                                } else {
                                    tr_sh[cnt] = pending_lam + lam;
                                    det_sh[cnt] = pending_lam * lam;
                                    ++cnt;
                                    has_pending = false;
                                }
                            }
                            q -= 1;
                        }
                    }
                    if (cnt >= 1) {
                        m_bulges = cnt;
                    } else {
                        m_bulges = 1;
                    }
                } else {
                    m_bulges = 1;
                }
            } else {
                m_bulges = 1;
            }

            constexpr usize kWin = 60;
            usize pos[4]{};
            bool started[4]{};
            bool all_started = false;

            usize cur = uilo;
            while (cur < uihi) {
                const usize win_end = linalg_detail::linalg_min(uihi, cur + kWin - 1);
                const usize bdim = win_end - cur + 1;

                Array<R> A_w(bdim * bdim, R(0), scratch.allocator());
                Array<R> B_w(bdim * bdim, R(0), scratch.allocator());
                Array<R> Q_w_adj(bdim * bdim, R(0), scratch.allocator());
                Array<R> Z_w(bdim * bdim, R(0), scratch.allocator());
                copy_rect(bdim, bdim, AA + cur + cur * n, n, A_w.data(), bdim);
                copy_rect(bdim, bdim, BB + cur + cur * n, n, B_w.data(), bdim);
                for (usize i = 0; i < bdim; ++i) {
                    Q_w_adj[i + i * bdim] = R(1);
                    Z_w[i + i * bdim] = R(1);
                }

                for (;;) {
                    if (cur == uilo && !all_started) {
                        usize b_next = 0;
                        while (b_next < m_bulges && started[b_next]) ++b_next;
                        if (b_next < m_bulges && (b_next == 0 || pos[b_next - 1] >= uilo + 4)) {
                            started[b_next] = true;
                            pos[b_next] = uilo;
                            if (b_next + 1 == m_bulges) all_started = true;
                        }
                    }
                    if (win_end < uihi) {
                        if (all_started && pos[0] > win_end - 3) break;
                    } else {
                        if (all_started && pos[m_bulges - 1] >= uihi) break;
                    }

                    bool progressed = false;
                    for (usize b = 0; b < m_bulges; ++b) {
                        if (!started[b] || pos[b] >= uihi) continue;
                        const usize gk = pos[b];
                        if (win_end < uihi && gk > win_end - 3) continue;
                        progressed = true;

                        const usize k = gk - cur;
                        if (gk == uihi - 1) {
                            const R rl = keel::hypot(A_w[k + (k - 1) * bdim], A_w[(k + 1) + (k - 1) * bdim]);
                            if (rl > R(0)) {
                                const R cl = A_w[k + (k - 1) * bdim] / rl, sl = A_w[(k + 1) + (k - 1) * bdim] / rl;
                                apply_g2_left_r(A_w.data(), bdim, k, k - 1, cl, sl);
                                apply_g2_left_r(B_w.data(), bdim, k, k, cl, sl);
                                apply_g2_right_r(Q_w_adj.data(), bdim, k, bdim, cl, sl);
                                A_w[(k + 1) + (k - 1) * bdim] = R(0);

                                const R rb = keel::hypot(B_w[(k + 1) + k * bdim], B_w[(k + 1) + (k + 1) * bdim]);
                                if (rb > R(0)) {
                                    const R cr = B_w[(k + 1) + (k + 1) * bdim] / rb;
                                    const R sr = -B_w[(k + 1) + k * bdim] / rb;
                                    apply_g2_right_r(B_w.data(), bdim, k, k + 2, cr, sr);
                                    apply_g2_right_r(A_w.data(), bdim, k, bdim, cr, sr);
                                    apply_g2_right_r(Z_w.data(), bdim, k, bdim, cr, sr);
                                    B_w[(k + 1) + k * bdim] = R(0);
                                }
                            }
                        } else {
                            R v0 = R(0), v1 = R(0), v2 = R(0);
                            if (gk == uilo) {
                                const R b00 = B_w[0 + 0 * bdim], b01 = B_w[0 + 1 * bdim], b11 = B_w[1 + 1 * bdim];
                                const R m00 = A_w[0 + 0 * bdim] / b00, m10 = A_w[1 + 0 * bdim] / b00;
                                const R m01 = (A_w[0 + 1 * bdim] - m00 * b01) / b11;
                                const R m11 = (A_w[1 + 1 * bdim] - m10 * b01) / b11;
                                const R m21 = A_w[2 + 1 * bdim] / b11;
                                v0 = m00 * m00 - tr_sh[b] * m00 + det_sh[b] + m01 * m10;
                                v1 = m10 * (m00 + m11 - tr_sh[b]);
                                v2 = m10 * m21;
                            } else {
                                v0 = A_w[k + (k - 1) * bdim];
                                v1 = A_w[(k + 1) + (k - 1) * bdim];
                                v2 = A_w[(k + 2) + (k - 1) * bdim];
                            }

                            R tau_h = R(0), u0 = R(0), u1 = R(0), u2 = R(0);
                            h3_gen_r(v0, v1, v2, tau_h, u0, u1, u2);
                            apply_h3_left_r(A_w.data(), bdim, k, (gk > uilo ? k - 1 : 0), bdim, tau_h, u0, u1, u2);
                            apply_h3_left_r(B_w.data(), bdim, k, k, bdim, tau_h, u0, u1, u2);
                            apply_h3_right_r(Q_w_adj.data(), bdim, k, bdim, tau_h, u0, u1, u2);
                            if (gk > uilo) {
                                A_w[(k + 1) + (k - 1) * bdim] = R(0);
                                A_w[(k + 2) + (k - 1) * bdim] = R(0);
                            }

                            R tr3 = R(0), w2 = R(0), w1 = R(0), w0 = R(0);
                            h3_gen_r(B_w[(k + 2) + (k + 2) * bdim], B_w[(k + 2) + (k + 1) * bdim],
                                     B_w[(k + 2) + k * bdim], tr3, w2, w1, w0);
                            const usize r_end_a = linalg_detail::linalg_min(bdim, k + 4);
                            apply_h3_right_r(B_w.data(), bdim, k, k + 3, tr3, w0, w1, w2);
                            apply_h3_right_r(A_w.data(), bdim, k, r_end_a, tr3, w0, w1, w2);
                            apply_h3_right_r(Z_w.data(), bdim, k, bdim, tr3, w0, w1, w2);
                            B_w[(k + 2) + k * bdim] = R(0);
                            B_w[(k + 2) + (k + 1) * bdim] = R(0);

                            const R rb = keel::hypot(B_w[(k + 1) + k * bdim], B_w[(k + 1) + (k + 1) * bdim]);
                            if (rb > R(0)) {
                                const R cr = B_w[(k + 1) + (k + 1) * bdim] / rb;
                                const R sr = -B_w[(k + 1) + k * bdim] / rb;
                                apply_g2_right_r(B_w.data(), bdim, k, k + 2, cr, sr);
                                apply_g2_right_r(A_w.data(), bdim, k, r_end_a, cr, sr);
                                apply_g2_right_r(Z_w.data(), bdim, k, bdim, cr, sr);
                                B_w[(k + 1) + k * bdim] = R(0);
                            }
                        }
                        ++pos[b];
                    }
                    if (!progressed) break;
                }

                copy_rect(bdim, bdim, A_w.data(), bdim, AA + cur + cur * n, n);
                copy_rect(bdim, bdim, B_w.data(), bdim, BB + cur + cur * n, n);

                if (win_end + 1 < n) {
                    const usize n_r = n - win_end - 1;
                    Array<R> Wtmp(bdim * n_r, R(0), scratch.allocator());
                    gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, bdim, n_r, bdim, R(1), Q_w_adj.data(),
                         bdim, AA + cur + (win_end + 1) * n, n, R(0), Wtmp.data(), bdim);
                    copy_rect(bdim, n_r, Wtmp.data(), bdim, AA + cur + (win_end + 1) * n, n);

                    gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, bdim, n_r, bdim, R(1), Q_w_adj.data(),
                         bdim, BB + cur + (win_end + 1) * n, n, R(0), Wtmp.data(), bdim);
                    copy_rect(bdim, n_r, Wtmp.data(), bdim, BB + cur + (win_end + 1) * n, n);
                }
                if (Q_adj != nullptr) {
                    Array<R> Wtmp(n * bdim, R(0), scratch.allocator());
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, R(1), Q_adj + cur * n, n,
                         Q_w_adj.data(), bdim, R(0), Wtmp.data(), n);
                    copy_rect(n, bdim, Wtmp.data(), n, Q_adj + cur * n, n);
                }
                if (cur > 0) {
                    Array<R> Wtmp(cur * bdim, R(0), scratch.allocator());
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, cur, bdim, bdim, R(1), AA + cur * n, n,
                         Z_w.data(), bdim, R(0), Wtmp.data(), cur);
                    copy_rect(cur, bdim, Wtmp.data(), cur, AA + cur * n, n);

                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, cur, bdim, bdim, R(1), BB + cur * n, n,
                         Z_w.data(), bdim, R(0), Wtmp.data(), cur);
                    copy_rect(cur, bdim, Wtmp.data(), cur, BB + cur * n, n);
                }
                if (Z != nullptr) {
                    Array<R> Wtmp(n * bdim, R(0), scratch.allocator());
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, bdim, bdim, R(1), Z + cur * n, n,
                         Z_w.data(), bdim, R(0), Wtmp.data(), n);
                    copy_rect(n, bdim, Wtmp.data(), n, Z + cur * n, n);
                }

                if (win_end == uihi) break;
                cur = pos[m_bulges - 1] - 1;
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
bool qz_real_strided_impl(const R* A, usize lda, const R* B, usize ldb, usize n, R* AA, usize ldaa, R* BB, usize ldbb,
                          R* Q, usize ldq, R* Z, usize ldz, Allocator* alloc) noexcept {
    if (n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    R* aa_work = AA;
    R* bb_work = BB;
    R* q_work = Q;
    R* z_work = Z;
    if (ldaa != n) aa_work = scratch.alloc_slice<R>(n * n).data();
    if (ldbb != n) bb_work = scratch.alloc_slice<R>(n * n).data();
    if (ldq != n) q_work = scratch.alloc_slice<R>(n * n).data();
    if (ldz != n) z_work = scratch.alloc_slice<R>(n * n).data();

    copy_rect(n, n, B, ldb, bb_work, n);
    copy_rect(n, n, A, lda, aa_work, n);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) z_work[i + j * n] = (i == j) ? R(1) : R(0);
    }

    Array<R> tau(n, R(0), scratch.allocator());
    qr_factor(n, n, bb_work, n, tau.data(), scratch.allocator());
    qr_multiply(MatrixSide::Left, MatrixTranspose::Trans, n, n, n, bb_work, n, tau.data(), aa_work, n,
                scratch.allocator());
    copy_rect(n, n, bb_work, n, q_work, n);
    qr_generate(n, n, n, q_work, n, tau.data(), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) bb_work[i + j * n] = R(0);
    }

    // Step 2: Hessenberg-Triangular reduction (maintaining Q_adj = Q^T unit-stride)
    gghrd_blocked_r(n, aa_work, bb_work, q_work, z_work, scratch.allocator());

    // Step 3: Real Moler-Stewart double-shift QZ
    if (!hgeqz_real_impl(n, aa_work, bb_work, q_work, z_work, scratch.allocator())) return false;

    // Transpose Q <- Q_adj^T once at the end!
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) keel::swap(q_work[i + j * n], q_work[j + i * n]);
    }

    if (ldaa != n) copy_rect(n, n, aa_work, n, AA, ldaa);
    if (ldbb != n) copy_rect(n, n, bb_work, n, BB, ldbb);
    if (ldq != n) copy_rect(n, n, q_work, n, Q, ldq);
    if (ldz != n) copy_rect(n, n, z_work, n, Z, ldz);
    return true;
}

template <typename R>
inline bool qz_real_impl(const R* A, const R* B, usize n, R* AA, R* BB, R* Q, R* Z, Allocator* alloc) noexcept {
    return qz_real_strided_impl(A, n, B, n, n, AA, n, BB, n, Q, n, Z, n, alloc);
}

template <typename R>
void tgexc_swap_real(R* AA, usize ldaa, R* BB, usize ldbb, R* Q, usize ldq, R* Z, usize ldz, usize n, usize j1,
                     usize n1, usize n2) noexcept {
    if (n1 == 0 || n2 == 0) return;
    const usize m = n1 + n2;
    const usize nv = n1 * n2;

    R Mat[64]{};
    R rhs[8]{};
    const usize K = 2 * nv;
    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) {
            const usize row = r + c * n1;
            rhs[row] = -AA[(j1 + r) + (j1 + n1 + c) * ldaa];
            rhs[nv + row] = -BB[(j1 + r) + (j1 + n1 + c) * ldbb];
            for (usize p = 0; p < n1; ++p) {
                Mat[row + (p + c * n1) * K] += AA[(j1 + r) + (j1 + p) * ldaa];
                Mat[(nv + row) + (p + c * n1) * K] += BB[(j1 + r) + (j1 + p) * ldbb];
            }
            for (usize q = 0; q < n2; ++q) {
                Mat[row + (nv + r + q * n1) * K] -= AA[(j1 + n1 + q) + (j1 + n1 + c) * ldaa];
                Mat[(nv + row) + (nv + r + q * n1) * K] -= BB[(j1 + n1 + q) + (j1 + n1 + c) * ldbb];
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
                sa += QL_loc[r + i * m] * AA[(j1 + r) + j * ldaa];
                sb += QL_loc[r + i * m] * BB[(j1 + r) + j * ldbb];
                sq += QL_loc[r + i * m] * Q[(j1 + r) + j * ldq];
            }
            tmpA[i] = sa;
            tmpB[i] = sb;
            tmpQ[i] = sq;
        }
        for (usize i = 0; i < m; ++i) {
            AA[(j1 + i) + j * ldaa] = tmpA[i];
            BB[(j1 + i) + j * ldbb] = tmpB[i];
            Q[(j1 + i) + j * ldq] = tmpQ[i];
        }
    }
    R tmpZ[4]{};
    for (usize i = 0; i < n; ++i) {
        for (usize j = 0; j < m; ++j) {
            R sa = R(0), sb = R(0), sz = R(0);
            for (usize c = 0; c < m; ++c) {
                sa += AA[i + (j1 + c) * ldaa] * QZ_loc[c + j * m];
                sb += BB[i + (j1 + c) * ldbb] * QZ_loc[c + j * m];
                sz += Z[i + (j1 + c) * ldz] * QZ_loc[c + j * m];
            }
            tmpA[j] = sa;
            tmpB[j] = sb;
            tmpZ[j] = sz;
        }
        for (usize j = 0; j < m; ++j) {
            AA[i + (j1 + j) * ldaa] = tmpA[j];
            BB[i + (j1 + j) * ldbb] = tmpB[j];
            Z[i + (j1 + j) * ldz] = tmpZ[j];
        }
    }

    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) {
            AA[(j1 + n2 + r) + (j1 + c) * ldaa] = R(0);
            BB[(j1 + n2 + r) + (j1 + c) * ldbb] = R(0);
        }
    }
    auto tri_b = [&](usize b0, usize bsz) noexcept {
        if (bsz != 2) return;
        const R rb = keel::hypot(BB[b0 + b0 * ldbb], BB[(b0 + 1) + b0 * ldbb]);
        if (rb > R(0)) {
            const R c = BB[b0 + b0 * ldbb] / rb, s = BB[(b0 + 1) + b0 * ldbb] / rb;
            rot(n, AA + b0, as<isize>(ldaa), AA + (b0 + 1), as<isize>(ldaa), c, s);
            rot(n, BB + b0, as<isize>(ldbb), BB + (b0 + 1), as<isize>(ldbb), c, s);
            rot(n, Q + b0, as<isize>(ldq), Q + (b0 + 1), as<isize>(ldq), c, s);
            BB[(b0 + 1) + b0 * ldbb] = R(0);
        }
    };
    tri_b(j1, n2);
    tri_b(j1 + n2, n1);
}

template <typename R>
void ordqz_real_impl(R* AA, usize ldaa, R* BB, usize ldbb, R* Q, usize ldq, R* Z, usize ldz, usize n,
                     const u8* select, Allocator* alloc) noexcept {
    if (n <= 1) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> sel(n, u8{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) sel[i] = (select[i] != 0) ? u8{1} : u8{0};

    usize here = 0;
    usize k = 0;
    while (k < n) {
        const usize nbf = (k + 1 < n && AA[(k + 1) + k * ldaa] != R(0)) ? 2 : 1;
        const bool want = (sel[k] != 0) || (nbf == 2 && sel[k + 1] != 0);
        if (want) {
            usize cur = k;
            while (cur > here) {
                const usize prev_len = (cur >= 2 && AA[(cur - 1) + (cur - 2) * ldaa] != R(0)) ? 2 : 1;
                const usize prev = cur - prev_len;
                tgexc_swap_real(AA, ldaa, BB, ldbb, Q, ldq, Z, ldz, n, prev, prev_len, nbf);
                cur = prev;
            }
            here += nbf;
        }
        k += nbf;
    }
}

template <typename R>
void qz_real_eigenvectors_impl(const R* AA, usize ldaa, const R* BB, usize ldbb, const R* Z, usize ldz, usize n,
                               Complex<R>* V, usize ldv, Complex<R>* evals, Allocator* alloc) noexcept {
    using C = Complex<R>;
    if (n == 0) return;

    R a_max = R(0), b_max = R(0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            a_max = linalg_detail::linalg_max(a_max, keel::abs(AA[i + j * ldaa]));
            b_max = linalg_detail::linalg_max(b_max, keel::abs(BB[i + j * ldbb]));
        }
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
        if (k + 1 < n && AA[(k + 1) + k * ldaa] != R(0)) {
            // 2x2 complex conjugate generalized eigenvalue block
            const R a00 = AA[k + k * ldaa], a01 = AA[k + (k + 1) * ldaa], a10 = AA[(k + 1) + k * ldaa],
                    a11 = AA[(k + 1) + (k + 1) * ldaa];
            const R b00 = BB[k + k * ldbb], b01 = BB[k + (k + 1) * ldbb], b11 = BB[(k + 1) + (k + 1) * ldbb];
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
                for (usize j = ui + 1; j <= k + 1; ++j) {
                    sum += (beta * AA[ui + j * ldaa] - alpha * BB[ui + j * ldbb]) * Y[j + k * n];
                }
                C denom = beta * AA[ui + ui * ldaa] - alpha * BB[ui + ui * ldbb];
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                Y[ui + k * n] = -sum / denom;
            }
            for (usize i = 0; i <= k + 1; ++i) Y[i + (k + 1) * n] = keel::conj(Y[i + k * n]);
            k += 2;
        } else {
            C alpha(AA[k + k * ldaa], R(0)), beta(BB[k + k * ldbb], R(0));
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
                for (usize j = ui + 1; j <= k; ++j) {
                    sum += (beta * AA[ui + j * ldaa] - alpha * BB[ui + j * ldbb]) * Y[j + k * n];
                }
                C denom = beta * AA[ui + ui * ldaa] - alpha * BB[ui + ui * ldbb];
                if (keel::abs(denom) < smin) denom = C(smin, R(0));
                Y[ui + k * n] = -sum / denom;
            }
            k += 1;
        }
    }

    Array<C> Zc(n * n, zero_val<C>(), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) Zc[i + j * n] = C(Z[i + j * ldz], R(0));
    }
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), Zc.data(), n, Y.data(), n,
         zero_val<C>(), V, ldv);
    for (usize j = 0; j < n; ++j) {
        const R nrm = nrm2(n, V + j * ldv);
        if (nrm > R(0)) scal(n, R(1) / nrm, V + j * ldv);
    }
}

} // namespace

namespace lapack {

template <RealScalar R>
bool qz_real(
    usize n,
    const R* a,
    usize lda,
    const R* b,
    usize ldb,
    R* aa,
    usize ldaa,
    R* bb,
    usize ldbb,
    R* q,
    usize ldq,
    R* z,
    usize ldz,
    Allocator* alloc
) {
    return qz_real_strided_impl(a, lda, b, ldb, n, aa, ldaa, bb, ldbb, q, ldq, z, ldz, alloc);
}

template <RealScalar R>
void ordqz_real(
    usize n,
    R* aa,
    usize ldaa,
    R* bb,
    usize ldbb,
    R* q,
    usize ldq,
    R* z,
    usize ldz,
    const u8* select,
    Allocator* alloc
) {
    ordqz_real_impl(aa, ldaa, bb, ldbb, q, ldq, z, ldz, n, select, alloc);
}

template <RealScalar R>
void qz_real_eigenvectors(
    usize n,
    const R* aa,
    usize ldaa,
    const R* bb,
    usize ldbb,
    const R* z,
    usize ldz,
    ComplexOf<R>* v,
    usize ldv,
    ComplexOf<R>* evals,
    Allocator* alloc
) {
    qz_real_eigenvectors_impl(aa, ldaa, bb, ldbb, z, ldz, n, v, ldv, evals, alloc);
}

template <ComplexScalar C>
bool qz_complex(
    usize n,
    const C* a,
    usize lda,
    const C* b,
    usize ldb,
    C* aa,
    usize ldaa,
    C* bb,
    usize ldbb,
    C* q,
    usize ldq,
    C* z,
    usize ldz,
    Allocator* alloc
) {
    return qz_factor_c_strided_impl(a, lda, b, ldb, n, aa, ldaa, bb, ldbb, q, ldq, z, ldz, alloc);
}

template <ComplexScalar C>
void ordqz_complex(
    usize n,
    C* aa,
    usize ldaa,
    C* bb,
    usize ldbb,
    C* q,
    usize ldq,
    C* z,
    usize ldz,
    const u8* select,
    Allocator* alloc
) {
    ordqz_complex_impl(aa, ldaa, bb, ldbb, q, ldq, z, ldz, n, select, alloc);
}

template <ComplexScalar C>
void qz_complex_eigenvectors(
    usize n,
    const C* aa,
    usize ldaa,
    const C* bb,
    usize ldbb,
    const C* z,
    usize ldz,
    C* v,
    usize ldv,
    C* evals,
    Allocator* alloc
) {
    qz_eigenvectors_c_impl(aa, ldaa, bb, ldbb, z, ldz, n, v, ldv, evals, alloc);
}

template <ComplexScalar C>
void qz_complex_left_eigenvectors(
    usize n,
    const C* aa,
    usize ldaa,
    const C* bb,
    usize ldbb,
    const C* q,
    usize ldq,
    C* w,
    usize ldw,
    Allocator* alloc
) {
    qz_left_eigenvectors_c_impl(aa, ldaa, bb, ldbb, q, ldq, n, w, ldw, alloc);
}

template bool qz_real<f32>(usize, const f32*, usize, const f32*, usize, f32*, usize, f32*, usize, f32*, usize, f32*, usize, Allocator*);
template bool qz_real<f64>(usize, const f64*, usize, const f64*, usize, f64*, usize, f64*, usize, f64*, usize, f64*, usize, Allocator*);

template void ordqz_real<f32>(usize, f32*, usize, f32*, usize, f32*, usize, f32*, usize, const u8*, Allocator*);
template void ordqz_real<f64>(usize, f64*, usize, f64*, usize, f64*, usize, f64*, usize, const u8*, Allocator*);

template void qz_real_eigenvectors<f32>(usize, const f32*, usize, const f32*, usize, const f32*, usize, c32*, usize, c32*, Allocator*);
template void qz_real_eigenvectors<f64>(usize, const f64*, usize, const f64*, usize, const f64*, usize, c64*, usize, c64*, Allocator*);

template bool qz_complex<c32>(usize, const c32*, usize, const c32*, usize, c32*, usize, c32*, usize, c32*, usize, c32*, usize, Allocator*);
template bool qz_complex<c64>(usize, const c64*, usize, const c64*, usize, c64*, usize, c64*, usize, c64*, usize, c64*, usize, Allocator*);

template void ordqz_complex<c32>(usize, c32*, usize, c32*, usize, c32*, usize, c32*, usize, const u8*, Allocator*);
template void ordqz_complex<c64>(usize, c64*, usize, c64*, usize, c64*, usize, c64*, usize, const u8*, Allocator*);

template void qz_complex_eigenvectors<c32>(usize, const c32*, usize, const c32*, usize, const c32*, usize, c32*, usize, c32*, Allocator*);
template void qz_complex_eigenvectors<c64>(usize, const c64*, usize, const c64*, usize, const c64*, usize, c64*, usize, c64*, Allocator*);

template void qz_complex_left_eigenvectors<c32>(usize, const c32*, usize, const c32*, usize, const c32*, usize, c32*, usize, Allocator*);
template void qz_complex_left_eigenvectors<c64>(usize, const c64*, usize, const c64*, usize, const c64*, usize, c64*, usize, Allocator*);

} // namespace lapack

namespace detail {

template <ComplexScalar C>
bool qz_complex(const C* a, const C* b, usize n, C* aa, C* bb, C* q, C* z, Allocator* alloc) {
    return qz_factor_c_strided_impl(a, n, b, n, n, aa, n, bb, n, q, n, z, n, alloc);
}

template <ComplexScalar C>
void ordqz_complex(C* aa, C* bb, C* q, C* z, usize n, const u8* select, Allocator* alloc) {
    ordqz_complex_impl(aa, n, bb, n, q, n, z, n, n, select, alloc);
}

template <ComplexScalar C>
void qz_complex_eigenvectors(const C* aa, const C* bb, const C* z, usize n, C* v, C* evals, Allocator* alloc) {
    qz_eigenvectors_c_impl(aa, n, bb, n, z, n, n, v, n, evals, alloc);
}

template <ComplexScalar C>
void qz_complex_left_eigenvectors(const C* aa, const C* bb, const C* q, usize n, C* w, Allocator* alloc) {
    qz_left_eigenvectors_c_impl(aa, n, bb, n, q, n, n, w, n, alloc);
}

template <RealScalar R>
bool qz_real(const R* a, const R* b, usize n, R* aa, R* bb, R* q, R* z, Allocator* alloc) {
    return qz_real_strided_impl(a, n, b, n, n, aa, n, bb, n, q, n, z, n, alloc);
}

template <RealScalar R>
void ordqz_real(R* aa, R* bb, R* q, R* z, usize n, const u8* select, Allocator* alloc) {
    ordqz_real_impl(aa, n, bb, n, q, n, z, n, n, select, alloc);
}

template <RealScalar R>
void qz_real_eigenvectors(
    const R* aa,
    const R* bb,
    const R* z,
    usize n,
    ComplexOf<R>* v,
    ComplexOf<R>* evals,
    Allocator* alloc
) {
    qz_real_eigenvectors_impl(aa, n, bb, n, z, n, n, v, n, evals, alloc);
}

template bool qz_complex<c32>(const c32*, const c32*, usize, c32*, c32*, c32*, c32*, Allocator*);
template bool qz_complex<c64>(const c64*, const c64*, usize, c64*, c64*, c64*, c64*, Allocator*);

template void ordqz_complex<c32>(c32*, c32*, c32*, c32*, usize, const u8*, Allocator*);
template void ordqz_complex<c64>(c64*, c64*, c64*, c64*, usize, const u8*, Allocator*);

template void qz_complex_eigenvectors<c32>(const c32*, const c32*, const c32*, usize, c32*, c32*, Allocator*);
template void qz_complex_eigenvectors<c64>(const c64*, const c64*, const c64*, usize, c64*, c64*, Allocator*);

template void qz_complex_left_eigenvectors<c32>(const c32*, const c32*, const c32*, usize, c32*, Allocator*);
template void qz_complex_left_eigenvectors<c64>(const c64*, const c64*, const c64*, usize, c64*, Allocator*);

template bool qz_real<f32>(const f32*, const f32*, usize, f32*, f32*, f32*, f32*, Allocator*);
template bool qz_real<f64>(const f64*, const f64*, usize, f64*, f64*, f64*, f64*, Allocator*);

template void ordqz_real<f32>(f32*, f32*, f32*, f32*, usize, const u8*, Allocator*);
template void ordqz_real<f64>(f64*, f64*, f64*, f64*, usize, const u8*, Allocator*);

template void qz_real_eigenvectors<f32>(const f32*, const f32*, const f32*, usize, c32*, c32*, Allocator*);
template void qz_real_eigenvectors<f64>(const f64*, const f64*, const f64*, usize, c64*, c64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
