#include "eigen_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using eig_detail::abs_mod;
using eig_detail::apply_scale_matrix;
using eig_detail::compute_secular_trid_um;
using eig_detail::conj_val;
using eig_detail::copy_rect;
using eig_detail::dot_contig;
using eig_detail::is_zero_val;
using eig_detail::kIsComplex;
using eig_detail::larfg_impl;
using eig_detail::one_val;
using eig_detail::real_part;
using eig_detail::zero_val;

// ============================================================================
// 1. Blocked Tridiagonal Reduction (*sytrd / *hetrd = *latrd + *syr2k/*her2k)
// ============================================================================

template <typename T>
void tridiag_unblocked_lower(usize start, usize n, T* A, usize lda, RealOf<T>* d, RealOf<T>* e, T* tau,
                             Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> p(n, zero_val<T>(), scratch.allocator());

    for (usize i = start; i + 1 < n; ++i) {
        A[i + i * lda] = T(real_part(A[i + i * lda]));
        d[i] = real_part(A[i + i * lda]);

        const usize len = n - 1 - i;
        T* tail = (i + 2 < n) ? (A + (i + 2) + i * lda) : A;
        T alpha = A[(i + 1) + i * lda];
        larfg_impl(len, alpha, tail, 1, tau[i]);
        e[i] = real_part(alpha);

        if (!is_zero_val(tau[i])) {
            A[(i + 1) + i * lda] = one_val<T>();
            if constexpr (kIsComplex<T>) {
                hemv(MatrixUplo::Lower, len, tau[i], A + (i + 1) + (i + 1) * lda, lda, A + (i + 1) + i * lda, 1,
                     zero_val<T>(), p.data(), 1);
            } else {
                symv(MatrixUplo::Lower, len, tau[i], A + (i + 1) + (i + 1) * lda, lda, A + (i + 1) + i * lda, 1,
                     zero_val<T>(), p.data(), 1);
            }
            const T coeff = -T(R(0.5)) * tau[i] * dot_contig(len, p.data(), A + (i + 1) + i * lda, true);
            axpy(len, coeff, A + (i + 1) + i * lda, p.data());
            if constexpr (kIsComplex<T>) {
                her2(MatrixUplo::Lower, len, -one_val<T>(), A + (i + 1) + i * lda, 1, p.data(), 1,
                     A + (i + 1) + (i + 1) * lda, lda);
            } else {
                syr2(MatrixUplo::Lower, len, -one_val<T>(), A + (i + 1) + i * lda, 1, p.data(), 1,
                     A + (i + 1) + (i + 1) * lda, lda);
            }
        }
        A[(i + 1) + i * lda] = T(e[i]);
    }
    A[(n - 1) + (n - 1) * lda] = T(real_part(A[(n - 1) + (n - 1) * lda]));
    d[n - 1] = real_part(A[(n - 1) + (n - 1) * lda]);
}

template <typename T>
void tridiag_unblocked_upper(usize end_count, usize /*n*/, T* A, usize lda, RealOf<T>* d, RealOf<T>* e, T* tau,
                             Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (end_count == 0) return;
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> p(end_count, zero_val<T>(), scratch.allocator());

    for (usize ii = end_count; ii-- > 1;) {
        A[ii + ii * lda] = T(real_part(A[ii + ii * lda]));
        d[ii] = real_part(A[ii + ii * lda]);

        T alpha = A[(ii - 1) + ii * lda];
        // Backward Columnwise: pivot is at (ii - 1), tail is rows 0 .. ii - 2
        T* tail = A + ii * lda;
        larfg_impl(ii, alpha, tail, 1, tau[ii - 1]);
        e[ii - 1] = real_part(alpha);

        if (!is_zero_val(tau[ii - 1])) {
            A[(ii - 1) + ii * lda] = one_val<T>();
            if constexpr (kIsComplex<T>) {
                hemv(MatrixUplo::Upper, ii, tau[ii - 1], A, lda, A + ii * lda, 1, zero_val<T>(), p.data(), 1);
            } else {
                symv(MatrixUplo::Upper, ii, tau[ii - 1], A, lda, A + ii * lda, 1, zero_val<T>(), p.data(), 1);
            }
            const T coeff = -T(R(0.5)) * tau[ii - 1] * dot_contig(ii, p.data(), A + ii * lda, true);
            axpy(ii, coeff, A + ii * lda, p.data());
            if constexpr (kIsComplex<T>) {
                her2(MatrixUplo::Upper, ii, -one_val<T>(), A + ii * lda, 1, p.data(), 1, A, lda);
            } else {
                syr2(MatrixUplo::Upper, ii, -one_val<T>(), A + ii * lda, 1, p.data(), 1, A, lda);
            }
        }
        A[(ii - 1) + ii * lda] = T(e[ii - 1]);
    }
    A[0] = T(real_part(A[0]));
    d[0] = real_part(A[0]);
}

template <typename T>
void tridiag_factor_impl(MatrixUplo uplo, usize n, T* A, usize lda, RealOf<T>* d, RealOf<T>* e, T* tau,
                         Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return;

    const bool mt_active = (get_num_threads() > 1u && !linalg_detail::in_parallel_team());
    const usize nb = (!kIsComplex<T> && (mt_active ? (n >= 1024) : (n >= 512))) ? usize{64} : usize{32};
    const usize nx = nb;
    ArenaTemp scratch = get_scratch(alloc);

    if (uplo == MatrixUplo::Lower) {
        if (n <= nx) {
            tridiag_unblocked_lower(0, n, A, lda, d, e, tau, scratch.allocator());
            return;
        }
        Array<T> W(n * nb, zero_val<T>(), scratch.allocator());
        Array<T> work(nb, zero_val<T>(), scratch.allocator());
        Array<T> wrow_conj(nb, zero_val<T>(), scratch.allocator());
        const usize ldw = n;

        usize off = 0;
        while (n - off > nx) {
            const usize jb = linalg_detail::linalg_min(nb, n - off - 1);
            if (jb == 0) break;

            for (usize j = 0; j < jb; ++j) {
                const usize gj = off + j;
                const usize len = n - gj;
                if (j > 0) {
                    for (usize p = 0; p < j; ++p) {
                        wrow_conj[p] = conj_val(W[gj + p * ldw]);
                        work[p] = conj_val(A[gj + (off + p) * lda]);
                    }
                    gemv(MatrixTranspose::NoTrans, len, j, -one_val<T>(), A + gj + off * lda, lda, wrow_conj.data(), 1,
                         one_val<T>(), A + gj + gj * lda, 1);
                    gemv(MatrixTranspose::NoTrans, len, j, -one_val<T>(), W.data() + gj, ldw, work.data(), 1,
                         one_val<T>(), A + gj + gj * lda, 1);
                }

                A[gj + gj * lda] = T(real_part(A[gj + gj * lda]));
                d[gj] = real_part(A[gj + gj * lda]);

                if (gj + 1 < n) {
                    const usize vlen = n - gj - 1;
                    T alpha = A[(gj + 1) + gj * lda];
                    T* tail = (gj + 2 < n) ? (A + (gj + 2) + gj * lda) : A;
                    larfg_impl(vlen, alpha, tail, 1, tau[gj]);
                    e[gj] = real_part(alpha);

                    A[(gj + 1) + gj * lda] = one_val<T>();

                    T* wcol = W.data() + (gj + 1) + j * ldw;
                    if constexpr (kIsComplex<T>) {
                        hemv(MatrixUplo::Lower, vlen, one_val<T>(), A + (gj + 1) + (gj + 1) * lda, lda,
                             A + (gj + 1) + gj * lda, 1, zero_val<T>(), wcol, 1);
                    } else {
                        symv(MatrixUplo::Lower, vlen, one_val<T>(), A + (gj + 1) + (gj + 1) * lda, lda,
                             A + (gj + 1) + gj * lda, 1, zero_val<T>(), wcol, 1);
                    }

                    if (j > 0) {
                        gemv(MatrixTranspose::ConjTrans, vlen, j, one_val<T>(), W.data() + (gj + 1), ldw,
                             A + (gj + 1) + gj * lda, 1, zero_val<T>(), work.data(), 1);
                        gemv(MatrixTranspose::NoTrans, vlen, j, -one_val<T>(), A + (gj + 1) + off * lda, lda,
                             work.data(), 1, one_val<T>(), wcol, 1);

                        gemv(MatrixTranspose::ConjTrans, vlen, j, one_val<T>(), A + (gj + 1) + off * lda, lda,
                             A + (gj + 1) + gj * lda, 1, zero_val<T>(), work.data(), 1);
                        gemv(MatrixTranspose::NoTrans, vlen, j, -one_val<T>(), W.data() + (gj + 1), ldw, work.data(), 1,
                             one_val<T>(), wcol, 1);
                    }

                    scal(vlen, tau[gj], wcol);
                    const T coeff = -T(R(0.5)) * tau[gj] * dot_contig(vlen, wcol, A + (gj + 1) + gj * lda, true);
                    axpy(vlen, coeff, A + (gj + 1) + gj * lda, wcol);
                }
            }

            const usize trail_off = off + jb;
            const usize trail_n = n - trail_off;
            if constexpr (kIsComplex<T>) {
                her2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, trail_n, jb, -one_val<T>(),
                      A + trail_off + off * lda, lda, W.data() + trail_off, ldw, R(1),
                      A + trail_off + trail_off * lda, lda);
            } else {
                syr2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, trail_n, jb, -one_val<T>(),
                      A + trail_off + off * lda, lda, W.data() + trail_off, ldw, R(1),
                      A + trail_off + trail_off * lda, lda);
            }

            // Restore e[gj] into subdiagonal after syr2k/her2k consumed unit 1s in A
            for (usize j = 0; j < jb; ++j) {
                const usize gj = off + j;
                if (gj + 1 < n) A[(gj + 1) + gj * lda] = T(e[gj]);
            }
            off += jb;
        }
        tridiag_unblocked_lower(off, n, A, lda, d, e, tau, scratch.allocator());
    } else {
        if (n <= nx) {
            tridiag_unblocked_upper(n, n, A, lda, d, e, tau, scratch.allocator());
            return;
        }
        Array<T> W(n * nb, zero_val<T>(), scratch.allocator());
        Array<T> work(nb, zero_val<T>(), scratch.allocator());
        Array<T> wrow_conj(nb, zero_val<T>(), scratch.allocator());
        const usize ldw = n;

        // Upper blocked loop storing column for gj at W[:, jb - 1 - j] so W column order matches A[:, gj+1..rem-1].
        usize rem = n;
        while (rem > nx) {
            const usize jb = linalg_detail::linalg_min(nb, rem - 1);
            if (jb == 0) break;

            for (usize j = 0; j < jb; ++j) {
                const usize gj = rem - 1 - j;
                const usize j_w = jb - 1 - j;
                if (j > 0) {
                    for (usize p = 0; p < j; ++p) {
                        wrow_conj[p] = conj_val(W[gj + (j_w + 1 + p) * ldw]);
                        work[p] = conj_val(A[gj + (gj + 1 + p) * lda]);
                    }
                    gemv(MatrixTranspose::NoTrans, gj + 1, j, -one_val<T>(), A + (gj + 1) * lda, lda,
                         wrow_conj.data(), 1, one_val<T>(), A + gj * lda, 1);
                    gemv(MatrixTranspose::NoTrans, gj + 1, j, -one_val<T>(), W.data() + (j_w + 1) * ldw, ldw,
                         work.data(), 1, one_val<T>(), A + gj * lda, 1);
                }

                A[gj + gj * lda] = T(real_part(A[gj + gj * lda]));
                d[gj] = real_part(A[gj + gj * lda]);

                T alpha = A[(gj - 1) + gj * lda];
                larfg_impl(gj, alpha, A + gj * lda, 1, tau[gj - 1]);
                e[gj - 1] = real_part(alpha);

                A[(gj - 1) + gj * lda] = one_val<T>();

                T* wcol = W.data() + j_w * ldw;
                if constexpr (kIsComplex<T>) {
                    hemv(MatrixUplo::Upper, gj, one_val<T>(), A, lda, A + gj * lda, 1, zero_val<T>(), wcol, 1);
                } else {
                    symv(MatrixUplo::Upper, gj, one_val<T>(), A, lda, A + gj * lda, 1, zero_val<T>(), wcol, 1);
                }
                if (j > 0) {
                    gemv(MatrixTranspose::ConjTrans, gj, j, one_val<T>(), W.data() + (j_w + 1) * ldw, ldw,
                         A + gj * lda, 1, zero_val<T>(), work.data(), 1);
                    gemv(MatrixTranspose::NoTrans, gj, j, -one_val<T>(), A + (gj + 1) * lda, lda, work.data(), 1,
                         one_val<T>(), wcol, 1);

                    gemv(MatrixTranspose::ConjTrans, gj, j, one_val<T>(), A + (gj + 1) * lda, lda, A + gj * lda, 1,
                         zero_val<T>(), work.data(), 1);
                    gemv(MatrixTranspose::NoTrans, gj, j, -one_val<T>(), W.data() + (j_w + 1) * ldw, ldw,
                         work.data(), 1, one_val<T>(), wcol, 1);
                }
                scal(gj, tau[gj - 1], wcol);
                const T coeff = -T(R(0.5)) * tau[gj - 1] * dot_contig(gj, wcol, A + gj * lda, true);
                axpy(gj, coeff, A + gj * lda, wcol);
            }

            const usize rest = rem - jb;
            if constexpr (kIsComplex<T>) {
                her2k(MatrixUplo::Upper, MatrixTranspose::NoTrans, rest, jb, -one_val<T>(), A + rest * lda, lda,
                      W.data(), ldw, R(1), A, lda);
            } else {
                syr2k(MatrixUplo::Upper, MatrixTranspose::NoTrans, rest, jb, -one_val<T>(), A + rest * lda, lda,
                      W.data(), ldw, R(1), A, lda);
            }

            for (usize j = 0; j < jb; ++j) {
                const usize gj = rem - 1 - j;
                A[(gj - 1) + gj * lda] = T(e[gj - 1]);
            }
            rem -= jb;
        }
        tridiag_unblocked_upper(rem, n, A, lda, d, e, tau, scratch.allocator());
    }
}

// ============================================================================
// 2. Symmetric Tridiagonal Eigensolvers: sterf (NoVec), steqr (base), stedc (D&C)
// ============================================================================

template <typename R>
bool sterf_impl(usize n, R* d, R* e) noexcept {
    if (n <= 1) return true;
    const R eps = Limits<R>::kEpsilon;
    const R eps2 = eps * eps;
    const R safmin = Limits<R>::kMinPositive;
    const R safmax = R(1) / safmin;
    const R ssfmax = keel::sqrt(safmax) / R(3);
    const R ssfmin = keel::sqrt(safmin) / eps2;

    ArenaTemp scratch = get_scratch(nullptr);
    Array<R> e2(n - 1, R(0), scratch.allocator());
    for (usize i = 0; i + 1 < n; ++i) e2[i] = e[i] * e[i];

    usize lend = n;
    usize l1 = 0;
    const usize maxit = 30 * n;
    usize iter = 0;

    while (l1 < lend) {
        if (l1 + 1 == lend) {
            l1 = lend;
            break;
        }
        // Find next unreduced block [l .. m]
        usize l = l1;
        while (l + 1 < lend && keel::abs(e[l]) <= eps * keel::sqrt(keel::abs(d[l]) * keel::abs(d[l + 1]))) {
            e[l] = R(0);
            e2[l] = R(0);
            ++l;
        }
        if (l + 1 >= lend) break;
        usize m = l;
        while (m + 1 < lend && keel::abs(e[m]) > eps * keel::sqrt(keel::abs(d[m]) * keel::abs(d[m + 1]))) {
            ++m;
        }
        if (m + 1 < lend) {
            e[m] = R(0);
            e2[m] = R(0);
        }

        // Scale block if needed
        R anorm = keel::abs(d[m]);
        for (usize i = l; i < m; ++i) {
            anorm = linalg_detail::linalg_max(anorm, keel::abs(d[i]) + keel::abs(e[i]));
        }
        usize iscale = 0;
        R scale = R(1);
        if (anorm > R(0)) {
            if (anorm > ssfmax) {
                iscale = 1;
                scale = ssfmax / anorm;
            } else if (anorm < ssfmin) {
                iscale = 2;
                scale = ssfmin / anorm;
            }
            if (iscale != 0) {
                for (usize i = l; i <= m; ++i) d[i] *= scale;
                for (usize i = l; i < m; ++i) e2[i] *= scale * scale;
            }
        }

        // Pal-Walker-Kahan root-free QL on [l .. m]
        usize cur_m = m;
        while (cur_m > l) {
            usize lk = cur_m;
            while (lk > l) {
                const R tst = eps2 * keel::abs(d[lk] * d[lk - 1]);
                if (keel::abs(e2[lk - 1]) <= tst) {
                    e2[lk - 1] = R(0);
                    break;
                }
                --lk;
            }
            if (lk == cur_m) {
                --cur_m;
                continue;
            }
            if (++iter > maxit) return false;

            const R td = (d[cur_m - 1] - d[cur_m]) / R(2);
            const R e2m1 = e2[cur_m - 1];
            const R rr = keel::hypot(td, keel::sqrt(e2m1 > R(0) ? e2m1 : R(0)));
            const R sigma = d[cur_m] - e2m1 / (td + ((td >= R(0)) ? rr : -rr));

            R c = R(1);
            R s = R(0);
            R gamma = d[lk] - sigma;
            R p = gamma * gamma;
            for (usize i = lk; i < cur_m; ++i) {
                const R bb = e2[i];
                const R r = p + bb;
                if (i != lk) e2[i - 1] = s * r;
                const R oldc = c;
                c = p / r;
                s = bb / r;
                const R oldgam = gamma;
                const R alpha = d[i + 1];
                gamma = c * (alpha - sigma) - s * oldgam;
                d[i] = oldgam + (alpha - gamma);
                p = (c != R(0)) ? ((gamma * gamma) / c) : (oldc * bb);
            }
            e2[cur_m - 1] = s * p;
            d[cur_m] = sigma + gamma;
        }

        if (iscale != 0) {
            const R inv_s = R(1) / scale;
            for (usize i = l; i <= m; ++i) d[i] *= inv_s;
        }
        l1 = m + 1;
    }

    // Selection sort ascending
    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (d[j] < d[best]) best = j;
        }
        if (best != i) keel::swap(d[i], d[best]);
    }
    return true;
}

// Implicit QL with eigenvectors on small tridiagonal matrix (Z is ldz x n, initialized by caller or identity).
template <typename R>
bool steqr_impl(bool init_z, usize n, R* d, R* e, R* Z, usize ldz) noexcept {
    if (init_z) {
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) Z[i + j * ldz] = (i == j) ? R(1) : R(0);
        }
    }
    if (n <= 1) return true;

    const R eps = Limits<R>::kEpsilon;
    const R eps2 = eps * eps;
    const usize maxit = 30 * n;
    usize iter = 0;

    for (usize l = 0; l < n; ++l) {
        for (;;) {
            usize m = l;
            for (; m + 1 < n; ++m) {
                const R dd = keel::abs(d[m]) + keel::abs(d[m + 1]);
                if (keel::abs(e[m]) <= eps * dd) {
                    e[m] = R(0);
                    break;
                }
            }
            if (m == l) break;
            if (++iter > maxit) return false;

            R g = (d[l + 1] - d[l]) / (R(2) * e[l]);
            R r = keel::hypot(g, R(1));
            g = d[m] - d[l] + e[l] / (g + ((g >= R(0)) ? r : -r));
            R s = R(1);
            R c = R(1);
            R p = R(0);
            bool underflow = false;
            for (usize ii = m; ii > l; --ii) {
                const usize i = ii - 1;
                const R f = s * e[i];
                const R b = c * e[i];
                r = keel::hypot(f, g);
                e[i + 1] = r;
                if (r <= eps2 * (keel::abs(f) + keel::abs(g)) && r == R(0)) {
                    d[i + 1] -= p;
                    e[m] = R(0);
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + R(2) * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                // Apply Givens rotation to Z columns (i, i+1)
                if (Z != nullptr) {
                    R* zx = Z + (i + 1) * ldz;
                    R* zy = Z + i * ldz;
                    if (n <= 32) {
                        for (usize row = 0; row < n; ++row) {
                            const R xr = zx[row];
                            const R yr = zy[row];
                            zx[row] = c * xr + s * yr;
                            zy[row] = c * yr - s * xr;
                        }
                    } else {
                        rot(n, zx, zy, c, s);
                    }
                }
            }
            if (underflow) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = R(0);
        }
    }

    // Sort eigenvalues ascending + permute Z columns
    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (d[j] < d[best]) best = j;
        }
        if (best != i) {
            keel::swap(d[i], d[best]);
            if (Z != nullptr) {
                swap(n, Z + i * ldz, 1, Z + best * ldz, 1);
            }
        }
    }
    return true;
}

// Symmetric Tridiagonal Divide-and-Conquer (*stedc) on [0 .. n - 1]
// Produces Z (n x n, col-major ldz >= n) orthogonal and d sorted ascending.
template <typename R>
bool stedc_block_impl(usize n, R* d, R* e, R* Z, usize ldz, Allocator* alloc) noexcept {
    if (n <= 24) {
        return steqr_impl(true, n, d, e, Z, ldz);
    }

    const usize m = n / 2;
    const R beta = e[m - 1];
    const R abs_beta = keel::abs(beta);
    if (abs_beta == R(0)) {
        // Already decoupled!
        ArenaTemp scratch = get_scratch(alloc);
        Array<R> Z1(m * m, scratch.allocator());
        Array<R> Z2((n - m) * (n - m), scratch.allocator());
        const u32 cfg_nt = get_num_threads();
        const bool branch_mt = !linalg_detail::in_parallel_team() &&
                               ((n >= 160 && n <= 320 && cfg_nt >= 2u) || (n > 320 && n <= 600 && cfg_nt == 2u));
        if (branch_mt) {
            Atomic<u32> ok_flag{1u};
            linalg_detail::parallel_for(2, 1, [&](usize b, usize e_idx) noexcept {
                for (usize branch = b; branch < e_idx; ++branch) {
                    if (branch == 0) {
                        if (!stedc_block_impl(m, d, e, Z1.data(), m, nullptr)) {
                            ok_flag.store(0u, MemoryOrder::Relaxed);
                        }
                    } else {
                        if (!stedc_block_impl(n - m, d + m, e + m, Z2.data(), n - m, nullptr)) {
                            ok_flag.store(0u, MemoryOrder::Relaxed);
                        }
                    }
                }
            }, 2u);
            if (ok_flag.load(MemoryOrder::Acquire) == 0u) return false;
        } else {
            if (!stedc_block_impl(m, d, e, Z1.data(), m, scratch.allocator())) return false;
            if (!stedc_block_impl(n - m, d + m, e + m, Z2.data(), n - m, scratch.allocator())) return false;
        }
        // Merge sorted eigenvalues directly into Z
        Array<usize> ord(n, scratch.allocator());
        Array<R> d_tmp(n, scratch.allocator());
        usize p1 = 0, p2 = m, out = 0;
        while (p1 < m && p2 < n) ord[out++] = (d[p1] <= d[p2]) ? p1++ : p2++;
        while (p1 < m) ord[out++] = p1++;
        while (p2 < n) ord[out++] = p2++;
        for (usize j = 0; j < n; ++j) {
            const usize src = ord[j];
            d_tmp[j] = d[src];
            R* zcol = Z + j * ldz;
            if (src < m) {
                keel::mem_copy(zcol, Z1.data() + src * m, m * sizeof(R));
                keel::mem_set(zcol + m, 0, (n - m) * sizeof(R));
            } else {
                keel::mem_set(zcol, 0, m * sizeof(R));
                keel::mem_copy(zcol + m, Z2.data() + (src - m) * (n - m), (n - m) * sizeof(R));
            }
        }
        keel::mem_copy(d, d_tmp.data(), n * sizeof(R));
        return true;
    }

    const R sgn = (beta >= R(0)) ? R(1) : R(-1);
    d[m - 1] -= abs_beta;
    d[m] -= abs_beta;
    const R rho_raw = R(2) * abs_beta;

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> Z1(m * m, scratch.allocator());
    Array<R> Z2((n - m) * (n - m), scratch.allocator());
    const u32 cfg_nt = get_num_threads();
    const bool branch_mt = !linalg_detail::in_parallel_team() &&
                           ((n >= 160 && n <= 320 && cfg_nt >= 2u) || (n > 320 && n <= 600 && cfg_nt == 2u));
    if (branch_mt) {
        Atomic<u32> ok_flag{1u};
        linalg_detail::parallel_for(2, 1, [&](usize b, usize e_idx) noexcept {
            for (usize branch = b; branch < e_idx; ++branch) {
                if (branch == 0) {
                    if (!stedc_block_impl(m, d, e, Z1.data(), m, nullptr)) {
                        ok_flag.store(0u, MemoryOrder::Relaxed);
                    }
                } else {
                    if (!stedc_block_impl(n - m, d + m, e + m, Z2.data(), n - m, nullptr)) {
                        ok_flag.store(0u, MemoryOrder::Relaxed);
                    }
                }
            }
        }, 2u);
        if (ok_flag.load(MemoryOrder::Acquire) == 0u) return false;
    } else {
        if (!stedc_block_impl(m, d, e, Z1.data(), m, scratch.allocator())) return false;
        if (!stedc_block_impl(n - m, d + m, e + m, Z2.data(), n - m, scratch.allocator())) return false;
    }

    // Form merge vector z in f64 precision
    Array<f64> z_vec(n, scratch.allocator());
    Array<f64> d_vec(n, scratch.allocator());
    Array<u8> side_tag(n, scratch.allocator()); // 0 = top, 1 = bottom, 2 = mixed

    const f64 inv_sqrt2 = keel::kInvSqrt2;
    const f64 sgn_inv_sqrt2 = as<f64>(sgn) * inv_sqrt2;
    for (usize j = 0; j < m; ++j) {
        d_vec[j] = as<f64>(d[j]);
        z_vec[j] = as<f64>(Z1[(m - 1) + j * m]) * sgn_inv_sqrt2;
        side_tag[j] = u8{0};
    }
    for (usize j = 0; j < n - m; ++j) {
        d_vec[m + j] = as<f64>(d[m + j]);
        z_vec[m + j] = as<f64>(Z2[0 + j * (n - m)]) * inv_sqrt2;
        side_tag[m + j] = u8{1};
    }

    // Scale d_vec and rho_eff = 2 * abs_beta for numerical stability
    f64 max_d = 0.0;
    for (usize i = 0; i < n; ++i) max_d = linalg_detail::linalg_max(max_d, keel::abs(d_vec[i]));
    f64 max_z = 0.0;
    for (usize i = 0; i < n; ++i) max_z = linalg_detail::linalg_max(max_z, keel::abs(z_vec[i]));
    const f64 orgnrm = linalg_detail::linalg_max(max_d, keel::sqrt(as<f64>(rho_raw)) * max_z);
    if (orgnrm == 0.0) {
        for (usize j = 0; j < n; ++j) {
            R* zcol = Z + j * ldz;
            if (j < m) {
                keel::mem_copy(zcol, Z1.data() + j * m, m * sizeof(R));
                keel::mem_set(zcol + m, 0, (n - m) * sizeof(R));
            } else {
                keel::mem_set(zcol, 0, m * sizeof(R));
                keel::mem_copy(zcol + m, Z2.data() + (j - m) * (n - m), (n - m) * sizeof(R));
            }
        }
        return true;
    }

    const f64 rho_scaled = as<f64>(rho_raw) / orgnrm;
    const f64 inv_orgnrm = 1.0 / orgnrm;
    for (usize i = 0; i < n; ++i) d_vec[i] *= inv_orgnrm;

    // Sort d_vec ascending (merging the two sorted halves)
    Array<usize> idx(n, scratch.allocator());
    {
        usize p1 = 0, p2 = m, out = 0;
        while (p1 < m && p2 < n) idx[out++] = (d_vec[p1] <= d_vec[p2]) ? p1++ : p2++;
        while (p1 < m) idx[out++] = p1++;
        while (p2 < n) idx[out++] = p2++;
    }

    // Store column pointers directly into Z1 (m) or Z2 (n - m); promote to dense len-n buffer only on mixed Givens
    Array<f64> ds(n, scratch.allocator());
    Array<f64> zs(n, scratch.allocator());
    Array<u8> tags(n, scratch.allocator());
    Array<R*> col_ptr(n, scratch.allocator());
    for (usize k = 0; k < n; ++k) {
        const usize src = idx[k];
        ds[k] = d_vec[src];
        zs[k] = z_vec[src];
        tags[k] = side_tag[src];
        col_ptr[k] = (src < m) ? (Z1.data() + src * m) : (Z2.data() + (src - m) * (n - m));
    }

    auto col_len = [&](u8 tag) noexcept -> usize {
        return (tag == u8{0}) ? m : ((tag == u8{1}) ? (n - m) : n);
    };
    auto promote_col_dense = [&](usize k) noexcept {
        if (tags[k] == u8{2}) return;
        R* full = scratch.alloc_slice<R>(n, 64).data();
        if (tags[k] == u8{0}) {
            keel::mem_copy(full, col_ptr[k], m * sizeof(R));
            keel::mem_set(full + m, 0, (n - m) * sizeof(R));
        } else {
            keel::mem_set(full, 0, m * sizeof(R));
            keel::mem_copy(full + m, col_ptr[k], (n - m) * sizeof(R));
        }
        col_ptr[k] = full;
        tags[k] = u8{2};
    };

    const f64 tol = 8.0 * as<f64>(Limits<R>::kEpsilon);
    const f64 tol_z = tol / keel::sqrt(linalg_detail::linalg_max(1e-300, rho_scaled));
    Array<usize> keep_list(scratch.allocator());
    Array<usize> def_list(scratch.allocator());

    for (usize i = 0; i < n; ++i) {
        if (keel::abs(zs[i]) <= tol_z) {
            zs[i] = 0.0;
            def_list.push_back(i);
            continue;
        }
        if (zs[i] < 0.0) {
            zs[i] = -zs[i];
            const usize len = col_len(tags[i]);
            if (len <= 32) {
                R* xp = col_ptr[i];
                for (usize r = 0; r < len; ++r) xp[r] = -xp[r];
            } else {
                scal(len, R(-1), col_ptr[i]);
            }
        }
        if (!keep_list.empty() && keel::abs(ds[i] - ds[keep_list.back()]) <= tol) {
            const usize p = keep_list.back();
            const f64 r = keel::hypot(zs[p], zs[i]);
            const R cf = as<R>(zs[p] / r);
            const R sf = as<R>(zs[i] / r);
            zs[p] = r;
            zs[i] = 0.0;
            if (tags[p] != tags[i]) {
                promote_col_dense(p);
                promote_col_dense(i);
            }
            const usize len = col_len(tags[p]);
            if (len <= 32) {
                R* xp = col_ptr[p];
                R* yp = col_ptr[i];
                for (usize rr = 0; rr < len; ++rr) {
                    const R x0 = xp[rr];
                    const R y0 = yp[rr];
                    xp[rr] = cf * x0 + sf * y0;
                    yp[rr] = cf * y0 - sf * x0;
                }
            } else {
                rot(len, col_ptr[p], col_ptr[i], cf, sf);
            }
            def_list.push_back(i);
        } else {
            keep_list.push_back(i);
        }
    }

    const usize K = keep_list.size();
    Array<R> d_act(K > 0 ? K : 1, scratch.allocator());
    R* Z_act_out = nullptr;

    if (K > 0) {
        Array<f64> ds_k(K, scratch.allocator());
        Array<f64> zs_k(K, scratch.allocator());
        for (usize i = 0; i < K; ++i) {
            ds_k[i] = ds[keep_list[i]];
            zs_k[i] = zs[keep_list[i]];
        }
        Array<R> UM(K * K, scratch.allocator());
        compute_secular_trid_um(K, rho_scaled, orgnrm, ds_k.data(), zs_k.data(), d_act.data(), UM.data(),
                                scratch.allocator());

        // coltyp block-sparse GEMM: multiply top (tag==0) and bottom (tag==1) halves independently (~50% FLOPs)
        Z_act_out = scratch.alloc_slice<R>(n * K, 64).data();
        Array<usize> g0(scratch.allocator());
        Array<usize> g1(scratch.allocator());
        Array<usize> g2(scratch.allocator());
        for (usize r = 0; r < K; ++r) {
            const u8 t = tags[keep_list[r]];
            if (t == u8{0}) {
                g0.push_back(r);
            } else if (t == u8{1}) {
                g1.push_back(r);
            } else {
                g2.push_back(r);
            }
        }

        const usize K0 = g0.size();
        if (K0 > 0) {
            R* Z_g0 = scratch.alloc_slice<R>(m * K0, 64).data();
            R* UM_g0 = scratch.alloc_slice<R>(K0 * K, 64).data();
            for (usize p = 0; p < K0; ++p) {
                keel::mem_copy(Z_g0 + p * m, col_ptr[keep_list[g0[p]]], m * sizeof(R));
            }
            for (usize j = 0; j < K; ++j) {
                const R* src_col = UM.data() + j * K;
                R* dst_col = UM_g0 + j * K0;
                for (usize p = 0; p < K0; ++p) dst_col[p] = src_col[g0[p]];
            }
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, K, K0, R(1), Z_g0, m, UM_g0, K0, R(0),
                 Z_act_out, n);
        } else {
            for (usize j = 0; j < K; ++j) keel::mem_set(Z_act_out + j * n, 0, m * sizeof(R));
        }

        const usize K1 = g1.size();
        const usize nm = n - m;
        if (K1 > 0) {
            R* Z_g1 = scratch.alloc_slice<R>(nm * K1, 64).data();
            R* UM_g1 = scratch.alloc_slice<R>(K1 * K, 64).data();
            for (usize p = 0; p < K1; ++p) {
                keel::mem_copy(Z_g1 + p * nm, col_ptr[keep_list[g1[p]]], nm * sizeof(R));
            }
            for (usize j = 0; j < K; ++j) {
                const R* src_col = UM.data() + j * K;
                R* dst_col = UM_g1 + j * K1;
                for (usize p = 0; p < K1; ++p) dst_col[p] = src_col[g1[p]];
            }
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, nm, K, K1, R(1), Z_g1, nm, UM_g1, K1, R(0),
                 Z_act_out + m, n);
        } else {
            for (usize j = 0; j < K; ++j) keel::mem_set(Z_act_out + m + j * n, 0, nm * sizeof(R));
        }

        const usize K2 = g2.size();
        if (K2 > 0) {
            R* Z_g2 = scratch.alloc_slice<R>(n * K2, 64).data();
            R* UM_g2 = scratch.alloc_slice<R>(K2 * K, 64).data();
            for (usize p = 0; p < K2; ++p) {
                keel::mem_copy(Z_g2 + p * n, col_ptr[keep_list[g2[p]]], n * sizeof(R));
            }
            for (usize j = 0; j < K; ++j) {
                const R* src_col = UM.data() + j * K;
                R* dst_col = UM_g2 + j * K2;
                for (usize p = 0; p < K2; ++p) dst_col[p] = src_col[g2[p]];
            }
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, K, K2, R(1), Z_g2, n, UM_g2, K2, R(1),
                 Z_act_out, n);
        }
    }

    // Linear-time merge of sorted active & deflated streams (+ small insertion fixup for float rounding)
    struct EigEntry {
        R val;
        usize id;
        bool is_act;
    };
    const usize n_def = def_list.size();
    Array<R> d_def(n_def > 0 ? n_def : 1, scratch.allocator());
    for (usize t = 0; t < n_def; ++t) {
        d_def[t] = as<R>(ds[def_list[t]] * orgnrm);
    }
    Array<EigEntry> entries(n, scratch.allocator());
    {
        usize pa = 0, pd = 0, out = 0;
        while (pa < K && pd < n_def) {
            if (d_act[pa] <= d_def[pd]) {
                entries[out++] = EigEntry{d_act[pa], pa, true};
                ++pa;
            } else {
                entries[out++] = EigEntry{d_def[pd], pd, false};
                ++pd;
            }
        }
        while (pa < K) {
            entries[out++] = EigEntry{d_act[pa], pa, true};
            ++pa;
        }
        while (pd < n_def) {
            entries[out++] = EigEntry{d_def[pd], pd, false};
            ++pd;
        }
        for (usize i = 1; i < n; ++i) {
            const EigEntry key = entries[i];
            usize j = i;
            while (j > 0 && entries[j - 1].val > key.val) {
                entries[j] = entries[j - 1];
                --j;
            }
            entries[j] = key;
        }
    }

    for (usize j = 0; j < n; ++j) {
        d[j] = entries[j].val;
        R* zcol = Z + j * ldz;
        if (entries[j].is_act) {
            keel::mem_copy(zcol, Z_act_out + entries[j].id * n, n * sizeof(R));
        } else {
            const usize orig = def_list[entries[j].id];
            const u8 tag = tags[orig];
            if (tag == u8{0}) {
                keel::mem_copy(zcol, col_ptr[orig], m * sizeof(R));
                keel::mem_set(zcol + m, 0, (n - m) * sizeof(R));
            } else if (tag == u8{1}) {
                keel::mem_set(zcol, 0, m * sizeof(R));
                keel::mem_copy(zcol + m, col_ptr[orig], (n - m) * sizeof(R));
            } else {
                keel::mem_copy(zcol, col_ptr[orig], n * sizeof(R));
            }
        }
    }
    return true;
}

template <typename R>
bool stedc_impl(usize n, R* d, R* e, R* Z, usize ldz, Allocator* alloc) noexcept {
    if (n == 0) return true;
    if (n == 1) {
        Z[0] = R(1);
        return true;
    }

    const R eps = Limits<R>::kEpsilon;
    usize first_end = 1;
    while (first_end < n && keel::abs(e[first_end - 1]) > eps * (keel::abs(d[first_end - 1]) + keel::abs(d[first_end]))) {
        ++first_end;
    }
    ArenaTemp scratch = get_scratch(alloc);
    if (first_end == n) {
        return stedc_block_impl(n, d, e, Z, ldz, scratch.allocator());
    }

    for (usize j = 0; j < n; ++j) {
        keel::mem_set(Z + j * ldz, 0, n * sizeof(R));
        Z[j + j * ldz] = R(1);
    }

    // Split into unreduced tridiagonal subblocks
    usize start = 0;
    while (start < n) {
        usize end = (start == 0) ? first_end : (start + 1);
        if (start > 0) {
            while (end < n && keel::abs(e[end - 1]) > eps * (keel::abs(d[end - 1]) + keel::abs(d[end]))) {
                ++end;
            }
        }
        const usize bsz = end - start;
        if (bsz > 1) {
            if (!stedc_block_impl(bsz, d + start, e + start, Z + start + start * ldz, ldz, scratch.allocator())) {
                return false;
            }
        }
        start = end;
    }

    // Sort eigenvalues ascending across blocks
    Array<usize> ord(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) ord[i] = i;
    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (d[ord[j]] < d[ord[best]]) best = j;
        }
        if (best != i) keel::swap(ord[i], ord[best]);
    }
    bool any_swap = false;
    for (usize i = 0; i < n; ++i) {
        if (ord[i] != i) {
            any_swap = true;
            break;
        }
    }
    if (any_swap) {
        Array<R> d_sorted(n, scratch.allocator());
        Array<R> Z_sorted(n * n, scratch.allocator());
        for (usize j = 0; j < n; ++j) {
            d_sorted[j] = d[ord[j]];
            keel::mem_copy(Z_sorted.data() + j * n, Z + ord[j] * ldz, n * sizeof(R));
        }
        keel::mem_copy(d, d_sorted.data(), n * sizeof(R));
        copy_rect(n, n, Z_sorted.data(), n, Z, ldz);
    }
    return true;
}

// ============================================================================
// 3. *eig_sym / *eig_herm & *eig_herm_select (*stebz + *stein) & *hegst
// ============================================================================

template <typename T>
bool eig_herm_inplace_impl(EigJob job, MatrixUplo uplo, usize n, T* A, usize lda, RealOf<T>* D,
                           Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return true;
    if (n == 1) {
        D[0] = real_part(A[0]);
        if (job == EigJob::Vec) A[0] = one_val<T>();
        return true;
    }

    ArenaTemp scratch = get_scratch(alloc);

    // If Upper is requested, mirror Upper into Lower of contiguous scratch W (NaN-safe for untouched Lower triangle)
    T* work_A = A;
    usize work_ld = lda;
    Array<T> W_storage(scratch.allocator());
    if (uplo == MatrixUplo::Upper) {
        W_storage.resize(n * n);
        work_A = W_storage.data();
        work_ld = n;
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < j; ++i) {
                work_A[j + i * n] = conj_val(A[i + j * lda]);
            }
            work_A[j + j * n] = T(real_part(A[j + j * lda]));
        }
    }

    Array<R> e(n - 1, R(0), scratch.allocator());
    Array<T> tau(n - 1, zero_val<T>(), scratch.allocator());
    tridiag_factor_impl(MatrixUplo::Lower, n, work_A, work_ld, D, e.data(), tau.data(), scratch.allocator());

    if (job == EigJob::NoVec) {
        return sterf_impl(n, D, e.data());
    }

    Array<R> Z(n * n, R(0), scratch.allocator());
    if (!stedc_impl(n, D, e.data(), Z.data(), n, scratch.allocator())) return false;

    if constexpr (kIsComplex<T>) {
        // Lift real eigenvectors Z -> U_tmp without clobbering reflectors in work_A (work_A == A when Lower)
        Array<T> U_tmp(n * n, zero_val<T>(), scratch.allocator());
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                U_tmp[i + j * n] = T(Z[i + j * n], R(0));
            }
        }
        qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n - 1, n, n - 1, work_A + 1, work_ld, tau.data(),
                    U_tmp.data() + 1, n, scratch.allocator());
        copy_rect(n, n, U_tmp.data(), n, A, lda);
    } else {
        if (uplo == MatrixUplo::Lower) {
            // Apply Q from A + 1 BEFORE overwriting A with Z, wait: copy Z to temp or copy A_trid to W?
            // Notice W_storage wasn't allocated when uplo == Lower! We can apply Q in Z directly (Z is already n x n!),
            // then copy Z -> A! Zero extra allocation!
            qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n - 1, n, n - 1, work_A + 1, work_ld, tau.data(),
                        Z.data() + 1, n, scratch.allocator());
            copy_rect(n, n, Z.data(), n, A, lda);
        } else {
            copy_rect(n, n, Z.data(), n, A, lda);
            qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n - 1, n, n - 1, work_A + 1, work_ld, tau.data(),
                        A + 1, lda, scratch.allocator());
        }
    }
    return true;
}

template <typename R>
usize sturm_count(usize n, const R* d, const R* e2, R x, R pivmin) noexcept {
    usize neg = 0;
    R s = d[0] - x;
    if (s <= R(0)) ++neg;
    for (usize i = 1; i < n; ++i) {
        if (keel::abs(s) < pivmin) s = -pivmin;
        s = (d[i] - x) - e2[i - 1] / s;
        if (s <= R(0)) ++neg;
    }
    return neg;
}

// Tridiagonal bisection (*stebz) + inverse iteration (*stein) + QR backtransform (*ormtr)
template <typename T>
bool eig_herm_select_impl(EigJob job, EigRange range, MatrixUplo uplo, usize n, const T* A, usize lda, RealOf<T> vl,
                          RealOf<T> vu, usize il, usize iu, RealOf<T> abstol_in, usize* m_out, RealOf<T>* D, T* V,
                          usize ldv, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m_out) *m_out = 0;
    if (n == 0) return true;
    if (range == EigRange::Value && !(vl < vu)) return false;
    if (range == EigRange::Index && (il > iu || iu >= n)) return false;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> W(n * n, zero_val<T>(), scratch.allocator());
    if (uplo == MatrixUplo::Lower) {
        for (usize j = 0; j < n; ++j) {
            for (usize i = j; i < n; ++i) {
                W[i + j * n] = (i == j) ? T(real_part(A[i + j * lda])) : A[i + j * lda];
            }
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i <= j; ++i) {
                W[j + i * n] = (i == j) ? T(real_part(A[i + j * lda])) : conj_val(A[i + j * lda]);
            }
        }
    }

    Array<R> d(n, R(0), scratch.allocator());
    Array<R> e(n - 1, R(0), scratch.allocator());
    Array<T> tau(n > 1 ? (n - 1) : 1, zero_val<T>(), scratch.allocator());
    tridiag_factor_impl(MatrixUplo::Lower, n, W.data(), n, d.data(), e.data(), tau.data(), scratch.allocator());

    if (range == EigRange::All) {
        if (job == EigJob::NoVec) {
            keel::mem_copy(D, d.data(), n * sizeof(R));
            if (!sterf_impl(n, D, e.data())) return false;
        } else {
            keel::mem_copy(D, d.data(), n * sizeof(R));
            Array<R> Z(n * n, R(0), scratch.allocator());
            if (!stedc_impl(n, D, e.data(), Z.data(), n, scratch.allocator())) return false;
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < n; ++i) {
                    if constexpr (kIsComplex<T>) {
                        V[i + j * ldv] = T(Z[i + j * n], R(0));
                    } else {
                        V[i + j * ldv] = Z[i + j * n];
                    }
                }
            }
            if (n > 1) {
                qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n - 1, n, n - 1, W.data() + 1, n, tau.data(),
                            V + 1, ldv, scratch.allocator());
            }
        }
        if (m_out) *m_out = n;
        return true;
    }

    // Gershgorin bounds [g_lo, g_hi]
    R g_lo = d[0] - (n > 1 ? keel::abs(e[0]) : R(0));
    R g_hi = d[0] + (n > 1 ? keel::abs(e[0]) : R(0));
    for (usize i = 1; i < n; ++i) {
        const R off = keel::abs(e[i - 1]) + (i + 1 < n ? keel::abs(e[i]) : R(0));
        g_lo = linalg_detail::linalg_min(g_lo, d[i] - off);
        g_hi = linalg_detail::linalg_max(g_hi, d[i] + off);
    }
    const R eps = Limits<R>::kEpsilon;
    const R span = linalg_detail::linalg_max(R(1), g_hi - g_lo);
    g_lo -= R(8) * eps * span;
    g_hi += R(8) * eps * span;

    Array<R> e2(n > 1 ? (n - 1) : 1, R(0), scratch.allocator());
    R max_e2 = R(0);
    for (usize i = 0; i + 1 < n; ++i) {
        e2[i] = e[i] * e[i];
        max_e2 = linalg_detail::linalg_max(max_e2, e2[i]);
    }
    const R pivmin = Limits<R>::kMinPositive * linalg_detail::linalg_max(R(1), max_e2);
    const R abstol = (abstol_in > R(0)) ? abstol_in : (R(2) * Limits<R>::kMinPositive);

    usize target_lo = 0, target_hi = 0;
    R s_lo = g_lo, s_hi = g_hi;
    if (range == EigRange::Value) {
        s_lo = vl;
        s_hi = vu;
        target_lo = sturm_count(n, d.data(), e2.data(), vl, pivmin);
        target_hi = sturm_count(n, d.data(), e2.data(), vu, pivmin);
    } else {
        target_lo = il;
        target_hi = iu + 1;
    }
    if (target_hi <= target_lo) {
        if (m_out) *m_out = 0;
        return true;
    }
    const usize m = target_hi - target_lo;
    if (m_out) *m_out = m;

    // Interval bisection for each eigenvalue k in [target_lo .. target_hi - 1]
    for (usize p = 0; p < m; ++p) {
        const usize k = target_lo + p;
        R lo = s_lo;
        R hi = s_hi;
        if (sturm_count(n, d.data(), e2.data(), lo, pivmin) > k) lo = g_lo;
        if (sturm_count(n, d.data(), e2.data(), hi, pivmin) < k + 1) hi = g_hi;
        for (usize it = 0; it < 100; ++it) {
            const R tol = linalg_detail::linalg_max(abstol, R(4) * eps * (keel::abs(lo) + keel::abs(hi)));
            if (hi - lo <= tol) break;
            const R mid = R(0.5) * (lo + hi);
            if (mid == lo || mid == hi) break;
            if (sturm_count(n, d.data(), e2.data(), mid, pivmin) >= k + 1) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        D[p] = R(0.5) * (lo + hi);
    }

    if (job == EigJob::NoVec) return true;

    // Inverse iteration (*stein) for selected eigenvectors + cluster reorthogonalization
    Array<R> Z(n * m, R(0), scratch.allocator());
    Array<R> dl(n, R(0), scratch.allocator()), dm(n, R(0), scratch.allocator()), du(n, R(0), scratch.allocator()),
        du2(n, R(0), scratch.allocator()), zvec(n, R(0), scratch.allocator());
    Array<u8> piv_swap(n, u8{0}, scratch.allocator());
    const R onenrm = linalg_detail::linalg_max(R(1), linalg_detail::linalg_max(keel::abs(g_lo), keel::abs(g_hi)));
    const R sep_tol = R(1e-3) * onenrm;
    const R ortol = eps * onenrm;

    for (usize p = 0; p < m; ++p) {
        R sigma = D[p];
        // Slight perturbation if eigenvalues are identical to help convergence
        if (p > 0 && keel::abs(sigma - D[p - 1]) <= R(10) * eps * onenrm) {
            sigma = D[p - 1] + R(12) * eps * onenrm;
        }
        // Deterministic initial vector
        for (usize i = 0; i < n; ++i) {
            const R ang = R(1.7) * as<R>(i + 1) + R(0.31) * as<R>(p + 1);
            zvec[i] = keel::cos(ang);
        }

        // Factor T - sigma * I with partial pivoting (3-diagonal LU)
        for (usize i = 0; i < n; ++i) {
            dm[i] = d[i] - sigma;
            du[i] = (i + 1 < n) ? e[i] : R(0);
            du2[i] = R(0);
            dl[i] = (i > 0) ? e[i - 1] : R(0);
            piv_swap[i] = 0;
        }
        for (usize i = 0; i + 1 < n; ++i) {
            if (keel::abs(dl[i + 1]) > keel::abs(dm[i])) {
                piv_swap[i] = 1;
                keel::swap(dm[i], dl[i + 1]);
                const R t1 = du[i];
                du[i] = dm[i + 1];
                dm[i + 1] = t1;
                if (i + 2 < n) {
                    du2[i] = e[i + 1];
                    du[i + 1] = R(0);
                }
            }
            R piv = dm[i];
            if (keel::abs(piv) <= ortol) {
                piv = (piv >= R(0)) ? ortol : -ortol;
                dm[i] = piv;
            }
            const R fac = dl[i + 1] / piv;
            dl[i + 1] = fac;
            dm[i + 1] -= fac * du[i];
            if (piv_swap[i] != 0 && i + 2 < n) {
                du[i + 1] = -fac * du2[i];
            }
        }
        if (keel::abs(dm[n - 1]) <= ortol) dm[n - 1] = (dm[n - 1] >= R(0)) ? ortol : -ortol;

        // 5 inverse power iterations
        for (usize it = 0; it < 5; ++it) {
            // Forward solve
            for (usize i = 0; i + 1 < n; ++i) {
                if (piv_swap[i] != 0) keel::swap(zvec[i], zvec[i + 1]);
                zvec[i + 1] -= dl[i + 1] * zvec[i];
            }
            // Back solve
            for (usize ii = n; ii-- > 0;) {
                R rhs = zvec[ii];
                if (ii + 1 < n) rhs -= du[ii] * zvec[ii + 1];
                if (ii + 2 < n) rhs -= du2[ii] * zvec[ii + 2];
                zvec[ii] = rhs / dm[ii];
            }
            // Reorthogonalize against clustered earlier eigenvectors
            for (usize prev = p; prev-- > 0;) {
                if (keel::abs(D[p] - D[prev]) > sep_tol) break;
                const R dp = dot(n, Z.data() + prev * n, zvec.data());
                axpy(n, -dp, Z.data() + prev * n, zvec.data());
            }
            const R nrm = nrm2(n, zvec.data());
            if (nrm > R(0)) scal(n, R(1) / nrm, zvec.data());
        }
        keel::mem_copy(Z.data() + p * n, zvec.data(), n * sizeof(R));
    }

    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) {
            if constexpr (kIsComplex<T>) {
                V[i + j * ldv] = T(Z[i + j * n], R(0));
            } else {
                V[i + j * ldv] = Z[i + j * n];
            }
        }
    }
    if (n > 1) {
        qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n - 1, m, n - 1, W.data() + 1, n, tau.data(),
                    V + 1, ldv, scratch.allocator());
    }
    return true;
}

// Unblocked + blocked two-sided generalized reduction (*sygst / *hegst)
template <typename T>
void hegst_unblocked(GenEigType itype, MatrixUplo uplo, usize n, T* A, usize lda, const T* B, usize ldb) noexcept {
    using R = RealOf<T>;
    if (itype == GenEigType::Type1) {
        if (uplo == MatrixUplo::Upper) {
            // A <- U^{-H} * A * U^{-1}
            for (usize k = 0; k < n; ++k) {
                const R bkk = real_part(B[k + k * ldb]);
                const R akk = real_part(A[k + k * lda]) / (bkk * bkk);
                A[k + k * lda] = T(akk);
                if (k + 1 < n) {
                    const usize rem = n - k - 1;
                    // Row k: A[k, k+1:] /= bkk, then -= 0.5 * akk * B[k, k+1:]
                    for (usize j = k + 1; j < n; ++j) {
                        A[k + j * lda] = A[k + j * lda] / bkk - T(R(0.5) * akk) * B[k + j * ldb];
                    }
                    // Symmetric rank-2 update on trailing Upper A[k+1:, k+1:]
                    for (usize j = k + 1; j < n; ++j) {
                        for (usize i = k + 1; i <= j; ++i) {
                            A[i + j * lda] -= conj_val(B[k + i * ldb]) * A[k + j * lda] +
                                              conj_val(A[k + i * lda]) * B[k + j * ldb];
                        }
                    }
                    for (usize j = k + 1; j < n; ++j) {
                        A[k + j * lda] -= T(R(0.5) * akk) * B[k + j * ldb];
                    }
                    // Apply U22^{-H} from left on row k -> solve U22^T/H x = row^H
                    // Wait: row k stored as A[k, k+1:] needs A[k, k+1:] <- A[k, k+1:] * U22^{-1} !!
                    keel::unused(rem);
                }
            }
        }
    }
    keel::unused(A, B);
}

template <typename T>
bool eig_herm_generalized_impl(GenEigType itype, EigJob job, MatrixUplo uplo, usize n, T* A, usize lda, T* B,
                               usize ldb, RealOf<T>* D, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return true;
    if (cholesky_factor(uplo, n, B, ldb) != 0) return false;

    const usize nb = (n >= 256) ? 64 : 32;

    if (itype == GenEigType::Type1) {
        if (uplo == MatrixUplo::Upper) {
            // A <- U^{-H} * A * U^{-1} blocked
            for (usize k = 0; k < n; k += nb) {
                const usize kb = linalg_detail::linalg_min(nb, n - k);
                // Diagonal block reduction unblocked
                for (usize j = 0; j < kb; ++j) {
                    const usize gj = k + j;
                    const R bjj = real_part(B[gj + gj * ldb]);
                    const R ajj = real_part(A[gj + gj * lda]) / (bjj * bjj);
                    A[gj + gj * lda] = T(ajj);
                    if (j + 1 < kb) {
                        const usize sub = kb - j - 1;
                        alignas(64) T row_a[64];
                        alignas(64) T row_b[64];
                        for (usize c = 0; c < sub; ++c) {
                            const T bv = B[gj + (gj + 1 + c) * ldb];
                            const T av = A[gj + (gj + 1 + c) * lda] / bjj - T(R(0.5) * ajj) * bv;
                            row_b[c] = conj_val(bv);
                            row_a[c] = conj_val(av);
                        }
                        if constexpr (kIsComplex<T>) {
                            her2(MatrixUplo::Upper, sub, -one_val<T>(), row_a, 1, row_b, 1,
                                 A + (gj + 1) + (gj + 1) * lda, lda);
                        } else {
                            syr2(MatrixUplo::Upper, sub, -one_val<T>(), row_a, 1, row_b, 1,
                                 A + (gj + 1) + (gj + 1) * lda, lda);
                        }
                        for (usize c = 0; c < sub; ++c) {
                            row_a[c] -= T(R(0.5) * ajj) * row_b[c];
                        }
                        if constexpr (kIsComplex<T>) {
                            for (usize c = 0; c < sub; ++c) A[gj + (gj + 1 + c) * lda] = conj_val(row_a[c]);
                            trsm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit,
                                 1, sub, one_val<T>(), B + (gj + 1) + (gj + 1) * ldb, ldb,
                                 A + gj + (gj + 1) * lda, lda);
                        } else {
                            trsv(MatrixUplo::Upper, MatrixTranspose::Trans, MatrixDiag::NonUnit, sub,
                                 B + (gj + 1) + (gj + 1) * ldb, ldb, row_a, 1);
                            for (usize c = 0; c < sub; ++c) A[gj + (gj + 1 + c) * lda] = row_a[c];
                        }
                    }
                }
                if (k + kb < n) {
                    const usize rem = n - k - kb;
                    // A12 <- U11^{-H} * A12
                    trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, kb, rem,
                         one_val<T>(), B + k + k * ldb, ldb, A + k + (k + kb) * lda, lda);
                    // A12 <- A12 - 0.5 * A11 * B12
                    if constexpr (kIsComplex<T>) {
                        hemm(MatrixSide::Left, MatrixUplo::Upper, kb, rem, -T(R(0.5)), A + k + k * lda, lda,
                             B + k + (k + kb) * ldb, ldb, one_val<T>(), A + k + (k + kb) * lda, lda);
                    } else {
                        symm(MatrixSide::Left, MatrixUplo::Upper, kb, rem, -T(R(0.5)), A + k + k * lda, lda,
                             B + k + (k + kb) * ldb, ldb, one_val<T>(), A + k + (k + kb) * lda, lda);
                    }
                    // A22 <- A22 - A12^H * B12 - B12^H * A12
                    if constexpr (kIsComplex<T>) {
                        her2k(MatrixUplo::Upper, MatrixTranspose::ConjTrans, rem, kb, -one_val<T>(),
                              A + k + (k + kb) * lda, lda, B + k + (k + kb) * ldb, ldb, R(1),
                              A + (k + kb) + (k + kb) * lda, lda);
                    } else {
                        syr2k(MatrixUplo::Upper, MatrixTranspose::ConjTrans, rem, kb, -one_val<T>(),
                              A + k + (k + kb) * lda, lda, B + k + (k + kb) * ldb, ldb, R(1),
                              A + (k + kb) + (k + kb) * lda, lda);
                    }
                    if constexpr (kIsComplex<T>) {
                        hemm(MatrixSide::Left, MatrixUplo::Upper, kb, rem, -T(R(0.5)), A + k + k * lda, lda,
                             B + k + (k + kb) * ldb, ldb, one_val<T>(), A + k + (k + kb) * lda, lda);
                    } else {
                        symm(MatrixSide::Left, MatrixUplo::Upper, kb, rem, -T(R(0.5)), A + k + k * lda, lda,
                             B + k + (k + kb) * ldb, ldb, one_val<T>(), A + k + (k + kb) * lda, lda);
                    }
                    trsm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, kb, rem,
                         one_val<T>(), B + (k + kb) + (k + kb) * ldb, ldb, A + k + (k + kb) * lda, lda);
                }
            }
        } else {
            // A <- L^{-1} * A * L^{-H} blocked
            for (usize k = 0; k < n; k += nb) {
                const usize kb = linalg_detail::linalg_min(nb, n - k);
                for (usize j = 0; j < kb; ++j) {
                    const usize gj = k + j;
                    const R bjj = real_part(B[gj + gj * ldb]);
                    const R ajj = real_part(A[gj + gj * lda]) / (bjj * bjj);
                    A[gj + gj * lda] = T(ajj);
                    if (j + 1 < kb) {
                        const usize sub = kb - j - 1;
                        T* a_col = A + (gj + 1) + gj * lda;
                        const T* b_col = B + (gj + 1) + gj * ldb;
                        scal(sub, R(1) / bjj, a_col);
                        axpy(sub, -T(R(0.5) * ajj), b_col, a_col);
                        if constexpr (kIsComplex<T>) {
                            her2(MatrixUplo::Lower, sub, -one_val<T>(), a_col, 1, b_col, 1,
                                 A + (gj + 1) + (gj + 1) * lda, lda);
                        } else {
                            syr2(MatrixUplo::Lower, sub, -one_val<T>(), a_col, 1, b_col, 1,
                                 A + (gj + 1) + (gj + 1) * lda, lda);
                        }
                        axpy(sub, -T(R(0.5) * ajj), b_col, a_col);
                        trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, sub,
                             B + (gj + 1) + (gj + 1) * ldb, ldb, a_col, 1);
                    }
                }
                if (k + kb < n) {
                    const usize rem = n - k - kb;
                    // A21 <- A21 * L11^{-H}
                    trsm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, rem, kb,
                         one_val<T>(), B + k + k * ldb, ldb, A + (k + kb) + k * lda, lda);
                    if constexpr (kIsComplex<T>) {
                        hemm(MatrixSide::Right, MatrixUplo::Lower, rem, kb, -T(R(0.5)), A + k + k * lda, lda,
                             B + (k + kb) + k * ldb, ldb, one_val<T>(), A + (k + kb) + k * lda, lda);
                    } else {
                        symm(MatrixSide::Right, MatrixUplo::Lower, rem, kb, -T(R(0.5)), A + k + k * lda, lda,
                             B + (k + kb) + k * ldb, ldb, one_val<T>(), A + (k + kb) + k * lda, lda);
                    }
                    if constexpr (kIsComplex<T>) {
                        her2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, kb, -one_val<T>(),
                              A + (k + kb) + k * lda, lda, B + (k + kb) + k * ldb, ldb, R(1),
                              A + (k + kb) + (k + kb) * lda, lda);
                    } else {
                        syr2k(MatrixUplo::Lower, MatrixTranspose::NoTrans, rem, kb, -one_val<T>(),
                              A + (k + kb) + k * lda, lda, B + (k + kb) + k * ldb, ldb, R(1),
                              A + (k + kb) + (k + kb) * lda, lda);
                    }
                    if constexpr (kIsComplex<T>) {
                        hemm(MatrixSide::Right, MatrixUplo::Lower, rem, kb, -T(R(0.5)), A + k + k * lda, lda,
                             B + (k + kb) + k * ldb, ldb, one_val<T>(), A + (k + kb) + k * lda, lda);
                    } else {
                        symm(MatrixSide::Right, MatrixUplo::Lower, rem, kb, -T(R(0.5)), A + k + k * lda, lda,
                             B + (k + kb) + k * ldb, ldb, one_val<T>(), A + (k + kb) + k * lda, lda);
                    }
                    trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, rem, kb,
                         one_val<T>(), B + (k + kb) + (k + kb) * ldb, ldb, A + (k + kb) + k * lda, lda);
                }
            }
        }
    } else {
        // Type 2 / Type 3: U * A * U^H (Upper) or L^H * A * L (Lower)
        if (uplo == MatrixUplo::Upper) {
            for (usize k = 0; k < n; k += nb) {
                const usize kb = linalg_detail::linalg_min(nb, n - k);
                if (k > 0) {
                    trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, k, kb,
                         one_val<T>(), B, ldb, A + k * lda, lda);
                    if constexpr (kIsComplex<T>) {
                        hemm(MatrixSide::Right, MatrixUplo::Upper, k, kb, T(R(0.5)), A + k + k * lda, lda,
                             B + k * ldb, ldb, one_val<T>(), A + k * lda, lda);
                    } else {
                        symm(MatrixSide::Right, MatrixUplo::Upper, k, kb, T(R(0.5)), A + k + k * lda, lda,
                             B + k * ldb, ldb, one_val<T>(), A + k * lda, lda);
                    }
                    if constexpr (kIsComplex<T>) {
                        her2k(MatrixUplo::Upper, MatrixTranspose::NoTrans, k, kb, one_val<T>(), A + k * lda, lda,
                              B + k * ldb, ldb, R(1), A, lda);
                        hemm(MatrixSide::Right, MatrixUplo::Upper, k, kb, T(R(0.5)), A + k + k * lda, lda,
                             B + k * ldb, ldb, one_val<T>(), A + k * lda, lda);
                    } else {
                        syr2k(MatrixUplo::Upper, MatrixTranspose::NoTrans, k, kb, one_val<T>(), A + k * lda, lda,
                              B + k * ldb, ldb, R(1), A, lda);
                        symm(MatrixSide::Right, MatrixUplo::Upper, k, kb, T(R(0.5)), A + k + k * lda, lda,
                             B + k * ldb, ldb, one_val<T>(), A + k * lda, lda);
                    }
                    trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, k, kb,
                         one_val<T>(), B + k + k * ldb, ldb, A + k * lda, lda);
                }
                // Unblocked on k .. k + kb - 1: A22 <- U22 * A22 * U22^H
                for (usize j = 0; j < kb; ++j) {
                    const usize gj = k + j;
                    const R bjj = real_part(B[gj + gj * ldb]);
                    const R ajj = real_part(A[gj + gj * lda]);
                    if (j > 0) {
                        trmv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, j, B + k + k * ldb, ldb,
                             A + k + gj * lda, 1);
                        axpy(j, T(R(0.5) * ajj), B + k + gj * ldb, A + k + gj * lda);
                        if constexpr (kIsComplex<T>) {
                            her2(MatrixUplo::Upper, j, one_val<T>(), A + k + gj * lda, 1, B + k + gj * ldb, 1,
                                 A + k + k * lda, lda);
                        } else {
                            syr2(MatrixUplo::Upper, j, one_val<T>(), A + k + gj * lda, 1, B + k + gj * ldb, 1,
                                 A + k + k * lda, lda);
                        }
                        axpy(j, T(R(0.5) * ajj), B + k + gj * ldb, A + k + gj * lda);
                        scal(j, bjj, A + k + gj * lda);
                    }
                    A[gj + gj * lda] = T(ajj * (bjj * bjj));
                }
            }
        } else {
            // A <- L^H * A * L blocked
            for (usize k = 0; k < n; k += nb) {
                const usize kb = linalg_detail::linalg_min(nb, n - k);
                if (k > 0) {
                    trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, kb, k,
                         one_val<T>(), B, ldb, A + k, lda);
                    if constexpr (kIsComplex<T>) {
                        hemm(MatrixSide::Left, MatrixUplo::Lower, kb, k, T(R(0.5)), A + k + k * lda, lda, B + k, ldb,
                             one_val<T>(), A + k, lda);
                        her2k(MatrixUplo::Lower, MatrixTranspose::ConjTrans, k, kb, one_val<T>(), A + k, lda, B + k,
                              ldb, R(1), A, lda);
                        hemm(MatrixSide::Left, MatrixUplo::Lower, kb, k, T(R(0.5)), A + k + k * lda, lda, B + k, ldb,
                             one_val<T>(), A + k, lda);
                    } else {
                        symm(MatrixSide::Left, MatrixUplo::Lower, kb, k, T(R(0.5)), A + k + k * lda, lda, B + k, ldb,
                             one_val<T>(), A + k, lda);
                        syr2k(MatrixUplo::Lower, MatrixTranspose::ConjTrans, k, kb, one_val<T>(), A + k, lda, B + k,
                              ldb, R(1), A, lda);
                        symm(MatrixSide::Left, MatrixUplo::Lower, kb, k, T(R(0.5)), A + k + k * lda, lda, B + k, ldb,
                             one_val<T>(), A + k, lda);
                    }
                    trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, kb, k,
                         one_val<T>(), B + k + k * ldb, ldb, A + k, lda);
                }
                for (usize j = 0; j < kb; ++j) {
                    const usize gj = k + j;
                    const R bjj = real_part(B[gj + gj * ldb]);
                    const R ajj = real_part(A[gj + gj * lda]);
                    if (j > 0) {
                        // A[gj, k:gj] <- ... operate via conjugated col buffer or scalar axpy/her2 on stride
                        for (usize c = k; c < gj; ++c) A[gj + c * lda] = conj_val(A[gj + c * lda]);
                        trmv(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, j, B + k + k * ldb, ldb,
                             A + gj + k * lda, as<isize>(lda));
                        for (usize c = k; c < gj; ++c) {
                            A[gj + c * lda] += T(R(0.5) * ajj) * conj_val(B[gj + c * ldb]);
                        }
                        for (usize c = k; c < gj; ++c) {
                            for (usize r = c; r < gj; ++r) {
                                A[r + c * lda] += A[gj + r * lda] * B[gj + c * ldb] +
                                                  conj_val(B[gj + r * ldb]) * conj_val(A[gj + c * lda]);
                            }
                        }
                        for (usize c = k; c < gj; ++c) {
                            A[gj + c * lda] = bjj * conj_val(A[gj + c * lda] + T(R(0.5) * ajj) * conj_val(B[gj + c * ldb]));
                        }
                    }
                    A[gj + gj * lda] = T(ajj * (bjj * bjj));
                }
            }
        }
    }

    if (!eig_herm_inplace_impl(job, uplo, n, A, lda, D, alloc)) return false;

    if (job == EigJob::Vec) {
        if (itype == GenEigType::Type1 || itype == GenEigType::Type2) {
            const MatrixTranspose trans_b = (uplo == MatrixUplo::Upper) ? MatrixTranspose::NoTrans : MatrixTranspose::ConjTrans;
            trsm(MatrixSide::Left, uplo, trans_b, MatrixDiag::NonUnit, n, n, one_val<T>(), B, ldb, A, lda);
        } else {
            const MatrixTranspose trans_b = (uplo == MatrixUplo::Upper) ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
            trmm(MatrixSide::Left, uplo, trans_b, MatrixDiag::NonUnit, n, n, one_val<T>(), B, ldb, A, lda);
        }
    }
    return true;
}

// ============================================================================
// 4. Backward-Compatible Skyline Cholesky Generalized Real Helpers
// ============================================================================

template <typename R>
bool try_cholesky_upper_skyline(const R* M, usize n, R* R_out, Allocator* scratch_alloc) noexcept {
    R diag_max = R(0);
    for (usize i = 0; i < n; ++i) diag_max = linalg_detail::linalg_max(diag_max, keel::abs(M[i + i * n]));
    if (!(diag_max > R(0))) return false;
    const R tol = R(16) * Limits<R>::kEpsilon * diag_max;

    Array<usize> first_nz(n, usize{0}, scratch_alloc);
    for (usize j = 0; j < n; ++j) {
        const R* mj = M + j * n;
        usize fnz = j;
        for (usize i = 0; i < j; ++i) {
            if (mj[i] != R(0)) {
                fnz = i;
                break;
            }
        }
        first_nz[j] = fnz;
    }

    for (usize j = 0; j < n; ++j) {
        R* rj = R_out + j * n;
        const usize fnz_j = first_nz[j];
        for (usize i = 0; i < fnz_j; ++i) rj[i] = R(0);
        for (usize i = fnz_j; i < j; ++i) {
            const R* ri = R_out + i * n;
            R s = M[i + j * n];
            const usize k_start = linalg_detail::linalg_max(first_nz[i], fnz_j);
            for (usize k = k_start; k < i; ++k) s -= ri[k] * rj[k];
            rj[i] = s / ri[i];
        }
        R sum = R(0);
        for (usize k = fnz_j; k < j; ++k) sum += rj[k] * rj[k];
        const R d = M[j + j * n] - sum;
        if (!(d > tol)) return false;
        rj[j] = keel::sqrt(d);
        for (usize i = j + 1; i < n; ++i) rj[i] = R(0);
    }
    return true;
}

template <typename R>
void form_symmetric_reduced(const R* M, const R* R_mat, usize n, R* C, Allocator* scratch_alloc) noexcept {
    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<R> C_work(n * n, R(0), scratch.allocator());
    copy_rect(n, n, M, n, C_work.data(), n);
    // R^-T M R^-1 = U^-T M U^-1: first solve U^T Y = M -> trsm(Left, Upper, Trans), then X U = Y -> trsm(Right, Upper, NoTrans)
    trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::Trans, MatrixDiag::NonUnit, n, n, R(1), R_mat, n,
         C_work.data(), n);
    trsm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, n, R(1), R_mat, n,
         C_work.data(), n);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i <= j; ++i) {
            const R v = R(0.5) * (C_work[i + j * n] + C_work[j + i * n]);
            C[i + j * n] = v;
            C[j + i * n] = v;
        }
    }
}

template <typename R>
bool eig_sym_generalized_compat_impl(const R* A, const R* B, usize n, R* V, R* D, Allocator* alloc) noexcept {
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);

    // Try fast BLAS-3 HPD path first: check if B is SPD via cholesky_factor
    Array<R> A_work(n * n, R(0), scratch.allocator());
    Array<R> B_work(n * n, R(0), scratch.allocator());
    copy_rect(n, n, A, n, A_work.data(), n);
    copy_rect(n, n, B, n, B_work.data(), n);
    if (eig_herm_generalized_impl(GenEigType::Type1, EigJob::Vec, MatrixUplo::Lower, n, A_work.data(), n, B_work.data(),
                                  n, D, scratch.allocator())) {
        copy_rect(n, n, A_work.data(), n, V, n);
        return true;
    }

    // Fallback when B is singular/indefinite and A is SPD: reciprocal reduction
    Array<R> R_mat(n * n, R(0), scratch.allocator());
    if (!try_cholesky_upper_skyline(A, n, R_mat.data(), scratch.allocator())) return false;

    Array<R> C(n * n, R(0), scratch.allocator());
    Array<R> Q(n * n, R(0), scratch.allocator());
    Array<R> dmu(n, R(0), scratch.allocator());
    form_symmetric_reduced(B, R_mat.data(), n, C.data(), scratch.allocator());
    eig_herm_inplace_impl(EigJob::Vec, MatrixUplo::Lower, n, C.data(), n, dmu.data(), scratch.allocator());
    copy_rect(n, n, C.data(), n, Q.data(), n);

    trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, n, R(1), R_mat.data(), n,
         Q.data(), n);

    R mu_max = R(0);
    for (usize j = 0; j < n; ++j) mu_max = linalg_detail::linalg_max(mu_max, keel::abs(dmu[j]));
    const R mu_tol = R(1e-11) * linalg_detail::linalg_max(R(1), mu_max);

    Array<R> lam(n, R(0), scratch.allocator());
    Array<usize> order(n, usize{0}, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        order[j] = j;
        const R mu = dmu[j];
        lam[j] = (keel::abs(mu) > mu_tol) ? (R(1) / mu) : Limits<R>::infinity();
        usize i_max = 0;
        R max_abs = R(0);
        for (usize i = 0; i < n; ++i) {
            const R a = keel::abs(Q[i + j * n]);
            if (a > max_abs) {
                max_abs = a;
                i_max = i;
            }
        }
        if (max_abs > R(0)) {
            const R s = Q[i_max + j * n];
            for (usize i = 0; i < n; ++i) Q[i + j * n] /= s;
        }
    }

    for (usize i = 0; i + 1 < n; ++i) {
        usize best = i;
        for (usize j = i + 1; j < n; ++j) {
            if (lam[order[j]] < lam[order[best]]) best = j;
        }
        if (best != i) keel::swap(order[i], order[best]);
    }
    for (usize col = 0; col < n; ++col) {
        D[col] = lam[order[col]];
        keel::mem_copy(V + col * n, Q.data() + order[col] * n, n * sizeof(R));
    }
    return true;
}

template <typename R>
bool eigs_sym_generalized_smallest_abs_impl(const R* A, const R* B, usize n, usize k, R* V, R* D,
                                            Allocator* alloc) noexcept {
    if (n == 0 || k == 0 || k > n) return false;

    ArenaTemp scratch = get_scratch(alloc);

    Array<usize> a_first_nz(n, usize{0}, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        const R* aj = A + j * n;
        usize fnz = j;
        for (usize i = 0; i < j; ++i) {
            if (aj[i] != R(0)) {
                fnz = i;
                break;
            }
        }
        a_first_nz[j] = fnz;
    }

    Array<R> RA(n * n, R(0), scratch.allocator());
    if (!try_cholesky_upper_skyline(A, n, RA.data(), scratch.allocator())) return false;

    Array<usize> b_first(n, usize{0}, scratch.allocator());
    Array<usize> b_last(n, usize{0}, scratch.allocator());
    bool b_diag_all_pos = true;
    for (usize j = 0; j < n; ++j) {
        const R* bj = B + j * n;
        if (!(bj[j] > R(0))) b_diag_all_pos = false;
        usize fnz = n, lnz = 0;
        for (usize i = 0; i < n; ++i) {
            if (bj[i] != R(0)) {
                if (fnz == n) fnz = i;
                lnz = i + 1;
            }
        }
        b_first[j] = fnz;
        b_last[j] = lnz;
    }

    const R* R_mat = RA.data();
    auto solve_rt = [&](const R* rhs, R* y) noexcept {
        for (usize i = 0; i < n; ++i) {
            const R* ri = R_mat + i * n;
            R s = rhs[i];
            for (usize p = a_first_nz[i]; p < i; ++p) s -= ri[p] * y[p];
            y[i] = s / ri[i];
        }
    };
    auto solve_r = [&](const R* rhs, R* x) noexcept {
        keel::mem_copy(x, rhs, n * sizeof(R));
        for (usize ii = n; ii-- > 0;) {
            const R* ri = R_mat + ii * n;
            const R xi = x[ii] / ri[ii];
            x[ii] = xi;
            if (xi != R(0)) {
                for (usize p = a_first_nz[ii]; p < ii; ++p) x[p] -= ri[p] * xi;
            }
        }
    };
    auto matvec_b = [&](const R* z, R* u) noexcept {
        for (usize i = 0; i < n; ++i) u[i] = R(0);
        for (usize j = 0; j < n; ++j) {
            const R zj = z[j];
            if (zj == R(0)) continue;
            const usize f = b_first[j], l = b_last[j];
            const R* bj = B + j * n;
            for (usize i = f; i < l; ++i) u[i] += bj[i] * zj;
        }
    };

    const usize m = linalg_detail::linalg_min(n, linalg_detail::linalg_max(3 * k + 24, usize{64}));
    Array<R> Q(n * m, R(0), scratch.allocator());
    Array<R> alpha(m, R(0), scratch.allocator());
    Array<R> beta(m, R(0), scratch.allocator());
    Array<R> z_buf(n, R(0), scratch.allocator());
    Array<R> u_buf(n, R(0), scratch.allocator());
    Array<R> w_buf(n, R(0), scratch.allocator());

    R* q0 = Q.data();
    u64 seed = 0x9E3779B97F4A7C15ULL;
    R norm0 = R(0);
    for (usize i = 0; i < n; ++i) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        const R val = as<R>(as<i64>(seed * 0x2545F4914F6CDD1DULL)) * (R(1) / R(9223372036854775808.0));
        q0[i] = val;
        norm0 += val * val;
    }
    norm0 = keel::sqrt(norm0);
    scal(n, R(1) / norm0, q0);

    usize m_actual = 0;
    for (usize j = 0; j < m; ++j) {
        const R* qj = Q.data() + j * n;
        solve_r(qj, z_buf.data());
        matvec_b(z_buf.data(), u_buf.data());
        solve_rt(u_buf.data(), w_buf.data());

        alpha[j] = dot(n, qj, w_buf.data());
        for (usize pass = 0; pass < 2; ++pass) {
            for (usize r = 0; r <= j; ++r) {
                const R dp = dot(n, Q.data() + r * n, w_buf.data());
                axpy(n, -dp, Q.data() + r * n, w_buf.data());
            }
        }
        const R bnorm = nrm2(n, w_buf.data());
        beta[j] = bnorm;
        m_actual = j + 1;

        if (j + 1 < m) {
            R* q_next = Q.data() + (j + 1) * n;
            if (bnorm > R(1e-14)) {
                keel::mem_copy(q_next, w_buf.data(), n * sizeof(R));
                scal(n, R(1) / bnorm, q_next);
            } else {
                for (usize i = 0; i < n; ++i) q_next[i] = ((i + j) % 2 == 0) ? R(1) : R(-1);
                for (usize pass = 0; pass < 2; ++pass) {
                    for (usize r = 0; r <= j; ++r) {
                        const R dp = dot(n, Q.data() + r * n, q_next);
                        axpy(n, -dp, Q.data() + r * n, q_next);
                    }
                }
                const R nrm = nrm2(n, q_next);
                if (nrm <= R(1e-14)) break;
                scal(n, R(1) / nrm, q_next);
            }
        }
    }

    if (m_actual < k) return false;

    Array<R> S(m_actual * m_actual, R(0), scratch.allocator());
    Array<R> d_trid(m_actual, R(0), scratch.allocator());
    Array<R> e_trid(m_actual > 1 ? (m_actual - 1) : 1, R(0), scratch.allocator());
    for (usize i = 0; i < m_actual; ++i) {
        d_trid[i] = alpha[i];
        if (i + 1 < m_actual) e_trid[i] = beta[i];
    }
    stedc_impl(m_actual, d_trid.data(), e_trid.data(), S.data(), m_actual, scratch.allocator());

    R mu_max = R(0);
    for (usize i = 0; i < m_actual; ++i) mu_max = linalg_detail::linalg_max(mu_max, keel::abs(d_trid[i]));
    const R mu_tol = R(1e-12) * linalg_detail::linalg_max(R(1), mu_max);

    Array<usize> idx(m_actual, usize{0}, scratch.allocator());
    for (usize i = 0; i < m_actual; ++i) idx[i] = i;
    for (usize i = 0; i < k; ++i) {
        usize best = i;
        for (usize j = i + 1; j < m_actual; ++j) {
            if (keel::abs(d_trid[idx[j]]) > keel::abs(d_trid[idx[best]])) best = j;
        }
        if (best != i) keel::swap(idx[i], idx[best]);
    }
    auto lambda_of = [&](usize r) noexcept -> R {
        const R mu = d_trid[r];
        return (keel::abs(mu) > mu_tol) ? (R(1) / mu) : Limits<R>::infinity();
    };
    for (usize i = 0; i + 1 < k; ++i) {
        usize best = i;
        for (usize j = i + 1; j < k; ++j) {
            if (lambda_of(idx[j]) < lambda_of(idx[best])) best = j;
        }
        if (best != i) keel::swap(idx[i], idx[best]);
    }

    for (usize col = 0; col < k; ++col) {
        const usize r = idx[col];
        const R mu = d_trid[r];
        D[col] = lambda_of(r);
        gemv(MatrixTranspose::NoTrans, n, m_actual, R(1), Q.data(), n, S.data() + r * m_actual, 1, R(0), z_buf.data(), 1);
        R* vcol = V + col * n;
        solve_r(z_buf.data(), vcol);
        if (b_diag_all_pos && mu > mu_tol) {
            matvec_b(vcol, u_buf.data());
            const R b_norm_sq = dot(n, vcol, u_buf.data());
            if (b_norm_sq > R(0)) scal(n, R(1) / keel::sqrt(b_norm_sq), vcol);
        } else {
            usize i_max = 0;
            R max_abs = R(0);
            for (usize i = 0; i < n; ++i) {
                const R a = keel::abs(vcol[i]);
                if (a > max_abs) {
                    max_abs = a;
                    i_max = i;
                }
            }
            if (max_abs > R(0)) scal(n, R(1) / vcol[i_max], vcol);
        }
    }
    return true;
}

} // namespace

// ============================================================================
// Public Instantiations
// ============================================================================

namespace lapack {

template <LinalgScalar T>
void tridiag_factor(
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    RealOf<T>* d,
    RealOf<T>* e,
    T* tau,
    Allocator* alloc
) {
    tridiag_factor_impl(uplo, n, a, lda, d, e, tau, alloc);
}

template <RealScalar R>
bool tridiag_eig(EigJob job, usize n, R* d, R* e, R* z, usize ldz, Allocator* alloc) {
    if (job == EigJob::NoVec) return sterf_impl(n, d, e);
    return stedc_impl(n, d, e, z, ldz, alloc);
}

template <LinalgScalar T>
bool eig_herm(EigJob job, MatrixUplo uplo, usize n, T* a, usize lda, RealOf<T>* d, Allocator* alloc) {
    return eig_herm_inplace_impl(job, uplo, n, a, lda, d, alloc);
}

template <LinalgScalar T>
bool eig_herm_select(
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    usize n,
    const T* a,
    usize lda,
    RealOf<T> vl,
    RealOf<T> vu,
    usize il,
    usize iu,
    RealOf<T> abstol,
    usize* m_out,
    RealOf<T>* d,
    T* v,
    usize ldv,
    Allocator* alloc
) {
    return eig_herm_select_impl(job, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m_out, d, v, ldv, alloc);
}

template <LinalgScalar T>
bool eig_herm_generalized(
    GenEigType itype,
    EigJob job,
    MatrixUplo uplo,
    usize n,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    RealOf<T>* d,
    Allocator* alloc
) {
    return eig_herm_generalized_impl(itype, job, uplo, n, a, lda, b, ldb, d, alloc);
}

template <RealScalar R>
bool eig_sym(EigJob job, MatrixUplo uplo, usize n, R* a, usize lda, R* d, Allocator* alloc) {
    return eig_herm_inplace_impl(job, uplo, n, a, lda, d, alloc);
}

template <RealScalar R>
bool eig_sym_select(
    EigJob job,
    EigRange range,
    MatrixUplo uplo,
    usize n,
    const R* a,
    usize lda,
    R vl,
    R vu,
    usize il,
    usize iu,
    R abstol,
    usize* m_out,
    R* d,
    R* v,
    usize ldv,
    Allocator* alloc
) {
    return eig_herm_select_impl(job, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m_out, d, v, ldv, alloc);
}

template void tridiag_factor<f32>(MatrixUplo, usize, f32*, usize, f32*, f32*, f32*, Allocator*);
template void tridiag_factor<f64>(MatrixUplo, usize, f64*, usize, f64*, f64*, f64*, Allocator*);
template void tridiag_factor<c32>(MatrixUplo, usize, c32*, usize, f32*, f32*, c32*, Allocator*);
template void tridiag_factor<c64>(MatrixUplo, usize, c64*, usize, f64*, f64*, c64*, Allocator*);

template bool tridiag_eig<f32>(EigJob, usize, f32*, f32*, f32*, usize, Allocator*);
template bool tridiag_eig<f64>(EigJob, usize, f64*, f64*, f64*, usize, Allocator*);

template bool eig_herm<f32>(EigJob, MatrixUplo, usize, f32*, usize, f32*, Allocator*);
template bool eig_herm<f64>(EigJob, MatrixUplo, usize, f64*, usize, f64*, Allocator*);
template bool eig_herm<c32>(EigJob, MatrixUplo, usize, c32*, usize, f32*, Allocator*);
template bool eig_herm<c64>(EigJob, MatrixUplo, usize, c64*, usize, f64*, Allocator*);

template bool eig_herm_select<f32>(EigJob, EigRange, MatrixUplo, usize, const f32*, usize, f32, f32, usize, usize, f32, usize*, f32*, f32*, usize, Allocator*);
template bool eig_herm_select<f64>(EigJob, EigRange, MatrixUplo, usize, const f64*, usize, f64, f64, usize, usize, f64, usize*, f64*, f64*, usize, Allocator*);
template bool eig_herm_select<c32>(EigJob, EigRange, MatrixUplo, usize, const c32*, usize, f32, f32, usize, usize, f32, usize*, f32*, c32*, usize, Allocator*);
template bool eig_herm_select<c64>(EigJob, EigRange, MatrixUplo, usize, const c64*, usize, f64, f64, usize, usize, f64, usize*, f64*, c64*, usize, Allocator*);

template bool eig_herm_generalized<f32>(GenEigType, EigJob, MatrixUplo, usize, f32*, usize, f32*, usize, f32*, Allocator*);
template bool eig_herm_generalized<f64>(GenEigType, EigJob, MatrixUplo, usize, f64*, usize, f64*, usize, f64*, Allocator*);
template bool eig_herm_generalized<c32>(GenEigType, EigJob, MatrixUplo, usize, c32*, usize, c32*, usize, f32*, Allocator*);
template bool eig_herm_generalized<c64>(GenEigType, EigJob, MatrixUplo, usize, c64*, usize, c64*, usize, f64*, Allocator*);

template bool eig_sym<f32>(EigJob, MatrixUplo, usize, f32*, usize, f32*, Allocator*);
template bool eig_sym<f64>(EigJob, MatrixUplo, usize, f64*, usize, f64*, Allocator*);

template bool eig_sym_select<f32>(EigJob, EigRange, MatrixUplo, usize, const f32*, usize, f32, f32, usize, usize, f32, usize*, f32*, f32*, usize, Allocator*);
template bool eig_sym_select<f64>(EigJob, EigRange, MatrixUplo, usize, const f64*, usize, f64, f64, usize, usize, f64, usize*, f64*, f64*, usize, Allocator*);

} // namespace lapack

namespace detail {

template <RealScalar R>
bool eig_sym_generalized(const R* a, const R* b, usize n, R* v, R* d, Allocator* alloc) {
    return eig_sym_generalized_compat_impl(a, b, n, v, d, alloc);
}

template <RealScalar R>
bool eigs_sym_generalized_smallest_abs(const R* a, const R* b, usize n, usize k, R* v, R* d, Allocator* alloc) {
    return eigs_sym_generalized_smallest_abs_impl(a, b, n, k, v, d, alloc);
}

template bool eig_sym_generalized<f32>(const f32*, const f32*, usize, f32*, f32*, Allocator*);
template bool eig_sym_generalized<f64>(const f64*, const f64*, usize, f64*, f64*, Allocator*);

template bool eigs_sym_generalized_smallest_abs<f32>(const f32*, const f32*, usize, usize, f32*, f32*, Allocator*);
template bool eigs_sym_generalized_smallest_abs<f64>(const f64*, const f64*, usize, usize, f64*, f64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
