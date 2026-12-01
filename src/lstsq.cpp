#include "qr_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using qr_detail::abs_mod;
using qr_detail::conj_val;
using qr_detail::copy_rect;
using qr_detail::dot_contig;
using qr_detail::is_zero_val;
using qr_detail::kIsComplex;
using qr_detail::larf_col_left;
using qr_detail::larfg_impl;
using qr_detail::one_val;
using qr_detail::real_part;
using qr_detail::ReflectorDirect;
using qr_detail::scale_block_inplace;
using qr_detail::zero_val;

template <typename T>
void apply_scl_factor(usize m, usize n, RealOf<T> from, RealOf<T> to, T* A, usize lda) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0 || from == to) return;
    const R factor = to / from;
    if (keel::is_finite(factor) && factor != R(0)) {
        scale_block_inplace(m, n, factor, A, lda);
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
        scale_block_inplace(m, n, mul, A, lda);
        if (done) break;
    }
}

// ============================================================================
// 1. Blocked Column-Pivoted QR Factorization (*geqp3 / *laqps)
// ============================================================================

template <typename T>
void qr_pivoted_factor_impl(usize m, usize n, T* A, usize lda, usize* perm, T* tau, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    for (usize j = 0; j < n; ++j) perm[j] = j;
    const usize k_lim = linalg_detail::linalg_min(m, n);
    if (m == 0 || k_lim == 0) {
        for (usize i = 0; i < k_lim; ++i) tau[i] = zero_val<T>();
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> vn1(n, R(0), scratch.allocator());
    Array<R> vn2(n, R(0), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        const R nrm = nrm2(m, A + j * lda, 1);
        vn1[j] = nrm;
        vn2[j] = nrm;
    }

    const R tol3z = keel::sqrt(Limits<R>::kEpsilon);
    const usize nb_max = kIsComplex<T> ? 32 : 32;
    Array<T> F(n * nb_max, zero_val<T>(), scratch.allocator());
    Array<T> f_conj(nb_max, zero_val<T>(), scratch.allocator());
    Array<T> aux(nb_max, zero_val<T>(), scratch.allocator());
    Array<T> work(n, zero_val<T>(), scratch.allocator());

    const auto find_pivot = [&](usize start_col) noexcept -> usize {
        usize pvt = start_col;
        R best = vn1[start_col];
        for (usize j = start_col + 1; j < n; ++j) {
            if (vn1[j] > best) {
                best = vn1[j];
                pvt = j;
            }
        }
        return pvt;
    };

    usize offset = 0;
    while (offset < k_lim) {
        const usize rem_k = k_lim - offset;
        const usize rem_m = m - offset;
        const usize n_rem = n - offset;

        if (rem_k <= 16 || rem_m <= 16) {
            // Unblocked pivoted QR (geqpf / laqp2 style) on remaining columns
            for (usize rk = offset; rk < k_lim; ++rk) {
                const usize pvt = find_pivot(rk);
                if (pvt != rk) {
                    swap(m, A + rk * lda, 1, A + pvt * lda, 1);
                    keel::swap(perm[rk], perm[pvt]);
                    vn1[pvt] = vn1[rk];
                    vn2[pvt] = vn2[rk];
                }

                T* tail = (rk + 1 < m) ? (A + (rk + 1) + rk * lda) : A;
                larfg_impl(m - rk, A[rk + rk * lda], tail, 1, tau[rk]);

                if (rk + 1 < n) {
                    const usize sub_rows = m - rk;
                    const usize rem_cols = n - rk - 1;
                    if (rem_cols >= 4 && sub_rows >= 4 && !is_zero_val(tau[rk])) {
                        const T aii = A[rk + rk * lda];
                        A[rk + rk * lda] = one_val<T>();
                        gemv(MatrixTranspose::ConjTrans, sub_rows, rem_cols, tau[rk], A + rk + (rk + 1) * lda, lda,
                             A + rk + rk * lda, 1, zero_val<T>(), work.data(), 1);
                        gerc(sub_rows, rem_cols, -one_val<T>(), A + rk + rk * lda, 1, work.data(), 1,
                             A + rk + (rk + 1) * lda, lda);
                        A[rk + rk * lda] = aii;
                    } else if (!is_zero_val(tau[rk])) {
                        larf_col_left(ReflectorDirect::Forward, sub_rows, rem_cols, A + rk + rk * lda,
                                      conj_val(tau[rk]), A + rk + (rk + 1) * lda, lda, work.data());
                    }
                }

                if (rk + 1 < m) {
                    for (usize j = rk + 1; j < n; ++j) {
                        if (vn1[j] == R(0)) continue;
                        const R ratio = abs_mod(A[rk + j * lda]) / vn1[j];
                        R temp = R(1) - ratio * ratio;
                        if (temp < R(0)) temp = R(0);
                        const R r2 = vn1[j] / vn2[j];
                        const R temp2 = temp * (r2 * r2);
                        if (temp2 <= tol3z) {
                            const R nrm = nrm2(m - rk - 1, A + (rk + 1) + j * lda, 1);
                            vn1[j] = nrm;
                            vn2[j] = nrm;
                        } else {
                            vn1[j] *= keel::sqrt(temp);
                        }
                    }
                }
            }
            break;
        }

        // Blocked panel *laqps
        const usize jb = linalg_detail::linalg_min(nb_max, rem_k);
        const usize ldf = n_rem;
        for (usize c = 0; c < jb; ++c) {
            for (usize r = 0; r < n_rem; ++r) F[r + c * ldf] = zero_val<T>();
        }

        usize k = 0;
        bool need_recompute = false;
        while (k < jb) {
            const usize rk = offset + k;
            const usize pvt_global = find_pivot(offset + k);
            const usize pvt_local = pvt_global - offset;

            if (pvt_local != k) {
                swap(m, A + (offset + k) * lda, 1, A + (offset + pvt_local) * lda, 1);
                if (k > 0) {
                    swap(k, F.data() + k, as<isize>(ldf), F.data() + pvt_local, as<isize>(ldf));
                }
                keel::swap(perm[offset + k], perm[offset + pvt_local]);
                vn1[offset + pvt_local] = vn1[offset + k];
                vn2[offset + pvt_local] = vn2[offset + k];
            }

            // Apply previous panel reflectors to column (offset + k) from row rk downwards
            if (k > 0) {
                for (usize p = 0; p < k; ++p) {
                    f_conj[p] = conj_val(F[k + p * ldf]);
                }
                gemv(MatrixTranspose::NoTrans, m - rk, k, -one_val<T>(), A + rk + offset * lda, lda, f_conj.data(), 1,
                     one_val<T>(), A + rk + (offset + k) * lda, 1);
            }

            T* tail = (rk + 1 < m) ? (A + (rk + 1) + (offset + k) * lda) : A;
            larfg_impl(m - rk, A[rk + (offset + k) * lda], tail, 1, tau[rk]);

            if (k + 1 < n_rem) {
                const T akk = A[rk + (offset + k) * lda];
                A[rk + (offset + k) * lda] = one_val<T>();

                const usize cols_right = n_rem - k - 1;
                gemv(MatrixTranspose::ConjTrans, m - rk, cols_right, tau[rk], A + rk + (offset + k + 1) * lda, lda,
                     A + rk + (offset + k) * lda, 1, zero_val<T>(), F.data() + (k + 1) + k * ldf, 1);

                if (k > 0) {
                    gemv(MatrixTranspose::ConjTrans, m - rk, k, -tau[rk], A + rk + offset * lda, lda,
                         A + rk + (offset + k) * lda, 1, zero_val<T>(), aux.data(), 1);
                    gemv(MatrixTranspose::NoTrans, cols_right, k, one_val<T>(), F.data() + (k + 1), ldf, aux.data(), 1,
                         one_val<T>(), F.data() + (k + 1) + k * ldf, 1);
                }

                // Update row rk of columns (offset + k + 1 .. n - 1) in a single pass via GEMV on F
                for (usize p = 0; p <= k; ++p) {
                    f_conj[p] = conj_val(A[rk + (offset + p) * lda]);
                }
                gemv(MatrixTranspose::NoTrans, cols_right, k + 1, one_val<T>(), F.data() + (k + 1), ldf, f_conj.data(),
                     1, zero_val<T>(), work.data(), 1);

                A[rk + (offset + k) * lda] = akk;

                if (rk + 1 < m) {
                    for (usize j = k + 1; j < n_rem; ++j) {
                        T* a_rkj = A + rk + (offset + j) * lda;
                        const T updated = *a_rkj - conj_val(work[j - (k + 1)]);
                        *a_rkj = updated;
                        const usize gj = offset + j;
                        if (vn1[gj] <= R(0)) continue;
                        const R ratio = abs_mod(updated) / vn1[gj];
                        R temp = R(1) - ratio * ratio;
                        if (temp < R(0)) temp = R(0);
                        const R r2 = vn1[gj] / vn2[gj];
                        const R temp2 = temp * (r2 * r2);
                        if (temp2 <= tol3z) {
                            vn1[gj] = R(-1);
                            need_recompute = true;
                        } else {
                            vn1[gj] *= keel::sqrt(temp);
                        }
                    }
                } else {
                    for (usize j = k + 1; j < n_rem; ++j) {
                        A[rk + (offset + j) * lda] -= conj_val(work[j - (k + 1)]);
                    }
                }
            }

            ++k;
            if (need_recompute) break;
        }

        // Flush panel update A_trail -= U_panel * F_trail^H via one BLAS-3 GEMM
        if (k > 0 && k < n_rem && offset + k < m) {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m - offset - k, n_rem - k, k, -one_val<T>(),
                 A + (offset + k) + offset * lda, lda, F.data() + k, ldf, one_val<T>(),
                 A + (offset + k) + (offset + k) * lda, lda);
        }

        if (need_recompute && offset + k < m) {
            for (usize j = k; j < n_rem; ++j) {
                const usize gj = offset + j;
                if (vn1[gj] < R(0)) {
                    const R nrm = nrm2(m - offset - k, A + (offset + k) + gj * lda, 1);
                    vn1[gj] = nrm;
                    vn2[gj] = nrm;
                }
            }
        }

        offset += k;
    }
}

template <typename T>
void qr_pivoted_impl(const T* A_in, usize m, usize n, T* Qout, T* Rout, usize* perm_out, Allocator* alloc) noexcept {
    for (usize j = 0; j < n; ++j) perm_out[j] = j;
    if (m == 0) return;

    const usize k_lim = linalg_detail::linalg_min(m, n);
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> tau(k_lim, zero_val<T>(), scratch.allocator());

    if (Qout == nullptr) {
        if (n > 0) {
            copy_rect(m, n, A_in, m, Rout, m);
            qr_pivoted_factor_impl(m, n, Rout, m, perm_out, tau.data(), scratch.allocator());
            for (usize j = 0; j < n; ++j) {
                for (usize i = j + 1; i < m; ++i) Rout[i + j * m] = zero_val<T>();
            }
        }
        return;
    }

    Array<T> work_a(m * n, zero_val<T>(), scratch.allocator());
    if (n > 0) {
        copy_rect(m, n, A_in, m, work_a.data(), m);
        qr_pivoted_factor_impl(m, n, work_a.data(), m, perm_out, tau.data(), scratch.allocator());
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < m; ++i) Rout[i + j * m] = (i <= j) ? work_a[i + j * m] : zero_val<T>();
        }
    }
    if (k_lim > 0) {
        copy_rect(m, k_lim, work_a.data(), m, Qout, m);
    }
    qr_generate(m, m, k_lim, Qout, m, tau.data(), scratch.allocator());
}

// ============================================================================
// 2. Linear Least Squares: lstsq (*gels)
// ============================================================================

template <typename T>
bool check_tri_diag_valid(usize k, const T* A, usize lda) noexcept {
    using R = RealOf<T>;
    for (usize i = 0; i < k; ++i) {
        const R d = abs_mod(A[i + i * lda]);
        if (d == R(0) || !keel::is_finite(d)) return false;
    }
    return true;
}

template <typename T>
bool lstsq_inplace_impl(MatrixTranspose trans, usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb,
                        Allocator* alloc) noexcept {
    using R = RealOf<T>;
    const bool in_notrans = (trans == MatrixTranspose::NoTrans);
    const usize rows_in = in_notrans ? m : n;
    const usize rows_out = in_notrans ? n : m;
    const usize mn = linalg_detail::linalg_min(m, n);

    if (nrhs == 0) return true;
    if (m == 0 || n == 0) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < rows_out; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return true;
    }

    const R anrm = matrix_norm(MatrixNorm::MaxAbs, m, n, A, lda, alloc);
    if (!keel::is_finite(anrm)) return false;
    if (anrm == R(0)) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < rows_out; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return false;
    }

    const bool need_conj_wrap = kIsComplex<T> && (trans == MatrixTranspose::Trans);
    const bool tpsd = !in_notrans;
    if (need_conj_wrap) {
        qr_detail::conj_block_inplace(rows_in, nrhs, B, ldb);
    }

    const R smlnum = Limits<R>::kMinPositive / Limits<R>::kEpsilon;
    const R bignum = R(1) / smlnum;

    usize iascl = 0;
    if (anrm > R(0) && anrm < smlnum) {
        apply_scl_factor(m, n, anrm, smlnum, A, lda);
        iascl = 1;
    } else if (anrm > bignum) {
        apply_scl_factor(m, n, anrm, bignum, A, lda);
        iascl = 2;
    }

    const R bnrm = matrix_norm(MatrixNorm::MaxAbs, rows_in, nrhs, B, ldb, alloc);
    if (!keel::is_finite(bnrm)) return false;
    usize ibscl = 0;
    if (bnrm > R(0) && bnrm < smlnum) {
        apply_scl_factor(rows_in, nrhs, bnrm, smlnum, B, ldb);
        ibscl = 1;
    } else if (bnrm > bignum) {
        apply_scl_factor(rows_in, nrhs, bnrm, bignum, B, ldb);
        ibscl = 2;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> tau(mn, zero_val<T>(), scratch.allocator());

    if (m >= n) {
        qr_factor(m, n, A, lda, tau.data(), scratch.allocator());
        if (!check_tri_diag_valid(n, A, lda)) return false;

        if (!tpsd) {
            qr_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, m, nrhs, n, A, lda, tau.data(), B, ldb,
                        scratch.allocator());
            if (!tri_solve(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, nrhs, A, lda, B, ldb)) {
                return false;
            }
        } else {
            if (!tri_solve(MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, nrhs, A, lda, B,
                           ldb)) {
                return false;
            }
            for (usize j = 0; j < nrhs; ++j) {
                for (usize i = n; i < m; ++i) B[i + j * ldb] = zero_val<T>();
            }
            qr_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, m, nrhs, n, A, lda, tau.data(), B, ldb,
                        scratch.allocator());
        }
    } else {
        lq_factor(m, n, A, lda, tau.data(), scratch.allocator());
        if (!check_tri_diag_valid(m, A, lda)) return false;

        if (!tpsd) {
            if (!tri_solve(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, m, nrhs, A, lda, B, ldb)) {
                return false;
            }
            for (usize j = 0; j < nrhs; ++j) {
                for (usize i = m; i < n; ++i) B[i + j * ldb] = zero_val<T>();
            }
            lq_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, n, nrhs, m, A, lda, tau.data(), B, ldb,
                        scratch.allocator());
        } else {
            lq_multiply(MatrixSide::Left, MatrixTranspose::NoTrans, n, nrhs, m, A, lda, tau.data(), B, ldb,
                        scratch.allocator());
            if (!tri_solve(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, m, nrhs, A, lda, B,
                           ldb)) {
                return false;
            }
        }
    }

    if (iascl == 1) {
        apply_scl_factor(rows_out, nrhs, anrm, smlnum, B, ldb);
    } else if (iascl == 2) {
        apply_scl_factor(rows_out, nrhs, anrm, bignum, B, ldb);
    }
    if (ibscl == 1) {
        apply_scl_factor(rows_out, nrhs, smlnum, bnrm, B, ldb);
    } else if (ibscl == 2) {
        apply_scl_factor(rows_out, nrhs, bignum, bnrm, B, ldb);
    }

    if (need_conj_wrap) {
        qr_detail::conj_block_inplace(rows_out, nrhs, B, ldb);
    }
    return true;
}

template <typename T>
bool lstsq_copy_impl(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, Allocator* alloc) noexcept {
    if (nrhs == 0) return true;
    if (m == 0 || n == 0) {
        for (usize i = 0; i < n * nrhs; ++i) X[i] = zero_val<T>();
        return true;
    }
    ArenaTemp scratch = get_scratch(alloc);
    const usize ldb = linalg_detail::linalg_max(m, n);
    Array<T> A_work(m * n, zero_val<T>(), scratch.allocator());
    Array<T> B_work(ldb * nrhs, zero_val<T>(), scratch.allocator());
    copy_rect(m, n, A, m, A_work.data(), m);
    copy_rect(m, nrhs, B, m, B_work.data(), ldb);
    if (!lstsq_inplace_impl(MatrixTranspose::NoTrans, m, n, nrhs, A_work.data(), m, B_work.data(), ldb,
                            scratch.allocator())) {
        return false;
    }
    copy_rect(n, nrhs, B_work.data(), ldb, X, n);
    return true;
}

// ============================================================================
// 3. Incremental Condition Estimation (*laic1) & Complete-Orthogonal QR (*gelsy)
// ============================================================================

template <typename T>
void laic1_step(i32 job, usize j, const T* x, RealOf<T> sest, const T* w, const T& gamma, RealOf<T>& sestpr, T& s,
                T& c) noexcept {
    using R = RealOf<T>;
    const R eps = Limits<R>::kEpsilon;
    const T alpha = dot_contig(j, x, w, true);
    const R absalp = abs_mod(alpha);
    const R absgam = abs_mod(gamma);
    const R absest = keel::abs(sest);

    if (job == 1) {
        // Estimate largest singular value
        if (sest == R(0)) {
            const R s1 = linalg_detail::linalg_max(absgam, absalp);
            if (s1 == R(0)) {
                s = zero_val<T>();
                c = one_val<T>();
                sestpr = R(0);
            } else {
                const T alpha_n = alpha / s1;
                const T gamma_n = gamma / s1;
                const R sq = keel::sqrt(real_part(conj_val(alpha_n) * alpha_n + conj_val(gamma_n) * gamma_n));
                s = alpha_n / sq;
                c = gamma_n / sq;
                sestpr = s1 * sq;
            }
            return;
        }
        if (absgam <= eps * absest) {
            s = one_val<T>();
            c = zero_val<T>();
            const R tmp = linalg_detail::linalg_max(absest, absalp);
            const R s1 = absest / tmp;
            const R s2 = absalp / tmp;
            sestpr = tmp * keel::sqrt(s1 * s1 + s2 * s2);
            return;
        }
        if (absalp <= eps * absest) {
            const R s1 = absgam;
            const R s2 = absest;
            if (s1 <= s2) {
                s = one_val<T>();
                c = zero_val<T>();
                sestpr = s2;
            } else {
                s = zero_val<T>();
                c = one_val<T>();
                sestpr = s1;
            }
            return;
        }
        if (absest <= eps * absalp || absest <= eps * absgam) {
            const R s1 = absgam;
            const R s2 = absalp;
            if (s1 <= s2) {
                const R tmp = s1 / s2;
                const R scl = keel::sqrt(R(1) + tmp * tmp);
                sestpr = s2 * scl;
                s = (alpha / s2) / scl;
                c = (gamma / s2) / scl;
            } else {
                const R tmp = s2 / s1;
                const R scl = keel::sqrt(R(1) + tmp * tmp);
                sestpr = s1 * scl;
                s = (alpha / s1) / scl;
                c = (gamma / s1) / scl;
            }
            return;
        }

        const R zeta1 = absalp / absest;
        const R zeta2 = absgam / absest;
        const R b = (R(1) - zeta1 * zeta1 - zeta2 * zeta2) * R(0.5);
        const R cc = zeta1 * zeta1;
        R t = R(0);
        if (b > R(0)) {
            t = cc / (b + keel::sqrt(b * b + cc));
        } else {
            t = keel::sqrt(b * b + cc) - b;
        }
        const T sine = -(alpha / absest) / t;
        const T cosine = -(gamma / absest) / (R(1) + t);
        const R tmp = keel::sqrt(real_part(conj_val(sine) * sine + conj_val(cosine) * cosine));
        s = sine / tmp;
        c = cosine / tmp;
        sestpr = keel::sqrt(t + R(1)) * absest;
    } else {
        // Estimate smallest singular value (cancellation-free in v = 1 + t)
        if (sest == R(0) || absgam == R(0)) {
            sestpr = R(0);
            if (sest == R(0) && linalg_detail::linalg_max(absgam, absalp) == R(0)) {
                s = one_val<T>();
                c = zero_val<T>();
            } else {
                s = zero_val<T>();
                c = one_val<T>();
            }
            return;
        }
        if (absalp == R(0)) {
            if (absgam <= absest) {
                s = zero_val<T>();
                c = one_val<T>();
                sestpr = absgam;
            } else {
                s = one_val<T>();
                c = zero_val<T>();
                sestpr = absest;
            }
            return;
        }
        if (absest <= eps * absalp || absest <= eps * absgam) {
            const R normk = keel::hypot(absgam, absalp);
            const T sine = -(gamma / normk);
            const T cosine = alpha / normk;
            s = conj_val(sine);
            c = conj_val(cosine);
            sestpr = absest * (absgam / normk);
            return;
        }

        const R zeta1 = absalp / absest;
        const R zeta2 = absgam / absest;
        const R bv = R(0.5) * (R(1) + zeta1 * zeta1 + zeta2 * zeta2);
        const R bu = R(0.5) * (zeta1 * zeta1 + zeta2 * zeta2 - R(1));
        const R root = keel::hypot(R(0.5) * (R(1) + zeta1 * zeta1 - zeta2 * zeta2), zeta1 * zeta2);
        const R v = (zeta2 / (bv + root)) * zeta2;
        const R u = (bu >= R(0)) ? ((zeta1 / (bu + root)) * zeta1) : (root - bu);
        sestpr = (zeta2 / keel::sqrt(bv + root)) * absest;

        T sine = zero_val<T>();
        T cosine = one_val<T>();
        if (v <= u) {
            sine = (alpha / absest) * (zeta2 / ((bv + root) * u));
            cosine = -(gamma / absgam);
        } else {
            const R u_over_z1 = (bu >= R(0)) ? (zeta1 / (bu + root)) : (u / zeta1);
            sine = alpha / absalp;
            cosine = -(gamma / absest) * (u_over_z1 / v);
        }
        const R nrm = keel::hypot(abs_mod(sine), abs_mod(cosine));
        s = sine / nrm;
        c = cosine / nrm;
    }
}

template <typename T>
bool lstsq_pivoted_inplace_impl(usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb, RealOf<T> rcond,
                                usize* rank_out, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (rank_out) *rank_out = 0;
    if (nrhs == 0) return true;
    if (m == 0 || n == 0) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < n; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return true;
    }

    const R anrm = matrix_norm(MatrixNorm::MaxAbs, m, n, A, lda, alloc);
    if (!keel::is_finite(anrm)) return false;
    if (anrm == R(0)) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < n; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return true;
    }

    const R smlnum = Limits<R>::kMinPositive / Limits<R>::kEpsilon;
    const R bignum = R(1) / smlnum;
    R eff_rcond = rcond;
    if (eff_rcond < R(0)) eff_rcond = as<R>(linalg_detail::linalg_max(m, n)) * Limits<R>::kEpsilon;

    usize iascl = 0;
    if (anrm > R(0) && anrm < smlnum) {
        apply_scl_factor(m, n, anrm, smlnum, A, lda);
        iascl = 1;
    } else if (anrm > bignum) {
        apply_scl_factor(m, n, anrm, bignum, A, lda);
        iascl = 2;
    }

    const R bnrm = matrix_norm(MatrixNorm::MaxAbs, m, nrhs, B, ldb, alloc);
    if (!keel::is_finite(bnrm)) return false;
    usize ibscl = 0;
    if (bnrm > R(0) && bnrm < smlnum) {
        apply_scl_factor(m, nrhs, bnrm, smlnum, B, ldb);
        ibscl = 1;
    } else if (bnrm > bignum) {
        apply_scl_factor(m, nrhs, bnrm, bignum, B, ldb);
        ibscl = 2;
    }

    const usize mn = linalg_detail::linalg_min(m, n);
    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> perm(n, 0, scratch.allocator());
    Array<T> tau(mn, zero_val<T>(), scratch.allocator());

    qr_pivoted_factor_impl(m, n, A, lda, perm.data(), tau.data(), scratch.allocator());

    Array<T> wmax(mn, zero_val<T>(), scratch.allocator());
    Array<T> wmin(mn, zero_val<T>(), scratch.allocator());
    usize rank = 0;
    const R w0 = abs_mod(A[0]);
    if (w0 > R(0)) {
        wmax[0] = one_val<T>();
        wmin[0] = one_val<T>();
        R smax = w0;
        R smin = w0;
        rank = 1;
        while (rank < mn) {
            R smaxpr = R(0), sminpr = R(0);
            T s1 = zero_val<T>(), c1 = one_val<T>();
            T s2 = zero_val<T>(), c2 = one_val<T>();
            laic1_step(1, rank, wmax.data(), smax, A + rank * lda, A[rank + rank * lda], smaxpr, s1, c1);
            laic1_step(2, rank, wmin.data(), smin, A + rank * lda, A[rank + rank * lda], sminpr, s2, c2);
            if (smaxpr * eff_rcond <= sminpr && sminpr > R(0)) {
                scal(rank, s1, wmax.data());
                wmax[rank] = c1;
                smax = smaxpr;
                scal(rank, s2, wmin.data());
                wmin[rank] = c2;
                smin = sminpr;
                ++rank;
            } else {
                break;
            }
        }
    }

    if (rank_out) *rank_out = rank;
    if (rank == 0) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < n; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return true;
    }

    Array<T> tau_rz(rank, zero_val<T>(), scratch.allocator());
    if (rank < n) {
        rz_factor(rank, n, A, lda, tau_rz.data(), scratch.allocator());
    }

    qr_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, m, nrhs, mn, A, lda, tau.data(), B, ldb,
                scratch.allocator());

    if (!tri_solve(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, rank, nrhs, A, lda, B, ldb)) {
        return false;
    }

    for (usize j = 0; j < nrhs; ++j) {
        for (usize i = rank; i < n; ++i) B[i + j * ldb] = zero_val<T>();
    }

    if (rank < n) {
        rz_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, n, nrhs, rank, n - rank, A, lda, tau_rz.data(), B,
                    ldb, scratch.allocator());
    }

    Array<T> x_perm(n, zero_val<T>(), scratch.allocator());
    for (usize j = 0; j < nrhs; ++j) {
        T* col = B + j * ldb;
        for (usize i = 0; i < n; ++i) x_perm[perm[i]] = col[i];
        keel::mem_copy(col, x_perm.data(), n * sizeof(T));
    }

    if (iascl == 1) {
        apply_scl_factor(n, nrhs, anrm, smlnum, B, ldb);
    } else if (iascl == 2) {
        apply_scl_factor(n, nrhs, anrm, bignum, B, ldb);
    }
    if (ibscl == 1) {
        apply_scl_factor(n, nrhs, smlnum, bnrm, B, ldb);
    } else if (ibscl == 2) {
        apply_scl_factor(n, nrhs, bignum, bnrm, B, ldb);
    }

    return true;
}

template <typename T>
bool lstsq_pivoted_copy_impl(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, RealOf<T> rcond,
                             usize* rank_out, Allocator* alloc) noexcept {
    if (rank_out) *rank_out = 0;
    if (nrhs == 0) return true;
    if (m == 0 || n == 0) {
        for (usize i = 0; i < n * nrhs; ++i) X[i] = zero_val<T>();
        return true;
    }
    ArenaTemp scratch = get_scratch(alloc);
    const usize ldb = linalg_detail::linalg_max(m, n);
    Array<T> A_work(m * n, zero_val<T>(), scratch.allocator());
    Array<T> B_work(ldb * nrhs, zero_val<T>(), scratch.allocator());
    copy_rect(m, n, A, m, A_work.data(), m);
    copy_rect(m, nrhs, B, m, B_work.data(), ldb);
    if (!lstsq_pivoted_inplace_impl(m, n, nrhs, A_work.data(), m, B_work.data(), ldb, rcond, rank_out,
                                    scratch.allocator())) {
        return false;
    }
    copy_rect(n, nrhs, B_work.data(), ldb, X, n);
    return true;
}

// ============================================================================
// 4. SVD-Based Minimum-Norm Least Squares (*gelsd)
// ============================================================================

template <typename T>
bool lstsq_svd_inplace_impl(usize m, usize n, usize nrhs, T* A, usize lda, T* B, usize ldb, RealOf<T> rcond,
                            RealOf<T>* singular_values, usize* rank_out, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    const usize mn = linalg_detail::linalg_min(m, n);
    if (rank_out) *rank_out = 0;
    if (singular_values) {
        for (usize i = 0; i < mn; ++i) singular_values[i] = R(0);
    }
    if (nrhs == 0) return true;
    if (m == 0 || n == 0) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < n; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return true;
    }

    const R anrm = matrix_norm(MatrixNorm::MaxAbs, m, n, A, lda, alloc);
    if (!keel::is_finite(anrm)) return false;
    if (anrm == R(0)) {
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < n; ++i) B[i + j * ldb] = zero_val<T>();
        }
        return true;
    }

    const R smlnum = Limits<R>::kMinPositive / Limits<R>::kEpsilon;
    const R bignum = R(1) / smlnum;
    R eff_rcond = rcond;
    if (eff_rcond < R(0)) eff_rcond = as<R>(linalg_detail::linalg_max(m, n)) * Limits<R>::kEpsilon;

    usize iascl = 0;
    if (anrm > R(0) && anrm < smlnum) {
        apply_scl_factor(m, n, anrm, smlnum, A, lda);
        iascl = 1;
    } else if (anrm > bignum) {
        apply_scl_factor(m, n, anrm, bignum, A, lda);
        iascl = 2;
    }

    const R bnrm = matrix_norm(MatrixNorm::MaxAbs, m, nrhs, B, ldb, alloc);
    if (!keel::is_finite(bnrm)) return false;
    usize ibscl = 0;
    if (bnrm > R(0) && bnrm < smlnum) {
        apply_scl_factor(m, nrhs, bnrm, smlnum, B, ldb);
        ibscl = 1;
    } else if (bnrm > bignum) {
        apply_scl_factor(m, nrhs, bnrm, bignum, B, ldb);
        ibscl = 2;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> S_vec(mn, R(0), scratch.allocator());

    const auto finish_svd_solve = [&](usize su_rows, usize sv_cols, const T* U_mat, usize ldu, const T* V_mat,
                                      usize ldv, const R* S_vals, T* B_mat, usize ldb_mat, usize out_rows) noexcept {
        usize rank = 0;
        if (mn > 0 && S_vals[0] > R(0)) {
            const R thr = linalg_detail::linalg_max(eff_rcond * S_vals[0], R(0));
            while (rank < mn && S_vals[rank] > thr) ++rank;
        }
        if (rank_out) *rank_out = rank;
        if (singular_values) {
            for (usize i = 0; i < mn; ++i) singular_values[i] = S_vals[i];
            if (iascl == 1) {
                for (usize i = 0; i < mn; ++i) singular_values[i] *= (anrm / smlnum);
            } else if (iascl == 2) {
                for (usize i = 0; i < mn; ++i) singular_values[i] *= (anrm / bignum);
            }
        }
        if (rank == 0) {
            for (usize j = 0; j < nrhs; ++j) {
                for (usize i = 0; i < out_rows; ++i) B_mat[i + j * ldb_mat] = zero_val<T>();
            }
            return;
        }
        Array<T> UtB(rank * nrhs, zero_val<T>(), scratch.allocator());
        gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, rank, nrhs, su_rows, one_val<T>(), U_mat, ldu,
             B_mat, ldb_mat, zero_val<T>(), UtB.data(), rank);
        for (usize j = 0; j < nrhs; ++j) {
            for (usize i = 0; i < rank; ++i) {
                UtB[i + j * rank] /= S_vals[i];
            }
        }
        gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, sv_cols, nrhs, rank, one_val<T>(), V_mat, ldv,
             UtB.data(), rank, zero_val<T>(), B_mat, ldb_mat);
    };

    if (m >= n) {
        if (m >= n + n / 2) {
            // QR compression first: m x n -> n x n upper triangular R
            Array<T> tau(n, zero_val<T>(), scratch.allocator());
            qr_factor(m, n, A, lda, tau.data(), scratch.allocator());
            qr_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, m, nrhs, n, A, lda, tau.data(), B, ldb,
                        scratch.allocator());
            Array<T> R_mat(n * n, zero_val<T>(), scratch.allocator());
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i <= j; ++i) R_mat[i + j * n] = A[i + j * lda];
            }
            Array<T> U_r(n * n, zero_val<T>(), scratch.allocator());
            Array<T> V(n * n, zero_val<T>(), scratch.allocator());
            if (!svd(SvdJob::Thin, n, n, R_mat.data(), n, S_vec.data(), U_r.data(), n, V.data(), n,
                     scratch.allocator())) {
                return false;
            }
            finish_svd_solve(n, n, U_r.data(), n, V.data(), n, S_vec.data(), B, ldb, n);
        } else {
            Array<T> U(m * n, zero_val<T>(), scratch.allocator());
            Array<T> V(n * n, zero_val<T>(), scratch.allocator());
            if (!svd(SvdJob::Thin, m, n, A, lda, S_vec.data(), U.data(), m, V.data(), n, scratch.allocator())) {
                return false;
            }
            finish_svd_solve(m, n, U.data(), m, V.data(), n, S_vec.data(), B, ldb, n);
        }
    } else {
        if (n >= m + m / 2) {
            // LQ compression first: m x n -> m x m lower triangular L
            Array<T> tau(m, zero_val<T>(), scratch.allocator());
            lq_factor(m, n, A, lda, tau.data(), scratch.allocator());
            Array<T> L_mat(m * m, zero_val<T>(), scratch.allocator());
            for (usize j = 0; j < m; ++j) {
                for (usize i = j; i < m; ++i) L_mat[i + j * m] = A[i + j * lda];
            }
            Array<T> U_m(m * m, zero_val<T>(), scratch.allocator());
            Array<T> V_m(m * m, zero_val<T>(), scratch.allocator());
            if (!svd(SvdJob::Thin, m, m, L_mat.data(), m, S_vec.data(), U_m.data(), m, V_m.data(), m,
                     scratch.allocator())) {
                return false;
            }
            finish_svd_solve(m, m, U_m.data(), m, V_m.data(), m, S_vec.data(), B, ldb, m);
            for (usize j = 0; j < nrhs; ++j) {
                for (usize i = m; i < n; ++i) B[i + j * ldb] = zero_val<T>();
            }
            lq_multiply(MatrixSide::Left, MatrixTranspose::ConjTrans, n, nrhs, m, A, lda, tau.data(), B, ldb,
                        scratch.allocator());
        } else {
            // Thin SVD of m x n -> U_m (m x m), V_thin (n x m)
            Array<T> U_m(m * m, zero_val<T>(), scratch.allocator());
            Array<T> V_thin(n * m, zero_val<T>(), scratch.allocator());
            if (!svd(SvdJob::Thin, m, n, A, lda, S_vec.data(), U_m.data(), m, V_thin.data(), n, scratch.allocator())) {
                return false;
            }
            finish_svd_solve(m, n, U_m.data(), m, V_thin.data(), n, S_vec.data(), B, ldb, n);
        }
    }

    if (iascl == 1) {
        apply_scl_factor(n, nrhs, anrm, smlnum, B, ldb);
    } else if (iascl == 2) {
        apply_scl_factor(n, nrhs, anrm, bignum, B, ldb);
    }
    if (ibscl == 1) {
        apply_scl_factor(n, nrhs, smlnum, bnrm, B, ldb);
    } else if (ibscl == 2) {
        apply_scl_factor(n, nrhs, bignum, bnrm, B, ldb);
    }

    return true;
}

template <typename T>
bool lstsq_svd_copy_impl(const T* A, usize m, usize n, const T* B, usize nrhs, T* X, RealOf<T> rcond, usize* rank_out,
                         RealOf<T>* singular_values, Allocator* alloc) noexcept {
    if (rank_out) *rank_out = 0;
    if (singular_values) {
        const usize mn = linalg_detail::linalg_min(m, n);
        for (usize i = 0; i < mn; ++i) singular_values[i] = RealOf<T>(0);
    }
    if (nrhs == 0) return true;
    if (m == 0 || n == 0) {
        for (usize i = 0; i < n * nrhs; ++i) X[i] = zero_val<T>();
        return true;
    }
    ArenaTemp scratch = get_scratch(alloc);
    const usize ldb = linalg_detail::linalg_max(m, n);
    Array<T> A_work(m * n, zero_val<T>(), scratch.allocator());
    Array<T> B_work(ldb * nrhs, zero_val<T>(), scratch.allocator());
    copy_rect(m, n, A, m, A_work.data(), m);
    copy_rect(m, nrhs, B, m, B_work.data(), ldb);
    if (!lstsq_svd_inplace_impl(m, n, nrhs, A_work.data(), m, B_work.data(), ldb, rcond, singular_values, rank_out,
                                scratch.allocator())) {
        return false;
    }
    copy_rect(n, nrhs, B_work.data(), ldb, X, n);
    return true;
}

} // namespace

namespace lapack {

template <LinalgScalar T>
void qr_pivoted_factor(usize m, usize n, T* a, usize lda, usize* perm, T* tau, Allocator* alloc) {
    qr_pivoted_factor_impl(m, n, a, lda, perm, tau, alloc);
}

template <LinalgScalar T>
bool lstsq(
    MatrixTranspose trans,
    usize m,
    usize n,
    usize nrhs,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    Allocator* alloc
) {
    return lstsq_inplace_impl(trans, m, n, nrhs, a, lda, b, ldb, alloc);
}

template <LinalgScalar T>
bool lstsq_pivoted(
    usize m,
    usize n,
    usize nrhs,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    RealOf<T> rcond,
    usize* rank_out,
    Allocator* alloc
) {
    return lstsq_pivoted_inplace_impl(m, n, nrhs, a, lda, b, ldb, rcond, rank_out, alloc);
}

template <LinalgScalar T>
bool lstsq_svd(
    usize m,
    usize n,
    usize nrhs,
    T* a,
    usize lda,
    T* b,
    usize ldb,
    RealOf<T> rcond,
    RealOf<T>* singular_values,
    usize* rank_out,
    Allocator* alloc
) {
    return lstsq_svd_inplace_impl(m, n, nrhs, a, lda, b, ldb, rcond, singular_values, rank_out, alloc);
}

template void qr_pivoted_factor<f32>(usize, usize, f32*, usize, usize*, f32*, Allocator*);
template void qr_pivoted_factor<f64>(usize, usize, f64*, usize, usize*, f64*, Allocator*);
template void qr_pivoted_factor<c32>(usize, usize, c32*, usize, usize*, c32*, Allocator*);
template void qr_pivoted_factor<c64>(usize, usize, c64*, usize, usize*, c64*, Allocator*);

template bool lstsq<f32>(MatrixTranspose, usize, usize, usize, f32*, usize, f32*, usize, Allocator*);
template bool lstsq<f64>(MatrixTranspose, usize, usize, usize, f64*, usize, f64*, usize, Allocator*);
template bool lstsq<c32>(MatrixTranspose, usize, usize, usize, c32*, usize, c32*, usize, Allocator*);
template bool lstsq<c64>(MatrixTranspose, usize, usize, usize, c64*, usize, c64*, usize, Allocator*);

template bool lstsq_pivoted<f32>(usize, usize, usize, f32*, usize, f32*, usize, f32, usize*, Allocator*);
template bool lstsq_pivoted<f64>(usize, usize, usize, f64*, usize, f64*, usize, f64, usize*, Allocator*);
template bool lstsq_pivoted<c32>(usize, usize, usize, c32*, usize, c32*, usize, f32, usize*, Allocator*);
template bool lstsq_pivoted<c64>(usize, usize, usize, c64*, usize, c64*, usize, f64, usize*, Allocator*);

template bool lstsq_svd<f32>(usize, usize, usize, f32*, usize, f32*, usize, f32, f32*, usize*, Allocator*);
template bool lstsq_svd<f64>(usize, usize, usize, f64*, usize, f64*, usize, f64, f64*, usize*, Allocator*);
template bool lstsq_svd<c32>(usize, usize, usize, c32*, usize, c32*, usize, f32, f32*, usize*, Allocator*);
template bool lstsq_svd<c64>(usize, usize, usize, c64*, usize, c64*, usize, f64, f64*, usize*, Allocator*);

} // namespace lapack

namespace detail {

template <LinalgScalar T>
void qr_pivoted(const T* a, usize m, usize n, T* q, T* r_out, usize* perm, Allocator* alloc) {
    qr_pivoted_impl(a, m, n, q, r_out, perm, alloc);
}

template <LinalgScalar T>
bool lstsq_packed(const T* a, usize m, usize n, const T* b, usize nrhs, T* x, Allocator* alloc) {
    return lstsq_copy_impl(a, m, n, b, nrhs, x, alloc);
}

template <LinalgScalar T>
bool lstsq_pivoted_packed(
    const T* a,
    usize m,
    usize n,
    const T* b,
    usize nrhs,
    T* x,
    RealOf<T> rcond,
    usize* rank_out,
    Allocator* alloc
) {
    return lstsq_pivoted_copy_impl(a, m, n, b, nrhs, x, rcond, rank_out, alloc);
}

template <LinalgScalar T>
bool lstsq_svd_packed(
    const T* a,
    usize m,
    usize n,
    const T* b,
    usize nrhs,
    T* x,
    RealOf<T> rcond,
    usize* rank_out,
    RealOf<T>* singular_values,
    Allocator* alloc
) {
    return lstsq_svd_copy_impl(a, m, n, b, nrhs, x, rcond, rank_out, singular_values, alloc);
}

template void qr_pivoted<f32>(const f32*, usize, usize, f32*, f32*, usize*, Allocator*);
template void qr_pivoted<f64>(const f64*, usize, usize, f64*, f64*, usize*, Allocator*);
template void qr_pivoted<c32>(const c32*, usize, usize, c32*, c32*, usize*, Allocator*);
template void qr_pivoted<c64>(const c64*, usize, usize, c64*, c64*, usize*, Allocator*);

template bool lstsq_packed<f32>(const f32*, usize, usize, const f32*, usize, f32*, Allocator*);
template bool lstsq_packed<f64>(const f64*, usize, usize, const f64*, usize, f64*, Allocator*);
template bool lstsq_packed<c32>(const c32*, usize, usize, const c32*, usize, c32*, Allocator*);
template bool lstsq_packed<c64>(const c64*, usize, usize, const c64*, usize, c64*, Allocator*);

template bool lstsq_pivoted_packed<f32>(const f32*, usize, usize, const f32*, usize, f32*, f32, usize*, Allocator*);
template bool lstsq_pivoted_packed<f64>(const f64*, usize, usize, const f64*, usize, f64*, f64, usize*, Allocator*);
template bool lstsq_pivoted_packed<c32>(const c32*, usize, usize, const c32*, usize, c32*, f32, usize*, Allocator*);
template bool lstsq_pivoted_packed<c64>(const c64*, usize, usize, const c64*, usize, c64*, f64, usize*, Allocator*);

template bool lstsq_svd_packed<f32>(const f32*, usize, usize, const f32*, usize, f32*, f32, usize*, f32*, Allocator*);
template bool lstsq_svd_packed<f64>(const f64*, usize, usize, const f64*, usize, f64*, f64, usize*, f64*, Allocator*);
template bool lstsq_svd_packed<c32>(const c32*, usize, usize, const c32*, usize, c32*, f32, usize*, f32*, Allocator*);
template bool lstsq_svd_packed<c64>(const c64*, usize, usize, const c64*, usize, c64*, f64, usize*, f64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
