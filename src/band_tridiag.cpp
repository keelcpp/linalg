#include "solve_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using solve_detail::cabs1;
using solve_detail::conj_val;
using solve_detail::dot_contig;
using solve_detail::estimate_inv_1norm;
using solve_detail::is_zero_val;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::real_part;
using solve_detail::safe_trsv;
using solve_detail::zero_val;

template <typename T>
bool check_tri_diag(MatrixDiag diag, usize n, const T* A, usize lda) noexcept {
    if (diag == MatrixDiag::Unit) return true;
    for (usize i = 0; i < n; ++i) {
        if (is_zero_val(A[i + i * lda])) return false;
    }
    return true;
}

template <typename T>
bool tri_solve_impl(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, usize nrhs, const T* A,
                    usize lda, T* B, usize ldb) noexcept {
    if (n == 0 || nrhs == 0) return true;
    if (!check_tri_diag(diag, n, A, lda)) return false;

    const MatrixTranspose eff_trans =
        (!kIsComplex<T> && trans == MatrixTranspose::ConjTrans) ? MatrixTranspose::Trans : trans;
    if (nrhs == 1) {
        trsv(uplo, eff_trans, diag, n, A, lda, B, 1);
    } else {
        trsm(MatrixSide::Left, uplo, eff_trans, diag, n, nrhs, one_val<T>(), A, lda, B, ldb);
    }
    return true;
}

template <typename T>
void tri_inv_unblocked(MatrixUplo uplo, MatrixDiag diag, usize n, T* A, usize lda) noexcept {
    const bool is_unit = (diag == MatrixDiag::Unit);
    if (uplo == MatrixUplo::Upper) {
        for (usize j = 0; j < n; ++j) {
            T ajj = -one_val<T>();
            if (!is_unit) {
                A[j + j * lda] = one_val<T>() / A[j + j * lda];
                ajj = -A[j + j * lda];
            }
            T* col_j = A + j * lda;
            for (usize k = 0; k < j; ++k) {
                const T ck = col_j[k];
                if (is_zero_val(ck)) continue;
                const T* col_k = A + k * lda;
                for (usize i = 0; i < k; ++i) {
                    col_j[i] += ck * col_k[i];
                }
                if (!is_unit) {
                    col_j[k] *= col_k[k];
                }
            }
            for (usize i = 0; i < j; ++i) {
                col_j[i] *= ajj;
            }
        }
    } else {
        for (usize j = n; j-- > 0;) {
            T ajj = -one_val<T>();
            if (!is_unit) {
                A[j + j * lda] = one_val<T>() / A[j + j * lda];
                ajj = -A[j + j * lda];
            }
            T* col_j = A + j * lda;
            for (usize k = n; --k > j;) {
                const T ck = col_j[k];
                if (is_zero_val(ck)) continue;
                const T* col_k = A + k * lda;
                for (usize i = k + 1; i < n; ++i) {
                    col_j[i] += ck * col_k[i];
                }
                if (!is_unit) {
                    col_j[k] *= col_k[k];
                }
            }
            for (usize i = j + 1; i < n; ++i) {
                col_j[i] *= ajj;
            }
        }
    }
}

template <typename T>
void tri_inv_merge_pair(MatrixUplo uplo, MatrixDiag diag, usize n1, usize n2, T* A, usize lda) noexcept {
    T* A22 = A + n1 + n1 * lda;
    if (uplo == MatrixUplo::Upper) {
        T* A12 = A + n1 * lda;
        trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, diag, n1, n2, -one_val<T>(), A, lda, A12,
             lda);
        trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, diag, n1, n2, one_val<T>(), A22, lda, A12,
             lda);
    } else {
        T* A21 = A + n1;
        trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, diag, n2, n1, -one_val<T>(), A22, lda, A21,
             lda);
        trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::NoTrans, diag, n2, n1, one_val<T>(), A, lda, A21,
             lda);
    }
}

template <typename T>
void tri_inv_recursive(MatrixUplo uplo, MatrixDiag diag, usize n, T* A, usize lda) noexcept {
    if (n == 0) return;
    if (n <= 32) {
        tri_inv_unblocked(uplo, diag, n, A, lda);
        return;
    }

    const usize n1 = n / 2;
    const usize n2 = n - n1;
    T* A22 = A + n1 + n1 * lda;

    tri_inv_recursive(uplo, diag, n1, A, lda);
    tri_inv_recursive(uplo, diag, n2, A22, lda);
    tri_inv_merge_pair(uplo, diag, n1, n2, A, lda);
}

template <typename T>
bool tri_inv_impl(MatrixUplo uplo, MatrixDiag diag, usize n, T* A, usize lda) noexcept {
    if (n == 0) return true;
    if (!check_tri_diag(diag, n, A, lda)) return false;
    if (n >= 256 && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
        constexpr usize kLeaf = 64;
        const usize num_leaves = (n + kLeaf - 1) / kLeaf;
        linalg_detail::parallel_for(num_leaves, 1, [&](usize lb, usize le) noexcept {
            for (usize b = lb; b < le; ++b) {
                const usize i0 = b * kLeaf;
                const usize bn = linalg_detail::linalg_min(kLeaf, n - i0);
                tri_inv_recursive(uplo, diag, bn, A + i0 + i0 * lda, lda);
            }
        });

        for (usize step = kLeaf; step < n; step *= 2) {
            const usize span = 2 * step;
            const usize num_merges = (n - step + span - 1) / span;
            if (num_merges >= 3) {
                linalg_detail::parallel_for(num_merges, 1, [&](usize mb, usize me) noexcept {
                    for (usize m_idx = mb; m_idx < me; ++m_idx) {
                        const usize i0 = m_idx * span;
                        const usize n2 = linalg_detail::linalg_min(step, n - (i0 + step));
                        tri_inv_merge_pair(uplo, diag, step, n2, A + i0 + i0 * lda, lda);
                    }
                });
            } else {
                for (usize m_idx = 0; m_idx < num_merges; ++m_idx) {
                    const usize i0 = m_idx * span;
                    const usize n2 = linalg_detail::linalg_min(step, n - (i0 + step));
                    tri_inv_merge_pair(uplo, diag, step, n2, A + i0 + i0 * lda, lda);
                }
            }
        }
        return true;
    }
    tri_inv_recursive(uplo, diag, n, A, lda);
    return true;
}

template <typename T>
bool tri_rcond_impl(MatrixNorm norm, MatrixUplo uplo, MatrixDiag diag, usize n, const T* A, usize lda, RealOf<T>* rcond,
                    Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (!rcond) return false;
    if (norm != MatrixNorm::One && norm != MatrixNorm::Inf) return false;
    if (n == 0) {
        *rcond = R(1);
        return true;
    }
    *rcond = R(0);
    if (!check_tri_diag(diag, n, A, lda)) return true;

    const R anorm = tri_norm(norm, uplo, diag, n, A, lda, alloc);
    if (anorm == R(0) || !keel::is_finite(anorm)) return true;

    const bool one_norm = (norm == MatrixNorm::One);
    const MatrixTranspose t_op = kIsComplex<T> ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    const MatrixTranspose fwd_op = one_norm ? MatrixTranspose::NoTrans : t_op;
    const MatrixTranspose adj_op = one_norm ? t_op : MatrixTranspose::NoTrans;

    return estimate_inv_1norm<T>(
        n, anorm, rcond, alloc, [&](T* x, R* scale) noexcept { return safe_trsv(uplo, fwd_op, diag, n, A, lda, x, scale); },
        [&](T* x, R* scale) noexcept { return safe_trsv(uplo, adj_op, diag, n, A, lda, x, scale); });
}

template <typename T>
bool tridiag_solve_impl(usize n, usize nrhs, T* dl, T* d, T* du, T* B, usize ldb) noexcept {
    using R = RealOf<T>;
    if (n == 0 || nrhs == 0) return true;

    if (n == 1) {
        if (is_zero_val(d[0])) return false;
        const T inv_d = one_val<T>() / d[0];
        for (usize j = 0; j < nrhs; ++j) B[j * ldb] *= inv_d;
        return true;
    }

    // Forward Gaussian elimination with partial pivoting (du[k] may fill-in to du[k+1] via pivot -> tracked in t2/dl[k]).
    for (usize k = 0; k < n - 1; ++k) {
        if (cabs1(d[k]) >= cabs1(dl[k])) {
            if (is_zero_val(d[k])) return false;
            const T fact = dl[k] / d[k];
            dl[k] = zero_val<T>();
            if (!is_zero_val(fact)) {
                d[k + 1] -= fact * du[k];
                usize j = 0;
                for (; j + 4 <= nrhs; j += 4) {
                    B[k + 1 + (j + 0) * ldb] -= fact * B[k + (j + 0) * ldb];
                    B[k + 1 + (j + 1) * ldb] -= fact * B[k + (j + 1) * ldb];
                    B[k + 1 + (j + 2) * ldb] -= fact * B[k + (j + 2) * ldb];
                    B[k + 1 + (j + 3) * ldb] -= fact * B[k + (j + 3) * ldb];
                }
                for (; j < nrhs; ++j) {
                    B[k + 1 + j * ldb] -= fact * B[k + j * ldb];
                }
            }
        } else {
            // Pivot row k + 1 with row k.
            const T fact = d[k] / dl[k];
            d[k] = dl[k];
            const T temp = d[k + 1];
            d[k + 1] = du[k] - fact * temp;
            du[k] = temp;
            if (k + 1 < n - 1) {
                dl[k] = du[k + 1];
                du[k + 1] = -fact * dl[k];
            } else {
                dl[k] = zero_val<T>();
            }
            usize j = 0;
            for (; j + 4 <= nrhs; j += 4) {
                for (usize c = 0; c < 4; ++c) {
                    const T bk = B[k + (j + c) * ldb];
                    const T bk1 = B[k + 1 + (j + c) * ldb];
                    B[k + (j + c) * ldb] = bk1;
                    B[k + 1 + (j + c) * ldb] = bk - fact * bk1;
                }
            }
            for (; j < nrhs; ++j) {
                const T bk = B[k + j * ldb];
                const T bk1 = B[k + 1 + j * ldb];
                B[k + j * ldb] = bk1;
                B[k + 1 + j * ldb] = bk - fact * bk1;
            }
        }
    }

    if (is_zero_val(d[n - 1])) return false;

    // Back substitution: for each RHS (unrolled by 4 when nrhs >= 4).
    usize j = 0;
    const T inv_last = one_val<T>() / d[n - 1];
    const T inv_prev = one_val<T>() / d[n - 2];
    for (; j + 4 <= nrhs; j += 4) {
        T* b0 = B + (j + 0) * ldb;
        T* b1 = B + (j + 1) * ldb;
        T* b2 = B + (j + 2) * ldb;
        T* b3 = B + (j + 3) * ldb;
        b0[n - 1] *= inv_last;
        b1[n - 1] *= inv_last;
        b2[n - 1] *= inv_last;
        b3[n - 1] *= inv_last;
        b0[n - 2] = (b0[n - 2] - du[n - 2] * b0[n - 1]) * inv_prev;
        b1[n - 2] = (b1[n - 2] - du[n - 2] * b1[n - 1]) * inv_prev;
        b2[n - 2] = (b2[n - 2] - du[n - 2] * b2[n - 1]) * inv_prev;
        b3[n - 2] = (b3[n - 2] - du[n - 2] * b3[n - 1]) * inv_prev;
        if (n >= 3) {
            for (usize k = n - 2; k-- > 0;) {
                const T inv_dk = one_val<T>() / d[k];
                b0[k] = (b0[k] - du[k] * b0[k + 1] - dl[k] * b0[k + 2]) * inv_dk;
                b1[k] = (b1[k] - du[k] * b1[k + 1] - dl[k] * b1[k + 2]) * inv_dk;
                b2[k] = (b2[k] - du[k] * b2[k + 1] - dl[k] * b2[k + 2]) * inv_dk;
                b3[k] = (b3[k] - du[k] * b3[k + 1] - dl[k] * b3[k + 2]) * inv_dk;
            }
        }
    }
    for (; j < nrhs; ++j) {
        T* bj = B + j * ldb;
        bj[n - 1] *= inv_last;
        bj[n - 2] = (bj[n - 2] - du[n - 2] * bj[n - 1]) * inv_prev;
        if (n >= 3) {
            for (usize k = n - 2; k-- > 0;) {
                bj[k] = (bj[k] - du[k] * bj[k + 1] - dl[k] * bj[k + 2]) / d[k];
            }
        }
    }
    keel::unused(R(0));
    return true;
}

template <typename T>
bool spd_tridiag_solve_impl(usize n, usize nrhs, RealOf<T>* d, T* e, T* B, usize ldb) noexcept {
    // Solves A * X = B where diag(A) = d (real), subdiagonal A[k+1, k] = e[k], superdiagonal A[k, k+1] = conj(e[k]).
    using R = RealOf<T>;
    if (n == 0 || nrhs == 0) return true;

    for (usize i = 0; i + 1 < n; ++i) {
        if (d[i] <= R(0) || !keel::is_finite(d[i])) return false;
        const T ei = e[i];
        const T f = ei / d[i];
        if constexpr (kIsComplex<T>) {
            d[i + 1] -= (f * keel::conj(ei)).real();
        } else {
            d[i + 1] -= f * ei;
        }
        e[i] = f;
    }
    if (d[n - 1] <= R(0) || !keel::is_finite(d[n - 1])) return false;

    // L * D * L^H * X = B
    usize j = 0;
    for (; j + 4 <= nrhs; j += 4) {
        T* b0 = B + (j + 0) * ldb;
        T* b1 = B + (j + 1) * ldb;
        T* b2 = B + (j + 2) * ldb;
        T* b3 = B + (j + 3) * ldb;
        for (usize i = 1; i < n; ++i) {
            const T ei = e[i - 1];
            b0[i] -= ei * b0[i - 1];
            b1[i] -= ei * b1[i - 1];
            b2[i] -= ei * b2[i - 1];
            b3[i] -= ei * b3[i - 1];
        }
        const R inv_last = R(1) / d[n - 1];
        b0[n - 1] *= inv_last;
        b1[n - 1] *= inv_last;
        b2[n - 1] *= inv_last;
        b3[n - 1] *= inv_last;
        for (usize i = n - 1; i-- > 0;) {
            const R inv_di = R(1) / d[i];
            const T ec = conj_val(e[i]);
            b0[i] = b0[i] * inv_di - ec * b0[i + 1];
            b1[i] = b1[i] * inv_di - ec * b1[i + 1];
            b2[i] = b2[i] * inv_di - ec * b2[i + 1];
            b3[i] = b3[i] * inv_di - ec * b3[i + 1];
        }
    }
    for (; j < nrhs; ++j) {
        T* bj = B + j * ldb;
        for (usize i = 1; i < n; ++i) bj[i] -= e[i - 1] * bj[i - 1];
        bj[n - 1] /= d[n - 1];
        for (usize i = n - 1; i-- > 0;) bj[i] = bj[i] / d[i] - conj_val(e[i]) * bj[i + 1];
    }
    return true;
}

template <typename T>
bool band_lu_factor_impl(usize m, usize n, usize kl, usize ku, T* AB, usize ldab, i32* piv) noexcept {
    // LAPACK *gbtrf convention: ldab >= 2 * kl + ku + 1; A(i, j) at AB[kl + ku + i - j + j * ldab].
    if (m == 0 || n == 0) return true;
    const usize kv = kl + ku;
    if (ldab < 2 * kl + ku + 1) return false;

    // Zero extra fill-in top rows 0..kl-1 for columns ku+1..min(n, kv) - wait: LAPACK zeroes AB[i, j] for
    // j = ku+1 .. min(n-1, kv) and i = 0..kl-1, plus dynamically zeroes column j+kv rows 0..kl-1!
    for (usize j = ku + 1; j < linalg_detail::linalg_min(kv + 1, n); ++j) {
        const usize rlim = (kv >= j) ? (j - ku) : kl;
        for (usize r = kl - rlim; r < kl; ++r) {
            AB[r + j * ldab] = zero_val<T>();
        }
    }

    const usize min_mn = linalg_detail::linalg_min(m, n);
    usize ju = 0;
    bool ok = true;

    for (usize j = 0; j < min_mn; ++j) {
        if (j + kv < n) {
            for (usize r = 0; r < kl; ++r) AB[r + (j + kv) * ldab] = zero_val<T>();
        }

        const usize km = linalg_detail::linalg_min(kl, m - j - 1);
        usize jp = 0;
        RealOf<T> max_val = cabs1(AB[kv + j * ldab]);
        for (usize i = 1; i <= km; ++i) {
            const RealOf<T> av = cabs1(AB[kv + i + j * ldab]);
            if (av > max_val) {
                max_val = av;
                jp = i;
            }
        }
        piv[j] = as<i32>(jp + j);

        if (max_val != RealOf<T>(0)) {
            ju = linalg_detail::linalg_max(ju, linalg_detail::linalg_min(j + ku + jp, n - 1));
            const usize kld = (ldab > 1) ? (ldab - 1) : 1;
            if (jp != 0) {
                swap(ju - j + 1, AB + kv + jp + j * ldab, as<isize>(kld), AB + kv + j * ldab, as<isize>(kld));
            }
            if (km > 0) {
                scal(km, one_val<T>() / AB[kv + j * ldab], AB + kv + 1 + j * ldab);
            }
            if (ju > j && km > 0) {
                geru(km, ju - j, -one_val<T>(), AB + kv + 1 + j * ldab, 1,
                     AB + kv - 1 + (j + 1) * ldab, as<isize>(kld), AB + kv + (j + 1) * ldab, kld);
            }
        } else {
            ok = false;
        }
    }
    return ok;
}

template <typename T>
bool band_lu_solve_impl(MatrixTranspose trans, usize n, usize kl, usize ku, usize nrhs, const T* AB, usize ldab,
                        const i32* piv, T* B, usize ldb) noexcept {
    if (n == 0 || nrhs == 0) return true;
    const usize kd = kl + ku;
    if (ldab < 2 * kl + ku + 1) return false;
    for (usize j = 0; j < n; ++j) {
        if (is_zero_val(AB[kd + j * ldab])) return false;
    }

    const MatrixTranspose eff_trans =
        (!kIsComplex<T> && trans == MatrixTranspose::ConjTrans) ? MatrixTranspose::Trans : trans;

    if (eff_trans == MatrixTranspose::NoTrans) {
        if (kl > 0) {
            for (usize j = 0; j + 1 < n; ++j) {
                const usize lm = linalg_detail::linalg_min(kl, n - 1 - j);
                const usize l = as<usize>(piv[j]);
                if (l != j) swap(nrhs, B + l, as<isize>(ldb), B + j, as<isize>(ldb));
                geru(lm, nrhs, -one_val<T>(), AB + kd + 1 + j * ldab, 1, B + j, as<isize>(ldb), B + j + 1, ldb);
            }
        }
        for (usize rhs = 0; rhs < nrhs; ++rhs) {
            tbsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, kd, AB, ldab, B + rhs * ldb, 1);
        }
    } else {
        for (usize rhs = 0; rhs < nrhs; ++rhs) {
            tbsv(MatrixUplo::Upper, eff_trans, MatrixDiag::NonUnit, n, kd, AB, ldab, B + rhs * ldb, 1);
        }
        if (kl > 0 && n > 1) {
            const bool is_conj = (eff_trans == MatrixTranspose::ConjTrans);
            for (usize j = n - 1; j-- > 0;) {
                const usize lm = linalg_detail::linalg_min(kl, n - 1 - j);
                for (usize rhs = 0; rhs < nrhs; ++rhs) {
                    B[j + rhs * ldb] -= dot_contig(lm, AB + kd + 1 + j * ldab, B + j + 1 + rhs * ldb, is_conj);
                }
                const usize l = as<usize>(piv[j]);
                if (l != j) swap(nrhs, B + l, as<isize>(ldb), B + j, as<isize>(ldb));
            }
        }
    }
    return true;
}

template <typename T>
usize band_cholesky_factor_impl(MatrixUplo uplo, usize n, usize kd, T* AB, usize ldab) noexcept {
    using R = RealOf<T>;
    if (n == 0) return 0;
    if (ldab < kd + 1) return 1;
    if (kd == 0) {
        for (usize j = 0; j < n; ++j) {
            const R d = real_part(AB[j * ldab]);
            if (d <= R(0) || !keel::is_finite(d)) return j + 1;
            AB[j * ldab] = T(keel::sqrt(d));
        }
        return 0;
    }

    const usize kld = (ldab > 1) ? (ldab - 1) : 1;
    if (uplo == MatrixUplo::Upper) {
        for (usize j = 0; j < n; ++j) {
            const R d = real_part(AB[kd + j * ldab]);
            if (d <= R(0) || !keel::is_finite(d)) return j + 1;
            const R ajj = keel::sqrt(d);
            AB[kd + j * ldab] = T(ajj);
            const usize kn = linalg_detail::linalg_min(kd, n - 1 - j);
            if (kn > 0) {
                T* row_j = AB + kd - 1 + (j + 1) * ldab;
                scal(kn, T(R(1) / ajj), row_j, as<isize>(kld));
                if constexpr (kIsComplex<T>) {
                    for (usize c = 0; c < kn; ++c) row_j[c * kld] = keel::conj(row_j[c * kld]);
                    her(MatrixUplo::Upper, kn, R(-1), row_j, as<isize>(kld), AB + kd + (j + 1) * ldab, kld);
                    for (usize c = 0; c < kn; ++c) row_j[c * kld] = keel::conj(row_j[c * kld]);
                } else {
                    syr(MatrixUplo::Upper, kn, R(-1), row_j, as<isize>(kld), AB + kd + (j + 1) * ldab, kld);
                }
            }
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            const R d = real_part(AB[j * ldab]);
            if (d <= R(0) || !keel::is_finite(d)) return j + 1;
            const R ajj = keel::sqrt(d);
            AB[j * ldab] = T(ajj);
            const usize kn = linalg_detail::linalg_min(kd, n - 1 - j);
            if (kn > 0) {
                T* col_j = AB + 1 + j * ldab;
                scal(kn, T(R(1) / ajj), col_j);
                if constexpr (kIsComplex<T>) {
                    her(MatrixUplo::Lower, kn, R(-1), col_j, 1, AB + (j + 1) * ldab, kld);
                } else {
                    syr(MatrixUplo::Lower, kn, R(-1), col_j, 1, AB + (j + 1) * ldab, kld);
                }
            }
        }
    }
    return 0;
}

template <typename T>
bool band_cholesky_solve_impl(MatrixUplo uplo, usize n, usize kd, usize nrhs, const T* AB, usize ldab, T* B,
                              usize ldb) noexcept {
    using R = RealOf<T>;
    if (n == 0 || nrhs == 0) return true;
    if (ldab < kd + 1) return false;
    const usize diag_row = (uplo == MatrixUplo::Upper) ? kd : 0;
    for (usize j = 0; j < n; ++j) {
        const R d = real_part(AB[diag_row + j * ldab]);
        if (d <= R(0) || !keel::is_finite(d)) return false;
    }

    for (usize rhs = 0; rhs < nrhs; ++rhs) {
        T* bcol = B + rhs * ldb;
        if (uplo == MatrixUplo::Upper) {
            tbsv(MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, kd, AB, ldab, bcol, 1);
            tbsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, kd, AB, ldab, bcol, 1);
        } else {
            tbsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, kd, AB, ldab, bcol, 1);
            tbsv(MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::NonUnit, n, kd, AB, ldab, bcol, 1);
        }
    }
    return true;
}

} // namespace

namespace lapack {

template <LinalgScalar T>
bool tri_solve(
    MatrixUplo uplo,
    MatrixTranspose trans,
    MatrixDiag diag,
    usize n,
    usize nrhs,
    const T* a,
    usize lda,
    T* b,
    usize ldb
) noexcept {
    return tri_solve_impl(uplo, trans, diag, n, nrhs, a, lda, b, ldb);
}

template <LinalgScalar T>
bool tri_inv(MatrixUplo uplo, MatrixDiag diag, usize n, T* a, usize lda) noexcept {
    return tri_inv_impl(uplo, diag, n, a, lda);
}

template <LinalgScalar T>
bool tri_rcond(
    MatrixNorm norm,
    MatrixUplo uplo,
    MatrixDiag diag,
    usize n,
    const T* a,
    usize lda,
    RealOf<T>* rcond,
    Allocator* alloc
) {
    return tri_rcond_impl(norm, uplo, diag, n, a, lda, rcond, alloc);
}

template <LinalgScalar T>
bool tridiag_solve(usize n, usize nrhs, T* dl, T* d, T* du, T* b, usize ldb) noexcept {
    return tridiag_solve_impl(n, nrhs, dl, d, du, b, ldb);
}

template <LinalgScalar T>
bool spd_tridiag_solve(usize n, usize nrhs, RealOf<T>* d, T* e, T* b, usize ldb) noexcept {
    return spd_tridiag_solve_impl(n, nrhs, d, e, b, ldb);
}

template <LinalgScalar T>
bool band_lu_factor(usize m, usize n, usize kl, usize ku, T* ab, usize ldab, i32* piv) noexcept {
    return band_lu_factor_impl(m, n, kl, ku, ab, ldab, piv);
}

template <LinalgScalar T>
bool band_lu_solve(
    MatrixTranspose trans,
    usize n,
    usize kl,
    usize ku,
    usize nrhs,
    const T* ab,
    usize ldab,
    const i32* piv,
    T* b,
    usize ldb
) noexcept {
    return band_lu_solve_impl(trans, n, kl, ku, nrhs, ab, ldab, piv, b, ldb);
}

template <LinalgScalar T>
usize band_cholesky_factor(MatrixUplo uplo, usize n, usize kd, T* ab, usize ldab) noexcept {
    return band_cholesky_factor_impl(uplo, n, kd, ab, ldab);
}

template <LinalgScalar T>
bool band_cholesky_solve(
    MatrixUplo uplo,
    usize n,
    usize kd,
    usize nrhs,
    const T* ab,
    usize ldab,
    T* b,
    usize ldb
) noexcept {
    return band_cholesky_solve_impl(uplo, n, kd, nrhs, ab, ldab, b, ldb);
}

template bool tri_solve<f32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f32*, usize, f32*, usize) noexcept;
template bool tri_solve<f64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const f64*, usize, f64*, usize) noexcept;
template bool tri_solve<c32>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c32*, usize, c32*, usize) noexcept;
template bool tri_solve<c64>(MatrixUplo, MatrixTranspose, MatrixDiag, usize, usize, const c64*, usize, c64*, usize) noexcept;

template bool tri_inv<f32>(MatrixUplo, MatrixDiag, usize, f32*, usize) noexcept;
template bool tri_inv<f64>(MatrixUplo, MatrixDiag, usize, f64*, usize) noexcept;
template bool tri_inv<c32>(MatrixUplo, MatrixDiag, usize, c32*, usize) noexcept;
template bool tri_inv<c64>(MatrixUplo, MatrixDiag, usize, c64*, usize) noexcept;

template bool tri_rcond<f32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f32*, usize, f32*, Allocator*);
template bool tri_rcond<f64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const f64*, usize, f64*, Allocator*);
template bool tri_rcond<c32>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c32*, usize, f32*, Allocator*);
template bool tri_rcond<c64>(MatrixNorm, MatrixUplo, MatrixDiag, usize, const c64*, usize, f64*, Allocator*);

template bool tridiag_solve<f32>(usize, usize, f32*, f32*, f32*, f32*, usize) noexcept;
template bool tridiag_solve<f64>(usize, usize, f64*, f64*, f64*, f64*, usize) noexcept;
template bool tridiag_solve<c32>(usize, usize, c32*, c32*, c32*, c32*, usize) noexcept;
template bool tridiag_solve<c64>(usize, usize, c64*, c64*, c64*, c64*, usize) noexcept;

template bool spd_tridiag_solve<f32>(usize, usize, f32*, f32*, f32*, usize) noexcept;
template bool spd_tridiag_solve<f64>(usize, usize, f64*, f64*, f64*, usize) noexcept;
template bool spd_tridiag_solve<c32>(usize, usize, f32*, c32*, c32*, usize) noexcept;
template bool spd_tridiag_solve<c64>(usize, usize, f64*, c64*, c64*, usize) noexcept;

template bool band_lu_factor<f32>(usize, usize, usize, usize, f32*, usize, i32*) noexcept;
template bool band_lu_factor<f64>(usize, usize, usize, usize, f64*, usize, i32*) noexcept;
template bool band_lu_factor<c32>(usize, usize, usize, usize, c32*, usize, i32*) noexcept;
template bool band_lu_factor<c64>(usize, usize, usize, usize, c64*, usize, i32*) noexcept;

template bool band_lu_solve<f32>(MatrixTranspose, usize, usize, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
template bool band_lu_solve<f64>(MatrixTranspose, usize, usize, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
template bool band_lu_solve<c32>(MatrixTranspose, usize, usize, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
template bool band_lu_solve<c64>(MatrixTranspose, usize, usize, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

template usize band_cholesky_factor<f32>(MatrixUplo, usize, usize, f32*, usize) noexcept;
template usize band_cholesky_factor<f64>(MatrixUplo, usize, usize, f64*, usize) noexcept;
template usize band_cholesky_factor<c32>(MatrixUplo, usize, usize, c32*, usize) noexcept;
template usize band_cholesky_factor<c64>(MatrixUplo, usize, usize, c64*, usize) noexcept;

template bool band_cholesky_solve<f32>(MatrixUplo, usize, usize, usize, const f32*, usize, f32*, usize) noexcept;
template bool band_cholesky_solve<f64>(MatrixUplo, usize, usize, usize, const f64*, usize, f64*, usize) noexcept;
template bool band_cholesky_solve<c32>(MatrixUplo, usize, usize, usize, const c32*, usize, c32*, usize) noexcept;
template bool band_cholesky_solve<c64>(MatrixUplo, usize, usize, usize, const c64*, usize, c64*, usize) noexcept;

} // namespace lapack

} // namespace keel::linalg
