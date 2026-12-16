#include "solve_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using solve_detail::cabs1;
using solve_detail::estimate_inv_1norm;
using solve_detail::is_zero_val;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::safe_trsv;
using solve_detail::zero_val;

template <typename T>
void row_permute_offset_impl(usize n, T* A, usize lda, usize k1, usize k2, const i32* piv, isize incx,
                             usize piv_sub) noexcept {
    if (n == 0 || k1 >= k2 || incx == 0) return;

    const auto apply_strip = [&](usize col0, usize cols) noexcept {
        if (incx > 0) {
            const usize step = as<usize>(incx);
            for (usize i = k1; i < k2; ++i) {
                const usize p = as<usize>(piv[i * step]) - piv_sub;
                if (p == i) continue;
                T* r1 = A + i + col0 * lda;
                T* r2 = A + p + col0 * lda;
                usize c = 0;
                for (; c + 4 <= cols; c += 4) {
                    keel::swap(r1[(c + 0) * lda], r2[(c + 0) * lda]);
                    keel::swap(r1[(c + 1) * lda], r2[(c + 1) * lda]);
                    keel::swap(r1[(c + 2) * lda], r2[(c + 2) * lda]);
                    keel::swap(r1[(c + 3) * lda], r2[(c + 3) * lda]);
                }
                for (; c < cols; ++c) {
                    keel::swap(r1[c * lda], r2[c * lda]);
                }
            }
        } else {
            const usize step = as<usize>(-incx);
            for (usize i = k2; i-- > k1;) {
                const usize p = as<usize>(piv[i * step]) - piv_sub;
                if (p == i) continue;
                T* r1 = A + i + col0 * lda;
                T* r2 = A + p + col0 * lda;
                usize c = 0;
                for (; c + 4 <= cols; c += 4) {
                    keel::swap(r1[(c + 0) * lda], r2[(c + 0) * lda]);
                    keel::swap(r1[(c + 1) * lda], r2[(c + 1) * lda]);
                    keel::swap(r1[(c + 2) * lda], r2[(c + 2) * lda]);
                    keel::swap(r1[(c + 3) * lda], r2[(c + 3) * lda]);
                }
                for (; c < cols; ++c) {
                    keel::swap(r1[c * lda], r2[c * lda]);
                }
            }
        }
    };

    constexpr usize kStrip = 32;
    const usize num_strips = (n + kStrip - 1) / kStrip;
    const usize bytes_moved = linalg_detail::saturating_mul(n, (k2 - k1) * 2 * sizeof(T));
    if (num_strips >= 4 && bytes_moved >= 65536 && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
        linalg_detail::parallel_for(num_strips, 2, [&](usize sb, usize se) noexcept {
            for (usize s = sb; s < se; ++s) {
                const usize j0 = s * kStrip;
                const usize jb = linalg_detail::linalg_min(kStrip, n - j0);
                apply_strip(j0, jb);
            }
        });
    } else {
        for (usize j0 = 0; j0 < n; j0 += kStrip) {
            const usize jb = linalg_detail::linalg_min(kStrip, n - j0);
            apply_strip(j0, jb);
        }
    }
}

template <typename T>
void row_permute_impl(usize n, T* A, usize lda, usize k1, usize k2, const i32* piv, isize incx) noexcept {
    row_permute_offset_impl(n, A, lda, k1, k2, piv, incx, 0);
}

template <typename T>
bool lu_recursive_impl(T* A, usize lda, i32* piv, usize m, usize n, usize offset_row) noexcept {
    if (m == 0 || n == 0) return true;
    if (n > m) {
        // Recursive LU handles k_lim = m when m < n by factoring left m x m and applying pivots/updates?
        // Base/blocked caller ensures n <= m on panels; if top-level is wide (m < n), factor m x m then solve U12.
        if (!lu_recursive_impl(A, lda, piv, m, m, offset_row)) return false;
        const usize n_rem = n - m;
        row_permute_offset_impl(n_rem, A + m * lda, lda, 0, m, piv, 1, offset_row);
        trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, m, n_rem, one_val<T>(),
             A, lda, A + m * lda, lda);
        return true;
    }

    const usize base_n = kIsComplex<T> ? ((m >= 128) ? 16 : 16) : ((m >= 256) ? 32 : 48);
    if (n <= base_n) {
        return lapack::lu_panel(m, n, A, lda, piv, offset_row);
    }

    const usize n1 = n / 2;
    const usize n2 = n - n1;

    if (!lu_recursive_impl(A, lda, piv, m, n1, offset_row)) return false;

    // Apply row swaps (shifted by offset_row) to right panel A2 (m x n2).
    T* A12 = A + n1 * lda;
    row_permute_offset_impl(n2, A12, lda, 0, n1, piv, 1, offset_row);

    trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, n1, n2, one_val<T>(), A, lda,
         A12, lda);

    const usize rem_rows = m - n1;
    T* L21 = A + n1;
    T* A22 = A + n1 + n1 * lda;
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, rem_rows, n2, n1, -one_val<T>(), L21, lda, A12, lda,
         one_val<T>(), A22, lda);

    if (!lu_recursive_impl(A22, lda, piv + n1, rem_rows, n2, offset_row + n1)) return false;

    // Apply local pivots [n1..n-1] to L21 (rem_rows x n1).
    row_permute_offset_impl(n1, L21, lda, 0, n2, piv + n1, 1, offset_row + n1);
    return true;
}

template <typename T>
bool lu_blocked_impl(T* A, usize lda, i32* piv, usize m, usize n) noexcept {
    if (m == 0 || n == 0) return true;
    if (m < n) {
        if (!lu_blocked_impl(A, lda, piv, m, m)) return false;
        const usize n_rem = n - m;
        row_permute_impl(n_rem, A + m * lda, lda, 0, m, piv, 1);
        trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, m, n_rem, one_val<T>(),
             A, lda, A + m * lda, lda);
        return true;
    }

    if (m <= 128 || n <= 128) {
        return lu_recursive_impl(A, lda, piv, m, n, 0);
    }

    const usize min_mn = linalg_detail::linalg_min(m, n);
    const usize mt_nb = (kIsComplex<T> || IsSame<T, f32>)
                            ? ((min_mn <= 512) ? usize{64} : ((min_mn <= 1024) ? usize{96} : usize{160}))
                            : ((min_mn <= 1024) ? usize{128} : usize{192});
    const usize nb_step = (get_num_threads() > 1u && !linalg_detail::in_parallel_team()) ? mt_nb : usize{256};

    for (usize j = 0; j < min_mn; j += nb_step) {
        const usize jb = linalg_detail::linalg_min(nb_step, min_mn - j);
        const usize rem_m = m - j;
        T* A_jj = A + j + j * lda;

        if (!lu_recursive_impl(A_jj, lda, piv + j, rem_m, jb, j)) return false;

        if (j > 0) {
            row_permute_impl(j, A, lda, j, j + jb, piv, 1);
        }

        if (j + jb < n) {
            const usize rem_n = n - (j + jb);
            T* U12 = A + j + (j + jb) * lda;
            row_permute_impl(rem_n, A + (j + jb) * lda, lda, j, j + jb, piv, 1);

            trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, jb, rem_n,
                 one_val<T>(), A_jj, lda, U12, lda);

            if (rem_m > jb) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, rem_m - jb, rem_n, jb, -one_val<T>(),
                     A_jj + jb, lda, U12, lda, one_val<T>(), U12 + jb, lda);
            }
        }
    }
    return true;
}

template <typename T>
bool lu_factor_general_impl(T* LU, usize lda, usize m, usize n, i32* piv) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k == 0) return true;

    bool nonsingular = true;
    for (usize j = 0; j < k; ++j) {
        usize p = j;
        RealOf<T> max_val = cabs1(LU[j + j * lda]);
        for (usize i = j + 1; i < m; ++i) {
            const RealOf<T> v = cabs1(LU[i + j * lda]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        piv[j] = as<i32>(p);
        if (p != j) {
            swap(n, LU + j, as<isize>(lda), LU + p, as<isize>(lda));
        }
        const T diag = LU[j + j * lda];
        if (!is_zero_val(diag)) {
            const T inv_d = one_val<T>() / diag;
            scal(m - j - 1, inv_d, LU + j + 1 + j * lda);
            if (j + 1 < n) {
                for (usize c = j + 1; c < n; ++c) {
                    const T ujc = LU[j + c * lda];
                    if (is_zero_val(ujc)) continue;
                    axpy(m - j - 1, -ujc, LU + j + 1 + j * lda, LU + j + 1 + c * lda);
                }
            }
        } else {
            nonsingular = false;
        }
    }
    return nonsingular;
}

template <typename T>
bool lu_solve_impl(MatrixTranspose trans, usize n, usize nrhs, const T* LU, usize ldlu, const i32* piv, T* B,
                   usize ldb) noexcept {
    if (n == 0 || nrhs == 0) return true;
    for (usize i = 0; i < n; ++i) {
        if (is_zero_val(LU[i + i * ldlu])) return false;
    }

    const MatrixTranspose eff_trans =
        (!kIsComplex<T> && trans == MatrixTranspose::ConjTrans) ? MatrixTranspose::Trans : trans;

    if (eff_trans == MatrixTranspose::NoTrans) {
        row_permute_impl(nrhs, B, ldb, 0, n, piv, 1);
        if (nrhs == 1) {
            trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, n, LU, ldlu, B, 1);
            trsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, LU, ldlu, B, 1);
        } else {
            trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, n, nrhs, one_val<T>(),
                 LU, ldlu, B, ldb);
            trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, nrhs,
                 one_val<T>(), LU, ldlu, B, ldb);
        }
    } else {
        if (nrhs == 1) {
            trsv(MatrixUplo::Upper, eff_trans, MatrixDiag::NonUnit, n, LU, ldlu, B, 1);
            trsv(MatrixUplo::Lower, eff_trans, MatrixDiag::Unit, n, LU, ldlu, B, 1);
        } else {
            trsm(MatrixSide::Left, MatrixUplo::Upper, eff_trans, MatrixDiag::NonUnit, n, nrhs, one_val<T>(), LU, ldlu,
                 B, ldb);
            trsm(MatrixSide::Left, MatrixUplo::Lower, eff_trans, MatrixDiag::Unit, n, nrhs, one_val<T>(), LU, ldlu, B,
                 ldb);
        }
        row_permute_impl(nrhs, B, ldb, 0, n, piv, -1);
    }
    return true;
}

template <typename T>
bool lu_inv_impl(usize n, T* A, usize lda, const i32* piv, Allocator* alloc) noexcept {
    if (n == 0) return true;

    // 1. Form U^{-1} in place in the upper triangle of A.
    if (!tri_inv(MatrixUplo::Upper, MatrixDiag::NonUnit, n, A, lda)) return false;

    // 2. Solve A_inv * L = U^{-1} in right-to-left column blocks of width nb = 64..128.
    const usize nb = (n >= 512) ? usize{128} : usize{64};
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> work(n * nb, zero_val<T>(), scratch.allocator());

    usize j = (n > nb) ? ((n - 1) / nb) * nb : 0;
    for (;;) {
        const usize jb = linalg_detail::linalg_min(nb, n - j);
        // Copy strictly lower part of block columns j..j+jb-1 to work and zero it in A.
        for (usize jj = j; jj < j + jb; ++jj) {
            for (usize i = jj + 1; i < n; ++i) {
                work[i + (jj - j) * n] = A[i + jj * lda];
                A[i + jj * lda] = zero_val<T>();
            }
        }
        if (j + jb < n) {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, jb, n - j - jb, -one_val<T>(),
                 A + (j + jb) * lda, lda, work.data() + j + jb, n, one_val<T>(), A + j * lda, lda);
        }
        trsm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, n, jb, one_val<T>(),
             work.data() + j, n, A + j * lda, lda);

        if (j == 0) break;
        j = (j >= nb) ? (j - nb) : 0;
    }

    // 3. Apply inverse column permutations: for j = n-2 .. 0 swap columns j and piv[j].
    for (usize col = n; col-- > 0;) {
        const usize jp = as<usize>(piv[col]);
        if (jp != col) {
            swap(n, A + col * lda, A + jp * lda);
        }
    }
    return true;
}

template <typename T>
bool lu_rcond_impl(MatrixNorm norm, usize n, const T* LU, usize ldlu, RealOf<T> anorm, RealOf<T>* rcond,
                   Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (!rcond) return false;
    if (norm != MatrixNorm::One && norm != MatrixNorm::Inf) return false;
    if (n == 0) {
        *rcond = R(1);
        return true;
    }
    *rcond = R(0);
    for (usize i = 0; i < n; ++i) {
        if (is_zero_val(LU[i + i * ldlu])) return true;
    }
    if (anorm == R(0) || !keel::is_finite(anorm)) return true;

    const bool one_norm = (norm == MatrixNorm::One);
    const MatrixTranspose t_op = kIsComplex<T> ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;

    return estimate_inv_1norm<T>(
        n, anorm, rcond, alloc,
        [&](T* x, R* scale) noexcept {
            R s1 = R(1), s2 = R(1);
            if (one_norm) {
                if (!safe_trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, n, LU, ldlu, x, &s1))
                    return false;
                if (!safe_trsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, LU, ldlu, x, &s2))
                    return false;
            } else {
                if (!safe_trsv(MatrixUplo::Upper, t_op, MatrixDiag::NonUnit, n, LU, ldlu, x, &s1)) return false;
                if (!safe_trsv(MatrixUplo::Lower, t_op, MatrixDiag::Unit, n, LU, ldlu, x, &s2)) return false;
            }
            *scale = s1 * s2;
            return *scale > R(0);
        },
        [&](T* x, R* scale) noexcept {
            R s1 = R(1), s2 = R(1);
            if (one_norm) {
                if (!safe_trsv(MatrixUplo::Upper, t_op, MatrixDiag::NonUnit, n, LU, ldlu, x, &s1)) return false;
                if (!safe_trsv(MatrixUplo::Lower, t_op, MatrixDiag::Unit, n, LU, ldlu, x, &s2)) return false;
            } else {
                if (!safe_trsv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, n, LU, ldlu, x, &s1))
                    return false;
                if (!safe_trsv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, n, LU, ldlu, x, &s2))
                    return false;
            }
            *scale = s1 * s2;
            return *scale > R(0);
        });
}

template <typename T>
isize equilibrate_impl(usize m, usize n, const T* A, usize lda, RealOf<T>* r, RealOf<T>* c, RealOf<T>* rowcnd,
                       RealOf<T>* colcnd, RealOf<T>* amax) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) {
        *rowcnd = R(1);
        *colcnd = R(1);
        *amax = R(0);
        return 0;
    }

    const R smlnum = Limits<R>::kMinPositive;
    const R bignum = R(1) / smlnum;

    for (usize i = 0; i < m; ++i) r[i] = R(0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            const R av = cabs1(A[i + j * lda]);
            if (av > r[i]) r[i] = av;
        }
    }

    R rcmin = bignum;
    R rcmax = R(0);
    for (usize i = 0; i < m; ++i) {
        if (r[i] > rcmax) rcmax = r[i];
        if (r[i] < rcmin) rcmin = r[i];
    }
    *amax = rcmax;

    if (rcmin == R(0)) {
        for (usize i = 0; i < m; ++i) {
            if (r[i] == R(0)) return as<isize>(i + 1);
        }
    }

    for (usize i = 0; i < m; ++i) {
        const R ri = linalg_detail::linalg_min(linalg_detail::linalg_max(r[i], smlnum), bignum);
        r[i] = R(1) / ri;
    }
    *rowcnd = linalg_detail::linalg_max(rcmin, smlnum) / linalg_detail::linalg_min(rcmax, bignum);

    for (usize j = 0; j < n; ++j) c[j] = R(0);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            const R av = cabs1(A[i + j * lda]) * r[i];
            if (av > c[j]) c[j] = av;
        }
    }

    rcmin = bignum;
    rcmax = R(0);
    for (usize j = 0; j < n; ++j) {
        if (c[j] < rcmin) rcmin = c[j];
        if (c[j] > rcmax) rcmax = c[j];
    }

    if (rcmin == R(0)) {
        for (usize j = 0; j < n; ++j) {
            if (c[j] == R(0)) return -as<isize>(j + 1);
        }
    }

    for (usize j = 0; j < n; ++j) {
        const R cj = linalg_detail::linalg_min(linalg_detail::linalg_max(c[j], smlnum), bignum);
        c[j] = R(1) / cj;
    }
    *colcnd = linalg_detail::linalg_max(rcmin, smlnum) / linalg_detail::linalg_min(rcmax, bignum);
    return 0;
}

} // namespace

namespace lapack {

template <LinalgScalar T>
void row_permute(usize n, T* a, usize lda, usize k1, usize k2, const i32* piv, isize incx) noexcept {
    row_permute_impl(n, a, lda, k1, k2, piv, incx);
}

template <LinalgScalar T>
bool lu_factor(usize m, usize n, T* a, usize lda, i32* piv) noexcept {
    return lu_blocked_impl(a, lda, piv, m, n);
}

template <LinalgScalar T>
bool lu_factor_general(usize m, usize n, T* a, usize lda, i32* piv) noexcept {
    return lu_factor_general_impl(a, lda, m, n, piv);
}

template <LinalgScalar T>
bool lu_solve(
    MatrixTranspose trans,
    usize n,
    usize nrhs,
    const T* lu,
    usize ldlu,
    const i32* piv,
    T* b,
    usize ldb
) noexcept {
    return lu_solve_impl(trans, n, nrhs, lu, ldlu, piv, b, ldb);
}

template <LinalgScalar T>
bool lu_inv(usize n, T* lu, usize ldlu, const i32* piv, Allocator* alloc) {
    return lu_inv_impl(n, lu, ldlu, piv, alloc);
}

template <LinalgScalar T>
bool lu_rcond(
    MatrixNorm norm,
    usize n,
    const T* lu,
    usize ldlu,
    RealOf<T> anorm,
    RealOf<T>* rcond,
    Allocator* alloc
) {
    return lu_rcond_impl(norm, n, lu, ldlu, anorm, rcond, alloc);
}

template <LinalgScalar T>
isize equilibrate(
    usize m,
    usize n,
    const T* a,
    usize lda,
    RealOf<T>* r,
    RealOf<T>* c,
    RealOf<T>* rowcnd,
    RealOf<T>* colcnd,
    RealOf<T>* amax
) noexcept {
    return equilibrate_impl(m, n, a, lda, r, c, rowcnd, colcnd, amax);
}

template <LinalgScalar T>
void lu_unpack(
    usize m,
    usize n,
    const T* lu,
    usize ldlu,
    const i32* piv,
    i32 perm_mode,
    T* l_out,
    usize ldl,
    T* u_out,
    usize ldu,
    usize* perm_scratch,
    f64* p_vec_1based,
    RealOf<T>* p_mat
) noexcept {
    if (m == 0u || n == 0u || lu == nullptr || piv == nullptr || perm_scratch == nullptr) return;
    const usize k = linalg_detail::linalg_min(m, n);

    if (u_out != nullptr) {
        for (usize j = 0u; j < n; ++j) {
            const usize i_max = linalg_detail::linalg_min(j + 1u, k);
            keel::mem_copy(u_out + j * ldu, lu + j * ldlu, i_max * sizeof(T));
        }
    }

    for (usize i = 0u; i < m; ++i) perm_scratch[i] = i;
    for (usize j = 0u; j < k; ++j) {
        const i32 pj_raw = piv[j];
        if (pj_raw >= 0 && as<usize>(pj_raw) < m) {
            keel::swap(perm_scratch[j], perm_scratch[as<usize>(pj_raw)]);
        }
    }

    if (l_out != nullptr && perm_mode == 2) {
        for (usize j = 0u; j < k; ++j) {
            T* dst_col = l_out + j * ldl;
            const T* src_col = lu + j * ldlu;
            dst_col[perm_scratch[j]] = one_val<T>();
            for (usize i = j + 1u; i < m; ++i) {
                dst_col[perm_scratch[i]] = src_col[i];
            }
        }
        return;
    }

    if (l_out != nullptr) {
        for (usize j = 0u; j < k; ++j) {
            T* dst_col = l_out + j * ldl;
            dst_col[j] = one_val<T>();
            if (j + 1u < m) {
                keel::mem_copy(dst_col + j + 1u, lu + j * ldlu + j + 1u, (m - j - 1u) * sizeof(T));
            }
        }
    }

    if (perm_mode == 1) {
        if (p_vec_1based != nullptr) {
            for (usize i = 0u; i < m; ++i) {
                p_vec_1based[i] = as<f64>(perm_scratch[i] + 1u);
            }
        }
        return;
    }

    if (p_mat != nullptr) {
        for (usize i = 0u; i < m; ++i) {
            p_mat[i + perm_scratch[i] * m] = RealOf<T>(1);
        }
    }
}

template void row_permute<f32>(usize, f32*, usize, usize, usize, const i32*, isize) noexcept;
template void row_permute<f64>(usize, f64*, usize, usize, usize, const i32*, isize) noexcept;
template void row_permute<c32>(usize, c32*, usize, usize, usize, const i32*, isize) noexcept;
template void row_permute<c64>(usize, c64*, usize, usize, usize, const i32*, isize) noexcept;

template bool lu_factor<f32>(usize, usize, f32*, usize, i32*) noexcept;
template bool lu_factor<f64>(usize, usize, f64*, usize, i32*) noexcept;
template bool lu_factor<c32>(usize, usize, c32*, usize, i32*) noexcept;
template bool lu_factor<c64>(usize, usize, c64*, usize, i32*) noexcept;

template bool lu_factor_general<f32>(usize, usize, f32*, usize, i32*) noexcept;
template bool lu_factor_general<f64>(usize, usize, f64*, usize, i32*) noexcept;
template bool lu_factor_general<c32>(usize, usize, c32*, usize, i32*) noexcept;
template bool lu_factor_general<c64>(usize, usize, c64*, usize, i32*) noexcept;

template void lu_unpack<f32>(usize, usize, const f32*, usize, const i32*, i32, f32*, usize, f32*, usize, usize*, f64*, f32*) noexcept;
template void lu_unpack<f64>(usize, usize, const f64*, usize, const i32*, i32, f64*, usize, f64*, usize, usize*, f64*, f64*) noexcept;
template void lu_unpack<c32>(usize, usize, const c32*, usize, const i32*, i32, c32*, usize, c32*, usize, usize*, f64*, f32*) noexcept;
template void lu_unpack<c64>(usize, usize, const c64*, usize, const i32*, i32, c64*, usize, c64*, usize, usize*, f64*, f64*) noexcept;

template bool lu_solve<f32>(MatrixTranspose, usize, usize, const f32*, usize, const i32*, f32*, usize) noexcept;
template bool lu_solve<f64>(MatrixTranspose, usize, usize, const f64*, usize, const i32*, f64*, usize) noexcept;
template bool lu_solve<c32>(MatrixTranspose, usize, usize, const c32*, usize, const i32*, c32*, usize) noexcept;
template bool lu_solve<c64>(MatrixTranspose, usize, usize, const c64*, usize, const i32*, c64*, usize) noexcept;

template bool lu_inv<f32>(usize, f32*, usize, const i32*, Allocator*);
template bool lu_inv<f64>(usize, f64*, usize, const i32*, Allocator*);
template bool lu_inv<c32>(usize, c32*, usize, const i32*, Allocator*);
template bool lu_inv<c64>(usize, c64*, usize, const i32*, Allocator*);

template bool lu_rcond<f32>(MatrixNorm, usize, const f32*, usize, f32, f32*, Allocator*);
template bool lu_rcond<f64>(MatrixNorm, usize, const f64*, usize, f64, f64*, Allocator*);
template bool lu_rcond<c32>(MatrixNorm, usize, const c32*, usize, f32, f32*, Allocator*);
template bool lu_rcond<c64>(MatrixNorm, usize, const c64*, usize, f64, f64*, Allocator*);

template isize equilibrate<f32>(usize, usize, const f32*, usize, f32*, f32*, f32*, f32*, f32*) noexcept;
template isize equilibrate<f64>(usize, usize, const f64*, usize, f64*, f64*, f64*, f64*, f64*) noexcept;
template isize equilibrate<c32>(usize, usize, const c32*, usize, f32*, f32*, f32*, f32*, f32*) noexcept;
template isize equilibrate<c64>(usize, usize, const c64*, usize, f64*, f64*, f64*, f64*, f64*) noexcept;

} // namespace lapack

} // namespace keel::linalg
