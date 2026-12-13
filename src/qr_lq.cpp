#include "qr_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using qr_detail::abs_mod;
using qr_detail::choose_block_size;
using qr_detail::conj_block_inplace;
using qr_detail::conj_val;
using qr_detail::dot_contig;
using qr_detail::is_zero_val;
using qr_detail::kIsComplex;
using qr_detail::larf_col_left;
using qr_detail::larf_row_right;
using qr_detail::larf_unit;
using qr_detail::larfb_impl;
using qr_detail::larfg_impl;
using qr_detail::larft_impl;
using qr_detail::one_val;
using qr_detail::ReflectorDirect;
using qr_detail::ReflectorStore;
using qr_detail::zero_val;

// ============================================================================
// 1. QR Factorization: geqr2 / qr_factor / org2r / qr_generate / qr_multiply
// ============================================================================

template <typename T>
void geqr2_impl(usize m, usize n, T* A, usize lda, T* tau, T* work) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    for (usize i = 0; i < k; ++i) {
        T* tail = (i + 1 < m) ? (A + (i + 1) + i * lda) : A;
        larfg_impl(m - i, A[i + i * lda], tail, 1, tau[i]);
        if (i + 1 < n && !is_zero_val(tau[i])) {
            const usize rem_cols = n - i - 1;
            const usize sub_rows = m - i;
            if (rem_cols >= 4 && sub_rows >= 4) {
                const T aii = A[i + i * lda];
                A[i + i * lda] = one_val<T>();
                gemv(MatrixTranspose::ConjTrans, sub_rows, rem_cols, tau[i], A + i + (i + 1) * lda, lda,
                     A + i + i * lda, 1, zero_val<T>(), work, 1);
                gerc(sub_rows, rem_cols, -one_val<T>(), A + i + i * lda, 1, work, 1, A + i + (i + 1) * lda, lda);
                A[i + i * lda] = aii;
            } else {
                larf_col_left(ReflectorDirect::Forward, sub_rows, rem_cols, A + i + i * lda, conj_val(tau[i]),
                              A + i + (i + 1) * lda, lda, work);
            }
        }
    }
}

template <typename T>
void qr_factor_impl(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = choose_block_size<T>(m, n);
    if (nb == 0) {
        Array<T> work(n, zero_val<T>(), scratch.allocator());
        geqr2_impl(m, n, A, lda, tau, work.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(nb * n, zero_val<T>(), scratch.allocator());

    usize i = 0;
    while (i + nb <= k && m - i > nb) {
        geqr2_impl(m - i, nb, A + i + i * lda, lda, tau + i, work.data());
        if (i + nb < n) {
            larft_impl(ReflectorDirect::Forward, ReflectorStore::Columnwise, m - i, nb, A + i + i * lda, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Left, MatrixTranspose::ConjTrans, ReflectorDirect::Forward,
                       ReflectorStore::Columnwise, m - i, n - i - nb, nb, A + i + i * lda, lda, T_mat.data(), nb,
                       A + i + (i + nb) * lda, lda, work.data());
        }
        i += nb;
    }
    if (i < k) {
        geqr2_impl(m - i, n - i, A + i + i * lda, lda, tau + i, work.data());
    }
}

template <typename T>
void org2r_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, T* work) noexcept {
    if (n == 0) return;
    for (usize j = k; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            A[i + j * lda] = (i == j) ? one_val<T>() : zero_val<T>();
        }
    }
    for (usize ii = k; ii-- > 0;) {
        if (ii + 1 < n && !is_zero_val(tau[ii])) {
            const usize sub_rows = m - ii;
            const usize rem_cols = n - ii - 1;
            if (rem_cols >= 4 && sub_rows >= 4) {
                A[ii + ii * lda] = one_val<T>();
                gemv(MatrixTranspose::ConjTrans, sub_rows, rem_cols, conj_val(tau[ii]), A + ii + (ii + 1) * lda, lda,
                     A + ii + ii * lda, 1, zero_val<T>(), work, 1);
                gerc(sub_rows, rem_cols, -one_val<T>(), A + ii + ii * lda, 1, work, 1, A + ii + (ii + 1) * lda, lda);
            } else {
                larf_col_left(ReflectorDirect::Forward, sub_rows, rem_cols, A + ii + ii * lda, tau[ii],
                              A + ii + (ii + 1) * lda, lda, work);
            }
        }
        if (ii + 1 < m) {
            scal(m - ii - 1, -tau[ii], A + (ii + 1) + ii * lda);
        }
        A[ii + ii * lda] = one_val<T>() - tau[ii];
        for (usize r = 0; r < ii; ++r) {
            A[r + ii * lda] = zero_val<T>();
        }
    }
}

template <typename T>
void qr_generate_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc) noexcept {
    if (n == 0 || m == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = choose_block_size<T>(m, n);
    if (nb == 0 || k <= nb) {
        Array<T> work(n, zero_val<T>(), scratch.allocator());
        org2r_impl(m, n, k, A, lda, tau, work.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> U_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(nb * n, zero_val<T>(), scratch.allocator());

    const usize kk = (k / nb) * nb;
    if (kk < k) {
        org2r_impl(m - kk, n - kk, k - kk, A + kk + kk * lda, lda, tau + kk, work.data());
        for (usize j = kk; j < n; ++j) {
            keel::mem_set(A + j * lda, 0, kk * sizeof(T));
        }
    } else {
        for (usize j = k; j < n; ++j) {
            keel::mem_set(A + j * lda, 0, m * sizeof(T));
            if (j < m) A[j + j * lda] = one_val<T>();
        }
    }

    for (usize ib = kk; ib > 0; ib -= nb) {
        const usize i = ib - nb;
        const usize m_sub = m - i;
        T* A_panel = A + i + i * lda;

        larft_impl(ReflectorDirect::Forward, ReflectorStore::Columnwise, m_sub, nb, A_panel, lda, tau + i,
                   T_mat.data(), nb, scratch.allocator());

        if (i + nb < n) {
            const usize n_rem = n - (i + nb);
            T* C1 = A + i + (i + nb) * lda;
            if (m_sub > nb) {
                const usize m_rem = m_sub - nb;
                const T* V2 = A_panel + nb;
                T* C2 = C1 + nb;
                gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, nb, n_rem, m_rem, one_val<T>(), V2, lda, C2,
                     lda, zero_val<T>(), work.data(), nb);
                trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, nb, n_rem,
                     one_val<T>(), T_mat.data(), nb, work.data(), nb);
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m_rem, n_rem, nb, -one_val<T>(), V2, lda,
                     work.data(), nb, one_val<T>(), C2, lda);
                trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, nb, n_rem,
                     -one_val<T>(), A_panel, lda, work.data(), nb);
                qr_detail::copy_rect(nb, n_rem, work.data(), nb, C1, lda);
            } else {
                for (usize j = 0; j < n_rem; ++j) {
                    keel::mem_set(C1 + j * lda, 0, nb * sizeof(T));
                }
            }
        }

        // Generate Q_panel = [I_nb; 0] - [V1; V2] * (T_mat * V1^H) via BLAS-3 trmm
        for (usize c = 0; c < nb; ++c) {
            T* u_col = U_mat.data() + c * nb;
            for (usize r = 0; r < c; ++r) {
                u_col[r] = conj_val(A_panel[c + r * lda]);
            }
            u_col[c] = one_val<T>();
            if (c + 1 < nb) {
                keel::mem_set(u_col + c + 1, 0, (nb - c - 1) * sizeof(T));
            }
        }
        trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, nb, nb, one_val<T>(),
             T_mat.data(), nb, U_mat.data(), nb);
        if (m_sub > nb) {
            trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, m_sub - nb, nb,
                 -one_val<T>(), U_mat.data(), nb, A_panel + nb, lda);
        }
        trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, nb, nb, -one_val<T>(),
             A_panel, lda, U_mat.data(), nb);
        for (usize d = 0; d < nb; ++d) {
            U_mat[d + d * nb] += one_val<T>();
        }
        qr_detail::copy_rect(nb, nb, U_mat.data(), nb, A_panel, lda);

        if (i > 0) {
            for (usize j = i; j < i + nb; ++j) {
                keel::mem_set(A + j * lda, 0, i * sizeof(T));
            }
        }
    }
}

template <typename T>
void qr_multiply_impl(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,
                      const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {
    if (m == 0 || n == 0 || k == 0) return;

    const bool is_left = (side == MatrixSide::Left);
    const bool need_conj_wrap = kIsComplex<T> && (trans == MatrixTranspose::Trans);
    const MatrixTranspose eff_trans = need_conj_wrap
                                          ? MatrixTranspose::ConjTrans
                                          : ((!kIsComplex<T> && trans == MatrixTranspose::Trans)
                                                 ? MatrixTranspose::ConjTrans
                                                 : trans);
    const bool notrans = (eff_trans == MatrixTranspose::NoTrans);

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);

    ArenaTemp scratch = get_scratch(alloc);
    const usize nq = is_left ? m : n;
    const usize nb = choose_block_size<T>(nq, k);

    if (nb == 0) {
        Array<T> work(is_left ? n : m, zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && !notrans) || (!is_left && notrans);
        if (forward_order) {
            for (usize i = 0; i < k; ++i) {
                const T t = notrans ? tau[i] : conj_val(tau[i]);
                if (is_left) {
                    larf_unit(MatrixSide::Left, ReflectorDirect::Forward, m - i, n, A + i + i * lda, 1, t, C + i, ldc,
                              work.data());
                } else {
                    larf_unit(MatrixSide::Right, ReflectorDirect::Forward, m, n - i, A + i + i * lda, 1, t,
                              C + i * ldc, ldc, work.data());
                }
            }
        } else {
            for (usize ii = k; ii-- > 0;) {
                const T t = notrans ? tau[ii] : conj_val(tau[ii]);
                if (is_left) {
                    larf_unit(MatrixSide::Left, ReflectorDirect::Forward, m - ii, n, A + ii + ii * lda, 1, t, C + ii,
                              ldc, work.data());
                } else {
                    larf_unit(MatrixSide::Right, ReflectorDirect::Forward, m, n - ii, A + ii + ii * lda, 1, t,
                              C + ii * ldc, ldc, work.data());
                }
            }
        }
    } else {
        Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
        Array<T> work(nb * (is_left ? n : m), zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && !notrans) || (!is_left && notrans);
        if (forward_order) {
            for (usize i = 0; i < k; i += nb) {
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                larft_impl(ReflectorDirect::Forward, ReflectorStore::Columnwise, nq - i, ib, A + i + i * lda, lda,
                           tau + i, T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, eff_trans, ReflectorDirect::Forward, ReflectorStore::Columnwise,
                               m - i, n, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, eff_trans, ReflectorDirect::Forward, ReflectorStore::Columnwise,
                               m, n - i, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i * ldc, ldc, work.data());
                }
            }
        } else {
            const usize blocks = (k + nb - 1) / nb;
            for (usize b = blocks; b-- > 0;) {
                const usize i = b * nb;
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                larft_impl(ReflectorDirect::Forward, ReflectorStore::Columnwise, nq - i, ib, A + i + i * lda, lda,
                           tau + i, T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, eff_trans, ReflectorDirect::Forward, ReflectorStore::Columnwise,
                               m - i, n, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, eff_trans, ReflectorDirect::Forward, ReflectorStore::Columnwise,
                               m, n - i, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i * ldc, ldc, work.data());
                }
            }
        }
    }

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);
}

// ============================================================================
// 2. LQ Factorization: gelq2 / lq_factor / orgl2 / lq_generate / lq_multiply
// ============================================================================

template <typename T>
void gelq2_impl(usize m, usize n, T* A, usize lda, T* tau, T* work) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    for (usize i = 0; i < k; ++i) {
        if constexpr (kIsComplex<T>) {
            for (usize j = i; j < n; ++j) {
                A[i + j * lda] = keel::conj(A[i + j * lda]);
            }
        }
        T* tail = (i + 1 < n) ? (A + i + (i + 1) * lda) : A;
        larfg_impl(n - i, A[i + i * lda], tail, as<isize>(lda), tau[i]);
        if (i + 1 < m && !is_zero_val(tau[i])) {
            larf_row_right(ReflectorDirect::Forward, m - i - 1, n - i, A + i + i * lda, lda, tau[i],
                           A + (i + 1) + i * lda, lda, work);
        }
        if constexpr (kIsComplex<T>) {
            for (usize j = i + 1; j < n; ++j) {
                A[i + j * lda] = keel::conj(A[i + j * lda]);
            }
        }
    }
}

template <typename T>
void lq_factor_impl(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = qr_detail::choose_row_block_size<T>(m, n);
    if (nb == 0) {
        Array<T> work(m, zero_val<T>(), scratch.allocator());
        gelq2_impl(m, n, A, lda, tau, work.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(m * nb, zero_val<T>(), scratch.allocator());

    usize i = 0;
    while (i + nb <= k && n - i > nb) {
        gelq2_impl(nb, n - i, A + i + i * lda, lda, tau + i, work.data());
        if (i + nb < m) {
            larft_impl(ReflectorDirect::Forward, ReflectorStore::Rowwise, n - i, nb, A + i + i * lda, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Right, MatrixTranspose::NoTrans, ReflectorDirect::Forward, ReflectorStore::Rowwise,
                       m - i - nb, n - i, nb, A + i + i * lda, lda, T_mat.data(), nb, A + (i + nb) + i * lda, lda,
                       work.data());
        }
        i += nb;
    }
    if (i < k) {
        gelq2_impl(m - i, n - i, A + i + i * lda, lda, tau + i, work.data());
    }
}

template <typename T>
void orgl2_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, T* work, T* v_tmp) noexcept {
    if (m == 0) return;
    for (usize i = k; i < m; ++i) {
        for (usize j = 0; j < n; ++j) {
            A[i + j * lda] = (i == j) ? one_val<T>() : zero_val<T>();
        }
    }
    for (usize ii = k; ii-- > 0;) {
        if (ii + 1 < m && !is_zero_val(tau[ii])) {
            const usize len = n - ii;
            v_tmp[0] = one_val<T>();
            for (usize j = 1; j < len; ++j) {
                v_tmp[j] = conj_val(A[ii + (ii + j) * lda]);
            }
            larf_row_right(ReflectorDirect::Forward, m - ii - 1, len, v_tmp, 1, conj_val(tau[ii]),
                           A + (ii + 1) + ii * lda, lda, work);
        }
        const T s = -conj_val(tau[ii]);
        for (usize j = ii + 1; j < n; ++j) {
            A[ii + j * lda] *= s;
        }
        A[ii + ii * lda] = one_val<T>() - conj_val(tau[ii]);
        for (usize j = 0; j < ii; ++j) {
            A[ii + j * lda] = zero_val<T>();
        }
    }
}

template <typename T>
void lq_generate_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc) noexcept {
    if (m == 0 || n == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = qr_detail::choose_row_block_size<T>(m, n);
    if (nb == 0 || k <= nb) {
        Array<T> work(m, zero_val<T>(), scratch.allocator());
        Array<T> v_tmp(n, zero_val<T>(), scratch.allocator());
        orgl2_impl(m, n, k, A, lda, tau, work.data(), v_tmp.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(m * nb, zero_val<T>(), scratch.allocator());
    Array<T> v_tmp(n, zero_val<T>(), scratch.allocator());

    const usize kk = (k / nb) * nb;
    if (kk < k) {
        orgl2_impl(m - kk, n - kk, k - kk, A + kk + kk * lda, lda, tau + kk, work.data(), v_tmp.data());
        for (usize i = kk; i < m; ++i) {
            for (usize j = 0; j < kk; ++j) {
                A[i + j * lda] = zero_val<T>();
            }
        }
    } else {
        for (usize i = k; i < m; ++i) {
            for (usize j = 0; j < n; ++j) {
                A[i + j * lda] = (i == j) ? one_val<T>() : zero_val<T>();
            }
        }
    }

    for (usize ib = kk; ib > 0; ib -= nb) {
        const usize i = ib - nb;
        if (i + nb < m) {
            larft_impl(ReflectorDirect::Forward, ReflectorStore::Rowwise, n - i, nb, A + i + i * lda, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Right, MatrixTranspose::ConjTrans, ReflectorDirect::Forward, ReflectorStore::Rowwise,
                       m - (i + nb), n - i, nb, A + i + i * lda, lda, T_mat.data(), nb, A + (i + nb) + i * lda, lda,
                       work.data());
        }
        orgl2_impl(nb, n - i, nb, A + i + i * lda, lda, tau + i, work.data(), v_tmp.data());
        for (usize r = i; r < i + nb; ++r) {
            for (usize j = 0; j < i; ++j) {
                A[r + j * lda] = zero_val<T>();
            }
        }
    }
}

// Note: In LQ, Q = H_{k-1}^H ... H_0^H. So Q itself is ConjTrans of block H_b = I - V_b^H T_b V_b.
template <typename T>
void lq_multiply_impl(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,
                      const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {
    if (m == 0 || n == 0 || k == 0) return;

    const bool is_left = (side == MatrixSide::Left);
    const bool need_conj_wrap = kIsComplex<T> && (trans == MatrixTranspose::Trans);
    const MatrixTranspose eff_trans = need_conj_wrap
                                          ? MatrixTranspose::ConjTrans
                                          : ((!kIsComplex<T> && trans == MatrixTranspose::Trans)
                                                 ? MatrixTranspose::ConjTrans
                                                 : trans);
    const bool want_q = (eff_trans == MatrixTranspose::NoTrans);
    const MatrixTranspose block_trans = want_q ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);

    ArenaTemp scratch = get_scratch(alloc);
    const usize nq = is_left ? m : n;
    const usize nb = qr_detail::choose_row_block_size<T>(nq, k);

    if (nb == 0) {
        Array<T> work(is_left ? n : m, zero_val<T>(), scratch.allocator());
        Array<T> u_tmp(nq, zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && want_q) || (!is_left && !want_q);
        const auto apply_step = [&](usize i) noexcept {
            const T t = want_q ? conj_val(tau[i]) : tau[i];
            const usize len = nq - i;
            u_tmp[0] = one_val<T>();
            for (usize j = 1; j < len; ++j) {
                u_tmp[j] = conj_val(A[i + (i + j) * lda]);
            }
            if (is_left) {
                larf_unit(MatrixSide::Left, ReflectorDirect::Forward, len, n, u_tmp.data(), 1, t, C + i, ldc,
                          work.data());
            } else {
                larf_unit(MatrixSide::Right, ReflectorDirect::Forward, m, len, u_tmp.data(), 1, t, C + i * ldc, ldc,
                          work.data());
            }
        };
        if (forward_order) {
            for (usize i = 0; i < k; ++i) apply_step(i);
        } else {
            for (usize ii = k; ii-- > 0;) apply_step(ii);
        }
    } else {
        Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
        Array<T> work(nb * (is_left ? n : m), zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && want_q) || (!is_left && !want_q);
        if (forward_order) {
            for (usize i = 0; i < k; i += nb) {
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                larft_impl(ReflectorDirect::Forward, ReflectorStore::Rowwise, nq - i, ib, A + i + i * lda, lda, tau + i,
                           T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, block_trans, ReflectorDirect::Forward, ReflectorStore::Rowwise, m - i,
                               n, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, block_trans, ReflectorDirect::Forward, ReflectorStore::Rowwise, m,
                               n - i, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i * ldc, ldc, work.data());
                }
            }
        } else {
            const usize blocks = (k + nb - 1) / nb;
            for (usize b = blocks; b-- > 0;) {
                const usize i = b * nb;
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                larft_impl(ReflectorDirect::Forward, ReflectorStore::Rowwise, nq - i, ib, A + i + i * lda, lda, tau + i,
                           T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, block_trans, ReflectorDirect::Forward, ReflectorStore::Rowwise, m - i,
                               n, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, block_trans, ReflectorDirect::Forward, ReflectorStore::Rowwise, m,
                               n - i, ib, A + i + i * lda, lda, T_mat.data(), ib, C + i * ldc, ldc, work.data());
                }
            }
        }
    }

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);
}

// ============================================================================
// 3. QL Factorization: geql2 / ql_factor / org2l / ql_generate / ql_multiply
// ============================================================================

template <typename T>
void geql2_impl(usize m, usize n, T* A, usize lda, T* tau, T* work) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    for (usize ii = k; ii-- > 0;) {
        const usize col = n - k + ii;
        const usize row = m - k + ii;
        larfg_impl(row + 1, A[row + col * lda], A + col * lda, 1, tau[ii]);
        if (col > 0 && !is_zero_val(tau[ii])) {
            larf_col_left(ReflectorDirect::Backward, row + 1, col, A + col * lda, conj_val(tau[ii]), A, lda, work);
        }
    }
}

template <typename T>
void ql_factor_impl(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = choose_block_size<T>(m, n);
    if (nb == 0) {
        Array<T> work(n, zero_val<T>(), scratch.allocator());
        geql2_impl(m, n, A, lda, tau, work.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(nb * n, zero_val<T>(), scratch.allocator());

    usize ki = k;
    while (ki > nb && (m - k + ki > nb)) {
        const usize i = ki - nb;
        const usize col = n - k + i;
        const usize rows = m - k + ki;
        geql2_impl(rows, nb, A + col * lda, lda, tau + i, work.data());
        if (col > 0) {
            larft_impl(ReflectorDirect::Backward, ReflectorStore::Columnwise, rows, nb, A + col * lda, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Left, MatrixTranspose::ConjTrans, ReflectorDirect::Backward,
                       ReflectorStore::Columnwise, rows, col, nb, A + col * lda, lda, T_mat.data(), nb, A, lda,
                       work.data());
        }
        ki = i;
    }
    if (ki > 0) {
        geql2_impl(m - k + ki, n - k + ki, A, lda, tau, work.data());
    }
}

template <typename T>
void org2l_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, T* work) noexcept {
    if (n == 0) return;
    for (usize j = 0; j < n - k; ++j) {
        for (usize i = 0; i < m; ++i) {
            A[i + j * lda] = (i == (m - n + j)) ? one_val<T>() : zero_val<T>();
        }
    }
    for (usize i = 0; i < k; ++i) {
        const usize col = n - k + i;
        const usize row = m - k + i;
        if (col > 0 && !is_zero_val(tau[i])) {
            larf_col_left(ReflectorDirect::Backward, row + 1, col, A + col * lda, tau[i], A, lda, work);
        }
        if (row > 0) {
            scal(row, -tau[i], A + col * lda);
        }
        A[row + col * lda] = one_val<T>() - tau[i];
        for (usize r = row + 1; r < m; ++r) {
            A[r + col * lda] = zero_val<T>();
        }
    }
}

template <typename T>
void ql_generate_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc) noexcept {
    if (m == 0 || n == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = choose_block_size<T>(m, n);
    if (nb == 0 || k <= nb) {
        Array<T> work(n, zero_val<T>(), scratch.allocator());
        org2l_impl(m, n, k, A, lda, tau, work.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(nb * n, zero_val<T>(), scratch.allocator());

    const usize kk = (k / nb) * nb;
    const usize rem = k - kk; // leftmost rem reflectors first on n - k + rem cols
    if (rem > 0) {
        org2l_impl(m - k + rem, n - k + rem, rem, A, lda, tau, work.data());
        for (usize j = n - k; j < n - k + rem; ++j) {
            for (usize r = m - k + rem; r < m; ++r) {
                A[r + j * lda] = zero_val<T>();
            }
        }
    } else {
        for (usize j = 0; j < n - k; ++j) {
            for (usize r = 0; r < m; ++r) {
                A[r + j * lda] = (r == (m - n + j)) ? one_val<T>() : zero_val<T>();
            }
        }
    }

    for (usize i = rem; i < k; i += nb) {
        const usize col = n - k + i;
        const usize rows = m - k + i + nb;
        if (col > 0) {
            larft_impl(ReflectorDirect::Backward, ReflectorStore::Columnwise, rows, nb, A + col * lda, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Left, MatrixTranspose::NoTrans, ReflectorDirect::Backward,
                       ReflectorStore::Columnwise, rows, col, nb, A + col * lda, lda, T_mat.data(), nb, A, lda,
                       work.data());
        }
        org2l_impl(rows, nb, nb, A + col * lda, lda, tau + i, work.data());
        for (usize j = col; j < col + nb; ++j) {
            for (usize r = rows; r < m; ++r) {
                A[r + j * lda] = zero_val<T>();
            }
        }
    }
}

// Note: In QL, Q = H_{k-1} ... H_0, where column j (0 <= j < k) of A stores reflector j
// with pivot at row (order_Q - k + j), matching LAPACK *ormql/*unmql.
template <typename T>
void ql_multiply_impl(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,
                      const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {
    if (m == 0 || n == 0 || k == 0) return;

    const bool is_left = (side == MatrixSide::Left);
    const bool need_conj_wrap = kIsComplex<T> && (trans == MatrixTranspose::Trans);
    const MatrixTranspose eff_trans = need_conj_wrap
                                          ? MatrixTranspose::ConjTrans
                                          : ((!kIsComplex<T> && trans == MatrixTranspose::Trans)
                                                 ? MatrixTranspose::ConjTrans
                                                 : trans);
    const bool notrans = (eff_trans == MatrixTranspose::NoTrans);

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);

    ArenaTemp scratch = get_scratch(alloc);
    const usize nq = is_left ? m : n;
    const usize nb = choose_block_size<T>(nq, k);

    if (nb == 0) {
        Array<T> work(is_left ? n : m, zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && notrans) || (!is_left && !notrans);
        if (forward_order) {
            for (usize i = 0; i < k; ++i) {
                const usize len = nq - k + i + 1;
                const T t = notrans ? tau[i] : conj_val(tau[i]);
                if (is_left) {
                    larf_unit(MatrixSide::Left, ReflectorDirect::Backward, len, n, A + i * lda, 1, t, C, ldc,
                              work.data());
                } else {
                    larf_unit(MatrixSide::Right, ReflectorDirect::Backward, m, len, A + i * lda, 1, t, C, ldc,
                              work.data());
                }
            }
        } else {
            for (usize ii = k; ii-- > 0;) {
                const usize len = nq - k + ii + 1;
                const T t = notrans ? tau[ii] : conj_val(tau[ii]);
                if (is_left) {
                    larf_unit(MatrixSide::Left, ReflectorDirect::Backward, len, n, A + ii * lda, 1, t, C, ldc,
                              work.data());
                } else {
                    larf_unit(MatrixSide::Right, ReflectorDirect::Backward, m, len, A + ii * lda, 1, t, C, ldc,
                              work.data());
                }
            }
        }
    } else {
        Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
        Array<T> work(nb * (is_left ? n : m), zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && notrans) || (!is_left && !notrans);
        if (forward_order) {
            for (usize i = 0; i < k; i += nb) {
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                const usize len = nq - k + i + ib;
                larft_impl(ReflectorDirect::Backward, ReflectorStore::Columnwise, len, ib, A + i * lda, lda, tau + i,
                           T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, eff_trans, ReflectorDirect::Backward, ReflectorStore::Columnwise, len,
                               n, ib, A + i * lda, lda, T_mat.data(), ib, C, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, eff_trans, ReflectorDirect::Backward, ReflectorStore::Columnwise, m,
                               len, ib, A + i * lda, lda, T_mat.data(), ib, C, ldc, work.data());
                }
            }
        } else {
            const usize blocks = (k + nb - 1) / nb;
            for (usize b = blocks; b-- > 0;) {
                const usize i = b * nb;
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                const usize len = nq - k + i + ib;
                larft_impl(ReflectorDirect::Backward, ReflectorStore::Columnwise, len, ib, A + i * lda, lda, tau + i,
                           T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, eff_trans, ReflectorDirect::Backward, ReflectorStore::Columnwise, len,
                               n, ib, A + i * lda, lda, T_mat.data(), ib, C, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, eff_trans, ReflectorDirect::Backward, ReflectorStore::Columnwise, m,
                               len, ib, A + i * lda, lda, T_mat.data(), ib, C, ldc, work.data());
                }
            }
        }
    }

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);
}

// ============================================================================
// 4. RQ Factorization: gerq2 / rq_factor / orgr2 / rq_generate / rq_multiply
// ============================================================================

template <typename T>
void gerq2_impl(usize m, usize n, T* A, usize lda, T* tau, T* work) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    for (usize ii = k; ii-- > 0;) {
        const usize row = m - k + ii;
        const usize col = n - k + ii;
        if constexpr (kIsComplex<T>) {
            for (usize j = 0; j <= col; ++j) {
                A[row + j * lda] = keel::conj(A[row + j * lda]);
            }
        }
        larfg_impl(col + 1, A[row + col * lda], A + row, as<isize>(lda), tau[ii]);
        if (row > 0 && !is_zero_val(tau[ii])) {
            larf_row_right(ReflectorDirect::Backward, row, col + 1, A + row, lda, tau[ii], A, lda, work);
        }
        if constexpr (kIsComplex<T>) {
            for (usize j = 0; j < col; ++j) {
                A[row + j * lda] = keel::conj(A[row + j * lda]);
            }
        }
    }
}

template <typename T>
void rq_factor_impl(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = qr_detail::choose_row_block_size<T>(m, n);
    if (nb == 0) {
        Array<T> work(m, zero_val<T>(), scratch.allocator());
        gerq2_impl(m, n, A, lda, tau, work.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(m * nb, zero_val<T>(), scratch.allocator());

    usize ki = k;
    while (ki > nb && (n - k + ki > nb)) {
        const usize i = ki - nb;
        const usize row = m - k + i;
        const usize cols = n - k + ki;
        gerq2_impl(nb, cols, A + row, lda, tau + i, work.data());
        if (row > 0) {
            larft_impl(ReflectorDirect::Backward, ReflectorStore::Rowwise, cols, nb, A + row, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Right, MatrixTranspose::NoTrans, ReflectorDirect::Backward, ReflectorStore::Rowwise,
                       row, cols, nb, A + row, lda, T_mat.data(), nb, A, lda, work.data());
        }
        ki = i;
    }
    if (ki > 0) {
        gerq2_impl(m - k + ki, n - k + ki, A, lda, tau, work.data());
    }
}

template <typename T>
void orgr2_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, T* work, T* v_tmp) noexcept {
    if (m == 0) return;
    for (usize i = 0; i < m - k; ++i) {
        for (usize j = 0; j < n; ++j) {
            A[i + j * lda] = (j == (n - m + i)) ? one_val<T>() : zero_val<T>();
        }
    }
    for (usize i = 0; i < k; ++i) {
        const usize row = m - k + i;
        const usize col = n - k + i;
        if (row > 0 && !is_zero_val(tau[i])) {
            for (usize j = 0; j < col; ++j) {
                v_tmp[j] = conj_val(A[row + j * lda]);
            }
            v_tmp[col] = one_val<T>();
            larf_row_right(ReflectorDirect::Backward, row, col + 1, v_tmp, 1, conj_val(tau[i]), A, lda, work);
        }
        const T s = -conj_val(tau[i]);
        for (usize j = 0; j < col; ++j) {
            A[row + j * lda] *= s;
        }
        A[row + col * lda] = one_val<T>() - conj_val(tau[i]);
        for (usize j = col + 1; j < n; ++j) {
            A[row + j * lda] = zero_val<T>();
        }
    }
}

template <typename T>
void rq_generate_impl(usize m, usize n, usize k, T* A, usize lda, const T* tau, Allocator* alloc) noexcept {
    if (m == 0 || n == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = qr_detail::choose_row_block_size<T>(m, n);
    if (nb == 0 || k <= nb) {
        Array<T> work(m, zero_val<T>(), scratch.allocator());
        Array<T> v_tmp(n, zero_val<T>(), scratch.allocator());
        orgr2_impl(m, n, k, A, lda, tau, work.data(), v_tmp.data());
        return;
    }

    Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> work(m * nb, zero_val<T>(), scratch.allocator());
    Array<T> v_tmp(n, zero_val<T>(), scratch.allocator());

    const usize kk = (k / nb) * nb;
    const usize rem = k - kk;
    if (rem > 0) {
        orgr2_impl(m - k + rem, n - k + rem, rem, A, lda, tau, work.data(), v_tmp.data());
        for (usize r = m - k; r < m - k + rem; ++r) {
            for (usize j = n - k + rem; j < n; ++j) {
                A[r + j * lda] = zero_val<T>();
            }
        }
    } else {
        for (usize i = 0; i < m - k; ++i) {
            for (usize j = 0; j < n; ++j) {
                A[i + j * lda] = (j == (n - m + i)) ? one_val<T>() : zero_val<T>();
            }
        }
    }

    for (usize i = rem; i < k; i += nb) {
        const usize row = m - k + i;
        const usize cols = n - k + i + nb;
        if (row > 0) {
            larft_impl(ReflectorDirect::Backward, ReflectorStore::Rowwise, cols, nb, A + row, lda, tau + i,
                       T_mat.data(), nb, scratch.allocator());
            larfb_impl(MatrixSide::Right, MatrixTranspose::ConjTrans, ReflectorDirect::Backward, ReflectorStore::Rowwise,
                       row, cols, nb, A + row, lda, T_mat.data(), nb, A, lda, work.data());
        }
        orgr2_impl(nb, cols, nb, A + row, lda, tau + i, work.data(), v_tmp.data());
        for (usize r = row; r < row + nb; ++r) {
            for (usize j = cols; j < n; ++j) {
                A[r + j * lda] = zero_val<T>();
            }
        }
    }
}

// Note: In RQ, Q = H_0^H ... H_{k-1}^H, so Q = H_b^H applied in reverse block order vs H_b.
template <typename T>
void rq_multiply_impl(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, const T* A, usize lda,
                      const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {
    if (m == 0 || n == 0 || k == 0) return;

    const bool is_left = (side == MatrixSide::Left);
    const bool need_conj_wrap = kIsComplex<T> && (trans == MatrixTranspose::Trans);
    const MatrixTranspose eff_trans = need_conj_wrap
                                          ? MatrixTranspose::ConjTrans
                                          : ((!kIsComplex<T> && trans == MatrixTranspose::Trans)
                                                 ? MatrixTranspose::ConjTrans
                                                 : trans);
    const bool want_q = (eff_trans == MatrixTranspose::NoTrans);
    const MatrixTranspose block_trans = want_q ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);

    ArenaTemp scratch = get_scratch(alloc);
    const usize nq = is_left ? m : n;
    const usize nb = qr_detail::choose_row_block_size<T>(nq, k);

    if (nb == 0) {
        Array<T> work(is_left ? n : m, zero_val<T>(), scratch.allocator());
        Array<T> u_tmp(nq, zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && !want_q) || (!is_left && want_q);
        const auto apply_step = [&](usize i) noexcept {
            const T t = want_q ? conj_val(tau[i]) : tau[i];
            const usize len = nq - k + i + 1;
            for (usize j = 0; j + 1 < len; ++j) {
                u_tmp[j] = conj_val(A[i + j * lda]);
            }
            u_tmp[len - 1] = one_val<T>();
            if (is_left) {
                larf_unit(MatrixSide::Left, ReflectorDirect::Backward, len, n, u_tmp.data(), 1, t, C, ldc,
                          work.data());
            } else {
                larf_unit(MatrixSide::Right, ReflectorDirect::Backward, m, len, u_tmp.data(), 1, t, C, ldc,
                          work.data());
            }
        };
        if (forward_order) {
            for (usize i = 0; i < k; ++i) apply_step(i);
        } else {
            for (usize ii = k; ii-- > 0;) apply_step(ii);
        }
    } else {
        Array<T> T_mat(nb * nb, zero_val<T>(), scratch.allocator());
        Array<T> work(nb * (is_left ? n : m), zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && !want_q) || (!is_left && want_q);
        if (forward_order) {
            for (usize i = 0; i < k; i += nb) {
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                const usize len = nq - k + i + ib;
                larft_impl(ReflectorDirect::Backward, ReflectorStore::Rowwise, len, ib, A + i, lda, tau + i,
                           T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, block_trans, ReflectorDirect::Backward, ReflectorStore::Rowwise, len,
                               n, ib, A + i, lda, T_mat.data(), ib, C, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, block_trans, ReflectorDirect::Backward, ReflectorStore::Rowwise, m,
                               len, ib, A + i, lda, T_mat.data(), ib, C, ldc, work.data());
                }
            }
        } else {
            const usize blocks = (k + nb - 1) / nb;
            for (usize b = blocks; b-- > 0;) {
                const usize i = b * nb;
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                const usize len = nq - k + i + ib;
                larft_impl(ReflectorDirect::Backward, ReflectorStore::Rowwise, len, ib, A + i, lda, tau + i,
                           T_mat.data(), ib, scratch.allocator());
                if (is_left) {
                    larfb_impl(MatrixSide::Left, block_trans, ReflectorDirect::Backward, ReflectorStore::Rowwise, len,
                               n, ib, A + i, lda, T_mat.data(), ib, C, ldc, work.data());
                } else {
                    larfb_impl(MatrixSide::Right, block_trans, ReflectorDirect::Backward, ReflectorStore::Rowwise, m,
                               len, ib, A + i, lda, T_mat.data(), ib, C, ldc, work.data());
                }
            }
        }
    }

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);
}

// ============================================================================
// 5. RZ Factorization (*tzrzf & *unmrz / *ormrz)
// ============================================================================

// Unblocked right-reduction of upper trapezoidal rows i..i+k-1 with tail cols tail_start..n-1.
template <typename T>
void latrz_impl(usize rows, usize cols, usize l, usize tail_off, T* A, usize lda, T* tau, T* work) noexcept {
    // Eliminates columns A[:, tail_off .. tail_off + l - 1] from rows 0 .. rows - 1
    // starting at bottom row down to row 0. Pivots are on column `rows_offset` (passed via A).
    // Note: here `A` starts at row `ib`, col `ib`, so pivot of row r (0 <= r < rows) is col r,
    // and tail starts at col `tail_off`. Total columns of subblock is `cols`.
    keel::unused(cols);
    for (usize r = rows; r-- > 0;) {
        if constexpr (kIsComplex<T>) {
            A[r + r * lda] = keel::conj(A[r + r * lda]);
            for (usize j = 0; j < l; ++j) {
                A[r + (tail_off + j) * lda] = keel::conj(A[r + (tail_off + j) * lda]);
            }
        }
        T t_raw = zero_val<T>();
        larfg_impl(l + 1, A[r + r * lda], (l > 0) ? (A + r + tail_off * lda) : A, as<isize>(lda), t_raw);
        if (r > 0 && !is_zero_val(t_raw)) {
            // Apply H_right = I - t_raw * u * u^H from Right to rows 0..r-1
            // where u[r] = 1 and u[tail_off..tail_off+l-1] = A[r, tail_off..tail_off+l-1] (current).
            for (usize p = 0; p < r; ++p) {
                work[p] = A[p + r * lda];
            }
            for (usize j = 0; j < l; ++j) {
                const T vj = A[r + (tail_off + j) * lda];
                if (!is_zero_val(vj)) {
                    axpy(r, vj, A + (tail_off + j) * lda, work);
                }
            }
            axpy(r, -t_raw, work, A + r * lda);
            for (usize j = 0; j < l; ++j) {
                const T sv = -t_raw * conj_val(A[r + (tail_off + j) * lda]);
                if (!is_zero_val(sv)) {
                    axpy(r, sv, work, A + (tail_off + j) * lda);
                }
            }
        }
        tau[r] = conj_val(t_raw);
    }
}

// Build upper triangular T_rz (k x k) and V_conj (k x l, storing conj(V)) for Z_block = G_0 ... G_{k-1}
template <typename T>
void larzt_upper_impl(usize k, usize l, const T* V, usize ldv, const T* tau, T* T_rz, usize ldt, T* V_conj,
                      Allocator* alloc) noexcept {
    for (usize j = 0; j < k * ldt; ++j) T_rz[j] = zero_val<T>();
    for (usize j = 0; j < l; ++j) {
        for (usize i = 0; i < k; ++i) {
            V_conj[i + j * k] = conj_val(V[i + j * ldv]);
        }
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> z(k, zero_val<T>(), scratch.allocator());
    for (usize i = 0; i < k; ++i) {
        if (is_zero_val(tau[i])) continue;
        if (i > 0 && l > 0) {
            // tilde_V[:, 0..i-1]^H * u_i = V_conj[0..i-1, :] * (V[i, :])^T
            for (usize p = 0; p < i; ++p) {
                T acc = zero_val<T>();
                for (usize c = 0; c < l; ++c) {
                    acc += V_conj[p + c * k] * V[i + c * ldv];
                }
                z[p] = -tau[i] * acc;
            }
            trmv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, i, T_rz, ldt, z.data(), 1);
            for (usize p = 0; p < i; ++p) {
                T_rz[p + i * ldt] = z[p];
            }
        }
        T_rz[i + i * ldt] = tau[i];
    }
}

// Apply Z_block = I - tilde_V * T_rz * tilde_V^H (or ConjTrans) to C = (C1, C2)
// where V_conj is k x l (= conj(V)) and T_rz is k x k Upper.
template <typename T>
void larzb_upper_impl(MatrixSide side, MatrixTranspose trans_in, usize m, usize n, usize k, usize l, const T* V_conj,
                      const T* T_rz, usize ldt, T* C1, usize ldc1, T* C2, usize ldc2, T* work) noexcept {
    if (m == 0 || n == 0 || k == 0) return;
    if (side == MatrixSide::Left) {
        qr_detail::copy_rect(k, n, C1, ldc1, work, k);
        if (l > 0) {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, k, n, l, one_val<T>(), V_conj, k, C2, ldc2,
                 one_val<T>(), work, k);
        }
        trmm(MatrixSide::Left, MatrixUplo::Upper, trans_in, MatrixDiag::NonUnit, k, n, one_val<T>(), T_rz, ldt, work,
             k);
        qr_detail::sub_rect(k, n, work, k, C1, ldc1);
        if (l > 0) {
            gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, l, n, k, -one_val<T>(), V_conj, k, work, k,
                 one_val<T>(), C2, ldc2);
        }
    } else {
        qr_detail::copy_rect(m, k, C1, ldc1, work, m);
        if (l > 0) {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, k, l, one_val<T>(), C2, ldc2, V_conj, k,
                 one_val<T>(), work, m);
        }
        trmm(MatrixSide::Right, MatrixUplo::Upper, trans_in, MatrixDiag::NonUnit, m, k, one_val<T>(), T_rz, ldt, work,
             m);
        qr_detail::sub_rect(m, k, work, m, C1, ldc1);
        if (l > 0) {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, l, k, -one_val<T>(), work, m, V_conj, k,
                 one_val<T>(), C2, ldc2);
        }
    }
}

template <typename T>
void rz_factor_impl(usize m, usize n, T* A, usize lda, T* tau, Allocator* alloc) noexcept {
    if (m == 0) return;
    if (n <= m) {
        for (usize i = 0; i < m; ++i) tau[i] = zero_val<T>();
        return;
    }

    const usize l = n - m;
    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = (m > 24 && l >= 8) ? linalg_detail::linalg_min(usize(32), m) : 0;

    if (nb == 0) {
        Array<T> work(m, zero_val<T>(), scratch.allocator());
        latrz_impl(m, n, l, m, A, lda, tau, work.data());
        return;
    }

    Array<T> T_rz(nb * nb, zero_val<T>(), scratch.allocator());
    Array<T> V_conj(nb * l, zero_val<T>(), scratch.allocator());
    Array<T> work(m * nb, zero_val<T>(), scratch.allocator());

    usize i = m;
    while (i > 0) {
        const usize ib = linalg_detail::linalg_min(nb, i);
        const usize row0 = i - ib;
        const usize tail_rel = m - row0;
        latrz_impl(ib, n - row0, l, tail_rel, A + row0 + row0 * lda, lda, tau + row0, work.data());
        if (row0 > 0) {
            larzt_upper_impl(ib, l, A + row0 + m * lda, lda, tau + row0, T_rz.data(), ib, V_conj.data(),
                             scratch.allocator());
            larzb_upper_impl(MatrixSide::Right, MatrixTranspose::ConjTrans, row0, ib + l, ib, l, V_conj.data(),
                             T_rz.data(), ib, A + row0 * lda, lda, A + m * lda, lda, work.data());
        }
        i = row0;
    }
}

template <typename T>
void rz_multiply_impl(MatrixSide side, MatrixTranspose trans, usize m, usize n, usize k, usize l, const T* A,
                      usize lda, const T* tau, T* C, usize ldc, Allocator* alloc) noexcept {
    if (m == 0 || n == 0 || k == 0) return;
    const usize ja = ((side == MatrixSide::Left) ? m : n) - l;
    if (l == 0) {
        // Z == I when l == 0, still respect edge cases with unit tau if any; with l == 0 G_i = (1 - tau[i]) on [i, i]
        for (usize i = 0; i < k; ++i) {
            if (is_zero_val(tau[i])) continue;
            const T s = (trans == MatrixTranspose::NoTrans) ? (one_val<T>() - tau[i])
                                                            : (one_val<T>() - conj_val(tau[i]));
            if (side == MatrixSide::Left) {
                for (usize j = 0; j < n; ++j) C[i + j * ldc] *= s;
            } else {
                for (usize r = 0; r < m; ++r) C[r + i * ldc] *= s;
            }
        }
        return;
    }

    const bool is_left = (side == MatrixSide::Left);
    const bool need_conj_wrap = kIsComplex<T> && (trans == MatrixTranspose::Trans);
    const MatrixTranspose eff_trans = need_conj_wrap
                                          ? MatrixTranspose::ConjTrans
                                          : ((!kIsComplex<T> && trans == MatrixTranspose::Trans)
                                                 ? MatrixTranspose::ConjTrans
                                                 : trans);
    const bool notrans = (eff_trans == MatrixTranspose::NoTrans);

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);

    ArenaTemp scratch = get_scratch(alloc);
    const usize nb = (k > 16) ? linalg_detail::linalg_min(usize(32), k) : 0;
    if (nb == 0) {
        Array<T> work(is_left ? n : m, zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && !notrans) || (!is_left && notrans);
        const auto apply_step = [&](usize i) noexcept {
            const T t = notrans ? tau[i] : conj_val(tau[i]);
            if (is_zero_val(t)) return;
            if (is_left) {
                // w = C[i, :]^H + C[ja..ja+l-1, :]^H * V[i, ja..ja+l-1] -> work[j] = C[i, j] + sum V_conj[i,c]*C[ja+c, j]
                for (usize j = 0; j < n; ++j) work[j] = C[i + j * ldc];
                for (usize c = 0; c < l; ++c) {
                    const T vc = conj_val(A[i + (ja + c) * lda]);
                    if (!is_zero_val(vc)) {
                        for (usize j = 0; j < n; ++j) work[j] += vc * C[(ja + c) + j * ldc];
                    }
                }
                for (usize j = 0; j < n; ++j) C[i + j * ldc] -= t * work[j];
                for (usize c = 0; c < l; ++c) {
                    const T v = t * A[i + (ja + c) * lda];
                    if (!is_zero_val(v)) axpy(n, -v, work.data(), 1, C + (ja + c), as<isize>(ldc));
                }
            } else {
                for (usize r = 0; r < m; ++r) work[r] = C[r + i * ldc];
                for (usize c = 0; c < l; ++c) {
                    const T v = A[i + (ja + c) * lda];
                    if (!is_zero_val(v)) axpy(m, v, C + (ja + c) * ldc, work.data());
                }
                axpy(m, -t, work.data(), C + i * ldc);
                for (usize c = 0; c < l; ++c) {
                    const T sv = -t * conj_val(A[i + (ja + c) * lda]);
                    if (!is_zero_val(sv)) axpy(m, sv, work.data(), C + (ja + c) * ldc);
                }
            }
        };
        if (forward_order) {
            for (usize i = 0; i < k; ++i) apply_step(i);
        } else {
            for (usize ii = k; ii-- > 0;) apply_step(ii);
        }
    } else {
        Array<T> T_rz(nb * nb, zero_val<T>(), scratch.allocator());
        Array<T> V_conj(nb * l, zero_val<T>(), scratch.allocator());
        Array<T> work(nb * (is_left ? n : m), zero_val<T>(), scratch.allocator());
        const bool forward_order = (is_left && !notrans) || (!is_left && notrans);
        if (forward_order) {
            for (usize i = 0; i < k; i += nb) {
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                larzt_upper_impl(ib, l, A + i + ja * lda, lda, tau + i, T_rz.data(), ib, V_conj.data(),
                                 scratch.allocator());
                if (is_left) {
                    larzb_upper_impl(MatrixSide::Left, eff_trans, ib + l, n, ib, l, V_conj.data(), T_rz.data(), ib,
                                     C + i, ldc, C + ja, ldc, work.data());
                } else {
                    larzb_upper_impl(MatrixSide::Right, eff_trans, m, ib + l, ib, l, V_conj.data(), T_rz.data(), ib,
                                     C + i * ldc, ldc, C + ja * ldc, ldc, work.data());
                }
            }
        } else {
            const usize blocks = (k + nb - 1) / nb;
            for (usize b = blocks; b-- > 0;) {
                const usize i = b * nb;
                const usize ib = linalg_detail::linalg_min(nb, k - i);
                larzt_upper_impl(ib, l, A + i + ja * lda, lda, tau + i, T_rz.data(), ib, V_conj.data(),
                                 scratch.allocator());
                if (is_left) {
                    larzb_upper_impl(MatrixSide::Left, eff_trans, ib + l, n, ib, l, V_conj.data(), T_rz.data(), ib,
                                     C + i, ldc, C + ja, ldc, work.data());
                } else {
                    larzb_upper_impl(MatrixSide::Right, eff_trans, m, ib + l, ib, l, V_conj.data(), T_rz.data(), ib,
                                     C + i * ldc, ldc, C + ja * ldc, ldc, work.data());
                }
            }
        }
    }

    if (need_conj_wrap) conj_block_inplace(m, n, C, ldc);
}

// ============================================================================
// 6. Full QR Wrapper (qr_householder)
// ============================================================================

template <typename T>
void qr_householder_impl(const T* A_in, usize m, usize n, T* Qout, T* Rout, Allocator* alloc) noexcept {
    if (m == 0) return;

    const usize k_lim = linalg_detail::linalg_min(m, n);
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> tau(k_lim, zero_val<T>(), scratch.allocator());

    if (Qout == nullptr) {
        if (n > 0) {
            qr_detail::copy_rect(m, n, A_in, m, Rout, m);
            qr_factor_impl(m, n, Rout, m, tau.data(), scratch.allocator());
            for (usize j = 0; j < n; ++j) {
                for (usize i = j + 1; i < m; ++i) {
                    Rout[i + j * m] = zero_val<T>();
                }
            }
        }
        return;
    }

    Array<T> work_a(m * n, zero_val<T>(), scratch.allocator());
    if (n > 0) {
        qr_detail::copy_rect(m, n, A_in, m, work_a.data(), m);
        qr_factor_impl(m, n, work_a.data(), m, tau.data(), scratch.allocator());
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < m; ++i) {
                Rout[i + j * m] = (i <= j) ? work_a[i + j * m] : zero_val<T>();
            }
        }
    }
    if (k_lim > 0) {
        qr_detail::copy_rect(m, k_lim, work_a.data(), m, Qout, m);
    }
    qr_generate_impl(m, m, k_lim, Qout, m, tau.data(), scratch.allocator());
}

} // namespace

namespace lapack {

template <LinalgScalar T>
void householder_gen(usize n, T& alpha, T* x, isize incx, T& tau) noexcept {
    larfg_impl(n, alpha, x, incx, tau);
}

template <LinalgScalar T>
void qr_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc) {
    qr_factor_impl(m, n, a, lda, tau, alloc);
}

template <LinalgScalar T>
void qr_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc) {
    qr_generate_impl(m, n, k, a, lda, tau, alloc);
}

template <LinalgScalar T>
void qr_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc
) {
    qr_multiply_impl(side, trans, m, n, k, a, lda, tau, c, ldc, alloc);
}

template <LinalgScalar T>
void lq_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc) {
    lq_factor_impl(m, n, a, lda, tau, alloc);
}

template <LinalgScalar T>
void lq_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc) {
    lq_generate_impl(m, n, k, a, lda, tau, alloc);
}

template <LinalgScalar T>
void lq_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc
) {
    lq_multiply_impl(side, trans, m, n, k, a, lda, tau, c, ldc, alloc);
}

template <LinalgScalar T>
void ql_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc) {
    ql_factor_impl(m, n, a, lda, tau, alloc);
}

template <LinalgScalar T>
void ql_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc) {
    ql_generate_impl(m, n, k, a, lda, tau, alloc);
}

template <LinalgScalar T>
void ql_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc
) {
    ql_multiply_impl(side, trans, m, n, k, a, lda, tau, c, ldc, alloc);
}

template <LinalgScalar T>
void rq_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc) {
    rq_factor_impl(m, n, a, lda, tau, alloc);
}

template <LinalgScalar T>
void rq_generate(usize m, usize n, usize k, T* a, usize lda, const T* tau, Allocator* alloc) {
    rq_generate_impl(m, n, k, a, lda, tau, alloc);
}

template <LinalgScalar T>
void rq_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc
) {
    rq_multiply_impl(side, trans, m, n, k, a, lda, tau, c, ldc, alloc);
}

template <LinalgScalar T>
void rz_factor(usize m, usize n, T* a, usize lda, T* tau, Allocator* alloc) {
    rz_factor_impl(m, n, a, lda, tau, alloc);
}

template <LinalgScalar T>
void rz_multiply(
    MatrixSide side,
    MatrixTranspose trans,
    usize m,
    usize n,
    usize k,
    usize l,
    const T* a,
    usize lda,
    const T* tau,
    T* c,
    usize ldc,
    Allocator* alloc
) {
    rz_multiply_impl(side, trans, m, n, k, l, a, lda, tau, c, ldc, alloc);
}

template void householder_gen<f32>(usize, f32&, f32*, isize, f32&) noexcept;
template void householder_gen<f64>(usize, f64&, f64*, isize, f64&) noexcept;
template void householder_gen<c32>(usize, c32&, c32*, isize, c32&) noexcept;
template void householder_gen<c64>(usize, c64&, c64*, isize, c64&) noexcept;

template void qr_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
template void qr_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
template void qr_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
template void qr_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

template void qr_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
template void qr_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
template void qr_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
template void qr_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

template void qr_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
template void qr_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
template void qr_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
template void qr_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

template void lq_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
template void lq_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
template void lq_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
template void lq_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

template void lq_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
template void lq_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
template void lq_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
template void lq_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

template void lq_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
template void lq_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
template void lq_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
template void lq_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

template void ql_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
template void ql_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
template void ql_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
template void ql_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

template void ql_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
template void ql_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
template void ql_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
template void ql_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

template void ql_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
template void ql_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
template void ql_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
template void ql_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

template void rq_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
template void rq_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
template void rq_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
template void rq_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

template void rq_generate<f32>(usize, usize, usize, f32*, usize, const f32*, Allocator*);
template void rq_generate<f64>(usize, usize, usize, f64*, usize, const f64*, Allocator*);
template void rq_generate<c32>(usize, usize, usize, c32*, usize, const c32*, Allocator*);
template void rq_generate<c64>(usize, usize, usize, c64*, usize, const c64*, Allocator*);

template void rq_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
template void rq_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
template void rq_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
template void rq_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

template void rz_factor<f32>(usize, usize, f32*, usize, f32*, Allocator*);
template void rz_factor<f64>(usize, usize, f64*, usize, f64*, Allocator*);
template void rz_factor<c32>(usize, usize, c32*, usize, c32*, Allocator*);
template void rz_factor<c64>(usize, usize, c64*, usize, c64*, Allocator*);

template void rz_multiply<f32>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const f32*, usize, const f32*, f32*, usize, Allocator*);
template void rz_multiply<f64>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const f64*, usize, const f64*, f64*, usize, Allocator*);
template void rz_multiply<c32>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const c32*, usize, const c32*, c32*, usize, Allocator*);
template void rz_multiply<c64>(MatrixSide, MatrixTranspose, usize, usize, usize, usize, const c64*, usize, const c64*, c64*, usize, Allocator*);

} // namespace lapack

namespace detail {

template <LinalgScalar T>
void qr_householder(const T* a, usize m, usize n, T* q, T* r_out, Allocator* alloc) {
    qr_householder_impl(a, m, n, q, r_out, alloc);
}

template void qr_householder<f32>(const f32*, usize, usize, f32*, f32*, Allocator*);
template void qr_householder<f64>(const f64*, usize, usize, f64*, f64*, Allocator*);
template void qr_householder<c32>(const c32*, usize, usize, c32*, c32*, Allocator*);
template void qr_householder<c64>(const c64*, usize, usize, c64*, c64*, Allocator*);

} // namespace detail

} // namespace keel::linalg
