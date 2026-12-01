#pragma once

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"
#include "solve_internal.h"

namespace keel::linalg::qr_detail {

using solve_detail::abs_mod;
using solve_detail::abs_sq;
using solve_detail::cabs1;
using solve_detail::conj_val;
using solve_detail::dot_contig;
using solve_detail::is_zero_val;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::real_part;
using solve_detail::zero_val;

enum class ReflectorDirect : u8 { Forward, Backward };
enum class ReflectorStore : u8 { Columnwise, Rowwise };

template <typename T>
[[nodiscard]] inline usize choose_block_size(usize m, usize n) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k <= 24) return 0; // unblocked fast-path
    if (k <= 96) return 24;
    if (k <= 384) return 32;
    if (k >= 512) return 64;
    return kIsComplex<T> ? 48 : 64;
}

template <typename T>
[[nodiscard]] inline usize choose_row_block_size(usize m, usize n) noexcept {
    const usize k = linalg_detail::linalg_min(m, n);
    if (k <= 24) return 0;
    if (k <= 96) return 24;
    return kIsComplex<T> ? 32 : 48;
}

template <typename T>
[[nodiscard]] inline RealOf<T> imag_part(const T& x) noexcept {
    if constexpr (kIsComplex<T>) {
        return x.imag();
    } else {
        (void)x;
        return RealOf<T>(0);
    }
}

template <typename T>
inline void conj_block_inplace(usize m, usize n, T* C, usize ldc) noexcept {
    if constexpr (kIsComplex<T>) {
        for (usize j = 0; j < n; ++j) {
            T* col = C + j * ldc;
            for (usize i = 0; i < m; ++i) {
                col[i] = keel::conj(col[i]);
            }
        }
    } else {
        (void)m;
        (void)n;
        (void)C;
        (void)ldc;
    }
}

template <typename T>
inline void copy_rect(usize m, usize n, const T* src, usize ldsrc, T* dst, usize lddst) noexcept {
    if (m == 0 || n == 0) return;
    if (ldsrc == m && lddst == m) {
        if (m * n * sizeof(T) >= 131072 && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
            linalg_detail::parallel_for(n, 32, [&](usize jb, usize je) noexcept {
                keel::mem_copy(dst + jb * m, src + jb * m, (je - jb) * m * sizeof(T));
            });
            return;
        }
        keel::mem_copy(dst, src, m * n * sizeof(T));
        return;
    }
    if (n >= 64 && m * n * sizeof(T) >= 65536 && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
        linalg_detail::parallel_for(n, 32, [&](usize jb, usize je) noexcept {
            for (usize j = jb; j < je; ++j) {
                keel::mem_copy(dst + j * lddst, src + j * ldsrc, m * sizeof(T));
            }
        });
        return;
    }
    for (usize j = 0; j < n; ++j) {
        keel::mem_copy(dst + j * lddst, src + j * ldsrc, m * sizeof(T));
    }
}

template <typename T>
inline void sub_rect(usize m, usize n, const T* W, usize ldw, T* C, usize ldc) noexcept {
    if (m == 0 || n == 0) return;
    if (n >= 64 && m * n * sizeof(T) >= 65536 && get_num_threads() > 1u && !linalg_detail::in_parallel_team()) {
        linalg_detail::parallel_for(n, 32, [&](usize jb, usize je) noexcept {
            for (usize j = jb; j < je; ++j) {
                const T* wcol = W + j * ldw;
                T* ccol = C + j * ldc;
                for (usize i = 0; i < m; ++i) {
                    ccol[i] -= wcol[i];
                }
            }
        });
        return;
    }
    for (usize j = 0; j < n; ++j) {
        const T* wcol = W + j * ldw;
        T* ccol = C + j * ldc;
        for (usize i = 0; i < m; ++i) {
            ccol[i] -= wcol[i];
        }
    }
}

template <typename T>
inline void scale_block_inplace(usize m, usize n, RealOf<T> factor, T* A, usize lda) noexcept {
    if (factor == RealOf<T>(1)) return;
    for (usize j = 0; j < n; ++j) {
        blas::scal(m, factor, A + j * lda);
    }
}

// LAPACK *larfg: generates elementary reflector H = I - tau * [1; v] * [1, v^H]
// so that H^H * [alpha; x] = [beta; 0] with real beta stored back into alpha.
template <typename T>
void larfg_impl(usize n, T& alpha, T* x, isize incx, T& tau) noexcept {
    using R = RealOf<T>;
    if (n == 0) {
        tau = zero_val<T>();
        return;
    }

    R xnorm = (n > 1) ? blas::nrm2(n - 1, x, incx) : R(0);
    if constexpr (kIsComplex<T>) {
        if (xnorm == R(0) && alpha.imag() == R(0)) {
            tau = zero_val<T>();
            return;
        }
    } else {
        if (xnorm == R(0)) {
            tau = R(0);
            return;
        }
    }

    const R safmin = Limits<R>::kMinPositive / Limits<R>::kEpsilon;
    const R rsafmn = R(1) / safmin;
    R alphr = real_part(alpha);
    R alphi = imag_part(alpha);
    R beta = -((alphr >= R(0)) ? R(1) : R(-1)) * keel::hypot(keel::hypot(alphr, alphi), xnorm);

    usize knt = 0;
    if (keel::abs(beta) < safmin) {
        do {
            ++knt;
            if (n > 1) blas::scal(n - 1, rsafmn, x, incx);
            beta *= rsafmn;
            alpha *= rsafmn;
        } while (keel::abs(beta) < safmin && knt < 20);

        xnorm = (n > 1) ? blas::nrm2(n - 1, x, incx) : R(0);
        alphr = real_part(alpha);
        alphi = imag_part(alpha);
        beta = -((alphr >= R(0)) ? R(1) : R(-1)) * keel::hypot(keel::hypot(alphr, alphi), xnorm);
    }

    if constexpr (kIsComplex<T>) {
        tau = T((beta - alphr) / beta, -alphi / beta);
    } else {
        tau = (beta - alphr) / beta;
    }

    if (n > 1) {
        const T scale_inv = one_val<T>() / (alpha - T(beta));
        blas::scal(n - 1, scale_inv, x, incx);
    }

    for (usize j = 0; j < knt; ++j) {
        beta *= safmin;
    }
    alpha = T(beta);
}

// Const-safe application of a single unit Householder reflector stored inside V
// without mutating the implicit diagonal '1'.
// Forward: v[0] == 1, tail at v[1..len-1]. Backward: tail at v[0..len-2], v[len-1] == 1.
template <typename T>
void larf_unit(MatrixSide side, ReflectorDirect dir, usize m, usize n, const T* v, isize incv, const T& tau, T* C,
               usize ldc, T* work) noexcept {
    if (m == 0 || n == 0 || is_zero_val(tau)) return;

    const usize vlen = (side == MatrixSide::Left) ? m : n;
    const isize step = (incv > 0) ? incv : -incv;
    const usize piv_idx = (dir == ReflectorDirect::Forward) ? 0 : (vlen - 1);

    if (side == MatrixSide::Left) {
        // work = C^H * u -> C := C - tau * u * work^H
        for (usize j = 0; j < n; ++j) {
            work[j] = conj_val(C[piv_idx + j * ldc]);
        }
        if (vlen > 1) {
            if (dir == ReflectorDirect::Forward) {
                for (usize j = 0; j < n; ++j) {
                    const T* ccol = C + j * ldc;
                    T acc = zero_val<T>();
                    for (usize i = 1; i < m; ++i) {
                        acc += conj_val(ccol[i]) * v[i * as<usize>(step)];
                    }
                    work[j] += acc;
                }
            } else {
                for (usize j = 0; j < n; ++j) {
                    const T* ccol = C + j * ldc;
                    T acc = zero_val<T>();
                    for (usize i = 0; i + 1 < m; ++i) {
                        acc += conj_val(ccol[i]) * v[i * as<usize>(step)];
                    }
                    work[j] += acc;
                }
            }
        }
        for (usize j = 0; j < n; ++j) {
            const T s = tau * conj_val(work[j]);
            C[piv_idx + j * ldc] -= s;
            if (vlen > 1) {
                T* ccol = C + j * ldc;
                if (dir == ReflectorDirect::Forward) {
                    for (usize i = 1; i < m; ++i) {
                        ccol[i] -= s * v[i * as<usize>(step)];
                    }
                } else {
                    for (usize i = 0; i + 1 < m; ++i) {
                        ccol[i] -= s * v[i * as<usize>(step)];
                    }
                }
            }
        }
    } else {
        // C := C * (I - tau * u * u^H) = C - tau * (C * u) * u^H
        for (usize i = 0; i < m; ++i) {
            work[i] = C[i + piv_idx * ldc];
        }
        if (vlen > 1) {
            const usize start = (dir == ReflectorDirect::Forward) ? 1 : 0;
            const usize end = (dir == ReflectorDirect::Forward) ? n : (n - 1);
            for (usize k = start; k < end; ++k) {
                const T vk = v[k * as<usize>(step)];
                if (!is_zero_val(vk)) {
                    blas::axpy(m, vk, C + k * ldc, work);
                }
            }
        }
        blas::axpy(m, -tau, work, C + piv_idx * ldc);
        if (vlen > 1) {
            const usize start = (dir == ReflectorDirect::Forward) ? 1 : 0;
            const usize end = (dir == ReflectorDirect::Forward) ? n : (n - 1);
            for (usize k = start; k < end; ++k) {
                const T sv = -tau * conj_val(v[k * as<usize>(step)]);
                if (!is_zero_val(sv)) {
                    blas::axpy(m, sv, work, C + k * ldc);
                }
            }
        }
    }
}

// Row-wise contiguous/unit reflector application used inside unblocked factorizations
// where the reflector tail has explicit storage and pivot entry is implicit 1.
// In lq_factor / rq_factor we apply H = I - tau * u * u^H from Right to C,
// where V row is conjugated AFTER, so during application the row stores u directly.
template <typename T>
void larf_row_right(ReflectorDirect dir, usize m, usize n, const T* v_row, usize ldv, const T& tau, T* C, usize ldc,
                    T* work) noexcept {
    if (m == 0 || n == 0 || is_zero_val(tau)) return;
    const usize piv = (dir == ReflectorDirect::Forward) ? 0 : (n - 1);
    const usize start = (dir == ReflectorDirect::Forward) ? 1 : 0;
    const usize end = (dir == ReflectorDirect::Forward) ? n : (n - 1);
    const usize tail_len = end - start;

    keel::mem_copy(work, C + piv * ldc, m * sizeof(T));
    if (tail_len >= 4 && m >= 4) {
        blas::gemv(MatrixTranspose::NoTrans, m, tail_len, one_val<T>(), C + start * ldc, ldc, v_row + start * ldv,
                   as<isize>(ldv), one_val<T>(), work, 1);
        blas::axpy(m, -tau, work, C + piv * ldc);
        blas::gerc(m, tail_len, -tau, work, 1, v_row + start * ldv, as<isize>(ldv), C + start * ldc, ldc);
        return;
    }
    for (usize j = start; j < end; ++j) {
        const T vj = v_row[j * ldv];
        if (!is_zero_val(vj)) {
            blas::axpy(m, vj, C + j * ldc, work);
        }
    }
    blas::axpy(m, -tau, work, C + piv * ldc);
    for (usize j = start; j < end; ++j) {
        const T sv = -tau * conj_val(v_row[j * ldv]);
        if (!is_zero_val(sv)) {
            blas::axpy(m, sv, work, C + j * ldc);
        }
    }
}

// Column-wise contiguous Householder application using fast dot/axpy on columns.
template <typename T>
void larf_col_left(ReflectorDirect dir, usize m, usize n, const T* v, const T& tau, T* C, usize ldc,
                   T* /*work*/) noexcept {
    if (m == 0 || n == 0 || is_zero_val(tau)) return;
    const usize piv = (dir == ReflectorDirect::Forward) ? 0 : (m - 1);
    const usize tail_off = (dir == ReflectorDirect::Forward) ? 1 : 0;
    const usize tail_len = (m > 0) ? (m - 1) : 0;

    for (usize j = 0; j < n; ++j) {
        T* ccol = C + j * ldc;
        T dp = ccol[piv];
        if (tail_len > 0) {
            dp += dot_contig(tail_len, v + tail_off, ccol + tail_off, true);
        }
        const T s = tau * dp;
        if (!is_zero_val(s)) {
            ccol[piv] -= s;
            if (tail_len > 0) {
                blas::axpy(tail_len, -s, v + tail_off, ccol + tail_off);
            }
        }
    }
}

// Const-safe LAPACK *larft: builds k x k triangular factor T_mat (ldt >= k) from reflectors V.
// T_mat is Upper for Forward and Lower for Backward.
template <typename T>
void larft_impl(ReflectorDirect dir, ReflectorStore storev, usize n_vec, usize k, const T* V, usize ldv, const T* tau,
                T* T_mat, usize ldt, Allocator* alloc) noexcept {
    if (n_vec == 0 || k == 0) return;
    for (usize j = 0; j < k; ++j) {
        for (usize i = 0; i < k; ++i) {
            T_mat[i + j * ldt] = zero_val<T>();
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> z(k, zero_val<T>(), scratch.allocator());
    Array<T> w(storev == ReflectorStore::Rowwise ? n_vec : 1, zero_val<T>(), scratch.allocator());

    if (dir == ReflectorDirect::Forward) {
        for (usize i = 0; i < k; ++i) {
            if (is_zero_val(tau[i])) continue;
            if (i > 0) {
                if (storev == ReflectorStore::Columnwise) {
                    for (usize p = 0; p < i; ++p) {
                        z[p] = conj_val(V[i + p * ldv]);
                    }
                    if (i + 1 < n_vec) {
                        blas::gemv(MatrixTranspose::ConjTrans, n_vec - i - 1, i, one_val<T>(), V + (i + 1), ldv,
                             V + (i + 1) + i * ldv, 1, one_val<T>(), z.data(), 1);
                    }
                } else {
                    for (usize p = 0; p < i; ++p) {
                        z[p] = V[p + i * ldv];
                    }
                    if (i + 1 < n_vec) {
                        const usize tail = n_vec - i - 1;
                        for (usize c = 0; c < tail; ++c) {
                            w[c] = conj_val(V[i + (i + 1 + c) * ldv]);
                        }
                        blas::gemv(MatrixTranspose::NoTrans, i, tail, one_val<T>(), V + (i + 1) * ldv, ldv, w.data(), 1,
                             one_val<T>(), z.data(), 1);
                    }
                }
                blas::scal(i, -tau[i], z.data());
                blas::trmv(MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, i, T_mat, ldt, z.data(), 1);
                for (usize p = 0; p < i; ++p) {
                    T_mat[p + i * ldt] = z[p];
                }
            }
            T_mat[i + i * ldt] = tau[i];
        }
    } else {
        for (usize ii = k; ii-- > 0;) {
            if (is_zero_val(tau[ii])) continue;
            if (ii + 1 < k) {
                const usize rem = k - ii - 1;
                const usize piv = n_vec - k + ii;
                if (storev == ReflectorStore::Columnwise) {
                    for (usize p = 0; p < rem; ++p) {
                        z[p] = conj_val(V[piv + (ii + 1 + p) * ldv]);
                    }
                    if (piv > 0) {
                        blas::gemv(MatrixTranspose::ConjTrans, piv, rem, one_val<T>(), V + (ii + 1) * ldv, ldv,
                             V + ii * ldv, 1, one_val<T>(), z.data(), 1);
                    }
                } else {
                    for (usize p = 0; p < rem; ++p) {
                        z[p] = V[(ii + 1 + p) + piv * ldv];
                    }
                    if (piv > 0) {
                        for (usize c = 0; c < piv; ++c) {
                            w[c] = conj_val(V[ii + c * ldv]);
                        }
                        blas::gemv(MatrixTranspose::NoTrans, rem, piv, one_val<T>(), V + (ii + 1), ldv, w.data(), 1,
                             one_val<T>(), z.data(), 1);
                    }
                }
                blas::scal(rem, -tau[ii], z.data());
                blas::trmv(MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::NonUnit, rem,
                     T_mat + (ii + 1) + (ii + 1) * ldt, ldt, z.data(), 1);
                for (usize p = 0; p < rem; ++p) {
                    T_mat[(ii + 1 + p) + ii * ldt] = z[p];
                }
            }
            T_mat[ii + ii * ldt] = tau[ii];
        }
    }
}

// Const-safe BLAS-3 *larfb applying block reflector H or H^H to m x n matrix C.
// Only NoTrans or ConjTrans is valid for trans_in (caller maps Trans -> conj + ConjTrans + conj).
template <typename T>
void larfb_impl(MatrixSide side, MatrixTranspose trans_in, ReflectorDirect dir, ReflectorStore storev, usize m, usize n,
                usize k, const T* V, usize ldv, const T* T_mat, usize ldt, T* C, usize ldc, T* work) noexcept {
    if (m == 0 || n == 0 || k == 0) return;

    const MatrixUplo uplo_t = (dir == ReflectorDirect::Forward) ? MatrixUplo::Upper : MatrixUplo::Lower;
    const bool is_left = (side == MatrixSide::Left);
    const usize ldw = is_left ? k : m;

    if (storev == ReflectorStore::Columnwise) {
        if (dir == ReflectorDirect::Forward) {
            const T* V1 = V;
            if (is_left) {
                T* C1 = C;
                copy_rect(k, n, C1, ldc, work, ldw);
                blas::trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V1, ldv, work, ldw);
                if (m > k) {
                    const T* V2 = V + k;
                    T* C2 = C + k;
                    blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, k, n, m - k, one_val<T>(), V2, ldv,
                         C2, ldc, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Left, uplo_t, trans_in, MatrixDiag::NonUnit, k, n, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (m > k) {
                    const T* V2 = V + k;
                    T* C2 = C + k;
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m - k, n, k, -one_val<T>(), V2, ldv, work,
                         ldw, one_val<T>(), C2, ldc);
                }
                blas::trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V1, ldv, work, ldw);
                sub_rect(k, n, work, ldw, C1, ldc);
            } else {
                T* C1 = C;
                copy_rect(m, k, C1, ldc, work, ldw);
                blas::trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V1, ldv, work, ldw);
                if (n > k) {
                    const T* V2 = V + k;
                    T* C2 = C + k * ldc;
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, k, n - k, one_val<T>(), C2, ldc, V2,
                         ldv, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Right, uplo_t, trans_in, MatrixDiag::NonUnit, m, k, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (n > k) {
                    const T* V2 = V + k;
                    T* C2 = C + k * ldc;
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, n - k, k, -one_val<T>(), work, ldw,
                         V2, ldv, one_val<T>(), C2, ldc);
                }
                blas::trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V1, ldv, work, ldw);
                sub_rect(m, k, work, ldw, C1, ldc);
            }
        } else {
            // Backward, Columnwise: V2 at bottom is Upper Unit
            if (is_left) {
                const usize rem = m - k;
                const T* V1 = V;
                const T* V2 = V + rem;
                T* C1 = C;
                T* C2 = C + rem;
                copy_rect(k, n, C2, ldc, work, ldw);
                blas::trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V2, ldv, work, ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, k, n, rem, one_val<T>(), V1, ldv, C1,
                         ldc, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Left, uplo_t, trans_in, MatrixDiag::NonUnit, k, n, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, rem, n, k, -one_val<T>(), V1, ldv, work,
                         ldw, one_val<T>(), C1, ldc);
                }
                blas::trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V2, ldv, work, ldw);
                sub_rect(k, n, work, ldw, C2, ldc);
            } else {
                const usize rem = n - k;
                const T* V1 = V;
                const T* V2 = V + rem;
                T* C1 = C;
                T* C2 = C + rem * ldc;
                copy_rect(m, k, C2, ldc, work, ldw);
                blas::trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V2, ldv, work, ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, k, rem, one_val<T>(), C1, ldc, V1,
                         ldv, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Right, uplo_t, trans_in, MatrixDiag::NonUnit, m, k, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, rem, k, -one_val<T>(), work, ldw,
                         V1, ldv, one_val<T>(), C1, ldc);
                }
                blas::trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V2, ldv, work, ldw);
                sub_rect(m, k, work, ldw, C2, ldc);
            }
        }
    } else {
        // Rowwise storage: V_tilde = V^H
        if (dir == ReflectorDirect::Forward) {
            const T* V1 = V;
            if (is_left) {
                const usize rem = m - k;
                T* C1 = C;
                T* C2 = C + k;
                copy_rect(k, n, C1, ldc, work, ldw);
                blas::trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V1, ldv, work, ldw);
                if (rem > 0) {
                    const T* V2 = V + k * ldv;
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, k, n, rem, one_val<T>(), V2, ldv, C2,
                         ldc, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Left, uplo_t, trans_in, MatrixDiag::NonUnit, k, n, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (rem > 0) {
                    const T* V2 = V + k * ldv;
                    blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, rem, n, k, -one_val<T>(), V2, ldv,
                         work, ldw, one_val<T>(), C2, ldc);
                }
                blas::trmm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V1, ldv, work, ldw);
                sub_rect(k, n, work, ldw, C1, ldc);
            } else {
                const usize rem = n - k;
                T* C1 = C;
                T* C2 = C + k * ldc;
                copy_rect(m, k, C1, ldc, work, ldw);
                blas::trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::ConjTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V1, ldv, work, ldw);
                if (rem > 0) {
                    const T* V2 = V + k * ldv;
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, k, rem, one_val<T>(), C2, ldc, V2,
                         ldv, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Right, uplo_t, trans_in, MatrixDiag::NonUnit, m, k, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (rem > 0) {
                    const T* V2 = V + k * ldv;
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, rem, k, -one_val<T>(), work, ldw, V2,
                         ldv, one_val<T>(), C2, ldc);
                }
                blas::trmm(MatrixSide::Right, MatrixUplo::Upper, MatrixTranspose::NoTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V1, ldv, work, ldw);
                sub_rect(m, k, work, ldw, C1, ldc);
            }
        } else {
            // Backward, Rowwise: V2 at right is Lower Unit
            if (is_left) {
                const usize rem = m - k;
                const T* V1 = V;
                const T* V2 = V + rem * ldv;
                T* C1 = C;
                T* C2 = C + rem;
                copy_rect(k, n, C2, ldc, work, ldw);
                blas::trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V2, ldv, work, ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, k, n, rem, one_val<T>(), V1, ldv, C1,
                         ldc, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Left, uplo_t, trans_in, MatrixDiag::NonUnit, k, n, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, rem, n, k, -one_val<T>(), V1, ldv,
                         work, ldw, one_val<T>(), C1, ldc);
                }
                blas::trmm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, k, n,
                     one_val<T>(), V2, ldv, work, ldw);
                sub_rect(k, n, work, ldw, C2, ldc);
            } else {
                const usize rem = n - k;
                const T* V1 = V;
                const T* V2 = V + rem * ldv;
                T* C1 = C;
                T* C2 = C + rem * ldc;
                copy_rect(m, k, C2, ldc, work, ldw);
                blas::trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::ConjTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V2, ldv, work, ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, k, rem, one_val<T>(), C1, ldc, V1,
                         ldv, one_val<T>(), work, ldw);
                }
                blas::trmm(MatrixSide::Right, uplo_t, trans_in, MatrixDiag::NonUnit, m, k, one_val<T>(), T_mat, ldt, work,
                     ldw);
                if (rem > 0) {
                    blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, rem, k, -one_val<T>(), work, ldw, V1,
                         ldv, one_val<T>(), C1, ldc);
                }
                blas::trmm(MatrixSide::Right, MatrixUplo::Lower, MatrixTranspose::NoTrans, MatrixDiag::Unit, m, k,
                     one_val<T>(), V2, ldv, work, ldw);
                sub_rect(m, k, work, ldw, C2, ldc);
            }
        }
    }
}

} // namespace keel::linalg::qr_detail
