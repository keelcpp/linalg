#pragma once

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"

namespace keel::linalg::solve_detail {

template <typename T>
inline constexpr bool kIsComplex = ScalarTraits<T>::kIsComplex;

template <typename T>
[[nodiscard]] inline RealOf<T> abs_mod(const T& x) noexcept {
    return keel::abs(x);
}

template <typename T>
[[nodiscard]] inline RealOf<T> cabs1(const T& x) noexcept {
    if constexpr (kIsComplex<T>) {
        return keel::abs(x.real()) + keel::abs(x.imag());
    } else {
        return keel::abs(x);
    }
}

template <typename T>
[[nodiscard]] inline RealOf<T> abs_sq(const T& x) noexcept {
    if constexpr (kIsComplex<T>) {
        return keel::norm(x);
    } else {
        return x * x;
    }
}

template <typename T>
[[nodiscard]] inline RealOf<T> real_part(const T& x) noexcept {
    if constexpr (kIsComplex<T>) {
        return x.real();
    } else {
        return x;
    }
}

template <typename T>
[[nodiscard]] inline T conj_val(const T& x) noexcept {
    if constexpr (kIsComplex<T>) {
        return keel::conj(x);
    } else {
        return x;
    }
}

template <typename T>
[[nodiscard]] inline T zero_val() noexcept {
    using R = RealOf<T>;
    if constexpr (kIsComplex<T>) {
        return T(R(0), R(0));
    } else {
        return R(0);
    }
}

template <typename T>
[[nodiscard]] inline T one_val() noexcept {
    using R = RealOf<T>;
    if constexpr (kIsComplex<T>) {
        return T(R(1), R(0));
    } else {
        return R(1);
    }
}

template <typename T>
[[nodiscard]] inline T dot_contig(usize n, const T* x, const T* y, bool conj_x) noexcept {
    if (n == 0) return zero_val<T>();
    if constexpr (kIsComplex<T>) {
        return conj_x ? blas::dotc(n, x, y) : blas::dotu(n, x, y);
    } else {
        keel::unused(conj_x);
        return blas::dot(n, x, y);
    }
}

template <typename T>
[[nodiscard]] inline bool is_zero_val(const T& x) noexcept {
    using R = RealOf<T>;
    if constexpr (kIsComplex<T>) {
        return x.real() == R(0) && x.imag() == R(0);
    } else {
        return x == R(0);
    }
}

template <typename T>
inline void update_sum_sq(RealOf<T>& scale, RealOf<T>& sumsq, RealOf<T> av) noexcept {
    using R = RealOf<T>;
    if (av == R(0)) return;
    if (!keel::is_finite(av)) {
        scale = av;
        sumsq = R(1);
        return;
    }
    if (!keel::is_finite(scale)) return;
    if (scale < av) {
        const R ratio = scale / av;
        sumsq = R(1) + sumsq * (ratio * ratio);
        scale = av;
    } else {
        const R ratio = av / scale;
        sumsq += ratio * ratio;
    }
}

template <typename T>
inline void update_elem_ssq(RealOf<T>& scale, RealOf<T>& sumsq, const T& val) noexcept {
    if constexpr (kIsComplex<T>) {
        update_sum_sq<T>(scale, sumsq, keel::abs(val.real()));
        update_sum_sq<T>(scale, sumsq, keel::abs(val.imag()));
    } else {
        update_sum_sq<T>(scale, sumsq, keel::abs(val));
    }
}

// Overflow-safe triangular solve op(A) * y = (*scale_out) * x (modifies x in place).
// Assumes diagonal elements (when diag == NonUnit) have already been checked non-zero.
template <typename T>
bool safe_trsv(MatrixUplo uplo, MatrixTranspose trans, MatrixDiag diag, usize n, const T* A, usize lda, T* x,
               RealOf<T>* scale_out) noexcept {
    using R = RealOf<T>;
    *scale_out = R(1);
    if (n == 0) return true;

    const R bignum = Limits<R>::kMax * R(0.125);
    const R smlnum = Limits<R>::kMinPositive / Limits<R>::kEpsilon;

    const auto apply_scale = [&](R rec) noexcept {
        if (rec <= R(0) || !keel::is_finite(rec)) return false;
        for (usize i = 0; i < n; ++i) x[i] *= rec;
        *scale_out *= rec;
        return true;
    };

    const bool is_upper = (uplo == MatrixUplo::Upper);
    const bool is_unit = (diag == MatrixDiag::Unit);
    const bool is_trans = (trans != MatrixTranspose::NoTrans);
    const bool is_conj = (trans == MatrixTranspose::ConjTrans);

    const auto get_op = [&](const T& v) noexcept -> T {
        if constexpr (kIsComplex<T>) {
            return is_conj ? keel::conj(v) : v;
        } else {
            return v;
        }
    };

    if (!is_trans) {
        if (is_upper) {
            for (usize jj = n; jj-- > 0;) {
                T xj = x[jj];
                if (!is_unit) {
                    const T d = A[jj + jj * lda];
                    const R ad = cabs1(d);
                    if (ad == R(0) || !keel::is_finite(ad)) return false;
                    const R ax = cabs1(xj);
                    if (ax > R(0)) {
                        if (ad < R(1) && ax >= bignum * ad) {
                            const R rec = (R(0.25) * bignum * ad) / ax;
                            if (!apply_scale(rec)) return false;
                            xj = x[jj];
                        } else if (ad < smlnum && ax >= ad) {
                            const R rec = (R(0.5) * ad) / ax;
                            if (!apply_scale(rec)) return false;
                            xj = x[jj];
                        }
                    }
                    xj = xj / d;
                    x[jj] = xj;
                }
                if (!is_zero_val(xj) && jj > 0) {
                    const R ax = cabs1(xj);
                    const T* col = A + jj * lda;
                    R col_max = R(0);
                    for (usize i = 0; i < jj; ++i) {
                        const R v = cabs1(col[i]);
                        if (v > col_max) col_max = v;
                    }
                    if (col_max > R(0) && ax > bignum / (col_max * R(2))) {
                        const R rec = bignum / (ax * col_max * R(4));
                        if (!apply_scale(rec)) return false;
                        xj = x[jj];
                    }
                    blas::axpy(jj, -xj, col, x);
                }
            }
        } else {
            for (usize jj = 0; jj < n; ++jj) {
                T xj = x[jj];
                if (!is_unit) {
                    const T d = A[jj + jj * lda];
                    const R ad = cabs1(d);
                    if (ad == R(0) || !keel::is_finite(ad)) return false;
                    const R ax = cabs1(xj);
                    if (ax > R(0)) {
                        if (ad < R(1) && ax >= bignum * ad) {
                            const R rec = (R(0.25) * bignum * ad) / ax;
                            if (!apply_scale(rec)) return false;
                            xj = x[jj];
                        } else if (ad < smlnum && ax >= ad) {
                            const R rec = (R(0.5) * ad) / ax;
                            if (!apply_scale(rec)) return false;
                            xj = x[jj];
                        }
                    }
                    xj = xj / d;
                    x[jj] = xj;
                }
                const usize rem = n - jj - 1;
                if (!is_zero_val(xj) && rem > 0) {
                    const R ax = cabs1(xj);
                    const T* col = A + jj + 1 + jj * lda;
                    R col_max = R(0);
                    for (usize i = 0; i < rem; ++i) {
                        const R v = cabs1(col[i]);
                        if (v > col_max) col_max = v;
                    }
                    if (col_max > R(0) && ax > bignum / (col_max * R(2))) {
                        const R rec = bignum / (ax * col_max * R(4));
                        if (!apply_scale(rec)) return false;
                        xj = x[jj];
                    }
                    blas::axpy(rem, -xj, col, x + jj + 1);
                }
            }
        }
    } else {
        if (is_upper) {
            for (usize jj = 0; jj < n; ++jj) {
                const T* col = A + jj * lda;
                T sum = dot_contig(jj, col, x, is_conj);
                if (!keel::is_finite(cabs1(sum))) {
                    R xmax = R(0);
                    for (usize i = 0; i < jj; ++i) {
                        const R v = cabs1(x[i]);
                        if (v > xmax) xmax = v;
                    }
                    if (xmax == R(0) || !apply_scale(R(1) / (xmax * as<R>(jj) * R(4)))) return false;
                    sum = dot_contig(jj, col, x, is_conj);
                }
                T xj = x[jj] - sum;
                if (!is_unit) {
                    const T d = get_op(A[jj + jj * lda]);
                    const R ad = cabs1(d);
                    if (ad == R(0) || !keel::is_finite(ad)) return false;
                    const R ax = cabs1(xj);
                    if (ax > R(0) && ad < R(1) && ax >= bignum * ad) {
                        const R rec = (R(0.25) * bignum * ad) / ax;
                        if (!apply_scale(rec)) return false;
                        xj *= rec;
                    }
                    xj = xj / d;
                }
                x[jj] = xj;
            }
        } else {
            for (usize jj = n; jj-- > 0;) {
                const usize rem = n - jj - 1;
                const T* col = A + jj + 1 + jj * lda;
                T sum = dot_contig(rem, col, x + jj + 1, is_conj);
                if (!keel::is_finite(cabs1(sum))) {
                    R xmax = R(0);
                    for (usize i = jj + 1; i < n; ++i) {
                        const R v = cabs1(x[i]);
                        if (v > xmax) xmax = v;
                    }
                    if (xmax == R(0) || !apply_scale(R(1) / (xmax * as<R>(rem) * R(4)))) return false;
                    sum = dot_contig(rem, col, x + jj + 1, is_conj);
                }
                T xj = x[jj] - sum;
                if (!is_unit) {
                    const T d = get_op(A[jj + jj * lda]);
                    const R ad = cabs1(d);
                    if (ad == R(0) || !keel::is_finite(ad)) return false;
                    const R ax = cabs1(xj);
                    if (ax > R(0) && ad < R(1) && ax >= bignum * ad) {
                        const R rec = (R(0.25) * bignum * ad) / ax;
                        if (!apply_scale(rec)) return false;
                        xj *= rec;
                    }
                    xj = xj / d;
                }
                x[jj] = xj;
            }
        }
    }
    return true;
}

// Hager-Higham 1-norm estimator for ||M^{-1}||_1 (similar to LAPACK *lacn2).
// `fwd_fn(v, &scale)` replaces v with scale * M^{-1} v.
// `adj_fn(v, &scale)` replaces v with scale * M^{-H} v.
template <typename T, typename FwdFn, typename AdjFn>
bool estimate_inv_1norm(usize n, RealOf<T> anorm, RealOf<T>* rcond_out, Allocator* alloc, FwdFn&& fwd_fn,
                        AdjFn&& adj_fn) noexcept {
    using R = RealOf<T>;
    if (n == 0) {
        *rcond_out = R(1);
        return true;
    }
    *rcond_out = R(0);
    if (anorm == R(0) || !keel::is_finite(anorm)) {
        return true;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> v(n, T(R(0)), scratch.allocator());
    Array<T> x(n, T(R(1) / as<R>(n)), scratch.allocator());

    R scale = R(1);
    if (!fwd_fn(x.data(), &scale)) {
        *rcond_out = R(0);
        return true;
    }

    if (n == 1) {
        const R est = abs_mod(x[0]);
        if (est == R(0) || !keel::is_finite(est) || scale == R(0)) {
            *rcond_out = R(0);
            return true;
        }
        R rc = (scale / est) / anorm;
        if (!keel::is_finite(rc)) rc = R(0);
        if (rc > R(1)) rc = R(1);
        *rcond_out = rc;
        return true;
    }

    const auto one_norm_vec = [&](const T* z) noexcept -> R {
        R s = R(0);
        for (usize i = 0; i < n; ++i) s += abs_mod(z[i]);
        return s;
    };

    const auto max_abs_idx = [&](const T* z) noexcept -> usize {
        usize idx = 0;
        R best = abs_mod(z[0]);
        for (usize i = 1; i < n; ++i) {
            const R av = abs_mod(z[i]);
            if (av > best) {
                best = av;
                idx = i;
            }
        }
        return idx;
    };

    R ainvnm = one_norm_vec(x.data());
    R best_scale = scale;

    if constexpr (!kIsComplex<T>) {
        // Real case tracks discrete +-1 sign vector for cycle termination.
        Array<i32> isgn(n, 1, scratch.allocator());
        for (usize i = 0; i < n; ++i) {
            if (x[i] >= R(0)) {
                x[i] = R(1);
                isgn[i] = 1;
            } else {
                x[i] = R(-1);
                isgn[i] = -1;
            }
        }
        R s2 = R(1);
        if (!adj_fn(x.data(), &s2)) {
            *rcond_out = R(0);
            return true;
        }
        usize j = max_abs_idx(x.data());

        usize iter = 2;
        for (;;) {
            for (usize i = 0; i < n; ++i) x[i] = R(0);
            x[j] = R(1);
            R sf = R(1);
            if (!fwd_fn(x.data(), &sf)) {
                *rcond_out = R(0);
                return true;
            }
            for (usize i = 0; i < n; ++i) v[i] = x[i];
            const R est = one_norm_vec(v.data());
            const R prev_scaled = ainvnm;
            if (est * best_scale > prev_scaled * sf) {
                ainvnm = est;
                best_scale = sf;
            } else if (est * best_scale <= prev_scaled * sf) {
                break;
            }

            if (iter > 5) break;

            bool all_same = true;
            for (usize i = 0; i < n; ++i) {
                const i32 s_new = (v[i] >= R(0)) ? 1 : -1;
                if (s_new != isgn[i]) all_same = false;
                x[i] = as<R>(s_new);
                isgn[i] = s_new;
            }
            if (all_same) break;

            R sa = R(1);
            if (!adj_fn(x.data(), &sa)) {
                *rcond_out = R(0);
                return true;
            }
            const usize jlast = j;
            j = max_abs_idx(x.data());
            if (j == jlast && keel::abs(x[jlast]) >= keel::abs(x[j])) break;
            ++iter;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            const R av = abs_mod(x[i]);
            x[i] = (av > R(0)) ? (x[i] / av) : T(R(1), R(0));
        }
        R s2 = R(1);
        if (!adj_fn(x.data(), &s2)) {
            *rcond_out = R(0);
            return true;
        }
        usize j = max_abs_idx(x.data());

        for (usize iter = 2; iter <= 5; ++iter) {
            for (usize i = 0; i < n; ++i) x[i] = T(R(0), R(0));
            x[j] = T(R(1), R(0));
            R sf = R(1);
            if (!fwd_fn(x.data(), &sf)) {
                *rcond_out = R(0);
                return true;
            }
            const R est = one_norm_vec(x.data());
            const R prev_scaled = ainvnm;
            if (est * best_scale <= prev_scaled * sf) break;
            ainvnm = est;
            best_scale = sf;

            for (usize i = 0; i < n; ++i) {
                const R av = abs_mod(x[i]);
                x[i] = (av > R(0)) ? (x[i] / av) : T(R(1), R(0));
            }
            R sa = R(1);
            if (!adj_fn(x.data(), &sa)) {
                *rcond_out = R(0);
                return true;
            }
            const usize jlast = j;
            j = max_abs_idx(x.data());
            if (j == jlast) break;
        }
    }

    // Higham alternating vector check.
    for (usize i = 0; i < n; ++i) {
        const R ratio = as<R>(i) / as<R>(n - 1);
        const R val = (i % 2 == 0) ? (R(1) + ratio) : -(R(1) + ratio);
        x[i] = T(val);
    }
    R sa = R(1);
    if (!fwd_fn(x.data(), &sa)) {
        *rcond_out = R(0);
        return true;
    }
    const R temp = (R(2) * one_norm_vec(x.data())) / as<R>(3 * n);
    if (temp * best_scale > ainvnm * sa) {
        ainvnm = temp;
        best_scale = sa;
    }

    if (ainvnm <= R(0) || !keel::is_finite(ainvnm) || best_scale <= R(0)) {
        *rcond_out = R(0);
        return true;
    }

    R rc = (best_scale / ainvnm) / anorm;
    if (!keel::is_finite(rc)) rc = R(0);
    if (rc > R(1)) rc = R(1);
    *rcond_out = rc;
    return true;
}

} // namespace keel::linalg::solve_detail
