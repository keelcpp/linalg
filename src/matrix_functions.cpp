#include "eigen_internal.h"
#include "keel/algo.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using eig_detail::conj_val;
using eig_detail::copy_rect;
using eig_detail::kIsComplex;
using eig_detail::lasy2_impl;
using eig_detail::one_val;
using eig_detail::zero_val;

template <typename T>
[[nodiscard]] RealOf<T> mat_1norm(const T* A, usize n) noexcept {
    using R = RealOf<T>;
    R mx = R(0);
    for (usize j = 0; j < n; ++j) {
        R s = R(0);
        for (usize i = 0; i < n; ++i) {
            const R v = keel::abs(A[i + j * n]);
            if (!keel::is_finite(v)) return v;
            s += v;
        }
        if (s > mx) mx = s;
    }
    return mx;
}

template <typename T>
inline void square_gemm(const T* A, const T* B, T* C, usize n) noexcept {
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<T>(), A, n, B, n, zero_val<T>(), C, n);
}

// Higham (2005) scaling-and-squaring with Padé [3, 5, 7, 9, 13] (f64) and [3, 5, 7] (f32).
template <typename T>
bool expm_impl(const T* A, usize n, T* X, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return true;

    const R a_norm = mat_1norm(A, n);
    if (!keel::is_finite(a_norm)) return false;

    static constexpr f64 kTheta3 = 1.495585217958292e-2;
    static constexpr f64 kTheta5 = 2.539398330063230e-1;
    static constexpr f64 kTheta7 = 9.504178996162932e-1;
    static constexpr f64 kTheta9 = 2.097847961257068e0;
    static constexpr f64 kTheta13 = 5.371920351148152e0;

    static constexpr f64 b3[4] = {120.0, 60.0, 12.0, 1.0};
    static constexpr f64 b5[6] = {30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0};
    static constexpr f64 b7[8] = {17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0};
    static constexpr f64 b9[10] = {
        17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0,
        2162160.0,     110880.0,     3960.0,       90.0,        1.0,
    };
    static constexpr f64 b13[14] = {
        64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0, 129060195264000.0,
        10559470521600.0,    670442572800.0,      33522128640.0,      1323241920.0,       40840800.0,
        960960.0,            16380.0,             182.0,              1.0,
    };

    const usize nn = n * n;
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> A_s(nn, zero_val<T>(), scratch.allocator());
    keel::mem_copy(A_s.data(), A, nn * sizeof(T));

    const f64 max_theta = IsSame<R, f32> ? kTheta7 : kTheta13;
    i32 s = 0;
    if (as<f64>(a_norm) > max_theta) {
        const f64 lg = keel::log2(as<f64>(a_norm) / max_theta);
        if (!keel::is_finite(lg) || lg > 1000.0) return false;
        s = keel::ceil_i32(lg);
        if (s < 0) s = 0;
        const R scale = as<R>(keel::ldexp(1.0, -s));
        for (usize i = 0; i < nn; ++i) A_s[i] *= scale;
    }

    Array<T> U(nn, zero_val<T>(), scratch.allocator());
    Array<T> V(nn, zero_val<T>(), scratch.allocator());
    Array<T> A2(nn, zero_val<T>(), scratch.allocator());
    square_gemm(A_s.data(), A_s.data(), A2.data(), n);

    if constexpr (IsSame<R, f32>) {
        // For f32 use optimal Padé [3, 5, 7] (maxTheta == kTheta7 avoids f32 overflow of b13)
        const f64* b = nullptr;
        i32 deg = 7;
        const f64 an_s = as<f64>(a_norm) * keel::ldexp(1.0, -s);
        if (an_s <= kTheta3) {
            b = b3;
            deg = 3;
        } else if (an_s <= kTheta5) {
            b = b5;
            deg = 5;
        } else {
            b = b7;
            deg = 7;
        }
        Array<T> W(nn, zero_val<T>(), scratch.allocator());
        for (usize i = 0; i < n; ++i) {
            W[i + i * n] = T(as<R>(b[1]));
            V[i + i * n] = T(as<R>(b[0]));
        }
        for (usize i = 0; i < nn; ++i) {
            W[i] += as<R>(b[3]) * A2[i];
            V[i] += as<R>(b[2]) * A2[i];
        }
        if (deg >= 5) {
            Array<T> A4(nn, zero_val<T>(), scratch.allocator());
            square_gemm(A2.data(), A2.data(), A4.data(), n);
            for (usize i = 0; i < nn; ++i) {
                W[i] += as<R>(b[5]) * A4[i];
                V[i] += as<R>(b[4]) * A4[i];
            }
            if (deg >= 7) {
                Array<T> A6(nn, zero_val<T>(), scratch.allocator());
                square_gemm(A2.data(), A4.data(), A6.data(), n);
                for (usize i = 0; i < nn; ++i) {
                    W[i] += as<R>(b[7]) * A6[i];
                    V[i] += as<R>(b[6]) * A6[i];
                }
            }
        }
        square_gemm(A_s.data(), W.data(), U.data(), n);
    } else {
        if (s == 0 && as<f64>(a_norm) <= kTheta9) {
            const f64* b = nullptr;
            i32 deg = 9;
            if (as<f64>(a_norm) <= kTheta3) {
                b = b3;
                deg = 3;
            } else if (as<f64>(a_norm) <= kTheta5) {
                b = b5;
                deg = 5;
            } else if (as<f64>(a_norm) <= kTheta7) {
                b = b7;
                deg = 7;
            } else {
                b = b9;
                deg = 9;
            }
            Array<T> W(nn, zero_val<T>(), scratch.allocator());
            for (usize i = 0; i < n; ++i) {
                W[i + i * n] = T(as<R>(b[1]));
                V[i + i * n] = T(as<R>(b[0]));
            }
            for (usize i = 0; i < nn; ++i) {
                W[i] += as<R>(b[3]) * A2[i];
                V[i] += as<R>(b[2]) * A2[i];
            }
            if (deg >= 5) {
                Array<T> A4(nn, zero_val<T>(), scratch.allocator());
                square_gemm(A2.data(), A2.data(), A4.data(), n);
                for (usize i = 0; i < nn; ++i) {
                    W[i] += as<R>(b[5]) * A4[i];
                    V[i] += as<R>(b[4]) * A4[i];
                }
                if (deg >= 7) {
                    Array<T> A6(nn, zero_val<T>(), scratch.allocator());
                    square_gemm(A2.data(), A4.data(), A6.data(), n);
                    for (usize i = 0; i < nn; ++i) {
                        W[i] += as<R>(b[7]) * A6[i];
                        V[i] += as<R>(b[6]) * A6[i];
                    }
                    if (deg >= 9) {
                        Array<T> A8(nn, zero_val<T>(), scratch.allocator());
                        square_gemm(A4.data(), A4.data(), A8.data(), n);
                        for (usize i = 0; i < nn; ++i) {
                            W[i] += as<R>(b[9]) * A8[i];
                            V[i] += as<R>(b[8]) * A8[i];
                        }
                    }
                }
            }
            square_gemm(A_s.data(), W.data(), U.data(), n);
        } else {
            Array<T> A4(nn, zero_val<T>(), scratch.allocator());
            Array<T> A6(nn, zero_val<T>(), scratch.allocator());
            Array<T> T1(nn, zero_val<T>(), scratch.allocator());
            Array<T> T2(nn, zero_val<T>(), scratch.allocator());
            square_gemm(A2.data(), A2.data(), A4.data(), n);
            square_gemm(A2.data(), A4.data(), A6.data(), n);

            for (usize i = 0; i < nn; ++i) {
                T1[i] = as<R>(b13[13]) * A6[i] + as<R>(b13[11]) * A4[i] + as<R>(b13[9]) * A2[i];
            }
            square_gemm(A6.data(), T1.data(), T2.data(), n);
            for (usize i = 0; i < nn; ++i) {
                T2[i] += as<R>(b13[7]) * A6[i] + as<R>(b13[5]) * A4[i] + as<R>(b13[3]) * A2[i];
            }
            for (usize i = 0; i < n; ++i) T2[i + i * n] += T(as<R>(b13[1]));
            square_gemm(A_s.data(), T2.data(), U.data(), n);

            for (usize i = 0; i < nn; ++i) {
                T1[i] = as<R>(b13[12]) * A6[i] + as<R>(b13[10]) * A4[i] + as<R>(b13[8]) * A2[i];
            }
            square_gemm(A6.data(), T1.data(), V.data(), n);
            for (usize i = 0; i < nn; ++i) {
                V[i] += as<R>(b13[6]) * A6[i] + as<R>(b13[4]) * A4[i] + as<R>(b13[2]) * A2[i];
            }
            for (usize i = 0; i < n; ++i) V[i + i * n] += T(as<R>(b13[0]));
        }
    }

    Array<T> P(nn, zero_val<T>(), scratch.allocator());
    Array<T> Q(nn, zero_val<T>(), scratch.allocator());
    for (usize i = 0; i < nn; ++i) {
        P[i] = V[i] + U[i];
        Q[i] = V[i] - U[i];
    }

    if (!lapack::la_solve(n, n, n, Q.data(), n, P.data(), n, X, n, scratch.allocator())) return false;

    if (s > 0) {
        Array<T> tmp(nn, zero_val<T>(), scratch.allocator());
        for (i32 k = 0; k < s; ++k) {
            square_gemm(X, X, tmp.data(), n);
            keel::mem_copy(X, tmp.data(), nn * sizeof(T));
        }
    }
    return true;
}

template <typename C>
void schur_reconstruct_c(const C* U, const C* F, usize n, C* X, Allocator* scratch_alloc) noexcept {
    Array<C> F_Uh(n * n, zero_val<C>(), scratch_alloc);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, n, n, n, one_val<C>(), F, n, U, n, zero_val<C>(),
         F_Uh.data(), n);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, n, n, n, one_val<C>(), U, n, F_Uh.data(), n,
         zero_val<C>(), X, n);
}

template <typename C>
void upper_tri_sqrt_c(const C* T, usize n, C* R_out) noexcept {
    using R = RealOf<C>;
    const R smin = Limits<R>::kEpsilon * R(16);
    for (usize i = 0; i < n * n; ++i) R_out[i] = zero_val<C>();
    for (usize i = 0; i < n; ++i) R_out[i + i * n] = keel::sqrt(T[i + i * n]);

    for (usize j = 1; j < n; ++j) {
        for (isize i = as<isize>(j) - 1; i >= 0; --i) {
            const usize ui = as<usize>(i);
            C sum = T[ui + j * n];
            for (usize k = ui + 1; k < j; ++k) sum -= R_out[ui + k * n] * R_out[k + j * n];
            C denom = R_out[ui + ui * n] + R_out[j + j * n];
            if (keel::abs(denom) < smin) denom = C(smin, R(0));
            R_out[ui + j * n] = sum / denom;
        }
    }
}

template <typename C>
[[nodiscard]] RealOf<C> mat_diff_i_1norm_c(const C* M, usize n) noexcept {
    using R = RealOf<C>;
    R max_col = R(0);
    for (usize j = 0; j < n; ++j) {
        R col_sum = R(0);
        for (usize i = 0; i < n; ++i) {
            const C diff = (i == j) ? (M[i + j * n] - one_val<C>()) : M[i + j * n];
            col_sum += keel::abs(diff);
        }
        if (col_sum > max_col) max_col = col_sum;
    }
    return max_col;
}

template <typename C>
void solve_upper_ip_te_c(const C* E, usize n, RealOf<C> t, C* Y) noexcept {
    for (usize i = 0; i < n * n; ++i) Y[i] = zero_val<C>();
    for (usize j = 0; j < n; ++j) {
        for (isize i = as<isize>(j); i >= 0; --i) {
            const usize ui = as<usize>(i);
            C rhs = E[ui + j * n];
            for (usize k = ui + 1; k <= j; ++k) {
                rhs -= (t * E[ui + k * n]) * Y[k + j * n];
            }
            const C diag = one_val<C>() + t * E[ui + ui * n];
            Y[ui + j * n] = rhs / diag;
        }
    }
}

template <typename C>
bool sqrtm_complex_impl(const C* A, usize n, C* X, Allocator* alloc) noexcept {
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);
    Array<C> U(n * n, zero_val<C>(), scratch.allocator());
    Array<C> T(n * n, zero_val<C>(), scratch.allocator());
    copy_rect(n, n, A, n, T.data(), n);
    if (!lapack::schur_complex(EigJob::Vec, n, T.data(), n, U.data(), n, static_cast<C*>(nullptr), scratch.allocator())) {
        return false;
    }

    Array<C> R_mat(n * n, zero_val<C>(), scratch.allocator());
    upper_tri_sqrt_c(T.data(), n, R_mat.data());
    schur_reconstruct_c(U.data(), R_mat.data(), n, X, scratch.allocator());
    return true;
}

template <typename C>
bool logm_complex_impl(const C* A, usize n, C* X, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    Array<C> U(n * n, zero_val<C>(), scratch.allocator());
    Array<C> T(n * n, zero_val<C>(), scratch.allocator());
    copy_rect(n, n, A, n, T.data(), n);
    if (!lapack::schur_complex(EigJob::Vec, n, T.data(), n, U.data(), n, static_cast<C*>(nullptr), scratch.allocator())) {
        return false;
    }

    Array<C> diag_orig(n, zero_val<C>(), scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        diag_orig[i] = T[i + i * n];
        const R d = keel::abs(diag_orig[i]);
        if (d == R(0) || !keel::is_finite(d)) return false;
    }

    i32 s_count = 0;
    Array<C> T_next(n * n, zero_val<C>(), scratch.allocator());
    while (s_count < 64 && mat_diff_i_1norm_c(T.data(), n) > R(0.25)) {
        upper_tri_sqrt_c(T.data(), n, T_next.data());
        keel::mem_copy(T.data(), T_next.data(), n * n * sizeof(C));
        ++s_count;
    }

    Array<C> E(n * n, zero_val<C>(), scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i <= j; ++i) {
            E[i + j * n] = (i == j) ? (T[i + j * n] - one_val<C>()) : T[i + j * n];
        }
    }

    static constexpr f64 kGlNodes[7] = {
        0.025446043828620701, 0.12923440720030277, 0.29707742431130141, 0.5,
        0.70292257568869854,  0.87076559279969723, 0.9745539561713793,
    };
    static constexpr f64 kGlWeights[7] = {
        0.064742483084434865, 0.13985269574463843, 0.19091502525255935, 0.20897959183673465,
        0.19091502525255935,  0.13985269574463843, 0.064742483084434865,
    };

    Array<C> log_t(n * n, zero_val<C>(), scratch.allocator());
    Array<C> Y(n * n, zero_val<C>(), scratch.allocator());
    for (usize q = 0; q < 7; ++q) {
        solve_upper_ip_te_c(E.data(), n, as<R>(kGlNodes[q]), Y.data());
        const R w = as<R>(kGlWeights[q]);
        for (usize i = 0; i < n * n; ++i) log_t[i] += w * Y[i];
    }

    const R scale = as<R>(keel::ldexp(1.0, s_count));
    for (usize i = 0; i < n * n; ++i) log_t[i] *= scale;
    for (usize i = 0; i < n; ++i) log_t[i + i * n] = keel::log(diag_orig[i]);

    schur_reconstruct_c(U.data(), log_t.data(), n, X, scratch.allocator());
    return true;
}

template <typename C>
void eval_confluent_block_c(const C* T_blk, usize m, FunctionRef<C(C)> f, C* F_blk,
                            Allocator* scratch_alloc) noexcept {
    using R = RealOf<C>;
    for (usize i = 0; i < m * m; ++i) F_blk[i] = zero_val<C>();
    if (m == 1) {
        F_blk[0] = f(T_blk[0]);
        return;
    }

    C sigma = zero_val<C>();
    for (usize i = 0; i < m; ++i) sigma += T_blk[i + i * m];
    sigma /= as<R>(m);

    R max_dev = R(0);
    for (usize i = 0; i < m; ++i) {
        const R d = keel::abs(T_blk[i + i * m] - sigma);
        if (d > max_dev) max_dev = d;
    }

    const R abs_sig = keel::abs(sigma);
    R r = (abs_sig > R(0)) ? linalg_detail::linalg_min(R(0.05) * linalg_detail::linalg_max(R(1), abs_sig),
                                                       R(0.25) * abs_sig)
                           : R(0.05);
    if (R(2.5) * max_dev > r) r = R(2.5) * max_dev;
    if (r < R(1e-4)) r = R(1e-4);

    constexpr usize kNumPts = 64;
    const usize max_order = linalg_detail::linalg_min(m + 10, usize{24});
    Array<C> fvals(kNumPts, zero_val<C>(), scratch_alloc);
    for (usize q = 0; q < kNumPts; ++q) {
        const R theta = as<R>((2.0 * kPi * as<f64>(q)) / as<f64>(kNumPts));
        const C z = sigma + r * C(keel::cos(theta), keel::sin(theta));
        fvals[q] = f(z);
    }

    Array<C> M(m * m, zero_val<C>(), scratch_alloc);
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i <= j; ++i) {
            M[i + j * m] = (i == j) ? (T_blk[i + j * m] - sigma) : T_blk[i + j * m];
        }
    }

    Array<C> Mpow(m * m, zero_val<C>(), scratch_alloc);
    Array<C> Mnext(m * m, zero_val<C>(), scratch_alloc);
    for (usize i = 0; i < m; ++i) Mpow[i + i * m] = one_val<C>();

    R r_pow = R(1);
    R f_norm = R(0);
    const R stop_tol = R(32) * Limits<R>::kEpsilon;
    for (usize p = 0; p <= max_order; ++p) {
        C cp = zero_val<C>();
        for (usize q = 0; q < kNumPts; ++q) {
            const R ang = as<R>(-(2.0 * kPi * as<f64>(q) * as<f64>(p)) / as<f64>(kNumPts));
            cp += fvals[q] * C(keel::cos(ang), keel::sin(ang));
        }
        cp /= (as<R>(kNumPts) * r_pow);

        R term_norm = R(0);
        for (usize i = 0; i < m * m; ++i) {
            const C add = cp * Mpow[i];
            F_blk[i] += add;
            const R a = keel::abs(add);
            if (a > term_norm) term_norm = a;
            const R fn = keel::abs(F_blk[i]);
            if (fn > f_norm) f_norm = fn;
        }
        if (p >= m && term_norm <= stop_tol * linalg_detail::linalg_max(R(1), f_norm)) break;

        if (p < max_order) {
            for (usize i = 0; i < m * m; ++i) Mnext[i] = zero_val<C>();
            for (usize j = 0; j < m; ++j) {
                for (usize i = 0; i <= j; ++i) {
                    C s = zero_val<C>();
                    for (usize k = i; k <= j; ++k) s += Mpow[i + k * m] * M[k + j * m];
                    Mnext[i + j * m] = s;
                }
            }
            keel::mem_copy(Mpow.data(), Mnext.data(), m * m * sizeof(C));
            r_pow *= r;
        }
    }

    for (usize i = 0; i < m; ++i) F_blk[i + i * m] = f(T_blk[i + i * m]);
}

template <typename C>
bool funm_complex_impl(const C* A, usize n, FunctionRef<C(C)> f, C* X, Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    Array<C> U(n * n, zero_val<C>(), scratch.allocator());
    Array<C> T(n * n, zero_val<C>(), scratch.allocator());
    copy_rect(n, n, A, n, T.data(), n);
    if (!lapack::schur_complex(EigJob::Vec, n, T.data(), n, U.data(), n, static_cast<C*>(nullptr), scratch.allocator())) {
        return false;
    }

    constexpr R kDelta = R(0.05);
    Array<usize> cluster_id(n, usize{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) cluster_id[i] = i;
    auto find_root = [&](usize x) noexcept -> usize {
        while (cluster_id[x] != x) {
            cluster_id[x] = cluster_id[cluster_id[x]];
            x = cluster_id[x];
        }
        return x;
    };

    for (usize i = 0; i < n; ++i) {
        for (usize j = i + 1; j < n; ++j) {
            const R scale = linalg_detail::linalg_max(R(1), linalg_detail::linalg_max(keel::abs(T[i + i * n]),
                                                                                      keel::abs(T[j + j * n])));
            if (keel::abs(T[i + i * n] - T[j + j * n]) <= kDelta * scale) {
                const usize ri = find_root(i), rj = find_root(j);
                if (ri != rj) cluster_id[rj] = ri;
            }
        }
    }

    Array<usize> root_to_blk(n, n, scratch.allocator());
    Array<usize> blk_sizes(scratch.allocator());
    usize num_blocks = 0;
    for (usize i = 0; i < n; ++i) {
        const usize r = find_root(i);
        if (root_to_blk[r] == n) {
            root_to_blk[r] = num_blocks++;
            blk_sizes.push_back(0);
        }
        cluster_id[i] = root_to_blk[r];
        ++blk_sizes[cluster_id[i]];
    }

    if (num_blocks > 1) {
        Array<u8> sel(n, u8{0}, scratch.allocator());
        Array<usize> cur_cid(n, usize{0}, scratch.allocator());
        for (usize i = 0; i < n; ++i) cur_cid[i] = cluster_id[i];
        for (isize c = as<isize>(num_blocks) - 1; c >= 0; --c) {
            const usize uc = as<usize>(c);
            for (usize i = 0; i < n; ++i) sel[i] = (cur_cid[i] == uc) ? u8{1} : u8{0};
            detail::ordschur_complex(U.data(), T.data(), n, sel.data(), scratch.allocator());
            for (usize i = 0; i < n; ++i) {
                for (isize j = as<isize>(n) - 2; j >= as<isize>(i); --j) {
                    const usize uj = as<usize>(j);
                    if (sel[uj + 1] != 0 && sel[uj] == 0) {
                        keel::swap(sel[uj], sel[uj + 1]);
                        keel::swap(cur_cid[uj], cur_cid[uj + 1]);
                    }
                }
            }
        }
    }

    Array<usize> blk_off(num_blocks + 1, usize{0}, scratch.allocator());
    for (usize b = 0; b < num_blocks; ++b) blk_off[b + 1] = blk_off[b] + blk_sizes[b];

    Array<C> F(n * n, zero_val<C>(), scratch.allocator());
    for (usize b = 0; b < num_blocks; ++b) {
        const usize s0 = blk_off[b], mb = blk_sizes[b];
        if (mb == 1) {
            F[s0 + s0 * n] = f(T[s0 + s0 * n]);
        } else {
            Array<C> T_blk(mb * mb, zero_val<C>(), scratch.allocator());
            Array<C> F_blk(mb * mb, zero_val<C>(), scratch.allocator());
            for (usize j = 0; j < mb; ++j) {
                for (usize i = 0; i <= j; ++i) T_blk[i + j * mb] = T[(s0 + i) + (s0 + j) * n];
            }
            eval_confluent_block_c(T_blk.data(), mb, f, F_blk.data(), scratch.allocator());
            for (usize j = 0; j < mb; ++j) {
                for (usize i = 0; i <= j; ++i) F[(s0 + i) + (s0 + j) * n] = F_blk[i + j * mb];
            }
        }
    }

    for (usize b = 1; b < num_blocks; ++b) {
        const usize sb = blk_off[b], nb = blk_sizes[b];
        for (isize a = as<isize>(b) - 1; a >= 0; --a) {
            const usize ua = as<usize>(a), sa = blk_off[ua], na = blk_sizes[ua];
            for (usize j = 0; j < nb; ++j) {
                for (isize i = as<isize>(na) - 1; i >= 0; --i) {
                    const usize ui = as<usize>(i), gi = sa + ui, gj = sb + j;
                    C rhs = zero_val<C>();
                    for (usize k = ui; k < na; ++k) rhs += F[gi + (sa + k) * n] * T[(sa + k) + gj * n];
                    for (usize k = 0; k <= j; ++k) rhs -= T[gi + (sb + k) * n] * F[(sb + k) + gj * n];
                    for (usize k = sa + na; k < sb; ++k) rhs += F[gi + k * n] * T[k + gj * n] - T[gi + k * n] * F[k + gj * n];
                    for (usize k = ui + 1; k < na; ++k) rhs -= T[gi + (sa + k) * n] * F[(sa + k) + gj * n];
                    for (usize k = 0; k < j; ++k) rhs += F[gi + (sb + k) * n] * T[(sb + k) + gj * n];
                    const C denom = T[gi + gi * n] - T[gj + gj * n];
                    F[gi + gj * n] = rhs / denom;
                }
            }
        }
    }

    schur_reconstruct_c(U.data(), F.data(), n, X, scratch.allocator());
    return true;
}

template <typename R>
bool sqrtm_real_impl(const R* A, usize n, R* X, Allocator* alloc) noexcept {
    using C = Complex<R>;
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);
    Array<C> Ac(n * n, zero_val<C>(), scratch.allocator());
    Array<C> Xc(n * n, zero_val<C>(), scratch.allocator());
    for (usize i = 0; i < n * n; ++i) Ac[i] = C(A[i], R(0));
    if (!sqrtm_complex_impl(Ac.data(), n, Xc.data(), scratch.allocator())) return false;

    R re_nrm = R(0), im_nrm = R(0);
    for (usize i = 0; i < n * n; ++i) {
        re_nrm = linalg_detail::linalg_max(re_nrm, keel::abs(Xc[i].real()));
        im_nrm = linalg_detail::linalg_max(im_nrm, keel::abs(Xc[i].imag()));
        X[i] = Xc[i].real();
    }
    return im_nrm <= R(128) * Limits<R>::kEpsilon * as<R>(n) * linalg_detail::linalg_max(R(1), re_nrm);
}

template <typename R>
bool logm_real_impl(const R* A, usize n, R* X, Allocator* alloc) noexcept {
    using C = Complex<R>;
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);
    Array<C> Ac(n * n, zero_val<C>(), scratch.allocator());
    Array<C> Xc(n * n, zero_val<C>(), scratch.allocator());
    for (usize i = 0; i < n * n; ++i) Ac[i] = C(A[i], R(0));
    if (!logm_complex_impl(Ac.data(), n, Xc.data(), scratch.allocator())) return false;

    R re_nrm = R(0), im_nrm = R(0);
    for (usize i = 0; i < n * n; ++i) {
        re_nrm = linalg_detail::linalg_max(re_nrm, keel::abs(Xc[i].real()));
        im_nrm = linalg_detail::linalg_max(im_nrm, keel::abs(Xc[i].imag()));
        X[i] = Xc[i].real();
    }
    return im_nrm <= R(128) * Limits<R>::kEpsilon * as<R>(n) * linalg_detail::linalg_max(R(1), re_nrm);
}

template <typename R>
bool funm_real_impl(const R* A, usize n, FunctionRef<Complex<R>(Complex<R>)> f, R* X, Allocator* alloc) noexcept {
    using C = Complex<R>;
    if (n == 0) return true;
    ArenaTemp scratch = get_scratch(alloc);
    Array<C> Ac(n * n, zero_val<C>(), scratch.allocator());
    Array<C> Xc(n * n, zero_val<C>(), scratch.allocator());
    for (usize i = 0; i < n * n; ++i) Ac[i] = C(A[i], R(0));
    if (!funm_complex_impl(Ac.data(), n, f, Xc.data(), scratch.allocator())) return false;

    R re_nrm = R(0), im_nrm = R(0);
    for (usize i = 0; i < n * n; ++i) {
        re_nrm = linalg_detail::linalg_max(re_nrm, keel::abs(Xc[i].real()));
        im_nrm = linalg_detail::linalg_max(im_nrm, keel::abs(Xc[i].imag()));
        X[i] = Xc[i].real();
    }
    return im_nrm <= R(128) * Limits<R>::kEpsilon * as<R>(n) * linalg_detail::linalg_max(R(1), re_nrm);
}

// Native Real Bartels-Stewart (*trsyl) via real Schur form (avoids 4x complex overhead)
template <typename R>
bool sylvester_real_impl(const R* A, usize m, const R* B, usize n, const R* C_mat, R* X, Allocator* alloc) noexcept {
    if (m == 0 || n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    Array<R> Ua(m * m, R(0), scratch.allocator()), Ta(m * m, R(0), scratch.allocator());
    Array<R> Ub(n * n, R(0), scratch.allocator()), Tb(n * n, R(0), scratch.allocator());
    copy_rect(m, m, A, m, Ta.data(), m);
    copy_rect(n, n, B, n, Tb.data(), n);
    if (!lapack::schur_real(
            EigJob::Vec, m, Ta.data(), m, Ua.data(), m, static_cast<Complex<R>*>(nullptr), scratch.allocator()
        )) {
        return false;
    }
    if (!lapack::schur_real(
            EigJob::Vec, n, Tb.data(), n, Ub.data(), n, static_cast<Complex<R>*>(nullptr), scratch.allocator()
        )) {
        return false;
    }

    R norm_a = mat_1norm(Ta.data(), m), norm_b = mat_1norm(Tb.data(), n);
    const R smin = R(16) * Limits<R>::kEpsilon * linalg_detail::linalg_max(R(1), linalg_detail::linalg_max(norm_a, norm_b));

    Array<R> UaT_C(m * n, R(0), scratch.allocator());
    Array<R> Y(m * n, R(0), scratch.allocator());
    gemm(MatrixTranspose::Trans, MatrixTranspose::NoTrans, m, n, m, R(1), Ua.data(), m, C_mat, m, R(0), UaT_C.data(), m);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, n, R(1), UaT_C.data(), m, Ub.data(), n, R(0), Y.data(), m);

    // Solve Ta * Y + Y * Tb = Y blockwise (1x1 and 2x2 Schur blocks inside L1/L2 GEMM tiles)
    constexpr usize kSylBlk = 64;
    if (m <= kSylBlk && n <= kSylBlk) {
        usize jb = 0;
        while (jb < n) {
            const usize nb = (jb + 1 < n && Tb[(jb + 1) + jb * n] != R(0)) ? 2 : 1;
            isize ia_end = as<isize>(m);
            while (ia_end > 0) {
                const usize ihi = as<usize>(ia_end) - 1;
                const usize na = (ihi >= 1 && Ta[ihi + (ihi - 1) * m] != R(0)) ? 2 : 1;
                const usize ia = ihi + 1 - na;

                R rhs[4]{};
                for (usize c = 0; c < nb; ++c) {
                    for (usize r = 0; r < na; ++r) {
                        R val = Y[(ia + r) + (jb + c) * m];
                        for (usize k = ia + na; k < m; ++k) val -= Ta[(ia + r) + k * m] * Y[k + (jb + c) * m];
                        for (usize k = 0; k < jb; ++k) val -= Y[(ia + r) + k * m] * Tb[k + (jb + c) * n];
                        rhs[r + c * na] = val;
                    }
                }
                if (na == 1 && nb == 1) {
                    const R denom = Ta[ia + ia * m] + Tb[jb + jb * n];
                    if (keel::abs(denom) <= smin) return false;
                    Y[ia + jb * m] = rhs[0] / denom;
                } else {
                    R xblk[4]{}, scl = R(1);
                    lasy2_impl(false, false, 1, na, nb, Ta.data() + ia + ia * m, m, Tb.data() + jb + jb * n, n, rhs,
                               na, scl, xblk, na);
                    for (usize c = 0; c < nb; ++c) {
                        for (usize r = 0; r < na; ++r) Y[(ia + r) + (jb + c) * m] = xblk[r + c * na] / scl;
                    }
                }
                ia_end -= as<isize>(na);
            }
            jb += nb;
        }
    } else {
        Array<usize> ia_bounds(scratch.allocator());
        ia_bounds.push_back(0);
        while (ia_bounds[ia_bounds.size() - 1] < m) {
            usize next = ia_bounds[ia_bounds.size() - 1] + kSylBlk;
            if (next >= m) {
                ia_bounds.push_back(m);
            } else {
                if (Ta[next + (next - 1) * m] != R(0)) ++next;
                ia_bounds.push_back(next);
            }
        }
        Array<usize> jb_bounds(scratch.allocator());
        jb_bounds.push_back(0);
        while (jb_bounds[jb_bounds.size() - 1] < n) {
            usize next = jb_bounds[jb_bounds.size() - 1] + kSylBlk;
            if (next >= n) {
                jb_bounds.push_back(n);
            } else {
                if (Tb[next + (next - 1) * n] != R(0)) ++next;
                jb_bounds.push_back(next);
            }
        }

        const usize nb_cnt = jb_bounds.size() - 1;
        const usize mb_cnt = ia_bounds.size() - 1;
        for (usize q = 0; q < nb_cnt; ++q) {
            const usize j0 = jb_bounds[q], j1 = jb_bounds[q + 1], jb_sz = j1 - j0;
            if (j0 > 0) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, jb_sz, j0, R(-1), Y.data(), m,
                     Tb.data() + j0 * n, n, R(1), Y.data() + j0 * m, m);
            }
            for (usize p = mb_cnt; p > 0; --p) {
                const usize i0 = ia_bounds[p - 1], i1 = ia_bounds[p], ib_sz = i1 - i0;
                if (i1 < m) {
                    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ib_sz, jb_sz, m - i1, R(-1),
                         Ta.data() + i0 + i1 * m, m, Y.data() + i1 + j0 * m, m, R(1), Y.data() + i0 + j0 * m, m);
                }
                usize jb = j0;
                while (jb < j1) {
                    const usize nb = (jb + 1 < j1 && Tb[(jb + 1) + jb * n] != R(0)) ? 2 : 1;
                    isize ia_end = as<isize>(i1);
                    while (ia_end > as<isize>(i0)) {
                        const usize ihi = as<usize>(ia_end) - 1;
                        const usize na = (ihi >= i0 + 1 && Ta[ihi + (ihi - 1) * m] != R(0)) ? 2 : 1;
                        const usize ia = ihi + 1 - na;

                        R rhs[4]{};
                        for (usize c = 0; c < nb; ++c) {
                            for (usize r = 0; r < na; ++r) {
                                R val = Y[(ia + r) + (jb + c) * m];
                                for (usize k = ia + na; k < i1; ++k) val -= Ta[(ia + r) + k * m] * Y[k + (jb + c) * m];
                                for (usize k = j0; k < jb; ++k) val -= Y[(ia + r) + k * m] * Tb[k + (jb + c) * n];
                                rhs[r + c * na] = val;
                            }
                        }
                        if (na == 1 && nb == 1) {
                            const R denom = Ta[ia + ia * m] + Tb[jb + jb * n];
                            if (keel::abs(denom) <= smin) return false;
                            Y[ia + jb * m] = rhs[0] / denom;
                        } else {
                            R xblk[4]{}, scl = R(1);
                            lasy2_impl(false, false, 1, na, nb, Ta.data() + ia + ia * m, m, Tb.data() + jb + jb * n, n,
                                       rhs, na, scl, xblk, na);
                            for (usize c = 0; c < nb; ++c) {
                                for (usize r = 0; r < na; ++r) Y[(ia + r) + (jb + c) * m] = xblk[r + c * na] / scl;
                            }
                        }
                        ia_end -= as<isize>(na);
                    }
                    jb += nb;
                }
            }
        }
    }

    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, R(1), Ua.data(), m, Y.data(), m, R(0), UaT_C.data(), m);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::Trans, m, n, n, R(1), UaT_C.data(), m, Ub.data(), n, R(0), X, m);
    return true;
}

template <typename C>
bool sylvester_complex_impl(const C* A, usize m, const C* B, usize n, const C* C_mat, C* X,
                            Allocator* alloc) noexcept {
    using R = RealOf<C>;
    if (m == 0 || n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    Array<C> Ua(m * m, zero_val<C>(), scratch.allocator()), Ta(m * m, zero_val<C>(), scratch.allocator());
    Array<C> Ub(n * n, zero_val<C>(), scratch.allocator()), Tb(n * n, zero_val<C>(), scratch.allocator());

    copy_rect(m, m, A, m, Ta.data(), m);
    copy_rect(n, n, B, n, Tb.data(), n);
    if (!lapack::schur_complex(EigJob::Vec, m, Ta.data(), m, Ua.data(), m, static_cast<C*>(nullptr), scratch.allocator())) {
        return false;
    }
    if (!lapack::schur_complex(EigJob::Vec, n, Tb.data(), n, Ub.data(), n, static_cast<C*>(nullptr), scratch.allocator())) {
        return false;
    }

    R scale = R(1);
    for (usize i = 0; i < m; ++i) scale = linalg_detail::linalg_max(scale, keel::abs(Ta[i + i * m]));
    for (usize j = 0; j < n; ++j) scale = linalg_detail::linalg_max(scale, keel::abs(Tb[j + j * n]));
    const R sing_tol = R(32) * Limits<R>::kEpsilon * scale;

    Array<C> UaH_C(m * n, zero_val<C>(), scratch.allocator());
    Array<C> Y(m * n, zero_val<C>(), scratch.allocator());
    gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans, m, n, m, one_val<C>(), Ua.data(), m, C_mat, m,
         zero_val<C>(), UaH_C.data(), m);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, n, one_val<C>(), UaH_C.data(), m, Ub.data(), n,
         zero_val<C>(), Y.data(), m);

    constexpr usize kSylBlk = 64;
    for (usize j0 = 0; j0 < n; j0 += kSylBlk) {
        const usize j1 = linalg_detail::linalg_min(n, j0 + kSylBlk);
        const usize jb_sz = j1 - j0;
        if (j0 > 0) {
            gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, jb_sz, j0, -one_val<C>(), Y.data(), m,
                 Tb.data() + j0 * n, n, one_val<C>(), Y.data() + j0 * m, m);
        }
        for (usize i1 = m; i1 > 0;) {
            const usize i0 = (i1 > kSylBlk) ? (i1 - kSylBlk) : 0;
            const usize ib_sz = i1 - i0;
            if (i1 < m) {
                gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, ib_sz, jb_sz, m - i1, -one_val<C>(),
                     Ta.data() + i0 + i1 * m, m, Y.data() + i1 + j0 * m, m, one_val<C>(), Y.data() + i0 + j0 * m, m);
            }
            for (usize j = j0; j < j1; ++j) {
                for (isize i = as<isize>(i1) - 1; i >= as<isize>(i0); --i) {
                    const usize ui = as<usize>(i);
                    C s = Y[ui + j * m];
                    for (usize k = ui + 1; k < i1; ++k) s -= Ta[ui + k * m] * Y[k + j * m];
                    for (usize k = j0; k < j; ++k) s -= Y[ui + k * m] * Tb[k + j * n];
                    const C denom = Ta[ui + ui * m] + Tb[j + j * n];
                    if (keel::abs(denom) <= sing_tol) return false;
                    Y[ui + j * m] = s / denom;
                }
            }
            i1 = i0;
        }
    }

    Array<C> Ua_Y(m * n, zero_val<C>(), scratch.allocator());
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans, m, n, m, one_val<C>(), Ua.data(), m, Y.data(), m,
         zero_val<C>(), Ua_Y.data(), m);
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::ConjTrans, m, n, n, one_val<C>(), Ua_Y.data(), m, Ub.data(), n,
         zero_val<C>(), X, m);
    return true;
}

template <typename T>
bool expmv_impl(RealOf<T> t, const T* A, usize n, const T* v, T* out, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return true;
    if (!keel::is_finite(t)) return false;

    if (t == R(0)) {
        keel::mem_copy(out, v, n * sizeof(T));
        return true;
    }

    const R a_norm = mat_1norm(A, n);
    if (!keel::is_finite(a_norm)) return false;

    const R beta0 = nrm2(n, v);
    if (!keel::is_finite(beta0)) return false;
    if (beta0 == R(0)) {
        for (usize i = 0; i < n; ++i) out[i] = zero_val<T>();
        return true;
    }

    const R ta_norm = keel::abs(t) * a_norm;
    const usize m = linalg_detail::linalg_min(usize{30}, n);
    const usize num_steps = (m == n || ta_norm <= R(2)) ? usize{1} : as<usize>(keel::ceil(ta_norm / R(2)));
    const R dt = t / as<R>(num_steps);
    const R stop_h = R(16) * Limits<R>::kEpsilon * linalg_detail::linalg_max(R(1), a_norm);

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> cur(n, zero_val<T>(), scratch.allocator());
    keel::mem_copy(cur.data(), v, n * sizeof(T));

    Array<T> V(n * (m + 1), zero_val<T>(), scratch.allocator());
    Array<T> H(m * m, zero_val<T>(), scratch.allocator());
    Array<T> work(n, zero_val<T>(), scratch.allocator());
    Array<T> Hsq(m * m, zero_val<T>(), scratch.allocator());
    Array<T> F(m * m, zero_val<T>(), scratch.allocator());

    for (usize step = 0; step < num_steps; ++step) {
        const R beta = nrm2(n, cur.data());
        if (beta == R(0)) {
            for (usize i = 0; i < n; ++i) out[i] = zero_val<T>();
            return true;
        }
        if (!keel::is_finite(beta)) return false;

        for (usize i = 0; i < m * m; ++i) H[i] = zero_val<T>();
        for (usize i = 0; i < n; ++i) V[i] = cur[i] / beta;

        usize m_eff = m;
        for (usize j = 0; j < m; ++j) {
            gemv(MatrixTranspose::NoTrans, n, n, one_val<T>(), A, n, V.data() + j * n, 1, zero_val<T>(), work.data(), 1);
            for (usize pass = 0; pass < 2; ++pass) {
                for (usize i = 0; i <= j; ++i) {
                    const T hij = eig_detail::dot_contig(n, V.data() + i * n, work.data(), true);
                    H[i + j * m] += hij;
                    axpy(n, -hij, V.data() + i * n, work.data());
                }
            }
            const R hjp1 = nrm2(n, work.data());
            if (hjp1 <= stop_h) {
                m_eff = j + 1;
                break;
            }
            if (j + 1 < m) H[(j + 1) + j * m] = T(hjp1);
            const R inv_h = R(1) / hjp1;
            for (usize k = 0; k < n; ++k) V[k + (j + 1) * n] = work[k] * inv_h;
        }

        for (usize j = 0; j < m_eff; ++j) {
            for (usize i = 0; i < m_eff; ++i) Hsq[i + j * m_eff] = dt * H[i + j * m];
        }
        if (!expm_impl(Hsq.data(), m_eff, F.data(), scratch.allocator())) return false;
        gemv(MatrixTranspose::NoTrans, n, m_eff, T(beta), V.data(), n, F.data(), 1, zero_val<T>(), cur.data(), 1);
    }

    keel::mem_copy(out, cur.data(), n * sizeof(T));
    return true;
}

} // namespace

namespace detail {

template <LinalgScalar T>
bool expm(const T* a, usize n, T* x, Allocator* alloc) {
    return expm_impl(a, n, x, alloc);
}

template <LinalgScalar T>
bool sqrtm(const T* a, usize n, T* x, Allocator* alloc) {
    if constexpr (kIsComplex<T>) {
        return sqrtm_complex_impl(a, n, x, alloc);
    } else {
        return sqrtm_real_impl(a, n, x, alloc);
    }
}

template <LinalgScalar T>
bool logm(const T* a, usize n, T* x, Allocator* alloc) {
    if constexpr (kIsComplex<T>) {
        return logm_complex_impl(a, n, x, alloc);
    } else {
        return logm_real_impl(a, n, x, alloc);
    }
}

template <LinalgScalar T>
bool funm(const T* a, usize n, FunctionRef<ComplexOf<T>(ComplexOf<T>)> f, T* x, Allocator* alloc) {
    if constexpr (kIsComplex<T>) {
        return funm_complex_impl(a, n, f, x, alloc);
    } else {
        return funm_real_impl(a, n, f, x, alloc);
    }
}

template <LinalgScalar T>
bool sylvester(const T* a, usize m, const T* b, usize n, const T* c_mat, T* x, Allocator* alloc) {
    if constexpr (kIsComplex<T>) {
        return sylvester_complex_impl(a, m, b, n, c_mat, x, alloc);
    } else {
        return sylvester_real_impl(a, m, b, n, c_mat, x, alloc);
    }
}

template <LinalgScalar T>
bool expmv(RealOf<T> t, const T* a, usize n, const T* v, T* out, Allocator* alloc) {
    return expmv_impl(t, a, n, v, out, alloc);
}

template bool expm<f32>(const f32*, usize, f32*, Allocator*);
template bool expm<f64>(const f64*, usize, f64*, Allocator*);
template bool expm<c32>(const c32*, usize, c32*, Allocator*);
template bool expm<c64>(const c64*, usize, c64*, Allocator*);

template bool sqrtm<f32>(const f32*, usize, f32*, Allocator*);
template bool sqrtm<f64>(const f64*, usize, f64*, Allocator*);
template bool sqrtm<c32>(const c32*, usize, c32*, Allocator*);
template bool sqrtm<c64>(const c64*, usize, c64*, Allocator*);

template bool logm<f32>(const f32*, usize, f32*, Allocator*);
template bool logm<f64>(const f64*, usize, f64*, Allocator*);
template bool logm<c32>(const c32*, usize, c32*, Allocator*);
template bool logm<c64>(const c64*, usize, c64*, Allocator*);

template bool funm<f32>(const f32*, usize, FunctionRef<c32(c32)>, f32*, Allocator*);
template bool funm<f64>(const f64*, usize, FunctionRef<c64(c64)>, f64*, Allocator*);
template bool funm<c32>(const c32*, usize, FunctionRef<c32(c32)>, c32*, Allocator*);
template bool funm<c64>(const c64*, usize, FunctionRef<c64(c64)>, c64*, Allocator*);

template bool sylvester<f32>(const f32*, usize, const f32*, usize, const f32*, f32*, Allocator*);
template bool sylvester<f64>(const f64*, usize, const f64*, usize, const f64*, f64*, Allocator*);
template bool sylvester<c32>(const c32*, usize, const c32*, usize, const c32*, c32*, Allocator*);
template bool sylvester<c64>(const c64*, usize, const c64*, usize, const c64*, c64*, Allocator*);

template bool expmv<f32>(f32, const f32*, usize, const f32*, f32*, Allocator*);
template bool expmv<f64>(f64, const f64*, usize, const f64*, f64*, Allocator*);
template bool expmv<c32>(f32, const c32*, usize, const c32*, c32*, Allocator*);
template bool expmv<c64>(f64, const c64*, usize, const c64*, c64*, Allocator*);

} // namespace detail

bool is_symmetric_approx(MatRef<f64> a, f64 tol) noexcept {
    const usize m = a.rows(), n = a.cols();
    if (m != n) return false;
    if (n == 0u) return true;
    const f64* ad = a.data();
    f64 a_max = 1.0;
    for (usize idx = 0u; idx < n * n; ++idx) {
        const f64 v = keel::abs(ad[idx]);
        if (v > a_max) a_max = v;
    }
    const f64 thresh = tol * a_max;
    for (usize i = 0u; i < n; ++i) {
        for (usize j = i + 1u; j < n; ++j) {
            if (keel::abs(ad[i + j * n] - ad[j + i * n]) > thresh) return false;
        }
    }
    return true;
}

bool is_hermitian_approx(MatRef<c64> a, f64 tol) noexcept {
    const usize m = a.rows(), n = a.cols();
    if (m != n) return false;
    if (n == 0u) return true;
    const c64* ad = a.data();
    f64 a_max = 1.0;
    for (usize idx = 0u; idx < n * n; ++idx) {
        const f64 v = keel::abs(ad[idx]);
        if (v > a_max) a_max = v;
    }
    const f64 thresh = tol * a_max;
    for (usize i = 0u; i < n; ++i) {
        if (keel::abs(ad[i + i * n].imag()) > thresh) return false;
        for (usize j = i + 1u; j < n; ++j) {
            if (keel::abs(ad[i + j * n] - keel::conj(ad[j + i * n])) > thresh) return false;
        }
    }
    return true;
}

bool clean_real_spectrum(MutMatRef<c64> v, MutMatRef<c64> d, f64 imag_tol, bool allow_non_finite) noexcept {
    const usize n = v.rows();
    if (v.cols() != n || d.rows() != n || d.cols() != n) return false;
    c64* vd = v.data();
    c64* dd = d.data();
    bool real_spectrum = true;
    for (usize k = 0u; k < n; ++k) {
        const c64 dkk = dd[k + k * n];
        const bool is_real_eig =
            (allow_non_finite && !keel::is_finite(dkk.real())) ||
            (keel::abs(dkk.imag()) <= imag_tol * (allow_non_finite ? linalg_detail::linalg_max(1.0, keel::abs(dkk.real())) : 1.0));
        if (is_real_eig) {
            dd[k + k * n] = c64(dkk.real(), 0.0);
            usize i_max = 0u;
            f64 max_abs = 0.0;
            for (usize i = 0u; i < n; ++i) {
                const f64 av = keel::abs(vd[i + k * n]);
                if (av > max_abs) {
                    max_abs = av;
                    i_max = i;
                }
            }
            if (max_abs > 0.0) {
                const c64 phase = keel::conj(vd[i_max + k * n]) / max_abs;
                f64 col_imax = 0.0;
                for (usize i = 0u; i < n; ++i) {
                    const c64 rotated = vd[i + k * n] * phase;
                    vd[i + k * n] = rotated;
                    col_imax = linalg_detail::linalg_max(col_imax, keel::abs(rotated.imag()));
                }
                if (col_imax <= 1e3 * imag_tol) {
                    f64 r_norm_sq = 0.0;
                    for (usize i = 0u; i < n; ++i) {
                        const f64 re = vd[i + k * n].real();
                        vd[i + k * n] = c64(re, 0.0);
                        r_norm_sq += re * re;
                    }
                    const f64 r_norm = keel::sqrt(r_norm_sq);
                    if (r_norm > 0.0) {
                        for (usize i = 0u; i < n; ++i) {
                            vd[i + k * n] = c64(vd[i + k * n].real() / r_norm, 0.0);
                        }
                    }
                }
            }
        } else {
            real_spectrum = false;
        }
    }
    f64 v_imax = 0.0;
    for (usize i = 0u; i < n * n; ++i) {
        v_imax = linalg_detail::linalg_max(v_imax, keel::abs(vd[i].imag()));
    }
    return real_spectrum && v_imax <= 1e3 * imag_tol;
}

bool schur_quasi_tri_eigvals(MatRef<f64> t, MutArrayRef<c64> evals, f64 sub_tol) noexcept {
    const usize n = t.rows();
    if (t.cols() != n || evals.size() < n) return false;
    const f64* td = t.data();
    bool any_complex = false;
    usize i = 0u;
    while (i < n) {
        const f64 sub = (i + 1u < n) ? td[(i + 1u) + i * n] : 0.0;
        const f64 thresh = sub_tol * (1.0 + keel::abs(td[i + i * n]));
        if (i + 1u >= n || keel::abs(sub) <= thresh) {
            evals[i] = c64(td[i + i * n], 0.0);
            ++i;
        } else {
            const f64 a = td[i + i * n];
            const f64 b = td[i + (i + 1u) * n];
            const f64 c = sub;
            const f64 d = td[(i + 1u) + (i + 1u) * n];
            const f64 mean = 0.5 * (a + d);
            const f64 disc = (a - d) * (a - d) + 4.0 * b * c;
            if (disc >= 0.0) {
                const f64 hs = 0.5 * keel::sqrt(disc);
                evals[i] = c64(mean + hs, 0.0);
                evals[i + 1u] = c64(mean - hs, 0.0);
            } else {
                const f64 hi = 0.5 * keel::sqrt(-disc);
                evals[i] = c64(mean, hi);
                evals[i + 1u] = c64(mean, -hi);
                any_complex = true;
            }
            i += 2u;
        }
    }
    return any_complex;
}

namespace {

using eig_detail::kIsComplex;
using eig_detail::one_val;
using eig_detail::zero_val;

template <typename T>
Error pinv_from_svd_impl(MatRef<T> u, ArrayRef<f64> sigma, MatRef<T> v, f64 cutoff,
                         MutMatRef<T> out, Allocator* alloc) {
    const usize m = u.rows();
    const usize n = v.rows();
    const usize k = linalg_detail::linalg_min(m, n);
    if (u.cols() < k || v.cols() < k || sigma.size() < k || out.rows() != n || out.cols() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m == 0u || n == 0u || k == 0u) {
        keel::fill_n(out.data(), n * m, T{});
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<T> vs(n * k, T{}, scratch.allocator());
    const T* vd = v.data();
    for (usize a = 0u; a < k; ++a) {
        const f64 sig = sigma[a];
        if (sig <= cutoff) continue;
        const f64 sp = 1.0 / sig;
        for (usize i = 0u; i < n; ++i) {
            vs[i + a * n] = vd[i + a * n] * sp;
        }
    }
    const MatrixTranspose u_trans = kIsComplex<T> ? MatrixTranspose::ConjTrans : MatrixTranspose::Trans;
    blas::gemm(MatrixTranspose::NoTrans, u_trans, n, m, k, one_val<T>(), vs.data(), n,
               u.data(), m, zero_val<T>(), out.data(), n);
    return Error::ok();
}

template <typename T>
Error condeig_from_eig_impl(MatRef<T> v, MutArrayRef<f64> s_out, Allocator* alloc) {
    const usize n = v.rows();
    if (v.cols() != n || s_out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0u) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> v_inv(n * n, T{}, scratch.allocator());
    if (!detail::matrix_inv(v.data(), n, v_inv.data(), scratch.allocator())) {
        return Error{ErrorCode::Singular};
    }
    const T* vd = v.data();
    for (usize i = 0u; i < n; ++i) {
        f64 v_norm = 0.0;
        f64 w_norm = 0.0;
        T dot_val{};
        for (usize k = 0u; k < n; ++k) {
            const T vk = vd[k + i * n];
            const T wk = v_inv[i + k * n];
            if constexpr (kIsComplex<T>) {
                v_norm += keel::norm(vk);
                w_norm += keel::norm(wk);
            } else {
                v_norm += vk * vk;
                w_norm += wk * wk;
            }
            dot_val += wk * vk;
        }
        v_norm = keel::sqrt(v_norm);
        w_norm = keel::sqrt(w_norm);
        const f64 abs_dot = keel::abs(dot_val);
        s_out[i] = (abs_dot < 1e-300) ? Limits<f64>::infinity() : (v_norm * w_norm / abs_dot);
    }
    return Error::ok();
}

template <typename T>
Error kron_2d_impl(MatRef<T> a, MatRef<T> b, MutMatRef<T> out) noexcept {
    const usize ra = a.rows(), ca = a.cols();
    const usize rb = b.rows(), cb = b.cols();
    const usize rout = ra * rb, cout = ca * cb;
    if (out.rows() != rout || out.cols() != cout) return Error{ErrorCode::InvalidArgument};
    if (rout == 0u || cout == 0u) return Error::ok();
    const T* av = a.data();
    const T* bv = b.data();
    T* dst = out.data();
    for (usize ja = 0u; ja < ca; ++ja) {
        for (usize ia = 0u; ia < ra; ++ia) {
            const T a_elem = av[ia + ja * ra];
            for (usize jb = 0u; jb < cb; ++jb) {
                const usize col_off = (ja * cb + jb) * rout + ia * rb;
                const T* b_col = bv + jb * rb;
                for (usize ib = 0u; ib < rb; ++ib) {
                    dst[col_off + ib] = a_elem * b_col[ib];
                }
            }
        }
    }
    return Error::ok();
}

template <typename T>
Error lu_unpack_impl(MatRef<T> lu, ArrayRef<i32> piv, MutMatRef<T> l_out, MutMatRef<T> u_out,
                     MutMatRef<f64> p_out, Allocator* alloc) {
    const usize m = lu.rows(), n = lu.cols();
    const usize k = linalg_detail::linalg_min(m, n);
    if (l_out.rows() != m || l_out.cols() != k || u_out.rows() != k || u_out.cols() != n ||
        p_out.rows() != m || p_out.cols() != m || (k > 0u && piv.size() < k)) {
        return Error{ErrorCode::InvalidArgument};
    }
    T* L = l_out.data();
    T* U = u_out.data();
    f64* P = p_out.data();
    const T* LU = lu.data();
    keel::fill_n(L, m * k, T{});
    keel::fill_n(U, k * n, T{});
    keel::fill_n(P, m * m, 0.0);

    for (usize j = 0u; j < k; ++j) {
        L[j + j * m] = one_val<T>();
        for (usize i = j + 1u; i < m; ++i) L[i + j * m] = LU[i + j * m];
    }
    for (usize j = 0u; j < n; ++j) {
        const usize i_max = linalg_detail::linalg_min(j + 1u, k);
        for (usize i = 0u; i < i_max; ++i) U[i + j * k] = LU[i + j * m];
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> perm(m, scratch.allocator());
    for (usize i = 0u; i < m; ++i) perm[i] = i;
    for (usize j = 0u; j < k; ++j) {
        const usize pj = as<usize>(piv[j]);
        if (pj < m) keel::swap(perm[j], perm[pj]);
    }
    for (usize i = 0u; i < m; ++i) P[i + perm[i] * m] = 1.0;
    return Error::ok();
}

} // namespace

Error pinv_from_svd(MatRef<f64> u, ArrayRef<f64> sigma, MatRef<f64> v, f64 cutoff,
                    MutMatRef<f64> out, Allocator* alloc) {
    return pinv_from_svd_impl(u, sigma, v, cutoff, out, alloc);
}

Error pinv_from_svd(MatRef<c64> u, ArrayRef<f64> sigma, MatRef<c64> v, f64 cutoff,
                    MutMatRef<c64> out, Allocator* alloc) {
    return pinv_from_svd_impl(u, sigma, v, cutoff, out, alloc);
}

Error condeig_from_eig(MatRef<f64> v, MutArrayRef<f64> s_out, Allocator* alloc) {
    return condeig_from_eig_impl(v, s_out, alloc);
}

Error condeig_from_eig(MatRef<c64> v, MutArrayRef<f64> s_out, Allocator* alloc) {
    return condeig_from_eig_impl(v, s_out, alloc);
}

Error kron_2d(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out) noexcept {
    return kron_2d_impl(a, b, out);
}

Error kron_2d(MatRef<c64> a, MatRef<c64> b, MutMatRef<c64> out) noexcept {
    return kron_2d_impl(a, b, out);
}

Error lu_unpack(MatRef<f64> lu, ArrayRef<i32> piv, MutMatRef<f64> l_out, MutMatRef<f64> u_out,
                MutMatRef<f64> p_out, Allocator* alloc) {
    return lu_unpack_impl(lu, piv, l_out, u_out, p_out, alloc);
}

Error lu_unpack(MatRef<c64> lu, ArrayRef<i32> piv, MutMatRef<c64> l_out, MutMatRef<c64> u_out,
                MutMatRef<f64> p_out, Allocator* alloc) {
    return lu_unpack_impl(lu, piv, l_out, u_out, p_out, alloc);
}

namespace {

template <typename T>
bool is_banded_impl(MatRef<T> a, i64 lower, i64 upper) noexcept {
    const i64 rows = as<i64>(a.rows());
    const i64 cols = as<i64>(a.cols());
    if (rows == 0 || cols == 0) return true;
    const usize rs = a.rows();
    const T* p = a.data();
    for (i64 j = 0; j < cols; ++j) {
        for (i64 i = 0; i < rows; ++i) {
            if (j - i > upper || i - j > lower) {
                const T v = p[as<usize>(i) + as<usize>(j) * rs];
                if constexpr (kIsComplex<T>) {
                    if (v.real() != 0.0 || v.imag() != 0.0) return false;
                } else {
                    if (v != 0.0) return false;
                }
            }
        }
    }
    return true;
}

template <typename T>
bool is_symmetric_exact_impl(MatRef<T> a, bool skew) noexcept {
    const usize rows = a.rows();
    const usize cols = a.cols();
    if (rows != cols) return false;
    const T* p = a.data();
    for (usize j = 0u; j < cols; ++j) {
        for (usize i = 0u; i <= j; ++i) {
            const T aij = p[i + j * rows];
            const T aji = p[j + i * rows];
            const T want = skew ? -aji : aji;
            if (aij != want) return false;
        }
    }
    return true;
}

template <typename T>
Pair<i64, i64> matrix_bandwidth_impl(MatRef<T> a) noexcept {
    const i64 rows = as<i64>(a.rows());
    const i64 cols = as<i64>(a.cols());
    i64 lower = 0;
    i64 upper = 0;
    if (rows == 0 || cols == 0) return {0, 0};
    const usize rs = a.rows();
    const T* p = a.data();
    for (i64 j = 0; j < cols; ++j) {
        for (i64 i = 0; i < rows; ++i) {
            const T v = p[as<usize>(i) + as<usize>(j) * rs];
            bool zero_entry = false;
            if constexpr (kIsComplex<T>) {
                zero_entry = (v.real() == 0.0 && v.imag() == 0.0);
            } else {
                zero_entry = (v == 0.0);
            }
            if (zero_entry) continue;
            const i64 d = i - j;
            if (d > 0) {
                if (d > lower) lower = d;
            } else {
                if (-d > upper) upper = -d;
            }
        }
    }
    return {lower, upper};
}

template <typename StrideFn>
f64 stride_p_norm(StrideFn&& get_elem, usize n, f64 p) noexcept {
    if (n == 0u) return 0.0;
    if (keel::is_inf(p) && p > 0.0) {
        f64 mx = 0.0;
        for (usize k = 0u; k < n; ++k) {
            const f64 v = get_elem(k);
            if (keel::is_nan(v)) return Limits<f64>::quiet_nan();
            if (v > mx) mx = v;
        }
        return mx;
    }
    if (keel::is_inf(p) && p < 0.0) {
        f64 mn = Limits<f64>::infinity();
        for (usize k = 0u; k < n; ++k) {
            const f64 v = get_elem(k);
            if (keel::is_nan(v)) return Limits<f64>::quiet_nan();
            if (v < mn) mn = v;
        }
        return mn;
    }
    if (p == 2.0) {
        f64 s = 0.0;
        for (usize k = 0u; k < n; ++k) {
            const f64 v = get_elem(k);
            s += v * v;
        }
        return keel::sqrt(s);
    }
    if (p == 1.0) {
        f64 s = 0.0;
        for (usize k = 0u; k < n; ++k) s += get_elem(k);
        return s;
    }
    f64 s = 0.0;
    for (usize k = 0u; k < n; ++k) s += keel::pow(get_elem(k), p);
    return keel::pow(s, 1.0 / p);
}

template <typename T>
f64 matrix_norm_1_impl(MatRef<T> a) noexcept {
    const usize m = a.rows();
    const usize n = a.cols();
    const T* p = a.data();
    f64 mx = 0.0;
    for (usize j = 0u; j < n; ++j) {
        f64 s = 0.0;
        for (usize i = 0u; i < m; ++i) s += keel::abs(p[i + j * m]);
        if (keel::is_nan(s)) return s;
        if (s > mx) mx = s;
    }
    return mx;
}

template <typename T>
f64 matrix_norm_inf_impl(MatRef<T> a) noexcept {
    const usize m = a.rows();
    const usize n = a.cols();
    const T* p = a.data();
    f64 mx = 0.0;
    for (usize i = 0u; i < m; ++i) {
        f64 s = 0.0;
        for (usize j = 0u; j < n; ++j) s += keel::abs(p[i + j * m]);
        if (keel::is_nan(s)) return s;
        if (s > mx) mx = s;
    }
    return mx;
}

template <typename T>
f64 matrix_norm_fro_impl(MatRef<T> a) noexcept {
    const usize total = a.rows() * a.cols();
    const T* p = a.data();
    f64 s = 0.0;
    for (usize i = 0u; i < total; ++i) {
        const f64 av = keel::abs(p[i]);
        s += av * av;
    }
    return keel::sqrt(s);
}

template <typename T>
void vecnorm_2d_impl(MatRef<T> a, f64 p, usize axis, MutArrayRef<f64> out) noexcept {
    const usize rows = a.rows();
    const usize cols = a.cols();
    const T* d = a.data();
    if (axis == 0u) {
        for (usize j = 0u; j < cols; ++j) {
            out[j] = stride_p_norm([&](usize k) { return keel::abs(d[k + j * rows]); }, rows, p);
        }
    } else {
        for (usize i = 0u; i < rows; ++i) {
            out[i] = stride_p_norm([&](usize k) { return keel::abs(d[i + k * rows]); }, cols, p);
        }
    }
}

bool cluster_select(c64 lambda, EigenClusterDomain domain) noexcept {
    switch (domain) {
    case EigenClusterDomain::LeftHalfPlane:    return lambda.real() < 0.0;
    case EigenClusterDomain::RightHalfPlane:   return lambda.real() > 0.0;
    case EigenClusterDomain::UnitDiskInterior: return keel::abs(lambda) < 1.0;
    case EigenClusterDomain::UnitDiskExterior: return keel::abs(lambda) > 1.0;
    }
    return false;
}

template <typename T>
void ldl_lower_to_upper_impl(MatRef<T> l_lower, MutMatRef<T> u_out) noexcept {
    const usize n = l_lower.rows();
    const T* src = l_lower.data();
    T* dst = u_out.data();
    keel::fill_n(dst, n * n, zero_val<T>());
    for (usize j = 0u; j < n; ++j) {
        for (usize i = 0u; i <= j; ++i) {
            dst[i + j * n] = conj_val(src[j + i * n]);
        }
    }
}

template <typename T>
f64 extract_sv_diag_impl(MatRef<T> s_mat, MutArrayRef<f64> sigma_out) noexcept {
    const usize srows = s_mat.rows();
    const usize k = linalg_detail::linalg_min(linalg_detail::linalg_min(srows, s_mat.cols()), sigma_out.size());
    const T* sd = s_mat.data();
    f64 mx = 0.0;
    for (usize i = 0u; i < k; ++i) {
        const f64 v = keel::abs(sd[i + i * srows]);
        sigma_out[i] = v;
        if (v > mx) mx = v;
    }
    return mx;
}

} // namespace

bool is_banded(MatRef<f64> a, i64 lower, i64 upper) noexcept {
    return is_banded_impl(a, lower, upper);
}

bool is_banded(MatRef<c64> a, i64 lower, i64 upper) noexcept {
    return is_banded_impl(a, lower, upper);
}

bool is_symmetric_exact(MatRef<f64> a, bool skew) noexcept {
    return is_symmetric_exact_impl(a, skew);
}

bool is_symmetric_exact(MatRef<c64> a, bool skew) noexcept {
    return is_symmetric_exact_impl(a, skew);
}

bool is_hermitian_exact(MatRef<c64> a, bool skew) noexcept {
    const usize rows = a.rows();
    const usize cols = a.cols();
    if (rows != cols) return false;
    const c64* p = a.data();
    for (usize j = 0u; j < cols; ++j) {
        for (usize i = 0u; i <= j; ++i) {
            const c64 aij = p[i + j * rows];
            const c64 conj_aji = keel::conj(p[j + i * rows]);
            const c64 want = skew ? -conj_aji : conj_aji;
            if (aij != want) return false;
        }
    }
    return true;
}

bool has_real_diagonal(MatRef<c64> a, f64 imag_tol) noexcept {
    const usize k = linalg_detail::linalg_min(a.rows(), a.cols());
    const usize rows = a.rows();
    const c64* p = a.data();
    for (usize j = 0u; j < k; ++j) {
        if (keel::abs(p[j + j * rows].imag()) > imag_tol) return false;
    }
    return true;
}

Pair<i64, i64> matrix_bandwidth(MatRef<f64> a) noexcept {
    return matrix_bandwidth_impl(a);
}

Pair<i64, i64> matrix_bandwidth(MatRef<c64> a) noexcept {
    return matrix_bandwidth_impl(a);
}

f64 vector_p_norm(ArrayRef<f64> x, f64 p) noexcept {
    const f64* d = x.data();
    return stride_p_norm([&](usize k) { return keel::abs(d[k]); }, x.size(), p);
}

f64 vector_p_norm(ArrayRef<c64> x, f64 p) noexcept {
    const c64* d = x.data();
    return stride_p_norm([&](usize k) { return keel::abs(d[k]); }, x.size(), p);
}

f64 matrix_norm_1(MatRef<f64> a) noexcept {
    return matrix_norm_1_impl(a);
}

f64 matrix_norm_1(MatRef<c64> a) noexcept {
    return matrix_norm_1_impl(a);
}

f64 matrix_norm_inf(MatRef<f64> a) noexcept {
    return matrix_norm_inf_impl(a);
}

f64 matrix_norm_inf(MatRef<c64> a) noexcept {
    return matrix_norm_inf_impl(a);
}

f64 matrix_norm_fro(MatRef<f64> a) noexcept {
    return matrix_norm_fro_impl(a);
}

f64 matrix_norm_fro(MatRef<c64> a) noexcept {
    return matrix_norm_fro_impl(a);
}

void vecnorm_2d(MatRef<f64> a, f64 p, usize axis, MutArrayRef<f64> out) noexcept {
    vecnorm_2d_impl(a, p, axis, out);
}

void vecnorm_2d(MatRef<c64> a, f64 p, usize axis, MutArrayRef<f64> out) noexcept {
    vecnorm_2d_impl(a, p, axis, out);
}

bool parse_eigen_cluster_domain(StringRef domain, EigenClusterDomain& out) noexcept {
    if (domain == "lhp") { out = EigenClusterDomain::LeftHalfPlane; return true; }
    if (domain == "rhp") { out = EigenClusterDomain::RightHalfPlane; return true; }
    if (domain == "uip" || domain == "udi") { out = EigenClusterDomain::UnitDiskInterior; return true; }
    if (domain == "uop" || domain == "udo") { out = EigenClusterDomain::UnitDiskExterior; return true; }
    return false;
}

void ordschur_domain_mask(MatRef<c64> t, EigenClusterDomain domain, MutArrayRef<u8> select_out) noexcept {
    const usize n = t.rows();
    const usize k = linalg_detail::linalg_min(linalg_detail::linalg_min(n, t.cols()), select_out.size());
    const c64* td = t.data();
    for (usize i = 0u; i < k; ++i) {
        select_out[i] = cluster_select(td[i + i * n], domain) ? u8{1} : u8{0};
    }
}

void ordqz_domain_mask(MatRef<c64> aa, MatRef<c64> bb, EigenClusterDomain domain, MutArrayRef<u8> select_out) noexcept {
    const usize n = aa.rows();
    const usize k = linalg_detail::linalg_min(linalg_detail::linalg_min(n, bb.rows()), select_out.size());
    const c64* ad = aa.data();
    const c64* bd = bb.data();
    for (usize i = 0u; i < k; ++i) {
        const c64 a = ad[i + i * n];
        const c64 b = bd[i + i * bb.rows()];
        const c64 lambda = (b != c64(0.0, 0.0)) ? (a / b) : c64(1e15, 0.0);
        select_out[i] = cluster_select(lambda, domain) ? u8{1} : u8{0};
    }
}

void ldl_lower_to_upper(MatRef<f64> l_lower, MutMatRef<f64> u_out) noexcept {
    ldl_lower_to_upper_impl(l_lower, u_out);
}

void ldl_lower_to_upper(MatRef<c64> l_lower, MutMatRef<c64> u_out) noexcept {
    ldl_lower_to_upper_impl(l_lower, u_out);
}

f64 extract_sv_diag(MatRef<f64> s_mat, MutArrayRef<f64> sigma_out) noexcept {
    return extract_sv_diag_impl(s_mat, sigma_out);
}

f64 extract_sv_diag(MatRef<c64> s_mat, MutArrayRef<f64> sigma_out) noexcept {
    return extract_sv_diag_impl(s_mat, sigma_out);
}

usize count_sv_above(MatRef<f64> s_mat, f64 cutoff) noexcept {
    const usize srows = s_mat.rows();
    const usize k = linalg_detail::linalg_min(srows, s_mat.cols());
    const f64* sd = s_mat.data();
    usize r = 0u;
    for (usize i = 0u; i < k; ++i) {
        if (sd[i + i * srows] > cutoff) ++r;
    }
    return r;
}

f64 clamped_min_sv(ArrayRef<f64> sigma) noexcept {
    if (sigma.empty()) return 0.0;
    f64 smin = sigma[0];
    for (usize i = 1u; i < sigma.size(); ++i) {
        if (sigma[i] < smin) smin = sigma[i];
    }
    if (smin > 1.0) smin = 1.0;
    if (smin < 0.0) smin = 0.0;
    return smin;
}

} // namespace keel::linalg
