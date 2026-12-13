#include "keel/linalg/decomp_cache.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/linalg/blas3.h"
#include "keel/linalg/lapack_decomp.h"
#include "keel/linalg/lapack_solve.h"

namespace keel::linalg {

namespace {

template <typename T>
[[nodiscard]] inline T elem_conj(T v) noexcept {
    if constexpr (ComplexScalar<T>) {
        return keel::conj(v);
    } else {
        return v;
    }
}

template <typename T>
[[nodiscard]] inline bool elem_is_finite(T v) noexcept {
    if constexpr (ComplexScalar<T>) {
        return keel::is_finite(v.real()) && keel::is_finite(v.imag());
    } else {
        return keel::is_finite(v);
    }
}

template <typename T>
[[nodiscard]] inline Array<T>& mut_data1(DecompFactors& f) noexcept {
    if constexpr (IsSame<T, f64>) return f.data1_r;
    else if constexpr (IsSame<T, c64>) return f.data1_c;
    else if constexpr (IsSame<T, f32>) return f.data1_r32;
    else return f.data1_c32;
}

template <typename T>
[[nodiscard]] inline const Array<T>& const_data1(const DecompFactors& f) noexcept {
    if constexpr (IsSame<T, f64>) return f.data1_r;
    else if constexpr (IsSame<T, c64>) return f.data1_c;
    else if constexpr (IsSame<T, f32>) return f.data1_r32;
    else return f.data1_c32;
}

template <typename T>
[[nodiscard]] inline Array<T>& mut_data2(DecompFactors& f) noexcept {
    if constexpr (IsSame<T, f64>) return f.data2_r;
    else if constexpr (IsSame<T, c64>) return f.data2_c;
    else if constexpr (IsSame<T, f32>) return f.data2_r32;
    else return f.data2_c32;
}

template <typename T>
[[nodiscard]] inline const Array<T>& const_data2(const DecompFactors& f) noexcept {
    if constexpr (IsSame<T, f64>) return f.data2_r;
    else if constexpr (IsSame<T, c64>) return f.data2_c;
    else if constexpr (IsSame<T, f32>) return f.data2_r32;
    else return f.data2_c32;
}

template <typename T>
[[nodiscard]] inline Array<T>& mut_diag(DecompFactors& f) noexcept {
    if constexpr (IsSame<T, f64>) return f.vec_r;
    else if constexpr (IsSame<T, c64>) return f.vec_c;
    else if constexpr (IsSame<T, f32>) return f.vec_r32;
    else return f.vec_c32;
}

template <typename T>
[[nodiscard]] inline const Array<T>& const_diag(const DecompFactors& f) noexcept {
    if constexpr (IsSame<T, f64>) return f.vec_r;
    else if constexpr (IsSame<T, c64>) return f.vec_c;
    else if constexpr (IsSame<T, f32>) return f.vec_r32;
    else return f.vec_c32;
}

template <typename T>
[[nodiscard]] inline Array<RealOf<T>>& mut_real_vec(DecompFactors& f) noexcept {
    if constexpr (IsSame<RealOf<T>, f64>) return f.vec_r;
    else return f.vec_r32;
}

template <typename T>
[[nodiscard]] inline const Array<RealOf<T>>& const_real_vec(const DecompFactors& f) noexcept {
    if constexpr (IsSame<RealOf<T>, f64>) return f.vec_r;
    else return f.vec_r32;
}

template <typename T>
void solve_lu_core(
    const T* lu,
    const usize* perm,
    usize n,
    bool conj_trans,
    const T* b,
    usize nrhs,
    T* x,
    Allocator* scratch_alloc
) {
    using R = RealOf<T>;
    const T one = T(R(1));
    if (!conj_trans) {
        // P * A = L * U  =>  L * U * X = P * B
        for (usize col = 0u; col < nrhs; ++col) {
            const T* bcol = b + col * n;
            T* xcol = x + col * n;
            for (usize i = 0u; i < n; ++i) {
                xcol[i] = bcol[perm[i]];
            }
        }
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans,
                   MatrixDiag::Unit, n, nrhs, one, lu, n, x, n);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                   MatrixDiag::NonUnit, n, nrhs, one, lu, n, x, n);
    } else {
        // A' = U' * L' * P  =>  U' * L' * (P * X) = B
        ArenaTemp scratch = get_scratch(scratch_alloc);
        Array<T> y(n * nrhs, scratch.allocator());
        keel::copy(b, b + n * nrhs, y.begin());
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans,
                   MatrixDiag::NonUnit, n, nrhs, one, lu, n, y.data(), n);
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans,
                   MatrixDiag::Unit, n, nrhs, one, lu, n, y.data(), n);
        for (usize col = 0u; col < nrhs; ++col) {
            const T* ycol = y.data() + col * n;
            T* xcol = x + col * n;
            for (usize i = 0u; i < n; ++i) {
                xcol[perm[i]] = ycol[i];
            }
        }
    }
}

template <typename T>
[[nodiscard]] usize count_rank_qr(const T* r_mat, usize ld, usize k, f64 tol) noexcept {
    usize r = 0u;
    for (usize i = 0u; i < k; ++i) {
        if (as<f64>(keel::abs(r_mat[i + i * ld])) > tol) {
            ++r;
        }
    }
    return r;
}

template <typename R>
[[nodiscard]] usize count_rank_cod(const R* s_vec, usize k, f64 tol) noexcept {
    usize r = 0u;
    for (usize i = 0u; i < k; ++i) {
        if (as<f64>(s_vec[i]) > tol) {
            ++r;
        }
    }
    return r;
}

void reset_decomp_factors(
    DecompFactors& out,
    DecompKind kind,
    usize m,
    usize n,
    bool is_complex,
    bool is_single,
    DecompTriFlag tri_flag
) noexcept {
    out.kind = kind;
    out.rows = m;
    out.cols = n;
    out.is_complex = is_complex;
    out.is_single = is_single;
    out.is_upper = (tri_flag != DecompTriFlag::Lower);
    out.ldl_uses_lu_fallback = false;
    out.has_rcond = false;
    out.has_rank = false;
    out.is_singular = false;
    out.rcond_val = kInf;
    out.rank_tol = 0.0;
    out.num_rank = 0u;

    out.data1_r.clear();
    out.data2_r.clear();
    out.data1_c.clear();
    out.data2_c.clear();
    out.vec_r.clear();
    out.vec_c.clear();
    out.data1_r32.clear();
    out.data2_r32.clear();
    out.data1_c32.clear();
    out.data2_c32.clear();
    out.vec_r32.clear();
    out.vec_c32.clear();
    out.perm1.clear();
    out.perm2.clear();
}

} // namespace

template <LinalgScalar T>
bool factor_permuted_triangular(
    const T* a,
    usize n,
    Array<usize>& row_perm,
    Array<usize>& col_perm,
    Array<T>& t_mat,
    Allocator* scratch_alloc
) {
    row_perm.resize(n);
    col_perm.resize(n);
    t_mat.resize(n * n);
    if (n == 0u) return true;
    if (a == nullptr) return false;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<usize> row_deg(n, usize{0u}, scratch.allocator());
    Array<usize> col_deg(n, usize{0u}, scratch.allocator());
    Array<u8> row_used(n, u8{0u}, scratch.allocator());
    Array<u8> col_used(n, u8{0u}, scratch.allocator());

    for (usize j = 0u; j < n; ++j) {
        for (usize i = 0u; i < n; ++i) {
            if (a[i + j * n] != T{}) {
                ++row_deg[i];
                ++col_deg[j];
            }
        }
    }

    for (usize step = 0u; step < n; ++step) {
        usize chosen_col = n;
        for (usize j = 0u; j < n; ++j) {
            if (col_used[j] == 0u && col_deg[j] <= 1u) {
                chosen_col = j;
                if (col_deg[j] == 1u) break;
            }
        }
        if (chosen_col == n) return false;

        usize chosen_row = n;
        if (col_deg[chosen_col] == 1u) {
            for (usize i = 0u; i < n; ++i) {
                if (row_used[i] == 0u && a[i + chosen_col * n] != T{}) {
                    chosen_row = i;
                    break;
                }
            }
        } else {
            // Column is all-zero among remaining rows: pick the densest remaining row
            // so all of its nonzeros land strictly above the diagonal.
            usize best_deg = 0u;
            bool have_any = false;
            for (usize i = 0u; i < n; ++i) {
                if (row_used[i] == 0u && (!have_any || row_deg[i] > best_deg)) {
                    chosen_row = i;
                    best_deg = row_deg[i];
                    have_any = true;
                }
            }
        }
        if (chosen_row == n) return false;

        row_perm[step] = chosen_row;
        col_perm[step] = chosen_col;
        row_used[chosen_row] = 1u;
        col_used[chosen_col] = 1u;

        for (usize j = 0u; j < n; ++j) {
            if (col_used[j] == 0u && a[chosen_row + j * n] != T{}) {
                if (col_deg[j] > 0u) --col_deg[j];
            }
        }
        for (usize i = 0u; i < n; ++i) {
            if (row_used[i] == 0u && a[i + chosen_col * n] != T{}) {
                if (row_deg[i] > 0u) --row_deg[i];
            }
        }
    }

    // Assemble T = P * A * Q and explicitly verify upper-triangularity.
    for (usize c = 0u; c < n; ++c) {
        const usize orig_c = col_perm[c];
        for (usize r = 0u; r < n; ++r) {
            const T val = a[row_perm[r] + orig_c * n];
            if (r > c && val != T{}) return false;
            t_mat[r + c * n] = val;
        }
    }
    return true;
}

template <LinalgScalar T>
void solve_decomp_factors(
    const DecompFactors& f,
    bool conj_trans,
    const T* b,
    usize nrhs,
    T* x,
    Allocator* scratch_alloc
) {
    using R = RealOf<T>;
    const usize m = f.rows;
    const usize n = f.cols;
    const T one = T(R(1));
    const T zero = T{};

    if (nrhs == 0u || x == nullptr) return;

    switch (f.kind) {
    case DecompKind::LU:
    case DecompKind::Banded:
    case DecompKind::Hessenberg: {
        if (n == 0u || b == nullptr) return;
        const auto& lu = const_data1<T>(f);
        solve_lu_core<T>(lu.data(), f.perm1.data(), n, conj_trans, b, nrhs, x, scratch_alloc);
        return;
    }
    case DecompKind::Chol: {
        // A = R' * R is Hermitian => op(A) = A for both NoTrans and ConjTrans.
        if (n == 0u || b == nullptr) return;
        const auto& r_mat = const_data1<T>(f);
        keel::copy(b, b + n * nrhs, x);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans,
                   MatrixDiag::NonUnit, n, nrhs, one, r_mat.data(), n, x, n);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                   MatrixDiag::NonUnit, n, nrhs, one, r_mat.data(), n, x, n);
        return;
    }
    case DecompKind::LDL: {
        if (n == 0u || b == nullptr) return;
        if (f.ldl_uses_lu_fallback) {
            const auto& lu = const_data1<T>(f);
            solve_lu_core<T>(lu.data(), f.perm1.data(), n, conj_trans, b, nrhs, x, scratch_alloc);
            return;
        }
        // A = L * diag(D) * L' is Hermitian => op(A) = A.
        const auto& l_mat = const_data1<T>(f);
        const auto& d_vec = const_real_vec<T>(f);
        keel::copy(b, b + n * nrhs, x);
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans,
                   MatrixDiag::Unit, n, nrhs, one, l_mat.data(), n, x, n);
        for (usize col = 0u; col < nrhs; ++col) {
            T* xcol = x + col * n;
            for (usize i = 0u; i < n; ++i) {
                xcol[i] = xcol[i] / T(d_vec[i]);
            }
        }
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans,
                   MatrixDiag::Unit, n, nrhs, one, l_mat.data(), n, x, n);
        return;
    }
    case DecompKind::Triangular: {
        if (n == 0u || b == nullptr) return;
        const auto& tri = const_data1<T>(f);
        keel::copy(b, b + n * nrhs, x);
        const MatrixUplo uplo = f.is_upper ? MatrixUplo::Upper : MatrixUplo::Lower;
        const MatrixTranspose tr = conj_trans ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        blas::trsm(MatrixSide::Left, uplo, tr, MatrixDiag::NonUnit, n, nrhs, one, tri.data(), n, x, n);
        return;
    }
    case DecompKind::PermutedTriangular: {
        if (n == 0u || b == nullptr) return;
        const auto& tri = const_data1<T>(f);
        ArenaTemp scratch = get_scratch(scratch_alloc);
        Array<T> y(n * nrhs, scratch.allocator());
        if (!conj_trans) {
            // P * A * Q = T  =>  T * (Q' * X) = P * B
            for (usize col = 0u; col < nrhs; ++col) {
                const T* bcol = b + col * n;
                T* ycol = y.data() + col * n;
                for (usize i = 0u; i < n; ++i) {
                    ycol[i] = bcol[f.perm1[i]];
                }
            }
            blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                       MatrixDiag::NonUnit, n, nrhs, one, tri.data(), n, y.data(), n);
            for (usize col = 0u; col < nrhs; ++col) {
                const T* ycol = y.data() + col * n;
                T* xcol = x + col * n;
                for (usize i = 0u; i < n; ++i) {
                    xcol[f.perm2[i]] = ycol[i];
                }
            }
        } else {
            // A' = Q * T' * P'  =>  T' * (P' * X) = Q' * B
            for (usize col = 0u; col < nrhs; ++col) {
                const T* bcol = b + col * n;
                T* ycol = y.data() + col * n;
                for (usize i = 0u; i < n; ++i) {
                    ycol[i] = bcol[f.perm2[i]];
                }
            }
            blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans,
                       MatrixDiag::NonUnit, n, nrhs, one, tri.data(), n, y.data(), n);
            for (usize col = 0u; col < nrhs; ++col) {
                const T* ycol = y.data() + col * n;
                T* xcol = x + col * n;
                for (usize i = 0u; i < n; ++i) {
                    xcol[f.perm1[i]] = ycol[i];
                }
            }
        }
        return;
    }
    case DecompKind::Diagonal: {
        if (n == 0u || b == nullptr) return;
        const auto& diag = const_diag<T>(f);
        for (usize col = 0u; col < nrhs; ++col) {
            const T* bcol = b + col * n;
            T* xcol = x + col * n;
            for (usize i = 0u; i < n; ++i) {
                const T di = conj_trans ? elem_conj(diag[i]) : diag[i];
                xcol[i] = bcol[i] / di;
            }
        }
        return;
    }
    case DecompKind::QR: {
        // Callers guard transposed QR solves (A * P = Q * R); handles !conj_trans.
        const auto& q_mat = const_data1<T>(f);
        const auto& r_mat = const_data2<T>(f);
        const usize r = f.num_rank;
        keel::fill(x, x + n * nrhs, zero);
        if (r == 0u || m == 0u || b == nullptr) return;
        ArenaTemp scratch = get_scratch(scratch_alloc);
        Array<T> c(m * nrhs, scratch.allocator());
        blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
                   m, nrhs, m, one, q_mat.data(), m, b, m, zero, c.data(), m);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                   MatrixDiag::NonUnit, r, nrhs, one, r_mat.data(), m, c.data(), m);
        for (usize col = 0u; col < nrhs; ++col) {
            const T* ccol = c.data() + col * m;
            T* xcol = x + col * n;
            for (usize i = 0u; i < r; ++i) {
                xcol[f.perm1[i]] = ccol[i];
            }
        }
        return;
    }
    case DecompKind::COD: {
        // A = U * diag(S) * V'
        const auto& u_mat = const_data1<T>(f);
        const auto& v_mat = const_data2<T>(f);
        const auto& s_vec = const_real_vec<T>(f);
        const usize r = f.num_rank;
        const usize out_rows = conj_trans ? m : n;
        keel::fill(x, x + out_rows * nrhs, zero);
        if (r == 0u || b == nullptr) return;
        ArenaTemp scratch = get_scratch(scratch_alloc);
        Array<T> c(r * nrhs, scratch.allocator());
        if (!conj_trans) {
            // X = V(:,0:r-1) * diag(1/S) * U(:,0:r-1)' * B
            blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
                       r, nrhs, m, one, u_mat.data(), m, b, m, zero, c.data(), r);
            for (usize col = 0u; col < nrhs; ++col) {
                T* ccol = c.data() + col * r;
                for (usize i = 0u; i < r; ++i) {
                    ccol[i] = ccol[i] / T(s_vec[i]);
                }
            }
            blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                       n, nrhs, r, one, v_mat.data(), n, c.data(), r, zero, x, n);
        } else {
            // A' = V * diag(S) * U'  =>  X = U(:,0:r-1) * diag(1/S) * V(:,0:r-1)' * B
            blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
                       r, nrhs, n, one, v_mat.data(), n, b, n, zero, c.data(), r);
            for (usize col = 0u; col < nrhs; ++col) {
                T* ccol = c.data() + col * r;
                for (usize i = 0u; i < r; ++i) {
                    ccol[i] = ccol[i] / T(s_vec[i]);
                }
            }
            blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                       m, nrhs, r, one, u_mat.data(), m, c.data(), r, zero, x, m);
        }
        return;
    }
    }
}

template <LinalgScalar T>
f64 factor_rcond(
    const DecompFactors& f,
    f64 anorm,
    bool has_nan,
    Allocator* scratch_alloc
) {
    using R = RealOf<T>;
    const usize n = f.rows;
    if (n == 0u) return kInf;
    if (has_nan) return kNaN;
    if (f.is_singular || anorm == 0.0 || !keel::is_finite(anorm)) return 0.0;

    if (f.kind == DecompKind::Diagonal) {
        const auto& diag = const_diag<T>(f);
        f64 mn = kInf;
        f64 mx = 0.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 a = as<f64>(keel::abs(diag[i]));
            if (keel::is_nan(a)) return kNaN;
            if (a < mn) mn = a;
            if (a > mx) mx = a;
        }
        if (mx == 0.0 || mn == 0.0 || !keel::is_finite(mx)) return 0.0;
        return mn / mx;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);

    // Exact ||A^{-1}||_1 for small matrices (n <= 64), Hager-Higham 1-norm estimator for larger.
    if (n <= 64u) {
        Array<T> i_mat(n * n, T{}, scratch.allocator());
        Array<T> inv(n * n, scratch.allocator());
        for (usize i = 0u; i < n; ++i) {
            i_mat[i + i * n] = T(R(1));
        }
        solve_decomp_factors<T>(f, false, i_mat.data(), n, inv.data(), scratch.allocator());
        bool inv_nan = false;
        const f64 inv_norm = one_norm_mat<T>(inv.data(), n, n, inv_nan);
        if (inv_nan || !keel::is_finite(inv_norm) || inv_norm == 0.0) return 0.0;
        return 1.0 / (anorm * inv_norm);
    }

    // Higham (1988) / LAPACK dlacon-style 1-norm estimator for ||A^{-1}||_1 (O(n^2)).
    Array<T> x(n, scratch.allocator());
    Array<T> v(n, scratch.allocator());
    Array<T> xi(n, scratch.allocator());
    Array<T> z(n, scratch.allocator());
    const f64 inv_n = 1.0 / as<f64>(n);
    for (usize i = 0u; i < n; ++i) {
        x[i] = T(as<R>(inv_n));
    }

    solve_decomp_factors<T>(f, false, x.data(), 1u, v.data(), scratch.allocator());
    f64 est = 0.0;
    for (usize i = 0u; i < n; ++i) {
        if (!elem_is_finite(v[i])) return 0.0;
        est += as<f64>(keel::abs(v[i]));
    }
    if (est == 0.0) return 0.0;

    usize last_j = n;
    for (usize iter = 0u; iter < 5u; ++iter) {
        for (usize i = 0u; i < n; ++i) {
            const f64 av = as<f64>(keel::abs(v[i]));
            xi[i] = (av > 0.0) ? (v[i] / T(as<R>(av))) : T(R(1));
        }
        solve_decomp_factors<T>(f, true, xi.data(), 1u, z.data(), scratch.allocator());
        f64 max_z = -1.0;
        usize max_j = 0u;
        f64 z_dot_x = 0.0;
        for (usize i = 0u; i < n; ++i) {
            if (!elem_is_finite(z[i])) return 0.0;
            const f64 az = as<f64>(keel::abs(z[i]));
            if (az > max_z) {
                max_z = az;
                max_j = i;
            }
            if constexpr (ComplexScalar<T>) {
                z_dot_x += as<f64>(z[i].real()) * as<f64>(x[i].real()) +
                           as<f64>(z[i].imag()) * as<f64>(x[i].imag());
            } else {
                z_dot_x += as<f64>(z[i]) * as<f64>(x[i]);
            }
        }
        if (max_z <= z_dot_x || max_j == last_j) break;
        last_j = max_j;
        keel::fill(x.begin(), x.end(), T{});
        x[max_j] = T(R(1));
        solve_decomp_factors<T>(f, false, x.data(), 1u, v.data(), scratch.allocator());
        f64 new_est = 0.0;
        for (usize i = 0u; i < n; ++i) {
            if (!elem_is_finite(v[i])) return 0.0;
            new_est += as<f64>(keel::abs(v[i]));
        }
        if (new_est <= est) break;
        est = new_est;
    }

    // Final alternating probe (catches pathological upper-triangular matrices).
    const f64 denom = (n > 1u) ? as<f64>(n - 1u) : 1.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 sign = (i % 2u == 0u) ? 1.0 : -1.0;
        x[i] = T(as<R>(sign * (1.0 + as<f64>(i) / denom)));
    }
    solve_decomp_factors<T>(f, false, x.data(), 1u, v.data(), scratch.allocator());
    f64 alt_sum = 0.0;
    for (usize i = 0u; i < n; ++i) {
        if (!elem_is_finite(v[i])) return 0.0;
        alt_sum += as<f64>(keel::abs(v[i]));
    }
    const f64 alt_est = 2.0 * alt_sum / (3.0 * as<f64>(n));
    if (alt_est > est) est = alt_est;

    if (!keel::is_finite(est) || est == 0.0) return 0.0;
    return 1.0 / (anorm * est);
}

Result<f64> factor_rcond(const DecompFactors& f) noexcept {
    if (!f.has_rcond) return Error{ErrorCode::NotSupported};
    return f.rcond_val;
}

Result<usize> factor_rank(const DecompFactors& f) noexcept {
    if (!f.has_rank) return Error{ErrorCode::NotSupported};
    return f.num_rank;
}

Result<usize> factor_rank(const DecompFactors& f, f64 tol) noexcept {
    const usize k = keel::min(f.rows, f.cols);
    if (f.kind == DecompKind::QR) {
        if (k == 0u) return usize{0u};
        if (f.is_complex) {
            if (!f.data2_c.empty()) return count_rank_qr(f.data2_c.data(), f.rows, k, tol);
            if (!f.data2_c32.empty()) return count_rank_qr(f.data2_c32.data(), f.rows, k, tol);
        } else {
            if (!f.data2_r.empty()) return count_rank_qr(f.data2_r.data(), f.rows, k, tol);
            if (!f.data2_r32.empty()) return count_rank_qr(f.data2_r32.data(), f.rows, k, tol);
        }
        return Error{ErrorCode::InvalidData};
    }
    if (f.kind == DecompKind::COD) {
        if (k == 0u) return usize{0u};
        if (!f.vec_r.empty()) return count_rank_cod(f.vec_r.data(), k, tol);
        if (!f.vec_r32.empty()) return count_rank_cod(f.vec_r32.data(), k, tol);
        return Error{ErrorCode::InvalidData};
    }
    return Error{ErrorCode::NotSupported};
}

template <LinalgScalar T>
DecompStatus build_decomp_factors(
    const T* a,
    usize m,
    usize n,
    bool is_single,
    DecompKind kind,
    DecompTriFlag tri_flag,
    bool has_user_rank_tol,
    f64 user_rank_tol,
    DecompFactors& out,
    Allocator* scratch_alloc
) {
    using R = RealOf<T>;
    const bool effective_single = is_single || IsSame<R, f32>;
    reset_decomp_factors(out, kind, m, n, ComplexScalar<T>, effective_single, tri_flag);

    if (m > 0u && n > 0u && a == nullptr) {
        if (m != n &&
            (kind == DecompKind::LU || kind == DecompKind::Banded || kind == DecompKind::Hessenberg ||
             kind == DecompKind::Chol || kind == DecompKind::LDL || kind == DecompKind::Triangular ||
             kind == DecompKind::PermutedTriangular || kind == DecompKind::Diagonal)) {
            return DecompStatus::NotSquare;
        }
        return DecompStatus::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    const f64 eps = effective_single ? as<f64>(Limits<f32>::kEpsilon) : Limits<f64>::kEpsilon;

    auto& d1 = mut_data1<T>(out);
    auto& d2 = mut_data2<T>(out);

    auto factor_lu = [&](const T* src) {
        d1.resize(n * n);
        out.perm1.resize(n);
        if (n == 0u) return;
        keel::copy(src, src + n * n, d1.begin());
        Array<i32> piv(n, scratch.allocator());
        MutMatRef<T> d1_mat(d1.as_mut_ref(), n, n);
        bool nonsing = keel::linalg::lu_factor(d1_mat, piv.as_mut_ref()).is_ok();
        if (!nonsing) {
            keel::copy(src, src + n * n, d1.begin());
            nonsing = keel::linalg::lu_factor_general(d1_mat, piv.as_mut_ref()).is_ok();
        }
        for (usize i = 0u; i < n; ++i) {
            out.perm1[i] = i;
        }
        for (usize k = 0u; k < n; ++k) {
            keel::swap(out.perm1[k], out.perm1[as<usize>(piv[k])]);
        }
        out.is_singular = !nonsing;
        for (usize i = 0u; i < n; ++i) {
            if (d1[i + i * n] == T{}) {
                out.is_singular = true;
            }
        }
    };

    switch (kind) {
    case DecompKind::LU:
    case DecompKind::Banded:
    case DecompKind::Hessenberg: {
        if (m != n) return DecompStatus::NotSquare;
        if (kind == DecompKind::Hessenberg && !is_upper_hessenberg_buf(a, n)) {
            return DecompStatus::NotHessenberg;
        }
        factor_lu(a);
        bool has_nan = false;
        const f64 anorm = one_norm_mat<T>(a, n, n, has_nan);
        out.has_rcond = true;
        out.rcond_val = factor_rcond<T>(out, anorm, has_nan, scratch.allocator());
        return DecompStatus::Ok;
    }

    case DecompKind::Chol: {
        if (m != n) return DecompStatus::NotSquare;
        d1.resize(n * n);
        if (n == 0u) {
            out.has_rcond = true;
            out.rcond_val = kInf;
            return DecompStatus::Ok;
        }
        const bool use_lower = (tri_flag == DecompTriFlag::Lower);
        Array<T> h_mat(n * n, scratch.allocator());
        for (usize j = 0u; j < n; ++j) {
            const T djj = a[j + j * n];
            if constexpr (ComplexScalar<T>) {
                if (djj.imag() != R(0) || djj.real() <= R(0) || !elem_is_finite(djj)) {
                    return DecompStatus::NotPositiveDefinite;
                }
            } else {
                if (djj <= R(0) || !elem_is_finite(djj)) {
                    return DecompStatus::NotPositiveDefinite;
                }
            }
            h_mat[j + j * n] = djj;
            for (usize i = j + 1u; i < n; ++i) {
                const T val = use_lower ? a[i + j * n] : elem_conj(a[j + i * n]);
                h_mat[i + j * n] = val;
                h_mat[j + i * n] = elem_conj(val);
            }
        }
        if (!keel::linalg::cholesky_upper(MatRef<T>(h_mat.as_ref(), n, n),
                                          MutMatRef<T>(d1.as_mut_ref(), n, n)).is_ok()) {
            return DecompStatus::NotPositiveDefinite;
        }
        bool has_nan = false;
        const f64 anorm = one_norm_mat<T>(h_mat.data(), n, n, has_nan);
        out.has_rcond = true;
        out.rcond_val = factor_rcond<T>(out, anorm, has_nan, scratch.allocator());
        return DecompStatus::Ok;
    }

    case DecompKind::LDL: {
        if (m != n) return DecompStatus::NotSquare;
        if (n == 0u) {
            out.has_rcond = true;
            out.rcond_val = kInf;
            return DecompStatus::Ok;
        }
        Array<T> h_mat(n * n, scratch.allocator());
        if (tri_flag == DecompTriFlag::None) {
            if (!is_hermitian_buf(a, n)) {
                return DecompStatus::NotHermitianOrSymmetric;
            }
            keel::copy(a, a + n * n, h_mat.begin());
        } else {
            const bool use_upper = (tri_flag == DecompTriFlag::Upper);
            for (usize j = 0u; j < n; ++j) {
                if constexpr (ComplexScalar<T>) {
                    h_mat[j + j * n] = T(a[j + j * n].real(), R(0));
                } else {
                    h_mat[j + j * n] = a[j + j * n];
                }
                for (usize i = j + 1u; i < n; ++i) {
                    const T val = use_upper ? elem_conj(a[j + i * n]) : a[i + j * n];
                    h_mat[i + j * n] = val;
                    h_mat[j + i * n] = elem_conj(val);
                }
            }
        }

        d1.resize(n * n);
        auto& d_vec = mut_real_vec<T>(out);
        d_vec.resize(n);
        const Error ldl_err = keel::linalg::ldl_factor(
            MatRef<T>(h_mat.as_ref(), n, n),
            MutMatRef<T>(d1.as_mut_ref(), n, n),
            d_vec.as_mut_ref(),
            scratch.allocator());
        if (!ldl_err.is_ok()) {
            // Indefinite matrix requiring 2x2 Bunch-Kaufman pivot — fall back cleanly to LU on H.
            out.ldl_uses_lu_fallback = true;
            d_vec.clear();
            factor_lu(h_mat.data());
        } else {
            for (usize i = 0u; i < n; ++i) {
                if (d_vec[i] == R(0)) {
                    out.is_singular = true;
                }
            }
        }
        bool has_nan = false;
        const f64 anorm = one_norm_mat<T>(h_mat.data(), n, n, has_nan);
        out.has_rcond = true;
        out.rcond_val = factor_rcond<T>(out, anorm, has_nan, scratch.allocator());
        return DecompStatus::Ok;
    }

    case DecompKind::Triangular: {
        if (m != n) return DecompStatus::NotSquare;
        if (n == 0u) {
            out.has_rcond = true;
            out.rcond_val = kInf;
            return DecompStatus::Ok;
        }
        bool upper = true;
        if (tri_flag == DecompTriFlag::Upper) {
            upper = true;
        } else if (tri_flag == DecompTriFlag::Lower) {
            upper = false;
        } else {
            if (is_upper_tri_buf(a, n)) {
                upper = true;
            } else if (is_lower_tri_buf(a, n)) {
                upper = false;
            } else {
                return DecompStatus::NotTriangular;
            }
        }
        out.is_upper = upper;
        d1.resize(n * n);
        keel::fill(d1.begin(), d1.end(), T{});
        for (usize j = 0u; j < n; ++j) {
            const usize r_start = upper ? 0u : j;
            const usize r_end = upper ? (j + 1u) : n;
            for (usize i = r_start; i < r_end; ++i) {
                d1[i + j * n] = a[i + j * n];
            }
            if (d1[j + j * n] == T{}) {
                out.is_singular = true;
            }
        }
        bool has_nan = false;
        const f64 anorm = one_norm_mat<T>(d1.data(), n, n, has_nan);
        out.has_rcond = true;
        out.rcond_val = factor_rcond<T>(out, anorm, has_nan, scratch.allocator());
        return DecompStatus::Ok;
    }

    case DecompKind::PermutedTriangular: {
        if (m != n) return DecompStatus::NotSquare;
        if (!factor_permuted_triangular<T>(a, n, out.perm1, out.perm2, d1, scratch.allocator())) {
            return DecompStatus::NotPermutedTriangular;
        }
        for (usize i = 0u; i < n; ++i) {
            if (d1[i + i * n] == T{}) {
                out.is_singular = true;
            }
        }
        bool has_nan = false;
        const f64 anorm = one_norm_mat<T>(a, n, n, has_nan);
        out.has_rcond = true;
        out.rcond_val = factor_rcond<T>(out, anorm, has_nan, scratch.allocator());
        return DecompStatus::Ok;
    }

    case DecompKind::Diagonal: {
        if (m != n) return DecompStatus::NotSquare;
        if (!is_diagonal_buf(a, n)) return DecompStatus::NotDiagonal;
        auto& diag = mut_diag<T>(out);
        diag.resize(n);
        for (usize i = 0u; i < n; ++i) {
            diag[i] = a[i + i * n];
            if (diag[i] == T{}) {
                out.is_singular = true;
            }
        }
        bool has_nan = false;
        const f64 anorm = one_norm_mat<T>(a, n, n, has_nan);
        out.has_rcond = true;
        out.rcond_val = factor_rcond<T>(out, anorm, has_nan, scratch.allocator());
        return DecompStatus::Ok;
    }

    case DecompKind::QR: {
        out.has_rank = true;
        const usize k = keel::min(m, n);
        d1.resize(m * m);
        d2.resize(m * n);
        out.perm1.resize(n);
        if (k == 0u) {
            for (usize j = 0u; j < n; ++j) {
                out.perm1[j] = j;
            }
            out.num_rank = 0u;
            out.rank_tol = has_user_rank_tol ? user_rank_tol : 0.0;
            return DecompStatus::Ok;
        }
        keel::discard(keel::linalg::qr_pivoted(
            MatRef<T>(ArrayRef<T>(a, m * n), m, n),
            MutMatRef<T>(d1.as_mut_ref(), m, m),
            MutMatRef<T>(d2.as_mut_ref(), m, n),
            out.perm1.as_mut_ref(),
            scratch.allocator()));
        const f64 r00 = as<f64>(keel::abs(d2[0]));
        const f64 tol = has_user_rank_tol ? user_rank_tol : (as<f64>(keel::max(m, n)) * eps * r00);
        out.rank_tol = tol;
        out.num_rank = count_rank_qr(d2.data(), m, k, tol);
        return DecompStatus::Ok;
    }

    case DecompKind::COD: {
        out.has_rank = true;
        const usize k = keel::min(m, n);
        d1.resize(m * m);
        d2.resize(n * n);
        auto& s_vec = mut_real_vec<T>(out);
        s_vec.resize(k);
        if (k == 0u) {
            out.num_rank = 0u;
            out.rank_tol = has_user_rank_tol ? user_rank_tol : 0.0;
            return DecompStatus::Ok;
        }
        keel::discard(keel::linalg::svd_full(
            MatRef<T>(ArrayRef<T>(a, m * n), m, n),
            MutMatRef<T>(d1.as_mut_ref(), m, m),
            s_vec.as_mut_ref(),
            MutMatRef<T>(d2.as_mut_ref(), n, n),
            scratch.allocator()));
        const f64 s0 = as<f64>(s_vec[0]);
        const f64 tol = has_user_rank_tol ? user_rank_tol : (as<f64>(keel::max(m, n)) * eps * s0);
        out.rank_tol = tol;
        out.num_rank = count_rank_cod(s_vec.data(), k, tol);
        return DecompStatus::Ok;
    }
    }

    return DecompStatus::InvalidArgument;
}

template bool factor_permuted_triangular<f32>(const f32*, usize, Array<usize>&, Array<usize>&, Array<f32>&, Allocator*);
template bool factor_permuted_triangular<f64>(const f64*, usize, Array<usize>&, Array<usize>&, Array<f64>&, Allocator*);
template bool factor_permuted_triangular<c32>(const c32*, usize, Array<usize>&, Array<usize>&, Array<c32>&, Allocator*);
template bool factor_permuted_triangular<c64>(const c64*, usize, Array<usize>&, Array<usize>&, Array<c64>&, Allocator*);

template f64 factor_rcond<f32>(const DecompFactors&, f64, bool, Allocator*);
template f64 factor_rcond<f64>(const DecompFactors&, f64, bool, Allocator*);
template f64 factor_rcond<c32>(const DecompFactors&, f64, bool, Allocator*);
template f64 factor_rcond<c64>(const DecompFactors&, f64, bool, Allocator*);

template DecompStatus build_decomp_factors<f32>(const f32*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);
template DecompStatus build_decomp_factors<f64>(const f64*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);
template DecompStatus build_decomp_factors<c32>(const c32*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);
template DecompStatus build_decomp_factors<c64>(const c64*, usize, usize, bool, DecompKind, DecompTriFlag, bool, f64, DecompFactors&, Allocator*);

template void solve_decomp_factors<f32>(const DecompFactors&, bool, const f32*, usize, f32*, Allocator*);
template void solve_decomp_factors<f64>(const DecompFactors&, bool, const f64*, usize, f64*, Allocator*);
template void solve_decomp_factors<c32>(const DecompFactors&, bool, const c32*, usize, c32*, Allocator*);
template void solve_decomp_factors<c64>(const DecompFactors&, bool, const c64*, usize, c64*, Allocator*);

} // namespace keel::linalg
