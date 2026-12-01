#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "linalg_internal.h"
#include "solve_internal.h"

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace {

using solve_detail::abs_mod;
using solve_detail::conj_val;
using solve_detail::kIsComplex;
using solve_detail::one_val;
using solve_detail::real_part;
using solve_detail::zero_val;

template <typename T>
inline void givens_rot(T& a, T b, RealOf<T>& c, T& s) noexcept {
    rotg(a, b, c, s);
}

template <typename T>
inline void apply_rot_rows(T* M, usize ld, usize ncols, usize i, usize j, RealOf<T> c, const T& s) noexcept {
    if (ncols == 0) return;
    rot(ncols, M + i, as<isize>(ld), M + j, as<isize>(ld), c, s);
}

template <typename T>
inline void apply_rot_cols(T* M, usize ld, usize nrows, usize i, usize j, RealOf<T> c, const T& s) noexcept {
    if (nrows == 0) return;
    rot(nrows, M + i * ld, M + j * ld, c, conj_val(s));
}

template <typename T>
void balance_permute(T* B, usize ldb, usize n, usize& low, usize& high, usize* perm) noexcept {
    if (perm != nullptr) {
        for (usize i = 0; i < n; ++i) perm[i] = i;
    }
    if (n <= 1) {
        low = 0;
        high = (n == 0) ? 0 : n - 1;
        return;
    }

    low = 0;
    high = n - 1;

    bool found = true;
    while (found) {
        found = false;

        // Search for isolated rows in [low, high].
        for (isize i = as<isize>(high); i >= as<isize>(low); --i) {
            const usize ui = as<usize>(i);
            bool isolated = true;
            for (usize j = low; j <= high; ++j) {
                if (j == ui) continue;
                if (B[ui + j * ldb] != T(0)) {
                    isolated = false;
                    break;
                }
            }
            if (isolated) {
                if (perm != nullptr) perm[high] = ui;
                if (ui != high) {
                    for (usize k = 0; k < n; ++k) keel::swap(B[ui + k * ldb], B[high + k * ldb]);
                    for (usize k = 0; k < n; ++k) keel::swap(B[k + ui * ldb], B[k + high * ldb]);
                }
                if (high == 0) break;
                --high;
                found = true;
                break;
            }
        }
        if (found) continue;

        // Search for isolated columns in [low, high].
        for (usize j = low; j <= high; ++j) {
            bool isolated = true;
            for (usize i = low; i <= high; ++i) {
                if (i == j) continue;
                if (B[i + j * ldb] != T(0)) {
                    isolated = false;
                    break;
                }
            }
            if (isolated) {
                if (perm != nullptr) perm[low] = j;
                if (j != low) {
                    for (usize k = 0; k < n; ++k) keel::swap(B[j + k * ldb], B[low + k * ldb]);
                    for (usize k = 0; k < n; ++k) keel::swap(B[k + j * ldb], B[k + low * ldb]);
                }
                ++low;
                found = true;
                break;
            }
        }
    }
}

template <typename T>
void balance_scale(T* B, usize ldb, usize n, RealOf<T>* d, usize low, usize high) noexcept {
    using R = RealOf<T>;
    constexpr R kRadix = R(2);
    constexpr R kSqrdx = kRadix * kRadix;
    constexpr R kThreshold = R(0.95);

    for (usize i = 0; i < n; ++i) d[i] = R(1);
    if (n <= 1 || low >= high) return;

    bool done = false;
    while (!done) {
        done = true;
        for (usize i = low; i <= high; ++i) {
            R r = R(0);
            R c = R(0);
            for (usize j = low; j <= high; ++j) {
                if (j == i) continue;
                r += keel::abs(B[i + j * ldb]);
                c += keel::abs(B[j + i * ldb]);
            }
            if (!keel::is_finite(r) || !keel::is_finite(c)) return;
            if (r == R(0) || c == R(0)) continue;

            R g = r / kRadix;
            R f = R(1);
            const R s = c + r;
            while (c < g) {
                f *= kRadix;
                c *= kSqrdx;
            }
            g = r * kRadix;
            while (c >= g) {
                f /= kRadix;
                c /= kSqrdx;
            }
            if ((c + r) / f < kThreshold * s) {
                done = false;
                d[i] *= f;
                for (usize j = low; j <= high; ++j) B[i + j * ldb] /= f;
                for (usize j = low; j <= high; ++j) B[j + i * ldb] *= f;
            }
        }
    }
}

template <typename T>
void balance_matrix_impl(T* B, usize ldb, usize n, bool permute, RealOf<T>* scale, usize* perm, usize* low_out,
                         usize* high_out) noexcept {
    usize low = 0;
    usize high = (n > 0) ? (n - 1) : 0;
    if (n == 0) {
        if (low_out != nullptr) *low_out = 0;
        if (high_out != nullptr) *high_out = 0;
        return;
    }

    if (permute) {
        balance_permute(B, ldb, n, low, high, perm);
    } else if (perm != nullptr) {
        for (usize i = 0; i < n; ++i) perm[i] = i;
    }
    balance_scale(B, ldb, n, scale, low, high);

    if (low_out != nullptr) *low_out = low;
    if (high_out != nullptr) *high_out = high;
}

} // namespace

// ============================================================================
// QR Updates (Daniel-Gragg-Kaufman-Stewart)
// ============================================================================

template <typename T>
void qr_update_impl(T* Q, usize ldq, T* R_mat, usize ldr, usize m, usize n, const T* u, isize incu, const T* v,
                    isize incv, Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> w(m, zero_val<T>(), scratch.allocator());

    gemv(MatrixTranspose::ConjTrans, m, m, one_val<T>(), Q, ldq, u, incu, zero_val<T>(), w.data(), 1);

    for (usize i = m - 1; i > 0; --i) {
        R c = R(0);
        T s = zero_val<T>();
        givens_rot(w[i - 1], w[i], c, s);
        w[i] = zero_val<T>();
        apply_rot_rows(R_mat, ldr, n, i - 1, i, c, s);
        apply_rot_cols(Q, ldq, m, i - 1, i, c, s);
    }

    const T w0 = w[0];
    const isize v_base = (incv < 0 && n > 1) ? (-as<isize>(n - 1) * incv) : isize{0};
    for (usize j = 0; j < n; ++j) {
        R_mat[0 + j * ldr] += w0 * conj_val(v[v_base + as<isize>(j) * incv]);
    }

    const usize kmax = linalg_detail::linalg_min(m - 1, n);
    for (usize i = 0; i < kmax; ++i) {
        R c = R(0);
        T s = zero_val<T>();
        givens_rot(R_mat[i + i * ldr], R_mat[i + 1 + i * ldr], c, s);
        R_mat[i + 1 + i * ldr] = zero_val<T>();
        if (i + 1 < n) {
            apply_rot_rows(R_mat + (i + 1) * ldr, ldr, n - i - 1, i, i + 1, c, s);
        }
        apply_rot_cols(Q, ldq, m, i, i + 1, c, s);
    }
}

template <typename T>
void qr_insert_col_impl(const T* Q_in, const T* R_in, usize m, usize n, usize col, const T* x, T* Q_out, T* R_out,
                        Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> y(m, zero_val<T>(), scratch.allocator());

    gemv(MatrixTranspose::ConjTrans, m, m, one_val<T>(), Q_in, m, x, 1, zero_val<T>(), y.data(), 1);

    for (usize j = 0; j < col; ++j) {
        keel::mem_copy(R_out + j * m, R_in + j * m, m * sizeof(T));
    }
    keel::mem_copy(R_out + col * m, y.data(), m * sizeof(T));
    for (usize j = col; j < n; ++j) {
        keel::mem_copy(R_out + (j + 1) * m, R_in + j * m, m * sizeof(T));
    }
    keel::mem_copy(Q_out, Q_in, m * m * sizeof(T));

    for (usize i = m - 1; i > col; --i) {
        R c = R(0);
        T s = zero_val<T>();
        givens_rot(R_out[(i - 1) + col * m], R_out[i + col * m], c, s);
        R_out[i + col * m] = zero_val<T>();
        if (col + 1 <= n) {
            apply_rot_rows(R_out + (col + 1) * m, m, n - col, i - 1, i, c, s);
        }
        apply_rot_cols(Q_out, m, m, i - 1, i, c, s);
    }
}

template <typename T>
void qr_delete_col_impl(const T* Q_in, const T* R_in, usize m, usize n, usize col, T* Q_out, T* R_out) noexcept {
    using R = RealOf<T>;
    if (m == 0 || n == 0) return;

    for (usize j = 0; j < col; ++j) {
        keel::mem_copy(R_out + j * m, R_in + j * m, m * sizeof(T));
    }
    for (usize j = col + 1; j < n; ++j) {
        keel::mem_copy(R_out + (j - 1) * m, R_in + j * m, m * sizeof(T));
    }
    keel::mem_copy(Q_out, Q_in, m * m * sizeof(T));

    const usize lim = linalg_detail::linalg_min(m - 1, n - 1);
    for (usize i = col; i < lim; ++i) {
        R c = R(0);
        T s = zero_val<T>();
        givens_rot(R_out[i + i * m], R_out[i + 1 + i * m], c, s);
        R_out[i + 1 + i * m] = zero_val<T>();
        if (i + 1 < n - 1) {
            apply_rot_rows(R_out + (i + 1) * m, m, (n - 1) - (i + 1), i, i + 1, c, s);
        }
        apply_rot_cols(Q_out, m, m, i, i + 1, c, s);
    }
}

template <typename T>
void qr_insert_row_impl(const T* Q_in, const T* R_in, usize m, usize n, usize row, const T* x, T* Q_out,
                        T* R_out) noexcept {
    using R = RealOf<T>;
    const usize m1 = m + 1;
    for (usize i = 0; i < m1 * m1; ++i) Q_out[i] = zero_val<T>();
    Q_out[row + 0 * m1] = one_val<T>();

    for (usize c = 0; c < m; ++c) {
        for (usize r = 0; r < row; ++r) {
            Q_out[r + (c + 1) * m1] = Q_in[r + c * m];
        }
        for (usize r = row; r < m; ++r) {
            Q_out[(r + 1) + (c + 1) * m1] = Q_in[r + c * m];
        }
    }

    for (usize j = 0; j < n; ++j) {
        R_out[0 + j * m1] = x[j];
        for (usize r = 0; r < m; ++r) {
            R_out[(r + 1) + j * m1] = R_in[r + j * m];
        }
    }

    const usize lim = linalg_detail::linalg_min(m, n);
    for (usize i = 0; i < lim; ++i) {
        R c = R(0);
        T s = zero_val<T>();
        givens_rot(R_out[i + i * m1], R_out[(i + 1) + i * m1], c, s);
        R_out[(i + 1) + i * m1] = zero_val<T>();
        if (i + 1 < n) {
            apply_rot_rows(R_out + (i + 1) * m1, m1, n - (i + 1), i, i + 1, c, s);
        }
        apply_rot_cols(Q_out, m1, m1, i, i + 1, c, s);
    }
}

template <typename T>
void qr_delete_row_impl(const T* Q_in, const T* R_in, usize m, usize n, usize row, T* Q_out, T* R_out,
                        Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (m == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> Qd(m * m, zero_val<T>(), scratch.allocator());
    Array<T> Rd(m * n, zero_val<T>(), scratch.allocator());
    keel::mem_copy(Qd.data(), Q_in, m * m * sizeof(T));
    if (n > 0) {
        keel::mem_copy(Rd.data(), R_in, m * n * sizeof(T));
    }

    Array<T> q(m, zero_val<T>(), scratch.allocator());
    for (usize j = 0; j < m; ++j) q[j] = conj_val(Qd[row + j * m]);

    for (usize i = m - 1; i > 0; --i) {
        R c = R(0);
        T s = zero_val<T>();
        givens_rot(q[i - 1], q[i], c, s);
        q[i] = zero_val<T>();
        apply_rot_rows(Rd.data(), m, n, i - 1, i, c, s);
        apply_rot_cols(Qd.data(), m, m, i - 1, i, c, s);
    }

    const usize m1 = m - 1;
    for (usize c = 0; c < m1; ++c) {
        for (usize r = 0; r < row; ++r) {
            Q_out[r + c * m1] = Qd[r + (c + 1) * m];
        }
        for (usize r = row + 1; r < m; ++r) {
            Q_out[(r - 1) + c * m1] = Qd[r + (c + 1) * m];
        }
    }
    for (usize j = 0; j < n; ++j) {
        for (usize r = 1; r < m; ++r) {
            R_out[(r - 1) + j * m1] = Rd[r + j * m];
        }
    }
}

template <typename T>
bool cholesky_update_impl(T* R_mat, usize ldr, usize n, const T* x, isize incx, bool downdate,
                          Allocator* alloc) noexcept {
    using R = RealOf<T>;
    if (n == 0) return true;

    ArenaTemp scratch = get_scratch(alloc);
    const isize x_base = (incx < 0 && n > 1) ? (-as<isize>(n - 1) * incx) : isize{0};

    if (!downdate) {
        Array<T> xb(n, zero_val<T>(), scratch.allocator());
        for (usize j = 0; j < n; ++j) xb[j] = conj_val(x[x_base + as<isize>(j) * incx]);

        for (usize k = 0; k < n; ++k) {
            R c = R(0);
            T s = zero_val<T>();
            givens_rot(R_mat[k + k * ldr], xb[k], c, s);
            if (k + 1 < n) {
                rot(n - k - 1, R_mat + k + (k + 1) * ldr, as<isize>(ldr), xb.data() + k + 1, 1, c, s);
            }
            if constexpr (kIsComplex<T>) {
                const R r_abs = abs_mod(R_mat[k + k * ldr]);
                if (r_abs > R(0)) {
                    const T ph = conj_val(R_mat[k + k * ldr]) / r_abs;
                    R_mat[k + k * ldr] = T(r_abs, R(0));
                    for (usize j = k + 1; j < n; ++j) R_mat[k + j * ldr] *= ph;
                } else {
                    R_mat[k + k * ldr] = zero_val<T>();
                }
            }
        }
        return true;
    }

    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) {
            R_mat[i + j * ldr] = zero_val<T>();
        }
    }

    Array<T> p(n, zero_val<T>(), scratch.allocator());
    R norm_sq = R(0);
    for (usize k = 0; k < n; ++k) {
        const T rkk_conj = conj_val(R_mat[k + k * ldr]);
        const R rkk_abs = abs_mod(rkk_conj);
        if (!(rkk_abs > R(0)) || !keel::is_finite(rkk_abs)) return false;
        T sum = x[x_base + as<isize>(k) * incx];
        for (usize i = 0; i < k; ++i) sum -= conj_val(R_mat[i + k * ldr]) * p[i];
        if (!keel::is_finite(abs_mod(sum))) return false;
        const T pk = sum / rkk_conj;
        p[k] = pk;
        norm_sq += real_part(conj_val(pk) * pk);
    }

    const R one_minus = R(1) - norm_sq;
    if (!(one_minus > R(0))) return false;

    R alpha = keel::sqrt(one_minus);
    Array<T> z(n, zero_val<T>(), scratch.allocator());
    for (usize idx = n; idx > 0; --idx) {
        const usize k = idx - 1;
        const R p_abs = abs_mod(p[k]);
        const R scale = keel::hypot(alpha, p_abs);
        const R c = alpha / scale;
        const T s = p[k] / scale;
        const T s_conj = conj_val(s);
        alpha = scale;
        for (usize j = k; j < n; ++j) {
            const T rkj = R_mat[k + j * ldr];
            R_mat[k + j * ldr] = c * rkj - s * z[j];
            z[j] = s_conj * rkj + c * z[j];
        }
        if constexpr (kIsComplex<T>) {
            const R d_abs = abs_mod(R_mat[k + k * ldr]);
            if (!(d_abs > R(0))) return false;
            const T ph = conj_val(R_mat[k + k * ldr]) / d_abs;
            R_mat[k + k * ldr] = T(d_abs, R(0));
            for (usize j = k + 1; j < n; ++j) R_mat[k + j * ldr] *= ph;
        } else {
            if (!(R_mat[k + k * ldr] > R(0))) return false;
        }
    }
    return true;
}

namespace lapack {

template <LinalgScalar T>
void qr_update(
    usize m,
    usize n,
    const T* u,
    isize incu,
    const T* v,
    isize incv,
    T* q,
    usize ldq,
    T* r_mat,
    usize ldr,
    Allocator* alloc
) {
    qr_update_impl(q, ldq, r_mat, ldr, m, n, u, incu, v, incv, alloc);
}

template <LinalgScalar T>
bool cholesky_update(usize n, T* r_mat, usize ldr, const T* x, isize incx, bool downdate, Allocator* alloc) {
    return cholesky_update_impl(r_mat, ldr, n, x, incx, downdate, alloc);
}

template <LinalgScalar T>
void balance_matrix(
    usize n,
    T* b,
    usize ldb,
    bool permute,
    RealOf<T>* scale,
    usize* perm,
    usize* low_out,
    usize* high_out
) noexcept {
    balance_matrix_impl(b, ldb, n, permute, scale, perm, low_out, high_out);
}

template void qr_update<f32>(usize, usize, const f32*, isize, const f32*, isize, f32*, usize, f32*, usize, Allocator*);
template void qr_update<f64>(usize, usize, const f64*, isize, const f64*, isize, f64*, usize, f64*, usize, Allocator*);
template void qr_update<c32>(usize, usize, const c32*, isize, const c32*, isize, c32*, usize, c32*, usize, Allocator*);
template void qr_update<c64>(usize, usize, const c64*, isize, const c64*, isize, c64*, usize, c64*, usize, Allocator*);

template bool cholesky_update<f32>(usize, f32*, usize, const f32*, isize, bool, Allocator*);
template bool cholesky_update<f64>(usize, f64*, usize, const f64*, isize, bool, Allocator*);
template bool cholesky_update<c32>(usize, c32*, usize, const c32*, isize, bool, Allocator*);
template bool cholesky_update<c64>(usize, c64*, usize, const c64*, isize, bool, Allocator*);

template void balance_matrix<f32>(usize, f32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
template void balance_matrix<f64>(usize, f64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;
template void balance_matrix<c32>(usize, c32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
template void balance_matrix<c64>(usize, c64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;

} // namespace lapack

namespace detail {

template <LinalgScalar T>
void qr_update(usize m, usize n, const T* u, const T* v, T* q, T* r_mat, Allocator* alloc) {
    qr_update_impl(q, m, r_mat, m, m, n, u, 1, v, 1, alloc);
}

template <LinalgScalar T>
void qr_insert_col(
    const T* q_in,
    const T* r_in,
    usize m,
    usize n,
    usize col,
    const T* x,
    T* q_out,
    T* r_out,
    Allocator* alloc
) {
    qr_insert_col_impl(q_in, r_in, m, n, col, x, q_out, r_out, alloc);
}

template <LinalgScalar T>
void qr_delete_col(const T* q_in, const T* r_in, usize m, usize n, usize col, T* q_out, T* r_out) noexcept {
    qr_delete_col_impl(q_in, r_in, m, n, col, q_out, r_out);
}

template <LinalgScalar T>
void qr_insert_row(const T* q_in, const T* r_in, usize m, usize n, usize row, const T* x, T* q_out, T* r_out) noexcept {
    qr_insert_row_impl(q_in, r_in, m, n, row, x, q_out, r_out);
}

template <LinalgScalar T>
void qr_delete_row(
    const T* q_in,
    const T* r_in,
    usize m,
    usize n,
    usize row,
    T* q_out,
    T* r_out,
    Allocator* alloc
) {
    qr_delete_row_impl(q_in, r_in, m, n, row, q_out, r_out, alloc);
}

template <LinalgScalar T>
bool cholesky_update(T* r_mat, usize n, const T* x, bool downdate, Allocator* alloc) {
    return cholesky_update_impl(r_mat, n, n, x, 1, downdate, alloc);
}

template <LinalgScalar T>
void balance_matrix(
    T* b,
    usize n,
    bool permute,
    RealOf<T>* scale,
    usize* perm,
    usize* low_out,
    usize* high_out
) noexcept {
    balance_matrix_impl(b, n, n, permute, scale, perm, low_out, high_out);
}

template void qr_update<f32>(usize, usize, const f32*, const f32*, f32*, f32*, Allocator*);
template void qr_update<f64>(usize, usize, const f64*, const f64*, f64*, f64*, Allocator*);
template void qr_update<c32>(usize, usize, const c32*, const c32*, c32*, c32*, Allocator*);
template void qr_update<c64>(usize, usize, const c64*, const c64*, c64*, c64*, Allocator*);

template void qr_insert_col<f32>(const f32*, const f32*, usize, usize, usize, const f32*, f32*, f32*, Allocator*);
template void qr_insert_col<f64>(const f64*, const f64*, usize, usize, usize, const f64*, f64*, f64*, Allocator*);
template void qr_insert_col<c32>(const c32*, const c32*, usize, usize, usize, const c32*, c32*, c32*, Allocator*);
template void qr_insert_col<c64>(const c64*, const c64*, usize, usize, usize, const c64*, c64*, c64*, Allocator*);

template void qr_delete_col<f32>(const f32*, const f32*, usize, usize, usize, f32*, f32*) noexcept;
template void qr_delete_col<f64>(const f64*, const f64*, usize, usize, usize, f64*, f64*) noexcept;
template void qr_delete_col<c32>(const c32*, const c32*, usize, usize, usize, c32*, c32*) noexcept;
template void qr_delete_col<c64>(const c64*, const c64*, usize, usize, usize, c64*, c64*) noexcept;

template void qr_insert_row<f32>(const f32*, const f32*, usize, usize, usize, const f32*, f32*, f32*) noexcept;
template void qr_insert_row<f64>(const f64*, const f64*, usize, usize, usize, const f64*, f64*, f64*) noexcept;
template void qr_insert_row<c32>(const c32*, const c32*, usize, usize, usize, const c32*, c32*, c32*) noexcept;
template void qr_insert_row<c64>(const c64*, const c64*, usize, usize, usize, const c64*, c64*, c64*) noexcept;

template void qr_delete_row<f32>(const f32*, const f32*, usize, usize, usize, f32*, f32*, Allocator*);
template void qr_delete_row<f64>(const f64*, const f64*, usize, usize, usize, f64*, f64*, Allocator*);
template void qr_delete_row<c32>(const c32*, const c32*, usize, usize, usize, c32*, c32*, Allocator*);
template void qr_delete_row<c64>(const c64*, const c64*, usize, usize, usize, c64*, c64*, Allocator*);

template bool cholesky_update<f32>(f32*, usize, const f32*, bool, Allocator*);
template bool cholesky_update<f64>(f64*, usize, const f64*, bool, Allocator*);
template bool cholesky_update<c32>(c32*, usize, const c32*, bool, Allocator*);
template bool cholesky_update<c64>(c64*, usize, const c64*, bool, Allocator*);

template void balance_matrix<f32>(f32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
template void balance_matrix<f64>(f64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;
template void balance_matrix<c32>(c32*, usize, bool, f32*, usize*, usize*, usize*) noexcept;
template void balance_matrix<c64>(c64*, usize, bool, f64*, usize*, usize*, usize*) noexcept;

} // namespace detail

} // namespace keel::linalg
