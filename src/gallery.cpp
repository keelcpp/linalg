#include "keel/linalg/gallery.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace keel::linalg {

namespace {

void magic_odd(MutMatRef<f64> out) noexcept {
    const usize n = out.rows();
    usize r = 0u;
    usize c = n / 2u;
    for (usize k = 1u; k <= n * n; ++k) {
        out(r, c) = as<f64>(k);
        const usize nr = (r == 0u) ? (n - 1u) : (r - 1u);
        const usize nc = (c + 1u) % n;
        if (out(nr, nc) != 0.0) {
            r = (r + 1u) % n;
        } else {
            r = nr;
            c = nc;
        }
    }
}

void magic_doubly_even(MutMatRef<f64> out) noexcept {
    const usize n = out.rows();
    const usize total = n * n;
    for (usize j = 0u; j < n; ++j) {
        const usize mj = j % 4u;
        for (usize i = 0u; i < n; ++i) {
            const usize k = i * n + j + 1u;
            const usize mi = i % 4u;
            const bool diag = (mi == mj) || (mi + mj == 3u);
            out(i, j) = as<f64>(diag ? (total + 1u - k) : k);
        }
    }
}

void magic_singly_even(MutMatRef<f64> out, Allocator* alloc) noexcept {
    const usize n = out.rows();
    const usize p = n / 2u;
    const f64 s_shift = as<f64>(p * p);
    const usize k_cols = (n - 2u) / 4u;

    ArenaTemp scratch = get_scratch(alloc);
    f64* sq_ptr = scratch.arena().try_alloc_array<f64>(p * p);
    if (sq_ptr == nullptr) {
        return;
    }
    keel::mem_zero(sq_ptr, p * p * sizeof(f64));
    MutMatRef<f64> sq(MutArrayRef<f64>(sq_ptr, p * p), p, p);
    magic_odd(sq);

    for (usize j = 0u; j < p; ++j) {
        for (usize i = 0u; i < p; ++i) {
            const f64 s = sq(i, j);
            out(i, j) = s;
            out(i, j + p) = s + 2.0 * s_shift;
            out(i + p, j) = s + 3.0 * s_shift;
            out(i + p, j + p) = s + s_shift;
        }
    }

    auto swap_rows_at_col = [&](usize col) noexcept {
        for (usize r = 0u; r < p; ++r) {
            keel::swap(out(r, col), out(r + p, col));
        }
    };
    for (usize c = 0u; c < k_cols; ++c) {
        swap_rows_at_col(c);
    }
    if (k_cols > 0u) {
        for (usize c = n - k_cols + 1u; c < n; ++c) {
            swap_rows_at_col(c);
        }
    }

    const usize mid = k_cols;
    if (mid < p) {
        keel::swap(out(mid, 0u), out(mid + p, 0u));
        keel::swap(out(mid, k_cols), out(mid + p, k_cols));
    }
}

[[nodiscard]] u64 binom_u64(u64 n_val, u64 k_val) noexcept {
    if (k_val > n_val) return u64{0};
    if (k_val > n_val - k_val) k_val = n_val - k_val;
    u64 r = u64{1};
    for (u64 t = u64{1}; t <= k_val; ++t) {
        r = r * (n_val - t + u64{1}) / t;
    }
    return r;
}

[[nodiscard]] f64 binom_f64(usize n_val, usize k_val) noexcept {
    if (k_val > n_val) return 0.0;
    if (k_val > n_val - k_val) k_val = n_val - k_val;
    f64 r = 1.0;
    for (usize t = 1u; t <= k_val; ++t) {
        r = r * as<f64>(n_val - t + 1u) / as<f64>(t);
    }
    return r;
}

template <typename OutScalar>
void toeplitz_real_impl(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<OutScalar> out) noexcept {
    const usize m = col.size();
    const usize n = row.empty() ? m : row.size();
    if (m == 0u || n == 0u || out.rows() != m || out.cols() != n) {
        return;
    }
    const ArrayRef<f64> r = row.empty() ? col : row;
    for (usize j = 0u; j < n; ++j) {
        for (usize i = 0u; i < m; ++i) {
            const f64 v = (i >= j) ? col[i - j] : r[j - i];
            if constexpr (IsSame<OutScalar, f64>) {
                out(i, j) = v;
            } else {
                out(i, j) = as<OutScalar>(v);
            }
        }
    }
}

template <typename InScalar, typename OutScalar>
void hankel_impl(ArrayRef<InScalar> col, ArrayRef<InScalar> row, MutMatRef<OutScalar> out) noexcept {
    const usize m = col.size();
    const usize n = row.empty() ? m : row.size();
    if (m == 0u || n == 0u || out.rows() != m || out.cols() != n) {
        return;
    }
    const bool single = row.empty();
    for (usize j = 0u; j < n; ++j) {
        for (usize i = 0u; i < m; ++i) {
            const usize s = i + j;
            const InScalar v = (s < m) ? col[s] : (single ? InScalar{} : row[s - m + 1u]);
            if constexpr (IsSame<OutScalar, InScalar>) {
                out(i, j) = v;
            } else {
                out(i, j) = as<OutScalar>(v);
            }
        }
    }
}

} // namespace

void magic_square(MutMatRef<f64> out, Allocator* alloc) noexcept {
    if (out.empty() || out.rows() != out.cols()) {
        return;
    }
    const usize n = out.rows();
    if (n == 1u) {
        out(0u, 0u) = 1.0;
        return;
    }
    if (n == 2u) {
        // Conventional 2x2 layout [1 3; 4 2] stored column-major.
        out(0u, 0u) = 1.0;
        out(1u, 0u) = 4.0;
        out(0u, 1u) = 3.0;
        out(1u, 1u) = 2.0;
        return;
    }
    if (n % 2u == 1u) {
        out.fill(0.0);
        magic_odd(out);
    } else if (n % 4u == 0u) {
        magic_doubly_even(out);
    } else {
        magic_singly_even(out, alloc);
    }
}

void hilbert(MutMatRef<f64> out) noexcept {
    if (out.empty()) {
        return;
    }
    const usize rows = out.rows();
    const usize cols = out.cols();
    for (usize j = 0u; j < cols; ++j) {
        for (usize i = 0u; i < rows; ++i) {
            out(i, j) = 1.0 / as<f64>(i + j + 1u);
        }
    }
}

void inv_hilbert(MutMatRef<f64> out) noexcept {
    if (out.empty() || out.rows() != out.cols()) {
        return;
    }
    const usize n = out.rows();
    if (n <= 14u) {
        const u64 n_u = as<u64>(n);
        for (usize j0 = 0u; j0 < n; ++j0) {
            const u64 j = as<u64>(j0 + 1u);
            for (usize i0 = 0u; i0 < n; ++i0) {
                const u64 i = as<u64>(i0 + 1u);
                const f64 sgn = (((i + j) & u64{1}) == u64{0}) ? 1.0 : -1.0;
                const u64 b1 = binom_u64(n_u + i - u64{1}, n_u - j);
                const u64 b2 = binom_u64(n_u + j - u64{1}, n_u - i);
                const u64 b3 = binom_u64(i + j - u64{2}, i - u64{1});
                const u64 mag = (i + j - u64{1}) * b1 * b2 * b3 * b3;
                out(i0, j0) = sgn * as<f64>(mag);
            }
        }
        return;
    }

    for (usize j0 = 0u; j0 < n; ++j0) {
        const usize j = j0 + 1u;
        for (usize i0 = 0u; i0 < n; ++i0) {
            const usize i = i0 + 1u;
            const f64 sgn = (((i + j) & usize{1}) == usize{0}) ? 1.0 : -1.0;
            const f64 b1 = binom_f64(n + i - 1u, n - j);
            const f64 b2 = binom_f64(n + j - 1u, n - i);
            const f64 b3 = binom_f64(i + j - 2u, i - 1u);
            out(i0, j0) = sgn * as<f64>(i + j - 1u) * b1 * b2 * b3 * b3;
        }
    }
}

void pascal_symmetric(MutMatRef<f64> out) noexcept {
    if (out.empty() || out.rows() != out.cols()) {
        return;
    }
    const usize n = out.rows();
    for (usize i = 0u; i < n; ++i) {
        out(i, 0u) = 1.0;
        out(0u, i) = 1.0;
    }
    for (usize j = 1u; j < n; ++j) {
        for (usize i = 1u; i < n; ++i) {
            out(i, j) = out(i - 1u, j) + out(i, j - 1u);
        }
    }
}

void wilkinson(MutMatRef<f64> out) noexcept {
    if (out.empty() || out.rows() != out.cols()) {
        return;
    }
    out.fill(0.0);
    const usize n = out.rows();
    const f64 mid = (as<f64>(n) + 1.0) / 2.0;
    for (usize i = 0u; i < n; ++i) {
        out(i, i) = keel::abs(as<f64>(i + 1u) - mid);
        if (i > 0u) {
            out(i, i - 1u) = 1.0;
            out(i - 1u, i) = 1.0;
        }
    }
}

bool is_valid_hadamard_order(usize n) noexcept {
    if (n == 0u || n == 1u) {
        return true;
    }
    if ((n & (n - 1u)) == 0u) {
        return true;
    }
    if ((n % 12u == 0u) && (((n / 12u) & ((n / 12u) - 1u)) == 0u)) {
        return true;
    }
    if ((n % 20u == 0u) && (((n / 20u) & ((n / 20u) - 1u)) == 0u)) {
        return true;
    }
    return false;
}

Error hadamard(MutMatRef<f64> out) noexcept {
    if (out.rows() != out.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = out.rows();
    if (!is_valid_hadamard_order(n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) {
        return Error::ok();
    }
    if (n == 1u) {
        out(0u, 0u) = 1.0;
        return Error::ok();
    }

    usize base = 1u;
    if ((n & (n - 1u)) == 0u) {
        base = 1u;
    } else if ((n % 12u == 0u) && (((n / 12u) & ((n / 12u) - 1u)) == 0u)) {
        base = 12u;
    } else {
        base = 20u;
    }

    if (base == 1u) {
        out(0u, 0u) = 1.0;
    } else if (base == 12u) {
        static constexpr f64 kR12[11] = {-1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0};
        for (usize i = 0u; i < 12u; ++i) {
            out(0u, i) = 1.0;
            out(i, 0u) = 1.0;
        }
        for (usize j = 0u; j < 11u; ++j) {
            for (usize i = 0u; i < 11u; ++i) {
                out(i + 1u, j + 1u) = kR12[(j + 11u - i) % 11u];
            }
        }
    } else {
        static constexpr f64 kV20[19] = {
            -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0,
            1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0
        };
        for (usize i = 0u; i < 20u; ++i) {
            out(0u, i) = 1.0;
            out(i, 0u) = 1.0;
        }
        for (usize j = 0u; j < 19u; ++j) {
            for (usize i = 0u; i < 19u; ++i) {
                out(i + 1u, j + 1u) = kV20[(i + j) % 19u];
            }
        }
    }

    for (usize k = base; k < n; k <<= 1u) {
        for (usize j = 0u; j < k; ++j) {
            for (usize i = 0u; i < k; ++i) {
                const f64 v = out(i, j);
                out(i, j + k) = v;
                out(i + k, j) = v;
                out(i + k, j + k) = -v;
            }
        }
    }
    return Error::ok();
}

void rosser(MutMatRef<f64> out) noexcept {
    if (out.rows() != 8u || out.cols() != 8u) {
        return;
    }
    static constexpr f64 kRosser[64] = {
         611.0,  196.0, -192.0,  407.0,   -8.0,  -52.0,  -49.0,   29.0,
         196.0,  899.0,  113.0, -192.0,  -71.0,  -43.0,   -8.0,  -44.0,
        -192.0,  113.0,  899.0,  196.0,   61.0,   49.0,    8.0,   52.0,
         407.0, -192.0,  196.0,  611.0,    8.0,   44.0,   59.0,  -23.0,
          -8.0,  -71.0,   61.0,    8.0,  411.0, -599.0,  208.0,  208.0,
         -52.0,  -43.0,   49.0,   44.0, -599.0,  411.0,  208.0,  208.0,
         -49.0,   -8.0,    8.0,   59.0,  208.0,  208.0,   99.0, -911.0,
          29.0,  -44.0,   52.0,  -23.0,  208.0,  208.0, -911.0,   99.0
    };
    for (usize j = 0u; j < 8u; ++j) {
        for (usize i = 0u; i < 8u; ++i) {
            out(i, j) = kRosser[i * 8u + j];
        }
    }
}

void vandermonde(ArrayRef<f64> v, MutMatRef<f64> out) noexcept {
    const usize n = v.size();
    if (n == 0u || out.rows() != n || out.cols() != n) {
        return;
    }
    for (usize i = 0u; i < n; ++i) {
        const f64 x = v[i];
        out(i, n - 1u) = 1.0;
        for (usize k = 1u; k < n; ++k) {
            out(i, n - 1u - k) = out(i, n - k) * x;
        }
    }
}

Error companion(ArrayRef<f64> poly_coeffs, MutMatRef<f64> out) noexcept {
    const usize pn = poly_coeffs.size();
    if (pn < 2u) {
        return Error::ok();
    }
    const usize n = pn - 1u;
    if (poly_coeffs[0] == 0.0 || out.rows() != n || out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    out.fill(0.0);
    const f64 inv = 1.0 / poly_coeffs[0];
    for (usize j = 0u; j < n; ++j) {
        out(0u, j) = -poly_coeffs[j + 1u] * inv;
    }
    for (usize i = 1u; i < n; ++i) {
        out(i, i - 1u) = 1.0;
    }
    return Error::ok();
}

void toeplitz(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f64> out) noexcept {
    toeplitz_real_impl(col, row, out);
}

void toeplitz_f64_to_f32(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f32> out) noexcept {
    toeplitz_real_impl(col, row, out);
}

void toeplitz_complex(ArrayRef<c64> col, ArrayRef<c64> row, bool hermitian_single_arg, MutMatRef<c64> out) noexcept {
    const usize m = col.size();
    const usize n = (hermitian_single_arg || row.empty()) ? m : row.size();
    if (m == 0u || n == 0u || out.rows() != m || out.cols() != n) {
        return;
    }
    if (hermitian_single_arg) {
        for (usize j = 0u; j < n; ++j) {
            for (usize i = 0u; i < m; ++i) {
                out(i, j) = (i > j) ? keel::conj(col[i - j]) : col[j - i];
            }
        }
        return;
    }
    const ArrayRef<c64> r = row.empty() ? col : row;
    for (usize j = 0u; j < n; ++j) {
        for (usize i = 0u; i < m; ++i) {
            out(i, j) = (i >= j) ? col[i - j] : r[j - i];
        }
    }
}

void hankel(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f64> out) noexcept {
    hankel_impl(col, row, out);
}

void hankel_f64_to_f32(ArrayRef<f64> col, ArrayRef<f64> row, MutMatRef<f32> out) noexcept {
    hankel_impl(col, row, out);
}

void hankel_complex(ArrayRef<c64> col, ArrayRef<c64> row, MutMatRef<c64> out) noexcept {
    hankel_impl(col, row, out);
}

void peaks_surface(MutMatRef<f64> out) noexcept {
    if (out.empty() || out.rows() != out.cols()) {
        return;
    }
    const usize n = out.rows();
    const f64 step = (n > 1u) ? (6.0 / as<f64>(n - 1u)) : 0.0;
    for (usize j = 0u; j < n; ++j) {
        const f64 x = (n > 1u) ? (-3.0 + step * as<f64>(j)) : 0.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 y = (n > 1u) ? (-3.0 + step * as<f64>(i)) : 0.0;
            const f64 xm1 = 1.0 - x;
            const f64 yp1 = y + 1.0;
            const f64 term1 = 3.0 * xm1 * xm1 * keel::exp(-(x * x) - yp1 * yp1);
            const f64 term2 = -10.0 * (x / 5.0 - x * x * x - y * y * y * y * y) * keel::exp(-(x * x) - (y * y));
            const f64 xp1 = x + 1.0;
            const f64 term3 = -keel::exp(-(xp1 * xp1) - (y * y)) / 3.0;
            out(i, j) = term1 + term2 + term3;
        }
    }
}

void sphere_grid(usize n, MutMatRef<f64> x_out, MutMatRef<f64> y_out, MutMatRef<f64> z_out) noexcept {
    const usize m = n + 1u;
    if (x_out.rows() != m || x_out.cols() != m ||
        y_out.rows() != m || y_out.cols() != m ||
        z_out.rows() != m || z_out.cols() != m) {
        return;
    }
    if (n == 0u) {
        x_out.fill(0.0);
        y_out.fill(0.0);
        z_out.fill(0.0);
        return;
    }

    ArenaTemp scratch = get_scratch();
    Array<f64> cos_phi(m, 0.0, scratch.allocator());
    Array<f64> sin_phi(m, 0.0, scratch.allocator());
    Array<f64> cos_th(m, 0.0, scratch.allocator());
    Array<f64> sin_th(m, 0.0, scratch.allocator());

    const f64 n_f = as<f64>(n);
    for (usize i = 0u; i < m; ++i) {
        const f64 phi = (2.0 * as<f64>(i) - n_f) / n_f * (kPi / 2.0);
        cos_phi[i] = keel::cos(phi);
        sin_phi[i] = keel::sin(phi);
    }
    cos_phi[0] = 0.0;
    cos_phi[m - 1u] = 0.0;

    for (usize j = 0u; j < m; ++j) {
        const f64 theta = (2.0 * as<f64>(j) - n_f) / n_f * kPi;
        cos_th[j] = keel::cos(theta);
        sin_th[j] = keel::sin(theta);
    }
    sin_th[0] = 0.0;
    sin_th[m - 1u] = 0.0;

    for (usize j = 0u; j < m; ++j) {
        for (usize i = 0u; i < m; ++i) {
            x_out(i, j) = cos_phi[i] * cos_th[j] + 0.0;
            y_out(i, j) = cos_phi[i] * sin_th[j] + 0.0;
            z_out(i, j) = sin_phi[i] + 0.0;
        }
    }
}

void cylinder_grid(ArrayRef<f64> radii, usize n, MutMatRef<f64> x_out, MutMatRef<f64> y_out, MutMatRef<f64> z_out) noexcept {
    const usize rows = radii.size();
    const usize cols = n + 1u;
    if (rows == 0u ||
        x_out.rows() != rows || x_out.cols() != cols ||
        y_out.rows() != rows || y_out.cols() != cols ||
        z_out.rows() != rows || z_out.cols() != cols) {
        return;
    }

    for (usize j = 0u; j < cols; ++j) {
        const f64 theta = (n == 0u) ? 0.0 : (2.0 * kPi * as<f64>(j) / as<f64>(n));
        const f64 ct = (n == 0u || j == 0u || j == n) ? 1.0 : keel::cos(theta);
        const f64 st = (n == 0u || j == 0u || j == n) ? 0.0 : keel::sin(theta);
        for (usize i = 0u; i < rows; ++i) {
            x_out(i, j) = radii[i] * ct;
            y_out(i, j) = radii[i] * st;
            z_out(i, j) = (rows == 1u) ? 0.0 : (as<f64>(i) / as<f64>(rows - 1u));
        }
    }
}

void ellipsoid_grid(
    f64 xc,
    f64 yc,
    f64 zc,
    f64 xr,
    f64 yr,
    f64 zr,
    usize n,
    MutMatRef<f64> x_out,
    MutMatRef<f64> y_out,
    MutMatRef<f64> z_out
) noexcept {
    const usize m = n + 1u;
    if (x_out.rows() != m || x_out.cols() != m ||
        y_out.rows() != m || y_out.cols() != m ||
        z_out.rows() != m || z_out.cols() != m) {
        return;
    }
    sphere_grid(n, x_out, y_out, z_out);
    for (usize j = 0u; j < m; ++j) {
        for (usize i = 0u; i < m; ++i) {
            x_out(i, j) = xc + xr * x_out(i, j);
            y_out(i, j) = yc + yr * y_out(i, j);
            z_out(i, j) = zc + zr * z_out(i, j);
        }
    }
}

} // namespace keel::linalg
