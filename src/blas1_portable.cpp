#include "keel/linalg.h"
#include "keel/math.h"
#include "blas1_scalar.h"
#include "linalg_internal.h"

namespace keel::linalg::blas {

namespace {

template <typename T>
[[nodiscard]] constexpr usize blas1_elem_align() noexcept {
    return (64 / sizeof(T) >= 8) ? (64 / sizeof(T)) : 8;
}

template <typename T>
[[nodiscard]] inline bool blas1_disjoint(const T* x, const T* y, usize n) noexcept {
    const usize xb = reinterpret_cast<usize>(x);
    const usize xe = reinterpret_cast<usize>(x + n);
    const usize yb = reinterpret_cast<usize>(y);
    const usize ye = reinterpret_cast<usize>(y + n);
    return (xe <= yb) || (ye <= xb);
}

constexpr usize kBlas1MinBytes1Vec = 524288;
constexpr usize kBlas1MinBytes2Vec = 786432;

} // namespace

template <LinalgScalar T>
void swap(usize n, T* x, T* y) noexcept {
    if (n == 0 || x == y) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::swap_unit(n, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::swap_unit(end - beg, x + beg, y + beg);
    });
}

template <LinalgScalar T>
void copy(usize n, const T* x, T* y) noexcept {
    if (n == 0 || x == y) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::copy_unit(n, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::copy_unit(end - beg, x + beg, y + beg);
    });
}

template <LinalgScalar T>
void scal(usize n, T alpha, T* x) noexcept {
    if (n == 0 || alpha == T(1)) return;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) {
        blas1_scalar::scal_unit(n, alpha, x);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::scal_unit(end - beg, alpha, x + beg);
    });
}

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x) noexcept {
    if (n == 0 || alpha == RealOf<C>(1)) return;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(C));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) {
        blas1_scalar::scal_unit(n, alpha, x);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) blas1_scalar::scal_unit(end - beg, alpha, x + beg);
    });
}

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, T* y) noexcept {
    if (n == 0 || alpha == T(0)) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt =
        (x == y || blas1_disjoint(x, y, n)) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::axpy_unit(n, alpha, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::axpy_unit(end - beg, alpha, x + beg, y + beg);
    });
}

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, C* y) noexcept {
    if (n == 0 || alpha == C(RealOf<C>(0), RealOf<C>(0))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt =
        (x == y || blas1_disjoint(x, y, n)) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::axpyc_unit(n, alpha, x, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) blas1_scalar::axpyc_unit(end - beg, alpha, x + beg, y + beg);
    });
}

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, ScalarOf<T> beta, T* y) noexcept {
    if (n == 0 || (alpha == T(0) && beta == T(1))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt =
        (x == y || blas1_disjoint(x, y, n)) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::axpby_unit(n, alpha, x, beta, y);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::axpby_unit(end - beg, alpha, x + beg, beta, y + beg);
    });
}

template <RealScalar R>
R dot(usize n, const R* x, const R* y) noexcept {
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(R));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return blas1_scalar::dot_unit(n, x, y);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<R>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::dot_unit(end - beg, x + beg, y + beg);
    });
    R total = R(0);
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

f64 dsdot(usize n, const f32* x, const f32* y) noexcept {
    if (n == 0) return 0.0;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(f32));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return blas1_scalar::dsdot_unit(n, x, y);
    f64 partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<f32>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::dsdot_unit(end - beg, x + beg, y + beg);
    });
    f64 total = 0.0;
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <ComplexScalar C>
C dotc(usize n, const C* x, const C* y) noexcept {
    using R = RealOf<C>;
    if (n == 0) return C(R(0), R(0));
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return blas1_scalar::dot_complex_unit<C, true>(n, x, y);
    C partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::dot_complex_unit<C, true>(end - beg, x + beg, y + beg);
    });
    C total(R(0), R(0));
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <ComplexScalar C>
C dotu(usize n, const C* x, const C* y) noexcept {
    using R = RealOf<C>;
    if (n == 0) return C(R(0), R(0));
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec);
    if (nt <= 1u) return blas1_scalar::dot_complex_unit<C, false>(n, x, y);
    C partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::dot_complex_unit<C, false>(end - beg, x + beg, y + beg);
    });
    C total(R(0), R(0));
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <LinalgScalar T>
RealOf<T> nrm2(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return blas1_scalar::nrm2_unit(n, x);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::nrm2_unit(end - beg, x + beg);
    });
    R total_scale = R(0);
    R total_ssq = R(1);
    bool has_inf = false;
    for (u32 t = 0u; t < used_nt; ++t) {
        const R v = partials[t];
        if (keel::is_nan(v)) return Limits<R>::quiet_nan();
        if (keel::is_inf(v)) {
            has_inf = true;
        } else if (v > R(0)) {
            blas1_scalar::combine_ssq(total_scale, total_ssq, v, R(1));
        }
    }
    if (has_inf) return Limits<R>::infinity();
    if (total_scale == R(0)) return R(0);
    return total_scale * keel::sqrt(total_ssq);
}

template <LinalgScalar T>
RealOf<T> asum(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return blas1_scalar::asum_unit(n, x);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::asum_unit(end - beg, x + beg);
    });
    R total = R(0);
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <LinalgScalar T>
RealOf<T> sum(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n == 0) return R(0);
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return blas1_scalar::sum_unit(n, x);
    R partials[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) partials[tid] = blas1_scalar::sum_unit(end - beg, x + beg);
    });
    R total = R(0);
    for (u32 t = 0u; t < used_nt; ++t) total += partials[t];
    return total;
}

template <LinalgScalar T>
usize iamax(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n <= 1) return 0;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return blas1_scalar::iamax_unit(n, x);
    usize best_idxs[linalg_detail::kMaxTeamThreads]{};
    R best_vals[linalg_detail::kMaxTeamThreads]{};
    bool valid_chunks[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) {
            const usize gi = beg + blas1_scalar::iamax_unit(end - beg, x + beg);
            best_idxs[tid] = gi;
            best_vals[tid] = blas1_scalar::norm1(x[gi]);
            valid_chunks[tid] = true;
        }
    });
    R best_val = blas1_scalar::norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (u32 t = 0u; t < used_nt; ++t) {
        if (!valid_chunks[t]) continue;
        const R cv = best_vals[t];
        if (keel::is_nan(cv)) return blas1_scalar::iamax_unit(n, x);
        if (cv > best_val) {
            best_val = cv;
            best_idx = best_idxs[t];
        }
    }
    return best_idx;
}

template <LinalgScalar T>
usize iamin(usize n, const T* x) noexcept {
    using R = RealOf<T>;
    if (n <= 1) return 0;
    const usize bytes = linalg_detail::saturating_mul(n, sizeof(T));
    const u32 nt = linalg_detail::effective_threads(bytes, kBlas1MinBytes1Vec);
    if (nt <= 1u) return blas1_scalar::iamin_unit(n, x);
    usize best_idxs[linalg_detail::kMaxTeamThreads]{};
    R best_vals[linalg_detail::kMaxTeamThreads]{};
    bool valid_chunks[linalg_detail::kMaxTeamThreads]{};
    u32 used_nt = 1u;
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        if (tid == 0u) used_nt = actual_nt;
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) {
            const usize gi = beg + blas1_scalar::iamin_unit(end - beg, x + beg);
            best_idxs[tid] = gi;
            best_vals[tid] = blas1_scalar::norm1(x[gi]);
            valid_chunks[tid] = true;
        }
    });
    R best_val = blas1_scalar::norm1(x[0]);
    if (keel::is_nan(best_val)) return 0;
    usize best_idx = 0;
    for (u32 t = 0u; t < used_nt; ++t) {
        if (!valid_chunks[t]) continue;
        const R cv = best_vals[t];
        if (keel::is_nan(cv)) return blas1_scalar::iamin_unit(n, x);
        if (cv < best_val) {
            best_val = cv;
            best_idx = best_idxs[t];
        }
    }
    return best_idx;
}

template <LinalgScalar T>
void rot(usize n, T* x, T* y, RealOf<T> c, T s) noexcept {
    if (n == 0 || (c == RealOf<T>(1) && s == T(0))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(T));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::rot_unit(n, x, y, c, s);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<T>(), beg, end);
        if (beg < end) blas1_scalar::rot_unit(end - beg, x + beg, y + beg, c, s);
    });
}

template <ComplexScalar C>
void rot(usize n, C* x, C* y, RealOf<C> c, RealOf<C> s) noexcept {
    if (n == 0 || (c == RealOf<C>(1) && s == RealOf<C>(0))) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(C));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::rot_unit(n, x, y, c, s);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<C>(), beg, end);
        if (beg < end) blas1_scalar::rot_unit(end - beg, x + beg, y + beg, c, s);
    });
}

template <RealScalar R>
void rotm(usize n, R* x, R* y, const R* param) noexcept {
    if (n == 0 || param == nullptr || param[0] == R(-2)) return;
    const usize bytes = linalg_detail::saturating_mul(n, 2 * sizeof(R));
    const u32 nt = blas1_disjoint(x, y, n) ? linalg_detail::effective_threads(bytes, kBlas1MinBytes2Vec) : 1u;
    if (nt <= 1u) {
        blas1_scalar::rotm_unit(n, x, y, param);
        return;
    }
    linalg_detail::parallel_team(nt, [&](u32 tid, u32 actual_nt, linalg_detail::TeamBarrier&) noexcept {
        usize beg = 0, end = 0;
        linalg_detail::split_aligned_range(n, tid, actual_nt, blas1_elem_align<R>(), beg, end);
        if (beg < end) blas1_scalar::rotm_unit(end - beg, x + beg, y + beg, param);
    });
}

template void swap<f32>(usize, f32*, f32*) noexcept;
template void swap<f64>(usize, f64*, f64*) noexcept;
template void swap<c32>(usize, c32*, c32*) noexcept;
template void swap<c64>(usize, c64*, c64*) noexcept;

template void copy<f32>(usize, const f32*, f32*) noexcept;
template void copy<f64>(usize, const f64*, f64*) noexcept;
template void copy<c32>(usize, const c32*, c32*) noexcept;
template void copy<c64>(usize, const c64*, c64*) noexcept;

template void scal<f32>(usize, f32, f32*) noexcept;
template void scal<f64>(usize, f64, f64*) noexcept;
template void scal<c32>(usize, c32, c32*) noexcept;
template void scal<c64>(usize, c64, c64*) noexcept;
template void scal<c32>(usize, f32, c32*) noexcept;
template void scal<c64>(usize, f64, c64*) noexcept;

template void axpy<f32>(usize, f32, const f32*, f32*) noexcept;
template void axpy<f64>(usize, f64, const f64*, f64*) noexcept;
template void axpy<c32>(usize, c32, const c32*, c32*) noexcept;
template void axpy<c64>(usize, c64, const c64*, c64*) noexcept;

template void axpyc<c32>(usize, c32, const c32*, c32*) noexcept;
template void axpyc<c64>(usize, c64, const c64*, c64*) noexcept;

template void axpby<f32>(usize, f32, const f32*, f32, f32*) noexcept;
template void axpby<f64>(usize, f64, const f64*, f64, f64*) noexcept;
template void axpby<c32>(usize, c32, const c32*, c32, c32*) noexcept;
template void axpby<c64>(usize, c64, const c64*, c64, c64*) noexcept;

template f32 dot<f32>(usize, const f32*, const f32*) noexcept;
template f64 dot<f64>(usize, const f64*, const f64*) noexcept;

template c32 dotc<c32>(usize, const c32*, const c32*) noexcept;
template c64 dotc<c64>(usize, const c64*, const c64*) noexcept;

template c32 dotu<c32>(usize, const c32*, const c32*) noexcept;
template c64 dotu<c64>(usize, const c64*, const c64*) noexcept;

template f32 nrm2<f32>(usize, const f32*) noexcept;
template f64 nrm2<f64>(usize, const f64*) noexcept;
template f32 nrm2<c32>(usize, const c32*) noexcept;
template f64 nrm2<c64>(usize, const c64*) noexcept;

template f32 asum<f32>(usize, const f32*) noexcept;
template f64 asum<f64>(usize, const f64*) noexcept;
template f32 asum<c32>(usize, const c32*) noexcept;
template f64 asum<c64>(usize, const c64*) noexcept;

template f32 sum<f32>(usize, const f32*) noexcept;
template f64 sum<f64>(usize, const f64*) noexcept;
template f32 sum<c32>(usize, const c32*) noexcept;
template f64 sum<c64>(usize, const c64*) noexcept;

template usize iamax<f32>(usize, const f32*) noexcept;
template usize iamax<f64>(usize, const f64*) noexcept;
template usize iamax<c32>(usize, const c32*) noexcept;
template usize iamax<c64>(usize, const c64*) noexcept;

template usize iamin<f32>(usize, const f32*) noexcept;
template usize iamin<f64>(usize, const f64*) noexcept;
template usize iamin<c32>(usize, const c32*) noexcept;
template usize iamin<c64>(usize, const c64*) noexcept;

template void rot<f32>(usize, f32*, f32*, f32, f32) noexcept;
template void rot<f64>(usize, f64*, f64*, f64, f64) noexcept;
template void rot<c32>(usize, c32*, c32*, f32, c32) noexcept;
template void rot<c64>(usize, c64*, c64*, f64, c64) noexcept;
template void rot<c32>(usize, c32*, c32*, f32, f32) noexcept;
template void rot<c64>(usize, c64*, c64*, f64, f64) noexcept;

template void rotm<f32>(usize, f32*, f32*, const f32*) noexcept;
template void rotm<f64>(usize, f64*, f64*, const f64*) noexcept;

} // namespace keel::linalg::blas
