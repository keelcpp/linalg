#pragma once

#include "keel/atomic.h"
#include "keel/core.h"
#include "keel/function_ref.h"
#include "keel/linalg.h"

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
extern "C" void _mm_pause(void);
#pragma intrinsic(_mm_pause)
#endif

namespace keel::linalg::linalg_detail {

inline constexpr u32 kMaxTeamThreads = 64u;

inline keel::Atomic<usize> g_last_gemm_threads_used{0};
inline keel::Atomic<u32> g_configured_threads{0u};

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__clang__) || defined(__GNUC__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif (defined(__clang__) || defined(__GNUC__)) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("" ::: "memory");
#endif
}

void team_yield() noexcept;

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(64) TeamBarrier {
    keel::Atomic<u32> arrived{0u};
    alignas(64) keel::Atomic<u32> sense{0u};
    u32 total = 1u;

    explicit TeamBarrier(u32 n = 1u) noexcept : total((n > 0u) ? n : 1u) {}

    void wait(u32& local_sense) noexcept {
        if (total <= 1u) return;
        const u32 next = local_sense ^ 1u;
        local_sense = next;
        if (arrived.fetch_add(1u, keel::MemoryOrder::AcqRel) + 1u == total) {
            arrived.store(0u, keel::MemoryOrder::Relaxed);
            sense.store(next, keel::MemoryOrder::Release);
            return;
        }
        u32 spins = 0u;
        while (sense.load(keel::MemoryOrder::Acquire) != next) {
            cpu_pause();
            if (++spins >= 16384u) {
                spins = 0u;
                team_yield();
            }
        }
    }
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

[[nodiscard]] bool in_parallel_team() noexcept;

void parallel_team(u32 num_threads, keel::FunctionRef<void(u32 tid, u32 nthreads, TeamBarrier& barrier)> fn) noexcept;

inline void split_range(usize total, u32 idx, u32 parts, usize& beg, usize& end) noexcept {
    if (parts == 0u || idx >= parts || total == 0) {
        beg = 0;
        end = 0;
        return;
    }
    const usize p = as<usize>(parts);
    const usize i = as<usize>(idx);
    const usize base = total / p;
    const usize rem = total % p;
    beg = i * base + ((i < rem) ? i : rem);
    end = beg + base + ((i < rem) ? 1 : 0);
}

inline void split_aligned_range(usize total, u32 idx, u32 parts, usize align, usize& beg, usize& end) noexcept {
    if (align <= 1) {
        split_range(total, idx, parts, beg, end);
        return;
    }
    const usize chunks = (total + align - 1) / align;
    usize cbeg = 0;
    usize cend = 0;
    split_range(chunks, idx, parts, cbeg, cend);
    beg = cbeg * align;
    end = cend * align;
    if (beg > total) beg = total;
    if (end > total) end = total;
}

[[nodiscard]] inline u32 effective_threads(usize work_units, usize min_units_per_thread, u32 max_cap = 0u) noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    const u32 cfg = g_configured_threads.load(keel::MemoryOrder::Relaxed);
    if (cfg == 1u) return 1u;
    if (min_units_per_thread > 0 && work_units < 2 * min_units_per_thread) return 1u;
    if (in_parallel_team()) return 1u;

    u32 avail = (cfg == 0u) ? get_num_threads() : cfg;
    if (avail <= 1u) return 1u;
    if (avail > kMaxTeamThreads) avail = kMaxTeamThreads;
    if (max_cap > 0u && max_cap < avail) avail = max_cap;
    if (min_units_per_thread > 0) {
        const usize by_work = work_units / min_units_per_thread;
        if (by_work < as<usize>(avail)) {
            avail = as<u32>(by_work);
        }
    }
    return (avail > 1u) ? avail : 1u;
#else
    (void)work_units;
    (void)min_units_per_thread;
    (void)max_cap;
    return 1u;
#endif
}

template <typename F>
inline void parallel_for(usize n, usize threshold, F&& fn, u32 max_workers = 0u) {
#if defined(KEEL_LINALG_WITH_THREADS)
    if (n == 0) return;
    const usize eff_thresh = (threshold > 0) ? threshold : 1;
    const u32 nt = effective_threads(n, eff_thresh, max_workers);
    if (nt <= 1u) {
        fn(as<usize>(0), n);
        return;
    }
    parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
        usize beg = 0;
        usize end = 0;
        split_range(n, tid, actual_nt, beg, end);
        if (beg < end) {
            fn(beg, end);
        }
    });
#else
    (void)threshold;
    (void)max_workers;
    if (n > 0) {
        fn(as<usize>(0), n);
    }
#endif
}

template <typename T>
[[nodiscard]] inline usize scalar_ops_weight() noexcept {
    if constexpr (ComplexScalar<T>) {
        return (sizeof(RealOf<T>) == 4) ? 4 : 8;
    } else {
        return (sizeof(T) == 4) ? 1 : 2;
    }
}

[[nodiscard]] inline usize saturating_mul(usize a, usize b) noexcept {
    if (a == 0 || b == 0) return 0;
    const usize max_val = keel::Limits<usize>::kMax;
    if (a > max_val / b) return max_val;
    return a * b;
}

template <typename T>
[[nodiscard]] inline usize gemm_work_units(usize m, usize n, usize k) noexcept {
    return saturating_mul(scalar_ops_weight<T>(), saturating_mul(m, saturating_mul(n, k)));
}

inline void choose_2d_grid(u32 max_threads, usize m_tiles, usize n_tiles, usize /*m*/, usize /*n*/,
                           u32& tm, u32& tn) noexcept {
    tm = 1u;
    tn = 1u;
    if (max_threads <= 1u || m_tiles == 0 || n_tiles == 0) return;

    u32 best_prod = 1u;
    usize best_cost = keel::Limits<usize>::kMax;
    const u32 max_tm = (m_tiles < as<usize>(max_threads)) ? as<u32>(m_tiles) : max_threads;
    const u32 max_tn = (n_tiles < as<usize>(max_threads)) ? as<u32>(n_tiles) : max_threads;

    for (u32 ctm = 1u; ctm <= max_tm; ++ctm) {
        u32 ctn = max_threads / ctm;
        if (ctn > max_tn) ctn = max_tn;
        if (ctn == 0u) continue;
        const u32 prod = ctm * ctn;
        const usize mt_max = (m_tiles + as<usize>(ctm) - 1) / as<usize>(ctm);
        const usize nt_max = (n_tiles + as<usize>(ctn) - 1) / as<usize>(ctn);
        const usize cost = mt_max * (nt_max * 4 + 2);
        if (prod > best_prod || (prod == best_prod && cost < best_cost)) {
            best_prod = prod;
            best_cost = cost;
            tm = ctm;
            tn = ctn;
        }
    }
}

template <typename T>
[[nodiscard]] inline T linalg_min(T a, T b) noexcept {
    return (a < b) ? a : b;
}

template <typename T>
[[nodiscard]] inline T linalg_max(T a, T b) noexcept {
    return (a > b) ? a : b;
}

/// Fused permute + forward/backward triangular solve for small complex LU (1 <= n <= 8).
/// LU is n x n column-major with unit lower L and upper U; inv_diag[k] = 1 / U[k, k];
/// perm[i] is the source row index in B for permuted row i.
void solve_lu_tiny_complex(usize n, usize nrhs, const c64* LU, const c64* inv_diag, const usize* perm,
                           const c64* B, usize ldb, c64* X, usize ldx) noexcept;

/// Returns padded leading dimension for K x K secular delta matrix (avoids 4 KB L1 aliasing).
[[nodiscard]] inline usize secular_ld(usize K) noexcept {
    usize ld = (K + usize{7}) & ~usize{7};
    if ((ld & usize{63}) == usize{0}) ld += usize{8};
    return (ld > usize{0}) ? ld : usize{8};
}

#if defined(KEEL_LINALG_WITH_HIGHWAY)
/// Highway SIMD unblocked Cholesky panel factorization (n <= 64).
usize potf2_highway_f32(MatrixUplo uplo, usize n, f32* A, usize lda) noexcept;
usize potf2_highway_f64(MatrixUplo uplo, usize n, f64* A, usize lda) noexcept;

/// Highway SIMD secular solvers + Gu-Eisenstat z_hat + UM/VM builders.
/// `work_f64` must have length >= K * secular_ld(K) + 3 * K.
void secular_trid_um_highway_f32(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, f32* d_final, f32* UM,
                                 f64* work_f64) noexcept;
void secular_trid_um_highway_f64(usize K, f64 rho, f64 orgnrm, const f64* d, const f64* z, f64* d_final, f64* UM,
                                 f64* work_f64) noexcept;
void secular_svd_uvm_highway_f32(usize K, f64 orgnrm, const f64* ds, const f64* z, f32* s_final, f32* UM, f32* VM,
                                 f64* work_f64) noexcept;
void secular_svd_uvm_highway_f64(usize K, f64 orgnrm, const f64* ds, const f64* z, f64* s_final, f64* UM, f64* VM,
                                 f64* work_f64) noexcept;

/// Highway SIMD 3x3 Householder reflector application from right/left (for Hessenberg / QZ sweeps).
void larfx3_right_highway_f32(usize m, f32* col0, f32* col1, f32* col2, f32 tau, f32 v0, f32 v1, f32 v2) noexcept;
void larfx3_right_highway_f64(usize m, f64* col0, f64* col1, f64* col2, f64 tau, f64 v0, f64 v1, f64 v2) noexcept;
void larfx3_left_highway_f32(usize ncols, f32* row_base, usize ldm, f32 tau, f32 v0, f32 v1, f32 v2) noexcept;
void larfx3_left_highway_f64(usize ncols, f64* row_base, usize ldm, f64 tau, f64 v0, f64 v1, f64 v2) noexcept;
void zlarfx2_left_highway_c32(usize ncols, c32* row_base, usize ldm, f32 c, c32 s) noexcept;
void zlarfx2_left_highway_c64(usize ncols, c64* row_base, usize ldm, f64 c, c64 s) noexcept;
void zlaqr5_slab_highway_c32(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges,
                             const c32* sh1, const c32* sh2, usize* pos, bool* started, bool& all_started, c32* H_w,
                             c32* Q_w) noexcept;
void zlaqr5_slab_highway_c64(usize bdim, usize cur, usize win_end, usize l, usize p, usize m_bulges,
                             const c64* sh1, const c64* sh2, usize* pos, bool* started, bool& all_started, c64* H_w,
                             c64* Q_w) noexcept;
#endif

} // namespace keel::linalg::linalg_detail

namespace keel::linalg {
using namespace blas;
using namespace lapack;
} // namespace keel::linalg

