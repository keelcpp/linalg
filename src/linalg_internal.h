#pragma once

#include "keel/atomic.h"
#include "keel/core.h"
#include "keel/linalg.h"

#if defined(KEEL_LINALG_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

namespace keel::linalg::linalg_detail {

inline keel::Atomic<usize> g_last_gemm_threads_used{0};
inline keel::Atomic<u32> g_configured_threads{1u};

template <typename F>
inline void parallel_for(usize n, usize threshold, F&& fn, u32 max_workers = 0) {
#if defined(KEEL_LINALG_WITH_THREADS)
    if (n == 0) return;
    const u32 cfg = g_configured_threads.load(keel::MemoryOrder::Relaxed);
    if (cfg == 1u) {
        fn(as<usize>(0), n);
        return;
    }
    u32 eff = cfg;
    if (max_workers > 0u) {
        eff = (cfg == 0u || max_workers < cfg) ? max_workers : cfg;
    }
    keel::parallel_for(n, threshold, keel::forward<F>(fn), eff);
#else
    (void)threshold;
    (void)max_workers;
    if (n > 0) {
        fn(as<usize>(0), n);
    }
#endif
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

} // namespace keel::linalg::linalg_detail
