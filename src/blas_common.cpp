#include "keel/linalg.h"
#include "keel/arena.h"
#include "keel/fs.h"
#include "keel/math.h"
#include "keel/number.h"
#include "keel/string.h"
#include "keel/sysinfo.h"
#include "blas1_scalar.h"
#include "linalg_internal.h"

#if defined(KEEL_LINALG_WITH_THREADS)
#include "keel/sync.h"
#include "keel/thread.h"
#include "keel/thread_pool.h"
#include "keel/time.h"
#endif

namespace keel::linalg {
using namespace blas;
using namespace lapack;


namespace linalg_detail {

#if defined(KEEL_LINALG_WITH_THREADS)
namespace {

thread_local bool t_in_parallel_team = false;

struct InTeamGuard {
    bool prev = false;
    InTeamGuard() noexcept : prev(t_in_parallel_team) { t_in_parallel_team = true; }
    ~InTeamGuard() noexcept { t_in_parallel_team = prev; }
};

[[nodiscard]] inline StringRef trim_ascii(StringRef s) noexcept {
    usize b = 0;
    usize e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

[[nodiscard]] u32 detect_physical_cores() noexcept {
    static keel::Atomic<u32> s_cached{0u};
    const u32 cached = s_cached.load(keel::MemoryOrder::Acquire);
    if (cached != 0u) return cached;

    u32 logical = keel::hardware_concurrency();
    if (logical == 0u) logical = 1u;
    u32 phys = logical;

    if (keel::sys_os_name() == "Linux") {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        auto txt_res = keel::fs_read_text("/proc/cpuinfo", scratch.allocator());
        if (txt_res.is_ok()) {
            const keel::String& txt = txt_res.value();
            const usize len = txt.size();
            u64 seen_keys[512]{};
            u32 unique_cores = 0u;
            u32 cur_phys = 0u;
            u32 cur_core = 0u;
            bool has_core = false;

            auto commit_stanza = [&]() noexcept {
                if (!has_core) return;
                const u64 key = (as<u64>(cur_phys) << 32) | as<u64>(cur_core);
                bool found = false;
                for (u32 i = 0u; i < unique_cores; ++i) {
                    if (seen_keys[i] == key) {
                        found = true;
                        break;
                    }
                }
                if (!found && unique_cores < 512u) {
                    seen_keys[unique_cores++] = key;
                }
                cur_phys = 0u;
                cur_core = 0u;
                has_core = false;
            };

            usize pos = 0;
            while (pos < len) {
                usize nl = pos;
                while (nl < len && txt[nl] != '\n') ++nl;
                const StringRef line = txt.as_ref().substr(pos, nl - pos);
                pos = (nl < len) ? (nl + 1) : len;

                usize colon = 0;
                bool has_colon = false;
                for (usize i = 0; i < line.size(); ++i) {
                    if (line[i] == ':') {
                        colon = i;
                        has_colon = true;
                        break;
                    }
                }
                if (!has_colon) continue;
                const StringRef key = trim_ascii(line.substr(0, colon));
                const StringRef val = trim_ascii(line.substr(colon + 1, line.size() - colon - 1));
                if (key == "processor") {
                    commit_stanza();
                } else if (key == "physical id") {
                    auto p = keel::parse_u64(val);
                    if (p.is_ok()) cur_phys = as<u32>(p.value());
                } else if (key == "core id") {
                    auto p = keel::parse_u64(val);
                    if (p.is_ok()) {
                        cur_core = as<u32>(p.value());
                        has_core = true;
                    }
                }
            }
            commit_stanza();
            if (unique_cores > 0u) {
                phys = linalg_min(logical, unique_cores);
            }
        }

        if (phys == logical && logical >= 2u) {
            auto sib_res = keel::fs_read_text("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list",
                                              scratch.allocator());
            if (sib_res.is_ok()) {
                const keel::String& sib = sib_res.value();
                bool has_smt = false;
                for (usize i = 0; i < sib.size(); ++i) {
                    if (sib[i] == ',' || sib[i] == '-') {
                        has_smt = true;
                        break;
                    }
                }
                if (has_smt) {
                    phys = logical / 2u;
                    if (phys == 0u) phys = 1u;
                }
            }
        }
    }

    if (phys == 0u) phys = 1u;
    u32 expected = 0u;
    if (!s_cached.compare_exchange_strong(expected, phys, keel::MemoryOrder::AcqRel, keel::MemoryOrder::Acquire)) {
        return expected;
    }
    return phys;
}

class LinalgTeamPool {
public:
    static constexpr u64 kSpinWindowNs = 2000000ULL;

    struct WorkerArg {
        LinalgTeamPool* pool = nullptr;
        u32 worker_id = 0u;
        u64 init_epoch = 0ULL;
    };

    LinalgTeamPool() noexcept = default;

    ~LinalgTeamPool() noexcept {
        m_shutdown.store(1u, keel::MemoryOrder::SeqCst);
        const u64 next_seq = m_seq + 1ULL;
        m_seq = next_seq;
        m_state.store(next_seq << 8, keel::MemoryOrder::SeqCst);
        {
            keel::LockGuard<keel::Mutex> lk(m_park_mu);
            m_cv_start.notify_all();
        }
        for (u32 i = 0u; i < m_spawned_workers; ++i) {
            if (m_workers[i].joinable()) {
                m_workers[i].join();
            }
        }
    }

    LinalgTeamPool(const LinalgTeamPool&) = delete;
    LinalgTeamPool& operator=(const LinalgTeamPool&) = delete;

    void run(u32 num_threads, keel::FunctionRef<void(u32, u32, TeamBarrier&)> fn) noexcept {
        if (num_threads <= 1u || t_in_parallel_team) {
            TeamBarrier single(1u);
            fn(0u, 1u, single);
            return;
        }
        if (!m_submit_mu.try_lock()) {
            TeamBarrier single(1u);
            fn(0u, 1u, single);
            return;
        }

        const u32 req = (num_threads <= kMaxTeamThreads) ? num_threads : kMaxTeamThreads;
        const u32 want_bg = req - 1u;
        const u64 cur_seq = m_seq;

        while (m_spawned_workers < want_bg && (m_spawned_workers + 1u) < kMaxTeamThreads) {
            const u32 idx = m_spawned_workers;
            WorkerArg* warg = &m_args[idx];
            warg->pool = this;
            warg->worker_id = idx + 1u;
            warg->init_epoch = cur_seq;
            auto spawned = keel::Thread::spawn([warg]() noexcept { warg->pool->worker_loop(warg); }, "keel-la");
            if (!spawned.is_ok()) break;
            m_workers[idx] = keel::move(spawned.value());
            ++m_spawned_workers;
        }

        const u32 k = linalg_min(req, m_spawned_workers + 1u);
        if (k <= 1u) {
            m_submit_mu.unlock();
            TeamBarrier single(1u);
            fn(0u, 1u, single);
            return;
        }

        TeamBarrier barrier(k);
        m_task_fn = fn;
        m_task_barrier = &barrier;
        m_remaining.store(k - 1u, keel::MemoryOrder::Relaxed);
        m_caller_sleeping.store(0u, keel::MemoryOrder::Relaxed);

        const u64 next_seq = cur_seq + 1ULL;
        m_seq = next_seq;
        m_state.store((next_seq << 8) | as<u64>(k), keel::MemoryOrder::SeqCst);
        if (m_sleeping_workers.load(keel::MemoryOrder::SeqCst) > 0u) {
            keel::LockGuard<keel::Mutex> lk(m_park_mu);
            m_cv_start.notify_all();
        }

        {
            InTeamGuard guard;
            fn(0u, k, barrier);
        }

        for (u32 spin = 0u; spin < 16384u; ++spin) {
            if (m_remaining.load(keel::MemoryOrder::Acquire) == 0u) break;
            cpu_pause();
        }

        if (m_remaining.load(keel::MemoryOrder::Acquire) != 0u) {
            m_caller_sleeping.store(1u, keel::MemoryOrder::SeqCst);
            {
                keel::LockGuard<keel::Mutex> lk(m_park_mu);
                while (m_remaining.load(keel::MemoryOrder::SeqCst) != 0u) {
                    m_cv_done.wait(m_park_mu);
                }
            }
            m_caller_sleeping.store(0u, keel::MemoryOrder::Relaxed);
        }

        m_task_fn = nullptr;
        m_task_barrier = nullptr;
        m_submit_mu.unlock();
    }

private:
    void worker_loop(const WorkerArg* warg) noexcept {
        const u32 id = warg->worker_id;
        u64 seen_epoch = warg->init_epoch;

        for (;;) {
            u64 spin_start_ns = 0ULL;
            u32 check_div = 0u;
            u64 cur_state = 0ULL;
            bool woke = false;

            for (;;) {
                if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;
                cur_state = m_state.load(keel::MemoryOrder::Acquire);
                const u64 cur_ep = cur_state >> 8;
                if (cur_ep != seen_epoch) {
                    seen_epoch = cur_ep;
                    woke = true;
                    break;
                }
                cpu_pause();
                if ((++check_div & 255u) == 0u) {
                    const u64 now = keel::monotonic_ns();
                    if (spin_start_ns == 0ULL) {
                        spin_start_ns = now;
                    } else if (now - spin_start_ns >= kSpinWindowNs) {
                        break;
                    }
                }
            }

            if (!woke) {
                m_sleeping_workers.fetch_add(1u, keel::MemoryOrder::SeqCst);
                {
                    keel::LockGuard<keel::Mutex> lk(m_park_mu);
                    while (m_shutdown.load(keel::MemoryOrder::Acquire) == 0u) {
                        cur_state = m_state.load(keel::MemoryOrder::SeqCst);
                        if ((cur_state >> 8) != seen_epoch) break;
                        m_cv_start.wait(m_park_mu);
                    }
                }
                m_sleeping_workers.fetch_sub(1u, keel::MemoryOrder::Relaxed);
                if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;
                seen_epoch = cur_state >> 8;
            }

            if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;

            const u32 active = as<u32>(cur_state & 0xFFULL);
            if (id < active) {
                InTeamGuard guard;
                m_task_fn(id, active, *m_task_barrier);
                if (m_remaining.fetch_sub(1u, keel::MemoryOrder::SeqCst) == 1u) {
                    if (m_caller_sleeping.load(keel::MemoryOrder::SeqCst) != 0u) {
                        keel::LockGuard<keel::Mutex> lk(m_park_mu);
                        m_cv_done.notify_one();
                    }
                }
            }
        }
    }

    keel::Mutex m_submit_mu{};
    keel::Mutex m_park_mu{};
    keel::CondVar m_cv_start{};
    keel::CondVar m_cv_done{};

    keel::Atomic<u64> m_state{0ULL};
    keel::Atomic<u32> m_remaining{0u};
    keel::Atomic<u32> m_sleeping_workers{0u};
    keel::Atomic<u32> m_caller_sleeping{0u};
    keel::Atomic<u32> m_shutdown{0u};

    keel::FunctionRef<void(u32, u32, TeamBarrier&)> m_task_fn{};
    TeamBarrier* m_task_barrier = nullptr;
    u64 m_seq = 0ULL;

    keel::Thread m_workers[kMaxTeamThreads]{};
    WorkerArg m_args[kMaxTeamThreads]{};
    u32 m_spawned_workers = 0u;
};

[[nodiscard]] inline LinalgTeamPool& global_team_pool() noexcept {
    static LinalgTeamPool s_pool;
    return s_pool;
}

} // namespace
#endif // KEEL_LINALG_WITH_THREADS

void team_yield() noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    keel::thread_yield();
#endif
}

bool in_parallel_team() noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    return t_in_parallel_team;
#else
    return false;
#endif
}

void parallel_team(u32 num_threads, keel::FunctionRef<void(u32 tid, u32 nthreads, TeamBarrier& barrier)> fn) noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    global_team_pool().run(num_threads, fn);
#else
    (void)num_threads;
    TeamBarrier single(1u);
    fn(0u, 1u, single);
#endif
}

} // namespace linalg_detail

void set_num_threads(u32 num_threads) noexcept {
    linalg_detail::g_configured_threads.store(num_threads, MemoryOrder::Relaxed);
}

u32 get_num_threads() noexcept {
#if defined(KEEL_LINALG_WITH_THREADS)
    const u32 cfg = linalg_detail::g_configured_threads.load(MemoryOrder::Relaxed);
    return (cfg == 0u) ? linalg_detail::detect_physical_cores() : cfg;
#else
    return 1u;
#endif
}

usize last_gemm_threads_used() noexcept {
    return linalg_detail::g_last_gemm_threads_used.load();
}

namespace blas {

// ============================================================================
// BLAS Level 1: Strided Dispatch & Givens Generators
// ============================================================================

template <LinalgScalar T>
void swap(usize n, T* x, isize incx, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { swap(n, x, y); return; }
    blas1_scalar::swap_strided(n, x, incx, y, incy);
}

template <LinalgScalar T>
void copy(usize n, const T* x, isize incx, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { copy(n, x, y); return; }
    blas1_scalar::copy_strided(n, x, incx, y, incy);
}

template <LinalgScalar T>
void scal(usize n, T alpha, T* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

template <ComplexScalar C>
void scal(usize n, RealOf<C> alpha, C* x, isize incx) noexcept {
    if (incx == 1) { scal(n, alpha, x); return; }
    blas1_scalar::scal_strided(n, alpha, x, incx);
}

template <LinalgScalar T>
void axpy(usize n, ScalarOf<T> alpha, const T* x, isize incx, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpy(n, alpha, x, y); return; }
    blas1_scalar::axpy_strided(n, alpha, x, incx, y, incy);
}

template <ComplexScalar C>
void axpyc(usize n, ScalarOf<C> alpha, const C* x, isize incx, C* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpyc(n, alpha, x, y); return; }
    blas1_scalar::axpyc_strided(n, alpha, x, incx, y, incy);
}

template <LinalgScalar T>
void axpby(usize n, ScalarOf<T> alpha, const T* x, isize incx, ScalarOf<T> beta, T* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) { axpby(n, alpha, x, beta, y); return; }
    blas1_scalar::axpby_strided(n, alpha, x, incx, beta, y, incy);
}

template <RealScalar R>
R dot(usize n, const R* x, isize incx, const R* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dot(n, x, y);
    return blas1_scalar::dot_strided(n, x, incx, y, incy);
}

f64 dsdot(usize n, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dsdot(n, x, y);
    return blas1_scalar::dsdot_strided(n, x, incx, y, incy);
}

f32 sdsdot(usize n, f32 sb, const f32* x, const f32* y) noexcept {
    return as<f32>(as<f64>(sb) + dsdot(n, x, y));
}

f32 sdsdot(usize n, f32 sb, const f32* x, isize incx, const f32* y, isize incy) noexcept {
    return as<f32>(as<f64>(sb) + dsdot(n, x, incx, y, incy));
}

template <ComplexScalar C>
C dotc(usize n, const C* x, isize incx, const C* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotc(n, x, y);
    return blas1_scalar::dot_complex_strided<C, true>(n, x, incx, y, incy);
}

template <ComplexScalar C>
C dotu(usize n, const C* x, isize incx, const C* y, isize incy) noexcept {
    if (incx == 1 && incy == 1) return dotu(n, x, y);
    return blas1_scalar::dot_complex_strided<C, false>(n, x, incx, y, incy);
}

template <LinalgScalar T>
RealOf<T> nrm2(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return nrm2(n, x);
    return blas1_scalar::nrm2_strided(n, x, incx);
}

template <LinalgScalar T>
RealOf<T> asum(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return asum(n, x);
    return blas1_scalar::asum_strided(n, x, incx);
}

template <LinalgScalar T>
RealOf<T> sum(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return sum(n, x);
    return blas1_scalar::sum_strided(n, x, incx);
}

template <LinalgScalar T>
usize iamax(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return iamax(n, x);
    return blas1_scalar::iamax_strided(n, x, incx);
}

template <LinalgScalar T>
usize iamin(usize n, const T* x, isize incx) noexcept {
    if (incx == 1) return iamin(n, x);
    return blas1_scalar::iamin_strided(n, x, incx);
}

template <LinalgScalar T>
RealOf<T> amax(usize n, const T* x) noexcept {
    return (n == 0) ? RealOf<T>{0} : blas1_scalar::norm1(x[iamax(n, x)]);
}

template <LinalgScalar T>
RealOf<T> amax(usize n, const T* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return RealOf<T>{0};
    return blas1_scalar::norm1(x[as<isize>(iamax(n, x, incx)) * incx]);
}

template <LinalgScalar T>
RealOf<T> amin(usize n, const T* x) noexcept {
    return (n == 0) ? RealOf<T>{0} : blas1_scalar::norm1(x[iamin(n, x)]);
}

template <LinalgScalar T>
RealOf<T> amin(usize n, const T* x, isize incx) noexcept {
    if (n == 0 || incx <= 0) return RealOf<T>{0};
    return blas1_scalar::norm1(x[as<isize>(iamin(n, x, incx)) * incx]);
}

template <RealScalar R>
void rotg(R& a, R& b, R& c, R& s) noexcept {
    blas1_scalar::rotg_real(a, b, c, s);
}

template <ComplexScalar C>
void rotg(C& a, C b, RealOf<C>& c, C& s) noexcept {
    blas1_scalar::rotg_complex(a, b, c, s);
}

template <LinalgScalar T>
void rot(usize n, T* x, isize incx, T* y, isize incy, RealOf<T> c, T s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

template <ComplexScalar C>
void rot(usize n, C* x, isize incx, C* y, isize incy, RealOf<C> c, RealOf<C> s) noexcept {
    if (incx == 1 && incy == 1) { rot(n, x, y, c, s); return; }
    blas1_scalar::rot_strided(n, x, incx, y, incy, c, s);
}

template <RealScalar R>
void rotmg(R& d1, R& d2, R& x1, R y1, R* param) noexcept {
    blas1_scalar::rotmg_real(d1, d2, x1, y1, param);
}

template <RealScalar R>
void rotm(usize n, R* x, isize incx, R* y, isize incy, const R* param) noexcept {
    if (incx == 1 && incy == 1) { rotm(n, x, y, param); return; }
    blas1_scalar::rotm_strided(n, x, incx, y, incy, param);
}

template void swap<f32>(usize, f32*, isize, f32*, isize) noexcept;
template void swap<f64>(usize, f64*, isize, f64*, isize) noexcept;
template void swap<c32>(usize, c32*, isize, c32*, isize) noexcept;
template void swap<c64>(usize, c64*, isize, c64*, isize) noexcept;

template void copy<f32>(usize, const f32*, isize, f32*, isize) noexcept;
template void copy<f64>(usize, const f64*, isize, f64*, isize) noexcept;
template void copy<c32>(usize, const c32*, isize, c32*, isize) noexcept;
template void copy<c64>(usize, const c64*, isize, c64*, isize) noexcept;

template void scal<f32>(usize, f32, f32*, isize) noexcept;
template void scal<f64>(usize, f64, f64*, isize) noexcept;
template void scal<c32>(usize, c32, c32*, isize) noexcept;
template void scal<c64>(usize, c64, c64*, isize) noexcept;
template void scal<c32>(usize, f32, c32*, isize) noexcept;
template void scal<c64>(usize, f64, c64*, isize) noexcept;

template void axpy<f32>(usize, f32, const f32*, isize, f32*, isize) noexcept;
template void axpy<f64>(usize, f64, const f64*, isize, f64*, isize) noexcept;
template void axpy<c32>(usize, c32, const c32*, isize, c32*, isize) noexcept;
template void axpy<c64>(usize, c64, const c64*, isize, c64*, isize) noexcept;

template void axpyc<c32>(usize, c32, const c32*, isize, c32*, isize) noexcept;
template void axpyc<c64>(usize, c64, const c64*, isize, c64*, isize) noexcept;

template void axpby<f32>(usize, f32, const f32*, isize, f32, f32*, isize) noexcept;
template void axpby<f64>(usize, f64, const f64*, isize, f64, f64*, isize) noexcept;
template void axpby<c32>(usize, c32, const c32*, isize, c32, c32*, isize) noexcept;
template void axpby<c64>(usize, c64, const c64*, isize, c64, c64*, isize) noexcept;

template f32 dot<f32>(usize, const f32*, isize, const f32*, isize) noexcept;
template f64 dot<f64>(usize, const f64*, isize, const f64*, isize) noexcept;

template c32 dotc<c32>(usize, const c32*, isize, const c32*, isize) noexcept;
template c64 dotc<c64>(usize, const c64*, isize, const c64*, isize) noexcept;

template c32 dotu<c32>(usize, const c32*, isize, const c32*, isize) noexcept;
template c64 dotu<c64>(usize, const c64*, isize, const c64*, isize) noexcept;

template f32 nrm2<f32>(usize, const f32*, isize) noexcept;
template f64 nrm2<f64>(usize, const f64*, isize) noexcept;
template f32 nrm2<c32>(usize, const c32*, isize) noexcept;
template f64 nrm2<c64>(usize, const c64*, isize) noexcept;

template f32 asum<f32>(usize, const f32*, isize) noexcept;
template f64 asum<f64>(usize, const f64*, isize) noexcept;
template f32 asum<c32>(usize, const c32*, isize) noexcept;
template f64 asum<c64>(usize, const c64*, isize) noexcept;

template f32 sum<f32>(usize, const f32*, isize) noexcept;
template f64 sum<f64>(usize, const f64*, isize) noexcept;
template f32 sum<c32>(usize, const c32*, isize) noexcept;
template f64 sum<c64>(usize, const c64*, isize) noexcept;

template usize iamax<f32>(usize, const f32*, isize) noexcept;
template usize iamax<f64>(usize, const f64*, isize) noexcept;
template usize iamax<c32>(usize, const c32*, isize) noexcept;
template usize iamax<c64>(usize, const c64*, isize) noexcept;

template usize iamin<f32>(usize, const f32*, isize) noexcept;
template usize iamin<f64>(usize, const f64*, isize) noexcept;
template usize iamin<c32>(usize, const c32*, isize) noexcept;
template usize iamin<c64>(usize, const c64*, isize) noexcept;

template f32 amax<f32>(usize, const f32*) noexcept;
template f64 amax<f64>(usize, const f64*) noexcept;
template f32 amax<c32>(usize, const c32*) noexcept;
template f64 amax<c64>(usize, const c64*) noexcept;

template f32 amax<f32>(usize, const f32*, isize) noexcept;
template f64 amax<f64>(usize, const f64*, isize) noexcept;
template f32 amax<c32>(usize, const c32*, isize) noexcept;
template f64 amax<c64>(usize, const c64*, isize) noexcept;

template f32 amin<f32>(usize, const f32*) noexcept;
template f64 amin<f64>(usize, const f64*) noexcept;
template f32 amin<c32>(usize, const c32*) noexcept;
template f64 amin<c64>(usize, const c64*) noexcept;

template f32 amin<f32>(usize, const f32*, isize) noexcept;
template f64 amin<f64>(usize, const f64*, isize) noexcept;
template f32 amin<c32>(usize, const c32*, isize) noexcept;
template f64 amin<c64>(usize, const c64*, isize) noexcept;

template void rotg<f32>(f32&, f32&, f32&, f32&) noexcept;
template void rotg<f64>(f64&, f64&, f64&, f64&) noexcept;
template void rotg<c32>(c32&, c32, f32&, c32&) noexcept;
template void rotg<c64>(c64&, c64, f64&, c64&) noexcept;

template void rot<f32>(usize, f32*, isize, f32*, isize, f32, f32) noexcept;
template void rot<f64>(usize, f64*, isize, f64*, isize, f64, f64) noexcept;
template void rot<c32>(usize, c32*, isize, c32*, isize, f32, c32) noexcept;
template void rot<c64>(usize, c64*, isize, c64*, isize, f64, c64) noexcept;
template void rot<c32>(usize, c32*, isize, c32*, isize, f32, f32) noexcept;
template void rot<c64>(usize, c64*, isize, c64*, isize, f64, f64) noexcept;

template void rotmg<f32>(f32&, f32&, f32&, f32, f32*) noexcept;
template void rotmg<f64>(f64&, f64&, f64&, f64, f64*) noexcept;

template void rotm<f32>(usize, f32*, isize, f32*, isize, const f32*) noexcept;
template void rotm<f64>(usize, f64*, isize, f64*, isize, const f64*) noexcept;

} // namespace blas

} // namespace keel::linalg
