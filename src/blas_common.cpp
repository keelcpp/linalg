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
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0601
#elif _WIN32_WINNT < 0x0601
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#if !defined(WINVER) || (WINVER < _WIN32_WINNT)
#undef WINVER
#define WINVER _WIN32_WINNT
#endif
#include <windows.h>
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__DragonFly__) || defined(__NetBSD__) || defined(__OpenBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif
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

#if defined(__linux__)
[[nodiscard]] inline StringRef trim_ascii(StringRef s) noexcept {
    usize b = 0;
    usize e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

[[nodiscard]] inline u32 count_cpulist_entries(StringRef s) noexcept {
    s = trim_ascii(s);
    if (s.empty()) return 0u;
    u32 count = 0u;
    usize pos = 0;
    const usize len = s.size();
    while (pos < len) {
        usize comma = pos;
        while (comma < len && s[comma] != ',') ++comma;
        const StringRef tok = trim_ascii(s.substr(pos, comma - pos));
        pos = (comma < len) ? (comma + 1) : len;
        if (tok.empty()) continue;

        usize dash = 0;
        bool has_dash = false;
        for (usize i = 0; i < tok.size(); ++i) {
            if (tok[i] == '-') {
                dash = i;
                has_dash = true;
                break;
            }
        }
        if (!has_dash) {
            auto p = keel::parse_u64(tok);
            if (p.is_ok()) ++count;
        } else {
            auto pa = keel::parse_u64(trim_ascii(tok.substr(0, dash)));
            auto pb = keel::parse_u64(trim_ascii(tok.substr(dash + 1, tok.size() - dash - 1)));
            if (pa.is_ok() && pb.is_ok() && pb.value() >= pa.value()) {
                count += as<u32>(pb.value() - pa.value() + 1ULL);
            }
        }
    }
    return count;
}
#endif

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__DragonFly__) || defined(__NetBSD__)
[[nodiscard]] inline u32 query_sysctl_u32(const char* name) noexcept {
    i32 val32 = 0;
    usize sz32 = sizeof(val32);
    if (sysctlbyname(name, &val32, &sz32, nullptr, 0) == 0 && val32 > 0) {
        return as<u32>(val32);
    }
    i64 val64 = 0;
    usize sz64 = sizeof(val64);
    if (sysctlbyname(name, &val64, &sz64, nullptr, 0) == 0 && val64 > 0) {
        return as<u32>(val64);
    }
    return 0u;
}
#endif

[[nodiscard]] u32 detect_physical_cores() noexcept {
    static keel::Atomic<u32> s_cached{0u};
    const u32 cached = s_cached.load(keel::MemoryOrder::Acquire);
    if (cached != 0u) return cached;

    u32 logical = keel::hardware_concurrency();
    if (logical == 0u) logical = 1u;
    u32 phys = logical;

#if defined(_WIN32)
    DWORD byte_len = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &byte_len);
    if (byte_len > 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        u8* buf = scratch.alloc_slice<u8>(as<usize>(byte_len), alignof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)).data();
        auto* info_ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, info_ptr, &byte_len)) {
            u32 cores = 0u;
            DWORD offset = 0;
            while (offset + sizeof(LOGICAL_PROCESSOR_RELATIONSHIP) + sizeof(DWORD) <= byte_len) {
                const auto* rec = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf + offset);
                if (rec->Size == 0u) break;
                if (rec->Relationship == RelationProcessorCore) {
                    ++cores;
                }
                offset += rec->Size;
            }
            if (cores > 0u) {
                phys = linalg_min(logical, cores);
            }
        }
    }
#elif defined(__APPLE__)
    const u32 apple_phys = query_sysctl_u32("hw.physicalcpu");
    if (apple_phys > 0u) {
        phys = linalg_min(logical, apple_phys);
    }
#elif defined(__FreeBSD__) || defined(__DragonFly__) || defined(__NetBSD__)
    u32 bsd_phys = query_sysctl_u32("kern.smp.cores");
    if (bsd_phys == 0u) {
        bsd_phys = query_sysctl_u32("hw.ncpu");
    }
    if (bsd_phys > 0u) {
        phys = linalg_min(logical, bsd_phys);
    }
#elif defined(__OpenBSD__)
    i32 mib[2] = {CTL_HW,
#if defined(HW_NCPUONLINE)
                  HW_NCPUONLINE
#else
                  HW_NCPU
#endif
    };
    i32 ncpu = 0;
    usize sz = sizeof(ncpu);
    if (sysctl(mib, 2, &ncpu, &sz, nullptr, 0) == 0 && ncpu > 0) {
        phys = linalg_min(logical, as<u32>(ncpu));
    }
#elif defined(__linux__)
    {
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
                const u32 smt_way = count_cpulist_entries(sib_res.value().as_ref());
                if (smt_way >= 2u) {
                    phys = logical / smt_way;
                    if (phys == 0u) phys = 1u;
                }
            }
        }
    }
#endif

    if (phys == 0u) phys = 1u;
    u32 expected = 0u;
    if (!s_cached.compare_exchange_strong(expected, phys, keel::MemoryOrder::AcqRel, keel::MemoryOrder::Acquire)) {
        return expected;
    }
    return phys;
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
class LinalgTeamPool {
public:
    static constexpr u32 kFastSpinIters = 512u;
    static constexpr u64 kPoliteSpinWindowNs = 400000ULL;

    struct alignas(64) WorkerSlot {
        LinalgTeamPool* pool = nullptr;
        u32 worker_id = 0u;
        u64 init_epoch = 0ULL;
        keel::Atomic<u64> target_epoch{0ULL};
        keel::Atomic<u32> sleeping{0u};
        keel::Mutex mu{};
        keel::CondVar cv{};
    };

    LinalgTeamPool() noexcept = default;
    ~LinalgTeamPool() noexcept = default;

    void shutdown_for_process_exit() noexcept {
#if defined(_WIN32)
        // On Windows, RtlExitUserProcess / FreeLibrary holds the loader lock and may have
        // already terminated worker threads; joining or locking worker mutexes can deadlock.
        m_shutdown.store(1u, keel::MemoryOrder::SeqCst);
        for (u32 i = 0u; i < m_spawned_workers; ++i) {
            if (m_workers[i].joinable()) {
                m_workers[i].detach();
            }
        }
#else
        m_submit_mu.lock();
        if (m_shutdown.exchange(1u, keel::MemoryOrder::SeqCst) == 0u) {
            for (u32 i = 0u; i < m_spawned_workers; ++i) {
                WorkerSlot& slot = m_slots[i];
                keel::LockGuard<keel::Mutex> lk(slot.mu);
                slot.cv.notify_one();
            }
            for (u32 i = 0u; i < m_spawned_workers; ++i) {
                if (m_workers[i].joinable()) {
                    m_workers[i].join();
                }
            }
        }
        m_submit_mu.unlock();
#endif
    }

    LinalgTeamPool(const LinalgTeamPool&) = delete;
    LinalgTeamPool& operator=(const LinalgTeamPool&) = delete;

    void run(u32 num_threads, keel::FunctionRef<void(u32, u32, TeamBarrier&)> fn) noexcept {
        if (num_threads <= 1u || t_in_parallel_team || m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) {
            TeamBarrier single(1u);
            fn(0u, 1u, single);
            return;
        }
        if (!m_submit_mu.try_lock()) {
            TeamBarrier single(1u);
            fn(0u, 1u, single);
            return;
        }
        if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) {
            m_submit_mu.unlock();
            TeamBarrier single(1u);
            fn(0u, 1u, single);
            return;
        }

        const u32 req = (num_threads <= kMaxTeamThreads) ? num_threads : kMaxTeamThreads;
        const u32 want_bg = req - 1u;
        const u64 cur_seq = m_seq;

        while (m_spawned_workers < want_bg && (m_spawned_workers + 1u) < kMaxTeamThreads) {
            const u32 idx = m_spawned_workers;
            WorkerSlot* slot = &m_slots[idx];
            slot->pool = this;
            slot->worker_id = idx + 1u;
            slot->init_epoch = cur_seq;
            slot->target_epoch.store(cur_seq, keel::MemoryOrder::Relaxed);
            slot->sleeping.store(0u, keel::MemoryOrder::Relaxed);
            auto spawned = keel::Thread::spawn([slot]() noexcept { slot->pool->worker_loop(slot); }, "keel-la");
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

        const u32 active_bg = k - 1u;
        TeamBarrier barrier(k);
        m_active_threads = k;
        m_task_fn = fn;
        m_task_barrier = &barrier;
        m_remaining.store(active_bg, keel::MemoryOrder::Relaxed);
        m_caller_sleeping.store(0u, keel::MemoryOrder::Relaxed);

        const u64 next_seq = cur_seq + 1ULL;
        m_seq = next_seq;

        for (u32 i = 0u; i < active_bg; ++i) {
            WorkerSlot& slot = m_slots[i];
            slot.target_epoch.store(next_seq, keel::MemoryOrder::SeqCst);
            if (slot.sleeping.load(keel::MemoryOrder::SeqCst) != 0u) {
                keel::LockGuard<keel::Mutex> lk(slot.mu);
                slot.cv.notify_one();
            }
        }

        {
            InTeamGuard guard;
            fn(0u, k, barrier);
        }

        for (u32 spin = 0u; spin < 2048u; ++spin) {
            if (m_remaining.load(keel::MemoryOrder::Acquire) == 0u) break;
            cpu_pause();
        }

        if (m_remaining.load(keel::MemoryOrder::Acquire) != 0u) {
            for (u32 polite = 0u; polite < 128u; ++polite) {
                if (m_remaining.load(keel::MemoryOrder::Acquire) == 0u) break;
                for (u32 p = 0u; p < 32u; ++p) cpu_pause();
                keel::thread_yield();
            }
        }

        if (m_remaining.load(keel::MemoryOrder::Acquire) != 0u) {
            m_caller_sleeping.store(1u, keel::MemoryOrder::SeqCst);
            {
                keel::LockGuard<keel::Mutex> lk(m_done_mu);
                while (m_remaining.load(keel::MemoryOrder::SeqCst) != 0u) {
                    m_cv_done.wait(m_done_mu);
                }
            }
            m_caller_sleeping.store(0u, keel::MemoryOrder::Relaxed);
        }

        m_task_fn = nullptr;
        m_task_barrier = nullptr;
        m_submit_mu.unlock();
    }

private:
    void worker_loop(WorkerSlot* slot) noexcept {
        const u32 id = slot->worker_id;
        u64 seen_epoch = slot->init_epoch;

        for (;;) {
            u64 cur_ep = 0ULL;
            bool woke = false;

            for (u32 fspin = 0u; fspin < kFastSpinIters; ++fspin) {
                if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;
                cur_ep = slot->target_epoch.load(keel::MemoryOrder::Acquire);
                if (cur_ep != seen_epoch) {
                    seen_epoch = cur_ep;
                    woke = true;
                    break;
                }
                cpu_pause();
            }

            if (!woke) {
                u64 polite_start_ns = 0ULL;
                u32 polite_rounds = 0u;
                for (;;) {
                    if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;
                    for (u32 p = 0u; p < 32u; ++p) {
                        cur_ep = slot->target_epoch.load(keel::MemoryOrder::Acquire);
                        if (cur_ep != seen_epoch) {
                            seen_epoch = cur_ep;
                            woke = true;
                            break;
                        }
                        cpu_pause();
                    }
                    if (woke) break;
                    keel::thread_yield();
                    if ((++polite_rounds & 7u) == 0u) {
                        const u64 now = keel::monotonic_ns();
                        if (polite_start_ns == 0ULL) {
                            polite_start_ns = now;
                        } else if (now - polite_start_ns >= kPoliteSpinWindowNs) {
                            break;
                        }
                    }
                }
            }

            if (!woke) {
                slot->sleeping.store(1u, keel::MemoryOrder::SeqCst);
                {
                    keel::LockGuard<keel::Mutex> lk(slot->mu);
                    while (m_shutdown.load(keel::MemoryOrder::Acquire) == 0u) {
                        cur_ep = slot->target_epoch.load(keel::MemoryOrder::SeqCst);
                        if (cur_ep != seen_epoch) break;
                        slot->cv.wait(slot->mu);
                    }
                }
                slot->sleeping.store(0u, keel::MemoryOrder::Relaxed);
                if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;
                seen_epoch = cur_ep;
            }

            if (m_shutdown.load(keel::MemoryOrder::Acquire) != 0u) return;

            const u32 active = m_active_threads;
            if (id < active) {
                InTeamGuard guard;
                m_task_fn(id, active, *m_task_barrier);
            }
            if (m_remaining.fetch_sub(1u, keel::MemoryOrder::SeqCst) == 1u) {
                if (m_caller_sleeping.load(keel::MemoryOrder::SeqCst) != 0u) {
                    keel::LockGuard<keel::Mutex> lk(m_done_mu);
                    m_cv_done.notify_one();
                }
            }
        }
    }

    keel::Mutex m_submit_mu{};
    keel::Mutex m_done_mu{};
    keel::CondVar m_cv_done{};

    keel::Atomic<u32> m_remaining{0u};
    keel::Atomic<u32> m_caller_sleeping{0u};
    keel::Atomic<u32> m_shutdown{0u};

    keel::FunctionRef<void(u32, u32, TeamBarrier&)> m_task_fn{};
    TeamBarrier* m_task_barrier = nullptr;
    u64 m_seq = 0ULL;
    u32 m_active_threads = 1u;

    keel::Thread m_workers[kMaxTeamThreads]{};
    WorkerSlot m_slots[kMaxTeamThreads]{};
    u32 m_spawned_workers = 0u;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

struct LinalgPoolExitHook {
    LinalgTeamPool* pool = nullptr;
    explicit LinalgPoolExitHook(LinalgTeamPool* p) noexcept : pool(p) {}
    ~LinalgPoolExitHook() noexcept {
        if (pool) {
            pool->shutdown_for_process_exit();
        }
    }
};

[[nodiscard]] inline LinalgTeamPool& global_team_pool() noexcept {
    // Immortal storage prevents static-destruction-order use-after-destroy if user static
    // destructors invoke keel::linalg after LinalgPoolExitHook joins background workers.
    alignas(LinalgTeamPool) static u8 s_pool_storage[sizeof(LinalgTeamPool)];
    static LinalgTeamPool* s_pool = ::new (static_cast<void*>(s_pool_storage)) LinalgTeamPool();
    static LinalgPoolExitHook s_exit_hook(s_pool);
    (void)s_exit_hook;
    return *s_pool;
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
