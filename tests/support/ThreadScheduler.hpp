// A task-set table (WXL_HostSchedulerApi, wxl/HostPluginApi.h) over plain std::thread workers, for the tests that hand
// one to the culling, the animation batch and the M2 renderer. It fills the task-set entries only: GetWorkerCount,
// GetThreadCount, Submit, IsComplete and Wait; the thread entries stay null.
//
// A set is cut into ranges the workers take one by one; the thread that waits takes ranges too, as thread number
// `workers`. The table is served between construction and Stop: after Stop, Submit returns null (the caller runs the
// whole range itself) and the counts are 0. The table's entries carry no instance, so one scheduler serves at a time.

#pragma once

#include "wxl/HostPluginApi.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace wxl::vulkan::test {

    class ThreadScheduler {
    public:
        /// Starts @p workers worker threads (at least 1) and serves the table.
        explicit ThreadScheduler(uint32_t workers) : m_workers((std::max)(workers, 1u)) {
            m_table.structSize     = sizeof(m_table);
            m_table.apiVersion     = WXL_HOST_SCHEDULER_API_VERSION;
            m_table.GetWorkerCount = &ThreadScheduler::GetWorkerCount;
            m_table.GetThreadCount = &ThreadScheduler::GetThreadCount;
            m_table.Submit         = &ThreadScheduler::Submit;
            m_table.IsComplete     = &ThreadScheduler::IsComplete;
            m_table.Wait           = &ThreadScheduler::Wait;
            for (uint32_t i = 0u; i < m_workers; ++i) {
                m_threads.emplace_back([this, i] { WorkerLoop(i); });
            }
            s_active.store(this, std::memory_order_release);
        }

        ~ThreadScheduler() { Stop(); }

        ThreadScheduler(const ThreadScheduler&)            = delete;
        ThreadScheduler& operator=(const ThreadScheduler&) = delete;

        /// The table: valid as long as the object lives.
        const WXL_HostSchedulerApi* Table() const { return &m_table; }

        /// Stops serving the table and joins the workers. The sets submitted before are finished by their waiters.
        void Stop() {
            ThreadScheduler* self = this;
            s_active.compare_exchange_strong(self, nullptr, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> guard(m_lock);
                m_stopping = true;
            }
            m_work.notify_all();
            for (std::thread& thread : m_threads) {
                if (thread.joinable()) thread.join();
            }
            m_threads.clear();
        }

    private:
        struct Set {
            ThreadScheduler*      owner = nullptr;
            WXL_HostTaskFn        fn    = nullptr;
            void*                 user  = nullptr;
            uint32_t              size  = 0u;
            uint32_t              range = 1u;
            std::atomic<uint32_t> next{ 0u };  ///< the first item no thread has taken yet
            std::atomic<uint32_t> done{ 0u };  ///< items run
            uint32_t              busy = 0u;   ///< workers inside the set (under m_lock)
        };

        /// Runs ranges of @p set as thread @p threadNum until none is left.
        static void RunRanges(Set& set, uint32_t threadNum) {
            for (;;) {
                const uint32_t start = set.next.fetch_add(set.range, std::memory_order_relaxed);
                if (start >= set.size) return;
                const uint32_t end = (std::min)(set.size, start + set.range);
                set.fn(set.user, start, end, threadNum);
                set.done.fetch_add(end - start, std::memory_order_acq_rel);
            }
        }

        /// The first queued set with ranges left, the exhausted ones dropped from the queue (under m_lock).
        Set* NextSet() {
            while (!m_queue.empty()) {
                Set* set = m_queue.front();
                if (set->next.load(std::memory_order_relaxed) < set->size) return set;
                m_queue.pop_front();
            }
            return nullptr;
        }

        void WorkerLoop(uint32_t threadNum) {
            std::unique_lock<std::mutex> lock(m_lock);
            for (;;) {
                Set* set = nullptr;
                m_work.wait(lock, [&] { return m_stopping || (set = NextSet()) != nullptr; });
                if (m_stopping) return;
                ++set->busy;
                lock.unlock();
                RunRanges(*set, threadNum);
                lock.lock();
                --set->busy;
                m_done.notify_all();
            }
        }

        static uint32_t __cdecl GetWorkerCount() {
            const ThreadScheduler* self = s_active.load(std::memory_order_acquire);
            return self ? self->m_workers : 0u;
        }

        static uint32_t __cdecl GetThreadCount() {
            const ThreadScheduler* self = s_active.load(std::memory_order_acquire);
            return self ? self->m_workers + 1u : 0u;
        }

        static WXL_HostTaskSet* __cdecl Submit(WXL_HostTaskFn fn, void* user, uint32_t setSize, uint32_t minRange) {
            ThreadScheduler* self = s_active.load(std::memory_order_acquire);
            if (!self || !fn || setSize == 0u) return nullptr;
            auto* set  = new Set;
            set->owner = self;
            set->fn    = fn;
            set->user  = user;
            set->size  = setSize;
            // About four ranges per thread, none below minRange.
            const uint32_t perThread = setSize / ((self->m_workers + 1u) * 4u);
            set->range               = (std::max)({ minRange, perThread, 1u });
            {
                std::lock_guard<std::mutex> guard(self->m_lock);
                if (self->m_stopping) {
                    delete set;
                    return nullptr;
                }
                self->m_queue.push_back(set);
            }
            self->m_work.notify_all();
            return reinterpret_cast<WXL_HostTaskSet*>(set);
        }

        static int __cdecl IsComplete(const WXL_HostTaskSet* handle) {
            const auto* set = reinterpret_cast<const Set*>(handle);
            return set && set->done.load(std::memory_order_acquire) == set->size ? 1 : 0;
        }

        /// Runs the ranges left, waits for the workers still inside the set, then releases it.
        static void __cdecl Wait(WXL_HostTaskSet* handle) {
            auto* set = reinterpret_cast<Set*>(handle);
            if (!set) return;
            ThreadScheduler& owner = *set->owner;
            RunRanges(*set, owner.m_workers);
            {
                std::unique_lock<std::mutex> lock(owner.m_lock);
                owner.m_done.wait(lock, [&] { return set->busy == 0u && set->done.load(std::memory_order_acquire) == set->size; });
                std::erase(owner.m_queue, set);
            }
            delete set;
        }

        inline static std::atomic<ThreadScheduler*> s_active{ nullptr };

        const uint32_t           m_workers;
        WXL_HostSchedulerApi     m_table{};
        std::vector<std::thread> m_threads;
        std::mutex               m_lock;
        std::condition_variable  m_work;
        std::condition_variable  m_done;
        std::deque<Set*>         m_queue;
        bool                     m_stopping = false;
    };

} // namespace wxl::vulkan::test
