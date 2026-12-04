// A lock-free histogram of durations in microseconds, for the switch's periodic lines.
// Any thread adds; one thread (the periodic one) takes the counts and starts again. Log-linear buckets: exact up to
// 15 us, then 8 buckets per power of two (12.5 % wide), up to 2^32 us. A percentile is the upper bound of its bucket.

#pragma once

#include <atomic>
#include <bit>
#include <cstdint>

namespace wxl::vulkan::plugin::sw
{
    class Histogram
    {
    public:
        static constexpr uint32_t kBuckets = 16 + 28 * 8;

        static uint32_t BucketOf(uint64_t micros)
        {
            if (micros < 16) return static_cast<uint32_t>(micros);
            if (micros >= (uint64_t{ 1 } << 32)) return kBuckets - 1;
            const uint32_t exponent = 63u - static_cast<uint32_t>(std::countl_zero(micros));  // >= 4
            const uint32_t sub      = static_cast<uint32_t>(micros >> (exponent - 3)) & 7u;
            return 16 + (exponent - 4) * 8 + sub;
        }

        /// The largest value of a bucket.
        static uint64_t UpperOf(uint32_t bucket)
        {
            if (bucket < 16) return bucket;
            const uint32_t exponent = (bucket - 16) / 8 + 4;
            const uint32_t sub      = (bucket - 16) % 8;
            return ((uint64_t{ 8 } + sub + 1) << (exponent - 3)) - 1;
        }

        void Add(uint64_t micros)
        {
            m_counts[BucketOf(micros)].fetch_add(1, std::memory_order_relaxed);
            m_sum.fetch_add(micros, std::memory_order_relaxed);
        }

        /// A copy of the counts, taken and reset.
        struct Snapshot
        {
            uint32_t counts[kBuckets] = {};
            uint64_t total            = 0;
            uint64_t sum              = 0;

            uint64_t Percentile(double fraction) const
            {
                if (total == 0) return 0;
                const uint64_t rank = static_cast<uint64_t>(fraction * static_cast<double>(total - 1)) + 1;
                uint64_t       seen = 0;
                for (uint32_t b = 0; b < kBuckets; ++b)
                {
                    seen += counts[b];
                    if (seen >= rank) return UpperOf(b);
                }
                return UpperOf(kBuckets - 1);
            }
            double Mean() const { return total ? static_cast<double>(sum) / static_cast<double>(total) : 0.0; }
        };

        Snapshot Take()
        {
            Snapshot s;
            for (uint32_t b = 0; b < kBuckets; ++b)
            {
                s.counts[b] = m_counts[b].exchange(0, std::memory_order_relaxed);
                s.total += s.counts[b];
            }
            s.sum = m_sum.exchange(0, std::memory_order_relaxed);
            return s;
        }

    private:
        std::atomic<uint32_t> m_counts[kBuckets] = {};
        std::atomic<uint64_t> m_sum{ 0 };
    };
}
