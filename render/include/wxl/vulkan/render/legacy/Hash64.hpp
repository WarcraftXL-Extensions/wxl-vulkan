// A 64-bit content hash: XXH64, written after the public xxHash specification (Yann Collet,
// "xxHash fast digest algorithm", version 0.1.1: stripes of 32 bytes in four lanes, then the tail by 8,
// 4 and 1 bytes, then the avalanche). It names a program in the shader cache.

#ifndef WXL_VULKAN_RENDER_LEGACY_HASH64_HPP
#define WXL_VULKAN_RENDER_LEGACY_HASH64_HPP

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace wxl::vulkan::render::legacy {

    namespace hash64 {
        constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ull;
        constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4Full;
        constexpr uint64_t kPrime3 = 0x165667B19E3779F9ull;
        constexpr uint64_t kPrime4 = 0x85EBCA77C2B2AE63ull;
        constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ull;

        inline uint64_t Read64(const uint8_t* p) {
            uint64_t value;
            std::memcpy(&value, p, sizeof(value));
            return value;
        }

        inline uint32_t Read32(const uint8_t* p) {
            uint32_t value;
            std::memcpy(&value, p, sizeof(value));
            return value;
        }

        inline uint64_t Round(uint64_t accumulator, uint64_t lane) {
            accumulator += lane * kPrime2;
            return std::rotl(accumulator, 31) * kPrime1;
        }

        inline uint64_t Merge(uint64_t accumulator, uint64_t lane) {
            accumulator ^= Round(0, lane);
            return accumulator * kPrime1 + kPrime4;
        }
    }

    inline uint64_t XxHash64(const void* data, size_t size, uint64_t seed = 0) {
        using namespace hash64;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + size;
        uint64_t accumulator;

        if (size >= 32) {
            uint64_t lanes[4] = { seed + kPrime1 + kPrime2, seed + kPrime2, seed, seed - kPrime1 };

            for (; end - p >= 32; p += 32) {
                for (int i = 0; i < 4; i++) {
                    lanes[i] = Round(lanes[i], Read64(p + 8 * i));
                }
            }

            accumulator = std::rotl(lanes[0], 1) + std::rotl(lanes[1], 7) + std::rotl(lanes[2], 12) + std::rotl(lanes[3], 18);

            for (const uint64_t lane : lanes) {
                accumulator = Merge(accumulator, lane);
            }
        } else {
            accumulator = seed + kPrime5;
        }

        accumulator += static_cast<uint64_t>(size);

        for (; end - p >= 8; p += 8) {
            accumulator ^= Round(0, Read64(p));
            accumulator = std::rotl(accumulator, 27) * kPrime1 + kPrime4;
        }

        if (end - p >= 4) {
            accumulator ^= static_cast<uint64_t>(Read32(p)) * kPrime1;
            accumulator = std::rotl(accumulator, 23) * kPrime2 + kPrime3;
            p += 4;
        }

        for (; p < end; p++) {
            accumulator ^= static_cast<uint64_t>(*p) * kPrime5;
            accumulator = std::rotl(accumulator, 11) * kPrime1;
        }

        accumulator ^= accumulator >> 33;
        accumulator *= kPrime2;
        accumulator ^= accumulator >> 29;
        accumulator *= kPrime3;
        accumulator ^= accumulator >> 32;
        return accumulator;
    }

} // namespace wxl::vulkan::render::legacy

#endif
