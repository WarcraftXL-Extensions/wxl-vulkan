// wxl-vulkan-device-slots-x86: the slots of the client's CGxDevice vtable the device without D3D9 lays
// (extension/src/gx/device/VtableSlots.hpp, used by GxDeviceVk.cpp): their count, their sources, their names against the
// client's methods, and the table laid over a base device's: every other slot keeps the base's function.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "gx/device/VtableSlots.hpp"

#include <array>
#include <cstdint>
#include <iterator>
#include <vector>

using namespace wxl::vulkan::extension::gx::vkdevice::slots;

namespace
{
    /// A table of made-up addresses, one per slot, from @p start.
    std::array<const void*, kCount> MakeTable(uintptr_t start)
    {
        std::array<const void*, kCount> table{};
        for (uint32_t i = 0; i < kCount; ++i) table[i] = reinterpret_cast<const void*>(start + i * 0x40u);
        return table;
    }

    /// One fill per laid slot, each with an address of its own.
    std::vector<Fill> AllFills(uintptr_t start)
    {
        std::vector<Fill> fills;
        for (const Laid& laid : kLaid) fills.push_back({ laid.index, reinterpret_cast<const void*>(start + laid.index * 0x10u) });
        return fills;
    }

    uint32_t CountOf(Source source)
    {
        uint32_t count = 0;
        for (uint32_t i = 0; i < kCount; ++i) count += SourceOf(i) == source ? 1u : 0u;
        return count;
    }
}

TEST_CASE("the laid slots: 49 of 84, ascending, each once, 46 of the extension and 3 of the client's D3D9 device")
{
    CHECK(kCount == 84u);
    CHECK(std::size(kLaid) == 49u);
    for (size_t i = 1; i < std::size(kLaid); ++i) CHECK(kLaid[i - 1].index < kLaid[i].index);
    CHECK(kLaid[std::size(kLaid) - 1].index < kCount);
    CHECK(CountOf(Source::Engine) == 46u);
    CHECK(CountOf(Source::ClientD3d) == 3u);
    CHECK(CountOf(Source::Base) == 35u);
}

TEST_CASE("the slots carry the client's method names")
{
    CHECK(kDeviceCreate == 10u);
    CHECK(kDeviceSetFormat == 13u);
    CHECK(kDeviceSetGammaLevel == 16u);
    CHECK(kDeviceSetRenderTarget == 23u);
    CHECK(kScenePresent == 38u);
    CHECK(kDraw == 42u);
    CHECK(kPoolDestroy == 53u);
    CHECK(kShaderConstantsSet == 70u);
    CHECK(kCursorSetVisible == 73u);
    CHECK(kStereoEnabled == 80u);

    CHECK(SourceOf(kDeviceCreate) == Source::Engine);
    CHECK(SourceOf(kScenePresent) == Source::Engine);
    CHECK(SourceOf(kCapsWindowSize) == Source::ClientD3d);
    CHECK(SourceOf(kCapsWindowSizeInScreen) == Source::ClientD3d);
    CHECK(SourceOf(kXformSetProjection) == Source::ClientD3d);
    // Kept from the base device: the cursor's creation (2), the screenshot (18), the view (41), the textures' creation
    // (57) and the slots past the stereo ones (81 to 83).
    CHECK(SourceOf(2) == Source::Base);
    CHECK(SourceOf(18) == Source::Base);
    CHECK(SourceOf(41) == Source::Base);
    CHECK(SourceOf(57) == Source::Base);
    CHECK(SourceOf(81) == Source::Base);
    CHECK(SourceOf(kCount) == Source::Base);
}

TEST_CASE("laid over a base table: the laid slots replaced, every other one the base's")
{
    const auto base  = MakeTable(0x00401000u);
    const auto fills = AllFills(0x10000000u);
    std::array<const void*, kCount> table{};
    REQUIRE(Lay(table.data(), base.data(), fills.data(), fills.size()));

    uint32_t replaced = 0;
    for (uint32_t i = 0; i < kCount; ++i)
    {
        if (SourceOf(i) == Source::Base)
            CHECK(table[i] == base[i]);
        else
        {
            CHECK(table[i] == reinterpret_cast<const void*>(0x10000000u + i * 0x10u));
            ++replaced;
        }
    }
    CHECK(replaced == 49u);
}

TEST_CASE("a fill list that is not the laid slots is said, and nothing is written out of the table")
{
    const auto base = MakeTable(0x00401000u);
    std::array<const void*, kCount> table{};

    auto missing = AllFills(0x10000000u);
    missing.pop_back();
    CHECK_FALSE(Lay(table.data(), base.data(), missing.data(), missing.size()));
    CHECK(table[kStereoEnabled] == base[kStereoEnabled]);

    auto twice = AllFills(0x10000000u);
    twice.back().index = kDeviceCreate;
    CHECK_FALSE(Lay(table.data(), base.data(), twice.data(), twice.size()));

    auto foreign = AllFills(0x10000000u);
    foreign.back().index = 41u;  // a base slot
    CHECK_FALSE(Lay(table.data(), base.data(), foreign.data(), foreign.size()));

    struct Guarded
    {
        std::array<const void*, kCount> table{};
        const void*                     after = nullptr;
    } guarded;
    auto outside = AllFills(0x10000000u);
    outside.back().index = kCount;
    CHECK_FALSE(Lay(guarded.table.data(), base.data(), outside.data(), outside.size()));
    CHECK(guarded.after == nullptr);
}
