// Unit tests for WoW 3.3.5a (WotLK) & split-ADT terrain parser, MCAL decoders,
// hole-aware mesh builder, and BoundsSoA SIMD frustum culling integration.

#include <doctest/doctest.h>

#include "wxl/vulkan/world/AdtTile.hpp"
#include "wxl/vulkan/world/Culling.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace wxl::vulkan::world;

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "AdtChunkParseTest.inl"
#include "AdtGeometryTest.inl"

TEST_CASE("ParseAdt rejects truncated or empty buffers cleanly") {
    auto out = std::make_unique<AdtTileData>();
    std::string err;

    CHECK_FALSE(ParseAdt({}, 0, 0, *out, &err));
    CHECK_FALSE(err.empty());

    const uint8_t bogus[12] = { 'R', 'E', 'V', 'M', 0xFF, 0x00, 0x00, 0x00, 18, 0, 0, 0 };
    err.clear();
    CHECK_FALSE(ParseAdt(bogus, 0, 0, *out, &err));
    CHECK_FALSE(err.empty());
}
