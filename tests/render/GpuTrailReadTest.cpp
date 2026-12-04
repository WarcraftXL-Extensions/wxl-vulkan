// What a frame slot's two markers say (GpuTrail::Read). No GPU.
//
// The figures are those of the lost device of 2026-11-21 03:25:05 (Plumetombe, wxl-host.log): three slots,
// the timeline reading 2^64-1, each slot's markers equal to each other.

#include <doctest/doctest.h>

#include "wxl/vulkan/render/core/GpuTrail.hpp"

using wxl::vulkan::render::core::GpuTrail;
using wxl::vulkan::render::core::TrailReading;

TEST_CASE("the GPU trail reads a slot that stopped in its previous use") {
    // Slot 1: client frame 54051 being recorded (30 points from 487821); its previous use, frame 54048, ended at
    // 487820 (inferred: its first point, 487780, is not in the log; 41 points). The markers read 487799.
    const TrailReading r = GpuTrail::Read(487799, 487799, 487780, 41, 487821, 30);
    CHECK(r.known);
    CHECK(r.inPrevious);
    CHECK_FALSE(r.previousDone);
    CHECK_FALSE(r.allDone);
    CHECK(r.begun == 487799 - 487780);
    CHECK(r.done == 487799 - 487780);
}

TEST_CASE("the GPU trail reads a slot whose previous use is done and whose current one was not begun") {
    // Slot 2: client frame 54049, 23 points from 491369, submitted; the markers read 491368, its previous use's last.
    const TrailReading r = GpuTrail::Read(491368, 491368, 491300, 69, 491369, 23);
    CHECK(r.known);
    CHECK(r.previousDone);
    CHECK_FALSE(r.inPrevious);
    CHECK_FALSE(r.allDone);
}

TEST_CASE("the GPU trail reads a slot all done, and one stopped in its current use") {
    const TrailReading done = GpuTrail::Read(122, 122, 50, 50, 100, 23);
    CHECK(done.known);
    CHECK(done.allDone);
    CHECK_FALSE(done.inPrevious);

    // Began up to point 110, finished before point 105: in the current use (indices past the previous 50).
    const TrailReading mid = GpuTrail::Read(110, 105, 50, 50, 100, 23);
    CHECK(mid.known);
    CHECK_FALSE(mid.allDone);
    CHECK_FALSE(mid.previousDone);
    CHECK_FALSE(mid.inPrevious);
    CHECK(mid.begun == 60);
    CHECK(mid.done == 55);
}

TEST_CASE("the GPU trail says nothing of markers that name neither use") {
    CHECK_FALSE(GpuTrail::Read(0, 0, 50, 50, 100, 23).known);
    CHECK_FALSE(GpuTrail::Read(10, 10, 50, 50, 100, 23).known);    // an earlier use
    CHECK_FALSE(GpuTrail::Read(200, 200, 50, 50, 100, 23).known);  // past the current one
    // Without a previous use, only the current one's points are read.
    const TrailReading first = GpuTrail::Read(1, 1, 1, 0, 1, 5);
    CHECK(first.known);
    CHECK_FALSE(first.previousDone);
}
