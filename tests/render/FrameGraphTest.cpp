// Device-free unit tests for wxl-vulkan-render-frame:
// verifies HDR/G-Buffer target descriptor presets, synchronization2 state mapping, and FrameGraph pass scheduling.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/frame/AutoExposure.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/PostProcess.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <string>
#include <vector>

using namespace wxl::vulkan::render::frame;

TEST_CASE("modern target presets carry expected Vulkan formats and usages") {
    const TargetDesc hdr = TargetDesc::HdrColor(1920, 1080);
    CHECK(hdr.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(hdr.width == 1920u);
    CHECK(hdr.height == 1080u);
    CHECK(!hdr.isDepth);
    CHECK((hdr.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0);
    CHECK((hdr.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);
    CHECK((hdr.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0);

    const TargetDesc nrm = TargetDesc::NormalRoughness(1920, 1080);
    CHECK(nrm.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    CHECK(!nrm.isDepth);

    const TargetDesc mot = TargetDesc::MotionVectors(1920, 1080);
    CHECK(mot.format == VK_FORMAT_R16G16_SFLOAT);
    CHECK((mot.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0);

    const TargetDesc depth = TargetDesc::Depth(1920, 1080);
    CHECK(depth.format == VK_FORMAT_D32_SFLOAT);
    CHECK(depth.isDepth);
    CHECK((depth.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0);
    CHECK((depth.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);

    TargetDesc hdrSmall = TargetDesc::HdrColor(1280, 720);
    CHECK(!hdr.SameAllocation(hdrSmall));
    CHECK(hdr.SameAllocation(TargetDesc::HdrColor(1920, 1080, "other-label")));
}

TEST_CASE("StateForUse maps color and depth transitions to Vulkan 1.3 synchronization2") {
    const BarrierState writeColor = StateForUse(ResourceUse::WriteColor, false);
    CHECK(writeColor.layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    CHECK(writeColor.stage == VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
    CHECK((writeColor.access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) != 0);

    const BarrierState readDepthCompute = StateForUse(ResourceUse::ReadSampledCompute, true);
    CHECK(readDepthCompute.layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    CHECK(readDepthCompute.stage == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    CHECK(readDepthCompute.access == VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    const BarrierState readColorFrag = StateForUse(ResourceUse::ReadSampledFragment, false);
    CHECK(readColorFrag.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    CHECK(readColorFrag.stage == VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);

    const BarrierState storage = StateForUse(ResourceUse::ReadWriteStorageCompute, false);
    CHECK(storage.layout == VK_IMAGE_LAYOUT_GENERAL);
    CHECK(storage.stage == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    CHECK((storage.access & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) != 0);
}

TEST_CASE("FrameGraph runs enabled passes in declaration order and skips disabled ones") {
    FrameGraph fg;
    std::vector<std::string> ran;

    const uint32_t p0 = fg.AddPass({ "gbuffer", {}, [&](const FrameContext&) { ran.push_back("gbuffer"); }, true });
    const uint32_t p1 = fg.AddPass({ "gtao", {}, [&](const FrameContext&) { ran.push_back("gtao"); }, true });
    const uint32_t p2 = fg.AddPass({ "tonemap", {}, [&](const FrameContext&) { ran.push_back("tonemap"); }, true });
    CHECK(p0 == 0u);
    CHECK(p1 == 1u);
    CHECK(p2 == 2u);
    CHECK(fg.PassCount() == 3u);

    fg.SetEnabled(p1, false);

    FrameContext ctx;
    ctx.width = 1280;
    ctx.height = 720;
    ctx.frameIndex = 42;
    const FrameStats stats = fg.Execute(ctx);

    CHECK(stats.passesDeclared == 3u);
    CHECK(stats.passesExecuted == 2u);
    CHECK(stats.barriersEmitted == 0u);
    REQUIRE(ran.size() == 2u);
    CHECK(ran[0] == "gbuffer");
    CHECK(ran[1] == "tonemap");
}

TEST_CASE("DepthStencil, HalfResHdr, BloomLevel, and BlueNoise presets carry expected descriptors") {
    CHECK(FormatHasDepth(VK_FORMAT_D32_SFLOAT));
    CHECK(!FormatHasStencil(VK_FORMAT_D32_SFLOAT));
    CHECK(FormatHasDepth(VK_FORMAT_D24_UNORM_S8_UINT));
    CHECK(FormatHasStencil(VK_FORMAT_D24_UNORM_S8_UINT));
    CHECK(FormatHasDepth(VK_FORMAT_D32_SFLOAT_S8_UINT));
    CHECK(FormatHasStencil(VK_FORMAT_D32_SFLOAT_S8_UINT));
    CHECK(!FormatHasDepth(VK_FORMAT_S8_UINT));
    CHECK(FormatHasStencil(VK_FORMAT_S8_UINT));
    CHECK(!FormatHasDepth(VK_FORMAT_R16G16B16A16_SFLOAT));
    CHECK(!FormatHasStencil(VK_FORMAT_R16G16B16A16_SFLOAT));

    const TargetDesc ds = TargetDesc::DepthStencil(1920, 1080);
    CHECK(ds.format == VK_FORMAT_D24_UNORM_S8_UINT);
    CHECK(ds.width == 1920u);
    CHECK(ds.height == 1080u);
    CHECK(ds.isDepth);
    CHECK(ds.hasStencil);
    CHECK(ds.bindlessSampled);
    CHECK((ds.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0);
    CHECK((ds.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);
    CHECK(!ds.SameAllocation(TargetDesc::Depth(1920, 1080)));
    CHECK(ds.SameAllocation(TargetDesc::DepthStencil(1920, 1080, VK_FORMAT_D24_UNORM_S8_UINT, "renamed")));

    const TargetDesc half = TargetDesc::HalfResHdr(1920, 1080);
    CHECK(half.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(half.width == 960u);
    CHECK(half.height == 540u);
    CHECK(!half.isDepth);

    const TargetDesc bloom0 = TargetDesc::BloomLevel(1920, 1080, 0);
    CHECK(bloom0.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK(bloom0.width == 960u);
    CHECK(bloom0.height == 540u);
    CHECK((bloom0.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0);
    CHECK((bloom0.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);

    const TargetDesc bloom11 = TargetDesc::BloomLevel(1920, 1080, 2, VK_FORMAT_B10G11R11_UFLOAT_PACK32);
    CHECK(bloom11.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
    CHECK(bloom11.width == 240u);
    CHECK(bloom11.height == 135u);

    const TargetDesc noise = TargetDesc::BlueNoise(64, 16);
    CHECK(noise.format == VK_FORMAT_R8G8B8A8_UNORM);
    CHECK(noise.width == 64u);
    CHECK(noise.height == 64u);
    CHECK(noise.layers == 16u);
    CHECK((noise.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);
    CHECK(!noise.SameAllocation(TargetDesc::BlueNoise(64, 1)));
}

TEST_CASE("bloom mip chain sizing handles even, odd, small, and 1x1 extents cleanly") {
    // Even 1080p dimensions
    CHECK(BloomMipExtent(1920, 1080, 0) == Extent2D{ 960, 540 });
    CHECK(BloomMipExtent(1920, 1080, 1) == Extent2D{ 480, 270 });
    CHECK(BloomMipExtent(1920, 1080, 2) == Extent2D{ 240, 135 });
    CHECK(BloomMipExtent(1920, 1080, 3) == Extent2D{ 120, 67 });
    CHECK(BloomMipExtent(1920, 1080, 4) == Extent2D{ 60, 33 });
    CHECK(ComputeBloomMipCount(1920, 1080, 5) == 5u);
    CHECK(ComputeBloomMipCount(1920, 1080, 99) == kMaxBloomMips);
    CHECK(ComputeBloomMipCount(1920, 1080, 0) == 0u);

    // Odd dimensions
    CHECK(BloomMipExtent(101, 51, 0) == Extent2D{ 50, 25 });
    CHECK(BloomMipExtent(101, 51, 1) == Extent2D{ 25, 12 });
    CHECK(BloomMipExtent(101, 51, 2) == Extent2D{ 12, 6 });
    CHECK(BloomMipExtent(101, 51, 3) == Extent2D{ 6, 3 });
    CHECK(BloomMipExtent(101, 51, 4) == Extent2D{ 3, 1 });
    CHECK(ComputeBloomMipCount(101, 51, 5) == 5u);

    // Small target stops once reaching 1x1
    CHECK(ComputeBloomMipCount(16, 16, 5) == 4u); // 8, 4, 2, 1
    CHECK(ComputeBloomMipCount(3, 2, 5) == 1u);   // 1x1 on level 0

    // Degenerate 1x1 and 0x0 targets never underflow to 0
    CHECK(BloomMipExtent(1, 1, 0) == Extent2D{ 1, 1 });
    CHECK(BloomMipExtent(1, 1, 4) == Extent2D{ 1, 1 });
    CHECK(BloomMipExtent(0, 0, 0) == Extent2D{ 1, 1 });
    CHECK(BloomMipExtent(1920, 1080, 40) == Extent2D{ 1, 1 });
    CHECK(ComputeBloomMipCount(1, 1, 5) == 1u);
}

TEST_CASE("PostProcessParams defaults and pass wiring counts match expected pipeline topology") {
    const PostProcessParams defaults;
    CHECK(defaults.exposure == doctest::Approx(1.0f));
    CHECK(defaults.bloomStrength > 0.0f);
    CHECK(defaults.bloomThreshold == doctest::Approx(1.0f));
    CHECK(defaults.bloomKnee == doctest::Approx(0.5f));
    CHECK(defaults.bloomMipCount == 5u);
    CHECK(defaults.tonemapOperator == TonemapOperator::Aces);
    CHECK(defaults.ditherStrength == doctest::Approx(1.0f));
    CHECK(defaults.debugView == 0u);

    CHECK(static_cast<uint32_t>(TonemapOperator::None) == 0u);
    CHECK(static_cast<uint32_t>(TonemapOperator::Aces) == 1u);
    CHECK(static_cast<uint32_t>(TonemapOperator::AgX) == 2u);
    CHECK(static_cast<uint32_t>(TonemapOperator::Neutral) == 3u);

    // Full 5-mip Dual-Kawase bloom: 1 prefilter + 4 downsample + 4 upsample + 1 tonemap = 10 passes.
    CHECK(EffectiveBloomMips(1920, 1080, defaults) == 5u);
    CHECK(PostProcessPassCount(1920, 1080, defaults) == 10u);

    // 1x1 target clamps bloom to 1 mip -> prefilter + tonemap = 2 passes.
    CHECK(EffectiveBloomMips(1, 1, defaults) == 1u);
    CHECK(PostProcessPassCount(1, 1, defaults) == 2u);

    // Bloom disabled via strength == 0 -> tonemap only (1 pass).
    PostProcessParams noBloom = defaults;
    noBloom.bloomStrength = 0.0f;
    CHECK(EffectiveBloomMips(1920, 1080, noBloom) == 0u);
    CHECK(PostProcessPassCount(1920, 1080, noBloom) == 1u);

    // Debug view 2 (BloomOnly) forces bloom generation even when bloomStrength == 0.
    noBloom.debugView = static_cast<uint32_t>(PostDebugView::BloomOnly);
    CHECK(EffectiveBloomMips(1920, 1080, noBloom) == 5u);
    CHECK(PostProcessPassCount(1920, 1080, noBloom) == 10u);

    // Bloom disabled via bloomMipCount == 0 -> tonemap only even in BloomOnly debug view.
    noBloom.bloomMipCount = 0u;
    CHECK(EffectiveBloomMips(1920, 1080, noBloom) == 0u);
    CHECK(PostProcessPassCount(1920, 1080, noBloom) == 1u);

    // Wire a mock 3-mip bloom + tonemap FrameGraph and verify exact pass order.
    FrameGraph fg;
    std::vector<std::string> order;
    const char* kPassNames[] = {
        "post-bloom-prefilter",
        "post-bloom-down-1",
        "post-bloom-down-2",
        "post-bloom-up-2",
        "post-bloom-up-1",
        "post-tonemap",
    };
    for (const char* name : kPassNames) {
        fg.AddPass({ name, {}, [&order, name](const FrameContext&) { order.emplace_back(name); }, true });
    }
    const FrameStats stats = fg.Execute({ VK_NULL_HANDLE, nullptr, 1920, 1080, 1 });
    PostProcessParams threeMips = defaults;
    threeMips.bloomMipCount = 3u;
    CHECK(stats.passesExecuted == PostProcessPassCount(1920, 1080, threeMips));
    REQUIRE(order.size() == 6u);
    CHECK(order.front() == "post-bloom-prefilter");
    CHECK(order.back() == "post-tonemap");
}

TEST_CASE("AutoExposureParams defaults, EV100/luminance math, temporal adaptation, and histogram binning") {
    const AutoExposureParams defaults;
    CHECK(defaults.minLogLuminance < defaults.maxLogLuminance);
    CHECK(defaults.lowPercentile >= 0.0f);
    CHECK(defaults.lowPercentile < defaults.highPercentile);
    CHECK(defaults.highPercentile <= 1.0f);
    CHECK(defaults.minEv100 < defaults.maxEv100);
    CHECK(defaults.speedUp > 0.0f);
    CHECK(defaults.speedDown > 0.0f);
    CHECK(defaults.exposureCompensation == doctest::Approx(0.0f));
    CHECK(!defaults.resetAdaptation);
    CHECK(AutoExposure::PassCount() == 2u);

    const ExposureState initState;
    CHECK(sizeof(ExposureState) == 16u);
    CHECK(initState.exposure == doctest::Approx(1.0f));

    // Luminance -> EV100 -> Exposure monotonicity and exact Lagarde/Frostbite calibration.
    const float evDark = LuminanceToEv100(0.05f);
    const float evMid = LuminanceToEv100(0.18f);
    const float evBright = LuminanceToEv100(8.0f);
    CHECK(evDark < evMid);
    CHECK(evMid < evBright);
    CHECK(evBright == doctest::Approx(6.0f).epsilon(1e-4f)); // log2(8.0 * 8.0) = 6.0

    const float expDark = Ev100ToExposure(evDark);
    const float expMid = Ev100ToExposure(evMid);
    const float expBright = Ev100ToExposure(evBright);
    CHECK(expDark > expMid);
    CHECK(expMid > expBright);
    CHECK(expBright == doctest::Approx(1.0f / (1.2f * 64.0f)).epsilon(1e-5f));
    // +1 EV compensation doubles linear exposure multiplier.
    CHECK(Ev100ToExposure(evMid, 1.0f) == doctest::Approx(expMid * 2.0f).epsilon(1e-5f));

    // Temporal adaptation moves monotonically toward target and respects asymmetric speedUp / speedDown.
    CHECK(AdaptEv100(1.0f, 5.0f, 0.0f, 3.0f, 1.5f) == doctest::Approx(1.0f));
    const float stepUp = AdaptEv100(0.0f, 4.0f, 0.25f, 3.0f, 1.5f);
    const float stepDown = AdaptEv100(4.0f, 0.0f, 0.25f, 3.0f, 1.5f);
    CHECK(stepUp > 0.0f);
    CHECK(stepUp < 4.0f);
    CHECK(stepDown < 4.0f);
    CHECK(stepDown > 0.0f);
    // Brightening (speedUp=3.0) moves further in 0.25s than darkening (speedDown=1.5).
    CHECK(stepUp > (4.0f - stepDown));

    // Histogram binning maps near-black to bin 0 and [minLogLum..maxLogLum] across bins [1..255].
    CHECK(LuminanceToHistogramBin(0.0f, defaults.minLogLuminance, defaults.maxLogLuminance) == 0u);
    CHECK(LuminanceToHistogramBin(1e-6f, defaults.minLogLuminance, defaults.maxLogLuminance) == 0u);
    CHECK(LuminanceToHistogramBin(std::exp2(defaults.minLogLuminance), defaults.minLogLuminance, defaults.maxLogLuminance) == 1u);
    CHECK(LuminanceToHistogramBin(std::exp2(defaults.maxLogLuminance), defaults.minLogLuminance, defaults.maxLogLuminance) == 255u);

    const uint32_t binBright = LuminanceToHistogramBin(8.0f, defaults.minLogLuminance, defaults.maxLogLuminance);
    const uint32_t binDark = LuminanceToHistogramBin(0.05f, defaults.minLogLuminance, defaults.maxLogLuminance);
    CHECK(binDark > 1u);
    CHECK(binBright > binDark);
    CHECK(binBright < 255u);

    const float roundTripLogBright = HistogramBinToLogLuminance(binBright, defaults.minLogLuminance, defaults.maxLogLuminance);
    CHECK(roundTripLogBright == doctest::Approx(std::log2(8.0f)).epsilon(0.05f));
}

TEST_CASE("PostDebugView extended values, PostProcessParams autoExposureAddress, and optional FrameGraph profiler") {
    CHECK(static_cast<uint32_t>(DebugView::Final) == 0u);
    CHECK(static_cast<uint32_t>(DebugView::HdrLuminance) == 1u);
    CHECK(static_cast<uint32_t>(DebugView::BloomOnly) == 2u);
    CHECK(static_cast<uint32_t>(DebugView::GBufferNormals) == 3u);
    CHECK(static_cast<uint32_t>(DebugView::GBufferRoughness) == 4u);
    CHECK(static_cast<uint32_t>(DebugView::MotionVectors) == 5u);
    CHECK(static_cast<uint32_t>(DebugView::LinearDepth) == 6u);
    CHECK(static_cast<uint32_t>(DebugView::StencilCategory) == 7u);
    CHECK(static_cast<uint32_t>(DebugView::HiZ) == 8u);

    const PostProcessParams pp;
    CHECK(pp.autoExposureAddress == 0u);

    const GpuProfilerDesc profDesc;
    CHECK(profDesc.maxPasses >= 32u);
    CHECK(profDesc.frameSlots >= 2u);

    // FrameGraph works identically with profiler == nullptr and AttachProfiler(nullptr).
    FrameGraph fg;
    fg.AttachProfiler(nullptr);
    CHECK(fg.Profiler() == nullptr);
    uint32_t calls = 0u;
    fg.AddPass({ "cpu-pass", {}, [&](const FrameContext&) { ++calls; }, true });
    const FrameStats stats = fg.Execute({ VK_NULL_HANDLE, nullptr, 640, 360, 7, nullptr });
    CHECK(calls == 1u);
    CHECK(stats.passesExecuted == 1u);
}
