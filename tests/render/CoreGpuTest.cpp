// The render core on the GPU, out of the game, under the validation layer: on every GPU of the machine that
// meets the floor, a texture uploaded through a frame's staging ring is drawn into an off-screen image through the
// bindless set and a pipeline of the cache, read back and compared texel by texel, over frames that cycle the slots
// in flight and the graveyard. Any validation message fails the test. Also writes the probe's line for this machine.
// Skipped without a Vulkan loader or a GPU that meets the floor.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "GpuRig.hpp"
#include "wxl/vulkan/render/core/GpuTrail.hpp"
#include "wxl/vulkan/render/Probe.hpp"

#include <windows.h>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <vk_mem_alloc.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <cstring>
#include <filesystem>
#include <format>
#include <string>

using namespace wxl::vulkan::render;

namespace {
    /// The game's exe, whose Windows preference the probe reads (WXL_HOST_TEST_WOW_EXE); empty without it: no preference.
    std::wstring WowExe() {
        wchar_t path[MAX_PATH];
        const DWORD n = GetEnvironmentVariableW(L"WXL_HOST_TEST_WOW_EXE", path, MAX_PATH);
        return n && n < MAX_PATH ? std::wstring(path, n) : std::wstring();
    }

    uint32_t Pixel(const uint8_t* bytes, uint32_t width, uint32_t x, uint32_t y) {
        uint32_t value = 0;
        std::memcpy(&value, bytes + (static_cast<size_t>(y) * width + x) * 4, 4);
        return value;
    }
}

TEST_CASE("the probe line of this machine") {
    test::Counters counters;
    ProbeOptions options;
    options.exePath = WowExe();
    const ProbeResult result = Probe(options, Logger(test::Print, &counters));
    std::printf("host: %s\n", result.line.c_str());

    if (!result.loader) {
        MESSAGE("no Vulkan loader: skipped");
        return;
    }

    CHECK(result.adapterCount > 0);
    CHECK(result.floorMet == (result.floorCount > 0));
    CHECK(counters.errors == 0);
}

TEST_CASE("the core draws off screen on every GPU that meets the floor") {
    uint32_t tested = 0;

    for (uint32_t index = 0; index < 8; index++) {
        test::Counters counters;
        counters.quiet = index > 0;
        const Logger log(test::Print, &counters);
        ProbeOptions options;
        options.adapter = std::to_string(index);
        options.validation = true;
        auto contextResult = Context::Create(options, log);

        if (!contextResult) {
            MESSAGE("no GPU that meets the floor: " << contextResult.Failure().what);
            return;
        }

        Context& context = *contextResult.Value();
        const size_t adapterCount = context.Instance().Adapters().size();

        if (std::strcmp(context.Start().choice.rule, "setting") != 0) {
            // Adapter `index` does not exist or does not meet the floor.
            if (index >= adapterCount) {
                break;
            }

            continue;
        }

        REQUIRE_MESSAGE(context.Instance().Validation(), "the 64-bit validation layer must be installed (Vulkan SDK)");
        rhi::Device& device = context.Device();
        const VolkDeviceTable& vk = device.Vk();
        rhi::Allocator& allocator = context.Allocator();
        INFO("GPU ", device.Adapter().name);

        // The bindless set outlives the frames: their deferred work frees its slots when they end.
        auto bindlessResult = core::Bindless::Create(device, core::BindlessDesc());
        auto framesResult = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
        REQUIRE(framesResult);
        REQUIRE(bindlessResult);
        core::Frames& frames = *framesResult.Value();
        core::Bindless& bindless = *bindlessResult.Value();
        core::PipelinesDesc pipelinesDesc;
        pipelinesDesc.cacheFile = (std::filesystem::temp_directory_path() / ("wxl-host-render-gpu-tests-" + std::to_string(index) + ".pipelines")).string();
        auto pipelinesResult = core::Pipelines::Create(device, bindless, pipelinesDesc);
        REQUIRE(pipelinesResult);
        core::Pipelines& pipelines = *pipelinesResult.Value();

        // A 2x2 checker (R8G8B8A8): white, dark / dark, white.
        rhi::ImageDesc textureDesc;
        textureDesc.width = 2;
        textureDesc.height = 2;
        textureDesc.name = "test checker";
        auto textureResult = allocator.CreateImage(textureDesc);
        REQUIRE(textureResult);
        rhi::Image texture = textureResult.Value();
        VkImageViewCreateInfo viewInfo = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        viewInfo.image = texture.handle;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = texture.format;
        viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VkImageView textureView = VK_NULL_HANDLE;
        REQUIRE(vk.vkCreateImageView(device.Handle(), &viewInfo, nullptr, &textureView) == VK_SUCCESS);
        const uint32_t textureSlot = bindless.AddImage(textureView);
        core::SamplerKey nearest;
        nearest.magFilter = VK_FILTER_NEAREST;
        nearest.minFilter = VK_FILTER_NEAREST;
        nearest.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        nearest.addressU = nearest.addressV = nearest.addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        const uint32_t samplerSlot = bindless.Sampler(nearest);
        REQUIRE(textureSlot != core::kNoSlot);
        REQUIRE(samplerSlot != core::kNoSlot);

        // The off-screen target and its readback.
        constexpr uint32_t kSize = 64;
        rhi::ImageDesc targetDesc;
        targetDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
        targetDesc.width = kSize;
        targetDesc.height = kSize;
        targetDesc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        targetDesc.name = "test target";
        auto targetResult = allocator.CreateImage(targetDesc);
        REQUIRE(targetResult);
        rhi::Image target = targetResult.Value();
        viewInfo.image = target.handle;
        viewInfo.format = target.format;
        VkImageView targetView = VK_NULL_HANDLE;
        REQUIRE(vk.vkCreateImageView(device.Handle(), &viewInfo, nullptr, &targetView) == VK_SUCCESS);
        rhi::BufferDesc readbackDesc;
        readbackDesc.size = kSize * kSize * 4;
        readbackDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        readbackDesc.use = rhi::MemoryUse::GpuToCpu;
        readbackDesc.name = "test readback";
        auto readbackResult = allocator.CreateBuffer(readbackDesc);
        REQUIRE(readbackResult);
        rhi::Buffer readback = readbackResult.Value();

        constexpr uint32_t kFrames = 8;
        uint32_t wrong = 0;
        uint64_t last = 0;

        for (uint32_t frame = 0; frame < kFrames; frame++) {
            core::FrameSlot* slot = frames.Begin();
            REQUIRE(slot);
            VkCommandBuffer commands = slot->commands;

            if (frame == 0) {
                const uint32_t texels[4] = { 0xFFFFFFFFu, 0xFF202020u, 0xFF202020u, 0xFFFFFFFFu };
                core::RingSpan staging = slot->staging->Allocate(sizeof(texels));
                REQUIRE(staging.data);
                std::memcpy(staging.data, texels, sizeof(texels));
                test::Barrier(vk, commands, texture.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                              VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy upload = {};
                upload.bufferOffset = staging.offset;
                upload.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                upload.imageExtent = { 2, 2, 1 };
                vk.vkCmdCopyBufferToImage(commands, staging.buffer, texture.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &upload);
                test::Barrier(vk, commands, texture.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                              VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            }

            test::Barrier(vk, commands, target.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, 0,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            const float tint[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            CHECK(test::DrawFull(vk, *slot, pipelines, bindless, targetView, target.format, kSize, kSize, textureSlot, samplerSlot, tint));
            test::Barrier(vk, commands, target.handle, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                          VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy back = {};
            back.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            back.imageExtent = { kSize, kSize, 1 };
            vk.vkCmdCopyImageToBuffer(commands, target.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &back);
            VkBufferMemoryBarrier2 toHost = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            toHost.srcQueueFamilyIndex = toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.buffer = readback.handle;
            toHost.size = VK_WHOLE_SIZE;
            VkDependencyInfo dependency = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &toHost;
            vk.vkCmdPipelineBarrier2(commands, &dependency);

            // Something the GPU uses this frame, freed through the graveyard.
            rhi::BufferDesc scratchDesc;
            scratchDesc.size = 4096;
            scratchDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            auto scratch = allocator.CreateBuffer(scratchDesc);
            REQUIRE(scratch);
            frames.Defer([&allocator, buffer = scratch.Value()]() mutable { allocator.Destroy(buffer); });

            last = frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
            REQUIRE(last != 0);
            REQUIRE(context.Graphics().Wait(last));
            vmaInvalidateAllocation(allocator.Handle(), readback.allocation, 0, VK_WHOLE_SIZE);
            const auto* bytes = static_cast<const uint8_t*>(readback.mapped);
            const uint32_t white = 0xFFFFFFFFu, dark = 0xFF202020u;
            const struct {
                uint32_t x, y, expected;
            } probes[] = { { 8, 8, white }, { 56, 8, dark }, { 8, 56, dark }, { 56, 56, white }, { 31, 31, white }, { 32, 31, dark } };

            for (const auto& p : probes) {
                const uint32_t seen = Pixel(bytes, kSize, p.x, p.y);

                if (seen != p.expected) {
                    if (++wrong <= 4) {
                        MESSAGE("frame " << frame << " pixel (" << p.x << ", " << p.y << ") is 0x" << std::hex << seen << ", expected 0x" << p.expected);
                    }
                }
            }
        }

        CHECK(wrong == 0);
        frames.WaitIdle();
        bindless.RemoveImage(textureSlot, frames);
        frames.Defer([&] {
            vk.vkDestroyImageView(device.Handle(), textureView, nullptr);
            vk.vkDestroyImageView(device.Handle(), targetView, nullptr);
            allocator.Destroy(texture);
            allocator.Destroy(target);
            allocator.Destroy(readback);
        });
        std::printf("render test: %s, %u frames drawn and read back, %u wrong pixels, %u pipelines, memory %s, %u validation messages\n",
                    device.Adapter().name.c_str(), kFrames, wrong, pipelines.Count(), allocator.Budget().c_str(), context.Instance().ValidationMessages());
        pipelinesResult = Error {};
        framesResult = Error {};
        bindlessResult = Error {};

        // The pipeline cache written above is read back by its next creation.
        {
            auto bindlessAgain = core::Bindless::Create(device, core::BindlessDesc());
            REQUIRE(bindlessAgain);
            auto again = core::Pipelines::Create(device, *bindlessAgain.Value(), pipelinesDesc);
            CHECK(again);
        }

        CHECK(context.Instance().ValidationMessages() == 0);
        CHECK(counters.errors == 0);
        tested++;
    }

    MESSAGE(tested << " GPU(s) tested");
}

TEST_CASE("a pipeline the GPU cannot draw is refused once, with its reason") {
    test::Counters counters;
    counters.quiet = true;
    const Logger log(test::Print, &counters);
    ProbeOptions options;
    options.validation = true;
    auto contextResult = Context::Create(options, log);

    if (!contextResult) {
        MESSAGE("no GPU that meets the floor: " << contextResult.Failure().what);
        return;
    }

    Context& context = *contextResult.Value();
    rhi::Device& device = context.Device();
    auto bindlessResult = core::Bindless::Create(device, core::BindlessDesc());
    REQUIRE(bindlessResult);
    const std::filesystem::path folder = std::filesystem::temp_directory_path() / "wxl-host-render-gpu-tests";
    std::error_code error;
    std::filesystem::remove_all(folder, error);
    std::filesystem::create_directories(folder, error);
    core::PipelinesDesc pipelinesDesc;
    pipelinesDesc.cacheFile = (folder / "pipelines.bin").string();
    auto pipelinesResult = core::Pipelines::Create(device, *bindlessResult.Value(), pipelinesDesc);
    REQUIRE(pipelinesResult);
    core::Pipelines& pipelines = *pipelinesResult.Value();

    // A block-compressed format as the colour target: no GPU draws into it, the check says so before the driver.
    core::GraphicsPipelineDesc bad = test::TrianglePipeline(VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
    CHECK(pipelines.Get(bad) == VK_NULL_HANDLE);
    CHECK(pipelines.Get(bad) == VK_NULL_HANDLE);  // asked again: refused at once, not said again
    CHECK(pipelines.TakeRefused() == 1);
    REQUIRE(pipelines.Refusals().size() == 1);
    const core::PipelineRefusal& refusal = pipelines.Refusals().front();
    CHECK(refusal.key == core::Pipelines::Key(bad));
    CHECK(refusal.result == VK_ERROR_FORMAT_NOT_SUPPORTED);
    CHECK(refusal.what.find("BC1_RGBA_UNORM") != std::string::npos);
    CHECK(refusal.description.find("colour 0 BC1_RGBA_UNORM") != std::string::npos);
    CHECK(std::filesystem::exists(folder / "refused-pipelines" / std::format("{:016x}.txt", refusal.key)));
    CHECK(counters.errors == 1);

    // The same programs into a format it draws into: made.
    core::GraphicsPipelineDesc good = test::TrianglePipeline(VK_FORMAT_R8G8B8A8_UNORM);
    CHECK(pipelines.Get(good) != VK_NULL_HANDLE);
    CHECK(pipelines.TakeRefused() == 0);
    CHECK(context.Instance().ValidationMessages() == 0);
}

// The GPU's trail under the validation layer: its markers inside and outside a render pass are valid, the
// numbers the GPU wrote are the slot's last point once its frame is done, and the report names the points.
TEST_CASE("the GPU trail says how far each frame slot got") {
    test::Counters counters;
    const Logger log(test::Print, &counters);
    ProbeOptions options;
    options.validation = true;
    auto contextResult = Context::Create(options, log);
    if (!contextResult) {
        MESSAGE("no GPU that meets the floor: " << contextResult.Failure().what);
        return;
    }
    Context& context = *contextResult.Value();
    rhi::Device& device = context.Device();
    if (!device.Enabled().bufferMarker) {
        MESSAGE("no VK_AMD_buffer_marker on " << device.Adapter().name << ": skipped");
        return;
    }
    REQUIRE_MESSAGE(context.Instance().Validation(), "the 64-bit validation layer must be installed (Vulkan SDK)");
    const VolkDeviceTable& vk = device.Vk();
    rhi::Allocator& allocator = context.Allocator();
    core::FramesDesc framesDesc;
    framesDesc.inFlight = 2;
    auto framesResult = core::Frames::Create(device, allocator, context.Graphics(), framesDesc);
    REQUIRE(framesResult);
    core::Frames& frames = *framesResult.Value();
    std::string why;
    std::unique_ptr<core::GpuTrail> trail = core::GpuTrail::Create(device, allocator, frames.InFlight(), 2, why);
    INFO("trail: ", why);
    REQUIRE(trail);
    CHECK(trail->Draws());

    // A render pass on a small target, so that markers land inside one too.
    rhi::ImageDesc targetDesc;
    targetDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    targetDesc.width = 16;
    targetDesc.height = 16;
    targetDesc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    auto targetResult = allocator.CreateImage(targetDesc);
    REQUIRE(targetResult);
    rhi::Image target = targetResult.Value();
    VkImageViewCreateInfo viewInfo = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    viewInfo.image = target.handle;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = target.format;
    viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    VkImageView targetView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &viewInfo, nullptr, &targetView) == VK_SUCCESS);

    auto name = [](const core::TrailEvent& ev) { return std::format("kind {} a {}", static_cast<uint32_t>(ev.kind), ev.a); };

    // Frame 1 on slot 0: submitted and waited for.
    core::FrameSlot* slot = frames.Begin();
    REQUIRE(slot);
    trail->Begin(slot->index, slot->commands);
    trail->Mark(core::TrailKind::FrameBegin, 1, 0);
    test::Barrier(vk, slot->commands, target.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    trail->Mark(core::TrailKind::Pass, 0, 0, (16u << 16) | 16u, 0, 0);
    VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    color.imageView = targetView;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
    rendering.renderArea = { { 0, 0 }, { 16, 16 } };
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vk.vkCmdBeginRendering(slot->commands, &rendering);
    trail->Mark(core::TrailKind::Draw, 0, 0x11, 0x22, 3, 4);  // inside the pass, as level 2 marks each draw
    vk.vkCmdEndRendering(slot->commands);
    trail->Mark(core::TrailKind::PassEnd, 0, 0, 0, 1);
    trail->Mark(core::TrailKind::Submit, 0);
    const uint64_t value = frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
    trail->Submitted(1, value);
    REQUIRE(value);
    REQUIRE(context.Graphics().Wait(value));

    // Frame 2 on slot 1: recorded, never submitted.
    slot = frames.Begin();
    REQUIRE(slot);
    trail->Begin(slot->index, slot->commands);
    trail->Mark(core::TrailKind::FrameBegin, 2, 0);

    const std::vector<std::string> lines = trail->Report(context.Graphics().Completed(), name);
    for (const std::string& line : lines) std::printf("%s\n", line.c_str());
    REQUIRE(lines.size() >= 2);
    // Slot 0 first (the oldest submission): done, its five points begun and finished (ids 1 to 5).
    CHECK(lines[0].find("slot 0: client frame 1") != std::string::npos);
    CHECK(lines[0].find("markers read: began 5, finished 5") != std::string::npos);
    CHECK(lines[0].find("all done") != std::string::npos);
    // Slot 1: being recorded, nothing reached.
    CHECK(lines[1].find("slot 1: frame being recorded") != std::string::npos);
    CHECK(lines[1].find("not submitted") != std::string::npos);

    const uint64_t closing = frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
    trail->Submitted(2, closing);
    REQUIRE(context.Graphics().Wait(closing));
    vk.vkDestroyImageView(device.Handle(), targetView, nullptr);
    allocator.Destroy(target);
    trail.reset();
    CHECK(counters.errors == 0);
    CHECK(counters.warnings == 0);
}
