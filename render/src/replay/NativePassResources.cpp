// The native passes' resources: their graphics pipelines (the shared full-screen vertex program and the pass's pixel
// program) and the copy of the scene a pass reads when it draws over the image it reads.

#include "replay/ReplayExecutor.hpp"

#include "kNativeFullscreenVs.hpp"

#include <utility>

namespace wxl::vulkan::render::replay {

    VkPipeline ReplayExecutor::NativePipeline(const native::Module& module, VkFormat format, bool blend) {
        const uint64_t key = module.hash ^ (static_cast<uint64_t>(format) * 0x9E3779B97F4A7C15ull) ^ (blend ? 0xB1E2D3C4A5968778ull : 0ull);
        if (const auto found = m_nativePipelines.find(key); found != m_nativePipelines.end()) return found->second;

        static const uint64_t vertexKey = core::Pipelines::CodeKey(kNativeFullscreenVs, sizeof(kNativeFullscreenVs));
        core::GraphicsPipelineDesc desc;
        desc.vertex           = { kNativeFullscreenVs, sizeof(kNativeFullscreenVs), "VsMain" };
        desc.vertex.codeKey   = vertexKey;
        desc.fragment         = { module.words.data(), module.words.size() * 4, "PsMain" };
        desc.fragment.codeKey = core::Pipelines::CodeKey(module.words.data(), module.words.size() * 4);
        desc.topology         = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        desc.colorCount       = 1;
        desc.colorFormats[0]  = format;
        desc.depthFormat      = VK_FORMAT_UNDEFINED;
        if (blend) {
            desc.blend[0].enable   = true;
            desc.blend[0].srcColor = VK_BLEND_FACTOR_SRC_ALPHA;
            desc.blend[0].dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            desc.blend[0].srcAlpha = VK_BLEND_FACTOR_ZERO;
            desc.blend[0].dstAlpha = VK_BLEND_FACTOR_ONE;
        }
        desc.name = "native-pass";
        const VkPipeline pipeline = m_pipelines->Get(desc);
        m_nativePipelines.emplace(key, pipeline);
        return pipeline;
    }

    bool ReplayExecutor::EnsureNativeScene(uint32_t w, uint32_t h, VkFormat format) {
        if (m_nativeSceneView && m_nativeSceneW == w && m_nativeSceneH == h && m_nativeSceneFormat == format) return true;
        RetireNativeScene();
        rhi::ImageDesc desc;
        desc.format = format;
        desc.width  = w;
        desc.height = h;
        desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.name   = "native-pass-scene";
        auto res    = m_allocator->CreateImage(desc);
        if (!res) return false;
        m_nativeScene = res.Value();
        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = m_nativeScene.handle;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &iv, nullptr, &m_nativeSceneView) != VK_SUCCESS) {
            m_allocator->Destroy(m_nativeScene);
            m_nativeScene     = {};
            m_nativeSceneView = VK_NULL_HANDLE;
            return false;
        }
        m_nativeSceneSlot = m_bindless->AddImage(m_nativeSceneView);
        if (m_nativeSceneSlot == core::kNoSlot) {
            RetireNativeScene();
            return false;
        }
        m_nativeSceneLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        m_nativeSceneW      = w;
        m_nativeSceneH      = h;
        m_nativeSceneFormat = format;
        return true;
    }

    void ReplayExecutor::RetireNativeScene() {
        if (!m_nativeScene.handle && !m_nativeSceneView) return;
        if (m_bindless && m_frames && m_nativeSceneSlot != core::kNoSlot) m_bindless->RemoveImage(m_nativeSceneSlot, *m_frames);
        rhi::Device*    dev   = m_device;
        rhi::Allocator* alloc = m_allocator;
        rhi::Image      img   = m_nativeScene;
        VkImageView     view  = m_nativeSceneView;
        m_nativeScene         = {};
        m_nativeSceneView     = VK_NULL_HANDLE;
        m_nativeSceneSlot     = core::kNoSlot;
        m_nativeSceneW = m_nativeSceneH = 0;
        m_nativeSceneLayout   = VK_IMAGE_LAYOUT_UNDEFINED;
        auto destroyFn = [dev, alloc, img, view]() mutable {
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
        };
        if (m_frames) m_frames->Defer(std::move(destroyFn));
        else destroyFn();
    }

} // namespace wxl::vulkan::render::replay
