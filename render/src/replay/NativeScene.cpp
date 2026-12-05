// The scene's information the native passes read (wxl.gxnative version 3):
//   - the frame block: what the terminal's kChunkNativeFrame says of the world at its begin (CGWorldFrame::OnWorldRender),
//     written after every pass's parameters (NativeInterface.h NativeFrame);
//   - the world's linear depth (R32F, yards) and its Hi-Z (RG32F min/max, half the resolution and down), made the first
//     time a pass of the frame asks for them (kNativePassLinearDepth);
//   - the frame before's linear depth and colour (kNativePassHistory): taken at each world's end (kNativeFrameWorldEnd)
//     for kNativeHistoryFrames frames.
//
// Native images and static file uploads (KTX2, DDS) live in NativeImages.cpp; shared volumes live in NativeVolumes.cpp.
// The frame block is written in NativeFrameBlock.cpp; the linear depth and its Hi-Z are made in NativeLinearDepth.cpp.

#include "replay/ReplayExecutor.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <string>
#include <utility>

namespace wxl::vulkan::render::replay {

    namespace {
        /// The frames the history is still taken for after the last pass that asked for it (estimated: two seconds at 60).
        constexpr uint32_t kNativeHistoryFrames = 120;
    }

    bool ReplayExecutor::OnNativeFrame(const cap::NativeFrameRecord& frame) {
        if (frame.event == cap::kNativeFrameWorldBegin) {
            if (!(frame.flags & cap::kNativeFrameWorld)) return true;
            if (m_sceneHasCur && m_sceneCurFrame != m_nativeFrame) {
                m_scenePrev    = m_sceneCur;
                m_sceneHasPrev = true;
            }
            m_sceneCur        = frame;
            m_sceneHasCur     = true;
            m_sceneCurFrame   = m_nativeFrame;
            m_hasVisualSunDir = false;
            m_visualSunDot    = -2.0f;
            ++m_worldsBegun;
            if (!m_sceneSaid) {
                m_sceneSaid      = true;
                const float* v   = frame.viewport;
                const float  pa  = frame.projection[14], pb = frame.projection[10];
                std::string note = std::format(
                    "native frame block: first world at client frame {}: viewport x {:.4f}..{:.4f} y {:.4f}..{:.4f}, depth range "
                    "{:.4f}..{:.4f}, projA {:.4f} projB {:.6f} (near {:.3f} yd), eye ({:.1f}, {:.1f}, {:.1f}), clock {:.3f} s; the passes read it "
                    "after their parameters",
                    frame.clientFrame, v[0], v[1], v[2], v[3], v[4], v[5], pa, pb, pb != 0.0f ? -pa / pb : 0.0f, frame.camera[0], frame.camera[1],
                    frame.camera[2], frame.seconds);
                m_report.nativePassNotes.push_back(note);
                m_nativeNotes.push_back(std::move(note));
            }
            return true;
        }
        if (frame.event == cap::kNativeFrameWorldEnd) m_sceneTag = 0;
        if (m_slot && m_hasBackbuffer && m_historyWanted && m_nativeFrame - m_historyWanted <= kNativeHistoryFrames) NativeTakeHistory();
        return true;
    }

    bool ReplayExecutor::OnSceneTag(uint32_t tag) {
        m_sceneTag = tag & 0xFFu;
        return true;
    }

    bool ReplayExecutor::OnNativeEnv(const cap::NativeEnvRecord& env) {
        m_envCur      = env;
        m_envHasCur   = (env.flags & cap::kNativeEnvValid) != 0;
        m_envCurFrame = m_nativeFrame;
        return true;
    }

    bool ReplayExecutor::OnNativeLights(const cap::NativePointLight* lights, uint32_t count) {
        count = (std::min)(count, cap::kNativeLightsMaxCount);
        m_frameLightsCpu.clear();
        m_frameLightsAddr  = 0;
        m_frameLightsCount = 0;
        m_frameLightsSlot  = nullptr;
        m_frameLightsBegun = 0;
        if (!lights || count == 0) return true;
        m_frameLightsCpu.assign(lights, lights + count);
        if (m_slot && m_slot->constants) {
            const size_t         bytes = static_cast<size_t>(count) * sizeof(cap::NativePointLight);
            const core::RingSpan sp    = m_slot->constants->Allocate(bytes, 16);
            if (sp.data) {
                std::memcpy(sp.data, lights, bytes);
                m_frameLightsAddr  = sp.address;
                m_frameLightsCount = count;
                m_frameLightsSlot  = m_slot;
                m_frameLightsBegun = m_slot->begun;
            }
        }
        return true;
    }

    void ReplayExecutor::NativeScenePrepare(const NativeRun& run, std::string& remark) {
        if (run.record.flags & cap::kNativePassHistory) {
            if (!m_historyWanted) {
                std::string note = std::format("native pass {} asks for the frame before: its linear depth and colour are kept at each world's end "
                                               "from now on, while a pass asks for them ({} frames after the last)",
                                               run.name, kNativeHistoryFrames);
                m_report.nativePassNotes.push_back(note);
                m_nativeNotes.push_back(std::move(note));
            }
            m_historyWanted = m_nativeFrame;
        }
        if (run.record.flags & cap::kNativePassLinearDepth) {
            std::string why;
            if (!EnsureNativeLinearDepth(why) && remark.empty()) remark = "its linear depth could not be made (" + why + "): it reads none";
        }
        if (run.record.flags & cap::kNativePassReadsStencil) {
            if (!DepthHasStencil()) {
                if (remark.empty()) remark = "this GPU depth format has no stencil aspect: it reads no stencil";
            } else if (!EnsureSceneDepthSnapshot() || m_sceneStencilCopySlot == core::kNoSlot) {
                if (remark.empty()) remark = "its stencil snapshot could not be made: it reads no stencil";
            }
        }
    }

    void ReplayExecutor::NativeTakeHistory() {
        EndRendering();
        std::string why;
        if (!EnsureNativeLinearDepth(why)) {
            NativeSay("(history)", why, std::format("native history not taken: {} (said once)", why));
            return;
        }
        const uint32_t w = m_report.width, h = m_report.height, k = m_nativeFrame & 1u;
        NativeImage&   col = m_prevColour[k];
        if (col.width != w || col.height != h) {
            RetireNativeImage(col);
            if (!MakeNativeImage(col, VK_IMAGE_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, w, h, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 false, "native-prev-colour", why)) {
                NativeSay("(history)", why, std::format("native history not taken: {} (said once)", why));
                return;
            }
        }
        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        m_gapBits |= kGapPass;
        const int32_t stamp = NativeStampBegin(cmd, "wxl-host/(history)");
        VkImageCopy region    = {};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.extent         = { w, h, 1 };
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);
        NativeImageLayout(col, 0, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vk.vkCmdCopyImage(cmd, ActiveBackbuffer().handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, col.image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        NativeImageLayout(col, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 1, 1);
        NativeStampEnd(cmd, stamp);
        m_bound            = {};
        m_historyFrame     = m_nativeFrame;
        m_historyFrames[k] = m_nativeFrame;
    }

    void ReplayExecutor::ShutdownNativeScene() {
        if (m_hizBuffer.handle) m_allocator->Destroy(m_hizBuffer);
        m_hizBuffer = {};
        m_hizW0 = m_hizH0 = m_hizLevels = m_hizTexels = 0;
        for (uint32_t k = 0; k < 2; ++k) {
            DestroyNativeImageNow(m_linearDepths[k]);
            DestroyNativeImageNow(m_prevColour[k]);
            m_linearFrames[k] = m_historyFrames[k] = 0;
        }
        for (auto& [key, file] : m_nativeFiles) DestroyNativeImageNow(file->image);
        m_nativeFiles.clear();
        m_nativeFileBytes = 0;
        m_linearFrame = m_historyFrame = m_historyWanted = 0;
    }

} // namespace wxl::vulkan::render::replay
