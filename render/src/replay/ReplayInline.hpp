// Inline hot-path helpers of ReplayExecutor, included at the bottom of ReplayExecutor.hpp.

#pragma once

namespace wxl::vulkan::render::replay {

    inline void ReplayExecutor::TrailSlotBegun() {
        if (!m_trail || !m_slot) return;
        m_trail->Begin(m_slot->index, m_slot->commands);
        m_trail->Mark(core::TrailKind::FrameBegin, static_cast<uint32_t>(m_frameSerial), 0);
    }

    inline void ReplayExecutor::Trail(core::TrailKind kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t e) {
        if (m_trail) m_trail->Mark(kind, a, b, c, d, e);
    }

    inline void ReplayExecutor::TrailDraw(const cap::DrawRecord& draw, const TranslatedShader* vsProg, const TranslatedShader* psProg,
                                          const shaders::Dx9Push& push) {
        if (m_trail && m_trail->Draws())
            m_trail->Mark(core::TrailKind::Draw, m_frameDraws, vsProg ? static_cast<uint32_t>(vsProg->dx9Hash) : 0u,
                          psProg ? static_cast<uint32_t>(psProg->dx9Hash) : 0u, draw.count,
                          (static_cast<uint64_t>(draw.start) << 8) | (draw.primType & 0xFFu),
                          push.vertexRegisters, push.pixelRegisters);
    }

    template <class Address>
    bool ReplayExecutor::RegistersAddress(uint32_t stage, const legacy::Dx9Translation& tr, Address& address) {
        const bool     fullFile    = tr.intRegisters || tr.boolRegisters;
        const uint32_t neededRows  = std::clamp(tr.floatRows, 1u, static_cast<uint32_t>(RENDER_DX9_FLOAT_REGISTERS));
        const uint32_t neededBytes = fullFile ? static_cast<uint32_t>(RENDER_DX9_REGISTER_BYTES) : (neededRows * 16u);
        const bool     stale       = m_registersBegun[stage] != m_slot->begun;
        if (stale && !m_registersDirty[stage] && m_registersSlot[stage] == m_slot && m_registersAddress[stage])
            Suspect("a register file's address kept from an earlier command buffer of its frame slot (made again)",
                    std::format("stage {}, address {:#x}, command buffer {} then {}", stage == 0 ? "vertex" : "pixel", m_registersAddress[stage],
                                m_registersBegun[stage], m_slot->begun));
        if (stale || m_registersDirty[stage] || m_registersSlot[stage] != m_slot || !m_registersAddress[stage] ||
            m_registersBytes[stage] < neededBytes) {
            const core::RingSpan sp = m_slot->constants->Allocate(neededBytes, 16);
            if (!sp.data) {
                m_report.error = stage == 0 ? "constants ring full (vs registers)" : "constants ring full (ps registers)";
                return false;
            }
            if (fullFile) {
                std::memcpy(sp.data, m_registers[stage], sizeof(m_registers[stage]));
                std::memset(static_cast<uint8_t*>(sp.data) + sizeof(m_registers[stage]), 0,
                            RENDER_DX9_REGISTER_BYTES - sizeof(m_registers[stage]));
            } else {
                std::memcpy(sp.data, m_registers[stage], neededBytes);
            }
            m_registersAddress[stage] = sp.address;
            m_registersSlot[stage]    = m_slot;
            m_registersBegun[stage]   = m_slot->begun;
            m_registersBytes[stage]   = neededBytes;
            m_registersDirty[stage]   = false;
            m_frameRegisterBytes += neededBytes;
            m_report.registerBytesAllocated += neededBytes;
        }
        address = m_registersAddress[stage];
        return true;
    }

    inline uint64_t ReplayExecutor::SlotRingBytes() const {
        return m_slot->staging->Used() + (m_slot->system ? m_slot->system->Used() / SystemFlushShare() : 0);
    }

    inline bool ReplayExecutor::DepthHasStencil() const {
        return m_depthFormat == VK_FORMAT_D24_UNORM_S8_UINT || m_depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT;
    }

    inline VkImageAspectFlags ReplayExecutor::DepthAspectMask() const {
        return DepthHasStencil() ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_DEPTH_BIT;
    }

    inline void ReplayExecutor::TargetDimensions(uint32_t& w, uint32_t& h) const {
        if (m_currentColorTex == 0) {
            w = m_report.width;
            h = m_report.height;
            return;
        }
        auto it = m_textures.find(m_currentColorTex);
        w = it != m_textures.end() ? (std::max)(it->second.record.width, 1u) : m_report.width;
        h = it != m_textures.end() ? (std::max)(it->second.record.height, 1u) : m_report.height;
    }

    inline VkFormat ReplayExecutor::ColorFormat() const {
        if (m_currentColorTex == 0) return VK_FORMAT_B8G8R8A8_UNORM;
        auto it = m_textures.find(m_currentColorTex);
        return it != m_textures.end() ? it->second.image.format : VK_FORMAT_B8G8R8A8_UNORM;
    }

    inline void ReplayExecutor::TransitionTexture(VkImage img, VkImageAspectFlags aspect, VkImageLayout& current, VkImageLayout desired,
                                                  uint32_t mips, uint32_t layers) {
        if (current == desired) return;
        ++m_frameLayoutChanges;
        m_gapBits |= kGapLayout;
        VkPipelineStageFlags2 srcS = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkAccessFlags2        srcA = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        if (current == VK_IMAGE_LAYOUT_UNDEFINED) {
            srcS = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            srcA = 0;
        }
        const VkPipelineStageFlags2 dstS = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        const VkAccessFlags2        dstA = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        ImageBarrier(m_device->Vk(), m_slot->commands, img, aspect, current, desired, srcS, srcA, dstS, dstA, mips, layers);
        current = desired;
    }

    inline bool ReplayExecutor::ActiveHasDepth() const {
        if (m_currentDepthTex == 0) return true;
        return DepthTarget() != nullptr;
    }

    inline const GpuTexture* ReplayExecutor::DepthTarget() const {
        auto it = m_textures.find(m_currentDepthTex);
        if (it == m_textures.end() || !it->second.isDepth || !it->second.rtView) return nullptr;
        uint32_t w = 1, h = 1;
        TargetDimensions(w, h);
        if (it->second.image.width < w || it->second.image.height < h) return nullptr;
        return &it->second;
    }

    inline void ReplayExecutor::ProfileBegin(VkCommandBuffer cmd) {
        m_profPending = m_profiling && m_profDraws.size() < kProfileDraws;
        if (!m_profPending) return;
        m_device->Vk().vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_profPool,
                                            2 + 2 * static_cast<uint32_t>(m_profDraws.size()));
    }

    inline void ReplayExecutor::BindIndex(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
        if (m_bound.indexBuffer == buffer && m_bound.indexOffset == offset && m_bound.indexType == static_cast<int64_t>(type)) return;
        m_device->Vk().vkCmdBindIndexBuffer(cmd, buffer, offset, type);
        m_bound.indexBuffer = buffer;
        m_bound.indexOffset = offset;
        m_bound.indexType   = type;
    }

    inline double ReplayExecutor::DrawLap(uint32_t step) {
        if (!m_drawTimed) return 0;
        const double now = NowUs();
        m_drawStepUs[step] += now - m_drawLapUs;
        m_drawLapUs = now;
        return now;
    }

} // namespace wxl::vulkan::render::replay
