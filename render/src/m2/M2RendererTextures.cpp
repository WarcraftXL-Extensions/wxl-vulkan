/// Per-instance replaceable and composited texture override management for M2Renderer.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <algorithm>

namespace wxl::vulkan::render::m2 {

    void M2Renderer::UpsertTexOverrides(std::span<const wxl::host::capture::NativeM2TexOverrideView> entries) {
        for (const wxl::host::capture::NativeM2TexOverrideView& e : entries) {
            if (e.slotId >= kMaxSlots) {
                continue;
            }
            if (e.kind == wxl::host::capture::kNativeM2TexOverrideClear) {
                ClearInstanceTexOverrides(e.slotId);
            } else if (e.kind == wxl::host::capture::kNativeM2TexOverrideGxTexId) {
                SetInstanceGxTexOverride(e.slotId, e.texIndex, e.gxTexId);
            } else if (e.kind == wxl::host::capture::kNativeM2TexOverrideBlpPath) {
                SetInstanceBlpTexOverride(e.slotId, e.texIndex, e.blpPath);
            }
        }
    }

    void M2Renderer::SetInstanceGxTexOverride(uint32_t slotId, uint16_t texIndex, uint64_t gxTexId) {
        if (slotId >= kMaxSlots || texIndex >= wxl::host::capture::kNativeM2MaxTextures || gxTexId == 0u) {
            return;
        }
        SlotTexOverrides& slotOv = m_texOverrides[slotId];
        slotOv.maxTexIndex       = (std::max)(slotOv.maxTexIndex, texIndex);
        for (TexOverrideBinding& b : slotOv.bindings) {
            if (b.texIndex == texIndex) {
                b.kind    = wxl::host::capture::kNativeM2TexOverrideGxTexId;
                b.gxTexId = gxTexId;
                b.blpKey  = 0u;
                return;
            }
        }
        TexOverrideBinding binding{};
        binding.texIndex = texIndex;
        binding.kind     = wxl::host::capture::kNativeM2TexOverrideGxTexId;
        binding.gxTexId  = gxTexId;
        slotOv.bindings.push_back(binding);
    }

    void M2Renderer::SetInstanceBlpTexOverride(uint32_t slotId, uint16_t texIndex, std::string_view blpPath) {
        if (slotId >= kMaxSlots || texIndex >= wxl::host::capture::kNativeM2MaxTextures || blpPath.empty() || !m_cache) {
            return;
        }
        uint64_t texKey = 0u;
        m_cache->GetOrRequestTexture(blpPath, &texKey);
        if (texKey == 0u) {
            return;
        }

        SlotTexOverrides& slotOv = m_texOverrides[slotId];
        slotOv.maxTexIndex       = (std::max)(slotOv.maxTexIndex, texIndex);
        for (TexOverrideBinding& b : slotOv.bindings) {
            if (b.texIndex == texIndex) {
                b.kind    = wxl::host::capture::kNativeM2TexOverrideBlpPath;
                b.gxTexId = 0u;
                b.blpKey  = texKey;
                return;
            }
        }
        TexOverrideBinding binding{};
        binding.texIndex = texIndex;
        binding.kind     = wxl::host::capture::kNativeM2TexOverrideBlpPath;
        binding.blpKey   = texKey;
        slotOv.bindings.push_back(binding);
    }

    void M2Renderer::ClearInstanceTexOverrides(uint32_t slotId) noexcept {
        m_texOverrides.erase(slotId);
    }

    uint32_t M2Renderer::BuildPassTexOverrides(uint32_t usedGroups,
                                               const M2DrawContext& ctx,
                                               uint32_t baseWordOffset) {
        m_passTexOverrides.clear();
        m_slotTexOverrideMeta.clear();
        if (m_texOverrides.empty()) {
            return 0u;
        }

        for (uint32_t g = 0u; g < usedGroups; ++g) {
            const ModelGroup& group = m_groups[g];
            for (const GroupEntry& ge : group.entries) {
                const uint32_t slotId = ge.slotId;
                if (m_slotTexOverrideMeta.contains(slotId)) {
                    continue;
                }
                const auto ovIt = m_texOverrides.find(slotId);
                if (ovIt == m_texOverrides.end() || ovIt->second.bindings.empty()) {
                    continue;
                }

                const SlotTexOverrides& slotOv = ovIt->second;
                const uint32_t          count  = (std::min<uint32_t>)(
                    static_cast<uint32_t>(slotOv.maxTexIndex) + 1u, wxl::host::capture::kNativeM2MaxTextures);
                const uint32_t localStart  = static_cast<uint32_t>(m_passTexOverrides.size());
                const uint32_t globalStart = baseWordOffset + localStart;
                if (globalStart >= 0x00FFFFFFu || count == 0u) {
                    continue;
                }

                m_passTexOverrides.resize(static_cast<size_t>(localStart) + count, core::kNoSlot);
                bool anyResolved = false;
                for (const TexOverrideBinding& b : slotOv.bindings) {
                    if (b.texIndex >= count) {
                        continue;
                    }
                    uint32_t resolvedSlot = core::kNoSlot;
                    if (b.kind == wxl::host::capture::kNativeM2TexOverrideGxTexId) {
                        if (ctx.resolveGxTexture) {
                            resolvedSlot = ctx.resolveGxTexture(ctx.resolveGxTextureUser, b.gxTexId);
                        }
                    } else if (b.kind == wxl::host::capture::kNativeM2TexOverrideBlpPath && m_cache) {
                        resolvedSlot = m_cache->GetTextureSlot(b.blpKey);
                    }
                    if (resolvedSlot != core::kNoSlot) {
                        m_passTexOverrides[static_cast<size_t>(localStart) + b.texIndex] = resolvedSlot;
                        anyResolved = true;
                    }
                }

                if (!anyResolved) {
                    m_passTexOverrides.resize(localStart);
                    continue;
                }

                const uint32_t meta = (globalStart & 0x00FFFFFFu) | ((count & 0xFFu) << 24u);
                m_slotTexOverrideMeta.emplace(slotId, meta);
            }
        }

        return static_cast<uint32_t>(m_passTexOverrides.size());
    }

} // namespace wxl::vulkan::render::m2
