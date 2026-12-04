// The fixed-function pipeline of the stream's draws that name no program: the texture coordinates it generates
// (TexGenSync) and the description of the draw's fixed state and constants (BuildFixedDescriptor). Used by
// the live switch session and by wxl-vulkan-gx-replay alike.

#pragma once

#include <cstdint>

#include "wxl/host/capture/Format.hpp"
#include "wxl/vulkan/render/legacy/Dx9Fixed.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"
#include "replay/Common.hpp"

namespace wxl::vulkan::render::replay {

    cap::Matrix Identity44();
    cap::Matrix Mul44(const cap::Matrix& a, const cap::Matrix& b);
    cap::Matrix AffineInverse44(const cap::Matrix& v);
    cap::Matrix Inverse44(const cap::Matrix& v);

    /// The texture generation matrices of the stages (CGxDevice::m_texGen), made by the host as the D3D9 backend
    /// makes them. The matrix is made from the view (and the world) of the first draw that sees a new
    /// EGxTexGen value, and kept while the value stays, as D3D9 keeps it. See FixedPipeline.cpp for the sources.
    struct TexGenSync {
        static constexpr uint32_t kUnknown = 0xFFFFFFFFu;
        uint32_t    sent[RENDER_DX9_FIXED_STAGES];
        bool        identity[RENDER_DX9_FIXED_STAGES];
        cap::Matrix matrix[RENDER_DX9_FIXED_STAGES];

        TexGenSync() { Reset(); }

        void Reset() {
            for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
                sent[s]     = kUnknown;
                identity[s] = true;
                matrix[s]   = Identity44();
            }
        }

        void Sync(const cap::DeviceState& state, const cap::RenderState (&rs)[cap::kRenderStates]);
    };

    /// The fixed pipeline's description of a draw, and with @p fvOut and @p fpOut its constants (a draw
    /// whose two programs are the game's needs the description only, for its state key).
    void BuildFixedDescriptor(const cap::DeviceState& state, const cap::RenderState (&rs)[cap::kRenderStates], const TexGenSync& texGens,
                              legacy::Dx9FixedDesc& desc, shaders::Dx9FixedVertex* fvOut, shaders::Dx9FixedPixel* fpOut);

} // namespace wxl::vulkan::render::replay
