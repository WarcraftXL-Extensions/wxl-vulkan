// The stream's state chunks: the file header (the backbuffer's size), the device state, the render states, the shader
// registers and their deltas, the buffers table, and the chunks that carry nothing the executor reads. They only
// record what the draws read later (Draws.cpp).
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::OnHeader(const cap::FileHeader& h) {
        m_header = h;
        m_report.width  = h.width;
        m_report.height = h.height;
        if (h.width == 0 || h.height == 0) {
            m_report.error = "capture with a 0x0 back buffer";
            return false;
        }
        return CreateBackbuffer(h.width, h.height);
    }

    bool ReplayExecutor::OnState(const cap::DeviceState& state) {
        m_state = state;
        ++m_stateSerial;
        return true;
    }

    bool ReplayExecutor::OnRenderStates(const cap::RenderState (&states)[cap::kRenderStates]) {
        std::memcpy(m_renderStates, states, sizeof(m_renderStates));
        ++m_stateSerial;
        return true;
    }

    bool ReplayExecutor::OnRegisters(const cap::RegisterFile (&files)[2]) {
        for (uint32_t s = 0; s < 2; s++) {
            std::memcpy(m_registers[s], files[s].rows, sizeof(m_registers[s]));
            m_registersDirty[s] = true;
        }
        return true;
    }

    bool ReplayExecutor::OnConstants(uint32_t target, uint32_t first, uint32_t rows, const float* data) {
        if (target <= 1 && first <= cap::kRegisterRows && rows <= cap::kRegisterRows - first) {
            float* const at = &m_registers[target][first][0];
            if (std::memcmp(at, data, static_cast<size_t>(rows) * 16) != 0) {
                std::memcpy(at, data, static_cast<size_t>(rows) * 16);
                m_registersDirty[target] = true;
            }
        }
        return true;
    }

    bool ReplayExecutor::OnBuffer(const cap::BufferRecord& rec) {
        m_buffers[rec.id] = rec;
        ++m_buffersVersion;
        return true;
    }

    bool ReplayExecutor::OnEnd(const cap::EndRecord&) {
        return true;
    }

    bool ReplayExecutor::OnMirrorFrame(uint32_t /*frame*/, uint32_t /*width*/, uint32_t /*height*/, uint32_t /*slot*/, uint64_t /*requestQpc*/) {
        return true;
    }

} // namespace wxl::vulkan::render::replay
