// The persistent GX session of the Vulkan switch (live). One session lasts as long as the game's
// stream: the engine's gateway creates it with the two shared images Wow.exe shows, feeds its Sink() the client's
// stream chunks, and ends each frame with EndFrame, which hands the frame over in a shared image and returns its figures.
//
// It is a thin face on replay::ReplayExecutor (replay/ReplayExecutor.hpp), which does all the work; the offline tool that
// replays a recorded capture on the same executor is in GxReplay.cpp.

#include "wxl/vulkan/render/GxSession.hpp"

#include <algorithm>

#include "wxl/vulkan/render/GxReplay.hpp"
#include "replay/ReplayExecutor.hpp"

namespace wxl::vulkan::render {

    namespace cap = wxl::host::capture;

    struct GxSession::Impl {
        GxReplayOptions                 options;
        GxReplayReport                  report;
        std::unique_ptr<replay::ReplayExecutor> exec;
    };

    Result<std::unique_ptr<GxSession>> GxSession::Create(Context& context, const GxSessionDesc& desc) {
        std::unique_ptr<GxSession> session(new GxSession());
        session->m_impl                 = std::make_unique<Impl>();
        session->m_impl->options.strictShaders = false;
        session->m_impl->options.validation    = false;
        session->m_impl->exec = std::make_unique<replay::ReplayExecutor>(
            session->m_impl->options, session->m_impl->report, &context, &desc);
        if (!session->m_impl->exec->InitializeLive()) {
            return Error{ session->m_impl->report.error.empty() ? "GxSession::Create failed"
                                                                : session->m_impl->report.error,
                          VK_ERROR_INITIALIZATION_FAILED };
        }
        return session;
    }

    GxSession::~GxSession() = default;

    cap::StreamSink& GxSession::Sink() {
        return *m_impl->exec;
    }

    const std::string& GxSession::LastError() const {
        return m_impl->report.error;
    }

    bool GxSession::BeginFrame(std::string& error) {
        return m_impl->exec->BeginFrame(error);
    }

    void GxSession::SetAlphaTestVariants(bool on) {
        m_impl->exec->m_alphaTestVariants = on;
    }

    void GxSession::SetShadowAnisotropy(uint32_t anisotropy) {
        m_impl->exec->m_shadowAnisotropy = (std::min)(anisotropy, 16u);
    }

    bool GxSession::EndFrame(uint32_t clientFrame, uint64_t requestQpc, GxSessionTimes& times, std::string& error) {
        return EndFrame(clientFrame, requestQpc, 0, times, error);
    }

    bool GxSession::EndFrame(uint32_t clientFrame, uint64_t requestQpc, uint32_t slotIndex, GxSessionTimes& times, std::string& error) {
        const uint32_t nextFrame = m_hostFrame + 1;
        if (!m_impl->exec->EndFrame(clientFrame, requestQpc, slotIndex, nextFrame, times, error)) {
            return false;
        }
        m_hostFrame = nextFrame;
        return true;
    }

    bool GxSession::Resize(uint32_t width, uint32_t height, void* sharedHandle0, void* sharedHandle1, bool keyedMutex, std::string& error) {
        return m_impl->exec->Resize(width, height, sharedHandle0, sharedHandle1, keyedMutex, error);
    }

} // namespace wxl::vulkan::render
