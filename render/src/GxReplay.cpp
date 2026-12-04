// The offline replay of a capture (.gxcap, MSCP v2): CAPTURES ONLY. wxl-vulkan-gx-replay and the tests call
// ReplayGxCapture to replay a recorded GX stream on the Vulkan core, write the Vulkan PNG and compare it with the D3D9
// image the capture holds. The game never calls it: the live switch renders through GxSession (GxSession.cpp).
//
// Both use the same executor (replay/ReplayExecutor.hpp), which runs a stream chunk by chunk; what only a capture needs
// is in replay/OfflineReplay.cpp.

#include "wxl/vulkan/render/GxReplay.hpp"

#include <cstdio>
#include <format>
#include <vector>

#include "replay/ReplayExecutor.hpp"

namespace wxl::vulkan::render {
    namespace {

        bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out, std::string& error) {
            FILE* f = nullptr;
            if (fopen_s(&f, path.c_str(), "rb") != 0 || !f) {
                error = std::format("cannot open '{}'", path);
                return false;
            }
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (sz < 0) {
                std::fclose(f);
                error = std::format("invalid size for '{}'", path);
                return false;
            }
            out.resize(static_cast<size_t>(sz));
            const size_t got = sz > 0 ? std::fread(out.data(), 1, static_cast<size_t>(sz), f) : 0;
            std::fclose(f);
            if (got != static_cast<size_t>(sz)) {
                error = std::format("incomplete read of '{}'", path);
                return false;
            }
            return true;
        }

    } // namespace

    GxReplayReport ReplayGxCapture(const GxReplayOptions& options) {
        GxReplayReport report;
        std::vector<uint8_t> bytes;
        if (!ReadFileBytes(options.capturePath, bytes, report.error)) {
            return report;
        }
        replay::ReplayExecutor exec(options, report);
        exec.Initialize(bytes);
        report.shaderLibraryNote = exec.SaveLibrary();
        return report;
    }

} // namespace wxl::vulkan::render
