// The stream's native passes: their runner. A kChunkNativePass the
// terminal wrote where an extension asked for it (wxl.gxnative), decoded and checked by ReadChunk
// (wxl/host/capture/NativePass.hpp), is run here, at its point of the stream, before the next chunk.
//
// Volumes and input bindings live in NativeVolumes.cpp; GPU timestamps and figures live in NativeStamps.cpp.
// The pixel and compute runs live in NativePassRun.cpp; pipelines and the scene copy live in NativePassResources.cpp.

#include "replay/ReplayExecutor.hpp"

#include <cstring>
#include <format>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace wxl::vulkan::render::replay {

    namespace {
        constexpr size_t   kNativeNamesSaid    = 64;
        constexpr uint32_t kNativeRefusalsSaid = 16;
        constexpr size_t   kNativeSaidMax      = 256;

        std::string FlagsText(uint32_t flags) {
            if (!flags) return "none";
            std::string text;
            auto add = [&](uint32_t bit, const char* what) {
                if (flags & bit) text += (text.empty() ? "" : " + ") + std::string(what);
            };
            add(cap::kNativePassReadsScene, "reads the scene");
            add(cap::kNativePassReadsDepth, "reads the depth");
            add(cap::kNativePassBlend, "blends");
            add(cap::kNativePassCompute, "compute");
            add(cap::kNativePassLinearDepth, "reads the linear depth");
            add(cap::kNativePassHistory, "reads the frame before");
            add(cap::kNativePassReadsStencil, "reads the stencil");
            add(cap::kNativePassReadsLights, "reads the lights");
            return text;
        }
    }

    bool ReplayExecutor::OnNativePass(const cap::NativePassView& pass) {
        const double startUs = NowUs();
        ++m_frameNativePasses;
        m_report.nativePasses++;

        NativeRun& run = m_nativeRun;
        run.record     = pass.record;
        std::memcpy(run.inputs, pass.inputs, sizeof(run.inputs));
        if (pass.record.paramBytes) run.params.assign(pass.params, pass.params + pass.record.paramBytes);
        else run.params.clear();
        run.name.assign(pass.name.data(), pass.name.size());
        if (run.name == "wxl-modern-adt/fog") {
            m_sawRetailFogPass = true;
        }
        for (uint32_t i = 0; i < cap::kNativePassMaxInputs; ++i) run.strings[i].assign(pass.strings[i].data(), pass.strings[i].size());

        if (!m_nativeNamesSeen.contains(run.name) && m_nativeNamesSeen.size() < kNativeNamesSaid) {
            m_nativeNamesSeen.insert(run.name);
            const cap::NativePassRecord& r = run.record;
            uint32_t held = 0;
            std::string volumes;
            for (uint32_t i = 0; i < r.inputCount; ++i) {
                if (cap::NativeInputHasString(run.inputs[i].kind)) {
                    volumes += std::format("{}{} {} {}", volumes.empty() ? "" : ", ", i,
                                           run.inputs[i].kind == cap::kNativeInputFile ? "file" : "shared volume", run.strings[i]);
                    continue;
                }
                if (run.inputs[i].kind == cap::kNativeInputVolume) {
                    const cap::NativeVolumeShape v = cap::NativeVolumeOf(run.inputs[i].id);
                    volumes += std::format("{}{} {} {}x{}x{} {}", volumes.empty() ? "" : ", ", i, v.number, v.width, v.height, v.depth,
                                           run.inputs[i].sampler == cap::kNativeSamplerStorage ? "by address" : "sampled");
                    ++held;
                    continue;
                }
                held += m_textures.contains(run.inputs[i].id) ? 1u : 0u;
            }
            const bool whole   = r.rect[0] == 0 && r.rect[1] == 0 && r.rect[2] == 0 && r.rect[3] == 0;
            const bool compute = (r.flags & cap::kNativePassCompute) != 0;
            std::string note = std::format(
                "native pass {} received (abi {}, flags {}, parameters {} bytes, inputs {} of which the host holds {} textures and volumes{}, {}); "
                "the next ones are counted in the frame lines",
                run.name, r.abi, FlagsText(r.flags), r.paramBytes, r.inputCount, held,
                volumes.empty() ? std::string() : " (volumes and files: input, what, use: " + volumes + ")",
                compute ? std::format("dispatched {} x {} x {} groups", r.rect[0], r.rect[1], r.rect[2])
                        : std::format("target {}{}, {}", r.target ? std::format("texture 0x{:X}", r.target) : std::string("the back buffer"),
                                      r.target ? (m_textures.contains(r.target) ? " (held)" : " (not held)") : "",
                                      whole ? std::string("the whole target")
                                            : std::format("rectangle {},{} to {},{}", r.rect[0], r.rect[1], r.rect[2], r.rect[3])));
            m_report.nativePassNotes.push_back(note);
            m_nativeNotes.push_back(std::move(note));
        }

        if (m_trail) {
            const uint32_t key = static_cast<uint32_t>(std::hash<std::string>{}(run.name));
            if (!m_trailNames.contains(key)) m_trailNames.emplace(key, run.name);
            m_trail->Mark(core::TrailKind::Native, m_frameNativePasses, key);
        }
        std::string why, remark;
        if (!RunNativePass(run, why, remark)) {
            ++m_frameNativeSkipped;
            NativeSay(run.name, why, std::format("native pass {} skipped: {}; the frame goes on without it (said once per reason)", run.name, why));
            return true;
        }
        if (!remark.empty()) NativeSay(run.name, remark, std::format("native pass {} run, but {} (said once)", run.name, remark));
        ++m_frameNativeRun;
        m_report.nativePassesRun++;
        NativePassFigure& figure = NativeFigure(m_nativeFrameFigures, run.name);
        ++figure.runs;
        figure.cpuUs += NowUs() - startUs;
        return true;
    }

    bool ReplayExecutor::OnNativePassRefused(uint32_t size, std::string_view why) {
        ++m_frameNativeRefused;
        m_report.nativePassesRefused++;
        if (m_nativeRefusalLines >= kNativeRefusalsSaid) return true;
        ++m_nativeRefusalLines;
        std::string note = std::format("native pass refused ({} bytes): {}; skipped, the stream goes on{}", size, why,
                                       m_nativeRefusalLines == kNativeRefusalsSaid ? " (the last refusal said in this session)" : "");
        m_report.nativePassNotes.push_back(note);
        m_nativeNotes.push_back(std::move(note));
        return true;
    }

    void ReplayExecutor::NativeSay(const std::string& name, const std::string& what, std::string note) {
        if (m_nativeSaid.size() >= kNativeSaidMax) return;
        if (!m_nativeSaid.insert(name + "|" + what).second) return;
        m_report.nativePassNotes.push_back(note);
        m_nativeNotes.push_back(std::move(note));
    }

    uint32_t ReplayExecutor::NativeNameIndex(const std::string& name) {
        for (uint32_t i = 0; i < m_nativeNames.size(); ++i)
            if (m_nativeNames[i] == name) return i;
        m_nativeNames.push_back(name);
        return static_cast<uint32_t>(m_nativeNames.size() - 1);
    }

    NativePassFigure& ReplayExecutor::NativeFigure(std::vector<NativePassFigure>& figures, const std::string& name) {
        for (NativePassFigure& f : figures)
            if (f.name == name) return f;
        figures.push_back({});
        figures.back().name = name;
        return figures.back();
    }

} // namespace wxl::vulkan::render::replay
