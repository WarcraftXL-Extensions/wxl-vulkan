// CAPTURES ONLY: what wxl-vulkan-gx-replay and the tests need on top of the executor and the live session never calls: the
// offline start (Initialize: the capture's whole stream, the readback and the PNGs), the steady frames (the
// stream again on the resources it made, each frame timed on the GPU, with the draw timings and the host's CPU time per
// draw), the program dump, the D3D9 reference image of the capture's SHOT chunk and the comparison with it.

#include "replay/ReplayExecutor.hpp"
#include "wxl/host/capture/Png.hpp"

#include <cctype>
#include <cmath>
#include <filesystem>
#include <format>
#include <map>

namespace wxl::vulkan::render::replay {
    namespace {

        std::string DefaultSiblingPath(const std::string& capturePath, const char* suffix) {
            const std::filesystem::path p(capturePath);
            const std::filesystem::path out = p.parent_path() / (p.stem().string() + suffix);
            const std::u8string u8 = out.u8string();
            return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
        }

    } // namespace

    bool ReplayExecutor::Initialize(const std::vector<uint8_t>& fileBytes) {
        m_tStart = std::chrono::steady_clock::now();

        if (!InitSharedSystems(1, 32u << 20, 128u << 20)) {
            return false;
        }

        m_slot = m_frames->Begin();
        m_bound = {};  // a command buffer begun: nothing bound in it
        if (!m_slot) {
            m_report.error = "Frames::Begin failed";
            return false;
        }
        TrailSlotBegun();

        if (!CreateDummyTexture()) {
            return false;
        }

        std::string streamErr;
        if (m_native) m_native->Poll();
        ++m_nativeFrame;
        if (!cap::ReadStream(fileBytes.data(), fileBytes.size(), *this, &streamErr)) {
            if (m_report.error.empty()) m_report.error = std::format("capture read: {}", streamErr);
            return false;
        }
        NativeAtEnd();  // GxReplayOptions::nativeAtEnd, after the capture's last chunk

        EndRendering();

        if (!m_hasBackbuffer) {
            m_report.error = "capture without valid dimensions";
            return false;
        }

        if (m_opt.repeat && !ReplaySteady(fileBytes)) {
            return false;
        }

        // The Vulkan backbuffer read back as BGRA8.
        if (!ReadbackAndSave()) {
            return false;
        }
        NativeCollect();  // the native passes' GPU times (the GPU is idle)

        const auto tEnd = std::chrono::steady_clock::now();
        m_report.replayMs           = std::chrono::duration<double, std::milli>(tEnd - m_tStart).count();
        m_report.pipelinesCreated   = m_pipelines->Count();
        m_report.validationMessages = m_instance->ValidationMessages();

        if (m_opt.validation && m_report.validationMessages > 0) {
            m_report.error = std::format("{} Vulkan validation message(s)", m_report.validationMessages);
            return false;
        }

        m_report.ok = true;
        return true;
    }

    bool ReplayExecutor::ReplaySteady(const std::vector<uint8_t>& fileBytes) {
        const auto& vk = m_device->Vk();
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(m_device->Adapter().handle, &props);
        const double          periodUs = static_cast<double>(props.limits.timestampPeriod) / 1000.0;
        constexpr uint32_t    kQueries = 2 + 2 * kProfileDraws;
        VkQueryPoolCreateInfo qi       = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qi.queryType                   = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount                  = kQueries;
        if (vk.vkCreateQueryPool(m_device->Handle(), &qi, nullptr, &m_profPool) != VK_SUCCESS) {
            m_report.error = "vkCreateQueryPool (steady frames)";
            return false;
        }

        const GxReplayReport first = m_report;  // the counts are the first frame's
        for (uint32_t k = 0; k < m_opt.repeat; ++k) {
            const uint64_t done = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
            if (m_trail) m_trail->Submitted(0, done);
            m_slot              = nullptr;
            if (!done || !m_frames->WaitIdle()) {
                m_report.error = "GPU submit / wait failed (steady frame)";
                return false;
            }
            if (k > 0 && !ReadSteadyStamps(periodUs)) return false;

            m_slot  = m_frames->Begin();
            m_bound = {};
            if (!m_slot) {
                m_report.error = "Frames::Begin failed (steady frame)";
                return false;
            }
            TrailSlotBegun();
            NativeSlotBegun();
            ++m_nativeFrame;
            m_registersDirty[0] = m_registersDirty[1] = true;
            ++m_frameSerial;
            m_currentColorTex = m_currentDepthTex = 0;
            m_currentColorPlane     = 0;
            m_sceneTag              = 0;
            m_hasVisualSunDir       = false;
            m_visualSunDot          = -2.0f;
            m_frameLightsCpu.clear();
            m_frameLightsAddr       = 0;
            m_frameLightsCount      = 0;
            m_frameLightsSlot       = nullptr;
            m_frameLightsBegun      = 0;
            m_inRenderPass          = false;
            m_bufferBarrierNeeded   = false;
            m_poolsReadSinceBarrier = true;
            m_profiling             = m_opt.drawTimings && k + 1 == m_opt.repeat;
            m_profDraws.clear();
            vk.vkCmdResetQueryPool(m_slot->commands, m_profPool, 0, kQueries);
            vk.vkCmdWriteTimestamp2(m_slot->commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_profPool, 0);

            m_steady = true;
            std::string    streamErr;
            const uint32_t drawsBefore = m_report.draws;
            for (double& step : m_drawStepUs) step = 0;
            m_frameOnDraws = m_frameTimedDraws = 0;
            const double cpuStartUs = NowUs();
            if (!cap::ReadStream(fileBytes.data(), fileBytes.size(), *this, &streamErr)) {
                if (m_report.error.empty()) m_report.error = std::format("capture read (steady frame): {}", streamErr);
                return false;
            }
            NativeAtEnd();
            EndRendering();
            if (!m_profiling && m_report.draws > drawsBefore) {
                // The CPU's side of a steady frame, per draw (the GPU's is timed apart).
                SteadyCpu frame;
                frame.draws = m_report.draws - drawsBefore;
                frame.us    = NowUs() - cpuStartUs;
                // The steps were timed on one draw in m_timingSample: scaled to all the frame's draws.
                const double drawScale = m_frameTimedDraws ? static_cast<double>(m_frameOnDraws) / m_frameTimedDraws : 0.0;
                for (uint32_t i = 0; i < GxSessionTimes::kDrawSteps; ++i) frame.stepUs[i] = m_drawStepUs[i] * drawScale;
                m_steadyCpu.push_back(frame);
            }
            vk.vkCmdWriteTimestamp2(m_slot->commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_profPool, 1);
        }
        const uint64_t done = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
        if (m_trail) m_trail->Submitted(0, done);
        m_slot              = nullptr;
        if (!done || !m_frames->WaitIdle()) {
            m_report.error = "GPU submit / wait failed (steady frame)";
            return false;
        }
        if (!ReadSteadyStamps(periodUs)) return false;

        std::vector<double>      steady = std::move(m_report.steadyGpuMs);
        std::vector<std::string> notes  = std::move(m_report.profileNotes);
        m_report                        = first;
        m_report.steadyGpuMs            = std::move(steady);
        m_report.profileNotes           = std::move(notes);
        m_report.steadyCpuNote          = SteadyCpuNote();

        m_slot  = m_frames->Begin();  // the readback's
        m_bound = {};
        if (!m_slot) {
            m_report.error = "Frames::Begin failed (read)";
            return false;
        }
        NativeSlotBegun();
        return true;
    }

    std::string ReplayExecutor::SteadyCpuNote() const {
        if (m_steadyCpu.empty()) return {};
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::vector<double> perDraw, minPerDraw;
        for (const SteadyCpu& f : m_steadyCpu) perDraw.push_back(f.us * 1000.0 / f.draws);
        std::string out = std::format("steady frames, CPU: {} frames of {} draws, host per draw p50 {:.0f} ns (min {:.0f}, max {:.0f}); "
                                      "steps p50 (ns per draw):",
                                      m_steadyCpu.size(), m_steadyCpu.front().draws, median(perDraw),
                                      *std::min_element(perDraw.begin(), perDraw.end()), *std::max_element(perDraw.begin(), perDraw.end()));
        double stepsSum = 0;
        for (uint32_t i = 0; i < GxSessionTimes::kDrawSteps; ++i) {
            std::vector<double> step;
            for (const SteadyCpu& f : m_steadyCpu) step.push_back(f.stepUs[i] * 1000.0 / f.draws);
            const double m = median(step);
            stepsSum += m;
            out += std::format(" {}:{:.0f}", i, m);
        }
        out += std::format(" (sum {:.0f}; the rest is the stream read between the draws)", stepsSum);
        return out;
    }

    bool ReplayExecutor::ReadSteadyStamps(double periodUs) {
        const auto& vk = m_device->Vk();
        uint64_t    frame[2] = {};
        if (vk.vkGetQueryPoolResults(m_device->Handle(), m_profPool, 0, 2, sizeof(frame), frame, 8,
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
            m_report.error = "vkGetQueryPoolResults (steady frame)";
            return false;
        }
        const double frameUs = frame[1] > frame[0] ? static_cast<double>(frame[1] - frame[0]) * periodUs : 0.0;
        m_report.steadyGpuMs.push_back(frameUs / 1000.0);
        if (!m_profiling || m_profDraws.empty()) return true;

        std::vector<uint64_t> stamps(m_profDraws.size() * 2);
        if (vk.vkGetQueryPoolResults(m_device->Handle(), m_profPool, 2, static_cast<uint32_t>(stamps.size()), stamps.size() * 8,
                                     stamps.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
            m_report.error = "vkGetQueryPoolResults (draws)";
            return false;
        }
        double sumUs = 0, gapUs = 0;
        std::map<uint32_t, std::pair<double, uint32_t>> gaps;
        for (size_t i = 0; i < m_profDraws.size(); ++i) {
            const uint64_t a = stamps[2 * i], b = stamps[2 * i + 1];
            m_profDraws[i].us = b > a ? static_cast<double>(b - a) * periodUs : 0.0;
            sumUs += m_profDraws[i].us;
            const uint64_t before = i ? stamps[2 * i - 1] : frame[0];
            const double   gap    = a > before ? static_cast<double>(a - before) * periodUs : 0.0;
            gapUs += gap;
            auto& g = gaps[m_profDraws[i].gapBits];
            g.first += gap, ++g.second;
        }
        const double tailUs = frame[1] > stamps.back() ? static_cast<double>(frame[1] - stamps.back()) * periodUs : 0.0;
        auto& notes = m_report.profileNotes;
        notes.push_back(std::format("{} draws timed, {:.3f} ms in all, frame {:.3f} ms on the GPU (with the stamps)",
                                    m_profDraws.size(), sumUs / 1000.0, frameUs / 1000.0));
        notes.push_back(std::format("between the draws: {:.3f} ms, after the last {:.3f} ms; by what came between (clear, pass "
                                    "break, layout change, copy, pool copy):", gapUs / 1000.0, tailUs / 1000.0));
        for (const auto& [bits, g] : gaps) {
            notes.push_back(std::format("  {:8.3f} ms over {:5} gaps: {}{}{}{}{}{}", g.first / 1000.0, g.second,
                                        bits & kGapClear ? "clear " : "", bits & kGapPass ? "pass " : "",
                                        bits & kGapLayout ? "layout " : "", bits & kGapCopy ? "copy " : "",
                                        bits & kGapPoolCopy ? "pool-copy " : "", bits ? "" : "nothing"));
        }

        // By render pass shape and by program pair.
        struct Sum { double us = 0; uint32_t draws = 0; uint64_t indices = 0; };
        std::map<std::string, Sum> byPass, byPair;
        for (const ProfDraw& d : m_profDraws) {
            Sum& p = byPass[d.pass];
            p.us += d.us, ++p.draws, p.indices += d.count;
            Sum& q = byPair[d.vs + " + " + d.ps + (d.pass.starts_with("2048") ? " [shadow]" : "")];
            q.us += d.us, ++q.draws, q.indices += d.count;
        }
        auto list = [&](const char* title, const std::map<std::string, Sum>& sums) {
            std::vector<std::pair<std::string, Sum>> v(sums.begin(), sums.end());
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
            notes.push_back(title);
            for (size_t i = 0; i < v.size() && i < 24; ++i) {
                notes.push_back(std::format("  {:8.3f} ms {:5} draws {:9} indices  {}", v[i].second.us / 1000.0, v[i].second.draws,
                                            v[i].second.indices, v[i].first));
            }
        };
        list("by render pass:", byPass);
        list("by program pair:", byPair);

        std::vector<const ProfDraw*> order;
        for (const ProfDraw& d : m_profDraws) order.push_back(&d);
        std::sort(order.begin(), order.end(), [](const ProfDraw* a, const ProfDraw* b) { return a->us > b->us; });
        notes.push_back(std::format("the {} longest draws:", (std::min<size_t>)(m_opt.drawTimings, order.size())));
        for (size_t i = 0; i < order.size() && i < m_opt.drawTimings; ++i) notes.push_back(std::format("  {:7.3f} ms {}", order[i]->us / 1000.0, order[i]->what));
        return true;
    }

    void ReplayExecutor::DumpShader(const TranslatedShader& entry, uint64_t id) {
        std::string name = entry.name;
        for (char& c : name)
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_') c = '_';
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(m_opt.shaderDump), ec);
        const std::string path = std::format("{}/{}-{:x}.spv", m_opt.shaderDump, name, id);
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(entry.translation.spirv.data(), 4, entry.translation.spirv.size(), f);
            std::fclose(f);
        }
    }

    bool ReplayExecutor::OnShot(uint32_t width, uint32_t height, const uint32_t* bgra) {
        m_shotWidth  = width;
        m_shotHeight = height;
        m_shotBgra.assign(bgra, bgra + static_cast<size_t>(width) * height);
        return true;
    }

    bool ReplayExecutor::ReadbackAndSave() {
        const uint32_t w = m_report.width;
        const uint32_t h = m_report.height;
        const size_t   bytes = static_cast<size_t>(w) * h * 4;

        rhi::BufferDesc rbDesc;
        rbDesc.size  = bytes;
        rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        rbDesc.use   = rhi::MemoryUse::GpuToCpu;
        rbDesc.name  = "replay-readback";
        auto rbRes = m_allocator->CreateBuffer(rbDesc);
        if (!rbRes) {
            m_report.error = std::format("CreateBuffer readback: {}", rbRes.Failure().what);
            return false;
        }
        rhi::Buffer rb = rbRes.Value();

        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(),
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);

        VkBufferImageCopy cp = {};
        cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        cp.imageExtent      = { w, h, 1 };
        m_device->Vk().vkCmdCopyImageToBuffer(m_slot->commands, ActiveBackbuffer().handle,
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1, &cp);

        const auto gpuT0 = std::chrono::steady_clock::now();
        const uint64_t val = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
        if (!val || !m_frames->WaitIdle()) {
            m_allocator->Destroy(rb);
            m_report.error = "GPU submit / wait failed";
            return false;
        }
        m_report.gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gpuT0).count();

        std::vector<uint32_t> vkPixels(static_cast<size_t>(w) * h);
        std::memcpy(vkPixels.data(), rb.mapped, bytes);
        m_allocator->Destroy(rb);
        if (m_opt.keepPixels) m_report.pixels = vkPixels;  // before the alpha is made opaque

        // D3D9 X8R8G8B8 presentation: the alpha channel (the scene glow's intensity) is not shown as transparency.
        for (uint32_t& px : vkPixels) px |= 0xFF000000u;

        const std::string outVk = !m_opt.outputPng.empty() ? m_opt.outputPng : DefaultSiblingPath(m_opt.capturePath, "-vulkan.png");
        if (!cap::WritePngBgra(outVk, w, h, vkPixels.data())) {
            m_report.error = std::format("PNG write failed: '{}'", outVk);
            return false;
        }
        m_report.writtenVulkanPng = outVk;

        if (!m_shotBgra.empty() && m_shotWidth == w && m_shotHeight == h) {
            const std::string outD3d = !m_opt.d3d9Png.empty() ? m_opt.d3d9Png : DefaultSiblingPath(m_opt.capturePath, "-d3d9.png");
            if (cap::WritePngBgra(outD3d, w, h, m_shotBgra.data())) {
                m_report.writtenD3d9Png = outD3d;
            }

            m_report.hasReference = true;
            m_report.totalPixels  = static_cast<uint64_t>(w) * h;
            std::vector<uint32_t> diffPixels(static_cast<size_t>(w) * h);
            uint64_t sumAbs = 0;

            for (size_t i = 0; i < m_report.totalPixels; i++) {
                const uint32_t a = vkPixels[i];
                const uint32_t b = m_shotBgra[i];
                const uint32_t dr = static_cast<uint32_t>(std::abs(static_cast<int32_t>((a >> 16) & 0xFF) - static_cast<int32_t>((b >> 16) & 0xFF)));
                const uint32_t dg = static_cast<uint32_t>(std::abs(static_cast<int32_t>((a >> 8) & 0xFF) - static_cast<int32_t>((b >> 8) & 0xFF)));
                const uint32_t db = static_cast<uint32_t>(std::abs(static_cast<int32_t>(a & 0xFF) - static_cast<int32_t>(b & 0xFF)));
                const uint32_t m  = (std::max)({ dr, dg, db });
                m_report.maxChannelDiff = (std::max)(m_report.maxChannelDiff, m);
                sumAbs += dr + dg + db;
                if (m > 2) {
                    m_report.diffPixels++;
                    const uint32_t amp = (std::min)(255u, m * 8u);
                    diffPixels[i] = 0xFF000000u | (amp << 16) | 0x40u;
                } else {
                    const uint32_t lum = (((a >> 16) & 0xFF) + ((a >> 8) & 0xFF) + (a & 0xFF)) / 6u;
                    diffPixels[i] = 0xFF000000u | (lum << 16) | (lum << 8) | lum;
                }
            }

            m_report.diffPercent = 100.0 * static_cast<double>(m_report.diffPixels) / static_cast<double>(m_report.totalPixels);
            m_report.meanAbsDiff = static_cast<double>(sumAbs) / (3.0 * static_cast<double>(m_report.totalPixels));

            const std::string outDiff = !m_opt.diffPng.empty() ? m_opt.diffPng : DefaultSiblingPath(m_opt.capturePath, "-diff.png");
            if (cap::WritePngBgra(outDiff, w, h, diffPixels.data())) {
                m_report.writtenDiffPng = outDiff;
            }
        }
        return true;
    }

    void ReplayExecutor::ProfileEnd(VkCommandBuffer cmd, const cap::DrawRecord& draw, const TranslatedShader* vsProg, const TranslatedShader* psProg,
                                    const shaders::Dx9Push& push, bool zTest, bool zWrite, uint32_t colorWrite) {
        if (!m_profPending) return;
        m_profPending = false;
        m_device->Vk().vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_profPool,
                                            3 + 2 * static_cast<uint32_t>(m_profDraws.size()));
        ProfDraw d;
        d.count   = draw.count;
        d.gapBits = m_gapBits;
        m_gapBits = 0;
        d.vs    = vsProg ? vsProg->name : std::string("fixed");
        d.ps    = psProg ? psProg->name : std::string("fixed");
        uint32_t w = 0, h = 0;
        TargetDimensions(w, h);
        uint32_t colorFmt = 0;
        if (m_currentColorTex) {
            auto it = m_textures.find(m_currentColorTex);
            if (it != m_textures.end()) colorFmt = it->second.record.format;
        }
        d.pass = std::format("{}x{} {}{}", w, h, m_currentColorTex ? std::format("color texture (GX {})", colorFmt) : std::string("backbuffer"),
                             m_currentDepthTex ? " + depth texture" : "");
        std::string tex0 = "none";
        if (const uint64_t id = m_renderStates[gxconst::kRsTexture0].object) {
            auto it = m_textures.find(id);
            if (it != m_textures.end()) {
                const core::SamplerKey key = BuildSamplerKey(it->second.record.flags);
                tex0 = std::format("{}x{} GX {} mips {} filter {} aniso {}", it->second.record.width, it->second.record.height,
                                   it->second.record.format, it->second.mipCount, it->second.record.flags & 7u, key.anisotropy);
            }
        }
        d.what = std::format("#{} {} + {} ({}{}), prim {} x{}, {}, z test {} write {}, color write {:#x}, blend {}, alpha word {:#x}, "
                             "tex0 {}",
                             m_profDraws.size(), d.vs, d.ps, psProg && psProg->translation.kills ? "texkill" : "no texkill",
                             psProg && psProg->translation.writesDepth ? ", writes depth" : "", draw.primType, draw.count, d.pass,
                             zTest ? 1 : 0, zWrite ? 1 : 0, colorWrite, m_renderStates[gxconst::kRsBlendingMode].words[0],
                             push.fixedState[RENDER_DX9_FIXED_WORD_PIXEL], tex0);
        m_profDraws.push_back(std::move(d));
    }

} // namespace wxl::vulkan::render::replay
