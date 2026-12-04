// GPU trail diagnostics, out-of-bounds buffer checks, and VK_EXT_device_fault reporting for ReplayExecutor.

#include "replay/ReplayExecutor.hpp"

#include <filesystem>
#include <format>
#include <fstream>

namespace wxl::vulkan::render::replay {

    void ReplayExecutor::Suspect(const char* kind, const std::string& detail) {
        auto it = std::find_if(m_suspects.begin(), m_suspects.end(), [kind](const auto& s) { return s.first == kind; });
        if (it == m_suspects.end()) {
            m_suspects.emplace_back(kind, 0);
            it = m_suspects.end() - 1;
        }
        const uint64_t n = ++it->second;
        if (m_device && (n <= 8 || (n & (n - 1)) == 0))
            m_device->Log().Warning("gpu trail: {} (number {} this session): host frame serial {}, draw {} of the frame: {}", kind, n, m_frameSerial,
                                    m_frameDraws, detail);
    }

    void ReplayExecutor::PastBuffer(const cap::DrawRecord& draw, const char* what, uint64_t needed, uint64_t held) {
        Suspect(what[0] == 'i' ? "a draw whose indices run past its GX index buffer" : "a draw whose vertices run past its GX vertex buffer",
                std::format("{} {} needed, {} held; primitive {} start {} count {} indices {} to {} batches {}, programs vs {:#x} ps {:#x}, target {}", what,
                            needed, held, draw.primType, draw.start, draw.count, draw.minIndex, draw.maxIndex, draw.batches,
                            m_renderStates[gxconst::kRsVertexShader].object, m_renderStates[gxconst::kRsPixelShader].object,
                            m_currentColorTex ? std::format("texture {:#x}", m_currentColorTex) : std::string("the backbuffer")));
    }

    std::string ReplayExecutor::TrailName(const core::TrailEvent& ev) const {
        using K = core::TrailKind;
        switch (ev.kind) {
            case K::FrameBegin:
                return std::format("start of host frame {}{}", ev.a, ev.b ? std::format(" part {} (after a mid-frame submit)", ev.b) : std::string());
            case K::Pass: {
                std::string target = "the backbuffer";
                if (ev.e) {
                    auto it = m_textures.find(ev.e);
                    target = it == m_textures.end()
                                 ? std::format("texture {:#x} (gone)", ev.e)
                                 : std::format("texture {:#x} (GX format {}, flags {:#x})", ev.e, it->second.record.format, it->second.record.flags);
                }
                return std::format("render pass on {} {}x{}, depth {}, from the frame's draw {}", target, ev.c >> 16, ev.c & 0xFFFFu,
                                   ev.b == 0 ? std::string("none") : ev.a ? std::format("texture ..{:08x}", ev.a) : std::string("the host's"), ev.d);
            }
            case K::PassEnd:
                return std::format("render pass end at the frame's draw {}", ev.d);
            case K::Texels:
                return std::format("texels of texture ..{:08x} (GX format {}, {}x{}, {} level(s), {} bytes through the {} ring)", ev.a, ev.b, ev.c >> 16,
                                   ev.c & 0xFFFFu, ev.d, ev.e & ~(1ull << 63), (ev.e >> 63) ? "system" : "GPU memory");
            case K::PoolCopy:
                return std::format("{} of pool ..{:08x}, {} bytes", ev.b ? "stream pool brought up to date" : "pool data copied", ev.a, ev.e);
            case K::Copy:
                return std::format("{} into texture ..{:08x}", ev.b ? "stretch" : "copy", ev.a);
            case K::Native: {
                auto it = m_trailNames.find(ev.b);
                return std::format("native pass {} of the frame ({})", ev.a, it == m_trailNames.end() ? std::string("?") : it->second);
            }
            case K::SharedCopy:
                return std::format("copy into the shared image {} for client frame {} (its keyed mutex taken at the submit)", ev.a, ev.b);
            case K::Submit:
                return ev.a ? "mid-frame submit" : "frame's end (submit)";
            case K::Draw: {
                auto regs = [this](uint64_t address) {
                    return address ? std::format("{:#x} {}", address, LocateAddress(address)) : std::string("0 (no register file: the fault's address)");
                };
                return std::format("draw {} (vs dx9 ..{:08x} ps dx9 ..{:08x}, 0 the fixed pipeline; primitive {}, start {}, count {}; vertex registers {}; pixel registers {})",
                                   ev.a, ev.b, ev.c, ev.e & 0xFFu, ev.e >> 8, ev.d, regs(ev.f), regs(ev.g));
            }
        }
        return "?";
    }

    std::string ReplayExecutor::LocateAddress(uint64_t address) const {
        std::string where;
        auto add = [&where](const std::string& w) {
            if (w.empty()) return;
            where += where.empty() ? "" : "; ";
            where += w;
        };
        if (m_frames) {
            for (const core::FrameSlot& slot : m_frames->Slots()) {
                for (const core::Ring* ring : { slot.constants.get(), slot.staging.get(), slot.system.get() }) {
                    if (!ring) continue;
                    const std::string w = ring->Locate(address);
                    if (!w.empty()) add(std::format("slot {} {}", slot.index, w));
                }
            }
        }
        for (const auto& [id, pool] : m_pools) {
            const rhi::Buffer& b = pool.gpuBuffer;
            if (b.address && address >= b.address && address < b.address + b.size)
                add(std::format("pool {:#x} (target {}, usage {}, {} bytes), at {}", id, pool.record.target, pool.record.usage, b.size, address - b.address));
        }
        if (m_dummyVertex.address && address >= m_dummyVertex.address && address < m_dummyVertex.address + m_dummyVertex.size) add("the dummy vertex buffer");
        return where.empty() ? std::string("in none of the rings or pools the executor holds (an image, a pipeline's own memory, or freed)") : "in " + where;
    }

    void ReplayExecutor::ReportDeviceLoss(const char* where) {
        if (m_lossReported || !m_device) return;
        m_lossReported = true;
        const Logger& log = m_device->Log();
        const uint64_t completed = m_timeline ? m_timeline->Completed() : 0;
        std::string suspects;
        for (const auto& [kind, n] : m_suspects) suspects += std::format("{}{} {}", suspects.empty() ? "" : ", ", n, kind);
        log.Error("device lost, seen at {}: host frame serial {}, client frame last ended {}, timeline issued {} reached {}; memory {}; "
                  "PCIe link (NVML) {}; commands Vulkan leaves undefined this session: {}",
                  where, m_frameSerial, m_endingFrame, m_timeline ? m_timeline->Issued() : 0, completed, m_allocator ? m_allocator->Budget() : std::string("?"),
                  telemetry::FormatLink(telemetry::CurrentLink()), suspects.empty() ? std::string("none seen") : suspects);

        rhi::DeviceFault fault = m_device->Fault();
        for (const std::string& line : fault.lines) log.Error("device fault (VK_EXT_device_fault): {}", line);
        for (const rhi::DeviceFault::Address& a : fault.addresses)
            if (a.type != VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT) log.Error("device fault: [{:#018x}, {:#018x}) lies {}", a.low, a.high, LocateAddress(a.low));
        std::error_code ec;
        const std::filesystem::path folder = m_sessionDesc.pipelineCacheFile.empty() ? std::filesystem::temp_directory_path(ec)
                                                                                     : std::filesystem::path(m_sessionDesc.pipelineCacheFile).parent_path();
        SYSTEMTIME t = {};
        GetLocalTime(&t);
        const std::string stamp = std::format("device-fault-{:04}{:02}{:02}-{:02}{:02}{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
        if (!fault.vendorBinary.empty()) {
            const std::filesystem::path file = folder / (stamp + ".bin");
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(fault.vendorBinary.data()), static_cast<std::streamsize>(fault.vendorBinary.size()));
            log.Error("device fault: the vendor's binary ({} bytes) {} {}; on NVIDIA it is an Nsight Aftermath dump past its 56-byte header: "
                      "tools/device_fault.py names its shaders",
                      fault.vendorBinary.size(), out ? "written to" : "NOT written to", file.string());
        }
        {
            const std::filesystem::path file = folder / (stamp + "-programs.tsv");
            std::ofstream out(file);
            out << "object\tstage\tdx9_hash\tdx9_size\tvalid\tname\n";
            for (const auto& [id, shader] : m_shaders)
                out << std::format("{:#x}\t{}\t{:#018x}\t{}\t{}\t{}\n", id, shader.target ? "ps" : "vs", shader.dx9Hash, shader.dx9Size, shader.valid ? 1 : 0,
                                   shader.name);
            log.Error("device fault: the session's {} programs {} {}", m_shaders.size(), out ? "written to" : "NOT written to", file.string());
        }

        if (m_trail) {
            for (const std::string& line : m_trail->Report(completed, [this](const core::TrailEvent& ev) { return TrailName(ev); })) log.Error("{}", line);
        } else {
            log.Error("gpu trail: none (Render.SwitchGpuTrail 0, or the device has no VK_AMD_buffer_marker)");
        }
    }

} // namespace wxl::vulkan::render::replay
