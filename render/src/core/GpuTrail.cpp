// The GPU's trail for a lost device's report (GpuTrail.hpp).

#include "wxl/vulkan/render/core/GpuTrail.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::core {

    namespace {

        constexpr uint32_t kWordsPerSlot = 2;  ///< [0] the last point begun (TOP_OF_PIPE), [1] the last point finished (BOTTOM_OF_PIPE)

        /// A checkpoint's marker: the slot and the point, in the pointer the driver keeps.
        void* CheckpointMarker(uint32_t slot, uint32_t id) {
            return reinterpret_cast<void*>((static_cast<uintptr_t>(slot + 1) << 32) | id);
        }

        std::string StageNames(VkPipelineStageFlags2 stages) {
            if (stages == 0) return "none";
            struct Name {
                VkPipelineStageFlags2 bit;
                const char* name;
            };
            static const Name names[] = {
                { VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, "top" },
                { VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, "indirect" },
                { VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT, "vertex input" },
                { VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, "vertex shader" },
                { VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, "fragment shader" },
                { VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, "early tests" },
                { VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, "late tests" },
                { VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, "colour output" },
                { VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, "compute" },
                { VK_PIPELINE_STAGE_2_TRANSFER_BIT, "transfer" },
                { VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, "bottom" },
                { VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, "all graphics" },
                { VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, "all commands" },
            };
            std::string out;
            for (const Name& n : names) {
                if (stages & n.bit) {
                    out += out.empty() ? "" : "+";
                    out += n.name;
                    stages &= ~n.bit;
                }
            }
            if (stages) out += std::format("{}{:#x}", out.empty() ? "" : "+", stages);
            return out;
        }

    } // namespace

    std::unique_ptr<GpuTrail> GpuTrail::Create(rhi::Device& device, rhi::Allocator& allocator, uint32_t slots, uint32_t level, std::string& why) {
        if (level == 0) {
            why = "off (Render.SwitchGpuTrail 0)";
            return nullptr;
        }
        if (!device.Enabled().bufferMarker || !device.Vk().vkCmdWriteBufferMarkerAMD) {
            why = std::format("not on {}: no VK_AMD_buffer_marker", device.Adapter().name);
            return nullptr;
        }
        std::unique_ptr<GpuTrail> trail(new GpuTrail());
        trail->m_device = &device;
        trail->m_allocator = &allocator;
        trail->m_level = std::min(level, 3u);
        trail->m_checkpoints = device.Enabled().diagnosticCheckpoints && device.Vk().vkCmdSetCheckpointNV && device.Vk().vkGetQueueCheckpointData2NV;
        trail->m_slots.resize(slots);

        rhi::BufferDesc desc;
        desc.size = std::max<uint64_t>(64, static_cast<uint64_t>(slots) * kWordsPerSlot * 4);
        desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;  // what a buffer marker writes into
        desc.use = rhi::MemoryUse::GpuToCpu;
        desc.name = "gpu trail";
        Result<rhi::Buffer> buffer = allocator.CreateBuffer(desc);
        if (!buffer || !buffer.Value().mapped) {
            why = std::format("its buffer could not be made: {}", buffer ? std::string("not mapped") : buffer.Failure().what);
            return nullptr;
        }
        trail->m_buffer = buffer.Value();
        std::memset(trail->m_buffer.mapped, 0, static_cast<size_t>(trail->m_buffer.size));
        allocator.Flush(trail->m_buffer);
        why = std::format("level {} ({}): two buffer markers{} at each point, read only once the device is lost", trail->m_level,
                          trail->m_level >= 2 ? "frames, passes, copies, native passes and every draw" : "frames, passes, copies and native passes",
                          trail->m_checkpoints ? " and an NV checkpoint" : "");
        return trail;
    }

    GpuTrail::~GpuTrail() {
        if (m_allocator) m_allocator->Destroy(m_buffer);
    }

    void GpuTrail::Begin(uint32_t slot, VkCommandBuffer commands) {
        if (slot >= m_slots.size()) return;
        m_current = slot;
        m_commands = commands;
        Slot& s = m_slots[slot];
        // The use before is kept (its markers may still be the slot's when the device is lost); a use that marked
        // nothing (none is begun without its frame point) leaves the previous one in place.
        if (!s.events.empty()) {
            s.previous.swap(s.events);
            s.previousFirst = s.firstId;
            s.previousClientFrame = s.clientFrame;
            s.previousTimeline = s.timeline;
        }
        s.events.clear();
        s.firstId = s.nextId;
        s.clientFrame = 0;
        s.timeline = 0;
        ++s.parts;
    }

    TrailReading GpuTrail::Read(uint32_t begun, uint32_t done, uint32_t previousFirst, uint32_t previousCount, uint32_t first, uint32_t count) {
        TrailReading r;
        // The two lists as one when their ids follow on (they do, but for the id's wrap past 0 every 4 billion points).
        const bool joined = previousCount && previousFirst + previousCount == first;
        const uint32_t base = joined ? previousFirst : first;
        const uint32_t total = joined ? previousCount + count : count;
        const uint32_t offset = joined ? previousCount : 0;  // the current use's first point in the joined list
        const uint32_t rb = begun - base;  // unsigned: a stale number (an earlier use) is far out
        const uint32_t rd = done - base;
        if (begun == 0 || done == 0 || rb >= total || rd >= total) return r;
        r.known = true;
        r.begun = rb;
        r.done = rd;
        r.allDone = count && rb == total - 1 && rd == total - 1;
        r.previousDone = joined && rb == offset - 1 && rd == offset - 1;
        r.inPrevious = joined && rd < offset - 1;
        return r;
    }

    void GpuTrail::Mark(TrailKind kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t e, uint64_t f, uint64_t g) {
        if (!m_commands) return;
        Slot& s = m_slots[m_current];
        TrailEvent ev;
        ev.id = s.nextId++;
        if (s.nextId == 0) s.nextId = 1;  // 0 is "none" in the buffer
        ev.kind = kind;
        ev.a = a;
        ev.b = b;
        ev.c = c;
        ev.d = d;
        ev.e = e;
        ev.f = f;
        ev.g = g;
        s.events.push_back(ev);
        const VolkDeviceTable& vk = m_device->Vk();
        const VkDeviceSize at = static_cast<VkDeviceSize>(m_current) * kWordsPerSlot * 4;
        vk.vkCmdWriteBufferMarkerAMD(m_commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_buffer.handle, at, ev.id);
        vk.vkCmdWriteBufferMarkerAMD(m_commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_buffer.handle, at + 4, ev.id);
        if (m_checkpoints) vk.vkCmdSetCheckpointNV(m_commands, CheckpointMarker(m_current, ev.id));
    }

    void GpuTrail::Submitted(uint32_t clientFrame, uint64_t timelineValue) {
        if (!m_commands) return;
        Slot& s = m_slots[m_current];
        if (clientFrame) s.clientFrame = clientFrame;
        s.timeline = timelineValue;
        m_commands = VK_NULL_HANDLE;
    }

    std::vector<std::string> GpuTrail::Report(uint64_t completed, const std::function<std::string(const TrailEvent&)>& name) const {
        std::vector<std::string> lines;
        m_allocator->Invalidate(m_buffer);
        const auto* words = static_cast<const volatile uint32_t*>(m_buffer.mapped);

        std::vector<uint32_t> order(m_slots.size());
        for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
        // The oldest submission first; the slot being recorded (no timeline value yet) last.
        std::sort(order.begin(), order.end(), [this](uint32_t x, uint32_t y) {
            const uint64_t vx = m_slots[x].timeline ? m_slots[x].timeline : UINT64_MAX;
            const uint64_t vy = m_slots[y].timeline ? m_slots[y].timeline : UINT64_MAX;
            return vx < vy;
        });

        // NVIDIA reads a lost device's timeline as UINT64_MAX (every value "reached"): the
        // markers say how far the GPU got, the timeline then says nothing.
        const bool timelineKnown = completed != UINT64_MAX;
        if (!timelineKnown)
            lines.push_back("gpu trail: the timeline reads 2^64-1 (a lost device's semaphores read so on NVIDIA, and a wait for any value "
                            "returns): what each slot reached is read from its markers alone");

        for (uint32_t i : order) {
            const Slot& s = m_slots[i];
            const uint32_t begun = words[i * kWordsPerSlot];
            const uint32_t done = words[i * kWordsPerSlot + 1];
            const uint32_t n = static_cast<uint32_t>(s.events.size());
            const uint32_t pn = static_cast<uint32_t>(s.previous.size());
            const TrailReading r = Read(begun, done, s.previousFirst, pn, s.firstId, n);
            // previous ++ current, the reading's indices.
            auto at = [&s, pn](uint32_t k) -> const TrailEvent& { return k < pn ? s.previous[k] : s.events[k - pn]; };
            auto where = [pn, &s](uint32_t k) {
                return k < pn ? std::format("the slot's previous use{}", s.previousClientFrame ? std::format(", client frame {}", s.previousClientFrame) : std::string())
                              : std::string("this use");
            };
            const bool joined = pn && s.previousFirst + pn == s.firstId;
            const uint32_t total = joined ? pn + n : n;
            const std::string previous =
                pn ? std::format("{}, timeline value {}, {} points (ids {} to {})",
                                 s.previousClientFrame ? std::format("client frame {}", s.previousClientFrame) : std::string("a frame's part"), s.previousTimeline,
                                 pn, s.previousFirst, s.previousFirst + pn - 1)
                   : std::string("none");
            std::string head = std::format("gpu trail: slot {}: {}, timeline value {} ({}), {} points (ids {} to {}); previous use: {}; markers read: began {}, finished {}",
                                           i, s.clientFrame ? std::format("client frame {}", s.clientFrame)
                                                 : s.timeline ? std::string("a frame's part before a mid-frame submit") : std::string("frame being recorded"),
                                           s.timeline,
                                           s.timeline == 0 ? "not submitted" : !timelineKnown ? "unknown" : (s.timeline <= completed ? "reached" : "not reached"), n,
                                           s.firstId, s.firstId + n - (n ? 1 : 0), previous, begun, done);
            if (!r.known) {
                lines.push_back(head + ": they name none of the two uses' points (an earlier use of the slot, or nothing marked)");
                continue;
            }
            if (r.allDone) {
                lines.push_back(head + ": all done");
                continue;
            }
            if (r.previousDone) {
                lines.push_back(head + std::format(": the previous use all done, none of this use's points begun{}",
                                                   s.timeline ? " (submitted: the GPU had not come to it)" : ""));
                continue;
            }
            head += std::format(": the GPU began the work up to point {} ({}, in {}) and finished the work before point {} ({}, in {})", at(r.begun).id,
                                name(at(r.begun)), where(r.begun), at(r.done).id, name(at(r.done)), where(r.done));
            if (r.inPrevious)
                head += ": it stopped in the slot's previous use, whose wait the CPU passed (a lost device signals every value) before it began this one";
            lines.push_back(head);
            // In flight: the work after the last point finished, up to the work after the last point begun.
            const uint32_t from = r.done;
            const uint32_t to = std::min(total - 1, r.begun + 1);
            constexpr uint32_t kHead = 8, kTail = 16;  // A guess: enough to see a pass and its draws
            std::string list;
            for (uint32_t k = from; k <= to; k++) {
                const uint32_t span = to - from + 1;
                if (span > kHead + kTail && k == from + kHead) {
                    list += std::format(" ... {} points ...;", span - kHead - kTail);
                    k = to - kTail;
                    continue;
                }
                list += std::format(" {}: {};", at(k).id, name(at(k)));
            }
            lines.push_back(std::format("gpu trail: slot {}: in flight, points {} to {} ({}):{}", i, at(from).id, at(to).id, where(from), list));
        }

        if (m_checkpoints) {
            const VolkDeviceTable& vk = m_device->Vk();
            uint32_t count = 0;
            vk.vkGetQueueCheckpointData2NV(m_device->GraphicsQueue(), &count, nullptr);
            std::vector<VkCheckpointData2NV> data(count, VkCheckpointData2NV{ VK_STRUCTURE_TYPE_CHECKPOINT_DATA_2_NV });
            if (count) vk.vkGetQueueCheckpointData2NV(m_device->GraphicsQueue(), &count, data.data());
            std::string list;
            for (uint32_t k = 0; k < count; k++) {
                const uintptr_t marker = reinterpret_cast<uintptr_t>(data[k].pCheckpointMarker);
                const uint32_t slot = static_cast<uint32_t>(marker >> 32) - 1;
                const uint32_t id = static_cast<uint32_t>(marker);
                std::string what = "not one of ours";
                if (slot < m_slots.size()) {
                    const Slot& s = m_slots[slot];
                    const uint32_t r = id - s.firstId;
                    const uint32_t rp = id - s.previousFirst;
                    what = r < s.events.size()    ? std::format("slot {} point {} ({})", slot, id, name(s.events[r]))
                           : rp < s.previous.size() ? std::format("slot {} point {} ({}, in the slot's previous use)", slot, id, name(s.previous[rp]))
                                                    : std::format("slot {} point {} (of an earlier use of the slot)", slot, id);
                }
                list += std::format(" stage {}: {};", StageNames(data[k].stage), what);
            }
            lines.push_back(std::format("gpu trail: NV checkpoints, the last one each stage passed ({}):{}", count,
                                        list.empty() ? " none (seen after an engine reset: see the vendor's binary)" : list));
        }
        return lines;
    }

} // namespace wxl::vulkan::render::core
