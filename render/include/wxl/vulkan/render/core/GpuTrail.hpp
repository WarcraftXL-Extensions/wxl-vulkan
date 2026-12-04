// The GPU's trail, how far it got in each frame slot, for the report of a lost device.
//
// At each point of a frame the executor names (a frame's start, a render pass, a texel copy, a pool copy, a native
// pass, the shared image's copy, and with level 2 every draw), the command buffer gets two buffer markers
// (VK_AMD_buffer_marker, which NVIDIA has too): the point's number written at TOP_OF_PIPE (the GPU began the commands
// before it) and at BOTTOM_OF_PIPE (it finished them), into a small buffer the CPU reads; and, when the driver has
// VK_NV_device_diagnostic_checkpoints, a checkpoint with the same number. The CPU keeps what each number was. Once the
// device is lost, the two numbers of a slot say which work was under way: begun, not finished.
//
// Nothing is read while all goes well: the cost is two marker commands (and a checkpoint) at each point, and a
// 32-byte record on the CPU. Level 1 (the default) marks a few hundred points a frame; level 2 also marks each draw.

#ifndef WXL_VULKAN_RENDER_CORE_GPUTRAIL_HPP
#define WXL_VULKAN_RENDER_CORE_GPUTRAIL_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::core {

    enum class TrailKind : uint16_t {
        FrameBegin,  ///< a: the host's frame serial, b: the part (0, then 1 after each mid-frame submit)
        Pass,        ///< a: depth texture id (low, 0 none), b: 1 with a depth attachment, c: width << 16 | height, d: the frame's draws so far, e: colour texture id (0 backbuffer)
        PassEnd,     ///< d: the frame's draws so far
        Texels,      ///< a: texture id (low), b: GX format, c: width << 16 | height, d: levels, e: bytes, bit 63 through the system ring
        PoolCopy,    ///< a: pool id (low), b: 0 pool data, 1 a stream pool brought up to date, e: bytes
        Copy,        ///< a: destination texture id (low), b: 0 copy, 1 stretch
        Native,      ///< a: the pass's index in the frame, b: its name's hash (low)
        SharedCopy,  ///< a: the shared image (0 or 1), b: the client's frame
        Submit,      ///< a: 0 the frame's end, 1 a mid-frame submit
        Draw,        ///< a: the frame's draw index, b: vertex program's DX9 hash (low, 0 fixed), c: the pixel program's, d: count, e: start << 8 | primitive, f: vertex registers' address, g: pixel registers'
    };

    struct TrailEvent {
        uint32_t id = 0;
        TrailKind kind = TrailKind::FrameBegin;
        uint16_t spare = 0;
        uint32_t a = 0, b = 0, c = 0, d = 0;
        uint64_t e = 0;
        uint64_t f = 0, g = 0;  ///< Draw: the device addresses its push constants hold
    };

    /// What a slot's two markers say against the points of its previous and current use (GpuTrail::Read). The ids
    /// follow on per slot, so the two lists are read as one: previous ++ current.
    struct TrailReading {
        bool known = false;         ///< both markers name points of the two lists
        uint32_t begun = 0;         ///< the last point begun (TOP_OF_PIPE), an index in previous ++ current
        uint32_t done = 0;          ///< the last point finished (BOTTOM_OF_PIPE), the same
        bool allDone = false;       ///< every point of both lists finished
        bool previousDone = false;  ///< the previous use finished, none of the current one begun
        bool inPrevious = false;    ///< the GPU stopped inside the previous use
    };

    class GpuTrail {
        public:
        /// Null without VK_AMD_buffer_marker on the device or with @p level 0 (@p why says which).
        static std::unique_ptr<GpuTrail> Create(rhi::Device& device, rhi::Allocator& allocator, uint32_t slots, uint32_t level, std::string& why);

        ~GpuTrail();
        GpuTrail(const GpuTrail&) = delete;
        GpuTrail& operator=(const GpuTrail&) = delete;

        uint32_t Level() const {
            return m_level;
        }

        /// Whether each draw is marked (level 2).
        bool Draws() const {
            return m_level >= 2;
        }

        /// A slot's command buffer begun: its list starts again.
        void Begin(uint32_t slot, VkCommandBuffer commands);

        /// A point of the slot begun last.
        void Mark(TrailKind kind, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0, uint64_t e = 0, uint64_t f = 0, uint64_t g = 0);

        /// The client's frame the slot begun last belongs to, and the timeline value its submission signals.
        void Submitted(uint32_t clientFrame, uint64_t timelineValue);

        /// The report of a lost device: per slot, oldest submission first, the points begun and finished and the work
        /// in flight between them, named by @p name; then the driver's checkpoints. @p completed: the timeline's value
        /// (UINT64_MAX once the device is lost on NVIDIA: it then says nothing, the markers do).
        std::vector<std::string> Report(uint64_t completed, const std::function<std::string(const TrailEvent&)>& name) const;

        /// What markers @p begun and @p done say of a slot whose previous use marked @p previousCount points from id
        /// @p previousFirst and whose current use marks @p count from @p first. Covers the case where the GPU stopped
        /// inside a slot's previous use while the CPU recorded the next one (its wait had returned: a lost device signals
        /// every value): without it the report would say "none of its points".
        static TrailReading Read(uint32_t begun, uint32_t done, uint32_t previousFirst, uint32_t previousCount, uint32_t first, uint32_t count);

        private:
        struct Slot {
            std::vector<TrailEvent> events;
            uint32_t firstId = 1;
            uint32_t nextId = 1;
            uint32_t clientFrame = 0;
            uint64_t timeline = 0;
            uint32_t parts = 0;  ///< command buffers begun on it in the session
            // The use before, kept until the next Begin: the markers of a slot whose next use is being recorded may
            // still name its points.
            std::vector<TrailEvent> previous;
            uint32_t previousFirst = 1;
            uint32_t previousClientFrame = 0;
            uint64_t previousTimeline = 0;
        };

        GpuTrail() = default;

        rhi::Device* m_device = nullptr;
        rhi::Allocator* m_allocator = nullptr;
        rhi::Buffer m_buffer;
        uint32_t m_level = 0;
        bool m_checkpoints = false;
        std::vector<Slot> m_slots;
        uint32_t m_current = 0;
        VkCommandBuffer m_commands = VK_NULL_HANDLE;
    };

} // namespace wxl::vulkan::render::core

#endif
