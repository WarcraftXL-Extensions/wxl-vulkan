// The shared-image test: the section between the x86 test (it stands in for Wow.exe: it starts the host's producer,
// makes the D3D11 textures and reads the images) and the x64 producer (wxl-vulkan-render-producer, the host's side).
// Fixed layout, 32-bit fields only, the same in both architectures (checked by static_assert). Test only: the game's
// protocol (protocol/schema/protocol.lua) is not involved.
#pragma once

#include <cstdint>

namespace wxl::vulkan::render::test {

    constexpr uint32_t kSharedTestMagic = 0x4B565357; // "WSVK"

    enum SharedTestMode : uint32_t {
        kKeyedMutex = 1, ///< D3D11 textures by NT handle with a keyed mutex
        kPlainNt = 2,    ///< the same without the keyed mutex (the variant for a GPU without VK_KHR_win32_keyed_mutex)
    };

    /// The colour the producer draws for frame k, as the 32-bit B8G8R8A8 pixel the x86 reads back.
    constexpr uint32_t FramePixel(int32_t k) {
        return 0xFF000000u | (static_cast<uint32_t>(k & 0xFF) << 16) | (static_cast<uint32_t>((k >> 8) & 0xFF) << 8) | 0x80u;
    }

    struct alignas(8) SharedTest {
        uint32_t magic;
        uint32_t mode;            ///< SharedTestMode
        uint32_t width;
        uint32_t height;
        uint32_t frames;          ///< how many frames the producer draws
        uint32_t luidReady;       ///< producer: the GPU is chosen (luid, adapter, caps written)
        uint32_t producerReady;   ///< producer: 1 ready, 2 failed (error)
        uint32_t consumerReady;   ///< x86: the images may be written
        uint32_t handlesReady;    ///< x86: its NT handles are duplicated into the producer
        uint32_t quit;            ///< x86: stop
        uint32_t luidLow;
        int32_t luidHigh;
        uint32_t keyedMutex;      ///< producer: the device enabled VK_KHR_win32_keyed_mutex
        uint32_t handle[2];       ///< NT handles in the producer's process (Windows keeps them below 2^24)
        int32_t frameIn[2];       ///< producer: the frame now in image i
        int32_t freeMask;         ///< x86: bit i, image i may be written
        uint32_t validationMessages; ///< producer, at its end
        uint32_t drawn;           ///< producer, at its end
        uint32_t pad0;
        double renderUs;          ///< producer: CPU time of a frame (record, submit), summed
        double waitUs;            ///< producer: CPU time waiting for the GPU before publishing, summed
        char adapter[128];
        char error[512];
    };

    static_assert(sizeof(SharedTest) == 744, "the same layout for x86 and x64");

} // namespace wxl::vulkan::render::test
