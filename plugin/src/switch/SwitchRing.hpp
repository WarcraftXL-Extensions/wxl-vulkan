// The reading side of the switch's GXST stream (protocol/GxSession.hpp, StreamControl): the chunks the client's capture
// writes into the ring while it builds a frame, one at a time.
//
// A chunk's payload is read where it lies in the ring when it is in one piece, and consumed only once handled (so a
// frame's payloads, several MiB, are not copied); it is copied out when it wraps round the ring's end.
//
// What it measures, for the frame being read: the wait for each chunk's header (in a frame, the client's own
// pauses: a loading screen, a BLP read), the time to have its payload readable, and the times the writer was
// woken (SetEvent).

#pragma once

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/protocol/GxSession.hpp"

#include <cstdint>
#include <vector>

namespace wxl::vulkan::plugin::sw
{
    /// What Next decided and measured of the chunk it read. A clock read costs 15 to 17 ns and a frame has
    /// 3 000 chunks: the chunks the client makes by the thousand (draws, device and render states, constants: "hot") are
    /// timed one in the sample, their sums scaled by hot chunks / timed hot chunks at the frame's end (StreamFrame::Fold);
    /// every other chunk (textures, pools, shaders, data: a few hundred, and a long one must show) is timed exactly. The
    /// wait for the client's bytes is exact on every chunk: the clock is read only when the ring lacks them.
    struct ChunkTiming
    {
        bool   hot       = false;  ///< a draw, state, render states or constants chunk
        bool   timed     = false;  ///< the caller times this chunk's handling
        double payloadUs = 0;      ///< the payload's time to be readable; 0 when not measured
    };

    class RingReader
    {
    public:
        enum class Result
        {
            ok,
            closed,    ///< the stream was closed, or the ring could not be read
            tooLarge,  ///< the chunk says it is larger than the ring
        };

        RingReader(host::protocol::gxsession::StreamControl& ctrl, uint8_t* ring, HANDLE dataEvent, HANDLE spaceEvent)
            : m_ctrl(ctrl), m_ring(ring), m_dataEvent(dataEvent), m_spaceEvent(spaceEvent)
        {
        }

        /// The client wrote bytes not read yet.
        bool HasBytes() const;
        /// The stream is closed (by the client, or by the gateway to end the session).
        bool Closed() const;
        /// Waits at most @p ms for the client's next bytes.
        void WaitForBytes(uint32_t ms) const;

        /// One hot chunk in @p every is timed (1: all). See ChunkTiming.
        void SetSample(uint32_t every) { m_sample = every ? every : 1; }

        /// Reads the next chunk's header into @p header and makes its payload (@p padded bytes, its size rounded up to 4)
        /// readable at @p payload. Adds the header's wait to @p headerWaitUs when it is not null, tells in @p timing how the
        /// chunk is timed and what its payload took, and counts the writer's wake-ups in @p signals.
        Result Next(host::capture::ChunkHeader& header, const uint8_t*& payload, uint32_t& padded, double* headerWaitUs, ChunkTiming& timing,
                    uint32_t* signals);

        /// Consumes the payload Next left in the ring (nothing when it was copied out), once it was handled.
        void Release(uint32_t* signals);

        host::protocol::gxsession::StreamControl& Control() { return m_ctrl; }

    private:
        host::protocol::gxsession::StreamControl& m_ctrl;
        uint8_t*                           m_ring;
        HANDLE                             m_dataEvent;
        HANDLE                             m_spaceEvent;
        std::vector<uint8_t>               m_copy;         ///< a payload that wraps round the ring's end
        uint32_t                           m_inPlace = 0;  ///< bytes Next left in the ring, consumed by Release
        uint32_t                           m_sample  = 1;  ///< SetSample
        uint32_t                           m_hotSeq  = 0;  ///< hot chunks seen, the sample picks every m_sample-th
    };
}
