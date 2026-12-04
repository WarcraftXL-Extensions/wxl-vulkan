// The state the capture files share (the variables of the capture, split by responsibility across the files of this
// folder).
// It holds the session (idle, armed, recording, live), the caches of what the host already has (shaders, pools, buffers,
// textures), the writers the frame goes into, the live stream's callbacks and the keyframe's file.
// It holds no logic beyond the small helpers that read or move that state (Unknown, KnownAtDraw): what is done with it
// is in the other files, one per responsibility (CaptureCosts, StateDeltas, Shaders, Pools, Textures, FrameStream,
// Readback, SessionFiles and the public API files CaptureSession, CaptureFrame, CaptureDraws, CaptureEvents).
// Names carry a prefix: g_ for session-wide state, s_ for state per session or frame.
// Every variable is an inline variable: one copy for the whole static library, with the heap-allocated CaptureGlobals
// behind the non-trivial ones (no destructor at exit: DLL_PROCESS_DETACH can come before OnStop).

#pragma once

#include "gx/GxCapture.hpp"
#include "gx/capture/ClientLayout.hpp"

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Png.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/host/protocol/LogText.hpp"

#include <windows.h>
#include <d3d9.h>
#include <emmintrin.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_M_IX86)
#error "GxCapture is compiled only for the x86 extension"
#endif

namespace wxl::vulkan::extension::gx::capture_internal
{
    namespace cap = wxl::host::capture;

    enum class State
    {
        Idle,
        Armed,
        Recording,
        LiveMirror,
    };

    struct PoolMirror
    {
        std::vector<uint8_t>         bytes;
        std::map<uint32_t, uint32_t> known;
    };

    inline wxl::vulkan::extension::gx::capture::LogFn                g_logger = nullptr;
    inline const wxl::vulkan::extension::gx::capture::FormatTables*  g_customTables = nullptr;

    inline bool        g_active = false;
    inline bool        g_mirror = false;
    inline bool        g_directMode = false;
    inline bool        s_gammaDirty = false;
    inline State       s_state = State::Idle;
    inline bool        s_inFrame = false;
    inline uint32_t    s_scenesBegunAgain = 0;  ///< scenes begun with no present since the one before
    inline uint32_t    s_sessionFrames = 0;
    inline uint32_t    s_sessionFrame = 0;
    inline uint32_t    s_completedFrames = 0;

    struct DirectTexLevel
    {
        uint32_t             face   = 0;
        uint32_t             mip    = 0;
        uint32_t             width  = 0;
        uint32_t             height = 0;
        uint32_t             format = 0;
        std::vector<uint8_t> bytes;
    };

    /// A texture's levels as they go into its TEX chunk, each a cap::TextureLevel then its packed texels,
    /// written once from the client's callback (or from the extension's copy of an atlas) and sent from here at the
    /// texture's bind. Not zero-filled: every byte up to @c size is written, and no intermediate copy is made.
    struct TexBlock
    {
        std::unique_ptr<uint8_t[]> bytes;
        size_t                     capacity = 0;
        size_t                     size     = 0;
        uint32_t                   levels   = 0;
        uint32_t                   format   = 0;  ///< the first level's GX format, as the record is sent in it
        uint64_t                   texels   = 0;  ///< the texel bytes, without the levels' headers
    };

    struct PendingDefaultTex
    {
        cap::TextureRecord    record;
        IDirect3DBaseTexture9* base;
    };

    // Non-trivial state allocated once, with no atexit destructor (DLL_PROCESS_DETACH can come before OnStop).
    struct CaptureGlobals
    {
        std::wstring                                          rootFolder;
        std::string                                           folder;
        std::string                                           lastFolder;
        std::string                                           lastCaptureFile;
        std::string                                           lastPngFile;
        cap::Writer                                           prefixOut;
        cap::Writer                                           texOut;
        cap::Writer                                           out;
        std::vector<PendingDefaultTex>                        pendingDefaultTex;
        std::vector<uint8_t>                                  lastState;
        std::vector<uint8_t>                                  lastStates;
        std::unordered_set<const void*>                       shaders;
        std::unordered_set<const void*>                       pools;
        std::unordered_set<const void*>                       poolsWhole;
        std::unordered_map<const void*, std::vector<uint8_t>> bufs;
        std::unordered_set<const void*>                       texturesKnown;
        std::unordered_map<const void*, const char*>          locked;
        std::unordered_map<const void*, PoolMirror>           mirror;
        std::mutex                                            stateMutex;
        std::vector<uint32_t>                                 shot;
        std::vector<uint64_t>                                 liveDestroyedPools;
        std::vector<uint64_t>                                 liveDestroyedTex;
        std::vector<const void*>                              livePreFrameDirtyPools;
        std::vector<const void*>                              livePreFrameUpdatedTex;
        std::unordered_map<const void*, TexBlock>                    directTextures;  ///< updated, not yet bound
        std::unordered_map<const void*, std::vector<DirectTexLevel>> tileMirror;  ///< atlases: the extension's copy
        std::vector<TexBlock>                                        blockPool;  ///< sent blocks, for the next ones
        std::mutex                                                   blockMutex;
    };

    inline CaptureGlobals& G()
    {
        static auto* g = new CaptureGlobals();
        return *g;
    }

    inline auto& g_rootFolder             = G().rootFolder;
    inline auto& s_folder                 = G().folder;
    inline auto& s_lastFolder             = G().lastFolder;
    inline auto& s_lastCaptureFile        = G().lastCaptureFile;
    inline auto& s_lastPngFile            = G().lastPngFile;
    inline auto& s_prefixOut              = G().prefixOut;
    inline auto& s_texOut                 = G().texOut;
    inline auto& s_out                    = G().out;
    inline auto& s_pendingDefaultTex      = G().pendingDefaultTex;
    inline auto& s_lastState              = G().lastState;
    inline auto& s_lastStates             = G().lastStates;
    inline auto& s_shaders                = G().shaders;
    inline auto& s_pools                  = G().pools;
    inline auto& s_poolsWhole             = G().poolsWhole;
    inline auto& s_bufs                   = G().bufs;
    inline auto& s_texturesKnown          = G().texturesKnown;
    inline auto& s_locked                 = G().locked;
    inline auto& s_mirror                 = G().mirror;
    inline auto& s_stateMutex             = G().stateMutex;
    inline auto& s_shot                   = G().shot;
    inline auto& s_liveDestroyedPools     = G().liveDestroyedPools;
    inline auto& s_liveDestroyedTex       = G().liveDestroyedTex;
    inline auto& s_livePreFrameDirtyPools = G().livePreFrameDirtyPools;
    inline auto& s_livePreFrameUpdatedTex = G().livePreFrameUpdatedTex;
    inline auto& s_directTextures         = G().directTextures;
    inline auto& s_tileMirror             = G().tileMirror;
    inline auto& s_blockPool              = G().blockPool;
    inline auto& s_blockMutex             = G().blockMutex;

    inline cap::EndRecord                           s_stats = {};
    /// Changes whenever the capture forgets that the host holds something (a shader, texture, pool, pool's bytes or
    /// buffer record): the draws' caches below are valid only within one value.
    inline uint32_t                                 s_knownEpoch = 1;

    /// What the host holds, forgotten (one entry, or all), with the epoch moved on.
    template <class Set, class Key> void Unknown(Set& set, const Key& key)
    {
        set.erase(key);
        ++s_knownEpoch;
    }
    template <class Set> void Unknown(Set& set)
    {
        set.clear();
        ++s_knownEpoch;
    }

    /// What a draw bound last in one place (a shader stage, a texture stage), sent to the host at that epoch:
    /// bound again before the epoch moves, it is not looked up again.
    struct KnownAtDraw
    {
        const void* object = nullptr;
        uint32_t    epoch  = 0;
        bool        Holds(const void* o) const { return !o || (o == object && epoch == s_knownEpoch); }
        void        Set(const void* o)
        {
            object = o;
            epoch  = s_knownEpoch;
        }
    };
    inline KnownAtDraw s_shaderAtDraw[2];
    inline KnownAtDraw s_textureAtDraw[16];

    /// The buffer records last sent, by buffer (direct-mapped): with the same record at the same epoch, the
    /// buffer's pool, the pool's bytes and its record are with the host.
    struct BufferAtDraw
    {
        const void*       buf   = nullptr;
        uint32_t          epoch = 0;
        cap::BufferRecord record{};
    };
    inline BufferAtDraw s_bufferAtDraw[512];
    inline uint32_t                                 s_shotWidth = 0;
    inline uint32_t                                 s_shotHeight = 0;

    inline float   s_registers[2][cap::kRegisterRows][4] = {};
    inline uint8_t s_registersKnown[2][cap::kRegisterRows] = {};

    struct DeferredDraw
    {
        void*       device = nullptr;
        const void* batch  = nullptr;
        int32_t     count  = 0;
        bool        active = false;
    };
    inline DeferredDraw s_deferredDraw = {};

    inline wxl::vulkan::extension::gx::capture::LiveWriteFn    s_liveWriteFn      = nullptr;
    inline wxl::vulkan::extension::gx::capture::LiveEndFrameFn s_liveEndFn        = nullptr;
    inline void*                                     s_liveUser         = nullptr;
    inline bool                                      s_liveHeaderSent   = false;
    inline uint32_t                                  s_liveFrameCounter = 0;
    inline bool                                      s_keyArmed         = false;  ///< next live frame resends everything into a file
    inline bool                                      s_keyFrame         = false;  ///< this live frame is that keyframe
    inline uint32_t                                  s_keyWritten       = 0;      ///< live frame number of the last keyframe written
    inline bool                                      s_prefixSent       = false;  ///< this frame's prefix already in the stream
    inline uint64_t                                  s_frameSentBytes   = 0;      ///< this frame's bytes already in the stream
    /// The keyframe's file, written as its bytes go into the stream rather than kept in a vector until the frame's
    /// end: a keyframe resends everything the frame uses (in the world 170 to 245 MiB, every texture and pool whole),
    /// and a vector's growth would ask the 32-bit process for one block of that size and half again (std::bad_alloc
    /// in capture::Draw, FlushLivePartial).
    inline FILE*                                     s_keyFile          = nullptr;
    inline uint64_t                                  s_keyFileBytes     = 0;      ///< the keyframe's chunks written so far
    inline bool                                      s_keyFileOk        = false;
    constexpr size_t                          kLiveFlushBytes    = 64u << 10;
    inline uint64_t                                  s_frameCpuQpc      = 0;
    inline uint64_t                                  s_qpcFreq          = 1;
} // namespace wxl::vulkan::extension::gx::capture_internal
