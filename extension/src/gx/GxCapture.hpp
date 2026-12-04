// GX D3D9 capture recorder (.gxcap v2 + PNG of the back buffer) for the x86 tree.
// Plain Win32 x86 with no dependency on the WarcraftXL SDK, testable outside Wow.exe.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace wxl::host::capture
{
    struct NativeM2DrawHeader;
    struct NativeM2TexOverrideView;
}

namespace wxl::vulkan::extension::gx::capture
{
    using LogFn         = void (*)(const char* line);
    using PreDrawHookFn = void (*)();

    void SetLogger(LogFn fn);
    /// Registers an optional main-thread callback invoked immediately before recording a DX9 draw.
    void SetPreDrawHook(PreDrawHookFn fn);
    void SetCaptureRoot(const std::wstring& folder);

    /// Turns the mirror of the dynamic and stream pools on or off.
    void SetMirror(bool on);
    bool Mirror();

    /// Arms a session of @p frames captured frames, starting at the next SceneBegin.
    bool Start(uint32_t frames = 1);
    void Stop();

    bool Active();
    bool ActiveOrMirror();
    uint32_t CompletedFrames();
    const std::string& LastFolder();
    const std::string& LastCaptureFile();
    const std::string& LastPngFile();

    /// Standalone mode on external tables (useful for tests outside Wow.exe: no read of fixed WoW addresses).
    /// A texture's first mip, its size there and the end of its mips, as CGxDeviceD3d::ITexWHDStartEnd 0x006A5EF0
    /// gives them (a bench gives its own: the client's function is not there outside Wow.exe).
    using MipRangeFn = void (*)(const void* texture, uint32_t* width, uint32_t* height, uint32_t* baseMip, uint32_t* mipEnd);

    struct FormatTables
    {
        const uint32_t* texBitDepth;      // 13 entries
        const uint32_t* texBlockSize;     // 13 entries
        const uint32_t* texBytesPerBlock; // 13 entries
        MipRangeFn      mipRange = nullptr;  ///< null: one mip, the texture's size
    };
    void SetFormatTables(const FormatTables* tables);

    // Live Vulkan mirror mode: incremental streaming across frames with persistent caches.
    using LiveWriteFn    = bool (*)(void* user, const void* data, uint32_t size);
    using LiveEndFrameFn = void (*)(void* user, uint32_t frame, uint32_t width, uint32_t height,
                                    uint64_t requestQpc, uint64_t captureMicros, uint64_t frameBytes);

    bool StartLiveMirror(LiveWriteFn writeFn, LiveEndFrameFn endFn, void* user);
    void StopLiveMirror();
    bool LiveMirrorActive();

    /// Live mode: the next frame resends everything it uses and is also written alone as a .gxcap in a new session
    /// folder (LastFolder, LastCaptureFile), which wxl-vulkan-gx-replay reads (the switch's own capture).
    bool     ArmLiveKeyframe();
    /// The live frame number of the last keyframe written (0: none).
    uint32_t LastKeyframe();

    /// What the capture cost the calling thread since the last call, by kind (live mode), in microseconds.
    struct FrameCosts
    {
        double   drawUs = 0, dataUs = 0, uploadUs = 0, streamUs = 0, otherUs = 0;
        double   constantsUs = 0;  ///< the shader constants the client changed, compared and written
        uint32_t uploads = 0;  ///< textures whose texels were read through their callback
        /// With SetCostDetail: the draws' time by step (shaders, textures, buffers, device state, render states, the
        /// record and the rest), in microseconds; 0 otherwise.
        double   drawStepUs[7] = {};
        /// The bytes the capture put into the stream since the last call, by kind: device state, render
        /// states, constants, pool data, texture texels, draws, the rest (shaders, pools, buffers, targets...).
        uint64_t stateBytes = 0, renderStateBytes = 0, constantBytes = 0, dataBytes = 0, textureBytes = 0, drawBytes = 0,
                 otherBytes = 0;
        uint64_t dataSkippedBytes = 0;  ///< pool bytes the client wrote that the host already held (not sent)
    };
    FrameCosts TakeFrameCosts();
    /// Times each step of a draw (a bench: the timers cost about as much as the steps).
    void SetCostDetail(bool on);
    /// The capture times one draw and one constants write in @p every (Gx.TimingSample, 1: all) and
    /// scales the frame's figure; the other kinds are timed on every call. Say the base wherever the figure is read.
    void     SetCostSample(uint32_t every);
    uint32_t CostSample();

    /// Render.SwitchCaptureDeltas (on by default): the device state and the render states compared field by
    /// field and sent by field; the pool bytes the client writes sent only where they differ from what the host holds
    /// (kChunkDataPatch). Off: both whole (blocks of 64 bytes; every byte written). Either way at any time.
    void SetDeltas(bool on);
    bool Deltas();

    /// The texture uploads since the last call, by the client's callback, the five largest ("name 0x... count").
    std::string TakeUploadsByCallback();

    // Primary Vulkan switch mode: no D3D9 object (CPU pools + textures through userFunc + GPU render targets).
    void SetDirectMode(bool on);
    bool DirectMode();
    void PoolCreatedOrResized(void* pool, uint32_t size);
    void TexUploadDirect(void* device, void* texture);
    void GammaUpdated();

    // Entry points called by the GxStream thunks and the D3D/ISceneBegin detours.
    void SceneBegin(void* device);
    void Present(void* device, uint32_t slot = 0);
    /// A frame of the live stream under way (between SceneBegin and Present).
    bool InFrame();
    /// After a Present in the middle of the client's frame (a DeviceReadPixels): the stream's next frame begins, with
    /// the render targets bound now sent again (the host starts each frame on its backbuffer).
    void ContinueFrame(void* device);
    void Clear(void* device, uint32_t mask, uint32_t argb);
    void Draw(void* device, const void* batch, int32_t count);
    void DeferDraw(void* device, const void* batch, int32_t count);
    void FlushDeferredDraw();
    void Target(void* device, uint32_t buffer, void* texture, uint32_t plane);
    void Copy(void* device, void* dest, const int32_t* destPos, const int32_t* srcPos, const int32_t* size, uint32_t level, uint32_t plane);
    void Stretch(void* device, void* dest, const int32_t* destRect, const int32_t* srcRect, uint32_t level, uint32_t face);
    void Locked(void* buf, const char* data);
    void Unlocking(void* buf);
    void BufData(void* buf, const void* data, uint32_t size, uint32_t offset);
    void PoolReleased(void* pool);
    /// @p buf was last sent as a buffer of @p pool. Reads nothing at @p buf, which may be freed memory.
    bool BufferOfPool(const void* buf, const void* pool);
    void TexUpdated(void* texture);
    void TexDestroyed(void* texture);
    void Registers(uint32_t target, uint32_t first, uint32_t rows, const float* data);
    void RegistersLost();

    /// One input of a native pass, a GX texture (kind wxl::host::capture::kNativeInputGxTexture, a CGxTex*).
    struct NativeInputRef
    {
        uint32_t    kind    = 0;
        uint32_t    sampler = 0;
        const void* texture = nullptr;
        /// A volume's size (WXL_GXNATIVE_VOLUME_SIZE), the high word of its id; 0 for a texture.
        uint32_t    size    = 0;
        /// A file's path or a shared volume's name (kinds kNativeInputFile, kNativeInputSharedVolume).
        std::string_view string;
    };

    /// A native pass written into the switch's live stream right here (kChunkNativePass,
    /// wxl/host/capture/NativePass.hpp), so that the host runs it between the draw before and the draw after. The deferred
    /// draw goes first; then each input texture and the target (a render target, or null for the back buffer) are sent
    /// as a draw sends its textures, when the host does not hold them yet; then the chunk. Only in the live stream of the
    /// switch (direct mode), inside a frame. False with the reason in @p why (static text): nothing was written.
    bool NativePass(void* device, uint32_t flags, std::string_view name, const void* params, uint32_t paramBytes,
                    const NativeInputRef* inputs, uint32_t inputCount, const int32_t* rect, const void* target, const char*& why);

    /// The native passes written since the last call, and the ones refused (with the first refusal's reason).
    struct NativePassCounts
    {
        uint32_t    written = 0, refused = 0;
        uint64_t    bytes = 0;
        const char* firstRefusal = nullptr;
    };
    NativePassCounts TakeNativePassCounts();

    /// The world's frame block (kChunkNativeFrame, wxl/host/capture/NativePass.hpp) written into the switch's live
    /// stream right here, after the deferred draw. Same conditions as NativePass; false with @p why (static text).
    bool NativeFrame(const void* record, size_t bytes, const char*& why);

    /// Semantic 8-bit stencil tag (kChunkSceneTag) for subsequent backbuffer draws; flushes the deferred draw first.
    bool SceneTag(uint32_t tag);

    /// Per-frame sun/moon/sky/fog/skybox environment block (kChunkNativeEnv), written after the deferred draw.
    bool NativeEnv(const void* record, size_t bytes, const char*& why);

    /// Per-frame shared point/spot lights (kChunkNativeLights, up to kNativeLightsMaxCount), written after the deferred draw.
    bool NativeLights(const void* lights, uint32_t count, const char*& why);

    /// Native Vulkan static M2 model registration (kChunkNativeM2Model).
    bool NativeM2Model(uint64_t modelKey,
                       std::string_view m2Path,
                       const std::string_view* skinPaths,
                       uint16_t skinCount,
                       const std::string_view* texturePaths,
                       uint16_t textureCount,
                       size_t* outBytes = nullptr);

    /// Delta batch of 64-byte static M2 instance upserts (kChunkNativeM2Instances).
    bool NativeM2Instances(const void* records, uint32_t count, size_t* outBytes = nullptr);

    /// Per-frame visible static M2 instance bitset + CM2Lighting snapshot (kChunkNativeM2Draw).
    bool NativeM2Draw(const wxl::host::capture::NativeM2DrawHeader& hdr, const uint64_t* visibleBits, size_t* outBytes = nullptr);

    /// 0-byte reset chunk clearing active native M2 instances (kChunkNativeM2Clear).
    bool NativeM2Clear(size_t* outBytes = nullptr);

    /// Writes a delta batch of per-slot 256-bit submesh visibility masks (kChunkNativeM2SubmeshVis).
    bool NativeM2SubmeshVis(const void* records, uint32_t count, size_t* outBytes = nullptr);

    /// Writes a delta batch of per-slot live sequence and cross-fade animation states (kChunkNativeM2Anim).
    bool NativeM2Anim(const void* records, uint32_t count, size_t* outBytes = nullptr);

    /// Returns true if the host texture table already holds @p gxTex without pending updates.
    bool IsGxTextureKnown(const void* gxTex);

    /// Ensures @p gxTex is uploaded to the host stream and returns its live GX texture ID (0 if unavailable).
    uint64_t EnsureGxTextureSent(void* device, const void* gxTex);

    /// Writes a delta batch of per-slot replaceable texture overrides (kChunkNativeM2TexOverrides).
    bool NativeM2TexOverrides(const wxl::host::capture::NativeM2TexOverrideView* entries, uint32_t count, size_t* outBytes = nullptr);

    /// Writes a delta batch of split-body upper animation tracks and Follow-parent bindings (kChunkNativeM2SplitAnim).
    bool NativeM2SplitAnim(const void* records, uint32_t count, size_t* outBytes = nullptr);

    /// Writes procedural bone transform overrides for @p slotId (kChunkNativeM2BoneOverrides).
    bool NativeM2BoneOverrides(uint32_t slotId, const void* entries, uint16_t count, size_t* outBytes = nullptr);

    /// Writes a delta batch of per-slot diffuse and emissive color tints (kChunkNativeM2ModelTint).
    bool NativeM2ModelTint(const void* records, uint32_t count, size_t* outBytes = nullptr);
} // namespace wxl::vulkan::extension::gx::capture
