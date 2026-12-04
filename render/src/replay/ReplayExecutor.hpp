// The Vulkan executor of a GX stream: every chunk of the stream (state, programs, textures, pools, targets, draws)
// is applied to the Vulkan core, one frame at a time.
//
// Split by role over Setup.cpp, LiveFrames.cpp, DeviceFault.cpp, StreamState.cpp, Shaders.cpp, Textures.cpp, Pools.cpp,
// Targets.cpp, SceneDepth.cpp, Copies.cpp, Draws.cpp, DrawState.cpp, NativePasses.cpp, NativeVolumes.cpp,
// NativeStamps.cpp, NativeImages.cpp, NativeScene.cpp, FrameStats.cpp and OfflineReplay.cpp.

#pragma once

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/vulkan/render/GpuTelemetry.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"
#include "wxl/vulkan/render/GxSession.hpp"
#include "wxl/vulkan/render/SharedImage.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/core/GpuTrail.hpp"
#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "wxl/vulkan/render/core/Ring.hpp"
#include "wxl/vulkan/render/core/Timeline.hpp"
#include "wxl/vulkan/render/legacy/Dx9Fixed.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"
#include "wxl/vulkan/render/legacy/Dx9Translate.hpp"
#include "wxl/vulkan/render/native/NativeInterface.h"
#include "wxl/vulkan/render/native/NativeShaders.hpp"
#include "wxl/vulkan/render/rhi/Adapter.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Instance.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"
#include "replay/Common.hpp"
#include "replay/FixedPipeline.hpp"
#include "replay/GxConstants.hpp"
#include "replay/GxMapping.hpp"
#include "replay/ReplayTypes.hpp"
#include "replay/Resources.hpp"
#include "replay/TexelFormats.hpp"

namespace wxl::vulkan::render {
    namespace m2 {
        class M2AssetCache;
        class M2Renderer;
    }
}

namespace wxl::vulkan::render::replay {

    namespace skin {
        struct ParsedRecipe;
        class SheetCache;
    }

    class ReplayExecutor final : public cap::StreamSink {
    public:
        // --- Setup and teardown (Setup.cpp)
        ReplayExecutor(const GxReplayOptions& opt, GxReplayReport& report, Context* externalCtx = nullptr,
                       const GxSessionDesc* sessionDesc = nullptr);
        ~ReplayExecutor() override;
        std::string SaveLibrary();
        bool InitSharedSystems(uint32_t inFlight, uint64_t constantsChunk, uint64_t stagingChunk, uint64_t systemChunk = 0);
        bool InitializeLive();

        // --- Live frames & device fault diagnostics (LiveFrames.cpp, DeviceFault.cpp)
        bool ImportShared(uint32_t w, uint32_t h, void* h0, void* h1, bool keyedMutex, std::string& error);
        bool Resize(uint32_t w, uint32_t h, void* h0, void* h1, bool keyedMutex, std::string& error);
        bool BeginFrame(std::string& error);
        bool EndFrame(uint32_t clientFrame, [[maybe_unused]] uint64_t requestQpc, uint32_t slotIndex, [[maybe_unused]] uint32_t hostFrame, GxSessionTimes& times, std::string& error);
        void ReportDeviceLoss(const char* where);
        std::string TrailName(const core::TrailEvent& ev) const;
        std::string LocateAddress(uint64_t address) const;
        void TrailSlotBegun();
        void Trail(core::TrailKind kind, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0, uint64_t e = 0);
        void TrailDraw(const cap::DrawRecord& draw, const TranslatedShader* vsProg, const TranslatedShader* psProg, const shaders::Dx9Push& push);
        void PastBuffer(const cap::DrawRecord& draw, const char* what, uint64_t needed, uint64_t held);
        void Suspect(const char* kind, const std::string& detail);

        // --- Stream state chunks (StreamState.cpp)
        bool OnHeader(const cap::FileHeader& h) override;
        bool OnState(const cap::DeviceState& state) override;
        bool OnRenderStates(const cap::RenderState (&states)[cap::kRenderStates]) override;
        bool OnRegisters(const cap::RegisterFile (&files)[2]) override;
        bool OnConstants(uint32_t target, uint32_t first, uint32_t rows, const float* data) override;
        bool OnBuffer(const cap::BufferRecord& rec) override;
        bool OnEnd(const cap::EndRecord&) override;
        bool OnMirrorFrame(uint32_t /*frame*/, uint32_t /*width*/, uint32_t /*height*/, uint32_t /*slot*/, uint64_t /*requestQpc*/) override;

        // --- Programs (Shaders.cpp)
        bool OnShader(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code) override;
        std::shared_ptr<const legacy::Dx9Module> ShaderModule(std::span<const uint8_t> code, legacy::Dx9Variant variant, bool& translated);
        bool ShaderOne(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code, bool& translated);

        // --- Textures (Textures.cpp)
        bool OnTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels) override;
        bool TextureOne(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels);
        bool OnDestroyTexture(uint64_t textureId) override;

        // --- Vertex and index pools (Pools.cpp)
        bool OnPool(const cap::PoolRecord& rec) override;
        bool PoolOne(const cap::PoolRecord& rec);
        bool OnData(const cap::DataRecord& rec, const uint8_t* bytes) override;
        bool OnDataPatch(const cap::DataRecord& rec, uint32_t runs, const uint8_t* bytes, size_t size) override;
        bool DataOne(const cap::DataRecord& rec, const uint8_t* bytes);
        bool PoolSource(GpuPool& pool, uint32_t index, uint32_t bytes, VkBuffer& buffer, VkDeviceSize& offset);
        bool OnDestroyPool(uint64_t poolId) override;

        // --- Render targets and passes (Targets.cpp)
        bool OnTarget(uint32_t buffer, uint32_t plane, uint64_t textureId) override;
        bool OnClear(uint32_t mask, uint32_t argb) override;

        // --- Copies (Copies.cpp)
        bool OnCopy(uint64_t destId, const int32_t (&params)[8]) override;
        bool OnStretch(uint64_t destId, const int32_t (&destRect)[4], const int32_t (&srcRect)[4],
                       uint32_t level, uint32_t face) override;

        // --- Draws (Draws.cpp, DrawState.cpp)
        bool OnDraw(const cap::DrawRecord& draw) override;
        void NoteTexGen(const legacy::Dx9FixedDesc& desc);
        bool DrawOne(const cap::DrawRecord& draw);

        // --- Native passes (NativePasses.cpp, NativeVolumes.cpp, NativeStamps.cpp, NativeImages.cpp, NativeScene.cpp)
        bool OnNativePass(const cap::NativePassView& pass) override;
        bool OnNativePassRefused(uint32_t size, std::string_view why) override;
        bool OnNativeFrame(const cap::NativeFrameRecord& frame) override;
        bool OnSceneTag(uint32_t tag) override;
        bool OnNativeEnv(const cap::NativeEnvRecord& env) override;
        bool OnNativeLights(const cap::NativePointLight* lights, uint32_t count) override;
        bool OnNativeM2Model(const cap::NativeM2ModelView& model) override;
        bool OnNativeM2Instances(const cap::NativeM2InstanceRecord* records, uint32_t count) override;
        bool OnNativeM2Draw(const cap::NativeM2DrawHeader& header, const uint64_t* visibleBits) override;
        bool OnNativeM2Clear() override;
        bool OnNativeM2SubmeshVis(const cap::NativeM2SubmeshVisRecord* records, uint32_t count) override;
        bool OnNativeM2Anim(const cap::NativeM2AnimRecord* records, uint32_t count) override;
        bool OnNativeM2TexOverrides(const cap::NativeM2TexOverrideView* entries, uint32_t count) override;
        bool OnNativeM2SplitAnim(const cap::NativeM2SplitAnimRecord* records, uint32_t count) override;
        bool OnNativeM2BoneOverrides(uint32_t slotId, const cap::NativeM2BoneOverrideEntry* entries, uint32_t count) override;
        bool OnNativeM2ModelTint(const cap::NativeM2ModelTintRecord* records, uint32_t count) override;
        void NativeSlotBegun();
        void NativeCollect();
        void NativeAtEnd();

        // --- GPU timestamps (FrameStats.cpp)
        void TimestampBegin();
        void TimestampEnd();

        // --- Captures only (OfflineReplay.cpp)
        bool Initialize(const std::vector<uint8_t>& fileBytes);
        bool ReplaySteady(const std::vector<uint8_t>& fileBytes);
        std::string SteadyCpuNote() const;
        bool ReadSteadyStamps(double periodUs);
        void DumpShader(const TranslatedShader& entry, uint64_t id);
        bool OnShot(uint32_t width, uint32_t height, const uint32_t* bgra) override;

        // --- Settings
        uint32_t m_shadowAnisotropy = 0;
        bool     m_alphaTestVariants = true;
        std::shared_ptr<legacy::Dx9ShaderLibrary> m_library;

    private:
        static constexpr uint64_t kSystemFlushShare = 4;
        static constexpr uint64_t kTexelLinkFirst   = 4ull << 20;
        static constexpr uint64_t kTexelLinkStep    = 16ull << 20;
        static constexpr uint32_t kProfileDraws     = 16384;
        static constexpr uint32_t kGapClear = 1, kGapPass = 2, kGapLayout = 4, kGapCopy = 8, kGapPoolCopy = 16;
        static constexpr uint32_t kPassStamps   = 128;
        static constexpr uint32_t kNativeStamps = 32;

        // --- Setup and teardown (Setup.cpp)
        bool CreateBackbuffer(uint32_t w, uint32_t h);
        bool CreateDummyTexture();
        void Shutdown();

        // --- Live frames (LiveFrames.cpp)
        bool FlushMidFrame();

        // --- Textures (Textures.cpp, SkinSheetHost.cpp, SkinSheetCache.cpp, SkinBlpParser.cpp)
        void RetireTexture(GpuTexture&& tex);
        GpuTexture* GetOrCreateTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels,
                                       const FormatMapping& fmt);
        bool UploadTextureLevels(GpuTexture& tex, const std::vector<cap::TextureLevelView>& levels, const FormatMapping& fmt);
        bool EnsureSkinCompositor();
        bool ComposeSkinSheet(const cap::TextureRecord& rec, const uint8_t* recipeData, uint32_t recipeSize);
        bool DrainPendingSkinSheets();
        bool RenderSkinSheetGpu(const cap::TextureRecord& rec, const skin::ParsedRecipe& recipe, bool wasAsync, double ioMs);
        bool IsSkinSheetPending(uint64_t textureId) const;
        void CancelSkinSheet(uint64_t textureId);
        void ShutdownSkinSheets();

        // --- Native static M2 renderer (NativeM2Host.cpp)
        bool     EnsureNativeM2();
        void     FlushNativeM2Uploads();
        void     ShutdownNativeM2();
        uint32_t ResolveLiveGxTextureSlot(uint64_t gxTexId) const noexcept;
        static uint64_t SystemFlushShare();
        void TexelsCopied(uint64_t bytes, double us);
        void NoteLink(const telemetry::PcieLink& link);

        // --- Pools (Pools.cpp)
        void PoolWriteBarrier();
        void RetirePool(GpuPool&& pool);

        // --- Targets & SceneDepth (Targets.cpp, SceneDepth.cpp)
        VkViewport CurrentViewport() const;
        VkRect2D ViewportScissorRect() const;
        VkRect2D CurrentScissor() const;
        bool EnsureTargetDepth(uint32_t w, uint32_t h);
        void RetireTargetDepth();
        uint32_t SceneDepthStage13();
        bool     EnsureSceneDepthSnapshot();
        void     RetireSceneDepth();
        void EnsureRendering();
        void EndRendering();
        uint32_t PassShape();

        // --- Draw state binding (DrawState.cpp)
        void BindDrawState(VkCommandBuffer cmd, VkPipeline pipeline, const shaders::Dx9Push& push,
                           VkPrimitiveTopology topology, bool zTest, bool zWrite,
                           const BoundStream* streams, uint32_t streamCount,
                           uint64_t vsId, const TranslatedShader* vsProg,
                           uint64_t psId, const TranslatedShader* psProg);

        // --- Native passes & volumes (NativePasses.cpp, NativeVolumes.cpp, NativeStamps.cpp, NativeImages.cpp, NativeScene.cpp)
        bool RunNativePass(const NativeRun& run, std::string& why, std::string& remark);
        VkPipeline NativePipeline(const native::Module& module, VkFormat format, bool blend);
        bool EnsureNativeScene(uint32_t w, uint32_t h, VkFormat format);
        void RetireNativeScene();
        uint32_t NativeNameIndex(const std::string& name);
        NativePassFigure& NativeFigure(std::vector<NativePassFigure>& figures, const std::string& name);
        void NativeReadSlot(NativeStampSlot& entry, bool wait);
        void NativeSay(const std::string& name, const std::string& what, std::string note);
        bool RunNativeCompute(const NativeRun& run, std::string& why, std::string& remark);
        bool NativeBindInputs(const NativeRun& run, shaders::NativePush& push, std::vector<NativeVolume*>& stored, uint32_t& missing,
                              std::string& why);
        NativeVolume* NativeVolumeFor(const std::string& extension, const cap::NativeVolumeShape& shape, bool& made, std::string& why);
        void NativeCopyVolume(NativeVolume& volume);
        void RetireNativeVolume(NativeVolume& volume);
        int32_t NativeStampBegin(VkCommandBuffer cmd, const std::string& name);
        void NativeStampEnd(VkCommandBuffer cmd, int32_t stamp);
        bool MakeNativeImage(NativeImage& out, VkImageType type, VkFormat format, uint32_t w, uint32_t h, uint32_t d, uint32_t levels,
                             VkImageUsageFlags usage, bool levelViews, const char* name, std::string& why);
        void RetireNativeImage(NativeImage& image);
        void DestroyNativeImageNow(NativeImage& image);
        void NativeImageLayout(NativeImage& image, uint32_t first, uint32_t count, VkImageLayout layout);
        bool NativeWriteParams(const NativeRun& run, shaders::NativePush& push, std::string& why);
        void NativeScenePrepare(const NativeRun& run, std::string& remark);
        bool EnsureNativeLinearDepth(std::string& why);
        void NativeTakeHistory();
        NativeFile* NativeFileFor(const std::string& extension, const std::string& path);
        bool NativeUploadFile(NativeFile& file, const std::string& extension, const std::string& path);
        NativeVolume* NativeSharedVolume(const std::string& name, uint32_t expectedSize, std::string& why);
        void ShutdownNativeScene();

        // --- Offline replay (OfflineReplay.cpp)
        bool ReadbackAndSave();
        void ProfileEnd(VkCommandBuffer cmd, const cap::DrawRecord& draw, const TranslatedShader* vsProg, const TranslatedShader* psProg,
                        const shaders::Dx9Push& push, bool zTest, bool zWrite, uint32_t colorWrite);

        // --- Inline hot-path helpers (ReplayInline.hpp)
        template <class Address>
        bool RegistersAddress(uint32_t stage, const legacy::Dx9Translation& tr, Address& address);
        rhi::Image&       ActiveBackbuffer() { return m_backbuffer[m_activeBackbuffer]; }
        const rhi::Image& ActiveBackbuffer() const { return m_backbuffer[m_activeBackbuffer]; }
        VkImageView       ActiveBackbufferView() const { return m_backbufferView[m_activeBackbuffer]; }
        VkImageLayout&    ActiveBackbufferLayout() { return m_backbufferLayout[m_activeBackbuffer]; }
        uint32_t          ActiveBackbufferSlot() const { return m_backbufferSlot[m_activeBackbuffer]; }
        uint64_t SlotRingBytes() const;
        bool               DepthHasStencil() const;
        VkImageAspectFlags DepthAspectMask() const;
        void TargetDimensions(uint32_t& w, uint32_t& h) const;
        VkFormat ColorFormat() const;
        void TransitionTexture(VkImage img, VkImageAspectFlags aspect, VkImageLayout& current, VkImageLayout desired,
                               uint32_t mips, uint32_t layers);
        bool ActiveHasDepth() const;
        const GpuTexture* DepthTarget() const;
        void ProfileBegin(VkCommandBuffer cmd);
        void BindIndex(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type);
        double DrawLap(uint32_t step);

        // --- Options, report, session
        const GxReplayOptions& m_opt;
        GxReplayReport&        m_report;
        Context*               m_externalCtx = nullptr;
        GxSessionDesc          m_sessionDesc = {};
        bool                         m_liveMode         = false;
        bool                         m_sharedKeyedMutex = true;
        std::unique_ptr<SharedImage> m_shared[2];
        std::chrono::steady_clock::time_point m_tStart;

        // --- Vulkan core
        rhi::Instance*                  m_instance  = nullptr;
        rhi::Device*                    m_device    = nullptr;
        rhi::Allocator*                 m_allocator = nullptr;
        core::Timeline*                 m_timeline  = nullptr;
        std::unique_ptr<rhi::Instance>  m_ownedInstance;
        std::unique_ptr<rhi::Device>    m_ownedDevice;
        std::unique_ptr<rhi::Allocator> m_ownedAllocator;
        std::unique_ptr<core::Timeline> m_ownedTimeline;
        std::unique_ptr<core::Frames>   m_frames;
        std::unique_ptr<core::Bindless> m_bindless;
        std::unique_ptr<core::Pipelines> m_pipelines;
        core::FrameSlot*                m_slot = nullptr;
        std::unique_ptr<core::GpuTrail> m_trail;
        bool                            m_lossReported = false;
        uint32_t                        m_framePart = 0;
        std::vector<std::pair<std::string, uint64_t>> m_suspects;
        ankerl::unordered_dense::map<uint32_t, std::string> m_trailNames;

        // --- Backbuffer, depth buffers, dummy resources
        VkFormat      m_depthFormat          = VK_FORMAT_D24_UNORM_S8_UINT;
        rhi::Image    m_backbuffer[2];
        VkImageView   m_backbufferView[2]    = { VK_NULL_HANDLE, VK_NULL_HANDLE };
        uint32_t      m_backbufferSlot[2]    = { core::kNoSlot, core::kNoSlot };
        VkImageLayout m_backbufferLayout[2]  = { VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED };
        uint32_t      m_activeBackbuffer     = 0;
        rhi::Image    m_depthBuffer;
        VkImageView   m_depthView            = VK_NULL_HANDLE;
        VkImageView   m_depthStencilView     = VK_NULL_HANDLE;
        VkImageLayout m_depthLayout          = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImageView   m_depthSampleView      = VK_NULL_HANDLE;
        uint32_t      m_depthSampleSlot      = core::kNoSlot;
        rhi::Image    m_sceneDepthCopy;
        VkImageView   m_sceneDepthCopyView   = VK_NULL_HANDLE;
        VkImageView   m_sceneStencilCopyView = VK_NULL_HANDLE;
        VkImageLayout m_sceneDepthCopyLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t      m_sceneDepthCopySlot   = core::kNoSlot;
        uint32_t      m_sceneStencilCopySlot = core::kNoSlot;
        uint32_t      m_sceneDepthSampler    = core::kNoSlot;
        uint32_t      m_sceneDepthCopyW = 0, m_sceneDepthCopyH = 0;
        bool          m_sceneDepthStale      = true;
        rhi::Image    m_rtDepth;
        VkImageView   m_rtDepthView          = VK_NULL_HANDLE;
        uint32_t      m_rtDepthW = 0, m_rtDepthH = 0;
        uint32_t      m_rtDepthMade          = 0;
        bool          m_hasBackbuffer        = false;
        rhi::Image    m_dummyImage;
        VkImageView   m_dummyView            = VK_NULL_HANDLE;
        rhi::Buffer   m_dummyVertex;
        uint32_t      m_dummySlot            = core::kNoSlot;
        uint32_t      m_dummySamplerSlot     = core::kNoSlot;

        // --- Stream state & resource maps
        cap::FileHeader         m_header = {};
        cap::DeviceState        m_state  = {};
        cap::RenderState        m_renderStates[cap::kRenderStates] = {};
        float                   m_registers[2][cap::kRegisterRows][4];
        bool                    m_registersDirty[2]   = { true, true };
        uint64_t                m_registersAddress[2] = {};
        const void*             m_registersSlot[2]    = {};
        uint64_t                m_registersBegun[2]   = {};
        uint32_t                m_registersBytes[2]   = {};
        uint64_t                m_frameRegisterBytes  = 0;
        uint64_t                m_stateSerial         = 0;
        uint64_t                m_fixedSerial         = UINT64_MAX;
        uint64_t                m_fixedConstantsSerial = UINT64_MAX;
        uint32_t                m_fixedState[RENDER_DX9_FIXED_WORDS] = {};
        legacy::Dx9FixedDesc    m_fixedDesc   = {};
        shaders::Dx9FixedVertex m_fixedVertex = {};
        shaders::Dx9FixedPixel  m_fixedPixel  = {};
        TexGenSync              m_texGens;
        ankerl::unordered_dense::map<uint64_t, TranslatedShader>  m_shaders;
        ankerl::unordered_dense::map<uint64_t, GpuTexture>        m_textures;
        ankerl::unordered_dense::map<uint64_t, GpuPool>           m_pools;
        ankerl::unordered_dense::map<uint64_t, cap::BufferRecord> m_buffers;
        uint64_t             m_texturesVersion                        = 1;
        GpuTexture*          m_stageTexCache[RENDER_DX9_STAGES]       = {};
        uint64_t             m_stageTexId[RENDER_DX9_STAGES]          = {};
        uint64_t             m_stageTexVersion[RENDER_DX9_STAGES]     = {};
        uint64_t             m_buffersVersion                         = 1;
        BufferPoolCacheEntry m_attribBufCache[cap::kVertexAttribs]    = {};
        BufferPoolCacheEntry m_indexBufCache                          = {};

        // --- Pass & draw state
        uint64_t              m_currentColorTex       = 0;
        uint32_t              m_currentColorPlane     = 0;
        uint64_t              m_currentDepthTex       = 0;
        bool                  m_inRenderPass          = false;
        bool                  m_activeHasDepth        = true;
        bool                  m_bufferBarrierNeeded   = false;
        bool                  m_poolsReadSinceBarrier = true;
        BoundState            m_bound;
        std::vector<uint32_t> m_fanIndices;
        uint64_t              m_frameSerial = 1;

        // --- Frame figures
        double                 m_frameBeginUs         = 0.0;
        uint32_t               m_frameDraws           = 0;
        uint32_t               m_frameDrawsExecuted   = 0;
        uint32_t               m_frameSkippedZero     = 0;
        uint32_t               m_frameSkippedShader   = 0;
        uint32_t               m_frameSkippedFixed    = 0;
        uint32_t               m_frameTexGenDraws     = 0;
        uint32_t               m_frameSkippedStream0  = 0;
        uint32_t               m_frameSkippedNoRp     = 0;
        uint32_t               m_frameSkippedIndex    = 0;
        uint32_t               m_frameSkippedPipeline = 0;
        uint32_t               m_frameMissingBuffer   = 0;
        uint32_t               m_frameMissingTexture  = 0;
        std::string            m_frameSkipNote;
        double                 m_framePipelineUs = 0, m_frameRegistersUs = 0, m_frameDataUs = 0, m_frameDrawUs = 0;
        double                 m_drawStepUs[GxSessionTimes::kDrawSteps] = {};
        uint32_t               m_frameOnDraws = 0, m_frameTimedDraws = 0;
        uint32_t               m_frameBreaks = 0;
        uint32_t               m_frameLayoutChanges = 0, m_frameBufferBarriers = 0, m_frameTargets = 0;
        uint64_t               m_framePoolCopyBytes = 0;
        double                 m_frameSlotWaitUs    = 0;
        double                 m_frameTextureUs     = 0;
        double                 m_frameFlushUs       = 0;
        double                 m_frameFlushWaitUs   = 0;
        uint32_t               m_frameFlushes       = 0;
        uint64_t               m_frameTextureBytes  = 0;
        GxSessionTimes::Loading m_frameLoading;
        uint64_t               m_texelStepBytes = 0;
        double                 m_texelStepUs    = 0;
        bool                   m_warmLogged     = false;

        // --- Native passes state
        uint32_t                 m_frameNativePasses = 0, m_frameNativeRun = 0, m_frameNativeSkipped = 0, m_frameNativeRefused = 0;
        uint32_t                 m_nativePingPongs = 0;
        std::vector<std::string> m_nativeNotes;
        ankerl::unordered_dense::set<std::string> m_nativeNamesSeen;
        ankerl::unordered_dense::set<std::string> m_nativeSaid;
        uint32_t                 m_nativeRefusalLines = 0;
        std::shared_ptr<native::Registry> m_native;
        NativeRun                m_nativeRun;
        uint32_t                 m_nativeFrame = 0;
        ankerl::unordered_dense::map<uint64_t, VkPipeline> m_nativePipelines;
        rhi::Image               m_nativeScene;
        VkImageView              m_nativeSceneView   = VK_NULL_HANDLE;
        VkImageLayout            m_nativeSceneLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t                 m_nativeSceneSlot   = core::kNoSlot;
        uint32_t                 m_nativeSceneW = 0, m_nativeSceneH = 0;
        VkFormat                 m_nativeSceneFormat = VK_FORMAT_UNDEFINED;
        uint32_t                 m_nativeSamplers[cap::kNativeSamplerCount] = { core::kNoSlot, core::kNoSlot, core::kNoSlot, core::kNoSlot };
        VkQueryPool                  m_nativePool = VK_NULL_HANDLE;
        std::vector<NativeStampSlot> m_nativeStampSlots;
        std::vector<std::string>     m_nativeNames;
        std::vector<NativePassFigure> m_nativeFrameFigures;
        std::vector<NativePassFigure> m_nativeSessionFigures;
        std::vector<std::unique_ptr<NativeVolume>> m_nativeVolumes;
        uint64_t                                   m_nativeVolumeBytes = 0;
        cap::NativeFrameRecord m_sceneCur = {}, m_scenePrev = {};
        bool                   m_sceneHasCur = false, m_sceneHasPrev = false;
        uint32_t               m_sceneCurFrame = 0, m_worldsBegun = 0;
        bool                   m_sceneSaid = false;
        // Semantic stencil tag, environment block, and shared per-frame point lights SSBO.
        uint32_t                           m_sceneTag         = 0;
        cap::NativeEnvRecord               m_envCur           = {};
        bool                               m_envHasCur        = false;
        uint32_t                           m_envCurFrame      = 0;
        float                              m_visualSunDir[3]  = {};
        float                              m_visualSunDot     = -2.0f;
        bool                               m_hasVisualSunDir  = false;
        uint64_t                           m_frameLightsAddr  = 0;
        uint32_t                           m_frameLightsCount = 0;
        const void*                        m_frameLightsSlot  = nullptr;
        uint64_t                           m_frameLightsBegun = 0;
        std::vector<cap::NativePointLight> m_frameLightsCpu;
        NativeImage m_linearDepths[2], m_prevColour[2];
        rhi::Buffer m_hizBuffer;
        uint32_t    m_hizW0 = 0, m_hizH0 = 0, m_hizLevels = 0, m_hizTexels = 0;
        uint32_t    m_linearFrame = 0, m_linearIndex = 0, m_historyFrame = 0, m_historyWanted = 0;
        uint32_t    m_linearFrames[2]  = { 0, 0 };
        uint32_t    m_historyFrames[2] = { 0, 0 };
        VkPipeline  m_linearPipeline = VK_NULL_HANDLE, m_hizPipeline = VK_NULL_HANDLE;
        ankerl::unordered_dense::map<std::string, std::unique_ptr<NativeFile>> m_nativeFiles;
        uint64_t    m_nativeFileBytes = 0;
        std::string m_nativeAbsent;

        // --- Skin-sheet GPU compositor state (SkinSheetHost.cpp, SkinSheetCache.cpp)
        std::unique_ptr<skin::SheetCache> m_skinCache;
        VkPipeline                        m_skinPipeline      = VK_NULL_HANDLE;
        uint32_t                          m_skinLinearSampler = core::kNoSlot;
        uint32_t                          m_skinPointSampler  = core::kNoSlot;

        // --- Native static M2 doodad renderer state (NativeM2Host.cpp)
        std::unique_ptr<m2::M2AssetCache> m_m2Cache;
        std::unique_ptr<m2::M2Renderer>   m_m2Renderer;
        bool                              m_m2FirstLogged    = false;
        bool                              m_m2BatchDiagLogged = false;
        bool                              m_sawRetailFogPass = false;
        uint32_t                          m_m2LogFrames      = 0;
        uint64_t                          m_m2LogDrawn       = 0;
        uint64_t                          m_m2LogAnimated    = 0;
        uint64_t                          m_m2LogBones       = 0;
        uint64_t                          m_m2LogCulled      = 0;
        uint64_t                          m_m2LogPending     = 0;
        uint64_t                          m_m2LogIndirects   = 0;
        uint64_t                          m_m2LogLodDraws[4] = {};
        uint64_t                          m_m2LogCrossFade   = 0;

        // --- Draw timing & GPU timestamps
        uint32_t                   m_timingSample = 8;
        bool                       m_drawTimed    = false;
        double                     m_drawLapUs    = 0;
        uint32_t                   m_endingFrame  = 0;
        std::vector<FrameGpuStats> m_tsStats;
        std::vector<std::string>   m_passShapes;
        std::string                m_passNote;
        VkQueryPool                        m_passPool = VK_NULL_HANDLE;
        std::vector<std::vector<PassInfo>> m_tsPasses;
        std::vector<PassInfo>              m_framePasses;
        int32_t                            m_passOpen       = -1;
        uint32_t                           m_passDrawsStart = 0;
        uint64_t                           m_prevEndTick    = 0;
        bool                               m_gpuFrameKnown  = false;
        uint32_t                           m_gpuFrame = 0, m_gpuFrameDraws = 0;
        double                             m_gpuExclusiveUs = 0, m_gpuBackbufferPassUs = 0, m_gpuTargetPassUs = 0;
        std::string                m_gpuSpikeNote;
        VkQueryPool              m_tsPool     = VK_NULL_HANDLE;
        double                   m_tsPeriodUs = 0;
        std::vector<const void*> m_tsSlots;
        std::vector<uint8_t>     m_tsWritten;
        int32_t                  m_tsCurrent  = -1;
        double                   m_lastGpuUs  = -1.0;

        // --- Offline replay & profiling
        bool                             m_steady      = false;
        uint32_t                         m_gapBits     = 0;
        bool                             m_profiling   = false;
        bool                             m_profPending = false;
        VkQueryPool                      m_profPool    = VK_NULL_HANDLE;
        std::vector<ProfDraw>            m_profDraws;
        std::vector<SteadyCpu>           m_steadyCpu;
        std::unique_ptr<FILE, FileClose> m_pipelineKeys;
        uint32_t                         m_shotWidth  = 0;
        uint32_t                         m_shotHeight = 0;
        std::vector<uint32_t>            m_shotBgra;
    };

} // namespace wxl::vulkan::render::replay

#include "replay/ReplayInline.hpp"
