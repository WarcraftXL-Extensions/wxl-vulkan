// The capture's public API for the native passes: a pass an extension asks for through
// wxl.gxnative, written into the switch's live stream at the point of the call (kChunkNativePass), after what the
// host needs to run it (the deferred draw, the input textures, the target). It decides nothing about the pass: the
// service (GxNative.cpp) checks who may ask and when, the engine runs it.

#include "gx/GxCapture.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/FrameStream.hpp"
#include "gx/capture/Textures.hpp"

#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/host/capture/NativePass.hpp"

namespace wxl::vulkan::extension::gx::capture
{
    using namespace wxl::vulkan::extension::gx::capture_internal;

    namespace
    {
        NativePassCounts s_nativeCounts;

        bool Refuse(const char* reason, const char*& why)
        {
            why = reason;
            ++s_nativeCounts.refused;
            if (!s_nativeCounts.firstRefusal) s_nativeCounts.firstRefusal = reason;
            return false;
        }

        /// A texture the pass reads or writes, sent as a draw sends the textures it binds (CaptureDraws.cpp): one
        /// marked for update without an immediate upload is uploaded first, as CGxDeviceD3d::ISetTexture 0x006A4900
        /// calls ITexMarkAsUpdated (slot 0) at its bind.
        void SendTexture(void* device, const void* texture)
        {
            if (At<uint8_t>(texture, off::kTexNeedsUpdate))
            {
                using MarkFn = void(__fastcall*)(void* self, void* edx, const void* texture);
                const auto* vtable = *reinterpret_cast<MarkFn const* const*>(device);
                vtable[0](device, nullptr, texture);
            }
            Texture(device, texture);
        }
    }

    bool NativePass(void* device, uint32_t flags, std::string_view name, const void* params, uint32_t paramBytes,
                    const NativeInputRef* inputs, uint32_t inputCount, const int32_t* rect, const void* target, const char*& why)
    {
        why = nullptr;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn) return Refuse("not the switch's live stream", why);
        if (!s_inFrame) return Refuse("outside a frame (between the scene's begin and its present)", why);
        if (!device) return Refuse("no device", why);
        if (inputCount && !inputs) return Refuse("inputs counted but not given", why);
        if (paramBytes && !params) return Refuse("parameters counted but not given", why);
        CpuTimer cpuTimer(kCostOther);

        cap::NativePassRecord record = {};
        record.abi        = cap::kNativePassAbi;
        record.flags      = flags;
        record.nameBytes  = static_cast<uint32_t>((std::min)(name.size(), size_t(1024)));
        record.paramBytes = paramBytes;
        record.inputCount = inputCount;
        if (rect) std::memcpy(record.rect, rect, sizeof record.rect);
        record.target = Id(target);

        cap::NativePassInput refs[cap::kNativePassMaxInputs] = {};
        std::string_view     strings[cap::kNativePassMaxInputs];
        if (inputCount > cap::kNativePassMaxInputs) return Refuse("more than 8 inputs", why);
        for (uint32_t i = 0; i < inputCount; ++i)
        {
            if (cap::NativeInputHasString(inputs[i].kind))
            {
                // A file's path or another extension's volume's name, after the pass's name.
                if (inputs[i].string.empty() || inputs[i].string.size() > cap::kNativeStringMaxBytes)
                    return Refuse("a file's path or a shared volume's name empty or longer than 127 bytes", why);
                if (inputs[i].kind == cap::kNativeInputFile ? !cap::NativePathValid(inputs[i].string) : !cap::NativeSharedVolumeName(inputs[i].string))
                    return Refuse(inputs[i].kind == cap::kNativeInputFile ? "a file's path not made of segments of a-z 0-9 . _ - split by '/'"
                                                                          : "a shared volume's name not \"<extension>:<1 to 255>\"",
                                  why);
                strings[i] = inputs[i].string;
                refs[i]    = { inputs[i].kind, inputs[i].sampler,
                               cap::NativeStringInputId(static_cast<uint32_t>(inputs[i].string.size()),
                                                        inputs[i].kind == cap::kNativeInputSharedVolume ? inputs[i].size : 0u) };
                continue;
            }
            // A volume is no texture of the client: its id is its name and size as they are.
            const bool volume = inputs[i].kind == cap::kNativeInputVolume;
            refs[i]           = { inputs[i].kind, inputs[i].sampler,
                                  volume ? (static_cast<uint64_t>(inputs[i].size) << 32) | static_cast<uint32_t>(reinterpret_cast<uintptr_t>(inputs[i].texture))
                                         : Id(inputs[i].texture) };
        }
        if (const char* invalid = cap::NativePassInvalid(record, refs)) return Refuse(invalid, why);
        if (!cap::NativePassNameValid(name)) return Refuse("name not made of segments of a-z 0-9 . _ - split by '/' (none empty, '.' or '..')", why);
        if (target && !IsRenderTarget(target)) return Refuse("target not a render target (CGxTexFlags bit 7)", why);

        // In the stream's order: the draw the client still holds, then what the host needs, then the pass.
        FlushDeferredDraw();
        for (uint32_t i = 0; i < inputCount; ++i)
            if (inputs[i].kind == cap::kNativeInputGxTexture) SendTexture(device, inputs[i].texture);
        if (target) Texture(device, target);
        const size_t before = s_out.Bytes().size();
        cap::WriteNativePass(s_out, record, refs, params, name, strings);
        ++s_nativeCounts.written;
        s_nativeCounts.bytes += s_out.Bytes().size() - before;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeFrame(const void* record, size_t bytes, const char*& why)
    {
        why = nullptr;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn) return Refuse("not the switch's live stream", why);
        if (!s_inFrame) return Refuse("outside a frame (between the scene's begin and its present)", why);
        if (bytes != sizeof(cap::NativeFrameRecord)) return Refuse("a frame block of another size", why);
        cap::NativeFrameRecord frame;
        std::memcpy(&frame, record, sizeof frame);
        if (const char* invalid = cap::NativeFrameInvalid(frame)) return Refuse(invalid, why);
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeFrame(s_out, frame);
        s_nativeCounts.bytes += s_out.Bytes().size() - before;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool SceneTag(uint32_t tag)
    {
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        FlushDeferredDraw();
        cap::WriteSceneTag(s_out, tag);
        return true;
    }

    bool NativeEnv(const void* record, size_t bytes, const char*& why)
    {
        why = nullptr;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn) return Refuse("not the switch's live stream", why);
        if (!s_inFrame) return Refuse("outside a frame (between the scene's begin and its present)", why);
        if (!record || bytes != sizeof(cap::NativeEnvRecord)) return Refuse("an environment block of another size", why);
        cap::NativeEnvRecord env;
        std::memcpy(&env, record, sizeof env);
        if (const char* invalid = cap::NativeEnvInvalid(env)) return Refuse(invalid, why);
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeEnv(s_out, env);
        s_nativeCounts.bytes += s_out.Bytes().size() - before;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeLights(const void* lights, uint32_t count, const char*& why)
    {
        why = nullptr;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn) return Refuse("not the switch's live stream", why);
        if (!s_inFrame) return Refuse("outside a frame (between the scene's begin and its present)", why);
        if (count > cap::kNativeLightsMaxCount) return Refuse("more than 2048 point lights", why);
        if (count && !lights) return Refuse("lights counted but not given", why);
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeLights(s_out, static_cast<const cap::NativePointLight*>(lights), count);
        s_nativeCounts.bytes += s_out.Bytes().size() - before;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    NativePassCounts TakeNativePassCounts()
    {
        const NativePassCounts counts = s_nativeCounts;
        s_nativeCounts                = {};
        return counts;
    }

    bool NativeM2Model(uint64_t modelKey,
                       std::string_view m2Path,
                       const std::string_view* skinPaths,
                       uint16_t skinCount,
                       const std::string_view* texturePaths,
                       uint16_t textureCount,
                       size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (modelKey == 0u || m2Path.empty() || m2Path.size() > cap::kNativeM2MaxPathBytes) return false;
        if (skinCount > cap::kNativeM2MaxSkins || textureCount > cap::kNativeM2MaxTextures) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2Model(s_out, modelKey, m2Path, skinPaths, skinCount, texturePaths, textureCount);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2Instances(const void* records, uint32_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count == 0u || !records || count > cap::kNativeM2MaxInstancesPerChunk) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2Instances(s_out, static_cast<const cap::NativeM2InstanceRecord*>(records), count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2Draw(const cap::NativeM2DrawHeader& hdr, const uint64_t* visibleBits, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (hdr.wordCount == 0u || !visibleBits || hdr.wordCount > cap::kNativeM2MaxDrawWords) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2Draw(s_out, hdr, visibleBits);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2Clear(size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2Clear(s_out);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2SubmeshVis(const void* records, uint32_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count == 0u || !records || count > cap::kNativeM2MaxSubmeshVisPerChunk) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2SubmeshVis(s_out, static_cast<const cap::NativeM2SubmeshVisRecord*>(records), count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2Anim(const void* records, uint32_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count == 0u || !records || count > cap::kNativeM2MaxAnimPerChunk) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2Anim(s_out, static_cast<const cap::NativeM2AnimRecord*>(records), count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool IsGxTextureKnown(const void* gxTex)
    {
        if (!gxTex || s_state != State::LiveMirror || !g_directMode) return false;
        return s_texturesKnown.contains(gxTex) && At<uint8_t>(gxTex, off::kTexNeedsUpdate) == 0u;
    }

    uint64_t EnsureGxTextureSent(void* device, const void* gxTex)
    {
        if (!gxTex || !device || s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame)
        {
            return 0u;
        }
        if (s_texturesKnown.contains(gxTex) && At<uint8_t>(gxTex, off::kTexNeedsUpdate) == 0u)
        {
            return Id(gxTex);
        }
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        SendTexture(device, gxTex);
        cpuTimer.Stop();
        FlushLivePartial();
        return s_texturesKnown.contains(gxTex) ? Id(gxTex) : 0u;
    }

    bool NativeM2TexOverrides(const cap::NativeM2TexOverrideView* entries, uint32_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count == 0u || !entries || count > cap::kNativeM2MaxTexOverridesPerChunk) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2TexOverrides(s_out, entries, count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2SplitAnim(const void* records, uint32_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count == 0u || !records || count > cap::kNativeM2MaxSplitAnimPerChunk) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2SplitAnim(s_out, static_cast<const cap::NativeM2SplitAnimRecord*>(records), count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2BoneOverrides(uint32_t slotId, const void* entries, uint16_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count > cap::kNativeM2MaxBoneOverridesPerSlot || (count > 0u && !entries)) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2BoneOverrides(s_out, slotId, static_cast<const cap::NativeM2BoneOverrideEntry*>(entries), count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }

    bool NativeM2ModelTint(const void* records, uint32_t count, size_t* outBytes)
    {
        if (outBytes) *outBytes = 0;
        if (s_state != State::LiveMirror || !g_directMode || !s_liveWriteFn || !s_inFrame) return false;
        if (count == 0u || !records || count > cap::kNativeM2MaxModelTintPerChunk) return false;
        CpuTimer cpuTimer(kCostOther);
        FlushDeferredDraw();
        const size_t before = s_out.Bytes().size();
        cap::WriteNativeM2ModelTint(s_out, static_cast<const cap::NativeM2ModelTintRecord*>(records), count);
        const size_t written = s_out.Bytes().size() - before;
        if (outBytes) *outBytes = written;
        s_nativeCounts.bytes += written;
        cpuTimer.Stop();
        FlushLivePartial();
        return true;
    }
} // namespace wxl::vulkan::extension::gx::capture
