// SPDX-License-Identifier: GPL-3.0-or-later
// The GX stream observer's text (see GxStream.hpp): the names of the client's CGxDevice vtable slots, the interval's
// summary line and its list of called slots. It reads the counts GxStream.cpp gathers and holds no state of its own.

#include "gx/GxStream.hpp"

#include <cstdint>
#include <format>
#include <string>

using namespace wxl::vulkan::extension::gx;

namespace
{
    // CGxDevice.h of the client's fork, in vtable order; MSVC lays a pair of overloads in the opposite order of their
    // declaration, which only swaps 9/10 and 15/16 here (DeviceCreate is [vtbl+0x28] in GxDevCreate 0x00681290).
    const char* const kNames[kSlotCount] = {
        "ITexMarkAsUpdated", "IRsSendToHw", "ICursorCreate", "ICursorDestroy", "ICursorDraw",
        "NotifyOnDeviceRestored", "NotifyOnTextureRecreation", "NotifyOnStereoChanged", "~CGxDevice", "DeviceCreate(window)",
        "DeviceCreate", "DeviceDestroy", "DeviceEvictResources", "DeviceSetFormat", "DeviceSetBaseMipLevel",
        "DeviceSetGamma(ramp)", "DeviceSetGamma", "DeviceWindow", "DeviceTakeScreenShot", "DeviceReadScreenShot",
        "DeviceReadPixels", "DeviceReadDepths", "DeviceWM", "DeviceSetRenderTarget", "DeviceSaveDepthSurface",
        "DeviceRestoreDepthSurface", "DeviceResolveDepthBuffer", "DeviceCopyTex", "DeviceOverride",
        "AddDeviceRestoredCallback", "RemoveDeviceRestoredCallback", "AddTextureRecreationCallback",
        "RemoveTextureRecreationCallback", "AddStereoChangedCallback", "RemoveStereoChangedCallback", "CapsWindowSize",
        "CapsWindowSizeInScreenCoords", "LogCrashInfo", "ScenePresent", "SceneClear", "XformSetProjection",
        "XformSetView", "Draw", "PrimBegin", "PrimDrawElements", "PrimVertex", "PrimTexCoord", "PrimNormal", "PrimColor",
        "PrimPointSize", "PrimLineWidth", "MasterEnableSet", "PoolSizeSet", "PoolDestroy", "BufLock", "BufUnlock",
        "BufData", "TexCreate", "TexDestroy", "TexCopy", "TexStretch", "TexSetCacheSize", "QueryCreate", "QueryDestroy",
        "QueryBegin", "QueryEnd", "QueryGetParam", "QueryGetData", "ShaderCreate", "ShaderDestroy", "ShaderConstantsSet",
        "IShaderReload", "IShaderCreate", "CursorSetVisible", "CursorLock", "CursorUnlock", "StereoSetConvergence",
        "StereoGetConvergence", "StereoSetSeparation", "StereoGetSeparation", "StereoEnabled", "DeviceUnk81",
        "DeviceUnk82", "DeviceUnk83",
    };

    // ---- Formatting -------------------------------------------------------------------------------------------------

    double PerFrame(const Interval& in, uint64_t sum) { return in.frames ? double(sum) / double(in.frames) : 0.0; }

    std::string Pools(const Interval& in, uint32_t calls, uint32_t bytes)
    {
        static const char* const kPools[6] = { "static vertex", "dynamic vertex", "stream vertex",
                                               "static index", "dynamic index", "stream index" };
        std::string out;
        for (uint32_t p = 0; p < 6; ++p)
        {
            if (!out.empty()) out += ", ";
            out += std::format("{} {:.1f}/{:.1f}", kPools[p], PerFrame(in, in.counters[calls + p]),
                               PerFrame(in, in.counters[bytes + p]) / 1024.0);
        }
        return out;
    }
}

namespace wxl::vulkan::extension::gx
{
    const char* SlotName(uint32_t index) { return index < kSlotCount ? kNames[index] : "?"; }

    double CallsPerFrame(const Interval& in)
    {
        uint64_t calls = 0;
        for (uint32_t i = 0; i < kSlotCount; ++i) calls += in.calls[i];
        return PerFrame(in, calls);
    }

    std::string FormatSummary(const Interval& in, const char* when, uint32_t mapId, bool inWorld, int64_t qpcFrequency,
                              double nsPerThunk, double nsPerStub)
    {
        const double seconds = qpcFrequency > 0 ? double(in.qpcEnd - in.qpcStart) / double(qpcFrequency) : 0.0;
        const auto   c       = [&](Counter k) { return PerFrame(in, in.counters[k]); };
        const auto   s       = [&](uint32_t index) { return PerFrame(in, in.calls[index]); };
        const double calls   = CallsPerFrame(in);
        double       thunked = 0;
        for (uint32_t i = 0; i < kSlotCount; ++i)
            if (ReadsArguments(i)) thunked += PerFrame(in, in.calls[i]);
        const double costMs = (thunked * nsPerThunk + (calls - thunked) * nsPerStub) / 1e6;
        std::string  where   = inWorld ? std::format("map {}", mapId) : std::string("no world");
        return std::format(
            "gx stream ({}, {}, {:.0f} s, {} frames, {:.1f} fps; per frame avg [min/max]): draws {:.1f} [{}/{}] (issued "
            "{:.1f}, indexed {:.1f}; interface before the world {:.1f}, world {:.1f}, interface after the world {:.1f}; "
            "{} of {} frames drew the world), primitives {:.0f}; off the device's thread: draws {}, buffer calls {}; "
            "BufLock calls/KiB {}; BufData calls/KiB {}; BufUnlock {:.1f}; textures: TexCreate {:.2f}, made on the "
            "device {:.2f}, uploads {:.2f} ({:.1f} Ktexels), TexDestroy {:.2f}; targets: SetRenderTarget {:.1f}, depth "
            "save/restore {:.1f}/{:.1f}, resolve {:.1f}, CopyTex {:.1f}, TexCopy {:.1f}, TexStretch {:.1f}, SceneClear "
            "{:.1f}; shaders: ShaderCreate {:.2f} ({:.1f} permutations), IShaderCreate {:.2f}, ShaderDestroy {:.2f}, "
            "constants {:.1f} calls ({:.1f} vertex rows, {:.1f} pixel rows); queries: create {:.2f}, begin {:.1f}, end "
            "{:.1f}, get data {:.1f}, destroy {:.2f}; device: ScenePresent {:.2f}, DeviceSetFormat {}, DeviceWM {}; "
            "observed {:.0f} calls per frame ({:.0f} through a thunk), ~{:.3f} ms on the main thread ({:.1f} and {:.1f} ns a call, "
            "measured off the game)",
            when, where, seconds, in.frames, seconds > 0 ? in.frames / seconds : 0.0, c(kDraws), in.drawsMin, in.drawsMax,
            c(kDrawsIssued), c(kDrawsIndexed), c(kDrawsBeforeWorld), c(kDrawsWorld), c(kDrawsAfterWorld),
            in.counters[kWorldFrames], in.frames, c(kPrimitives), in.counters[kDrawsOffThread], in.counters[kLocksOffThread],
            Pools(in, kLocks, kLockBytes), Pools(in, kData, kDataBytes), s(slot::BufUnlock), s(slot::TexCreate),
            c(kTexCreatedOnDevice), c(kTexUploaded), c(kTexelsUploaded) / 1000.0, s(58), s(23), s(24), s(25), s(26), s(27),
            s(59), s(60), s(39), s(slot::ShaderCreate), c(kShaderPermutations), s(72), s(69), s(slot::ShaderConstantsSet),
            c(kConstantRowsVertex), c(kConstantRowsPixel), s(62), s(64), s(65), s(67), s(63), s(slot::ScenePresent),
            in.calls[13], in.calls[22], calls, thunked, costMs, nsPerThunk, nsPerStub);
    }

    std::string FormatSlots(const Interval& in)
    {
        std::string out = "gx stream slots (calls per frame, every slot called in the interval):";
        bool        first = true;
        for (uint32_t i = 0; i < kSlotCount; ++i)
        {
            if (!in.calls[i]) continue;
            out += std::format("{} {} {} {:.2f}", first ? "" : ",", i, kNames[i], PerFrame(in, in.calls[i]));
            first = false;
        }
        if (first) out += " none";
        return out;
    }
}
