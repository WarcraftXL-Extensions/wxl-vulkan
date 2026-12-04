// The GX stream observer: a copy of the client's CGxDevice vtable laid on
// the device object, each slot counting its call before it runs the client's function. Nothing of the rendering
// changes: every slot calls exactly the function the stock vtable holds, with the same registers and stack.
//
// Where it sits (3.3.5 client):
//   g_theGxDevicePtr 0x00C5DF88, written only by GxDevCreate 0x00681290 and GxDevDestroy 0x00682B80;
//   the CGxDeviceD3d vtable 0x00A2E718 (84 slots, every one __thiscall), read only by the class' constructor
//   0x0068FD50 and destructor 0x0068FE80 (xrefs); its slot functions have no direct caller (xrefs of Draw 0x006A3620,
//   BufLock 0x0068FCE0, BufUnlock 0x0068FAE0, BufData 0x0068FD00, TexCreate 0x00685C60, ScenePresent 0x006A3450,
//   DeviceSetRenderTarget 0x0068F770, ShaderCreate 0x006AA130, ITexMarkAsUpdated 0x006A3070: the vtables only).
//   So every call the client and the extensions make to the device goes through the vptr of the object, ours.
//
// Order of the detours on a draw (outermost first): the caller's `call [vptr+0xA8]` -> this copy's slot 42 ->
// 0x006A3620, whose prologue holds the function detours of the other extensions (MinHook chain, by priority) ->
// the client's body -> IDirect3DDevice9::DrawIndexedPrimitive through the D3D9 device's own vtable (the profiler's
// and wxl-core's detours live there, another object). Nothing here touches a D3D9 object.
//
// No WarcraftXL SDK in this file (pure x86, tested by tests/extension/GxStreamTest.cpp): GxBridge.cpp does the
// hooks, the settings and the log.

#pragma once

#include <cstdint>
#include <string>

namespace wxl::vulkan::extension::gx
{
    /// The slots of CGxDevice's vtable (CGxDevice.h of the client's fork; bytes 0x00A2E718..0x00A2E867).
    constexpr uint32_t kSlotCount = 84;

    /// The slot numbers this file reads the arguments of.
    namespace slot
    {
        constexpr uint32_t ITexMarkAsUpdated     = 0;
        constexpr uint32_t Destructor            = 8;
        constexpr uint32_t DeviceSetRenderTarget = 23;
        constexpr uint32_t ScenePresent          = 38;
        constexpr uint32_t SceneClear            = 39;
        constexpr uint32_t Draw                  = 42;
        constexpr uint32_t PoolDestroy           = 53;
        constexpr uint32_t BufLock               = 54;
        constexpr uint32_t BufUnlock             = 55;
        constexpr uint32_t BufData               = 56;
        constexpr uint32_t TexCreate             = 57;
        constexpr uint32_t TexDestroy            = 58;
        constexpr uint32_t TexCopy               = 59;
        constexpr uint32_t TexStretch            = 60;
        constexpr uint32_t ShaderCreate          = 68;
        constexpr uint32_t ShaderConstantsSet    = 70;
    }

    /// A slot's name, for the log ("?" past the table).
    const char* SlotName(uint32_t index);

    /// What a frame counts besides the calls of each slot.
    enum Counter : uint32_t
    {
        kDraws,            ///< Draw (slot 42) calls
        kDrawsIssued,      ///< of which the device had a context (m_context +0xF58, not +0xF5C): one D3D draw each
        kDrawsIndexed,     ///< of which indexed (second argument non-zero: DrawIndexedPrimitive, else DrawPrimitive)
        kDrawsBeforeWorld, ///< draws of the frame before CGWorldFrame::RenderWorld 0x004FAF90 (the interface under it)
        kDrawsWorld,       ///< draws inside RenderWorld (the profiler's "world": the same function)
        kDrawsAfterWorld,  ///< draws after RenderWorld returned (the interface over the world)
        kPrimitives,       ///< CGxDevice::PrimCalcCount 0x00682F40 of each issued draw: what D3D is asked to draw
        kDrawsOffThread,   ///< draws from another thread than the device's (expected 0)
        kLocksOffThread,   ///< buffer locks from another thread than the device's (expected 0)
        kWorldFrames,      ///< frames that ran RenderWorld
        // BufLock (slot 54): calls and bytes (CGxBuf::m_size +0x14, the caller's request: CGxDevice::BufStream sets it
        // to itemSize * itemCount; CGxDeviceD3d::BufUnlock ignores its size argument), by the pool's target and usage.
        kLocks,                  ///< 2 targets x 3 usages
        kLockBytes = kLocks + 6, ///< 2 targets x 3 usages
        kData      = kLockBytes + 6, ///< BufData (slot 56) calls, 2 x 3
        kDataBytes = kData + 6,      ///< BufData bytes (its size argument), 2 x 3
        kTexCreatedOnDevice = kDataBytes + 6, ///< ITexMarkAsUpdated (slot 0) that made the D3D texture (ITexCreate 0x006A2C00)
        kTexUploaded,             ///< ITexMarkAsUpdated that sent texels (ITexUpload 0x006A2D80, through the texture's callback)
        kTexelsUploaded,          ///< the update rectangle's texels of those uploads (level 0)
        kShaderPermutations,      ///< ShaderCreate (slot 68): the permutations asked
        kConstantRowsVertex,      ///< ShaderConstantsSet (slot 70): vec4 rows to the vertex shadow constants (target 0)
        kConstantRowsPixel,       ///< ... to the pixel ones (any other target: CGxDevice::ShaderConstantsSet 0x006833E0)
        kCounterCount
    };

    /// The pool target and usage an index of kLocks... is for: target * 3 + usage.
    constexpr uint32_t PoolIndex(uint32_t target, uint32_t usage) { return (target > 1 ? 1 : target) * 3 + (usage > 2 ? 2 : usage); }

    /// One frame's counts (from the end of the previous ScenePresent to the end of this one).
    struct Frame
    {
        uint32_t calls[kSlotCount];
        uint32_t counters[kCounterCount];
    };

    /// An interval's sums over its recorded frames.
    struct Interval
    {
        uint64_t calls[kSlotCount];
        uint64_t counters[kCounterCount];
        uint32_t frames;
        uint32_t drawsMin, drawsMax;
        int64_t  qpcStart, qpcEnd;
    };

    /// What InstallOn did.
    enum class Installed
    {
        Done,     ///< the copy is on the object
        Already,  ///< the object already holds our copy
        NotStock, ///< the object's vtable is not the one expected (another device class): left alone
        NoDevice, ///< a null object
    };

    /// Copies the vtable of `device` (its 84 slots) and lays the copy on the object. `expected` is the vtable the
    /// object must hold (0x00A2E718 in the client; tests give their own). The device's thread is `mainThread`.
    Installed InstallOn(void* device, const void* expected, uint32_t mainThread);

    /// Puts the stock vtable back on the object when it still holds ours and is still `liveDevice` (the client's
    /// g_theGxDevicePtr, read by the caller): false when there was nothing to do.
    bool Uninstall(void* liveDevice);

    /// The device the copy is on (null before, or once the client destroyed it: slot 8).
    void* Device();

    /// The copy of the vtable, and the function each slot of the stock one held.
    const void* const* CopiedVtable();
    const void* const* StockVtable();

    /// CGWorldFrame::RenderWorld's entry and return: the draws' phase.
    void WorldBegin();
    void WorldEnd();

    /// Called by slot 38 after the client's ScenePresent returned (the end of a frame), before the frame's counts
    /// are recorded into the running interval.
    using FrameEndFn = void (*)();
    void SetFrameEnd(FrameEndFn fn);

    /// The running interval: starts it at `qpc`; the next frame end is not recorded when `skipFrame` (a frame begun
    /// before, as the profiler's Begin does).
    void StartInterval(int64_t qpc, bool skipFrame);

    /// Ends the running interval at `qpc` and gives its sums; starts the next one at the same time, which takes the
    /// frame under way (the profiler's MaybeRoll at OnFrame: the frame being presented goes to the new interval).
    Interval Roll(int64_t qpc, bool skipFrame);

    /// The running interval so far (tests).
    const Interval& Running();

    /// The frame under way (tests).
    const Frame& Current();

    /// Whether a slot's copy is a thunk that reads its arguments (8 slots), not a counting stub.
    bool ReadsArguments(uint32_t index);

    /// Turns the additional capture thunks on or off on the copied vtable (slots 23, 39, 53, 55, 58, 59, 60).
    void SetCaptureHooksEnabled(bool enabled);
    bool CaptureHooksEnabled();

    /// The main log line of an interval: "gx stream (<when>, ...): ...". Its last item, the observation's cost to the
    /// main thread, is the calls times what a call costs on top of the client's: `nsPerThunk` through a thunk,
    /// `nsPerStub` through a stub (wxl-vulkan-gx-stream-x86's bench).
    std::string FormatSummary(const Interval& in, const char* when, uint32_t mapId, bool inWorld, int64_t qpcFrequency,
                              double nsPerThunk, double nsPerStub);

    /// The calls of each slot called in the interval, per frame: "gx stream slots (...): 42 Draw 5449, ...".
    std::string FormatSlots(const Interval& in);

    /// Every slot call of the interval, per frame (the observation's own cost is this times the cost of a call).
    double CallsPerFrame(const Interval& in);
}
