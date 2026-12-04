// wxl-vulkan-gx-stream-x86: the GX stream observer on a fake CGxDevice (an object with a vtable of 84 __thiscall
// slots, laid out like the client's): the copy is laid and taken back, every slot calls the stock function with the
// same arguments, registers and stack, the counters and the phases are right, and what a slot call costs.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "gx/GxStream.hpp"

#include <windows.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace gx = wxl::vulkan::extension::gx;

namespace
{
    // ---- The fake device --------------------------------------------------------------------------------------------

    struct Seen
    {
        uint32_t    calls[gx::kSlotCount];
        const void* self;
        const void* batch;
        int32_t     indexed;
        uint32_t    a, b, c, d;
    };
    Seen g_seen;

    char g_lockMemory[64];

    void __fastcall Trap(void*, void*) { FAIL("a slot the test never calls was called"); }

    void __fastcall FakeDraw(void* self, void*, const void* batch, int32_t indexed)
    {
        ++g_seen.calls[gx::slot::Draw];
        g_seen.self = self, g_seen.batch = batch, g_seen.indexed = indexed;
    }

    /// SceneClear(mask, colour): a slot the copy only counts and jumps over.
    void __fastcall FakeSceneClear(void* self, void*, uint32_t mask, uint32_t colour)
    {
        ++g_seen.calls[39];
        g_seen.self = self, g_seen.a = mask, g_seen.b = colour;
    }

    /// TexCreate: 11 stack arguments and a result, through the counting stub.
    int32_t __fastcall FakeTexCreate(void* self, void*, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5, uint32_t a6,
                                     uint32_t a7, uint32_t a8, uint32_t a9, uint32_t a10, uint32_t a11)
    {
        ++g_seen.calls[gx::slot::TexCreate];
        g_seen.self = self;
        return int32_t(a1 + a2 * 2 + a3 * 3 + a4 * 4 + a5 * 5 + a6 * 6 + a7 * 7 + a8 * 8 + a9 * 9 + a10 * 10 + a11 * 11);
    }

    char* __fastcall FakeBufLock(void* self, void*, void* buf)
    {
        ++g_seen.calls[gx::slot::BufLock];
        g_seen.self = self, g_seen.batch = buf;
        return g_lockMemory;
    }

    int32_t __fastcall FakeBufUnlock(void*, void*, void*, uint32_t)
    {
        ++g_seen.calls[gx::slot::BufUnlock];
        return 1;
    }

    void __fastcall FakeBufData(void*, void*, void* buf, const void*, uint32_t size, uint32_t offset)
    {
        ++g_seen.calls[gx::slot::BufData];
        g_seen.batch = buf, g_seen.a = size, g_seen.b = offset;
    }

    /// CGxDeviceD3d::ITexMarkAsUpdated as the client has it, reduced: the D3D texture made when missing, the texels
    /// sent, the update rectangle emptied.
    void __fastcall FakeTexMark(void* self, void*, uint8_t* tex)
    {
        ++g_seen.calls[gx::slot::ITexMarkAsUpdated];
        g_seen.self = self;
        if (!tex[0x5A]) return;
        if (tex[0x5B] || !*reinterpret_cast<uint32_t*>(tex + 0x38))
        {
            *reinterpret_cast<uint32_t*>(tex + 0x38) = 0x1234;
            tex[0x5B] = 0;
        }
        tex[0x5A] = 0;
    }

    void __fastcall FakeScenePresent(void*, void*) { ++g_seen.calls[gx::slot::ScenePresent]; }

    void __fastcall FakeShaderCreate(void*, void*, void*, int32_t target, const char*, const char*, uint32_t permutations)
    {
        ++g_seen.calls[gx::slot::ShaderCreate];
        g_seen.a = uint32_t(target), g_seen.b = permutations;
    }

    void __fastcall FakeConstants(void*, void*, int32_t target, uint32_t index, const float*, uint32_t count)
    {
        ++g_seen.calls[gx::slot::ShaderConstantsSet];
        g_seen.a = uint32_t(target), g_seen.b = index, g_seen.c = count;
    }

    void* __fastcall FakeDestructor(void* self, void*, uint32_t flags)
    {
        ++g_seen.calls[gx::slot::Destructor];
        g_seen.a = flags;
        return self;
    }

    /// [0] the slot before the vtable (an RTTI locator in a compiler that writes one), then the 84 slots.
    const void* g_fakeTable[gx::kSlotCount + 1];
    const void* const* const kFakeVtable = g_fakeTable + 1;

    void BuildFakeTable()
    {
        g_fakeTable[0] = reinterpret_cast<const void*>(uintptr_t(0xA5A5A5A5));
        for (uint32_t i = 0; i < gx::kSlotCount; ++i) g_fakeTable[i + 1] = reinterpret_cast<const void*>(&Trap);
        const auto set = [](uint32_t index, const void* fn) { g_fakeTable[index + 1] = fn; };
        set(gx::slot::ITexMarkAsUpdated, reinterpret_cast<const void*>(&FakeTexMark));
        set(gx::slot::Destructor, reinterpret_cast<const void*>(&FakeDestructor));
        set(gx::slot::ScenePresent, reinterpret_cast<const void*>(&FakeScenePresent));
        set(39, reinterpret_cast<const void*>(&FakeSceneClear));
        set(gx::slot::Draw, reinterpret_cast<const void*>(&FakeDraw));
        set(gx::slot::BufLock, reinterpret_cast<const void*>(&FakeBufLock));
        set(gx::slot::BufUnlock, reinterpret_cast<const void*>(&FakeBufUnlock));
        set(gx::slot::BufData, reinterpret_cast<const void*>(&FakeBufData));
        set(gx::slot::TexCreate, reinterpret_cast<const void*>(&FakeTexCreate));
        set(gx::slot::ShaderCreate, reinterpret_cast<const void*>(&FakeShaderCreate));
        set(gx::slot::ShaderConstantsSet, reinterpret_cast<const void*>(&FakeConstants));
    }

    /// An object laid out like the client's CGxDeviceD3d (0x3EA4 bytes), its vtable at +0, a context at +0xF58.
    struct FakeDevice
    {
        alignas(16) uint8_t bytes[0x3EA4] = {};

        explicit FakeDevice(bool context = true)
        {
            BuildFakeTable();
            const void* vptr = kFakeVtable;
            std::memcpy(bytes, &vptr, sizeof vptr);
            SetContext(context);
        }
        void SetContext(bool on)
        {
            const uint32_t v = on ? 1 : 0;
            std::memcpy(bytes + 0xF58, &v, sizeof v);
        }
        void* Object() { return bytes; }
        const void* const* Vptr() const
        {
            const void* const* v;
            std::memcpy(&v, bytes, sizeof v);
            return v;
        }
    };

    /// A fresh device with the copy on it, and a fresh interval.
    struct Observed : FakeDevice
    {
        explicit Observed(bool context = true) : FakeDevice(context)
        {
            std::memset(&g_seen, 0, sizeof g_seen);
            REQUIRE(gx::InstallOn(Object(), kFakeVtable, GetCurrentThreadId()) == gx::Installed::Done);
            gx::StartInterval(0, false);
            gx::SetFrameEnd(nullptr);
        }
        ~Observed() { gx::Uninstall(Object()); }
    };

    // ---- Calls as the client makes them: `mov ecx, this; call [vptr + 4 * slot]` ------------------------------------

    template <class R, class... A>
    R Virtual(void* self, uint32_t index, A... args)
    {
        void* const* vptr;  // not const void*: a function pointer cannot be cast from a pointer to const
        std::memcpy(&vptr, self, sizeof vptr);
        return reinterpret_cast<R(__fastcall*)(void*, void*, A...)>(vptr[index])(self, nullptr, args...);
    }

    struct Registers
    {
        uint32_t ebx, esi, edi, espDelta;
    };

    /// A two-argument __thiscall slot called from assembly, with callee-saved registers loaded with markers: what
    /// they hold after it, and how far esp moved (0: the callee cleaned its 8 bytes). Never inlined: in a caller that
    /// realigns its stack, clang reaches the locals through esi, which the block loads with a marker.
    __declspec(noinline) Registers CallTwo(void* self, uint32_t index, uint32_t a0, uint32_t a1)
    {
        Registers r{};
        uint32_t  before = 0, after = 0, b = 0, s = 0, d = 0;
        __asm {
            push ebx
            push esi
            push edi
            mov ebx, 0x11111111
            mov esi, 0x22222222
            mov edi, 0x33333333
            mov before, esp
            push a1
            push a0
            mov ecx, self
            mov eax, [ecx]
            mov edx, index
            call dword ptr [eax + edx * 4]
            mov after, esp
            mov b, ebx
            mov s, esi
            mov d, edi
            pop edi
            pop esi
            pop ebx
        }
        r.ebx = b, r.esi = s, r.edi = d, r.espDelta = before - after;
        return r;
    }

    /// The fake's slot 54/56 buffer: a CGxBuf over a CGxPool of `target` and `usage`.
    struct FakeBuf
    {
        uint8_t pool[0x34] = {};
        uint8_t buf[0x20]  = {};
        FakeBuf(uint32_t target, uint32_t usage, uint32_t size)
        {
            std::memcpy(pool + 0x08, &target, 4);
            std::memcpy(pool + 0x0C, &usage, 4);
            const void* p = pool;
            std::memcpy(buf + 0x08, &p, 4);
            std::memcpy(buf + 0x14, &size, 4);
        }
    };
}

TEST_CASE("the copy is laid on the object and taken back")
{
    FakeDevice device;
    CHECK(gx::InstallOn(device.Object(), kFakeVtable, GetCurrentThreadId()) == gx::Installed::Done);
    CHECK(device.Vptr() == gx::CopiedVtable());
    CHECK(device.Vptr() != kFakeVtable);
    CHECK(device.Vptr()[-1] == kFakeVtable[-1]); // the slot before the table is copied too
    for (uint32_t i = 0; i < gx::kSlotCount; ++i) CHECK(gx::StockVtable()[i] == kFakeVtable[i]);
    CHECK(gx::Device() == device.Object());
    CHECK(gx::InstallOn(device.Object(), kFakeVtable, GetCurrentThreadId()) == gx::Installed::Already);

    FakeDevice other;
    CHECK(gx::Uninstall(other.Object()) == false); // not the observed device: left alone
    CHECK(gx::Uninstall(device.Object()));
    CHECK(device.Vptr() == kFakeVtable);
    CHECK(gx::Uninstall(device.Object()) == false);

    const void* foreign = &g_seen;
    CHECK(gx::InstallOn(device.Object(), foreign, GetCurrentThreadId()) == gx::Installed::NotStock);
    CHECK(device.Vptr() == kFakeVtable);
    CHECK(gx::InstallOn(nullptr, kFakeVtable, 0) == gx::Installed::NoDevice);
}

TEST_CASE("a counted slot keeps the caller's registers, stack and arguments")
{
    Observed device;
    // Through a counting stub (SceneClear, 39).
    Registers r = CallTwo(device.Object(), 39, 0xCAFE, 0xBEEF);
    CHECK(r.ebx == 0x11111111);
    CHECK(r.esi == 0x22222222);
    CHECK(r.edi == 0x33333333);
    CHECK(r.espDelta == 0);
    CHECK(g_seen.calls[39] == 1);
    CHECK(g_seen.self == device.Object());
    CHECK(g_seen.a == 0xCAFE);
    CHECK(g_seen.b == 0xBEEF);
    CHECK(gx::Current().calls[39] == 1);
    // Through a thunk that reads its arguments (Draw, 42).
    uint32_t batch[4] = { 3, 0, 300, 0 };
    r = CallTwo(device.Object(), gx::slot::Draw, reinterpret_cast<uint32_t>(batch), 1);
    CHECK(r.ebx == 0x11111111);
    CHECK(r.esi == 0x22222222);
    CHECK(r.edi == 0x33333333);
    CHECK(r.espDelta == 0);
    CHECK(g_seen.calls[gx::slot::Draw] == 1);
    CHECK(g_seen.self == device.Object());
    CHECK(g_seen.batch == batch);
    CHECK(g_seen.indexed == 1);
    // Eleven stack arguments and a result through a stub.
    const int32_t made = Virtual<int32_t>(device.Object(), gx::slot::TexCreate, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u);
    CHECK(made == 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64 + 81 + 100 + 121);
    CHECK(gx::Current().calls[gx::slot::TexCreate] == 1);
}

TEST_CASE("draws: issued, indexed, primitives and phases")
{
    Observed device;
    uint32_t triangles[4] = { 3, 0, 300, 0 }; // GxPrim_Triangles: 300 indices, 100 triangles
    uint32_t strip[4]     = { 4, 0, 10, 0 };  // GxPrim_TriangleStrip: 10 vertices, 8 triangles
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(triangles), 1);
    gx::WorldBegin();
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(strip), 0);
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(triangles), 1);
    gx::WorldEnd();
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(strip), 0);
    device.SetContext(false); // CGxDeviceD3d::Draw draws nothing without a context
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(strip), 0);

    const gx::Frame& f = gx::Current();
    CHECK(f.calls[gx::slot::Draw] == 5);
    CHECK(f.counters[gx::kDraws] == 5);
    CHECK(f.counters[gx::kDrawsIssued] == 4);
    CHECK(f.counters[gx::kDrawsIndexed] == 2);
    CHECK(f.counters[gx::kDrawsBeforeWorld] == 1);
    CHECK(f.counters[gx::kDrawsWorld] == 2);
    CHECK(f.counters[gx::kDrawsAfterWorld] == 2);
    CHECK(f.counters[gx::kPrimitives] == 100 + 8 + 100 + 8);
    CHECK(f.counters[gx::kDrawsOffThread] == 0);
    CHECK(g_seen.calls[gx::slot::Draw] == 5);
}

TEST_CASE("buffers, textures, shaders and constants")
{
    Observed device;
    FakeBuf stream(0, 2, 4096), index(1, 0, 600);
    CHECK(Virtual<char*>(device.Object(), gx::slot::BufLock, static_cast<void*>(stream.buf)) == g_lockMemory);
    CHECK(g_seen.batch == stream.buf);
    Virtual<char*>(device.Object(), gx::slot::BufLock, static_cast<void*>(index.buf));
    CHECK(Virtual<int32_t>(device.Object(), gx::slot::BufUnlock, static_cast<void*>(index.buf), 0u) == 1);
    Virtual<void>(device.Object(), gx::slot::BufData, static_cast<void*>(index.buf), static_cast<const void*>(nullptr), 200u, 16u);
    CHECK(g_seen.a == 200);
    CHECK(g_seen.b == 16);

    const gx::Frame& f = gx::Current();
    CHECK(f.counters[gx::kLocks + gx::PoolIndex(0, 2)] == 1);
    CHECK(f.counters[gx::kLockBytes + gx::PoolIndex(0, 2)] == 4096);
    CHECK(f.counters[gx::kLocks + gx::PoolIndex(1, 0)] == 1);
    CHECK(f.counters[gx::kLockBytes + gx::PoolIndex(1, 0)] == 600);
    CHECK(f.counters[gx::kData + gx::PoolIndex(1, 0)] == 1);
    CHECK(f.counters[gx::kDataBytes + gx::PoolIndex(1, 0)] == 200);
    CHECK(f.calls[gx::slot::BufUnlock] == 1);

    // A texture made and sent at its first bind (rectangle 0,0 to 64,128), then bound again with nothing to do.
    alignas(4) uint8_t tex[0x60] = {};
    const int32_t rect[4] = { 0, 0, 64, 128 };
    std::memcpy(tex, rect, sizeof rect);
    const uint32_t callback = 0x1;
    std::memcpy(tex + 0x34, &callback, 4);
    tex[0x5A] = 1, tex[0x5B] = 1;
    Virtual<void>(device.Object(), gx::slot::ITexMarkAsUpdated, static_cast<void*>(tex));
    Virtual<void>(device.Object(), gx::slot::ITexMarkAsUpdated, static_cast<void*>(tex));
    CHECK(f.calls[gx::slot::ITexMarkAsUpdated] == 2);
    CHECK(f.counters[gx::kTexCreatedOnDevice] == 1);
    CHECK(f.counters[gx::kTexUploaded] == 1);
    CHECK(f.counters[gx::kTexelsUploaded] == 64 * 128);
    // An update of the same texture: sent, not made.
    tex[0x5A] = 1;
    Virtual<void>(device.Object(), gx::slot::ITexMarkAsUpdated, static_cast<void*>(tex));
    CHECK(f.counters[gx::kTexCreatedOnDevice] == 1);
    CHECK(f.counters[gx::kTexUploaded] == 2);

    Virtual<void>(device.Object(), gx::slot::ShaderCreate, static_cast<void*>(nullptr), int32_t(4), "path", "name", 12u);
    CHECK(g_seen.a == 4);
    CHECK(g_seen.b == 12);
    CHECK(f.counters[gx::kShaderPermutations] == 12);
    const float rows[16] = {};
    Virtual<void>(device.Object(), gx::slot::ShaderConstantsSet, int32_t(0), 30u, rows, 3u);
    Virtual<void>(device.Object(), gx::slot::ShaderConstantsSet, int32_t(4), 2u, rows, 1u);
    CHECK(g_seen.a == 4);
    CHECK(g_seen.b == 2);
    CHECK(g_seen.c == 1);
    CHECK(f.counters[gx::kConstantRowsVertex] == 3);
    CHECK(f.counters[gx::kConstantRowsPixel] == 1);
}

TEST_CASE("frames end at ScenePresent's return; the interval rolls with the frame under way")
{
    Observed device;
    static uint32_t ends = 0;
    ends = 0;
    gx::SetFrameEnd([] { ++ends; });
    gx::StartInterval(1000, true); // the frame under way is skipped, as the profiler's Begin does
    uint32_t batch[4] = { 3, 0, 3, 0 };
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(batch), 1);
    Virtual<void>(device.Object(), gx::slot::ScenePresent);
    CHECK(ends == 1);
    CHECK(gx::Running().frames == 0);
    CHECK(gx::Current().counters[gx::kDraws] == 0);

    for (int frame = 0; frame < 3; ++frame)
    {
        for (int d = 0; d <= frame; ++d) Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(batch), 1);
        gx::WorldBegin();
        Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(batch), 1);
        gx::WorldEnd();
        Virtual<void>(device.Object(), gx::slot::ScenePresent);
    }
    CHECK(gx::Running().frames == 3);
    CHECK(gx::Running().counters[gx::kDraws] == 2 + 3 + 4);
    CHECK(gx::Running().counters[gx::kDrawsWorld] == 3);
    CHECK(gx::Running().counters[gx::kWorldFrames] == 3);
    CHECK(gx::Running().drawsMin == 2);
    CHECK(gx::Running().drawsMax == 4);
    CHECK(gx::Running().calls[gx::slot::ScenePresent] == 3);

    // Rolled at the present of a frame (OnFrame): that frame goes to the next interval.
    Virtual<void>(device.Object(), gx::slot::Draw, static_cast<const void*>(batch), 1);
    const gx::Interval done = gx::Roll(5000, false);
    CHECK(done.frames == 3);
    CHECK(done.qpcStart == 1000);
    CHECK(done.qpcEnd == 5000);
    Virtual<void>(device.Object(), gx::slot::ScenePresent);
    CHECK(gx::Running().frames == 1);
    CHECK(gx::Running().counters[gx::kDraws] == 1);
    CHECK(gx::Running().counters[gx::kWorldFrames] == 0);

    const std::string line = gx::FormatSummary(done, "periodic", 2706, true, 1000, 1.9, 0.1);
    MESSAGE(line);
    CHECK(line.find("gx stream (periodic, map 2706, 4 s, 3 frames") == 0);
    CHECK(line.find("draws 3.0 [2/4]") != std::string::npos);
    const std::string slots = gx::FormatSlots(done);
    MESSAGE(slots);
    CHECK(slots.find("42 Draw 3.00") != std::string::npos);
    CHECK(slots.find("38 ScenePresent 1.00") != std::string::npos);
    CHECK(line.find("observed 4 calls per frame (4 through a thunk), ~0.000 ms") != std::string::npos);
    CHECK(gx::ReadsArguments(gx::slot::Draw));
    CHECK(!gx::ReadsArguments(39));
    gx::SetFrameEnd(nullptr);
}

TEST_CASE("the device's destructor drops it; Uninstall does nothing then")
{
    Observed device;
    CHECK(Virtual<void*>(device.Object(), gx::slot::Destructor, 1u) == device.Object());
    CHECK(g_seen.a == 1);
    CHECK(gx::Device() == nullptr);
    CHECK(gx::Uninstall(device.Object()) == false);
}

namespace
{
    template <class F>
    double NsPerCall(uint32_t n, F&& f)
    {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < n; ++i) f();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / n;
    }
}

TEST_CASE("bench: what a slot call costs through the copy (printed, the ceiling checked)")
{
    Observed device;
    gx::SetFrameEnd(nullptr);
    uint32_t     batch[4] = { 3, 0, 3, 0 };
    FakeDevice   stock;
    void* volatile observed = device.Object();
    void* volatile plain    = stock.Object();
    constexpr uint32_t kN = 4'000'000;
    double drawCopy = 1e9, drawStock = 1e9, stubCopy = 1e9, stubStock = 1e9;
    for (int round = 0; round < 5; ++round) // the best of five: the machine's other load out of the way
    {
        drawStock = std::min(drawStock, NsPerCall(kN, [&] { Virtual<void>(plain, gx::slot::Draw, static_cast<const void*>(batch), 1); }));
        drawCopy  = std::min(drawCopy, NsPerCall(kN, [&] { Virtual<void>(observed, gx::slot::Draw, static_cast<const void*>(batch), 1); }));
        stubStock = std::min(stubStock, NsPerCall(kN, [&] { Virtual<void>(plain, 39, 1u, 2u); }));
        stubCopy  = std::min(stubCopy, NsPerCall(kN, [&] { Virtual<void>(observed, 39, 1u, 2u); }));
    }
    char line[256];
    std::snprintf(line, sizeof line,
                  "Draw: %.2f ns through the copy, %.2f ns direct (+%.2f); a counting stub: %.2f ns, %.2f ns direct (+%.2f)",
                  drawCopy, drawStock, drawCopy - drawStock, stubCopy, stubStock, stubCopy - stubStock);
    MESSAGE(line);
    std::printf("gx stream bench: %s\n", line);
    // The ceiling: 30 000 slot calls a frame (5 449 draws and their constants, locks, states at Terremine)
    // under 0.1 ms, so 3.3 ns a call at most on top of the client's own call.
    CHECK(drawCopy - drawStock < 3.3);
    CHECK(stubCopy - stubStock < 3.3);
}
