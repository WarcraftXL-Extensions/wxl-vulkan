// What a native program (native/*.hlsl) agrees on with the pass that runs it: read by C++ and by HLSL.
//
// A native program is a pixel program run over a full-screen triangle (the engine's vertex program draws it from
// SV_VertexID: no vertex buffer). It reads what it needs through the push constant, 64 bytes, visible to the pixel
// stage:
//
//   params          device address of the parameter block the extension sent (a structure of its own, shared
//                   by C++ and HLSL like this one; at most RENDER_NATIVE_PARAM_BYTES), read with
//                   vk::RawBufferLoad, as the DX9 registers are (Dx9Interface.h); 0 when the pass has none
//   scene, depth    the scene's colour and depth: a bindless image slot (bits 0-15) and a sampler slot (16-31);
//                   0xFFFFFFFF when the pass does not read it
//   inputs          the pass's other textures, same encoding
//   textures        set 0: binding 0 the sampled images, binding 1 the samplers (core/Bindless.hpp), as for DX9
//
// What the runner (replay/NativePasses.cpp) gives, checked by its GPU test (GxReplayTest.cpp):
//   - SV_Position is in pixels of the whole target (also for a pass on a rectangle: the rectangle is the scissor);
//     the target's pixel at SV_Position.xy / targetSize is the scene's pixel at the same coordinate;
//   - scene: a copy of the target made just before the pass, the target's format, sampled linear clamp (a sample at
//     a pixel's centre is that pixel); depth: the window's depth buffer (D24 or D32, D3D's 0 near to 1 far, 1 where
//     nothing was drawn since the clear), point clamp, read as a float in .r; the back buffer's passes only;
//   - the program's output replaces the target's pixel, or with kNativePassBlend is blended by its alpha (the
//     target's alpha kept).
// This layout takes 64 bytes of the 128 every pipeline's push range has.
//
// wxl.gxnative version 2 fills the other 64 bytes, read only by the programs that need them (a program that
// declares the first 64 alone does not read them):
//   buffers         a volume's memory by its device address, for the inputs 0 to 5 given with kNativeSamplerStorage
//                   (0 for the others): its texels one after the other, x first, then y, then z (vk::RawBufferLoad /
//                   vk::RawBufferStore); a compute pass writes it, a pixel pass reads it only
//   groups          a compute pass's groups (rect[0..2] of its record); 0 for a pixel pass
//   fresh           bit i set: input i is a volume made (filled with zeros) at this pass, a history to start again
// A compute program is a <name>.cs.spv with its entry CsMain; it reads the same set 0 and the same push constant, and
// a volume given with a sampler is a sampled image of the set (a Texture3D when its depth is more than 1).
//
// wxl.gxnative version 3: the frame block. Every pass's parameter block is followed, at
// params + RENDER_NATIVE_FRAME_AT(paramBytes) (paramBytes rounded up to 16), by NativeFrame: what the engine knows of the
// world this frame (the terminal's kChunkNativeFrame at CGWorldFrame::OnWorldRender), the same for the world before, the
// clock, and the slots of what the engine made for the pass. params is then never 0 (a program that has no parameters of
// its own still checks paramBytes). The block's rows (float4 or uint4, 16 bytes each) are read one by one with
// NativeFrameRow / NativeFrameWords (HLSL, below), or whole as the structure.
//   - view, projection: the world's, row-major for row vectors (p_view = p_world * view; mul(p, m) in HLSL with the
//     matrix built from its rows); viewProjection = view * projection; inverseViewProjection takes Direct3D's clip
//     coordinates back to the world: world = (x_ndc, y_ndc, z_ndc, 1) * inverse, divided by its w, with
//     x_ndc = 2 (px - viewport.x) / viewport.z - 1, y_ndc = 1 - 2 (py - viewport.y) / viewport.w (py from the top) and
//     z_ndc = (raw - depthRange.x) / (depthRange.y - depthRange.x);
//   - viewport: the world's, in pixels of the back buffer (x, y from the top-left, width, height); depthRange: x zMin,
//     y zMax of the world's viewport (0 and 0.94 in the stock client: Wow.exe 0x00ADEEE4), z projA (the
//     projection's m[14]), w projB (m[10]); a raw depth d of the window under zMax lies
//     view_z = projA / ((d - zMin) / (zMax - zMin) - projB) yards along the view axis; d at zMax or past it (the sky, the
//     far horizon) is no world;
//   - camera: xyz the eye in the world (yards), w the near plane (-projA / projB);
//   - window: the back buffer's width, height and their inverses;
//   - time: x the clock in seconds as a float (it loses precision as it grows: use clock), y the seconds since the
//     world's begin before; clock: x, y the clock's double (asdouble(x, y)) never wrapped, z NativePush::frame, w the
//     client's frame count;
//   - state: x RENDER_NATIVE_FRAME_* flags, y the worlds begun so far;
//   - slots (image | sampler << 16, RENDER_NATIVE_NO_SLOT when not made for the pass): x the world's linear depth
//     (R32F, view z in yards, RENDER_NATIVE_SKY_DEPTH where no world is; full resolution; kNativePassLinearDepth),
//     y reserved (RENDER_NATIVE_NO_SLOT), z the previous frame's linear depth and w its colour (B8G8R8A8 of the back
//     buffer at the world's end, the glow drawn, the names and the interface not; kNativePassHistory);
//   - hiz, hizAddress: the linear depth's Hi-Z (the same flag), a buffer read by its address (NativeHizLoad): float2
//     (min, max) of the linear depth over the texels a texel of a level covers, the levels one after the other, each
//     row by row; level 0 at half the resolution rounded up, each next one halved and rounded down to 1 x 1 (as
//     Vulkan's mips), the last texel of a row or column covering the rest of an odd level before; hiz: x its levels,
//     y, z its level 0's size, w its texels; hizAddress: x, y the address (low, high).
//   The view is the world's own (absolute world yards): the client draws the world about the camera (its device view
//   has no translation), the terminal adds the eye's (CGCamera::m_position).

#ifndef RENDER_NATIVE_NATIVEINTERFACE_H
#define RENDER_NATIVE_NATIVEINTERFACE_H

#include "wxl/vulkan/render/legacy/Shared.h"

#define RENDER_NATIVE_PARAM_BYTES 4096
#define RENDER_NATIVE_INPUTS 8
#define RENDER_NATIVE_NO_SLOT 0xFFFFFFFFu
#define RENDER_NATIVE_BUFFERS 6
// The frame block (NativeFrame) after the parameter block.
// Rows 0..44 are version 3's; rows 45..60 (wxl.gxnative version 4) follow them.
#define RENDER_NATIVE_FRAME_AT(paramBytes) ((((paramBytes) + 15u) / 16u) * 16u)
#define RENDER_NATIVE_FRAME_ROWS 61
// Its rows.
#define RENDER_NATIVE_FRAME_VIEW 0
#define RENDER_NATIVE_FRAME_PROJECTION 4
#define RENDER_NATIVE_FRAME_VIEW_PROJECTION 8
#define RENDER_NATIVE_FRAME_INVERSE_VIEW_PROJECTION 12
#define RENDER_NATIVE_FRAME_PREV_VIEW 16
#define RENDER_NATIVE_FRAME_PREV_PROJECTION 20
#define RENDER_NATIVE_FRAME_PREV_VIEW_PROJECTION 24
#define RENDER_NATIVE_FRAME_PREV_INVERSE_VIEW_PROJECTION 28
#define RENDER_NATIVE_FRAME_VIEWPORT 32
#define RENDER_NATIVE_FRAME_DEPTH_RANGE 33
#define RENDER_NATIVE_FRAME_PREV_VIEWPORT 34
#define RENDER_NATIVE_FRAME_PREV_DEPTH_RANGE 35
#define RENDER_NATIVE_FRAME_CAMERA 36
#define RENDER_NATIVE_FRAME_PREV_CAMERA 37
#define RENDER_NATIVE_FRAME_WINDOW 38
#define RENDER_NATIVE_FRAME_TIME 39
#define RENDER_NATIVE_FRAME_CLOCK 40
#define RENDER_NATIVE_FRAME_STATE 41
#define RENDER_NATIVE_FRAME_SLOTS 42
#define RENDER_NATIVE_FRAME_HIZ 43
#define RENDER_NATIVE_FRAME_HIZ_ADDRESS 44
// Version 4: environment and shared lights rows, after row 44.
#define RENDER_NATIVE_FRAME_SUN_DIR 45
#define RENDER_NATIVE_FRAME_MOON_DIR 46
#define RENDER_NATIVE_FRAME_SUN_COLOR 47
#define RENDER_NATIVE_FRAME_DIRECT_COLOR 48
#define RENDER_NATIVE_FRAME_AMBIENT_COLOR 49
#define RENDER_NATIVE_FRAME_SKY_TOP 50
#define RENDER_NATIVE_FRAME_SKY_MIDDLE 51
#define RENDER_NATIVE_FRAME_SKY_BAND1 52
#define RENDER_NATIVE_FRAME_SKY_BAND2 53
#define RENDER_NATIVE_FRAME_SKY_SMOG 54
#define RENDER_NATIVE_FRAME_SKY_FOG 55
#define RENDER_NATIVE_FRAME_FOG_COLOR 56
#define RENDER_NATIVE_FRAME_FOG_PARAMS 57
#define RENDER_NATIVE_FRAME_WEATHER 58
#define RENDER_NATIVE_FRAME_SKYBOX 59
#define RENDER_NATIVE_FRAME_LIGHTS_ROW 60
// NativeFrame::state.x.
#define RENDER_NATIVE_FRAME_WORLD 0x1u         // this frame's world has begun: view, projection, viewport, depthRange, camera are its own
#define RENDER_NATIVE_FRAME_PREV_WORLD 0x2u    // the prev* rows are the world before's (else they are this one's)
#define RENDER_NATIVE_FRAME_LINEAR_DEPTH 0x4u  // slots.x, hiz and hizAddress hold this frame's linear depth and Hi-Z
#define RENDER_NATIVE_FRAME_HISTORY 0x8u       // slots.z and slots.w hold the frame before's linear depth and colour
#define RENDER_NATIVE_FRAME_STENCIL 0x10u      // slots.y holds the sampled 8-bit semantic stencil image + point sampler
#define RENDER_NATIVE_FRAME_ENV 0x20u          // rows 45..59 hold this frame's sun/moon/sky/fog/skybox environment
#define RENDER_NATIVE_FRAME_LIGHTS 0x40u       // row 60 holds the shared GPU BDA address + count of NativePointLight[count]
// Semantic 8-bit stencil categories (bits 0..5 = category, bit 6 = indoor).
#define RENDER_STENCIL_SKY 0u
#define RENDER_STENCIL_TERRAIN 1u
#define RENDER_STENCIL_WMO 2u
#define RENDER_STENCIL_M2 3u
#define RENDER_STENCIL_CHARACTER 4u
#define RENDER_STENCIL_WATER 5u
#define RENDER_STENCIL_TRANSPARENT 6u
#define RENDER_STENCIL_CATEGORY_MASK 0x3Fu
#define RENDER_STENCIL_INDOOR_BIT 0x40u
// NativeFrame::skybox.w (envFlags) bits (matching wxl::host::capture::NativeEnvFlags).
#define RENDER_NATIVE_ENV_VALID 0x1u
#define RENDER_NATIVE_ENV_FROM_RETAIL_LIGHT 0x2u
#define RENDER_NATIVE_ENV_HAS_OVERRIDE_SUN 0x4u
#define RENDER_NATIVE_ENV_INDOOR 0x8u
// The linear depth where no world was drawn (the sky, the far horizon; a far finite value, not an infinity, so
// that the Hi-Z and a filter stay numbers).
#define RENDER_NATIVE_SKY_DEPTH 1.0e9f

RENDER_SHADER_BEGIN

struct NativePush {
    uint64 params;                      // device address of the parameter block, 0 when none
    uint paramBytes;                    // its size in bytes
    uint frame;                         // the frame's number (animated passes)
    float2 targetSize;                  // the target's size in pixels
    uint scene;                         // the scene's colour: image slot (bits 0-15), sampler slot (16-31)
    uint depth;                         // the scene's depth, same encoding
    uint inputs[RENDER_NATIVE_INPUTS];  // the pass's other textures, same encoding
    uint64 buffers[RENDER_NATIVE_BUFFERS];  // the volumes by address (inputs 0 to 5), 0 for the others
    uint groupsX;                       // a compute pass's groups, 0 for a pixel pass
    uint groupsY;
    uint groupsZ;
    uint fresh;                         // bit i, input i is a volume made at this pass
};

/// The frame block (see above), after the parameter block. 976 bytes (61 rows).
struct NativeFrame {
    float4 view[4];
    float4 projection[4];
    float4 viewProjection[4];
    float4 inverseViewProjection[4];
    float4 prevView[4];
    float4 prevProjection[4];
    float4 prevViewProjection[4];
    float4 prevInverseViewProjection[4];
    float4 viewport;        // x, y (top-left), width, height in pixels of the back buffer
    float4 depthRange;      // zMin, zMax, projA, projB
    float4 prevViewport;
    float4 prevDepthRange;
    float4 camera;          // eye (yards), near plane
    float4 prevCamera;
    float4 window;          // width, height, 1 / width, 1 / height
    float4 time;            // seconds (float), seconds since the world before, 0, 0
    uint4 clock;            // the seconds' double (low, high), NativePush::frame, the client's frame count
    uint4 state;            // RENDER_NATIVE_FRAME_* flags, worlds begun, 0, 0
    uint4 slots;            // linear depth, 8-bit semantic stencil, previous linear depth, previous colour
    uint4 hiz;              // the Hi-Z's levels, its level 0's width and height, its texels
    uint4 hizAddress;       // the Hi-Z buffer's address (low, high), 0, 0
    // Version 4: rows 45..60, after row 44.
    float4 sunDir;          // row 45: world-space unit vector towards sun; w = sun elevation
    float4 moonDir;         // row 46: world-space unit vector towards moon/secondary light; w = sunMoonPath
    float4 sunColor;        // row 47: linear RGB, w = glow
    float4 directColor;     // row 48: linear RGB, w = shadowOpacity
    float4 ambientColor;    // row 49: linear RGB, w = cloudDensity
    float4 skyTop;          // row 50: linear RGB, w = 0
    float4 skyMiddle;       // row 51: linear RGB, w = 0
    float4 skyBand1;        // row 52: linear RGB, w = 0
    float4 skyBand2;        // row 53: linear RGB, w = 0
    float4 skySmog;         // row 54: linear RGB, w = 0
    float4 skyFog;          // row 55: linear RGB, w = 0
    float4 fogColor;        // row 56: linear RGB, w = interiorFogBlend
    float4 fogParams;       // row 57: fogStart, fogEnd, fogDensity, farClip
    float4 weather;         // row 58: weatherIntensity, stormBlend, showSky, dayProgression
    uint4 skybox;           // row 59: skyboxFdid, celestialSkyboxFdid, skyboxFlags, envFlags
    uint4 lights;           // row 60: addressLo, addressHi, count, strideBytes (48)
};

/// The parameters of native/scene_debug.hlsl (Render.SwitchNativePassTest 3..5).
struct NativeSceneDebugParams {
    uint4 mode;             // x: 3 = stencil overlay, 4 = linear depth, 5 = sun/skybox HUD; y, z, w: 0
};

/// The parameters of native/identity.hlsl: the colour it multiplies the scene by (white when the pass sends none).
struct NativeIdentityParams {
    float4 tint;
};

/// The parameters of native/depth_tint.hlsl (the test pass of Render.SwitchNativePassTest 2): the scene
/// turned towards color.rgb by fog = 1 - exp(-density * k), k = 1 / (1 - depth) (the distance in near planes for a
/// projection whose far plane is much farther than its near one: inferred, a test, not a fog),
/// times color.a; 1 where the depth is 1 (nothing drawn: the sky).
struct NativeDepthTintParams {
    float4 color;
    float4 shape;  // x: density per near plane; y, z, w: 0
};

RENDER_SHADER_END

#ifdef __cplusplus
#include <cstddef>
static_assert(sizeof(wxl::vulkan::render::shaders::NativePush) == 128, "NativePush is the push constant: 128 bytes");
static_assert(offsetof(wxl::vulkan::render::shaders::NativePush, buffers) == 64, "the members after the first 64 bytes of the push constant");
static_assert(sizeof(wxl::vulkan::render::shaders::NativeIdentityParams) == 16);
static_assert(sizeof(wxl::vulkan::render::shaders::NativeFrame) == RENDER_NATIVE_FRAME_ROWS * 16, "the frame block's rows (976 bytes)");
static_assert(offsetof(wxl::vulkan::render::shaders::NativeFrame, viewport) == RENDER_NATIVE_FRAME_VIEWPORT * 16);
static_assert(offsetof(wxl::vulkan::render::shaders::NativeFrame, hiz) == RENDER_NATIVE_FRAME_HIZ * 16);
static_assert(offsetof(wxl::vulkan::render::shaders::NativeFrame, hizAddress) == RENDER_NATIVE_FRAME_HIZ_ADDRESS * 16);
static_assert(offsetof(wxl::vulkan::render::shaders::NativeFrame, sunDir) == RENDER_NATIVE_FRAME_SUN_DIR * 16);
static_assert(offsetof(wxl::vulkan::render::shaders::NativeFrame, skybox) == RENDER_NATIVE_FRAME_SKYBOX * 16);
static_assert(offsetof(wxl::vulkan::render::shaders::NativeFrame, lights) == RENDER_NATIVE_FRAME_LIGHTS_ROW * 16);
static_assert(sizeof(wxl::vulkan::render::shaders::NativeDepthTintParams) == 32);
static_assert(sizeof(wxl::vulkan::render::shaders::NativeSceneDebugParams) == 16);
#else
// The frame block's address for the pass (after its parameter block) and its rows.
uint64_t NativeFrameAddress(NativePush p) { return p.params + RENDER_NATIVE_FRAME_AT(p.paramBytes); }
float4 NativeFrameRow(NativePush p, uint row) { return vk::RawBufferLoad<float4>(NativeFrameAddress(p) + 16u * row, 16); }
uint4 NativeFrameWords(NativePush p, uint row) { return vk::RawBufferLoad<uint4>(NativeFrameAddress(p) + 16u * row, 16); }
/// A matrix of the block (its four rows from `row`), for mul(rowVector, matrix).
float4x4 NativeFrameMatrix(NativePush p, uint row) {
    return float4x4(NativeFrameRow(p, row), NativeFrameRow(p, row + 1u), NativeFrameRow(p, row + 2u), NativeFrameRow(p, row + 3u));
}
/// The Hi-Z's texel (x, y) of `level` (min, max): hiz the block's RENDER_NATIVE_FRAME_HIZ row, address its buffer.
uint NativeHizLevelAt(uint4 hiz, uint level, out uint2 size) {
    uint at = 0;
    size = hiz.yz;
    for (uint l = 0; l < level; ++l) {
        at += size.x * size.y;
        size = max(size >> 1, uint2(1, 1));
    }
    return at;
}
float2 NativeHizLoad(uint4 hiz, uint64_t address, uint level, uint2 xy) {
    uint2 size;
    const uint at = NativeHizLevelAt(hiz, level, size);
    xy = min(xy, size - 1u);
    return vk::RawBufferLoad<float2>(address + 8u * (at + xy.y * size.x + xy.x), 8);
}
uint64_t NativeHizAddress(NativePush p) {
    const uint4 a = NativeFrameWords(p, RENDER_NATIVE_FRAME_HIZ_ADDRESS);
    return uint64_t(a.x) | (uint64_t(a.y) << 32);
}
/// The shared per-frame point lights GPU BDA address (0 when none).
uint64_t NativeLightsAddress(NativePush p) {
    const uint4 l = NativeFrameWords(p, RENDER_NATIVE_FRAME_LIGHTS_ROW);
    return uint64_t(l.x) | (uint64_t(l.y) << 32);
}
#endif

#endif
