// What a Direct3D 9 program translated to SPIR-V (Dx9Translate.hpp) agrees on with the draw that runs
// it and with the HLSL written to stand beside it (the fixed pipeline): read by C++ and by HLSL.
//
// Direct3D 9 pairs any vertex program with any pixel program by meaning (a declaration's usage and
// index), so the interface is fixed by meaning too:
//
//   vertex inputs   at the location of their usage (RENDER_DX9_INPUT_*). A format with fewer than four
//                   components reads the missing ones as 0, and w as 1, as Direct3D 9 does.
//   varyings        one vec4 per meaning (RENDER_DX9_VARYING_*). A vertex program writes all of them,
//                   (0, 0, 0, 1) where it has nothing to say, so that it pairs with any pixel program.
//   position        Vulkan's clip space: y is turned (Direct3D 9's y goes up, Vulkan's down); z is
//                   the same [0, 1] range. Direct3D 9's half-pixel offset belongs to the viewport.
//   registers       c0-c255 (float4), then i0-i15 (int4), then b0-b15 (one 32-bit word each), in
//                   memory the draw points at by device address: one file for each stage.
//   push constants  Dx9Push, 128 bytes, visible to both stages. A fixed half (Dx9Fixed.hlsl) reads
//                   its block of numbers at its stage's register address instead.
//   textures        set 0: binding 0 the sampled images (2D, cube and 3D views alias the array),
//                   binding 1 the samplers. Stage s of a draw is a 32-bit word of Dx9Push.

#ifndef RENDER_LEGACY_DX9INTERFACE_H
#define RENDER_LEGACY_DX9INTERFACE_H

#include "wxl/vulkan/render/legacy/Shared.h"

// Vertex input locations, by D3DDECLUSAGE (and its index).
#define RENDER_DX9_INPUT_POSITION 0
#define RENDER_DX9_INPUT_BLENDWEIGHT 1
#define RENDER_DX9_INPUT_BLENDINDICES 2
#define RENDER_DX9_INPUT_NORMAL 3
#define RENDER_DX9_INPUT_COLOR0 4 // and COLOR1 at 5
#define RENDER_DX9_INPUT_TANGENT 6
#define RENDER_DX9_INPUT_BINORMAL 7
#define RENDER_DX9_INPUT_TEXCOORD0 8 // to TEXCOORD7 at 15
#define RENDER_DX9_INPUTS 16

// Varying locations: what a vertex program's o# and a pixel program's v# of the same meaning share.
#define RENDER_DX9_VARYING_COLOR0 0 // and COLOR1 at 1
#define RENDER_DX9_VARYING_TEXCOORD0 2 // to TEXCOORD9 at 11
#define RENDER_DX9_VARYING_FOG 12
#define RENDER_DX9_VARYINGS 13

// The register file of one stage, in bytes.
#define RENDER_DX9_FLOAT_REGISTERS 256
#define RENDER_DX9_INT_REGISTERS 16
#define RENDER_DX9_BOOL_REGISTERS 16
#define RENDER_DX9_INT_OFFSET 4096  // RENDER_DX9_FLOAT_REGISTERS * 16
#define RENDER_DX9_BOOL_OFFSET 4352 // RENDER_DX9_INT_OFFSET + RENDER_DX9_INT_REGISTERS * 16
#define RENDER_DX9_REGISTER_BYTES 4416

#define RENDER_DX9_STAGES 16

RENDER_SHADER_BEGIN

// Bit 15 of a stage's sampler slot: the stage's texture is a depth texture, read with a depth comparison (the
// coordinate's z, over w when projected, against the stored depth), as D3D9 reads a D24X8 texture (shadow maps).
#define RENDER_DX9_SAMPLER_COMPARE 0x8000u

struct Dx9Push {
    uint64 vertexRegisters;         // device address of the vertex program's register file
    uint64 pixelRegisters;          // device address of the pixel program's register file
    uint stages[RENDER_DX9_STAGES]; // texture stage s: bindless image slot (bits 0-15), sampler slot (16-31)
    uint fixedState[12];            // the fixed pipeline's state key (Dx9Fixed.h)
};

RENDER_SHADER_END

#endif
