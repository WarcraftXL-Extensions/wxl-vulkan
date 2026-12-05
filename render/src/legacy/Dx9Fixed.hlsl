// The fixed pipeline of Direct3D 9, written from Microsoft's public description of it ("Fixed Function
// Vertex Processing", "Mathematics of Lighting", "Texture Coordinate Processing", "Texture Blending",
// "Fog", "Alpha Testing State"), as two entry points that read the state key of Dx9Fixed.h:
//
//   FixedVs  the vertex half: transforms, lighting, texture coordinate generation and transforms,
//            vertex fog, user clip planes, point size. It writes the thirteen varyings of
//            Dx9Interface.h, so it pairs with a translated pixel program as well as with FixedPs.
//   FixedPs  the pixel half: the texture stages, specular add, fog, alpha test. It reads the
//            varyings of Dx9Interface.h, so it pairs with a translated vertex program as well.
//
// The key reaches the halves one of two ways, from the same SPIR-V:
//   - specialized: a pipeline made for one key gets its twelve words as specialization constants
//     (Dx9FixedSpecialization), and the driver folds every branch on them away;
//   - general: the pipeline made without them reads each draw's key from the push constants, with
//     branches that are uniform over the draw. It serves every key, so a key seen for the first time
//     draws at once while its specialized pipeline is made.
// The draw pushes its key either way (a translated pixel program paired with a fixed vertex half reads
// its alpha test there).
//
// Rules of its own, where the description says nothing or the hardware decided (a rule marked "inferred" was not
// confirmed against the client):
//   - specular light is added only where N.L > 0. Inferred.
//   - without D3DRS_LOCALVIEWER, the direction to the eye is (0, 0, -1) in camera space. Inferred.
//   - the alpha of the lit specular colour is the alpha of its source. Inferred.
//   - a light whose attenuation denominator is 0 is not attenuated. Inferred.
//   - the fog distance is |z| in camera space (the range with D3DRS_RANGEFOGENABLE); with no vertex
//     fog mode the factor is 1. Inferred for both.
//   - the reflection vector uses the normal made unit length, whatever D3DRS_NORMALIZENORMALS. Inferred.
//   - the alpha test compares the alpha rounded to 8 bits with the reference. Inferred.
//   - an alpha operation D3DTOP_DISABLE under an enabled colour operation keeps the current alpha.
//     Inferred: the description calls the pairing undefined.
//   - D3DRS_POINTSIZE_MAX of 0 or less sets no maximum. Inferred.
//   - a vertex format without COLOR0 is opaque white, without COLOR1 transparent black; a material
//     source naming a colour the vertex lacks takes the material's.
//
// Inputs: the vertex half reads locations 0 (position), 3 (normal), 4 and 5 (COLOR0, COLOR1) and 8 to 15
// (TEXCOORD0 to 7). A pipeline binds each of them; one the vertex format lacks may point at any
// buffer (a stride of 0 is fine), since the key says it is absent and it is not read.
//
// This file holds the bindings, the key and the block loads; the vertex half is in Dx9FixedVertex.hlsli,
// the pixel half in Dx9FixedPixel.hlsli, both included at its end.

#include "wxl/vulkan/render/legacy/Dx9Fixed.h"

[[vk::push_constant]] Dx9Push g_push;
[[vk::binding(0, 0)]] Texture2D g_images2d[];
[[vk::binding(0, 0)]] TextureCube g_imagesCube[];
[[vk::binding(0, 0)]] Texture3D g_images3d[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];

// --- The key ---------------------------------------------------------------------------------------------

[[vk::constant_id(RENDER_DX9_FIXED_SPEC_SPECIALIZED)]] const bool kSpecialized = false;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 0)]] const uint kWord0 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 1)]] const uint kWord1 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 2)]] const uint kWord2 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 3)]] const uint kWord3 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 4)]] const uint kWord4 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 5)]] const uint kWord5 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 6)]] const uint kWord6 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 7)]] const uint kWord7 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 8)]] const uint kWord8 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 9)]] const uint kWord9 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 10)]] const uint kWord10 = 0;
[[vk::constant_id(RENDER_DX9_FIXED_SPEC_WORD0 + 11)]] const uint kWord11 = 0;

// Every call passes a word index known when the shader is compiled (the stage loops are unrolled), so
// this selection folds to one constant or one push constant load.
uint KeyWord(uint i) {
    if (!kSpecialized) {
        return g_push.fixedState[i];
    }

    const uint words[RENDER_DX9_FIXED_WORDS] = { kWord0, kWord1, kWord2, kWord3, kWord4, kWord5, kWord6, kWord7, kWord8, kWord9, kWord10, kWord11 };
    return words[i];
}

uint Field(uint word, uint shift, uint mask) {
    return (word >> shift) & mask;
}

bool Has(uint word, uint flag) {
    return (word & flag) != 0;
}

uint StageColorWord(uint s) {
    return KeyWord(RENDER_DX9_FIXED_WORD_STAGE0 + 2 * s);
}

uint StageAlphaWord(uint s) {
    return KeyWord(RENDER_DX9_FIXED_WORD_STAGE0 + 2 * s + 1);
}

// --- The blocks, read by device address -------------------------------------------------------------

float4 Load4(uint64_t base, uint offset) {
    return vk::RawBufferLoad<float4>(base + offset, 16);
}

float4x4 LoadMatrix(uint64_t base, uint offset) {
    return float4x4(Load4(base, offset), Load4(base, offset + 16), Load4(base, offset + 32), Load4(base, offset + 48));
}

#include "Dx9FixedVertex.hlsli"

#include "Dx9FixedPixel.hlsli"
