// The fixed pipeline of Direct3D 9, as a format: the twelve words of Dx9Push::fixedState (the state key)
// and the two blocks of numbers a fixed stage reads by device address. Read by C++ and by HLSL
// (Dx9Fixed.hlsl). Every field is named after the Direct3D 9 state it stands for, with that state's
// own values where it has some, so that a draw recorded against Direct3D 9 is described without any
// translation table of Render's.
//
// A draw has a vertex half and a pixel half; each is either a translated program (Dx9Translate.hpp)
// or the fixed one of Dx9Fixed.hlsl. Both kinds share the interface of Dx9Interface.h, so any pairing
// works. The key is read like this:
//
//   word 0         the pixel word: alpha test, fog, specular add, point sprite. It concerns every
//                  pixel half, translated or fixed (Direct3D 9 runs the alpha test after a pixel
//                  program too).
//   word 1         the vertex word: lighting, material sources, vertex fog, clip planes, which
//                  inputs the vertex format has, the type of each light.
//   word 2         the input word: texture coordinate sets present, and their component counts.
//   word 3         reserved, zero.
//   words 4 + 2s   texture stage s (s = 0 to 3), colour: D3DTSS_COLOROP, COLORARG1, COLORARG2,
//                  COLORARG0, RESULTARG, and the type of the texture the stage samples.
//   words 5 + 2s   texture stage s, alpha: D3DTSS_ALPHAOP, ALPHAARG1, ALPHAARG2, ALPHAARG0, then its
//                  coordinates: D3DTSS_TEXCOORDINDEX (set and generation) and
//                  D3DTSS_TEXTURETRANSFORMFLAGS (count and projection).
//
// All zero is a valid key: no lighting, no fog, no alpha test, stage 0 disabled, so the pixel is the
// vertex's diffuse colour.
//
// The numbers live in memory:
//   - a fixed vertex half reads a Dx9FixedVertex block at Dx9Push::vertexRegisters;
//   - a fixed pixel half reads a Dx9FixedPixel block at Dx9Push::pixelRegisters.
// A translated half keeps reading its register file at the same address: the address belongs to
// whichever half runs.
//
// Limits of the format: four texture stages; no field for table (per pixel) fog, vertex blending,
// pre-transformed positions or flat shading (colours are interpolated). Values the halves do not draw
// are refused by CheckDx9Fixed (Dx9Fixed.hpp) rather than drawn wrong: bump mapping
// (D3DTOP_BUMPENVMAP, BUMPENVMAPLUMINANCE), D3DTOP_PREMODULATE, D3DTSS_TCI_SPHEREMAP.

#ifndef RENDER_LEGACY_DX9FIXED_H
#define RENDER_LEGACY_DX9FIXED_H

#include "wxl/vulkan/render/legacy/Dx9Interface.h"

#define RENDER_DX9_FIXED_WORDS 12
#define RENDER_DX9_FIXED_STAGES 4
#define RENDER_DX9_FIXED_LIGHTS 4
#define RENDER_DX9_FIXED_CLIP_PLANES 6
#define RENDER_DX9_FIXED_TEXCOORD_SETS 8

// A pipeline made for one key carries it as specialization constants: constant 0 is 1 (the halves
// then read the constants, not the push constants), constants 1 to 12 are the twelve words.
#define RENDER_DX9_FIXED_SPEC_SPECIALIZED 0
#define RENDER_DX9_FIXED_SPEC_WORD0 1
#define RENDER_DX9_FIXED_SPEC_COUNT 13

#define RENDER_DX9_FIXED_WORD_PIXEL 0
#define RENDER_DX9_FIXED_WORD_VERTEX 1
#define RENDER_DX9_FIXED_WORD_INPUT 2
#define RENDER_DX9_FIXED_WORD_STAGE0 4 // stage s: colour at 4 + 2s, alpha at 5 + 2s

// --- Word 0, the pixel word -------------------------------------------------------------------------
// D3DRS_ALPHATESTENABLE, D3DRS_ALPHAFUNC (D3DCMPFUNC minus 1: 0 NEVER ... 7 ALWAYS), D3DRS_ALPHAREF.
#define RENDER_DX9_FIXED_ALPHA_TEST 0x1u
#define RENDER_DX9_FIXED_ALPHA_FUNC_SHIFT 1 // 3 bits
#define RENDER_DX9_FIXED_ALPHA_REF_SHIFT 4  // 8 bits, 0-255
// D3DRS_FOGENABLE: the pixel colour is blended towards the fog colour by the FOG varying's x.
#define RENDER_DX9_FIXED_FOG 0x1000u
// D3DRS_SPECULARENABLE, the pixel's part: COLOR1's rgb is added after the last stage.
#define RENDER_DX9_FIXED_SPECULAR_ADD 0x2000u
// D3DRS_POINTSPRITEENABLE: every stage samples at the point's own coordinate.
#define RENDER_DX9_FIXED_POINT_SPRITE 0x4000u

// --- Word 1, the vertex word ------------------------------------------------------------------------
#define RENDER_DX9_FIXED_LIGHTING 0x1u         // D3DRS_LIGHTING
#define RENDER_DX9_FIXED_SPECULAR 0x2u         // D3DRS_SPECULARENABLE, the vertex's part: specular lighting
#define RENDER_DX9_FIXED_LOCAL_VIEWER 0x4u     // D3DRS_LOCALVIEWER
#define RENDER_DX9_FIXED_NORMALIZE 0x8u        // D3DRS_NORMALIZENORMALS
// D3DRS_DIFFUSEMATERIALSOURCE, AMBIENT..., SPECULAR..., EMISSIVE...: D3DMATERIALCOLORSOURCE
// (0 the material, 1 the vertex's COLOR0, 2 its COLOR1), 2 bits each.
#define RENDER_DX9_FIXED_DIFFUSE_SOURCE_SHIFT 4
#define RENDER_DX9_FIXED_AMBIENT_SOURCE_SHIFT 6
#define RENDER_DX9_FIXED_SPECULAR_SOURCE_SHIFT 8
#define RENDER_DX9_FIXED_EMISSIVE_SOURCE_SHIFT 10
// D3DRS_FOGVERTEXMODE: D3DFOGMODE (0 none, 1 exp, 2 exp2, 3 linear), 2 bits; D3DRS_RANGEFOGENABLE.
#define RENDER_DX9_FIXED_FOG_MODE_SHIFT 12
#define RENDER_DX9_FIXED_RANGE_FOG 0x4000u
// D3DRS_CLIPPLANEENABLE, 6 bits. The planes are in world space for the fixed vertex half.
#define RENDER_DX9_FIXED_CLIP_SHIFT 15
// What the vertex format has: a normal, COLOR0 (diffuse), COLOR1 (specular).
#define RENDER_DX9_FIXED_HAS_NORMAL 0x200000u
#define RENDER_DX9_FIXED_HAS_COLOR0 0x400000u
#define RENDER_DX9_FIXED_HAS_COLOR1 0x800000u
// Light i: D3DLIGHTTYPE (0 off, 1 point, 2 spot, 3 directional) at bits 24 + 2i.
#define RENDER_DX9_FIXED_LIGHT_SHIFT 24

#define RENDER_DX9_FIXED_SOURCE_MATERIAL 0u
#define RENDER_DX9_FIXED_SOURCE_COLOR0 1u
#define RENDER_DX9_FIXED_SOURCE_COLOR1 2u

#define RENDER_DX9_FIXED_LIGHT_OFF 0u
#define RENDER_DX9_FIXED_LIGHT_POINT 1u
#define RENDER_DX9_FIXED_LIGHT_SPOT 2u
#define RENDER_DX9_FIXED_LIGHT_DIRECTIONAL 3u

// --- Word 2, the input word -------------------------------------------------------------------------
// Bit t: the vertex format has texture coordinate set t. Bits 8 + 2t: its component count minus 1.
#define RENDER_DX9_FIXED_TEXCOORD_COUNT_SHIFT 8
// D3DRS_POINTSCALEENABLE.
#define RENDER_DX9_FIXED_POINT_SCALE 0x1000000u

// --- Words 4 + 2s and 5 + 2s, the texture stages ----------------------------------------------------
// Both words start with an operation and its three arguments, 5 bits each:
//   bits 0-4    the operation, D3DTEXTUREOP (0 is read as D3DTOP_DISABLE)
//   bits 5-9    argument 1, bits 10-14 argument 2, bits 15-19 argument 0
// An argument is D3DTA_* packed in 5 bits: bits 0-2 the source (D3DTA_DIFFUSE 0, CURRENT 1,
// TEXTURE 2, TFACTOR 3, SPECULAR 4, TEMP 5, CONSTANT 6), bit 3 D3DTA_COMPLEMENT, bit 4
// D3DTA_ALPHAREPLICATE.
#define RENDER_DX9_FIXED_OP_MASK 0x1Fu
#define RENDER_DX9_FIXED_ARG1_SHIFT 5
#define RENDER_DX9_FIXED_ARG2_SHIFT 10
#define RENDER_DX9_FIXED_ARG0_SHIFT 15
#define RENDER_DX9_FIXED_ARG_MASK 0x1Fu
// Colour word: D3DTSS_RESULTARG is D3DTA_TEMP; the type of the stage's texture (0 2D, 1 cube, 2 3D).
#define RENDER_DX9_FIXED_RESULT_TEMP 0x100000u
#define RENDER_DX9_FIXED_TEXTURE_TYPE_SHIFT 21
// Alpha word: D3DTSS_TEXCOORDINDEX's set (3 bits) and generation (D3DTSS_TCI_* >> 16, 3 bits:
// 0 pass-through, 1 camera-space normal, 2 camera-space position, 3 camera-space reflection vector);
// D3DTSS_TEXTURETRANSFORMFLAGS's count (0 disabled, 1 to 4) and D3DTTFF_PROJECTED.
#define RENDER_DX9_FIXED_TEXCOORD_SET_SHIFT 20
#define RENDER_DX9_FIXED_TEXCOORD_GEN_SHIFT 23
#define RENDER_DX9_FIXED_TRANSFORM_COUNT_SHIFT 26
#define RENDER_DX9_FIXED_PROJECTED 0x20000000u

#define RENDER_DX9_FIXED_TEXTURE_2D 0u
#define RENDER_DX9_FIXED_TEXTURE_CUBE 1u
#define RENDER_DX9_FIXED_TEXTURE_3D 2u

#define RENDER_DX9_FIXED_GEN_PASSTHRU 0u
#define RENDER_DX9_FIXED_GEN_NORMAL 1u
#define RENDER_DX9_FIXED_GEN_POSITION 2u
#define RENDER_DX9_FIXED_GEN_REFLECTION 3u
#define RENDER_DX9_FIXED_GEN_SPHEREMAP 4u // described by Direct3D 9, refused by the format

// D3DTEXTUREOP values.
#define RENDER_DX9_TOP_DISABLE 1u
#define RENDER_DX9_TOP_SELECTARG1 2u
#define RENDER_DX9_TOP_SELECTARG2 3u
#define RENDER_DX9_TOP_MODULATE 4u
#define RENDER_DX9_TOP_MODULATE2X 5u
#define RENDER_DX9_TOP_MODULATE4X 6u
#define RENDER_DX9_TOP_ADD 7u
#define RENDER_DX9_TOP_ADDSIGNED 8u
#define RENDER_DX9_TOP_ADDSIGNED2X 9u
#define RENDER_DX9_TOP_SUBTRACT 10u
#define RENDER_DX9_TOP_ADDSMOOTH 11u
#define RENDER_DX9_TOP_BLENDDIFFUSEALPHA 12u
#define RENDER_DX9_TOP_BLENDTEXTUREALPHA 13u
#define RENDER_DX9_TOP_BLENDFACTORALPHA 14u
#define RENDER_DX9_TOP_BLENDTEXTUREALPHAPM 15u
#define RENDER_DX9_TOP_BLENDCURRENTALPHA 16u
#define RENDER_DX9_TOP_PREMODULATE 17u
#define RENDER_DX9_TOP_MODULATEALPHA_ADDCOLOR 18u
#define RENDER_DX9_TOP_MODULATECOLOR_ADDALPHA 19u
#define RENDER_DX9_TOP_MODULATEINVALPHA_ADDCOLOR 20u
#define RENDER_DX9_TOP_MODULATEINVCOLOR_ADDALPHA 21u
#define RENDER_DX9_TOP_BUMPENVMAP 22u
#define RENDER_DX9_TOP_BUMPENVMAPLUMINANCE 23u
#define RENDER_DX9_TOP_DOTPRODUCT3 24u
#define RENDER_DX9_TOP_MULTIPLYADD 25u
#define RENDER_DX9_TOP_LERP 26u

// D3DTA_* sources, and the two modifiers as packed in a stage word.
#define RENDER_DX9_TA_DIFFUSE 0u
#define RENDER_DX9_TA_CURRENT 1u
#define RENDER_DX9_TA_TEXTURE 2u
#define RENDER_DX9_TA_TFACTOR 3u
#define RENDER_DX9_TA_SPECULAR 4u
#define RENDER_DX9_TA_TEMP 5u
#define RENDER_DX9_TA_CONSTANT 6u
#define RENDER_DX9_TA_COMPLEMENT 0x8u
#define RENDER_DX9_TA_ALPHAREPLICATE 0x10u

// --- Dx9FixedVertex, byte offsets ---------------------------------------------------------------------
// Matrices are 16 floats, row-major, multiplied with a row vector on their left, as Direct3D 9's
// D3DMATRIX: p' = p * M, the translation in the last row. The lights, the clip planes and the vertex
// are in world space; lighting is done in camera (view) space.
#define RENDER_DX9_FV_WORLD 0                 // D3DTS_WORLD
#define RENDER_DX9_FV_VIEW 64                 // D3DTS_VIEW
#define RENDER_DX9_FV_PROJECTION 128          // D3DTS_PROJECTION
#define RENDER_DX9_FV_TEXTURE 192             // D3DTS_TEXTURE0 to 3, 64 bytes each
#define RENDER_DX9_FV_DIFFUSE 448             // D3DMATERIAL9, rgba each
#define RENDER_DX9_FV_AMBIENT 464
#define RENDER_DX9_FV_SPECULAR 480
#define RENDER_DX9_FV_EMISSIVE 496
#define RENDER_DX9_FV_POWER 512               // x: D3DMATERIAL9::Power
#define RENDER_DX9_FV_GLOBAL_AMBIENT 528      // D3DRS_AMBIENT, rgba
#define RENDER_DX9_FV_FOG 544                 // D3DRS_FOGSTART, FOGEND, FOGDENSITY, 0
#define RENDER_DX9_FV_POINT 560               // D3DRS_POINTSIZE, POINTSIZE_MIN, POINTSIZE_MAX, viewport height in pixels
#define RENDER_DX9_FV_POINT_SCALE 576         // D3DRS_POINTSCALE_A, B, C, 0
#define RENDER_DX9_FV_CLIP_PLANES 592         // 6 planes (a, b, c, d): a*x + b*y + c*z + d >= 0 is kept
#define RENDER_DX9_FV_LIGHTS 688              // 4 lights, RENDER_DX9_FV_LIGHT_BYTES each
#define RENDER_DX9_FV_BYTES 1136

// One light, D3DLIGHT9 field by field; offsets within it.
#define RENDER_DX9_FL_DIFFUSE 0
#define RENDER_DX9_FL_SPECULAR 16
#define RENDER_DX9_FL_AMBIENT 32
#define RENDER_DX9_FL_POSITION 48             // xyz
#define RENDER_DX9_FL_DIRECTION 64            // xyz, where the light shines to
#define RENDER_DX9_FL_ATTENUATION 80          // Attenuation0, 1, 2, Range
#define RENDER_DX9_FL_SPOT 96                 // Falloff, cos(Theta / 2), cos(Phi / 2), 0
#define RENDER_DX9_FV_LIGHT_BYTES 112

// --- Dx9FixedPixel, byte offsets ----------------------------------------------------------------------
#define RENDER_DX9_FP_TFACTOR 0               // D3DRS_TEXTUREFACTOR, rgba
#define RENDER_DX9_FP_FOG_COLOR 16            // D3DRS_FOGCOLOR, rgba
#define RENDER_DX9_FP_CONSTANT 32             // D3DTSS_CONSTANT of stages 0 to 3, rgba each
#define RENDER_DX9_FP_BYTES 96

#ifdef __cplusplus

#include <cstddef>

RENDER_SHADER_BEGIN

struct Dx9FixedMatrix {
    float m[16];
};

struct Dx9FixedLight {
    float4 diffuse;
    float4 specular;
    float4 ambient;
    float4 position;
    float4 direction;
    float4 attenuation;
    float4 spot;
};

struct Dx9FixedVertex {
    Dx9FixedMatrix world;
    Dx9FixedMatrix view;
    Dx9FixedMatrix projection;
    Dx9FixedMatrix texture[RENDER_DX9_FIXED_STAGES];
    float4 diffuse;
    float4 ambient;
    float4 specular;
    float4 emissive;
    float4 power;
    float4 globalAmbient;
    float4 fog;
    float4 point;
    float4 pointScale;
    float4 clipPlanes[RENDER_DX9_FIXED_CLIP_PLANES];
    Dx9FixedLight lights[RENDER_DX9_FIXED_LIGHTS];
};

struct Dx9FixedPixel {
    float4 textureFactor;
    float4 fogColor;
    float4 constants[RENDER_DX9_FIXED_STAGES];
};

static_assert(sizeof(Dx9FixedLight) == RENDER_DX9_FV_LIGHT_BYTES);
static_assert(offsetof(Dx9FixedLight, spot) == RENDER_DX9_FL_SPOT);
static_assert(offsetof(Dx9FixedLight, attenuation) == RENDER_DX9_FL_ATTENUATION);
static_assert(offsetof(Dx9FixedLight, direction) == RENDER_DX9_FL_DIRECTION);
static_assert(offsetof(Dx9FixedVertex, view) == RENDER_DX9_FV_VIEW);
static_assert(offsetof(Dx9FixedVertex, projection) == RENDER_DX9_FV_PROJECTION);
static_assert(offsetof(Dx9FixedVertex, texture) == RENDER_DX9_FV_TEXTURE);
static_assert(offsetof(Dx9FixedVertex, diffuse) == RENDER_DX9_FV_DIFFUSE);
static_assert(offsetof(Dx9FixedVertex, emissive) == RENDER_DX9_FV_EMISSIVE);
static_assert(offsetof(Dx9FixedVertex, power) == RENDER_DX9_FV_POWER);
static_assert(offsetof(Dx9FixedVertex, globalAmbient) == RENDER_DX9_FV_GLOBAL_AMBIENT);
static_assert(offsetof(Dx9FixedVertex, fog) == RENDER_DX9_FV_FOG);
static_assert(offsetof(Dx9FixedVertex, point) == RENDER_DX9_FV_POINT);
static_assert(offsetof(Dx9FixedVertex, pointScale) == RENDER_DX9_FV_POINT_SCALE);
static_assert(offsetof(Dx9FixedVertex, clipPlanes) == RENDER_DX9_FV_CLIP_PLANES);
static_assert(offsetof(Dx9FixedVertex, lights) == RENDER_DX9_FV_LIGHTS);
static_assert(sizeof(Dx9FixedVertex) == RENDER_DX9_FV_BYTES);
static_assert(offsetof(Dx9FixedPixel, fogColor) == RENDER_DX9_FP_FOG_COLOR);
static_assert(offsetof(Dx9FixedPixel, constants) == RENDER_DX9_FP_CONSTANT);
static_assert(sizeof(Dx9FixedPixel) == RENDER_DX9_FP_BYTES);

// The push constants as both halves read them: the key sits where Dx9Interface.h reserved it.
static_assert(offsetof(Dx9Push, fixedState) == 80);
static_assert(sizeof(Dx9Push::fixedState) == RENDER_DX9_FIXED_WORDS * 4);
static_assert(sizeof(Dx9Push) == 128);

RENDER_SHADER_END

#endif

#endif
