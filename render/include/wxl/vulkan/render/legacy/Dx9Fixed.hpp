// The fixed pipeline of Direct3D 9 on the C++ side: a description in Direct3D 9's own terms, encoded
// into the twelve words of the state key (Dx9Fixed.h), a check of what the format can describe, and the
// two programs of Dx9Fixed.hlsl compiled to SPIR-V when Render was built.
//
// A draw that uses the fixed vertex half binds kDx9FixedVertexEntry of Dx9FixedVertexProgram() and
// points Dx9Push::vertexRegisters at a Dx9FixedVertex (16-byte aligned); one that uses the fixed pixel
// half binds kDx9FixedPixelEntry of Dx9FixedPixelProgram() and points Dx9Push::pixelRegisters at a
// Dx9FixedPixel. Either half pairs with a translated program of the other kind. The fixed vertex half
// writes clip distances: the device needs shaderClipDistance.
//
// Prepare once, draw often: a key seen for the first time draws with the general pipeline (made once,
// it reads the key from the push constants) while the pipeline specialized for that key is made; later
// draws of the key use the specialized one (Dx9FixedSpecialization).

#ifndef RENDER_LEGACY_DX9FIXED_HPP
#define RENDER_LEGACY_DX9FIXED_HPP

#include <cstdint>
#include <span>
#include <string>
#include "wxl/vulkan/render/legacy/Dx9Fixed.h"

namespace wxl::vulkan::render::legacy {

    // D3DTA_* as Direct3D 9 numbers them (source in the low 4 bits, then the two modifiers).
    constexpr uint32_t kD3dTaDiffuse = 0, kD3dTaCurrent = 1, kD3dTaTexture = 2, kD3dTaTFactor = 3, kD3dTaSpecular = 4, kD3dTaTemp = 5,
                       kD3dTaConstant = 6, kD3dTaComplement = 0x10, kD3dTaAlphaReplicate = 0x20;

    // D3DCMPFUNC.
    constexpr uint32_t kD3dCmpNever = 1, kD3dCmpLess = 2, kD3dCmpEqual = 3, kD3dCmpLessEqual = 4, kD3dCmpGreater = 5, kD3dCmpNotEqual = 6,
                       kD3dCmpGreaterEqual = 7, kD3dCmpAlways = 8;

    // D3DFOGMODE.
    constexpr uint32_t kD3dFogNone = 0, kD3dFogExp = 1, kD3dFogExp2 = 2, kD3dFogLinear = 3;

    /// One texture stage, as its D3DTSS_* states. The defaults are Direct3D 9's for stage 1 and above
    /// (disabled); stage 0's colour operation defaults to D3DTOP_MODULATE in Direct3D 9, set it.
    struct Dx9FixedStage {
        uint32_t colorOp = RENDER_DX9_TOP_DISABLE;
        uint32_t colorArg1 = kD3dTaTexture;
        uint32_t colorArg2 = kD3dTaCurrent;
        uint32_t colorArg0 = kD3dTaCurrent;
        uint32_t alphaOp = RENDER_DX9_TOP_DISABLE;
        uint32_t alphaArg1 = kD3dTaTexture;
        uint32_t alphaArg2 = kD3dTaCurrent;
        uint32_t alphaArg0 = kD3dTaCurrent;
        bool resultTemp = false;                          ///< D3DTSS_RESULTARG is D3DTA_TEMP
        uint32_t textureType = RENDER_DX9_FIXED_TEXTURE_2D;
        uint32_t texcoordSet = 0;                         ///< D3DTSS_TEXCOORDINDEX, low bits
        uint32_t generation = RENDER_DX9_FIXED_GEN_PASSTHRU; ///< D3DTSS_TEXCOORDINDEX >> 16
        uint32_t transformCount = 0;                      ///< D3DTTFF_COUNT1-4, 0 for D3DTTFF_DISABLE
        bool projected = false;                           ///< D3DTTFF_PROJECTED
    };

    /// The fixed states of one draw, in Direct3D 9's terms.
    struct Dx9FixedDesc {
        // The pixel word.
        bool alphaTest = false;
        uint32_t alphaFunc = kD3dCmpAlways;
        uint32_t alphaRef = 0;
        bool fog = false;
        bool specularAdd = false; ///< the pixel's part of D3DRS_SPECULARENABLE
        bool pointSprite = false;

        // The vertex word.
        bool lighting = false;
        bool specular = false; ///< the vertex's part of D3DRS_SPECULARENABLE
        bool localViewer = true;
        bool normalizeNormals = false;
        uint32_t diffuseSource = RENDER_DX9_FIXED_SOURCE_COLOR0;
        uint32_t ambientSource = RENDER_DX9_FIXED_SOURCE_MATERIAL;
        uint32_t specularSource = RENDER_DX9_FIXED_SOURCE_COLOR1;
        uint32_t emissiveSource = RENDER_DX9_FIXED_SOURCE_MATERIAL;
        uint32_t fogVertexMode = kD3dFogNone;
        bool rangeFog = false;
        uint32_t clipPlanes = 0; ///< D3DRS_CLIPPLANEENABLE
        bool hasNormal = false;
        bool hasColor0 = false;
        bool hasColor1 = false;
        uint32_t lights[RENDER_DX9_FIXED_LIGHTS] = {}; ///< D3DLIGHTTYPE, 0 when the light is off

        // The input word.
        uint32_t texcoordSets = 0; ///< a bit per set the vertex format has
        uint32_t texcoordComponents[RENDER_DX9_FIXED_TEXCOORD_SETS] = { 2, 2, 2, 2, 2, 2, 2, 2 };
        bool pointScale = false;

        Dx9FixedStage stages[RENDER_DX9_FIXED_STAGES];
    };

    /// Packs a D3DTA_* value into the 5 bits of a stage word.
    uint32_t PackDx9Argument(uint32_t d3dta);

    /// The twelve words of @p desc. Fields out of range are cut to their width: CheckDx9Fixed says why
    /// a key cannot be drawn.
    void EncodeDx9Fixed(const Dx9FixedDesc& desc, uint32_t words[RENDER_DX9_FIXED_WORDS]);

    /// False, with the reason in @p why, for a key the fixed programs do not describe (Dx9Fixed.h).
    bool CheckDx9Fixed(const uint32_t words[RENDER_DX9_FIXED_WORDS], std::string* why);

    /// The specialization constants that make a pipeline for @p words alone (Dx9Fixed.h): the
    /// halves then fold every branch on the key. A pipeline made without them serves every key.
    void Dx9FixedSpecialization(const uint32_t words[RENDER_DX9_FIXED_WORDS], uint32_t constants[RENDER_DX9_FIXED_SPEC_COUNT]);

    constexpr const char* kDx9FixedVertexEntry = "FixedVs";
    constexpr const char* kDx9FixedPixelEntry = "FixedPs";

    /// The SPIR-V of the fixed halves (Vulkan 1.3), compiled from Dx9Fixed.hlsl by DXC.
    std::span<const uint32_t> Dx9FixedVertexProgram();
    std::span<const uint32_t> Dx9FixedPixelProgram();

} // namespace wxl::vulkan::render::legacy

#endif
