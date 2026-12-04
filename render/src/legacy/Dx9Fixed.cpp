#include "wxl/vulkan/render/legacy/Dx9Fixed.hpp"

#include <utility>

#include "kDx9FixedPs.hpp"
#include "kDx9FixedVs.hpp"

namespace wxl::vulkan::render::legacy {

    namespace {
        // --- Encoding: one function per word of the key ----------------------------------------------

        uint32_t Flag(bool on, uint32_t flag) {
            return on ? flag : 0;
        }

        uint32_t Operation(uint32_t op, uint32_t arg1, uint32_t arg2, uint32_t arg0) {
            return (op & RENDER_DX9_FIXED_OP_MASK) | (PackDx9Argument(arg1) << RENDER_DX9_FIXED_ARG1_SHIFT) | (PackDx9Argument(arg2) << RENDER_DX9_FIXED_ARG2_SHIFT) |
                   (PackDx9Argument(arg0) << RENDER_DX9_FIXED_ARG0_SHIFT);
        }

        uint32_t PixelWord(const Dx9FixedDesc& desc) {
            uint32_t word = Flag(desc.fog, RENDER_DX9_FIXED_FOG) | Flag(desc.specularAdd, RENDER_DX9_FIXED_SPECULAR_ADD) | Flag(desc.pointSprite, RENDER_DX9_FIXED_POINT_SPRITE);

            if (desc.alphaTest) {
                // An unknown D3DCMPFUNC reads as D3DCMP_ALWAYS, which keeps every pixel.
                const uint32_t func = desc.alphaFunc >= kD3dCmpNever && desc.alphaFunc <= kD3dCmpAlways ? desc.alphaFunc - 1 : kD3dCmpAlways - 1;
                word |= RENDER_DX9_FIXED_ALPHA_TEST | (func << RENDER_DX9_FIXED_ALPHA_FUNC_SHIFT) | ((desc.alphaRef & 0xFF) << RENDER_DX9_FIXED_ALPHA_REF_SHIFT);
            }

            return word;
        }

        uint32_t VertexWord(const Dx9FixedDesc& desc) {
            uint32_t word = Flag(desc.lighting, RENDER_DX9_FIXED_LIGHTING) | Flag(desc.specular, RENDER_DX9_FIXED_SPECULAR) |
                            Flag(desc.localViewer, RENDER_DX9_FIXED_LOCAL_VIEWER) | Flag(desc.normalizeNormals, RENDER_DX9_FIXED_NORMALIZE) |
                            Flag(desc.rangeFog, RENDER_DX9_FIXED_RANGE_FOG) | Flag(desc.hasNormal, RENDER_DX9_FIXED_HAS_NORMAL) |
                            Flag(desc.hasColor0, RENDER_DX9_FIXED_HAS_COLOR0) | Flag(desc.hasColor1, RENDER_DX9_FIXED_HAS_COLOR1);
            word |= (desc.diffuseSource & 3) << RENDER_DX9_FIXED_DIFFUSE_SOURCE_SHIFT;
            word |= (desc.ambientSource & 3) << RENDER_DX9_FIXED_AMBIENT_SOURCE_SHIFT;
            word |= (desc.specularSource & 3) << RENDER_DX9_FIXED_SPECULAR_SOURCE_SHIFT;
            word |= (desc.emissiveSource & 3) << RENDER_DX9_FIXED_EMISSIVE_SOURCE_SHIFT;
            word |= (desc.fogVertexMode & 3) << RENDER_DX9_FIXED_FOG_MODE_SHIFT;
            word |= (desc.clipPlanes & 0x3F) << RENDER_DX9_FIXED_CLIP_SHIFT;

            for (uint32_t i = 0; i < RENDER_DX9_FIXED_LIGHTS; i++) {
                word |= (desc.lights[i] & 3) << (RENDER_DX9_FIXED_LIGHT_SHIFT + 2 * i);
            }

            return word;
        }

        uint32_t InputWord(const Dx9FixedDesc& desc) {
            uint32_t word = (desc.texcoordSets & 0xFF) | Flag(desc.pointScale, RENDER_DX9_FIXED_POINT_SCALE);

            for (uint32_t t = 0; t < RENDER_DX9_FIXED_TEXCOORD_SETS; t++) {
                const uint32_t components = desc.texcoordComponents[t] >= 1 && desc.texcoordComponents[t] <= 4 ? desc.texcoordComponents[t] : 4;
                word |= (components - 1) << (RENDER_DX9_FIXED_TEXCOORD_COUNT_SHIFT + 2 * t);
            }

            return word;
        }

        uint32_t StageColorWord(const Dx9FixedStage& stage) {
            return Operation(stage.colorOp, stage.colorArg1, stage.colorArg2, stage.colorArg0) | Flag(stage.resultTemp, RENDER_DX9_FIXED_RESULT_TEMP) |
                   ((stage.textureType & 3) << RENDER_DX9_FIXED_TEXTURE_TYPE_SHIFT);
        }

        uint32_t StageAlphaWord(const Dx9FixedStage& stage) {
            return Operation(stage.alphaOp, stage.alphaArg1, stage.alphaArg2, stage.alphaArg0) | ((stage.texcoordSet & 7) << RENDER_DX9_FIXED_TEXCOORD_SET_SHIFT) |
                   ((stage.generation & 7) << RENDER_DX9_FIXED_TEXCOORD_GEN_SHIFT) | ((stage.transformCount & 7) << RENDER_DX9_FIXED_TRANSFORM_COUNT_SHIFT) |
                   Flag(stage.projected, RENDER_DX9_FIXED_PROJECTED);
        }

        // --- Checking: what each word may hold ------------------------------------------------------

        bool Refuse(std::string* why, std::string reason) {
            if (why) {
                *why = std::move(reason);
            }

            return false;
        }

        std::string Where(uint32_t stage, const char* what) {
            return "stage " + std::to_string(stage) + " " + what;
        }

        bool CheckOperation(uint32_t word, uint32_t stage, const char* which, std::string* why) {
            const uint32_t op = word & RENDER_DX9_FIXED_OP_MASK;

            if (op == RENDER_DX9_TOP_PREMODULATE || op == RENDER_DX9_TOP_BUMPENVMAP || op == RENDER_DX9_TOP_BUMPENVMAPLUMINANCE) {
                return Refuse(why, Where(stage, which) + ": operation " + std::to_string(op) + " (premodulate or bump mapping) is not described");
            }

            if (op > RENDER_DX9_TOP_LERP) {
                return Refuse(why, Where(stage, which) + ": operation " + std::to_string(op) + " does not exist");
            }

            for (uint32_t shift : { RENDER_DX9_FIXED_ARG1_SHIFT, RENDER_DX9_FIXED_ARG2_SHIFT, RENDER_DX9_FIXED_ARG0_SHIFT }) {
                if (((word >> shift) & 7) == 7) {
                    return Refuse(why, Where(stage, which) + ": argument source 7 does not exist");
                }
            }

            return true;
        }

        bool CheckGlobalWords(const uint32_t words[RENDER_DX9_FIXED_WORDS], std::string* why) {
            if (words[3] != 0) {
                return Refuse(why, "word 3 is reserved and must be zero");
            }

            if (words[RENDER_DX9_FIXED_WORD_PIXEL] >> 15) {
                return Refuse(why, "the pixel word has bits above 14");
            }

            if (words[RENDER_DX9_FIXED_WORD_INPUT] >> 25) {
                return Refuse(why, "the input word has bits above 24");
            }

            for (uint32_t shift : { RENDER_DX9_FIXED_DIFFUSE_SOURCE_SHIFT, RENDER_DX9_FIXED_AMBIENT_SOURCE_SHIFT, RENDER_DX9_FIXED_SPECULAR_SOURCE_SHIFT,
                     RENDER_DX9_FIXED_EMISSIVE_SOURCE_SHIFT }) {
                if (((words[RENDER_DX9_FIXED_WORD_VERTEX] >> shift) & 3) == 3) {
                    return Refuse(why, "a material source of 3 does not exist");
                }
            }

            return true;
        }

        bool CheckStage(uint32_t color, uint32_t alpha, uint32_t s, std::string* why) {
            if (!CheckOperation(color, s, "colour", why) || !CheckOperation(alpha, s, "alpha", why)) {
                return false;
            }

            if (color >> 23) {
                return Refuse(why, Where(s, "colour") + ": bits above 22");
            }

            if (((color >> RENDER_DX9_FIXED_TEXTURE_TYPE_SHIFT) & 3) == 3) {
                return Refuse(why, Where(s, "colour") + ": texture type 3 does not exist");
            }

            const uint32_t generation = (alpha >> RENDER_DX9_FIXED_TEXCOORD_GEN_SHIFT) & 7;

            if (generation == RENDER_DX9_FIXED_GEN_SPHEREMAP) {
                return Refuse(why, Where(s, "alpha") + ": D3DTSS_TCI_SPHEREMAP is not described");
            }

            if (generation > RENDER_DX9_FIXED_GEN_SPHEREMAP) {
                return Refuse(why, Where(s, "alpha") + ": texture coordinate generation " + std::to_string(generation) + " does not exist");
            }

            if (((alpha >> RENDER_DX9_FIXED_TRANSFORM_COUNT_SHIFT) & 7) > 4) {
                return Refuse(why, Where(s, "alpha") + ": a transform count above 4");
            }

            if (alpha >> 30) {
                return Refuse(why, Where(s, "alpha") + ": bits above 29");
            }

            return true;
        }
    }

    uint32_t PackDx9Argument(uint32_t d3dta) {
        return (d3dta & 7) | Flag((d3dta & kD3dTaComplement) != 0, RENDER_DX9_TA_COMPLEMENT) | Flag((d3dta & kD3dTaAlphaReplicate) != 0, RENDER_DX9_TA_ALPHAREPLICATE);
    }

    void EncodeDx9Fixed(const Dx9FixedDesc& desc, uint32_t words[RENDER_DX9_FIXED_WORDS]) {
        words[RENDER_DX9_FIXED_WORD_PIXEL] = PixelWord(desc);
        words[RENDER_DX9_FIXED_WORD_VERTEX] = VertexWord(desc);
        words[RENDER_DX9_FIXED_WORD_INPUT] = InputWord(desc);
        words[3] = 0;

        for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
            words[RENDER_DX9_FIXED_WORD_STAGE0 + 2 * s] = StageColorWord(desc.stages[s]);
            words[RENDER_DX9_FIXED_WORD_STAGE0 + 2 * s + 1] = StageAlphaWord(desc.stages[s]);
        }
    }

    bool CheckDx9Fixed(const uint32_t words[RENDER_DX9_FIXED_WORDS], std::string* why) {
        if (!CheckGlobalWords(words, why)) {
            return false;
        }

        // The halves stop at the first disabled colour operation: what follows it is never read.
        for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
            const uint32_t color = words[RENDER_DX9_FIXED_WORD_STAGE0 + 2 * s];

            if ((color & RENDER_DX9_FIXED_OP_MASK) <= RENDER_DX9_TOP_DISABLE) {
                break;
            }

            if (!CheckStage(color, words[RENDER_DX9_FIXED_WORD_STAGE0 + 2 * s + 1], s, why)) {
                return false;
            }
        }

        return true;
    }

    void Dx9FixedSpecialization(const uint32_t words[RENDER_DX9_FIXED_WORDS], uint32_t constants[RENDER_DX9_FIXED_SPEC_COUNT]) {
        constants[RENDER_DX9_FIXED_SPEC_SPECIALIZED] = 1;

        for (uint32_t i = 0; i < RENDER_DX9_FIXED_WORDS; i++) {
            constants[RENDER_DX9_FIXED_SPEC_WORD0 + i] = words[i];
        }
    }

    std::span<const uint32_t> Dx9FixedVertexProgram() {
        return kDx9FixedVs;
    }

    std::span<const uint32_t> Dx9FixedPixelProgram() {
        return kDx9FixedPs;
    }

} // namespace wxl::vulkan::render::legacy
