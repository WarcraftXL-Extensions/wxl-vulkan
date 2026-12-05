// SPDX-License-Identifier: GPL-3.0-or-later
// The pixel half of the Direct3D 9 fixed pipeline (FixedPs, Dx9Fixed.hlsl): the texture stages, specular add,
// fog and alpha test.

// --- The pixel half ------------------------------------------------------------------------------------

// The point's own coordinate (Vulkan's PointCoord, (0, 0) at the top left as Direct3D 9's sprites):
// DXC names no attribute for it, so it is declared through SPIR-V's own numbers.
[[vk::ext_builtin_input(16 /* PointCoord */)]] static const float2 g_pointCoord;

struct FixedPsInput {
    [[vk::location(RENDER_DX9_VARYING_COLOR0)]] float4 color0 : COLOR0;
    [[vk::location(RENDER_DX9_VARYING_COLOR0 + 1)]] float4 color1 : COLOR1;
    [[vk::location(RENDER_DX9_VARYING_TEXCOORD0)]] float4 texcoord[RENDER_DX9_FIXED_STAGES] : TEXCOORD0;
    [[vk::location(RENDER_DX9_VARYING_FOG)]] float4 fog : FOG;
};

// What an argument can name, for one stage.
struct StageInputs {
    float4 diffuse;
    float4 specular;
    float4 current;
    float4 temp;
    float4 sampled;
    float4 factor;
    float4 constant;
};

// Whether an operation word reads @p source through one of the arguments its operation uses. A stage
// samples its texture, and reads the pixel block, only when it must: an unread stage may name no texture.
bool OperationReads(uint word, uint source) {
    const uint op = word & RENDER_DX9_FIXED_OP_MASK;

    if (op <= RENDER_DX9_TOP_DISABLE) {
        return false;
    }

    const bool arg1 = Field(word, RENDER_DX9_FIXED_ARG1_SHIFT, 7) == source;
    const bool arg2 = op != RENDER_DX9_TOP_SELECTARG1 && Field(word, RENDER_DX9_FIXED_ARG2_SHIFT, 7) == source;
    const bool arg0 = (op == RENDER_DX9_TOP_MULTIPLYADD || op == RENDER_DX9_TOP_LERP) && Field(word, RENDER_DX9_FIXED_ARG0_SHIFT, 7) == source;
    return arg1 || arg2 || arg0;
}

bool StageReadsTexture(uint word) {
    const uint op = word & RENDER_DX9_FIXED_OP_MASK;
    return OperationReads(word, RENDER_DX9_TA_TEXTURE) || op == RENDER_DX9_TOP_BLENDTEXTUREALPHA || op == RENDER_DX9_TOP_BLENDTEXTUREALPHAPM;
}

bool StageReadsFactor(uint word) {
    return OperationReads(word, RENDER_DX9_TA_TFACTOR) || (word & RENDER_DX9_FIXED_OP_MASK) == RENDER_DX9_TOP_BLENDFACTORALPHA;
}

float4 SampleStage(uint s, float4 coordinate, uint colorWord, uint alphaWord) {
    const uint count = Field(alphaWord, RENDER_DX9_FIXED_TRANSFORM_COUNT_SHIFT, 7);

    // D3DTTFF_PROJECTED divides by the last of the count components.
    if (Has(alphaWord, RENDER_DX9_FIXED_PROJECTED) && count >= 2) {
        coordinate /= count == 2 ? coordinate.y : count == 3 ? coordinate.z : coordinate.w;
    }

    const uint slots = g_push.stages[s];
    const uint image = slots & 0xFFFF;
    const SamplerState state = g_samplers[(slots >> 16) & (RENDER_DX9_SAMPLER_COMPARE - 1)];  // the comparison flag apart
    const uint type = Field(colorWord, RENDER_DX9_FIXED_TEXTURE_TYPE_SHIFT, 3);

    if (type == RENDER_DX9_FIXED_TEXTURE_CUBE) {
        return g_imagesCube[image].Sample(state, coordinate.xyz);
    }

    if (type == RENDER_DX9_FIXED_TEXTURE_3D) {
        return g_images3d[image].Sample(state, coordinate.xyz);
    }

    return g_images2d[image].Sample(state, coordinate.xy);
}

float4 Argument(uint arg, StageInputs inputs) {
    // Indexed by the D3DTA_* source (0 diffuse to 6 constant).
    const float4 sources[7] = { inputs.diffuse, inputs.current, inputs.sampled, inputs.factor, inputs.specular, inputs.temp, inputs.constant };
    float4 value = sources[min(arg & 7, 6)];
    value = Has(arg, RENDER_DX9_TA_ALPHAREPLICATE) ? value.aaaa : value;
    return Has(arg, RENDER_DX9_TA_COMPLEMENT) ? 1.0 - value : value;
}

// One D3DTEXTUREOP on the word's three arguments. A switch, one line per operation as the description
// lists them: a table of coefficients would hide the blends by alpha and the dot product.
float4 Operate(uint word, StageInputs inputs) {
    const float4 a1 = Argument(Field(word, RENDER_DX9_FIXED_ARG1_SHIFT, RENDER_DX9_FIXED_ARG_MASK), inputs);
    const float4 a2 = Argument(Field(word, RENDER_DX9_FIXED_ARG2_SHIFT, RENDER_DX9_FIXED_ARG_MASK), inputs);
    const float4 a0 = Argument(Field(word, RENDER_DX9_FIXED_ARG0_SHIFT, RENDER_DX9_FIXED_ARG_MASK), inputs);

    switch (word & RENDER_DX9_FIXED_OP_MASK) {
        case RENDER_DX9_TOP_SELECTARG2: return a2;
        case RENDER_DX9_TOP_MODULATE: return a1 * a2;
        case RENDER_DX9_TOP_MODULATE2X: return 2.0 * a1 * a2;
        case RENDER_DX9_TOP_MODULATE4X: return 4.0 * a1 * a2;
        case RENDER_DX9_TOP_ADD: return a1 + a2;
        case RENDER_DX9_TOP_ADDSIGNED: return a1 + a2 - 0.5;
        case RENDER_DX9_TOP_ADDSIGNED2X: return 2.0 * (a1 + a2 - 0.5);
        case RENDER_DX9_TOP_SUBTRACT: return a1 - a2;
        case RENDER_DX9_TOP_ADDSMOOTH: return a1 + a2 - a1 * a2;
        case RENDER_DX9_TOP_BLENDDIFFUSEALPHA: return lerp(a2, a1, inputs.diffuse.a);
        case RENDER_DX9_TOP_BLENDTEXTUREALPHA: return lerp(a2, a1, inputs.sampled.a);
        case RENDER_DX9_TOP_BLENDFACTORALPHA: return lerp(a2, a1, inputs.factor.a);
        case RENDER_DX9_TOP_BLENDTEXTUREALPHAPM: return a1 + a2 * (1.0 - inputs.sampled.a);
        case RENDER_DX9_TOP_BLENDCURRENTALPHA: return lerp(a2, a1, inputs.current.a);
        case RENDER_DX9_TOP_MODULATEALPHA_ADDCOLOR: return a1 + a1.a * a2;
        case RENDER_DX9_TOP_MODULATECOLOR_ADDALPHA: return a1 * a2 + a1.a;
        case RENDER_DX9_TOP_MODULATEINVALPHA_ADDCOLOR: return (1.0 - a1.a) * a2 + a1;
        case RENDER_DX9_TOP_MODULATEINVCOLOR_ADDALPHA: return (1.0 - a1) * a2 + a1.a;
        case RENDER_DX9_TOP_DOTPRODUCT3: return (4.0 * dot(a1.rgb - 0.5, a2.rgb - 0.5)).xxxx;
        case RENDER_DX9_TOP_MULTIPLYADD: return a0 + a1 * a2;
        case RENDER_DX9_TOP_LERP: return lerp(a2, a1, a0);
        default: return a1; // D3DTOP_SELECTARG1
    }
}

// Stage s: fetch what its arguments read, then its colour and alpha operations, into CURRENT or TEMP.
void RunStage(uint s, FixedPsInput input, bool sprite, uint64_t block, inout StageInputs inputs) {
    const uint colorWord = StageColorWord(s);
    const uint alphaWord = StageAlphaWord(s);
    const bool alphaOn = (alphaWord & RENDER_DX9_FIXED_OP_MASK) > RENDER_DX9_TOP_DISABLE;

    if (StageReadsTexture(colorWord) || (alphaOn && StageReadsTexture(alphaWord))) {
        inputs.sampled = SampleStage(s, sprite ? float4(g_pointCoord, 0.0, 1.0) : input.texcoord[s], colorWord, alphaWord);
    }

    if (StageReadsFactor(colorWord) || (alphaOn && StageReadsFactor(alphaWord))) {
        inputs.factor = Load4(block, RENDER_DX9_FP_TFACTOR);
    }

    if (OperationReads(colorWord, RENDER_DX9_TA_CONSTANT) || (alphaOn && OperationReads(alphaWord, RENDER_DX9_TA_CONSTANT))) {
        inputs.constant = Load4(block, RENDER_DX9_FP_CONSTANT + 16 * s);
    }

    float4 result = Operate(colorWord, inputs);

    // D3DTOP_DOTPRODUCT3 writes its sum to alpha too, whatever the alpha operation.
    if ((colorWord & RENDER_DX9_FIXED_OP_MASK) != RENDER_DX9_TOP_DOTPRODUCT3) {
        result.a = alphaOn ? Operate(alphaWord, inputs).a : inputs.current.a;
    }

    // Each stage's result is clamped, as the fixed hardware's registers were.
    result = saturate(result);

    if (Has(colorWord, RENDER_DX9_FIXED_RESULT_TEMP)) {
        inputs.temp = result;
    } else {
        inputs.current = result;
    }
}

// D3DCMPFUNC minus 1 is a mask of the outcomes that pass: 1 less, 2 equal, 4 greater.
bool AlphaPasses(uint pixelWord, float alpha) {
    const uint func = Field(pixelWord, RENDER_DX9_FIXED_ALPHA_FUNC_SHIFT, 7);
    const uint reference = Field(pixelWord, RENDER_DX9_FIXED_ALPHA_REF_SHIFT, 0xFF);
    const uint value = (uint)round(saturate(alpha) * 255.0);
    const uint outcome = value < reference ? 1u : value == reference ? 2u : 4u;
    return Has(func, outcome);
}

float4 FixedPs(FixedPsInput input) : SV_Target0 {
    const uint pixelWord = KeyWord(RENDER_DX9_FIXED_WORD_PIXEL);
    const uint64_t block = g_push.pixelRegisters;

    StageInputs inputs;
    inputs.diffuse = input.color0;
    inputs.specular = input.color1;
    inputs.current = input.color0;
    inputs.temp = float4(0.0, 0.0, 0.0, 0.0);
    inputs.sampled = float4(0.0, 0.0, 0.0, 0.0);
    inputs.factor = float4(0.0, 0.0, 0.0, 0.0);
    inputs.constant = float4(0.0, 0.0, 0.0, 0.0);

    // A disabled colour operation ends the chain: the stages after it are not run.
    [unroll]
    for (uint s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
        if ((StageColorWord(s) & RENDER_DX9_FIXED_OP_MASK) <= RENDER_DX9_TOP_DISABLE) {
            break;
        }

        RunStage(s, input, Has(pixelWord, RENDER_DX9_FIXED_POINT_SPRITE), block, inputs);
    }

    float4 color = inputs.current;

    if (Has(pixelWord, RENDER_DX9_FIXED_SPECULAR_ADD)) {
        color.rgb = saturate(color.rgb + input.color1.rgb);
    }

    if (Has(pixelWord, RENDER_DX9_FIXED_FOG)) {
        color.rgb = lerp(Load4(block, RENDER_DX9_FP_FOG_COLOR).rgb, color.rgb, saturate(input.fog.x));
    }

    if (Has(pixelWord, RENDER_DX9_FIXED_ALPHA_TEST) && !AlphaPasses(pixelWord, color.a)) {
        discard;
    }

    return color;
}
