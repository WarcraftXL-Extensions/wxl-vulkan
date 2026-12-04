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

// --- The vertex half -----------------------------------------------------------------------------------

struct FixedVsInput {
    [[vk::location(RENDER_DX9_INPUT_POSITION)]] float4 position : POSITION;
    [[vk::location(RENDER_DX9_INPUT_NORMAL)]] float4 normal : NORMAL;
    [[vk::location(RENDER_DX9_INPUT_COLOR0)]] float4 color0 : COLOR0;
    [[vk::location(RENDER_DX9_INPUT_COLOR0 + 1)]] float4 color1 : COLOR1;
    [[vk::location(RENDER_DX9_INPUT_TEXCOORD0)]] float4 texcoord[RENDER_DX9_FIXED_TEXCOORD_SETS] : TEXCOORD0;
};

struct FixedVsOutput {
    float4 position : SV_Position;
    [[vk::location(RENDER_DX9_VARYING_COLOR0)]] float4 color0 : COLOR0;
    [[vk::location(RENDER_DX9_VARYING_COLOR0 + 1)]] float4 color1 : COLOR1;
    [[vk::location(RENDER_DX9_VARYING_TEXCOORD0)]] float4 texcoord[10] : TEXCOORD0;
    [[vk::location(RENDER_DX9_VARYING_FOG)]] float4 fog : FOG;
    float4 clip0 : SV_ClipDistance0;
    float2 clip1 : SV_ClipDistance1;
    [[vk::builtin("PointSize")]] float pointSize : PSIZE;
};

// Where the vertex is, in each space the later steps need.
struct VertexSpaces {
    float4 world;
    float3 camera;
    float3 normal; // camera space, made unit length only when the key asks
    float4 clip;   // Vulkan's: y turned
    float4x4 view;
};

float3 SafeNormalize(float3 v) {
    const float length2 = dot(v, v);
    return length2 > 0.0 ? v * rsqrt(length2) : v;
}

// The normal in camera space: multiplied by the inverse transpose of the world-view matrix's upper 3x3.
// For a row vector, that is the cofactor matrix divided by the determinant, which needs no inverse.
float3 CameraNormal(float3 normal, float4x4 worldView) {
    const float3 r0 = worldView[0].xyz;
    const float3 r1 = worldView[1].xyz;
    const float3 r2 = worldView[2].xyz;
    const float3x3 cofactor = float3x3(cross(r1, r2), cross(r2, r0), cross(r0, r1));
    const float determinant = dot(r0, cross(r1, r2));
    return determinant != 0.0 ? mul(normal, cofactor) / determinant : float3(0.0, 0.0, 0.0);
}

float3 EyeDirection(float3 cameraPosition, uint vertexWord) {
    return Has(vertexWord, RENDER_DX9_FIXED_LOCAL_VIEWER) ? SafeNormalize(-cameraPosition) : float3(0.0, 0.0, -1.0);
}

VertexSpaces Transform(FixedVsInput input, uint vertexWord, uint64_t block) {
    const float4x4 world = LoadMatrix(block, RENDER_DX9_FV_WORLD);
    VertexSpaces spaces;
    spaces.view = LoadMatrix(block, RENDER_DX9_FV_VIEW);
    spaces.world = mul(float4(input.position.xyz, 1.0), world);
    const float4 camera = mul(spaces.world, spaces.view);
    spaces.camera = camera.xyz;
    spaces.clip = mul(camera, LoadMatrix(block, RENDER_DX9_FV_PROJECTION));
    spaces.clip.y = -spaces.clip.y;
    spaces.normal = float3(0.0, 0.0, 0.0);

    if (Has(vertexWord, RENDER_DX9_FIXED_HAS_NORMAL)) {
        spaces.normal = CameraNormal(input.normal.xyz, mul(world, spaces.view));

        if (Has(vertexWord, RENDER_DX9_FIXED_NORMALIZE)) {
            spaces.normal = SafeNormalize(spaces.normal);
        }
    }

    return spaces;
}

// A material colour, or the vertex colour its source names when the vertex has that colour.
float4 MaterialColor(uint vertexWord, uint shift, uint offset, FixedVsInput input, uint64_t block) {
    const uint source = Field(vertexWord, shift, 3);

    if (source == RENDER_DX9_FIXED_SOURCE_COLOR0 && Has(vertexWord, RENDER_DX9_FIXED_HAS_COLOR0)) {
        return input.color0;
    }

    if (source == RENDER_DX9_FIXED_SOURCE_COLOR1 && Has(vertexWord, RENDER_DX9_FIXED_HAS_COLOR1)) {
        return input.color1;
    }

    return Load4(block, offset);
}

// What all the lights give a vertex, before the material colours multiply it.
struct LightSums {
    float3 ambient;
    float3 diffuse;
    float3 specular;
};

// The direction from the vertex to light i and the attenuation times the spot factor; false when the
// light is out of its range.
bool LightGeometry(uint type, uint light, VertexSpaces spaces, uint64_t block, out float3 toLight, out float factor) {
    const float3 direction = SafeNormalize(mul(float4(Load4(block, light + RENDER_DX9_FL_DIRECTION).xyz, 0.0), spaces.view).xyz);
    toLight = -direction;
    factor = 1.0;

    if (type == RENDER_DX9_FIXED_LIGHT_DIRECTIONAL) {
        return true;
    }

    const float4 attenuation = Load4(block, light + RENDER_DX9_FL_ATTENUATION);
    const float3 offset = mul(float4(Load4(block, light + RENDER_DX9_FL_POSITION).xyz, 1.0), spaces.view).xyz - spaces.camera;
    const float range = length(offset);

    if (range > attenuation.w) {
        return false;
    }

    toLight = range > 0.0 ? offset / range : float3(0.0, 0.0, 0.0);
    const float denominator = attenuation.x + attenuation.y * range + attenuation.z * range * range;
    factor = denominator != 0.0 ? 1.0 / denominator : 1.0;

    if (type == RENDER_DX9_FIXED_LIGHT_SPOT) {
        const float4 spot = Load4(block, light + RENDER_DX9_FL_SPOT);
        const float rho = dot(direction, -toLight);
        factor *= rho <= spot.z ? 0.0 : rho <= spot.y ? pow(saturate((rho - spot.z) / (spot.y - spot.z)), spot.x) : 1.0;
    }

    return true;
}

LightSums SumLights(uint vertexWord, VertexSpaces spaces, float power, uint64_t block) {
    const bool specular = Has(vertexWord, RENDER_DX9_FIXED_SPECULAR);
    const float3 eye = EyeDirection(spaces.camera, vertexWord);
    LightSums sums;
    sums.ambient = Load4(block, RENDER_DX9_FV_GLOBAL_AMBIENT).rgb;
    sums.diffuse = float3(0.0, 0.0, 0.0);
    sums.specular = float3(0.0, 0.0, 0.0);

    [unroll]
    for (uint i = 0; i < RENDER_DX9_FIXED_LIGHTS; i++) {
        const uint type = Field(vertexWord, RENDER_DX9_FIXED_LIGHT_SHIFT + 2 * i, 3);
        const uint light = RENDER_DX9_FV_LIGHTS + RENDER_DX9_FV_LIGHT_BYTES * i;
        float3 toLight;
        float factor;

        if (type == RENDER_DX9_FIXED_LIGHT_OFF || !LightGeometry(type, light, spaces, block, toLight, factor)) {
            continue;
        }

        sums.ambient += factor * Load4(block, light + RENDER_DX9_FL_AMBIENT).rgb;
        const float nDotL = dot(spaces.normal, toLight);

        if (nDotL > 0.0) {
            sums.diffuse += factor * nDotL * Load4(block, light + RENDER_DX9_FL_DIFFUSE).rgb;

            if (specular) {
                const float nDotH = saturate(dot(spaces.normal, SafeNormalize(toLight + eye)));
                sums.specular += factor * pow(nDotH, power) * Load4(block, light + RENDER_DX9_FL_SPECULAR).rgb;
            }
        }
    }

    return sums;
}

// COLOR0 and COLOR1: the vertex's own colours unlit, else emissive + ambient + diffuse, and specular.
void ShadeVertex(FixedVsInput input, uint vertexWord, VertexSpaces spaces, uint64_t block, out float4 color0, out float4 color1) {
    if (!Has(vertexWord, RENDER_DX9_FIXED_LIGHTING)) {
        color0 = Has(vertexWord, RENDER_DX9_FIXED_HAS_COLOR0) ? input.color0 : float4(1.0, 1.0, 1.0, 1.0);
        color1 = Has(vertexWord, RENDER_DX9_FIXED_HAS_COLOR1) ? input.color1 : float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    const float4 diffuse = MaterialColor(vertexWord, RENDER_DX9_FIXED_DIFFUSE_SOURCE_SHIFT, RENDER_DX9_FV_DIFFUSE, input, block);
    const float4 ambient = MaterialColor(vertexWord, RENDER_DX9_FIXED_AMBIENT_SOURCE_SHIFT, RENDER_DX9_FV_AMBIENT, input, block);
    const float4 specular = MaterialColor(vertexWord, RENDER_DX9_FIXED_SPECULAR_SOURCE_SHIFT, RENDER_DX9_FV_SPECULAR, input, block);
    const float4 emissive = MaterialColor(vertexWord, RENDER_DX9_FIXED_EMISSIVE_SOURCE_SHIFT, RENDER_DX9_FV_EMISSIVE, input, block);
    const LightSums sums = SumLights(vertexWord, spaces, Load4(block, RENDER_DX9_FV_POWER).x, block);
    color0 = saturate(float4(emissive.rgb + ambient.rgb * sums.ambient + diffuse.rgb * sums.diffuse, diffuse.a));
    color1 = Has(vertexWord, RENDER_DX9_FIXED_SPECULAR) ? saturate(float4(specular.rgb * sums.specular, specular.a)) : float4(0.0, 0.0, 0.0, 0.0);
}

// The coordinate set stage s names, or the coordinate it generates, through the stage's matrix.
float4 StageCoordinate(uint s, FixedVsInput input, VertexSpaces spaces, uint vertexWord, uint inputWord, uint64_t block) {
    const uint word = StageAlphaWord(s);
    const uint set = Field(word, RENDER_DX9_FIXED_TEXCOORD_SET_SHIFT, 7);
    const uint generation = Field(word, RENDER_DX9_FIXED_TEXCOORD_GEN_SHIFT, 7);
    const uint count = Field(word, RENDER_DX9_FIXED_TRANSFORM_COUNT_SHIFT, 7);
    float4 coordinate = float4(0.0, 0.0, 0.0, 1.0);

    if (generation == RENDER_DX9_FIXED_GEN_PASSTHRU && Has(inputWord, 1u << set)) {
        coordinate = input.texcoord[set];

        // A set of n components goes through the matrix as its n values, then 1, then 0s:
        // (u, v) is multiplied as (u, v, 1, 0), so its translation is the matrix's third row.
        if (count != 0) {
            const uint components = Field(inputWord, RENDER_DX9_FIXED_TEXCOORD_COUNT_SHIFT + 2 * set, 3) + 1;
            coordinate = components == 1 ? float4(coordinate.x, 1.0, 0.0, 0.0) : components == 2 ? float4(coordinate.xy, 1.0, 0.0)
                       : components == 3 ? float4(coordinate.xyz, 1.0) : coordinate;
        }
    } else if (generation == RENDER_DX9_FIXED_GEN_NORMAL) {
        coordinate = float4(spaces.normal, 1.0);
    } else if (generation == RENDER_DX9_FIXED_GEN_POSITION) {
        coordinate = float4(spaces.camera, 1.0);
    } else if (generation == RENDER_DX9_FIXED_GEN_REFLECTION) {
        const float3 n = SafeNormalize(spaces.normal);
        const float3 e = EyeDirection(spaces.camera, vertexWord);
        coordinate = float4(2.0 * dot(e, n) * n - e, 1.0);
    }

    return count != 0 ? mul(coordinate, LoadMatrix(block, RENDER_DX9_FV_TEXTURE + 64 * s)) : coordinate;
}

float FogFactor(uint vertexWord, VertexSpaces spaces, uint64_t block) {
    const uint mode = Field(vertexWord, RENDER_DX9_FIXED_FOG_MODE_SHIFT, 3);

    if (mode == 0) {
        return 1.0;
    }

    const float4 fog = Load4(block, RENDER_DX9_FV_FOG);
    const float range = Has(vertexWord, RENDER_DX9_FIXED_RANGE_FOG) ? length(spaces.camera) : abs(spaces.camera.z);
    const float exponent = fog.z * range;
    return saturate(mode == 1 ? exp(-exponent) : mode == 2 ? exp(-exponent * exponent) : (fog.y - range) / (fog.y - fog.x));
}

// One distance per plane the key enables; 1 (kept) for the others.
void ClipDistances(uint vertexWord, VertexSpaces spaces, uint64_t block, out float4 first, out float2 second) {
    const uint mask = Field(vertexWord, RENDER_DX9_FIXED_CLIP_SHIFT, 0x3F);
    float planes[RENDER_DX9_FIXED_CLIP_PLANES];

    [unroll]
    for (uint p = 0; p < RENDER_DX9_FIXED_CLIP_PLANES; p++) {
        planes[p] = Has(mask, 1u << p) ? dot(spaces.world, Load4(block, RENDER_DX9_FV_CLIP_PLANES + 16 * p)) : 1.0;
    }

    first = float4(planes[0], planes[1], planes[2], planes[3]);
    second = float2(planes[4], planes[5]);
}

float PointSize(uint inputWord, VertexSpaces spaces, uint64_t block) {
    const float4 state = Load4(block, RENDER_DX9_FV_POINT); // size, minimum, maximum, viewport height
    float size = state.x;

    if (Has(inputWord, RENDER_DX9_FIXED_POINT_SCALE)) {
        const float3 scale = Load4(block, RENDER_DX9_FV_POINT_SCALE).xyz;
        const float range = length(spaces.camera);
        size = state.w * size * sqrt(1.0 / (scale.x + scale.y * range + scale.z * range * range));
    }

    size = max(size, state.y);
    return state.z > 0.0 ? min(size, state.z) : size;
}

FixedVsOutput FixedVs(FixedVsInput input) {
    const uint vertexWord = KeyWord(RENDER_DX9_FIXED_WORD_VERTEX);
    const uint inputWord = KeyWord(RENDER_DX9_FIXED_WORD_INPUT);
    const uint64_t block = g_push.vertexRegisters;

    const VertexSpaces spaces = Transform(input, vertexWord, block);
    FixedVsOutput output;
    output.position = spaces.clip;
    ShadeVertex(input, vertexWord, spaces, block, output.color0, output.color1);

    [unroll]
    for (uint s = 0; s < 10; s++) {
        output.texcoord[s] = s < RENDER_DX9_FIXED_STAGES ? StageCoordinate(s, input, spaces, vertexWord, inputWord, block) : float4(0.0, 0.0, 0.0, 1.0);
    }

    output.fog = float4(FogFactor(vertexWord, spaces, block), 0.0, 0.0, 1.0);
    ClipDistances(vertexWord, spaces, block, output.clip0, output.clip1);
    output.pointSize = PointSize(inputWord, spaces, block);
    return output;
}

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
