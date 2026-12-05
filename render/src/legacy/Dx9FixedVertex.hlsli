// SPDX-License-Identifier: GPL-3.0-or-later
// The vertex half of the Direct3D 9 fixed pipeline (FixedVs, Dx9Fixed.hlsl): transforms, material colours,
// lighting, texture coordinate generation and transforms, vertex fog, user clip planes and point size.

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
