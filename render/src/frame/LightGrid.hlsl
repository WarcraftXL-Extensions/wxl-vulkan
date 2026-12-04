// Clustered Forward+ 3D Light Grid compute shaders (SM 6.6, Vulkan 1.3):
//   - CsBuildClusters: constructs view-space AABBs for each (tileX, tileY, sliceZ) froxel
//                      using logarithmic depth slicing and D3D [0, 1] inverse projection.
//   - CsCullLights:    batches active point lights in groupshared memory, transforms into view space,
//                      performs sphere-vs-AABB culling per cluster, and compacts light indices via
//                      atomic allocation into the global lightIndexList + clusterHeaders buffers.

static const uint kCullGroupSize  = 64u;
static const uint kMaxLocalLights = 128u;

struct LightGridPush {
    uint64_t paramsAddress;
    uint64_t aabbsAddress;
    uint64_t lightsAddress;
    uint64_t headersAddress;
    uint64_t indicesAddress;
    uint     activeLightCount;
    uint     pad0;
};

[[vk::push_constant]] LightGridPush g_push;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> g_atomicCounter;

groupshared float4 gs_lightSpheres[kCullGroupSize];

// LightGridGpuParams buffer layout (192 bytes, 16-byte aligned rows):
//   row  0..3  (offset   0.. 63): float4 view[4]
//   row  4..7  (offset  64..127): float4 invProjection[4]
//   row  8     (offset 128..143): float4 depthParams (nearZ, farZ, sliceScale, sliceBias)
//   row  9     (offset 144..159): uint4  gridDims    (tilesX, tilesY, slicesZ, maxLightsPerCluster)
//   row 10     (offset 160..175): uint4  limits      (clusterCount, totalIndexCapacity, screenWidth, screenHeight)
//   row 11     (offset 176..191): uint4  reserved

float4 LoadParamFloat4(uint row) {
    return vk::RawBufferLoad<float4>(g_push.paramsAddress + uint64_t(row) * 16u, 16);
}

uint4 LoadParamUint4(uint row) {
    return vk::RawBufferLoad<uint4>(g_push.paramsAddress + uint64_t(row) * 16u, 16);
}

float4x4 LoadParamMatrix(uint firstRow) {
    return float4x4(
        LoadParamFloat4(firstRow + 0u),
        LoadParamFloat4(firstRow + 1u),
        LoadParamFloat4(firstRow + 2u),
        LoadParamFloat4(firstRow + 3u));
}

// 3-ALU logarithmic depth-to-slice helper matching C++ DepthToSlice in LightGrid.hpp:
// consumer shaders can copy these 3 instructions to locate their froxel slice.
uint DepthToSlice(float linearDepth, float sliceScale, float sliceBias, uint slicesZ) {
    const float sliceF = log2(max(linearDepth, 1e-6)) * sliceScale + sliceBias;
    return uint(clamp(int(floor(sliceF)), 0, int(slicesZ) - 1));
}

uint ClusterIndex(uint tileX, uint tileY, uint sliceZ, uint tilesX, uint tilesY) {
    return tileX + tileY * tilesX + sliceZ * tilesX * tilesY;
}

float3 UnprojectNear(float2 ndcXY, float4x4 invProjection) {
    const float4 v = mul(float4(ndcXY.x, ndcXY.y, 0.0, 1.0), invProjection);
    return v.xyz / v.w;
}

float3 IntersectDepthPlane(float3 nearPoint, float depth) {
    const float denom = max(abs(nearPoint.z), 1e-6);
    return nearPoint * (depth / denom);
}

bool SphereIntersectsAabb(float3 center, float radius, float3 boxMin, float3 boxMax) {
    const float3 closest = clamp(center, boxMin, boxMax);
    const float3 delta = center - closest;
    return dot(delta, delta) <= (radius * radius);
}

[numthreads(4, 4, 4)]
void CsBuildClusters(uint3 id : SV_DispatchThreadID) {
    const uint4 gridDims = LoadParamUint4(9u);
    const uint tilesX = gridDims.x;
    const uint tilesY = gridDims.y;
    const uint slicesZ = gridDims.z;

    if (id.x >= tilesX || id.y >= tilesY || id.z >= slicesZ) {
        return;
    }

    const float4x4 invProjection = LoadParamMatrix(4u);
    const float4 depthParams = LoadParamFloat4(8u);
    const float nearZ = depthParams.x;
    const float farZ = depthParams.y;

    const float u0 = float(id.x) / float(tilesX);
    const float u1 = float(id.x + 1u) / float(tilesX);
    const float v0 = float(id.y) / float(tilesY);
    const float v1 = float(id.y + 1u) / float(tilesY);

    // D3D/NativeInterface screen-to-NDC convention: x in [-1, 1] left-to-right, y in [1, -1] top-to-bottom.
    const float xMin = u0 * 2.0 - 1.0;
    const float xMax = u1 * 2.0 - 1.0;
    const float yTop = 1.0 - v0 * 2.0;
    const float yBot = 1.0 - v1 * 2.0;

    const float3 c00 = UnprojectNear(float2(xMin, yTop), invProjection);
    const float3 c10 = UnprojectNear(float2(xMax, yTop), invProjection);
    const float3 c01 = UnprojectNear(float2(xMin, yBot), invProjection);
    const float3 c11 = UnprojectNear(float2(xMax, yBot), invProjection);

    const float depthRatio = farZ / nearZ;
    const float sliceNear = (id.z == 0u)
        ? nearZ
        : (nearZ * pow(depthRatio, float(id.z) / float(slicesZ)));
    const float sliceFar = (id.z + 1u == slicesZ)
        ? farZ
        : (nearZ * pow(depthRatio, float(id.z + 1u) / float(slicesZ)));

    const float3 n00 = IntersectDepthPlane(c00, sliceNear);
    const float3 n10 = IntersectDepthPlane(c10, sliceNear);
    const float3 n01 = IntersectDepthPlane(c01, sliceNear);
    const float3 n11 = IntersectDepthPlane(c11, sliceNear);

    const float3 f00 = IntersectDepthPlane(c00, sliceFar);
    const float3 f10 = IntersectDepthPlane(c10, sliceFar);
    const float3 f01 = IntersectDepthPlane(c01, sliceFar);
    const float3 f11 = IntersectDepthPlane(c11, sliceFar);

    const float3 nearMin = min(min(n00, n10), min(n01, n11));
    const float3 nearMax = max(max(n00, n10), max(n01, n11));
    const float3 farMin  = min(min(f00, f10), min(f01, f11));
    const float3 farMax  = max(max(f00, f10), max(f01, f11));

    const float3 aabbMin = min(nearMin, farMin);
    const float3 aabbMax = max(nearMax, farMax);

    const uint clusterIdx = ClusterIndex(id.x, id.y, id.z, tilesX, tilesY);
    const uint64_t aabbAddr = g_push.aabbsAddress + uint64_t(clusterIdx) * 32u;
    vk::RawBufferStore<float4>(aabbAddr, float4(aabbMin, 0.0), 16);
    vk::RawBufferStore<float4>(aabbAddr + 16u, float4(aabbMax, 0.0), 16);
}

[numthreads(kCullGroupSize, 1, 1)]
void CsCullLights(uint3 dispatchId : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex) {
    const uint4 gridDims = LoadParamUint4(9u);
    const uint4 limits = LoadParamUint4(10u);
    const uint maxPerCluster = min(gridDims.w, kMaxLocalLights);
    const uint clusterCount = limits.x;
    const uint totalIndexCapacity = limits.y;
    const uint activeLightCount = g_push.activeLightCount;

    const uint clusterIdx = dispatchId.x;
    const bool validCluster = (clusterIdx < clusterCount);

    float3 aabbMin = float3(0.0, 0.0, 0.0);
    float3 aabbMax = float3(0.0, 0.0, 0.0);
    if (validCluster) {
        const uint64_t aabbAddr = g_push.aabbsAddress + uint64_t(clusterIdx) * 32u;
        aabbMin = vk::RawBufferLoad<float4>(aabbAddr, 16).xyz;
        aabbMax = vk::RawBufferLoad<float4>(aabbAddr + 16u, 16).xyz;
    }

    const float4x4 viewMat = LoadParamMatrix(0u);

    uint localIndices[kMaxLocalLights];
    uint localCount = 0u;

    for (uint batchStart = 0u; batchStart < activeLightCount; batchStart += kCullGroupSize) {
        const uint lightIdx = batchStart + groupIndex;
        if (lightIdx < activeLightCount) {
            // GpuPointLight is 48 bytes: float3 position + float radius at offset 0.
            const uint64_t lightAddr = g_push.lightsAddress + uint64_t(lightIdx) * 48u;
            const float4 posRad = vk::RawBufferLoad<float4>(lightAddr, 16);
            const float4 viewPos = mul(float4(posRad.xyz, 1.0), viewMat);
            gs_lightSpheres[groupIndex] = float4(viewPos.xyz, posRad.w);
        } else {
            gs_lightSpheres[groupIndex] = float4(0.0, 0.0, 0.0, -1.0);
        }

        GroupMemoryBarrierWithGroupSync();

        if (validCluster && localCount < maxPerCluster) {
            const uint batchCount = min(kCullGroupSize, activeLightCount - batchStart);
            for (uint i = 0u; i < batchCount; ++i) {
                const float4 sphere = gs_lightSpheres[i];
                if (sphere.w > 0.0 && SphereIntersectsAabb(sphere.xyz, sphere.w, aabbMin, aabbMax)) {
                    localIndices[localCount] = batchStart + i;
                    ++localCount;
                    if (localCount >= maxPerCluster) {
                        break;
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (validCluster) {
        uint baseOffset = 0u;
        uint writeCount = 0u;
        if (localCount > 0u) {
            InterlockedAdd(g_atomicCounter[0], localCount, baseOffset);
            if (baseOffset < totalIndexCapacity) {
                writeCount = min(localCount, totalIndexCapacity - baseOffset);
                for (uint k = 0u; k < writeCount; ++k) {
                    vk::RawBufferStore<uint>(
                        g_push.indicesAddress + uint64_t(baseOffset + k) * 4u,
                        localIndices[k], 4);
                }
            } else {
                baseOffset = 0u;
                writeCount = 0u;
            }
        }

        const uint64_t headerAddr = g_push.headersAddress + uint64_t(clusterIdx) * 8u;
        vk::RawBufferStore<uint2>(headerAddr, uint2(baseOffset, writeCount), 8);
    }
}
