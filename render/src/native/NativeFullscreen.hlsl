// The vertex program of every native pass: one triangle that covers the whole target, made from
// SV_VertexID (no vertex buffer). A utility of the engine's own, embedded in the DLL like the copies and blits; the
// pixel program is the pass's, a file (wxl/vulkan/render/native/NativeShaders.hpp).
//
// Vertices 0, 1, 2 at (-1, -1), (3, -1), (-1, 3) in clip space: the target's square is inside it, each pixel covered
// once. The pixel program reads its pixel from SV_Position (pixels of the target) and divides by
// NativePush::targetSize for its coordinate in the target.

float4 VsMain(uint id : SV_VertexID) : SV_Position {
    const float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}
