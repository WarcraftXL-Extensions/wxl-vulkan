// Helpers shared by the culling tests: view-projection matrices, random bounds, kernel selection and list comparison.

#pragma once

#include "wxl/host/cpu/Features.hpp"
#include "wxl/host/kernels/Kernels.hpp"
#include "wxl/vulkan/world/WorldRegistry.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace wxl::vulkan::world::testing {

    /// Builds a row-major left-handed perspective matrix (+Z forward, D3D [0, 1] depth) for row vectors (clip = p * M).
    inline void MakePerspectiveLH(float fovYRad, float aspect, float zn, float zf, float out[16]) noexcept {
        std::memset(out, 0, sizeof(float) * 16u);
        const float yScale = 1.0f / std::tan(0.5f * fovYRad);
        const float xScale = yScale / aspect;
        out[0]  = xScale;
        out[5]  = yScale;
        out[10] = zf / (zf - zn);
        out[11] = 1.0f;
        out[14] = (-zn * zf) / (zf - zn);
    }

    /// Builds a row-major left-handed orthographic matrix (D3D [0, 1] depth) for row vectors (clip = p * M).
    inline void MakeOrthoOffCenterLH(float l, float r, float b, float t, float zn, float zf, float out[16]) noexcept {
        std::memset(out, 0, sizeof(float) * 16u);
        out[0]  = 2.0f / (r - l);
        out[5]  = 2.0f / (t - b);
        out[10] = 1.0f / (zf - zn);
        out[12] = (l + r) / (l - r);
        out[13] = (t + b) / (b - t);
        out[14] = zn / (zn - zf);
        out[15] = 1.0f;
    }

    /// Row-major 4x4 multiply: out = a * b.
    inline void Mul4x4(const float a[16], const float b[16], float out[16]) noexcept {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                out[r * 4 + c] = a[r * 4 + 0] * b[0 + c]
                               + a[r * 4 + 1] * b[4 + c]
                               + a[r * 4 + 2] * b[8 + c]
                               + a[r * 4 + 3] * b[12 + c];
            }
        }
    }

    /// Builds a row-major look-at view matrix (left-handed: +Z forward, +Y up) for row vectors.
    inline void MakeLookAtLH(const float eye[3], const float at[3], const float up[3], float out[16]) noexcept {
        auto normalize = [](float v[3]) {
            const float inv = 1.0f / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            v[0] *= inv; v[1] *= inv; v[2] *= inv;
        };
        float zAxis[3] = { at[0] - eye[0], at[1] - eye[1], at[2] - eye[2] };
        normalize(zAxis);
        float xAxis[3] = {
            up[1] * zAxis[2] - up[2] * zAxis[1],
            up[2] * zAxis[0] - up[0] * zAxis[2],
            up[0] * zAxis[1] - up[1] * zAxis[0],
        };
        normalize(xAxis);
        float yAxis[3] = {
            zAxis[1] * xAxis[2] - zAxis[2] * xAxis[1],
            zAxis[2] * xAxis[0] - zAxis[0] * xAxis[2],
            zAxis[0] * xAxis[1] - zAxis[1] * xAxis[0],
        };

        out[0]  = xAxis[0]; out[1]  = yAxis[0]; out[2]  = zAxis[0]; out[3]  = 0.0f;
        out[4]  = xAxis[1]; out[5]  = yAxis[1]; out[6]  = zAxis[1]; out[7]  = 0.0f;
        out[8]  = xAxis[2]; out[9]  = yAxis[2]; out[10] = zAxis[2]; out[11] = 0.0f;
        out[12] = -(xAxis[0] * eye[0] + xAxis[1] * eye[1] + xAxis[2] * eye[2]);
        out[13] = -(yAxis[0] * eye[0] + yAxis[1] * eye[1] + yAxis[2] * eye[2]);
        out[14] = -(zAxis[0] * eye[0] + zAxis[1] * eye[1] + zAxis[2] * eye[2]);
        out[15] = 1.0f;
    }

    inline BoundsSoA MakeRandomBounds(size_t count, uint32_t seed) {
        BoundsSoA soa;
        soa.Reserve(count);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> xyDist(-400.0f, 400.0f);
        std::uniform_real_distribution<float> zDist(-100.0f, 500.0f);
        std::uniform_real_distribution<float> extDist(0.25f, 4.0f);

        for (size_t i = 0; i < count; ++i) {
            const float cx = xyDist(rng);
            const float cy = xyDist(rng);
            const float cz = zDist(rng);
            const float ex = extDist(rng);
            const float ey = extDist(rng);
            const float ez = extDist(rng);
            WorldBounds wb;
            wb.min[0] = cx - ex; wb.min[1] = cy - ey; wb.min[2] = cz - ez;
            wb.max[0] = cx + ex; wb.max[1] = cy + ey; wb.max[2] = cz + ez;

            uint32_t flags = VisibilityBits::Visible;
            if ((i & 3u) != 0u) flags |= VisibilityBits::ShadowCaster;
            if ((i & 7u) == 0u) flags |= VisibilityBits::Static;
            if ((i & 31u) == 0u) flags |= VisibilityBits::Culled;
            soa.Push(EntityHandle{ static_cast<uint32_t>(i + 1u) }, flags, wb);
        }
        return soa;
    }

    inline void EnsureBestKernelsSelected() {
        static const bool initialized = []() {
            const wxl::host::cpu::Features f = wxl::host::cpu::Detect();
            wxl::host::kernels::Select(wxl::host::kernels::Request{}, f);
            return true;
        }();
        (void)initialized;
    }

    inline bool ContainsEntity(const std::vector<EntityHandle>& list, EntityHandle e) noexcept {
        for (EntityHandle h : list) {
            if (h.value == e.value) return true;
        }
        return false;
    }

    inline bool HandlesEqual(const std::vector<EntityHandle>& a, const std::vector<EntityHandle>& b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].value != b[i].value) return false;
        }
        return true;
    }

} // namespace wxl::vulkan::world::testing
