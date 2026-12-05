// SPDX-License-Identifier: GPL-3.0-or-later
// Part of TerrainGpuTest.cpp: what its cases use without drawing: the validation log counter, the left-handed
// perspective and look-at matrices with their product, and the decoding of read back SDR and normal-roughness pixels.

namespace {

    struct LogCounters {
        uint32_t errors = 0u;
        uint32_t warnings = 0u;
    };

    void LogPrint(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<LogCounters*>(user);
        counters->errors += (level == LogLevel::Error) ? 1u : 0u;
        counters->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    void MakePerspectiveVulkanLH(float fovYRad, float aspect, float zn, float zf, float out[16]) noexcept {
        std::memset(out, 0, sizeof(float) * 16u);
        const float yScale = 1.0f / std::tan(0.5f * fovYRad);
        const float xScale = yScale / aspect;
        out[0]  = xScale;
        out[5]  = -yScale; // Vulkan clip-space Y-down
        out[10] = zf / (zf - zn);
        out[11] = 1.0f;
        out[14] = (-zn * zf) / (zf - zn);
    }

    void MakeLookAtLH(const float eye[3], const float at[3], const float up[3], float out[16]) noexcept {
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

    void Mul4x4(const float a[16], const float b[16], float out[16]) noexcept {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                out[r * 4 + c] = a[r * 4 + 0] * b[0 + c]
                               + a[r * 4 + 1] * b[4 + c]
                               + a[r * 4 + 2] * b[8 + c]
                               + a[r * 4 + 3] * b[12 + c];
            }
        }
    }

    struct PixelRgba {
        uint8_t r = 0u;
        uint8_t g = 0u;
        uint8_t b = 0u;
        uint8_t a = 0u;
    };

    struct DecodedNormalRoughness {
        float nx = 0.0f;
        float ny = 0.0f;
        float nz = 0.0f;
        float roughness = 0.0f;
        uint32_t raw = 0u;
    };

    DecodedNormalRoughness UnpackA2B10G10R10(uint32_t packed) noexcept {
        DecodedNormalRoughness d;
        d.raw = packed;
        const float r = static_cast<float>((packed >> 0u) & 0x3FFu) / 1023.0f;
        const float g = static_cast<float>((packed >> 10u) & 0x3FFu) / 1023.0f;
        const float b = static_cast<float>((packed >> 20u) & 0x3FFu) / 1023.0f;
        const float a = static_cast<float>((packed >> 30u) & 0x3u) / 3.0f;
        d.nx = r * 2.0f - 1.0f;
        d.ny = g * 2.0f - 1.0f;
        d.nz = b * 2.0f - 1.0f;
        d.roughness = a;
        return d;
    }

} // namespace
