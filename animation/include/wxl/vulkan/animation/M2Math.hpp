/// Header-only M2 animation math and GPU bone ABI.
/// Convention: WoW C44Matrix row-vector affine transform (p' = p * M, translation in m[12..14]).
/// BoneMat3x4 packs transposed 3x4 affine rows matching M2GpuInstance::worldRow0..2.

#ifndef WXL_VULKAN_ANIMATION_M2MATH_HPP
#define WXL_VULKAN_ANIMATION_M2MATH_HPP

#include "wxl/vulkan/m2/M2Asset.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace wxl::vulkan::animation {

    /// 48-byte GPU skinning matrix (transposed 3x4 affine rows, identical to M2GpuInstance::worldRow0..2).
    struct alignas(16) BoneMat3x4 {
        float row0[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
        float row1[4] = { 0.0f, 1.0f, 0.0f, 0.0f };
        float row2[4] = { 0.0f, 0.0f, 1.0f, 0.0f };

        static constexpr BoneMat3x4 Identity() noexcept { return BoneMat3x4{}; }
    };
    static_assert(sizeof(BoneMat3x4) == 48, "BoneMat3x4 must be exactly 48 bytes for M2.hlsl BDA reads");
    static_assert(alignof(BoneMat3x4) == 16, "BoneMat3x4 must be 16-byte aligned");

    struct Vec3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };

    struct Quat {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float w = 1.0f;

        static constexpr Quat Identity() noexcept { return { 0.0f, 0.0f, 0.0f, 1.0f }; }
    };

    /// Row-major 4x4 matrix in WoW C44Matrix row-vector convention (p' = p * M, translation in m[12..14]).
    struct Mat4 {
        float m[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };

        static constexpr Mat4 Identity() noexcept { return Mat4{}; }
    };

    inline constexpr Vec3 operator+(Vec3 a, Vec3 b) noexcept { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
    inline constexpr Vec3 operator-(Vec3 a, Vec3 b) noexcept { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
    inline constexpr Vec3 operator-(Vec3 v) noexcept { return { -v.x, -v.y, -v.z }; }
    inline constexpr Vec3 operator*(Vec3 v, float s) noexcept { return { v.x * s, v.y * s, v.z * s }; }
    inline constexpr Vec3 operator*(float s, Vec3 v) noexcept { return { v.x * s, v.y * s, v.z * s }; }

    inline constexpr float Dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

    inline constexpr Vec3 Cross(Vec3 a, Vec3 b) noexcept {
        return {
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        };
    }

    inline float LengthSq(Vec3 v) noexcept { return Dot(v, v); }
    inline float Length(Vec3 v) noexcept { return std::sqrt(LengthSq(v)); }

    inline Vec3 Normalize(Vec3 v, Vec3 fallback = { 0.0f, 0.0f, 1.0f }) noexcept {
        const float lenSq = LengthSq(v);
        if (lenSq > 1.0e-12f && std::isfinite(lenSq)) {
            const float inv = 1.0f / std::sqrt(lenSq);
            return { v.x * inv, v.y * inv, v.z * inv };
        }
        return fallback;
    }

    inline constexpr Vec3 Lerp(Vec3 a, Vec3 b, float t) noexcept {
        return { a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t };
    }

    inline constexpr float Lerp(float a, float b, float t) noexcept { return a + (b - a) * t; }

    inline constexpr float SmoothStep01(float x) noexcept {
        const float t = (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
        return t * t * (3.0f - 2.0f * t);
    }

    /// Exact WoW M2CompQuat component unpacking (verified against Wow.exe 0x00828680).
    inline constexpr float UnpackCompQuatComponent(int16_t c) noexcept {
        return static_cast<float>(static_cast<uint16_t>(c)) * (2.0f / 65535.0f) - 1.0f;
    }

    /// Inverse helper for tests and authoring tools: packs [-1, +1] into WoW M2CompQuat int16.
    inline int16_t PackCompQuatComponent(float f) noexcept {
        const float clamped = std::clamp((f + 1.0f) * 0.5f, 0.0f, 1.0f);
        const auto  u       = static_cast<uint16_t>(clamped * 65535.0f + 0.5f);
        return static_cast<int16_t>(u);
    }

    inline Quat Normalize(Quat q) noexcept {
        const float lenSq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if (lenSq > 1.0e-12f && std::isfinite(lenSq)) {
            const float inv = 1.0f / std::sqrt(lenSq);
            return { q.x * inv, q.y * inv, q.z * inv, q.w * inv };
        }
        return Quat::Identity();
    }

    inline Quat UnpackCompQuat(const m2::M2CompQuat& cq) noexcept {
        return Normalize({
            UnpackCompQuatComponent(cq.x),
            UnpackCompQuatComponent(cq.y),
            UnpackCompQuatComponent(cq.z),
            UnpackCompQuatComponent(cq.w),
        });
    }

    inline Quat Nlerp(Quat a, Quat b, float t, bool shortArc = true) noexcept {
        const float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if (shortArc && dot < 0.0f) {
            b = { -b.x, -b.y, -b.z, -b.w };
        }
        return Normalize({
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        });
    }

    inline Quat Slerp(Quat a, Quat b, float t) noexcept {
        float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if (dot < 0.0f) {
            dot = -dot;
            b   = { -b.x, -b.y, -b.z, -b.w };
        }
        if (1.0f - dot < 1.0e-5f) {
            return Nlerp(a, b, t, false);
        }
        const float clampedDot = std::clamp(dot, -1.0f, 1.0f);
        const float theta      = std::acos(clampedDot);
        const float sinTheta   = std::sin(theta);
        if (sinTheta < 1.0e-6f) {
            return Nlerp(a, b, t, false);
        }
        const float w0 = std::sin((1.0f - t) * theta) / sinTheta;
        const float w1 = std::sin(t * theta) / sinTheta;
        return Normalize({
            a.x * w0 + b.x * w1,
            a.y * w0 + b.y * w1,
            a.z * w0 + b.z * w1,
            a.w * w0 + b.w * w1,
        });
    }

    inline Quat QuatFromAxisAngle(Vec3 axis, float radians) noexcept {
        const Vec3  n    = Normalize(axis);
        const float half = 0.5f * radians;
        const float s    = std::sin(half);
        const float c    = std::cos(half);
        return Normalize({ n.x * s, n.y * s, n.z * s, c });
    }

    inline Quat MulQuat(Quat a, Quat b) noexcept {
        return Normalize({
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        });
    }

    /// Rotates a 3D vector by unit quaternion q (Hamilton convention).
    inline Vec3 RotateVec(Quat q, Vec3 v) noexcept {
        const Vec3 qv{ q.x, q.y, q.z };
        const Vec3 t = Cross(qv, v) * 2.0f;
        return v + t * q.w + Cross(qv, t);
    }

    /// Converts unit quaternion q to row-vector Mat4 so that TransformVec(QuatToMat4(q), v) == RotateVec(q, v).
    inline Mat4 QuatToMat4(Quat q) noexcept {
        q = Normalize(q);
        const float xx = q.x * q.x;
        const float yy = q.y * q.y;
        const float zz = q.z * q.z;
        const float xy = q.x * q.y;
        const float xz = q.x * q.z;
        const float yz = q.y * q.z;
        const float wx = q.w * q.x;
        const float wy = q.w * q.y;
        const float wz = q.w * q.z;

        Mat4 r{};
        r.m[0]  = 1.0f - 2.0f * (yy + zz);
        r.m[1]  = 2.0f * (xy + wz);
        r.m[2]  = 2.0f * (xz - wy);
        r.m[3]  = 0.0f;

        r.m[4]  = 2.0f * (xy - wz);
        r.m[5]  = 1.0f - 2.0f * (xx + zz);
        r.m[6]  = 2.0f * (yz + wx);
        r.m[7]  = 0.0f;

        r.m[8]  = 2.0f * (xz + wy);
        r.m[9]  = 2.0f * (yz - wx);
        r.m[10] = 1.0f - 2.0f * (xx + yy);
        r.m[11] = 0.0f;

        r.m[12] = 0.0f;
        r.m[13] = 0.0f;
        r.m[14] = 0.0f;
        r.m[15] = 1.0f;
        return r;
    }

    inline Mat4 MulMat4(const Mat4& a, const Mat4& b) noexcept {
        Mat4 out{};
        for (int r = 0; r < 4; ++r) {
            const float a0 = a.m[r * 4 + 0];
            const float a1 = a.m[r * 4 + 1];
            const float a2 = a.m[r * 4 + 2];
            const float a3 = a.m[r * 4 + 3];
            for (int c = 0; c < 4; ++c) {
                out.m[r * 4 + c] = a0 * b.m[0 * 4 + c] + a1 * b.m[1 * 4 + c] +
                                   a2 * b.m[2 * 4 + c] + a3 * b.m[3 * 4 + c];
            }
        }
        return out;
    }

    inline Vec3 TransformPoint(const Mat4& mat, Vec3 p) noexcept {
        return {
            p.x * mat.m[0] + p.y * mat.m[4] + p.z * mat.m[8] + mat.m[12],
            p.x * mat.m[1] + p.y * mat.m[5] + p.z * mat.m[9] + mat.m[13],
            p.x * mat.m[2] + p.y * mat.m[6] + p.z * mat.m[10] + mat.m[14],
        };
    }

    inline Vec3 TransformVec(const Mat4& mat, Vec3 v) noexcept {
        return {
            v.x * mat.m[0] + v.y * mat.m[4] + v.z * mat.m[8],
            v.x * mat.m[1] + v.y * mat.m[5] + v.z * mat.m[9],
            v.x * mat.m[2] + v.y * mat.m[6] + v.z * mat.m[10],
        };
    }

    /// Composes a bone's local transform in exact WoW M2 order:
    ///   p' = (((p - pivot) * S) * R) [* proceduralTransform] + pivot + T.
    inline Mat4 ComposeBoneLocal(Vec3 pivot,
                                 Vec3 translation,
                                 Quat rotation,
                                 Vec3 scale,
                                 const Mat4* proceduralMatOpt = nullptr) noexcept {
        Mat4 rot = QuatToMat4(rotation);
        // Apply scale before rotation in row-vector form: L = Scale(S) * R.
        Mat4 lin{};
        lin.m[0]  = rot.m[0] * scale.x;  lin.m[1]  = rot.m[1] * scale.x;  lin.m[2]  = rot.m[2] * scale.x;
        lin.m[4]  = rot.m[4] * scale.y;  lin.m[5]  = rot.m[5] * scale.y;  lin.m[6]  = rot.m[6] * scale.y;
        lin.m[8]  = rot.m[8] * scale.z;  lin.m[9]  = rot.m[9] * scale.z;  lin.m[10] = rot.m[10] * scale.z;

        if (proceduralMatOpt != nullptr) {
            // Apply optional procedural bone transform around the pivot (FaceBones flag 0x80).
            lin = MulMat4(lin, *proceduralMatOpt);
        }

        const Vec3 negPivot = TransformVec(lin, -pivot);
        lin.m[12] = lin.m[12] + negPivot.x + pivot.x + translation.x;
        lin.m[13] = lin.m[13] + negPivot.y + pivot.y + translation.y;
        lin.m[14] = lin.m[14] + negPivot.z + pivot.z + translation.z;
        lin.m[15] = 1.0f;
        return lin;
    }

    /// Inverts an affine 4x4 row-vector matrix (m[3]=m[7]=m[11]=0, m[15]=1); falls back to Identity if singular.
    inline Mat4 InvertRigidOrAffine(const Mat4& a) noexcept {
        const Vec3 r0{ a.m[0], a.m[1], a.m[2] };
        const Vec3 r1{ a.m[4], a.m[5], a.m[6] };
        const Vec3 r2{ a.m[8], a.m[9], a.m[10] };

        const Vec3 c0  = Cross(r1, r2);
        const Vec3 c1  = Cross(r2, r0);
        const Vec3 c2  = Cross(r0, r1);
        const float det = Dot(r0, c0);
        if (std::fabs(det) < 1.0e-12f || !std::isfinite(det)) {
            return Mat4::Identity();
        }
        const float invDet = 1.0f / det;

        Mat4 inv{};
        // Inverse of upper 3x3 is (1/det) * transpose([c0; c1; c2]).
        inv.m[0]  = c0.x * invDet; inv.m[1]  = c1.x * invDet; inv.m[2]  = c2.x * invDet;
        inv.m[4]  = c0.y * invDet; inv.m[5]  = c1.y * invDet; inv.m[6]  = c2.y * invDet;
        inv.m[8]  = c0.z * invDet; inv.m[9]  = c1.z * invDet; inv.m[10] = c2.z * invDet;

        const Vec3 t{ a.m[12], a.m[13], a.m[14] };
        const Vec3 invT = TransformVec(inv, -t);
        inv.m[12] = invT.x;
        inv.m[13] = invT.y;
        inv.m[14] = invT.z;
        inv.m[15] = 1.0f;
        return inv;
    }

    /// Packs a row-vector Mat4 into transposed 48-byte GPU BoneMat3x4.
    inline constexpr BoneMat3x4 PackBone3x4(const Mat4& mat) noexcept {
        BoneMat3x4 out{};
        out.row0[0] = mat.m[0]; out.row0[1] = mat.m[4]; out.row0[2] = mat.m[8];  out.row0[3] = mat.m[12];
        out.row1[0] = mat.m[1]; out.row1[1] = mat.m[5]; out.row1[2] = mat.m[9];  out.row1[3] = mat.m[13];
        out.row2[0] = mat.m[2]; out.row2[1] = mat.m[6]; out.row2[2] = mat.m[10]; out.row2[3] = mat.m[14];
        return out;
    }

    /// Unpacks transposed 3x4 affine rows (e.g. NativeM2InstanceRecord::worldRow0..2) into row-vector Mat4.
    inline constexpr Mat4 UnpackMat3x4(const float row0[4], const float row1[4], const float row2[4]) noexcept {
        Mat4 out{};
        out.m[0]  = row0[0]; out.m[4]  = row0[1]; out.m[8]  = row0[2]; out.m[12] = row0[3];
        out.m[1]  = row1[0]; out.m[5]  = row1[1]; out.m[9]  = row1[2]; out.m[13] = row1[3];
        out.m[2]  = row2[0]; out.m[6]  = row2[1]; out.m[10] = row2[2]; out.m[14] = row2[3];
        out.m[3]  = 0.0f;    out.m[7]  = 0.0f;    out.m[11] = 0.0f;    out.m[15] = 1.0f;
        return out;
    }

} // namespace wxl::vulkan::animation

#endif
