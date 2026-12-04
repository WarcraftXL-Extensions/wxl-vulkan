// Batch multithreading determinism, LOD throttling, >250-bone skeleton, and real-asset smoke tests.

#include <doctest/doctest.h>

#include "wxl/vulkan/animation/M2AnimationSystem.hpp"
#include "wxl/host/assets/FileSystem.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/host/runtime/Scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace wxl::vulkan::animation;
using namespace wxl::host::assets;
using namespace wxl::vulkan::m2;

namespace rt = wxl::host::runtime;

namespace {

    M2ModelData BuildChainModel(uint32_t boneCount) {
        M2ModelData m;
        m.sequences.resize(1);
        m.sequences[0].duration = 1000u;
        m.sequences[0].flags    = M2SequenceFlags::InlineData;
        m.bones.resize(boneCount);

        for (uint32_t i = 0u; i < boneCount; ++i) {
            M2Bone& b    = m.bones[i];
            b.parentBone = (i == 0u) ? -1 : static_cast<int16_t>(i - 1u);
            b.flags      = M2BoneFlag::Transformed;
            b.pivot[2]   = static_cast<float>(i) * 0.1f;

            // Give every 4th bone a rotation track
            if ((i & 3u) == 0u) {
                b.rotation.interpolationType = 1u;
                b.rotation.globalSequence    = -1;
                b.rotation.seqRangeOffset    = static_cast<uint32_t>(m.tracks.seqRanges.size());
                b.rotation.seqRangeCount     = 1u;
                M2TrackSeqRange r{};
                r.timeOffset  = static_cast<uint32_t>(m.tracks.timestamps.size());
                r.timeCount   = 2u;
                r.valueOffset = static_cast<uint32_t>(m.tracks.compQuatValues.size());
                r.valueCount  = 2u;
                m.tracks.timestamps.push_back(0u);
                m.tracks.timestamps.push_back(1000u);

                const Quat q0 = Quat::Identity();
                const Quat q1 = QuatFromAxisAngle({ 0.0f, 1.0f, 0.0f }, 0.25f);
                m.tracks.compQuatValues.push_back({ PackCompQuatComponent(q0.x), PackCompQuatComponent(q0.y),
                                                    PackCompQuatComponent(q0.z), PackCompQuatComponent(q0.w) });
                m.tracks.compQuatValues.push_back({ PackCompQuatComponent(q1.x), PackCompQuatComponent(q1.y),
                                                    PackCompQuatComponent(q1.z), PackCompQuatComponent(q1.w) });
                m.tracks.seqRanges.push_back(r);
            }
        }
        return m;
    }

    bool ReadDiskFile(const std::filesystem::path& p, std::vector<uint8_t>& out) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = f.tellg();
        if (sz <= 0) return false;
        out.resize(static_cast<size_t>(sz));
        f.seekg(0);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
    }

} // namespace

TEST_CASE("M2AnimationSystem: 1,000-instance MT vs ST bit-for-bit determinism & unlimited >250 bones") {
    const M2ModelData model32  = BuildChainModel(32u);
    const M2ModelData model260 = BuildChainModel(260u); // > 256 bones (tests heap scratch & no 64/75 cap)

    constexpr uint32_t   kInstances = 1000u;
    std::vector<AnimJob> jobs(kInstances);
    for (uint32_t i = 0u; i < kInstances; ++i) {
        AnimJob& j          = jobs[i];
        j.slotId            = i;
        j.model             = (i == 0u || i == 999u) ? &model260 : &model32;
        j.anim.seqIndex     = 0u;
        j.anim.timeMs       = (i * 17u) % 1000u;
        j.instanceWorld.m[12] = static_cast<float>(i % 50u) * 2.0f;
        j.instanceWorld.m[13] = static_cast<float>(i / 50u) * 2.0f;
        j.enableWindSway    = (i & 1u) != 0u;
    }

    AnimBatchParams params;
    params.enableLodThrottling = false;
    params.wind.strength       = 0.5f;
    params.wind.timeSec        = 1.25f;

    // 1. Single-threaded reference evaluation
    M2AnimationSystem     stSys;
    const AnimBatchResult stRes = stSys.EvaluateBatch(jobs, params, nullptr);
    REQUIRE(stRes.evaluatedCount == kInstances);
    REQUIRE(stRes.cachedCount == 0u);
    REQUIRE(stRes.totalBones == 2u * 260u + (kInstances - 2u) * 32u);

    std::vector<BoneMat3x4> stCopy(stRes.boneArena.begin(), stRes.boneArena.end());

    // 2. Multi-threaded evaluation through the runtime scheduler's task-set table
    rt::ThreadPlan plan;
    plan.workers = 3u;
    rt::Scheduler scheduler;
    scheduler.Start(plan, rt::IoPlan{}, 0u);

    M2AnimationSystem     mtSys;
    const auto            t0    = std::chrono::steady_clock::now();
    const AnimBatchResult mtRes = mtSys.EvaluateBatch(jobs, params, scheduler.Table());
    const double          mtMs  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    scheduler.Stop();

    REQUIRE(mtRes.totalBones == stCopy.size());
    REQUIRE(mtRes.evaluatedCount == kInstances);
    CHECK(std::memcmp(mtRes.boneArena.data(), stCopy.data(), stCopy.size() * sizeof(BoneMat3x4)) == 0);

    std::printf("[M2AnimationTest] 1,000 instances (%u bones) MT task-set table evaluated in %.2f ms (bit-exact vs ST)\n",
                mtRes.totalBones, mtMs);
    std::fflush(stdout);
}

TEST_CASE("M2AnimationSystem: the same batches with a task-set table, with a stopped table and with null") {
    const M2ModelData model = BuildChainModel(24u);

    constexpr uint32_t   kJobs = 96u;
    std::vector<AnimJob> jobs(kJobs);
    for (uint32_t i = 0u; i < kJobs; ++i) {
        jobs[i].slotId         = i;
        jobs[i].model          = &model;
        jobs[i].distanceSq     = static_cast<float>(i % 4u) * 40.0f * 40.0f;  // the three LOD rates
        jobs[i].enableWindSway = (i % 3u) == 0u;
    }

    AnimBatchParams params;
    params.enableLodThrottling = true;
    params.wind.strength       = 0.5f;
    params.wind.timeSec        = 0.75f;

    auto sameResult = [](const AnimBatchResult& a, const AnimBatchResult& b) {
        return a.totalBones == b.totalBones && a.evaluatedCount == b.evaluatedCount && a.cachedCount == b.cachedCount &&
               a.boneArena.size() == b.boneArena.size() &&
               std::memcmp(a.boneArena.data(), b.boneArena.data(), a.boneArena.size() * sizeof(BoneMat3x4)) == 0 &&
               std::equal(a.jobBoneOffsets.begin(), a.jobBoneOffsets.end(), b.jobBoneOffsets.begin(), b.jobBoneOffsets.end());
    };
    auto setFrame = [&](uint64_t frame) {
        params.frameIndex = frame;
        for (uint32_t i = 0u; i < kJobs; ++i) jobs[i].anim.timeMs = static_cast<uint32_t>((i * 13u + frame * 50u) % 1000u);
    };

    rt::ThreadPlan plan;
    plan.workers = 3u;
    rt::Scheduler scheduler;
    scheduler.Start(plan, rt::IoPlan{}, 0u);
    const WXL_HostSchedulerApi* table = scheduler.Table();
    REQUIRE(table != nullptr);
    REQUIRE(table->GetWorkerCount() == 3u);

    // The poses cached from one frame to the next (LOD throttling) agree as well.
    M2AnimationSystem withNull;
    M2AnimationSystem withTable;
    for (uint64_t frame = 0u; frame < 6u; ++frame) {
        setFrame(frame);
        const AnimBatchResult viaNull  = withNull.EvaluateBatch(jobs, params, nullptr);
        const AnimBatchResult viaTable = withTable.EvaluateBatch(jobs, params, table);
        INFO("frame ", frame);
        CHECK(viaTable.totalBones == 24u * kJobs);
        CHECK(sameResult(viaNull, viaTable));
    }

    // A table of a scheduler that stopped has no workers: the batch runs on the calling thread, with the same result.
    scheduler.Stop();
    CHECK(table->GetWorkerCount() == 0u);
    setFrame(0u);
    M2AnimationSystem freshNull;
    M2AnimationSystem afterStop;
    const AnimBatchResult viaNull = freshNull.EvaluateBatch(jobs, params, nullptr);
    CHECK(sameResult(viaNull, afterStop.EvaluateBatch(jobs, params, table)));
}

TEST_CASE("M2AnimationSystem: Distance-based Animation LOD throttling (rate 1 / 2 / 4) & pose caching") {
    const M2ModelData model = BuildChainModel(16u);
    M2AnimationSystem sys;

    // 3 slots: slot 0 at 10 yd (rate 1), slot 1 at 60 yd (rate 2), slot 2 at 120 yd (rate 4)
    std::vector<AnimJob> jobs(3);
    jobs[0].slotId = 0u; jobs[0].model = &model; jobs[0].distanceSq = 10.0f * 10.0f;
    jobs[1].slotId = 1u; jobs[1].model = &model; jobs[1].distanceSq = 60.0f * 60.0f;
    jobs[2].slotId = 2u; jobs[2].model = &model; jobs[2].distanceSq = 120.0f * 120.0f;

    AnimBatchParams params;
    params.enableLodThrottling = true;

    // Frame 0: cold cache -> all 3 must evaluate!
    params.frameIndex = 0u;
    const AnimBatchResult r0 = sys.EvaluateBatch(jobs, params, nullptr);
    CHECK(r0.evaluatedCount == 3u);
    CHECK(r0.cachedCount == 0u);
    CHECK(sys.CachedSlotCount() == 3u);

    // Run 8 consecutive frames and count evaluations vs cache hits:
    //   slot 0 (<45 yd): 8/8 evals
    //   slot 1 (60 yd):  4/8 evals
    //   slot 2 (120 yd): 2/8 evals
    //   total over 8 frames = 14 evals, 10 cached!
    uint32_t totalEval   = 0u;
    uint32_t totalCached = 0u;
    for (uint64_t f = 1u; f <= 8u; ++f) {
        params.frameIndex = f;
        for (AnimJob& j : jobs) {
            j.anim.timeMs = static_cast<uint32_t>(f * 50u);
        }
        const AnimBatchResult rf = sys.EvaluateBatch(jobs, params, nullptr);
        totalEval += rf.evaluatedCount;
        totalCached += rf.cachedCount;
        CHECK(rf.totalBones == 48u);
    }
    CHECK(totalEval == 14u);
    CHECK(totalCached == 10u);

    sys.EvictSlot(1u);
    CHECK(sys.CachedSlotCount() == 2u);
    sys.ClearCache();
    CHECK(sys.CachedSlotCount() == 0u);
}

TEST_CASE("M2AnimationSystem: Real-asset smoke test on loose .m2 / .skel if present") {
    const char* envGame = std::getenv("WXL_HOST_TEST_GAME");
    const std::filesystem::path dataRoot =
        (envGame && envGame[0]) ? (std::filesystem::path(envGame) / "Data")
                                : std::filesystem::path();
    std::error_code             ec;
    if (!std::filesystem::exists(dataRoot, ec)) {
        MESSAGE("Skipping real-asset animation smoke test (set WXL_HOST_TEST_GAME to run)");
        return;
    }

    std::vector<std::filesystem::path> m2Files;
    std::vector<std::filesystem::path> skelFiles;
    for (auto it = std::filesystem::recursive_directory_iterator(dataRoot, ec);
         it != std::filesystem::recursive_directory_iterator() && (m2Files.size() < 12u || skelFiles.size() < 6u);
         it.increment(ec)) {
        if (ec || !it->is_regular_file(ec)) continue;
        std::string ext = it->path().extension().string();
        for (char& c : ext) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (ext == ".m2" && m2Files.size() < 12u) {
            m2Files.push_back(it->path());
        } else if (ext == ".skel" && skelFiles.size() < 6u) {
            skelFiles.push_back(it->path());
        }
    }

    std::vector<uint8_t> bytes;
    std::string          err;
    uint32_t             evaluatedModels = 0u;
    uint32_t             evaluatedSkels  = 0u;
    uint32_t             maxBones        = 0u;

    for (const auto& p : m2Files) {
        if (!ReadDiskFile(p, bytes)) continue;
        M2ModelData m;
        if (!ParseM2(bytes, m, err) || m.bones.empty()) continue;

        SkeletonEvalInput in;
        in.model             = &m;
        in.anim.timeMs       = 350u;
        in.anim.globalTimeMs = 350u;
        std::vector<Mat4>       mats(m.bones.size());
        std::vector<BoneMat3x4> gpu(m.bones.size());
        REQUIRE(EvaluateSkeleton(in, mats, gpu) == m.bones.size());
        for (const BoneMat3x4& b : gpu) {
            CHECK(std::isfinite(b.row0[0]));
            CHECK(std::isfinite(b.row1[1]));
            CHECK(std::isfinite(b.row2[2]));
        }
        maxBones = (std::max)(maxBones, static_cast<uint32_t>(m.bones.size()));
        ++evaluatedModels;
    }

    for (const auto& p : skelFiles) {
        if (!ReadDiskFile(p, bytes)) continue;
        M2SkeletonData sk;
        if (!ParseM2Skel(bytes, sk, err) || sk.bones.empty()) continue;

        SkeletonEvalInput in;
        in.skeleton          = &sk;
        in.anim.timeMs       = 350u;
        in.anim.globalTimeMs = 350u;
        std::vector<Mat4>       mats(sk.bones.size());
        std::vector<BoneMat3x4> gpu(sk.bones.size());
        REQUIRE(EvaluateSkeleton(in, mats, gpu) == sk.bones.size());
        for (const BoneMat3x4& b : gpu) {
            CHECK(std::isfinite(b.row0[0]));
            CHECK(std::isfinite(b.row1[1]));
            CHECK(std::isfinite(b.row2[2]));
        }
        maxBones = (std::max)(maxBones, static_cast<uint32_t>(sk.bones.size()));
        ++evaluatedSkels;
    }

    // If loose folders had no .skel files, mount Data via FileSystem to exercise real 252-bone HD .skel assets.
    if (evaluatedSkels == 0u) {
        MountOptions opt;
        opt.dataFolder = dataRoot;
        if (auto mounted = FileSystem::Mount(opt, 4, {})) {
            const FileSystem&        fs = *mounted.value();
            std::vector<std::string> archSkels;
            fs.Enumerate("*.skel", [&](std::string_view p, const FileInfo& info) {
                if (archSkels.size() < 4u && info.size >= (10u << 20)) {
                    archSkels.emplace_back(p);
                }
            });
            for (const std::string& p : archSkels) {
                auto data = fs.Read(p);
                if (!data) continue;
                const auto span = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(data.value().data()), data.value().size());
                M2SkeletonData sk;
                if (!ParseM2Skel(span, sk, err) || sk.bones.empty()) continue;

                SkeletonEvalInput in;
                in.skeleton          = &sk;
                in.anim.timeMs       = 350u;
                in.anim.globalTimeMs = 350u;
                std::vector<Mat4>       mats(sk.bones.size());
                std::vector<BoneMat3x4> gpu(sk.bones.size());
                REQUIRE(EvaluateSkeleton(in, mats, gpu) == sk.bones.size());
                for (const BoneMat3x4& b : gpu) {
                    CHECK(std::isfinite(b.row0[0]));
                    CHECK(std::isfinite(b.row1[1]));
                    CHECK(std::isfinite(b.row2[2]));
                }
                maxBones = (std::max)(maxBones, static_cast<uint32_t>(sk.bones.size()));
                ++evaluatedSkels;
            }
        }
    }

    std::printf("[M2AnimationTest] Real-asset smoke: %u M2 + %u SKEL evaluated cleanly (maxBones=%u)\n",
                evaluatedModels, evaluatedSkels, maxBones);
    std::fflush(stdout);
}
