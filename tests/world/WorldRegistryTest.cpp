// Unit & performance tests for world:
// verifies 32-bit generational handles (Handle{0} null, stale rejection), multi-level parent->child
// Attachment hierarchies & cycle rejection, 64-byte aligned BoundsSoA sync, batched EntityCommand ingestion,
// and 50,000-entity create/update/destroy throughput.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/world/Commands.hpp"
#include "wxl/vulkan/world/WorldRegistry.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace wxl::vulkan::world;

TEST_CASE("32-bit generational handles keep 0 strictly null and reject stale handles") {
    WorldRegistry world;
    CHECK(!world.Alive(kNullEntity));
    CHECK(world.AliveCount() == 0u);

    const EntityHandle e1 = world.Create();
    CHECK(!IsNull(e1));
    CHECK(HandleIndex(e1) != 0u);
    CHECK(world.Alive(e1));
    CHECK(world.AliveCount() == 1u);

    CHECK(world.Destroy(e1));
    CHECK(!world.Alive(e1));
    CHECK(world.AliveCount() == 0u);
    CHECK(!world.Destroy(e1)); // double destroy cleanly rejected

    // Recycled slot increments generation so the old handle stays invalid.
    const EntityHandle e2 = world.Create();
    CHECK(world.Alive(e2));
    CHECK(!world.Alive(e1));
    CHECK(e2 != e1);
    CHECK(HandleIndex(e2) == HandleIndex(e1));
    CHECK(HandleGeneration(e2) != HandleGeneration(e1));
}

TEST_CASE("parent -> child -> grandchild Attachment propagates world transforms and guards against cycles") {
    WorldRegistry world;
    const EntityHandle mount  = world.Create();
    const EntityHandle player = world.Create();
    const EntityHandle weapon = world.Create();

    const float pMount[3]  = { 100.0f, 200.0f, 50.0f };
    const float pPlayer[3] = {   0.0f,   0.0f,  2.5f };
    const float pWeapon[3] = {   1.0f,   0.0f,  1.2f };
    const float qIdent[4]  = { 0.0f, 0.0f, 0.0f, 1.0f };
    const float sOne[3]    = { 1.0f, 1.0f, 1.0f };

    CHECK(world.SetTransform(mount, pMount, qIdent, sOne));
    CHECK(world.SetTransform(player, pPlayer, qIdent, sOne));
    CHECK(world.SetTransform(weapon, pWeapon, qIdent, sOne));

    // Attach mount -> player -> weapon
    CHECK(world.SetAttachment(player, mount, 0));
    CHECK(world.SetAttachment(weapon, player, 1));

    // Self-attach and cycle attempts must be rejected cleanly.
    CHECK(!world.SetAttachment(mount, mount, 0));
    CHECK(!world.SetAttachment(mount, weapon, 0));
    CHECK(!world.SetAttachment(mount, player, 0));

    CHECK(world.TryGet<Attachment>(player)->depth == 1u);
    CHECK(world.TryGet<Attachment>(weapon)->depth == 2u);
    CHECK((world.TryGet<Visibility>(weapon)->flags & VisibilityBits::Attached) != 0u);

    const WorldUpdateStats st = world.UpdateWorldTransforms(false);
    CHECK(st.rootsUpdated == 1u);
    CHECK(st.attachedUpdated == 2u);
    CHECK(st.maxDepthSeen == 2u);

    const Transform* wWeapon = world.TryGet<Transform>(weapon);
    REQUIRE(wWeapon != nullptr);
    CHECK(wWeapon->world[12] == doctest::Approx(101.0f));
    CHECK(wWeapon->world[13] == doctest::Approx(200.0f));
    CHECK(wWeapon->world[14] == doctest::Approx(53.7f));

    // Destroying the mount detaches the player cleanly and keeps weapon attached to player at depth 1.
    CHECK(world.Destroy(mount));
    CHECK(world.TryGet<Attachment>(player) == nullptr);
    REQUIRE(world.TryGet<Attachment>(weapon) != nullptr);
    CHECK(world.TryGet<Attachment>(weapon)->depth == 1u);
}

TEST_CASE("BoundsSoA is 64-byte aligned, tracks root bounds accurately, and excludes attached children") {
    WorldRegistry world;
    const EntityHandle tree   = world.Create();
    const EntityHandle player = world.Create();
    const EntityHandle sword  = world.Create();

    const float qIdent[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    const float sTwo[3]   = { 2.0f, 2.0f, 2.0f };
    const float sOne[3]   = { 1.0f, 1.0f, 1.0f };
    const float pTree[3]  = { 10.0f, -20.0f, 5.0f };
    const float pPlay[3]  = { 30.0f,  40.0f, 1.0f };
    const float pZero[3]  = {  0.0f,   0.0f, 0.0f };
    const float mn[3]     = { -1.0f, -1.0f, 0.0f };
    const float mx[3]     = {  1.0f,  1.0f, 3.0f };

    world.SetTransform(tree, pTree, qIdent, sTwo);
    world.SetLocalBounds(tree, mn, mx);
    world.SetTransform(player, pPlay, qIdent, sOne);
    world.SetLocalBounds(player, mn, mx);
    world.SetTransform(sword, pZero, qIdent, sOne);
    world.SetLocalBounds(sword, mn, mx);
    CHECK(world.SetAttachment(sword, player, 1));

    const WorldUpdateStats st = world.UpdateWorldTransforms(true);
    CHECK(st.boundsSynced == 2u); // tree + player only; attached sword inherits root visibility

    const BoundsSoA& soa = world.CullBounds();
    CHECK(soa.Count() == 2u);
    CHECK((reinterpret_cast<uintptr_t>(soa.minX.data()) & 63u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(soa.maxZ.data()) & 63u) == 0u);

    const WorldBounds* tb = world.TryGet<WorldBounds>(tree);
    REQUIRE(tb != nullptr);
    CHECK(tb->min[0] == doctest::Approx(8.0f));
    CHECK(tb->max[0] == doctest::Approx(12.0f));
    CHECK(tb->min[2] == doctest::Approx(5.0f));
    CHECK(tb->max[2] == doctest::Approx(11.0f));
}

TEST_CASE("ApplyCommands ingests batched cross-arch POD commands cleanly") {
    WorldRegistry world;
    const EntityHandle lamp = world.Create();

    const EntityCommand cmds[] = {
        MakeTransformCmd(lamp, 12.0f, 34.0f, 56.0f),
        MakeLocalBoundsCmd(lamp, -0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f),
        MakeAssetCmd(lamp, 1234567ull, static_cast<uint32_t>(AssetKind::Light), 0),
        MakePointLightCmd(lamp, 1.0f, 0.7f, 0.3f, 2.5f, 32.0f),
        MakeVisibilityCmd(lamp, VisibilityBits::Visible | VisibilityBits::Static, 0.9f),
    };

    CHECK(world.ApplyCommands(cmds) == 5u);
    world.UpdateWorldTransforms(true);

    const PointLight* pl = world.TryGet<PointLight>(lamp);
    REQUIRE(pl != nullptr);
    CHECK(pl->intensity == doctest::Approx(2.5f));
    CHECK(pl->radius == doctest::Approx(32.0f));
    CHECK(world.TryGet<AssetRef>(lamp)->assetId == 1234567ull);
    CHECK(world.TryGet<Transform>(lamp)->world[14] == doctest::Approx(56.0f));

    const EntityCommand destroyBatch[] = { MakeDestroyCmd(lamp) };
    CHECK(world.ApplyCommands(destroyBatch) == 1u);
    CHECK(!world.Alive(lamp));
}

TEST_CASE("50,000 entities create, transform + BoundsSoA update, and destroy cleanly") {
    constexpr uint32_t kCount = 50000u;
    WorldRegistry world;
    world.Reserve(kCount);

    std::vector<EntityHandle> handles;
    handles.reserve(kCount);

    const float qIdent[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    const float sOne[3]   = { 1.0f, 1.0f, 1.0f };
    const float mn[3]     = { -1.0f, -1.0f, -1.0f };
    const float mx[3]     = {  1.0f,  1.0f,  1.0f };

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < kCount; ++i) {
        const EntityHandle e = world.Create();
        const float pos[3] = { static_cast<float>(i & 255u), static_cast<float>(i >> 8u), 0.0f };
        world.SetTransform(e, pos, qIdent, sOne);
        world.SetLocalBounds(e, mn, mx);
        handles.push_back(e);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const WorldUpdateStats st = world.UpdateWorldTransforms(true);
    const auto t2 = std::chrono::steady_clock::now();
    for (EntityHandle e : handles) {
        world.Destroy(e);
    }
    const auto t3 = std::chrono::steady_clock::now();

    const double createMs  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double updateMs  = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double destroyMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("wxl-vulkan-world-tests (50k entities): create=%.2f ms, update+SoA=%.2f ms, destroy=%.2f ms\n",
                createMs, updateMs, destroyMs);

    CHECK(st.rootsUpdated == kCount);
    CHECK(st.boundsSynced == kCount);
    CHECK(world.AliveCount() == 0u);
}
