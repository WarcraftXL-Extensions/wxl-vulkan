# world: EnTT-backed ECS registry with 32-bit generational handles matching wxl::host::protocol::Handle (20-bit index +
# 12-bit generation), parent->child Attachment hierarchy, batched x86->x64 command ingestion, and 64-byte aligned
# BoundsSoA ready for SIMD culling.

wxl_vulkan_add_library(wxl-vulkan-world
    SOURCES
        src/WorldRegistry.cpp
        src/Culling.cpp
        src/AdtAlphaMap.cpp
        src/AdtMesh.cpp
        src/AdtSynthetic.cpp
        src/AdtTile.cpp
    LINK
        wxl-vulkan-dep-entt
        WarcraftXLHost::kernels
        WarcraftXLHost::protocol)
target_compile_definitions(wxl-vulkan-world PRIVATE UNICODE _UNICODE)

# The culling tests run their task sets on the tests' own scheduler table (tests/support/ThreadScheduler.hpp).
wxl_vulkan_add_test(wxl-vulkan-world-tests
    SOURCES
        ${PROJECT_SOURCE_DIR}/tests/world/WorldRegistryTest.cpp
        ${PROJECT_SOURCE_DIR}/tests/world/AdtTileTest.cpp
        ${PROJECT_SOURCE_DIR}/tests/world/CullingTest.cpp
        ${PROJECT_SOURCE_DIR}/tests/world/CullingParallelTest.cpp
    LINK wxl-vulkan-world wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-world-tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
