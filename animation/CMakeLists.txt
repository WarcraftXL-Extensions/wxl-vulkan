# animation: native x64 multithreaded M2 animation engine.
# Pure CPU (zero Vulkan/render dependency): M2 math & GPU BoneMat3x4 ABI, track evaluation (inline & external .anim,
# global sequences, alias resolution, smoothstep cross-fades), full unlimited-bone skeleton hierarchy solver
# (IgnoreParent*, Spherical/Cylindrical billboards, FaceBones/Follow overrides, procedural wind sway),
# PFDC physics/pendulum chain solver, and lock-free batch animation system over the host scheduler table with distance LOD throttling.

wxl_vulkan_add_library(wxl-vulkan-animation
    SOURCES
        src/M2TrackEval.cpp
        src/M2MaterialEval.cpp
        src/M2SkeletonSolver.cpp
        src/M2PhysicsSolver.cpp
        src/M2AnimationSystem.cpp
    LINK
        wxl-vulkan-m2
        wxl-vulkan-dep-unordered-dense
        WarcraftXLHost::protocol)
target_compile_definitions(wxl-vulkan-animation PRIVATE UNICODE _UNICODE)

# tests/animation/M2AnimationBatchTest.cpp is not built here: it starts the host's runtime scheduler
# (wxl/host/runtime/Scheduler.hpp) and mounts the game's files through the host's file system
# (wxl/host/assets/FileSystem.hpp), which the WarcraftXLHost package does not carry.
wxl_vulkan_add_test(wxl-vulkan-animation-tests
    SOURCES
        ${PROJECT_SOURCE_DIR}/tests/animation/M2AnimationTest.cpp
    LINK
        wxl-vulkan-animation
        wxl-vulkan-dep-doctest)
target_compile_definitions(wxl-vulkan-animation-tests PRIVATE UNICODE _UNICODE)
