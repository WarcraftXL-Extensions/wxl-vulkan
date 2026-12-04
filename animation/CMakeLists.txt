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

# The batch tests run their task sets on the tests' own scheduler table (tests/support/ThreadScheduler.hpp). The engine
# on the game's own files and archives (WXL_HOST_TEST_GAME, build.sh --wow) is skipped (exit code 77) without them.
wxl_vulkan_add_test(wxl-vulkan-animation-tests
    SOURCES
        ${PROJECT_SOURCE_DIR}/tests/animation/M2AnimationTest.cpp
        ${PROJECT_SOURCE_DIR}/tests/animation/M2AnimationBatchTest.cpp
    LINK
        wxl-vulkan-animation
        wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-animation-tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_compile_definitions(wxl-vulkan-animation-tests PRIVATE UNICODE _UNICODE)
wxl_vulkan_add_test(wxl-vulkan-animation-game-data-tests
    SOURCES
        ${PROJECT_SOURCE_DIR}/tests/animation/M2AnimationGameDataTest.cpp
    LINK
        wxl-vulkan-animation
        wxl-vulkan-mpq
        wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-animation-game-data-tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_compile_definitions(wxl-vulkan-animation-game-data-tests PRIVATE UNICODE _UNICODE)
set_tests_properties(wxl-vulkan-animation-game-data-tests PROPERTIES SKIP_RETURN_CODE 77)
