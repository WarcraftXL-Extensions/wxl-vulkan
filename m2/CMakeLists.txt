# m2: the M2 / MD21 / SKIN / SKEL / .anim parser (wxl/vulkan/m2/M2Asset.hpp), pure CPU, no Vulkan. It reads the bytes it is
# given: the files come from the caller. animation/ and render/ use it.
wxl_vulkan_add_library(wxl-vulkan-m2
    SOURCES
        src/M2ModelParser.cpp
        src/M2SkinParser.cpp
        src/M2SkelAnimParser.cpp)
target_compile_definitions(wxl-vulkan-m2 PRIVATE UNICODE _UNICODE)

# Tests: the parser on synthetic files; then on the game's own files and archives (WXL_HOST_TEST_GAME, build.sh --wow),
# skipped (exit code 77) without them.
wxl_vulkan_add_test(wxl-vulkan-m2-tests
    SOURCES ${PROJECT_SOURCE_DIR}/tests/m2/M2AssetTest.cpp
    LINK wxl-vulkan-m2 wxl-vulkan-dep-doctest)
wxl_vulkan_add_test(wxl-vulkan-m2-game-data-tests
    SOURCES ${PROJECT_SOURCE_DIR}/tests/m2/M2AssetGameDataTest.cpp
    LINK wxl-vulkan-m2 wxl-vulkan-mpq wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-m2-game-data-tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
set_tests_properties(wxl-vulkan-m2-game-data-tests PROPERTIES SKIP_RETURN_CODE 77)
