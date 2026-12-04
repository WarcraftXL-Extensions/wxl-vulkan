# m2: the M2 / MD21 / SKIN / SKEL / .anim parser (wxl/vulkan/m2/M2Asset.hpp), pure CPU, no Vulkan. It reads the bytes it is
# given: the files come from the caller. animation/ and render/ use it.
wxl_vulkan_add_library(wxl-vulkan-m2
    SOURCES
        src/M2ModelParser.cpp
        src/M2SkinParser.cpp
        src/M2SkelAnimParser.cpp)
target_compile_definitions(wxl-vulkan-m2 PRIVATE UNICODE _UNICODE)

# Tests: tests/m2/M2AssetTest.cpp is not built here: it mounts the game's files through the host's file system
# (wxl/host/assets/FileSystem.hpp), which the WarcraftXLHost package does not carry.
