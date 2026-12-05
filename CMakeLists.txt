# wxl-vulkan: the Vulkan side of the WarcraftXL host, an x64 host plugin and an x86 WarcraftXL extension, in one repository.
#
# A build tree targets only one architecture:
#   x64 -> the M2 parser (m2/), world/, animation/, the renderer (render/), the host plugin wxl-host-vulkan64 (plugin/),
#          the tools, the archive reader of the tools and the tests (tools/mpq/), and their tests;
#   x86 -> the extension wxl-vulkan (extension/) and its tests.
# build.sh builds both from Linux (clang for mingw-w64: cmake/toolchain/mingw-x86_64.cmake and the SDK's mingw-i686.cmake).
# The host is reached only through its installed package WarcraftXLHost; the x86 tree also needs the WarcraftXL SDK.
cmake_minimum_required(VERSION 3.25)
project(wxl-vulkan VERSION 1.2.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(WxlVulkanTargets)

if(NOT MSVC AND NOT (MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"))
    message(FATAL_ERROR "wxl-vulkan is built with MSVC or clang for mingw-w64 (build.sh).")
endif()

if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(WXL_VULKAN_ARCH x64)
elseif(CMAKE_SIZEOF_VOID_P EQUAL 4)
    set(WXL_VULKAN_ARCH x86)
else()
    message(FATAL_ERROR "unknown architecture (CMAKE_SIZEOF_VOID_P=${CMAKE_SIZEOF_VOID_P})")
endif()
message(STATUS "wxl-vulkan: ${WXL_VULKAN_ARCH} tree")

# The host's package (wxl_docs: host/package.md): protocol, capture, kernels and, in x86, settings.
find_package(WarcraftXLHost 1.2 CONFIG REQUIRED)

# The SDK's self-contained M2 contracts (wxl/m2: the draw tag and the skin sheet recipe the model extension hands over),
# read by both trees; headers only, nothing of the SDK's x86 runtime.
find_path(WXL_VULKAN_SDK_INCLUDE_DIR wxl/m2/SkinSheetRecipe.hpp DOC "The WarcraftXL SDK's include folder")
if(NOT WXL_VULKAN_SDK_INCLUDE_DIR)
    message(FATAL_ERROR "wxl-vulkan: the WarcraftXL SDK's headers are missing (WXL_VULKAN_SDK_INCLUDE_DIR, or the SDK prefix on CMAKE_PREFIX_PATH)")
endif()
add_library(wxl-vulkan-sdk-contracts INTERFACE)
target_include_directories(wxl-vulkan-sdk-contracts SYSTEM INTERFACE "${WXL_VULKAN_SDK_INCLUDE_DIR}")

# A DLL is named after its target with every compiler: the host loads wxl-host-vulkan64.dll by that name, where
# mingw-w64 would write libwxl-host-vulkan64.dll.
set(CMAKE_SHARED_LIBRARY_PREFIX "")

enable_testing()

add_subdirectory(deps)

# The x64 tree the x86 tree's shared-image test uses (configure and build x64 first). Its programs sit in a Release
# folder with a multi-config generator (Visual Studio), directly in their folder otherwise (Ninja).
set(WXL_VULKAN_X64_BUILD_DIR "${CMAKE_SOURCE_DIR}/build/x64" CACHE PATH "The x64 tree's build folder, for the x86 tests")
get_property(wxl_vulkan_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(wxl_vulkan_multi_config)
    set(wxl_vulkan_x64_config "/Release")
else()
    set(wxl_vulkan_x64_config "")
endif()

if(WXL_VULKAN_ARCH STREQUAL "x64")
    add_subdirectory(tools/mpq)
    add_subdirectory(m2)
    add_subdirectory(world)
    add_subdirectory(animation)
    add_subdirectory(render)
    add_subdirectory(plugin)
else()
    add_subdirectory(extension)
endif()

add_subdirectory(tests)
