# Vendored third-party libraries (deps/README.md), as targets. doctest exists in both trees; the others only in the x64
# tree (the renderer, the plugin, the tools and the tests).

# --- Header-only, both architectures -------------------------------------------------------------------
add_library(wxl-vulkan-dep-doctest INTERFACE)
target_include_directories(wxl-vulkan-dep-doctest SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/doctest")
# Test cases get unique names through __COUNTER__: clang 22 and later otherwise fall back to the line number, and
# cases at the same line of two included .inl files clash.
target_compile_definitions(wxl-vulkan-dep-doctest INTERFACE DOCTEST_COUNTER=__COUNTER__)

if(NOT WXL_VULKAN_ARCH STREQUAL "x64")
    return()
endif()

add_library(wxl-vulkan-dep-unordered-dense INTERFACE)
target_include_directories(wxl-vulkan-dep-unordered-dense SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/unordered_dense/include")

# EnTT: ECS registry (sparse-sets, 20-bit index + 12-bit version 32-bit entities matching wxl::host::protocol::Handle).
add_library(wxl-vulkan-dep-entt INTERFACE)
target_include_directories(wxl-vulkan-dep-entt SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/entt/include")

# --- Compiled, x64 only -------------------------------------------------------------------------------
function(wxl_vulkan_dep_options target)
    set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    wxl_vulkan_arch_flags(arch sse42)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W0 ${arch})
    else()
        target_compile_options(${target} PRIVATE -w ${arch})
    endif()
endfunction()

# C sources (volk).
enable_language(C)

# Vulkan: the headers, volk (the loader found at run time: the plugin starts on a machine without Vulkan and says so) and the
# Vulkan Memory Allocator, pinned to tested releases.
add_library(wxl-vulkan-dep-vulkan-headers INTERFACE)
target_include_directories(wxl-vulkan-dep-vulkan-headers SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/Vulkan-Headers/include")
target_compile_definitions(wxl-vulkan-dep-vulkan-headers INTERFACE VK_USE_PLATFORM_WIN32_KHR)

add_library(wxl-vulkan-dep-volk STATIC volk/volk.c)
target_include_directories(wxl-vulkan-dep-volk SYSTEM PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/volk")
target_link_libraries(wxl-vulkan-dep-volk PUBLIC wxl-vulkan-dep-vulkan-headers)
target_compile_definitions(wxl-vulkan-dep-volk PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
# Device entry points live in each device's table (volk's VolkDeviceTable): their global prototypes are hidden from
# our code, so calling one by mistake does not compile (a global device call crashes).
target_compile_definitions(wxl-vulkan-dep-volk INTERFACE VOLK_NO_DEVICE_PROTOTYPES)
wxl_vulkan_dep_options(wxl-vulkan-dep-volk)

add_library(wxl-vulkan-dep-vma INTERFACE)
target_include_directories(wxl-vulkan-dep-vma SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/VulkanMemoryAllocator/include")
target_link_libraries(wxl-vulkan-dep-vma INTERFACE wxl-vulkan-dep-volk)

add_library(wxl-vulkan-dep-spirv-headers INTERFACE)
target_include_directories(wxl-vulkan-dep-spirv-headers SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers/include")

# StormLib: the game's MPQ archives, read only, for wxl-vulkan-mpq (the offline tools and the tests, never the plugin).
# Built with UNICODE: archive paths are wide strings. __STORMLIB_NO_STATIC_LINK__ keeps StormLib.h from naming its own
# prebuilt library to MSVC's linker.
file(GLOB_RECURSE wxl_vulkan_stormlib_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/StormLib/src/*.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/StormLib/src/*.cpp")
add_library(wxl-vulkan-dep-stormlib STATIC ${wxl_vulkan_stormlib_sources})
target_include_directories(wxl-vulkan-dep-stormlib SYSTEM PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/StormLib/src")
target_compile_definitions(wxl-vulkan-dep-stormlib PRIVATE _7ZIP_ST BZ_STRICT_ANSI _CRT_SECURE_NO_WARNINGS UNICODE _UNICODE)
target_compile_definitions(wxl-vulkan-dep-stormlib PUBLIC __STORMLIB_NO_STATIC_LINK__)
target_link_libraries(wxl-vulkan-dep-stormlib PUBLIC wininet)
set_target_properties(wxl-vulkan-dep-stormlib PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
wxl_vulkan_dep_options(wxl-vulkan-dep-stormlib)
