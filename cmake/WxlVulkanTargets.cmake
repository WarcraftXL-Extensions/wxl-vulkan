# Functions shared by the repository's targets: compiler options, module libraries, tests.
#
# Two compilers: MSVC and clang for mingw-w64 (build.sh, the toolchains of cmake/toolchain and of the SDK). Each MSVC
# option has its clang equivalent below.

# wxl_vulkan_arch_flags(<out> <sse42|avx2|avx512>): the options that let a unit use an instruction set above the
# base (SSE2). With clang, each level names the features the host's kernels dispatch checks for it.
function(wxl_vulkan_arch_flags out level)
    if(MSVC)
        set(flags_sse42 /arch:SSE4.2)
        set(flags_avx2 /arch:AVX2)
        set(flags_avx512 /arch:AVX512)
    else()
        set(flags_sse42 -msse4.2 -mpopcnt)
        set(flags_avx2 ${flags_sse42} -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mmovbe -mf16c)
        set(flags_avx512 ${flags_avx2} -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl)
    endif()
    if(NOT DEFINED flags_${level})
        message(FATAL_ERROR "wxl_vulkan_arch_flags: unknown level ${level}")
    endif()
    set(${out} ${flags_${level}} PARENT_SCOPE)
endfunction()

# wxl_vulkan_wide_main(<target>): a program whose entry is wmain. MSVC finds it alone; mingw-w64 starts it with -municode.
function(wxl_vulkan_wide_main target)
    if(NOT MSVC)
        target_link_options(${target} PRIVATE -municode)
    endif()
endfunction()

# wxl_vulkan_ms_asm(<target>): code with MSVC's x86 assembly (__asm blocks, __declspec(naked) stubs). clang reads it
# with the options the SDK gives extensions (wxl_compile_options); MSVC needs none.
function(wxl_vulkan_ms_asm target)
    if(NOT MSVC)
        target_compile_options(${target} PRIVATE -fms-extensions -fasm-blocks)
    endif()
endfunction()

# Options for all our own code (not the dependencies of deps/).
function(wxl_vulkan_target_options target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "STANDARD" "")
    if(NOT arg_STANDARD)
        set(arg_STANDARD 23)
    endif()
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD ${arg_STANDARD}
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus /Zc:preprocessor /EHsc)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -finput-charset=UTF-8 -fexec-charset=UTF-8)
        # No a * b + c fused into one rounding, as MSVC without /fp:contract: the kernels' variants give the same bits
        # (their units also say #pragma fp_contract(off), which clang does not read).
        target_compile_options(${target} PRIVATE -ffp-contract=off)
        # SSE2 floats in x86, MSVC's default there (/arch:SSE2); x64 always has them.
        if(WXL_VULKAN_ARCH STREQUAL "x86")
            target_compile_options(${target} PRIVATE -msse2 -mfpmath=sse)
        endif()
        # The C++ runtime linked in, as MSVC's MultiThreaded does: the programs run beside no libc++ DLL.
        target_link_options(${target} PRIVATE -static)
    endif()
    target_compile_definitions(${target} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
endfunction()

# wxl_vulkan_add_library(<name> [SOURCES ...] [LINK ...]): a module library, <module>/{include,src}.
function(wxl_vulkan_add_library name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LINK")
    add_library(${name} STATIC ${arg_SOURCES})
    target_include_directories(${name} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(${name} PUBLIC ${arg_LINK})
    wxl_vulkan_target_options(${name})
endfunction()

# wxl_vulkan_add_test(<name> SOURCES ... [LINK ...] [STANDARD 20|23]): a test executable run by ctest.
function(wxl_vulkan_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "STANDARD" "SOURCES;LINK")
    add_executable(${name} ${arg_SOURCES})
    target_link_libraries(${name} PRIVATE ${arg_LINK})
    if(arg_STANDARD)
        wxl_vulkan_target_options(${name} STANDARD ${arg_STANDARD})
    else()
        wxl_vulkan_target_options(${name})
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()
