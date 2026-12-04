# The native programs of an extension: every *.hlsl of a folder is compiled by DXC to SPIR-V
# (SM 6.6, the flags of Hlsl.cmake) at build time and written as FILES to
#     <build>/Extensions/<extension>/shaders/<name>.spv
# the layout the game's Extensions folder has: copy the folder to install. Nothing is embedded in a DLL and no
# compiler runs when the game does. wxl/vulkan/render/native/NativeShaders.hpp finds them by "<extension>/<name>".
#
# A file holds one program per stage it defines, found by the definition of its entry point:
#     PsMain(  pixel program   -> <name>.spv        (the usual one: run over a full-screen triangle)
#     VsMain(  vertex program  -> <name>.vs.spv
#     CsMain(  compute program -> <name>.cs.spv
# <name> is the file's name without its extension: letters, digits and underscores only. wxl-host-shaderc
# (render/tools/ShaderCompilerMain.cpp) applies the same rule and the same flags, so that a file it writes is the file this
# builds.
#
# Each file is also checked by spirv-val (the Vulkan SDK's, --target-env vulkan1.3) by a ctest test when the SDK has one.
#
#   wxl_vulkan_add_native_shaders(<target> EXTENSION <extension> DIRECTORY <dir> [INCLUDES <dirs>] [DEPENDS <files>])
#
# <target> is an ALL target that builds the files. Sets WXL_VULKAN_NATIVE_SHADER_ROOT (<build>/Extensions) and
# WXL_VULKAN_NATIVE_SPIRV_FILES in the caller's scope.

include(${CMAKE_CURRENT_LIST_DIR}/Hlsl.cmake)

find_program(WXL_VULKAN_SPIRV_VAL NAMES spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" NO_CACHE)

function(wxl_vulkan_add_native_shaders target)
    cmake_parse_arguments(ARG "" "DIRECTORY;EXTENSION" "INCLUDES;DEPENDS" ${ARGN})
    if(NOT ARG_EXTENSION)
        message(FATAL_ERROR "wxl_vulkan_add_native_shaders: EXTENSION is required")
    endif()
    file(GLOB sources CONFIGURE_DEPENDS "${ARG_DIRECTORY}/*.hlsl")
    list(SORT sources)

    set(root "${CMAKE_BINARY_DIR}/Extensions")
    set(directory "${root}/${ARG_EXTENSION}/shaders")
    file(MAKE_DIRECTORY "${directory}")

    set(include_flags "")
    foreach(inc IN LISTS ARG_INCLUDES)
        get_filename_component(inc_abs "${inc}" ABSOLUTE)
        list(APPEND include_flags -I "${inc_abs}")
    endforeach()

    set(spirv_files "")
    foreach(source IN LISTS sources)
        get_filename_component(name "${source}" NAME_WE)
        if(NOT name MATCHES "^[A-Za-z0-9_]+$")
            message(FATAL_ERROR "native program ${source}: its name must be letters, digits and underscores")
        endif()
        file(READ "${source}" text)

        set(found FALSE)
        foreach(entry IN ITEMS "PsMain;ps;" "VsMain;vs;.vs" "CsMain;cs;.cs")
            list(GET entry 0 entry_name)
            list(GET entry 1 stage)
            list(LENGTH entry entry_length)
            set(suffix "")
            if(entry_length GREATER 2)
                list(GET entry 2 suffix)
            endif()
            if(text MATCHES "(^|[^A-Za-z0-9_])${entry_name}[ \t]*\\(")
                set(found TRUE)
                set(output "${directory}/${name}${suffix}.spv")
                add_custom_command(
                    OUTPUT "${output}"
                    COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX
                            ${include_flags} -T ${stage}_6_6 -E ${entry_name} -Fo "${output}" "${source}"
                    DEPENDS "${source}" ${ARG_DEPENDS}
                    COMMENT "native program ${ARG_EXTENSION}/${name} (${stage}) -> SPIR-V"
                    VERBATIM)
                list(APPEND spirv_files "${output}")
            endif()
        endforeach()

        if(NOT found)
            message(FATAL_ERROR "native program ${source} defines none of PsMain, VsMain, CsMain")
        endif()
    endforeach()

    add_custom_target(${target} ALL DEPENDS ${spirv_files})

    # spirv-val on the files the build made, one test for all of them (it prints nothing when sound).
    if(WXL_VULKAN_SPIRV_VAL AND spirv_files)
        string(REPLACE ";" "|" spirv_list "${spirv_files}")
        add_test(NAME ${target}-spirv-val
            COMMAND "${CMAKE_COMMAND}" "-DSPIRV_VAL=${WXL_VULKAN_SPIRV_VAL}" "-DFILES=${spirv_list}"
                    -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ValidateSpirv.cmake")
    endif()
    set(WXL_VULKAN_NATIVE_SHADER_ROOT "${root}" PARENT_SCOPE)
    set(WXL_VULKAN_NATIVE_SPIRV_FILES "${spirv_files}" PARENT_SCOPE)
endfunction()
