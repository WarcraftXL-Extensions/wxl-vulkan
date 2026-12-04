# HLSL compiled to SPIR-V by DXC when the renderer is built, and embedded as C++ arrays. Nothing is compiled when the
# game runs.
#
# DXC is WXL_VULKAN_DXC_EXECUTABLE when set, else the Vulkan SDK's (VULKAN_SDK), else the one on the PATH, else
# ~/.local/opt/dxc/bin (a Linux build of DXC). Its version is checked against WXL_VULKAN_DXC_MINIMUM and written at
# configure time.

set(WXL_VULKAN_DXC_EXECUTABLE "" CACHE FILEPATH "DXC with its SPIR-V back end (empty: the Vulkan SDK's, then the PATH)")
set(WXL_VULKAN_DXC_MINIMUM "1.8.0" CACHE STRING "The oldest DXC accepted (major.minor.patch)")

if(NOT WXL_VULKAN_DXC_EXECUTABLE)
    find_program(_ms_dxc NAMES dxc HINTS "$ENV{VULKAN_SDK}/Bin" PATHS "$ENV{HOME}/.local/opt/dxc/bin" NO_CACHE)
    if(_ms_dxc)
        set(WXL_VULKAN_DXC_EXECUTABLE "${_ms_dxc}" CACHE FILEPATH "DXC with its SPIR-V back end" FORCE)
    endif()
endif()

if(NOT WXL_VULKAN_DXC_EXECUTABLE OR NOT EXISTS "${WXL_VULKAN_DXC_EXECUTABLE}")
    message(FATAL_ERROR "the renderer's shaders need DXC: install the Vulkan SDK, or pass -DWXL_VULKAN_DXC_EXECUTABLE=<path to dxc>")
endif()

# "dxcompiler.dll: 1.9(5512-01b62ad4)(1.9.0.5512) - ...": the first a.b.c.d is the version.
execute_process(COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" --version OUTPUT_VARIABLE _ms_dxc_output OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REGEX MATCH "([0-9]+)\\.([0-9]+)\\.([0-9]+)\\.([0-9]+)" _ms_dxc_version "${_ms_dxc_output}")
if(NOT _ms_dxc_version)
    message(FATAL_ERROR "${WXL_VULKAN_DXC_EXECUTABLE} did not give its version (${_ms_dxc_output})")
endif()
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" _ms_dxc_short "${_ms_dxc_version}")
if(_ms_dxc_short VERSION_LESS WXL_VULKAN_DXC_MINIMUM)
    message(FATAL_ERROR "DXC ${_ms_dxc_version} is older than ${WXL_VULKAN_DXC_MINIMUM} (${WXL_VULKAN_DXC_EXECUTABLE})")
endif()
message(STATUS "wxl-vulkan: DXC ${_ms_dxc_version} (${WXL_VULKAN_DXC_EXECUTABLE})")

# wxl_vulkan_add_hlsl(<target> SOURCE <file.hlsl> ENTRY <entry> STAGE <vs|ps|cs> NAME <array name> [DEPENDS ...]) compiles one
# entry point into a header named after the array, on <target>'s include path.
function(wxl_vulkan_add_hlsl target)
    cmake_parse_arguments(ARG "" "SOURCE;ENTRY;STAGE;NAME" "DEPENDS;INCLUDES" ${ARGN})
    get_filename_component(source "${ARG_SOURCE}" ABSOLUTE)
    # A folder per target: two targets of one folder may embed the same program.
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}/shaders")
    set(spirv "${directory}/${ARG_NAME}.spv")
    set(header "${directory}/${ARG_NAME}.hpp")
    file(MAKE_DIRECTORY "${directory}")

    set(_ms_inc_flags)
    foreach(inc IN LISTS ARG_INCLUDES)
        get_filename_component(inc_abs "${inc}" ABSOLUTE)
        list(APPEND _ms_inc_flags -I "${inc_abs}")
    endforeach()

    # Row-major matrices like the C++ side, Vulkan 1.3 rules, optimised, warnings as errors.
    add_custom_command(
        OUTPUT "${header}"
        COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX
                ${_ms_inc_flags}
                -T ${ARG_STAGE}_6_6 -E ${ARG_ENTRY} -Fo "${spirv}" "${source}"
        COMMAND "${CMAKE_COMMAND}" -DINPUT=${spirv} -DOUTPUT=${header} -DNAME=${ARG_NAME} -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
        DEPENDS "${source}" ${ARG_DEPENDS} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
        COMMENT "HLSL ${ARG_ENTRY} (${ARG_STAGE}) -> SPIR-V"
        VERBATIM)

    target_sources(${target} PRIVATE "${header}")
    target_include_directories(${target} PRIVATE "${directory}")
endfunction()
