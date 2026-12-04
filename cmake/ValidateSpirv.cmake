# Runs spirv-val (Vulkan 1.3 rules) on SPIR-V files; fails on any message or any non-zero exit.
#   cmake -DSPIRV_VAL=<spirv-val.exe> "-DFILES=<a.spv>|<b.spv>" -P ValidateSpirv.cmake
string(REPLACE "|" ";" files "${FILES}")
set(failed FALSE)
foreach(file IN LISTS files)
    execute_process(COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${file}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0 OR output OR error)
        message(SEND_ERROR "spirv-val ${file}: exit ${result}
${output}${error}")
        set(failed TRUE)
    else()
        message(STATUS "spirv-val vulkan1.3: ${file}: 0 messages")
    endif()
endforeach()
if(failed)
    message(FATAL_ERROR "spirv-val refused a native program")
endif()
