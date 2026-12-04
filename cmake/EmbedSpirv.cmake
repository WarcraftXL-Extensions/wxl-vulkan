# Vulkan 1.3 RHI / core component.
# Writes a SPIR-V file as a C++ header: an array of 32-bit words named NAME.
#   cmake -DINPUT=<file.spv> -DOUTPUT=<file.hpp> -DNAME=<identifier> -P EmbedSpirv.cmake

file(READ "${INPUT}" bytes HEX)
string(LENGTH "${bytes}" length)
math(EXPR words "${length} / 8")
set(body "")
set(index 0)

while (index LESS words)
    math(EXPR at "${index} * 8")
    string(SUBSTRING "${bytes}" ${at} 8 word)
    # The file is little-endian: the word's bytes come lowest first.
    string(SUBSTRING "${word}" 0 2 b0)
    string(SUBSTRING "${word}" 2 2 b1)
    string(SUBSTRING "${word}" 4 2 b2)
    string(SUBSTRING "${word}" 6 2 b3)
    string(APPEND body "0x${b3}${b2}${b1}${b0}u,")
    math(EXPR column "${index} % 8")

    if (column EQUAL 7)
        string(APPEND body "\n")
    endif ()

    math(EXPR index "${index} + 1")
endwhile ()

file(WRITE "${OUTPUT}" "// Generated from ${INPUT} by EmbedSpirv.cmake. Do not edit.\n#pragma once\n#include <cstdint>\ninline constexpr uint32_t ${NAME}[] = {\n${body}\n};\n")
