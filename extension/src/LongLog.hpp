// A log line of any length for the extension: wxl-core cuts a line at 1024 bytes, so a long measurement line (the
// periodic "gx switch" line, 1 500 bytes and more) goes out in pieces, each ending "(cont.)" and the next starting
// with it (wxl/host/protocol/LogText.hpp). Nothing is dropped.

#pragma once

#include "wxl/host/protocol/LogText.hpp"

#include <wxl/Log.hpp>

#include <string_view>

namespace wxl::vulkan::extension
{
    inline void LogLong(std::string_view line)
    {
        wxl::host::protocol::SplitLogLine(line, [](std::string_view piece) { wxl::Log::Info("{}", piece); });
    }
}
