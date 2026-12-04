// Game paths as the archives hash them: ASCII case and separator style folded ("Shaders/Pixel" is "shaders\pixel").

#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace wxl::vulkan::mpq::internal {

    constexpr char FoldPathChar(char c) noexcept {
        if (c >= 'A' && c <= 'Z') {
            return static_cast<char>(c + ('a' - 'A'));
        }
        return c == '/' ? '\\' : c;
    }

    /// @p path in lower case with backslashes, leading separators dropped.
    inline std::string FoldPath(std::string_view path) {
        size_t start = 0;
        while (start < path.size() && (path[start] == '\\' || path[start] == '/')) {
            ++start;
        }
        std::string out(path.substr(start));
        for (char& c : out) {
            c = FoldPathChar(c);
        }
        return out;
    }

    /// Whether the folded @p path matches @p pattern ('*' any run of characters, '?' one character; the pattern is
    /// folded as it is read).
    inline bool MatchPattern(std::string_view path, std::string_view pattern) noexcept {
        // One backtrack point: the last '*' seen and where its match started.
        size_t p        = 0;
        size_t t        = 0;
        size_t starAt   = std::string_view::npos;
        size_t starText = 0;
        while (t < path.size()) {
            if (p < pattern.size()) {
                const char wanted = FoldPathChar(pattern[p]);
                if (wanted == '*') {
                    starAt   = p++;
                    starText = t;
                    continue;
                }
                if (wanted == '?' || wanted == path[t]) {
                    ++p;
                    ++t;
                    continue;
                }
            }
            if (starAt == std::string_view::npos) {
                return false;
            }
            p = starAt + 1;
            t = ++starText;
        }
        while (p < pattern.size() && pattern[p] == '*') {
            ++p;
        }
        return p == pattern.size();
    }

} // namespace wxl::vulkan::mpq::internal
