#!/usr/bin/env bash
# Builds and tests wxl-vulkan from Linux: the x64 tree (the renderer and the host plugin) first, then the x86 tree (the
# WarcraftXL extension) whose shared-image test starts a program of the x64 tree; ./build.sh --help.
set -euo pipefail

usage() {
    cat <<'TEXT'
./build.sh [--sdk <prefix>] [--host <prefix>] [--config Release|Debug] [--clean] [--test] [--wow <Wow.exe>]

  --sdk     installed WarcraftXL SDK (the prefix holding lib/cmake/WarcraftXL); default: the first of
            $CMAKE_PREFIX_PATH, /usr/local and /usr that holds one
  --host    installed WarcraftXLHost package (the prefix holding lib/cmake/WarcraftXLHost, both trees of wxl-host
            installed into it); default: the first of $CMAKE_PREFIX_PATH, /usr/local and /usr that holds one
  --test    runs ctest of both trees; the tests are Windows programs, run under wine
  --wow     a stock 3.3.5a Wow.exe: the tests that read the game's files use its folder (read only); without it
            they are skipped

Toolchains: cmake/toolchain/mingw-x86_64.cmake for x64 and the SDK's toolchain/mingw-i686.cmake for x86
(clang for mingw-w64, llvm-mingw). DXC (the shaders) comes from $WXL_VULKAN_DXC_EXECUTABLE when set, else the PATH or
~/.local/opt/dxc/bin.
TEXT
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_x64="$root/build/x64"
build_x86="$root/build/x86"
config="Release"
sdk=""
host=""
wow=""
clean=0
test=0
reconfigure=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sdk)     sdk="$(cd "$2" && pwd)"; reconfigure=1; shift 2 ;;
        --host)    host="$(cd "$2" && pwd)"; reconfigure=1; shift 2 ;;
        --config)  config="$2"; reconfigure=1; shift 2 ;;
        --clean)   clean=1; shift ;;
        --test)    test=1; shift ;;
        --wow)     wow="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# find_prefix <package>: the first prefix of $CMAKE_PREFIX_PATH, /usr/local and /usr that holds the package's config.
find_prefix() {
    local prefixes
    IFS=':' read -ra prefixes <<< "${CMAKE_PREFIX_PATH:-}"
    for prefix in "${prefixes[@]}" /usr/local /usr; do
        if [[ -n "$prefix" && -f "$prefix/lib/cmake/$1/$1Config.cmake" ]]; then
            echo "$prefix"
            return
        fi
    done
}

if [[ -z "$sdk" ]]; then
    sdk="$(find_prefix WarcraftXL)"
    [[ -n "$sdk" ]] || { echo "No WarcraftXL SDK found: pass --sdk <prefix> or set CMAKE_PREFIX_PATH." >&2; exit 1; }
fi
if [[ -z "$host" ]]; then
    host="$(find_prefix WarcraftXLHost)"
    [[ -n "$host" ]] || { echo "No WarcraftXLHost package found: pass --host <prefix> or set CMAKE_PREFIX_PATH." >&2; exit 1; }
fi
toolchain_x86="$sdk/lib/cmake/WarcraftXL/toolchain/mingw-i686.cmake"
[[ -f "$toolchain_x86" ]] || { echo "The SDK at $sdk has no toolchain/mingw-i686.cmake." >&2; exit 1; }

if [[ $clean -eq 1 ]]; then
    rm -rf "${build_x64:?}" "${build_x86:?}"
fi

# One tree: configured when new or when an option changed, then built.
build_tree() {
    local dir="$1"; shift
    if [[ $clean -eq 1 || $reconfigure -eq 1 || ! -f "$dir/CMakeCache.txt" ]]; then
        cmake -S "$root" -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE="$config" \
            ${WXL_VULKAN_DXC_EXECUTABLE:+-DWXL_VULKAN_DXC_EXECUTABLE="$WXL_VULKAN_DXC_EXECUTABLE"} "$@"
    fi
    cmake --build "$dir" --parallel
}

# The x64 tree also gets the SDK's prefix: the colour grading test reads its wxl/abi/Light.h.
build_tree "$build_x64" -DCMAKE_TOOLCHAIN_FILE="$root/cmake/toolchain/mingw-x86_64.cmake" -DCMAKE_PREFIX_PATH="$host;$sdk"
build_tree "$build_x86" -DCMAKE_TOOLCHAIN_FILE="$toolchain_x86" -DCMAKE_PREFIX_PATH="$sdk;$host" \
    -DWXL_VULKAN_X64_BUILD_DIR="$build_x64"

if [[ $test -eq 1 ]]; then
    if [[ -n "$wow" ]]; then
        [[ -f "$wow" ]] || { echo "No Wow.exe at $wow (--wow)." >&2; exit 1; }
        # The tests are Windows programs: they get the Windows names of the files.
        game="$(dirname "$wow")"
        export WXL_HOST_TEST_WOW_EXE="$(winepath -w "$wow")"
        export WXL_HOST_TEST_GAME="$(winepath -w "$game")"
        export WXL_HOST_TEST_DATA="$(winepath -w "$game/Data")"
    fi
    # One wine server for every test, instead of one started and stopped per test; it leaves 30 s after the last.
    if command -v wineserver >/dev/null; then
        (wineserver -p30 >/dev/null 2>&1 &)
    fi
    # Both trees are tested even when the first fails; a test that hangs is stopped after 300 s.
    status=0
    ctest --test-dir "$build_x64" --output-on-failure --timeout 300 || status=1
    ctest --test-dir "$build_x86" --output-on-failure --timeout 300 || status=1
    exit $status
fi
