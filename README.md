# wxl-vulkan

**wxl-vulkan** is the Vulkan side of the WarcraftXL host: the off-screen Vulkan renderer that replays the 3.3.5a client's
GX stream, its native M2, terrain, frame and animation libraries, and the two halves of the Vulkan switch:

- `plugin/`: the x64 host plugin `wxl-host-vulkan64.dll`, loaded by `wxl-host64.exe`;
- `extension/`: the x86 WarcraftXL extension `wxl-vulkan` (the client's Vulkan device, over the `wxl.host` service).

It reaches the host only through the host's installed CMake package `WarcraftXLHost` (protocol, capture, kernels,
settings) and the x86 tree through the WarcraftXL SDK.

## Layout

| Folder | What it holds | Tree |
|---|---|---|
| `m2/` | the M2 / SKIN / SKEL / .anim parser (`wxl/vulkan/m2`) | x64 |
| `world/` | the ECS registry, culling, ADT tiles (`wxl/vulkan/world`) | x64 |
| `animation/` | the M2 animation engine (`wxl/vulkan/animation`) | x64 |
| `render/` | the Vulkan renderer libraries, its native programs and tools (`wxl/vulkan/render`) | x64 |
| `tools/mpq/` | the client's MPQ archives, read only, for the offline tools and the tests (`wxl/vulkan/mpq`) | x64 |
| `plugin/` | the host plugin `wxl-host-vulkan64.dll` | x64 |
| `extension/` | the extension `wxl-vulkan` and its `wxl.json` | x86 |
| `tests/` | the tests of all of the above | both |

## Build and test

Both trees need CMake 3.25 or newer, DXC (HLSL to SPIR-V), an installed WarcraftXL SDK 1.2 prefix and an installed
`WarcraftXLHost` 1.2 prefix (both trees of wxl-host installed into it).

**Linux** (llvm-mingw clang, Ninja, a Linux build of DXC, and wine for the tests):

```bash
./build.sh --sdk <sdk-prefix> --host <host-prefix> [--test] [--wow <Wow.exe>]
```

The x64 tree is built first in `build/x64`, then the x86 tree in `build/x86`. `--test` runs the tests of both trees under
wine; `--wow` adds the tests that read the game's files (read only).

**Windows** (Visual Studio, MSVC, and the Vulkan SDK with `dxc.exe`):

```powershell
cmake -S . -B build/x64 -A x64 -DCMAKE_PREFIX_PATH="<host-prefix>;<sdk-prefix>"
cmake --build build/x64 --config Release --parallel
ctest --test-dir build/x64 -C Release --output-on-failure

cmake -S . -B build/x86 -A Win32 -DCMAKE_PREFIX_PATH="<sdk-prefix>;<host-prefix>"
cmake --build build/x86 --config Release --parallel
ctest --test-dir build/x86 -C Release --output-on-failure
```

Documentation: `WarcraftXL/wxl_docs` (the host's package: `host/package.md`).
