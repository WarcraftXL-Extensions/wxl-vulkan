# Dependencies

Third-party libraries copied at a released version and built with the project by `deps/CMakeLists.txt`. No vcpkg and no
submodule. They are the copies of wxl-host's `deps/`, unmodified, reduced to what this repository's code uses.

Each folder is the release archive's content, unmodified, reduced to what the build uses (the subset is listed). The
SHA-256 is that of the GitHub tag archive (`https://github.com/<repo>/archive/refs/tags/<tag>.tar.gz`), downloaded on
2026-11-07.

| Folder | Version | Licence | Repository | Kept | SHA-256 of the archive | Side |
|---|---|---|---|---|---|---|
| `doctest/` | v2.5.3 | MIT | doctest/doctest | `doctest/doctest.h LICENSE.txt README.md` | `174ebc4e769928959614789c5b4e9c3d0a0f81a62bb608756b127bfebfb21331` | both |
| `unordered_dense/` | v5.3.3 | MIT | martinus/unordered_dense | `include/ LICENSE README.md` | `862605ef21424c6c92881aac4cf8f09c3abd91c80588446c83892583228eca67` | x64 |
| `entt/` | v4.0.0 (downloaded on 2026-11-22) | MIT | skypjack/entt | `single_include/entt/entt.hpp` as `include/entt/entt.hpp`, `LICENSE README.md` | `32a2ff2c72cb047dfd57306006ef238820b70da7c6ce4e7e8a507ac63365212e` | x64 |

The Vulkan base: copied from an earlier private Vulkan renderer, whose `VERSION` files name the upstream commit; no tag
archive was downloaded, so the SHA-256 given is the kept file's own.

| Folder | Version | Licence | Repository | Kept | SHA-256 of the kept file | Side |
|---|---|---|---|---|---|---|
| `volk/` | vulkan-sdk-1.4.357.0 (commit 776893306c5d3b22b6185b5d4a258b81d94572bf) | MIT | zeux/volk | `volk.c volk.h LICENSE.md` | `volk.c` 76b87f37b68bb80e27a528dcbb71b519efe11cda5a94a96d38c8b03e41327d08, `volk.h` 7014e2de839bf6d26e3ef89f9ef5a7b0ce3fe412c2a429aff52ff4355a33105d | x64 |
| `Vulkan-Headers/` | vulkan-sdk-1.4.357.0 (commit e3b1eec08173d6b825cd3ac88c885a63b621504a) | Apache-2.0 OR MIT | KhronosGroup/Vulkan-Headers | `include/vulkan/*.h include/vk_video/ LICENSE.md LICENSES/` (no C++ bindings, no registry) | `vulkan_core.h` 1b456a20b98605a03a5c880c5f2495f1a59f1eb17ba7fbc4b83c15e15a92eb8c | x64 |
| `VulkanMemoryAllocator/` | v3.4.0 (commit 3aa921224c154a0d2c43912bc88e1c42ce1f7607) | MIT | GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator | `include/vk_mem_alloc.h LICENSE.txt` | `vk_mem_alloc.h` 5a9e72076a28a2659586e7ab9e9bf1539c079e034726f19611f282c4ec093790 | x64 |
| `spirv-headers/` | Vulkan SDK 1.4.363.0, SPIR-V 1.6 revision 1 | MIT | KhronosGroup/SPIRV-Headers | `include/spirv/unified1/spirv.hpp11 GLSL.std.450.h LICENSE VERSION` | not recorded (see `VERSION`) | x64 |

DXC (HLSL to SPIR-V) is not copied: it comes from the Vulkan SDK, checked by `cmake/Hlsl.cmake` (1.8.0 or newer).

The host's own code (the protocol, the capture format, the kernels with the xxHash they compile in, the settings helper) is
not copied: it comes from the installed WarcraftXLHost package (wxl_docs: host/package.md).

To update one: download the new tag archive into an empty folder, replace the folder's kept files, update this table
(version, SHA-256), rebuild both trees and run their tests.

Build settings (deps/CMakeLists.txt):
- volk: `VOLK_NO_DEVICE_PROTOTYPES` (device entry points only through each device's table).
- Vulkan-Headers: `VK_USE_PLATFORM_WIN32_KHR`.
- Compiled libraries use the `/arch:SSE4.2` base (`-msse4.2 -mpopcnt` with clang).
