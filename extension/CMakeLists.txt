# wxl-vulkan: the x86 half of the Vulkan switch, a WarcraftXL extension of its own (Win32, SDK 1.2, which imposes C++20), loaded
# at the "engine" stage. It reaches the x64 engine only through the wxl.host service of wxl-host. Built by the x86 tree (the root
# CMakeLists.txt); the x64 half is the host plugin of plugin/.
#
# It takes the host's headers only through the WarcraftXLHost:: targets (the host's installed package: protocol,
# capture, settings) and the SDK; nothing of terminal/ or of the engine is reached.
find_package(WarcraftXL 1.2 CONFIG REQUIRED)

# The GX stream observer's core and the GX capture (split by responsibility in capture/), without the SDK runtime: the extension and the
# tests share it.
add_library(wxl-vulkan-capture STATIC src/gx/GxStream.cpp src/gx/GxStreamFormat.cpp
    src/gx/capture/CaptureCosts.cpp
    src/gx/capture/CaptureDraws.cpp
    src/gx/capture/CaptureEvents.cpp
    src/gx/capture/CaptureFrame.cpp
    src/gx/capture/CaptureNative.cpp
    src/gx/capture/CaptureSession.cpp
    src/gx/capture/FrameStream.cpp
    src/gx/capture/Pools.cpp
    src/gx/capture/Readback.cpp
    src/gx/capture/SessionFiles.cpp
    src/gx/capture/Shaders.cpp
    src/gx/capture/StateDeltas.cpp
    src/gx/capture/TexelBlocks.cpp
    src/gx/capture/TexelLevels.cpp
    src/gx/capture/TextureRecords.cpp)
target_include_directories(wxl-vulkan-capture PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(wxl-vulkan-capture PUBLIC WarcraftXLHost::protocol WarcraftXLHost::capture wxl-vulkan-sdk-contracts)
wxl_vulkan_target_options(wxl-vulkan-capture STANDARD 20)
wxl_vulkan_ms_asm(wxl-vulkan-capture)

# The display device, the engine's session of the Vulkan switch and the load of the engine's Vulkan plugin, without the SDK: they
# talk to the host through a HostPort (src/host/HostPort.hpp), which the extension makes over wxl.host and the test without
# Wow.exe (tests/extension/GxSwitchTest.cpp) makes over the terminal's link.
add_library(wxl-vulkan-switch STATIC src/gx/switch/SwitchDiagnostics.cpp src/gx/switch/SwitchDisplay.cpp
    src/gx/switch/SwitchDisplayEngine.cpp src/gx/switch/SwitchLatency.cpp
    src/gx/switch/VulkanPlugin.cpp)
target_include_directories(wxl-vulkan-switch PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(wxl-vulkan-switch PUBLIC WarcraftXLHost::protocol WarcraftXLHost::capture d3d11 dxgi)
wxl_vulkan_target_options(wxl-vulkan-switch STANDARD 20)

# The extension's sources: the entry, the switch's control, the observer's attachment, the client's device without D3D9, the
# wxl.gxnative service, the native M2 renderer's bridge and the scene tags.
set(wxl_vulkan_sources src/Module.cpp src/SwitchHost.cpp src/gx/GxBridge.cpp src/gx/GxDeviceVk.cpp
    src/gx/device/GxDeviceCheck.cpp src/gx/device/GxDeviceCursor.cpp
    src/gx/device/GxDeviceOptions.cpp src/gx/device/GxDevicePresent.cpp
    src/gx/device/GxDeviceResources.cpp src/gx/GxNative.cpp src/gx/native/GxNativeEnv.cpp
    src/gx/native/GxNativeWorld.cpp src/gx/NativeM2.cpp
    src/gx/nativem2/NativeM2AnimSync.cpp src/gx/nativem2/NativeM2Attachments.cpp
    src/gx/nativem2/NativeM2DrawBatch.cpp src/gx/nativem2/NativeM2DrawBatchDoodad.cpp
    src/gx/nativem2/NativeM2DrawBypass.cpp src/gx/nativem2/NativeM2Eligibility.cpp src/gx/nativem2/NativeM2Flush.cpp
    src/gx/nativem2/NativeM2InstanceDeltas.cpp
    src/gx/nativem2/NativeM2Lighting.cpp src/gx/nativem2/NativeM2Textures.cpp
    src/gx/SceneTags.cpp)

wxl_add_extension(wxl-vulkan
    SOURCES ${wxl_vulkan_sources}
    MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/wxl.json"
    LINK wxl-vulkan-capture wxl-vulkan-switch WarcraftXLHost::protocol WarcraftXLHost::capture WarcraftXLHost::settings d3d11 dxgi dwmapi)
if(MSVC)
    target_compile_options(wxl-vulkan PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus)
else()
    target_compile_options(wxl-vulkan PRIVATE -Wall -Wextra -finput-charset=UTF-8 -fexec-charset=UTF-8 -ffp-contract=off)
endif()
target_compile_definitions(wxl-vulkan PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
target_include_directories(wxl-vulkan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
