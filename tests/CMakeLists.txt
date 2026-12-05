# The x86 tests (ctest). The x64 tests sit beside their libraries (m2/, world/, animation/, render/).
if(NOT WXL_VULKAN_ARCH STREQUAL "x86")
    return()
endif()

# The x64 side of the shared image, read by an x86 consumer that stands in for Wow.exe. The producer is the x64 tree's
# (render/; build that tree first).
set(WXL_VULKAN_RENDER_PRODUCER_EXE "${WXL_VULKAN_X64_BUILD_DIR}/render${wxl_vulkan_x64_config}/wxl-vulkan-render-producer.exe" CACHE FILEPATH
    "wxl-vulkan-render-producer.exe used by the x86 shared-image test")
add_executable(wxl-vulkan-render-shared-x86 render/SharedImageTest.cpp)
target_link_libraries(wxl-vulkan-render-shared-x86 PRIVATE wxl-vulkan-dep-doctest d3d11 dxgi)
wxl_vulkan_target_options(wxl-vulkan-render-shared-x86 STANDARD 20)
add_test(NAME wxl-vulkan-render-shared-x86 COMMAND wxl-vulkan-render-shared-x86 --producer "${WXL_VULKAN_RENDER_PRODUCER_EXE}")
set_tests_properties(wxl-vulkan-render-shared-x86 PROPERTIES SKIP_RETURN_CODE 77)

# The GX stream observer and capture on fake CGxDevice (the wxl-vulkan extension's code).
wxl_vulkan_add_test(wxl-vulkan-gx-stream-x86 SOURCES extension/GxStreamTest.cpp LINK wxl-vulkan-capture wxl-vulkan-dep-doctest STANDARD 20)
wxl_vulkan_ms_asm(wxl-vulkan-gx-stream-x86)
wxl_vulkan_add_test(wxl-vulkan-gx-capture-x86 SOURCES extension/GxCaptureTest.cpp LINK wxl-vulkan-capture wxl-vulkan-dep-doctest STANDARD 20)

# The slots of the client's device vtable the extension lays (extension/src/gx/device/VtableSlots.hpp, read without the SDK).
wxl_vulkan_add_test(wxl-vulkan-device-slots-x86 SOURCES extension/VTableTest.cpp LINK wxl-vulkan-dep-doctest STANDARD 20)
target_include_directories(wxl-vulkan-device-slots-x86 PRIVATE "${PROJECT_SOURCE_DIR}/extension/src")

# A present's way to the screen accounted on made-up frame statistics (the switch's display).
wxl_vulkan_add_test(wxl-vulkan-switch-latency-x86 SOURCES extension/SwitchLatencyTest.cpp LINK wxl-vulkan-switch wxl-vulkan-dep-doctest STANDARD 20)

# extension/GxSwitchTest.cpp (with its cases in extension/GxSwitch*Test.inl, extension/GxSwitchRig.hpp and HostPortOverLink.hpp), the Vulkan
# switch from end to end without Wow.exe, is not built here: it drives the host's engine (wxl-host64.exe) with this plugin
# loaded through the host's terminal link (wxl/host/terminal/TerminalLink.hpp, the wxl-host-terminal-link library), which the
# WarcraftXLHost package does not carry.
#
# plugin/PluginIntegrationTest.cpp (with plugin/ConsumerProtocol.hpp), the Vulkan plugin's services for other plugins used by
# the x64 consumer plugin (plugin/ConsumerTestPlugin.cpp, wxl-vulkan-consumer-test64 of the x64 tree) through a switch
# session, is not built here for the same reason: it starts the engine through the host's terminal link.
