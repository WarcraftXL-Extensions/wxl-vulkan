# The Vulkan plugin of the host (wxl-host-vulkan64.dll): the Vulkan side the host's engine core knows nothing of. The wxl-vulkan
# extension (x86) has the engine load it through the plugin host when Render.VulkanBackend or Render.Probe is on. It holds the
# switch's gateway and session, the GPU probe and its reply, the game's shader build, the periodic lines and the C services it
# publishes for other x64 plugins (include/wxl/Vulkan*Api.h, src/api); it links the render
# libraries statically and reaches the host only through wxl/HostPluginApi.h (the files and scheduler services, the settings,
# the messages and the log). Its sources include nothing of the engine core: only the render libraries and the package's headers.
#
# The DLL keeps the name wxl-host-vulkan64.dll: the host finds it by that name beside wxl-host64.exe.
# The C services the plugin publishes for other x64 plugins (wxl.host.vulkan, wxl.host.rhi, wxl.host.frame): headers
# only, include/wxl/Vulkan*Api.h, for the plugin and for the plugins that read them.
add_library(wxl-vulkan-api INTERFACE)
target_include_directories(wxl-vulkan-api INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

add_library(wxl-host-vulkan64 SHARED
    src/api/ApiTables.cpp
    src/api/FrameTargets.cpp
    src/api/RenderHooks.cpp
    src/api/Resources.cpp
    src/api/VulkanApis.cpp
    src/GameShaders.cpp
    src/GxSwitchGateway.cpp
    src/HostAccess.cpp
    src/NativeFiles.cpp
    src/PathText.cpp
    src/Plugin.cpp
    src/Settings.cpp
    src/VulkanPlugin.cpp
    src/switch/SwitchRing.cpp
    src/switch/SwitchSession.cpp
    src/switch/SwitchStats.cpp
    src/switch/SwitchStatus.cpp)
target_include_directories(wxl-host-vulkan64 PRIVATE src)
# WarcraftXLHost::protocol and ::capture are the host's package; the render libraries are this repository's.
target_link_libraries(wxl-host-vulkan64 PRIVATE wxl-vulkan-api wxl-vulkan-render WarcraftXLHost::protocol WarcraftXLHost::capture)
wxl_vulkan_target_options(wxl-host-vulkan64)

# wxl-host-vulkan-shaders64.exe: the plugin's pack of translated game shaders made from a game folder, off line. It reads the
# game's archives through wxl-vulkan-mpq (tools/mpq), which the DLL above never links.
add_executable(wxl-host-vulkan-shaders64 tools/BuildShadersMain.cpp)
target_link_libraries(wxl-host-vulkan-shaders64 PRIVATE wxl-vulkan-render-legacy wxl-vulkan-mpq)
wxl_vulkan_target_options(wxl-host-vulkan-shaders64)
wxl_vulkan_wide_main(wxl-host-vulkan-shaders64)

# Tests: tests/plugin. The services' unit test needs no GPU (the services without a session). The consumer plugin is the
# other plugin of the services' end-to-end test, which the x86 tree holds (tests/CMakeLists.txt).
set(wxl_vulkan_plugin_tests ${PROJECT_SOURCE_DIR}/tests/plugin)
wxl_vulkan_add_test(wxl-vulkan-plugin-api-tests SOURCES ${wxl_vulkan_plugin_tests}/CoreUnitTest.cpp src/api/FrameTargets.cpp
    src/api/RenderHooks.cpp src/api/Resources.cpp src/api/VulkanApis.cpp src/HostAccess.cpp
    LINK wxl-vulkan-api wxl-vulkan-render WarcraftXLHost::protocol wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-plugin-api-tests PRIVATE src)

add_library(wxl-vulkan-consumer-test64 SHARED ${wxl_vulkan_plugin_tests}/ConsumerTestPlugin.cpp)
target_link_libraries(wxl-vulkan-consumer-test64 PRIVATE wxl-vulkan-api wxl-vulkan-dep-volk WarcraftXLHost::protocol)
wxl_vulkan_target_options(wxl-vulkan-consumer-test64)
