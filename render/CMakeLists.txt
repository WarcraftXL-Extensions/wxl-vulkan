# render: Vulkan off screen (wxl_docs: host/vulkan-design/overview.md): the core
# Vulkan 1.3 offscreen renderer (Rhi and Core, without its swapchain: the host presents nothing), the GPU chosen
# like Wow.exe's, the Vulkan 1.3 floor checked at start, and the host's side of the image handed to Wow.exe (a D3D11
# texture shared by NT handle with a keyed mutex). See wxl_docs: host/render.md.
include(${PROJECT_SOURCE_DIR}/cmake/Hlsl.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/NativeShaders.cmake)

# Internal acyclic split of render/ so native Vulkan renderers (frame/HDR/G-Buffer,
# terrain, wmo, m2, shadows) and tools depend only on the layers they need without pulling in the DX9 replay:
#   wxl-vulkan-render-core   : Vulkan 1.3 RHI, VMA allocator, bindless descriptors, frames, pipelines, shared image
#   wxl-vulkan-render-frame  : off-screen TargetPool (HDR RGBA16F, G-Buffer normals/motion, depth) & FrameGraph
#   wxl-vulkan-render-legacy : CPU-only DX9 shader translator + fixed-function SPIR-V (no Vulkan dependency)
#   wxl-vulkan-render-native : native SPIR-V shader registry & file loader (no replay dependency)
#   wxl-vulkan-render        : replay & session facade (GxReplay, GxSession, src/replay/*) linking all four PUBLIC
wxl_vulkan_add_library(wxl-vulkan-render-core
    SOURCES
        src/rhi/Adapter.cpp
        src/rhi/Device.cpp
        src/rhi/Instance.cpp
        src/rhi/Memory.cpp
        src/core/Bindless.cpp
        src/core/Blp2.cpp
        src/core/Frames.cpp
        src/core/GpuTrail.cpp
        src/core/Pipelines.cpp
        src/core/PipelinesBuild.cpp
        src/core/PipelinesKeys.cpp
        src/core/PipelinesRefusals.cpp
        src/core/PipelinesWarmFile.cpp
        src/core/PipelinesWarmThread.cpp
        src/core/Ring.cpp
        src/core/Timeline.cpp
        src/GpuChoice.cpp
        src/GpuTelemetry.cpp
        src/Probe.cpp
        src/SharedImage.cpp
    LINK
        wxl-vulkan-dep-volk
        wxl-vulkan-dep-unordered-dense
        WarcraftXLHost::protocol
        WarcraftXLHost::capture)
# The pipelines' keys hashed with XXH3 (WarcraftXLHost::kernels), in flat tables (Pipelines.hpp, GxReplay.cpp).
target_link_libraries(wxl-vulkan-render-core PRIVATE wxl-vulkan-dep-vma WarcraftXLHost::kernels)
target_compile_definitions(wxl-vulkan-render-core PRIVATE UNICODE _UNICODE)

wxl_vulkan_add_library(wxl-vulkan-render-frame
    SOURCES
        src/frame/AutoExposure.cpp
        src/frame/RenderTargets.cpp
        src/frame/FrameGraph.cpp
        src/frame/PostProcess.cpp
        src/frame/PostProcessPasses.cpp
        src/frame/FrameTools.cpp
        src/frame/FrameToolsBlueNoise.cpp
        src/frame/FrameToolsPasses.cpp
        src/frame/LightGrid.cpp
    LINK
        wxl-vulkan-render-core)
# Embedded HDR post-process shaders (Dual-Kawase / Jimenez bloom + ACES/AgX/Neutral tonemap).
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/PostProcess.hlsl ENTRY VsFullscreen STAGE vs NAME kPostProcessVs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/PostProcess.hlsl ENTRY PsBloomPrefilter STAGE ps NAME kPostBloomPrefilterPs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/PostProcess.hlsl ENTRY PsBloomDownsample STAGE ps NAME kPostBloomDownsamplePs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/PostProcess.hlsl ENTRY PsBloomUpsample STAGE ps NAME kPostBloomUpsamplePs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/PostProcess.hlsl ENTRY PsTonemap STAGE ps NAME kPostTonemapPs)
# Embedded frame utility shaders (Half-Res Depth, Joint Bilateral Upsample, SceneColorPyramid).
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/FrameTools.hlsl ENTRY VsFullscreen STAGE vs NAME kFrameToolsVs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/FrameTools.hlsl ENTRY PsHalfResDepth STAGE ps NAME kFrameToolsHalfResDepthPs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/FrameTools.hlsl ENTRY PsBilateralUpsample STAGE ps NAME kFrameToolsBilateralUpsamplePs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/FrameTools.hlsl ENTRY PsColorPyramidDownsample STAGE ps NAME kFrameToolsColorPyramidDownsamplePs)
# Embedded adaptive Auto-Exposure compute shaders (256-bin log-luminance histogram + EV100 temporal average).
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/AutoExposure.hlsl ENTRY CsHistogramBuild STAGE cs NAME kAutoExposureHistogramCs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/AutoExposure.hlsl ENTRY CsExposureAverage STAGE cs NAME kAutoExposureAverageCs)
# Embedded Clustered Forward+ 3D light grid compute shaders (cluster AABBs + shared-memory light culling).
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/LightGrid.hlsl ENTRY CsBuildClusters STAGE cs NAME kLightGridBuildClustersCs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame SOURCE src/frame/LightGrid.hlsl ENTRY CsCullLights STAGE cs NAME kLightGridCullLightsCs)
target_compile_definitions(wxl-vulkan-render-frame PRIVATE UNICODE _UNICODE)

# Native Vulkan 1.3 ADT terrain renderer (strictly acyclic: no wxl-vulkan-render/legacy/native dependency).
wxl_vulkan_add_library(wxl-vulkan-render-terrain
    SOURCES
        src/terrain/TerrainGrassPool.cpp
        src/terrain/TerrainRenderer.cpp
        src/terrain/TerrainRendererPass.cpp
        src/terrain/TerrainRendererPipeline.cpp
        src/terrain/TerrainRendererUpload.cpp
    LINK
        wxl-vulkan-render-core
        wxl-vulkan-render-frame
        wxl-vulkan-world)
target_link_libraries(wxl-vulkan-render-terrain PRIVATE wxl-vulkan-dep-vma)
wxl_vulkan_add_hlsl(wxl-vulkan-render-terrain SOURCE src/terrain/Terrain.hlsl ENTRY VsTerrain STAGE vs NAME kTerrainVs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-terrain SOURCE src/terrain/Terrain.hlsl ENTRY PsTerrain STAGE ps NAME kTerrainPs)
target_compile_definitions(wxl-vulkan-render-terrain PRIVATE UNICODE _UNICODE)

# Native x64 async M2AssetCache, LOD selector, and Vulkan M2Renderer.
wxl_vulkan_add_library(wxl-vulkan-render-m2
    SOURCES
        src/m2/M2AssetCache.cpp
        src/m2/M2AssetCacheAnim.cpp
        src/m2/M2AssetCacheGpu.cpp
        src/m2/M2AssetCacheLod.cpp
        src/m2/M2AssetCacheTex.cpp
        src/m2/M2AssetCacheUpload.cpp
        src/m2/M2Combiner.cpp
        src/m2/M2LodSelector.cpp
        src/m2/M2Renderer.cpp
        src/m2/M2RendererAnim.cpp
        src/m2/M2RendererMaterials.cpp
        src/m2/M2RendererPassCommon.cpp
        src/m2/M2RendererPhysics.cpp
        src/m2/M2RendererSetup.cpp
        src/m2/M2RendererTextures.cpp
        src/m2/M2RendererTransparent.cpp
    LINK
        wxl-vulkan-render-core
        wxl-vulkan-m2
        wxl-vulkan-world
        wxl-vulkan-animation)
target_link_libraries(wxl-vulkan-render-m2 PRIVATE wxl-vulkan-dep-vma wxl-vulkan-dep-unordered-dense)
# M2.hlsl includes the parts of its own folder.
set(wxl_vulkan_m2_shader_parts
    ${CMAKE_CURRENT_SOURCE_DIR}/src/m2/M2Common.hlsli
    ${CMAKE_CURRENT_SOURCE_DIR}/src/m2/M2Pixel.hlsli)
wxl_vulkan_add_hlsl(wxl-vulkan-render-m2 SOURCE src/m2/M2.hlsl ENTRY VsM2 STAGE vs NAME kM2Vs DEPENDS ${wxl_vulkan_m2_shader_parts})
wxl_vulkan_add_hlsl(wxl-vulkan-render-m2 SOURCE src/m2/M2.hlsl ENTRY PsM2 STAGE ps NAME kM2Ps DEPENDS ${wxl_vulkan_m2_shader_parts})
target_compile_definitions(wxl-vulkan-render-m2 PRIVATE UNICODE _UNICODE)

wxl_vulkan_add_library(wxl-vulkan-render-legacy
    SOURCES
        src/legacy/Dx9Arithmetic.cpp
        src/legacy/Dx9Bls.cpp
        src/legacy/Dx9Declarations.cpp
        src/legacy/Dx9Emitter.cpp
        src/legacy/Dx9Fixed.cpp
        src/legacy/Dx9Flow.cpp
        src/legacy/Dx9Operands.cpp
        src/legacy/Dx9Program.cpp
        src/legacy/Dx9Registers.cpp
        src/legacy/Dx9ShaderLibrary.cpp
        src/legacy/Dx9ShaderPack.cpp
        src/legacy/Dx9Texture.cpp
        src/legacy/SpirvWriter.cpp
    LINK
        wxl-vulkan-dep-spirv-headers
        wxl-vulkan-dep-unordered-dense)
target_link_libraries(wxl-vulkan-render-legacy PRIVATE WarcraftXLHost::kernels)
# The fixed-function DX9 pipeline compiled to SPIR-V (Dx9Fixed.hlsl includes its two halves from its own folder).
set(wxl_vulkan_fixed_headers
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Shared.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Dx9Interface.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Dx9Fixed.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/legacy/Dx9FixedVertex.hlsli
    ${CMAKE_CURRENT_SOURCE_DIR}/src/legacy/Dx9FixedPixel.hlsli)
wxl_vulkan_add_hlsl(wxl-vulkan-render-legacy SOURCE src/legacy/Dx9Fixed.hlsl ENTRY FixedVs STAGE vs NAME kDx9FixedVs
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include DEPENDS ${wxl_vulkan_fixed_headers})
wxl_vulkan_add_hlsl(wxl-vulkan-render-legacy SOURCE src/legacy/Dx9Fixed.hlsl ENTRY FixedPs STAGE ps NAME kDx9FixedPs
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include DEPENDS ${wxl_vulkan_fixed_headers})
target_compile_definitions(wxl-vulkan-render-legacy PRIVATE UNICODE _UNICODE)

wxl_vulkan_add_library(wxl-vulkan-render-native
    SOURCES
        src/native/NativeFiles.cpp
        src/native/NativeShaders.cpp
    LINK
        wxl-vulkan-dep-unordered-dense)
target_link_libraries(wxl-vulkan-render-native PRIVATE WarcraftXLHost::kernels)
target_compile_definitions(wxl-vulkan-render-native PRIVATE UNICODE _UNICODE)

wxl_vulkan_add_library(wxl-vulkan-render
    SOURCES
        src/GxReplay.cpp
        src/GxSession.cpp
        src/replay/Copies.cpp
        src/replay/DeviceFault.cpp
        src/replay/Draws.cpp
        src/replay/DrawPrograms.cpp
        src/replay/DrawState.cpp
        src/replay/FixedPipeline.cpp
        src/replay/FrameStats.cpp
        src/replay/LiveFrames.cpp
        src/replay/NativeFrameBlock.cpp
        src/replay/NativeImages.cpp
        src/replay/NativeLinearDepth.cpp
        src/replay/NativeM2Host.cpp
        src/replay/NativePassResources.cpp
        src/replay/NativePassRun.cpp
        src/replay/NativePasses.cpp
        src/replay/NativeScene.cpp
        src/replay/NativeStamps.cpp
        src/replay/NativeVolumes.cpp
        src/replay/OfflineReplay.cpp
        src/replay/Pools.cpp
        src/replay/SceneDepth.cpp
        src/replay/Setup.cpp
        src/replay/SetupResources.cpp
        src/replay/Shaders.cpp
        src/replay/SkinBlpParser.cpp
        src/replay/SkinSheetCache.cpp
        src/replay/SkinSheetHost.cpp
        src/replay/StreamState.cpp
        src/replay/Targets.cpp
        src/replay/TexelFormats.cpp
        src/replay/Textures.cpp
    LINK
        wxl-vulkan-render-core
        wxl-vulkan-render-frame
        wxl-vulkan-render-legacy
        wxl-vulkan-render-m2
        wxl-vulkan-render-native)
target_link_libraries(wxl-vulkan-render PRIVATE wxl-vulkan-dep-vma WarcraftXLHost::kernels PUBLIC wxl-vulkan-sdk-contracts)
# The native passes' vertex program (a full-screen triangle from SV_VertexID), a utility embedded like the
# copies; their pixel programs are files (below).
wxl_vulkan_add_hlsl(wxl-vulkan-render SOURCE src/native/NativeFullscreen.hlsl ENTRY VsMain STAGE vs NAME kNativeFullscreenVs)
# The linear depth and its Hi-Z (wxl.gxnative v3), the engine's own utilities, embedded as the copies are.
wxl_vulkan_add_hlsl(wxl-vulkan-render SOURCE src/native/NativeScene.hlsl ENTRY PsLinearDepth STAGE ps NAME kNativeLinearDepthPs
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Shared.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/native/NativeInterface.h)
wxl_vulkan_add_hlsl(wxl-vulkan-render SOURCE src/native/NativeScene.hlsl ENTRY CsHiz STAGE cs NAME kNativeHizCs
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Shared.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/native/NativeInterface.h)
wxl_vulkan_add_hlsl(wxl-vulkan-render SOURCE src/replay/SkinCompose.hlsl ENTRY PsSkinCompose STAGE ps NAME kSkinComposePs
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Shared.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/replay/SkinComposeInterface.h)
target_compile_definitions(wxl-vulkan-render PRIVATE UNICODE _UNICODE)

# The host's own native programs (its test program, identity), every native/*.hlsl compiled by DXC
# (SM 6.6) into FILES, <build>/Extensions/wxl-host/shaders/<name>.spv, the layout of the game's Extensions folder.
# Nothing is embedded in the DLL. Each file is checked by spirv-val as a ctest test.
set(wxl_vulkan_native_headers
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/legacy/Shared.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/wxl/vulkan/render/native/NativeInterface.h)
wxl_vulkan_add_native_shaders(wxl-vulkan-native-shaders EXTENSION wxl-host DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/native
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include DEPENDS ${wxl_vulkan_native_headers})

# Tests: tests/render. The unit tests need no GPU; the GPU tests run every GPU that meets the floor under the
# validation layer and fail on any message; the producer is the host's side of the shared-image test, which the x86
# tree runs (tests/render/SharedImageTest.cpp, WXL_VULKAN_RENDER_PRODUCER_EXE).
set(wxl_vulkan_render_tests ${PROJECT_SOURCE_DIR}/tests/render)
wxl_vulkan_add_test(wxl-vulkan-render-tests SOURCES ${wxl_vulkan_render_tests}/ChoiceTest.cpp ${wxl_vulkan_render_tests}/PipelineKeyTest.cpp ${wxl_vulkan_render_tests}/GpuTrailReadTest.cpp ${wxl_vulkan_render_tests}/SkinBlpParserTest.cpp LINK wxl-vulkan-render WarcraftXLHost::kernels wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-render-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
wxl_vulkan_add_test(wxl-vulkan-skin-gpu-tests SOURCES ${wxl_vulkan_render_tests}/SkinSheetGpuTest.cpp LINK wxl-vulkan-render wxl-vulkan-dep-doctest)

# The translated programs kept on disk (pack, library, background build of the game's .bls); no GPU.
# Linked directly to wxl-vulkan-render-legacy to enforce zero dependency on Vulkan or replay.
wxl_vulkan_add_test(wxl-vulkan-render-shader-library-tests SOURCES ${wxl_vulkan_render_tests}/ShaderLibraryTest.cpp LINK wxl-vulkan-render-legacy wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-render-shader-library-tests PRIVATE ${wxl_vulkan_render_tests})

# Device-free unit tests & GPU validation tests for wxl-vulkan-render-frame (HDR/G-Buffer TargetPool & FrameGraph).
# Linked directly to wxl-vulkan-render-frame (no legacy/replay dependency).
wxl_vulkan_add_test(wxl-vulkan-render-frame-tests SOURCES ${wxl_vulkan_render_tests}/FrameGraphTest.cpp LINK wxl-vulkan-render-frame wxl-vulkan-dep-doctest)
wxl_vulkan_add_test(wxl-vulkan-render-frame-gpu-tests SOURCES ${wxl_vulkan_render_tests}/FrameTargetsGpuTest.cpp LINK wxl-vulkan-render-frame wxl-vulkan-dep-doctest)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame-gpu-tests SOURCE ${wxl_vulkan_render_tests}/Triangle.hlsl ENTRY VsMain STAGE vs NAME kTriangleVs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-frame-gpu-tests SOURCE ${wxl_vulkan_render_tests}/Triangle.hlsl ENTRY PsMain STAGE ps NAME kTrianglePs)
wxl_vulkan_add_test(wxl-vulkan-render-frame-tools-gpu-tests SOURCES ${wxl_vulkan_render_tests}/FrameToolsGpuTest.cpp LINK wxl-vulkan-render-frame wxl-vulkan-dep-doctest)
wxl_vulkan_add_test(wxl-vulkan-render-frame-autoexp-gpu-tests SOURCES ${wxl_vulkan_render_tests}/AutoExposureGpuTest.cpp LINK wxl-vulkan-render-frame wxl-vulkan-dep-doctest)
# CPU unit & Vulkan 1.3 GPU validation tests for Clustered Forward+ 3D LightGrid.
wxl_vulkan_add_test(wxl-vulkan-render-light-grid-gpu-tests SOURCES ${wxl_vulkan_render_tests}/LightGridGpuTest.cpp LINK wxl-vulkan-render-frame wxl-vulkan-dep-doctest)
# Vulkan 1.3 MRT GPU validation tests for native ADT TerrainRenderer.
wxl_vulkan_add_test(wxl-vulkan-render-terrain-gpu-tests SOURCES ${wxl_vulkan_render_tests}/TerrainGpuTest.cpp LINK wxl-vulkan-render-terrain wxl-vulkan-dep-doctest)
# Pure CPU unit tests for universal M2LodSelector & the debug tint protocol.
wxl_vulkan_add_test(wxl-vulkan-render-m2-lod-tests
    SOURCES
        ${wxl_vulkan_render_tests}/M2LodTest.cpp
    LINK wxl-vulkan-render-m2 wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-render-m2-lod-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Vulkan 1.3 GPU validation tests for M2AssetCache + M2Renderer + skinning + LOD/IGN dissolve. The skinning test animates
# through the tests' own scheduler table (tests/support/ThreadScheduler.hpp).
wxl_vulkan_add_test(wxl-vulkan-render-m2-gpu-tests
    SOURCES
        ${wxl_vulkan_render_tests}/M2AssetCacheGpuTest.cpp
        ${wxl_vulkan_render_tests}/M2RendererGpuTest.cpp
        ${wxl_vulkan_render_tests}/M2LodGpuTest.cpp
        ${wxl_vulkan_render_tests}/M2StateSyncGpuTest.cpp
        ${wxl_vulkan_render_tests}/M2CharacterGpuTest.cpp
        ${wxl_vulkan_render_tests}/M2MaterialsTranspGpuTest.cpp
        ${wxl_vulkan_render_tests}/M2SkinningGpuTest.cpp
    LINK wxl-vulkan-render-m2 wxl-vulkan-dep-doctest)
target_include_directories(wxl-vulkan-render-m2-gpu-tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)

wxl_vulkan_add_test(wxl-vulkan-render-gpu-tests SOURCES ${wxl_vulkan_render_tests}/CoreGpuTest.cpp LINK wxl-vulkan-render-core wxl-vulkan-dep-doctest wxl-vulkan-dep-vma)
wxl_vulkan_add_hlsl(wxl-vulkan-render-gpu-tests SOURCE ${wxl_vulkan_render_tests}/Triangle.hlsl ENTRY VsMain STAGE vs NAME kTriangleVs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-gpu-tests SOURCE ${wxl_vulkan_render_tests}/Triangle.hlsl ENTRY PsMain STAGE ps NAME kTrianglePs)

# The registry of native programs: found by name, replaced by a file, reloaded, a bad file refused; no GPU.
# Linked directly to wxl-vulkan-render-native to enforce zero dependency on Vulkan or replay.
wxl_vulkan_add_test(wxl-vulkan-render-native-shaders-tests SOURCES ${wxl_vulkan_render_tests}/NativeShadersTest.cpp LINK wxl-vulkan-render-native wxl-vulkan-dep-doctest)
add_dependencies(wxl-vulkan-render-native-shaders-tests wxl-vulkan-native-shaders)
target_compile_definitions(wxl-vulkan-render-native-shaders-tests PRIVATE "WXL_HOST_NATIVE_TEST_ROOT=\"${WXL_VULKAN_NATIVE_SHADER_ROOT}\"")
# The test starts spirv-val itself: only one its own system runs. A cross build (Windows programs run under wine) finds
# the build machine's, which the test cannot start; there the files the build made are checked by the spirv-val test.
if(WXL_VULKAN_SPIRV_VAL AND NOT CMAKE_CROSSCOMPILING)
    target_compile_definitions(wxl-vulkan-render-native-shaders-tests PRIVATE "WXL_HOST_SPIRV_VAL=\"${WXL_VULKAN_SPIRV_VAL}\"")
endif()

# wxl-host-shaderc compiles a native program to <game>/Extensions/<extension>/shaders/<name>.spv (--watch: at every save).
add_executable(wxl-host-shaderc tools/ShaderCompilerMain.cpp)
target_link_libraries(wxl-host-shaderc PRIVATE wxl-vulkan-render)
target_compile_definitions(wxl-host-shaderc PRIVATE "WXL_HOST_SHADERC_INCLUDE=L\"${CMAKE_CURRENT_SOURCE_DIR}/include\"")
wxl_vulkan_target_options(wxl-host-shaderc)
wxl_vulkan_wide_main(wxl-host-shaderc)

# CLI tool wxl-vulkan-gx-replay and end-to-end GPU test, capture -> Vulkan replay.
add_executable(wxl-vulkan-gx-replay tools/GxReplayMain.cpp)
target_link_libraries(wxl-vulkan-gx-replay PRIVATE wxl-vulkan-render WarcraftXLHost::kernels)
wxl_vulkan_target_options(wxl-vulkan-gx-replay)

# The same capture's programmable draws on Direct3D 9 itself, timed (the reference for wxl-vulkan-gx-replay --draw-timings).
add_executable(wxl-vulkan-gx-d3d9-time tools/GxD3d9TimeDevice.cpp tools/GxD3d9TimeDraw.cpp tools/GxD3d9TimeMain.cpp
    tools/GxD3d9TimeStream.cpp)
target_link_libraries(wxl-vulkan-gx-d3d9-time PRIVATE wxl-vulkan-render d3d9)
wxl_vulkan_target_options(wxl-vulkan-gx-d3d9-time)

wxl_vulkan_add_test(wxl-vulkan-gx-replay-tests SOURCES ${wxl_vulkan_render_tests}/GxReplayTest.cpp LINK wxl-vulkan-render wxl-vulkan-dep-doctest d3d11 dxgi)
# The native passes' runner on a known image reads the host's own test programs, built into <build>/Extensions.
add_dependencies(wxl-vulkan-gx-replay-tests wxl-vulkan-native-shaders)
target_compile_definitions(wxl-vulkan-gx-replay-tests PRIVATE "WXL_HOST_NATIVE_TEST_ROOT=\"${WXL_VULKAN_NATIVE_SHADER_ROOT}\"")
# The compute passes and the volumes, by test programs of the test's own (tests/render/native-volume, two
# compute programs and a pixel one) built into <build>/native-tests/wxl-host/shaders, never <build>/Extensions.
set(wxl_vulkan_volume_root "${CMAKE_BINARY_DIR}/native-tests")
set(wxl_vulkan_volume_dir "${wxl_vulkan_volume_root}/wxl-host/shaders")
set(wxl_vulkan_volume_spv "")
foreach(entry IN ITEMS "vtest_fill;cs;CsMain;.cs" "vtest_sum;cs;CsMain;.cs" "vtest_show;ps;PsMain;")
    list(GET entry 0 name)
    list(GET entry 1 stage)
    list(GET entry 2 main)
    list(LENGTH entry entry_length)
    set(suffix "")
    if(entry_length GREATER 3)
        list(GET entry 3 suffix)
    endif()
    set(out "${wxl_vulkan_volume_dir}/${name}${suffix}.spv")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${wxl_vulkan_volume_dir}"
        COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
                -T ${stage}_6_6 -E ${main} -Fo "${out}" "${wxl_vulkan_render_tests}/native-volume/${name}.hlsl"
        DEPENDS "${wxl_vulkan_render_tests}/native-volume/${name}.hlsl" ${wxl_vulkan_native_headers}
        COMMENT "native program wxl-host/${name} (volumetric test, ${stage}) -> SPIR-V"
        VERBATIM)
    list(APPEND wxl_vulkan_volume_spv "${out}")
endforeach()
add_custom_target(wxl-vulkan-native-volume-programs DEPENDS ${wxl_vulkan_volume_spv})
add_dependencies(wxl-vulkan-gx-replay-tests wxl-vulkan-native-volume-programs)
target_compile_definitions(wxl-vulkan-gx-replay-tests PRIVATE "WXL_HOST_NATIVE_VOLUME_TEST_ROOT=\"${wxl_vulkan_volume_root}\"")

# wxl.gxnative v3: the frame block, the linear depth and its Hi-Z (on a real capture of the game:
# WXL_VULKAN_SCENE_CAPTURE), the frame before, the files and the shared volumes, read back through the test's own programs
# (tests/render/native-scene) built beside the native-volume ones: stest_show for wxl-host, stest_shared for a second
# extension, wxl-shared-test.
set(wxl_vulkan_scene_spv "")
foreach(entry IN ITEMS "wxl-host;stest_show;ps;PsMain;" "wxl-shared-test;stest_shared;cs;CsMain;.cs"
                      "wxl-shared-test;stest_media;cs;CsMain;.cs" "wxl-shared-test;stest_layer;cs;CsMain;.cs")
    list(GET entry 0 ext)
    list(GET entry 1 name)
    list(GET entry 2 stage)
    list(GET entry 3 main)
    list(LENGTH entry entry_length)
    set(suffix "")
    if(entry_length GREATER 4)
        list(GET entry 4 suffix)
    endif()
    set(dir "${wxl_vulkan_volume_root}/${ext}/shaders")
    set(out "${dir}/${name}${suffix}.spv")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
        COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
                -T ${stage}_6_6 -E ${main} -Fo "${out}" "${wxl_vulkan_render_tests}/native-scene/${name}.hlsl"
        DEPENDS "${wxl_vulkan_render_tests}/native-scene/${name}.hlsl" ${wxl_vulkan_native_headers}
        COMMENT "native program ${ext}/${name} (scene test, ${stage}) -> SPIR-V"
        VERBATIM)
    list(APPEND wxl_vulkan_scene_spv "${out}")
endforeach()
add_custom_target(wxl-vulkan-native-scene-programs DEPENDS ${wxl_vulkan_scene_spv})
wxl_vulkan_add_test(wxl-vulkan-native-scene-tests SOURCES ${wxl_vulkan_render_tests}/NativeSceneTest.cpp LINK wxl-vulkan-render wxl-vulkan-dep-doctest)
add_dependencies(wxl-vulkan-native-scene-tests wxl-vulkan-native-scene-programs wxl-vulkan-native-volume-programs)
target_compile_definitions(wxl-vulkan-native-scene-tests PRIVATE "WXL_HOST_NATIVE_SCENE_TEST_ROOT=\"${wxl_vulkan_volume_root}\"")

# An extension's native program against its CPU twin. wxl-modern-scene's colour grading (its
# shaders/native/grade.hlsl built here with the flags of NativeShaders.cmake, the ones its own build uses, into a folder of
# the test's own, <build>/native-tests/wxl-modern-scene/shaders, never <build>/Extensions; its src/post/ColorGrade.cpp
# compiled into the test) run on a mosaic of known colours. WXL_VULKAN_MODERN_SCENE_DIR names a checkout of wxl-modern-scene
# (default: beside this repository); without one, or without the SDK's wxl/abi/Light.h on the prefix path, the test is not
# made. WXL_VULKAN_GRADE_BLP: a retail table it grades with too.
set(WXL_VULKAN_MODERN_SCENE_DIR "" CACHE PATH "A wxl-modern-scene checkout, for the colour grading's native program test")
if(NOT WXL_VULKAN_MODERN_SCENE_DIR AND EXISTS "${PROJECT_SOURCE_DIR}/../wxl-modern-scene/shaders/native")
    set(WXL_VULKAN_MODERN_SCENE_DIR "${PROJECT_SOURCE_DIR}/../wxl-modern-scene")
endif()
set(WXL_VULKAN_GRADE_BLP ""
    CACHE FILEPATH "A retail colour grading table (BLP2 strip) the colour grading test also grades with")
if(WXL_VULKAN_MODERN_SCENE_DIR AND EXISTS "${WXL_VULKAN_MODERN_SCENE_DIR}/shaders/native/grade.hlsl" AND WXL_VULKAN_SDK_INCLUDE_DIR)
    set(wxl_vulkan_grade_root "${CMAKE_BINARY_DIR}/native-tests")
    set(wxl_vulkan_grade_spv "${wxl_vulkan_grade_root}/wxl-modern-scene/shaders/grade.spv")
    add_custom_command(OUTPUT "${wxl_vulkan_grade_spv}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${wxl_vulkan_grade_root}/wxl-modern-scene/shaders"
        COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX -T ps_6_6 -E PsMain
                -Fo "${wxl_vulkan_grade_spv}" "${WXL_VULKAN_MODERN_SCENE_DIR}/shaders/native/grade.hlsl"
        DEPENDS "${WXL_VULKAN_MODERN_SCENE_DIR}/shaders/native/grade.hlsl"
        COMMENT "native program wxl-modern-scene/grade (colour grading test) -> SPIR-V"
        VERBATIM)
    add_custom_target(wxl-vulkan-native-grade-program DEPENDS "${wxl_vulkan_grade_spv}")
    wxl_vulkan_add_test(wxl-vulkan-native-grade-tests SOURCES ${wxl_vulkan_render_tests}/NativeGradeTest.cpp "${WXL_VULKAN_MODERN_SCENE_DIR}/src/post/ColorGrade.cpp"
                LINK wxl-vulkan-render wxl-vulkan-dep-doctest)
    target_include_directories(wxl-vulkan-native-grade-tests PRIVATE "${WXL_VULKAN_MODERN_SCENE_DIR}/src" "${WXL_VULKAN_SDK_INCLUDE_DIR}")
    add_dependencies(wxl-vulkan-native-grade-tests wxl-vulkan-native-grade-program)
    target_compile_definitions(wxl-vulkan-native-grade-tests PRIVATE "WXL_HOST_NATIVE_TEST_ROOT=\"${wxl_vulkan_grade_root}\"" "WXL_HOST_GRADE_BLP=\"${WXL_VULKAN_GRADE_BLP}\"")
    message(STATUS "wxl-vulkan: colour grading test against ${WXL_VULKAN_MODERN_SCENE_DIR}")
endif()

# The same for wxl-modern-adt's retail height fog (its shaders/native/fog.hlsl, which includes its
# shaders/RetailFog.hlsli, into the same folder of the test's own), over a depth of known values, against its CPU twin:
# the record and the fog style of wxl-modern-scene (src/fog/RetailFogModel.cpp, src/fog/FogStyles.cpp), shaded by
# wxl-modern-adt's src/fog/RetailFogPixel.hpp.
if(WXL_VULKAN_MODERN_ADT_DIR AND EXISTS "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/fog.hlsl" AND WXL_VULKAN_MODERN_SCENE_DIR
   AND EXISTS "${WXL_VULKAN_MODERN_SCENE_DIR}/src/fog/RetailFogModel.cpp" AND WXL_VULKAN_SDK_INCLUDE_DIR)
    set(wxl_vulkan_fog_root "${CMAKE_BINARY_DIR}/native-tests")
    set(wxl_vulkan_fog_spv "${wxl_vulkan_fog_root}/wxl-modern-adt/shaders/fog.spv")
    add_custom_command(OUTPUT "${wxl_vulkan_fog_spv}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${wxl_vulkan_fog_root}/wxl-modern-adt/shaders"
        COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX -T ps_6_6 -E PsMain
                -Fo "${wxl_vulkan_fog_spv}" "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/fog.hlsl"
        DEPENDS "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/fog.hlsl" "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/RetailFog.hlsli"
        COMMENT "native program wxl-modern-adt/fog (fog test) -> SPIR-V"
        VERBATIM)
    add_custom_target(wxl-vulkan-native-fog-program DEPENDS "${wxl_vulkan_fog_spv}")
    wxl_vulkan_add_test(wxl-vulkan-native-fog-tests SOURCES ${wxl_vulkan_render_tests}/NativeFogTest.cpp
                "${WXL_VULKAN_MODERN_SCENE_DIR}/src/fog/RetailFogModel.cpp" "${WXL_VULKAN_MODERN_SCENE_DIR}/src/light/FogModel.cpp"
                "${WXL_VULKAN_MODERN_SCENE_DIR}/src/fog/FogStyles.cpp" LINK wxl-vulkan-render wxl-vulkan-dep-doctest)
    target_include_directories(wxl-vulkan-native-fog-tests PRIVATE "${WXL_VULKAN_MODERN_SCENE_DIR}/src" "${WXL_VULKAN_SDK_INCLUDE_DIR}"
                               "${WXL_VULKAN_MODERN_ADT_DIR}/src/fog")
    add_dependencies(wxl-vulkan-native-fog-tests wxl-vulkan-native-fog-program)
    target_compile_definitions(wxl-vulkan-native-fog-tests PRIVATE "WXL_HOST_NATIVE_TEST_ROOT=\"${wxl_vulkan_fog_root}\"")
    message(STATUS "wxl-vulkan: fog test against ${WXL_VULKAN_MODERN_ADT_DIR} and ${WXL_VULKAN_MODERN_SCENE_DIR}")
endif()

# The same for wxl-modern-adt's volumetric fog (its four programs shaders/native/vfog_*.hlsl, three compute and a
# pixel one, which include its shaders/native/volumetric.hlsli and shaders/RetailFog.hlsli, into the same folder of the test's
# own), its passes described by its src/fog/VolumetricFog.cpp, against the plain wall's CPU twin of the same file.
if(WXL_VULKAN_MODERN_ADT_DIR AND EXISTS "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/vfog_apply.hlsl")
    set(wxl_vulkan_vfog_root "${CMAKE_BINARY_DIR}/native-tests")
    set(wxl_vulkan_vfog_dir "${wxl_vulkan_vfog_root}/wxl-modern-adt/shaders")
    set(wxl_vulkan_vfog_spv "")
    set(wxl_vulkan_vfog_programs "vfog_noise|cs|CsMain|.cs" "vfog_inject|cs|CsMain|.cs" "vfog_integrate|cs|CsMain|.cs" "vfog_apply|ps|PsMain")
    # wxl.fog v3's hooks (a checkout that has them): another extension's media in vfog_integrate_media.
    if(EXISTS "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/vfog_integrate_media.hlsl")
        list(APPEND wxl_vulkan_vfog_programs "vfog_integrate_media|cs|CsMain|.cs")
        set(wxl_vulkan_vfog_hooks ON)
    endif()
    foreach(entry_text IN LISTS wxl_vulkan_vfog_programs)
        string(REPLACE "|" ";" entry "${entry_text}")
        list(GET entry 0 name)
        list(GET entry 1 stage)
        list(GET entry 2 main)
        list(LENGTH entry entry_length)
        set(suffix "")
        if(entry_length GREATER 3)
            list(GET entry 3 suffix)
        endif()
        set(out "${wxl_vulkan_vfog_dir}/${name}${suffix}.spv")
        add_custom_command(OUTPUT "${out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${wxl_vulkan_vfog_dir}"
            COMMAND "${WXL_VULKAN_DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -Zpr -O3 -WX -T ${stage}_6_6 -E ${main}
                    -Fo "${out}" "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/${name}.hlsl"
            DEPENDS "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/${name}.hlsl" "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/native/volumetric.hlsli"
                    "${WXL_VULKAN_MODERN_ADT_DIR}/shaders/RetailFog.hlsli"
            COMMENT "native program wxl-modern-adt/${name} (volumetric fog test, ${stage}) -> SPIR-V"
            VERBATIM)
        list(APPEND wxl_vulkan_vfog_spv "${out}")
    endforeach()
    add_custom_target(wxl-vulkan-native-volumetric-programs DEPENDS ${wxl_vulkan_vfog_spv})
    wxl_vulkan_add_test(wxl-vulkan-native-volumetric-tests SOURCES ${wxl_vulkan_render_tests}/NativeVolumetricTest.cpp "${WXL_VULKAN_MODERN_ADT_DIR}/src/fog/VolumetricFog.cpp"
                "${WXL_VULKAN_MODERN_ADT_DIR}/src/fog/FogWallShape.cpp" LINK wxl-vulkan-render wxl-vulkan-dep-doctest)
    target_include_directories(wxl-vulkan-native-volumetric-tests PRIVATE "${WXL_VULKAN_MODERN_ADT_DIR}/src")
    add_dependencies(wxl-vulkan-native-volumetric-tests wxl-vulkan-native-volumetric-programs)
    if(wxl_vulkan_vfog_hooks)
        target_compile_definitions(wxl-vulkan-native-volumetric-tests PRIVATE WXL_HOST_VFOG_HOOKS)
        add_dependencies(wxl-vulkan-native-volumetric-tests wxl-vulkan-native-scene-programs)
    endif()
    target_compile_definitions(wxl-vulkan-native-volumetric-tests PRIVATE "WXL_HOST_NATIVE_TEST_ROOT=\"${wxl_vulkan_vfog_root}\"")
    # A checkout with the volumetric fog's other sources (VFOG, liquid fog volumes) gets their cases too.
    file(STRINGS "${WXL_VULKAN_MODERN_ADT_DIR}/src/fog/VolumetricFog.hpp" wxl_vulkan_vfog_sources REGEX "struct Sources")
    if(wxl_vulkan_vfog_sources)
        target_compile_definitions(wxl-vulkan-native-volumetric-tests PRIVATE WXL_HOST_VFOG_SOURCES=1)
    endif()
    message(STATUS "wxl-vulkan: volumetric fog test against ${WXL_VULKAN_MODERN_ADT_DIR}")
endif()

add_executable(wxl-vulkan-render-producer ${wxl_vulkan_render_tests}/SharedProducer.cpp)
target_link_libraries(wxl-vulkan-render-producer PRIVATE wxl-vulkan-render)
wxl_vulkan_target_options(wxl-vulkan-render-producer)
target_include_directories(wxl-vulkan-render-producer PRIVATE ${wxl_vulkan_render_tests})
wxl_vulkan_add_hlsl(wxl-vulkan-render-producer SOURCE ${wxl_vulkan_render_tests}/Triangle.hlsl ENTRY VsMain STAGE vs NAME kTriangleVs)
wxl_vulkan_add_hlsl(wxl-vulkan-render-producer SOURCE ${wxl_vulkan_render_tests}/Triangle.hlsl ENTRY PsMain STAGE ps NAME kTrianglePs)
