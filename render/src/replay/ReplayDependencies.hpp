// SPDX-License-Identifier: GPL-3.0-or-later
// The headers and forward declarations the executor's class (ReplayExecutor.hpp) is declared with: Windows, the
// standard library, the capture format and stream, the Vulkan core, the legacy and native programs, the replay's own
// types, and the M2 and skin-sheet types it names before their definitions.

#pragma once

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/vulkan/render/GpuTelemetry.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"
#include "wxl/vulkan/render/GxSession.hpp"
#include "wxl/vulkan/render/SharedImage.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/core/GpuTrail.hpp"
#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "wxl/vulkan/render/core/Ring.hpp"
#include "wxl/vulkan/render/core/Timeline.hpp"
#include "wxl/vulkan/render/legacy/Dx9Fixed.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"
#include "wxl/vulkan/render/legacy/Dx9Translate.hpp"
#include "wxl/vulkan/render/native/NativeInterface.h"
#include "wxl/vulkan/render/native/NativeShaders.hpp"
#include "wxl/vulkan/render/rhi/Adapter.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Instance.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"
#include "replay/Common.hpp"
#include "replay/FixedPipeline.hpp"
#include "replay/GxConstants.hpp"
#include "replay/GxMapping.hpp"
#include "replay/ReplayTypes.hpp"
#include "replay/Resources.hpp"
#include "replay/TexelFormats.hpp"

namespace wxl::vulkan::render {
    namespace m2 {
        class M2AssetCache;
        class M2Renderer;
    }
}

namespace wxl::vulkan::render::replay {

    namespace skin {
        struct ParsedRecipe;
        class SheetCache;
    }

} // namespace wxl::vulkan::render::replay
