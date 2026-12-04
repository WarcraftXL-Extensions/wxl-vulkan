// The extension's side of the Vulkan switch (SwitchDisplay.hpp): what it reports about the way to the screen and the shared
// images: the presents' statistics, the swap chain's state, the D3D11 device's state, the image samples and the read back.

#include "gx/switch/SwitchDisplay.hpp"

#include "gx/switch/SwitchDisplayInternal.hpp"

#include <d3d11_4.h>

#include <algorithm>
#include <cstring>
#include <cwchar>
#include <format>

namespace wxl::vulkan::extension::gx::sw
{
    using namespace internal;

    std::string SwitchDisplay::DescribePresentPath() const
    {
        std::string   latency = "unknown";
        IDXGIDevice1* dxgi    = nullptr;
        if (m_device && SUCCEEDED(m_device->QueryInterface(__uuidof(IDXGIDevice1), reinterpret_cast<void**>(&dxgi))))
        {
            UINT frames = 0;
            if (SUCCEEDED(dxgi->GetMaximumFrameLatency(&frames))) latency = std::to_string(frames);
            dxgi->Release();
        }
        std::string  output = "-";
        IDXGIOutput* out    = nullptr;
        if (m_swapChain && SUCCEEDED(m_swapChain->GetContainingOutput(&out)) && out)
        {
            DXGI_OUTPUT_DESC desc{};
            out->GetDesc(&desc);
            char name[64] = {};
            WideCharToMultiByte(CP_UTF8, 0, desc.DeviceName, -1, name, sizeof(name) - 1, nullptr, nullptr);
            output = std::format("{} ({},{})-({},{})", name, desc.DesktopCoordinates.left, desc.DesktopCoordinates.top,
                                 desc.DesktopCoordinates.right, desc.DesktopCoordinates.bottom);
            DEVMODEW mode{};
            mode.dmSize = sizeof(mode);
            if (EnumDisplaySettingsW(desc.DeviceName, ENUM_CURRENT_SETTINGS, &mode))
                output += std::format(", current mode {}x{} at {} Hz (EnumDisplaySettings)", mode.dmPelsWidth, mode.dmPelsHeight,
                                      mode.dmDisplayFrequency);
            out->Release();
        }
        return std::format("swap chain {}, sync interval 0 presented {}; maximum frame latency of the D3D11 device {} (IDXGIDevice1, "
                           "left at its default; no waitable object); output {}; GPU time: {}",
                           m_swapChainNote.empty() ? std::string("none") : m_swapChainNote,
                           m_tearing ? "with DXGI_PRESENT_ALLOW_TEARING" : "without tearing", latency, output,
                           m_fenceNote.empty() ? std::string("no fence") : m_fenceNote);
    }

    namespace
    {
        std::string ModuleOf(const void* address)
        {
            HMODULE module = nullptr;
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                    static_cast<LPCWSTR>(address), &module))
                return std::format("no module (0x{:X})", reinterpret_cast<uintptr_t>(address));
            wchar_t path[MAX_PATH] = {};
            GetModuleFileNameW(module, path, MAX_PATH);
            const wchar_t* name = wcsrchr(path, L'\\');
            char           text[MAX_PATH] = {};
            WideCharToMultiByte(CP_UTF8, 0, name ? name + 1 : path, -1, text, sizeof(text) - 1, nullptr, nullptr);
            return text;
        }

        bool ReadOwn(const void* at, void* out, size_t bytes)
        {
            SIZE_T read = 0;
            return ReadProcessMemory(GetCurrentProcess(), at, out, bytes, &read) && read == bytes;
        }

        /// The target of a jump written over a function's entry (x86): jmp rel32, jmp [abs32], push imm32 / ret, and
        /// the hot-patch form (jmp short -5 over a jmp rel32 in the padding before the entry). Null: no such jump.
        const void* EntryJump(const uint8_t* at)
        {
            uint8_t b[6] = {};
            if (!ReadOwn(at, b, sizeof(b))) return nullptr;
            if (b[0] == 0xE9)
            {
                int32_t rel = 0;
                std::memcpy(&rel, b + 1, 4);
                return at + 5 + rel;
            }
            if (b[0] == 0xFF && b[1] == 0x25)
            {
                uint32_t slot = 0, target = 0;
                std::memcpy(&slot, b + 2, 4);
                if (!ReadOwn(reinterpret_cast<const void*>(static_cast<uintptr_t>(slot)), &target, 4)) return nullptr;
                return reinterpret_cast<const void*>(static_cast<uintptr_t>(target));
            }
            if (b[0] == 0x68 && b[5] == 0xC3)
            {
                uint32_t target = 0;
                std::memcpy(&target, b + 1, 4);
                return reinterpret_cast<const void*>(static_cast<uintptr_t>(target));
            }
            if (b[0] == 0xEB && b[1] == 0xF9) return EntryJump(at - 5);
            return nullptr;
        }

        std::string Where(const void* function)
        {
            if (!function) return "none";
            std::string text = ModuleOf(function);
            if (const void* jump = EntryJump(static_cast<const uint8_t*>(function)))
                text += std::format(", its entry patched with a jump into {}", ModuleOf(jump));
            else
                text += ", entry not patched";
            return text;
        }
    }

    std::string SwitchDisplay::PresentHooks() const
    {
        if (!m_swapChain) return "-";
        const void* const* vtable = *reinterpret_cast<const void* const* const*>(m_swapChain);
        // IDXGISwapChain1's slots: Present 8, GetFrameStatistics 16, Present1 22 (dxgi1_2.h order).
        return std::format("IDXGISwapChain::Present in {}; Present1 in {}", Where(vtable[8]), Where(vtable[22]));
    }

    bool SwitchDisplay::ReadFrameStats(FrameStats& stats) const
    {
        stats = {};
        if (!m_swapChain) return false;
        const double t0   = NowUs();
        UINT         last = 0;
        HRESULT      hr   = m_swapChain->GetLastPresentCount(&last);
        if (SUCCEEDED(hr))
        {
            if (m_media)
            {
                DXGI_FRAME_STATISTICS_MEDIA media{};
                hr = m_media->GetFrameStatisticsMedia(&media);
                if (SUCCEEDED(hr))
                {
                    stats.presentCount        = media.PresentCount;
                    stats.presentRefreshCount = media.PresentRefreshCount;
                    stats.syncRefreshCount    = media.SyncRefreshCount;
                    stats.syncQpc             = media.SyncQPCTime.QuadPart;
                    stats.mode                = static_cast<uint32_t>(media.CompositionMode);
                }
            }
            else
            {
                DXGI_FRAME_STATISTICS plain{};
                hr = m_swapChain->GetFrameStatistics(&plain);
                if (SUCCEEDED(hr))
                {
                    stats.presentCount        = plain.PresentCount;
                    stats.presentRefreshCount = plain.PresentRefreshCount;
                    stats.syncRefreshCount    = plain.SyncRefreshCount;
                    stats.syncQpc             = plain.SyncQPCTime.QuadPart;
                }
            }
        }
        stats.lastPresent = last;
        stats.hr          = hr;
        stats.valid       = SUCCEEDED(hr);
        stats.readUs      = NowUs() - t0;
        return true;
    }

    std::string SwitchDisplay::GpuState() const
    {
        if (!m_device) return "no D3D11 device";
        const HRESULT removed = m_device->GetDeviceRemovedReason();
        const char*   why     = removed == S_OK                           ? "alive"
                                : removed == DXGI_ERROR_DEVICE_HUNG       ? "removed: HUNG (its own commands hung the GPU)"
                                : removed == DXGI_ERROR_DEVICE_RESET      ? "removed: RESET (another's commands hung the GPU)"
                                : removed == DXGI_ERROR_DEVICE_REMOVED    ? "removed: REMOVED (the driver or the GPU went away)"
                                : removed == DXGI_ERROR_DRIVER_INTERNAL_ERROR ? "removed: DRIVER_INTERNAL_ERROR"
                                : removed == DXGI_ERROR_INVALID_CALL      ? "removed: INVALID_CALL"
                                                                          : "removed";
        std::string state = std::format("D3D11 device {} (GetDeviceRemovedReason hr=0x{:08X})", why, static_cast<uint32_t>(removed));
        if (!m_fence) return state + "; no fence (" + m_fenceNote + ")";
        const uint64_t done = m_fence->GetCompletedValue();
        if (done == UINT64_MAX) return state + std::format("; fence signalled up to {}, reached UINT64_MAX (the device is removed)", m_fenceValue);
        state += std::format("; fence signalled up to {}, reached {}", m_fenceValue, done);
        if (m_lastFenceKey)
        {
            // In this context's queue: the keyed mutex's wait (the engine's Vulkan work), the key fence, the copy, the copy fence.
            const char* where = done < m_lastFenceKey  ? "the D3D11 queue still waits for the image's key: the engine's Vulkan work is not done"
                                : !m_lastFenceCopy     ? "its key taken on the GPU; no copy fence signalled yet"
                                : done < m_lastFenceCopy ? "its key taken on the GPU, the copy into the back buffer not done"
                                                         : "its key taken and its copy done on the GPU";
            state += std::format("; frame {}: {}", m_lastFenceFrame, where);
        }
        return state;
    }

    bool SwitchDisplay::PresentStatistics(uint32_t& lastPresent, uint32_t& shownPresent, int64_t& shownQpc, long& hr) const
    {
        hr = E_POINTER;
        if (!m_swapChain) return false;
        UINT last = 0;
        hr = m_swapChain->GetLastPresentCount(&last);
        if (FAILED(hr)) return false;
        DXGI_FRAME_STATISTICS stats{};
        hr = m_swapChain->GetFrameStatistics(&stats);
        if (FAILED(hr)) return false;
        lastPresent  = last;
        shownPresent = stats.PresentCount;
        shownQpc     = stats.SyncQPCTime.QuadPart;
        return true;
    }

    bool SwitchDisplay::ReadBack(uint32_t frame, uint32_t slot, std::vector<uint32_t>& bgra, std::string& error)
    {
        if (!m_started || !m_staging) return error = "not started or no staging texture", false;
        slot &= 1u;
        if (!WaitPublished(frame, error)) return false;
        if (m_mutex[slot] && AcquireImage(slot, frame, error) != S_OK) return false;
        const bool copied = CopyOut(slot, bgra, error);
        if (m_mutex[slot]) m_mutex[slot]->ReleaseSync(0);
        return copied;
    }

    bool SwitchDisplay::CopyOut(uint32_t slot, std::vector<uint32_t>& bgra, std::string& error)
    {
        if (!m_staging) return error = "no staging texture", false;
        m_context->CopyResource(m_staging, m_shared[slot]);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT            hr = m_context->Map(m_staging, 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(hr)) return error = Hr("Map(staging)", hr), false;
        bgra.resize(static_cast<size_t>(m_width) * m_height);
        for (uint32_t y = 0; y < m_height; ++y)
            std::memcpy(&bgra[static_cast<size_t>(y) * m_width], static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch,
                        static_cast<size_t>(m_width) * 4);
        m_context->Unmap(m_staging, 0);
        return true;
    }

    bool SwitchDisplay::Sample(ID3D11Texture2D* source, ImageSample& sample, std::string& error)
    {
        sample = {};
        constexpr UINT kBox = 16, kGrid = 3;
        if (!source) return error = "no image", false;
        if (!m_probe)
        {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width            = kBox * kGrid;
            desc.Height           = kBox * kGrid;
            desc.MipLevels        = 1;
            desc.ArraySize        = 1;
            desc.Format           = kImageFormat;
            desc.SampleDesc.Count = 1;
            desc.Usage            = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
            const HRESULT hr = m_device->CreateTexture2D(&desc, nullptr, &m_probe);
            if (FAILED(hr)) return error = Hr("CreateTexture2D(probe)", hr), false;
        }
        D3D11_TEXTURE2D_DESC from{};
        source->GetDesc(&from);
        if (from.Width < kBox * kGrid || from.Height < kBox * kGrid || from.Format != kImageFormat)
            return error = std::format("source {}x{} format {}", from.Width, from.Height, static_cast<int>(from.Format)), false;
        for (UINT gy = 0; gy < kGrid; ++gy)
            for (UINT gx = 0; gx < kGrid; ++gx)
            {
                // The boxes' centres at 1/6, 3/6 and 5/6 of the image.
                const UINT x = (std::min)(from.Width - kBox, (2 * gx + 1) * from.Width / (2 * kGrid) - kBox / 2);
                const UINT y = (std::min)(from.Height - kBox, (2 * gy + 1) * from.Height / (2 * kGrid) - kBox / 2);
                const D3D11_BOX box{ x, y, 0, x + kBox, y + kBox, 1 };
                m_context->CopySubresourceRegion(m_probe, 0, gx * kBox, gy * kBox, 0, source, 0, &box);
            }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT hr = m_context->Map(m_probe, 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(hr)) return error = Hr("Map(probe)", hr), false;
        uint64_t sum = 0;
        for (UINT y = 0; y < kBox * kGrid; ++y)
        {
            const auto* row = static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch;
            for (UINT x = 0; x < kBox * kGrid; ++x)
            {
                const uint32_t rgb = row[x * 4] + row[x * 4 + 1] + row[x * 4 + 2];
                sum += rgb;
                sample.max = (std::max)(sample.max, rgb / 3);
                sample.lit += rgb > 15;
                ++sample.count;
            }
        }
        m_context->Unmap(m_probe, 0);
        sample.mean  = sample.count ? static_cast<double>(sum) / 3.0 / sample.count : 0.0;
        sample.valid = true;
        return true;
    }

    bool SwitchDisplay::QuerySwapChain(SwapChainState& state, bool withOutput)
    {
        state = {};
        if (!m_swapChain) return false;
        UINT last = 0;
        if (SUCCEEDED(m_swapChain->GetLastPresentCount(&last))) state.lastPresent = last;
        if (m_media)
        {
            DXGI_FRAME_STATISTICS_MEDIA stats{};
            state.media   = true;
            state.mediaHr = m_media->GetFrameStatisticsMedia(&stats);
            if (SUCCEEDED(state.mediaHr))
            {
                state.composition  = static_cast<uint32_t>(stats.CompositionMode);
                state.presentCount = stats.PresentCount;
            }
        }
        if (withOutput)
        {
            IDXGIOutput*  output = nullptr;
            const HRESULT hr     = m_swapChain->GetContainingOutput(&output);
            if (FAILED(hr) || !output)
            {
                state.output = Hr("GetContainingOutput", hr);
            }
            else
            {
                DXGI_OUTPUT_DESC desc{};
                output->GetDesc(&desc);
                bool ours = false;
                for (UINT i = 0; m_adapter && !ours; ++i)
                {
                    IDXGIOutput* mine = nullptr;
                    if (m_adapter->EnumOutputs(i, &mine) == DXGI_ERROR_NOT_FOUND) break;
                    if (mine)
                    {
                        DXGI_OUTPUT_DESC d{};
                        mine->GetDesc(&d);
                        ours = d.Monitor == desc.Monitor;
                        mine->Release();
                    }
                }
                char name[64] = {};
                WideCharToMultiByte(CP_UTF8, 0, desc.DeviceName, -1, name, sizeof(name) - 1, nullptr, nullptr);
                state.output = std::format("{} ({},{})-({},{}), {}", name, desc.DesktopCoordinates.left, desc.DesktopCoordinates.top,
                                           desc.DesktopCoordinates.right, desc.DesktopCoordinates.bottom,
                                           ours ? "on the engine's adapter" : "NOT on the engine's adapter (another GPU drives it)");
                output->Release();
            }
        }
        return true;
    }

    std::string SwitchDisplay::TakePresentResults()
    {
        std::string text;
        for (const auto& [hr, count] : m_presentResults)
            text += std::format("{}{} {}", text.empty() ? "" : ", ",
                                hr == S_OK ? std::string("S_OK") : std::format("0x{:08X}", static_cast<uint32_t>(hr)), count);
        m_presentResults.clear();
        return text.empty() ? "none" : text;
    }
}
