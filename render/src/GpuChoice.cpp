// Which GPU the host renders on (GpuChoice.hpp).

#include "wxl/vulkan/render/GpuChoice.hpp"

#include <windows.h>

#include <dxgi1_6.h>

#include <charconv>
#include <cstring>
#include <iterator>
#include <cstdlib>
#include <format>

namespace wxl::vulkan::render {

    namespace {
        std::string Narrow(std::wstring_view text) {
            if (text.empty()) {
                return {};
            }

            const int bytes = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
            std::string out(static_cast<size_t>(bytes), '\0');
            WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), bytes, nullptr, nullptr);
            return out;
        }

        bool Hex(std::string_view text, uint32_t& value) {
            if (text.empty()) {
                return false;
            }

            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
            return error == std::errc() && end == text.data() + text.size();
        }

        bool Decimal(std::string_view text, uint32_t& value) {
            if (text.empty()) {
                return false;
            }

            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 10);
            return error == std::errc() && end == text.data() + text.size();
        }

        std::string Trim(std::string_view text) {
            size_t from = 0;
            size_t to = text.size();

            while (from < to && (text[from] == ' ' || text[from] == '\t')) {
                from++;
            }

            while (to > from && (text[to - 1] == ' ' || text[to - 1] == '\t')) {
                to--;
            }

            return std::string(text.substr(from, to - from));
        }

        uint64_t Luid(const LUID& luid) {
            return (static_cast<uint64_t>(static_cast<uint32_t>(luid.HighPart)) << 32) | luid.LowPart;
        }

        const rhi::AdapterInfo* ByLuid(const std::vector<rhi::AdapterInfo>& adapters, uint64_t luid) {
            for (const rhi::AdapterInfo& adapter : adapters) {
                if (luid && adapter.luid == luid) {
                    return &adapter;
                }
            }

            return nullptr;
        }

        std::string SpecificText(const WindowsGpuPreference& p) {
            std::string text = std::format("{:04X}&{:04X}", p.vendor, p.device);

            if (p.hasSubsystem) {
                text += std::format("&{:08X}", p.subsystem);
            }

            if (p.hasRevision) {
                text += std::format("&{:02X}", p.revision);
            }

            return text;
        }
    }

    WindowsGpuPreference ParseGpuPreference(std::string_view raw) {
        WindowsGpuPreference p;
        p.found = true;
        p.raw = std::string(raw);
        size_t at = 0;

        while (at <= raw.size()) {
            size_t end = raw.find(';', at);

            if (end == std::string_view::npos) {
                end = raw.size();
            }

            const std::string_view field = raw.substr(at, end - at);
            const size_t equals = field.find('=');

            if (equals != std::string_view::npos) {
                const std::string key = Trim(field.substr(0, equals));
                const std::string value = Trim(field.substr(equals + 1));

                if (_stricmp(key.c_str(), "GpuPreference") == 0) {
                    uint32_t number = 0;

                    if (Decimal(value, number)) {
                        p.gpuPreference = number;
                    }
                } else if (_stricmp(key.c_str(), "SpecificAdapter") == 0) {
                    // VVVV&DDDD&SSSSSSSS[&RR], in hex.
                    uint32_t parts[4] = {};
                    size_t count = 0;
                    bool ok = true;
                    size_t from = 0;

                    while (ok && count < 4 && from <= value.size()) {
                        size_t amp = value.find('&', from);

                        if (amp == std::string::npos) {
                            amp = value.size();
                        }

                        ok = Hex(std::string_view(value).substr(from, amp - from), parts[count]);
                        count += ok ? 1 : 0;
                        from = amp + 1;

                        if (amp == value.size()) {
                            break;
                        }
                    }

                    if (ok && count >= 2) {
                        p.specific = true;
                        p.vendor = parts[0];
                        p.device = parts[1];
                        p.hasSubsystem = count >= 3;
                        p.subsystem = parts[2];
                        p.hasRevision = count >= 4;
                        p.revision = parts[3];
                    }
                }
            }

            at = end + 1;
        }

        return p;
    }

    WindowsGpuPreference ReadGpuPreference(const std::wstring& exePath) {
        WindowsGpuPreference none;

        if (exePath.empty()) {
            return none;
        }

        HKEY key = nullptr;

        // KEY_QUERY_VALUE only: nothing is ever written there (wxl_docs: host/vulkan-design/design-choices.md#design-choices).
        if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Software\\Microsoft\\DirectX\\UserGpuPreferences", 0, KEY_QUERY_VALUE, &key) != ERROR_SUCCESS) {
            return none;
        }

        WindowsGpuPreference found = none;

        for (DWORD index = 0;; index++) {
            wchar_t name[1024];
            DWORD nameChars = static_cast<DWORD>(std::size(name));
            wchar_t data[1024];
            DWORD dataBytes = sizeof(data) - sizeof(wchar_t);
            DWORD type = 0;
            const LSTATUS status = RegEnumValueW(key, index, name, &nameChars, nullptr, &type, reinterpret_cast<BYTE*>(data), &dataBytes);

            if (status == ERROR_NO_MORE_ITEMS) {
                break;
            }

            if (status != ERROR_SUCCESS || type != REG_SZ) {
                continue;
            }

            if (CompareStringOrdinal(name, static_cast<int>(nameChars), exePath.c_str(), static_cast<int>(exePath.size()), TRUE) == CSTR_EQUAL) {
                const size_t chars = dataBytes / sizeof(wchar_t);
                std::wstring_view value(data, chars);

                while (!value.empty() && value.back() == L'\0') {
                    value.remove_suffix(1);
                }

                found = ParseGpuPreference(Narrow(value));
                break;
            }
        }

        RegCloseKey(key);
        return found;
    }

    DxgiView ReadDxgi() {
        DxgiView view;
        HMODULE module = LoadLibraryW(L"dxgi.dll");

        if (!module) {
            return view;
        }

        using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
        const auto create = reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(GetProcAddress(module, "CreateDXGIFactory1")));
        IDXGIFactory1* factory = nullptr;

        if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
            view.available = true;

            for (UINT i = 0;; i++) {
                IDXGIAdapter1* adapter = nullptr;

                if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND) {
                    break;
                }

                DXGI_ADAPTER_DESC1 desc = {};
                adapter->GetDesc1(&desc);
                DxgiAdapter entry;
                entry.name = Narrow(desc.Description);
                entry.vendor = desc.VendorId;
                entry.device = desc.DeviceId;
                entry.subsystem = desc.SubSysId;
                entry.revision = desc.Revision;
                entry.luid = Luid(desc.AdapterLuid);
                entry.software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                view.adapters.push_back(entry);
                adapter->Release();
            }

            IDXGIFactory6* factory6 = nullptr;

            if (SUCCEEDED(factory->QueryInterface(__uuidof(IDXGIFactory6), reinterpret_cast<void**>(&factory6)))) {
                const DXGI_GPU_PREFERENCE preferences[2] = { DXGI_GPU_PREFERENCE_MINIMUM_POWER, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE };
                uint64_t* into[2] = { &view.minimumPowerLuid, &view.highPerformanceLuid };

                for (int k = 0; k < 2; k++) {
                    IDXGIAdapter1* adapter = nullptr;

                    if (SUCCEEDED(factory6->EnumAdapterByGpuPreference(0, preferences[k], __uuidof(IDXGIAdapter1), reinterpret_cast<void**>(&adapter)))) {
                        DXGI_ADAPTER_DESC1 desc = {};
                        adapter->GetDesc1(&desc);
                        *into[k] = Luid(desc.AdapterLuid);
                        adapter->Release();
                    }
                }

                factory6->Release();
            }

            factory->Release();
        }

        FreeLibrary(module);
        return view;
    }

    GpuChoice ChooseGpu(const std::vector<rhi::AdapterInfo>& adapters, const GpuChoiceInput& input) {
        GpuChoice choice;
        std::string notes;

        // 1. The setting.
        if (!input.setting.empty()) {
            const std::string setting = Trim(input.setting);
            const size_t colon = setting.find(':');
            uint32_t index = 0;
            uint32_t vendor = 0;
            uint32_t device = 0;
            const rhi::AdapterInfo* named = nullptr;

            if (colon == std::string::npos && Decimal(setting, index)) {
                named = index < adapters.size() ? &adapters[index] : nullptr;
            } else if (colon != std::string::npos && Hex(std::string_view(setting).substr(0, colon), vendor) &&
                       Hex(std::string_view(setting).substr(colon + 1), device)) {
                for (const rhi::AdapterInfo& adapter : adapters) {
                    if (adapter.vendorId == vendor && adapter.deviceId == device && adapter.floorMet) {
                        named = &adapter;
                        break;
                    }
                }
            }

            if (named && named->floorMet) {
                choice.adapter = named->index;
                choice.rule = "setting";
                choice.why = std::format("Render.Adapter {}", setting);
                return choice;
            }

            notes += std::format("Render.Adapter {} names no adapter that meets the floor; ", setting);
        }

        // 2. Windows' preference for Wow.exe.
        const std::string exe = Narrow(input.exePath);
        const WindowsGpuPreference& p = input.preference;

        if (exe.empty()) {
            notes += "no exe to read Windows' preference of; ";
        } else if (!p.found) {
            notes += std::format("Windows has no preference for {}; ", exe);
        } else if (p.specific) {
            const rhi::AdapterInfo* match = nullptr;
            std::string through;

            for (const DxgiAdapter& d : input.dxgi.adapters) {
                if (d.vendor == p.vendor && d.device == p.device && (!p.hasSubsystem || d.subsystem == p.subsystem) &&
                    (!p.hasRevision || d.revision == p.revision)) {
                    match = ByLuid(adapters, d.luid);
                    through = std::format("DXGI {}, luid {}", d.name, rhi::LuidString(d.luid));

                    if (match) {
                        break;
                    }
                }
            }

            if (!input.dxgi.available) {
                // Without DXGI, the vendor and device alone (the subsystem is not in Vulkan's properties). Inferred, not confirmed.
                for (const rhi::AdapterInfo& adapter : adapters) {
                    if (adapter.vendorId == p.vendor && adapter.deviceId == p.device) {
                        match = &adapter;
                        through = "vendor and device only, DXGI unavailable";
                        break;
                    }
                }
            }

            if (match && match->floorMet) {
                choice.adapter = match->index;
                choice.rule = "windows";
                choice.why = notes + std::format("Windows' preference for {}: SpecificAdapter {} ({})", exe, SpecificText(p), through);
                return choice;
            }

            notes += std::format("Windows' preference for {} names SpecificAdapter {}, {}; ", exe, SpecificText(p),
                                 match ? "which does not meet the floor" : "which no Vulkan adapter matches");
        } else if (p.gpuPreference == 1 || p.gpuPreference == 2) {
            const uint64_t luid = p.gpuPreference == 1 ? input.dxgi.minimumPowerLuid : input.dxgi.highPerformanceLuid;
            const char* name = p.gpuPreference == 1 ? "power saving" : "high performance";
            const rhi::AdapterInfo* match = ByLuid(adapters, luid);

            if (match && match->floorMet) {
                choice.adapter = match->index;
                choice.rule = "windows";
                choice.why = notes + std::format("Windows' preference for {}: {} (DXGI luid {})", exe, name, rhi::LuidString(luid));
                return choice;
            }

            notes += std::format("Windows' preference for {} is {}, {}; ", exe, name,
                                 match ? "whose adapter does not meet the floor" : "and DXGI named no Vulkan adapter for it");
        } else {
            notes += std::format("Windows lets the system decide for {} (\"{}\"); ", exe, p.raw);
        }

        // 3. The discrete adapter with the most memory, else the integrated one.
        std::string why;
        choice.adapter = rhi::ChooseAdapter(adapters, -1, why);
        choice.rule = choice.adapter == rhi::kNoAdapter ? "none" : "auto";
        choice.why = notes + why;
        return choice;
    }

} // namespace wxl::vulkan::render
