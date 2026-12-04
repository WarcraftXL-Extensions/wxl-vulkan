// wxl-host-shaderc: compiles the engine's native programs (HLSL, SM 6.6) to the SPIR-V files that replace the
// embedded ones, so that a program is worked out without building the engine.
//
//   wxl-host-shaderc [--game <folder> --ext <extension> | --out <folder>] [--dxc <dxc.exe>] [--spirv-val <spirv-val.exe>] [-I <dir>]...
//              [--watch] [--period <ms>] <file.hlsl | folder>...
//
// Each program of a file (PsMain, VsMain, CsMain: cmake/NativeShaders.cmake's rule) is compiled with the flags the
// build uses (cmake/Hlsl.cmake), checked (the registry's CheckModule, then spirv-val --target-env vulkan1.3 when
// the SDK has it) and written to <out>\<name>.spv (<name>.vs.spv, <name>.cs.spv), atomically, only when it differs
// from what is there. --game <folder> --ext <extension> means <folder>\Extensions\<extension>\shaders, where the engine looks.
//
// --watch keeps running: every .hlsl given (or in a folder given) and every header of the include folders is
// watched, and what depends on a change is compiled again. The game, if it runs, takes the new file in within a
// quarter of a second ("native shader" lines of its log). A program that does not compile leaves the previous
// file in place.
//
// DXC is --dxc, else %WXL_HOST_DXC%, else the Vulkan SDK's, else the one on the PATH.

#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "wxl/vulkan/render/native/NativeShaders.hpp"

namespace fs = std::filesystem;
using wxl::vulkan::render::native::Stage;

namespace {
    struct Options {
        fs::path              out;
        fs::path              dxc;
        fs::path              spirvVal;
        std::vector<fs::path> includes;
        std::vector<fs::path> inputs;
        bool                  watch = false;
        unsigned              period = 250;
    };

    std::string Narrow(const fs::path& path) {
        return path.string();
    }

    fs::path FindTool(const fs::path& given, const char* environment, const wchar_t* exe) {
        if (!given.empty()) {
            return given;
        }
        wchar_t value[MAX_PATH]{};
        if (environment && GetEnvironmentVariableW(std::wstring(environment, environment + std::strlen(environment)).c_str(), value, MAX_PATH) > 0 && fs::exists(value)) {
            return value;
        }
        if (GetEnvironmentVariableW(L"VULKAN_SDK", value, MAX_PATH) > 0) {
            const fs::path candidate = fs::path(value) / L"Bin" / exe;
            if (fs::exists(candidate)) {
                return candidate;
            }
        }
        wchar_t found[MAX_PATH]{};
        if (SearchPathW(nullptr, exe, nullptr, MAX_PATH, found, nullptr) > 0) {
            return found;
        }
        return {};
    }

    /// Runs @p exe with @p arguments, its output and errors into @p output. Returns its exit code (-1: not started).
    int Run(const fs::path& exe, const std::vector<std::wstring>& arguments, std::string& output) {
        std::wstring command = L"\"" + exe.wstring() + L"\"";
        for (const std::wstring& argument : arguments) {
            command += L" \"" + argument + L"\"";
        }

        SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
        HANDLE read = nullptr;
        HANDLE write = nullptr;
        if (!CreatePipe(&read, &write, &security, 0)) {
            return -1;
        }
        SetHandleInformation(read, HANDLE_FLAG_INHERIT, 0);

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdOutput = write;
        startup.hStdError = write;
        startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        PROCESS_INFORMATION process{};
        if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process)) {
            CloseHandle(read);
            CloseHandle(write);
            return -1;
        }
        CloseHandle(write);

        char buffer[4096];
        DWORD got = 0;
        while (ReadFile(read, buffer, sizeof(buffer), &got, nullptr) && got > 0) {
            output.append(buffer, got);
        }
        WaitForSingleObject(process.hProcess, INFINITE);
        DWORD code = 0;
        GetExitCodeProcess(process.hProcess, &code);
        CloseHandle(process.hProcess);
        CloseHandle(process.hThread);
        CloseHandle(read);
        return static_cast<int>(code);
    }

    bool ReadAll(const fs::path& path, std::vector<char>& bytes) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            return false;
        }
        bytes.assign(std::istreambuf_iterator<char>(file), {});
        return true;
    }

    struct Entry {
        const char* name;
        const char* profile;
        Stage       stage;
    };
    constexpr Entry kEntries[] = {{"PsMain", "ps_6_6", Stage::Pixel}, {"VsMain", "vs_6_6", Stage::Vertex}, {"CsMain", "cs_6_6", Stage::Compute}};

    /// Compiles every program of @p source. Returns the number of programs that failed.
    int Compile(const Options& options, const fs::path& source) {
        const std::string name = source.stem().string();
        if (!std::regex_match(name, std::regex("[A-Za-z0-9_]+"))) {
            std::printf("wxl-host-shaderc: %s: the name must be letters, digits and underscores\n", Narrow(source).c_str());
            return 1;
        }

        std::vector<char> text;
        if (!ReadAll(source, text)) {
            std::printf("wxl-host-shaderc: %s: cannot be read\n", Narrow(source).c_str());
            return 1;
        }
        const std::string body(text.begin(), text.end());

        int failed = 0;
        bool any = false;
        for (const Entry& entry : kEntries) {
            if (!std::regex_search(body, std::regex(std::string("(^|[^A-Za-z0-9_])") + entry.name + "[ \\t]*\\("))) {
                continue;
            }
            any = true;

            const std::string file = wxl::vulkan::render::native::FileName(name, entry.stage);
            const fs::path    target = options.out / file;
            const fs::path    temporary = options.out / (file + ".tmp");

            std::vector<std::wstring> arguments = {L"-spirv", L"-fspv-target-env=vulkan1.3", L"-HV", L"2021", L"-Zpr", L"-O3", L"-WX"};
            for (const fs::path& include : options.includes) {
                arguments.push_back(L"-I");
                arguments.push_back(fs::absolute(include).wstring());
            }
            arguments.push_back(L"-T");
            arguments.push_back(std::wstring(entry.profile, entry.profile + std::strlen(entry.profile)));
            arguments.push_back(L"-E");
            arguments.push_back(std::wstring(entry.name, entry.name + std::strlen(entry.name)));
            arguments.push_back(L"-Fo");
            arguments.push_back(temporary.wstring());
            arguments.push_back(source.wstring());

            std::error_code error;
            fs::create_directories(options.out, error);
            std::string output;
            const int code = Run(options.dxc, arguments, output);
            if (code != 0) {
                std::printf("wxl-host-shaderc: %s (%s): dxc failed (%d)\n%s\n", file.c_str(), entry.name, code, output.c_str());
                fs::remove(temporary, error);
                ++failed;
                continue;
            }

            std::vector<char> bytes;
            std::string why;
            if (!ReadAll(temporary, bytes) || bytes.size() % 4 != 0) {
                std::printf("wxl-host-shaderc: %s: dxc wrote no usable file\n", file.c_str());
                fs::remove(temporary, error);
                ++failed;
                continue;
            }
            std::vector<uint32_t> words(bytes.size() / 4);
            std::memcpy(words.data(), bytes.data(), bytes.size());
            if (!wxl::vulkan::render::native::CheckModule(words, entry.stage, &why)) {
                std::printf("wxl-host-shaderc: %s: refused (%s)\n", file.c_str(), why.c_str());
                fs::remove(temporary, error);
                ++failed;
                continue;
            }

            if (!options.spirvVal.empty()) {
                std::string report;
                const int valid = Run(options.spirvVal, {L"--target-env", L"vulkan1.3", temporary.wstring()}, report);
                if (valid != 0 || !report.empty()) {
                    std::printf("wxl-host-shaderc: %s: spirv-val (vulkan1.3) refused it (%d)\n%s\n", file.c_str(), valid, report.c_str());
                    fs::remove(temporary, error);
                    ++failed;
                    continue;
                }
            }

            std::vector<char> previous;
            if (ReadAll(target, previous) && previous == bytes) {
                std::printf("wxl-host-shaderc: %s: unchanged\n", file.c_str());
                fs::remove(temporary, error);
                continue;
            }

            // Atomic: the engine's watcher sees the old file or the new one, never half of one.
            if (!MoveFileExW(temporary.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                std::printf("wxl-host-shaderc: %s: cannot replace the file (error %lu)\n", file.c_str(), GetLastError());
                fs::remove(temporary, error);
                ++failed;
                continue;
            }
            std::printf("wxl-host-shaderc: %s: written (%zu words%s)\n", Narrow(target).c_str(), words.size(),
                        options.spirvVal.empty() ? ", spirv-val not found: not checked by it" : ", spirv-val vulkan1.3: 0 messages");
        }

        if (!any) {
            std::printf("wxl-host-shaderc: %s: defines none of PsMain, VsMain, CsMain\n", Narrow(source).c_str());
            return 1;
        }
        return failed;
    }

    /// The .hlsl files of the inputs (a folder gives its own, not its subfolders').
    std::vector<fs::path> Sources(const Options& options) {
        std::vector<fs::path> sources;
        for (const fs::path& input : options.inputs) {
            std::error_code error;
            if (fs::is_directory(input, error)) {
                for (const auto& entry : fs::directory_iterator(input, error)) {
                    if (entry.is_regular_file() && entry.path().extension() == ".hlsl") {
                        sources.push_back(entry.path());
                    }
                }
            } else {
                sources.push_back(input);
            }
        }
        return sources;
    }

    /// Everything a compilation reads: the sources, and the headers of the include folders.
    std::map<fs::path, fs::file_time_type> Stamps(const Options& options, const std::vector<fs::path>& sources) {
        std::map<fs::path, fs::file_time_type> stamps;
        std::error_code error;
        for (const fs::path& source : sources) {
            stamps[source] = fs::last_write_time(source, error);
        }
        for (const fs::path& include : options.includes) {
            for (const auto& entry : fs::recursive_directory_iterator(include, error)) {
                const fs::path extension = entry.path().extension();
                if (entry.is_regular_file() && (extension == ".h" || extension == ".hlsli")) {
                    stamps[entry.path()] = entry.last_write_time(error);
                }
            }
        }
        return stamps;
    }

    void Usage() {
        std::printf("usage: wxl-host-shaderc [--game <folder> --ext <extension> | --out <folder>] [--dxc <exe>] [--spirv-val <exe>] [-I <dir>]... [--watch] [--period <ms>] <file.hlsl | folder>...\n");
    }
}

int wmain(int argc, wchar_t** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a watching tool is read as it goes, through a pipe or a file
    Options options;
    fs::path game;
    std::wstring extension;
    fs::path dxc;
    fs::path spirvVal;

    for (int i = 1; i < argc; ++i) {
        const std::wstring argument = argv[i];
        const bool more = i + 1 < argc;
        if (argument == L"--game" && more) {
            game = argv[++i];
        } else if (argument == L"--ext" && more) {
            extension = argv[++i];
        } else if (argument == L"--out" && more) {
            options.out = argv[++i];
        } else if (argument == L"--dxc" && more) {
            dxc = argv[++i];
        } else if (argument == L"--spirv-val" && more) {
            spirvVal = argv[++i];
        } else if (argument == L"-I" && more) {
            options.includes.push_back(argv[++i]);
        } else if (argument == L"--period" && more) {
            options.period = static_cast<unsigned>(_wtoi(argv[++i]));
        } else if (argument == L"--watch") {
            options.watch = true;
        } else if (!argument.empty() && argument[0] == L'-') {
            Usage();
            return 2;
        } else {
            options.inputs.push_back(argument);
        }
    }

    if (options.out.empty() && !game.empty() && !extension.empty()) {
        options.out = game / L"Extensions" / extension / L"shaders";
    }
#ifdef WXL_HOST_SHADERC_INCLUDE
    options.includes.push_back(WXL_HOST_SHADERC_INCLUDE);
#endif
    if (options.out.empty() || options.inputs.empty()) {
        Usage();
        return 2;
    }

    options.dxc = FindTool(dxc, "WXL_HOST_DXC", L"dxc.exe");
    if (options.dxc.empty()) {
        std::printf("wxl-host-shaderc: no dxc.exe (--dxc, %%WXL_HOST_DXC%%, the Vulkan SDK's, the PATH)\n");
        return 2;
    }
    options.spirvVal = FindTool(spirvVal, "WXL_HOST_SPIRV_VAL", L"spirv-val.exe");
    std::printf("wxl-host-shaderc: dxc %s, spirv-val %s, out %s\n", Narrow(options.dxc).c_str(),
                options.spirvVal.empty() ? "none" : Narrow(options.spirvVal).c_str(), Narrow(options.out).c_str());

    auto compileAll = [&]() {
        int failed = 0;
        for (const fs::path& source : Sources(options)) {
            failed += Compile(options, source);
        }
        return failed;
    };

    int failed = compileAll();
    if (!options.watch) {
        return failed == 0 ? 0 : 1;
    }

    std::printf("wxl-host-shaderc: watching (Ctrl+C to stop)\n");
    std::map<fs::path, fs::file_time_type> stamps = Stamps(options, Sources(options));
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(options.period));
        std::map<fs::path, fs::file_time_type> now = Stamps(options, Sources(options));
        if (now == stamps) {
            continue;
        }
        // Let the editor finish its write, then read what is there.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        now = Stamps(options, Sources(options));
        stamps = now;
        compileAll();
    }
}
