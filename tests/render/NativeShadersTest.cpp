// The registry of native programs: a program found by "<extension>/<name>" in the data chain first, then in the
// extension's folder; a program found nowhere reported once and skipped; a free file reloaded when it changes (never in
// the middle of a frame); a bad file refused with the program in use kept; a file removed; the watcher thread. No GPU.
// The host's own test program (native/identity.hlsl) is built as a file by the build (WXL_HOST_NATIVE_TEST_ROOT: the build's
// Extensions folder); spirv-val (vulkan1.3) checks it and the files the tests write when the build found it (WXL_HOST_SPIRV_VAL).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/legacy/Hash64.hpp"
#include "wxl/vulkan/render/native/NativeShaders.hpp"

#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::native;
namespace fs = std::filesystem;

namespace {
    const char* const kProgram = "wxl-host/identity";
    const char* const kChainPath = "Shaders\\Native\\wxl-host\\identity.spv";

    struct Lines {
        std::mutex               mutex;
        std::vector<std::string> lines;

        static void Sink(void* user, LogLevel, std::string_view line) {
            auto* self = static_cast<Lines*>(user);
            std::lock_guard lock(self->mutex);
            self->lines.emplace_back(line);
        }

        Logger Log() {
            return Logger(&Sink, this);
        }

        size_t Count(const std::string& text) {
            std::lock_guard lock(mutex);
            size_t count = 0;
            for (const std::string& line : lines) {
                count += line.find(text) != std::string::npos;
            }
            return count;
        }

        bool Has(const std::string& text) {
            return Count(text) > 0;
        }
    };

    fs::path NewFolder() {
        static std::atomic<int> next = 0;
        const fs::path folder = fs::temp_directory_path() / ("wxl-host-native-shaders-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(next++));
        fs::remove_all(folder);
        fs::create_directories(folder);
        return folder;
    }

    void Write(const fs::path& path, const void* data, size_t bytes, int seconds) {
        fs::create_directories(path.parent_path());
        {
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        }
        // A distinct time for every write: the registry reads a file again when its stamp changes.
        fs::last_write_time(path, fs::file_time_type::clock::now() + std::chrono::seconds(seconds));
    }

    void WriteWords(const fs::path& path, const std::vector<uint32_t>& words, int seconds) {
        Write(path, words.data(), words.size() * 4, seconds);
    }

    uint64_t HashOf(const std::vector<uint32_t>& words) {
        return legacy::XxHash64(words.data(), words.size() * 4);
    }

    /// <root>\wxl-host\shaders\identity.spv
    fs::path IdentityFile(const fs::path& root) {
        return root / "wxl-host" / "shaders" / "identity.spv";
    }

    /// The program the build made, as words.
    std::vector<uint32_t> Identity() {
        std::ifstream file(IdentityFile(WXL_HOST_NATIVE_TEST_ROOT), std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
        std::vector<uint32_t> words(bytes.size() / 4);
        std::memcpy(words.data(), bytes.data(), words.size() * 4);
        return words;
    }

    /// spirv-val, vulkan1.3 rules, on @p file: 0 when it says nothing and is content. -1 when the build has none.
    int SpirvVal(const fs::path& file) {
#ifdef WXL_HOST_SPIRV_VAL
        const std::string command = std::string("\"\"") + WXL_HOST_SPIRV_VAL + "\" --target-env vulkan1.3 \"" + file.string() + "\" 2>&1\"";
        return std::system(command.c_str());
#else
        (void)file;
        return -1;
#endif
    }

    /// A data chain made of a map: paths the client's way.
    struct FakeChain {
        std::map<std::string, std::vector<uint8_t>> files;
        std::map<std::string, uint64_t>             stamps;  // loose files only
        bool                                        stamped = false;

        ChainReader Reader() {
            ChainReader reader;
            reader.read = [this](const std::string& path, std::vector<uint8_t>& bytes) {
                const auto found = files.find(path);
                if (found == files.end()) {
                    return false;
                }
                bytes = found->second;
                return true;
            };
            if (stamped) {
                reader.stamp = [this](const std::string& path) -> std::optional<uint64_t> {
                    const auto found = stamps.find(path);
                    return found == stamps.end() ? std::nullopt : std::optional<uint64_t>(found->second);
                };
            }
            return reader;
        }

        void Set(const std::string& path, const std::vector<uint32_t>& words) {
            const auto* data = reinterpret_cast<const uint8_t*>(words.data());
            files[path] = std::vector<uint8_t>(data, data + words.size() * 4);
        }
    };

    std::vector<uint8_t> Bytes(const std::vector<uint32_t>& words) {
        const auto* data = reinterpret_cast<const uint8_t*>(words.data());
        return std::vector<uint8_t>(data, data + words.size() * 4);
    }
}

TEST_CASE("the host's test program is a file the build made, found by its name, and passes spirv-val") {
    const std::vector<uint32_t> identity = Identity();
    REQUIRE(!identity.empty());

    Lines lines;
    RegistryDesc desc;
    desc.extensions = WXL_HOST_NATIVE_TEST_ROOT;
    desc.log = lines.Log();
    const auto registry = Registry::Create(desc);

    const auto module = registry->Find(kProgram);
    REQUIRE(module);
    CHECK(module->source == Source::Disk);
    CHECK(module->stage == Stage::Pixel);
    CHECK(module->generation == 1);
    CHECK(module->hash == HashOf(identity));
    CHECK(module->words == identity);
    CHECK(lines.Has("loaded from"));

    std::string why;
    CHECK(CheckModule(module->words, Stage::Pixel, &why));
    CHECK(!CheckModule(module->words, Stage::Vertex, &why));  // its entry point is a pixel program's

    const int valid = SpirvVal(IdentityFile(WXL_HOST_NATIVE_TEST_ROOT));
    if (valid != -1) {
        CHECK(valid == 0);
    }
}

TEST_CASE("a program found nowhere is reported once and skipped, a bad name too") {
    Lines lines;
    RegistryDesc desc;
    desc.extensions = WXL_HOST_NATIVE_TEST_ROOT;
    desc.log = lines.Log();
    const auto registry = Registry::Create(desc);

    CHECK(registry->Find("wxl-host/identity", Stage::Vertex) == nullptr);
    CHECK(registry->Find("wxl-host/identity", Stage::Vertex) == nullptr);
    CHECK(lines.Count("not found") == 1);
    CHECK(registry->Find("nobody/nothing") == nullptr);
    CHECK(lines.Count("not found") == 2);
    CHECK(lines.Has("the pass is skipped"));

    for (const char* bad : {"identity", "a/b/c", "../identity", "wxl-host/", "/identity", "x/..\\y", "x/.hidden"}) {
        INFO(bad);
        CHECK(registry->Find(bad) == nullptr);
    }
    CHECK(lines.Count("not a program name") == 7);
    CHECK(registry->Find("a/b/c") == nullptr);
    CHECK(lines.Count("not a program name") == 7);  // said once

    CHECK(FileName("grade", Stage::Pixel) == "grade.spv");
    CHECK(FileName("grade", Stage::Vertex) == "grade.vs.spv");
    CHECK(FileName("grade", Stage::Compute) == "grade.cs.spv");
    std::string extension, name;
    CHECK(SplitProgramName("modern-adt/color_grade", &extension, &name));
    CHECK(extension == "modern-adt");
    CHECK(name == "color_grade");
}

TEST_CASE("a free file is found when it appears, reloaded between frames, a bad file is refused, a removed file leaves the program skipped") {
    const std::vector<uint32_t> identity = Identity();
    REQUIRE(!identity.empty());
    const fs::path root = NewFolder();
    const fs::path file = IdentityFile(root);

    // A module that differs from the built one and is as sound: the generator's word (word 2) is free.
    std::vector<uint32_t> first = identity;
    first[2] ^= 1;
    std::vector<uint32_t> second = identity;
    second[2] ^= 2;

    Lines lines;
    RegistryDesc desc;
    desc.extensions = root;
    desc.log = lines.Log();
    const auto registry = Registry::Create(desc);

    // Not there yet: skipped, said once.
    CHECK(registry->Find(kProgram) == nullptr);
    CHECK(lines.Count("not found") == 1);
    CHECK(registry->Refresh() == 0);

    // The file appears: taken in at the next frame, not before.
    WriteWords(file, first, 10);
    if (SpirvVal(file) != -1) {
        CHECK(SpirvVal(file) == 0);
    }
    CHECK(registry->Refresh() == 1);
    CHECK(registry->Find(kProgram) == nullptr);
    CHECK(registry->Poll() == 1);
    const auto module = registry->Find(kProgram);
    REQUIRE(module);
    CHECK(module->source == Source::Disk);
    CHECK(module->generation == 1);
    CHECK(module->hash == HashOf(first));
    CHECK(lines.Has("identity.spv loaded"));
    CHECK(registry->Refresh() == 0);

    // The file changes: read by Refresh (the watcher's work), taken in by Poll (the frame's start) and not before.
    WriteWords(file, second, 20);
    CHECK(registry->Refresh() == 1);
    CHECK(registry->Find(kProgram)->hash == HashOf(first));
    CHECK(registry->Poll() == 1);
    const auto reloaded = registry->Find(kProgram);
    CHECK(reloaded->hash == HashOf(second));
    CHECK(reloaded->generation == 2);
    CHECK(reloaded->words[2] == second[2]);
    CHECK(lines.Has("identity.spv reloaded"));
    // What a pass held before the reload is left as it was.
    CHECK(module->hash == HashOf(first));
    CHECK(module->words[2] == first[2]);

    // Bad files: each is refused with a line, and the program in use does not change.
    struct Bad {
        const char*           what;
        std::vector<uint8_t>  bytes;
        const char*           why;
    };
    std::vector<Bad> bad;
    {
        const std::vector<uint8_t> bytes = Bytes(second);
        bad.push_back({"empty", {}, "shorter than a SPIR-V header"});
        bad.push_back({"cut mid-word", std::vector<uint8_t>(bytes.begin(), bytes.begin() + 7), "not a multiple of 4"});
        bad.push_back({"cut mid-instruction", std::vector<uint8_t>(bytes.begin(), bytes.begin() + 24), "runs past the end"});
        std::vector<uint8_t> magic = bytes;
        magic[0] ^= 0xFF;
        bad.push_back({"bad magic", magic, "bad magic"});
        bad.push_back({"text", std::vector<uint8_t>(bytes.size(), 'x'), "bad magic"});

        // The same module with its entry point turned into a vertex program's (execution model 4 -> 0).
        std::vector<uint32_t> vertex = second;
        for (size_t at = 5; at < vertex.size(); at += vertex[at] >> 16) {
            if ((vertex[at] & 0xFFFF) == 15) {
                vertex[at + 1] = 0;
            }
        }
        bad.push_back({"another stage", Bytes(vertex), "another stage"});
    }

    int seconds = 30;
    size_t refusals = 0;
    for (const Bad& badFile : bad) {
        INFO(badFile.what);
        Write(file, badFile.bytes.data(), badFile.bytes.size(), seconds++);
        CHECK(registry->Refresh() == 1);
        CHECK(registry->Poll() == 0);
        CHECK(registry->Find(kProgram)->hash == HashOf(second));
        CHECK(lines.Has(badFile.why));
        ++refusals;
        CHECK(lines.Count("identity.spv refused") == refusals);
    }

    // A refused file is not read and refused again at every period: nothing changed, nothing is said.
    CHECK(registry->Refresh() == 0);
    CHECK(lines.Count("identity.spv refused") == refusals);

    // The good file comes back; then the same module saved again changes nothing.
    WriteWords(file, first, seconds++);
    CHECK(registry->Refresh() == 1);
    CHECK(registry->Poll() == 1);
    CHECK(registry->Find(kProgram)->hash == HashOf(first));
    CHECK(registry->Find(kProgram)->generation == 3);
    WriteWords(file, first, seconds++);
    CHECK(registry->Refresh() == 1);
    CHECK(registry->Poll() == 0);
    CHECK(registry->Find(kProgram)->generation == 3);

    // The file removed: no program of last resort, the pass is skipped.
    fs::remove(file);
    CHECK(registry->Refresh() == 1);
    CHECK(registry->Poll() == 1);
    CHECK(registry->Find(kProgram) == nullptr);
    CHECK(lines.Has("its file is gone"));
    CHECK(registry->Refresh() == 0);

    // And it comes back by itself when the file does.
    WriteWords(file, second, seconds++);
    CHECK(registry->Refresh() == 1);
    CHECK(registry->Poll() == 1);
    CHECK(registry->Find(kProgram)->hash == HashOf(second));

    fs::remove_all(root);
}

TEST_CASE("the data chain comes first, a loose file of it is reloaded, an archive's is not, a bad chain file falls back to the folder") {
    const std::vector<uint32_t> identity = Identity();
    REQUIRE(!identity.empty());
    const fs::path root = NewFolder();
    const fs::path file = IdentityFile(root);

    std::vector<uint32_t> chainWords = identity;
    chainWords[2] ^= 16;
    std::vector<uint32_t> diskWords = identity;
    diskWords[2] ^= 32;
    WriteWords(file, diskWords, 10);

    // In an archive (no stamp): it wins over the folder and never changes.
    {
        FakeChain chain;
        chain.Set(kChainPath, chainWords);
        Lines lines;
        RegistryDesc desc;
        desc.extensions = root;
        desc.chain = chain.Reader();
        desc.log = lines.Log();
        const auto registry = Registry::Create(desc);

        const auto module = registry->Find(kProgram);
        REQUIRE(module);
        CHECK(module->source == Source::Chain);
        CHECK(module->hash == HashOf(chainWords));
        CHECK(lines.Has(kChainPath));

        WriteWords(file, identity, 20);
        CHECK(registry->Refresh() == 0);  // an archive's program is not looked at again
        CHECK(registry->Poll() == 0);
        CHECK(registry->Find(kProgram)->hash == HashOf(chainWords));
    }

    // A loose file of Data\ (it has a stamp): reloaded when its stamp changes.
    {
        WriteWords(file, diskWords, 30);
        FakeChain chain;
        chain.stamped = true;
        chain.Set(kChainPath, chainWords);
        chain.stamps[kChainPath] = 1;
        Lines lines;
        RegistryDesc desc;
        desc.extensions = root;
        desc.chain = chain.Reader();
        desc.log = lines.Log();
        const auto registry = Registry::Create(desc);

        CHECK(registry->Find(kProgram)->hash == HashOf(chainWords));
        CHECK(registry->Refresh() == 0);

        std::vector<uint32_t> edited = identity;
        edited[2] ^= 64;
        chain.Set(kChainPath, edited);
        chain.stamps[kChainPath] = 2;
        CHECK(registry->Refresh() == 1);
        CHECK(registry->Poll() == 1);
        CHECK(registry->Find(kProgram)->hash == HashOf(edited));
        CHECK(registry->Find(kProgram)->source == Source::Chain);
        CHECK(registry->Find(kProgram)->generation == 2);
        CHECK(lines.Has("reloaded"));
    }

    // A chain file that is no module: refused, and the extension's folder gives its program.
    {
        FakeChain chain;
        chain.files[kChainPath] = std::vector<uint8_t>{1, 2, 3, 4, 5, 6, 7, 8};
        Lines lines;
        RegistryDesc desc;
        desc.extensions = root;
        desc.chain = chain.Reader();
        desc.log = lines.Log();
        const auto registry = Registry::Create(desc);

        const auto module = registry->Find(kProgram);
        REQUIRE(module);
        CHECK(module->source == Source::Disk);
        CHECK(module->hash == HashOf(diskWords));
        CHECK(lines.Has("looking in the extension folder"));
    }

    // Nothing in the chain, nothing in the folder: said once, skipped.
    {
        FakeChain chain;
        Lines lines;
        RegistryDesc desc;
        desc.extensions = root / "elsewhere";
        desc.chain = chain.Reader();
        desc.log = lines.Log();
        const auto registry = Registry::Create(desc);
        CHECK(registry->Find(kProgram) == nullptr);
        CHECK(lines.Has(kChainPath));
        CHECK(lines.Count("not found") == 1);
    }

    fs::remove_all(root);
}

TEST_CASE("the watcher thread takes a file in without the renderer reading the disk") {
    const std::vector<uint32_t> identity = Identity();
    REQUIRE(!identity.empty());
    const fs::path root = NewFolder();

    Lines lines;
    RegistryDesc desc;
    desc.extensions = root;
    desc.log = lines.Log();
    desc.watch = true;
    desc.period = std::chrono::milliseconds(20);
    auto registry = Registry::Create(desc);
    CHECK(registry->Find(kProgram) == nullptr);

    std::vector<uint32_t> changed = identity;
    changed[2] ^= 8;
    WriteWords(IdentityFile(root), changed, 1);

    // The "frames": only Poll and Find, which never read the disk once the program is known.
    std::shared_ptr<const Module> module;
    for (int frame = 0; frame < 300 && !module; ++frame) {
        registry->Poll();
        module = registry->Find(kProgram);
        if (!module) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    REQUIRE(module);
    CHECK(module->hash == HashOf(changed));
    CHECK(lines.Has("identity.spv loaded"));

    // Destroying the registry stops the watcher.
    const auto start = std::chrono::steady_clock::now();
    registry.reset();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));

    fs::remove_all(root);
}

TEST_CASE("CheckModule detects SPIR-V fragment discard/demote/terminate opcodes for ping-pong safety") {
    const std::vector<uint32_t> identity = Identity();
    REQUIRE(!identity.empty());

    std::string why;
    bool        mayDiscard = true;
    CHECK(CheckModule(identity, Stage::Pixel, &why, &mayDiscard));
    CHECK(!mayDiscard);

    // Minimal valid SPIR-V header + OpCapability Shader + OpEntryPoint Fragment + one discard opcode.
    for (const uint32_t op : { 238u, 252u, 4416u, 5380u }) {
        const std::vector<uint32_t> words = {
            0x07230203u, 0x00010500u, 0u, 2u, 0u,
            (2u << 16) | 17u, 1u,            // OpCapability Shader
            (3u << 16) | 15u, 4u, 1u,        // OpEntryPoint Fragment %1
            (1u << 16) | op,                 // discard / demote / terminate
        };
        bool detected = false;
        CHECK(CheckModule(words, Stage::Pixel, &why, &detected));
        CHECK(detected);
    }
}
