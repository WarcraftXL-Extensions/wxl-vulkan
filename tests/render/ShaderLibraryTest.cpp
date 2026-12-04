// The translated programs kept on disk: the pack's format and its robustness (cut short, a byte changed, another
// translator's file, a refused write), the library's lookups, its background build of the game's .bls (the profile
// IShaderLoad picks) and two engines saving into the same folder. No GPU: the translator alone.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "Dx9Assembler.hpp"
#include "wxl/vulkan/render/legacy/Dx9Bls.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderPack.hpp"

#include <windows.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::legacy;
using namespace wxl::vulkan::render::tests;

namespace {
    // A pass-through vertex program and a textured pixel program writing oC0 (so it has the NoAlphaTest variant).
    std::vector<uint8_t> VertexProgram(uint32_t row = 0) {
        Program vs(false);
        vs.Dcl(kUsagePosition, 0, Dst(V, 0));
        vs.Dcl(kUsagePosition, 0, Dst(O, 0));
        vs.Op(kDx9Add, { Dst(O, 0), Src(V, 0), Src(C, row) });
        return vs.Bytes();
    }

    std::vector<uint8_t> PixelProgram(uint32_t row = 0) {
        Program ps(true);
        ps.Dcl(kUsageTexcoord, 0, Dst(V, 0));
        ps.DclSampler(2, 0);
        ps.Op(kDx9Tex, { Dst(R, 0), Src(V, 0), Src(S, 0) });
        ps.Op(kDx9Mul, { Dst(OC, 0), Src(R, 0), Src(C, row) });
        return ps.Bytes();
    }

    std::filesystem::path NewFolder(const char* name) {
        static std::atomic<int> next = 0;
        const std::filesystem::path folder = std::filesystem::temp_directory_path() /
            ("wxl-host-shader-library-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(next++) + "-" + name);
        std::filesystem::remove_all(folder);
        std::filesystem::create_directories(folder);
        return folder;
    }

    std::vector<uint8_t> ReadAll(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), {});
    }

    void WriteAll(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    Dx9PackEntry Entry(const std::vector<uint8_t>& code, Dx9Variant variant) {
        return { Dx9KeyOf(code.data(), code.size(), variant), TranslateDx9Module(code, variant) };
    }

    // A .bls of @p programs (CGxShader::Load: three header words, the size, the code padded to 4).
    std::vector<uint8_t> Bls(const std::vector<std::vector<uint8_t>>& programs) {
        std::vector<uint8_t> out = { 'H', 'S', 'X', 'G', 0x03, 0x00, 0x01, 0x00, 0, 0, 0, 0 };
        for (const auto& code : programs) {
            uint32_t header[4] = { 1, 2, 3, static_cast<uint32_t>(code.size()) };
            out.insert(out.end(), reinterpret_cast<uint8_t*>(header), reinterpret_cast<uint8_t*>(header) + 16);
            out.insert(out.end(), code.begin(), code.end());
            out.resize((out.size() + 3) & ~size_t{ 3 }, 0);
        }
        return out;
    }

    Dx9BlsSource SourceOf(const std::map<std::string, std::vector<uint8_t>>& files) {
        Dx9BlsSource source;
        source.list = [&files](std::string_view folder) {
            std::vector<std::string> out;
            for (const auto& [path, bytes] : files)
                if (path.starts_with(folder)) out.push_back(path);
            return out;
        };
        source.read = [&files](std::string_view path, std::vector<uint8_t>& bytes) {
            const auto found = files.find(std::string(path));
            if (found == files.end()) return false;
            bytes = found->second;
            return true;
        };
        return source;
    }

    std::shared_ptr<Dx9ShaderLibrary> OpenLibrary(const std::filesystem::path& folder) {
        Dx9ShaderLibraryDesc desc;
        desc.folder = folder;
        return Dx9ShaderLibrary::Open(std::move(desc));
    }

    void CheckSame(const Dx9Module& a, const Dx9Module& b) {
        CHECK(a.translation.spirv == b.translation.spirv);
        CHECK(a.translation.stage == b.translation.stage);
        CHECK(a.translation.inputs == b.translation.inputs);
        CHECK(a.translation.colorTargets == b.translation.colorTargets);
        CHECK(a.translation.samplers == b.translation.samplers);
        CHECK(a.translation.floatRows == b.translation.floatRows);
        CHECK(a.translation.kills == b.translation.kills);
        CHECK(a.error == b.error);
    }
}

TEST_CASE("a pack keeps every module as it was translated") {
    const auto folder = NewFolder("round");
    const auto vs = VertexProgram(), ps = PixelProgram();
    const std::vector<uint8_t> broken = { 0x00, 0x01, 0xFE, 0xFF, 0xFF, 0xFF, 0, 0 };  // vs_1_0: refused
    std::vector<Dx9PackEntry> entries = { Entry(vs, Dx9Variant::Default), Entry(ps, Dx9Variant::Default), Entry(ps, Dx9Variant::NoAlphaTest),
                                          Entry(broken, Dx9Variant::Default) };
    REQUIRE(entries[0].module.Valid());
    REQUIRE(entries[2].module.Valid());
    REQUIRE_FALSE(entries[3].module.Valid());
    CHECK(entries[1].module.translation.spirv != entries[2].module.translation.spirv);  // the alpha test is in one only

    std::vector<const Dx9PackEntry*> view;
    for (const auto& e : entries) view.push_back(&e);
    std::string error;
    const auto pack = Dx9PackFile(folder);
    REQUIRE(WriteDx9Pack(pack, view, error));

    std::vector<Dx9PackEntry> back;
    const Dx9PackRead read = ReadDx9Pack(pack, back);
    CHECK(read.state == Dx9PackState::Whole);
    REQUIRE(back.size() == entries.size());
    for (size_t i = 0; i < back.size(); i++) {
        CHECK(back[i].key == entries[i].key);
        CheckSame(back[i].module, entries[i].module);
    }

    // Nothing but the pack is left in the folder (the temporary file was renamed).
    size_t files = 0;
    for (const auto& e : std::filesystem::directory_iterator(folder)) files += e.is_regular_file();
    CHECK(files == 1);
    std::filesystem::remove_all(folder);
}

TEST_CASE("a damaged or cut short pack keeps the entries before the first broken one") {
    const auto folder = NewFolder("damage");
    std::vector<Dx9PackEntry> entries;
    for (uint32_t row = 0; row < 4; row++) entries.push_back(Entry(VertexProgram(row), Dx9Variant::Default));
    std::vector<const Dx9PackEntry*> view;
    for (const auto& e : entries) view.push_back(&e);
    const std::vector<uint8_t> whole = EncodeDx9Pack(view);
    const auto pack = Dx9PackFile(folder);
    const size_t last = whole.size() - (64 + entries[3].module.translation.spirv.size() * 4);  // the 4th entry's header

    SUBCASE("cut short in the last entry") {
        WriteAll(pack, std::vector<uint8_t>(whole.begin(), whole.end() - 7));
        std::vector<Dx9PackEntry> back;
        CHECK(ReadDx9Pack(pack, back).state == Dx9PackState::Salvaged);
        CHECK(back.size() == 3);
    }
    SUBCASE("a byte of the last entry's module changed") {
        std::vector<uint8_t> bytes = whole;
        bytes[last + 64 + 12] ^= 0x40;
        WriteAll(pack, bytes);
        std::vector<Dx9PackEntry> back;
        CHECK(ReadDx9Pack(pack, back).state == Dx9PackState::Salvaged);
        REQUIRE(back.size() == 3);
        CheckSame(back[2].module, entries[2].module);
    }
    SUBCASE("a byte of the first entry changed: nothing kept") {
        std::vector<uint8_t> bytes = whole;
        bytes[40 + 64 + 4] ^= 0x01;
        WriteAll(pack, bytes);
        std::vector<Dx9PackEntry> back;
        CHECK(ReadDx9Pack(pack, back).state == Dx9PackState::Salvaged);
        CHECK(back.empty());
    }
    SUBCASE("another translator's pack is ignored") {
        std::vector<uint8_t> bytes = whole;
        bytes[12] ^= 0x7F;  // FileHeader::translator
        WriteAll(pack, bytes);
        std::vector<Dx9PackEntry> back;
        CHECK(ReadDx9Pack(pack, back).state == Dx9PackState::OtherVersion);
        CHECK(back.empty());
    }
    SUBCASE("not a pack") {
        WriteAll(pack, { 1, 2, 3 });
        std::vector<Dx9PackEntry> back;
        CHECK(ReadDx9Pack(pack, back).state == Dx9PackState::Unreadable);
    }
    SUBCASE("a write the disk refuses leaves the old pack") {
        WriteAll(pack, whole);
        std::string error;
        CHECK_FALSE(WriteDx9Pack(folder / "missing-folder" / "dx9.pack", view, error));
        CHECK_FALSE(error.empty());
        CHECK(ReadAll(pack) == whole);
    }
    std::filesystem::remove_all(folder);
}

TEST_CASE("the library translates a program once, ever") {
    const auto folder = NewFolder("library");
    const auto vs = VertexProgram(), ps = PixelProgram();
    {
        const auto library = OpenLibrary(folder);
        bool translated = false;
        const auto first = library->Get(ps, Dx9Variant::Default, &translated);
        CHECK(translated);
        REQUIRE(first->Valid());
        CHECK(HasNoAlphaTestVariant(*first));
        library->Get(ps, Dx9Variant::Default, &translated);
        CHECK_FALSE(translated);
        library->Get(ps, Dx9Variant::NoAlphaTest, &translated);
        CHECK(translated);
        library->Get(vs, Dx9Variant::Default, &translated);
        CHECK_FALSE(HasNoAlphaTestVariant(*library->Get(vs, Dx9Variant::Default)));
        const auto counts = library->TakeSessionCounts();
        CHECK(counts.asked == 5);
        CHECK(counts.translated == 3);
        CHECK(counts.fromLibrary == 2);
        CHECK(library->Save().starts_with("pack written: 3 modules"));
        CHECK(library->Save().starts_with("pack unchanged"));
    }
    {
        const auto library = OpenLibrary(folder);
        bool translated = true;
        const auto module = library->Get(ps, Dx9Variant::NoAlphaTest, &translated);
        CHECK_FALSE(translated);
        CheckSame(*module, TranslateDx9Module(ps, Dx9Variant::NoAlphaTest));
        library->Get(vs, Dx9Variant::Default, &translated);
        CHECK_FALSE(translated);
        CHECK(library->TakeSessionCounts().translated == 0);
    }
    std::filesystem::remove_all(folder);
}

TEST_CASE("the background build takes the profile IShaderLoad would load") {
    const auto folder = NewFolder("base");
    const auto vs = VertexProgram(), ps = PixelProgram(), ps2 = PixelProgram(1);
    const std::map<std::string, std::vector<uint8_t>> files = {
        { "shaders\\vertex\\vs_3_0\\model.bls", Bls({ vs, vs }) },             // the same program twice: translated once
        { "shaders\\vertex\\vs_2_0\\model.bls", Bls({ VertexProgram(7) }) },   // hidden by vs_3_0: never read
        { "shaders\\pixel\\ps_3_0\\water.bls", { 'H', 'S', 'X', 'G', 0, 0 } }, // not a GXSH 0x10003 file: IShaderLoad falls back
        { "shaders\\pixel\\ps_2_0\\water.bls", Bls({ ps }) },
        { "shaders\\pixel\\ps_3_0\\ui.bls", Bls({ ps2 }) },
        { "shaders\\pixel\\ps_3_0\\notes.txt", { 1 } },
    };
    {
        const auto library = OpenLibrary(folder);
        library->BuildBase(SourceOf(files));
        library->WaitBase();
        CHECK(library->Size() == 5);  // vs, ps and ps2 with their variants without the alpha test
        bool translated = true;
        library->Get(VertexProgram(7), Dx9Variant::Default, &translated);
        CHECK(translated);  // the hidden vs_2_0 file was not taken
    }
    {
        const auto library = OpenLibrary(folder);
        bool translated = true;
        library->Get(ps, Dx9Variant::NoAlphaTest, &translated);
        CHECK_FALSE(translated);
        library->Get(ps2, Dx9Variant::Default, &translated);
        CHECK_FALSE(translated);
    }

    std::vector<std::string> chosen;
    const Dx9BlsCensus census = FindGameBls(SourceOf(files), [&](Dx9BlsFile&& file) { chosen.push_back(file.path + " " + file.profile); });
    CHECK(census.names == 3);
    CHECK(census.files == 3);
    CHECK(census.fallbacks == 1);
    CHECK(census.invalid == 1);
    std::filesystem::remove_all(folder);
}

TEST_CASE("two engines saving into one folder keep both their modules") {
    const auto folder = NewFolder("two");
    const auto a = OpenLibrary(folder), b = OpenLibrary(folder);
    a->Get(VertexProgram(1), Dx9Variant::Default);
    b->Get(VertexProgram(2), Dx9Variant::Default);
    CHECK(a->Save().starts_with("pack written: 1 modules"));
    CHECK(b->Save().find("1 from another engine's save") != std::string::npos);
    const auto c = OpenLibrary(folder);
    bool translated = true;
    c->Get(VertexProgram(1), Dx9Variant::Default, &translated);
    CHECK_FALSE(translated);
    c->Get(VertexProgram(2), Dx9Variant::Default, &translated);
    CHECK_FALSE(translated);
    std::filesystem::remove_all(folder);
}
