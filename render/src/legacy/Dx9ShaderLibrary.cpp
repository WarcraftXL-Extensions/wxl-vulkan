// The engine's translated programs, kept on disk (Dx9ShaderLibrary.hpp).

#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <system_error>
#include <tuple>
#include <vector>
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"

namespace wxl::vulkan::render::legacy {

    namespace {
        double MsSince(std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }

        // Older translators' packs, and temporary files a crash left (older than an hour: another engine may be
        // writing its own now).
        void Sweep(const std::filesystem::path& folder, const std::filesystem::path& pack) {
            std::error_code ec;
            const auto now = std::filesystem::file_time_type::clock::now();

            for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
                const std::filesystem::path& path = entry.path();
                const std::string name = path.filename().string();
                std::error_code ignored;

                if (name.starts_with("dx9-v") && path.extension() == ".pack" && path != pack) {
                    std::filesystem::remove(path, ignored);
                } else if (path.extension() == ".tmp" && now - entry.last_write_time(ignored) > std::chrono::hours(1)) {
                    std::filesystem::remove(path, ignored);
                }
            }
        }
    }

    Dx9Module TranslateDx9Module(std::span<const uint8_t> bytecode, Dx9Variant variant) {
        Dx9Module module;
        Dx9Program program;

        if (bytecode.empty()) {
            module.error = "no bytecode";
            return module;
        }

        if (!DecodeDx9(bytecode.data(), bytecode.size(), program, &module.error)) {
            if (module.error.empty()) module.error = "not decoded";
            return module;
        }

        Dx9TranslateOptions options;
        options.alphaTest = variant != Dx9Variant::NoAlphaTest;

        if (!TranslateDx9(program, module.translation, &module.error, options)) {
            module.translation = {};
            if (module.error.empty()) module.error = "not translated";
            return module;
        }

        if (variant == Dx9Variant::NoAlphaTest && !HasNoAlphaTestVariant(module)) {
            module = {};
            module.error = "no such variant: not a pixel program writing oC0";
        }

        return module;
    }

    bool HasNoAlphaTestVariant(const Dx9Module& module) {
        return module.Valid() && module.translation.stage == Dx9Stage::Pixel && (module.translation.colorTargets & 1u) != 0;
    }

    std::shared_ptr<Dx9ShaderLibrary> Dx9ShaderLibrary::Open(Dx9ShaderLibraryDesc desc) {
        std::shared_ptr<Dx9ShaderLibrary> library(new Dx9ShaderLibrary());
        library->m_desc = std::move(desc);

        if (library->m_desc.folder.empty()) {
            library->m_loaded = true;
            return library;
        }

        library->m_pack = Dx9PackFile(library->m_desc.folder);
        library->m_loadThread = std::thread([raw = library.get()] { raw->ReadPack(); });
        return library;
    }

    Dx9ShaderLibrary::~Dx9ShaderLibrary() {
        Stop();

        if (m_loadThread.joinable()) {
            m_loadThread.join();
        }
    }

    void Dx9ShaderLibrary::Stop() {
        m_stop = true;

        if (m_baseThread.joinable()) {
            m_baseThread.join();
        }
    }

    std::pair<int64_t, uint64_t> Dx9ShaderLibrary::PackStamp() const {
        WIN32_FILE_ATTRIBUTE_DATA data = {};

        if (m_pack.empty() || !GetFileAttributesExW(m_pack.c_str(), GetFileExInfoStandard, &data)) {
            return { 0, 0 };
        }

        return { (static_cast<int64_t>(data.ftLastWriteTime.dwHighDateTime) << 32) | data.ftLastWriteTime.dwLowDateTime,
                 (static_cast<uint64_t>(data.nFileSizeHigh) << 32) | data.nFileSizeLow };
    }

    void Dx9ShaderLibrary::ReadPack() {
        SetThreadDescription(GetCurrentThread(), L"wxl-host-shader-pack");
        const auto start = std::chrono::steady_clock::now();
        std::error_code made;
        std::filesystem::create_directories(m_desc.folder, made);
        Sweep(m_desc.folder, m_pack);

        std::vector<Dx9PackEntry> entries;
        const Dx9PackRead read = ReadDx9Pack(m_pack, entries);
        {
            std::unique_lock lock(m_lock);
            m_modules.reserve(entries.size() + 4096);

            for (Dx9PackEntry& entry : entries) {
                const Dx9ModuleKey key = entry.key;
                m_modules.try_emplace(key, std::make_shared<const Dx9PackEntry>(std::move(entry)));
            }
        }

        // A damaged pack is rewritten at the next save, with what was kept and what comes.
        if (read.state == Dx9PackState::Salvaged || read.state == Dx9PackState::Unreadable || read.state == Dx9PackState::OtherVersion) {
            m_unsaved = 1;
        }

        {
            std::lock_guard save(m_saveLock);
            m_stamp = PackStamp();
        }

        const size_t held = Size();
        {
            std::lock_guard lock(m_loadLock);
            m_loaded = true;
        }
        m_loadDone.notify_all();
        m_desc.log.Info("render: vulkan shaders: pack {}: {}, {} modules ({} announced, {:.1f} MiB) read in {:.1f} ms{}",
                        m_pack.string(), Dx9PackStateName(read.state), held, read.announced, read.bytes / 1048576.0, MsSince(start),
                        made ? std::format(" (the folder cannot be made: {})", made.message()) : std::string());
    }

    void Dx9ShaderLibrary::WaitLoaded() {
        std::unique_lock lock(m_loadLock);
        m_loadDone.wait(lock, [this] { return m_loaded; });
    }

    size_t Dx9ShaderLibrary::Size() {
        std::shared_lock lock(m_lock);
        return m_modules.size();
    }

    Dx9ShaderLibrary::Entry Dx9ShaderLibrary::Find(const Dx9ModuleKey& key) {
        std::shared_lock lock(m_lock);
        const auto found = m_modules.find(key);
        return found == m_modules.end() ? nullptr : found->second;
    }

    Dx9ShaderLibrary::Entry Dx9ShaderLibrary::Insert(Dx9PackEntry&& entry, bool unsaved) {
        auto made = std::make_shared<const Dx9PackEntry>(std::move(entry));
        std::unique_lock lock(m_lock);
        const auto [at, inserted] = m_modules.try_emplace(made->key, made);

        if (inserted && unsaved) {
            m_unsaved++;
        }

        return at->second;
    }

    std::shared_ptr<const Dx9Module> Dx9ShaderLibrary::Get(std::span<const uint8_t> bytecode, Dx9Variant variant, bool* translated) {
        double waited = 0;
        {
            std::unique_lock lock(m_loadLock);

            if (!m_loaded) {
                const auto start = std::chrono::steady_clock::now();
                m_loadDone.wait(lock, [this] { return m_loaded; });
                waited = MsSince(start);
            }
        }

        const Dx9ModuleKey key = Dx9KeyOf(bytecode.data(), bytecode.size(), variant);
        Entry entry = Find(key);
        const bool made = entry == nullptr;
        double ms = 0;

        if (made) {
            const auto start = std::chrono::steady_clock::now();
            Dx9Module module = TranslateDx9Module(bytecode, variant);
            ms = MsSince(start);
            entry = Insert({ key, std::move(module) }, true);
        }

        {
            std::lock_guard lock(m_countsLock);
            m_counts.asked++;
            m_counts.waitedMs += waited;

            if (made) {
                m_counts.translated++;
                m_counts.refused += !entry->module.Valid();
                m_counts.translateMs += ms;
            } else {
                m_counts.fromLibrary++;
            }
        }

        if (translated) {
            *translated = made;
        }

        return std::shared_ptr<const Dx9Module>(entry, &entry->module);
    }

    void Dx9ShaderLibrary::BuildBase(Dx9BlsSource source) {
        if (m_baseStarted.exchange(true)) {
            return;
        }

        m_baseThread = std::thread([this, source = std::move(source)] { BaseThread(source); });
    }

    void Dx9ShaderLibrary::WaitBase() {
        if (m_baseThread.joinable()) {
            m_baseThread.join();
        }
    }

    void Dx9ShaderLibrary::BaseThread(Dx9BlsSource source) {
        SetThreadDescription(GetCurrentThread(), L"wxl-host-shader-base");
        // Windows' background mode: the lowest CPU priority, and low disk and memory priority for this thread.
        SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        WaitLoaded();
        const auto start = std::chrono::steady_clock::now();

        uint32_t programs = 0, held = 0, translated = 0, variants = 0, refused = 0;
        std::string firstRefusal;
        std::unordered_map<Dx9ModuleKey, bool, KeyHash> seen;
        std::vector<std::span<const uint8_t>> codes;

        Dx9BlsSource guarded = source;
        guarded.read = [&](std::string_view path, std::vector<uint8_t>& bytes) { return !m_stop && source.read(path, bytes); };

        // One program in one variant: true when it was there already.
        auto ensure = [&](std::span<const uint8_t> code, Dx9Variant variant, const std::string& where, Entry& out) {
            const Dx9ModuleKey key = Dx9KeyOf(code.data(), code.size(), variant);

            if ((out = Find(key))) {
                return true;
            }

            out = Insert({ key, TranslateDx9Module(code, variant) }, true);

            if (!out->module.Valid()) {
                refused++;
                if (firstRefusal.empty()) firstRefusal = where + ": " + out->module.error;
            }

            return false;
        };

        const Dx9BlsCensus census = FindGameBls(guarded, [&](Dx9BlsFile&& file) {
            SplitBls(file.bytes, codes);

            for (size_t i = 0; i < codes.size() && !m_stop; i++) {
                programs++;

                if (!seen.try_emplace(Dx9KeyOf(codes[i].data(), codes[i].size(), Dx9Variant::Default), true).second) {
                    continue;
                }

                const std::string where = std::format("{} #{}", file.path, i);
                Entry base;
                bool there = ensure(codes[i], Dx9Variant::Default, where, base);
                translated += !there;

                if (HasNoAlphaTestVariant(base->module)) {
                    Entry variant;
                    const bool variantThere = ensure(codes[i], Dx9Variant::NoAlphaTest, where + " (no alpha test)", variant);
                    variants += !variantThere;
                    there = there && variantThere;
                }

                held += there;
            }
        });

        const double ms = MsSince(start);
        const std::string saved = m_stop ? std::string("pack not written: the engine stops") : Save();
        std::string profiles;
        const auto list = Dx9BlsProfiles();

        for (size_t p = 0; p < list.size(); p++) {
            if (census.byProfile[p]) profiles += std::format("{}{} {}", profiles.empty() ? "" : ", ", list[p].name, census.byProfile[p]);
        }

        m_desc.log.Info("render: vulkan shaders: the game's .bls: {} files for {} names ({}; {} at a lower profile, {} not GXSH 0x10003, "
                        "{} unreadable), {} programs, {} distinct: {} already in the library, {} translated and {} variants without the alpha "
                        "test in {:.1f} ms on one background thread ({} refused{}){}; {}",
                        census.files, census.names, profiles.empty() ? "none" : profiles, census.fallbacks, census.invalid, census.unread,
                        programs, seen.size(), held, translated, variants, ms, refused,
                        firstRefusal.empty() ? std::string() : ", the first: " + firstRefusal, m_stop ? " (stopped early)" : "", saved);
    }

    std::string Dx9ShaderLibrary::Save() {
        if (m_pack.empty()) {
            return "no pack: memory only";
        }

        WaitLoaded();
        std::lock_guard save(m_saveLock);
        const auto start = std::chrono::steady_clock::now();
        uint32_t merged = 0;

        // Another engine wrote the pack since: what it holds that this library lacks comes in first.
        const std::pair<int64_t, uint64_t> stamp = PackStamp();

        if (stamp.first != 0 && stamp != m_stamp) {
            std::vector<Dx9PackEntry> disk;
            ReadDx9Pack(m_pack, disk);
            const size_t before = Size();

            for (Dx9PackEntry& entry : disk) {
                Insert(std::move(entry), false);
            }

            merged = static_cast<uint32_t>(Size() - before);
            m_stamp = stamp;
        }

        std::vector<Entry> entries;
        uint32_t fresh = 0;
        {
            std::shared_lock lock(m_lock);

            if (m_unsaved == 0) {
                return std::format("pack unchanged ({} modules{})", m_modules.size(),
                                   merged ? std::format(", {} taken from another engine's save", merged) : std::string());
            }

            fresh = m_unsaved.exchange(0);
            entries.reserve(m_modules.size());

            for (const auto& [key, entry] : m_modules) {
                entries.push_back(entry);
            }
        }

        // The same modules always give the same file.
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return std::tie(a->key.hash, a->key.size, a->key.variant) < std::tie(b->key.hash, b->key.size, b->key.variant);
        });
        std::vector<const Dx9PackEntry*> view;
        view.reserve(entries.size());

        for (const Entry& entry : entries) {
            view.push_back(entry.get());
        }

        std::string error;

        if (!WriteDx9Pack(m_pack, view, error)) {
            m_unsaved += fresh;
            return std::format("pack not written: {} ({})", error, m_pack.string());
        }

        m_stamp = PackStamp();
        return std::format("pack written: {} modules ({} new{}), {:.1f} MiB in {:.1f} ms, read back and checked", view.size(), fresh,
                           merged ? std::format(", {} from another engine's save", merged) : std::string(), m_stamp.second / 1048576.0,
                           MsSince(start));
    }

    Dx9ShaderLibrary::SessionCounts Dx9ShaderLibrary::TakeSessionCounts() {
        std::lock_guard lock(m_countsLock);
        const SessionCounts counts = m_counts;
        m_counts = {};
        return counts;
    }

    void Dx9ShaderLibrary::EndSession() {
        const SessionCounts c = TakeSessionCounts();
        const std::string saved = Save();
        m_desc.log.Info("render: vulkan shaders (session): the draws asked {} programs: {} from the library, {} translated in {:.1f} ms "
                        "({} refused); waited {:.1f} ms for the pack's read; the library holds {}; {}",
                        c.asked, c.fromLibrary, c.translated, c.translateMs, c.refused, c.waitedMs, Size(), saved);
    }

} // namespace wxl::vulkan::render::legacy
