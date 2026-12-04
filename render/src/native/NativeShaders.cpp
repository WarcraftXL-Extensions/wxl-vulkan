// The registry of native programs: see wxl/vulkan/render/native/NativeShaders.hpp.

#include "wxl/vulkan/render/native/NativeShaders.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <system_error>

#include "wxl/vulkan/render/legacy/Hash64.hpp"

namespace wxl::vulkan::render::native {

    namespace {
        constexpr uint32_t kSpirvMagic = 0x07230203u;
        constexpr uint32_t kOpEntryPoint = 15;
        constexpr uint32_t kOpCapability = 17;
        constexpr uint32_t kOpDemoteToHelperInvocation = 238;
        constexpr uint32_t kOpKill = 252;
        constexpr uint32_t kOpTerminateInvocation = 4416;
        constexpr uint32_t kOpDemoteToHelperInvocationEXT = 5380;
        constexpr uint32_t kCapabilityShader = 1;
        constexpr uint64_t kMaxFileBytes = 4u << 20;  // A guess: no native program comes near 4 MiB; a bigger file is a mistake

        uint32_t ExecutionModelOf(Stage stage) {
            switch (stage) {
                case Stage::Vertex: return 0;
                case Stage::Pixel: return 4;
                case Stage::Compute: return 5;
            }
            return ~0u;
        }

        uint64_t HashOf(std::span<const uint32_t> words) {
            return legacy::XxHash64(words.data(), words.size_bytes());
        }

        std::string Quoted(const std::string& program, Stage stage) {
            return "'" + program + "' (" + StageName(stage) + ")";
        }

        bool NamePart(std::string_view part) {
            if (part.empty() || part.front() == '.') {
                return false;
            }
            for (const char c : part) {
                const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
                if (!ok) {
                    return false;
                }
            }
            return true;
        }

        /// Words of @p bytes checked for @p stage; null with @p why when not sound.
        std::shared_ptr<Module> Make(const std::string& program, Stage stage, Source source, const std::vector<uint8_t>& bytes, std::string& why) {
            if (bytes.size() > kMaxFileBytes) {
                why = "too large";
                return nullptr;
            }
            if (bytes.size() % 4 != 0) {
                why = std::to_string(bytes.size()) + " bytes, not a multiple of 4";
                return nullptr;
            }
            auto module = std::make_shared<Module>();
            module->words.resize(bytes.size() / 4);
            if (!bytes.empty()) {
                std::memcpy(module->words.data(), bytes.data(), bytes.size());
            }
            if (!CheckModule(module->words, stage, &why, &module->mayDiscard)) {
                return nullptr;
            }
            module->program = program;
            module->stage = stage;
            module->source = source;
            module->hash = HashOf(module->words);
            return module;
        }

        bool ReadFile(const std::filesystem::path& path, uint64_t size, std::vector<uint8_t>& bytes) {
            bytes.assign(size, 0);
            std::ifstream file(path, std::ios::binary);
            file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
            return static_cast<bool>(file) && static_cast<uint64_t>(file.gcount()) == size;
        }
    }

    const char* StageName(Stage stage) {
        switch (stage) {
            case Stage::Pixel: return "ps";
            case Stage::Vertex: return "vs";
            case Stage::Compute: return "cs";
        }
        return "?";
    }

    const char* SourceName(Source source) {
        return source == Source::Chain ? "data chain" : "extension folder";
    }

    std::string FileName(std::string_view name, Stage stage) {
        std::string file(name);
        if (stage != Stage::Pixel) {
            file += '.';
            file += StageName(stage);
        }
        return file + ".spv";
    }

    bool SplitProgramName(std::string_view program, std::string* extension, std::string* name) {
        const size_t slash = program.find('/');
        if (slash == std::string_view::npos || program.find('/', slash + 1) != std::string_view::npos) {
            return false;
        }
        const std::string_view first = program.substr(0, slash);
        const std::string_view second = program.substr(slash + 1);
        if (!NamePart(first) || !NamePart(second)) {
            return false;
        }
        if (extension) {
            *extension = std::string(first);
        }
        if (name) {
            *name = std::string(second);
        }
        return true;
    }

    bool CheckModule(std::span<const uint32_t> words, Stage stage, std::string* why, bool* mayDiscard) {
        if (mayDiscard) {
            *mayDiscard = false;
        }
        auto refuse = [&](const char* reason) {
            if (why) {
                *why = reason;
            }
            return false;
        };

        if (words.size() < 5) {
            return refuse("shorter than a SPIR-V header");
        }
        if (words[0] != kSpirvMagic) {
            return refuse("not SPIR-V (bad magic number)");
        }
        const uint32_t version = words[1];
        if ((version >> 24) != 0 || (version & 0xFF) != 0 || ((version >> 16) & 0xFF) != 1 || ((version >> 8) & 0xFF) > 6) {
            return refuse("SPIR-V version outside 1.0 to 1.6");
        }
        if (words[3] == 0) {
            return refuse("id bound is 0");
        }

        bool shader = false;
        bool rightStage = false;
        bool otherStage = false;
        bool discards = false;
        size_t at = 5;
        while (at < words.size()) {
            const uint32_t count = words[at] >> 16;
            const uint32_t op = words[at] & 0xFFFF;
            if (count == 0 || at + count > words.size()) {
                return refuse("an instruction runs past the end of the module (or has no length)");
            }
            if (op == kOpCapability && count >= 2 && words[at + 1] == kCapabilityShader) {
                shader = true;
            } else if (op == kOpEntryPoint && count >= 2) {
                (words[at + 1] == ExecutionModelOf(stage) ? rightStage : otherStage) = true;
            } else if (op == kOpKill || op == kOpDemoteToHelperInvocation || op == kOpDemoteToHelperInvocationEXT ||
                       op == kOpTerminateInvocation) {
                discards = true;
            }
            at += count;
        }

        if (!shader) {
            return refuse("no Shader capability");
        }
        if (!rightStage) {
            return refuse(otherStage ? "its entry point is for another stage" : "no entry point");
        }
        if (mayDiscard) {
            *mayDiscard = discards;
        }
        return true;
    }

    std::unique_ptr<Registry> Registry::Create(RegistryDesc desc) {
        std::unique_ptr<Registry> registry(new Registry());
        registry->m_extensions = std::move(desc.extensions);
        registry->m_chain = std::move(desc.chain);
        registry->m_log = desc.log;
        registry->m_period = desc.period;

        const bool watching = desc.watch && !registry->m_extensions.empty();
        registry->m_log.Info("render: native shaders: extensions folder {}, data chain {}{}",
                             registry->m_extensions.empty() ? std::string("none") : registry->m_extensions.string(),
                             registry->m_chain.read ? "yes" : "no", watching ? ", watching the free files" : "");

        if (watching) {
            Registry* self = registry.get();
            registry->m_watcher = std::jthread([self](std::stop_token stop) { self->Watch(stop); });
        }
        return registry;
    }

    Registry::~Registry() {
        m_watcher.request_stop();
        // The jthread joins when destroyed (declared last: destroyed first).
    }

    void Registry::Watch(std::stop_token stop) {
        while (!stop.stop_requested()) {
            Refresh();
            std::unique_lock lock(m_wakeMutex);
            m_wake.wait_for(lock, stop, m_period, [] { return false; });
        }
    }

    Registry::Seen Registry::Probe(const Entry& entry) const {
        Seen seen;
        if (m_chain.stamp && !entry.chainPath.empty()) {
            seen.chain = m_chain.stamp(entry.chainPath);
        }
        if (!entry.file.empty()) {
            std::error_code error;
            seen.present = std::filesystem::is_regular_file(entry.file, error) && !error;
            if (seen.present) {
                seen.time = std::filesystem::last_write_time(entry.file, error);
                seen.size = std::filesystem::file_size(entry.file, error);
                if (error) {
                    seen.present = false;  // being replaced at this very moment: seen again at the next period
                }
            }
        }
        return seen;
    }

    std::shared_ptr<Module> Registry::Read(const Key& key, Entry& entry, Outcome& outcome) {
        entry.seen = Probe(entry);
        outcome = Outcome::Missing;
        std::vector<uint8_t> bytes;
        std::string why;

        if (m_chain.read && m_chain.read(entry.chainPath, bytes)) {
            outcome = Outcome::Refused;
            if (auto module = Make(key.program, key.stage, Source::Chain, bytes, why)) {
                outcome = Outcome::Found;
                return module;
            }
            m_log.Warning("render: native shader {}: {} refused ({}); looking in the extension folder", Quoted(key.program, key.stage), entry.chainPath, why);
        }

        if (entry.seen.present) {
            outcome = Outcome::Refused;
            if (entry.seen.size > kMaxFileBytes) {
                m_log.Warning("render: native shader {}: {} refused (too large); the program in use stays", Quoted(key.program, key.stage), entry.file.filename().string());
                return nullptr;
            }
            if (!ReadFile(entry.file, entry.seen.size, bytes)) {
                // Unreadable now (a tool holds it): forget the stamp so that the next period reads it again.
                entry.seen.present = false;
                outcome = Outcome::Missing;
                m_log.Warning("render: native shader {}: {} cannot be read now; tried again at the next period", Quoted(key.program, key.stage), entry.file.filename().string());
                return nullptr;
            }
            if (auto module = Make(key.program, key.stage, Source::Disk, bytes, why)) {
                outcome = Outcome::Found;
                return module;
            }
            m_log.Warning("render: native shader {}: {} refused ({}); the program in use stays", Quoted(key.program, key.stage), entry.file.filename().string(), why);
        }
        return nullptr;
    }

    std::shared_ptr<const Module> Registry::Find(std::string_view program, Stage stage) {
        const Key key{std::string(program), stage};
        {
            std::lock_guard lock(m_mutex);
            const auto found = m_entries.find(key);
            if (found != m_entries.end()) {
                return found->second.current;
            }
        }

        // First sight: its file is read now, here, once.
        Entry entry;
        std::string extension;
        std::string name;
        if (!SplitProgramName(program, &extension, &name)) {
            m_log.Warning("render: native shader {}: not a program name (\"<extension>/<name>\"); the pass is skipped", Quoted(key.program, stage));
        } else {
            const std::string file = FileName(name, stage);
            entry.chainPath = "Shaders\\Native\\" + extension + "\\" + file;
            if (!m_extensions.empty()) {
                entry.file = m_extensions / extension / "shaders" / file;
            }
            Outcome outcome = Outcome::Missing;
            auto module = Read(key, entry, outcome);
            if (module) {
                entry.inUse = module->hash;
                entry.generation = 1;
                module->generation = 1;
                entry.current = module;
                m_log.Info("render: native shader {}: loaded from {} ({} words, hash {:016x})", Quoted(key.program, stage),
                           module->source == Source::Chain ? entry.chainPath : entry.file.string(), module->words.size(), module->hash);
            } else if (outcome == Outcome::Missing) {
                m_log.Warning("render: native shader {}: not found (looked for {}{}{}); the pass is skipped", Quoted(key.program, stage),
                              m_chain.read ? entry.chainPath : std::string("no data chain"), entry.file.empty() ? "" : " and ",
                              entry.file.string());
            }
        }

        std::lock_guard lock(m_mutex);
        return m_entries.emplace(key, std::move(entry)).first->second.current;
    }

    uint32_t Registry::Poll() {
        std::lock_guard lock(m_mutex);
        uint32_t changed = 0;
        for (Pending& pending : m_pending) {
            const auto found = m_entries.find(pending.key);
            if (found != m_entries.end()) {
                found->second.current = std::move(pending.module);
                ++changed;
            }
        }
        m_pending.clear();
        return changed;
    }

    std::vector<std::string> Registry::Names() const {
        std::lock_guard lock(m_mutex);
        std::vector<std::string> names;
        for (const auto& entry : m_entries) {
            names.push_back(entry.first.program + ":" + StageName(entry.first.stage));
        }
        return names;
    }

    uint32_t Registry::Refresh() {
        std::lock_guard refreshing(m_refreshMutex);

        std::vector<std::pair<Key, Entry>> snapshot;
        {
            std::lock_guard lock(m_mutex);
            for (const auto& [key, entry] : m_entries) {
                if (!entry.file.empty() || !entry.chainPath.empty()) {
                    snapshot.emplace_back(key, entry);
                }
            }
        }

        uint32_t changed = 0;
        for (auto& [key, entry] : snapshot) {
            // A program that comes from an archive never changes: nothing to look at.
            const bool fromArchive = entry.current && entry.current->source == Source::Chain && !entry.seen.chain;
            if (fromArchive) {
                continue;
            }

            const Seen now = Probe(entry);
            if (now == entry.seen) {
                continue;
            }
            ++changed;

            Outcome outcome = Outcome::Missing;
            auto module = Read(key, entry, outcome);  // also remembers the stamps it read under
            if (module && module->hash != entry.inUse) {
                entry.inUse = module->hash;
                module->generation = ++entry.generation;
                m_log.Info("render: native shader {}: {} {} ({} words, hash {:016x}, used from the next frame)", Quoted(key.program, key.stage),
                           module->source == Source::Chain ? entry.chainPath : entry.file.filename().string(),
                           module->generation == 1 ? "loaded" : "reloaded", module->words.size(), module->hash);
                std::lock_guard lock(m_mutex);
                m_pending.push_back(Pending{key, std::move(module)});
            } else if (!module && outcome == Outcome::Missing && entry.inUse != 0) {
                entry.inUse = 0;
                m_log.Warning("render: native shader {}: its file is gone; the pass is skipped", Quoted(key.program, key.stage));
                std::lock_guard lock(m_mutex);
                m_pending.push_back(Pending{key, nullptr});
            }

            std::lock_guard lock(m_mutex);
            Entry& stored = m_entries.at(key);
            stored.seen = entry.seen;
            stored.inUse = entry.inUse;
            stored.generation = entry.generation;
        }

        return changed;
    }

    bool Registry::ReadData(std::string_view extension, std::string_view path, std::vector<uint8_t>& bytes, std::string& where,
                            uint64_t maxBytes) const {
        std::string chainPath(path);
        for (char& c : chainPath) {
            if (c == '/') c = '\\';
        }
        if (m_chain.read && m_chain.read(chainPath, bytes)) {
            if (bytes.size() <= maxBytes) {
                where = "data chain " + chainPath;
                return true;
            }
            bytes.clear();
        }
        std::filesystem::path file;
        if (!m_extensions.empty()) {
            file = m_extensions / std::string(extension) / "data";
            for (size_t at = 0; at <= path.size();) {
                const size_t slash = (std::min)(path.find('/', at), path.size());
                file /= std::string(path.substr(at, slash - at));
                at = slash + 1;
            }
        }
        std::error_code ec;
        const uint64_t size = file.empty() ? 0 : std::filesystem::file_size(file, ec);
        if (!file.empty() && !ec && size <= maxBytes && ReadFile(file, size, bytes)) {
            where = file.string();
            return true;
        }
        bytes.clear();
        where = "data chain " + chainPath + (file.empty() ? std::string(", no extension folder") : ", " + file.string());
        return false;
    }

} // namespace wxl::vulkan::render::native
