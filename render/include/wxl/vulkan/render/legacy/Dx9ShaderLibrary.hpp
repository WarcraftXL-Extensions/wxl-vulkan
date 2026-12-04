// Every SPIR-V module the engine made from the game's Direct3D 9 programs, translated once.
//
// One library per engine, shared by its switch sessions and the background build:
//   - at the engine's start, the pack (Dx9ShaderPack.hpp, <game>\Cache\VulkanShaders) is read on a thread of
//     its own: a program found there is never translated again;
//   - once the client's archive chain is complete, BuildBase reads the game's .bls the way IShaderLoad picks
//     them (Dx9Bls.hpp) and translates, on one thread below normal priority (CPU, disk and memory: Windows'
//     background mode), each program the library lacks, in both variants (Dx9Variant), then writes the pack;
//   - a draw's program (GxReplay, OnShader) is looked up by the XXH64 of its bytecode: the programs the client or
//     an extension makes at run time, which no .bls holds, are translated at their first sight, kept, and
//     written to the pack at the session's end: the next session finds them there.
//
// Two engines (the game's and a bench's) may share the folder: a save first takes in what the other wrote.
// Thread-safe: Get, BuildBase, Save and the lines from any thread.

#ifndef WXL_VULKAN_RENDER_LEGACY_DX9SHADERLIBRARY_HPP
#define WXL_VULKAN_RENDER_LEGACY_DX9SHADERLIBRARY_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/legacy/Dx9Bls.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderPack.hpp"

namespace wxl::vulkan::render::legacy {

    /// Translates @p bytecode in @p variant (DecodeDx9 then TranslateDx9). The NoAlphaTest variant of a program
    /// that is not a pixel program writing oC0 is refused ("no such variant"): it would be the default one.
    Dx9Module TranslateDx9Module(std::span<const uint8_t> bytecode, Dx9Variant variant);

    /// True when @p module (the default variant) has a NoAlphaTest variant: a pixel program writing oC0.
    bool HasNoAlphaTestVariant(const Dx9Module& module);

    struct Dx9ShaderLibraryDesc {
        std::filesystem::path folder;  ///< the pack's folder (<game>\Cache\VulkanShaders); empty: kept in memory only
        Logger                log;
    };

    class Dx9ShaderLibrary {
        public:
        /// The library of @p desc, its pack being read on a thread of its own.
        static std::shared_ptr<Dx9ShaderLibrary> Open(Dx9ShaderLibraryDesc desc);

        /// Stop, then waits for the pack's read; saves nothing.
        ~Dx9ShaderLibrary();
        Dx9ShaderLibrary(const Dx9ShaderLibrary&) = delete;
        Dx9ShaderLibrary& operator=(const Dx9ShaderLibrary&) = delete;

        /// The module of @p bytecode in @p variant: from the library (the first call waits for the pack's read),
        /// else translated now, on the caller's thread, and kept. @p translated says which. Never null.
        std::shared_ptr<const Dx9Module> Get(std::span<const uint8_t> bytecode, Dx9Variant variant, bool* translated = nullptr);

        /// Starts the background build of the game's .bls from @p source (see the file's head); once per library,
        /// later calls do nothing. Writes one line when done ("render: vulkan shaders: the game's .bls ...").
        void BuildBase(Dx9BlsSource source);

        /// Waits for the background build, when one was started.
        void WaitBase();

        /// Stops the background build at its next program (its source may go away after) and waits for it.
        void Stop();

        /// Writes the pack when the library holds modules it lacks. Returns what it did, for a log line
        /// ("pack written: ...", "pack unchanged", "no pack: memory only", "pack not written: <why>").
        std::string Save();

        /// The draws' share since the last call, for the session's line (GxReplay counts through Get).
        struct SessionCounts {
            uint32_t asked = 0;       ///< Get calls
            uint32_t fromLibrary = 0;
            uint32_t translated = 0;
            uint32_t refused = 0;     ///< of the translated, refused by the translator
            double   translateMs = 0;
            double   waitedMs = 0;    ///< waiting for the pack's read
        };
        SessionCounts TakeSessionCounts();

        /// Ends a switch session: saves, then writes its line ("render: vulkan shaders (session): ...").
        void EndSession();

        /// Modules held now.
        size_t Size();

        const std::filesystem::path& PackPath() const { return m_pack; }

        private:
        Dx9ShaderLibrary() = default;

        struct KeyHash {
            size_t operator()(const Dx9ModuleKey& key) const noexcept {
                return static_cast<size_t>(key.hash ^ (static_cast<uint64_t>(key.size) << 1) ^ (static_cast<uint64_t>(key.variant) << 62));
            }
        };
        using Entry = std::shared_ptr<const Dx9PackEntry>;

        void ReadPack();
        void WaitLoaded();
        void BaseThread(Dx9BlsSource source);
        /// The module of @p key, or null.
        Entry Find(const Dx9ModuleKey& key);
        /// Keeps @p entry unless the key is held already; returns the one held. @p unsaved: the pack lacks it.
        Entry Insert(Dx9PackEntry&& entry, bool unsaved);
        /// The pack's last write time and size, to tell whether another engine wrote it since.
        std::pair<int64_t, uint64_t> PackStamp() const;

        Dx9ShaderLibraryDesc  m_desc;
        std::filesystem::path m_pack;  ///< empty: memory only

        std::shared_mutex                                 m_lock;  ///< m_modules
        std::unordered_map<Dx9ModuleKey, Entry, KeyHash>  m_modules;
        std::atomic<uint32_t>                             m_unsaved{ 0 };  ///< modules added since the last read or write

        std::mutex              m_loadLock;
        std::condition_variable m_loadDone;
        bool                    m_loaded = false;
        std::thread             m_loadThread;

        std::mutex                    m_saveLock;  ///< one save at a time; m_stamp
        std::pair<int64_t, uint64_t>  m_stamp{ 0, 0 };

        std::atomic<bool> m_baseStarted{ false };
        std::atomic<bool> m_stop{ false };
        std::thread       m_baseThread;

        std::mutex    m_countsLock;
        SessionCounts m_counts;
    };

} // namespace wxl::vulkan::render::legacy

#endif
