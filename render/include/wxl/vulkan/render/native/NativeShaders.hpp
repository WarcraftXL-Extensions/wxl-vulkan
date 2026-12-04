// The registry of native programs: the custom programs (grading, fog, water, anti-aliasing...)
// the passes of the switch run, written in HLSL (SM 6.6), compiled to SPIR-V by DXC when the repositories are built
// (cmake/NativeShaders.cmake) and delivered as FILES, never inside the engine's DLL. The engine has no compiler at
// run time. (The utility programs the engine embeds itself, copies and blits, are not part of this.)
//
// A program is named "<extension>/<name>" (one namespace per extension: no collision) and has a stage (the usual one,
// a pixel program run over a full-screen triangle, is Stage::Pixel). Its file is looked for, in this order:
//   1. the client's data chain (the MPQs and Data\): Shaders\Native\<extension>\<name>.spv, through the reader the
//      engine hands over (ClientFiles): a patch delivers or replaces a program;
//   2. the extension's folder: <extensions>\<extension>\shaders\<name>.spv.
// A vertex or compute program's file is <name>.vs.spv or <name>.cs.spv.
//
// A program found nowhere is reported once by a line of the log; Find returns null and the pass is skipped. There is
// no program of last resort.
//
// Hot reload: a free file (the extension's folder, and a loose file of Data\ when the chain reader can stamp it) is read
// again when it changes; a file inside an MPQ is not. Threads: Find, Poll and Names belong to the renderer's thread,
// which calls Poll once per frame; the watcher thread (RegistryDesc::watch) and Refresh() read the disk and check
// what they read, and never change what Find returns: Poll swaps the results in at the frame's start, so a program does
// not change in the middle of a frame and reading a file never blocks the renderer. (Find reads a program's file
// itself, once, the first time that program is asked for.)
//
// A file that is not a SPIR-V module for the program's stage is refused with a line of the log, and the program in use
// stays. The module is checked in full by spirv-val (vulkan1.3) by wxl-host-shaderc and by the build's tests; here only what
// can reach a driver and crash it is checked: the header, the instruction stream's framing, an entry point of the
// right stage.

#ifndef WXL_VULKAN_RENDER_NATIVE_NATIVESHADERS_HPP
#define WXL_VULKAN_RENDER_NATIVE_NATIVESHADERS_HPP

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include "wxl/vulkan/render/base/Log.hpp"

namespace wxl::vulkan::render::native {

    enum class Stage : uint8_t {
        Pixel,
        Vertex,
        Compute,
    };

    /// "ps", "vs" or "cs".
    const char* StageName(Stage stage);

    /// The file of a program called @p name (without its extension namespace) for @p stage: "<name>.spv" for a
    /// pixel program, else "<name>.<stage>.spv".
    std::string FileName(std::string_view name, Stage stage);

    /// Splits "<extension>/<name>". False when it is not one (an empty part, a character other than letters, digits
    /// '_', '-' and '.', a part starting with '.').
    bool SplitProgramName(std::string_view program, std::string* extension, std::string* name);

    /// Where a module in use came from.
    enum class Source : uint8_t {
        Chain,  ///< the client's data chain (an MPQ, or a loose file of Data\)
        Disk,   ///< the extension's folder
    };
    const char* SourceName(Source source);

    /// A module in use, immutable (a pipeline made from it is keyed by its hash).
    struct Module {
        std::string            program;           ///< "<extension>/<name>"
        Stage                  stage = Stage::Pixel;
        Source                 source = Source::Disk;
        std::vector<uint32_t>  words;             ///< the SPIR-V module
        uint64_t               hash = 0;          ///< XXH64 of the words: changes whenever the module does
        uint32_t               generation = 0;    ///< 1 for the first file taken in, +1 at each change
        bool                   mayDiscard = false;///< true when SPIR-V contains OpKill / OpDemoteToHelperInvocation(EXT) / OpTerminateInvocation
    };

    /// Checks @p words as a module for @p stage. True when sound; else false with the reason in @p why.
    /// Header (magic, version 1.0 to 1.6, a bound), instructions that exactly fill the module, an OpEntryPoint of the
    /// stage's execution model, the Shader capability. It is not spirv-val.
    /// When @p mayDiscard is non-null, receives whether the module contains a fragment discard/demote/terminate opcode.
    bool CheckModule(std::span<const uint32_t> words, Stage stage, std::string* why, bool* mayDiscard = nullptr);

    /// The engine's reader of the client's data chain (ClientFiles). Paths are the client's: "Shaders\Native\...".
    struct ChainReader {
        /// Reads @p path whole. False when no archive nor loose file of the chain has it.
        std::function<bool(const std::string& path, std::vector<uint8_t>& bytes)> read;
        /// Optional: a number that changes when the file's content does (a loose file's size and time), or none when
        /// it is inside an archive (or absent). With it a loose file of Data\ is reloaded when it changes.
        std::function<std::optional<uint64_t>(const std::string& path)> stamp;
    };

    struct RegistryDesc {
        std::filesystem::path       extensions;      ///< the Extensions folder: <extensions>\<extension>\shaders\<name>.spv
        ChainReader                 chain;           ///< empty: no data chain (tools, tests)
        Logger                      log;
        bool                        watch = false;   ///< start the watcher thread (the game); tests call Refresh
        std::chrono::milliseconds   period{250};     ///< the watcher's period (an estimate: a saved file is seen in 250 ms)
    };

    class Registry {
        public:
        /// The registry of @p desc. Writes one line.
        static std::unique_ptr<Registry> Create(RegistryDesc desc);

        /// Stops the watcher.
        ~Registry();
        Registry(const Registry&) = delete;
        Registry& operator=(const Registry&) = delete;

        /// The module of @p program ("<extension>/<name>") for @p stage; null when no file has it (the first time,
        /// one line says where it was looked for) or the file is not sound. What the caller holds does not change
        /// when a file is reloaded.
        std::shared_ptr<const Module> Find(std::string_view program, Stage stage = Stage::Pixel);

        /// Takes in what the watcher (or Refresh) has read since the last call. Once per frame. Returns the number of
        /// programs whose module changed (taken in, replaced, or gone with its file). Never reads the disk.
        uint32_t Poll();

        /// Reads, on the caller's thread, each program asked for whose free file changed since last time, and keeps
        /// the result for the next Poll. The watcher calls this every period. Returns the files that changed (taken
        /// in or refused).
        uint32_t Refresh();

        /// "program:stage" of every program asked for so far, sorted.
        std::vector<std::string> Names() const;

        /// A data file of @p extension (a native pass's kNativeInputFile), @p path a client data path with '/'
        /// (NativePathValid): read whole from the data chain (the path with '\'), else from
        /// <extensions>\<extension>\data\<path>. False when neither has it (or it is larger than @p maxBytes); @p where
        /// says which read it ("data chain" or the folder's file), or where it was looked for. On the caller's thread;
        /// not watched (read once).
        bool ReadData(std::string_view extension, std::string_view path, std::vector<uint8_t>& bytes, std::string& where,
                      uint64_t maxBytes) const;

        private:
        Registry() = default;

        struct Key {
            std::string program;
            Stage       stage;
            bool operator<(const Key& other) const {
                return program != other.program ? program < other.program : stage < other.stage;
            }
        };

        /// What Refresh remembers of a program's free files, to read them again only when they change.
        struct Seen {
            std::optional<uint64_t>          chain;          ///< the data chain's stamp of the file (none: absent, or in an archive)
            bool                             present = false;///< the extension folder's file exists
            std::filesystem::file_time_type  time{};
            uint64_t                         size = 0;
            bool operator==(const Seen&) const = default;
        };

        /// What a program is: the module in use (null: none), where to look, and what was seen.
        struct Entry {
            std::shared_ptr<const Module>  current;
            std::filesystem::path          file;       ///< <extensions>\<extension>\shaders\<name>.spv; empty: invalid name
            std::string                    chainPath;  ///< Shaders\Native\<extension>\<name>.spv; empty: invalid name
            Seen                           seen;
            uint64_t                       inUse = 0;  ///< hash of the module in use (or about to be), 0 none
            uint32_t                       generation = 0;
        };

        struct Pending {
            Key                            key;
            std::shared_ptr<const Module>  module;  ///< null: the file is gone
        };

        enum class Outcome { Found, Refused, Missing };

        Seen Probe(const Entry& entry) const;
        /// Reads and checks one program's file, the data chain's first, then the extension's folder. Logs a refusal.
        /// Remembers in entry.seen what it looked at (before it read: a change while reading is seen next time).
        std::shared_ptr<Module> Read(const Key& key, Entry& entry, Outcome& outcome);
        void Watch(std::stop_token stop);

        std::filesystem::path          m_extensions;
        ChainReader                    m_chain;
        Logger                         m_log;
        std::chrono::milliseconds      m_period{};
        std::map<Key, Entry>           m_entries;   // (m_mutex)
        std::vector<Pending>           m_pending;   // (m_mutex)
        mutable std::mutex             m_mutex;
        std::mutex                     m_refreshMutex;
        std::mutex                     m_wakeMutex;
        std::condition_variable_any    m_wake;
        std::jthread                   m_watcher;
    };

} // namespace wxl::vulkan::render::native

#endif
