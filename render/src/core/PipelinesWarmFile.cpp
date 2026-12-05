// The warm file: the descriptions and programs of the pipelines of the last sessions, read at start and written at
// the end beside the cache (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "core/PipelinesInternal.hpp"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>

namespace wxl::vulkan::render::core {

    using namespace detail;

    namespace {
        constexpr uint32_t kWarmMagic = 0x5750534Du;  // 'MSPW'
        /// The keys and the programs' hashes are XXH3. A file of another version is ignored, then
        /// written again at the end of the session: the warm-up starts cold once.
        constexpr uint32_t kWarmVersion = 2;
        /// A description no session asked for in this many sessions is left out of the warm file (a guess).
        constexpr uint32_t kWarmKeepSessions = 8;

        struct WarmHeader {
            uint32_t magic = kWarmMagic;
            uint32_t version = kWarmVersion;
            uint32_t recordBytes = 0;
            uint32_t session = 0;
            uint32_t codes = 0;
            uint32_t records = 0;
        };
    }

    Pipelines::WarmRecord Pipelines::Record(const GraphicsPipelineDesc& desc, uint64_t key) {
        WarmRecord r;
        r.key = key;
        const ShaderCode* codes[2] = { &desc.vertex, &desc.fragment };

        for (uint32_t i = 0; i < 2; i++) {
            WarmStage& stage = r.stages[i];
            stage.codeKey = codes[i]->codeKey ? codes[i]->codeKey : CodeKey(codes[i]->words, codes[i]->bytes);
            strncpy_s(stage.entry, codes[i]->entry ? codes[i]->entry : "main", _TRUNCATE);
            stage.constantCount = (std::min)(codes[i]->constantCount, kMaxSpecialization);

            for (uint32_t c = 0; c < stage.constantCount; c++) {
                stage.constants[c] = codes[i]->constants[c];
            }
        }

        r.vertexLayout = desc.vertexLayout;
        r.topology = static_cast<uint32_t>(desc.topology);
        r.polygonMode = static_cast<uint32_t>(desc.polygonMode);
        r.samples = static_cast<uint32_t>(desc.samples);
        r.alphaToCoverage = desc.alphaToCoverage ? 1u : 0u;
        r.colorCount = desc.colorCount;

        for (uint32_t i = 0; i < kMaxColorTargets; i++) {
            const BlendTarget& b = desc.blend[i];
            r.colorFormats[i] = static_cast<uint32_t>(desc.colorFormats[i]);
            const uint32_t fields[8] = { static_cast<uint32_t>(b.enable), static_cast<uint32_t>(b.srcColor), static_cast<uint32_t>(b.dstColor),
                                         static_cast<uint32_t>(b.colorOp), static_cast<uint32_t>(b.srcAlpha), static_cast<uint32_t>(b.dstAlpha),
                                         static_cast<uint32_t>(b.alphaOp), static_cast<uint32_t>(b.writeMask) };
            std::memcpy(r.blend[i], fields, sizeof(fields));
        }

        r.depthFormat = static_cast<uint32_t>(desc.depthFormat);
        return r;
    }

    void Pipelines::LoadWarm() {
        const std::string path = m_cacheFile + ".warm";
        std::vector<uint8_t> bytes;
        m_session = 1;

        if (!ReadFile(path, bytes)) {
            m_warmReport.state = "no warm file yet (" + path + ")";
            return;
        }

        WarmHeader header;
        size_t at = sizeof(header);

        if (bytes.size() < sizeof(header) || (std::memcpy(&header, bytes.data(), sizeof(header)), header.magic != kWarmMagic) ||
            header.version != kWarmVersion || header.recordBytes != sizeof(WarmRecord)) {
            const bool ours = bytes.size() >= sizeof(header) && header.magic == kWarmMagic;
            m_warmReport.state = ours && header.version < kWarmVersion
                                     ? std::format("warm file of version {} ({} KiB), ignored: version {} hashes the keys with XXH3, "
                                                   "this session's pipelines are written over it ({})",
                                                   header.version, bytes.size() >> 10, kWarmVersion, path)
                                     : "warm file of another version, ignored (" + path + ")";
            return;
        }

        m_session = header.session + 1;

        for (uint32_t i = 0; i < header.codes; i++) {
            uint64_t key = 0;
            uint32_t words = 0;

            if (at + 12 > bytes.size()) {
                break;
            }

            std::memcpy(&key, bytes.data() + at, 8);
            std::memcpy(&words, bytes.data() + at + 8, 4);
            at += 12;

            if (at + static_cast<size_t>(words) * 4 > bytes.size()) {
                break;
            }

            std::vector<uint32_t> code(words);
            std::memcpy(code.data(), bytes.data() + at, static_cast<size_t>(words) * 4);
            at += static_cast<size_t>(words) * 4;
            m_warmCodes.emplace(key, std::move(code));
        }

        for (uint32_t i = 0; i < header.records && at + sizeof(WarmRecord) <= bytes.size(); i++, at += sizeof(WarmRecord)) {
            WarmRecord r;
            std::memcpy(&r, bytes.data() + at, sizeof(r));

            if (!m_warmCodes.contains(r.stages[0].codeKey) || !m_warmCodes.contains(r.stages[1].codeKey) || m_warmKeys.contains(r.key) ||
                r.colorCount > kMaxColorTargets || r.vertexLayout.bindingCount > kMaxVertexBindings ||
                r.vertexLayout.attributeCount > kMaxVertexAttributes) {
                continue;
            }

            m_warmKeys.emplace(r.key, static_cast<uint32_t>(m_warmRecords.size()));
            m_warm.emplace(r.key, WarmEntry {});
            m_warmRecords.push_back(r);
        }

        m_warmReport.known = static_cast<uint32_t>(m_warmRecords.size());
        m_warmReport.state = std::format("{} descriptions and {} programs from {} ({} KiB), session {}", m_warmRecords.size(), m_warmCodes.size(),
                                         path, bytes.size() >> 10, m_session);
    }

    void Pipelines::SaveWarm() {
        std::vector<WarmRecord> records;
        std::unordered_map<uint64_t, bool> used;

        for (uint64_t key : m_warmUsed) {
            used[key] = true;
        }

        for (const WarmRecord& r : m_warmRecords) {
            WarmRecord kept = r;

            if (used.contains(r.key)) {
                kept.lastSession = m_session;
            }

            if (m_session - kept.lastSession < kWarmKeepSessions) {
                records.push_back(kept);
            }
        }

        records.insert(records.end(), m_newRecords.begin(), m_newRecords.end());
        std::vector<uint8_t> out(sizeof(WarmHeader));
        std::unordered_map<uint64_t, bool> written;
        uint32_t codes = 0;

        auto put = [&out](const void* data, size_t size) {
            const uint8_t* b = static_cast<const uint8_t*>(data);
            out.insert(out.end(), b, b + size);
        };

        for (const WarmRecord& r : records) {
            for (const WarmStage& stage : r.stages) {
                if (written.contains(stage.codeKey)) {
                    continue;
                }

                const std::vector<uint32_t>* code = nullptr;

                if (auto a = m_warmCodes.find(stage.codeKey); a != m_warmCodes.end()) {
                    code = &a->second;
                } else if (auto b = m_newCodes.find(stage.codeKey); b != m_newCodes.end()) {
                    code = &b->second;
                }

                if (!code) {
                    continue;
                }

                const uint32_t words = static_cast<uint32_t>(code->size());
                put(&stage.codeKey, 8);
                put(&words, 4);
                put(code->data(), static_cast<size_t>(words) * 4);
                written.emplace(stage.codeKey, true);
                codes++;
            }
        }

        for (const WarmRecord& r : records) {
            put(&r, sizeof(r));
        }

        WarmHeader header;
        header.recordBytes = sizeof(WarmRecord);
        header.session = m_session;
        header.codes = codes;
        header.records = static_cast<uint32_t>(records.size());
        std::memcpy(out.data(), &header, sizeof(header));

        // Written beside, then moved over, as the cache.
        const std::string path = m_cacheFile + ".warm";
        const std::string temporary = path + ".tmp";
        FILE* file = nullptr;

        if (fopen_s(&file, temporary.c_str(), "wb") != 0 || !file) {
            return;
        }

        const bool ok = std::fwrite(out.data(), 1, out.size(), file) == out.size();
        std::fclose(file);
        std::error_code error;

        if (ok) {
            std::filesystem::rename(temporary, path, error);
        }
    }

} // namespace wxl::vulkan::render::core
