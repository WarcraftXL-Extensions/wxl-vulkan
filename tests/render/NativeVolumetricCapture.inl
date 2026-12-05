// Part of NativeVolumetricTest.cpp: the synthetic capture of a scene (its cells, its depths, the fog's
// passes and hooks) and the file it is written to.

namespace {
    struct Cell {
        uint32_t colour;
        float    raw;
    };

    bool g_allSky = false;  // every cell at the sky

    std::vector<Cell> Cells(const Scene& s, uint32_t count) {
        std::vector<Cell> out;
        uint32_t          seed = 0x2468ACE1u;
        for (uint32_t i = 0; i < count; ++i) {
            seed = seed * 1664525u + 1013904223u;
            Cell cell;
            cell.colour = 0xFF000000u | (seed >> 8);
            if (g_allSky || i % 7 == 3) {
                cell.raw = 1.0f;
            } else {
                // Distances from 5 to 900 yards: before the wall, in it and past it.
                const float t = static_cast<float>((i * 37u) % count) / static_cast<float>(count);
                const float z = 5.0f + 895.0f * t;
                const double d = std::clamp(static_cast<double>(s.view.depthRange[3]) + s.view.depthRange[2] / z, 0.0, 1.0);
                cell.raw = RawOfNdc(d);
            }
            out.push_back(cell);
        }
        return out;
    }

    uint32_t g_moved = 0;

    // WXL_HOST_VFOG_HOOKS: wxl.fog v3's hooks as fog/FogWall.cpp WritePasses writes them, with another extension's programs
    // (wxl-shared-test/stest_media, stest_layer): 0 none; 1 its media all zeros, 2 its media a fog of 0.02 a yard
    // (vfog_integrate_media, input 2); 3 its near layer leaving everything (T 1, no light), 4 a red layer half over the
    // scene 2 yards from the eye (vfog_apply's input 1, the layer's row after the block's at row 40.w).
    int g_hook = 0;
    constexpr uint32_t kLayerW = 32, kLayerH = 32;

    std::vector<uint8_t> Capture(uint32_t w, uint32_t h, uint32_t kCell, const Scene& sc, bool shot) {
        cap::Writer     w8;
        cap::FileHeader hdr{};
        hdr.magic         = cap::kMagic;
        hdr.version       = cap::kVersion;
        hdr.headerSize    = sizeof(hdr);
        hdr.api           = 1;
        hdr.width         = w;
        hdr.height        = h;
        hdr.engineFrame   = 1;
        hdr.sessionFrames = 1;
        hdr.mirror        = 1;
        w8.PutRecord(hdr);

        struct Vertex {
            float    x, y, z;
            uint32_t color;
        };
        const Vertex verts[6] = {
            { -1.0f, -1.0f, 0.0f, 0xFFFFFFFFu }, { 1.0f, -1.0f, 0.0f, 0xFFFFFFFFu }, { 1.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
            { -1.0f, -1.0f, 0.0f, 0xFFFFFFFFu }, { 1.0f, 1.0f, 0.0f, 0xFFFFFFFFu },  { -1.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
        };
        const uint64_t poolId = 0x1000ull, bufId = 0x2000ull;
        {
            cap::PoolRecord p{ poolId, 0, 0, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkPool);
            w8.PutRecord(p);
            w8.End(s);
        }
        {
            cap::DataRecord d{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
            size_t s = w8.Begin(cap::kChunkData);
            w8.PutRecord(d);
            w8.Put(verts, sizeof(verts));
            w8.End(s);
        }
        {
            cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 6, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkBuffer);
            w8.PutRecord(b);
            w8.End(s);
        }
        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        state.window[2] = static_cast<float>(h);
        state.window[3] = static_cast<float>(w);
        auto setIdent = [](cap::Matrix& m) {
            std::memset(&m, 0, sizeof(m));
            m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
        };
        setIdent(state.projection);
        setIdent(state.projNative);
        setIdent(state.xforms[8]);
        setIdent(state.xforms[9]);
        setIdent(state.xforms[10]);
        state.appMasterEnables = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8);
        state.primVertexMask   = 0x1u | 0x400u;
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        cap::RenderState rs[cap::kRenderStates]{};
        rs[13].words[0] = 1u;
        rs[15].words[0] = 1u;
        rs[16].words[0] = 0u;
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);
            w8.Put32(0xFF000000u);
            w8.End(s);
        }
        const uint32_t          cols = w / kCell, rows = h / kCell;
        const std::vector<Cell> cells = Cells(sc, cols * rows);
        uint32_t                draws = 0;
        for (uint32_t cy = 0; cy < rows; ++cy)
            for (uint32_t cx = 0; cx < cols; ++cx) {
                const Cell& cell  = cells[cy * cols + cx];
                state.viewport[0] = static_cast<float>(cx * kCell) / w;
                state.viewport[1] = static_cast<float>((cx + 1) * kCell) / w;
                state.viewport[2] = 1.0f - static_cast<float>((cy + 1) * kCell) / h;
                state.viewport[3] = 1.0f - static_cast<float>(cy * kCell) / h;
                state.viewport[4] = state.viewport[5] = cell.raw < 1.0f ? cell.raw : 1.0f;
                w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
                {
                    const size_t s = w8.Begin(cap::kChunkClear);
                    w8.Put32(1);
                    w8.Put32(cell.colour);
                    w8.End(s);
                }
                if (cell.raw < 1.0f) {
                    cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
                    const size_t    s = w8.Begin(cap::kChunkDraw);
                    w8.PutRecord(dr);
                    w8.End(s);
                    ++draws;
                }
            }
        state.viewport[0] = state.viewport[2] = state.viewport[4] = 0.0f;
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);

        // The passes as wxl-modern-adt describes them (its odd frame's volumes: any will do for one frame).
        vol::Pass passes[4];
        vol::Describe(sc.grid, false, passes);
        const uint32_t passCount = 4;
        auto writePass = [&](const vol::Pass& p, const void* bytes, uint32_t size, int32_t groupsX) {
            cap::NativePassRecord record{};
            record.abi        = cap::kNativePassAbi;
            record.flags      = p.flags;
            record.nameBytes  = static_cast<uint32_t>(std::strlen(p.name));
            record.paramBytes = size;
            record.inputCount = p.inputCount;
            std::memcpy(record.rect, p.rect, sizeof record.rect);
            if (groupsX > 0) record.rect[0] = groupsX;
            cap::NativePassInput inputs[4] = {};
            for (uint32_t i = 0; i < p.inputCount; ++i) {
                const uint64_t low = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p.inputs[i].texture));
                inputs[i]          = { p.inputs[i].kind, p.inputs[i].sampler, (static_cast<uint64_t>(p.inputs[i].reserved) << 32) | low };
            }
            REQUIRE(cap::NativePassInvalid(record, inputs) == nullptr);
            cap::WriteNativePass(w8, record, inputs, bytes, p.name);
        };
        for (uint32_t k = 0; k < passCount; ++k) {
            const vol::Pass& p = passes[k];
#ifdef WXL_HOST_VFOG_HOOKS
            // The other extension's pass, then the fog's with its volume named (shared), as FogWall.cpp does.
            auto shared = [&](const vol::Pass& base, const char* name, const char* volume, uint32_t size, const void* bytes, uint32_t bytesSize) {
                cap::NativePassRecord record{};
                record.abi        = cap::kNativePassAbi;
                record.flags      = base.flags;
                record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
                record.paramBytes = bytesSize;
                record.inputCount = base.inputCount + 1;
                std::memcpy(record.rect, base.rect, sizeof record.rect);
                cap::NativePassInput inputs[5] = {};
                std::string_view     strings[cap::kNativePassMaxInputs];
                for (uint32_t i = 0; i < base.inputCount; ++i) {
                    const uint64_t low = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base.inputs[i].texture));
                    inputs[i]          = { base.inputs[i].kind, base.inputs[i].sampler, (static_cast<uint64_t>(base.inputs[i].reserved) << 32) | low };
                }
                inputs[base.inputCount] = { cap::kNativeInputSharedVolume, cap::kNativeSamplerStorage,
                                            cap::NativeStringInputId(static_cast<uint32_t>(std::strlen(volume)), size) };
                strings[base.inputCount] = volume;
                REQUIRE(cap::NativePassInvalid(record, inputs) == nullptr);
                cap::WriteNativePass(w8, record, inputs, bytes, name, strings);
            };
            auto own = [&](const char* name, uint32_t number, uint32_t vw, uint32_t vh, uint32_t vd, const int32_t (&groups)[3], const void* bytes,
                           uint32_t bytesSize) {
                cap::NativePassRecord record{};
                record.abi        = cap::kNativePassAbi;
                record.flags      = cap::kNativePassCompute;
                record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
                record.paramBytes = bytesSize;
                record.inputCount = 1;
                record.rect[0] = groups[0], record.rect[1] = groups[1], record.rect[2] = groups[2];
                const cap::NativePassInput input = { cap::kNativeInputVolume, cap::kNativeSamplerStorage,
                                                     cap::NativeVolumeId(number, cap::kNativeVolumeRgba16f, vw, vh, vd) };
                REQUIRE(cap::NativePassInvalid(record, &input) == nullptr);
                cap::WriteNativePass(w8, record, &input, bytes, name);
            };
            const uint32_t gridSize = static_cast<uint32_t>(cap::NativeVolumeId(0, 0, sc.grid.x, sc.grid.y, sc.grid.z) >> 32);
            if ((g_hook == 1 || g_hook == 2) && k == 2) {
                const float    fogA   = g_hook == 2 ? 0.02f : 0.0f;
                const uint32_t m[8]   = { 0, 0, 0, 0, sc.grid.x, sc.grid.y, sc.grid.z, 0 };
                float          mf[8];
                std::memcpy(mf, m, sizeof m);
                mf[0] = mf[1] = mf[2] = fogA * 0.5f;
                mf[3] = fogA;
                const int32_t groups[3] = { static_cast<int32_t>((sc.grid.x + 7) / 8), static_cast<int32_t>((sc.grid.y + 7) / 8), static_cast<int32_t>(sc.grid.z) };
                own("wxl-shared-test/stest_media", 1, sc.grid.x, sc.grid.y, sc.grid.z, groups, mf, sizeof mf);
                shared(p, vol::kIntegrateMediaProgram, "wxl-shared-test:1", gridSize, sc.params.rows, sc.params.Bytes());
                continue;
            }
            if ((g_hook == 3 || g_hook == 4) && k == 3) {
                const float red = g_hook == 4 ? 0.4f : 0.0f, left = g_hook == 4 ? 0.5f : 1.0f;
                float       lf[12] = { red, 0.0f, 0.0f, left, 1.0e4f, 2.0f, 0.0f, 0.0f };
                const uint32_t size[4] = { kLayerW, kLayerH, 0, 0 };
                std::memcpy(lf + 8, size, sizeof size);
                const int32_t groups[3] = { static_cast<int32_t>(kLayerW / 8), static_cast<int32_t>(kLayerH / 8), 1 };
                own("wxl-shared-test/stest_layer", 2, kLayerW, kLayerH, 2, groups, lf, sizeof lf);
                vol::Params apply = sc.params;
                REQUIRE(apply.count < vol::kMaxRows);
                apply.rows[apply.count][0] = static_cast<float>(kLayerW);
                apply.rows[apply.count][1] = static_cast<float>(kLayerH);
                apply.rows[40][3]          = static_cast<float>(apply.count);
                ++apply.count;
                shared(p, p.name, "wxl-shared-test:2", static_cast<uint32_t>(cap::NativeVolumeId(0, 0, kLayerW, kLayerH, 2) >> 32), apply.rows,
                       apply.Bytes());
                continue;
            }
#endif
            writePass(p, p.params ? static_cast<const void*>(sc.params.rows) : nullptr, p.params ? sc.params.Bytes() : 0u, 0);
        }
        if (shot) {
            g_moved = 0;
            const std::vector<float> volume = vol::PlainVolume(sc.params, sc.grid);
            std::vector<uint32_t>    px(static_cast<size_t>(w) * h);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const Cell&    cell = cells[(y / kCell) * cols + x / kCell];
                    const uint32_t in   = cell.colour;
                    const float    target[3] = { ((in >> 16) & 255) / 255.0f, ((in >> 8) & 255) / 255.0f, (in & 255) / 255.0f };
                    float          out[3]    = { target[0], target[1], target[2] };
                    float          fogged[4] = {};
                    const bool any = vol::PlainPixel(sc.params, sc.grid, volume, x + 0.5f, y + 0.5f, cell.raw, fogged);
                    if (any)
                        for (int i = 0; i < 3; ++i) out[i] = target[i] * (1.0f - fogged[3]) + std::clamp(fogged[i], 0.0f, 1.0f) * fogged[3];
                    auto byte = [](float v) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
                    px[static_cast<size_t>(y) * w + x] = 0xFF000000u | (byte(out[0]) << 16) | (byte(out[1]) << 8) | byte(out[2]);
                    float moved = 0.0f;
                    for (int i = 0; i < 3; ++i) moved = std::max(moved, std::fabs(out[i] - target[i]));
                    g_moved += moved > 2.0f / 255.0f ? 1u : 0u;
                }
            const size_t s = w8.Begin(cap::kChunkShot);
            w8.Put32(w);
            w8.Put32(h);
            w8.Put(px.data(), px.size() * 4);
            w8.End(s);
        }
        {
            cap::EndRecord er{};
            er.draws  = draws;
            er.clears = cols * rows + 1;
            const size_t s = w8.Begin(cap::kChunkEnd);
            w8.PutRecord(er);
            w8.End(s);
        }
        return w8.Bytes();
    }

    bool WriteFile(const std::string& path, const std::vector<uint8_t>& bytes) {
        FILE* f = nullptr;
        if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return false;
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        return ok;
    }
}
