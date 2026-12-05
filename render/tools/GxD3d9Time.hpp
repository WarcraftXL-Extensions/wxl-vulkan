// The replay of wxl-vulkan-gx-d3d9-time: a capture stream sink that draws the programmable draws on a D3D9 device
// and times them with D3D9 timestamp queries.

#pragma once

#include <windows.h>
#include <d3d9.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Stream.hpp"

namespace wxl::vulkan::tools::d3d9time {

    namespace cap = wxl::host::capture;

    template <class T>
    void Release(T*& p) {
        if (p) p->Release();
        p = nullptr;
    }

    struct Options {
        std::string capture, out;
        uint32_t    repeat = 20, drawTimings = 0, preload = 300;
        int         adapter = -1;
    };

    class D3d9Replay final : public cap::StreamSink {
        public:
        explicit D3d9Replay(const Options& opt) : m_opt(opt) {}
        ~D3d9Replay() override { Shutdown(); }

        bool Init(uint32_t w, uint32_t h);
        bool Run(const std::vector<uint8_t>& bytes);

        std::string m_error;

        private:
        static constexpr uint32_t kMaxDraws = 8192;
        struct Texture {
            cap::TextureRecord rec{};
            IDirect3DBaseTexture9* tex = nullptr;
            uint32_t               mips = 1;
        };
        struct Pool {
            cap::PoolRecord          rec{};
            IDirect3DVertexBuffer9*  vb = nullptr;
            IDirect3DIndexBuffer9*   ib = nullptr;
        };
        struct Shader {
            int32_t     target = 0;
            std::string name;
            void*       object = nullptr;
            uint32_t    major = 0;
        };
        struct Timed {
            double      us = 0;
            uint32_t    count = 0;
            std::string vs, ps, pass;
        };

        bool Fail(const std::string& why) {
            if (m_error.empty()) m_error = why;
            return false;
        }

        // --- stream ---
        bool OnHeader(const cap::FileHeader& h) override;
        bool OnState(const cap::DeviceState& s) override;
        bool OnRenderStates(const cap::RenderState (&rs)[cap::kRenderStates]) override;
        bool OnRegisters(const cap::RegisterFile (&files)[2]) override;
        bool OnConstants(uint32_t target, uint32_t first, uint32_t rows, const float* data) override;
        bool OnShader(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code) override;
        bool OnTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels) override;
        bool OnPool(const cap::PoolRecord& rec) override;
        bool OnBuffer(const cap::BufferRecord& rec) override;
        bool OnData(const cap::DataRecord& rec, const uint8_t* bytes) override;
        bool OnTarget(uint32_t buffer, uint32_t, uint64_t textureId) override;
        bool OnClear(uint32_t mask, uint32_t argb) override;
        bool OnCopy(uint64_t, const int32_t (&)[8]) override { ++m_skippedCopies; return true; }
        bool OnStretch(uint64_t, const int32_t (&)[4], const int32_t (&)[4], uint32_t, uint32_t) override { ++m_skippedCopies; return true; }
        bool OnDestroyPool(uint64_t id) override;
        bool OnDestroyTexture(uint64_t id) override;

        void TargetSize(uint32_t& w, uint32_t& h) const;
        IDirect3DSurface9* Surface(uint64_t id);
        void ApplyTargets();
        void ApplyViewport();
        IDirect3DVertexDeclaration9* Declaration(const std::vector<D3DVERTEXELEMENT9>& elements);

        bool OnDraw(const cap::DrawRecord& draw) override;
        bool Abandon(bool timed);

        void Report(UINT64 freq);
        void SavePng();
        void Shutdown();

        const Options&     m_opt;
        HWND               m_window = nullptr;
        IDirect3D9*        m_d3d = nullptr;
        IDirect3DDevice9*  m_dev = nullptr;
        IDirect3DSurface9* m_backbuffer = nullptr, *m_backDepth = nullptr, *m_rtDepth = nullptr;
        uint32_t           m_rtDepthW = 0, m_rtDepthH = 0, m_width = 0, m_height = 0;
        IDirect3DSurface9* m_busyA = nullptr, *m_busyB = nullptr;
        double             m_cpuMs = 0;
        std::string        m_adapterName;
        IDirect3DQuery9*   m_freq = nullptr, *m_disjoint = nullptr;
        std::vector<IDirect3DQuery9*> m_stamps;

        cap::DeviceState   m_state{};
        cap::RenderState   m_rs[cap::kRenderStates]{};
        float              m_regs[2][256][4]{};
        bool               m_dirty[2] = { true, true };
        uint64_t           m_colorId = 0, m_depthId = 0;
        bool               m_targetsDirty = true, m_steady = false, m_profiling = false;
        uint32_t           m_drawn = 0, m_skippedFixed = 0, m_skippedShader = 0, m_skippedCopies = 0;

        std::unordered_map<uint64_t, Shader>            m_shaders;
        std::unordered_map<uint64_t, Texture>           m_textures;
        std::unordered_map<uint64_t, Pool>              m_pools;
        std::unordered_map<uint64_t, cap::BufferRecord> m_buffers;
        std::unordered_map<std::string, IDirect3DVertexDeclaration9*> m_decls;
        std::vector<Timed>       m_draws;
        std::vector<std::string> m_notes;
    };

} // namespace wxl::vulkan::tools::d3d9time
