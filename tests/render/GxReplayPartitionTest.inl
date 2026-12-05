// Part of GxReplayTest.cpp: the pipeline partition of the captures' draws against the keys of another build.

// The pipeline key is XXH3 over a compacted description. The draws of the captures must fall into the same pipelines
// whichever key scheme made the keys: each capture is replayed, its draws' keys written in order, and compared with the
// keys another build wrote for the same capture (wxl-vulkan-gx-replay --pipeline-keys): the two must make the same groups
// (a key in one build is always the same key in the other, and the other way round).
// WXL_HOST_TEST_PIPELINE_PARTITION = "<capture>=<reference keys>;..."; without it the test says so and passes.
TEST_CASE("pipeline partition of the captures' draws, against another build's keys") {
    char*  list   = nullptr;
    size_t length = 0;
    if (_dupenv_s(&list, &length, "WXL_HOST_TEST_PIPELINE_PARTITION") != 0 || !list || !*list) {
        free(list);
        MESSAGE("WXL_HOST_TEST_PIPELINE_PARTITION not set: the partition is not compared");
        return;
    }
    std::string pairs = list;
    free(list);

    auto readKeys = [](const std::filesystem::path& path) {
        std::vector<uint64_t> keys;
        FILE*                 f = nullptr;
        if (_wfopen_s(&f, path.c_str(), L"rb") != 0 || !f) return keys;
        uint64_t k = 0;
        while (std::fread(&k, sizeof(k), 1, f) == 1) keys.push_back(k);
        std::fclose(f);
        return keys;
    };

    size_t at = 0;
    while (at < pairs.size()) {
        size_t end = pairs.find(';', at);
        if (end == std::string::npos) end = pairs.size();
        const std::string pair = pairs.substr(at, end - at);
        at = end + 1;
        const size_t eq = pair.find('=');
        REQUIRE_MESSAGE(eq != std::string::npos, "expected <capture>=<reference keys>: ", pair);
        const std::string capture = pair.substr(0, eq), reference = pair.substr(eq + 1);
        CAPTURE(capture);

        const std::filesystem::path out = std::filesystem::temp_directory_path() / "wxl-host-pipeline-partition";
        std::filesystem::create_directories(out);
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath  = capture;
        opt.outputPng    = (out / "replay.png").string();
        opt.d3d9Png      = (out / "d3d9.png").string();
        opt.diffPng      = (out / "diff.png").string();
        opt.pipelineKeys = (out / "keys.bin").string();
        const wxl::vulkan::render::GxReplayReport r = wxl::vulkan::render::ReplayGxCapture(opt);
        REQUIRE_MESSAGE(r.ok, r.error);

        const std::vector<uint64_t> before = readKeys(reference);
        const std::vector<uint64_t> after  = readKeys(out / "keys.bin");
        REQUIRE(!before.empty());
        REQUIRE(before.size() == after.size());
        std::unordered_map<uint64_t, uint64_t> forward, backward;
        size_t firstDiffer = SIZE_MAX;
        for (size_t i = 0; i < before.size(); ++i) {
            const auto f = forward.emplace(before[i], after[i]).first;
            const auto b = backward.emplace(after[i], before[i]).first;
            if ((f->second != after[i] || b->second != before[i]) && firstDiffer == SIZE_MAX) firstDiffer = i;
        }
        MESSAGE(capture, ": ", before.size(), " draws asked for a pipeline, ", forward.size(), " groups before, ", backward.size(),
                " after; ", r.pipelinesCreated, " pipelines made");
        CHECK_MESSAGE(firstDiffer == SIZE_MAX, "the groups differ from draw ", firstDiffer);
        CHECK(forward.size() == backward.size());
        CHECK(r.pipelinesCreated == backward.size());
    }
}
