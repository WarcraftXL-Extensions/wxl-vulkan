// Part of FrameToolsGpuTest.cpp: the CPU generator of the spatio-temporal blue noise volume.

namespace {

    // Separable 2D DFT radial energy ratio (high-frequency mean power vs low-frequency mean power) for a size x size slice.
    void ComputeSpatialSpectralBands(const uint8_t* slice, uint32_t size, double& outLowPower, double& outHighPower) {
        const double twoPiOverN = 6.2831853071795864769 / static_cast<double>(size);
        std::vector<double> cosT(size * size);
        std::vector<double> sinT(size * size);
        for (uint32_t k = 0; k < size; ++k) {
            for (uint32_t n = 0; n < size; ++n) {
                const double angle = twoPiOverN * static_cast<double>(k * n);
                cosT[static_cast<size_t>(k) * size + n] = std::cos(angle);
                sinT[static_cast<size_t>(k) * size + n] = std::sin(angle);
            }
        }

        double mean = 0.0;
        for (uint32_t i = 0; i < size * size; ++i) {
            mean += static_cast<double>(slice[i]) / 255.0;
        }
        mean /= static_cast<double>(size * size);

        // Row-wise 1D DFT.
        std::vector<double> rowRe(size * size, 0.0);
        std::vector<double> rowIm(size * size, 0.0);
        for (uint32_t y = 0; y < size; ++y) {
            for (uint32_t kx = 0; kx < size; ++kx) {
                double re = 0.0;
                double im = 0.0;
                const double* cRow = cosT.data() + static_cast<size_t>(kx) * size;
                const double* sRow = sinT.data() + static_cast<size_t>(kx) * size;
                for (uint32_t x = 0; x < size; ++x) {
                    const double v = static_cast<double>(slice[static_cast<size_t>(y) * size + x]) / 255.0 - mean;
                    re += v * cRow[x];
                    im -= v * sRow[x];
                }
                rowRe[static_cast<size_t>(y) * size + kx] = re;
                rowIm[static_cast<size_t>(y) * size + kx] = im;
            }
        }

        // Column-wise 1D DFT and radial frequency binning.
        double lowSum = 0.0;
        uint32_t lowCount = 0u;
        double highSum = 0.0;
        uint32_t highCount = 0u;
        const int half = static_cast<int>(size / 2u);

        for (uint32_t ky = 0; ky < size; ++ky) {
            const int fy = static_cast<int>(ky) <= half ? static_cast<int>(ky) : static_cast<int>(ky) - static_cast<int>(size);
            const double* cCol = cosT.data() + static_cast<size_t>(ky) * size;
            const double* sCol = sinT.data() + static_cast<size_t>(ky) * size;
            for (uint32_t kx = 0; kx < size; ++kx) {
                const int fx = static_cast<int>(kx) <= half ? static_cast<int>(kx) : static_cast<int>(kx) - static_cast<int>(size);
                const int r2 = fx * fx + fy * fy;
                if (r2 == 0) {
                    continue; // Skip DC
                }
                double re = 0.0;
                double im = 0.0;
                for (uint32_t y = 0; y < size; ++y) {
                    const double a = rowRe[static_cast<size_t>(y) * size + kx];
                    const double b = rowIm[static_cast<size_t>(y) * size + kx];
                    const double c = cCol[y];
                    const double s = sCol[y];
                    re += a * c + b * s;
                    im += b * c - a * s;
                }
                const double power = re * re + im * im;
                if (r2 <= 8 * 8) {
                    lowSum += power;
                    ++lowCount;
                } else if (r2 >= 16 * 16) {
                    highSum += power;
                    ++highCount;
                }
            }
        }

        outLowPower = lowCount > 0u ? (lowSum / static_cast<double>(lowCount)) : 0.0;
        outHighPower = highCount > 0u ? (highSum / static_cast<double>(highCount)) : 0.0;
    }

    double SlicePearsonCorrelation(const uint8_t* a, const uint8_t* b, size_t count) {
        double meanA = 0.0;
        double meanB = 0.0;
        for (size_t i = 0; i < count; ++i) {
            meanA += static_cast<double>(a[i]);
            meanB += static_cast<double>(b[i]);
        }
        meanA /= static_cast<double>(count);
        meanB /= static_cast<double>(count);

        double num = 0.0;
        double denA = 0.0;
        double denB = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const double da = static_cast<double>(a[i]) - meanA;
            const double db = static_cast<double>(b[i]) - meanB;
            num += da * db;
            denA += da * da;
            denB += db * db;
        }
        const double denom = std::sqrt(denA * denB);
        return denom > 0.0 ? (num / denom) : 0.0;
    }

} // namespace

TEST_CASE("STBN 64x64x64 CPU generator is deterministic, uniform, spatially blue, and temporally decorrelated") {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<uint8_t> stbn = GenerateSpatioTemporalBlueNoise(kBlueNoiseSize, kBlueNoiseSlices);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    MESSAGE("STBN 64x64x64 generation time: " << elapsedMs << " ms");
#ifdef NDEBUG
    CHECK(elapsedMs < 50.0);
#endif

    const size_t slicePixels = static_cast<size_t>(kBlueNoiseSize) * kBlueNoiseSize;
    REQUIRE(stbn.size() == slicePixels * kBlueNoiseSlices);

    // Determinism check: identical seed produces byte-identical output.
    const std::vector<uint8_t> stbnRepeat = GenerateSpatioTemporalBlueNoise(kBlueNoiseSize, kBlueNoiseSlices);
    CHECK(stbn == stbnRepeat);

    // Global uniform distribution check (mean ~ 0.5, stddev ~ 1/sqrt(12) = 0.2887).
    double sum = 0.0;
    double sumSq = 0.0;
    for (uint8_t v : stbn) {
        const double u = static_cast<double>(v) / 255.0;
        sum += u;
        sumSq += u * u;
    }
    const double mean = sum / static_cast<double>(stbn.size());
    const double variance = (sumSq / static_cast<double>(stbn.size())) - mean * mean;
    const double stddev = std::sqrt(variance);
    CHECK(mean == doctest::Approx(0.5).epsilon(0.01));
    CHECK(stddev == doctest::Approx(0.2887).epsilon(0.02));

    // Per-slice histogram uniformity check: every byte [0..255] appears exactly 16 times in a 64x64 slice.
    std::array<uint32_t, 256> hist = {};
    for (size_t i = 0; i < slicePixels; ++i) {
        ++hist[stbn[i]];
    }
    for (uint32_t count : hist) {
        CHECK(count == 16u);
    }

    // Spatial blue-noise spectrum check across representative slices: high-frequency power >> low-frequency power.
    for (uint32_t s : { 0u, 7u, 19u, 43u, 63u }) {
        double lowPower = 0.0;
        double highPower = 0.0;
        ComputeSpatialSpectralBands(stbn.data() + static_cast<size_t>(s) * slicePixels, kBlueNoiseSize, lowPower, highPower);
        MESSAGE("Slice " << s << " spectral ratio (high/low): " << (lowPower > 0.0 ? highPower / lowPower : 0.0));
        CHECK(highPower > lowPower * 3.0);
    }

    // Temporal slice decorrelation check across adjacent and strided slice pairs.
    double maxAbsCorr = 0.0;
    for (uint32_t s = 0; s + 1u < kBlueNoiseSlices; ++s) {
        const double corr = SlicePearsonCorrelation(
            stbn.data() + static_cast<size_t>(s) * slicePixels,
            stbn.data() + static_cast<size_t>(s + 1u) * slicePixels,
            slicePixels);
        maxAbsCorr = (std::max)(maxAbsCorr, std::abs(corr));
    }
    for (uint32_t stride : { 8u, 16u, 32u }) {
        const double corr = SlicePearsonCorrelation(
            stbn.data(),
            stbn.data() + static_cast<size_t>(stride) * slicePixels,
            slicePixels);
        maxAbsCorr = (std::max)(maxAbsCorr, std::abs(corr));
    }
    MESSAGE("STBN max |temporal slice correlation|: " << maxAbsCorr);
    CHECK(maxAbsCorr < 0.12);
}
