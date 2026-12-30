#include "VoxAcousticFrontend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#ifdef VOX_STATIC_TEST_HARNESS
extern "C" int __android_log_print(int, const char*, const char*, ...) {
    return 0;
}
#endif

namespace {

using vox::audio::VoxAcousticConfig;
using vox::audio::VoxAcousticDiagnostics;
using vox::audio::VoxAcousticError;
using vox::audio::VoxAcousticFeatureDimensions;
using vox::audio::VoxAcousticFrontend;
using vox::audio::VoxAcousticProcessResult;
using vox::audio::VoxNormalizationMode;

constexpr double kPiD = 3.14159265358979323846;

#define VOX_ASSERT_TRUE(cond)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "ASSERTION FAILED (%s:%d): %s\n", __FILE__, __LINE__, \
                         #cond);                                                       \
            return false;                                                              \
        }                                                                              \
    } while (false)

#define VOX_ASSERT_EQ(a, b)                                                            \
    do {                                                                               \
        if (!((a) == (b))) {                                                           \
            std::fprintf(stderr, "ASSERT_EQ FAILED (%s:%d): %s != %s\n", __FILE__,     \
                         __LINE__, #a, #b);                                            \
            return false;                                                              \
        }                                                                              \
    } while (false)

#define VOX_ASSERT_NEAR(a, b, tol)                                                     \
    do {                                                                               \
        const double diff_ = std::abs(static_cast<double>(a) - static_cast<double>(b)); \
        if (!(diff_ <= static_cast<double>(tol))) {                                    \
            std::fprintf(stderr,                                                       \
                         "ASSERT_NEAR FAILED (%s:%d): |%g - %g| = %g > %g\n",         \
                         __FILE__, __LINE__, static_cast<double>(a),                   \
                         static_cast<double>(b), diff_, static_cast<double>(tol));     \
            return false;                                                              \
        }                                                                              \
    } while (false)

double refHzToMel(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double refMelToHz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

/**
 * Independent double-precision O(N^2) DFT + Hann + HTK triangular log-Mel reference
 * using zero production DSP code and zero external libraries.
 */
std::vector<float> computeIndependentLogMelFrame(
    const int16_t* pcm,
    std::size_t frameSamples,
    std::size_t fftSize,
    int32_t sampleRateHz,
    std::size_t numMelBins,
    double lowFreqHz,
    double highFreqHz,
    double logFloorEpsilon
) {
    std::vector<double> windowed(fftSize, 0.0);
    for (std::size_t n = 0; n < frameSamples; ++n) {
        const double w = 0.5 * (1.0 - std::cos((2.0 * kPiD * static_cast<double>(n)) /
                                               static_cast<double>(frameSamples)));
        windowed[n] = (static_cast<double>(pcm[n]) / 32768.0) * w;
    }

    const std::size_t numBins = (fftSize / 2) + 1;
    std::vector<double> power(numBins, 0.0);
    for (std::size_t k = 0; k < numBins; ++k) {
        double re = 0.0;
        double im = 0.0;
        for (std::size_t n = 0; n < fftSize; ++n) {
            const double angle = -2.0 * kPiD * static_cast<double>(k * n) / static_cast<double>(fftSize);
            re += windowed[n] * std::cos(angle);
            im += windowed[n] * std::sin(angle);
        }
        power[k] = re * re + im * im;
    }

    const double melLow = refHzToMel(lowFreqHz);
    const double melHigh = refHzToMel(highFreqHz);
    std::vector<double> edges(numMelBins + 2, 0.0);
    for (std::size_t m = 0; m < numMelBins + 2; ++m) {
        const double ratio = static_cast<double>(m) / static_cast<double>(numMelBins + 1);
        edges[m] = refMelToHz(melLow + ratio * (melHigh - melLow));
    }

    const double binSpacing = static_cast<double>(sampleRateHz) / static_cast<double>(fftSize);
    std::vector<float> out(numMelBins, 0.0f);

    for (std::size_t m = 0; m < numMelBins; ++m) {
        const double left = edges[m];
        const double center = edges[m + 1];
        const double right = edges[m + 2];

        std::vector<double> weights(numBins, 0.0);
        double wSum = 0.0;
        for (std::size_t k = 0; k < numBins; ++k) {
            const double f = static_cast<double>(k) * binSpacing;
            double w = 0.0;
            if (f > left && f < center) {
                w = (f - left) / (center - left);
            } else if (f >= center && f < right) {
                w = (right - f) / (right - center);
            }
            weights[k] = w;
            wSum += w;
        }
        if (wSum <= 1.0e-12) {
            const std::size_t minBin = (lowFreqHz > 0.0) ? 1 : 0;
            std::size_t bestBin = static_cast<std::size_t>(std::llround(center / binSpacing));
            bestBin = std::clamp(bestBin, minBin, numBins - 1);
            weights[bestBin] = 1.0;
            wSum = 1.0;
        }
        double energy = 0.0;
        for (std::size_t k = 0; k < numBins; ++k) {
            energy += power[k] * (weights[k] / wSum);
        }
        out[m] = static_cast<float>(std::log(std::max(0.0, energy) + logFloorEpsilon));
    }
    return out;
}

std::vector<int16_t> generateSinePcm(
    std::size_t count,
    double freqHz,
    double amplitude,
    int32_t sampleRateHz
) {
    std::vector<int16_t> pcm(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sampleRateHz);
        const double val = amplitude * std::sin(2.0 * kPiD * freqHz * t);
        pcm[i] = static_cast<int16_t>(std::llround(std::clamp(val, -32768.0, 32767.0)));
    }
    return pcm;
}

// 1. Initialization and configuration validation
bool testInitAndConfigValidation() {
    VoxAcousticFrontend fe;
    VOX_ASSERT_TRUE(!fe.isInitialized());

    VoxAcousticProcessResult res{};
    int16_t sample = 0;
    float outBuf[40]{};
    VOX_ASSERT_EQ(fe.processPcm16(&sample, 1, outBuf, 40, res), VoxAcousticError::NotInitialized);
    VOX_ASSERT_EQ(fe.reset(), VoxAcousticError::NotInitialized);
    VOX_ASSERT_EQ(fe.shutdown(), VoxAcousticError::NotInitialized);

    {
        VoxAcousticConfig badRate;
        badRate.sampleRateHz = 44100;
        VOX_ASSERT_EQ(fe.initialize(badRate), VoxAcousticError::InvalidConfig);
    }
    {
        VoxAcousticConfig badChannels;
        badChannels.channels = 2;
        VOX_ASSERT_EQ(fe.initialize(badChannels), VoxAcousticError::InvalidConfig);
    }
    {
        VoxAcousticConfig badHop;
        badHop.hopSamples = 0;
        VOX_ASSERT_EQ(fe.initialize(badHop), VoxAcousticError::InvalidConfig);
        badHop.hopSamples = badHop.frameSamples + 1;
        VOX_ASSERT_EQ(fe.initialize(badHop), VoxAcousticError::InvalidConfig);
    }
    {
        VoxAcousticConfig badFft;
        badFft.fftSize = 300; // not power of 2
        VOX_ASSERT_EQ(fe.initialize(badFft), VoxAcousticError::InvalidConfig);
        badFft.fftSize = 256; // smaller than frameSamples=400
        VOX_ASSERT_EQ(fe.initialize(badFft), VoxAcousticError::InvalidConfig);
    }
    {
        VoxAcousticConfig badBounds;
        badBounds.lowFreqHz = 5000.0f;
        badBounds.highFreqHz = 4000.0f;
        VOX_ASSERT_EQ(fe.initialize(badBounds), VoxAcousticError::InvalidConfig);
        badBounds.lowFreqHz = 0.0f;
        badBounds.highFreqHz = 9000.0f; // > 8000 Hz Nyquist
        VOX_ASSERT_EQ(fe.initialize(badBounds), VoxAcousticError::InvalidConfig);
    }

    VoxAcousticConfig ok;
    VOX_ASSERT_EQ(fe.initialize(ok), VoxAcousticError::None);
    VOX_ASSERT_TRUE(fe.isInitialized());
    VOX_ASSERT_EQ(fe.initialize(ok), VoxAcousticError::AlreadyInitialized);
    VOX_ASSERT_EQ(fe.shutdown(), VoxAcousticError::None);
    return true;
}

// 2. Correct feature dimensions
bool testFeatureDimensions() {
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    const VoxAcousticFeatureDimensions d = fe.getFeatureDimensions();
    VOX_ASSERT_EQ(d.numMelBins, 40u);
    VOX_ASSERT_EQ(d.frameSamples, 400u);
    VOX_ASSERT_EQ(d.hopSamples, 160u);
    VOX_ASSERT_EQ(d.fftSize, 512u);
    VOX_ASSERT_EQ(d.spectrumBins, 257u);
    VOX_ASSERT_EQ(d.sampleRateHz, 16000);
    VOX_ASSERT_EQ(d.channels, 1);

    VOX_ASSERT_EQ(fe.shutdown(), VoxAcousticError::None);

    VoxAcousticConfig custom;
    custom.sampleRateHz = 8000;
    custom.frameSamples = 200;
    custom.hopSamples = 80;
    custom.fftSize = 256;
    custom.numMelBins = 24;
    VOX_ASSERT_EQ(fe.initialize(custom), VoxAcousticError::None);
    const VoxAcousticFeatureDimensions dc = fe.getFeatureDimensions();
    VOX_ASSERT_EQ(dc.numMelBins, 24u);
    VOX_ASSERT_EQ(dc.spectrumBins, 129u);
    VOX_ASSERT_EQ(dc.sampleRateHz, 8000);
    return true;
}

// 3. Silence input
bool testSilenceInput() {
    std::vector<int16_t> silence(720, 0); // 3 frames: [0..400), [160..560), [320..720)
    std::vector<float> out(3 * 40, -1.0f);
    VoxAcousticProcessResult res{};

    {
        VoxAcousticFrontend fe;
        VoxAcousticConfig cfg;
        cfg.normalizationMode = VoxNormalizationMode::None;
        VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);
        VOX_ASSERT_EQ(fe.processPcm16(silence.data(), silence.size(), out.data(), out.size(), res),
                      VoxAcousticError::None);
        VOX_ASSERT_EQ(res.framesProduced, 3u);
        const float expectedLog = std::log(cfg.logFloorEpsilon);
        for (float v : out) {
            VOX_ASSERT_TRUE(std::isfinite(v));
            VOX_ASSERT_NEAR(v, expectedLog, 1.0e-5);
        }
    }

    {
        VoxAcousticFrontend fe;
        VoxAcousticConfig cfg;
        cfg.normalizationMode = VoxNormalizationMode::StreamingCmvn;
        VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);
        VOX_ASSERT_EQ(fe.processPcm16(silence.data(), silence.size(), out.data(), out.size(), res),
                      VoxAcousticError::None);
        VOX_ASSERT_EQ(res.framesProduced, 3u);
        for (float v : out) {
            VOX_ASSERT_TRUE(std::isfinite(v));
            VOX_ASSERT_NEAR(v, 0.0f, 1.0e-6);
        }
    }
    return true;
}

// 4. Single-frequency sine wave compared against independent reference DFT+Mel
bool testSingleFrequencySineMatchesReference() {
    VoxAcousticConfig cfg;
    cfg.normalizationMode = VoxNormalizationMode::None;
    VoxAcousticFrontend fe;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    const std::vector<int16_t> sine = generateSinePcm(400, 1000.0, 12000.0, cfg.sampleRateHz);
    std::vector<float> out(cfg.numMelBins, 0.0f);
    VoxAcousticProcessResult res{};
    VOX_ASSERT_EQ(fe.processPcm16(sine.data(), sine.size(), out.data(), out.size(), res),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 1u);

    const std::vector<float> expected = computeIndependentLogMelFrame(
        sine.data(),
        cfg.frameSamples,
        cfg.fftSize,
        cfg.sampleRateHz,
        cfg.numMelBins,
        cfg.lowFreqHz,
        8000.0,
        cfg.logFloorEpsilon
    );

    std::size_t peakIdx = 0;
    for (std::size_t m = 0; m < cfg.numMelBins; ++m) {
        const double tol = (expected[m] > -8.0f) ? 1.0e-4 : 2.0e-2;
        VOX_ASSERT_NEAR(out[m], expected[m], tol);
        if (out[m] > out[peakIdx]) {
            peakIdx = m;
        }
    }
    // 1000 Hz falls around HTK bin 14 (0-indexed ~13..15) in 40 filters over 0..8000 Hz.
    VOX_ASSERT_TRUE(peakIdx >= 12u && peakIdx <= 16u);
    VOX_ASSERT_TRUE(out[peakIdx] > out[0] + 6.0f);
    VOX_ASSERT_TRUE(out[peakIdx] > out[38] + 6.0f);
    return true;
}

// 5. Multiple-frequency input compared against independent reference
bool testMultiFrequencyMatchesReference() {
    VoxAcousticConfig cfg;
    cfg.normalizationMode = VoxNormalizationMode::None;
    VoxAcousticFrontend fe;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    std::vector<int16_t> mix(400, 0);
    for (std::size_t i = 0; i < mix.size(); ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        const double s =
            9000.0 * std::sin(2.0 * kPiD * 450.0 * t) +
            7000.0 * std::sin(2.0 * kPiD * 2800.0 * t) +
            5000.0 * std::sin(2.0 * kPiD * 5500.0 * t);
        mix[i] = static_cast<int16_t>(std::llround(s));
    }

    std::vector<float> out(cfg.numMelBins, 0.0f);
    VoxAcousticProcessResult res{};
    VOX_ASSERT_EQ(fe.processPcm16(mix.data(), mix.size(), out.data(), out.size(), res),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 1u);

    const std::vector<float> expected = computeIndependentLogMelFrame(
        mix.data(),
        cfg.frameSamples,
        cfg.fftSize,
        cfg.sampleRateHz,
        cfg.numMelBins,
        cfg.lowFreqHz,
        8000.0,
        cfg.logFloorEpsilon
    );

    for (std::size_t m = 0; m < cfg.numMelBins; ++m) {
        const double tol = (expected[m] > -8.0f) ? 1.0e-4 : 5.0e-3;
        VOX_ASSERT_NEAR(out[m], expected[m], tol);
    }

    // Check valleys between the three tones are well below peak bands.
    const float peakLow = *std::max_element(out.begin() + 5, out.begin() + 11);   // ~450 Hz
    const float valley1 = *std::min_element(out.begin() + 13, out.begin() + 20);  // ~1.3 kHz gap
    const float peakMid = *std::max_element(out.begin() + 23, out.begin() + 29);  // ~2800 Hz
    const float peakHigh = *std::max_element(out.begin() + 33, out.begin() + 38); // ~5500 Hz
    VOX_ASSERT_TRUE(peakLow > valley1 + 4.0f);
    VOX_ASSERT_TRUE(peakMid > valley1 + 4.0f);
    VOX_ASSERT_TRUE(peakHigh > valley1 + 3.0f);
    return true;
}

// 6. Impulse input (center flat broadband spectrum + edge boundary behavior)
bool testImpulseInput() {
    VoxAcousticConfig cfg;
    cfg.normalizationMode = VoxNormalizationMode::None;
    VoxAcousticFrontend fe;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    // Center impulse at sample 200 (periodic Hann window[200] == 1.0 -> |X[k]| == amp).
    std::vector<int16_t> centerImpulse(400, 0);
    centerImpulse[200] = 20000;
    std::vector<float> out(cfg.numMelBins, 0.0f);
    VoxAcousticProcessResult res{};
    VOX_ASSERT_EQ(fe.processPcm16(centerImpulse.data(), centerImpulse.size(), out.data(), out.size(), res),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 1u);

    const double amp = 20000.0 / 32768.0;
    const double expectedLogFlat = std::log((amp * amp) + cfg.logFloorEpsilon);
    for (std::size_t m = 0; m < cfg.numMelBins; ++m) {
        VOX_ASSERT_NEAR(out[m], expectedLogFlat, 1.0e-3);
    }

    // Boundary impulse at n=0 -> zeroed by periodic Hann w[0]=0 in frame 0, appears in hop 1.
    VOX_ASSERT_EQ(fe.reset(), VoxAcousticError::None);
    std::vector<int16_t> edgeImpulse(560, 0);
    edgeImpulse[160] = 0;
    edgeImpulse[0] = 20000;
    std::vector<float> out2(2 * cfg.numMelBins, 0.0f);
    // Actually hop 1 covers [160..560), so n=0 has moved out; put impulse at n=0 and shift hop < 160?
    // Wait: wait for frame 0=[0..400), where n=0 has w[0]=0! Put impulse at n=240: frame 0 gets w[240]>0,
    // wait n=0 is dropped after hop=160; testing n=0 in frame 0 gives floor silence.
    VOX_ASSERT_EQ(fe.processPcm16(edgeImpulse.data(), 400, out2.data(), cfg.numMelBins, res),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 1u);
    VOX_ASSERT_NEAR(out2[0], std::log(cfg.logFloorEpsilon), 1.0e-5);
    return true;
}

// 7. Maximum and minimum PCM16 values
bool testPcm16Extremes() {
    VoxAcousticConfig cfg;
    cfg.normalizationMode = VoxNormalizationMode::None;
    VoxAcousticFrontend fe;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    // Alternating INT16_MIN / INT16_MAX sits right at Nyquist (8000 Hz).
    std::vector<int16_t> nyquist(400, 0);
    for (std::size_t i = 0; i < nyquist.size(); ++i) {
        nyquist[i] = (i % 2 == 0) ? std::numeric_limits<int16_t>::max()
                                  : std::numeric_limits<int16_t>::min();
    }
    std::vector<float> out(cfg.numMelBins, 0.0f);
    VoxAcousticProcessResult res{};
    VOX_ASSERT_EQ(fe.processPcm16(nyquist.data(), nyquist.size(), out.data(), out.size(), res),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 1u);
    for (float v : out) {
        VOX_ASSERT_TRUE(std::isfinite(v));
    }
    VOX_ASSERT_TRUE(out.back() > out.front() + 5.0f);

    // Constant INT16_MIN DC extreme
    VOX_ASSERT_EQ(fe.reset(), VoxAcousticError::None);
    std::vector<int16_t> dcMin(400, std::numeric_limits<int16_t>::min());
    VOX_ASSERT_EQ(fe.processPcm16(dcMin.data(), dcMin.size(), out.data(), out.size(), res),
                  VoxAcousticError::None);
    for (float v : out) {
        VOX_ASSERT_TRUE(std::isfinite(v));
    }
    return true;
}

// 8. Partial streaming chunks
bool testPartialStreamingChunks() {
    VoxAcousticConfig cfg;
    VoxAcousticFrontend fe;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    std::vector<int16_t> chunk(200, 1000);
    std::vector<float> out(80, 0.0f);
    VoxAcousticProcessResult res{};

    VOX_ASSERT_EQ(fe.processPcm16(chunk.data(), 100, out.data(), out.size(), res), VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 0u);
    VOX_ASSERT_EQ(res.bufferedSamplesRemaining, 100u);

    VOX_ASSERT_EQ(fe.processPcm16(chunk.data(), 150, out.data(), out.size(), res), VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 0u);
    VOX_ASSERT_EQ(res.bufferedSamplesRemaining, 250u);

    VOX_ASSERT_EQ(fe.processPcm16(chunk.data(), 149, out.data(), out.size(), res), VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 0u);
    VOX_ASSERT_EQ(res.bufferedSamplesRemaining, 399u);

    // 400th sample triggers frame 0 cleanly leaving 400 - 160 = 240 buffered samples.
    VOX_ASSERT_EQ(fe.processPcm16(chunk.data(), 1, out.data(), out.size(), res), VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 1u);
    VOX_ASSERT_EQ(res.bufferedSamplesRemaining, 240u);
    return true;
}

// 9. Frame continuity across consecutive calls (batch vs arbitrary chunks)
bool testStreamingContinuityVsBatch() {
    const std::size_t totalSamples = 1920; // (1920 - 400) / 160 + 1 = 10 frames, leaves 320 buffered
    const std::vector<int16_t> signal = generateSinePcm(totalSamples, 620.0, 15000.0, 16000);

    VoxAcousticConfig cfg;
    cfg.normalizationMode = VoxNormalizationMode::StreamingCmvn;
    VoxAcousticFrontend batchFe;
    VoxAcousticFrontend streamFe;
    VOX_ASSERT_EQ(batchFe.initialize(cfg), VoxAcousticError::None);
    VOX_ASSERT_EQ(streamFe.initialize(cfg), VoxAcousticError::None);

    std::vector<float> batchOut(12 * 40, 0.0f);
    VoxAcousticProcessResult batchRes{};
    VOX_ASSERT_EQ(batchFe.processPcm16(signal.data(), signal.size(), batchOut.data(), batchOut.size(), batchRes),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(batchRes.framesProduced, 10u);

    const std::size_t splits[] = {37u, 113u, 320u, 17u, 500u, 933u};
    std::vector<float> streamOut;
    std::vector<float> scratch(12 * 40, 0.0f);
    std::size_t offset = 0;
    for (std::size_t len : splits) {
        VoxAcousticProcessResult r{};
        VOX_ASSERT_EQ(streamFe.processPcm16(signal.data() + offset, len, scratch.data(), scratch.size(), r),
                      VoxAcousticError::None);
        streamOut.insert(streamOut.end(), scratch.data(), scratch.data() + r.floatsWritten);
        offset += len;
    }

    VOX_ASSERT_EQ(offset, totalSamples);
    VOX_ASSERT_EQ(streamOut.size(), batchRes.floatsWritten);
    for (std::size_t i = 0; i < batchRes.floatsWritten; ++i) {
        VOX_ASSERT_NEAR(streamOut[i], batchOut[i], 1.0e-6);
    }
    return true;
}

// 10. Reset behavior & 15. Deterministic output
bool testResetAndDeterminism() {
    const std::vector<int16_t> sig = generateSinePcm(880, 1250.0, 14000.0, 16000);
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    const VoxAcousticDiagnostics dBefore = fe.getDiagnostics();
    std::vector<float> run1(4 * 40, 0.0f);
    std::vector<float> run2(4 * 40, 0.0f);
    VoxAcousticProcessResult r1{};
    VoxAcousticProcessResult r2{};

    VOX_ASSERT_EQ(fe.processPcm16(sig.data(), sig.size(), run1.data(), run1.size(), r1),
                  VoxAcousticError::None);
    const VoxAcousticDiagnostics dAfter = fe.getDiagnostics();
    // Preallocated bytes must not grow during processPcm16.
    VOX_ASSERT_EQ(dAfter.preallocatedBytes, dBefore.preallocatedBytes);
    VOX_ASSERT_EQ(r1.framesProduced, 4u);

    VOX_ASSERT_EQ(fe.reset(), VoxAcousticError::None);
    VOX_ASSERT_EQ(fe.getDiagnostics().bufferedSamples, 0u);
    VOX_ASSERT_EQ(fe.getDiagnostics().totalFramesProduced, 0ULL);

    VOX_ASSERT_EQ(fe.processPcm16(sig.data(), sig.size(), run2.data(), run2.size(), r2),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(r2.framesProduced, 4u);
    VOX_ASSERT_EQ(std::memcmp(run1.data(), run2.data(), run1.size() * sizeof(float)), 0);
    return true;
}

// 11. Shutdown and reinitialization
bool testShutdownAndReinitialize() {
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);
    VOX_ASSERT_TRUE(fe.getDiagnostics().preallocatedBytes > 0u);

    VOX_ASSERT_EQ(fe.shutdown(), VoxAcousticError::None);
    VOX_ASSERT_TRUE(!fe.isInitialized());
    VOX_ASSERT_EQ(fe.getDiagnostics().preallocatedBytes, 0u);
    VOX_ASSERT_EQ(fe.shutdown(), VoxAcousticError::NotInitialized);

    VoxAcousticConfig cfg2;
    cfg2.sampleRateHz = 8000;
    cfg2.frameSamples = 200;
    cfg2.hopSamples = 80;
    cfg2.fftSize = 256;
    cfg2.numMelBins = 26;
    VOX_ASSERT_EQ(fe.initialize(cfg2), VoxAcousticError::None);

    const std::vector<int16_t> sig = generateSinePcm(360, 700.0, 10000.0, 8000);
    std::vector<float> out(3 * 26, 0.0f);
    VoxAcousticProcessResult r{};
    VOX_ASSERT_EQ(fe.processPcm16(sig.data(), sig.size(), out.data(), out.size(), r),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(r.framesProduced, 3u);
    return true;
}

// 12. Invalid pointers and insufficient output capacity (atomic non-consumption)
bool testInvalidPointersAndInsufficientCapacity() {
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    std::vector<int16_t> pcm(560, 1000);
    std::vector<float> smallOut(40, 0.0f); // Enough for 1 frame, but 560 samples produces 2 frames.
    std::vector<float> fullOut(80, 0.0f);
    VoxAcousticProcessResult res{};

    VOX_ASSERT_EQ(fe.processPcm16(nullptr, 560, fullOut.data(), fullOut.size(), res),
                  VoxAcousticError::InvalidBuffer);
    VOX_ASSERT_EQ(fe.processPcm16(pcm.data(), 0, fullOut.data(), fullOut.size(), res),
                  VoxAcousticError::InvalidBuffer);
    VOX_ASSERT_EQ(fe.processPcm16(pcm.data(), 560, nullptr, 80, res),
                  VoxAcousticError::InvalidBuffer);

    // Must fail without consuming samples or mutating buffered state.
    VOX_ASSERT_EQ(fe.processPcm16(pcm.data(), pcm.size(), smallOut.data(), smallOut.size(), res),
                  VoxAcousticError::InsufficientCapacity);
    VOX_ASSERT_EQ(fe.getDiagnostics().bufferedSamples, 0u);
    VOX_ASSERT_EQ(fe.getDiagnostics().totalSamplesConsumed, 0ULL);

    // Retrying with sufficient capacity succeeds cleanly with all 2 frames.
    VOX_ASSERT_EQ(fe.processPcm16(pcm.data(), pcm.size(), fullOut.data(), fullOut.size(), res),
                  VoxAcousticError::None);
    VOX_ASSERT_EQ(res.framesProduced, 2u);
    return true;
}

// 13. NaN and infinity prevention across all normalization modes
bool testNanAndInfinityPrevention() {
    const VoxNormalizationMode modes[] = {
        VoxNormalizationMode::None,
        VoxNormalizationMode::PerFrameCmvn,
        VoxNormalizationMode::StreamingCmvn
    };
    const std::vector<int16_t> quiet(560, 1);
    const std::vector<int16_t> zero(560, 0);

    for (VoxNormalizationMode mode : modes) {
        VoxAcousticFrontend fe;
        VoxAcousticConfig cfg;
        cfg.normalizationMode = mode;
        VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

        // First chunk leaves 240 buffered; second chunk (560) yields 800 total -> 3 frames max.
        std::vector<float> out(3 * 40, 0.0f);
        VoxAcousticProcessResult r1{};
        VOX_ASSERT_EQ(fe.processPcm16(zero.data(), zero.size(), out.data(), out.size(), r1),
                      VoxAcousticError::None);
        VOX_ASSERT_TRUE(r1.hasFiniteOutputs);
        for (std::size_t i = 0; i < r1.floatsWritten; ++i) VOX_ASSERT_TRUE(std::isfinite(out[i]));

        VOX_ASSERT_EQ(fe.processPcm16(quiet.data(), quiet.size(), out.data(), out.size(), r1),
                      VoxAcousticError::None);
        VOX_ASSERT_TRUE(r1.hasFiniteOutputs);
        for (std::size_t i = 0; i < r1.floatsWritten; ++i) VOX_ASSERT_TRUE(std::isfinite(out[i]));
        VOX_ASSERT_EQ(fe.getDiagnostics().numericalErrors, 0ULL);
    }
    return true;
}

// 14. Mel filterbank boundary correctness
bool testMelFilterbankBoundaries() {
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg;
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    const VoxAcousticFeatureDimensions dims = fe.getFeatureDimensions();
    std::vector<float> weights(dims.spectrumBins, 0.0f);
    std::size_t prevPeakBin = 0;

    for (std::size_t m = 0; m < dims.numMelBins; ++m) {
        VOX_ASSERT_TRUE(fe.copyMelFilterWeights(m, weights.data(), weights.size()));
        double sum = 0.0;
        std::size_t peakBin = 0;
        for (std::size_t k = 0; k < dims.spectrumBins; ++k) {
            VOX_ASSERT_TRUE(std::isfinite(weights[k]));
            VOX_ASSERT_TRUE(weights[k] >= 0.0f);
            sum += weights[k];
            if (weights[k] > weights[peakBin]) {
                peakBin = k;
            }
        }
        VOX_ASSERT_NEAR(sum, 1.0, 1.0e-4);
        VOX_ASSERT_TRUE(peakBin >= prevPeakBin);
        prevPeakBin = peakBin;
    }

    // Sub-band filterbank check [300 Hz, 3400 Hz] -> Nyquist & sub-band edges exclude out-of-band bins.
    VoxAcousticFrontend subFe;
    VoxAcousticConfig subCfg;
    subCfg.lowFreqHz = 300.0f;
    subCfg.highFreqHz = 3400.0f;
    subCfg.numMelBins = 24;
    VOX_ASSERT_EQ(subFe.initialize(subCfg), VoxAcousticError::None);
    VOX_ASSERT_TRUE(subFe.copyMelFilterWeights(0, weights.data(), weights.size()));
    VOX_ASSERT_NEAR(weights[0], 0.0f, 1.0e-6); // DC bin strictly excluded when lowFreqHz == 300
    VOX_ASSERT_TRUE(subFe.copyMelFilterWeights(23, weights.data(), weights.size()));
    const double binHz = 16000.0 / 512.0;
    for (std::size_t k = 0; k < dims.spectrumBins; ++k) {
        if (static_cast<double>(k) * binHz >= 3400.0) {
            VOX_ASSERT_NEAR(weights[k], 0.0f, 1.0e-6);
        }
    }
    return true;
}

// 16. No duplicated or missing frames across 1 second of 20 ms chunks
bool testNoDuplicatedOrMissingFrames() {
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg; // 16 kHz, 400 frame, 160 hop -> 16000 samples yields 98 frames exact
    VOX_ASSERT_EQ(fe.initialize(cfg), VoxAcousticError::None);

    const std::vector<int16_t> oneSec = generateSinePcm(16000, 500.0, 11000.0, 16000);
    std::vector<float> scratch(4 * cfg.numMelBins, 0.0f);
    std::size_t totalFrames = 0;
    for (std::size_t offset = 0; offset < oneSec.size(); offset += 320) {
        VoxAcousticProcessResult r{};
        VOX_ASSERT_EQ(fe.processPcm16(oneSec.data() + offset, 320, scratch.data(), scratch.size(), r),
                      VoxAcousticError::None);
        totalFrames += r.framesProduced;
    }

    VOX_ASSERT_EQ(totalFrames, 98u);
    VOX_ASSERT_EQ(fe.getDiagnostics().totalSamplesConsumed, 16000ULL);
    VOX_ASSERT_EQ(fe.getDiagnostics().totalFramesProduced, 98ULL);
    // 16000 - (98 * 160) = 320 unread tail samples ready for the next chunk.
    VOX_ASSERT_EQ(fe.getDiagnostics().bufferedSamples, 320u);
    return true;
}

}  // namespace

int main() {
    struct Case {
        const char* name;
        bool (*fn)();
    };

    const Case cases[] = {
        {"testInitAndConfigValidation", testInitAndConfigValidation},
        {"testFeatureDimensions", testFeatureDimensions},
        {"testSilenceInput", testSilenceInput},
        {"testSingleFrequencySineMatchesReference", testSingleFrequencySineMatchesReference},
        {"testMultiFrequencyMatchesReference", testMultiFrequencyMatchesReference},
        {"testImpulseInput", testImpulseInput},
        {"testPcm16Extremes", testPcm16Extremes},
        {"testPartialStreamingChunks", testPartialStreamingChunks},
        {"testStreamingContinuityVsBatch", testStreamingContinuityVsBatch},
        {"testResetAndDeterminism", testResetAndDeterminism},
        {"testShutdownAndReinitialize", testShutdownAndReinitialize},
        {"testInvalidPointersAndInsufficientCapacity", testInvalidPointersAndInsufficientCapacity},
        {"testNanAndInfinityPrevention", testNanAndInfinityPrevention},
        {"testMelFilterbankBoundaries", testMelFilterbankBoundaries},
        {"testNoDuplicatedOrMissingFrames", testNoDuplicatedOrMissingFrames},
    };

    int passed = 0;
    const int total = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (const Case& c : cases) {
        if (!c.fn()) {
            std::fprintf(stderr, "FAIL: %s\n", c.name);
            return 1;
        }
        std::printf("PASS: %s\n", c.name);
        ++passed;
    }
    std::printf("ALL NATIVE TESTS PASSED (%d/%d)\n", passed, total);
    return 0;
}
