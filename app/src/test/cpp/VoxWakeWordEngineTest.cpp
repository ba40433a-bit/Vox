#include "VoxAudioProcessor.h"
#include "VoxEngine.h"
#include "VoxWakeWordEngine.h"
#include "VoxWakeWordFeatures.h"
#include "VoxWakeWordTemplates.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <thread>
#include <vector>

#ifdef VOX_STATIC_TEST_HARNESS
extern "C" int __android_log_print(int, const char*, const char*, ...) {
    return 0;
}
#endif

// Allocation counter hook for verifying zero heap allocations on real-time audio path.
namespace {
std::atomic<bool> gTrackAllocs{false};
std::atomic<uint64_t> gAllocCount{0};
}  // namespace

void* operator new(std::size_t size) {
    if (gTrackAllocs.load(std::memory_order_relaxed)) {
        gAllocCount.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

namespace {

using vox::audio::VoxAcousticConfig;
using vox::audio::VoxAcousticFrontend;
using vox::audio::VoxAcousticProcessResult;
using vox::audio::VoxAudioError;
using vox::audio::VoxAudioFrameResult;
using vox::audio::VoxAudioProcessor;
using vox::audio::VoxAudioStreamConfig;
using vox::audio::VoxNormalizationMode;
using vox::native::VoxEngine;
using vox::native::VoxEngineConfig;
using vox::native::VoxErrorCode;
using vox::wakeword::VoxWakeActivityMode;
using vox::wakeword::VoxWakeCalibrationStatus;
using vox::wakeword::VoxWakeDiagnostics;
using vox::wakeword::VoxWakeError;
using vox::wakeword::VoxWakeFeatureFrameSummary;
using vox::wakeword::VoxWakeFrameOutcome;
using vox::wakeword::VoxWakePhraseId;
using vox::wakeword::VoxWakeTemplate;
using vox::wakeword::VoxWakeWordConfig;
using vox::wakeword::VoxWakeWordEngine;
using vox::wakeword::VoxWakeWordFeatures;
using vox::wakeword::VoxWakeWordTemplateBank;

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

struct ScopedAllocGuard {
    ScopedAllocGuard() {
        gAllocCount.store(0, std::memory_order_seq_cst);
        gTrackAllocs.store(true, std::memory_order_seq_cst);
    }
    ~ScopedAllocGuard() {
        gTrackAllocs.store(false, std::memory_order_seq_cst);
    }
    uint64_t allocations() const {
        return gAllocCount.load(std::memory_order_seq_cst);
    }
};

std::vector<int16_t> generateSyntheticSpeechPattern(
    std::size_t sampleCount,
    double f0Hz,
    double f1Hz,
    double f2Hz,
    double amplitudeScale
) {
    std::vector<int16_t> out(sampleCount, 0);
    for (std::size_t i = 0; i < sampleCount; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        const double progress = static_cast<double>(i) / static_cast<double>(sampleCount);
        // Two-syllable cadence modulation (purely deterministic synthetic signal for unit tests).
        const double env = (0.35 + 0.65 * std::abs(std::sin(kPiD * 2.0 * progress))) *
                           (progress > 0.05 && progress < 0.96 ? 1.0 : 0.25);
        const double s =
            0.48 * std::sin(2.0 * kPiD * f0Hz * t) +
            0.30 * std::sin(2.0 * kPiD * f1Hz * t) +
            0.22 * std::sin(2.0 * kPiD * f2Hz * t);
        const double val = std::clamp(s * env * amplitudeScale * 32000.0, -32767.0, 32767.0);
        out[i] = static_cast<int16_t>(std::llround(val));
    }
    return out;
}

std::vector<int16_t> generateWhiteNoise(std::size_t count, int amplitude, uint32_t seed) {
    std::vector<int16_t> out(count, 0);
    uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>(state >> 16) / 32768.0f - 1.0f;
        out[i] = static_cast<int16_t>(std::clamp(static_cast<int>(u * amplitude), -32767, 32767));
    }
    return out;
}

VoxWakeTemplate extractSyntheticTestTemplate(
    VoxWakePhraseId phraseId,
    bool isNegative,
    const char* label,
    const std::vector<int16_t>& pcm
) {
    VoxWakeWordFeatures feat;
    feat.initialize();
    std::size_t emitted = 0;
    feat.processPcm16(pcm.data(), pcm.size(), nullptr, 0, emitted);
    std::size_t flushed = 0;
    feat.flushTrailing(nullptr, 0, flushed);

    const std::size_t frames = feat.availableFeatureFrames();
    VoxWakeTemplate tmpl;
    tmpl.phraseId = phraseId;
    tmpl.isNegativeConfusable = isNegative;
    tmpl.frameCount = frames;
    tmpl.label = label;
    tmpl.features.resize(frames * vox::wakeword::kWakeFeatureDim, 0.0f);
    feat.copyRecentWindowWithCms(frames, tmpl.features.data(), tmpl.features.size(), nullptr);
    feat.shutdown();
    return tmpl;
}

bool test_dct_orthonormality_and_reference() {
    VoxWakeWordFeatures feat;
    VOX_ASSERT_EQ(feat.initialize(), VoxWakeError::None);

    const float* dct = feat.dctMatrixData();
    VOX_ASSERT_TRUE(dct != nullptr);

    // Verify orthonormal Type-II DCT: D * D^T = I_16.
    for (std::size_t r1 = 0; r1 < vox::wakeword::kWakeCepstralCoeffs; ++r1) {
        for (std::size_t r2 = 0; r2 < vox::wakeword::kWakeCepstralCoeffs; ++r2) {
            double dot = 0.0;
            for (std::size_t m = 0; m < vox::wakeword::kWakeNumMelBins; ++m) {
                dot += static_cast<double>(dct[r1 * 40 + m]) * static_cast<double>(dct[r2 * 40 + m]);
            }
            const double expected = (r1 == r2) ? 1.0 : 0.0;
            VOX_ASSERT_NEAR(dot, expected, 1.0e-5);
        }
    }

    VOX_ASSERT_EQ(feat.shutdown(), VoxWakeError::None);
    return true;
}

bool test_symmetric_delta_lookahead_and_edges() {
    // Generate 100 ms + 25 ms audio => 10 Mel frames total:
    //  400 + 9*160 = 1840 samples -> frames 0..9.
    const auto audio = generateSyntheticSpeechPattern(1840, 175.0, 720.0, 2100.0, 0.6);

    // 1. Reference static Mel + DCT-16 in double precision.
    VoxAcousticFrontend fe;
    VoxAcousticConfig cfg;
    cfg.sampleRateHz = 16000;
    cfg.channels = 1;
    cfg.frameSamples = 400;
    cfg.hopSamples = 160;
    cfg.fftSize = 512;
    cfg.numMelBins = 40;
    cfg.normalizationMode = VoxNormalizationMode::None;
    VOX_ASSERT_EQ(fe.initialize(cfg), vox::audio::VoxAcousticError::None);

    std::vector<float> melFrames(10 * 40, 0.0f);
    VoxAcousticProcessResult melRes{};
    VOX_ASSERT_EQ(fe.processPcm16(audio.data(), audio.size(), melFrames.data(), melFrames.size(), melRes),
                  vox::audio::VoxAcousticError::None);
    VOX_ASSERT_EQ(melRes.framesProduced, 10U);

    // Compute exact reference DCT + symmetric N=2 delta across frames 0..9.
    std::vector<std::vector<double>> refCep(10, std::vector<double>(16, 0.0));
    for (std::size_t t = 0; t < 10; ++t) {
        for (std::size_t k = 0; k < 16; ++k) {
            const double scale = (k == 0) ? std::sqrt(1.0 / 40.0) : std::sqrt(2.0 / 40.0);
            double sum = 0.0;
            for (std::size_t m = 0; m < 40; ++m) {
                sum += scale * std::cos(kPiD * k * (m + 0.5) / 40.0) *
                       static_cast<double>(melFrames[t * 40 + m]);
            }
            refCep[t][k] = sum;
        }
    }

    VoxWakeWordFeatures wf;
    VOX_ASSERT_EQ(wf.initialize(), VoxWakeError::None);

    // Feed first 2 Mel hops only (560 samples): must buffer look-ahead and emit 0 delta frames.
    std::vector<float> outBuf(16 * 30, 0.0f);
    std::size_t emitted = 999;
    VOX_ASSERT_EQ(wf.processPcm16(audio.data(), 560, outBuf.data(), 16, emitted), VoxWakeError::None);
    VOX_ASSERT_EQ(emitted, 0U);

    // Feed 3rd Mel hop (160 samples -> total 3 static frames [0,1,2]): emits frame 0 (20 ms look-ahead).
    VOX_ASSERT_EQ(wf.processPcm16(audio.data() + 560, 160, outBuf.data(), 16, emitted), VoxWakeError::None);
    VOX_ASSERT_EQ(emitted, 1U);

    // Feed remaining 7 hops (1120 samples): emits frames 1..7 (7 frames).
    VOX_ASSERT_EQ(wf.processPcm16(audio.data() + 720, 1120, outBuf.data() + 30, 15, emitted),
                  VoxWakeError::None);
    VOX_ASSERT_EQ(emitted, 7U);

    // Flush trailing 2 look-ahead frames (frames 8, 9).
    std::size_t flushed = 0;
    VOX_ASSERT_EQ(wf.flushTrailing(outBuf.data() + 8 * 30, 8, flushed), VoxWakeError::None);
    VOX_ASSERT_EQ(flushed, 2U);

    // Second flush emits 0 frames.
    std::size_t flushedAgain = 99;
    VOX_ASSERT_EQ(wf.flushTrailing(outBuf.data(), 8, flushedAgain), VoxWakeError::None);
    VOX_ASSERT_EQ(flushedAgain, 0U);

    // Compare all 10 emitted frames (static + symmetric N=2 delta) against double reference.
    for (std::size_t t = 0; t < 10; ++t) {
        const std::size_t tm2 = (t >= 2) ? (t - 2) : 0;
        const std::size_t tm1 = (t >= 1) ? (t - 1) : 0;
        const std::size_t tp1 = std::min<std::size_t>(t + 1, 9);
        const std::size_t tp2 = std::min<std::size_t>(t + 2, 9);
        for (std::size_t i = 0; i < 15; ++i) {
            const std::size_t k = i + 1;
            const double refStatic = refCep[t][k];
            const double refDelta =
                ((refCep[tp1][k] - refCep[tm1][k]) + 2.0 * (refCep[tp2][k] - refCep[tm2][k])) / 10.0;
            VOX_ASSERT_NEAR(outBuf[t * 30 + i], refStatic, 1.0e-4);
            VOX_ASSERT_NEAR(outBuf[t * 30 + 15 + i], refDelta, 1.0e-4);
        }
    }

    // Verify arbitrary partial chunk split invariance (73-sample slices match exact streaming total).
    VOX_ASSERT_EQ(wf.reset(), VoxWakeError::None);
    std::vector<float> chunkOut(16 * 30, 0.0f);
    std::size_t totalChunkEmitted = 0;
    for (std::size_t pos = 0; pos < audio.size(); pos += 73) {
        const std::size_t n = std::min<std::size_t>(73, audio.size() - pos);
        std::size_t nEmit = 0;
        VOX_ASSERT_EQ(wf.processPcm16(audio.data() + pos, n, chunkOut.data() + totalChunkEmitted * 30,
                                      16 - totalChunkEmitted, nEmit),
                      VoxWakeError::None);
        totalChunkEmitted += nEmit;
    }
    VOX_ASSERT_EQ(wf.flushTrailing(chunkOut.data() + totalChunkEmitted * 30, 16 - totalChunkEmitted, flushed),
                  VoxWakeError::None);
    totalChunkEmitted += flushed;
    VOX_ASSERT_EQ(totalChunkEmitted, 10U);
    for (std::size_t i = 0; i < 10 * 30; ++i) {
        VOX_ASSERT_NEAR(chunkOut[i], outBuf[i], 1.0e-5);
    }

    return true;
}

bool test_invalid_buffers_not_calibrated_guard_and_hard_negatives() {
    // Hard negatives must never resolve to positive phrases or install as targets.
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("Hey Box"));
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("hey fox"));
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("Okay Box"));
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("ok box"));
    VOX_ASSERT_TRUE(!VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("Hey Vox"));
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("Okay Vox"));
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("ok vox"));
    VOX_ASSERT_TRUE(VoxWakeWordTemplateBank::isForbiddenHardNegativeToken("Vox Listen"));
    VOX_ASSERT_EQ(VoxWakeWordTemplateBank::phraseIdFromOrdinal(0), VoxWakePhraseId::HeyVox);
    VOX_ASSERT_EQ(VoxWakeWordTemplateBank::phraseIdFromOrdinal(1), VoxWakePhraseId::None);
    VOX_ASSERT_EQ(VoxWakeWordTemplateBank::phraseIdFromOrdinal(2), VoxWakePhraseId::None);
    VOX_ASSERT_EQ(VoxWakeWordTemplateBank::phraseIdFromOrdinal(3), VoxWakePhraseId::None);

    VoxWakeWordEngine engine(false);
    VoxWakeFrameOutcome outcome{};
    std::vector<int16_t> frame(320, 0);

    // Uninitialized calls fail cleanly.
    VOX_ASSERT_EQ(engine.processPcm16(frame.data(), 320, outcome), VoxWakeError::NotInitialized);

    VoxWakeWordConfig cfg;
    cfg.enabled = true;
    cfg.activePhrase = VoxWakePhraseId::HeyVox;
    VOX_ASSERT_EQ(engine.initialize(cfg), VoxWakeError::None);

    // Production default starts strictly NOT_CALIBRATED and must NEVER trigger.
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::NotCalibrated);
    const auto speech = generateSyntheticSpeechPattern(14400, 180.0, 680.0, 2200.0, 0.7);
    for (std::size_t i = 0; i + 320 <= speech.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(speech.data() + i, 320, true, 0.25f, 15.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_TRUE(!outcome.triggered);
        VOX_ASSERT_EQ(outcome.calibrationStatus, VoxWakeCalibrationStatus::NotCalibrated);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::NotCalibrated);
    }

    // Invalid pointer / length / out-of-range sample count fail cleanly.
    VOX_ASSERT_EQ(engine.processPcm16(nullptr, 320, outcome), VoxWakeError::InvalidBuffer);
    VOX_ASSERT_EQ(engine.processPcm16(frame.data(), 0, outcome), VoxWakeError::InvalidBuffer);
    VOX_ASSERT_EQ(engine.processPcm16(frame.data(), 99999, outcome), VoxWakeError::InvalidBuffer);

    // Reject installing forbidden negative label as a positive template.
    auto fakeNegAsPos = extractSyntheticTestTemplate(VoxWakePhraseId::HeyVox, false, "Hey Box", speech);
    VOX_ASSERT_EQ(engine.installTestTemplateForTesting(fakeNegAsPos), VoxWakeError::InvalidConfig);
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::NotCalibrated);

    VOX_ASSERT_EQ(engine.shutdown(), VoxWakeError::None);
    return true;
}

bool test_preroll_chronology_soft_onset_and_zero_hotpath_allocations() {
    const auto softSpeech = generateSyntheticSpeechPattern(12800, 185.0, 710.0, 2150.0, 0.0055);
    const auto testTmpl = extractSyntheticTestTemplate(
        VoxWakePhraseId::HeyVox, false, "test_hey_vox_soft", softSpeech
    );

    VoxWakeWordEngine engine(false);
    VoxWakeWordConfig cfg;
    cfg.enabled = true;
    cfg.activePhrase = VoxWakePhraseId::HeyVox;
    cfg.sensitivity = 0.85f;
    cfg.preRollMs = 400;
    cfg.softOnsetMinRms = 0.0012f;
    cfg.softOnsetMinSnrDb = 1.5f;
    cfg.confirmConsecutiveHops = 3;
    cfg.cooldownMs = 2000;

    VOX_ASSERT_EQ(engine.initialize(cfg), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.installTestTemplateForTesting(testTmpl), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::TestTemplatesOnly);

    const std::vector<int16_t> silence(320, 0);
    const auto leadWrapNoise = generateWhiteNoise(16000, 12, 42u);  // > 400 ms wraps pre-roll ring!
    VoxWakeFrameOutcome outcome{};

    ScopedAllocGuard allocGuard;

    // 1. Feed > 400 ms silence/micro-floor -> TEST_TEMPLATES_ONLY must retain zero pre-roll audio.
    for (std::size_t i = 0; i + 320 <= leadWrapNoise.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(leadWrapNoise.data() + i, 320, false, 0.0002f, -5.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::IdleSleep);
        VOX_ASSERT_TRUE(!outcome.triggered);
    }
#ifdef VOX_STATIC_TEST_HARNESS
    VOX_ASSERT_EQ(engine.preRollCountForTesting(), 0U);
    VOX_ASSERT_TRUE(engine.isPreRollZeroedForTesting());
#endif

    // 2. Feed weak speech (below standard 0.004f VAD energyGate) with externalVadActive = false.
    //    Dual soft-onset detector must wake ActiveEvaluation and match without pre-roll buffering.
    bool softOnsetObserved = false;
    bool triggered = false;
    for (std::size_t i = 0; i + 320 <= softSpeech.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(softSpeech.data() + i, 320, false, -1.0f, -100.0f, outcome),
                      VoxWakeError::None);
        if (outcome.softOnsetActive) {
            softOnsetObserved = true;
        }
        if (outcome.triggered) {
            triggered = true;
            VOX_ASSERT_EQ(outcome.phraseId, VoxWakePhraseId::HeyVox);
            VOX_ASSERT_TRUE(outcome.confidence >= cfg.acceptanceThreshold());
            VOX_ASSERT_EQ(outcome.algorithmicLatencyUs, 40000U);  // 20ms delta + (3-1)*10ms confirm
            break;
        }
    }

    VOX_ASSERT_TRUE(softOnsetObserved);
    VOX_ASSERT_TRUE(triggered);

    // 3. Verify cooldown suppresses immediate duplicate triggers even if same pattern repeats.
    bool triggeredDuringCooldown = false;
    for (std::size_t i = 0; i + 320 <= softSpeech.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(softSpeech.data() + i, 320, true, 0.25f, 20.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::Cooldown);
        if (outcome.triggered) {
            triggeredDuringCooldown = true;
        }
    }
    VOX_ASSERT_TRUE(!triggeredDuringCooldown);

    // 4. Advance past cooldown (total >= 2000 ms) using silence frames.
    for (int f = 0; f < 105; ++f) {
        VOX_ASSERT_EQ(engine.processFrame(silence.data(), 320, false, 0.0f, -20.0f, outcome),
                      VoxWakeError::None);
    }
    VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::IdleSleep);

    // Verify ZERO heap allocations occurred across the entire hot-path loop!
    VOX_ASSERT_EQ(allocGuard.allocations(), 0ULL);

    const auto diag = engine.getDiagnostics();
    VOX_ASSERT_TRUE(diag.preallocatedBytes > 0U);
    VOX_ASSERT_TRUE(diag.softOnsetActivations > 0U);
    VOX_ASSERT_EQ(diag.triggerCount, 1ULL);

    VOX_ASSERT_EQ(engine.shutdown(), VoxWakeError::None);
    return true;
}

bool test_dtw_time_stretch_hard_negative_margin_and_pause_resume() {
    const auto phraseHeyVox = generateSyntheticSpeechPattern(12800, 170.0, 650.0, 2350.0, 0.65);
    const auto stretchedHeyVox = generateSyntheticSpeechPattern(14720, 170.0, 650.0, 2350.0, 0.65);  // +15%
    const auto phraseHeyBox = generateSyntheticSpeechPattern(12800, 260.0, 1250.0, 3100.0, 0.65);

    const auto tmplHeyVox = extractSyntheticTestTemplate(
        VoxWakePhraseId::HeyVox, false, "test_hey_vox", phraseHeyVox
    );
    const auto tmplHeyBoxNeg = extractSyntheticTestTemplate(
        VoxWakePhraseId::None, true, "Hey Box", phraseHeyBox
    );

    VoxWakeWordEngine engine(false);
    VoxWakeWordConfig cfg;
    cfg.enabled = true;
    cfg.activePhrase = VoxWakePhraseId::HeyVox;
    cfg.sensitivity = 0.85f;
    cfg.confirmConsecutiveHops = 2;
    cfg.cooldownMs = 500;
    cfg.hardNegativeMargin = 0.08f;

    VOX_ASSERT_EQ(engine.initialize(cfg), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.installTestTemplateForTesting(tmplHeyVox), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.installTestTemplateForTesting(tmplHeyBoxNeg), VoxWakeError::None);

    VoxWakeFrameOutcome outcome{};
    // 1. Confusable hard negative ("Hey Box") must NEVER trigger.
    for (std::size_t i = 0; i + 320 <= phraseHeyBox.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(phraseHeyBox.data() + i, 320, true, 0.3f, 20.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_TRUE(!outcome.triggered);
    }

    // 2. Time-stretched (+15%) positive target must match via Sakoe-Chiba multi-rate DTW.
    VOX_ASSERT_EQ(engine.reset(), VoxWakeError::None);
    bool matchedStretched = false;
    for (std::size_t i = 0; i + 320 <= stretchedHeyVox.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(stretchedHeyVox.data() + i, 320, true, 0.3f, 20.0f, outcome),
                      VoxWakeError::None);
        if (outcome.triggered) {
            matchedStretched = true;
            break;
        }
    }
    VOX_ASSERT_TRUE(matchedStretched);

    // 3. Pause suppresses evaluation and clears transient buffers; Resume restores readiness.
    VOX_ASSERT_EQ(engine.setPaused(true), VoxWakeError::None);
    VOX_ASSERT_TRUE(engine.isPaused());
    for (std::size_t i = 0; i + 320 <= phraseHeyVox.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(phraseHeyVox.data() + i, 320, true, 0.3f, 20.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::Paused);
        VOX_ASSERT_TRUE(!outcome.triggered);
    }
    VOX_ASSERT_EQ(engine.setPaused(false), VoxWakeError::None);
    VOX_ASSERT_TRUE(!engine.isPaused());

    // 4. White noise must never trigger.
    const auto noise = generateWhiteNoise(16000, 3500, 99u);
    for (std::size_t i = 0; i + 320 <= noise.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(noise.data() + i, 320, false, 0.08f, 1.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_TRUE(!outcome.triggered);
    }

    VOX_ASSERT_EQ(engine.shutdown(), VoxWakeError::None);
    return true;
}

bool test_voxengine_audio_processor_lifecycle_and_concurrency() {
    (void)VoxEngine::instance().shutdown();

    VoxEngineConfig engCfg;
    engCfg.appId = "com.vox.assistant.ol";
    engCfg.engineName = "VoxEngine";
    engCfg.enableDebugLogging = false;
    VOX_ASSERT_EQ(VoxEngine::instance().initialize(engCfg), VoxErrorCode::None);

    VoxAudioStreamConfig audioCfg;
    audioCfg.sampleRateHz = 16000;
    audioCfg.channels = 1;
    audioCfg.frameSamples = 320;
    VOX_ASSERT_EQ(VoxAudioProcessor::instance().initialize(audioCfg), VoxAudioError::None);

    VoxWakeWordConfig wakeCfg;
    wakeCfg.enabled = true;
    wakeCfg.activePhrase = VoxWakePhraseId::HeyVox;
    VOX_ASSERT_EQ(VoxWakeWordEngine::instance().initialize(wakeCfg), VoxWakeError::None);

    // Concurrent audio submission + configure/pause + shutdown stress check (no deadlock / crash).
    std::atomic<bool> keepRunning{true};
    std::thread audioThread([&]() {
        std::vector<int16_t> pcm(320, 400);
        std::vector<int16_t> denoised(320, 0);
        VoxAudioFrameResult res{};
        while (keepRunning.load(std::memory_order_acquire)) {
            const auto err = VoxAudioProcessor::instance().submitPcm16(
                pcm.data(), pcm.size(), denoised.data(), denoised.size(), res
            );
            if (err == VoxAudioError::NotInitialized) {
                break;
            }
        }
    });

    std::thread controlThread([&]() {
        for (int i = 0; i < 40; ++i) {
            (void)VoxWakeWordEngine::instance().setPaused((i % 2) == 0);
            (void)VoxWakeWordEngine::instance().getDiagnostics();
        }
        keepRunning.store(false, std::memory_order_release);
    });

    controlThread.join();
    audioThread.join();

    // Master VoxEngine shutdown cascades cleanly to VoxAudioProcessor and VoxWakeWordEngine.
    VOX_ASSERT_EQ(VoxEngine::instance().shutdown(), VoxErrorCode::None);
    VOX_ASSERT_TRUE(!VoxAudioProcessor::instance().isInitialized());
    VOX_ASSERT_TRUE(!VoxWakeWordEngine::instance().isInitialized());

    // Reinitialization succeeds cleanly after full shutdown.
    VOX_ASSERT_EQ(VoxEngine::instance().initialize(engCfg), VoxErrorCode::None);
    VOX_ASSERT_EQ(VoxAudioProcessor::instance().initialize(audioCfg), VoxAudioError::None);
    VOX_ASSERT_EQ(VoxWakeWordEngine::instance().initialize(wakeCfg), VoxWakeError::None);
    VOX_ASSERT_EQ(VoxEngine::instance().shutdown(), VoxErrorCode::None);
    return true;
}

bool test_uncalibrated_and_test_only_preroll_privacy() {
#ifdef VOX_STATIC_TEST_HARNESS
    const auto speech = generateSyntheticSpeechPattern(12800, 180.0, 680.0, 2200.0, 0.5);
    const auto noise = generateWhiteNoise(16000, 120, 77u);
    const auto testTmpl = extractSyntheticTestTemplate(
        VoxWakePhraseId::HeyVox, false, "test_hey_vox_privacy", speech
    );

    VoxWakeWordEngine engine(false);
    VoxWakeWordConfig cfg;
    cfg.enabled = true;
    cfg.activePhrase = VoxWakePhraseId::HeyVox;
    cfg.preRollMs = 400;
    VOX_ASSERT_EQ(engine.initialize(cfg), VoxWakeError::None);

    VoxWakeFrameOutcome outcome{};

    // 1. NOT_CALIBRATED: no pre-roll frames retained.
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::NotCalibrated);
    for (std::size_t i = 0; i + 320 <= speech.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(speech.data() + i, 320, true, 0.25f, 15.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::NotCalibrated);
        VOX_ASSERT_TRUE(!outcome.triggered);
    }
    VOX_ASSERT_EQ(engine.preRollCountForTesting(), 0U);
    VOX_ASSERT_TRUE(engine.isPreRollZeroedForTesting());

    // 2. TEST_TEMPLATES_ONLY: no pre-roll frames retained in IdleSleep.
    VOX_ASSERT_EQ(engine.installTestTemplateForTesting(testTmpl), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::TestTemplatesOnly);
    for (std::size_t i = 0; i + 320 <= noise.size(); i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(noise.data() + i, 320, false, 0.0002f, -5.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::IdleSleep);
    }
    VOX_ASSERT_EQ(engine.preRollCountForTesting(), 0U);
    VOX_ASSERT_TRUE(engine.isPreRollZeroedForTesting());

    // 3. VALIDATED: existing pre-roll buffering behavior remains intact.
    std::vector<VoxWakeTemplate> validatedBank = {testTmpl};
    VOX_ASSERT_EQ(engine.installValidatedTemplateBankForTesting(validatedBank), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::Validated);
    for (std::size_t i = 0; i + 320 <= 6400U; i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(noise.data() + i, 320, false, 0.0002f, -5.0f, outcome),
                      VoxWakeError::None);
        VOX_ASSERT_EQ(outcome.activityMode, VoxWakeActivityMode::IdleSleep);
    }
    VOX_ASSERT_TRUE(engine.preRollCountForTesting() > 0U);
    VOX_ASSERT_TRUE(!engine.isPreRollZeroedForTesting());

    // 4a. VALIDATED -> NOT_CALIBRATED via clearTemplates() clears retained audio.
    VOX_ASSERT_EQ(engine.clearTemplates(), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::NotCalibrated);
    VOX_ASSERT_EQ(engine.preRollCountForTesting(), 0U);
    VOX_ASSERT_TRUE(engine.isPreRollZeroedForTesting());

    // 4b. VALIDATED -> TEST_TEMPLATES_ONLY via installTestTemplateForTesting() clears retained audio.
    VOX_ASSERT_EQ(engine.installValidatedTemplateBankForTesting(validatedBank), VoxWakeError::None);
    for (std::size_t i = 0; i + 320 <= 3200U; i += 320) {
        VOX_ASSERT_EQ(engine.processFrame(noise.data() + i, 320, false, 0.0002f, -5.0f, outcome),
                      VoxWakeError::None);
    }
    VOX_ASSERT_TRUE(engine.preRollCountForTesting() > 0U);
    VOX_ASSERT_EQ(engine.installTestTemplateForTesting(testTmpl), VoxWakeError::None);
    VOX_ASSERT_EQ(engine.getCalibrationStatus(), VoxWakeCalibrationStatus::TestTemplatesOnly);
    VOX_ASSERT_EQ(engine.preRollCountForTesting(), 0U);
    VOX_ASSERT_TRUE(engine.isPreRollZeroedForTesting());

    VOX_ASSERT_EQ(engine.shutdown(), VoxWakeError::None);
#endif
    return true;
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        bool (*fn)();
    };

    const TestCase tests[] = {
        {"test_dct_orthonormality_and_reference", test_dct_orthonormality_and_reference},
        {"test_symmetric_delta_lookahead_and_edges", test_symmetric_delta_lookahead_and_edges},
        {"test_invalid_buffers_not_calibrated_guard_and_hard_negatives",
         test_invalid_buffers_not_calibrated_guard_and_hard_negatives},
        {"test_preroll_chronology_soft_onset_and_zero_hotpath_allocations",
         test_preroll_chronology_soft_onset_and_zero_hotpath_allocations},
        {"test_uncalibrated_and_test_only_preroll_privacy",
         test_uncalibrated_and_test_only_preroll_privacy},
        {"test_dtw_time_stretch_hard_negative_margin_and_pause_resume",
         test_dtw_time_stretch_hard_negative_margin_and_pause_resume},
        {"test_voxengine_audio_processor_lifecycle_and_concurrency",
         test_voxengine_audio_processor_lifecycle_and_concurrency},
    };

    int passed = 0;
    const int total = static_cast<int>(sizeof(tests) / sizeof(tests[0]));
    for (const auto& t : tests) {
        std::printf("[RUN ] %s\n", t.name);
        if (!t.fn()) {
            std::fprintf(stderr, "[FAIL] %s\n", t.name);
            return 1;
        }
        std::printf("[PASS] %s\n", t.name);
        ++passed;
    }

    std::printf("\nAll %d/%d VoxWakeWordEngine native tests PASSED.\n", passed, total);
    return 0;
}
