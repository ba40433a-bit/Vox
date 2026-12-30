#ifndef VOX_WAKE_WORD_CONFIG_H
#define VOX_WAKE_WORD_CONFIG_H

#include "VoxAudioConfig.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vox::wakeword {

// Canonical audio and feature geometry for OL Wake Word Engine.
constexpr int32_t kWakeSampleRateHz = vox::audio::kDefaultSampleRateHz;  // 16000 Hz
constexpr int32_t kWakeChannels = vox::audio::kDefaultChannels;          // 1 (mono)
constexpr std::size_t kWakeFrontendFrameSamples = 400;                   // 25 ms
constexpr std::size_t kWakeFrontendHopSamples = 160;                     // 10 ms (100 fps)
constexpr std::size_t kWakeFrontendFftSize = vox::audio::kFftSize;       // 512
constexpr std::size_t kWakeNumMelBins = 40;
constexpr std::size_t kWakeCepstralCoeffs = 16;   // c0..c15 from 40-bin DCT-II
constexpr std::size_t kWakeStaticUsedDims = 15;   // c1..c15 (c0 reserved for log-energy)
constexpr std::size_t kWakeDeltaRadius = 2;       // Symmetric N=2 => 20 ms explicit look-ahead
constexpr std::size_t kWakeFeatureDim = kWakeStaticUsedDims * 2;  // 30 (15 static + 15 delta)
constexpr uint32_t kWakeDeltaLookAheadUs =
    static_cast<uint32_t>((kWakeDeltaRadius * kWakeFrontendHopSamples * 1000000ULL) / kWakeSampleRateHz);  // 20000 us

constexpr uint32_t kWakeDefaultPreRollMs = 400;
constexpr uint32_t kWakeMaxPreRollMs = 600;
constexpr std::size_t kWakeMaxPreRollSamples = (kWakeSampleRateHz * kWakeMaxPreRollMs) / 1000;  // 9600
constexpr std::size_t kWakeFeatureRingFrames = 180;   // 1.8 s rolling feature ring
constexpr std::size_t kWakeMinPhraseFrames = 30;      // 300 ms minimum phrase window
constexpr std::size_t kWakeMaxPhraseFrames = 140;     // 1400 ms maximum phrase window
constexpr std::size_t kWakeMaxSakoeChibaRadius = 16;
constexpr std::size_t kWakeMaxTemplatesPerBank = 16;

constexpr uint32_t kWakeDefaultCooldownMs = 2000;
constexpr uint32_t kWakeMaxCooldownMs = 15000;
constexpr std::size_t kWakeMaxChunkSamples = 4096;

/**
 * Approved canonical wake phrase ONLY: "Hey Vox".
 * Unapproved phrases ("Okay Vox", "Vox Listen") and confusable hard negatives
 * ("Hey Box", "Hey Fox", "Okay Box") must NEVER map to valid IDs.
 */
enum class VoxWakePhraseId : int32_t {
    None = -1,
    HeyVox = 0
};

enum class VoxWakeCalibrationStatus : int32_t {
    NotCalibrated = 0,
    TestTemplatesOnly = 1,
    Validated = 2
};

enum class VoxWakeActivityMode : int32_t {
    Disabled = 0,
    NotCalibrated = 1,
    IdleSleep = 2,
    ActiveEvaluation = 3,
    Paused = 4,
    Cooldown = 5
};

enum class VoxWakeError : int32_t {
    None = 0,
    InvalidConfig = 1,
    AlreadyInitialized = 2,
    NotInitialized = 3,
    InvalidBuffer = 4,
    InternalError = 5,
    NotCalibrated = 6
};

struct VoxWakeWordConfig {
    int32_t sampleRateHz = kWakeSampleRateHz;
    int32_t channels = kWakeChannels;
    bool enabled = false;
    VoxWakePhraseId activePhrase = VoxWakePhraseId::HeyVox;
    float sensitivity = 0.85f;            // [0.2, 1.0]
    uint32_t cooldownMs = kWakeDefaultCooldownMs;
    uint32_t preRollMs = kWakeDefaultPreRollMs;

    // Configurable dual-onset protection (experimental until Phase 4D validation).
    float softOnsetMinRms = 0.0018f;      // ~ -54.9 dBFS floor for weak initial phonemes
    float softOnsetMinSnrDb = 2.0f;       // adaptive SNR above noise floor
    float softOnsetMinBandRatio = 0.16f;  // 300-3400 Hz energy plausibility
    uint32_t idleHangoverMs = 360;        // time to keep ActiveEvaluation open after silence

    // Stage 1 lightweight acoustic plausibility filters (non-rigid, accent-safe).
    float stage1MinSpeechBandRatio = 0.18f;
    float stage1MaxFlatness = 0.78f;

    // Stage 2 bounded subsequence DTW parameters.
    std::size_t sakoeChibaRadius = 12;
    float warpPenalty = 0.15f;
    uint32_t confirmConsecutiveHops = 3;  // 3 * 10 ms = 30 ms peak hold
    float hardNegativeMargin = 0.06f;     // targetScore - bestNegativeScore >= margin

    bool isValid() const noexcept {
        if (sampleRateHz != kWakeSampleRateHz || channels != kWakeChannels) {
            return false;
        }
        if (activePhrase != VoxWakePhraseId::None &&
            activePhrase != VoxWakePhraseId::HeyVox) {
            return false;
        }
        if (!std::isfinite(sensitivity) || sensitivity < 0.2f || sensitivity > 1.0f) {
            return false;
        }
        if (cooldownMs > kWakeMaxCooldownMs) {
            return false;
        }
        if (preRollMs < 100 || preRollMs > kWakeMaxPreRollMs) {
            return false;
        }
        if (!std::isfinite(softOnsetMinRms) || softOnsetMinRms < 0.0002f || softOnsetMinRms > 0.1f) {
            return false;
        }
        if (!std::isfinite(softOnsetMinSnrDb) || softOnsetMinSnrDb < -5.0f || softOnsetMinSnrDb > 25.0f) {
            return false;
        }
        if (!std::isfinite(softOnsetMinBandRatio) || softOnsetMinBandRatio < 0.0f || softOnsetMinBandRatio > 0.95f) {
            return false;
        }
        if (idleHangoverMs < 40 || idleHangoverMs > 2000) {
            return false;
        }
        if (!std::isfinite(stage1MinSpeechBandRatio) || stage1MinSpeechBandRatio < 0.0f ||
            stage1MinSpeechBandRatio > 0.95f) {
            return false;
        }
        if (!std::isfinite(stage1MaxFlatness) || stage1MaxFlatness <= 0.05f ||
            stage1MaxFlatness > 1.0f) {
            return false;
        }
        if (sakoeChibaRadius < 1 || sakoeChibaRadius > kWakeMaxSakoeChibaRadius) {
            return false;
        }
        if (!std::isfinite(warpPenalty) || warpPenalty < 0.0f || warpPenalty > 2.0f) {
            return false;
        }
        if (confirmConsecutiveHops < 1 || confirmConsecutiveHops > 10) {
            return false;
        }
        if (!std::isfinite(hardNegativeMargin) || hardNegativeMargin < 0.0f || hardNegativeMargin > 0.8f) {
            return false;
        }
        return true;
    }

    float acceptanceThreshold() const noexcept {
        const float clamped = std::clamp(sensitivity, 0.2f, 1.0f);
        const float norm = (clamped - 0.2f) / 0.8f;  // [0.0 .. 1.0]
        // Higher sensitivity lowers acceptance threshold monotonically: [0.76 .. 0.48].
        return 0.76f - (0.28f * norm);
    }
};

struct VoxWakeFeatureFrameSummary {
    float logEnergy = 0.0f;
    float speechBandRatio = 0.0f;
    float highBandRatio = 0.0f;
    float spectralFlatness = 1.0f;
};

struct VoxWakeFrameOutcome {
    bool triggered = false;
    VoxWakePhraseId phraseId = VoxWakePhraseId::None;
    float confidence = 0.0f;
    uint64_t triggerSequence = 0;
    VoxWakeActivityMode activityMode = VoxWakeActivityMode::Disabled;
    VoxWakeCalibrationStatus calibrationStatus = VoxWakeCalibrationStatus::NotCalibrated;
    bool softOnsetActive = false;
    std::size_t featureFramesEvaluated = 0;
    uint32_t algorithmicLatencyUs = 0;
};

struct VoxWakeDiagnostics {
    bool initialized = false;
    bool enabled = false;
    bool paused = false;
    VoxWakePhraseId activePhrase = VoxWakePhraseId::HeyVox;
    VoxWakeCalibrationStatus calibrationStatus = VoxWakeCalibrationStatus::NotCalibrated;
    VoxWakeActivityMode activityMode = VoxWakeActivityMode::Disabled;
    float sensitivity = 0.85f;
    uint32_t cooldownMs = kWakeDefaultCooldownMs;
    uint32_t preRollMs = kWakeDefaultPreRollMs;
    uint32_t algorithmicLatencyUs = 0;
    uint64_t framesProcessed = 0;
    uint64_t featureFramesProduced = 0;
    uint64_t softOnsetActivations = 0;
    uint64_t stage1Passes = 0;
    uint64_t stage1Rejections = 0;
    uint64_t triggerCount = 0;
    uint64_t suppressedDuplicates = 0;
    std::size_t preallocatedBytes = 0;
};

inline const char* wakePhraseToString(VoxWakePhraseId phrase) noexcept {
    switch (phrase) {
        case VoxWakePhraseId::HeyVox:
            return "HEY_VOX";
        case VoxWakePhraseId::None:
            return "NONE";
    }
    return "NONE";
}

inline const char* calibrationStatusToString(VoxWakeCalibrationStatus status) noexcept {
    switch (status) {
        case VoxWakeCalibrationStatus::NotCalibrated:
            return "NOT_CALIBRATED";
        case VoxWakeCalibrationStatus::TestTemplatesOnly:
            return "TEST_TEMPLATES_ONLY";
        case VoxWakeCalibrationStatus::Validated:
            return "VALIDATED";
    }
    return "NOT_CALIBRATED";
}

inline const char* activityModeToString(VoxWakeActivityMode mode) noexcept {
    switch (mode) {
        case VoxWakeActivityMode::Disabled:
            return "DISABLED";
        case VoxWakeActivityMode::NotCalibrated:
            return "NOT_CALIBRATED";
        case VoxWakeActivityMode::IdleSleep:
            return "IDLE_SLEEP";
        case VoxWakeActivityMode::ActiveEvaluation:
            return "ACTIVE_EVALUATION";
        case VoxWakeActivityMode::Paused:
            return "PAUSED";
        case VoxWakeActivityMode::Cooldown:
            return "COOLDOWN";
    }
    return "UNKNOWN";
}

}  // namespace vox::wakeword

#endif  // VOX_WAKE_WORD_CONFIG_H
