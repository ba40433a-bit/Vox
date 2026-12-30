#ifndef VOX_WAKE_WORD_ENGINE_H
#define VOX_WAKE_WORD_ENGINE_H

#include "VoxWakeWordConfig.h"
#include "VoxWakeWordFeatures.h"
#include "VoxWakeWordTemplates.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace vox::wakeword {

struct VoxWakeTriggerEvent {
    bool valid = false;
    VoxWakePhraseId phraseId = VoxWakePhraseId::None;
    float confidence = 0.0f;
    uint64_t triggerSequence = 0;
};

/**
 * Thread-safe, zero-hot-path-allocation OL Wake Word Engine.
 *
 * Lock hierarchy invariant:
 *   VoxEngine::mutex_ -> VoxAudioProcessor::mutex_ -> VoxWakeWordEngine::mutex_.
 * VoxWakeWordEngine NEVER acquires VoxEngine::mutex_ or VoxAudioProcessor::mutex_;
 * readiness checks use lock-free VoxEngine::instance().isReadyLockFree() only.
 *
 * Production safety invariant:
 *   Starts in NOT_CALIBRATED state until Phase 4D supplies a human-validated
 *   template bank. Synthetic templates may be installed ONLY via explicit
 *   automated-test helpers (VoxWakeCalibrationStatus::TestTemplatesOnly).
 */
class VoxWakeWordEngine final {
public:
    static VoxWakeWordEngine& instance();

    explicit VoxWakeWordEngine(bool enforceGlobalVoxEngine = true);
    ~VoxWakeWordEngine();

    VoxWakeWordEngine(const VoxWakeWordEngine&) = delete;
    VoxWakeWordEngine& operator=(const VoxWakeWordEngine&) = delete;
    VoxWakeWordEngine(VoxWakeWordEngine&&) = delete;
    VoxWakeWordEngine& operator=(VoxWakeWordEngine&&) = delete;

    VoxWakeError initialize(const VoxWakeWordConfig& config);
    VoxWakeError shutdown();
    void shutdownFromEngine();
    VoxWakeError reset();

    VoxWakeError configure(const VoxWakeWordConfig& config);
    VoxWakeError setPaused(bool paused);
    VoxWakeError clearTemplates();
    VoxWakeError installTestTemplateForTesting(const VoxWakeTemplate& tmpl);

#ifdef VOX_STATIC_TEST_HARNESS
    VoxWakeError installValidatedTemplateBankForTesting(const std::vector<VoxWakeTemplate>& templates);
    std::size_t preRollCountForTesting() const;
    bool isPreRollZeroedForTesting() const;
#endif

    /**
     * Submits mono 16 kHz PCM16 denoised audio together with external VAD telemetry
     * (from VoxAudioProcessor). Performs zero heap allocations on hot path.
     */
    VoxWakeError processFrame(
        const int16_t* pcm16,
        std::size_t sampleCount,
        bool externalVadActive,
        float externalRms,
        float externalSnrDb,
        VoxWakeFrameOutcome& outOutcome
    );

    /**
     * Standalone PCM16 submission helper computing local RMS/adaptive SNR when no
     * external VAD telemetry is supplied (e.g., direct C++ unit tests).
     */
    VoxWakeError processPcm16(
        const int16_t* pcm16,
        std::size_t sampleCount,
        VoxWakeFrameOutcome& outOutcome
    );

    bool isInitialized() const;
    bool isPaused() const;
    VoxWakeCalibrationStatus getCalibrationStatus() const;
    VoxWakeError installLocalCalibratedTemplateBank(
        const std::vector<VoxWakeTemplate>& templates,
        const VoxWakeLocalEvalMetrics& metrics
    );
    void getTemplateCounts(std::size_t& outPositive, std::size_t& outNegative) const;
    VoxWakeTriggerEvent consumeLastTrigger();
    VoxWakeDiagnostics getDiagnostics() const;

private:
    bool isEngineReadyLockedCheck() const noexcept;
    VoxWakeError shutdownLocked() noexcept;
    void resetRuntimeStateLocked(bool wipePreRoll) noexcept;
    void clearPreRollLocked() noexcept;
    void pushPreRollLocked(const int16_t* samples, std::size_t count) noexcept;
    bool drainPreRollIntoFeaturesLocked(std::size_t& outEmittedFrames) noexcept;
    bool evaluateDualOnsetLocked(
        const int16_t* pcm16,
        std::size_t sampleCount,
        bool hasExternalTelemetry,
        bool externalVadActive,
        float externalRms,
        float externalSnrDb,
        bool& outSoftOnset
    ) noexcept;
    bool passesStage1PlausibilityLocked(const VoxWakeFeatureFrameSummary& summary) noexcept;
    float evaluateCandidateDtwLocked(
        const VoxWakeTemplate& tmpl,
        std::size_t availFrames
    ) noexcept;
    float computeBoundedDtwScoreLocked(
        const float* cand,
        std::size_t candFrames,
        const float* ref,
        std::size_t refFrames
    ) noexcept;
    uint32_t computeAlgorithmicLatencyUsLocked() const noexcept;

    const bool enforceGlobalVoxEngine_;
    mutable std::mutex mutex_;
    bool initialized_ = false;
    bool paused_ = false;
    VoxWakeWordConfig config_{};
    VoxWakeWordFeatures features_{};
    VoxWakeWordTemplateBank templateBank_{};

    VoxWakeActivityMode activityMode_ = VoxWakeActivityMode::Disabled;
    std::size_t silenceHangoverRemainingSamples_ = 0;
    std::size_t cooldownRemainingSamples_ = 0;
    uint32_t consecutiveConfirmHops_ = 0;
    uint64_t triggerSequence_ = 0;
    VoxWakeTriggerEvent latchedTrigger_{};

    // Adaptive standalone soft-onset baseline when external telemetry is absent.
    float localNoiseFloorRms_ = 0.0018f;

    // Preallocated volatile buffers (zero heap allocation inside processFrame).
    std::vector<int16_t> preRollBuffer_;
    std::size_t preRollCapacitySamples_ = 0;
    std::size_t preRollHead_ = 0;
    std::size_t preRollCount_ = 0;
    std::vector<int16_t> preRollDrainScratch_;
    std::vector<float> normalizedCandidateScratch_;
    std::vector<float> dtwPrevCol_;
    std::vector<float> dtwCurrCol_;
    std::vector<uint16_t> dtwPrevLen_;
    std::vector<uint16_t> dtwCurrLen_;

    // Diagnostics counters.
    uint64_t framesProcessed_ = 0;
    uint64_t softOnsetActivations_ = 0;
    uint64_t stage1Passes_ = 0;
    uint64_t stage1Rejections_ = 0;
    uint64_t triggerCount_ = 0;
    uint64_t suppressedDuplicates_ = 0;
};

}  // namespace vox::wakeword

#endif  // VOX_WAKE_WORD_ENGINE_H
