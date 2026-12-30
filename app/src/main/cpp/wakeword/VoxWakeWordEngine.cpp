#include "VoxWakeWordEngine.h"
#include "VoxEngine.h"
#include "VoxNativeLogger.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vox::wakeword {

namespace {

constexpr float kPcm16ToFloat = 1.0f / 32768.0f;
constexpr float kCosineEps = 1.0e-8f;
constexpr float kInfinityCost = 1.0e9f;

float cosineFrameDistance(const float* a, const float* b, std::size_t dims) noexcept {
    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;
    for (std::size_t d = 0; d < dims; ++d) {
        const double va = static_cast<double>(a[d]);
        const double vb = static_cast<double>(b[d]);
        dot += va * vb;
        normA += va * va;
        normB += vb * vb;
    }
    const double denom = std::sqrt(normA) * std::sqrt(normB) + static_cast<double>(kCosineEps);
    const double sim = std::clamp(dot / denom, -1.0, 1.0);
    return static_cast<float>(1.0 - sim);
}

void computeFrameRmsAndZcr(const int16_t* pcm16, std::size_t count, float& outRms, float& outZcr) noexcept {
    if (pcm16 == nullptr || count == 0) {
        outRms = 0.0f;
        outZcr = 0.0f;
        return;
    }
    double sumSq = 0.0;
    std::size_t zc = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float s = static_cast<float>(pcm16[i]) * kPcm16ToFloat;
        sumSq += static_cast<double>(s) * static_cast<double>(s);
        if (i > 0) {
            const int16_t prev = pcm16[i - 1];
            if ((pcm16[i] >= 0 && prev < 0) || (pcm16[i] < 0 && prev >= 0)) {
                ++zc;
            }
        }
    }
    outRms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(count)));
    outZcr = (count > 1) ? (static_cast<float>(zc) / static_cast<float>(count - 1)) : 0.0f;
}

}  // namespace

VoxWakeWordEngine& VoxWakeWordEngine::instance() {
    static VoxWakeWordEngine engine(true);
    return engine;
}

VoxWakeWordEngine::VoxWakeWordEngine(bool enforceGlobalVoxEngine)
    : enforceGlobalVoxEngine_(enforceGlobalVoxEngine) {}

VoxWakeWordEngine::~VoxWakeWordEngine() {
    std::lock_guard<std::mutex> lock(mutex_);
    (void)shutdownLocked();
}

bool VoxWakeWordEngine::isEngineReadyLockedCheck() const noexcept {
    if (!enforceGlobalVoxEngine_) {
        return true;
    }
    return vox::native::VoxEngine::instance().isReadyLockFree();
}

VoxWakeError VoxWakeWordEngine::initialize(const VoxWakeWordConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck()) {
        return VoxWakeError::NotInitialized;
    }
    if (initialized_) {
        return VoxWakeError::AlreadyInitialized;
    }
    if (!config.isValid()) {
        return VoxWakeError::InvalidConfig;
    }

    if (features_.initialize() != VoxWakeError::None) {
        (void)features_.shutdown();
        return VoxWakeError::InternalError;
    }

    config_ = config;
    paused_ = false;
    preRollCapacitySamples_ =
        (static_cast<std::size_t>(config_.preRollMs) * static_cast<std::size_t>(kWakeSampleRateHz)) / 1000U;
    preRollBuffer_.assign(preRollCapacitySamples_, 0);
    preRollDrainScratch_.assign(320U, 0);
    normalizedCandidateScratch_.assign(kWakeMaxPhraseFrames * kWakeFeatureDim, 0.0f);
    dtwPrevCol_.assign(kWakeMaxPhraseFrames + 1U, kInfinityCost);
    dtwCurrCol_.assign(kWakeMaxPhraseFrames + 1U, kInfinityCost);
    dtwPrevLen_.assign(kWakeMaxPhraseFrames + 1U, 0U);
    dtwCurrLen_.assign(kWakeMaxPhraseFrames + 1U, 0U);

    templateBank_.clear();  // Production starts strictly NOT_CALIBRATED.
    resetRuntimeStateLocked(true);
    framesProcessed_ = 0;
    softOnsetActivations_ = 0;
    stage1Passes_ = 0;
    stage1Rejections_ = 0;
    triggerCount_ = 0;
    suppressedDuplicates_ = 0;
    initialized_ = true;

    vox::native::VoxNativeLogger::log(
        vox::native::LogLevel::Info,
        "VoxWakeWordEngine initialized (NOT_CALIBRATED baseline; zero hot-path allocations)."
    );
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordEngine::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    return shutdownLocked();
}

void VoxWakeWordEngine::shutdownFromEngine() {
    std::lock_guard<std::mutex> lock(mutex_);
    (void)shutdownLocked();
}

VoxWakeError VoxWakeWordEngine::shutdownLocked() noexcept {
    if (!initialized_) {
        return VoxWakeError::NotInitialized;
    }
    resetRuntimeStateLocked(true);
    (void)features_.shutdown();
    templateBank_.clear();

    auto wipeShort = [](std::vector<int16_t>& v) noexcept {
        std::fill(v.begin(), v.end(), static_cast<int16_t>(0));
        std::vector<int16_t>().swap(v);
    };
    auto wipeFloat = [](std::vector<float>& v) noexcept {
        std::fill(v.begin(), v.end(), 0.0f);
        std::vector<float>().swap(v);
    };
    auto wipeU16 = [](std::vector<uint16_t>& v) noexcept {
        std::fill(v.begin(), v.end(), static_cast<uint16_t>(0));
        std::vector<uint16_t>().swap(v);
    };

    wipeShort(preRollBuffer_);
    wipeShort(preRollDrainScratch_);
    wipeFloat(normalizedCandidateScratch_);
    wipeFloat(dtwPrevCol_);
    wipeFloat(dtwCurrCol_);
    wipeU16(dtwPrevLen_);
    wipeU16(dtwCurrLen_);

    preRollCapacitySamples_ = 0;
    paused_ = false;
    initialized_ = false;
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordEngine::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    resetRuntimeStateLocked(true);
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordEngine::configure(const VoxWakeWordConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    if (!config.isValid()) {
        return VoxWakeError::InvalidConfig;
    }

    const bool preRollChanged = (config.preRollMs != config_.preRollMs);
    config_ = config;
    if (preRollChanged) {
        preRollCapacitySamples_ =
            (static_cast<std::size_t>(config_.preRollMs) * static_cast<std::size_t>(kWakeSampleRateHz)) / 1000U;
        preRollBuffer_.assign(preRollCapacitySamples_, 0);
        preRollHead_ = 0;
        preRollCount_ = 0;
    }

    consecutiveConfirmHops_ = 0;
    if (!config_.enabled) {
        resetRuntimeStateLocked(true);
        activityMode_ = VoxWakeActivityMode::Disabled;
    } else if (paused_) {
        activityMode_ = VoxWakeActivityMode::Paused;
    } else if (!templateBank_.isEvaluationAllowed()) {
        activityMode_ = VoxWakeActivityMode::NotCalibrated;
    } else if (activityMode_ == VoxWakeActivityMode::Disabled ||
               activityMode_ == VoxWakeActivityMode::NotCalibrated) {
        activityMode_ = VoxWakeActivityMode::IdleSleep;
    }
    if (!templateBank_.isProductionReady()) {
        clearPreRollLocked();
    }
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordEngine::setPaused(bool paused) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    paused_ = paused;
    if (paused_) {
        resetRuntimeStateLocked(true);
        activityMode_ = VoxWakeActivityMode::Paused;
    } else {
        resetRuntimeStateLocked(true);
        if (!config_.enabled) {
            activityMode_ = VoxWakeActivityMode::Disabled;
        } else if (!templateBank_.isEvaluationAllowed()) {
            activityMode_ = VoxWakeActivityMode::NotCalibrated;
        } else {
            activityMode_ = VoxWakeActivityMode::IdleSleep;
        }
    }
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordEngine::clearTemplates() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return VoxWakeError::NotInitialized;
    }
    templateBank_.clear();
    resetRuntimeStateLocked(true);
    activityMode_ = config_.enabled
        ? (paused_ ? VoxWakeActivityMode::Paused : VoxWakeActivityMode::NotCalibrated)
        : VoxWakeActivityMode::Disabled;
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordEngine::installTestTemplateForTesting(const VoxWakeTemplate& tmpl) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    const VoxWakeError err = templateBank_.installTestTemplateForTesting(tmpl);
    if (err == VoxWakeError::None) {
        clearPreRollLocked();
        if (config_.enabled && !paused_) {
            activityMode_ = VoxWakeActivityMode::IdleSleep;
        }
    }
    return err;
}

VoxWakeError VoxWakeWordEngine::installLocalCalibratedTemplateBank(
    const std::vector<VoxWakeTemplate>& templates,
    const VoxWakeLocalEvalMetrics& metrics
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    const VoxWakeError err = templateBank_.installLocalCalibratedTemplateBank(templates, metrics);
    if (err == VoxWakeError::None) {
        clearPreRollLocked();
        if (config_.enabled && !paused_) {
            activityMode_ = VoxWakeActivityMode::IdleSleep;
        }
    }
    return err;
}

void VoxWakeWordEngine::getTemplateCounts(std::size_t& outPositive, std::size_t& outNegative) const {
    std::lock_guard<std::mutex> lock(mutex_);
    outPositive = templateBank_.positiveCount();
    outNegative = templateBank_.negativeCount();
}

#ifdef VOX_STATIC_TEST_HARNESS
VoxWakeError VoxWakeWordEngine::installValidatedTemplateBankForTesting(
    const std::vector<VoxWakeTemplate>& templates
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    const VoxWakeError err = templateBank_.installValidatedTemplateBank(templates);
    if (err == VoxWakeError::None && config_.enabled && !paused_) {
        activityMode_ = VoxWakeActivityMode::IdleSleep;
    }
    return err;
}

std::size_t VoxWakeWordEngine::preRollCountForTesting() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return preRollCount_;
}

bool VoxWakeWordEngine::isPreRollZeroedForTesting() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int16_t sample : preRollBuffer_) {
        if (sample != 0) {
            return false;
        }
    }
    return preRollCount_ == 0U && preRollHead_ == 0U;
}
#endif

VoxWakeError VoxWakeWordEngine::processPcm16(
    const int16_t* pcm16,
    std::size_t sampleCount,
    VoxWakeFrameOutcome& outOutcome
) {
    return processFrame(pcm16, sampleCount, false, -1.0f, -100.0f, outOutcome);
}

VoxWakeError VoxWakeWordEngine::processFrame(
    const int16_t* pcm16,
    std::size_t sampleCount,
    bool externalVadActive,
    float externalRms,
    float externalSnrDb,
    VoxWakeFrameOutcome& outOutcome
) {
    outOutcome = VoxWakeFrameOutcome{};
    std::lock_guard<std::mutex> lock(mutex_);

    if (!isEngineReadyLockedCheck() || !initialized_) {
        return VoxWakeError::NotInitialized;
    }
    if (pcm16 == nullptr || sampleCount == 0 || sampleCount > kWakeMaxChunkSamples) {
        return VoxWakeError::InvalidBuffer;
    }

    outOutcome.calibrationStatus = templateBank_.calibrationStatus();
    outOutcome.algorithmicLatencyUs = computeAlgorithmicLatencyUsLocked();
    ++framesProcessed_;

    if (paused_) {
        activityMode_ = VoxWakeActivityMode::Paused;
        outOutcome.activityMode = activityMode_;
        return VoxWakeError::None;
    }
    if (!config_.enabled || config_.activePhrase == VoxWakePhraseId::None) {
        activityMode_ = VoxWakeActivityMode::Disabled;
        outOutcome.activityMode = activityMode_;
        return VoxWakeError::None;
    }

    // Strict production rule: do not emit wake triggers unless validated (or test-fixture mode).
    // Never buffer or retain pre-roll audio while uncalibrated.
    if (!templateBank_.isEvaluationAllowed()) {
        clearPreRollLocked();
        activityMode_ = VoxWakeActivityMode::NotCalibrated;
        outOutcome.activityMode = activityMode_;
        return VoxWakeError::None;
    }

    if (cooldownRemainingSamples_ > 0) {
        cooldownRemainingSamples_ =
            (cooldownRemainingSamples_ > sampleCount) ? (cooldownRemainingSamples_ - sampleCount) : 0U;
        pushPreRollLocked(pcm16, sampleCount);
        activityMode_ = (cooldownRemainingSamples_ > 0)
            ? VoxWakeActivityMode::Cooldown
            : VoxWakeActivityMode::IdleSleep;
        outOutcome.activityMode = activityMode_;
        if (externalVadActive) {
            ++suppressedDuplicates_;
        }
        return VoxWakeError::None;
    }

    const bool hasExternalTelemetry = (externalRms >= 0.0f && std::isfinite(externalRms) &&
                                       std::isfinite(externalSnrDb));
    bool softOnsetActive = false;
    const bool onsetOrSpeech = evaluateDualOnsetLocked(
        pcm16,
        sampleCount,
        hasExternalTelemetry,
        externalVadActive,
        externalRms,
        externalSnrDb,
        softOnsetActive
    );
    outOutcome.softOnsetActive = softOnsetActive;

    const std::size_t hangoverResetSamples =
        (static_cast<std::size_t>(config_.idleHangoverMs) * static_cast<std::size_t>(kWakeSampleRateHz)) / 1000U;

    if (onsetOrSpeech) {
        silenceHangoverRemainingSamples_ = hangoverResetSamples;
        if (activityMode_ != VoxWakeActivityMode::ActiveEvaluation) {
            std::size_t drainedFrames = 0;
            if (!drainPreRollIntoFeaturesLocked(drainedFrames)) {
                return VoxWakeError::InternalError;
            }
            outOutcome.featureFramesEvaluated += drainedFrames;
            activityMode_ = VoxWakeActivityMode::ActiveEvaluation;
        }
    } else if (activityMode_ == VoxWakeActivityMode::ActiveEvaluation) {
        if (silenceHangoverRemainingSamples_ > sampleCount) {
            silenceHangoverRemainingSamples_ -= sampleCount;
        } else {
            silenceHangoverRemainingSamples_ = 0;
            // Silence timeout: return cleanly to IdleSleep and wipe transient DTW state.
            (void)features_.reset();
            consecutiveConfirmHops_ = 0;
            pushPreRollLocked(pcm16, sampleCount);
            activityMode_ = VoxWakeActivityMode::IdleSleep;
            outOutcome.activityMode = activityMode_;
            return VoxWakeError::None;
        }
    } else {
        pushPreRollLocked(pcm16, sampleCount);
        activityMode_ = VoxWakeActivityMode::IdleSleep;
        outOutcome.activityMode = activityMode_;
        return VoxWakeError::None;
    }

    // ActiveEvaluation: feed live PCM16 frame through VoxAcousticFrontend + DCT + Delta.
    const uint64_t beforeEmitted = features_.totalFeatureFramesEmitted();
    std::size_t newFeatureFrames = 0;
    if (features_.processPcm16(pcm16, sampleCount, nullptr, 0, newFeatureFrames) != VoxWakeError::None) {
        return VoxWakeError::InternalError;
    }
    const uint64_t afterEmitted = features_.totalFeatureFramesEmitted();
    const std::size_t deltaFrames = static_cast<std::size_t>(afterEmitted - beforeEmitted);
    outOutcome.featureFramesEvaluated += deltaFrames;
    outOutcome.activityMode = activityMode_;

    const std::size_t availFrames = features_.availableFeatureFrames();
    if (deltaFrames == 0 || availFrames < kWakeMinPhraseFrames) {
        return VoxWakeError::None;
    }

    // Stage 1: Lightweight acoustic plausibility gate (accent & soft-volume safe).
    const std::size_t stage1Window = std::min<std::size_t>(availFrames, 80U);
    VoxWakeFeatureFrameSummary summary{};
    if (!features_.copyRecentWindowWithCms(
            stage1Window,
            normalizedCandidateScratch_.data(),
            normalizedCandidateScratch_.size(),
            &summary)) {
        return VoxWakeError::InternalError;
    }

    if (!passesStage1PlausibilityLocked(summary)) {
        ++stage1Rejections_;
        consecutiveConfirmHops_ = 0;
        return VoxWakeError::None;
    }
    ++stage1Passes_;

    // Stage 2: Bounded subsequence DTW over active phrase templates + hard negatives.
    float bestTargetScore = 0.0f;
    for (const auto& tmpl : templateBank_.positiveTemplates()) {
        if (tmpl.phraseId == config_.activePhrase) {
            const float score = evaluateCandidateDtwLocked(tmpl, availFrames);
            bestTargetScore = std::max(bestTargetScore, score);
        }
    }

    float bestNegativeScore = 0.0f;
    for (const auto& neg : templateBank_.negativeConfusableTemplates()) {
        const float negScore = evaluateCandidateDtwLocked(neg, availFrames);
        bestNegativeScore = std::max(bestNegativeScore, negScore);
    }

    const float threshold = config_.acceptanceThreshold();
    const bool meetsTarget = bestTargetScore >= threshold;
    const bool beatsHardNegatives =
        templateBank_.negativeConfusableTemplates().empty() ||
        ((bestTargetScore - bestNegativeScore) >= config_.hardNegativeMargin);

    if (meetsTarget && beatsHardNegatives) {
        ++consecutiveConfirmHops_;
        if (consecutiveConfirmHops_ >= config_.confirmConsecutiveHops) {
            ++triggerSequence_;
            ++triggerCount_;
            outOutcome.triggered = true;
            outOutcome.phraseId = config_.activePhrase;
            outOutcome.confidence = std::clamp(bestTargetScore, 0.0f, 1.0f);
            outOutcome.triggerSequence = triggerSequence_;

            latchedTrigger_.valid = true;
            latchedTrigger_.phraseId = config_.activePhrase;
            latchedTrigger_.confidence = outOutcome.confidence;
            latchedTrigger_.triggerSequence = triggerSequence_;

            cooldownRemainingSamples_ =
                (static_cast<std::size_t>(config_.cooldownMs) * static_cast<std::size_t>(kWakeSampleRateHz)) /
                1000U;
            consecutiveConfirmHops_ = 0;
            silenceHangoverRemainingSamples_ = 0;
            (void)features_.reset();
            preRollHead_ = 0;
            preRollCount_ = 0;
            activityMode_ = (cooldownRemainingSamples_ > 0)
                ? VoxWakeActivityMode::Cooldown
                : VoxWakeActivityMode::IdleSleep;
            outOutcome.activityMode = activityMode_;
        }
    } else {
        consecutiveConfirmHops_ = 0;
    }

    return VoxWakeError::None;
}

bool VoxWakeWordEngine::isInitialized() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return isEngineReadyLockedCheck() && initialized_;
}

bool VoxWakeWordEngine::isPaused() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return paused_;
}

VoxWakeCalibrationStatus VoxWakeWordEngine::getCalibrationStatus() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return templateBank_.calibrationStatus();
}

VoxWakeTriggerEvent VoxWakeWordEngine::consumeLastTrigger() {
    std::lock_guard<std::mutex> lock(mutex_);
    VoxWakeTriggerEvent ev = latchedTrigger_;
    latchedTrigger_ = VoxWakeTriggerEvent{};
    return ev;
}

VoxWakeDiagnostics VoxWakeWordEngine::getDiagnostics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    VoxWakeDiagnostics diag;
    diag.initialized = isEngineReadyLockedCheck() && initialized_;
    diag.enabled = config_.enabled;
    diag.paused = paused_;
    diag.activePhrase = config_.activePhrase;
    diag.calibrationStatus = templateBank_.calibrationStatus();
    diag.activityMode = activityMode_;
    diag.sensitivity = config_.sensitivity;
    diag.cooldownMs = config_.cooldownMs;
    diag.preRollMs = config_.preRollMs;
    diag.algorithmicLatencyUs = computeAlgorithmicLatencyUsLocked();
    diag.framesProcessed = framesProcessed_;
    diag.featureFramesProduced = features_.totalFeatureFramesEmitted();
    diag.softOnsetActivations = softOnsetActivations_;
    diag.stage1Passes = stage1Passes_;
    diag.stage1Rejections = stage1Rejections_;
    diag.triggerCount = triggerCount_;
    diag.suppressedDuplicates = suppressedDuplicates_;
    diag.preallocatedBytes =
        features_.preallocatedBytes() +
        preRollBuffer_.capacity() * sizeof(int16_t) +
        preRollDrainScratch_.capacity() * sizeof(int16_t) +
        normalizedCandidateScratch_.capacity() * sizeof(float) +
        dtwPrevCol_.capacity() * sizeof(float) +
        dtwCurrCol_.capacity() * sizeof(float) +
        dtwPrevLen_.capacity() * sizeof(uint16_t) +
        dtwCurrLen_.capacity() * sizeof(uint16_t);
    return diag;
}

void VoxWakeWordEngine::resetRuntimeStateLocked(bool wipePreRoll) noexcept {
    (void)features_.reset();
    silenceHangoverRemainingSamples_ = 0;
    cooldownRemainingSamples_ = 0;
    consecutiveConfirmHops_ = 0;
    latchedTrigger_ = VoxWakeTriggerEvent{};
    localNoiseFloorRms_ = config_.softOnsetMinRms;
    std::fill(normalizedCandidateScratch_.begin(), normalizedCandidateScratch_.end(), 0.0f);
    std::fill(dtwPrevCol_.begin(), dtwPrevCol_.end(), kInfinityCost);
    std::fill(dtwCurrCol_.begin(), dtwCurrCol_.end(), kInfinityCost);
    std::fill(dtwPrevLen_.begin(), dtwPrevLen_.end(), static_cast<uint16_t>(0));
    std::fill(dtwCurrLen_.begin(), dtwCurrLen_.end(), static_cast<uint16_t>(0));
    if (wipePreRoll) {
        std::fill(preRollBuffer_.begin(), preRollBuffer_.end(), static_cast<int16_t>(0));
        preRollHead_ = 0;
        preRollCount_ = 0;
    }
}

void VoxWakeWordEngine::clearPreRollLocked() noexcept {
    if (preRollCount_ != 0U || preRollHead_ != 0U) {
        std::fill(preRollBuffer_.begin(), preRollBuffer_.end(), static_cast<int16_t>(0));
        preRollHead_ = 0;
        preRollCount_ = 0;
    }
}

void VoxWakeWordEngine::pushPreRollLocked(const int16_t* samples, std::size_t count) noexcept {
    if (!templateBank_.isProductionReady()) {
        clearPreRollLocked();
        return;
    }
    if (preRollCapacitySamples_ == 0 || samples == nullptr || count == 0) {
        return;
    }
    std::size_t startIdx = 0;
    if (count > preRollCapacitySamples_) {
        startIdx = count - preRollCapacitySamples_;
        preRollHead_ = 0;
        preRollCount_ = 0;
    }
    for (std::size_t i = startIdx; i < count; ++i) {
        preRollBuffer_[preRollHead_] = samples[i];
        preRollHead_ = (preRollHead_ + 1U) % preRollCapacitySamples_;
        if (preRollCount_ < preRollCapacitySamples_) {
            ++preRollCount_;
        }
    }
}

bool VoxWakeWordEngine::drainPreRollIntoFeaturesLocked(std::size_t& outEmittedFrames) noexcept {
    outEmittedFrames = 0;
    if (!templateBank_.isProductionReady()) {
        clearPreRollLocked();
        return true;
    }
    if (preRollCount_ == 0 || preRollCapacitySamples_ == 0) {
        return true;
    }
    const std::size_t oldest =
        (preRollHead_ + preRollCapacitySamples_ - preRollCount_) % preRollCapacitySamples_;
    std::size_t consumed = 0;
    const std::size_t scratchCap = preRollDrainScratch_.size();

    while (consumed < preRollCount_) {
        const std::size_t chunk = std::min(scratchCap, preRollCount_ - consumed);
        for (std::size_t i = 0; i < chunk; ++i) {
            const std::size_t idx = (oldest + consumed + i) % preRollCapacitySamples_;
            preRollDrainScratch_[i] = preRollBuffer_[idx];
        }
        std::size_t emitted = 0;
        if (features_.processPcm16(
                preRollDrainScratch_.data(), chunk, nullptr, 0, emitted) != VoxWakeError::None) {
            return false;
        }
        outEmittedFrames += emitted;
        consumed += chunk;
    }

    std::fill(preRollBuffer_.begin(), preRollBuffer_.end(), static_cast<int16_t>(0));
    preRollHead_ = 0;
    preRollCount_ = 0;
    return true;
}

bool VoxWakeWordEngine::evaluateDualOnsetLocked(
    const int16_t* pcm16,
    std::size_t sampleCount,
    bool hasExternalTelemetry,
    bool externalVadActive,
    float externalRms,
    float externalSnrDb,
    bool& outSoftOnset
) noexcept {
    outSoftOnset = false;
    if (externalVadActive) {
        return true;
    }

    float rms = 0.0f;
    float zcr = 0.0f;
    computeFrameRmsAndZcr(pcm16, sampleCount, rms, zcr);
    const float effectiveRms = hasExternalTelemetry ? std::max(externalRms, rms) : rms;

    float snrDb = externalSnrDb;
    if (!hasExternalTelemetry) {
        const float safeFloor = std::max(localNoiseFloorRms_, 0.0005f);
        snrDb = 20.0f * std::log10(std::max(effectiveRms, 1.0e-9f) / safeFloor);
    }

    const bool energyOk = effectiveRms >= config_.softOnsetMinRms;
    const bool snrOk = snrDb >= config_.softOnsetMinSnrDb;
    const bool zcrPlausible = (zcr >= 0.005f && zcr <= 0.55f);

    if (energyOk && snrOk && zcrPlausible) {
        outSoftOnset = true;
        ++softOnsetActivations_;
        return true;
    }

    if (!hasExternalTelemetry) {
        const float rate = (effectiveRms < localNoiseFloorRms_) ? 0.12f : 0.02f;
        localNoiseFloorRms_ = std::max(0.0005f, (1.0f - rate) * localNoiseFloorRms_ + rate * effectiveRms);
    }
    return false;
}

bool VoxWakeWordEngine::passesStage1PlausibilityLocked(
    const VoxWakeFeatureFrameSummary& summary
) noexcept {
    if (!std::isfinite(summary.speechBandRatio) || !std::isfinite(summary.spectralFlatness)) {
        return false;
    }
    if (summary.speechBandRatio < config_.stage1MinSpeechBandRatio) {
        return false;
    }
    if (summary.spectralFlatness > config_.stage1MaxFlatness) {
        return false;
    }
    return true;
}

float VoxWakeWordEngine::evaluateCandidateDtwLocked(
    const VoxWakeTemplate& tmpl,
    std::size_t availFrames
) noexcept {
    if (!tmpl.isValid() || availFrames < kWakeMinPhraseFrames) {
        return 0.0f;
    }

    const std::size_t M = tmpl.frameCount;
    static constexpr float kRateScales[] = {0.82f, 0.91f, 1.0f, 1.10f, 1.22f};

    float bestScore = 0.0f;
    std::size_t prevLength = 0;

    for (float scale : kRateScales) {
        std::size_t candLen = static_cast<std::size_t>(std::llround(static_cast<double>(M) * scale));
        candLen = std::clamp(candLen, kWakeMinPhraseFrames, std::min(availFrames, kWakeMaxPhraseFrames));
        if (candLen == prevLength) {
            continue;
        }
        prevLength = candLen;

        if (!features_.copyRecentWindowWithCms(
                candLen,
                normalizedCandidateScratch_.data(),
                normalizedCandidateScratch_.size(),
                nullptr)) {
            continue;
        }
        const float score = computeBoundedDtwScoreLocked(
            normalizedCandidateScratch_.data(),
            candLen,
            tmpl.features.data(),
            M
        );
        bestScore = std::max(bestScore, score);
    }
    return bestScore;
}

float VoxWakeWordEngine::computeBoundedDtwScoreLocked(
    const float* cand,
    std::size_t candFrames,
    const float* ref,
    std::size_t refFrames
) noexcept {
    if (cand == nullptr || ref == nullptr || candFrames == 0 || refFrames == 0 ||
        candFrames > kWakeMaxPhraseFrames || refFrames > kWakeMaxPhraseFrames) {
        return 0.0f;
    }

    const std::size_t radius = std::max<std::size_t>(
        config_.sakoeChibaRadius,
        static_cast<std::size_t>(std::abs(static_cast<int64_t>(candFrames) - static_cast<int64_t>(refFrames))) + 2U
    );

    std::fill_n(dtwPrevCol_.data(), refFrames + 1U, kInfinityCost);
    std::fill_n(dtwCurrCol_.data(), refFrames + 1U, kInfinityCost);
    std::fill_n(dtwPrevLen_.data(), refFrames + 1U, static_cast<uint16_t>(0));
    std::fill_n(dtwCurrLen_.data(), refFrames + 1U, static_cast<uint16_t>(0));

    // Anchor start at (0, 0).
    dtwPrevCol_[0] = cosineFrameDistance(cand, ref, kWakeFeatureDim);
    dtwPrevLen_[0] = 1U;
    for (std::size_t j = 1; j < refFrames && j <= radius; ++j) {
        const float dist = cosineFrameDistance(cand, ref + (j * kWakeFeatureDim), kWakeFeatureDim);
        dtwPrevCol_[j] = dtwPrevCol_[j - 1] + dist + config_.warpPenalty;
        dtwPrevLen_[j] = static_cast<uint16_t>(dtwPrevLen_[j - 1] + 1U);
    }

    for (std::size_t i = 1; i < candFrames; ++i) {
        std::fill_n(dtwCurrCol_.data(), refFrames, kInfinityCost);
        std::fill_n(dtwCurrLen_.data(), refFrames, static_cast<uint16_t>(0));

        const std::size_t centerJ = (i * refFrames) / candFrames;
        const std::size_t jStart = (centerJ > radius) ? (centerJ - radius) : 0U;
        const std::size_t jEnd = std::min(refFrames - 1U, centerJ + radius);

        const float* candVec = cand + (i * kWakeFeatureDim);
        for (std::size_t j = jStart; j <= jEnd; ++j) {
            const float dist = cosineFrameDistance(candVec, ref + (j * kWakeFeatureDim), kWakeFeatureDim);

            float bestPrev = kInfinityCost;
            uint16_t bestLen = 0U;

            if (j > 0 && dtwPrevCol_[j - 1] < bestPrev) {
                bestPrev = dtwPrevCol_[j - 1];
                bestLen = dtwPrevLen_[j - 1];
            }
            if (dtwPrevCol_[j] + config_.warpPenalty < bestPrev) {
                bestPrev = dtwPrevCol_[j] + config_.warpPenalty;
                bestLen = dtwPrevLen_[j];
            }
            if (j > jStart && dtwCurrCol_[j - 1] + config_.warpPenalty < bestPrev) {
                bestPrev = dtwCurrCol_[j - 1] + config_.warpPenalty;
                bestLen = dtwCurrLen_[j - 1];
            }

            if (bestPrev < kInfinityCost * 0.5f) {
                dtwCurrCol_[j] = bestPrev + dist;
                dtwCurrLen_[j] = static_cast<uint16_t>(bestLen + 1U);
            }
        }

        std::swap(dtwPrevCol_, dtwCurrCol_);
        std::swap(dtwPrevLen_, dtwCurrLen_);
    }

    const float finalCost = dtwPrevCol_[refFrames - 1U];
    const uint16_t finalLen = dtwPrevLen_[refFrames - 1U];
    if (finalLen == 0U || !std::isfinite(finalCost) || finalCost >= kInfinityCost * 0.5f) {
        return 0.0f;
    }

    const float normCost = finalCost / static_cast<float>(finalLen);
    return std::exp(-1.5f * std::max(0.0f, normCost));
}

uint32_t VoxWakeWordEngine::computeAlgorithmicLatencyUsLocked() const noexcept {
    // Explicit documented latency:
    //   20 ms symmetric delta look-ahead + (confirmConsecutiveHops - 1) * 10 ms hop confirmation.
    const uint32_t confirmLagUs =
        (config_.confirmConsecutiveHops > 1U)
            ? static_cast<uint32_t>((config_.confirmConsecutiveHops - 1U) * 10000U)
            : 0U;
    return kWakeDeltaLookAheadUs + confirmLagUs;
}

}  // namespace vox::wakeword
