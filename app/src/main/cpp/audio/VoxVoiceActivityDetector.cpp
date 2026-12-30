#include "VoxVoiceActivityDetector.h"

#include <algorithm>
#include <cmath>

namespace vox::audio {

namespace {
constexpr float kEps = 1.0e-10f;
constexpr float kSpeechLowHz = 300.0f;
constexpr float kSpeechHighHz = 3400.0f;
}  // namespace

void VoxVoiceActivityDetector::configure(int32_t sampleRateHz, const VoxVadConfig& config) {
    sampleRateHz_ = sampleRateHz;
    config_.sensitivity = std::clamp(config.sensitivity, 0.0f, 1.0f);
    config_.minSpeechFrames = std::clamp<uint32_t>(config.minSpeechFrames, 1u, 15u);
    config_.hangoverFrames = std::clamp<uint32_t>(config.hangoverFrames, 1u, 50u);
    reset();
}

void VoxVoiceActivityDetector::setSensitivity(float sensitivity) noexcept {
    config_.sensitivity = std::clamp(sensitivity, 0.0f, 1.0f);
}

void VoxVoiceActivityDetector::reset() noexcept {
    state_ = VoxVadState::Silence;
    inSpeech_ = false;
    consecutiveSpeechFrames_ = 0;
    hangoverRemaining_ = 0;
    noiseFloorRms_ = 0.002f;
    smoothedScore_ = 0.0f;
    powerSpectrum_.fill(0.0f);
}

VoxVadState VoxVoiceActivityDetector::processFrame(
    const float* samples,
    std::size_t count,
    float& outRms,
    float& outSnrDb,
    bool& outSpeechStarted,
    bool& outSpeechEnded
) noexcept {
    outSpeechStarted = false;
    outSpeechEnded = false;

    if (samples == nullptr || count == 0) {
        outRms = 0.0f;
        outSnrDb = 0.0f;
        return state_;
    }

    // 1. Frame RMS & Zero-Crossing Rate (ZCR).
    double energySum = 0.0;
    std::size_t zeroCrossings = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float s = samples[i];
        energySum += static_cast<double>(s) * static_cast<double>(s);
        if (i > 0) {
            const float prev = samples[i - 1];
            if ((s >= 0.0f && prev < 0.0f) || (s < 0.0f && prev >= 0.0f)) {
                ++zeroCrossings;
            }
        }
    }
    const float rms = static_cast<float>(std::sqrt(energySum / static_cast<double>(count)));
    const float zcr = (count > 1)
        ? static_cast<float>(zeroCrossings) / static_cast<float>(count - 1)
        : 0.0f;
    outRms = rms;

    // 2. Spectral features inside 300 Hz - 3400 Hz speech band.
    VoxNoiseReducer::computePowerSpectrum(samples, count, powerSpectrum_);

    const float binHz = static_cast<float>(sampleRateHz_) / static_cast<float>(kFftSize);
    const std::size_t lowBin = std::min<std::size_t>(
        VoxNoiseReducer::kNumBins - 1,
        static_cast<std::size_t>(kSpeechLowHz / binHz)
    );
    const std::size_t highBin = std::min<std::size_t>(
        VoxNoiseReducer::kNumBins - 1,
        static_cast<std::size_t>(kSpeechHighHz / binHz)
    );

    float totalSpecEnergy = 0.0f;
    float speechBandEnergy = 0.0f;
    double logSum = 0.0;
    std::size_t bandCount = 0;

    for (std::size_t k = 1; k < VoxNoiseReducer::kNumBins; ++k) {
        const float p = powerSpectrum_[k];
        totalSpecEnergy += p;
        if (k >= lowBin && k <= highBin) {
            speechBandEnergy += p;
            logSum += std::log(static_cast<double>(p + kEps));
            ++bandCount;
        }
    }

    const float speechBandRatio = speechBandEnergy / std::max(totalSpecEnergy, kEps);

    float spectralFlatness = 1.0f;
    if (bandCount > 0 && speechBandEnergy > kEps) {
        const float geoMean = static_cast<float>(std::exp(logSum / static_cast<double>(bandCount)));
        const float arithMean = speechBandEnergy / static_cast<float>(bandCount);
        spectralFlatness = std::clamp(geoMean / std::max(arithMean, kEps), 0.0f, 1.0f);
    }

    // 3. Adaptive noise floor & SNR estimation.
    const float safeFloor = std::max(noiseFloorRms_, 0.0008f);
    const float snrDb = 20.0f * std::log10(std::max(rms, kEps) / safeFloor);
    outSnrDb = std::clamp(snrDb, -20.0f, 60.0f);

    // 4. Multi-feature speech likelihood score in [0.0, 1.0].
    const float snrScore = std::clamp((snrDb - 3.0f) / 15.0f, 0.0f, 1.0f);
    const float bandScore = std::clamp((speechBandRatio - 0.25f) / 0.45f, 0.0f, 1.0f);
    const float flatnessScore = std::clamp((0.68f - spectralFlatness) / 0.48f, 0.0f, 1.0f);
    const float zcrScore = (zcr >= 0.01f && zcr <= 0.40f) ? 1.0f : 0.2f;

    // Require minimum absolute energy so silence floors never trigger false speech.
    const float energyGate = (rms >= 0.004f) ? 1.0f : 0.0f;

    const float rawScore = energyGate * (
        0.42f * snrScore +
        0.26f * bandScore +
        0.20f * flatnessScore +
        0.12f * zcrScore
    );
    smoothedScore_ = 0.35f * smoothedScore_ + 0.65f * rawScore;

    // Higher sensitivity lowers the activation threshold.
    const float startThreshold = 0.66f - 0.26f * config_.sensitivity;
    const float sustainThreshold = startThreshold * 0.72f;
    const bool frameActive = smoothedScore_ >= (inSpeech_ ? sustainThreshold : startThreshold);

    // Update ambient noise floor cautiously when not clearly in speech.
    if (!frameActive && !inSpeech_) {
        const float rate = (rms < noiseFloorRms_) ? 0.15f : 0.025f;
        noiseFloorRms_ = std::max(0.0008f, (1.0f - rate) * noiseFloorRms_ + rate * rms);
    }

    // 5. Hysteresis + hangover state machine.
    if (!inSpeech_) {
        if (frameActive) {
            ++consecutiveSpeechFrames_;
            if (consecutiveSpeechFrames_ >= config_.minSpeechFrames) {
                inSpeech_ = true;
                hangoverRemaining_ = config_.hangoverFrames;
                state_ = VoxVadState::SpeechStart;
                outSpeechStarted = true;
            } else {
                state_ = VoxVadState::Silence;
            }
        } else {
            consecutiveSpeechFrames_ = 0;
            state_ = VoxVadState::Silence;
        }
    } else {
        if (frameActive) {
            hangoverRemaining_ = config_.hangoverFrames;
            state_ = VoxVadState::Speech;
        } else if (hangoverRemaining_ > 0) {
            --hangoverRemaining_;
            state_ = VoxVadState::Speech;
        } else {
            inSpeech_ = false;
            consecutiveSpeechFrames_ = 0;
            state_ = VoxVadState::SpeechEnd;
            outSpeechEnded = true;
        }
    }

    return state_;
}

}  // namespace vox::audio
