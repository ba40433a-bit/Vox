#ifndef VOX_VOICE_ACTIVITY_DETECTOR_H
#define VOX_VOICE_ACTIVITY_DETECTOR_H

#include "VoxAudioConfig.h"
#include "VoxNoiseReducer.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace vox::audio {

/**
 * Multi-feature statistical Voice Activity Detector (VAD).
 *
 * Combines:
 *  1) Adaptive frame-energy SNR above a tracked noise floor
 *  2) Speech-band energy ratio (300 Hz - 3400 Hz)
 *  3) Zero-crossing rate (ZCR) plausibility for human speech
 *  4) Spectral flatness measure (SFM) distinguishing harmonic speech from noise
 *
 * Uses onset confirmation (minSpeechFrames) and asymmetric hangover
 * (hangoverFrames) to suppress transient clicks and bridge short pauses.
 *
 * Note: VAD detects speech presence only — it does NOT perform speaker verification.
 */
class VoxVoiceActivityDetector final {
public:
    VoxVoiceActivityDetector() = default;

    void configure(int32_t sampleRateHz, const VoxVadConfig& config);
    void setSensitivity(float sensitivity) noexcept;
    void reset() noexcept;

    VoxVadState processFrame(
        const float* samples,
        std::size_t count,
        float& outRms,
        float& outSnrDb,
        bool& outSpeechStarted,
        bool& outSpeechEnded
    ) noexcept;

    VoxVadState currentState() const noexcept { return state_; }
    float sensitivity() const noexcept { return config_.sensitivity; }
    float noiseFloorRms() const noexcept { return noiseFloorRms_; }

private:
    int32_t sampleRateHz_ = kDefaultSampleRateHz;
    VoxVadConfig config_{};

    VoxVadState state_ = VoxVadState::Silence;
    bool inSpeech_ = false;
    uint32_t consecutiveSpeechFrames_ = 0;
    uint32_t hangoverRemaining_ = 0;
    float noiseFloorRms_ = 0.002f;
    float smoothedScore_ = 0.0f;

    std::array<float, VoxNoiseReducer::kNumBins> powerSpectrum_{};
};

}  // namespace vox::audio

#endif  // VOX_VOICE_ACTIVITY_DETECTOR_H
