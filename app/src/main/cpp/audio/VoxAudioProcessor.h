#ifndef VOX_AUDIO_PROCESSOR_H
#define VOX_AUDIO_PROCESSOR_H

#include "VoxAudioBuffer.h"
#include "VoxAudioCapture.h"
#include "VoxAudioConfig.h"
#include "VoxNoiseReducer.h"
#include "VoxVoiceActivityDetector.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace vox::audio {

/**
 * Thread-safe orchestrator for the Phase 3 native audio pipeline:
 *  PCM16 input -> VoxAudioBuffer -> VoxNoiseReducer -> VoxVoiceActivityDetector
 *
 * Pre-allocates all working buffers during initialize() so frame submission
 * performs no heap allocations on the audio worker thread.
 */
class VoxAudioProcessor final {
public:
    static VoxAudioProcessor& instance();

    VoxAudioProcessor(const VoxAudioProcessor&) = delete;
    VoxAudioProcessor& operator=(const VoxAudioProcessor&) = delete;

    VoxAudioError initialize(const VoxAudioStreamConfig& config);
    VoxAudioError shutdown();
    void shutdownFromEngine();
    VoxAudioError reset();

    VoxAudioError configureNoiseReduction(bool enabled, float strength);
    VoxAudioError configureVad(float sensitivity, uint32_t minSpeechFrames, uint32_t hangoverFrames);
    VoxAudioError setCaptureState(VoxCaptureState state);
    VoxAudioError recordDroppedFrame();

    /**
     * Submits signed 16-bit mono PCM samples into the pipeline.
     * Optionally writes denoised PCM16 samples into [outDenoised] with capacity [outDenoisedCapacity].
     */
    VoxAudioError submitPcm16(
        const int16_t* samples,
        std::size_t sampleCount,
        int16_t* outDenoised,
        std::size_t outDenoisedCapacity,
        VoxAudioFrameResult& outResult
    );

    bool isInitialized() const;
    VoxVadState getVadState() const;
    VoxAudioStats getStats() const;

private:
    VoxAudioProcessor() = default;
    ~VoxAudioProcessor() = default;

    static float computeRms(const float* samples, std::size_t count) noexcept;
    static bool isEngineReady() noexcept;
    VoxAudioError shutdownLocked();

    mutable std::mutex mutex_;
    bool initialized_ = false;
    VoxAudioStreamConfig streamConfig_{};
    VoxNoiseReductionConfig nrConfig_{};
    VoxVadConfig vadConfig_{};

    VoxAudioBuffer ringBuffer_{};
    VoxAudioCapture capture_{};
    VoxNoiseReducer noiseReducer_{};
    VoxVoiceActivityDetector vad_{};

    uint64_t framesProcessed_ = 0;
    VoxAudioFrameResult lastFrame_{};

    // Pre-allocated scratch buffers (zero allocation inside submitPcm16).
    std::vector<float> convertScratch_;
    std::vector<float> frameInScratch_;
    std::vector<float> frameOutScratch_;
    std::vector<int16_t> denoisedPcm16Scratch_;
};

}  // namespace vox::audio

#endif  // VOX_AUDIO_PROCESSOR_H
