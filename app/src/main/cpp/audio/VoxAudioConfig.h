#ifndef VOX_AUDIO_CONFIG_H
#define VOX_AUDIO_CONFIG_H

#include <cstddef>
#include <cstdint>

namespace vox::audio {

constexpr int32_t kDefaultSampleRateHz = 16000;
constexpr int32_t kDefaultChannels = 1;
constexpr std::size_t kDefaultFrameSamples = 320;   // 20 ms at 16 kHz
constexpr std::size_t kFftSize = 512;               // 31.25 Hz bin spacing at 16 kHz
constexpr std::size_t kFftHopSamples = 256;         // 50% overlap-add hop
constexpr std::size_t kMinFrameSamples = 80;
constexpr std::size_t kMaxFrameSamples = 1024;
constexpr std::size_t kRingBufferSeconds = 2;

enum class VoxVadState : int32_t {
    Silence = 0,
    SpeechStart = 1,
    Speech = 2,
    SpeechEnd = 3
};

enum class VoxAudioError : int32_t {
    None = 0,
    InvalidConfig = 1,
    AlreadyInitialized = 2,
    NotInitialized = 3,
    InvalidBuffer = 4,
    BufferOverflow = 5,
    BufferUnderflow = 6,
    InternalError = 7
};

enum class VoxCaptureState : int32_t {
    Idle = 0,
    Capturing = 1,
    Paused = 2,
    Stopped = 3
};

struct VoxAudioStreamConfig {
    int32_t sampleRateHz = kDefaultSampleRateHz;
    int32_t channels = kDefaultChannels;
    std::size_t frameSamples = kDefaultFrameSamples;

    bool isValid() const noexcept {
        const bool validRate =
            sampleRateHz == 8000 ||
            sampleRateHz == 16000 ||
            sampleRateHz == 32000 ||
            sampleRateHz == 48000;
        const bool validChannels = (channels == 1);
        const bool validFrame =
            frameSamples >= kMinFrameSamples && frameSamples <= kMaxFrameSamples;
        return validRate && validChannels && validFrame;
    }
};

struct VoxNoiseReductionConfig {
    bool enabled = true;
    float strength = 0.65f;       // [0.0, 1.0]
    float spectralFloor = 0.08f;  // [0.04, 0.25] prevents musical noise / gating
};

struct VoxVadConfig {
    float sensitivity = 0.65f;       // [0.0, 1.0]
    uint32_t minSpeechFrames = 2;    // onset debounce (~40 ms at 20 ms frames)
    uint32_t hangoverFrames = 12;    // pause hold-over (~240 ms at 20 ms frames)
};

struct VoxAudioFrameResult {
    int64_t timestampUs = 0;
    uint64_t frameIndex = 0;
    float inputRms = 0.0f;
    float outputRms = 0.0f;
    float noiseFloorRms = 0.0f;
    float estimatedSnrDb = 0.0f;
    VoxVadState vadState = VoxVadState::Silence;
    std::size_t denoisedSamplesWritten = 0;
    bool isSpeech = false;
    bool speechStarted = false;
    bool speechEnded = false;
    bool wakeTriggered = false;
    int32_t wakePhraseOrdinal = -1;
    float wakeConfidence = 0.0f;
    uint64_t wakeTriggerSequence = 0;
};

struct VoxAudioStats {
    bool initialized = false;
    int32_t sampleRateHz = kDefaultSampleRateHz;
    int32_t channels = kDefaultChannels;
    std::size_t frameSamples = kDefaultFrameSamples;
    bool noiseReductionEnabled = true;
    float noiseReductionStrength = 0.65f;
    float vadSensitivity = 0.65f;
    VoxCaptureState captureState = VoxCaptureState::Idle;
    uint64_t framesProcessed = 0;
    uint64_t droppedFrames = 0;
    uint64_t overflowCount = 0;
    uint64_t underflowCount = 0;
    VoxAudioFrameResult lastFrame{};
};

inline const char* vadStateToString(VoxVadState state) noexcept {
    switch (state) {
        case VoxVadState::Silence:
            return "SILENCE";
        case VoxVadState::SpeechStart:
            return "SPEECH_START";
        case VoxVadState::Speech:
            return "SPEECH";
        case VoxVadState::SpeechEnd:
            return "SPEECH_END";
    }
    return "UNKNOWN";
}

inline const char* captureStateToString(VoxCaptureState state) noexcept {
    switch (state) {
        case VoxCaptureState::Idle:
            return "IDLE";
        case VoxCaptureState::Capturing:
            return "CAPTURING";
        case VoxCaptureState::Paused:
            return "PAUSED";
        case VoxCaptureState::Stopped:
            return "STOPPED";
    }
    return "UNKNOWN";
}

}  // namespace vox::audio

#endif  // VOX_AUDIO_CONFIG_H
