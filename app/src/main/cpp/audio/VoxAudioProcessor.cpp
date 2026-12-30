#include "VoxAudioProcessor.h"
#include "VoxEngine.h"
#include "VoxNativeLogger.h"
#include "VoxWakeWordEngine.h"

#include <algorithm>
#include <cmath>

namespace vox::audio {

namespace {
constexpr float kPcm16ToFloat = 1.0f / 32768.0f;
constexpr float kFloatToPcm16 = 32767.0f;
}  // namespace

VoxAudioProcessor& VoxAudioProcessor::instance() {
    static VoxAudioProcessor processor;
    return processor;
}

bool VoxAudioProcessor::isEngineReady() noexcept {
    return vox::native::VoxEngine::instance().isReadyLockFree();
}

VoxAudioError VoxAudioProcessor::initialize(const VoxAudioStreamConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!isEngineReady()) {
        vox::native::VoxNativeLogger::log(
            vox::native::LogLevel::Warn,
            "VoxAudioProcessor cannot initialize before VoxEngine is ready."
        );
        return VoxAudioError::NotInitialized;
    }

    if (initialized_) {
        vox::native::VoxNativeLogger::log(
            vox::native::LogLevel::Warn,
            "VoxAudioProcessor already initialized."
        );
        return VoxAudioError::AlreadyInitialized;
    }

    if (!config.isValid()) {
        vox::native::VoxNativeLogger::log(
            vox::native::LogLevel::Error,
            "VoxAudioProcessor received invalid stream configuration."
        );
        return VoxAudioError::InvalidConfig;
    }

    streamConfig_ = config;
    const std::size_t capacity =
        static_cast<std::size_t>(config.sampleRateHz) * kRingBufferSeconds *
        static_cast<std::size_t>(config.channels);

    ringBuffer_.configure(capacity);
    noiseReducer_.configure(config.sampleRateHz, nrConfig_);
    vad_.configure(config.sampleRateHz, vadConfig_);
    capture_.reset();

    convertScratch_.assign(config.frameSamples, 0.0f);
    frameInScratch_.assign(config.frameSamples, 0.0f);
    frameOutScratch_.assign(config.frameSamples, 0.0f);
    denoisedPcm16Scratch_.assign(config.frameSamples, 0);

    framesProcessed_ = 0;
    lastFrame_ = VoxAudioFrameResult{};
    initialized_ = true;

    vox::native::VoxNativeLogger::log(
        vox::native::LogLevel::Info,
        "VoxAudioProcessor initialized (16-bit mono PCM, STFT NR + multi-feature VAD)."
    );
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    return shutdownLocked();
}

void VoxAudioProcessor::shutdownFromEngine() {
    std::lock_guard<std::mutex> lock(mutex_);
    (void)shutdownLocked();
}

VoxAudioError VoxAudioProcessor::shutdownLocked() {
    if (!initialized_) {
        return VoxAudioError::NotInitialized;
    }

    capture_.setState(VoxCaptureState::Stopped);
    ringBuffer_.release();
    noiseReducer_.reset();
    vad_.reset();

    std::fill(convertScratch_.begin(), convertScratch_.end(), 0.0f);
    std::vector<float>().swap(convertScratch_);
    std::fill(frameInScratch_.begin(), frameInScratch_.end(), 0.0f);
    std::vector<float>().swap(frameInScratch_);
    std::fill(frameOutScratch_.begin(), frameOutScratch_.end(), 0.0f);
    std::vector<float>().swap(frameOutScratch_);
    std::fill(denoisedPcm16Scratch_.begin(), denoisedPcm16Scratch_.end(), static_cast<int16_t>(0));
    std::vector<int16_t>().swap(denoisedPcm16Scratch_);

    framesProcessed_ = 0;
    lastFrame_ = VoxAudioFrameResult{};
    initialized_ = false;

    vox::native::VoxNativeLogger::log(
        vox::native::LogLevel::Info,
        "VoxAudioProcessor shut down cleanly."
    );
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReady() || !initialized_) {
        return VoxAudioError::NotInitialized;
    }
    ringBuffer_.reset();
    noiseReducer_.reset();
    vad_.reset();
    capture_.reset();
    std::fill(convertScratch_.begin(), convertScratch_.end(), 0.0f);
    std::fill(frameInScratch_.begin(), frameInScratch_.end(), 0.0f);
    std::fill(frameOutScratch_.begin(), frameOutScratch_.end(), 0.0f);
    std::fill(denoisedPcm16Scratch_.begin(), denoisedPcm16Scratch_.end(), static_cast<int16_t>(0));
    framesProcessed_ = 0;
    lastFrame_ = VoxAudioFrameResult{};
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::configureNoiseReduction(bool enabled, float strength) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReady() || !initialized_) {
        return VoxAudioError::NotInitialized;
    }
    nrConfig_.enabled = enabled;
    nrConfig_.strength = std::clamp(strength, 0.0f, 1.0f);
    noiseReducer_.setEnabled(nrConfig_.enabled);
    noiseReducer_.setStrength(nrConfig_.strength);
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::configureVad(
    float sensitivity,
    uint32_t minSpeechFrames,
    uint32_t hangoverFrames
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReady() || !initialized_) {
        return VoxAudioError::NotInitialized;
    }
    vadConfig_.sensitivity = std::clamp(sensitivity, 0.0f, 1.0f);
    vadConfig_.minSpeechFrames = std::clamp<uint32_t>(minSpeechFrames, 1u, 15u);
    vadConfig_.hangoverFrames = std::clamp<uint32_t>(hangoverFrames, 1u, 50u);
    vad_.configure(streamConfig_.sampleRateHz, vadConfig_);
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::setCaptureState(VoxCaptureState state) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReady() || !initialized_) {
        return VoxAudioError::NotInitialized;
    }
    capture_.setState(state);
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::recordDroppedFrame() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReady() || !initialized_) {
        return VoxAudioError::NotInitialized;
    }
    capture_.recordDroppedFrame();
    return VoxAudioError::None;
}

VoxAudioError VoxAudioProcessor::submitPcm16(
    const int16_t* samples,
    std::size_t sampleCount,
    int16_t* outDenoised,
    std::size_t outDenoisedCapacity,
    VoxAudioFrameResult& outResult
) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!isEngineReady() || !initialized_) {
        outResult = VoxAudioFrameResult{};
        return VoxAudioError::NotInitialized;
    }
    if (samples == nullptr || sampleCount == 0) {
        outResult = VoxAudioFrameResult{};
        return VoxAudioError::InvalidBuffer;
    }
    if (outDenoised != nullptr && outDenoisedCapacity < sampleCount) {
        outResult = VoxAudioFrameResult{};
        return VoxAudioError::InvalidBuffer;
    }

    const std::size_t frameSize = streamConfig_.frameSamples;
    std::size_t offset = 0;
    std::size_t droppedSamples = 0;

    // Convert incoming PCM16 in pre-allocated slices and enqueue into ring buffer.
    while (offset < sampleCount) {
        const std::size_t chunk = std::min(frameSize, sampleCount - offset);
        for (std::size_t i = 0; i < chunk; ++i) {
            convertScratch_[i] = static_cast<float>(samples[offset + i]) * kPcm16ToFloat;
        }
        std::size_t chunkDropped = 0;
        ringBuffer_.writeCountingDrops(convertScratch_.data(), chunk, chunkDropped);
        droppedSamples += chunkDropped;
        offset += chunk;
    }

    if (droppedSamples > 0) {
        const uint64_t droppedFrameCount =
            static_cast<uint64_t>((droppedSamples + frameSize - 1) / frameSize);
        capture_.recordDroppedFrames(droppedFrameCount);
    }

    std::size_t outWriteOffset = 0;
    bool batchWakeTriggered = false;
    int32_t batchWakePhraseOrdinal = -1;
    float batchWakeConfidence = 0.0f;
    uint64_t batchWakeTriggerSequence = 0;

    // Process every complete frame available in the ring buffer.
    while (ringBuffer_.available() >= frameSize) {
        const std::size_t readCount = ringBuffer_.read(frameInScratch_.data(), frameSize);
        if (readCount < frameSize) {
            break;
        }

        const float inputRms = computeRms(frameInScratch_.data(), frameSize);
        noiseReducer_.process(frameInScratch_.data(), frameOutScratch_.data(), frameSize);

        float outputRms = 0.0f;
        float snrDb = 0.0f;
        bool speechStarted = false;
        bool speechEnded = false;
        const VoxVadState vadState = vad_.processFrame(
            frameOutScratch_.data(),
            frameSize,
            outputRms,
            snrDb,
            speechStarted,
            speechEnded
        );

        const int64_t timestampUs = static_cast<int64_t>(
            (framesProcessed_ * frameSize * 1000000ULL) /
            static_cast<uint64_t>(streamConfig_.sampleRateHz)
        );

        VoxAudioFrameResult frameResult;
        frameResult.timestampUs = timestampUs;
        frameResult.frameIndex = framesProcessed_;
        frameResult.inputRms = inputRms;
        frameResult.outputRms = outputRms;
        frameResult.noiseFloorRms = noiseReducer_.isEnabled()
            ? noiseReducer_.lastNoiseFloorRms()
            : vad_.noiseFloorRms();
        frameResult.estimatedSnrDb = snrDb;
        frameResult.vadState = vadState;
        frameResult.isSpeech =
            (vadState == VoxVadState::SpeechStart || vadState == VoxVadState::Speech);
        frameResult.speechStarted = speechStarted;
        frameResult.speechEnded = speechEnded;

        const bool writeOut = (outDenoised != nullptr && (outWriteOffset + frameSize <= outDenoisedCapacity));
        for (std::size_t i = 0; i < frameSize; ++i) {
            const float clamped = std::clamp(frameOutScratch_[i], -1.0f, 1.0f);
            const int16_t pcmSample = static_cast<int16_t>(std::lrintf(clamped * kFloatToPcm16));
            denoisedPcm16Scratch_[i] = pcmSample;
            if (writeOut) {
                outDenoised[outWriteOffset + i] = pcmSample;
            }
        }
        if (outDenoised != nullptr) {
            if (writeOut) {
                outWriteOffset += frameSize;
            } else {
                capture_.recordDroppedFrame();
            }
        }

        // Feed denoised 16 kHz mono PCM16 directly to Wake Word engine (zero extra JNI copy).
        auto& wakeEngine = vox::wakeword::VoxWakeWordEngine::instance();
        if (streamConfig_.sampleRateHz == kDefaultSampleRateHz &&
            streamConfig_.channels == kDefaultChannels &&
            wakeEngine.isInitialized()) {
            vox::wakeword::VoxWakeFrameOutcome wakeOutcome{};
            const auto wakeErr = wakeEngine.processFrame(
                denoisedPcm16Scratch_.data(),
                frameSize,
                frameResult.isSpeech,
                outputRms,
                snrDb,
                wakeOutcome
            );
            if (wakeErr == vox::wakeword::VoxWakeError::None && wakeOutcome.triggered) {
                batchWakeTriggered = true;
                batchWakePhraseOrdinal = static_cast<int32_t>(wakeOutcome.phraseId);
                batchWakeConfidence = wakeOutcome.confidence;
                batchWakeTriggerSequence = wakeOutcome.triggerSequence;
                frameResult.wakeTriggered = true;
                frameResult.wakePhraseOrdinal = batchWakePhraseOrdinal;
                frameResult.wakeConfidence = batchWakeConfidence;
                frameResult.wakeTriggerSequence = batchWakeTriggerSequence;
            }
        }

        lastFrame_ = frameResult;
        capture_.recordFrame(timestampUs);
        ++framesProcessed_;
    }

    outResult = lastFrame_;
    if (batchWakeTriggered) {
        outResult.wakeTriggered = true;
        outResult.wakePhraseOrdinal = batchWakePhraseOrdinal;
        outResult.wakeConfidence = batchWakeConfidence;
        outResult.wakeTriggerSequence = batchWakeTriggerSequence;
    }
    outResult.denoisedSamplesWritten = outWriteOffset;
    return VoxAudioError::None;
}

bool VoxAudioProcessor::isInitialized() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return isEngineReady() && initialized_;
}

VoxVadState VoxAudioProcessor::getVadState() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isEngineReady() || !initialized_) {
        return VoxVadState::Silence;
    }
    return lastFrame_.vadState;
}

VoxAudioStats VoxAudioProcessor::getStats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    VoxAudioStats stats;
    stats.initialized = isEngineReady() && initialized_;
    stats.sampleRateHz = streamConfig_.sampleRateHz;
    stats.channels = streamConfig_.channels;
    stats.frameSamples = streamConfig_.frameSamples;
    stats.noiseReductionEnabled = nrConfig_.enabled;
    stats.noiseReductionStrength = nrConfig_.strength;
    stats.vadSensitivity = vadConfig_.sensitivity;
    stats.captureState = capture_.getState();
    stats.framesProcessed = framesProcessed_;
    stats.droppedFrames = capture_.droppedFrames();
    stats.overflowCount = ringBuffer_.overflowCount();
    stats.underflowCount = ringBuffer_.underflowCount();
    stats.lastFrame = lastFrame_;
    return stats;
}

float VoxAudioProcessor::computeRms(const float* samples, std::size_t count) noexcept {
    if (samples == nullptr || count == 0) {
        return 0.0f;
    }
    double sumSq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double s = static_cast<double>(samples[i]);
        sumSq += s * s;
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(count)));
}

}  // namespace vox::audio
