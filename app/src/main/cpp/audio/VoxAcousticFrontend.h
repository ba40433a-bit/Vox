#ifndef VOX_ACOUSTIC_FRONTEND_H
#define VOX_ACOUSTIC_FRONTEND_H

#include "VoxAudioConfig.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace vox::audio {

enum class VoxAcousticError : int32_t {
    None = 0,
    InvalidConfig = 1,
    AlreadyInitialized = 2,
    NotInitialized = 3,
    InvalidBuffer = 4,
    InsufficientCapacity = 5,
    NumericalError = 6,
    InternalError = 7
};

enum class VoxNormalizationMode : int32_t {
    /** Raw natural-log Mel filterbank energies: ln(E_m + logFloorEpsilon). */
    None = 0,
    /** Zero-mean (and optional unit-variance) normalization across Mel bins of each frame. */
    PerFrameCmvn = 1,
    /** Causal sliding-window per-bin CMVN over recent acoustic frames. */
    StreamingCmvn = 2
};

/**
 * Shared OL acoustic feature extraction configuration.
 *
 * Canonical default contract for future OL-WakeWord, OL-STT, and OL-Speaker
 * consumers:
 *  - Input: 16 kHz mono PCM16, scaled by 1/32768 to [-1.0, 1.0].
 *  - Frame: 400 samples (25 ms), hop: 160 samples (10 ms / 100 fps).
 *  - Window: Periodic Hann window over [frameSamples], zero-padded to [fftSize] (512).
 *  - Spectrum: |X[k]|^2 unnormalized power over k in [0 .. fftSize/2] via VoxNoiseReducer::computeFft.
 *  - Mel filterbank: 40 triangular HTK-scale filters over [0 Hz, Nyquist], unit-sum normalized.
 *  - Compression: ln(E_m + 1e-6f).
 *  - Normalization: Causal sliding-window per-bin CMVN (150 frames / 1.5 s) -> float32 [frames x numMelBins].
 */
struct VoxAcousticConfig {
    int32_t sampleRateHz = kDefaultSampleRateHz;
    int32_t channels = kDefaultChannels;
    std::size_t frameSamples = 400;   // 25.0 ms at 16 kHz
    std::size_t hopSamples = 160;     // 10.0 ms at 16 kHz
    std::size_t fftSize = kFftSize;   // 512 (power of 2 >= frameSamples)
    std::size_t numMelBins = 40;
    float lowFreqHz = 0.0f;
    float highFreqHz = 0.0f;          // 0.0f resolves to sampleRateHz * 0.5f (Nyquist)
    float preEmphasis = 0.0f;         // [0.0, 0.99]
    float logFloorEpsilon = 1.0e-6f;  // [1e-12, 1.0]
    VoxNormalizationMode normalizationMode = VoxNormalizationMode::StreamingCmvn;
    bool normalizeVariance = true;
    std::size_t cmvnWindowFrames = 150;
    float varianceFloor = 1.0e-4f;    // [1e-8, 1.0]
    bool normalizeMelFilterWeights = true;

    bool isValid() const noexcept;
    float effectiveHighFreqHz() const noexcept;
};

struct VoxAcousticFeatureDimensions {
    std::size_t numMelBins = 0;
    std::size_t frameSamples = 0;
    std::size_t hopSamples = 0;
    std::size_t fftSize = 0;
    std::size_t spectrumBins = 0;
    int32_t sampleRateHz = 0;
    int32_t channels = 0;
    VoxNormalizationMode normalizationMode = VoxNormalizationMode::StreamingCmvn;
};

struct VoxAcousticProcessResult {
    std::size_t framesProduced = 0;
    std::size_t floatsWritten = 0;
    std::size_t samplesConsumed = 0;
    std::size_t bufferedSamplesRemaining = 0;
    uint64_t totalFramesProduced = 0;
    uint64_t totalSamplesConsumed = 0;
    int64_t firstFrameTimestampUs = 0;
    int64_t lastFrameTimestampUs = 0;
    bool hasFiniteOutputs = true;
};

struct VoxAcousticDiagnostics {
    bool initialized = false;
    int32_t sampleRateHz = 0;
    std::size_t frameSamples = 0;
    std::size_t hopSamples = 0;
    std::size_t fftSize = 0;
    std::size_t numMelBins = 0;
    float lowFreqHz = 0.0f;
    float highFreqHz = 0.0f;
    VoxNormalizationMode normalizationMode = VoxNormalizationMode::StreamingCmvn;
    uint64_t totalSamplesConsumed = 0;
    uint64_t totalFramesProduced = 0;
    uint64_t droppedOrInvalidCalls = 0;
    uint64_t numericalErrors = 0;
    std::size_t bufferedSamples = 0;
    std::size_t activeFilterCount = 0;
    float minFilterWeightSum = 0.0f;
    float maxFilterWeightSum = 0.0f;
    std::size_t preallocatedBytes = 0;
};

/**
 * Isolated, thread-safe, instance-owned OL acoustic frontend producing
 * deterministic float32 log-Mel feature vectors from streaming PCM16 audio.
 *
 * Pre-allocates all framing, FFT, filterbank, and CMVN buffers in initialize()
 * so processPcm16() executes with zero heap allocations and no global mutable state.
 */
class VoxAcousticFrontend final {
public:
    VoxAcousticFrontend() = default;
    ~VoxAcousticFrontend();

    VoxAcousticFrontend(const VoxAcousticFrontend&) = delete;
    VoxAcousticFrontend& operator=(const VoxAcousticFrontend&) = delete;
    VoxAcousticFrontend(VoxAcousticFrontend&&) = delete;
    VoxAcousticFrontend& operator=(VoxAcousticFrontend&&) = delete;

    VoxAcousticError initialize(const VoxAcousticConfig& config);
    VoxAcousticError reset();
    VoxAcousticError shutdown();

    /**
     * Feeds [sampleCount] mono PCM16 samples and writes row-major float32 feature frames
     * of shape [framesProduced, numMelBins] into [output] (max [outputCapacity] floats).
     *
     * Transactional capacity guarantee: if [outputCapacity] is smaller than the floats
     * needed for the frames that [sampleCount] would emit, no input is consumed and
     * VoxAcousticError::InsufficientCapacity is returned.
     */
    VoxAcousticError processPcm16(
        const int16_t* input,
        std::size_t sampleCount,
        float* output,
        std::size_t outputCapacity,
        VoxAcousticProcessResult& outResult
    );

    bool isInitialized() const;
    VoxAcousticFeatureDimensions getFeatureDimensions() const;
    VoxAcousticDiagnostics getDiagnostics() const;
    std::size_t estimateMaxOutputFrames(std::size_t sampleCount) const;

    /**
     * Copies FFT-bin weights of filter [melIndex] into [outWeights] (length [spectrumBins])
     * for unit testing and boundary inspection.
     */
    bool copyMelFilterWeights(
        std::size_t melIndex,
        float* outWeights,
        std::size_t outCapacity
    ) const;

private:
    struct MelFilterSpan {
        std::size_t startBin = 0;
        std::size_t binCount = 0;
        std::size_t weightsOffset = 0;
        float weightSum = 0.0f;
    };

    bool buildWindowAndFilterbankLocked();
    bool extractSingleFrameLocked(float* outFrame) noexcept;
    void applyNormalizationLocked(float* frame) noexcept;
    void resetStreamingStateLocked() noexcept;
    void releaseBuffersLocked() noexcept;
    std::size_t computeMaxOutputFramesLocked(std::size_t sampleCount) const noexcept;

    mutable std::mutex mutex_;
    bool initialized_ = false;
    VoxAcousticConfig config_{};
    std::size_t spectrumBins_ = 0;
    float resolvedHighFreqHz_ = 0.0f;

    // Pre-allocated framing & DSP scratch buffers (zero heap allocation in processPcm16).
    std::vector<float> stagingBuffer_;
    std::size_t queuedSamples_ = 0;
    float prevRawSample_ = 0.0f;
    bool hasPrevRawSample_ = false;

    std::vector<float> window_;
    std::vector<std::complex<float>> fftScratch_;
    std::vector<float> powerScratch_;
    std::vector<float> logMelScratch_;

    // Sparse triangular Mel filterbank storage.
    std::vector<MelFilterSpan> filterSpans_;
    std::vector<float> filterWeights_;
    float minFilterWeightSum_ = 0.0f;
    float maxFilterWeightSum_ = 0.0f;

    // Causal sliding-window CMVN state.
    std::vector<float> cmvnRing_;
    std::vector<double> cmvnSum_;
    std::vector<double> cmvnSumSq_;
    std::size_t cmvnRingHead_ = 0;
    std::size_t cmvnRingCount_ = 0;

    // Diagnostics counters.
    uint64_t totalSamplesConsumed_ = 0;
    uint64_t totalFramesProduced_ = 0;
    uint64_t droppedOrInvalidCalls_ = 0;
    uint64_t numericalErrors_ = 0;
};

}  // namespace vox::audio

#endif  // VOX_ACOUSTIC_FRONTEND_H
