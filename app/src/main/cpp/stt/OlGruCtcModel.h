#ifndef VOX_OL_GRU_CTC_MODEL_H
#define VOX_OL_GRU_CTC_MODEL_H

#include "OlModelLoader.h"
#include "OlSttTypes.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::stt {

// Baseline Phase 5C acoustic model contract aligned with VoxAcousticFrontend.
constexpr uint32_t kGruBaselineInputDim = kDefaultNumMelBins;  // 40-dim log-Mel
constexpr uint32_t kGruBaselineNumLayers = 2u;
constexpr uint32_t kGruBaselineHiddenDim = 128u;
// Matches vox::audio::VoxNormalizationMode::StreamingCmvn (verified via static_assert in .cpp).
constexpr uint32_t kGruExpectedNormalizationMode = 2u;

// Safe memory and geometry ceilings (32-bit and 64-bit Android safe).
constexpr uint32_t kMaxGruNumLayers = 4u;
constexpr uint32_t kMaxGruHiddenDim = 512u;
constexpr uint32_t kMaxGruVocabSize = 4096u;
constexpr uint32_t kMaxGruBatchFrames = 600u;  // 6 s max capture at 10 ms hop (~598 frames)
constexpr uint64_t kMaxGruWeightsBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB
constexpr uint64_t kMaxGruScratchBytes = 4ULL * 1024ULL * 1024ULL;   // 4 MiB
constexpr uint64_t kMaxGruTotalMemoryBytes = kMaxGruWeightsBytes + kMaxGruScratchBytes;

enum class OlModelError : int32_t {
    None = 0,
    NotInitialized = 1,
    AlreadyInitialized = 2,
    InvalidArgument = 3,
    InvalidModelState = 4,
    UnsupportedArchitecture = 5,
    UnsupportedWeightType = 6,
    DimensionMismatch = 7,
    MissingTensor = 8,
    DuplicateTensor = 9,
    UnexpectedTensor = 10,
    InvalidTensorShape = 11,
    InvalidTensorOffset = 12,
    NonFiniteValue = 13,
    AllocationLimitExceeded = 14,
    OutOfMemory = 15,
    BufferTooSmall = 16,
    EmptyInput = 17,
    Cancelled = 18,
    NumericalError = 19,
    InvalidWeightsData = 20
};

inline const char* modelErrorToString(OlModelError err) noexcept {
    switch (err) {
        case OlModelError::None:
            return "NONE";
        case OlModelError::NotInitialized:
            return "NOT_INITIALIZED";
        case OlModelError::AlreadyInitialized:
            return "ALREADY_INITIALIZED";
        case OlModelError::InvalidArgument:
            return "INVALID_ARGUMENT";
        case OlModelError::InvalidModelState:
            return "INVALID_MODEL_STATE";
        case OlModelError::UnsupportedArchitecture:
            return "UNSUPPORTED_ARCHITECTURE";
        case OlModelError::UnsupportedWeightType:
            return "UNSUPPORTED_WEIGHT_TYPE";
        case OlModelError::DimensionMismatch:
            return "DIMENSION_MISMATCH";
        case OlModelError::MissingTensor:
            return "MISSING_TENSOR";
        case OlModelError::DuplicateTensor:
            return "DUPLICATE_TENSOR";
        case OlModelError::UnexpectedTensor:
            return "UNEXPECTED_TENSOR";
        case OlModelError::InvalidTensorShape:
            return "INVALID_TENSOR_SHAPE";
        case OlModelError::InvalidTensorOffset:
            return "INVALID_TENSOR_OFFSET";
        case OlModelError::NonFiniteValue:
            return "NON_FINITE_VALUE";
        case OlModelError::AllocationLimitExceeded:
            return "ALLOCATION_LIMIT_EXCEEDED";
        case OlModelError::OutOfMemory:
            return "OUT_OF_MEMORY";
        case OlModelError::BufferTooSmall:
            return "BUFFER_TOO_SMALL";
        case OlModelError::EmptyInput:
            return "EMPTY_INPUT";
        case OlModelError::Cancelled:
            return "CANCELLED";
        case OlModelError::NumericalError:
            return "NUMERICAL_ERROR";
        case OlModelError::InvalidWeightsData:
            return "INVALID_WEIGHTS_DATA";
    }
    return "INVALID_ARGUMENT";
}

struct OlGruLimits {
    uint32_t maxLayers = kMaxGruNumLayers;
    uint32_t maxHiddenDim = kMaxGruHiddenDim;
    uint32_t maxVocabSize = kMaxGruVocabSize;
    uint32_t maxBatchFrames = kMaxGruBatchFrames;
    uint64_t maxWeightsBytes = kMaxGruWeightsBytes;
    uint64_t maxScratchBytes = kMaxGruScratchBytes;
    uint64_t maxTotalMemoryBytes = kMaxGruTotalMemoryBytes;
};

/**
 * OL-owned, deterministic FP32 unidirectional GRU acoustic model foundation.
 *
 * Acoustic input contract (matches existing VoxAcousticFrontend without modification):
 *   - Sample rate: 16,000 Hz, mono PCM16 before frontend processing.
 *   - Frame: 400 samples (25 ms), hop: 160 samples (10 ms / 100 fps), FFT: 512.
 *   - Feature vector: 40-dim float32 log-Mel (row-major [frames, 40]).
 *   - Normalization: requires normalizationMode == kGruExpectedNormalizationMode
 *     (VoxNormalizationMode::StreamingCmvn = 2).
 *   - NOTE: .ol v1 FRONTEND_CONFIG omits 13 VoxAcousticFrontend parameters (see
 *     OlModelFormat.h); matching normalizationMode does NOT guarantee full frontend
 *     parameter compatibility with a future trained model.
 *
 * Canonical tensor layout for OlArchitectureId::OlCtcRnnV1 (exact count = 4 * numLayers + 2):
 *   Gate ordering along row axis 0 is [z, r, n] (update, reset, candidate).
 *   All matrices are row-major [outDim, inDim], FP32 little-endian.
 *   For each layer l in [0 .. numLayers - 1] (inDim = 40 for l == 0, hiddenDim otherwise):
 *     - "gru.layer{l}.weight_ih"  rank 2  [3 * hiddenDim, inDim]
 *     - "gru.layer{l}.weight_hh"  rank 2  [3 * hiddenDim, hiddenDim]
 *     - "gru.layer{l}.bias_ih"    rank 1  [3 * hiddenDim]
 *     - "gru.layer{l}.bias_hh"    rank 1  [3 * hiddenDim]
 *   Output projection:
 *     - "ctc_proj.weight"         rank 2  [vocabSize, hiddenDim]
 *     - "ctc_proj.bias"           rank 1  [vocabSize]
 *
 * GRU cell equations (separate bias_ih and bias_hh, reset applied to recurrent candidate):
 *   gx  = W_ih * x_t + b_ih
 *   gh  = W_hh * h_{t-1} + b_hh
 *   z_t = sigmoid(gx[0:H]     + gh[0:H])
 *   r_t = sigmoid(gx[H:2H]    + gh[H:2H])
 *   n_t = tanh(   gx[2H:3H]   + r_t * gh[2H:3H])
 *   h_t = (1 - z_t) * n_t + z_t * h_{t-1}
 *
 * CTC projection:
 *   logits_t = W_ctc * h_t^{(L-1)} + b_ctc   (shape [vocabSize])
 *
 * IMPORTANT: This class produces raw frame-level logits only. It does NOT implement
 * CTC decoding, text normalization, speech recognition availability, or trust/authenticity
 * verification. TRAINED_VALIDATED never makes a model trusted or production-ready.
 */
class OlGruCtcModel final {
public:
    OlGruCtcModel() = default;
    ~OlGruCtcModel();

    OlGruCtcModel(const OlGruCtcModel&) = delete;
    OlGruCtcModel& operator=(const OlGruCtcModel&) = delete;
    OlGruCtcModel(OlGruCtcModel&&) = delete;
    OlGruCtcModel& operator=(OlGruCtcModel&&) = delete;

    /**
     * Validates and loads FP32 weights into owned pre-allocated storage from a Phase 5B
     * structurally validated load result and its corresponding WEIGHTS_DATA byte buffer.
     * Does NOT retain [weightsData] or [loadResult] pointers after returning.
     * On failure, guarantees clean shutdown with zero partial state.
     */
    OlModelError initialize(
        const OlModelLoadResult& loadResult,
        const uint8_t* weightsData,
        std::size_t weightsDataSize,
        const OlGruLimits& limits = OlGruLimits{}
    );

    /** Zeros all recurrent hidden states between independent utterances. */
    OlModelError resetState() noexcept;

    /** Wipes and releases all weight, hidden-state, and scratch buffers. */
    OlModelError shutdown() noexcept;

    /**
     * Runs one acoustic feature frame through all GRU layers and the CTC projection.
     * Zero heap allocations. Checks [cancelFlag] before validation, between layers, and
     * before CTC projection. On Cancelled, NonFiniteValue, or NumericalError, resets all
     * hidden states and scratch buffers and zeros [outLogits] (when non-null and sized for
     * vocabSize). Does NOT retain caller buffers.
     */
    OlModelError inferFrame(
        const float* features,
        std::size_t featureCount,
        float* outLogits,
        std::size_t outLogitsCapacity,
        const std::atomic<bool>* cancelFlag = nullptr
    ) noexcept;

    /**
     * Runs a bounded batch of [frameCount] row-major frames of shape [frameCount, featureDim]
     * and writes [frameCount, vocabSize] logits into [outLogits].
     * Zero heap allocations. Checks [cancelFlag] before the batch, before each frame,
     * between layers, and before CTC projection. On Cancelled, NonFiniteValue, or
     * NumericalError, resets all hidden states and scratch buffers, zeros all
     * [frameCount * vocabSize] floats in [outLogits] (once capacity is validated), and sets
     * [outFramesProcessed] to 0. Does NOT retain caller buffers.
     */
    OlModelError inferBatch(
        const float* features,
        std::size_t frameCount,
        std::size_t featureDim,
        float* outLogits,
        std::size_t outLogitsCapacity,
        std::size_t& outFramesProcessed,
        const std::atomic<bool>* cancelFlag = nullptr
    ) noexcept;

    bool isInitialized() const noexcept { return initialized_; }
    uint32_t inputDim() const noexcept { return inputDim_; }
    uint32_t hiddenDim() const noexcept { return hiddenDim_; }
    uint32_t numLayers() const noexcept { return numLayers_; }
    uint32_t vocabSize() const noexcept { return vocabSize_; }
    uint32_t blankTokenId() const noexcept { return blankTokenId_; }
    uint32_t maxSequenceFrames() const noexcept { return maxSequenceFrames_; }
    uint64_t estimatedMemoryBytes() const noexcept { return allocatedBytes_; }

    // Phase 5C non-negotiable invariant: structural loading never confers trust or readiness.
    bool trustedOrAuthentic() const noexcept { return false; }
    bool productionReady() const noexcept { return false; }

    const std::string& lastErrorMessage() const noexcept { return lastErrorMessage_; }

    /** Deterministic expected tensor name helpers matching the canonical layout. */
    static std::string layerWeightIhName(uint32_t layerIndex);
    static std::string layerWeightHhName(uint32_t layerIndex);
    static std::string layerBiasIhName(uint32_t layerIndex);
    static std::string layerBiasHhName(uint32_t layerIndex);
    static const char* outputWeightName() noexcept { return "ctc_proj.weight"; }
    static const char* outputBiasName() noexcept { return "ctc_proj.bias"; }

#if defined(VOX_STATIC_TEST_HARNESS)
    /**
     * Test-only hook invoked after each GRU layer commits (layerIndex in [0, numLayers - 1])
     * and in inferBatch strictly between frames (layerIndex == numLayers).
     */
    using PostStepHook = void (*)(std::size_t frameIndex, uint32_t layerIndex, void* userData);
    void setPostStepHookForTesting(PostStepHook hook, void* userData) noexcept;
#endif

private:
    struct GruLayerWeights {
        uint32_t inputDim = 0;
        std::vector<float> weightIh;  // [3 * hiddenDim, inputDim]
        std::vector<float> weightHh;  // [3 * hiddenDim, hiddenDim]
        std::vector<float> biasIh;    // [3 * hiddenDim]
        std::vector<float> biasHh;    // [3 * hiddenDim]
    };

    OlModelError inferFrameInternal(
        const float* features,
        float* outLogits,
        const std::atomic<bool>* cancelFlag,
        std::size_t frameIndex = 0u
    ) noexcept;

    static void wipeVector(std::vector<float>& vec) noexcept;

    bool initialized_ = false;
    uint32_t inputDim_ = 0;
    uint32_t hiddenDim_ = 0;
    uint32_t numLayers_ = 0;
    uint32_t vocabSize_ = 0;
    uint32_t blankTokenId_ = 0;
    uint32_t maxSequenceFrames_ = 0;
    uint32_t maxBatchFrames_ = 0;
    uint64_t allocatedBytes_ = 0;
    std::string lastErrorMessage_;

    // Owned validated FP32 weights.
    std::vector<GruLayerWeights> layers_;
    std::vector<float> ctcWeight_;  // [vocabSize, hiddenDim]
    std::vector<float> ctcBias_;    // [vocabSize]

    // Owned recurrent hidden states [numLayers][hiddenDim].
    std::vector<std::vector<float>> hiddenStates_;

    // Pre-allocated reusable per-frame scratch buffers (zero heap allocation in infer*).
    std::vector<float> layerInputScratch_;  // [hiddenDim]
    std::vector<float> gatesXScratch_;      // [3 * hiddenDim]
    std::vector<float> gatesHScratch_;      // [3 * hiddenDim]
    std::vector<float> gateZScratch_;       // [hiddenDim]
    std::vector<float> gateRScratch_;       // [hiddenDim]
    std::vector<float> gateNScratch_;       // [hiddenDim]
    std::vector<float> nextHiddenScratch_;  // [hiddenDim]

#if defined(VOX_STATIC_TEST_HARNESS)
    PostStepHook postStepHook_ = nullptr;
    void* postStepHookUserData_ = nullptr;
#endif
};

}  // namespace vox::stt

#endif  // VOX_OL_GRU_CTC_MODEL_H
