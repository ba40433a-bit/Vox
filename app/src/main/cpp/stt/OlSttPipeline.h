#ifndef VOX_OL_STT_PIPELINE_H
#define VOX_OL_STT_PIPELINE_H

#include "OlCtcDecoder.h"
#include "OlGruCtcModel.h"
#include "OlModelLoader.h"
#include "OlSttTypes.h"
#include "OlVocab.h"
#include "VoxAcousticFrontend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::stt {

// Bounded pipeline ceilings aligned with existing frontend, GRU, and decoder contracts.
constexpr std::size_t kMaxPipelineInputSamples = kMaxCaptureSamples;       // 96000 (6 s @ 16 kHz)
constexpr uint32_t kMaxPipelineFrames = kMaxGruBatchFrames;                // 600 frames
constexpr uint32_t kMaxPipelineVocabSize = kMaxGruVocabSize;               // 4096 tokens
constexpr uint64_t kDefaultPipelineScratchBytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB
constexpr uint64_t kMaxPipelineScratchBytes = 32ULL * 1024ULL * 1024ULL;      // 32 MiB

enum class OlSttPipelineStage : int32_t {
    None = 0,
    Validation = 1,
    Initialization = 2,
    Frontend = 3,
    GruInference = 4,
    CtcDecode = 5,
    Cancelled = 6
};

inline const char* pipelineStageToString(OlSttPipelineStage stage) noexcept {
    switch (stage) {
        case OlSttPipelineStage::None:
            return "NONE";
        case OlSttPipelineStage::Validation:
            return "VALIDATION";
        case OlSttPipelineStage::Initialization:
            return "INITIALIZATION";
        case OlSttPipelineStage::Frontend:
            return "FRONTEND";
        case OlSttPipelineStage::GruInference:
            return "GRU_INFERENCE";
        case OlSttPipelineStage::CtcDecode:
            return "CTC_DECODE";
        case OlSttPipelineStage::Cancelled:
            return "CANCELLED";
    }
    return "VALIDATION";
}

/**
 * Explicit model/pipeline readiness states.
 *
 * IMPORTANT: Structural validity and initialization never imply production
 * speech-recognition accuracy or readiness. No model-signing system is used.
 */
struct OlSttPipelineStatus {
    bool containerStructurallyValid = false;
    bool initialized = false;
    bool authenticModel = false;
    bool productionReady = false;
};

struct OlSttPipelineLimits {
    OlLoadLimits loadLimits{};
    OlGruLimits gruLimits{};
    OlCtcDecoderLimits decoderLimits{};
    std::size_t maxInputSamples = kMaxPipelineInputSamples;
    uint32_t maxFrames = kMaxPipelineFrames;
    uint64_t maxScratchBytes = kDefaultPipelineScratchBytes;
};

struct OlSttPipelineResult {
    OlModelError error = OlModelError::None;
    OlSttPipelineStage stage = OlSttPipelineStage::None;
    OlSttError loaderError = OlSttError::None;
    vox::audio::VoxAcousticError frontendError = vox::audio::VoxAcousticError::None;
    std::string errorMessage;

    std::vector<uint32_t> tokenIds;
    std::string text;
    std::size_t samplesConsumed = 0u;
    std::size_t featureFramesProduced = 0u;
    std::size_t logitsFramesProcessed = 0u;
    std::size_t rawNonBlankFrames = 0u;
    std::size_t collapsedDuplicates = 0u;

    // Always false in Phase 5E.
    bool trustedOrAuthentic = false;
    bool productionReady = false;

    void clear() noexcept {
        error = OlModelError::None;
        stage = OlSttPipelineStage::None;
        loaderError = OlSttError::None;
        frontendError = vox::audio::VoxAcousticError::None;
        errorMessage.clear();
        tokenIds.clear();
        text.clear();
        samplesConsumed = 0u;
        featureFramesProduced = 0u;
        logitsFramesProcessed = 0u;
        rawNonBlankFrames = 0u;
        collapsedDuplicates = 0u;
        trustedOrAuthentic = false;
        productionReady = false;
    }
};

/**
 * Unified OL-owned native STT inference pipeline coordinator (Phase 5E).
 *
 * Flow:
 *   PCM16 -> VoxAcousticFrontend -> OlGruCtcModel -> OlCtcDecoder -> UTF-8 text
 *
 * Ownership & lifetime:
 *   Owns the frontend, GRU model, validated vocabulary copy, and pre-allocated
 *   feature/logits/token/text scratch buffers. Does NOT retain caller-owned
 *   container, weight, PCM, or result pointers after any method returns.
 *
 * Thread safety:
 *   NOT safe for concurrent calls on the same instance. Callers must serialize
 *   initialize*(), recognizeUtterance(), reset(), and shutdown().
 *   A caller may safely set [cancelFlag] from another thread while
 *   recognizeUtterance() executes (read with std::memory_order_acquire).
 *
 * Scope boundary:
 *   No JNI/Kotlin integration, no trained acoustic weights, no production speech
 *   recognition claim, and no third-party dependencies.
 */
class OlSttPipeline final {
public:
    OlSttPipeline() = default;
    ~OlSttPipeline();

    OlSttPipeline(const OlSttPipeline&) = delete;
    OlSttPipeline& operator=(const OlSttPipeline&) = delete;
    OlSttPipeline(OlSttPipeline&&) = delete;
    OlSttPipeline& operator=(OlSttPipeline&&) = delete;

    /**
     * Validates an in-memory ".ol" v1 container via OlModelLoader and initializes
     * the pipeline. Does NOT retain [containerBytes] after returning.
     */
    OlModelError initializeFromContainerBytes(
        const uint8_t* containerBytes,
        std::size_t containerSize,
        const OlSttPipelineLimits& limits = OlSttPipelineLimits{},
        OlSttError* outLoaderError = nullptr
    );

    /**
     * Initializes the pipeline from a Phase 5B validated load result and its
     * corresponding WEIGHTS_DATA byte slice. Fails closed with clean shutdown
     * on any validation, compatibility, or allocation error.
     */
    OlModelError initializeFromLoadResult(
        const OlModelLoadResult& loadResult,
        const uint8_t* weightsData,
        std::size_t weightsDataSize,
        const OlSttPipelineLimits& limits = OlSttPipelineLimits{}
    );

    /**
     * Runs one complete bounded PCM16 utterance through:
     *   VoxAcousticFrontend -> OlGruCtcModel -> OlCtcDecoder.
     *
     * Resets frontend, GRU state, and active scratch buffers before and after
     * execution (and on any error/cancellation) so state never leaks across
     * independent utterances. Never returns partial recognition text as success.
     */
    OlModelError recognizeUtterance(
        const int16_t* pcmSamples,
        std::size_t sampleCount,
        OlSttPipelineResult& outResult,
        const std::atomic<bool>* cancelFlag = nullptr
    ) noexcept;

    /** Resets streaming frontend state, GRU recurrent state, and scratch buffers. */
    OlModelError reset() noexcept;

    /** Wipes and releases all owned model, vocabulary, frontend, and scratch memory. */
    OlModelError shutdown() noexcept;

    bool isInitialized() const noexcept { return initialized_; }
    OlSttPipelineStatus getStatus() const noexcept;
    bool trustedOrAuthentic() const noexcept { return false; }
    bool productionReady() const noexcept { return false; }

    uint32_t inputFeatureDim() const noexcept { return inputDim_; }
    uint32_t vocabSize() const noexcept { return vocabSize_; }
    uint32_t blankTokenId() const noexcept { return blankTokenId_; }
    uint32_t maxFrames() const noexcept { return maxFrames_; }
    std::size_t maxInputSamples() const noexcept { return maxInputSamples_; }
    uint64_t estimatedScratchBytes() const noexcept { return scratchBytes_; }
    const std::string& lastErrorMessage() const noexcept { return lastErrorMessage_; }
    OlSttError lastLoaderError() const noexcept { return lastLoaderError_; }

private:
    void wipeActiveScratch(
        std::size_t featureFloats,
        std::size_t logitsFloats,
        std::size_t tokenCount,
        std::size_t textBytes
    ) noexcept;
    void resetExecutionState(
        std::size_t featureFloats,
        std::size_t logitsFloats,
        std::size_t tokenCount,
        std::size_t textBytes
    ) noexcept;

    bool initialized_ = false;
    bool containerStructurallyValid_ = false;
    uint32_t inputDim_ = 0u;
    uint32_t vocabSize_ = 0u;
    uint32_t blankTokenId_ = 0u;
    uint32_t maxFrames_ = 0u;
    std::size_t maxInputSamples_ = 0u;
    uint64_t scratchBytes_ = 0u;
    OlCtcDecoderLimits effectiveDecoderLimits_{};
    OlSttError lastLoaderError_ = OlSttError::None;
    std::string lastErrorMessage_;

    vox::audio::VoxAcousticFrontend frontend_;
    OlGruCtcModel gruModel_;
    OlVocab vocab_;

    // Pre-allocated reusable per-utterance buffers (owned by pipeline).
    std::vector<float> featureScratch_;
    std::vector<float> logitsScratch_;
    std::vector<uint32_t> tokenIdScratch_;
    std::vector<char> textScratch_;
};

}  // namespace vox::stt

#endif  // VOX_OL_STT_PIPELINE_H
