#include "OlSttPipeline.h"
#include "OlMathKernels.h"
#include "OlModelFormat.h"

#include <algorithm>
#include <limits>
#include <new>

namespace vox::stt {

namespace {

inline bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire);
}

template <typename T>
void wipeAndReleaseVector(std::vector<T>& vec) noexcept {
    const std::size_t n = vec.size();
    if (n > 0u) {
        volatile T* ptr = vec.data();
        for (std::size_t i = 0u; i < n; ++i) {
            ptr[i] = T{};
        }
    }
    std::vector<T>().swap(vec);
}

template <typename T>
void wipeVectorPrefix(std::vector<T>& vec, std::size_t count) noexcept {
    const std::size_t n = std::min(count, vec.size());
    if (n > 0u) {
        volatile T* ptr = vec.data();
        for (std::size_t i = 0u; i < n; ++i) {
            ptr[i] = T{};
        }
    }
}

OlModelError mapFrontendError(vox::audio::VoxAcousticError err) noexcept {
    switch (err) {
        case vox::audio::VoxAcousticError::None:
            return OlModelError::None;
        case vox::audio::VoxAcousticError::InvalidConfig:
            return OlModelError::DimensionMismatch;
        case vox::audio::VoxAcousticError::AlreadyInitialized:
            return OlModelError::AlreadyInitialized;
        case vox::audio::VoxAcousticError::NotInitialized:
            return OlModelError::NotInitialized;
        case vox::audio::VoxAcousticError::InvalidBuffer:
            return OlModelError::InvalidArgument;
        case vox::audio::VoxAcousticError::InsufficientCapacity:
            return OlModelError::BufferTooSmall;
        case vox::audio::VoxAcousticError::NumericalError:
            return OlModelError::NumericalError;
        case vox::audio::VoxAcousticError::InternalError:
            return OlModelError::InvalidModelState;
    }
    return OlModelError::InvalidModelState;
}

void setFailureResult(
    OlSttPipelineResult& outResult,
    OlModelError error,
    OlSttPipelineStage stage,
    const char* message,
    OlSttError loaderError = OlSttError::None,
    vox::audio::VoxAcousticError frontendError = vox::audio::VoxAcousticError::None
) noexcept {
    outResult.clear();
    outResult.error = error;
    outResult.stage = stage;
    outResult.loaderError = loaderError;
    outResult.frontendError = frontendError;
    outResult.trustedOrAuthentic = false;
    outResult.productionReady = false;
    if (message != nullptr) {
        try {
            outResult.errorMessage = message;
        } catch (const std::bad_alloc&) {
            outResult.errorMessage.clear();
        }
    }
}

}  // namespace

OlSttPipeline::~OlSttPipeline() {
    (void)shutdown();
}

OlSttPipelineStatus OlSttPipeline::getStatus() const noexcept {
    OlSttPipelineStatus status;
    status.containerStructurallyValid = containerStructurallyValid_;
    status.initialized = initialized_;
    status.authenticModel = false;
    status.productionReady = false;
    return status;
}

void OlSttPipeline::wipeActiveScratch(
    std::size_t featureFloats,
    std::size_t logitsFloats,
    std::size_t tokenCount,
    std::size_t textBytes
) noexcept {
    wipeVectorPrefix(featureScratch_, featureFloats);
    wipeVectorPrefix(logitsScratch_, logitsFloats);
    wipeVectorPrefix(tokenIdScratch_, tokenCount);
    wipeVectorPrefix(textScratch_, textBytes);
}

void OlSttPipeline::resetExecutionState(
    std::size_t featureFloats,
    std::size_t logitsFloats,
    std::size_t tokenCount,
    std::size_t textBytes
) noexcept {
    wipeActiveScratch(featureFloats, logitsFloats, tokenCount, textBytes);
    (void)frontend_.reset();
    (void)gruModel_.resetState();
}

OlModelError OlSttPipeline::initializeFromContainerBytes(
    const uint8_t* containerBytes,
    std::size_t containerSize,
    const OlSttPipelineLimits& limits,
    OlSttError* outLoaderError
) {
    if (outLoaderError != nullptr) {
        *outLoaderError = OlSttError::None;
    }
    if (initialized_) {
        lastErrorMessage_ = "Pipeline is already initialized.";
        return OlModelError::AlreadyInitialized;
    }
    if (containerBytes == nullptr || containerSize == 0u) {
        lastLoaderError_ = OlSttError::FileTooSmall;
        if (outLoaderError != nullptr) {
            *outLoaderError = lastLoaderError_;
        }
        lastErrorMessage_ = "Container byte buffer is null or empty.";
        return OlModelError::InvalidWeightsData;
    }

    const OlModelLoadResult loadResult =
        OlModelLoader::loadFromBytes(containerBytes, containerSize, limits.loadLimits);
    lastLoaderError_ = loadResult.error;
    if (outLoaderError != nullptr) {
        *outLoaderError = loadResult.error;
    }

    if (loadResult.status != OlSttStatus::StructurallyValid ||
        !loadResult.structurallyValid ||
        !loadResult.integrityChecksPassed ||
        !loadResult.configSupported) {
        lastErrorMessage_ = loadResult.errorMessage.empty()
                                ? "Model container failed structural validation."
                                : loadResult.errorMessage;
        return OlModelError::InvalidModelState;
    }
    if (!loadResult.hasWeights || loadResult.weightsDataByteSize == 0u) {
        lastErrorMessage_ = "Validated model container does not contain WEIGHTS_DATA.";
        return OlModelError::InvalidWeightsData;
    }

    uint64_t weightsEnd = 0u;
    if (!format::checkedAddU64(loadResult.weightsDataOffset,
                               loadResult.weightsDataByteSize,
                               weightsEnd) ||
        weightsEnd > static_cast<uint64_t>(containerSize) ||
        loadResult.weightsDataByteSize >
            static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        lastErrorMessage_ = "WEIGHTS_DATA slice exceeds container buffer bounds.";
        return OlModelError::InvalidTensorOffset;
    }

    const uint8_t* weightsPtr =
        containerBytes + static_cast<std::size_t>(loadResult.weightsDataOffset);
    const std::size_t weightsSize =
        static_cast<std::size_t>(loadResult.weightsDataByteSize);

    const OlModelError initErr =
        initializeFromLoadResult(loadResult, weightsPtr, weightsSize, limits);
    if (initErr != OlModelError::None) {
        return initErr;
    }

    return OlModelError::None;
}

OlModelError OlSttPipeline::initializeFromLoadResult(
    const OlModelLoadResult& loadResult,
    const uint8_t* weightsData,
    std::size_t weightsDataSize,
    const OlSttPipelineLimits& limits
) {
    if (initialized_) {
        lastErrorMessage_ = "Pipeline is already initialized.";
        return OlModelError::AlreadyInitialized;
    }

    lastLoaderError_ = loadResult.error;

    // 1. Require a structurally valid, integrity-checked Phase 5B load result.
    if (loadResult.status != OlSttStatus::StructurallyValid ||
        !loadResult.structurallyValid ||
        !loadResult.integrityChecksPassed ||
        !loadResult.configSupported) {
        lastErrorMessage_ = "Model load result is not structurally valid.";
        return OlModelError::InvalidModelState;
    }

    // 2. Verify frontend contract including StreamingCmvn normalization mode.
    const OlFrontendConfigData& fe = loadResult.frontendConfig;
    if (fe.sampleRateHz != static_cast<uint32_t>(kExpectedSampleRateHz) ||
        fe.channels != static_cast<uint32_t>(kExpectedChannels) ||
        fe.frameSamples != kDefaultFrontendFrameSamples ||
        fe.hopSamples != kDefaultFrontendHopSamples ||
        fe.fftSize != kDefaultFrontendFftSize ||
        fe.numMelBins != kGruBaselineInputDim ||
        fe.normalizationMode != kGruExpectedNormalizationMode ||
        fe.maxCaptureSamples == 0u ||
        fe.maxCaptureSamples > static_cast<uint32_t>(kMaxPipelineInputSamples)) {
        lastErrorMessage_ =
            "Model frontend configuration is incompatible with VoxAcousticFrontend / StreamingCmvn.";
        return OlModelError::DimensionMismatch;
    }

    // 3. Verify vocabulary and model config compatibility before initializing subsystems.
    const OlModelConfigData& cfg = loadResult.modelConfig;
    if (!loadResult.vocabulary.isLoaded() ||
        cfg.vocabSize == 0u ||
        cfg.vocabSize > kMaxPipelineVocabSize ||
        loadResult.vocabulary.tokenCount() != cfg.vocabSize ||
        loadResult.vocabulary.blankTokenId() != cfg.blankTokenId ||
        cfg.blankTokenId >= cfg.vocabSize) {
        lastErrorMessage_ = "Vocabulary metadata is incompatible with model configuration.";
        return OlModelError::DimensionMismatch;
    }

    // 4. Resolve bounded pipeline limits.
    const uint32_t effMaxFrames = std::min({
        limits.maxFrames,
        limits.gruLimits.maxBatchFrames,
        limits.decoderLimits.maxFrames,
        cfg.maxSequenceFrames,
        kMaxPipelineFrames,
        kMaxCtcDecodeFrames
    });
    const std::size_t effMaxSamples = std::min({
        limits.maxInputSamples,
        static_cast<std::size_t>(fe.maxCaptureSamples),
        kMaxPipelineInputSamples
    });
    const uint64_t effMaxScratchBytes =
        std::min(limits.maxScratchBytes, kMaxPipelineScratchBytes);

    if (effMaxFrames == 0u || effMaxSamples < static_cast<std::size_t>(fe.frameSamples)) {
        lastErrorMessage_ = "Effective pipeline frame or sample limit is too small.";
        return OlModelError::AllocationLimitExceeded;
    }

    // 5. Initialize GRU model (validates architecture, tensors, shapes, finiteness, and limits).
    OlGruLimits clampedGruLimits = limits.gruLimits;
    clampedGruLimits.maxBatchFrames = std::min(clampedGruLimits.maxBatchFrames, effMaxFrames);
    clampedGruLimits.maxVocabSize = std::min(clampedGruLimits.maxVocabSize, kMaxPipelineVocabSize);

    const OlModelError gruErr =
        gruModel_.initialize(loadResult, weightsData, weightsDataSize, clampedGruLimits);
    if (gruErr != OlModelError::None) {
        const std::string gruMsg = gruModel_.lastErrorMessage();
        (void)shutdown();
        lastErrorMessage_ = gruMsg.empty() ? "GRU model initialization failed." : gruMsg;
        return gruErr;
    }

    try {
        // 6. Copy validated vocabulary into pipeline-owned storage.
        vocab_ = loadResult.vocabulary;
        if (!vocab_.isLoaded() ||
            vocab_.tokenCount() != gruModel_.vocabSize() ||
            vocab_.blankTokenId() != gruModel_.blankTokenId()) {
            (void)shutdown();
            lastErrorMessage_ = "Owned vocabulary failed compatibility verification after copy.";
            return OlModelError::DimensionMismatch;
        }

        // 7. Initialize existing VoxAcousticFrontend with the validated canonical contract.
        vox::audio::VoxAcousticConfig feCfg;
        feCfg.sampleRateHz = static_cast<int32_t>(fe.sampleRateHz);
        feCfg.channels = static_cast<int32_t>(fe.channels);
        feCfg.frameSamples = static_cast<std::size_t>(fe.frameSamples);
        feCfg.hopSamples = static_cast<std::size_t>(fe.hopSamples);
        feCfg.fftSize = static_cast<std::size_t>(fe.fftSize);
        feCfg.numMelBins = static_cast<std::size_t>(fe.numMelBins);
        feCfg.normalizationMode = static_cast<vox::audio::VoxNormalizationMode>(fe.normalizationMode);

        const vox::audio::VoxAcousticError feErr = frontend_.initialize(feCfg);
        if (feErr != vox::audio::VoxAcousticError::None) {
            (void)shutdown();
            lastErrorMessage_ = "VoxAcousticFrontend initialization failed.";
            return mapFrontendError(feErr);
        }

        // 8. Pre-allocate bounded scratch buffers once (zero per-frame allocations in inference).
        const std::size_t framesSz = static_cast<std::size_t>(effMaxFrames);
        const std::size_t inDimSz = static_cast<std::size_t>(gruModel_.inputDim());
        const std::size_t vocabSz = static_cast<std::size_t>(gruModel_.vocabSize());
        const std::size_t maxTokensSz = std::min(
            framesSz,
            static_cast<std::size_t>(
                std::min(limits.decoderLimits.maxOutputTokens, kMaxCtcDecodedTokens)
            )
        );
        const std::size_t maxTextBytesSz =
            std::min(limits.decoderLimits.maxOutputTextBytes, kMaxCtcDecodedTextBytes);

        std::size_t featureFloats = 0u;
        std::size_t logitsFloats = 0u;
        std::size_t textBufBytes = 0u;
        std::size_t featureBytes = 0u;
        std::size_t logitsBytes = 0u;
        std::size_t tokenBytes = 0u;
        if (!math::checkedMulSize(framesSz, inDimSz, featureFloats) ||
            !math::checkedMulSize(framesSz, vocabSz, logitsFloats) ||
            !math::checkedAddSize(maxTextBytesSz, 1u, textBufBytes) ||
            !math::checkedMulSize(featureFloats, sizeof(float), featureBytes) ||
            !math::checkedMulSize(logitsFloats, sizeof(float), logitsBytes) ||
            !math::checkedMulSize(maxTokensSz, sizeof(uint32_t), tokenBytes)) {
            (void)shutdown();
            lastErrorMessage_ = "Pipeline scratch buffer calculation overflowed.";
            return OlModelError::AllocationLimitExceeded;
        }

        uint64_t totalScratch = 0u;
        if (!format::checkedAddU64(static_cast<uint64_t>(featureBytes),
                                   static_cast<uint64_t>(logitsBytes),
                                   totalScratch) ||
            !format::checkedAddU64(totalScratch,
                                   static_cast<uint64_t>(tokenBytes),
                                   totalScratch) ||
            !format::checkedAddU64(totalScratch,
                                   static_cast<uint64_t>(textBufBytes),
                                   totalScratch)) {
            (void)shutdown();
            lastErrorMessage_ = "Total pipeline scratch byte calculation overflowed.";
            return OlModelError::AllocationLimitExceeded;
        }
        if (totalScratch > effMaxScratchBytes) {
            (void)shutdown();
            lastErrorMessage_ = "Required pipeline scratch memory exceeds configured limit.";
            return OlModelError::AllocationLimitExceeded;
        }

        featureScratch_.assign(featureFloats, 0.0f);
        logitsScratch_.assign(logitsFloats, 0.0f);
        tokenIdScratch_.assign(maxTokensSz, 0u);
        textScratch_.assign(textBufBytes, '\0');

        effectiveDecoderLimits_.maxFrames = effMaxFrames;
        effectiveDecoderLimits_.maxVocabSize =
            std::min(limits.decoderLimits.maxVocabSize, kMaxCtcVocabSize);
        effectiveDecoderLimits_.maxOutputTokens = static_cast<uint32_t>(maxTokensSz);
        effectiveDecoderLimits_.maxOutputTextBytes = maxTextBytesSz;

        containerStructurallyValid_ = true;
        inputDim_ = gruModel_.inputDim();
        vocabSize_ = gruModel_.vocabSize();
        blankTokenId_ = gruModel_.blankTokenId();
        maxFrames_ = effMaxFrames;
        maxInputSamples_ = effMaxSamples;
        scratchBytes_ = totalScratch;
        lastErrorMessage_.clear();
        initialized_ = true;
        return OlModelError::None;
    } catch (const std::bad_alloc&) {
        (void)shutdown();
        lastErrorMessage_ = "Out of memory while initializing STT pipeline.";
        return OlModelError::OutOfMemory;
    }
}

OlModelError OlSttPipeline::recognizeUtterance(
    const int16_t* pcmSamples,
    std::size_t sampleCount,
    OlSttPipelineResult& outResult,
    const std::atomic<bool>* cancelFlag
) noexcept {
    outResult.clear();

    if (!initialized_) {
        setFailureResult(
            outResult,
            OlModelError::NotInitialized,
            OlSttPipelineStage::Validation,
            "STT pipeline is not initialized."
        );
        return OlModelError::NotInitialized;
    }
    if (isCancelled(cancelFlag)) {
        resetExecutionState(featureScratch_.size(), logitsScratch_.size(),
                            tokenIdScratch_.size(), textScratch_.size());
        setFailureResult(
            outResult,
            OlModelError::Cancelled,
            OlSttPipelineStage::Cancelled,
            "STT inference cancelled before execution."
        );
        return OlModelError::Cancelled;
    }
    if (sampleCount == 0u) {
        resetExecutionState(featureScratch_.size(), logitsScratch_.size(),
                            tokenIdScratch_.size(), textScratch_.size());
        setFailureResult(
            outResult,
            OlModelError::EmptyInput,
            OlSttPipelineStage::Validation,
            "PCM16 input is empty."
        );
        return OlModelError::EmptyInput;
    }
    if (pcmSamples == nullptr) {
        resetExecutionState(featureScratch_.size(), logitsScratch_.size(),
                            tokenIdScratch_.size(), textScratch_.size());
        setFailureResult(
            outResult,
            OlModelError::InvalidArgument,
            OlSttPipelineStage::Validation,
            "PCM16 input pointer is null."
        );
        return OlModelError::InvalidArgument;
    }
    if (sampleCount > maxInputSamples_) {
        resetExecutionState(featureScratch_.size(), logitsScratch_.size(),
                            tokenIdScratch_.size(), textScratch_.size());
        setFailureResult(
            outResult,
            OlModelError::AllocationLimitExceeded,
            OlSttPipelineStage::Validation,
            "PCM16 sample count exceeds configured pipeline limit."
        );
        return OlModelError::AllocationLimitExceeded;
    }

    // Enforce clean utterance isolation before processing begins.
    (void)frontend_.reset();
    (void)gruModel_.resetState();

    if (isCancelled(cancelFlag)) {
        resetExecutionState(0u, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::Cancelled,
            OlSttPipelineStage::Cancelled,
            "STT inference cancelled before feature extraction."
        );
        return OlModelError::Cancelled;
    }

    // Stage 1: Acoustic frontend (PCM16 -> row-major [frames, 40] log-Mel features).
    const std::size_t estimatedFrames = frontend_.estimateMaxOutputFrames(sampleCount);
    if (estimatedFrames > static_cast<std::size_t>(maxFrames_)) {
        resetExecutionState(0u, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::AllocationLimitExceeded,
            OlSttPipelineStage::Frontend,
            "Estimated feature frame count exceeds pipeline buffer limit."
        );
        return OlModelError::AllocationLimitExceeded;
    }

    vox::audio::VoxAcousticProcessResult feRes{};
    const vox::audio::VoxAcousticError feErr = frontend_.processPcm16(
        pcmSamples,
        sampleCount,
        featureScratch_.data(),
        featureScratch_.size(),
        feRes
    );
    if (feErr != vox::audio::VoxAcousticError::None) {
        const OlModelError mapped = mapFrontendError(feErr);
        resetExecutionState(feRes.floatsWritten, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            mapped,
            OlSttPipelineStage::Frontend,
            "Acoustic frontend failed while processing PCM16 input.",
            OlSttError::None,
            feErr
        );
        return mapped;
    }
    if (feRes.framesProduced == 0u) {
        resetExecutionState(feRes.floatsWritten, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::EmptyInput,
            OlSttPipelineStage::Frontend,
            "PCM16 input produced zero acoustic feature frames."
        );
        return OlModelError::EmptyInput;
    }
    if (feRes.framesProduced > static_cast<std::size_t>(maxFrames_)) {
        resetExecutionState(feRes.floatsWritten, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::AllocationLimitExceeded,
            OlSttPipelineStage::Frontend,
            "Produced feature frame count exceeds pipeline buffer limit."
        );
        return OlModelError::AllocationLimitExceeded;
    }
    if (!feRes.hasFiniteOutputs ||
        !math::allFinite(featureScratch_.data(), feRes.floatsWritten)) {
        resetExecutionState(feRes.floatsWritten, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::NonFiniteValue,
            OlSttPipelineStage::Frontend,
            "Acoustic frontend produced non-finite feature values."
        );
        return OlModelError::NonFiniteValue;
    }

    if (isCancelled(cancelFlag)) {
        resetExecutionState(feRes.floatsWritten, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::Cancelled,
            OlSttPipelineStage::Cancelled,
            "STT inference cancelled after feature extraction."
        );
        return OlModelError::Cancelled;
    }

    // Stage 2: GRU acoustic model (features -> row-major [frames, vocabSize] CTC logits).
    std::size_t requiredLogits = 0u;
    if (!math::checkedMulSize(feRes.framesProduced,
                              static_cast<std::size_t>(vocabSize_),
                              requiredLogits) ||
        requiredLogits > logitsScratch_.size()) {
        resetExecutionState(feRes.floatsWritten, 0u, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::AllocationLimitExceeded,
            OlSttPipelineStage::GruInference,
            "Required logits buffer size exceeds pipeline capacity."
        );
        return OlModelError::AllocationLimitExceeded;
    }

    std::size_t logitsFrames = 0u;
    const OlModelError gruErr = gruModel_.inferBatch(
        featureScratch_.data(),
        feRes.framesProduced,
        static_cast<std::size_t>(inputDim_),
        logitsScratch_.data(),
        logitsScratch_.size(),
        logitsFrames,
        cancelFlag
    );
    if (gruErr != OlModelError::None) {
        resetExecutionState(feRes.floatsWritten, requiredLogits, 0u, 0u);
        setFailureResult(
            outResult,
            gruErr,
            gruErr == OlModelError::Cancelled
                ? OlSttPipelineStage::Cancelled
                : OlSttPipelineStage::GruInference,
            gruErr == OlModelError::Cancelled
                ? "STT inference cancelled during GRU inference."
                : "GRU acoustic model inference failed."
        );
        return gruErr;
    }
    if (logitsFrames != feRes.framesProduced) {
        resetExecutionState(feRes.floatsWritten, requiredLogits, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::InvalidModelState,
            OlSttPipelineStage::GruInference,
            "GRU processed frame count did not match frontend frame count."
        );
        return OlModelError::InvalidModelState;
    }

    if (isCancelled(cancelFlag)) {
        resetExecutionState(feRes.floatsWritten, requiredLogits, 0u, 0u);
        setFailureResult(
            outResult,
            OlModelError::Cancelled,
            OlSttPipelineStage::Cancelled,
            "STT inference cancelled after GRU inference."
        );
        return OlModelError::Cancelled;
    }

    // Stage 3: Greedy CTC decoding (logits + validated vocab -> token IDs + UTF-8 text).
    std::size_t decodedTokenCount = 0u;
    std::size_t decodedTextLen = 0u;
    std::size_t decodedFrames = 0u;
    std::size_t rawNonBlank = 0u;
    std::size_t collapsedDup = 0u;
    const OlModelError decErr = OlCtcDecoder::decodeGreedy(
        logitsScratch_.data(),
        logitsFrames,
        static_cast<std::size_t>(vocabSize_),
        logitsScratch_.size(),
        vocab_,
        tokenIdScratch_.data(),
        tokenIdScratch_.size(),
        decodedTokenCount,
        textScratch_.data(),
        textScratch_.size(),
        decodedTextLen,
        decodedFrames,
        effectiveDecoderLimits_,
        cancelFlag,
        &rawNonBlank,
        &collapsedDup
    );
    if (decErr != OlModelError::None) {
        resetExecutionState(feRes.floatsWritten, requiredLogits,
                            tokenIdScratch_.size(), textScratch_.size());
        setFailureResult(
            outResult,
            decErr,
            decErr == OlModelError::Cancelled
                ? OlSttPipelineStage::Cancelled
                : OlSttPipelineStage::CtcDecode,
            decErr == OlModelError::Cancelled
                ? "STT inference cancelled during CTC decoding."
                : "Greedy CTC decoding failed."
        );
        return decErr;
    }

    if (isCancelled(cancelFlag)) {
        resetExecutionState(feRes.floatsWritten, requiredLogits,
                            decodedTokenCount, decodedTextLen + 1u);
        setFailureResult(
            outResult,
            OlModelError::Cancelled,
            OlSttPipelineStage::Cancelled,
            "STT inference cancelled before returning result."
        );
        return OlModelError::Cancelled;
    }

    // Stage 4: Copy final decoded result out and wipe transient buffers/state.
    try {
        outResult.tokenIds.assign(
            tokenIdScratch_.data(),
            tokenIdScratch_.data() + decodedTokenCount
        );
        outResult.text.assign(textScratch_.data(), decodedTextLen);
    } catch (const std::bad_alloc&) {
        resetExecutionState(feRes.floatsWritten, requiredLogits,
                            decodedTokenCount, decodedTextLen + 1u);
        setFailureResult(
            outResult,
            OlModelError::OutOfMemory,
            OlSttPipelineStage::CtcDecode,
            "Out of memory while copying decoded utterance result."
        );
        return OlModelError::OutOfMemory;
    }

    outResult.error = OlModelError::None;
    outResult.stage = OlSttPipelineStage::None;
    outResult.loaderError = OlSttError::None;
    outResult.frontendError = vox::audio::VoxAcousticError::None;
    outResult.errorMessage.clear();
    outResult.samplesConsumed = feRes.samplesConsumed;
    outResult.featureFramesProduced = feRes.framesProduced;
    outResult.logitsFramesProcessed = decodedFrames;
    outResult.rawNonBlankFrames = rawNonBlank;
    outResult.collapsedDuplicates = collapsedDup;
    outResult.trustedOrAuthentic = false;
    outResult.productionReady = false;

    resetExecutionState(feRes.floatsWritten, requiredLogits,
                        decodedTokenCount, decodedTextLen + 1u);
    return OlModelError::None;
}

OlModelError OlSttPipeline::reset() noexcept {
    if (!initialized_) {
        return OlModelError::NotInitialized;
    }
    resetExecutionState(featureScratch_.size(), logitsScratch_.size(),
                        tokenIdScratch_.size(), textScratch_.size());
    return OlModelError::None;
}

OlModelError OlSttPipeline::shutdown() noexcept {
    wipeAndReleaseVector(featureScratch_);
    wipeAndReleaseVector(logitsScratch_);
    wipeAndReleaseVector(tokenIdScratch_);
    wipeAndReleaseVector(textScratch_);

    (void)gruModel_.shutdown();
    (void)frontend_.shutdown();
    vocab_.clear();

    initialized_ = false;
    containerStructurallyValid_ = false;
    inputDim_ = 0u;
    vocabSize_ = 0u;
    blankTokenId_ = 0u;
    maxFrames_ = 0u;
    maxInputSamples_ = 0u;
    scratchBytes_ = 0u;
    effectiveDecoderLimits_ = OlCtcDecoderLimits{};
    return OlModelError::None;
}

}  // namespace vox::stt
