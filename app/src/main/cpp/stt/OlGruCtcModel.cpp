#include "OlGruCtcModel.h"
#include "OlMathKernels.h"
#include "OlModelFormat.h"
#include "VoxAcousticFrontend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace vox::stt {

static_assert(
    kGruExpectedNormalizationMode ==
        static_cast<uint32_t>(vox::audio::VoxNormalizationMode::StreamingCmvn),
    "kGruExpectedNormalizationMode must match VoxNormalizationMode::StreamingCmvn"
);

namespace {

inline void clearFloatBuffer(float* data, std::size_t count) noexcept {
    if (data != nullptr && count > 0u) {
        std::fill_n(data, count, 0.0f);
    }
}

struct EffectiveGruLimits {
    uint32_t maxLayers = kMaxGruNumLayers;
    uint32_t maxHiddenDim = kMaxGruHiddenDim;
    uint32_t maxVocabSize = kMaxGruVocabSize;
    uint32_t maxBatchFrames = kMaxGruBatchFrames;
    uint64_t maxWeightsBytes = kMaxGruWeightsBytes;
    uint64_t maxScratchBytes = kMaxGruScratchBytes;
    uint64_t maxTotalMemoryBytes = kMaxGruTotalMemoryBytes;
};

EffectiveGruLimits clampGruLimits(const OlGruLimits& raw) noexcept {
    EffectiveGruLimits eff;
    eff.maxLayers = std::min(raw.maxLayers, kMaxGruNumLayers);
    eff.maxHiddenDim = std::min(raw.maxHiddenDim, kMaxGruHiddenDim);
    eff.maxVocabSize = std::min(raw.maxVocabSize, kMaxGruVocabSize);
    eff.maxBatchFrames = std::min(raw.maxBatchFrames, kMaxGruBatchFrames);
    eff.maxWeightsBytes = std::min(raw.maxWeightsBytes, kMaxGruWeightsBytes);
    eff.maxScratchBytes = std::min(raw.maxScratchBytes, kMaxGruScratchBytes);
    eff.maxTotalMemoryBytes = std::min(raw.maxTotalMemoryBytes, kMaxGruTotalMemoryBytes);
    return eff;
}

bool checkedAddU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return format::checkedAddU64(a, b, out);
}

bool checkedMulU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return format::checkedMulU64(a, b, out);
}

struct TensorSpan {
    uint64_t begin = 0;
    uint64_t end = 0;
};

OlModelError validateAndCopyTensor(
    const std::unordered_map<std::string, const OlTensorDescriptor*>& byName,
    std::unordered_set<std::string>& consumedNames,
    std::vector<TensorSpan>& usedSpans,
    const std::string& name,
    uint32_t expectedRank,
    uint32_t dim0,
    uint32_t dim1,
    const uint8_t* weightsData,
    std::size_t weightsDataSize,
    std::vector<float>& outValues,
    std::string& outError
) {
    const auto it = byName.find(name);
    if (it == byName.end()) {
        outError = "Missing required model tensor: " + name;
        return OlModelError::MissingTensor;
    }

    const OlTensorDescriptor& desc = *(it->second);
    if (desc.weightType != OlWeightType::Float32) {
        outError = "Unsupported weight type (expected Float32) for tensor: " + name;
        return OlModelError::UnsupportedWeightType;
    }
    if (desc.rank != expectedRank ||
        desc.dims[0] != dim0 ||
        desc.dims[1] != (expectedRank == 2u ? dim1 : 0u) ||
        desc.dims[2] != 0u ||
        desc.dims[3] != 0u) {
        outError = "Tensor shape mismatch for tensor: " + name;
        return OlModelError::InvalidTensorShape;
    }

    uint64_t expectedElems = 0u;
    if (expectedRank == 1u) {
        expectedElems = dim0;
    } else if (!checkedMulU64(dim0, dim1, expectedElems)) {
        outError = "Tensor element count overflow for tensor: " + name;
        return OlModelError::AllocationLimitExceeded;
    }

    uint64_t expectedBytes = 0u;
    if (!checkedMulU64(expectedElems, sizeof(float), expectedBytes)) {
        outError = "Tensor byte size overflow for tensor: " + name;
        return OlModelError::AllocationLimitExceeded;
    }
    if (desc.dataByteSize != expectedBytes) {
        outError = "Tensor byte size does not match shape for tensor: " + name;
        return OlModelError::InvalidTensorShape;
    }
    if ((desc.dataOffset % sizeof(float)) != 0u) {
        outError = "Tensor offset is not 4-byte aligned for tensor: " + name;
        return OlModelError::InvalidTensorOffset;
    }

    uint64_t endOff = 0u;
    if (!checkedAddU64(desc.dataOffset, desc.dataByteSize, endOff)) {
        outError = "Tensor range overflow for tensor: " + name;
        return OlModelError::InvalidTensorOffset;
    }
    if (endOff > static_cast<uint64_t>(weightsDataSize)) {
        outError = "Tensor data exceeds WEIGHTS_DATA boundary for tensor: " + name;
        return OlModelError::InvalidTensorOffset;
    }
    if (expectedElems > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        outError = "Tensor size exceeds platform addressability for tensor: " + name;
        return OlModelError::AllocationLimitExceeded;
    }

    std::vector<float> temp(static_cast<std::size_t>(expectedElems), 0.0f);
    for (std::size_t i = 0; i < temp.size(); ++i) {
        const std::size_t bytePos = static_cast<std::size_t>(desc.dataOffset) + (i * sizeof(float));
        float val = 0.0f;
        if (!format::readF32Le(weightsData, weightsDataSize, bytePos, val)) {
            outError = "Failed reading FP32 element for tensor: " + name;
            return OlModelError::InvalidWeightsData;
        }
        if (!std::isfinite(val)) {
            outError = "Non-finite FP32 weight detected in tensor: " + name;
            return OlModelError::NonFiniteValue;
        }
        temp[i] = val;
    }

    usedSpans.push_back(TensorSpan{desc.dataOffset, endOff});
    consumedNames.insert(name);
    outValues = std::move(temp);
    return OlModelError::None;
}

}  // namespace

OlGruCtcModel::~OlGruCtcModel() {
    (void)shutdown();
}

std::string OlGruCtcModel::layerWeightIhName(uint32_t layerIndex) {
    return "gru.layer" + std::to_string(layerIndex) + ".weight_ih";
}

std::string OlGruCtcModel::layerWeightHhName(uint32_t layerIndex) {
    return "gru.layer" + std::to_string(layerIndex) + ".weight_hh";
}

std::string OlGruCtcModel::layerBiasIhName(uint32_t layerIndex) {
    return "gru.layer" + std::to_string(layerIndex) + ".bias_ih";
}

std::string OlGruCtcModel::layerBiasHhName(uint32_t layerIndex) {
    return "gru.layer" + std::to_string(layerIndex) + ".bias_hh";
}

void OlGruCtcModel::wipeVector(std::vector<float>& vec) noexcept {
    const std::size_t n = vec.size();
    if (n > 0u) {
        volatile float* ptr = vec.data();
        for (std::size_t i = 0; i < n; ++i) {
            ptr[i] = 0.0f;
        }
    }
    std::vector<float>().swap(vec);
}

#if defined(VOX_STATIC_TEST_HARNESS)
void OlGruCtcModel::setPostStepHookForTesting(PostStepHook hook, void* userData) noexcept {
    postStepHook_ = hook;
    postStepHookUserData_ = userData;
}
#endif

OlModelError OlGruCtcModel::initialize(
    const OlModelLoadResult& loadResult,
    const uint8_t* weightsData,
    std::size_t weightsDataSize,
    const OlGruLimits& rawLimits
) {
    if (initialized_) {
        lastErrorMessage_ = "Model is already initialized.";
        return OlModelError::AlreadyInitialized;
    }

    const EffectiveGruLimits limits = clampGruLimits(rawLimits);

    // 1. Validate Phase 5B container result contract.
    if (loadResult.status != OlSttStatus::StructurallyValid ||
        !loadResult.structurallyValid ||
        !loadResult.integrityChecksPassed ||
        !loadResult.configSupported) {
        lastErrorMessage_ = "Model load result is not structurally valid.";
        return OlModelError::InvalidModelState;
    }
    if (!loadResult.hasWeights || weightsData == nullptr || weightsDataSize == 0u) {
        lastErrorMessage_ = "Model is missing WEIGHTS_DATA payload.";
        return OlModelError::InvalidWeightsData;
    }
    if (static_cast<uint64_t>(weightsDataSize) != loadResult.weightsDataByteSize) {
        lastErrorMessage_ = "WEIGHTS_DATA buffer size does not match validated container metadata.";
        return OlModelError::InvalidWeightsData;
    }
    if ((weightsDataSize % sizeof(float)) != 0u) {
        lastErrorMessage_ = "WEIGHTS_DATA byte size must be a multiple of 4 for FP32 weights.";
        return OlModelError::InvalidWeightsData;
    }

    // 2. Validate frontend compatibility with existing VoxAcousticFrontend contract.
    const OlFrontendConfigData& fe = loadResult.frontendConfig;
    if (fe.sampleRateHz != static_cast<uint32_t>(kExpectedSampleRateHz) ||
        fe.channels != static_cast<uint32_t>(kExpectedChannels) ||
        fe.frameSamples != kDefaultFrontendFrameSamples ||
        fe.hopSamples != kDefaultFrontendHopSamples ||
        fe.fftSize != kDefaultFrontendFftSize ||
        fe.numMelBins != kGruBaselineInputDim ||
        fe.maxCaptureSamples == 0u ||
        fe.maxCaptureSamples > static_cast<uint32_t>(kMaxCaptureSamples)) {
        lastErrorMessage_ = "Frontend configuration is incompatible with VoxAcousticFrontend.";
        return OlModelError::DimensionMismatch;
    }
    if (fe.normalizationMode != kGruExpectedNormalizationMode) {
        lastErrorMessage_ =
            "Frontend normalizationMode must be StreamingCmvn (2) for OlGruCtcModel.";
        return OlModelError::DimensionMismatch;
    }

    // 3. Validate architecture and dimensions.
    const OlModelConfigData& cfg = loadResult.modelConfig;
    if (cfg.architectureId != OlArchitectureId::OlCtcRnnV1) {
        lastErrorMessage_ = "Unsupported architecture ID (expected OlCtcRnnV1).";
        return OlModelError::UnsupportedArchitecture;
    }
    if (cfg.weightType != OlWeightType::Float32) {
        lastErrorMessage_ = "Unsupported weight type (Phase 5C supports Float32 only).";
        return OlModelError::UnsupportedWeightType;
    }
    if (cfg.inputFeatureDim != kGruBaselineInputDim) {
        lastErrorMessage_ = "inputFeatureDim must match 40-dim VoxAcousticFrontend output.";
        return OlModelError::DimensionMismatch;
    }
    if (cfg.numLayers == 0u || cfg.numLayers > limits.maxLayers) {
        lastErrorMessage_ = "numLayers is zero or exceeds configured GRU layer limit.";
        return OlModelError::AllocationLimitExceeded;
    }
    if (cfg.hiddenDim == 0u || cfg.hiddenDim > limits.maxHiddenDim) {
        lastErrorMessage_ = "hiddenDim is zero or exceeds configured GRU hidden dimension limit.";
        return OlModelError::AllocationLimitExceeded;
    }
    if (cfg.vocabSize == 0u || cfg.vocabSize > limits.maxVocabSize) {
        lastErrorMessage_ = "vocabSize is zero or exceeds configured vocabulary limit.";
        return OlModelError::AllocationLimitExceeded;
    }
    if (!loadResult.vocabulary.isLoaded() ||
        loadResult.vocabulary.tokenCount() != cfg.vocabSize ||
        loadResult.vocabulary.blankTokenId() != cfg.blankTokenId ||
        cfg.blankTokenId >= cfg.vocabSize) {
        lastErrorMessage_ = "Vocabulary metadata does not match model configuration.";
        return OlModelError::DimensionMismatch;
    }
    if (cfg.maxSequenceFrames == 0u || cfg.maxSequenceFrames > kMaxSequenceFrames) {
        lastErrorMessage_ = "maxSequenceFrames is out of supported range.";
        return OlModelError::DimensionMismatch;
    }

    // 4. Pre-compute exact expected weight and scratch memory requirements before allocation.
    const uint64_t H = cfg.hiddenDim;
    const uint64_t threeH = 3ULL * H;
    uint64_t expectedWeightElems = 0u;
    for (uint32_t l = 0; l < cfg.numLayers; ++l) {
        const uint64_t inDim = (l == 0u) ? static_cast<uint64_t>(cfg.inputFeatureDim) : H;
        uint64_t wIh = 0u;
        uint64_t wHh = 0u;
        if (!checkedMulU64(threeH, inDim, wIh) ||
            !checkedMulU64(threeH, H, wHh) ||
            !checkedAddU64(expectedWeightElems, wIh, expectedWeightElems) ||
            !checkedAddU64(expectedWeightElems, wHh, expectedWeightElems) ||
            !checkedAddU64(expectedWeightElems, threeH, expectedWeightElems) ||
            !checkedAddU64(expectedWeightElems, threeH, expectedWeightElems)) {
            lastErrorMessage_ = "Weight element calculation overflowed.";
            return OlModelError::AllocationLimitExceeded;
        }
    }
    uint64_t ctcWElems = 0u;
    if (!checkedMulU64(cfg.vocabSize, H, ctcWElems) ||
        !checkedAddU64(expectedWeightElems, ctcWElems, expectedWeightElems) ||
        !checkedAddU64(expectedWeightElems, cfg.vocabSize, expectedWeightElems)) {
        lastErrorMessage_ = "CTC projection weight calculation overflowed.";
        return OlModelError::AllocationLimitExceeded;
    }

    uint64_t expectedWeightBytes = 0u;
    if (!checkedMulU64(expectedWeightElems, sizeof(float), expectedWeightBytes)) {
        lastErrorMessage_ = "Weight byte calculation overflowed.";
        return OlModelError::AllocationLimitExceeded;
    }
    if (expectedWeightBytes > limits.maxWeightsBytes) {
        lastErrorMessage_ = "Required weight memory exceeds configured limit.";
        return OlModelError::AllocationLimitExceeded;
    }

    // Hidden states: numLayers * H; Scratch: layerInput(H) + gatesX(3H) + gatesH(3H) + z,r,n,next(4H) = 11H.
    uint64_t hiddenElems = 0u;
    uint64_t scratchElems = 0u;
    uint64_t stateAndScratchBytes = 0u;
    if (!checkedMulU64(cfg.numLayers, H, hiddenElems) ||
        !checkedMulU64(11ULL, H, scratchElems) ||
        !checkedAddU64(hiddenElems, scratchElems, stateAndScratchBytes) ||
        !checkedMulU64(stateAndScratchBytes, sizeof(float), stateAndScratchBytes)) {
        lastErrorMessage_ = "Scratch memory calculation overflowed.";
        return OlModelError::AllocationLimitExceeded;
    }
    if (stateAndScratchBytes > limits.maxScratchBytes) {
        lastErrorMessage_ = "Required hidden-state and scratch memory exceeds configured limit.";
        return OlModelError::AllocationLimitExceeded;
    }

    uint64_t totalMemoryBytes = 0u;
    if (!checkedAddU64(expectedWeightBytes, stateAndScratchBytes, totalMemoryBytes) ||
        totalMemoryBytes > limits.maxTotalMemoryBytes) {
        lastErrorMessage_ = "Total model memory exceeds configured limit.";
        return OlModelError::AllocationLimitExceeded;
    }

    // 5. Index descriptors and reject oversized lists or duplicate names.
    const std::size_t expectedTensorCount = (static_cast<std::size_t>(cfg.numLayers) * 4u) + 2u;

    try {
        if (loadResult.tensorDescriptors.size() > expectedTensorCount) {
            // Preserve DuplicateTensor precedence on bounded lists while refusing
            // unbounded map allocations for oversized forged descriptor vectors.
            const std::size_t scanCount = std::min<std::size_t>(
                loadResult.tensorDescriptors.size(),
                static_cast<std::size_t>(kMaxTensorCount)
            );
            std::unordered_set<std::string> seenNames;
            seenNames.reserve(scanCount);
            for (std::size_t i = 0; i < scanCount; ++i) {
                const std::string& name = loadResult.tensorDescriptors[i].name;
                if (!seenNames.insert(name).second) {
                    lastErrorMessage_ = "Duplicate tensor descriptor name: " + name;
                    return OlModelError::DuplicateTensor;
                }
            }
            lastErrorMessage_ = "WEIGHTS_INDEX contains unexpected extra tensors.";
            return OlModelError::UnexpectedTensor;
        }

        std::unordered_map<std::string, const OlTensorDescriptor*> byName;
        byName.reserve(loadResult.tensorDescriptors.size());
        for (const auto& desc : loadResult.tensorDescriptors) {
            const auto [it, inserted] = byName.emplace(desc.name, &desc);
            (void)it;
            if (!inserted) {
                lastErrorMessage_ = "Duplicate tensor descriptor name: " + desc.name;
                return OlModelError::DuplicateTensor;
            }
        }

        std::unordered_set<std::string> consumedNames;
        consumedNames.reserve(expectedTensorCount);
        std::vector<TensorSpan> usedSpans;
        usedSpans.reserve(expectedTensorCount);

        std::vector<GruLayerWeights> tempLayers(cfg.numLayers);
        std::string errMsg;

        for (uint32_t l = 0; l < cfg.numLayers; ++l) {
            const uint32_t inDim = (l == 0u) ? cfg.inputFeatureDim : cfg.hiddenDim;
            const uint32_t gatesDim = 3u * cfg.hiddenDim;
            GruLayerWeights& layer = tempLayers[l];
            layer.inputDim = inDim;

            OlModelError err = validateAndCopyTensor(
                byName, consumedNames, usedSpans, layerWeightIhName(l),
                2u, gatesDim, inDim, weightsData, weightsDataSize, layer.weightIh, errMsg
            );
            if (err != OlModelError::None) {
                lastErrorMessage_ = errMsg;
                return err;
            }
            err = validateAndCopyTensor(
                byName, consumedNames, usedSpans, layerWeightHhName(l),
                2u, gatesDim, cfg.hiddenDim, weightsData, weightsDataSize, layer.weightHh, errMsg
            );
            if (err != OlModelError::None) {
                lastErrorMessage_ = errMsg;
                return err;
            }
            err = validateAndCopyTensor(
                byName, consumedNames, usedSpans, layerBiasIhName(l),
                1u, gatesDim, 0u, weightsData, weightsDataSize, layer.biasIh, errMsg
            );
            if (err != OlModelError::None) {
                lastErrorMessage_ = errMsg;
                return err;
            }
            err = validateAndCopyTensor(
                byName, consumedNames, usedSpans, layerBiasHhName(l),
                1u, gatesDim, 0u, weightsData, weightsDataSize, layer.biasHh, errMsg
            );
            if (err != OlModelError::None) {
                lastErrorMessage_ = errMsg;
                return err;
            }
        }

        std::vector<float> tempCtcWeight;
        std::vector<float> tempCtcBias;
        OlModelError err = validateAndCopyTensor(
            byName, consumedNames, usedSpans, outputWeightName(),
            2u, cfg.vocabSize, cfg.hiddenDim, weightsData, weightsDataSize, tempCtcWeight, errMsg
        );
        if (err != OlModelError::None) {
            lastErrorMessage_ = errMsg;
            return err;
        }
        err = validateAndCopyTensor(
            byName, consumedNames, usedSpans, outputBiasName(),
            1u, cfg.vocabSize, 0u, weightsData, weightsDataSize, tempCtcBias, errMsg
        );
        if (err != OlModelError::None) {
            lastErrorMessage_ = errMsg;
            return err;
        }

        // Reject unexpected extra tensors so schema mismatches fail closed.
        if (loadResult.tensorDescriptors.size() != consumedNames.size() ||
            loadResult.tensorDescriptors.size() != expectedTensorCount) {
            lastErrorMessage_ = "WEIGHTS_INDEX contains unexpected extra tensors.";
            return OlModelError::UnexpectedTensor;
        }

        // Verify no tensor byte ranges overlap inside WEIGHTS_DATA.
        std::sort(usedSpans.begin(), usedSpans.end(), [](const TensorSpan& a, const TensorSpan& b) {
            if (a.begin != b.begin) {
                return a.begin < b.begin;
            }
            return a.end < b.end;
        });
        for (std::size_t i = 1; i < usedSpans.size(); ++i) {
            if (usedSpans[i - 1u].end > usedSpans[i].begin) {
                lastErrorMessage_ = "WEIGHTS_INDEX tensor ranges overlap.";
                return OlModelError::InvalidTensorOffset;
            }
        }

        // Allocate reusable hidden-state and scratch buffers once during initialize().
        std::vector<std::vector<float>> tempHidden(cfg.numLayers);
        for (uint32_t l = 0; l < cfg.numLayers; ++l) {
            tempHidden[l].assign(cfg.hiddenDim, 0.0f);
        }
        const std::size_t Hsize = static_cast<std::size_t>(cfg.hiddenDim);
        const std::size_t threeHSize = 3u * Hsize;
        std::vector<float> tempLayerIn(Hsize, 0.0f);
        std::vector<float> tempGatesX(threeHSize, 0.0f);
        std::vector<float> tempGatesH(threeHSize, 0.0f);
        std::vector<float> tempGateZ(Hsize, 0.0f);
        std::vector<float> tempGateR(Hsize, 0.0f);
        std::vector<float> tempGateN(Hsize, 0.0f);
        std::vector<float> tempNextH(Hsize, 0.0f);

        // Commit state atomically.
        layers_ = std::move(tempLayers);
        ctcWeight_ = std::move(tempCtcWeight);
        ctcBias_ = std::move(tempCtcBias);
        hiddenStates_ = std::move(tempHidden);
        layerInputScratch_ = std::move(tempLayerIn);
        gatesXScratch_ = std::move(tempGatesX);
        gatesHScratch_ = std::move(tempGatesH);
        gateZScratch_ = std::move(tempGateZ);
        gateRScratch_ = std::move(tempGateR);
        gateNScratch_ = std::move(tempGateN);
        nextHiddenScratch_ = std::move(tempNextH);

        inputDim_ = cfg.inputFeatureDim;
        hiddenDim_ = cfg.hiddenDim;
        numLayers_ = cfg.numLayers;
        vocabSize_ = cfg.vocabSize;
        blankTokenId_ = cfg.blankTokenId;
        maxSequenceFrames_ = cfg.maxSequenceFrames;
        maxBatchFrames_ = std::min(cfg.maxSequenceFrames, limits.maxBatchFrames);
        allocatedBytes_ = totalMemoryBytes;
        lastErrorMessage_.clear();
        initialized_ = true;
        return OlModelError::None;
    } catch (const std::bad_alloc&) {
        (void)shutdown();
        lastErrorMessage_ = "Out of memory while initializing GRU model.";
        return OlModelError::OutOfMemory;
    }
}

OlModelError OlGruCtcModel::resetState() noexcept {
    if (!initialized_) {
        return OlModelError::NotInitialized;
    }
    for (auto& state : hiddenStates_) {
        std::fill(state.begin(), state.end(), 0.0f);
    }
    std::fill(layerInputScratch_.begin(), layerInputScratch_.end(), 0.0f);
    std::fill(gatesXScratch_.begin(), gatesXScratch_.end(), 0.0f);
    std::fill(gatesHScratch_.begin(), gatesHScratch_.end(), 0.0f);
    std::fill(gateZScratch_.begin(), gateZScratch_.end(), 0.0f);
    std::fill(gateRScratch_.begin(), gateRScratch_.end(), 0.0f);
    std::fill(gateNScratch_.begin(), gateNScratch_.end(), 0.0f);
    std::fill(nextHiddenScratch_.begin(), nextHiddenScratch_.end(), 0.0f);
    return OlModelError::None;
}

OlModelError OlGruCtcModel::shutdown() noexcept {
    for (auto& layer : layers_) {
        wipeVector(layer.weightIh);
        wipeVector(layer.weightHh);
        wipeVector(layer.biasIh);
        wipeVector(layer.biasHh);
    }
    layers_.clear();
    std::vector<GruLayerWeights>().swap(layers_);

    wipeVector(ctcWeight_);
    wipeVector(ctcBias_);

    for (auto& state : hiddenStates_) {
        wipeVector(state);
    }
    hiddenStates_.clear();
    std::vector<std::vector<float>>().swap(hiddenStates_);

    wipeVector(layerInputScratch_);
    wipeVector(gatesXScratch_);
    wipeVector(gatesHScratch_);
    wipeVector(gateZScratch_);
    wipeVector(gateRScratch_);
    wipeVector(gateNScratch_);
    wipeVector(nextHiddenScratch_);

    initialized_ = false;
    inputDim_ = 0;
    hiddenDim_ = 0;
    numLayers_ = 0;
    vocabSize_ = 0;
    blankTokenId_ = 0;
    maxSequenceFrames_ = 0;
    maxBatchFrames_ = 0;
    allocatedBytes_ = 0;
#if defined(VOX_STATIC_TEST_HARNESS)
    postStepHook_ = nullptr;
    postStepHookUserData_ = nullptr;
#endif
    return OlModelError::None;
}

OlModelError OlGruCtcModel::inferFrameInternal(
    const float* features,
    float* outLogits,
    const std::atomic<bool>* cancelFlag,
    std::size_t frameIndex
) noexcept {
#if !defined(VOX_STATIC_TEST_HARNESS)
    (void)frameIndex;
#endif
    const std::size_t H = static_cast<std::size_t>(hiddenDim_);
    const std::size_t threeH = 3u * H;

    const float* currentInput = features;
    for (uint32_t l = 0; l < numLayers_; ++l) {
        if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
            (void)resetState();
            return OlModelError::Cancelled;
        }

        const GruLayerWeights& layer = layers_[l];
        const std::size_t inDim = static_cast<std::size_t>(layer.inputDim);
        float* hState = hiddenStates_[l].data();

        // gx = W_ih * x_t + b_ih
        if (math::matVecMul(layer.weightIh.data(), threeH, inDim,
                            currentInput, inDim,
                            gatesXScratch_.data(), threeH, false) != math::OlMathStatus::Ok ||
            math::biasAdd(gatesXScratch_.data(), layer.biasIh.data(),
                          gatesXScratch_.data(), threeH, false) != math::OlMathStatus::Ok) {
            (void)resetState();
            return OlModelError::NumericalError;
        }

        // gh = W_hh * h_{t-1} + b_hh
        if (math::matVecMul(layer.weightHh.data(), threeH, H,
                            hState, H,
                            gatesHScratch_.data(), threeH, false) != math::OlMathStatus::Ok ||
            math::biasAdd(gatesHScratch_.data(), layer.biasHh.data(),
                          gatesHScratch_.data(), threeH, false) != math::OlMathStatus::Ok) {
            (void)resetState();
            return OlModelError::NumericalError;
        }

        // Update gate: z_t = sigmoid(gx[0:H] + gh[0:H])
        if (math::vecAdd(gatesXScratch_.data(), gatesHScratch_.data(),
                         gateZScratch_.data(), H, false) != math::OlMathStatus::Ok ||
            math::applySigmoid(gateZScratch_.data(), gateZScratch_.data(), H) != math::OlMathStatus::Ok) {
            (void)resetState();
            return OlModelError::NumericalError;
        }

        // Reset gate: r_t = sigmoid(gx[H:2H] + gh[H:2H])
        if (math::vecAdd(gatesXScratch_.data() + H, gatesHScratch_.data() + H,
                         gateRScratch_.data(), H, false) != math::OlMathStatus::Ok ||
            math::applySigmoid(gateRScratch_.data(), gateRScratch_.data(), H) != math::OlMathStatus::Ok) {
            (void)resetState();
            return OlModelError::NumericalError;
        }

        // Candidate hidden state: n_t = tanh(gx[2H:3H] + r_t * gh[2H:3H])
        if (math::elemMul(gateRScratch_.data(), gatesHScratch_.data() + (2u * H),
                          gateNScratch_.data(), H, false) != math::OlMathStatus::Ok ||
            math::vecAdd(gatesXScratch_.data() + (2u * H), gateNScratch_.data(),
                         gateNScratch_.data(), H, false) != math::OlMathStatus::Ok ||
            math::applyTanh(gateNScratch_.data(), gateNScratch_.data(), H) != math::OlMathStatus::Ok) {
            (void)resetState();
            return OlModelError::NumericalError;
        }

        // Final hidden-state interpolation: h_t = (1 - z_t) * n_t + z_t * h_{t-1}
        for (std::size_t j = 0; j < H; ++j) {
            const float z = gateZScratch_[j];
            const float n = gateNScratch_[j];
            const float prev = hState[j];
            const float next = (1.0f - z) * n + z * prev;
            if (!std::isfinite(next)) {
                (void)resetState();
                return OlModelError::NumericalError;
            }
            nextHiddenScratch_[j] = next;
        }

        // Commit updated hidden state and stage input for next layer without aliasing.
        std::copy(nextHiddenScratch_.begin(), nextHiddenScratch_.end(), hiddenStates_[l].begin());
#if defined(VOX_STATIC_TEST_HARNESS)
        if (postStepHook_ != nullptr) {
            postStepHook_(frameIndex, l, postStepHookUserData_);
        }
#endif
        if (l + 1u < numLayers_) {
            std::copy(nextHiddenScratch_.begin(), nextHiddenScratch_.end(), layerInputScratch_.begin());
            currentInput = layerInputScratch_.data();
        }
    }

    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
        (void)resetState();
        return OlModelError::Cancelled;
    }

    // Output CTC projection: logits_t = W_ctc * h_{t}^{(L-1)} + b_ctc
    const std::size_t V = static_cast<std::size_t>(vocabSize_);
    if (math::matVecMul(ctcWeight_.data(), V, H,
                        hiddenStates_.back().data(), H,
                        outLogits, V, false) != math::OlMathStatus::Ok ||
        math::biasAdd(outLogits, ctcBias_.data(), outLogits, V, false) != math::OlMathStatus::Ok) {
        (void)resetState();
        return OlModelError::NumericalError;
    }

    return OlModelError::None;
}

OlModelError OlGruCtcModel::inferFrame(
    const float* features,
    std::size_t featureCount,
    float* outLogits,
    std::size_t outLogitsCapacity,
    const std::atomic<bool>* cancelFlag
) noexcept {
    if (!initialized_) {
        return OlModelError::NotInitialized;
    }
    const std::size_t V = static_cast<std::size_t>(vocabSize_);
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
        (void)resetState();
        if (outLogits != nullptr && outLogitsCapacity >= V) {
            clearFloatBuffer(outLogits, V);
        }
        return OlModelError::Cancelled;
    }
    if (features == nullptr || outLogits == nullptr) {
        return OlModelError::InvalidArgument;
    }
    if (featureCount != static_cast<std::size_t>(inputDim_)) {
        return OlModelError::DimensionMismatch;
    }
    if (outLogitsCapacity < V) {
        return OlModelError::BufferTooSmall;
    }
    if (!math::allFinite(features, featureCount)) {
        (void)resetState();
        clearFloatBuffer(outLogits, V);
        return OlModelError::NonFiniteValue;
    }
    const OlModelError err = inferFrameInternal(features, outLogits, cancelFlag, 0u);
    if (err != OlModelError::None) {
        (void)resetState();
        clearFloatBuffer(outLogits, V);
        return err;
    }
    return OlModelError::None;
}

OlModelError OlGruCtcModel::inferBatch(
    const float* features,
    std::size_t frameCount,
    std::size_t featureDim,
    float* outLogits,
    std::size_t outLogitsCapacity,
    std::size_t& outFramesProcessed,
    const std::atomic<bool>* cancelFlag
) noexcept {
    outFramesProcessed = 0u;
    if (!initialized_) {
        return OlModelError::NotInitialized;
    }
    if (frameCount == 0u) {
        return OlModelError::EmptyInput;
    }
    if (features == nullptr || outLogits == nullptr) {
        return OlModelError::InvalidArgument;
    }
    if (featureDim != static_cast<std::size_t>(inputDim_)) {
        return OlModelError::DimensionMismatch;
    }
    if (frameCount > static_cast<std::size_t>(maxBatchFrames_)) {
        return OlModelError::AllocationLimitExceeded;
    }

    const std::size_t V = static_cast<std::size_t>(vocabSize_);
    std::size_t totalInputFloats = 0u;
    std::size_t totalOutputFloats = 0u;
    if (!math::checkedMulSize(frameCount, featureDim, totalInputFloats) ||
        !math::checkedMulSize(frameCount, V, totalOutputFloats)) {
        return OlModelError::AllocationLimitExceeded;
    }
    if (outLogitsCapacity < totalOutputFloats) {
        return OlModelError::BufferTooSmall;
    }
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
        (void)resetState();
        clearFloatBuffer(outLogits, totalOutputFloats);
        outFramesProcessed = 0u;
        return OlModelError::Cancelled;
    }
    if (!math::allFinite(features, totalInputFloats)) {
        (void)resetState();
        clearFloatBuffer(outLogits, totalOutputFloats);
        outFramesProcessed = 0u;
        return OlModelError::NonFiniteValue;
    }

    for (std::size_t t = 0; t < frameCount; ++t) {
        if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
            (void)resetState();
            clearFloatBuffer(outLogits, totalOutputFloats);
            outFramesProcessed = 0u;
            return OlModelError::Cancelled;
        }
        const float* frameIn = features + (t * featureDim);
        float* frameOut = outLogits + (t * V);
        const OlModelError err = inferFrameInternal(frameIn, frameOut, cancelFlag, t);
        if (err != OlModelError::None) {
            (void)resetState();
            clearFloatBuffer(outLogits, totalOutputFloats);
            outFramesProcessed = 0u;
            return err;
        }
        ++outFramesProcessed;
#if defined(VOX_STATIC_TEST_HARNESS)
        if (postStepHook_ != nullptr) {
            postStepHook_(t, numLayers_, postStepHookUserData_);
        }
#endif
    }
    return OlModelError::None;
}

}  // namespace vox::stt
