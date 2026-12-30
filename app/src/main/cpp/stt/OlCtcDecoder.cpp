#include "OlCtcDecoder.h"
#include "OlMathKernels.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

namespace vox::stt {

namespace {

struct EffectiveDecoderLimits {
    uint32_t maxFrames = kMaxCtcDecodeFrames;
    uint32_t maxVocabSize = kMaxCtcVocabSize;
    uint32_t maxOutputTokens = kMaxCtcDecodedTokens;
    std::size_t maxOutputTextBytes = kMaxCtcDecodedTextBytes;
};

EffectiveDecoderLimits clampDecoderLimits(const OlCtcDecoderLimits& raw) noexcept {
    EffectiveDecoderLimits eff;
    eff.maxFrames = std::min(raw.maxFrames, kMaxCtcDecodeFrames);
    eff.maxVocabSize = std::min(raw.maxVocabSize, kMaxCtcVocabSize);
    eff.maxOutputTokens = std::min(raw.maxOutputTokens, kMaxCtcDecodedTokens);
    eff.maxOutputTextBytes = std::min(raw.maxOutputTextBytes, kMaxCtcDecodedTextBytes);
    return eff;
}

inline bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire);
}

inline void clearTokenBuffer(uint32_t* data, std::size_t count) noexcept {
    if (data != nullptr && count > 0u) {
        std::fill_n(data, count, 0u);
    }
}

inline void clearCharBuffer(char* data, std::size_t count) noexcept {
    if (data != nullptr && count > 0u) {
        std::fill_n(data, count, '\0');
    }
}

inline void resetOptionalCounters(
    std::size_t* outRawNonBlankFrames,
    std::size_t* outCollapsedDuplicates
) noexcept {
    if (outRawNonBlankFrames != nullptr) {
        *outRawNonBlankFrames = 0u;
    }
    if (outCollapsedDuplicates != nullptr) {
        *outCollapsedDuplicates = 0u;
    }
}

OlModelError validateLogitsAndLimits(
    const float* logits,
    std::size_t frameCount,
    std::size_t vocabSize,
    std::size_t logitsElementCount,
    uint32_t blankTokenId,
    const EffectiveDecoderLimits& eff
) noexcept {
    if (frameCount == 0u) {
        return OlModelError::EmptyInput;
    }
    if (logits == nullptr || vocabSize == 0u) {
        return OlModelError::InvalidArgument;
    }
    if (frameCount > static_cast<std::size_t>(eff.maxFrames)) {
        return OlModelError::AllocationLimitExceeded;
    }
    if (vocabSize > static_cast<std::size_t>(eff.maxVocabSize) ||
        vocabSize > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        return OlModelError::AllocationLimitExceeded;
    }
    if (static_cast<std::size_t>(blankTokenId) >= vocabSize) {
        return OlModelError::InvalidArgument;
    }

    std::size_t requiredElements = 0u;
    std::size_t requiredBytes = 0u;
    if (!math::checkedMulSize(frameCount, vocabSize, requiredElements) ||
        !math::checkedMulSize(requiredElements, sizeof(float), requiredBytes)) {
        return OlModelError::AllocationLimitExceeded;
    }
    (void)requiredBytes;

    if (logitsElementCount < requiredElements) {
        return OlModelError::BufferTooSmall;
    }
    return OlModelError::None;
}

OlModelError validateVocabCompatibility(
    const OlVocab& vocab,
    std::size_t vocabSize
) noexcept {
    if (!vocab.isLoaded()) {
        return OlModelError::InvalidModelState;
    }
    if (static_cast<std::size_t>(vocab.tokenCount()) != vocabSize) {
        return OlModelError::DimensionMismatch;
    }
    if (vocab.blankTokenId() >= vocab.tokenCount()) {
        return OlModelError::InvalidModelState;
    }
    return OlModelError::None;
}

OlModelError measureValidatedTextBytes(
    const uint32_t* tokenIds,
    std::size_t tokenCount,
    const OlVocab& vocab,
    const EffectiveDecoderLimits& eff,
    const std::atomic<bool>* cancelFlag,
    std::size_t& outTotalBytes
) noexcept {
    outTotalBytes = 0u;
    if (!vocab.isLoaded()) {
        return OlModelError::InvalidModelState;
    }
    if (tokenCount == 0u) {
        return OlModelError::None;
    }
    if (tokenIds == nullptr) {
        return OlModelError::InvalidArgument;
    }
    if (tokenCount > static_cast<std::size_t>(eff.maxOutputTokens)) {
        return OlModelError::AllocationLimitExceeded;
    }

    const uint32_t vocabCount = vocab.tokenCount();
    const uint32_t blankId = vocab.blankTokenId();
    if (blankId >= vocabCount) {
        return OlModelError::InvalidModelState;
    }

    std::size_t totalBytes = 0u;
    for (std::size_t i = 0u; i < tokenCount; ++i) {
        if (isCancelled(cancelFlag)) {
            return OlModelError::Cancelled;
        }
        const uint32_t tokenId = tokenIds[i];
        if (tokenId >= vocabCount || tokenId == blankId) {
            return OlModelError::InvalidArgument;
        }
        const std::string* token = vocab.tokenById(tokenId);
        if (token == nullptr) {
            return OlModelError::InvalidArgument;
        }
        if (token->empty() ||
            !OlVocab::isValidUtf8(
                reinterpret_cast<const uint8_t*>(token->data()),
                token->size(),
                /*rejectNul=*/true
            )) {
            return OlModelError::InvalidModelState;
        }

        std::size_t nextTotal = 0u;
        if (!math::checkedAddSize(totalBytes, token->size(), nextTotal) ||
            nextTotal > eff.maxOutputTextBytes) {
            return OlModelError::AllocationLimitExceeded;
        }
        totalBytes = nextTotal;
    }

    outTotalBytes = totalBytes;
    return OlModelError::None;
}

}  // namespace

OlModelError OlCtcDecoder::decodeGreedyTokenIds(
    const float* logits,
    std::size_t frameCount,
    std::size_t vocabSize,
    std::size_t logitsElementCount,
    uint32_t blankTokenId,
    uint32_t* outTokenIds,
    std::size_t outTokenIdsCapacity,
    std::size_t& outTokenCount,
    std::size_t& outFramesProcessed,
    const OlCtcDecoderLimits& limits,
    const std::atomic<bool>* cancelFlag,
    std::size_t* outRawNonBlankFrames,
    std::size_t* outCollapsedDuplicates
) noexcept {
    outTokenCount = 0u;
    outFramesProcessed = 0u;
    resetOptionalCounters(outRawNonBlankFrames, outCollapsedDuplicates);

    const EffectiveDecoderLimits eff = clampDecoderLimits(limits);
    const OlModelError validationErr = validateLogitsAndLimits(
        logits, frameCount, vocabSize, logitsElementCount, blankTokenId, eff
    );
    if (validationErr != OlModelError::None) {
        return validationErr;
    }
    if (outTokenIds == nullptr && outTokenIdsCapacity > 0u) {
        return OlModelError::InvalidArgument;
    }
    if (isCancelled(cancelFlag)) {
        return OlModelError::Cancelled;
    }

    std::size_t emitted = 0u;
    std::size_t rawNonBlank = 0u;
    std::size_t collapsedDup = 0u;
    bool hasPrev = false;
    uint32_t prevId = 0u;

    for (std::size_t t = 0u; t < frameCount; ++t) {
        if (isCancelled(cancelFlag)) {
            clearTokenBuffer(outTokenIds, emitted);
            return OlModelError::Cancelled;
        }

        const float* row = logits + (t * vocabSize);
        const float firstVal = row[0];
        if (!std::isfinite(firstVal)) {
            clearTokenBuffer(outTokenIds, emitted);
            return OlModelError::NonFiniteValue;
        }

        float bestVal = firstVal;
        uint32_t bestId = 0u;
        for (std::size_t v = 1u; v < vocabSize; ++v) {
            const float val = row[v];
            if (!std::isfinite(val)) {
                clearTokenBuffer(outTokenIds, emitted);
                return OlModelError::NonFiniteValue;
            }
            // Strict '>' ensures deterministic lowest-ID tie-breaking.
            if (val > bestVal) {
                bestVal = val;
                bestId = static_cast<uint32_t>(v);
            }
        }

        if (bestId == blankTokenId) {
            // Blank separates identical adjacent tokens and is never emitted.
            hasPrev = true;
            prevId = blankTokenId;
        } else {
            ++rawNonBlank;
            if (hasPrev && bestId == prevId) {
                ++collapsedDup;
            } else {
                if (emitted >= static_cast<std::size_t>(eff.maxOutputTokens)) {
                    clearTokenBuffer(outTokenIds, emitted);
                    return OlModelError::AllocationLimitExceeded;
                }
                if (outTokenIds == nullptr || emitted >= outTokenIdsCapacity) {
                    clearTokenBuffer(outTokenIds, emitted);
                    return OlModelError::BufferTooSmall;
                }
                outTokenIds[emitted] = bestId;
                ++emitted;
                hasPrev = true;
                prevId = bestId;
            }
        }
    }

    outTokenCount = emitted;
    outFramesProcessed = frameCount;
    if (outRawNonBlankFrames != nullptr) {
        *outRawNonBlankFrames = rawNonBlank;
    }
    if (outCollapsedDuplicates != nullptr) {
        *outCollapsedDuplicates = collapsedDup;
    }
    return OlModelError::None;
}

OlModelError OlCtcDecoder::tokensToText(
    const uint32_t* tokenIds,
    std::size_t tokenCount,
    const OlVocab& vocab,
    char* outText,
    std::size_t outTextCapacity,
    std::size_t& outTextLength,
    const OlCtcDecoderLimits& limits,
    const std::atomic<bool>* cancelFlag
) noexcept {
    outTextLength = 0u;
    if (outText == nullptr) {
        return OlModelError::InvalidArgument;
    }
    if (outTextCapacity == 0u) {
        return OlModelError::BufferTooSmall;
    }
    outText[0] = '\0';

    if (isCancelled(cancelFlag)) {
        return OlModelError::Cancelled;
    }

    const EffectiveDecoderLimits eff = clampDecoderLimits(limits);
    std::size_t totalBytes = 0u;
    const OlModelError measureErr = measureValidatedTextBytes(
        tokenIds, tokenCount, vocab, eff, cancelFlag, totalBytes
    );
    if (measureErr != OlModelError::None) {
        return measureErr;
    }

    std::size_t requiredCap = 0u;
    if (!math::checkedAddSize(totalBytes, 1u, requiredCap)) {
        return OlModelError::AllocationLimitExceeded;
    }
    if (outTextCapacity < requiredCap) {
        return OlModelError::BufferTooSmall;
    }

    std::size_t cursor = 0u;
    for (std::size_t i = 0u; i < tokenCount; ++i) {
        if (isCancelled(cancelFlag)) {
            clearCharBuffer(outText, cursor);
            outText[0] = '\0';
            return OlModelError::Cancelled;
        }
        const std::string* token = vocab.tokenById(tokenIds[i]);
        if (token == nullptr) {
            clearCharBuffer(outText, cursor);
            outText[0] = '\0';
            return OlModelError::InvalidArgument;
        }
        std::copy(token->begin(), token->end(), outText + cursor);
        cursor += token->size();
    }
    outText[cursor] = '\0';
    outTextLength = cursor;
    return OlModelError::None;
}

OlModelError OlCtcDecoder::decodeGreedy(
    const float* logits,
    std::size_t frameCount,
    std::size_t vocabSize,
    std::size_t logitsElementCount,
    const OlVocab& vocab,
    uint32_t* outTokenIds,
    std::size_t outTokenIdsCapacity,
    std::size_t& outTokenCount,
    char* outText,
    std::size_t outTextCapacity,
    std::size_t& outTextLength,
    std::size_t& outFramesProcessed,
    const OlCtcDecoderLimits& limits,
    const std::atomic<bool>* cancelFlag,
    std::size_t* outRawNonBlankFrames,
    std::size_t* outCollapsedDuplicates
) noexcept {
    outTokenCount = 0u;
    outTextLength = 0u;
    outFramesProcessed = 0u;
    resetOptionalCounters(outRawNonBlankFrames, outCollapsedDuplicates);
    if (outText != nullptr && outTextCapacity > 0u) {
        outText[0] = '\0';
    }

    const OlModelError vocabErr = validateVocabCompatibility(vocab, vocabSize);
    if (vocabErr != OlModelError::None) {
        return vocabErr;
    }
    if (outText == nullptr) {
        return OlModelError::InvalidArgument;
    }
    if (outTextCapacity == 0u) {
        return OlModelError::BufferTooSmall;
    }

    std::size_t decodedCount = 0u;
    std::size_t decodedFrames = 0u;
    std::size_t rawNonBlank = 0u;
    std::size_t collapsedDup = 0u;
    const OlModelError idErr = decodeGreedyTokenIds(
        logits,
        frameCount,
        vocabSize,
        logitsElementCount,
        vocab.blankTokenId(),
        outTokenIds,
        outTokenIdsCapacity,
        decodedCount,
        decodedFrames,
        limits,
        cancelFlag,
        &rawNonBlank,
        &collapsedDup
    );
    if (idErr != OlModelError::None) {
        return idErr;
    }

    std::size_t textLen = 0u;
    const OlModelError textErr = tokensToText(
        outTokenIds,
        decodedCount,
        vocab,
        outText,
        outTextCapacity,
        textLen,
        limits,
        cancelFlag
    );
    if (textErr != OlModelError::None) {
        clearTokenBuffer(outTokenIds, decodedCount);
        return textErr;
    }

    outTokenCount = decodedCount;
    outTextLength = textLen;
    outFramesProcessed = decodedFrames;
    if (outRawNonBlankFrames != nullptr) {
        *outRawNonBlankFrames = rawNonBlank;
    }
    if (outCollapsedDuplicates != nullptr) {
        *outCollapsedDuplicates = collapsedDup;
    }
    return OlModelError::None;
}

OlModelError OlCtcDecoder::decodeGreedy(
    const float* logits,
    std::size_t frameCount,
    std::size_t vocabSize,
    std::size_t logitsElementCount,
    const OlVocab& vocab,
    OlCtcDecodeResult& outResult,
    const OlCtcDecoderLimits& limits,
    const std::atomic<bool>* cancelFlag
) noexcept {
    outResult.clear();

    const OlModelError vocabErr = validateVocabCompatibility(vocab, vocabSize);
    if (vocabErr != OlModelError::None) {
        return vocabErr;
    }

    const EffectiveDecoderLimits eff = clampDecoderLimits(limits);
    const OlModelError validationErr = validateLogitsAndLimits(
        logits, frameCount, vocabSize, logitsElementCount, vocab.blankTokenId(), eff
    );
    if (validationErr != OlModelError::None) {
        return validationErr;
    }
    if (isCancelled(cancelFlag)) {
        return OlModelError::Cancelled;
    }

    try {
        const std::size_t maxEmit = std::min(frameCount, static_cast<std::size_t>(eff.maxOutputTokens));
        if (maxEmit == 0u) {
            // Check finiteness & blank-only validity without allocating token storage.
            std::size_t decodedCount = 0u;
            std::size_t decodedFrames = 0u;
            std::size_t rawNonBlank = 0u;
            std::size_t collapsedDup = 0u;
            const OlModelError zeroCapErr = decodeGreedyTokenIds(
                logits,
                frameCount,
                vocabSize,
                logitsElementCount,
                vocab.blankTokenId(),
                nullptr,
                0u,
                decodedCount,
                decodedFrames,
                limits,
                cancelFlag,
                &rawNonBlank,
                &collapsedDup
            );
            if (zeroCapErr != OlModelError::None) {
                return zeroCapErr;
            }
            outResult.framesProcessed = decodedFrames;
            outResult.rawNonBlankFrames = rawNonBlank;
            outResult.collapsedDuplicates = collapsedDup;
            return OlModelError::None;
        }

        outResult.tokenIds.assign(maxEmit, 0u);
        std::size_t decodedCount = 0u;
        std::size_t decodedFrames = 0u;
        std::size_t rawNonBlank = 0u;
        std::size_t collapsedDup = 0u;
        const OlModelError idErr = decodeGreedyTokenIds(
            logits,
            frameCount,
            vocabSize,
            logitsElementCount,
            vocab.blankTokenId(),
            outResult.tokenIds.data(),
            outResult.tokenIds.size(),
            decodedCount,
            decodedFrames,
            limits,
            cancelFlag,
            &rawNonBlank,
            &collapsedDup
        );
        if (idErr != OlModelError::None) {
            outResult.clear();
            return idErr;
        }
        outResult.tokenIds.resize(decodedCount);

        std::size_t totalBytes = 0u;
        const OlModelError measureErr = measureValidatedTextBytes(
            outResult.tokenIds.data(),
            decodedCount,
            vocab,
            eff,
            cancelFlag,
            totalBytes
        );
        if (measureErr != OlModelError::None) {
            outResult.clear();
            return measureErr;
        }

        outResult.text.reserve(totalBytes);
        for (std::size_t i = 0u; i < decodedCount; ++i) {
            if (isCancelled(cancelFlag)) {
                outResult.clear();
                return OlModelError::Cancelled;
            }
            const std::string* token = vocab.tokenById(outResult.tokenIds[i]);
            if (token == nullptr) {
                outResult.clear();
                return OlModelError::InvalidArgument;
            }
            outResult.text.append(*token);
        }

        outResult.framesProcessed = decodedFrames;
        outResult.rawNonBlankFrames = rawNonBlank;
        outResult.collapsedDuplicates = collapsedDup;
        outResult.trustedOrAuthentic = false;
        outResult.productionReady = false;
        return OlModelError::None;
    } catch (const std::bad_alloc&) {
        outResult.clear();
        return OlModelError::OutOfMemory;
    }
}

}  // namespace vox::stt
