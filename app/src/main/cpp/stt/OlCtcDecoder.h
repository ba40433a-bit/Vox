#ifndef VOX_OL_CTC_DECODER_H
#define VOX_OL_CTC_DECODER_H

#include "OlGruCtcModel.h"
#include "OlSttTypes.h"
#include "OlVocab.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::stt {

// Bounded decoding ceilings aligned with existing OL-STT container and model constants.
constexpr uint32_t kMaxCtcDecodeFrames = kMaxSequenceFrames;  // 1000 frames
constexpr uint32_t kMaxCtcVocabSize = kMaxVocabTokenCount;    // 16384 tokens
constexpr uint32_t kMaxCtcDecodedTokens = kMaxSequenceFrames; // at most 1 token/frame (greedy)
constexpr std::size_t kMaxCtcDecodedTextBytes =
    static_cast<std::size_t>(kMaxSequenceFrames) *
    static_cast<std::size_t>(kMaxVocabTokenBytes);  // 128000 bytes (~125 KiB)

/**
 * Caller-configurable decoder resource limits.
 * Effective values are clamped to the hard ceilings above.
 */
struct OlCtcDecoderLimits {
    uint32_t maxFrames = kMaxCtcDecodeFrames;
    uint32_t maxVocabSize = kMaxCtcVocabSize;
    uint32_t maxOutputTokens = kMaxCtcDecodedTokens;
    std::size_t maxOutputTextBytes = kMaxCtcDecodedTextBytes;
};

/**
 * Owning output bundle for the convenience greedy CTC decode overload.
 *
 * IMPORTANT: Decoding frame logits into token IDs and UTF-8 text does NOT confer
 * speech recognition availability, model authenticity, or language understanding.
 * [trustedOrAuthentic] and [productionReady] remain unconditionally false.
 */
struct OlCtcDecodeResult {
    std::vector<uint32_t> tokenIds;
    std::string text;
    std::size_t framesProcessed = 0u;
    std::size_t rawNonBlankFrames = 0u;
    std::size_t collapsedDuplicates = 0u;
    bool trustedOrAuthentic = false;
    bool productionReady = false;

    void clear() noexcept {
        tokenIds.clear();
        text.clear();
        framesProcessed = 0u;
        rawNonBlankFrames = 0u;
        collapsedDuplicates = 0u;
        trustedOrAuthentic = false;
        productionReady = false;
    }
};

/**
 * OL-owned, deterministic greedy CTC decoder for Phase 5D.
 *
 * Consumes row-major FP32 logits of shape [frameCount, vocabSize] (as produced by
 * OlGruCtcModel::inferFrame / inferBatch) and a validated OlVocab instance.
 *
 * Decoding algorithm (standard greedy CTC collapse):
 *   1. For each frame t in [0, frameCount), verify every logit is finite and select
 *      the argmax token ID using strict '>' (lowest token ID wins ties deterministically).
 *   2. Emit a token ID iff it is not [blankTokenId] and differs from the immediately
 *      preceding frame's argmax token ID.
 *   3. Blank tokens are never emitted and always reset repeat-suppression so repeated
 *      identical tokens separated by at least one blank remain distinct tokens.
 *   4. Convert decoded token IDs verbatim to UTF-8 via OlVocab::tokenById without
 *      splitting multibyte code points, altering Urdu script/ZWNJ, or inserting/removing
 *      whitespace. Token repetition collapse applies to token IDs, never to characters
 *      inside vocabulary strings.
 *
 * Error convention:
 *   Reuses vox::stt::OlModelError directly to avoid introducing a conflicting error enum.
 *
 * Scope boundary:
 *   Greedy decoding only (no beam search, no language model, no JNI/Kotlin integration,
 *   no trained weights).
 */
class OlCtcDecoder final {
public:
    OlCtcDecoder() = delete;

    /**
     * Zero-allocation greedy CTC decode from row-major FP32 logits to collapsed token IDs.
     *
     * Requires [logitsElementCount] >= [frameCount] * [vocabSize] (checked for overflow).
     * Checks [cancelFlag] with acquire ordering before decoding and before each frame.
     * On any error, resets [outTokenCount] and [outFramesProcessed] (and optional counters)
     * to 0 and zeroes any entries written into [outTokenIds].
     */
    static OlModelError decodeGreedyTokenIds(
        const float* logits,
        std::size_t frameCount,
        std::size_t vocabSize,
        std::size_t logitsElementCount,
        uint32_t blankTokenId,
        uint32_t* outTokenIds,
        std::size_t outTokenIdsCapacity,
        std::size_t& outTokenCount,
        std::size_t& outFramesProcessed,
        const OlCtcDecoderLimits& limits = OlCtcDecoderLimits{},
        const std::atomic<bool>* cancelFlag = nullptr,
        std::size_t* outRawNonBlankFrames = nullptr,
        std::size_t* outCollapsedDuplicates = nullptr
    ) noexcept;

    /**
     * Zero-allocation conversion of validated non-blank token IDs to a NUL-terminated
     * UTF-8 byte sequence using [vocab.tokenById].
     *
     * [tokenCount] == 0 is valid (writes '\0' and sets [outTextLength] = 0).
     * Rejects unloaded vocabularies, out-of-range IDs, blank token IDs, invalid UTF-8,
     * output byte limit violations, and insufficient [outTextCapacity] (must include
     * 1 byte for the trailing NUL terminator).
     * On any error, zeroes any bytes written into [outText] and sets [outTextLength] = 0.
     */
    static OlModelError tokensToText(
        const uint32_t* tokenIds,
        std::size_t tokenCount,
        const OlVocab& vocab,
        char* outText,
        std::size_t outTextCapacity,
        std::size_t& outTextLength,
        const OlCtcDecoderLimits& limits = OlCtcDecoderLimits{},
        const std::atomic<bool>* cancelFlag = nullptr
    ) noexcept;

    /**
     * Zero-allocation end-to-end greedy CTC decode into caller-owned token ID and UTF-8
     * text buffers. Fails atomically with cleared outputs on any error.
     */
    static OlModelError decodeGreedy(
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
        const OlCtcDecoderLimits& limits = OlCtcDecoderLimits{},
        const std::atomic<bool>* cancelFlag = nullptr,
        std::size_t* outRawNonBlankFrames = nullptr,
        std::size_t* outCollapsedDuplicates = nullptr
    ) noexcept;

    /**
     * Convenience owning overload that populates [outResult] with decoded token IDs and
     * UTF-8 text. Performs at most two bounded allocations (once for token IDs, once for
     * text bytes) with zero per-frame allocations. Clears [outResult] on entry and on any
     * error.
     */
    static OlModelError decodeGreedy(
        const float* logits,
        std::size_t frameCount,
        std::size_t vocabSize,
        std::size_t logitsElementCount,
        const OlVocab& vocab,
        OlCtcDecodeResult& outResult,
        const OlCtcDecoderLimits& limits = OlCtcDecoderLimits{},
        const std::atomic<bool>* cancelFlag = nullptr
    ) noexcept;
};

}  // namespace vox::stt

#endif  // VOX_OL_CTC_DECODER_H
