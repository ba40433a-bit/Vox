#include "OlCtcDecoder.h"
#include "OlModelFormat.h"
#include "OlVocab.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

// Allocation counter hook verifying zero heap allocations in buffer-based decoder APIs.
namespace {
std::atomic<bool> gTrackAllocs{false};
std::atomic<uint64_t> gAllocCount{0};
}  // namespace

void* operator new(std::size_t size) {
    if (gTrackAllocs.load(std::memory_order_relaxed)) {
        gAllocCount.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0u ? 1u : size);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

namespace {

using vox::stt::OlCtcDecodeResult;
using vox::stt::OlCtcDecoder;
using vox::stt::OlCtcDecoderLimits;
using vox::stt::OlModelError;
using vox::stt::OlSttError;
using vox::stt::OlVocab;

bool gLastTestSkipped = false;
std::string gLastSkipReason;

#define VOX_ASSERT_TRUE(cond)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "ASSERTION FAILED (%s:%d): %s\n", __FILE__, __LINE__, \
                         #cond);                                                       \
            return false;                                                              \
        }                                                                              \
    } while (false)

#define VOX_ASSERT_EQ(a, b)                                                            \
    do {                                                                               \
        if (!((a) == (b))) {                                                           \
            std::fprintf(stderr, "ASSERT_EQ FAILED (%s:%d): %s != %s\n", __FILE__,     \
                         __LINE__, #a, #b);                                            \
            return false;                                                              \
        }                                                                              \
    } while (false)

struct ScopedAllocGuard {
    ScopedAllocGuard() {
        gAllocCount.store(0u, std::memory_order_seq_cst);
        gTrackAllocs.store(true, std::memory_order_seq_cst);
    }
    ~ScopedAllocGuard() {
        gTrackAllocs.store(false, std::memory_order_seq_cst);
    }
    uint64_t allocations() const {
        return gAllocCount.load(std::memory_order_seq_cst);
    }
};

void appendU16Le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void appendU32Le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void appendBytes(std::vector<uint8_t>& buf, const std::string& s) {
    buf.insert(buf.end(), s.begin(), s.end());
}

// Synthetic test fixture builder using the real Phase 5B VOCABULARY v1 binary format.
// NOT a trained vocabulary or speech model.
bool buildTestVocab(
    const std::vector<std::pair<uint32_t, std::string>>& entries,
    uint32_t blankId,
    OlVocab& outVocab
) {
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlVocabPayloadVersionV1);
    appendU32Le(p, vox::stt::format::kOlVocabFlagUniqueTokens);
    appendU32Le(p, static_cast<uint32_t>(entries.size()));
    appendU32Le(p, blankId);
    appendU32Le(p, 0u);  // reserved0
    appendU32Le(p, 0u);  // reserved1
    for (const auto& kv : entries) {
        appendU32Le(p, kv.first);
        appendU16Le(p, static_cast<uint16_t>(kv.second.size()));
        appendU16Le(p, 0u);  // recordReserved
        appendBytes(p, kv.second);
    }
    return outVocab.parse(p.data(), p.size()) == OlSttError::None;
}

// Builds synthetic row-major [frames, vocabSize] logits where each target ID gets [peak].
std::vector<float> makeSyntheticLogits(
    const std::vector<uint32_t>& frameTargets,
    std::size_t vocabSize,
    float peak = 5.0f,
    float baseline = -1.0f
) {
    std::vector<float> logits(frameTargets.size() * vocabSize, baseline);
    for (std::size_t t = 0u; t < frameTargets.size(); ++t) {
        if (static_cast<std::size_t>(frameTargets[t]) < vocabSize) {
            logits[(t * vocabSize) + frameTargets[t]] = peak;
        }
    }
    return logits;
}

// --- 1. Single token, non-zero blank ID, multiple distinct tokens & tie-breaking ---
bool testBasicTokenSelectionAndOrdering() {
    OlVocab vocab;
    VOX_ASSERT_TRUE(buildTestVocab(
        {{0u, "<blank>"}, {1u, "a"}, {2u, "b"}, {3u, "c"}},
        0u,
        vocab
    ));

    // Single token.
    {
        const auto logits = makeSyntheticLogits({2u}, 4u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 1u, 4u, logits.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.framesProcessed, 1u);
        VOX_ASSERT_EQ(res.rawNonBlankFrames, 1u);
        VOX_ASSERT_EQ(res.collapsedDuplicates, 0u);
        VOX_ASSERT_EQ(res.tokenIds.size(), 1u);
        VOX_ASSERT_EQ(res.tokenIds[0], 2u);
        VOX_ASSERT_EQ(res.text, std::string("b"));
        VOX_ASSERT_TRUE(!res.trustedOrAuthentic);
        VOX_ASSERT_TRUE(!res.productionReady);
    }

    // Multiple different tokens preserve exact chronological order.
    {
        const auto logits = makeSyntheticLogits({3u, 1u, 2u}, 4u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 3u, 4u, logits.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.tokenIds.size(), 3u);
        VOX_ASSERT_EQ(res.tokenIds[0], 3u);
        VOX_ASSERT_EQ(res.tokenIds[1], 1u);
        VOX_ASSERT_EQ(res.tokenIds[2], 2u);
        VOX_ASSERT_EQ(res.text, std::string("cab"));
    }

    // Deterministic tie-breaking: lowest token ID wins when logits are equal.
    {
        const std::vector<float> tied = {
            0.0f, 2.5f, 2.5f, 1.0f,  // tie between 1 and 2 -> 1
            0.5f, 0.5f, 0.5f, 0.5f   // all tied -> 0 (blank)
        };
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(tied.data(), 2u, 4u, tied.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.tokenIds.size(), 1u);
        VOX_ASSERT_EQ(res.tokenIds[0], 1u);
        VOX_ASSERT_EQ(res.text, std::string("a"));
    }

    // Non-zero blank ID (blank == 3).
    {
        OlVocab nzVocab;
        VOX_ASSERT_TRUE(buildTestVocab(
            {{0u, "x"}, {1u, "y"}, {2u, "z"}, {3u, "<blk>"}},
            3u,
            nzVocab
        ));
        const auto logits = makeSyntheticLogits({0u, 3u, 0u, 1u, 1u, 3u, 2u}, 4u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 7u, 4u, logits.size(), nzVocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.tokenIds.size(), 4u);
        VOX_ASSERT_EQ(res.tokenIds[0], 0u);
        VOX_ASSERT_EQ(res.tokenIds[1], 0u);
        VOX_ASSERT_EQ(res.tokenIds[2], 1u);
        VOX_ASSERT_EQ(res.tokenIds[3], 2u);
        VOX_ASSERT_EQ(res.text, std::string("xxyz"));
    }
    return true;
}

// --- 2. Collapse semantics, blank separation, multi-char tokens, blank-only & empty ---
bool testCtcCollapseBlankAndEmpty() {
    OlVocab vocab;
    VOX_ASSERT_TRUE(buildTestVocab(
        {{0u, "<blank>"}, {1u, "a"}, {2u, "ll"}, {3u, "aa"}, {4u, "b"}},
        0u,
        vocab
    ));

    // Consecutive repeated tokens collapse into one.
    {
        const auto logits = makeSyntheticLogits({1u, 1u, 1u, 4u, 4u}, 5u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 5u, 5u, logits.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.tokenIds.size(), 2u);
        VOX_ASSERT_EQ(res.tokenIds[0], 1u);
        VOX_ASSERT_EQ(res.tokenIds[1], 4u);
        VOX_ASSERT_EQ(res.text, std::string("ab"));
        VOX_ASSERT_EQ(res.rawNonBlankFrames, 5u);
        VOX_ASSERT_EQ(res.collapsedDuplicates, 3u);
    }

    // Repeated token IDs separated by blank remain distinct tokens.
    {
        const auto logits = makeSyntheticLogits({1u, 0u, 1u, 0u, 0u, 1u}, 5u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 6u, 5u, logits.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.tokenIds.size(), 3u);
        VOX_ASSERT_EQ(res.text, std::string("aaa"));
        VOX_ASSERT_EQ(res.rawNonBlankFrames, 3u);
        VOX_ASSERT_EQ(res.collapsedDuplicates, 0u);
    }

    // Multi-character and repeated-character vocabulary tokens must NOT be collapsed by char.
    {
        const auto logits = makeSyntheticLogits({2u, 2u, 0u, 2u, 3u, 3u}, 5u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 6u, 5u, logits.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.tokenIds.size(), 3u);
        VOX_ASSERT_EQ(res.tokenIds[0], 2u);
        VOX_ASSERT_EQ(res.tokenIds[1], 2u);
        VOX_ASSERT_EQ(res.tokenIds[2], 3u);
        VOX_ASSERT_EQ(res.text, std::string("llllaa"));
    }

    // Blank-only input produces empty output with None status and full framesProcessed.
    {
        const auto logits = makeSyntheticLogits({0u, 0u, 0u, 0u}, 5u);
        uint32_t outIds[4] = {9u, 9u, 9u, 9u};
        char outText[16] = "dirty";
        std::size_t outCount = 99u;
        std::size_t outLen = 99u;
        std::size_t processed = 0u;
        std::size_t rawNonBlank = 99u;
        std::size_t collapsedDup = 99u;

        {
            ScopedAllocGuard guard;
            VOX_ASSERT_EQ(
                OlCtcDecoder::decodeGreedy(
                    logits.data(), 4u, 5u, logits.size(), vocab,
                    outIds, 4u, outCount, outText, sizeof(outText), outLen, processed,
                    OlCtcDecoderLimits{}, nullptr, &rawNonBlank, &collapsedDup
                ),
                OlModelError::None
            );
            VOX_ASSERT_EQ(guard.allocations(), 0ULL);
        }
        VOX_ASSERT_EQ(outCount, 0u);
        VOX_ASSERT_EQ(outLen, 0u);
        VOX_ASSERT_EQ(outText[0], '\0');
        VOX_ASSERT_EQ(processed, 4u);
        VOX_ASSERT_EQ(rawNonBlank, 0u);
        VOX_ASSERT_EQ(collapsedDup, 0u);
    }

    // Empty input (frameCount == 0) returns EmptyInput cleanly even with null logits.
    {
        OlCtcDecodeResult res;
        res.text = "stale";
        res.framesProcessed = 7u;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(nullptr, 0u, 5u, 0u, vocab, res),
                      OlModelError::EmptyInput);
        VOX_ASSERT_TRUE(res.tokenIds.empty());
        VOX_ASSERT_TRUE(res.text.empty());
        VOX_ASSERT_EQ(res.framesProcessed, 0u);
    }
    return true;
}

// --- 3. UTF-8, Urdu script, ZWNJ, Roman Urdu, and mixed Urdu-English sequences ---
bool testMultilingualUtf8Tokens() {
    const std::string sp = " ";
    const std::string salamUr = "\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85";                 // "سلام"
    const std::string pakistanUr = "\xD9\xBE\xD8\xA7\xDA\xA9\xD8\xB3\xD8\xAA\xD8\xA7\xD9\x86"; // "پاکستان"
    const std::string awazUr = "\xD8\xA2\xD9\x88\xD8\xA7\xD8\xB2";                  // "آواز"
    const std::string zwnjUr = "\xD9\x85\xDB\x8C\xE2\x80\x8C\xDA\xA9\xDB\x8C";      // "می‌کی"

    OlVocab vocab;
    VOX_ASSERT_TRUE(buildTestVocab(
        {
            {0u, "<blank>"},
            {1u, sp},
            {2u, salamUr},
            {3u, pakistanUr},
            {4u, awazUr},
            {5u, zwnjUr},
            {6u, "aap"},
            {7u, "kaise"},
            {8u, "Vox"},
            {9u, "ready"}
        },
        0u,
        vocab
    ));

    // Urdu Arabic-script with ZWNJ preserved byte-for-byte.
    {
        const auto logits = makeSyntheticLogits({2u, 2u, 0u, 1u, 3u, 1u, 5u, 5u}, 10u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 8u, 10u, logits.size(), vocab, res),
                      OlModelError::None);
        const std::string expected = salamUr + sp + pakistanUr + sp + zwnjUr;
        VOX_ASSERT_EQ(res.text, expected);
        VOX_ASSERT_TRUE(OlVocab::isValidUtf8(
            reinterpret_cast<const uint8_t*>(res.text.data()), res.text.size(), true));
    }

    // Roman Urdu sequence.
    {
        const auto logits = makeSyntheticLogits({6u, 0u, 1u, 7u, 7u}, 10u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 5u, 10u, logits.size(), vocab, res),
                      OlModelError::None);
        VOX_ASSERT_EQ(res.text, std::string("aap kaise"));
    }

    // Mixed Urdu-English sequence.
    {
        const auto logits = makeSyntheticLogits({8u, 1u, 4u, 0u, 4u, 1u, 9u}, 10u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 7u, 10u, logits.size(), vocab, res),
                      OlModelError::None);
        const std::string expected = "Vox " + awazUr + awazUr + " ready";
        VOX_ASSERT_EQ(res.text, expected);
        VOX_ASSERT_TRUE(OlVocab::isValidUtf8(
            reinterpret_cast<const uint8_t*>(res.text.data()), res.text.size(), true));
    }
    return true;
}

// --- 4. Input validation: blank ID, vocab ID, dimensions, overflow, NaN/Inf ---
bool testValidationAndNonFiniteRejection() {
    OlVocab vocab;
    VOX_ASSERT_TRUE(buildTestVocab({{0u, "<blank>"}, {1u, "ok"}, {2u, "go"}}, 0u, vocab));

    // Unloaded vocabulary rejected.
    {
        OlVocab emptyVocab;
        const auto logits = makeSyntheticLogits({1u}, 3u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(logits.data(), 1u, 3u, logits.size(), emptyVocab, res),
            OlModelError::InvalidModelState
        );
    }

    // Vocab size mismatch rejected.
    {
        const auto logits = makeSyntheticLogits({1u}, 4u);
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 1u, 4u, logits.size(), vocab, res),
                      OlModelError::DimensionMismatch);
    }

    // Invalid blankTokenId (>= vocabSize) rejected.
    {
        const auto logits = makeSyntheticLogits({1u}, 3u);
        uint32_t outIds[1] = {0u};
        std::size_t outCount = 0u;
        std::size_t processed = 0u;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(
                logits.data(), 1u, 3u, logits.size(), 3u,
                outIds, 1u, outCount, processed
            ),
            OlModelError::InvalidArgument
        );
    }

    // Invalid token IDs (out-of-range and blank ID) rejected by tokensToText.
    {
        char outText[16] = "dirty";
        std::size_t outLen = 99u;
        const uint32_t badRange[1] = {99u};
        VOX_ASSERT_EQ(
            OlCtcDecoder::tokensToText(badRange, 1u, vocab, outText, sizeof(outText), outLen),
            OlModelError::InvalidArgument
        );
        VOX_ASSERT_EQ(outLen, 0u);
        VOX_ASSERT_EQ(outText[0], '\0');

        const uint32_t badBlank[1] = {0u};
        VOX_ASSERT_EQ(
            OlCtcDecoder::tokensToText(badBlank, 1u, vocab, outText, sizeof(outText), outLen),
            OlModelError::InvalidArgument
        );
        VOX_ASSERT_EQ(outLen, 0u);
    }

    // Null pointers, zero vocabSize, undersized logitsElementCount, multiplication overflow.
    {
        uint32_t outIds[4]{};
        std::size_t outCount = 0u;
        std::size_t processed = 0u;
        const auto logits = makeSyntheticLogits({1u, 2u}, 3u);

        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(nullptr, 2u, 3u, 6u, 0u, outIds, 4u, outCount, processed),
            OlModelError::InvalidArgument
        );
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(logits.data(), 2u, 0u, 6u, 0u, outIds, 4u, outCount, processed),
            OlModelError::InvalidArgument
        );
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(logits.data(), 2u, 3u, 5u, 0u, outIds, 4u, outCount, processed),
            OlModelError::BufferTooSmall
        );
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(
                logits.data(), std::numeric_limits<std::size_t>::max(), 2u,
                std::numeric_limits<std::size_t>::max(), 0u, outIds, 4u, outCount, processed
            ),
            OlModelError::AllocationLimitExceeded
        );
    }

    // NaN, +Inf, and -Inf rejected even in non-winning positions; partial outputs zeroed.
    const float badValues[3] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()
    };
    for (float bad : badValues) {
        std::vector<float> logits = {
            -1.0f, 10.0f, -1.0f,   // valid frame 0 -> token 1 ("ok")
            -1.0f, -1.0f, bad      // frame 1 contains non-finite value
        };
        uint32_t outIds[2] = {77u, 77u};
        char outText[16] = "stale";
        std::size_t outCount = 99u;
        std::size_t outLen = 99u;
        std::size_t processed = 99u;

        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(
                logits.data(), 2u, 3u, logits.size(), vocab,
                outIds, 2u, outCount, outText, sizeof(outText), outLen, processed
            ),
            OlModelError::NonFiniteValue
        );
        VOX_ASSERT_EQ(outCount, 0u);
        VOX_ASSERT_EQ(outLen, 0u);
        VOX_ASSERT_EQ(processed, 0u);
        VOX_ASSERT_EQ(outIds[0], 0u);
        VOX_ASSERT_EQ(outText[0], '\0');
    }
    return true;
}

// --- 5. Bounds, memory limits, cancellation, and deterministic repeated execution ---
bool testBoundsLimitsCancellationAndDeterminism() {
    OlVocab vocab;
    VOX_ASSERT_TRUE(buildTestVocab({{0u, "<blank>"}, {1u, "hi"}, {2u, "lo"}}, 0u, vocab));

    // Maximum supported frame count (kMaxCtcDecodeFrames) succeeds; +1 fails.
    {
        const std::size_t maxFrames = static_cast<std::size_t>(vox::stt::kMaxCtcDecodeFrames);
        std::vector<uint32_t> targets(maxFrames, 0u);
        targets[0] = 1u;
        targets[maxFrames - 1u] = 2u;
        const auto maxLogits = makeSyntheticLogits(targets, 3u);

        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(maxLogits.data(), maxFrames, 3u, maxLogits.size(), vocab, res),
            OlModelError::None
        );
        VOX_ASSERT_EQ(res.framesProcessed, maxFrames);
        VOX_ASSERT_EQ(res.tokenIds.size(), 2u);
        VOX_ASSERT_EQ(res.text, std::string("hilo"));

        uint32_t outIds[2]{};
        std::size_t outCount = 0u;
        std::size_t processed = 0u;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(
                maxLogits.data(), maxFrames + 1u, 3u, maxLogits.size(), 0u,
                outIds, 2u, outCount, processed
            ),
            OlModelError::AllocationLimitExceeded
        );
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedyTokenIds(
                maxLogits.data(), 1u,
                static_cast<std::size_t>(vox::stt::kMaxCtcVocabSize) + 1u,
                static_cast<std::size_t>(vox::stt::kMaxCtcVocabSize) + 1u,
                0u, outIds, 2u, outCount, processed
            ),
            OlModelError::AllocationLimitExceeded
        );
    }

    // Output token capacity & maxOutputTokens (including collapse fitting under limit).
    {
        const auto logits = makeSyntheticLogits({1u, 1u, 1u, 2u, 1u}, 3u);  // collapses to [1, 2, 1]
        OlCtcDecoderLimits lim;
        lim.maxOutputTokens = 2u;
        OlCtcDecodeResult res;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(logits.data(), 5u, 3u, logits.size(), vocab, res, lim),
            OlModelError::AllocationLimitExceeded
        );
        VOX_ASSERT_TRUE(res.tokenIds.empty());
        VOX_ASSERT_TRUE(res.text.empty());

        // Collapses to [1, 2] which fits maxOutputTokens = 2 even though frameCount = 5 > 2.
        const auto fitsLogits = makeSyntheticLogits({1u, 1u, 1u, 2u, 2u}, 3u);
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(fitsLogits.data(), 5u, 3u, fitsLogits.size(), vocab, res, lim),
            OlModelError::None
        );
        VOX_ASSERT_EQ(res.text, std::string("hilo"));

        // BufferTooSmall when caller token buffer is undersized.
        uint32_t smallIds[2] = {9u, 9u};
        char textBuf[16] = "stale";
        std::size_t outCount = 99u;
        std::size_t outLen = 99u;
        std::size_t processed = 99u;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(
                logits.data(), 5u, 3u, logits.size(), vocab,
                smallIds, 2u, outCount, textBuf, sizeof(textBuf), outLen, processed
            ),
            OlModelError::BufferTooSmall
        );
        VOX_ASSERT_EQ(outCount, 0u);
        VOX_ASSERT_EQ(smallIds[0], 0u);
        VOX_ASSERT_EQ(smallIds[1], 0u);

        // BufferTooSmall when text buffer omits room for NUL terminator ("hilo" needs 5 bytes).
        uint32_t idsOk[2] = {0u, 0u};
        char exactNoNul[4] = {'z', 'z', 'z', 'z'};
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(
                fitsLogits.data(), 5u, 3u, fitsLogits.size(), vocab,
                idsOk, 2u, outCount, exactNoNul, sizeof(exactNoNul), outLen, processed
            ),
            OlModelError::BufferTooSmall
        );
        VOX_ASSERT_EQ(outCount, 0u);
        VOX_ASSERT_EQ(idsOk[0], 0u);  // cleared after text failure
        VOX_ASSERT_EQ(idsOk[1], 0u);

        // maxOutputTextBytes exceeded.
        OlCtcDecoderLimits byteLim;
        byteLim.maxOutputTextBytes = 3u;
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(fitsLogits.data(), 5u, 3u, fitsLogits.size(), vocab, res, byteLim),
            OlModelError::AllocationLimitExceeded
        );
        VOX_ASSERT_TRUE(res.text.empty());
        VOX_ASSERT_TRUE(res.tokenIds.empty());
    }

    // Cancellation clears outputs and allocates zero heap bytes on buffer overloads.
    {
        const auto logits = makeSyntheticLogits({1u, 2u}, 3u);
        std::atomic<bool> cancel{true};
        uint32_t outIds[2] = {55u, 55u};
        char outText[16] = "dirty";
        std::size_t outCount = 99u;
        std::size_t outLen = 99u;
        std::size_t processed = 99u;

        {
            ScopedAllocGuard guard;
            VOX_ASSERT_EQ(
                OlCtcDecoder::decodeGreedy(
                    logits.data(), 2u, 3u, logits.size(), vocab,
                    outIds, 2u, outCount, outText, sizeof(outText), outLen, processed,
                    OlCtcDecoderLimits{}, &cancel
                ),
                OlModelError::Cancelled
            );
            VOX_ASSERT_EQ(guard.allocations(), 0ULL);
        }
        VOX_ASSERT_EQ(outCount, 0u);
        VOX_ASSERT_EQ(outLen, 0u);
        VOX_ASSERT_EQ(processed, 0u);
        VOX_ASSERT_EQ(outText[0], '\0');

        OlCtcDecodeResult res;
        res.text = "stale";
        VOX_ASSERT_EQ(
            OlCtcDecoder::decodeGreedy(
                logits.data(), 2u, 3u, logits.size(), vocab, res, OlCtcDecoderLimits{}, &cancel
            ),
            OlModelError::Cancelled
        );
        VOX_ASSERT_TRUE(res.tokenIds.empty());
        VOX_ASSERT_TRUE(res.text.empty());
        VOX_ASSERT_EQ(res.framesProcessed, 0u);
    }

    // Deterministic repeated execution (zero alloc on buffer overload).
    {
        const auto logits = makeSyntheticLogits({1u, 1u, 0u, 1u, 2u, 2u, 0u, 2u}, 3u);
        OlCtcDecodeResult first;
        VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 8u, 3u, logits.size(), vocab, first),
                      OlModelError::None);
        for (int run = 0; run < 5; ++run) {
            OlCtcDecodeResult again;
            VOX_ASSERT_EQ(OlCtcDecoder::decodeGreedy(logits.data(), 8u, 3u, logits.size(), vocab, again),
                          OlModelError::None);
            VOX_ASSERT_EQ(again.tokenIds, first.tokenIds);
            VOX_ASSERT_EQ(again.text, first.text);
            VOX_ASSERT_EQ(again.framesProcessed, first.framesProcessed);
            VOX_ASSERT_EQ(again.rawNonBlankFrames, first.rawNonBlankFrames);
            VOX_ASSERT_EQ(again.collapsedDuplicates, first.collapsedDuplicates);
            VOX_ASSERT_TRUE(!again.trustedOrAuthentic);
            VOX_ASSERT_TRUE(!again.productionReady);
        }

        uint32_t outIds[8]{};
        char outText[32]{};
        std::size_t outCount = 0u;
        std::size_t outLen = 0u;
        std::size_t processed = 0u;
        {
            ScopedAllocGuard guard;
            VOX_ASSERT_EQ(
                OlCtcDecoder::decodeGreedy(
                    logits.data(), 8u, 3u, logits.size(), vocab,
                    outIds, 8u, outCount, outText, sizeof(outText), outLen, processed
                ),
                OlModelError::None
            );
            VOX_ASSERT_EQ(guard.allocations(), 0ULL);
        }
        VOX_ASSERT_EQ(outCount, first.tokenIds.size());
        VOX_ASSERT_EQ(outLen, first.text.size());
        VOX_ASSERT_EQ(std::string(outText, outLen), first.text);
    }

    return true;
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        bool (*fn)();
    };

    const TestCase cases[] = {
        {"testBasicTokenSelectionAndOrdering", testBasicTokenSelectionAndOrdering},
        {"testCtcCollapseBlankAndEmpty", testCtcCollapseBlankAndEmpty},
        {"testMultilingualUtf8Tokens", testMultilingualUtf8Tokens},
        {"testValidationAndNonFiniteRejection", testValidationAndNonFiniteRejection},
        {"testBoundsLimitsCancellationAndDeterminism", testBoundsLimitsCancellationAndDeterminism},
    };

    int passed = 0;
    int skipped = 0;
    const int total = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (const auto& c : cases) {
        gLastTestSkipped = false;
        gLastSkipReason.clear();
        std::printf("[RUN ] %s\n", c.name);
        if (!c.fn()) {
            std::fprintf(stderr, "[FAIL] %s\n", c.name);
            return 1;
        }
        if (gLastTestSkipped) {
            std::printf("[SKIP] %s (%s)\n", c.name, gLastSkipReason.c_str());
            ++skipped;
        } else {
            std::printf("[PASS] %s\n", c.name);
            ++passed;
        }
    }
    std::printf("\nOlCtcDecoderTest summary: %d passed, %d skipped, %d total.\n",
                passed, skipped, total);
    return 0;
}
