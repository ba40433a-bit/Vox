#ifndef VOX_OL_VOCAB_H
#define VOX_OL_VOCAB_H

#include "OlModelFormat.h"
#include "OlSttTypes.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vox::stt {

/**
 * Deterministic, bounded UTF-8 vocabulary parser and validator for ".ol" v1 containers.
 *
 * Binary payload format (VOCABULARY section v1, little-endian):
 *   0x00  u32  payloadVersion (must equal 1)
 *   0x04  u32  vocabFlags (bit 0 = UNIQUE_TOKENS; all other bits must be 0)
 *   0x08  u32  tokenCount (1..min(maxTokens, kMaxVocabTokenCount))
 *   0x0C  u32  blankTokenId (must be < tokenCount)
 *   0x10  u32  reserved0 (must equal 0)
 *   0x14  u32  reserved1 (must equal 0)
 *   Followed by exactly [tokenCount] records:
 *     u32  tokenId (unique, in range [0, tokenCount))
 *     u16  byteLength (1..min(maxTokenBytes, kMaxVocabTokenBytes))
 *     u16  recordReserved (must equal 0)
 *     byte[byteLength]  strict UTF-8 token bytes (no NUL bytes, no replacement)
 *   Trailing bytes are rejected.
 *
 * Script handling:
 *   Accepts valid UTF-8 tokens across English, Urdu Arabic-script, Roman Urdu,
 *   and mixed-script content. Never translates, transliterates, or alters tokens.
 */
class OlVocab final {
public:
    OlVocab() = default;

    /**
     * Strict RFC 3629 UTF-8 validator.
     * Rejects malformed sequences, overlong encodings, UTF-16 surrogates (U+D800..U+DFFF),
     * invalid continuation bytes, code points > U+10FFFF, and embedded NUL bytes.
     */
    static bool isValidUtf8(const uint8_t* data, std::size_t size, bool rejectNul = true) noexcept;

    void clear() noexcept;

    /**
     * Parses and validates a VOCABULARY v1 section payload.
     * On any failure, clears internal state and returns an explicit OlSttError.
     */
    OlSttError parse(
        const uint8_t* data,
        std::size_t size,
        uint32_t maxTokens = kMaxVocabTokenCount,
        uint32_t maxTokenBytes = kMaxVocabTokenBytes,
        std::string* outError = nullptr
    );

    bool isLoaded() const noexcept { return loaded_; }
    uint32_t payloadVersion() const noexcept { return payloadVersion_; }
    uint32_t vocabFlags() const noexcept { return vocabFlags_; }
    uint32_t tokenCount() const noexcept { return static_cast<uint32_t>(tokensById_.size()); }
    uint32_t blankTokenId() const noexcept { return blankTokenId_; }

    const std::string* tokenById(uint32_t tokenId) const noexcept;
    bool findIdByToken(const std::string& token, uint32_t& outTokenId) const noexcept;

private:
    bool loaded_ = false;
    uint32_t payloadVersion_ = 0;
    uint32_t vocabFlags_ = 0;
    uint32_t blankTokenId_ = 0;
    std::vector<std::string> tokensById_;
    std::unordered_map<std::string, uint32_t> idByToken_;
};

}  // namespace vox::stt

#endif  // VOX_OL_VOCAB_H
