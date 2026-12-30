#include "OlVocab.h"

#include <algorithm>
#include <limits>
#include <new>
#include <utility>

namespace vox::stt {

namespace {

inline bool isContinuationByte(uint8_t b) noexcept {
    return (b & 0xC0u) == 0x80u;
}

inline void setError(std::string* outError, const char* msg) {
    if (outError != nullptr && msg != nullptr) {
        *outError = msg;
    }
}

}  // namespace

bool OlVocab::isValidUtf8(const uint8_t* data, std::size_t size, bool rejectNul) noexcept {
    if (size == 0u) {
        return true;
    }
    if (data == nullptr) {
        return false;
    }

    std::size_t i = 0;
    while (i < size) {
        const uint8_t b0 = data[i];
        if (b0 <= 0x7Fu) {
            if (rejectNul && b0 == 0x00u) {
                return false;
            }
            ++i;
            continue;
        }

        // Reject stray continuation bytes (0x80..0xBF) and overlong 2-byte leads (0xC0..0xC1).
        if (b0 < 0xC2u) {
            return false;
        }

        if (b0 <= 0xDFu) {
            if ((size - i) < 2u || !isContinuationByte(data[i + 1u])) {
                return false;
            }
            i += 2u;
            continue;
        }

        if (b0 <= 0xEFu) {
            if ((size - i) < 3u) {
                return false;
            }
            const uint8_t b1 = data[i + 1u];
            const uint8_t b2 = data[i + 2u];
            if (!isContinuationByte(b1) || !isContinuationByte(b2)) {
                return false;
            }
            // Reject overlong 3-byte sequences (< U+0800).
            if (b0 == 0xE0u && b1 < 0xA0u) {
                return false;
            }
            // Reject UTF-16 surrogate code points (U+D800..U+DFFF).
            if (b0 == 0xEDu && b1 > 0x9Fu) {
                return false;
            }
            i += 3u;
            continue;
        }

        if (b0 <= 0xF4u) {
            if ((size - i) < 4u) {
                return false;
            }
            const uint8_t b1 = data[i + 1u];
            const uint8_t b2 = data[i + 2u];
            const uint8_t b3 = data[i + 3u];
            if (!isContinuationByte(b1) || !isContinuationByte(b2) || !isContinuationByte(b3)) {
                return false;
            }
            // Reject overlong 4-byte sequences (< U+10000).
            if (b0 == 0xF0u && b1 < 0x90u) {
                return false;
            }
            // Reject code points above U+10FFFF.
            if (b0 == 0xF4u && b1 > 0x8Fu) {
                return false;
            }
            i += 4u;
            continue;
        }

        // 0xF5..0xFF are never valid in UTF-8.
        return false;
    }

    return true;
}

void OlVocab::clear() noexcept {
    loaded_ = false;
    payloadVersion_ = 0;
    vocabFlags_ = 0;
    blankTokenId_ = 0;
    tokensById_.clear();
    idByToken_.clear();
}

OlSttError OlVocab::parse(
    const uint8_t* data,
    std::size_t size,
    uint32_t maxTokens,
    uint32_t maxTokenBytes,
    std::string* outError
) {
    clear();
    if (outError != nullptr) {
        outError->clear();
    }

    if (data == nullptr || size == 0u) {
        setError(outError, "Vocabulary section is empty or null.");
        return OlSttError::InvalidVocabulary;
    }
    if (static_cast<uint64_t>(size) > kMaxVocabSectionBytes) {
        setError(outError, "Vocabulary section exceeds maximum allowed byte size.");
        return OlSttError::AllocationLimitExceeded;
    }
    if (size < format::kOlVocabHeaderBytes) {
        setError(outError, "Vocabulary header is truncated.");
        return OlSttError::InvalidVocabulary;
    }

    const uint32_t effectiveMaxTokens = std::min(maxTokens, kMaxVocabTokenCount);
    const uint32_t effectiveMaxTokenBytes = std::min(maxTokenBytes, kMaxVocabTokenBytes);
    if (effectiveMaxTokens == 0u || effectiveMaxTokenBytes == 0u) {
        setError(outError, "Invalid vocabulary parsing limits.");
        return OlSttError::InvalidArgument;
    }

    uint32_t version = 0;
    uint32_t flags = 0;
    uint32_t tokenCount = 0;
    uint32_t blankId = 0;
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;

    if (!format::readU32Le(data, size, 0x00u, version) ||
        !format::readU32Le(data, size, 0x04u, flags) ||
        !format::readU32Le(data, size, 0x08u, tokenCount) ||
        !format::readU32Le(data, size, 0x0Cu, blankId) ||
        !format::readU32Le(data, size, 0x10u, reserved0) ||
        !format::readU32Le(data, size, 0x14u, reserved1)) {
        setError(outError, "Failed reading vocabulary header.");
        return OlSttError::InvalidVocabulary;
    }

    if (version != format::kOlVocabPayloadVersionV1) {
        setError(outError, "Unsupported vocabulary payload version.");
        return OlSttError::UnsupportedConfigVersion;
    }
    if ((flags & ~format::kOlKnownVocabFlagsMask) != 0u) {
        setError(outError, "Vocabulary header contains unsupported flag bits.");
        return OlSttError::InvalidVocabulary;
    }
    if (reserved0 != 0u || reserved1 != 0u) {
        setError(outError, "Vocabulary header contains nonzero reserved fields.");
        return OlSttError::NonZeroReservedField;
    }
    if (tokenCount == 0u) {
        setError(outError, "Vocabulary token count must be greater than zero.");
        return OlSttError::InvalidVocabulary;
    }
    if (tokenCount > effectiveMaxTokens) {
        setError(outError, "Vocabulary token count exceeds allowed limit.");
        return OlSttError::AllocationLimitExceeded;
    }
    if (blankId >= tokenCount) {
        setError(outError, "Vocabulary blank token ID is out of range.");
        return OlSttError::InvalidVocabulary;
    }

    // Overflow-safe lower-bound check before reserving storage:
    // each record requires 8 header bytes + at least 1 UTF-8 byte.
    const uint64_t minRecordBytes = static_cast<uint64_t>(format::kOlVocabRecordHeaderBytes) + 1ULL;
    uint64_t minPayloadBytes = 0;
    if (!format::checkedMulU64(tokenCount, minRecordBytes, minPayloadBytes)) {
        setError(outError, "Vocabulary size calculation overflowed.");
        return OlSttError::IntegerOverflow;
    }
    uint64_t minTotalBytes = 0;
    if (!format::checkedAddU64(format::kOlVocabHeaderBytes, minPayloadBytes, minTotalBytes)) {
        setError(outError, "Vocabulary size calculation overflowed.");
        return OlSttError::IntegerOverflow;
    }
    if (static_cast<uint64_t>(size) < minTotalBytes) {
        setError(outError, "Vocabulary payload is truncated for declared token count.");
        return OlSttError::InvalidVocabulary;
    }

    // v1 defines vocabulary tokens as unique.
    const bool enforceUniqueTokens = true;

    try {
        std::vector<std::string> tempTokens(tokenCount);
        std::vector<uint8_t> seenId(tokenCount, 0u);
        std::unordered_map<std::string, uint32_t> tempLookup;
        tempLookup.reserve(tokenCount);

        std::size_t offset = format::kOlVocabHeaderBytes;
        for (uint32_t idx = 0; idx < tokenCount; ++idx) {
            if (offset > size || (size - offset) < format::kOlVocabRecordHeaderBytes) {
                setError(outError, "Vocabulary record header is truncated.");
                return OlSttError::InvalidVocabulary;
            }

            uint32_t tokenId = 0;
            uint16_t byteLen = 0;
            uint16_t recordReserved = 0;
            if (!format::readU32Le(data, size, offset + 0x00u, tokenId) ||
                !format::readU16Le(data, size, offset + 0x04u, byteLen) ||
                !format::readU16Le(data, size, offset + 0x06u, recordReserved)) {
                setError(outError, "Failed decoding vocabulary record header.");
                return OlSttError::InvalidVocabulary;
            }
            offset += format::kOlVocabRecordHeaderBytes;

            if (recordReserved != 0u) {
                setError(outError, "Vocabulary record contains nonzero reserved field.");
                return OlSttError::NonZeroReservedField;
            }
            if (tokenId >= tokenCount) {
                setError(outError, "Vocabulary token ID is out of declared range.");
                return OlSttError::InvalidVocabulary;
            }
            if (seenId[tokenId] != 0u) {
                setError(outError, "Duplicate token ID found in vocabulary.");
                return OlSttError::InvalidVocabulary;
            }
            if (byteLen == 0u) {
                setError(outError, "Vocabulary token byte length must be greater than zero.");
                return OlSttError::InvalidVocabulary;
            }
            if (byteLen > effectiveMaxTokenBytes) {
                setError(outError, "Vocabulary token length exceeds allowed limit.");
                return OlSttError::AllocationLimitExceeded;
            }
            if (byteLen > (size - offset)) {
                setError(outError, "Vocabulary token payload is truncated.");
                return OlSttError::InvalidVocabulary;
            }

            const uint8_t* tokenBytes = data + offset;
            if (!isValidUtf8(tokenBytes, byteLen, /*rejectNul=*/true)) {
                setError(outError, "Vocabulary token contains invalid UTF-8 sequence.");
                return OlSttError::InvalidVocabulary;
            }

            std::string tokenStr(reinterpret_cast<const char*>(tokenBytes), byteLen);
            offset += byteLen;

            if (enforceUniqueTokens) {
                const auto [it, inserted] = tempLookup.emplace(tokenStr, tokenId);
                (void)it;
                if (!inserted) {
                    setError(outError, "Duplicate token string found in vocabulary.");
                    return OlSttError::InvalidVocabulary;
                }
            }

            seenId[tokenId] = 1u;
            tempTokens[tokenId] = std::move(tokenStr);
        }

        if (offset != size) {
            setError(outError, "Vocabulary section contains unexpected trailing bytes.");
            return OlSttError::InvalidVocabulary;
        }

        // Verify every ID in [0, tokenCount) was assigned (guaranteed by pigeonhole principle).
        for (uint8_t seen : seenId) {
            if (seen == 0u) {
                setError(outError, "Vocabulary is missing one or more token IDs.");
                return OlSttError::InvalidVocabulary;
            }
        }

        payloadVersion_ = version;
        vocabFlags_ = flags;
        blankTokenId_ = blankId;
        tokensById_ = std::move(tempTokens);
        idByToken_ = std::move(tempLookup);
        loaded_ = true;
        return OlSttError::None;
    } catch (const std::bad_alloc&) {
        clear();
        setError(outError, "Out of memory while parsing vocabulary.");
        return OlSttError::OutOfMemory;
    }
}

const std::string* OlVocab::tokenById(uint32_t tokenId) const noexcept {
    if (!loaded_ || tokenId >= tokensById_.size()) {
        return nullptr;
    }
    return &tokensById_[tokenId];
}

bool OlVocab::findIdByToken(const std::string& token, uint32_t& outTokenId) const noexcept {
    if (!loaded_) {
        return false;
    }
    const auto it = idByToken_.find(token);
    if (it == idByToken_.end()) {
        return false;
    }
    outTokenId = it->second;
    return true;
}

}  // namespace vox::stt
