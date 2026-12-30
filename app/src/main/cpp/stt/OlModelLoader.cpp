#include "OlModelLoader.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_set>
#include <utility>

#if defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define VOX_OL_HAS_POSIX_FS 1
#else
#define VOX_OL_HAS_POSIX_FS 0
#endif

namespace vox::stt::integrity {

namespace {

constexpr std::array<uint32_t, 64> kSha256RoundConstants = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t readU32Be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline void writeU32Be(uint32_t v, uint8_t* out) noexcept {
    out[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    out[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    out[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    out[3] = static_cast<uint8_t>(v & 0xFFu);
}

constexpr std::array<uint32_t, 256> makeCrc32cTable() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t crc = i;
        for (int b = 0; b < 8; ++b) {
            if ((crc & 1u) != 0u) {
                crc = (crc >> 1u) ^ format::kCrc32cPolyReflected;
            } else {
                crc >>= 1u;
            }
        }
        table[i] = crc;
    }
    return table;
}

constexpr std::array<uint32_t, 256> kCrc32cTable = makeCrc32cTable();

}  // namespace

Sha256Hasher::Sha256Hasher() noexcept {
    reset();
}

void Sha256Hasher::reset() noexcept {
    state_ = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    buffer_.fill(0u);
    bufferUsed_ = 0;
    totalBits_ = 0;
    finalized_ = false;
}

void Sha256Hasher::processBlock(const uint8_t block[64]) noexcept {
    uint32_t w[64]{};
    for (std::size_t i = 0; i < 16u; ++i) {
        w[i] = readU32Be(block + (i * 4u));
    }
    for (std::size_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (std::size_t i = 0; i < 64u; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + kSha256RoundConstants[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256Hasher::update(const uint8_t* data, std::size_t size) noexcept {
    if (finalized_ || data == nullptr || size == 0u) {
        return;
    }

    totalBits_ += static_cast<uint64_t>(size) * 8ULL;

    std::size_t offset = 0;
    if (bufferUsed_ > 0u) {
        const std::size_t toCopy = std::min(64u - bufferUsed_, size);
        std::memcpy(buffer_.data() + bufferUsed_, data, toCopy);
        bufferUsed_ += toCopy;
        offset += toCopy;
        if (bufferUsed_ == 64u) {
            processBlock(buffer_.data());
            bufferUsed_ = 0;
        }
    }

    while ((size - offset) >= 64u) {
        processBlock(data + offset);
        offset += 64u;
    }

    if (offset < size) {
        const std::size_t remaining = size - offset;
        std::memcpy(buffer_.data(), data + offset, remaining);
        bufferUsed_ = remaining;
    }
}

void Sha256Hasher::finalize(std::array<uint8_t, 32>& outDigest) noexcept {
    if (finalized_) {
        outDigest.fill(0u);
        return;
    }
    finalized_ = true;

    buffer_[bufferUsed_++] = 0x80u;
    if (bufferUsed_ > 56u) {
        std::memset(buffer_.data() + bufferUsed_, 0, 64u - bufferUsed_);
        processBlock(buffer_.data());
        bufferUsed_ = 0;
    }

    std::memset(buffer_.data() + bufferUsed_, 0, 56u - bufferUsed_);
    for (int i = 0; i < 8; ++i) {
        buffer_[56 + i] = static_cast<uint8_t>((totalBits_ >> ((7 - i) * 8)) & 0xFFu);
    }
    processBlock(buffer_.data());

    for (std::size_t i = 0; i < 8u; ++i) {
        writeU32Be(state_[i], outDigest.data() + (i * 4u));
    }
}

std::array<uint8_t, 32> computeSha256(const uint8_t* data, std::size_t size) noexcept {
    Sha256Hasher hasher;
    hasher.update(data, size);
    std::array<uint8_t, 32> digest{};
    hasher.finalize(digest);
    return digest;
}

bool constantTimeEqual32(const uint8_t* lhs, const uint8_t* rhs) noexcept {
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }
    uint8_t diff = 0u;
    for (std::size_t i = 0; i < 32u; ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(lhs[i] ^ rhs[i]));
    }
    return diff == 0u;
}

uint32_t computeCrc32c(const uint8_t* data, std::size_t size) noexcept {
    uint32_t crc = format::kCrc32cInit;
    if (data != nullptr) {
        for (std::size_t i = 0; i < size; ++i) {
            const uint8_t idx = static_cast<uint8_t>((crc ^ data[i]) & 0xFFu);
            crc = (crc >> 8u) ^ kCrc32cTable[idx];
        }
    }
    return crc ^ format::kCrc32cXorOut;
}

}  // namespace vox::stt::integrity

namespace vox::stt {

void OlModelLoadResult::resetToFailure(
    OlSttStatus failStatus,
    OlSttError failError,
    const std::string& message
) {
    status = failStatus;
    error = failError;
    errorMessage = message;

    structurallyValid = false;
    integrityChecksPassed = false;
    configSupported = false;
    flagTrainedValidatedPresent = false;
    hasIntegritySigSection = false;
    trustedOrAuthentic = false;
    productionReady = false;
    signatureVerified = false;

    formatVersion = 0;
    architectureId = OlArchitectureId::Unknown;
    totalFileSize = 0;
    creationTimestamp = 0;
    sha256Digest.fill(0u);

    metadata = OlMetadataInfo{};
    frontendConfig = OlFrontendConfigData{};
    modelConfig = OlModelConfigData{};
    languageConfig = OlLanguageConfigData{};
    hasDecoderConfig = false;
    decoderConfig = OlDecoderConfigData{};
    hasWeights = false;
    weightsDataOffset = 0;
    weightsDataByteSize = 0;
    tensorDescriptors.clear();
    hasDevNotesJson = false;
    devNotesByteSize = 0;
    sections.clear();
    vocabulary.clear();
}

namespace {

struct EffectiveLimits {
    uint64_t maxFileSizeBytes = kMaxModelFileSizeBytes;
    uint32_t maxSectionCount = kMaxSectionCount;
    uint64_t maxSingleSectionSizeBytes = kMaxSingleSectionSizeBytes;
    uint32_t maxVocabTokens = kMaxVocabTokenCount;
    uint32_t maxVocabTokenBytes = kMaxVocabTokenBytes;
    uint32_t maxTensorCount = kMaxTensorCount;
    uint64_t maxWeightsDataBytes = kMaxWeightsDataBytes;
};

EffectiveLimits clampLimits(const OlLoadLimits& raw) noexcept {
    EffectiveLimits eff;
    eff.maxFileSizeBytes = std::min(raw.maxFileSizeBytes, kMaxModelFileSizeBytes);
    eff.maxSectionCount = std::min(raw.maxSectionCount, kMaxSectionCount);
    eff.maxSingleSectionSizeBytes = std::min(raw.maxSingleSectionSizeBytes, kMaxSingleSectionSizeBytes);
    eff.maxVocabTokens = std::min(raw.maxVocabTokens, kMaxVocabTokenCount);
    eff.maxVocabTokenBytes = std::min(raw.maxVocabTokenBytes, kMaxVocabTokenBytes);
    eff.maxTensorCount = std::min(raw.maxTensorCount, kMaxTensorCount);
    eff.maxWeightsDataBytes = std::min(raw.maxWeightsDataBytes, kMaxWeightsDataBytes);
    return eff;
}

bool isValidLanguageTag(const uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr || len < 2u || len > kMaxLanguageTagBytes) {
        return false;
    }
    if (data[0] == '-' || data[len - 1u] == '-') {
        return false;
    }
    for (std::size_t i = 0; i < len; ++i) {
        const uint8_t c = data[i];
        const bool isAlpha = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        const bool isDigit = (c >= '0' && c <= '9');
        const bool isHyphen = (c == '-');
        if (!isAlpha && !isDigit && !isHyphen) {
            return false;
        }
    }
    return true;
}

bool hasPathTraversalSegment(const char* path) noexcept {
    if (path == nullptr || path[0] == '\0') {
        return true;
    }
    const char* p = path;
    while (*p != '\0') {
        while (*p == '/') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        const char* start = p;
        while (*p != '\0' && *p != '/') {
            ++p;
        }
        const std::size_t segLen = static_cast<std::size_t>(p - start);
        if (segLen == 2u && start[0] == '.' && start[1] == '.') {
            return true;
        }
    }
    return false;
}

OlSttError parseMetadataSection(
    const uint8_t* data,
    std::size_t size,
    OlMetadataInfo& out,
    std::string& outError
) {
    if (static_cast<uint64_t>(size) > kMaxMetadataBytes) {
        outError = "METADATA section exceeds size limit.";
        return OlSttError::SectionSizeLimitExceeded;
    }
    if (size < format::kOlMetadataHeaderBytes) {
        outError = "METADATA section header is truncated.";
        return OlSttError::InvalidMetadata;
    }

    uint32_t version = 0;
    uint32_t reserved = 0;
    uint32_t nameLen = 0;
    uint32_t verLen = 0;
    uint32_t ownerLen = 0;
    uint32_t descLen = 0;
    if (!format::readU32Le(data, size, 0x00u, version) ||
        !format::readU32Le(data, size, 0x04u, reserved) ||
        !format::readU32Le(data, size, 0x08u, nameLen) ||
        !format::readU32Le(data, size, 0x0Cu, verLen) ||
        !format::readU32Le(data, size, 0x10u, ownerLen) ||
        !format::readU32Le(data, size, 0x14u, descLen)) {
        outError = "Failed reading METADATA header.";
        return OlSttError::InvalidMetadata;
    }

    if (version != format::kOlMetadataPayloadVersionV1) {
        outError = "Unsupported METADATA payload version.";
        return OlSttError::UnsupportedConfigVersion;
    }
    if (reserved != 0u) {
        outError = "METADATA reserved field must be zero.";
        return OlSttError::NonZeroReservedField;
    }
    if (nameLen == 0u || nameLen > format::kMaxModelNameBytes ||
        verLen == 0u || verLen > format::kMaxModelVersionBytes ||
        ownerLen == 0u || ownerLen > format::kMaxOwnerTagBytes ||
        descLen > format::kMaxModelDescriptionBytes) {
        outError = "METADATA field length is out of bounds.";
        return OlSttError::InvalidMetadata;
    }

    uint64_t expectedSize = format::kOlMetadataHeaderBytes;
    if (!format::checkedAddU64(expectedSize, nameLen, expectedSize) ||
        !format::checkedAddU64(expectedSize, verLen, expectedSize) ||
        !format::checkedAddU64(expectedSize, ownerLen, expectedSize) ||
        !format::checkedAddU64(expectedSize, descLen, expectedSize)) {
        outError = "METADATA size calculation overflowed.";
        return OlSttError::IntegerOverflow;
    }
    if (expectedSize != static_cast<uint64_t>(size)) {
        outError = "METADATA section byte size does not match declared field lengths.";
        return OlSttError::InvalidMetadata;
    }

    std::size_t off = format::kOlMetadataHeaderBytes;
    const auto readUtf8Field = [&](uint32_t len, std::string& target) -> bool {
        if (len == 0u) {
            target.clear();
            return true;
        }
        if (!OlVocab::isValidUtf8(data + off, len, /*rejectNul=*/true)) {
            return false;
        }
        target.assign(reinterpret_cast<const char*>(data + off), len);
        off += len;
        return true;
    };

    if (!readUtf8Field(nameLen, out.modelName) ||
        !readUtf8Field(verLen, out.modelVersion) ||
        !readUtf8Field(ownerLen, out.ownerTag) ||
        !readUtf8Field(descLen, out.description)) {
        outError = "METADATA contains invalid UTF-8 string bytes.";
        return OlSttError::InvalidMetadata;
    }

    out.payloadVersion = version;
    return OlSttError::None;
}

OlSttError parseFrontendConfigSection(
    const uint8_t* data,
    std::size_t size,
    OlFrontendConfigData& out,
    std::string& outError
) {
    if (static_cast<uint64_t>(size) > kMaxConfigSectionBytes) {
        outError = "FRONTEND_CONFIG section exceeds size limit.";
        return OlSttError::SectionSizeLimitExceeded;
    }
    if (size != format::kOlFrontendConfigBytes) {
        outError = "FRONTEND_CONFIG section has invalid byte size.";
        return OlSttError::InvalidFrontendConfig;
    }

    uint32_t version = 0;
    uint32_t reserved = 0;
    if (!format::readU32Le(data, size, 0x00u, version) ||
        !format::readU32Le(data, size, 0x04u, out.sampleRateHz) ||
        !format::readU32Le(data, size, 0x08u, out.channels) ||
        !format::readU32Le(data, size, 0x0Cu, out.frameSamples) ||
        !format::readU32Le(data, size, 0x10u, out.hopSamples) ||
        !format::readU32Le(data, size, 0x14u, out.fftSize) ||
        !format::readU32Le(data, size, 0x18u, out.numMelBins) ||
        !format::readU32Le(data, size, 0x1Cu, out.normalizationMode) ||
        !format::readU32Le(data, size, 0x20u, out.maxCaptureSamples) ||
        !format::readU32Le(data, size, 0x24u, reserved)) {
        outError = "Failed reading FRONTEND_CONFIG payload.";
        return OlSttError::InvalidFrontendConfig;
    }

    if (version != format::kOlFrontendConfigPayloadVersionV1) {
        outError = "Unsupported FRONTEND_CONFIG payload version.";
        return OlSttError::UnsupportedConfigVersion;
    }
    if (reserved != 0u) {
        outError = "FRONTEND_CONFIG reserved field must be zero.";
        return OlSttError::NonZeroReservedField;
    }
    if (out.sampleRateHz != static_cast<uint32_t>(kExpectedSampleRateHz) ||
        out.channels != static_cast<uint32_t>(kExpectedChannels)) {
        outError = "Incompatible audio stream format (expected 16 kHz mono PCM16).";
        return OlSttError::InvalidFrontendConfig;
    }
    if (out.frameSamples != kDefaultFrontendFrameSamples ||
        out.hopSamples != kDefaultFrontendHopSamples ||
        out.fftSize != kDefaultFrontendFftSize ||
        out.numMelBins != kDefaultNumMelBins) {
        outError = "Incompatible acoustic frontend geometry.";
        return OlSttError::InvalidFrontendConfig;
    }
    if (out.normalizationMode > 2u) {
        outError = "Unsupported frontend normalization mode.";
        return OlSttError::InvalidFrontendConfig;
    }
    if (out.maxCaptureSamples == 0u ||
        out.maxCaptureSamples > static_cast<uint32_t>(kMaxCaptureSamples)) {
        outError = "FRONTEND_CONFIG maxCaptureSamples exceeds project 6-second limit.";
        return OlSttError::InvalidFrontendConfig;
    }

    out.payloadVersion = version;
    return OlSttError::None;
}

OlSttError parseModelConfigSection(
    const uint8_t* data,
    std::size_t size,
    uint32_t headerArchId,
    const OlFrontendConfigData& frontend,
    OlModelConfigData& out,
    std::string& outError
) {
    if (static_cast<uint64_t>(size) > kMaxConfigSectionBytes) {
        outError = "MODEL_CONFIG section exceeds size limit.";
        return OlSttError::SectionSizeLimitExceeded;
    }
    if (size != format::kOlModelConfigBytes) {
        outError = "MODEL_CONFIG section has invalid byte size.";
        return OlSttError::InvalidModelConfig;
    }

    uint32_t version = 0;
    uint32_t archRaw = 0;
    uint32_t weightTypeRaw = 0;
    uint32_t reserved = 0;
    if (!format::readU32Le(data, size, 0x00u, version) ||
        !format::readU32Le(data, size, 0x04u, archRaw) ||
        !format::readU32Le(data, size, 0x08u, weightTypeRaw) ||
        !format::readU32Le(data, size, 0x0Cu, out.inputFeatureDim) ||
        !format::readU32Le(data, size, 0x10u, out.hiddenDim) ||
        !format::readU32Le(data, size, 0x14u, out.numLayers) ||
        !format::readU32Le(data, size, 0x18u, out.vocabSize) ||
        !format::readU32Le(data, size, 0x1Cu, out.blankTokenId) ||
        !format::readU32Le(data, size, 0x20u, out.maxSequenceFrames) ||
        !format::readU32Le(data, size, 0x24u, reserved)) {
        outError = "Failed reading MODEL_CONFIG payload.";
        return OlSttError::InvalidModelConfig;
    }

    if (version != format::kOlModelConfigPayloadVersionV1) {
        outError = "Unsupported MODEL_CONFIG payload version.";
        return OlSttError::UnsupportedConfigVersion;
    }
    if (reserved != 0u) {
        outError = "MODEL_CONFIG reserved field must be zero.";
        return OlSttError::NonZeroReservedField;
    }
    if (archRaw != headerArchId || archRaw != static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1)) {
        outError = "Unsupported or mismatched architecture ID in MODEL_CONFIG.";
        return OlSttError::UnsupportedArchitecture;
    }
    if (weightTypeRaw != static_cast<uint32_t>(OlWeightType::Float32)) {
        outError = "Unsupported weight type in MODEL_CONFIG (Phase 5B supports Float32 only).";
        return OlSttError::UnsupportedWeightType;
    }
    if (out.inputFeatureDim != frontend.numMelBins) {
        outError = "MODEL_CONFIG inputFeatureDim does not match FRONTEND_CONFIG numMelBins.";
        return OlSttError::InvalidModelConfig;
    }
    if (out.hiddenDim == 0u || out.hiddenDim > kMaxHiddenDim) {
        outError = "MODEL_CONFIG hiddenDim is out of supported range.";
        return OlSttError::InvalidModelConfig;
    }
    if (out.numLayers == 0u || out.numLayers > kMaxModelLayers) {
        outError = "MODEL_CONFIG numLayers is out of supported range.";
        return OlSttError::InvalidModelConfig;
    }
    if (out.vocabSize == 0u || out.vocabSize > kMaxVocabTokenCount || out.blankTokenId >= out.vocabSize) {
        outError = "MODEL_CONFIG vocabulary dimensions are invalid.";
        return OlSttError::InvalidModelConfig;
    }
    if (out.maxSequenceFrames == 0u || out.maxSequenceFrames > kMaxSequenceFrames) {
        outError = "MODEL_CONFIG maxSequenceFrames is out of supported range.";
        return OlSttError::InvalidModelConfig;
    }

    out.payloadVersion = version;
    out.architectureId = static_cast<OlArchitectureId>(archRaw);
    out.weightType = OlWeightType::Float32;
    return OlSttError::None;
}

OlSttError parseLanguageConfigSection(
    const uint8_t* data,
    std::size_t size,
    OlLanguageConfigData& out,
    std::string& outError
) {
    if (static_cast<uint64_t>(size) > kMaxConfigSectionBytes) {
        outError = "LANGUAGE_CONFIG section exceeds size limit.";
        return OlSttError::SectionSizeLimitExceeded;
    }
    if (size < format::kOlLanguageConfigHeaderBytes) {
        outError = "LANGUAGE_CONFIG header is truncated.";
        return OlSttError::InvalidLanguageConfig;
    }

    uint32_t version = 0;
    uint32_t langCount = 0;
    uint32_t defaultIdx = 0;
    uint32_t reserved = 0;
    if (!format::readU32Le(data, size, 0x00u, version) ||
        !format::readU32Le(data, size, 0x04u, langCount) ||
        !format::readU32Le(data, size, 0x08u, defaultIdx) ||
        !format::readU32Le(data, size, 0x0Cu, reserved)) {
        outError = "Failed reading LANGUAGE_CONFIG header.";
        return OlSttError::InvalidLanguageConfig;
    }

    if (version != format::kOlLanguageConfigPayloadVersionV1) {
        outError = "Unsupported LANGUAGE_CONFIG payload version.";
        return OlSttError::UnsupportedConfigVersion;
    }
    if (reserved != 0u) {
        outError = "LANGUAGE_CONFIG reserved field must be zero.";
        return OlSttError::NonZeroReservedField;
    }
    if (langCount == 0u || langCount > kMaxLanguageCount) {
        outError = "LANGUAGE_CONFIG language count is out of bounds.";
        return OlSttError::InvalidLanguageConfig;
    }
    if (defaultIdx >= langCount) {
        outError = "LANGUAGE_CONFIG defaultLanguageIndex is out of range.";
        return OlSttError::InvalidLanguageConfig;
    }

    std::size_t off = format::kOlLanguageConfigHeaderBytes;
    std::vector<std::string> tags;
    tags.reserve(langCount);
    std::unordered_set<std::string> seenTags;

    for (uint32_t i = 0; i < langCount; ++i) {
        if ((size - off) < 4u) {
            outError = "LANGUAGE_CONFIG entry header is truncated.";
            return OlSttError::InvalidLanguageConfig;
        }
        uint16_t tagLen = 0;
        uint16_t entryReserved = 0;
        if (!format::readU16Le(data, size, off + 0x00u, tagLen) ||
            !format::readU16Le(data, size, off + 0x02u, entryReserved)) {
            outError = "Failed reading LANGUAGE_CONFIG entry header.";
            return OlSttError::InvalidLanguageConfig;
        }
        off += 4u;

        if (entryReserved != 0u) {
            outError = "LANGUAGE_CONFIG entry reserved field must be zero.";
            return OlSttError::NonZeroReservedField;
        }
        if (tagLen > (size - off) || !isValidLanguageTag(data + off, tagLen)) {
            outError = "LANGUAGE_CONFIG contains invalid language tag.";
            return OlSttError::InvalidLanguageConfig;
        }

        std::string tag(reinterpret_cast<const char*>(data + off), tagLen);
        off += tagLen;
        if (!seenTags.insert(tag).second) {
            outError = "LANGUAGE_CONFIG contains duplicate language tag.";
            return OlSttError::InvalidLanguageConfig;
        }
        tags.push_back(std::move(tag));
    }

    if (off != size) {
        outError = "LANGUAGE_CONFIG contains unexpected trailing bytes.";
        return OlSttError::InvalidLanguageConfig;
    }

    out.payloadVersion = version;
    out.defaultLanguageIndex = defaultIdx;
    out.languageTags = std::move(tags);
    return OlSttError::None;
}

OlSttError parseDecoderConfigSection(
    const uint8_t* data,
    std::size_t size,
    OlDecoderConfigData& out,
    std::string& outError
) {
    if (static_cast<uint64_t>(size) > kMaxConfigSectionBytes) {
        outError = "DECODER_CONFIG section exceeds size limit.";
        return OlSttError::SectionSizeLimitExceeded;
    }
    if (size != format::kOlDecoderConfigBytes) {
        outError = "DECODER_CONFIG section has invalid byte size.";
        return OlSttError::InvalidDecoderConfig;
    }

    uint32_t version = 0;
    uint32_t reserved = 0;
    if (!format::readU32Le(data, size, 0x00u, version) ||
        !format::readU32Le(data, size, 0x04u, out.decoderType) ||
        !format::readU32Le(data, size, 0x08u, out.beamWidth) ||
        !format::readU32Le(data, size, 0x0Cu, reserved)) {
        outError = "Failed reading DECODER_CONFIG payload.";
        return OlSttError::InvalidDecoderConfig;
    }

    if (version != format::kOlDecoderConfigPayloadVersionV1) {
        outError = "Unsupported DECODER_CONFIG payload version.";
        return OlSttError::UnsupportedConfigVersion;
    }
    if (reserved != 0u) {
        outError = "DECODER_CONFIG reserved field must be zero.";
        return OlSttError::NonZeroReservedField;
    }
    if (out.decoderType != 1u) {
        outError = "Unsupported decoder type in DECODER_CONFIG.";
        return OlSttError::InvalidDecoderConfig;
    }
    if (out.beamWidth == 0u || out.beamWidth > kMaxDecoderBeamWidth) {
        outError = "DECODER_CONFIG beamWidth is out of bounds.";
        return OlSttError::InvalidDecoderConfig;
    }

    out.payloadVersion = version;
    return OlSttError::None;
}

OlSttError parseAndValidateWeights(
    const uint8_t* indexData,
    std::size_t indexSize,
    const uint8_t* weightsData,
    std::size_t weightsSize,
    const EffectiveLimits& limits,
    std::vector<OlTensorDescriptor>& outTensors,
    std::string& outError
) {
    if (static_cast<uint64_t>(indexSize) > kMaxWeightsIndexBytes) {
        outError = "WEIGHTS_INDEX section exceeds maximum byte limit.";
        return OlSttError::AllocationLimitExceeded;
    }
    if (static_cast<uint64_t>(weightsSize) > limits.maxWeightsDataBytes) {
        outError = "WEIGHTS_DATA section exceeds maximum byte limit.";
        return OlSttError::AllocationLimitExceeded;
    }
    if ((weightsSize % sizeof(float)) != 0u) {
        outError = "WEIGHTS_DATA byte size must be a multiple of 4 for FP32 weights.";
        return OlSttError::InvalidWeightsData;
    }
    if (indexSize < format::kOlWeightsIndexHeaderBytes) {
        outError = "WEIGHTS_INDEX header is truncated.";
        return OlSttError::InvalidWeightsIndex;
    }

    uint32_t version = 0;
    uint32_t tensorCount = 0;
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;
    if (!format::readU32Le(indexData, indexSize, 0x00u, version) ||
        !format::readU32Le(indexData, indexSize, 0x04u, tensorCount) ||
        !format::readU32Le(indexData, indexSize, 0x08u, reserved0) ||
        !format::readU32Le(indexData, indexSize, 0x0Cu, reserved1)) {
        outError = "Failed reading WEIGHTS_INDEX header.";
        return OlSttError::InvalidWeightsIndex;
    }

    if (version != format::kOlWeightsIndexPayloadVersionV1) {
        outError = "Unsupported WEIGHTS_INDEX payload version.";
        return OlSttError::UnsupportedConfigVersion;
    }
    if (reserved0 != 0u || reserved1 != 0u) {
        outError = "WEIGHTS_INDEX reserved fields must be zero.";
        return OlSttError::NonZeroReservedField;
    }
    if (tensorCount > limits.maxTensorCount) {
        outError = "WEIGHTS_INDEX tensor count exceeds allowed limit.";
        return OlSttError::AllocationLimitExceeded;
    }

    uint64_t minPayload = 0;
    if (!format::checkedMulU64(tensorCount, format::kOlWeightsTensorRecordFixedBytes + 1ULL, minPayload)) {
        outError = "WEIGHTS_INDEX size calculation overflowed.";
        return OlSttError::IntegerOverflow;
    }
    uint64_t minTotal = 0;
    if (!format::checkedAddU64(format::kOlWeightsIndexHeaderBytes, minPayload, minTotal)) {
        outError = "WEIGHTS_INDEX size calculation overflowed.";
        return OlSttError::IntegerOverflow;
    }
    if (static_cast<uint64_t>(indexSize) < minTotal) {
        outError = "WEIGHTS_INDEX payload is truncated for declared tensor count.";
        return OlSttError::InvalidWeightsIndex;
    }

    std::vector<OlTensorDescriptor> tensors;
    tensors.reserve(tensorCount);
    std::unordered_set<std::string> seenNames;
    seenNames.reserve(tensorCount);

    struct Span {
        uint64_t begin = 0;
        uint64_t end = 0;
    };
    std::vector<Span> spans;
    spans.reserve(tensorCount);

    std::size_t off = format::kOlWeightsIndexHeaderBytes;
    for (uint32_t t = 0; t < tensorCount; ++t) {
        if ((indexSize - off) < format::kOlWeightsTensorRecordFixedBytes) {
            outError = "WEIGHTS_INDEX tensor descriptor is truncated.";
            return OlSttError::InvalidWeightsIndex;
        }

        uint32_t nameLen = 0;
        uint32_t weightTypeRaw = 0;
        uint32_t rank = 0;
        uint32_t recReserved = 0;
        std::array<uint32_t, kMaxTensorRank> dims{};
        uint64_t dataOffset = 0;
        uint64_t dataByteSize = 0;

        if (!format::readU32Le(indexData, indexSize, off + 0x00u, nameLen) ||
            !format::readU32Le(indexData, indexSize, off + 0x04u, weightTypeRaw) ||
            !format::readU32Le(indexData, indexSize, off + 0x08u, rank) ||
            !format::readU32Le(indexData, indexSize, off + 0x0Cu, recReserved) ||
            !format::readU32Le(indexData, indexSize, off + 0x10u, dims[0]) ||
            !format::readU32Le(indexData, indexSize, off + 0x14u, dims[1]) ||
            !format::readU32Le(indexData, indexSize, off + 0x18u, dims[2]) ||
            !format::readU32Le(indexData, indexSize, off + 0x1Cu, dims[3]) ||
            !format::readU64Le(indexData, indexSize, off + 0x20u, dataOffset) ||
            !format::readU64Le(indexData, indexSize, off + 0x28u, dataByteSize)) {
            outError = "Failed decoding WEIGHTS_INDEX tensor descriptor.";
            return OlSttError::InvalidWeightsIndex;
        }
        off += format::kOlWeightsTensorRecordFixedBytes;

        if (recReserved != 0u) {
            outError = "WEIGHTS_INDEX tensor descriptor reserved field must be zero.";
            return OlSttError::NonZeroReservedField;
        }
        if (weightTypeRaw != static_cast<uint32_t>(OlWeightType::Float32)) {
            outError = "Unsupported tensor weight type (Phase 5B supports Float32 only).";
            return OlSttError::UnsupportedWeightType;
        }
        if (nameLen == 0u || nameLen > kMaxTensorNameBytes || nameLen > (indexSize - off)) {
            outError = "WEIGHTS_INDEX tensor name length is invalid or truncated.";
            return OlSttError::InvalidWeightsIndex;
        }
        if (!OlVocab::isValidUtf8(indexData + off, nameLen, /*rejectNul=*/true)) {
            outError = "WEIGHTS_INDEX tensor name contains invalid UTF-8.";
            return OlSttError::InvalidWeightsIndex;
        }
        std::string name(reinterpret_cast<const char*>(indexData + off), nameLen);
        off += nameLen;

        if (!seenNames.insert(name).second) {
            outError = "WEIGHTS_INDEX contains duplicate tensor name.";
            return OlSttError::InvalidWeightsIndex;
        }
        if (rank == 0u || rank > kMaxTensorRank) {
            outError = "WEIGHTS_INDEX tensor rank is out of range.";
            return OlSttError::InvalidWeightsIndex;
        }

        uint64_t elemCount = 1u;
        for (uint32_t d = 0; d < kMaxTensorRank; ++d) {
            if (d < rank) {
                if (dims[d] == 0u || dims[d] > kMaxTensorDim) {
                    outError = "WEIGHTS_INDEX active tensor dimension is out of bounds.";
                    return OlSttError::InvalidWeightsIndex;
                }
                if (!format::checkedMulU64(elemCount, dims[d], elemCount)) {
                    outError = "WEIGHTS_INDEX element count overflowed.";
                    return OlSttError::IntegerOverflow;
                }
            } else if (dims[d] != 0u) {
                outError = "WEIGHTS_INDEX inactive tensor dimension must be zero.";
                return OlSttError::InvalidWeightsIndex;
            }
        }

        uint64_t expectedBytes = 0;
        if (!format::checkedMulU64(elemCount, sizeof(float), expectedBytes)) {
            outError = "WEIGHTS_INDEX tensor byte size overflowed.";
            return OlSttError::IntegerOverflow;
        }
        if (expectedBytes != dataByteSize) {
            outError = "WEIGHTS_INDEX tensor dataByteSize does not match shape.";
            return OlSttError::InvalidWeightsIndex;
        }
        if ((dataOffset % sizeof(float)) != 0u) {
            outError = "WEIGHTS_INDEX FP32 tensor offset must be 4-byte aligned.";
            return OlSttError::InvalidWeightsIndex;
        }

        uint64_t tensorEnd = 0;
        if (!format::checkedAddU64(dataOffset, dataByteSize, tensorEnd)) {
            outError = "WEIGHTS_INDEX tensor range overflowed.";
            return OlSttError::IntegerOverflow;
        }
        if (tensorEnd > static_cast<uint64_t>(weightsSize)) {
            outError = "WEIGHTS_INDEX tensor exceeds WEIGHTS_DATA bounds.";
            return OlSttError::InvalidWeightsData;
        }

        spans.push_back(Span{dataOffset, tensorEnd});

        OlTensorDescriptor desc;
        desc.name = std::move(name);
        desc.weightType = OlWeightType::Float32;
        desc.rank = rank;
        desc.dims = dims;
        desc.dataOffset = dataOffset;
        desc.dataByteSize = dataByteSize;
        tensors.push_back(std::move(desc));
    }

    if (off != indexSize) {
        outError = "WEIGHTS_INDEX contains unexpected trailing bytes.";
        return OlSttError::InvalidWeightsIndex;
    }

    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        if (a.begin != b.begin) {
            return a.begin < b.begin;
        }
        return a.end < b.end;
    });
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i - 1u].end > spans[i].begin) {
            outError = "WEIGHTS_INDEX contains overlapping tensor ranges.";
            return OlSttError::InvalidWeightsIndex;
        }
    }

    // Validate every FP32 value in WEIGHTS_DATA is finite (reject NaN / Inf).
    for (std::size_t bytePos = 0; bytePos < weightsSize; bytePos += sizeof(float)) {
        float val = 0.0f;
        if (!format::readF32Le(weightsData, weightsSize, bytePos, val)) {
            outError = "Failed reading FP32 weight value.";
            return OlSttError::InvalidWeightsData;
        }
        if (!std::isfinite(val)) {
            outError = "WEIGHTS_DATA contains non-finite (NaN/Inf) floating-point weight.";
            return OlSttError::NonFiniteWeightValue;
        }
    }

    outTensors = std::move(tensors);
    return OlSttError::None;
}

OlSttStatus statusForError(OlSttError err) noexcept {
    switch (err) {
        case OlSttError::FileNotFound:
            return OlSttStatus::ModelMissing;
        case OlSttError::UnsupportedFormatVersion:
        case OlSttError::UnsupportedModelFlags:
        case OlSttError::UnsupportedArchitecture:
        case OlSttError::UnknownMandatorySection:
        case OlSttError::UnsupportedConfigVersion:
        case OlSttError::UnsupportedWeightType:
        case OlSttError::InvalidFrontendConfig:
            return OlSttStatus::ModelIncompatible;
        default:
            return OlSttStatus::ModelInvalid;
    }
}

#if VOX_OL_HAS_POSIX_FS
class ScopedFd final {
public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    int get() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }

private:
    int fd_ = -1;
};

OlModelLoadResult readRegularFileAndLoad(
    const char* filePath,
    const char* allowedRootDir,
    const OlLoadLimits& rawLimits
) {
    OlModelLoadResult result;
    const EffectiveLimits limits = clampLimits(rawLimits);

    if (filePath == nullptr || filePath[0] == '\0') {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidArgument,
                              "Model file path is null or empty.");
        return result;
    }
    if (hasPathTraversalSegment(filePath)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InsecureFilePath,
                              "Model file path contains disallowed traversal segment.");
        return result;
    }

    if (allowedRootDir != nullptr) {
        if (allowedRootDir[0] == '\0' || hasPathTraversalSegment(allowedRootDir)) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InsecureFilePath,
                                  "Allowed root directory is invalid.");
            return result;
        }
        char rootBuf[PATH_MAX]{};
        char fileBuf[PATH_MAX]{};
        if (::realpath(allowedRootDir, rootBuf) == nullptr) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InsecureFilePath,
                                  "Failed resolving allowed root directory.");
            return result;
        }
        if (::realpath(filePath, fileBuf) == nullptr) {
            const OlSttError err = (errno == ENOENT) ? OlSttError::FileNotFound : OlSttError::IoError;
            result.resetToFailure(statusForError(err), err, "Failed resolving model file path.");
            return result;
        }
        const std::size_t rootLen = std::strlen(rootBuf);
        const std::size_t fileLen = std::strlen(fileBuf);
        const bool insideRoot =
            (fileLen > rootLen) &&
            (std::strncmp(fileBuf, rootBuf, rootLen) == 0) &&
            ((rootLen == 1u && rootBuf[0] == '/') || fileBuf[rootLen] == '/');
        if (!insideRoot) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InsecureFilePath,
                                  "Model file path escapes allowed root directory.");
            return result;
        }
    }

    int openFlags = O_RDONLY;
#ifdef O_NOFOLLOW
    openFlags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    openFlags |= O_CLOEXEC;
#endif

    ScopedFd fd(::open(filePath, openFlags));
    if (!fd.valid()) {
        if (errno == ELOOP) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InsecureFilePath,
                                  "Refusing to open symbolic link as model file.");
            return result;
        }
        if (errno == ENOENT) {
            result.resetToFailure(OlSttStatus::ModelMissing, OlSttError::FileNotFound,
                                  "Model file does not exist.");
            return result;
        }
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IoError,
                              "Failed opening model file.");
        return result;
    }

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IoError,
                              "Failed inspecting model file metadata.");
        return result;
    }
    if (!S_ISREG(st.st_mode)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InsecureFilePath,
                              "Model path does not refer to a regular file.");
        return result;
    }
    if (st.st_size < 0) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IoError,
                              "Model file reported negative size.");
        return result;
    }

    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
    if (fileSize < format::kOlFixedHeaderSize) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::FileTooSmall,
                              "Model file is smaller than the 128-byte fixed header.");
        return result;
    }
    if (fileSize > limits.maxFileSizeBytes) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::FileTooLarge,
                              "Model file exceeds maximum allowed size.");
        return result;
    }
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::AllocationLimitExceeded,
                              "Model file size cannot be addressed on this platform.");
        return result;
    }

    try {
        const std::size_t totalBytes = static_cast<std::size_t>(fileSize);
        std::vector<uint8_t> buffer(totalBytes);
        std::size_t bytesRead = 0;
        constexpr std::size_t kChunkSize = 64u * 1024u;

        while (bytesRead < totalBytes) {
            const std::size_t toRead = std::min(kChunkSize, totalBytes - bytesRead);
            const ssize_t n = ::read(fd.get(), buffer.data() + bytesRead, toRead);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IoError,
                                      "I/O error while reading model file.");
                return result;
            }
            if (n == 0) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::TruncatedRead,
                                      "Unexpected EOF while reading model file.");
                return result;
            }
            bytesRead += static_cast<std::size_t>(n);
        }

        // Probe for unexpected trailing bytes (file grew during read).
        uint8_t probe = 0;
        ssize_t extra = 0;
        do {
            extra = ::read(fd.get(), &probe, 1u);
        } while (extra < 0 && errno == EINTR);
        if (extra > 0) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IoError,
                                  "Model file changed size during read.");
            return result;
        }
        if (extra < 0) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IoError,
                                  "I/O error verifying model file EOF.");
            return result;
        }

        return OlModelLoader::loadFromBytes(buffer.data(), buffer.size(), rawLimits);
    } catch (const std::bad_alloc&) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::OutOfMemory,
                              "Out of memory while loading model file.");
        return result;
    }
}
#endif

}  // namespace

OlModelLoadResult OlModelLoader::loadFromBytes(
    const uint8_t* data,
    std::size_t size,
    const OlLoadLimits& rawLimits
) {
    OlModelLoadResult result;
    const EffectiveLimits limits = clampLimits(rawLimits);

    if (data == nullptr && size > 0u) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidArgument,
                              "Null buffer provided with nonzero size.");
        return result;
    }
    if (size < format::kOlFixedHeaderSize) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::FileTooSmall,
                              "Model buffer is smaller than the 128-byte fixed header.");
        return result;
    }
    if (static_cast<uint64_t>(size) > limits.maxFileSizeBytes) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::FileTooLarge,
                              "Model buffer exceeds maximum allowed size.");
        return result;
    }

    // 1. Validate magic bytes.
    if (std::memcmp(data + format::kHdrOffMagic, format::kOlMagic.data(), format::kOlMagic.size()) != 0) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidMagic,
                              "Invalid model file magic header.");
        return result;
    }

    // 2. Decode fixed header explicitly from little-endian bytes.
    format::OlParsedHeader hdr;
    if (!format::readU32Le(data, size, format::kHdrOffVersion, hdr.formatVersion) ||
        !format::readU32Le(data, size, format::kHdrOffHeaderSize, hdr.headerSize) ||
        !format::readU32Le(data, size, format::kHdrOffArchId, hdr.architectureId) ||
        !format::readU32Le(data, size, format::kHdrOffModelFlags, hdr.modelFlags) ||
        !format::readU64Le(data, size, format::kHdrOffTotalFileSize, hdr.totalFileSize) ||
        !format::readU32Le(data, size, format::kHdrOffSectionCount, hdr.sectionCount) ||
        !format::readU32Le(data, size, format::kHdrOffSectionEntrySize, hdr.sectionEntrySize) ||
        !format::readU64Le(data, size, format::kHdrOffSectionTableOffset, hdr.sectionTableOffset) ||
        !format::readU64Le(data, size, format::kHdrOffTimestamp, hdr.creationTimestamp)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::FileTooSmall,
                              "Failed decoding fixed header fields.");
        return result;
    }
    std::memcpy(hdr.sha256Digest.data(), data + format::kHdrOffSha256, format::kOlSha256Size);

    // 3. Validate fixed header invariants.
    if (hdr.formatVersion != format::kOlFormatVersionV1) {
        result.resetToFailure(OlSttStatus::ModelIncompatible, OlSttError::UnsupportedFormatVersion,
                              "Unsupported .ol container format version.");
        return result;
    }
    if (hdr.headerSize != format::kOlFixedHeaderSize) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidHeaderSize,
                              "Invalid fixed header size (expected 128 bytes).");
        return result;
    }
    if (hdr.architectureId != static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1)) {
        result.resetToFailure(OlSttStatus::ModelIncompatible, OlSttError::UnsupportedArchitecture,
                              "Unsupported model architecture identifier.");
        return result;
    }
    if ((hdr.modelFlags & ~format::kOlKnownModelFlagsMask) != 0u) {
        result.resetToFailure(OlSttStatus::ModelIncompatible, OlSttError::UnsupportedModelFlags,
                              "Model header contains unsupported flag bits.");
        return result;
    }
    if (hdr.totalFileSize != static_cast<uint64_t>(size)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::FileSizeMismatch,
                              "Header totalFileSize does not match actual file size.");
        return result;
    }
    if (hdr.sectionCount == 0u || hdr.sectionCount > limits.maxSectionCount) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionCountLimitExceeded,
                              "Section count is zero or exceeds maximum allowed limit.");
        return result;
    }
    if (hdr.sectionEntrySize != format::kOlSectionEntrySize) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidSectionTableEntrySize,
                              "Invalid section-table entry size (expected 32 bytes).");
        return result;
    }
    if (hdr.sectionTableOffset != format::kOlSectionTableOffset) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidSectionTableOffset,
                              "Invalid section-table offset (expected 0x80).");
        return result;
    }

    // All reserved header bytes [0x58..0x7F] must be zero.
    for (std::size_t i = 0; i < format::kOlHeaderReservedSize; ++i) {
        if (data[format::kHdrOffReserved + i] != 0u) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::NonZeroReservedField,
                                  "Header reserved area contains nonzero bytes.");
            return result;
        }
    }

    // Overflow-safe section table bounds check.
    uint64_t sectionTableBytes = 0;
    if (!format::checkedMulU64(hdr.sectionCount, format::kOlSectionEntrySize, sectionTableBytes)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IntegerOverflow,
                              "Section table byte size overflowed.");
        return result;
    }
    uint64_t sectionTableEnd = 0;
    if (!format::checkedAddU64(hdr.sectionTableOffset, sectionTableBytes, sectionTableEnd)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IntegerOverflow,
                              "Section table end offset overflowed.");
        return result;
    }
    if (sectionTableEnd > static_cast<uint64_t>(size)) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionOutOfBounds,
                              "Section table extends beyond file boundary.");
        return result;
    }

    // 4. Whole-file SHA-256 verification over [0x50, size) using constant-time comparison.
    const std::array<uint8_t, 32> computedDigest = integrity::computeSha256(
        data + format::kOlHashStartOffset,
        size - static_cast<std::size_t>(format::kOlHashStartOffset)
    );
    if (!integrity::constantTimeEqual32(computedDigest.data(), hdr.sha256Digest.data())) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::Sha256Mismatch,
                              "Whole-file SHA-256 integrity digest mismatch.");
        return result;
    }

    try {
        // 5. Decode and validate section-table entries.
        std::vector<format::OlParsedSectionEntry> entries;
        entries.reserve(hdr.sectionCount);
        std::vector<OlSectionSummary> summaries;
        summaries.reserve(hdr.sectionCount);

        std::unordered_set<uint32_t> seenKnownTypes;

        const format::OlParsedSectionEntry* secMetadata = nullptr;
        const format::OlParsedSectionEntry* secFrontend = nullptr;
        const format::OlParsedSectionEntry* secModel = nullptr;
        const format::OlParsedSectionEntry* secVocab = nullptr;
        const format::OlParsedSectionEntry* secLanguage = nullptr;
        const format::OlParsedSectionEntry* secDecoder = nullptr;
        const format::OlParsedSectionEntry* secWeightsIdx = nullptr;
        const format::OlParsedSectionEntry* secWeightsData = nullptr;
        const format::OlParsedSectionEntry* secIntegritySig = nullptr;
        const format::OlParsedSectionEntry* secDevNotes = nullptr;

        for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
            const std::size_t entryOff =
                static_cast<std::size_t>(hdr.sectionTableOffset) + (static_cast<std::size_t>(i) * 32u);

            format::OlParsedSectionEntry entry;
            if (!format::readU32Le(data, size, entryOff + format::kSecOffType, entry.sectionType) ||
                !format::readU32Le(data, size, entryOff + format::kSecOffFlags, entry.sectionFlags) ||
                !format::readU64Le(data, size, entryOff + format::kSecOffOffset, entry.offset) ||
                !format::readU64Le(data, size, entryOff + format::kSecOffSize, entry.size) ||
                !format::readU32Le(data, size, entryOff + format::kSecOffCrc32c, entry.crc32c) ||
                !format::readU32Le(data, size, entryOff + format::kSecOffReserved, entry.reserved)) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionOutOfBounds,
                                      "Failed decoding section-table entry.");
                return result;
            }

            if ((entry.sectionFlags & ~format::kOlKnownSectionFlagsMask) != 0u) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidSectionFlags,
                                      "Section entry contains unsupported flag bits.");
                return result;
            }
            if (entry.reserved != 0u) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::NonZeroReservedField,
                                      "Section entry reserved field must be zero.");
                return result;
            }
            if ((entry.offset % format::kOlSectionAlignment) != 0u) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidSectionAlignment,
                                      "Section offset is not aligned to a 64-byte boundary.");
                return result;
            }
            if (entry.offset < sectionTableEnd) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionOverlap,
                                      "Section overlaps fixed header or section table.");
                return result;
            }
            if (entry.size > limits.maxSingleSectionSizeBytes) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionSizeLimitExceeded,
                                      "Section exceeds maximum single-section size limit.");
                return result;
            }

            uint64_t endOffset = 0;
            if (!format::checkedAddU64(entry.offset, entry.size, endOffset)) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::IntegerOverflow,
                                      "Section offset + size calculation overflowed.");
                return result;
            }
            if (endOffset > static_cast<uint64_t>(size)) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionOutOfBounds,
                                      "Section payload extends beyond file boundary.");
                return result;
            }

            const bool isKnown = format::isKnownSectionType(entry.sectionType);
            const bool isRequired = (entry.sectionFlags & format::kOlSectionFlagRequired) != 0u;
            if (!isKnown && isRequired) {
                result.resetToFailure(OlSttStatus::ModelIncompatible, OlSttError::UnknownMandatorySection,
                                      "Container requires an unknown mandatory section type.");
                return result;
            }
            if (isKnown) {
                const auto typed = static_cast<format::OlSectionType>(entry.sectionType);
                if (format::isSingletonSectionType(typed) && !seenKnownTypes.insert(entry.sectionType).second) {
                    result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::DuplicateSingletonSection,
                                          "Container includes duplicate singleton section.");
                    return result;
                }
            }

            // Verify section CRC32C against exact section payload bytes.
            const uint32_t computedCrc = integrity::computeCrc32c(
                data + static_cast<std::size_t>(entry.offset),
                static_cast<std::size_t>(entry.size)
            );
            if (computedCrc != entry.crc32c) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionCrcMismatch,
                                      "Section CRC32C integrity check failed.");
                return result;
            }

            entries.push_back(entry);
            summaries.push_back(OlSectionSummary{
                entry.sectionType,
                entry.sectionFlags,
                entry.offset,
                entry.size,
                entry.crc32c,
                isKnown,
                !isKnown
            });
        }

        // Bind pointers only after entries vector stops reallocating.
        for (const auto& entry : entries) {
            if (!format::isKnownSectionType(entry.sectionType)) {
                continue;
            }
            switch (static_cast<format::OlSectionType>(entry.sectionType)) {
                case format::OlSectionType::Metadata:
                    secMetadata = &entry;
                    break;
                case format::OlSectionType::FrontendConfig:
                    secFrontend = &entry;
                    break;
                case format::OlSectionType::ModelConfig:
                    secModel = &entry;
                    break;
                case format::OlSectionType::Vocabulary:
                    secVocab = &entry;
                    break;
                case format::OlSectionType::LanguageConfig:
                    secLanguage = &entry;
                    break;
                case format::OlSectionType::DecoderConfig:
                    secDecoder = &entry;
                    break;
                case format::OlSectionType::WeightsIndex:
                    secWeightsIdx = &entry;
                    break;
                case format::OlSectionType::WeightsData:
                    secWeightsData = &entry;
                    break;
                case format::OlSectionType::IntegritySig:
                    secIntegritySig = &entry;
                    break;
                case format::OlSectionType::DevNotesJson:
                    secDevNotes = &entry;
                    break;
            }
        }

        // 6. Verify no sections overlap each other.
        struct Interval {
            uint64_t begin = 0;
            uint64_t end = 0;
        };
        std::vector<Interval> intervals;
        intervals.reserve(entries.size());
        for (const auto& e : entries) {
            intervals.push_back(Interval{e.offset, e.offset + e.size});
        }
        std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) {
            if (a.begin != b.begin) {
                return a.begin < b.begin;
            }
            return a.end < b.end;
        });
        for (std::size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i - 1u].end > intervals[i].begin) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionOverlap,
                                      "Two container sections overlap.");
                return result;
            }
        }

        // 7. Verify mandatory sections exist and paired sections match.
        if (secMetadata == nullptr || secFrontend == nullptr || secModel == nullptr ||
            secVocab == nullptr || secLanguage == nullptr) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::MissingMandatorySection,
                                  "Container is missing one or more mandatory sections.");
            return result;
        }
        if ((secWeightsIdx != nullptr) != (secWeightsData != nullptr)) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidWeightsIndex,
                                  "WEIGHTS_INDEX and WEIGHTS_DATA must either both be present or both absent.");
            return result;
        }

        // 8. Validate mandatory and optional section payloads.
        std::string errMsg;
        OlMetadataInfo parsedMeta;
        OlSttError secErr = parseMetadataSection(
            data + static_cast<std::size_t>(secMetadata->offset),
            static_cast<std::size_t>(secMetadata->size),
            parsedMeta,
            errMsg
        );
        if (secErr != OlSttError::None) {
            result.resetToFailure(statusForError(secErr), secErr, errMsg);
            return result;
        }

        OlFrontendConfigData parsedFrontend;
        secErr = parseFrontendConfigSection(
            data + static_cast<std::size_t>(secFrontend->offset),
            static_cast<std::size_t>(secFrontend->size),
            parsedFrontend,
            errMsg
        );
        if (secErr != OlSttError::None) {
            result.resetToFailure(statusForError(secErr), secErr, errMsg);
            return result;
        }

        OlModelConfigData parsedModel;
        secErr = parseModelConfigSection(
            data + static_cast<std::size_t>(secModel->offset),
            static_cast<std::size_t>(secModel->size),
            hdr.architectureId,
            parsedFrontend,
            parsedModel,
            errMsg
        );
        if (secErr != OlSttError::None) {
            result.resetToFailure(statusForError(secErr), secErr, errMsg);
            return result;
        }

        OlVocab parsedVocab;
        secErr = parsedVocab.parse(
            data + static_cast<std::size_t>(secVocab->offset),
            static_cast<std::size_t>(secVocab->size),
            limits.maxVocabTokens,
            limits.maxVocabTokenBytes,
            &errMsg
        );
        if (secErr != OlSttError::None) {
            result.resetToFailure(statusForError(secErr), secErr, errMsg);
            return result;
        }
        if (parsedVocab.tokenCount() != parsedModel.vocabSize ||
            parsedVocab.blankTokenId() != parsedModel.blankTokenId) {
            result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidVocabulary,
                                  "VOCABULARY dimensions do not match MODEL_CONFIG.");
            return result;
        }

        OlLanguageConfigData parsedLang;
        secErr = parseLanguageConfigSection(
            data + static_cast<std::size_t>(secLanguage->offset),
            static_cast<std::size_t>(secLanguage->size),
            parsedLang,
            errMsg
        );
        if (secErr != OlSttError::None) {
            result.resetToFailure(statusForError(secErr), secErr, errMsg);
            return result;
        }

        bool hasDecoder = false;
        OlDecoderConfigData parsedDecoder;
        if (secDecoder != nullptr) {
            secErr = parseDecoderConfigSection(
                data + static_cast<std::size_t>(secDecoder->offset),
                static_cast<std::size_t>(secDecoder->size),
                parsedDecoder,
                errMsg
            );
            if (secErr != OlSttError::None) {
                result.resetToFailure(statusForError(secErr), secErr, errMsg);
                return result;
            }
            hasDecoder = true;
        }

        bool hasWeights = false;
        std::vector<OlTensorDescriptor> parsedTensors;
        if (secWeightsIdx != nullptr && secWeightsData != nullptr) {
            secErr = parseAndValidateWeights(
                data + static_cast<std::size_t>(secWeightsIdx->offset),
                static_cast<std::size_t>(secWeightsIdx->size),
                data + static_cast<std::size_t>(secWeightsData->offset),
                static_cast<std::size_t>(secWeightsData->size),
                limits,
                parsedTensors,
                errMsg
            );
            if (secErr != OlSttError::None) {
                result.resetToFailure(statusForError(secErr), secErr, errMsg);
                return result;
            }
            hasWeights = true;
        }

        bool hasIntegritySig = false;
        if (secIntegritySig != nullptr) {
            if (secIntegritySig->size == 0u || secIntegritySig->size > kMaxIntegritySigBytes) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionSizeLimitExceeded,
                                      "INTEGRITY_SIG section size is invalid.");
                return result;
            }
            // Signature structure recognized only; verification is NOT part of Phase 5B.
            hasIntegritySig = true;
        }

        bool hasDevNotes = false;
        uint64_t devNotesSize = 0;
        if (secDevNotes != nullptr) {
            if (secDevNotes->size > kMaxDevNotesBytes) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::SectionSizeLimitExceeded,
                                      "DEV_NOTES_JSON section exceeds size limit.");
                return result;
            }
            if (!OlVocab::isValidUtf8(data + static_cast<std::size_t>(secDevNotes->offset),
                                      static_cast<std::size_t>(secDevNotes->size),
                                      /*rejectNul=*/true)) {
                result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InvalidMetadata,
                                      "DEV_NOTES_JSON contains invalid UTF-8 bytes.");
                return result;
            }
            hasDevNotes = true;
            devNotesSize = secDevNotes->size;
        }

        // 9. Populate verified structural result (explicitly NOT trusted / NOT production-ready).
        result.status = OlSttStatus::StructurallyValid;
        result.error = OlSttError::None;
        result.errorMessage.clear();
        result.structurallyValid = true;
        result.integrityChecksPassed = true;
        result.configSupported = true;
        result.flagTrainedValidatedPresent =
            (hdr.modelFlags & format::kOlModelFlagTrainedValidated) != 0u;
        result.hasIntegritySigSection = hasIntegritySig;

        // Non-negotiable Phase 5B guard: container flags and hashes NEVER imply trust or readiness.
        result.trustedOrAuthentic = false;
        result.productionReady = false;
        result.signatureVerified = false;

        result.formatVersion = hdr.formatVersion;
        result.architectureId = static_cast<OlArchitectureId>(hdr.architectureId);
        result.totalFileSize = hdr.totalFileSize;
        result.creationTimestamp = hdr.creationTimestamp;
        result.sha256Digest = hdr.sha256Digest;

        result.metadata = std::move(parsedMeta);
        result.frontendConfig = parsedFrontend;
        result.modelConfig = parsedModel;
        result.languageConfig = std::move(parsedLang);
        result.hasDecoderConfig = hasDecoder;
        result.decoderConfig = parsedDecoder;
        result.hasWeights = hasWeights;
        result.weightsDataOffset = hasWeights ? secWeightsData->offset : 0u;
        result.weightsDataByteSize = hasWeights ? secWeightsData->size : 0u;
        result.tensorDescriptors = std::move(parsedTensors);
        result.hasDevNotesJson = hasDevNotes;
        result.devNotesByteSize = devNotesSize;
        result.sections = std::move(summaries);
        result.vocabulary = std::move(parsedVocab);
        return result;
    } catch (const std::bad_alloc&) {
        result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::OutOfMemory,
                              "Out of memory while validating model container.");
        return result;
    }
}

OlModelLoadResult OlModelLoader::loadFromFile(const char* filePath, const OlLoadLimits& limits) {
#if VOX_OL_HAS_POSIX_FS
    return readRegularFileAndLoad(filePath, nullptr, limits);
#else
    (void)filePath;
    (void)limits;
    OlModelLoadResult result;
    result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InternalError,
                          "POSIX file loading is not available on this platform.");
    return result;
#endif
}

OlModelLoadResult OlModelLoader::loadFromFileInDirectory(
    const char* filePath,
    const char* allowedRootDir,
    const OlLoadLimits& limits
) {
#if VOX_OL_HAS_POSIX_FS
    return readRegularFileAndLoad(filePath, allowedRootDir, limits);
#else
    (void)filePath;
    (void)allowedRootDir;
    (void)limits;
    OlModelLoadResult result;
    result.resetToFailure(OlSttStatus::ModelInvalid, OlSttError::InternalError,
                          "POSIX file loading is not available on this platform.");
    return result;
#endif
}

}  // namespace vox::stt
