#ifndef VOX_OL_MODEL_FORMAT_H
#define VOX_OL_MODEL_FORMAT_H

#include "OlSttTypes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace vox::stt::format {

/**
 * Frozen OL Voice Engine Model Container Format Specification — Version 1 (".ol")
 *
 * All multi-byte integers are unsigned little-endian unless explicitly noted.
 * Untrusted file bytes MUST NEVER be reinterpret_cast into packed C++ structs.
 *
 * === FIXED HEADER (128 bytes / 0x80) ===
 *   Offset  Size  Type      Field
 *   0x00     8    bytes     Magic: exact bytes {'O','L','V','O','I','C','E','\0'}
 *   0x08     4    uint32    Format version (must equal 1)
 *   0x0C     4    uint32    Header size (must equal 128)
 *   0x10     4    uint32    Architecture ID (OlArchitectureId)
 *   0x14     4    uint32    Model flags (bit 0 = TRAINED_VALIDATED, informational only)
 *   0x18     8    uint64    Total file size in bytes
 *   0x20     4    uint32    Section count (1..kMaxSectionCount)
 *   0x24     4    uint32    Section-table entry size (must equal 32)
 *   0x28     8    uint64    Section-table offset (must equal 0x80)
 *   0x30    32    bytes     SHA-256 digest over file bytes [0x50, total_file_size)
 *   0x50     8    uint64    Creation timestamp (Unix epoch seconds, UTC)
 *   0x58    40    bytes     Reserved (all bytes must equal 0x00)
 *
 * === SECTION TABLE (starts at offset 0x80, section_count * 32 bytes) ===
 *   Entry Offset  Size  Type      Field
 *   0x00           4    uint32    Section type (OlSectionType)
 *   0x04           4    uint32    Section flags (bit 0 = REQUIRED; other bits must be 0)
 *   0x08           8    uint64    Section offset (64-byte aligned, >= end of section table)
 *   0x10           8    uint64    Section size in bytes
 *   0x18           4    uint32    Section CRC32C (Castagnoli, poly 0x82F63B78 reflected,
 *                                 init 0xFFFFFFFF, xorout 0xFFFFFFFF)
 *   0x1C           4    uint32    Reserved (must equal 0)
 *
 * === SECTION PAYLOAD SPECIFICATIONS (v1, all little-endian) ===
 *
 * 1. METADATA (0x0001) — Mandatory, Singleton
 *    u32 payloadVersion (= 1), u32 reserved (= 0),
 *    u32 modelNameLen (1..128), u32 modelVersionLen (1..64),
 *    u32 ownerTagLen (1..64), u32 descriptionLen (0..512),
 *    followed by exact UTF-8 byte sequences with no trailing bytes.
 *
 * 2. FRONTEND_CONFIG (0x0002) — Mandatory, Singleton, fixed 40 bytes
 *    u32 payloadVersion (= 1), u32 sampleRateHz (= 16000), u32 channels (= 1),
 *    u32 frameSamples (= 400), u32 hopSamples (= 160), u32 fftSize (= 512),
 *    u32 numMelBins (= 40), u32 normalizationMode (0..2),
 *    u32 maxCaptureSamples (1..96000), u32 reserved (= 0).
 *
 * 3. MODEL_CONFIG (0x0003) — Mandatory, Singleton, fixed 40 bytes
 *    u32 payloadVersion (= 1), u32 architectureId (matches header),
 *    u32 weightType (must be Float32 = 1), u32 inputFeatureDim (matches numMelBins),
 *    u32 hiddenDim (1..2048), u32 numLayers (1..16),
 *    u32 vocabSize (matches VOCABULARY tokenCount),
 *    u32 blankTokenId (matches VOCABULARY blankTokenId),
 *    u32 maxSequenceFrames (1..1000), u32 reserved (= 0).
 *
 * 4. VOCABULARY (0x0004) — Mandatory, Singleton
 *    u32 payloadVersion (= 1), u32 vocabFlags (bit 0 = UNIQUE_TOKENS, others 0),
 *    u32 tokenCount (1..16384), u32 blankTokenId (< tokenCount),
 *    u32 reserved0 (= 0), u32 reserved1 (= 0),
 *    followed by tokenCount records:
 *      u32 tokenId (0..tokenCount-1, unique),
 *      u16 byteLength (1..128),
 *      u16 recordReserved (= 0),
 *      byteLength bytes of strict UTF-8 (tokens must be unique in v1).
 *    No trailing bytes permitted.
 *
 * 5. LANGUAGE_CONFIG (0x0005) — Mandatory, Singleton
 *    u32 payloadVersion (= 1), u32 languageCount (1..16),
 *    u32 defaultLanguageIndex (< languageCount), u32 reserved (= 0),
 *    followed by languageCount entries:
 *      u16 tagLength (2..32), u16 entryReserved (= 0),
 *      tagLength ASCII bytes matching [A-Za-z0-9-].
 *    No trailing bytes permitted.
 *
 * 6. DECODER_CONFIG (0x0006) — Optional, Singleton, fixed 16 bytes
 *    u32 payloadVersion (= 1), u32 decoderType (= 1),
 *    u32 beamWidth (1..64), u32 reserved (= 0).
 *
 * 7. WEIGHTS_INDEX (0x0007) — Optional, Singleton (paired with WEIGHTS_DATA)
 *    u32 payloadVersion (= 1), u32 tensorCount (0..512),
 *    u32 reserved0 (= 0), u32 reserved1 (= 0),
 *    followed by tensorCount records:
 *      u32 nameLength (1..96), u32 weightType (= Float32 = 1),
 *      u32 rank (1..4), u32 recordReserved (= 0),
 *      u32 dims[4] (active dims in 1..16384, inactive dims == 0),
 *      u64 dataOffset (4-byte aligned, relative to WEIGHTS_DATA),
 *      u64 dataByteSize (== product(dims) * 4),
 *      nameLength bytes of unique valid UTF-8 tensor name.
 *    No trailing bytes permitted.
 *
 * 8. WEIGHTS_DATA (0x0008) — Optional, Singleton (paired with WEIGHTS_INDEX)
 *    Raw little-endian FP32 payload (size must be a multiple of 4).
 *    Every indexed tensor must lie strictly within bounds with no overlap,
 *    and every FP32 value must be finite (no NaN, +Inf, or -Inf).
 *
 * 9. INTEGRITY_SIG (0x0009) — Optional, Singleton, Reserved legacy slot
 *    Structurally bounded (1..16384 bytes) and CRC32C-checked only.
 *    No model-signing or cryptographic verification is performed.
 *
 * 10. DEV_NOTES_JSON (0x000A) — Optional, Singleton
 *    Optional UTF-8 JSON developer notes (0..256 KiB).
 *
 * Security notice: SHA-256 and CRC32C detect accidental corruption and structural
 * tampering only. They do NOT establish provenance, authorship, or trustworthiness.
 *
 * === CURRENT OlCtcRnnV1 IMPLEMENTATION PROFILE (NOT ENCODED IN .ol v1) ===
 * The following conventions are assumed by the current Phase 5C GRU implementation
 * (OlGruCtcModel) and MUST be respected by any compatible model producer. They are
 * NOT encoded in the .ol v1 binary header or section schemas and are NOT validated
 * by the Phase 5B container loader:
 *   - Cell type: GRU (no LSTM or vanilla RNN).
 *   - Directionality: unidirectional, stacked bottom-up (layer 0 receives features;
 *     layer l > 0 receives hidden output of layer l - 1).
 *   - Gate ordering along row axis 0: [z, r, n] (update, reset, candidate).
 *   - Canonical tensor names (exact count = 4 * numLayers + 2):
 *       gru.layer{l}.weight_ih   rank 2  [3 * hiddenDim, inDim]
 *       gru.layer{l}.weight_hh   rank 2  [3 * hiddenDim, hiddenDim]
 *       gru.layer{l}.bias_ih     rank 1  [3 * hiddenDim]
 *       gru.layer{l}.bias_hh     rank 1  [3 * hiddenDim]
 *       ctc_proj.weight          rank 2  [vocabSize, hiddenDim]
 *       ctc_proj.bias            rank 1  [vocabSize]
 *   - Matrix orientation: row-major [outDim, inDim], FP32 little-endian.
 *   - Bias layout: separate input (bias_ih) and recurrent (bias_hh) biases.
 *   - Reset-gate placement: reset-after-recurrent-matmul:
 *       gx = W_ih * x_t + b_ih
 *       gh = W_hh * h_{t-1} + b_hh
 *       z_t = sigmoid(gx[0:H] + gh[0:H])
 *       r_t = sigmoid(gx[H:2H] + gh[H:2H])
 *       n_t = tanh(gx[2H:3H] + r_t * gh[2H:3H])
 *       h_t = (1 - z_t) * n_t + z_t * h_{t-1}
 *   - Hidden-state semantics: initial state is all zeros; state resets between
 *     independent utterances and on Cancelled, NumericalError, or NonFiniteValue
 *     during inference.
 *
 * === KNOWN .ol v1 FRONTEND_CONFIG COMPATIBILITY LIMITATIONS ===
 * FRONTEND_CONFIG v1 does NOT encode (and the Phase 5B loader does NOT validate)
 * the following acoustic parameters and conventions. Documentation alone does NOT
 * make these parameters validated; compatible producers must match VoxAcousticFrontend
 * defaults exactly (future .ol v2 or mandatory extension sections are out of scope
 * for Phase 5C.1):
 *   - lowFreqHz                 (current default: 0.0f)
 *   - highFreqHz                (current default: 0.0f -> Nyquist 8000.0f)
 *   - preEmphasis               (current default: 0.0f)
 *   - logFloorEpsilon           (current default: 1.0e-6f)
 *   - normalizeVariance         (current default: true)
 *   - cmvnWindowFrames          (current default: 150)
 *   - varianceFloor             (current default: 1.0e-4f)
 *   - normalizeMelFilterWeights (current default: true, unit-sum)
 *   - Mel scale convention      (HTK: 2595 * log10(1 + f / 700))
 *   - Window convention         (periodic Hann over 400 samples, zero-padded to 512)
 *   - PCM16 scaling             (1.0f / 32768.0f)
 *   - Log-floor behavior        (ln(max(0.0, energy) + logFloorEpsilon))
 *   - Feature ordering          (row-major [frames, numMelBins], low-to-high Mel, float32)
 *
 * NOTE: Current OlGruCtcModel profile additionally requires normalizationMode == 2
 * (StreamingCmvn). Checking normalizationMode does NOT guarantee full frontend
 * compatibility across the unencoded parameters listed above.
 */

constexpr std::array<uint8_t, 8> kOlMagic = {'O', 'L', 'V', 'O', 'I', 'C', 'E', '\0'};

constexpr uint32_t kOlFormatVersionV1 = 1u;
constexpr uint64_t kOlFixedHeaderSize = 128u;        // 0x80
constexpr uint64_t kOlSectionEntrySize = 32u;        // 0x20
constexpr uint64_t kOlSectionTableOffset = 128u;     // 0x80
constexpr uint64_t kOlSectionAlignment = 64u;        // 0x40
constexpr uint64_t kOlSha256Offset = 0x30u;          // 48
constexpr uint64_t kOlSha256Size = 32u;              // 0x30..0x4F
constexpr uint64_t kOlHashStartOffset = 0x50u;       // 80
constexpr uint64_t kOlHeaderReservedOffset = 0x58u;  // 88
constexpr uint64_t kOlHeaderReservedSize = 40u;      // 0x58..0x7F

// Fixed header byte offsets.
constexpr std::size_t kHdrOffMagic = 0x00u;
constexpr std::size_t kHdrOffVersion = 0x08u;
constexpr std::size_t kHdrOffHeaderSize = 0x0Cu;
constexpr std::size_t kHdrOffArchId = 0x10u;
constexpr std::size_t kHdrOffModelFlags = 0x14u;
constexpr std::size_t kHdrOffTotalFileSize = 0x18u;
constexpr std::size_t kHdrOffSectionCount = 0x20u;
constexpr std::size_t kHdrOffSectionEntrySize = 0x24u;
constexpr std::size_t kHdrOffSectionTableOffset = 0x28u;
constexpr std::size_t kHdrOffSha256 = 0x30u;
constexpr std::size_t kHdrOffTimestamp = 0x50u;
constexpr std::size_t kHdrOffReserved = 0x58u;

// Section-table entry byte offsets (32 bytes per entry).
constexpr std::size_t kSecOffType = 0x00u;
constexpr std::size_t kSecOffFlags = 0x04u;
constexpr std::size_t kSecOffOffset = 0x08u;
constexpr std::size_t kSecOffSize = 0x10u;
constexpr std::size_t kSecOffCrc32c = 0x18u;
constexpr std::size_t kSecOffReserved = 0x1Cu;

// Model header flags.
// TRAINED_VALIDATED is strictly informational. It MUST NEVER be treated as proof
// of authenticity, genuine training, accuracy, or production readiness.
constexpr uint32_t kOlModelFlagTrainedValidated = 0x00000001u;
constexpr uint32_t kOlKnownModelFlagsMask = kOlModelFlagTrainedValidated;

// Section-table entry flags.
constexpr uint32_t kOlSectionFlagRequired = 0x00000001u;
constexpr uint32_t kOlKnownSectionFlagsMask = kOlSectionFlagRequired;

// Payload version constants.
constexpr uint32_t kOlMetadataPayloadVersionV1 = 1u;
constexpr uint32_t kOlFrontendConfigPayloadVersionV1 = 1u;
constexpr uint32_t kOlModelConfigPayloadVersionV1 = 1u;
constexpr uint32_t kOlVocabPayloadVersionV1 = 1u;
constexpr uint32_t kOlLanguageConfigPayloadVersionV1 = 1u;
constexpr uint32_t kOlDecoderConfigPayloadVersionV1 = 1u;
constexpr uint32_t kOlWeightsIndexPayloadVersionV1 = 1u;

// Vocabulary payload flags.
constexpr uint32_t kOlVocabFlagUniqueTokens = 0x00000001u;
constexpr uint32_t kOlKnownVocabFlagsMask = kOlVocabFlagUniqueTokens;

// Fixed payload sizes.
constexpr std::size_t kOlMetadataHeaderBytes = 24u;
constexpr std::size_t kOlFrontendConfigBytes = 40u;
constexpr std::size_t kOlModelConfigBytes = 40u;
constexpr std::size_t kOlVocabHeaderBytes = 24u;
constexpr std::size_t kOlVocabRecordHeaderBytes = 8u;
constexpr std::size_t kOlLanguageConfigHeaderBytes = 16u;
constexpr std::size_t kOlDecoderConfigBytes = 16u;
constexpr std::size_t kOlWeightsIndexHeaderBytes = 16u;
constexpr std::size_t kOlWeightsTensorRecordFixedBytes = 48u;

// Metadata field length bounds.
constexpr uint32_t kMaxModelNameBytes = 128u;
constexpr uint32_t kMaxModelVersionBytes = 64u;
constexpr uint32_t kMaxOwnerTagBytes = 64u;
constexpr uint32_t kMaxModelDescriptionBytes = 512u;

// CRC32C (Castagnoli) specification constants.
constexpr uint32_t kCrc32cPolyReflected = 0x82F63B78u;  // Normal: 0x1EDC6F41
constexpr uint32_t kCrc32cInit = 0xFFFFFFFFu;
constexpr uint32_t kCrc32cXorOut = 0xFFFFFFFFu;

enum class OlSectionType : uint32_t {
    Metadata = 0x0001u,
    FrontendConfig = 0x0002u,
    ModelConfig = 0x0003u,
    Vocabulary = 0x0004u,
    LanguageConfig = 0x0005u,
    DecoderConfig = 0x0006u,
    WeightsIndex = 0x0007u,
    WeightsData = 0x0008u,
    IntegritySig = 0x0009u,
    DevNotesJson = 0x000Au
};

struct OlParsedHeader {
    uint32_t formatVersion = 0;
    uint32_t headerSize = 0;
    uint32_t architectureId = 0;
    uint32_t modelFlags = 0;
    uint64_t totalFileSize = 0;
    uint32_t sectionCount = 0;
    uint32_t sectionEntrySize = 0;
    uint64_t sectionTableOffset = 0;
    std::array<uint8_t, kOlSha256Size> sha256Digest{};
    uint64_t creationTimestamp = 0;
};

struct OlParsedSectionEntry {
    uint32_t sectionType = 0;
    uint32_t sectionFlags = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t crc32c = 0;
    uint32_t reserved = 0;
};

inline bool isKnownSectionType(uint32_t rawType) noexcept {
    switch (static_cast<OlSectionType>(rawType)) {
        case OlSectionType::Metadata:
        case OlSectionType::FrontendConfig:
        case OlSectionType::ModelConfig:
        case OlSectionType::Vocabulary:
        case OlSectionType::LanguageConfig:
        case OlSectionType::DecoderConfig:
        case OlSectionType::WeightsIndex:
        case OlSectionType::WeightsData:
        case OlSectionType::IntegritySig:
        case OlSectionType::DevNotesJson:
            return true;
    }
    return false;
}

inline bool isMandatorySectionType(OlSectionType type) noexcept {
    switch (type) {
        case OlSectionType::Metadata:
        case OlSectionType::FrontendConfig:
        case OlSectionType::ModelConfig:
        case OlSectionType::Vocabulary:
        case OlSectionType::LanguageConfig:
            return true;
        case OlSectionType::DecoderConfig:
        case OlSectionType::WeightsIndex:
        case OlSectionType::WeightsData:
        case OlSectionType::IntegritySig:
        case OlSectionType::DevNotesJson:
            return false;
    }
    return false;
}

inline bool isSingletonSectionType(OlSectionType type) noexcept {
    return isKnownSectionType(static_cast<uint32_t>(type));
}

inline bool isReservedForFutureSectionType(OlSectionType type) noexcept {
    return type == OlSectionType::IntegritySig;
}

// Overflow-safe unsigned integer helpers.
inline bool checkedAddU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checkedMulU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checkedAlignUpU64(uint64_t value, uint64_t alignment, uint64_t& out) noexcept {
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        return false;
    }
    const uint64_t rem = value & (alignment - 1u);
    if (rem == 0u) {
        out = value;
        return true;
    }
    return checkedAddU64(value, alignment - rem, out);
}

inline bool checkedAddSize(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

// Bounds-checked explicit little-endian readers (zero packed-struct casts).
inline bool readU16Le(const uint8_t* data, std::size_t size, std::size_t offset, uint16_t& out) noexcept {
    if (data == nullptr || offset > size || (size - offset) < 2u) {
        return false;
    }
    out = static_cast<uint16_t>(
        static_cast<uint16_t>(data[offset]) |
        static_cast<uint16_t>(static_cast<uint16_t>(data[offset + 1u]) << 8u)
    );
    return true;
}

inline bool readU32Le(const uint8_t* data, std::size_t size, std::size_t offset, uint32_t& out) noexcept {
    if (data == nullptr || offset > size || (size - offset) < 4u) {
        return false;
    }
    out = static_cast<uint32_t>(data[offset]) |
          (static_cast<uint32_t>(data[offset + 1u]) << 8u) |
          (static_cast<uint32_t>(data[offset + 2u]) << 16u) |
          (static_cast<uint32_t>(data[offset + 3u]) << 24u);
    return true;
}

inline bool readU64Le(const uint8_t* data, std::size_t size, std::size_t offset, uint64_t& out) noexcept {
    if (data == nullptr || offset > size || (size - offset) < 8u) {
        return false;
    }
    out = static_cast<uint64_t>(data[offset]) |
          (static_cast<uint64_t>(data[offset + 1u]) << 8u) |
          (static_cast<uint64_t>(data[offset + 2u]) << 16u) |
          (static_cast<uint64_t>(data[offset + 3u]) << 24u) |
          (static_cast<uint64_t>(data[offset + 4u]) << 32u) |
          (static_cast<uint64_t>(data[offset + 5u]) << 40u) |
          (static_cast<uint64_t>(data[offset + 6u]) << 48u) |
          (static_cast<uint64_t>(data[offset + 7u]) << 56u);
    return true;
}

inline bool readF32Le(const uint8_t* data, std::size_t size, std::size_t offset, float& out) noexcept {
    uint32_t bits = 0;
    if (!readU32Le(data, size, offset, bits)) {
        return false;
    }
    std::memcpy(&out, &bits, sizeof(float));
    return true;
}

}  // namespace vox::stt::format

#endif  // VOX_OL_MODEL_FORMAT_H
