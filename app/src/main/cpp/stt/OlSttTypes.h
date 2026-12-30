#ifndef VOX_OL_STT_TYPES_H
#define VOX_OL_STT_TYPES_H

#include "VoxAudioConfig.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::stt {

// Audio compatibility constants aligned with existing Vox audio pipeline.
constexpr int32_t kExpectedSampleRateHz = vox::audio::kDefaultSampleRateHz;  // 16000 Hz
constexpr int32_t kExpectedChannels = vox::audio::kDefaultChannels;          // 1 (mono)
constexpr uint32_t kBitsPerSamplePcm16 = 16u;
constexpr uint32_t kMaxCaptureDurationSeconds = 6u;
constexpr std::size_t kMaxCaptureSamples =
    static_cast<std::size_t>(kExpectedSampleRateHz) * kMaxCaptureDurationSeconds;  // 96000

constexpr uint32_t kDefaultFrontendFrameSamples = 400u;  // 25 ms at 16 kHz
constexpr uint32_t kDefaultFrontendHopSamples = 160u;    // 10 ms at 16 kHz
constexpr uint32_t kDefaultFrontendFftSize =
    static_cast<uint32_t>(vox::audio::kFftSize);         // 512
constexpr uint32_t kDefaultNumMelBins = 40u;

// Centralized container, vocabulary, tensor, and memory limits (32-bit and 64-bit safe).
constexpr uint64_t kMaxModelFileSizeBytes = 128ULL * 1024ULL * 1024ULL;       // 128 MiB
constexpr uint32_t kMaxSectionCount = 64u;
constexpr uint64_t kMaxSingleSectionSizeBytes = 120ULL * 1024ULL * 1024ULL;   // 120 MiB
constexpr uint64_t kMaxMetadataBytes = 64ULL * 1024ULL;                       // 64 KiB
constexpr uint64_t kMaxConfigSectionBytes = 64ULL * 1024ULL;                  // 64 KiB
constexpr uint64_t kMaxDevNotesBytes = 256ULL * 1024ULL;                      // 256 KiB
constexpr uint64_t kMaxIntegritySigBytes = 16ULL * 1024ULL;                   // 16 KiB
constexpr uint64_t kMaxVocabSectionBytes = 4ULL * 1024ULL * 1024ULL;          // 4 MiB
constexpr uint32_t kMaxVocabTokenCount = 16384u;
constexpr uint32_t kMaxVocabTokenBytes = 128u;
constexpr uint32_t kMaxTensorCount = 512u;
constexpr uint32_t kMaxTensorNameBytes = 96u;
constexpr uint32_t kMaxTensorRank = 4u;
constexpr uint32_t kMaxTensorDim = 16384u;
constexpr uint64_t kMaxWeightsIndexBytes = 1ULL * 1024ULL * 1024ULL;          // 1 MiB
constexpr uint64_t kMaxWeightsDataBytes = 96ULL * 1024ULL * 1024ULL;          // 96 MiB
constexpr uint32_t kMaxLanguageCount = 16u;
constexpr uint32_t kMaxLanguageTagBytes = 32u;
constexpr uint32_t kMaxHiddenDim = 2048u;
constexpr uint32_t kMaxModelLayers = 16u;
constexpr uint32_t kMaxSequenceFrames = 1000u;
constexpr uint32_t kMaxDecoderBeamWidth = 64u;

/**
 * Container verification status for Phase 5B.
 *
 * IMPORTANT: No value in this enum represents production speech-recognition readiness,
 * model authenticity, or verified recognition accuracy.
 */
enum class OlSttStatus : int32_t {
    ModelMissing = 0,
    ModelInvalid = 1,
    ModelIncompatible = 2,
    StructurallyValid = 3
};

enum class OlSttError : int32_t {
    None = 0,
    InvalidArgument = 1,
    IoError = 2,
    FileNotFound = 3,
    InsecureFilePath = 4,
    FileTooSmall = 5,
    FileTooLarge = 6,
    InvalidMagic = 7,
    UnsupportedFormatVersion = 8,
    InvalidHeaderSize = 9,
    FileSizeMismatch = 10,
    InvalidSectionTableOffset = 11,
    InvalidSectionTableEntrySize = 12,
    SectionCountLimitExceeded = 13,
    NonZeroReservedField = 14,
    UnsupportedModelFlags = 15,
    UnsupportedArchitecture = 16,
    InvalidSectionAlignment = 17,
    SectionOutOfBounds = 18,
    SectionOverlap = 19,
    IntegerOverflow = 20,
    DuplicateSingletonSection = 21,
    UnknownMandatorySection = 22,
    MissingMandatorySection = 23,
    InvalidSectionFlags = 24,
    SectionSizeLimitExceeded = 25,
    SectionCrcMismatch = 26,
    Sha256Mismatch = 27,
    InvalidMetadata = 28,
    UnsupportedConfigVersion = 29,
    InvalidFrontendConfig = 30,
    InvalidModelConfig = 31,
    InvalidLanguageConfig = 32,
    InvalidDecoderConfig = 33,
    InvalidVocabulary = 34,
    InvalidWeightsIndex = 35,
    InvalidWeightsData = 36,
    UnsupportedWeightType = 37,
    NonFiniteWeightValue = 38,
    AllocationLimitExceeded = 39,
    OutOfMemory = 40,
    TruncatedRead = 41,
    InternalError = 42
};

/**
 * Supported tensor element storage types.
 * Phase 5B supports Float32 ONLY. All other types are rejected explicitly.
 */
enum class OlWeightType : uint32_t {
    Unknown = 0,
    Float32 = 1,
    Float16 = 2,
    Int8 = 3,
    Int16 = 4
};

/**
 * Declared model architecture identifiers.
 * Acceptance here validates container structure only; no inference engine exists in Phase 5B.
 */
enum class OlArchitectureId : uint32_t {
    Unknown = 0,
    OlCtcRnnV1 = 1
};

struct OlLoadLimits {
    uint64_t maxFileSizeBytes = kMaxModelFileSizeBytes;
    uint32_t maxSectionCount = kMaxSectionCount;
    uint64_t maxSingleSectionSizeBytes = kMaxSingleSectionSizeBytes;
    uint32_t maxVocabTokens = kMaxVocabTokenCount;
    uint32_t maxVocabTokenBytes = kMaxVocabTokenBytes;
    uint32_t maxTensorCount = kMaxTensorCount;
    uint64_t maxWeightsDataBytes = kMaxWeightsDataBytes;
};

struct OlMetadataInfo {
    uint32_t payloadVersion = 0;
    std::string modelName;
    std::string modelVersion;
    std::string ownerTag;
    std::string description;
};

struct OlFrontendConfigData {
    uint32_t payloadVersion = 0;
    uint32_t sampleRateHz = 0;
    uint32_t channels = 0;
    uint32_t frameSamples = 0;
    uint32_t hopSamples = 0;
    uint32_t fftSize = 0;
    uint32_t numMelBins = 0;
    uint32_t normalizationMode = 0;
    uint32_t maxCaptureSamples = 0;
};

struct OlModelConfigData {
    uint32_t payloadVersion = 0;
    OlArchitectureId architectureId = OlArchitectureId::Unknown;
    OlWeightType weightType = OlWeightType::Unknown;
    uint32_t inputFeatureDim = 0;
    uint32_t hiddenDim = 0;
    uint32_t numLayers = 0;
    uint32_t vocabSize = 0;
    uint32_t blankTokenId = 0;
    uint32_t maxSequenceFrames = 0;
};

struct OlLanguageConfigData {
    uint32_t payloadVersion = 0;
    uint32_t defaultLanguageIndex = 0;
    std::vector<std::string> languageTags;
};

struct OlDecoderConfigData {
    uint32_t payloadVersion = 0;
    uint32_t decoderType = 0;
    uint32_t beamWidth = 0;
};

struct OlTensorDescriptor {
    std::string name;
    OlWeightType weightType = OlWeightType::Unknown;
    uint32_t rank = 0;
    std::array<uint32_t, kMaxTensorRank> dims{};
    uint64_t dataOffset = 0;
    uint64_t dataByteSize = 0;
};

struct OlSectionSummary {
    uint32_t sectionType = 0;
    uint32_t sectionFlags = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t crc32c = 0;
    bool isKnownType = false;
    bool skippedUnknownOptional = false;
};

inline const char* sttStatusToString(OlSttStatus status) noexcept {
    switch (status) {
        case OlSttStatus::ModelMissing:
            return "MODEL_MISSING";
        case OlSttStatus::ModelInvalid:
            return "MODEL_INVALID";
        case OlSttStatus::ModelIncompatible:
            return "MODEL_INCOMPATIBLE";
        case OlSttStatus::StructurallyValid:
            return "STRUCTURALLY_VALID";
    }
    return "MODEL_INVALID";
}

inline const char* sttErrorToString(OlSttError err) noexcept {
    switch (err) {
        case OlSttError::None:
            return "NONE";
        case OlSttError::InvalidArgument:
            return "INVALID_ARGUMENT";
        case OlSttError::IoError:
            return "IO_ERROR";
        case OlSttError::FileNotFound:
            return "FILE_NOT_FOUND";
        case OlSttError::InsecureFilePath:
            return "INSECURE_FILE_PATH";
        case OlSttError::FileTooSmall:
            return "FILE_TOO_SMALL";
        case OlSttError::FileTooLarge:
            return "FILE_TOO_LARGE";
        case OlSttError::InvalidMagic:
            return "INVALID_MAGIC";
        case OlSttError::UnsupportedFormatVersion:
            return "UNSUPPORTED_FORMAT_VERSION";
        case OlSttError::InvalidHeaderSize:
            return "INVALID_HEADER_SIZE";
        case OlSttError::FileSizeMismatch:
            return "FILE_SIZE_MISMATCH";
        case OlSttError::InvalidSectionTableOffset:
            return "INVALID_SECTION_TABLE_OFFSET";
        case OlSttError::InvalidSectionTableEntrySize:
            return "INVALID_SECTION_TABLE_ENTRY_SIZE";
        case OlSttError::SectionCountLimitExceeded:
            return "SECTION_COUNT_LIMIT_EXCEEDED";
        case OlSttError::NonZeroReservedField:
            return "NON_ZERO_RESERVED_FIELD";
        case OlSttError::UnsupportedModelFlags:
            return "UNSUPPORTED_MODEL_FLAGS";
        case OlSttError::UnsupportedArchitecture:
            return "UNSUPPORTED_ARCHITECTURE";
        case OlSttError::InvalidSectionAlignment:
            return "INVALID_SECTION_ALIGNMENT";
        case OlSttError::SectionOutOfBounds:
            return "SECTION_OUT_OF_BOUNDS";
        case OlSttError::SectionOverlap:
            return "SECTION_OVERLAP";
        case OlSttError::IntegerOverflow:
            return "INTEGER_OVERFLOW";
        case OlSttError::DuplicateSingletonSection:
            return "DUPLICATE_SINGLETON_SECTION";
        case OlSttError::UnknownMandatorySection:
            return "UNKNOWN_MANDATORY_SECTION";
        case OlSttError::MissingMandatorySection:
            return "MISSING_MANDATORY_SECTION";
        case OlSttError::InvalidSectionFlags:
            return "INVALID_SECTION_FLAGS";
        case OlSttError::SectionSizeLimitExceeded:
            return "SECTION_SIZE_LIMIT_EXCEEDED";
        case OlSttError::SectionCrcMismatch:
            return "SECTION_CRC_MISMATCH";
        case OlSttError::Sha256Mismatch:
            return "SHA256_MISMATCH";
        case OlSttError::InvalidMetadata:
            return "INVALID_METADATA";
        case OlSttError::UnsupportedConfigVersion:
            return "UNSUPPORTED_CONFIG_VERSION";
        case OlSttError::InvalidFrontendConfig:
            return "INVALID_FRONTEND_CONFIG";
        case OlSttError::InvalidModelConfig:
            return "INVALID_MODEL_CONFIG";
        case OlSttError::InvalidLanguageConfig:
            return "INVALID_LANGUAGE_CONFIG";
        case OlSttError::InvalidDecoderConfig:
            return "INVALID_DECODER_CONFIG";
        case OlSttError::InvalidVocabulary:
            return "INVALID_VOCABULARY";
        case OlSttError::InvalidWeightsIndex:
            return "INVALID_WEIGHTS_INDEX";
        case OlSttError::InvalidWeightsData:
            return "INVALID_WEIGHTS_DATA";
        case OlSttError::UnsupportedWeightType:
            return "UNSUPPORTED_WEIGHT_TYPE";
        case OlSttError::NonFiniteWeightValue:
            return "NON_FINITE_WEIGHT_VALUE";
        case OlSttError::AllocationLimitExceeded:
            return "ALLOCATION_LIMIT_EXCEEDED";
        case OlSttError::OutOfMemory:
            return "OUT_OF_MEMORY";
        case OlSttError::TruncatedRead:
            return "TRUNCATED_READ";
        case OlSttError::InternalError:
            return "INTERNAL_ERROR";
    }
    return "INTERNAL_ERROR";
}

}  // namespace vox::stt

#endif  // VOX_OL_STT_TYPES_H
