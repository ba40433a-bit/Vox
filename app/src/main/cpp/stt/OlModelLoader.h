#ifndef VOX_OL_MODEL_LOADER_H
#define VOX_OL_MODEL_LOADER_H

#include "OlModelFormat.h"
#include "OlSttTypes.h"
#include "OlVocab.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::stt::integrity {

/**
 * Self-contained FIPS 180-4 SHA-256 implementation (no external dependencies).
 * Detects accidental corruption and structural tampering only; does NOT prove
 * authorship, provenance, or trustworthiness.
 */
class Sha256Hasher final {
public:
    Sha256Hasher() noexcept;

    void reset() noexcept;
    void update(const uint8_t* data, std::size_t size) noexcept;
    void finalize(std::array<uint8_t, 32>& outDigest) noexcept;

private:
    void processBlock(const uint8_t block[64]) noexcept;

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buffer_{};
    std::size_t bufferUsed_ = 0;
    uint64_t totalBits_ = 0;
    bool finalized_ = false;
};

std::array<uint8_t, 32> computeSha256(const uint8_t* data, std::size_t size) noexcept;

/**
 * Constant-time 32-byte digest comparison.
 */
bool constantTimeEqual32(const uint8_t* lhs, const uint8_t* rhs) noexcept;

/**
 * Self-contained CRC32C (Castagnoli) implementation.
 *   Polynomial: 0x1EDC6F41 normal / 0x82F63B78 reflected
 *   Init:       0xFFFFFFFF
 *   XorOut:     0xFFFFFFFF
 *   Standard vector ("123456789"): 0xE3069283
 */
uint32_t computeCrc32c(const uint8_t* data, std::size_t size) noexcept;

}  // namespace vox::stt::integrity

namespace vox::stt {

struct OlModelLoadResult {
    OlSttStatus status = OlSttStatus::ModelMissing;
    OlSttError error = OlSttError::None;
    std::string errorMessage;

    // Explicit Phase 5B verification flags.
    bool structurallyValid = false;
    bool integrityChecksPassed = false;
    bool configSupported = false;

    // Informational header bit only. Setting TRAINED_VALIDATED in the file header
    // NEVER makes a model trusted, authentic, accurate, or production-ready.
    bool flagTrainedValidatedPresent = false;
    bool hasIntegritySigSection = false;

    // Always false in Phase 5B: no trusted signature verification or validated
    // trained speech-recognition model exists yet.
    bool trustedOrAuthentic = false;
    bool productionReady = false;
    bool signatureVerified = false;

    // Parsed container metadata and descriptors (populated only when StructurallyValid).
    uint32_t formatVersion = 0;
    OlArchitectureId architectureId = OlArchitectureId::Unknown;
    uint64_t totalFileSize = 0;
    uint64_t creationTimestamp = 0;
    std::array<uint8_t, format::kOlSha256Size> sha256Digest{};

    OlMetadataInfo metadata{};
    OlFrontendConfigData frontendConfig{};
    OlModelConfigData modelConfig{};
    OlLanguageConfigData languageConfig{};
    bool hasDecoderConfig = false;
    OlDecoderConfigData decoderConfig{};
    bool hasWeights = false;
    uint64_t weightsDataOffset = 0;
    uint64_t weightsDataByteSize = 0;
    std::vector<OlTensorDescriptor> tensorDescriptors;
    bool hasDevNotesJson = false;
    uint64_t devNotesByteSize = 0;
    std::vector<OlSectionSummary> sections;
    OlVocab vocabulary;

    void resetToFailure(OlSttStatus failStatus, OlSttError failError, const std::string& message);
};

/**
 * Defensive validator and structural loader for OL ".ol" v1 model containers.
 *
 * Phase 5B scope: structural validation, SHA-256/CRC32C integrity checks, UTF-8
 * vocabulary validation, tensor-index validation, and FP32 finiteness checks.
 * Does NOT perform neural-network inference, CTC decoding, or JNI exposure.
 */
class OlModelLoader final {
public:
    OlModelLoader() = delete;

    /**
     * Validates an ".ol" container already loaded in memory.
     */
    static OlModelLoadResult loadFromBytes(
        const uint8_t* data,
        std::size_t size,
        const OlLoadLimits& limits = OlLoadLimits{}
    );

    /**
     * Safely reads and validates an ".ol" container from a local regular file.
     * Refuses symlinks (O_NOFOLLOW), non-regular files, path traversal segments (".."),
     * oversized files, truncated reads, and files that grow during read.
     */
    static OlModelLoadResult loadFromFile(
        const char* filePath,
        const OlLoadLimits& limits = OlLoadLimits{}
    );

    /**
     * Same as loadFromFile(), additionally enforcing that the canonical resolved file
     * path resides strictly within [allowedRootDir] (e.g., app-private storage).
     */
    static OlModelLoadResult loadFromFileInDirectory(
        const char* filePath,
        const char* allowedRootDir,
        const OlLoadLimits& limits = OlLoadLimits{}
    );
};

}  // namespace vox::stt

#endif  // VOX_OL_MODEL_LOADER_H
