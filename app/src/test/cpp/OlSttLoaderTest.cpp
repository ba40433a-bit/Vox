#include "OlModelFormat.h"
#include "OlModelLoader.h"
#include "OlSttTypes.h"
#include "OlVocab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define VOX_OL_TEST_POSIX 1
#else
#define VOX_OL_TEST_POSIX 0
#endif

namespace {

using vox::stt::OlArchitectureId;
using vox::stt::OlLoadLimits;
using vox::stt::OlModelLoadResult;
using vox::stt::OlModelLoader;
using vox::stt::OlSttError;
using vox::stt::OlSttStatus;
using vox::stt::OlVocab;
using vox::stt::OlWeightType;
using vox::stt::format::OlSectionType;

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

void appendU64Le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void appendF32Le(std::vector<uint8_t>& buf, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    appendU32Le(buf, bits);
}

void appendBytes(std::vector<uint8_t>& buf, const std::string& s) {
    buf.insert(buf.end(), s.begin(), s.end());
}

void writeU32LeAt(std::vector<uint8_t>& buf, std::size_t off, uint32_t v) {
    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void writeU64LeAt(std::vector<uint8_t>& buf, std::size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf[off + static_cast<std::size_t>(i)] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

void recomputeContainerSha256(std::vector<uint8_t>& file) {
    const auto digest = vox::stt::integrity::computeSha256(
        file.data() + vox::stt::format::kOlHashStartOffset,
        file.size() - static_cast<std::size_t>(vox::stt::format::kOlHashStartOffset)
    );
    std::memcpy(file.data() + vox::stt::format::kHdrOffSha256, digest.data(), digest.size());
}

std::string digestToHex(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : d) {
        out.push_back(kHex[(b >> 4u) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

// Synthetic test fixture builders ONLY — these are NOT trained speech models.
struct FixtureSection {
    uint32_t type = 0;
    uint32_t flags = 0;
    std::vector<uint8_t> payload;
};

std::vector<uint8_t> buildSyntheticMetadata() {
    const std::string name = "synthetic_fixture";
    const std::string version = "0.0.1-test";
    const std::string owner = "OL-test";
    const std::string desc = "Deterministic synthetic container test fixture (not trained).";

    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlMetadataPayloadVersionV1);
    appendU32Le(p, 0u);  // reserved
    appendU32Le(p, static_cast<uint32_t>(name.size()));
    appendU32Le(p, static_cast<uint32_t>(version.size()));
    appendU32Le(p, static_cast<uint32_t>(owner.size()));
    appendU32Le(p, static_cast<uint32_t>(desc.size()));
    appendBytes(p, name);
    appendBytes(p, version);
    appendBytes(p, owner);
    appendBytes(p, desc);
    return p;
}

std::vector<uint8_t> buildSyntheticFrontendConfig(
    uint32_t sampleRate = 16000u,
    uint32_t channels = 1u,
    uint32_t maxSamples = 96000u
) {
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlFrontendConfigPayloadVersionV1);
    appendU32Le(p, sampleRate);
    appendU32Le(p, channels);
    appendU32Le(p, 400u);   // frameSamples
    appendU32Le(p, 160u);   // hopSamples
    appendU32Le(p, 512u);   // fftSize
    appendU32Le(p, 40u);    // numMelBins
    appendU32Le(p, 2u);     // StreamingCmvn
    appendU32Le(p, maxSamples);
    appendU32Le(p, 0u);     // reserved
    return p;
}

std::vector<uint8_t> buildSyntheticModelConfig(
    uint32_t vocabSize = 4u,
    uint32_t blankId = 0u,
    uint32_t weightType = static_cast<uint32_t>(OlWeightType::Float32),
    uint32_t archId = static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1)
) {
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlModelConfigPayloadVersionV1);
    appendU32Le(p, archId);
    appendU32Le(p, weightType);
    appendU32Le(p, 40u);   // inputFeatureDim
    appendU32Le(p, 64u);   // hiddenDim
    appendU32Le(p, 2u);    // numLayers
    appendU32Le(p, vocabSize);
    appendU32Le(p, blankId);
    appendU32Le(p, 600u);  // maxSequenceFrames
    appendU32Le(p, 0u);    // reserved
    return p;
}

std::vector<uint8_t> buildVocabPayload(
    const std::vector<std::pair<uint32_t, std::string>>& entries,
    uint32_t declaredCount,
    uint32_t blankId,
    uint32_t flags = vox::stt::format::kOlVocabFlagUniqueTokens,
    uint32_t reserved0 = 0u
) {
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlVocabPayloadVersionV1);
    appendU32Le(p, flags);
    appendU32Le(p, declaredCount);
    appendU32Le(p, blankId);
    appendU32Le(p, reserved0);
    appendU32Le(p, 0u);  // reserved1
    for (const auto& kv : entries) {
        appendU32Le(p, kv.first);
        appendU16Le(p, static_cast<uint16_t>(kv.second.size()));
        appendU16Le(p, 0u);  // recordReserved
        appendBytes(p, kv.second);
    }
    return p;
}

std::vector<uint8_t> buildSyntheticMultilingualVocab() {
    // Includes English, Urdu Arabic-script, Roman Urdu, and mixed-script UTF-8 tokens.
    const std::vector<std::pair<uint32_t, std::string>> entries = {
        {0u, "<blank>"},
        {1u, "hello"},
        {2u, "\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85"},          // "سلام" (Urdu)
        {3u, "Vox \xD9\x88\xD8\xA7\xDA\xA9\xD8\xB3"}       // "Vox واکس" (mixed)
    };
    return buildVocabPayload(entries, 4u, 0u);
}

std::vector<uint8_t> buildSyntheticLanguageConfig() {
    const std::vector<std::string> tags = {"en", "ur", "ur-Latn"};
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlLanguageConfigPayloadVersionV1);
    appendU32Le(p, static_cast<uint32_t>(tags.size()));
    appendU32Le(p, 0u);  // defaultLanguageIndex
    appendU32Le(p, 0u);  // reserved
    for (const auto& t : tags) {
        appendU16Le(p, static_cast<uint16_t>(t.size()));
        appendU16Le(p, 0u);
        appendBytes(p, t);
    }
    return p;
}

std::vector<uint8_t> buildSyntheticDecoderConfig() {
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlDecoderConfigPayloadVersionV1);
    appendU32Le(p, 1u);  // decoderType
    appendU32Le(p, 4u);  // beamWidth
    appendU32Le(p, 0u);  // reserved
    return p;
}

std::vector<uint8_t> buildSyntheticWeightsIndex(
    const std::string& name,
    uint32_t weightType,
    uint32_t rank,
    std::array<uint32_t, 4> dims,
    uint64_t dataOffset,
    uint64_t dataByteSize
) {
    std::vector<uint8_t> p;
    appendU32Le(p, vox::stt::format::kOlWeightsIndexPayloadVersionV1);
    appendU32Le(p, 1u);  // tensorCount
    appendU32Le(p, 0u);
    appendU32Le(p, 0u);

    appendU32Le(p, static_cast<uint32_t>(name.size()));
    appendU32Le(p, weightType);
    appendU32Le(p, rank);
    appendU32Le(p, 0u);  // recReserved
    for (uint32_t d : dims) {
        appendU32Le(p, d);
    }
    appendU64Le(p, dataOffset);
    appendU64Le(p, dataByteSize);
    appendBytes(p, name);
    return p;
}

std::vector<FixtureSection> makeBaseMandatorySections() {
    return {
        {static_cast<uint32_t>(OlSectionType::Metadata),
         vox::stt::format::kOlSectionFlagRequired, buildSyntheticMetadata()},
        {static_cast<uint32_t>(OlSectionType::FrontendConfig),
         vox::stt::format::kOlSectionFlagRequired, buildSyntheticFrontendConfig()},
        {static_cast<uint32_t>(OlSectionType::ModelConfig),
         vox::stt::format::kOlSectionFlagRequired, buildSyntheticModelConfig()},
        {static_cast<uint32_t>(OlSectionType::Vocabulary),
         vox::stt::format::kOlSectionFlagRequired, buildSyntheticMultilingualVocab()},
        {static_cast<uint32_t>(OlSectionType::LanguageConfig),
         vox::stt::format::kOlSectionFlagRequired, buildSyntheticLanguageConfig()},
    };
}

std::vector<uint8_t> assembleContainer(
    const std::vector<FixtureSection>& sections,
    uint32_t modelFlags = 0u,
    uint32_t archId = static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1)
) {
    const uint64_t tableStart = vox::stt::format::kOlSectionTableOffset;
    const uint64_t tableSize = static_cast<uint64_t>(sections.size()) * vox::stt::format::kOlSectionEntrySize;
    uint64_t cursor = 0;
    vox::stt::format::checkedAlignUpU64(tableStart + tableSize, vox::stt::format::kOlSectionAlignment, cursor);

    std::vector<uint64_t> offsets;
    offsets.reserve(sections.size());
    for (const auto& s : sections) {
        offsets.push_back(cursor);
        uint64_t next = 0;
        vox::stt::format::checkedAlignUpU64(cursor + s.payload.size(), vox::stt::format::kOlSectionAlignment, next);
        cursor = next;
    }

    std::vector<uint8_t> file(static_cast<std::size_t>(cursor), 0u);
    std::memcpy(file.data() + vox::stt::format::kHdrOffMagic,
                vox::stt::format::kOlMagic.data(),
                vox::stt::format::kOlMagic.size());
    writeU32LeAt(file, vox::stt::format::kHdrOffVersion, vox::stt::format::kOlFormatVersionV1);
    writeU32LeAt(file, vox::stt::format::kHdrOffHeaderSize, static_cast<uint32_t>(vox::stt::format::kOlFixedHeaderSize));
    writeU32LeAt(file, vox::stt::format::kHdrOffArchId, archId);
    writeU32LeAt(file, vox::stt::format::kHdrOffModelFlags, modelFlags);
    writeU64LeAt(file, vox::stt::format::kHdrOffTotalFileSize, static_cast<uint64_t>(file.size()));
    writeU32LeAt(file, vox::stt::format::kHdrOffSectionCount, static_cast<uint32_t>(sections.size()));
    writeU32LeAt(file, vox::stt::format::kHdrOffSectionEntrySize, static_cast<uint32_t>(vox::stt::format::kOlSectionEntrySize));
    writeU64LeAt(file, vox::stt::format::kHdrOffSectionTableOffset, tableStart);
    writeU64LeAt(file, vox::stt::format::kHdrOffTimestamp, 1700000000ULL);

    for (std::size_t i = 0; i < sections.size(); ++i) {
        const auto& s = sections[i];
        const std::size_t secOff = static_cast<std::size_t>(offsets[i]);
        if (!s.payload.empty()) {
            std::memcpy(file.data() + secOff, s.payload.data(), s.payload.size());
        }
        const uint32_t crc = vox::stt::integrity::computeCrc32c(
            s.payload.empty() ? nullptr : s.payload.data(),
            s.payload.size()
        );
        const std::size_t entryOff = static_cast<std::size_t>(tableStart) + (i * 32u);
        writeU32LeAt(file, entryOff + vox::stt::format::kSecOffType, s.type);
        writeU32LeAt(file, entryOff + vox::stt::format::kSecOffFlags, s.flags);
        writeU64LeAt(file, entryOff + vox::stt::format::kSecOffOffset, offsets[i]);
        writeU64LeAt(file, entryOff + vox::stt::format::kSecOffSize, static_cast<uint64_t>(s.payload.size()));
        writeU32LeAt(file, entryOff + vox::stt::format::kSecOffCrc32c, crc);
        writeU32LeAt(file, entryOff + vox::stt::format::kSecOffReserved, 0u);
    }

    recomputeContainerSha256(file);
    return file;
}

// --- Integrity tests ---
bool testIntegrityVectors() {
    // FIPS 180-4 empty input vector
    const auto emptyDigest = vox::stt::integrity::computeSha256(nullptr, 0u);
    VOX_ASSERT_EQ(digestToHex(emptyDigest),
                  "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    // FIPS 180-4 "abc" vector
    const char* abc = "abc";
    const auto abcDigest = vox::stt::integrity::computeSha256(
        reinterpret_cast<const uint8_t*>(abc), 3u);
    VOX_ASSERT_EQ(digestToHex(abcDigest),
                  "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Streaming incremental multi-block SHA-256 equals one-shot
    std::string longInput;
    for (int i = 0; i < 30; ++i) {
        longInput += "OL-VOICE-INTEGRITY-";
    }
    const auto oneShot = vox::stt::integrity::computeSha256(
        reinterpret_cast<const uint8_t*>(longInput.data()), longInput.size());
    vox::stt::integrity::Sha256Hasher h;
    std::size_t off = 0;
    while (off < longInput.size()) {
        const std::size_t chunk = std::min<std::size_t>(17u, longInput.size() - off);
        h.update(reinterpret_cast<const uint8_t*>(longInput.data() + off), chunk);
        off += chunk;
    }
    std::array<uint8_t, 32> streamed{};
    h.finalize(streamed);
    VOX_ASSERT_TRUE(vox::stt::integrity::constantTimeEqual32(oneShot.data(), streamed.data()));
    streamed[31] ^= 0x01u;
    VOX_ASSERT_TRUE(!vox::stt::integrity::constantTimeEqual32(oneShot.data(), streamed.data()));

    // Standard CRC32C (Castagnoli) vectors
    VOX_ASSERT_EQ(vox::stt::integrity::computeCrc32c(nullptr, 0u), 0x00000000u);
    const char* digits = "123456789";
    VOX_ASSERT_EQ(vox::stt::integrity::computeCrc32c(
                      reinterpret_cast<const uint8_t*>(digits), 9u),
                  0xE3069283u);
    return true;
}

// --- Valid container & TRAINED_VALIDATED guard ---
bool testValidContainersAndTrainedFlagGuard() {
    // Minimal mandatory container with TRAINED_VALIDATED flag set.
    auto sections = makeBaseMandatorySections();
    auto minimal = assembleContainer(sections, vox::stt::format::kOlModelFlagTrainedValidated);
    OlModelLoadResult res = OlModelLoader::loadFromBytes(minimal.data(), minimal.size());
    VOX_ASSERT_EQ(res.status, OlSttStatus::StructurallyValid);
    VOX_ASSERT_EQ(res.error, OlSttError::None);
    VOX_ASSERT_TRUE(res.structurallyValid);
    VOX_ASSERT_TRUE(res.integrityChecksPassed);
    VOX_ASSERT_TRUE(res.configSupported);
    VOX_ASSERT_TRUE(res.flagTrainedValidatedPresent);
    // CRITICAL: flag must NEVER produce trusted/authentic/production-ready status!
    VOX_ASSERT_TRUE(!res.trustedOrAuthentic);
    VOX_ASSERT_TRUE(!res.productionReady);
    VOX_ASSERT_TRUE(!res.signatureVerified);
    VOX_ASSERT_EQ(res.vocabulary.tokenCount(), 4u);
    VOX_ASSERT_EQ(res.languageConfig.languageTags.size(), 3u);

    // Full container with optional sections, finite FP32 weights, INTEGRITY_SIG,
    // DEV_NOTES_JSON, and an unknown optional section (skipped safely).
    sections.push_back({static_cast<uint32_t>(OlSectionType::DecoderConfig), 0u,
                        buildSyntheticDecoderConfig()});
    std::vector<uint8_t> weightsData;
    appendF32Le(weightsData, 0.25f);
    appendF32Le(weightsData, -0.5f);
    appendF32Le(weightsData, 1.0f);
    appendF32Le(weightsData, 0.0f);
    sections.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u,
                        buildSyntheticWeightsIndex("test.linear",
                                                   static_cast<uint32_t>(OlWeightType::Float32),
                                                   2u, {2u, 2u, 0u, 0u}, 0u, 16u)});
    sections.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, weightsData});
    sections.push_back({static_cast<uint32_t>(OlSectionType::IntegritySig), 0u,
                        {0x01u, 0x02u, 0x03u, 0x04u}});
    const std::string notes = R"({"note":"synthetic test fixture only"})";
    sections.push_back({static_cast<uint32_t>(OlSectionType::DevNotesJson), 0u,
                        std::vector<uint8_t>(notes.begin(), notes.end())});
    sections.push_back({0x7F00u, 0u, {0xAAu, 0xBBu}});  // unknown optional section

    auto full = assembleContainer(sections);
    res = OlModelLoader::loadFromBytes(full.data(), full.size());
    VOX_ASSERT_EQ(res.status, OlSttStatus::StructurallyValid);
    VOX_ASSERT_TRUE(res.hasDecoderConfig);
    VOX_ASSERT_TRUE(res.hasWeights);
    VOX_ASSERT_EQ(res.tensorDescriptors.size(), 1u);
    VOX_ASSERT_TRUE(res.hasIntegritySigSection);
    VOX_ASSERT_TRUE(!res.signatureVerified);
    VOX_ASSERT_TRUE(!res.trustedOrAuthentic);
    VOX_ASSERT_TRUE(!res.productionReady);
    VOX_ASSERT_TRUE(res.hasDevNotesJson);
    VOX_ASSERT_TRUE(res.sections.back().skippedUnknownOptional);
    return true;
}

// --- Header & format rejection tests ---
bool testHeaderAndFormatRejections() {
    const auto base = assembleContainer(makeBaseMandatorySections());

    // Empty & truncated header
    VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(nullptr, 0u).error, OlSttError::FileTooSmall);
    VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(base.data(), 127u).error, OlSttError::FileTooSmall);

    // Oversized file (rejected before dereferencing buffer past header size check)
    const std::size_t overMax = static_cast<std::size_t>(vox::stt::kMaxModelFileSizeBytes) + 1u;
    VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(base.data(), overMax).error, OlSttError::FileTooLarge);

    // Invalid magic
    {
        auto b = base;
        b[0] = 'X';
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error, OlSttError::InvalidMagic);
    }
    // Unsupported format version
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffVersion, 2u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::UnsupportedFormatVersion);
    }
    // Invalid header size
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffHeaderSize, 96u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::InvalidHeaderSize);
    }
    // Unsupported architecture
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffArchId, 99u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::UnsupportedArchitecture);
    }
    // Unsupported model flags
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffModelFlags, 0x00000002u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::UnsupportedModelFlags);
    }
    // File size mismatch
    {
        auto b = base;
        writeU64LeAt(b, vox::stt::format::kHdrOffTotalFileSize, static_cast<uint64_t>(b.size()) + 64u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::FileSizeMismatch);
    }
    // Excessive section count
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffSectionCount, vox::stt::kMaxSectionCount + 1u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::SectionCountLimitExceeded);
    }
    // Truncated section table (claims more sections than fit in file)
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffSectionCount, 64u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::SectionOutOfBounds);
    }
    // Invalid section-table entry size
    {
        auto b = base;
        writeU32LeAt(b, vox::stt::format::kHdrOffSectionEntrySize, 40u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::InvalidSectionTableEntrySize);
    }
    // Invalid section-table offset
    {
        auto b = base;
        writeU64LeAt(b, vox::stt::format::kHdrOffSectionTableOffset, 0xC0u);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::InvalidSectionTableOffset);
    }
    // Nonzero reserved header field
    {
        auto b = base;
        b[vox::stt::format::kHdrOffReserved + 7u] = 0x01u;
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::NonZeroReservedField);
    }
    // Incorrect SHA-256
    {
        auto b = base;
        b.back() ^= 0x01u;
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::Sha256Mismatch);
    }
    return true;
}

// --- Section structure, overlap, alignment, overflow & CRC32C tests ---
bool testSectionValidation() {
    // Missing mandatory section
    {
        auto secs = makeBaseMandatorySections();
        secs.pop_back();  // remove LANGUAGE_CONFIG
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::MissingMandatorySection);
    }
    // Duplicate singleton section
    {
        auto secs = makeBaseMandatorySections();
        secs.push_back(secs[0]);  // duplicate METADATA
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::DuplicateSingletonSection);
    }
    // Unknown mandatory section
    {
        auto secs = makeBaseMandatorySections();
        secs.push_back({0x7F01u, vox::stt::format::kOlSectionFlagRequired, {1u, 2u, 3u}});
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::UnknownMandatorySection);
    }
    // Invalid section alignment
    {
        auto b = assembleContainer(makeBaseMandatorySections());
        writeU64LeAt(b, 0x80u + vox::stt::format::kSecOffOffset, 0x100u + 8u);
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::InvalidSectionAlignment);
    }
    // Section overlaps header / section table
    {
        auto b = assembleContainer(makeBaseMandatorySections());
        writeU64LeAt(b, 0x80u + vox::stt::format::kSecOffOffset, 0x40u);
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::SectionOverlap);
    }
    // Two sections overlap each other
    {
        auto b = assembleContainer(makeBaseMandatorySections());
        uint64_t off0 = 0;
        vox::stt::format::readU64Le(b.data(), b.size(), 0x80u + vox::stt::format::kSecOffOffset, off0);
        writeU64LeAt(b, 0x80u + 32u + vox::stt::format::kSecOffOffset, off0);
        // Recompute CRC for entry 1 matching bytes at off0 so we reach the overlap check cleanly.
        uint64_t sz1 = 0;
        vox::stt::format::readU64Le(b.data(), b.size(), 0x80u + 32u + vox::stt::format::kSecOffSize, sz1);
        const uint32_t crc1 = vox::stt::integrity::computeCrc32c(b.data() + off0, static_cast<std::size_t>(sz1));
        writeU32LeAt(b, 0x80u + 32u + vox::stt::format::kSecOffCrc32c, crc1);
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::SectionOverlap);
    }
    // Section outside file boundary
    {
        auto b = assembleContainer(makeBaseMandatorySections());
        writeU64LeAt(b, 0x80u + vox::stt::format::kSecOffSize, static_cast<uint64_t>(b.size()) + 128u);
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::SectionOutOfBounds);
    }
    // Integer overflow in offset + size
    {
        auto b = assembleContainer(makeBaseMandatorySections());
        writeU64LeAt(b, 0x80u + vox::stt::format::kSecOffOffset, 0xFFFFFFFFFFFFFFC0ULL);
        writeU64LeAt(b, 0x80u + vox::stt::format::kSecOffSize, 128u);
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::IntegerOverflow);
    }
    // Invalid section CRC32C
    {
        auto b = assembleContainer(makeBaseMandatorySections());
        writeU32LeAt(b, 0x80u + vox::stt::format::kSecOffCrc32c, 0xDEADBEEFu);
        recomputeContainerSha256(b);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::SectionCrcMismatch);
    }
    return true;
}

// --- Weights, incompatible config & allocation-limit tests ---
bool testWeightsAndLimits() {
    // Unsupported weight type (Int8) in MODEL_CONFIG
    {
        auto secs = makeBaseMandatorySections();
        secs[2].payload = buildSyntheticModelConfig(4u, 0u, static_cast<uint32_t>(OlWeightType::Int8));
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::UnsupportedWeightType);
    }
    // Paired section mismatch (WEIGHTS_INDEX without WEIGHTS_DATA)
    {
        auto secs = makeBaseMandatorySections();
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u,
                        buildSyntheticWeightsIndex("w", static_cast<uint32_t>(OlWeightType::Float32),
                                                   1u, {2u, 0u, 0u, 0u}, 0u, 8u)});
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::InvalidWeightsIndex);
    }
    // Non-finite FP32 weight (NaN)
    {
        auto secs = makeBaseMandatorySections();
        std::vector<uint8_t> w;
        appendF32Le(w, 0.5f);
        appendF32Le(w, std::numeric_limits<float>::quiet_NaN());
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u,
                        buildSyntheticWeightsIndex("w", static_cast<uint32_t>(OlWeightType::Float32),
                                                   1u, {2u, 0u, 0u, 0u}, 0u, 8u)});
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, w});
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::NonFiniteWeightValue);
    }
    // Non-finite FP32 weight (+Inf)
    {
        auto secs = makeBaseMandatorySections();
        std::vector<uint8_t> w;
        appendF32Le(w, std::numeric_limits<float>::infinity());
        appendF32Le(w, 1.0f);
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u,
                        buildSyntheticWeightsIndex("w", static_cast<uint32_t>(OlWeightType::Float32),
                                                   1u, {2u, 0u, 0u, 0u}, 0u, 8u)});
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, w});
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::NonFiniteWeightValue);
    }
    // Unsupported tensor weight type (Float16) in WEIGHTS_INDEX
    {
        auto secs = makeBaseMandatorySections();
        std::vector<uint8_t> w(8u, 0u);
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u,
                        buildSyntheticWeightsIndex("w", static_cast<uint32_t>(OlWeightType::Float16),
                                                   1u, {2u, 0u, 0u, 0u}, 0u, 8u)});
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, w});
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::UnsupportedWeightType);
    }
    // Allocation-limit violation (weights cap)
    {
        auto secs = makeBaseMandatorySections();
        std::vector<uint8_t> w(16u, 0u);
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u,
                        buildSyntheticWeightsIndex("w", static_cast<uint32_t>(OlWeightType::Float32),
                                                   1u, {4u, 0u, 0u, 0u}, 0u, 16u)});
        secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, w});
        auto b = assembleContainer(secs);
        OlLoadLimits tight;
        tight.maxWeightsDataBytes = 8u;
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size(), tight).error,
                      OlSttError::AllocationLimitExceeded);
    }
    // Incompatible frontend audio sample rate
    {
        auto secs = makeBaseMandatorySections();
        secs[1].payload = buildSyntheticFrontendConfig(44100u, 1u, 96000u);
        auto b = assembleContainer(secs);
        VOX_ASSERT_EQ(OlModelLoader::loadFromBytes(b.data(), b.size()).error,
                      OlSttError::InvalidFrontendConfig);
    }
    return true;
}

// --- Vocabulary UTF-8 & bounds tests ---
bool testVocabularyValidation() {
    OlVocab vocab;
    std::string err;

    // Valid English, Urdu Arabic-script, Roman Urdu, mixed-script (with ZWNJ)
    const std::vector<std::pair<uint32_t, std::string>> multi = {
        {0u, "<blk>"},
        {1u, "open"},
        {2u, "\xD8\xA2\xD9\x88\xD8\xA7\xD8\xB2"},                  // "آواز"
        {3u, "salam"},                                             // Roman Urdu
        {4u, "Vox \xD9\x85\xDB\x8C\xE2\x80\x8C\xDA\xA9\xDB\x8C"}   // mixed + ZWNJ
    };
    const auto validPayload = buildVocabPayload(multi, 5u, 0u);
    VOX_ASSERT_EQ(vocab.parse(validPayload.data(), validPayload.size(), 16u, 64u, &err),
                  OlSttError::None);
    VOX_ASSERT_EQ(vocab.tokenCount(), 5u);
    uint32_t foundId = 999u;
    VOX_ASSERT_TRUE(vocab.findIdByToken("\xD8\xA2\xD9\x88\xD8\xA7\xD8\xB2", foundId));
    VOX_ASSERT_EQ(foundId, 2u);

    // Invalid UTF-8 sequences
    const std::vector<std::vector<uint8_t>> badUtf8 = {
        {0x80u},                                // stray continuation
        {0xC0u, 0xAFu},                         // overlong 2-byte '/'
        {0xE0u, 0x80u, 0xAFu},                  // overlong 3-byte
        {0xEDu, 0xA0u, 0x80u},                  // UTF-16 surrogate U+D800
        {0xEDu, 0xBFu, 0xBFu},                  // UTF-16 surrogate U+DFFF
        {0xF0u, 0x80u, 0x80u, 0xAFu},           // overlong 4-byte
        {0xF4u, 0x90u, 0x80u, 0x80u},           // > U+10FFFF
        {0xE2u, 0x82u},                         // truncated 3-byte sequence
        {'a', 0x00u, 'b'}                       // embedded NUL byte
    };
    for (const auto& bad : badUtf8) {
        VOX_ASSERT_TRUE(!OlVocab::isValidUtf8(bad.data(), bad.size()));
        const std::string badStr(reinterpret_cast<const char*>(bad.data()), bad.size());
        const auto badPayload = buildVocabPayload({{0u, badStr}}, 1u, 0u);
        VOX_ASSERT_EQ(vocab.parse(badPayload.data(), badPayload.size(), 16u, 64u, &err),
                      OlSttError::InvalidVocabulary);
        VOX_ASSERT_TRUE(!vocab.isLoaded());
    }

    // Duplicate token ID
    {
        const auto p = buildVocabPayload({{0u, "a"}, {0u, "b"}}, 2u, 0u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size()), OlSttError::InvalidVocabulary);
    }
    // Duplicate token string
    {
        const auto p = buildVocabPayload({{0u, "same"}, {1u, "same"}}, 2u, 0u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size()), OlSttError::InvalidVocabulary);
    }
    // Out-of-range token ID
    {
        const auto p = buildVocabPayload({{0u, "a"}, {5u, "b"}}, 2u, 0u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size()), OlSttError::InvalidVocabulary);
    }
    // Invalid blank ID
    {
        const auto p = buildVocabPayload({{0u, "a"}}, 1u, 1u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size()), OlSttError::InvalidVocabulary);
    }
    // Excessive token count
    {
        const auto p = buildVocabPayload({{0u, "a"}, {1u, "b"}}, 2u, 0u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size(), 1u, 64u), OlSttError::AllocationLimitExceeded);
    }
    // Excessive token length
    {
        const auto p = buildVocabPayload({{0u, "toolongtoken"}}, 1u, 0u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size(), 16u, 4u), OlSttError::AllocationLimitExceeded);
    }
    // Truncated vocabulary data
    {
        const auto p = buildVocabPayload({{0u, "hello"}, {1u, "world"}}, 2u, 0u);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size() - 2u), OlSttError::InvalidVocabulary);
    }
    // Trailing garbage byte
    {
        auto p = buildVocabPayload({{0u, "hello"}}, 1u, 0u);
        p.push_back(0xFFu);
        VOX_ASSERT_EQ(vocab.parse(p.data(), p.size()), OlSttError::InvalidVocabulary);
    }
    return true;
}

// --- Duplicate tensor name inside WEIGHTS_INDEX ---
bool testDuplicateTensorInWeightsIndex() {
    auto secs = makeBaseMandatorySections();

    // Build WEIGHTS_INDEX payload with two descriptors sharing name "w".
    std::vector<uint8_t> idx;
    appendU32Le(idx, vox::stt::format::kOlWeightsIndexPayloadVersionV1);
    appendU32Le(idx, 2u);  // tensorCount
    appendU32Le(idx, 0u);  // reserved0
    appendU32Le(idx, 0u);  // reserved1

    const std::string dupName = "w";
    for (uint32_t i = 0; i < 2u; ++i) {
        appendU32Le(idx, static_cast<uint32_t>(dupName.size()));
        appendU32Le(idx, static_cast<uint32_t>(OlWeightType::Float32));
        appendU32Le(idx, 1u);  // rank
        appendU32Le(idx, 0u);  // recReserved
        appendU32Le(idx, 2u);  // dim0
        appendU32Le(idx, 0u);  // dim1
        appendU32Le(idx, 0u);  // dim2
        appendU32Le(idx, 0u);  // dim3
        appendU64Le(idx, static_cast<uint64_t>(i) * 8u);  // non-overlapping offsets
        appendU64Le(idx, 8u);                             // 2 * sizeof(float)
        appendBytes(idx, dupName);
    }

    std::vector<uint8_t> weightsData(16u, 0u);
    secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u, std::move(idx)});
    secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, std::move(weightsData)});

    const auto container = assembleContainer(secs);
    const auto res = OlModelLoader::loadFromBytes(container.data(), container.size());
    VOX_ASSERT_EQ(res.error, OlSttError::InvalidWeightsIndex);
    return true;
}

#if VOX_OL_TEST_POSIX
bool writeAllFd(int fd, const uint8_t* data, std::size_t size, std::string& outErr) {
    std::size_t written = 0u;
    while (written < size) {
        const ssize_t n = ::write(fd, data + written, size - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            outErr = std::string("write failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            outErr = "write returned 0 before all bytes were written";
            return false;
        }
        written += static_cast<std::size_t>(n);
    }
    if (written != size) {
        outErr = "written byte count mismatch";
        return false;
    }
    return true;
}

struct ScopedTempDir {
    std::string dirPath;
    std::vector<std::string> files;
    bool cleaned = false;

    ~ScopedTempDir() {
        if (!cleaned && !dirPath.empty()) {
            for (const auto& f : files) {
                (void)::unlink(f.c_str());
            }
            (void)::rmdir(dirPath.c_str());
        }
    }

    void trackFile(const std::string& path) {
        files.push_back(path);
    }

    bool unlinkTrackedFile(const std::string& path, std::string& outErr) {
        if (::unlink(path.c_str()) != 0) {
            outErr = "unlink(" + path + ") failed: " + std::strerror(errno);
            return false;
        }
        const auto it = std::find(files.begin(), files.end(), path);
        if (it != files.end()) {
            files.erase(it);
        }
        return true;
    }

    bool cleanupAll(std::string& outErr) {
        bool ok = true;
        std::string firstErr;
        for (const auto& f : files) {
            if (::unlink(f.c_str()) != 0) {
                if (ok) {
                    firstErr = "unlink(" + f + ") failed: " + std::strerror(errno);
                }
                ok = false;
            }
        }
        files.clear();
        if (!dirPath.empty() && ::rmdir(dirPath.c_str()) != 0) {
            if (ok) {
                firstErr = "rmdir(" + dirPath + ") failed: " + std::strerror(errno);
            }
            ok = false;
        }
        cleaned = true;
        if (!ok) {
            outErr = firstErr;
        }
        return ok;
    }
};
#endif

// --- POSIX safe file loader tests ---
bool testFileLoaderSafety() {
#if VOX_OL_TEST_POSIX
    // Missing file
    {
        const auto res = OlModelLoader::loadFromFile("/tmp/vox_ol_does_not_exist_5b.ol");
        VOX_ASSERT_EQ(res.status, OlSttStatus::ModelMissing);
        VOX_ASSERT_EQ(res.error, OlSttError::FileNotFound);
    }
    // Traversal segment rejected
    {
        const auto res = OlModelLoader::loadFromFile("/tmp/../tmp/nonexistent.ol");
        VOX_ASSERT_EQ(res.error, OlSttError::InsecureFilePath);
    }

    char dirTemplate[] = "/tmp/vox_ol_test_XXXXXX";
    char* createdDir = ::mkdtemp(dirTemplate);
    if (createdDir == nullptr) {
        std::fprintf(stderr, "mkdtemp failed: %s\n", std::strerror(errno));
        return false;
    }

    ScopedTempDir tempDir;
    tempDir.dirPath = createdDir;

    const std::string modelPath = tempDir.dirPath + "/synthetic.ol";
    const std::string linkPath = tempDir.dirPath + "/link.ol";
    const auto bytes = assembleContainer(makeBaseMandatorySections(),
                                         vox::stt::format::kOlModelFlagTrainedValidated);

    const int fd = ::open(modelPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "open(%s) failed: %s\n", modelPath.c_str(), std::strerror(errno));
        return false;
    }
    tempDir.trackFile(modelPath);

    std::string ioErr;
    const bool wroteAll = writeAllFd(fd, bytes.data(), bytes.size(), ioErr);
    const int closeRc = ::close(fd);
    const int closeErrno = errno;
    if (!wroteAll) {
        std::fprintf(stderr, "%s\n", ioErr.c_str());
        return false;
    }
    if (closeRc != 0) {
        std::fprintf(stderr, "close(%s) failed: %s\n", modelPath.c_str(), std::strerror(closeErrno));
        return false;
    }

    // Valid regular file inside allowed root
    const auto ok = OlModelLoader::loadFromFileInDirectory(modelPath.c_str(), tempDir.dirPath.c_str());
    VOX_ASSERT_EQ(ok.status, OlSttStatus::StructurallyValid);
    VOX_ASSERT_TRUE(!ok.productionReady);
    VOX_ASSERT_TRUE(!ok.trustedOrAuthentic);

    // Symlink rejected (O_NOFOLLOW)
    if (::symlink(modelPath.c_str(), linkPath.c_str()) != 0) {
        std::fprintf(stderr, "symlink(%s -> %s) failed: %s\n",
                     linkPath.c_str(), modelPath.c_str(), std::strerror(errno));
        return false;
    }
    tempDir.trackFile(linkPath);
    const auto sym = OlModelLoader::loadFromFile(linkPath.c_str());
    VOX_ASSERT_EQ(sym.error, OlSttError::InsecureFilePath);
    if (!tempDir.unlinkTrackedFile(linkPath, ioErr)) {
        std::fprintf(stderr, "%s\n", ioErr.c_str());
        return false;
    }

    // Directory rejected (non-regular file)
    const auto dirRes = OlModelLoader::loadFromFile(tempDir.dirPath.c_str());
    VOX_ASSERT_EQ(dirRes.error, OlSttError::InsecureFilePath);

    // Escape outside allowed root rejected
    const auto esc = OlModelLoader::loadFromFileInDirectory(modelPath.c_str(), "/nonexistent_root_dir");
    VOX_ASSERT_EQ(esc.error, OlSttError::InsecureFilePath);

    if (!tempDir.cleanupAll(ioErr)) {
        std::fprintf(stderr, "%s\n", ioErr.c_str());
        return false;
    }
    return true;
#else
    gLastTestSkipped = true;
    gLastSkipReason = "non-POSIX platform: POSIX file safety checks unavailable";
    return true;
#endif
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        bool (*fn)();
    };

    const TestCase cases[] = {
        {"testIntegrityVectors", testIntegrityVectors},
        {"testValidContainersAndTrainedFlagGuard", testValidContainersAndTrainedFlagGuard},
        {"testHeaderAndFormatRejections", testHeaderAndFormatRejections},
        {"testSectionValidation", testSectionValidation},
        {"testWeightsAndLimits", testWeightsAndLimits},
        {"testVocabularyValidation", testVocabularyValidation},
        {"testDuplicateTensorInWeightsIndex", testDuplicateTensorInWeightsIndex},
        {"testFileLoaderSafety", testFileLoaderSafety},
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
    std::printf("\nOlSttLoaderTest summary: %d passed, %d skipped, %d total.\n",
                passed, skipped, total);
    return 0;
}
