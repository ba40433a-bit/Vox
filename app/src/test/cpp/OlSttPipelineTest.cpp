#include "OlModelFormat.h"
#include "OlModelLoader.h"
#include "OlSttPipeline.h"
#include "OlVocab.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#ifdef VOX_STATIC_TEST_HARNESS
extern "C" int __android_log_print(int, const char*, const char*, ...) {
    return 0;
}
#endif

namespace {

using vox::stt::OlArchitectureId;
using vox::stt::OlGruCtcModel;
using vox::stt::OlModelError;
using vox::stt::OlModelLoadResult;
using vox::stt::OlModelLoader;
using vox::stt::OlSttError;
using vox::stt::OlSttPipeline;
using vox::stt::OlSttPipelineLimits;
using vox::stt::OlSttPipelineResult;
using vox::stt::OlSttPipelineStage;
using vox::stt::OlSttPipelineStatus;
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
    uint32_t bits = 0u;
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

// Synthetic test fixture builders ONLY — NEVER trained speech models or production weights.
struct NamedTensorSpec {
    std::string name;
    uint32_t rank = 1u;
    uint32_t dim0 = 0u;
    uint32_t dim1 = 0u;
    std::vector<float> values;
};

struct SyntheticContainer {
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> weights;
    OlModelLoadResult loadResult;
};

std::vector<NamedTensorSpec> makeCanonicalTensors(
    uint32_t numLayers,
    uint32_t hiddenDim,
    uint32_t vocabSize,
    float fillVal = 0.0f
) {
    std::vector<NamedTensorSpec> list;
    for (uint32_t l = 0u; l < numLayers; ++l) {
        const uint32_t inDim = (l == 0u) ? 40u : hiddenDim;
        const uint32_t g = 3u * hiddenDim;
        list.push_back({OlGruCtcModel::layerWeightIhName(l), 2u, g, inDim,
                        std::vector<float>(static_cast<std::size_t>(g) * inDim, fillVal)});
        list.push_back({OlGruCtcModel::layerWeightHhName(l), 2u, g, hiddenDim,
                        std::vector<float>(static_cast<std::size_t>(g) * hiddenDim, fillVal)});
        list.push_back({OlGruCtcModel::layerBiasIhName(l), 1u, g, 0u,
                        std::vector<float>(g, fillVal)});
        list.push_back({OlGruCtcModel::layerBiasHhName(l), 1u, g, 0u,
                        std::vector<float>(g, fillVal)});
    }
    list.push_back({OlGruCtcModel::outputWeightName(), 2u, vocabSize, hiddenDim,
                    std::vector<float>(static_cast<std::size_t>(vocabSize) * hiddenDim, fillVal)});
    list.push_back({OlGruCtcModel::outputBiasName(), 1u, vocabSize, 0u,
                    std::vector<float>(vocabSize, fillVal)});
    return list;
}

SyntheticContainer buildSyntheticContainer(
    uint32_t numLayers,
    uint32_t hiddenDim,
    const std::vector<std::pair<uint32_t, std::string>>& vocabEntries,
    uint32_t blankTokenId,
    const std::vector<NamedTensorSpec>& tensors,
    uint32_t normalizationMode = 2u,
    uint32_t modelFlags = 0u,
    uint32_t maxSequenceFrames = 600u
) {
    SyntheticContainer out;
    const uint32_t vocabSize = static_cast<uint32_t>(vocabEntries.size());

    std::vector<uint8_t> wIndex;
    appendU32Le(wIndex, vox::stt::format::kOlWeightsIndexPayloadVersionV1);
    appendU32Le(wIndex, static_cast<uint32_t>(tensors.size()));
    appendU32Le(wIndex, 0u);
    appendU32Le(wIndex, 0u);

    std::vector<uint8_t> wData;
    for (const auto& t : tensors) {
        const uint64_t dataOffset = static_cast<uint64_t>(wData.size());
        const uint64_t dataBytes = static_cast<uint64_t>(t.values.size()) * sizeof(float);
        for (float f : t.values) {
            appendF32Le(wData, f);
        }
        appendU32Le(wIndex, static_cast<uint32_t>(t.name.size()));
        appendU32Le(wIndex, static_cast<uint32_t>(OlWeightType::Float32));
        appendU32Le(wIndex, t.rank);
        appendU32Le(wIndex, 0u);
        appendU32Le(wIndex, t.dim0);
        appendU32Le(wIndex, t.rank == 2u ? t.dim1 : 0u);
        appendU32Le(wIndex, 0u);
        appendU32Le(wIndex, 0u);
        appendU64Le(wIndex, dataOffset);
        appendU64Le(wIndex, dataBytes);
        appendBytes(wIndex, t.name);
    }

    struct Sec {
        uint32_t type = 0u;
        uint32_t flags = 0u;
        std::vector<uint8_t> payload;
    };
    std::vector<Sec> secs;

    // METADATA
    {
        const std::string name = "synthetic_pipeline_fixture";
        const std::string ver = "0.0.1-synthetic";
        const std::string owner = "OL-unit-test";
        const std::string desc = "Synthetic pipeline test fixture only (not trained).";
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlMetadataPayloadVersionV1);
        appendU32Le(p, 0u);
        appendU32Le(p, static_cast<uint32_t>(name.size()));
        appendU32Le(p, static_cast<uint32_t>(ver.size()));
        appendU32Le(p, static_cast<uint32_t>(owner.size()));
        appendU32Le(p, static_cast<uint32_t>(desc.size()));
        appendBytes(p, name);
        appendBytes(p, ver);
        appendBytes(p, owner);
        appendBytes(p, desc);
        secs.push_back({static_cast<uint32_t>(OlSectionType::Metadata),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // FRONTEND_CONFIG
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlFrontendConfigPayloadVersionV1);
        appendU32Le(p, 16000u);
        appendU32Le(p, 1u);
        appendU32Le(p, 400u);
        appendU32Le(p, 160u);
        appendU32Le(p, 512u);
        appendU32Le(p, 40u);
        appendU32Le(p, normalizationMode);
        appendU32Le(p, 96000u);
        appendU32Le(p, 0u);
        secs.push_back({static_cast<uint32_t>(OlSectionType::FrontendConfig),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // MODEL_CONFIG
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlModelConfigPayloadVersionV1);
        appendU32Le(p, static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1));
        appendU32Le(p, static_cast<uint32_t>(OlWeightType::Float32));
        appendU32Le(p, 40u);
        appendU32Le(p, hiddenDim);
        appendU32Le(p, numLayers);
        appendU32Le(p, vocabSize);
        appendU32Le(p, blankTokenId);
        appendU32Le(p, maxSequenceFrames);
        appendU32Le(p, 0u);
        secs.push_back({static_cast<uint32_t>(OlSectionType::ModelConfig),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // VOCABULARY
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlVocabPayloadVersionV1);
        appendU32Le(p, vox::stt::format::kOlVocabFlagUniqueTokens);
        appendU32Le(p, vocabSize);
        appendU32Le(p, blankTokenId);
        appendU32Le(p, 0u);
        appendU32Le(p, 0u);
        for (const auto& kv : vocabEntries) {
            appendU32Le(p, kv.first);
            appendU16Le(p, static_cast<uint16_t>(kv.second.size()));
            appendU16Le(p, 0u);
            appendBytes(p, kv.second);
        }
        secs.push_back({static_cast<uint32_t>(OlSectionType::Vocabulary),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // LANGUAGE_CONFIG
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlLanguageConfigPayloadVersionV1);
        appendU32Le(p, 2u);
        appendU32Le(p, 0u);
        appendU32Le(p, 0u);
        appendU16Le(p, 2u);
        appendU16Le(p, 0u);
        appendBytes(p, "en");
        appendU16Le(p, 2u);
        appendU16Le(p, 0u);
        appendBytes(p, "ur");
        secs.push_back({static_cast<uint32_t>(OlSectionType::LanguageConfig),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }

    secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u, std::move(wIndex)});
    secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, wData});

    const uint64_t tableStart = vox::stt::format::kOlSectionTableOffset;
    const uint64_t tableBytes =
        static_cast<uint64_t>(secs.size()) * vox::stt::format::kOlSectionEntrySize;
    uint64_t cursor = 0u;
    vox::stt::format::checkedAlignUpU64(
        tableStart + tableBytes, vox::stt::format::kOlSectionAlignment, cursor
    );
    std::vector<uint64_t> offsets;
    for (const auto& s : secs) {
        offsets.push_back(cursor);
        uint64_t next = 0u;
        vox::stt::format::checkedAlignUpU64(
            cursor + s.payload.size(), vox::stt::format::kOlSectionAlignment, next
        );
        cursor = next;
    }

    std::vector<uint8_t> file(static_cast<std::size_t>(cursor), 0u);
    std::memcpy(file.data(), vox::stt::format::kOlMagic.data(), vox::stt::format::kOlMagic.size());
    writeU32LeAt(file, vox::stt::format::kHdrOffVersion, vox::stt::format::kOlFormatVersionV1);
    writeU32LeAt(file, vox::stt::format::kHdrOffHeaderSize,
                 static_cast<uint32_t>(vox::stt::format::kOlFixedHeaderSize));
    writeU32LeAt(file, vox::stt::format::kHdrOffArchId,
                 static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1));
    writeU32LeAt(file, vox::stt::format::kHdrOffModelFlags, modelFlags);
    writeU64LeAt(file, vox::stt::format::kHdrOffTotalFileSize, static_cast<uint64_t>(file.size()));
    writeU32LeAt(file, vox::stt::format::kHdrOffSectionCount, static_cast<uint32_t>(secs.size()));
    writeU32LeAt(file, vox::stt::format::kHdrOffSectionEntrySize,
                 static_cast<uint32_t>(vox::stt::format::kOlSectionEntrySize));
    writeU64LeAt(file, vox::stt::format::kHdrOffSectionTableOffset, tableStart);
    writeU64LeAt(file, vox::stt::format::kHdrOffTimestamp, 1700000000ULL);

    for (std::size_t i = 0u; i < secs.size(); ++i) {
        const std::size_t off = static_cast<std::size_t>(offsets[i]);
        if (!secs[i].payload.empty()) {
            std::memcpy(file.data() + off, secs[i].payload.data(), secs[i].payload.size());
        }
        const uint32_t crc = vox::stt::integrity::computeCrc32c(
            secs[i].payload.empty() ? nullptr : secs[i].payload.data(), secs[i].payload.size()
        );
        const std::size_t ent = static_cast<std::size_t>(tableStart) + (i * 32u);
        writeU32LeAt(file, ent + vox::stt::format::kSecOffType, secs[i].type);
        writeU32LeAt(file, ent + vox::stt::format::kSecOffFlags, secs[i].flags);
        writeU64LeAt(file, ent + vox::stt::format::kSecOffOffset, offsets[i]);
        writeU64LeAt(file, ent + vox::stt::format::kSecOffSize,
                     static_cast<uint64_t>(secs[i].payload.size()));
        writeU32LeAt(file, ent + vox::stt::format::kSecOffCrc32c, crc);
        writeU32LeAt(file, ent + vox::stt::format::kSecOffReserved, 0u);
    }

    const auto sha = vox::stt::integrity::computeSha256(
        file.data() + vox::stt::format::kOlHashStartOffset,
        file.size() - static_cast<std::size_t>(vox::stt::format::kOlHashStartOffset)
    );
    std::memcpy(file.data() + vox::stt::format::kHdrOffSha256, sha.data(), sha.size());

    out.weights = std::move(wData);
    out.bytes = std::move(file);
    out.loadResult = OlModelLoader::loadFromBytes(out.bytes.data(), out.bytes.size());
    return out;
}

std::vector<std::pair<uint32_t, std::string>> makeMultilingualVocab() {
    return {
        {0u, "<blank>"},
        {1u, "hello"},
        {2u, "\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85"},  // "سلام" (Urdu)
        {3u, "salam"}                               // Roman Urdu
    };
}

// --- 1. Initialization and explicit readiness/trust status flags ---
bool testPipelineInitializationAndStatus() {
    const auto vocab = makeMultilingualVocab();
    auto t = makeCanonicalTensors(2u, 4u, 4u, 0.0f);
    auto container = buildSyntheticContainer(
        2u, 4u, vocab, 0u, t, 2u, vox::stt::format::kOlModelFlagTrainedValidated
    );
    VOX_ASSERT_EQ(container.loadResult.status, OlSttStatus::StructurallyValid);

    OlSttPipeline pipeline;
    const OlSttPipelineStatus pre = pipeline.getStatus();
    VOX_ASSERT_TRUE(!pre.containerStructurallyValid);
    VOX_ASSERT_TRUE(!pre.initialized);
    VOX_ASSERT_TRUE(!pre.authenticModel);
    VOX_ASSERT_TRUE(!pre.productionReady);

    OlSttError loaderErr = OlSttError::InternalError;
    VOX_ASSERT_EQ(
        pipeline.initializeFromContainerBytes(
            container.bytes.data(), container.bytes.size(), OlSttPipelineLimits{}, &loaderErr
        ),
        OlModelError::None
    );
    VOX_ASSERT_EQ(loaderErr, OlSttError::None);

    const OlSttPipelineStatus post = pipeline.getStatus();
    VOX_ASSERT_TRUE(post.containerStructurallyValid);
    VOX_ASSERT_TRUE(post.initialized);
    // CRITICAL: TRAINED_VALIDATED flag must NEVER mark a model authentic or production-ready.
    VOX_ASSERT_TRUE(!post.authenticModel);
    VOX_ASSERT_TRUE(!post.productionReady);
    VOX_ASSERT_TRUE(!pipeline.trustedOrAuthentic());
    VOX_ASSERT_TRUE(!pipeline.productionReady());
    VOX_ASSERT_EQ(pipeline.inputFeatureDim(), 40u);
    VOX_ASSERT_EQ(pipeline.vocabSize(), 4u);
    VOX_ASSERT_EQ(pipeline.blankTokenId(), 0u);
    VOX_ASSERT_TRUE(pipeline.estimatedScratchBytes() > 0ULL);

    // Double initialization fails cleanly without tearing down valid state.
    VOX_ASSERT_EQ(
        pipeline.initializeFromLoadResult(
            container.loadResult, container.weights.data(), container.weights.size()
        ),
        OlModelError::AlreadyInitialized
    );
    VOX_ASSERT_TRUE(pipeline.isInitialized());
    return true;
}

// --- 2. Invalid config, vocab mismatch, normalization mismatch, scratch limits ---
bool testInvalidConfigVocabAndNormalization() {
    const auto vocab = makeMultilingualVocab();
    auto t = makeCanonicalTensors(1u, 2u, 4u, 0.0f);

    // Invalid container bytes (null / corrupt).
    {
        OlSttPipeline p;
        OlSttError loaderErr = OlSttError::None;
        VOX_ASSERT_EQ(p.initializeFromContainerBytes(nullptr, 0u, OlSttPipelineLimits{}, &loaderErr),
                      OlModelError::InvalidWeightsData);
        VOX_ASSERT_EQ(loaderErr, OlSttError::FileTooSmall);
        VOX_ASSERT_TRUE(!p.isInitialized());

        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);
        c.bytes.back() ^= 0xFFu;
        VOX_ASSERT_EQ(
            p.initializeFromContainerBytes(c.bytes.data(), c.bytes.size(), OlSttPipelineLimits{}, &loaderErr),
            OlModelError::InvalidModelState
        );
        VOX_ASSERT_EQ(loaderErr, OlSttError::Sha256Mismatch);
        VOX_ASSERT_TRUE(!p.isInitialized());
    }

    // Incompatible frontend normalization modes (0 and 1 rejected; StreamingCmvn=2 required).
    for (uint32_t badMode : {0u, 1u}) {
        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t, badMode);
        VOX_ASSERT_EQ(c.loadResult.status, OlSttStatus::StructurallyValid);
        OlSttPipeline p;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(c.loadResult, c.weights.data(), c.weights.size()),
                      OlModelError::DimensionMismatch);
        VOX_ASSERT_TRUE(!p.isInitialized());
    }

    // Vocab size and blank ID mismatches rejected.
    {
        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);
        auto badVocabSize = c.loadResult;
        badVocabSize.modelConfig.vocabSize = 5u;
        OlSttPipeline p;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(badVocabSize, c.weights.data(), c.weights.size()),
                      OlModelError::DimensionMismatch);
        VOX_ASSERT_TRUE(!p.isInitialized());

        auto badBlank = c.loadResult;
        badBlank.modelConfig.blankTokenId = 1u;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(badBlank, c.weights.data(), c.weights.size()),
                      OlModelError::DimensionMismatch);
        VOX_ASSERT_TRUE(!p.isInitialized());
    }

    // Oversized scratch requirement rejected cleanly with fail-closed shutdown.
    {
        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);
        OlSttPipelineLimits tight;
        tight.maxScratchBytes = 64ULL;
        OlSttPipeline p;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(c.loadResult, c.weights.data(), c.weights.size(), tight),
                      OlModelError::AllocationLimitExceeded);
        VOX_ASSERT_TRUE(!p.isInitialized());
        VOX_ASSERT_EQ(p.estimatedScratchBytes(), 0ULL);
    }
    return true;
}

// --- 3. Uninitialized, invalid PCM, short PCM, and sample limit violations ---
bool testInvalidPcmAndFrontendFailures() {
    const auto vocab = makeMultilingualVocab();
    auto t = makeCanonicalTensors(1u, 2u, 4u, 0.0f);
    auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);

    OlSttPipeline p;
    OlSttPipelineResult res;

    // Uninitialized pipeline.
    std::vector<int16_t> pcm(880u, 500);
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), res),
                  OlModelError::NotInitialized);
    VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::Validation);

    OlSttPipelineLimits lim;
    lim.maxInputSamples = 1600u;
    VOX_ASSERT_EQ(p.initializeFromLoadResult(c.loadResult, c.weights.data(), c.weights.size(), lim),
                  OlModelError::None);

    // Empty PCM (0 samples).
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), 0u, res), OlModelError::EmptyInput);
    VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::Validation);

    // Null PCM with nonzero sample count.
    VOX_ASSERT_EQ(p.recognizeUtterance(nullptr, 880u, res), OlModelError::InvalidArgument);
    VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::Validation);

    // PCM shorter than one 400-sample frontend frame -> EmptyInput at Frontend stage.
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), 100u, res), OlModelError::EmptyInput);
    VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::Frontend);

    // PCM exceeding maxInputSamples -> AllocationLimitExceeded at Validation stage.
    std::vector<int16_t> tooLong(2000u, 100);
    VOX_ASSERT_EQ(p.recognizeUtterance(tooLong.data(), tooLong.size(), res),
                  OlModelError::AllocationLimitExceeded);
    VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::Validation);
    return true;
}

// --- 4. GRU numerical failure and CTC decoder limit failures ---
bool testGruFailureAndDecoderFailure() {
    const auto vocab = makeMultilingualVocab();
    std::vector<int16_t> pcm(880u, 0);
    for (std::size_t i = 0u; i < pcm.size(); ++i) {
        pcm[i] = static_cast<int16_t>((i % 2u == 0u) ? 4000 : -4000);
    }

    // GRU numerical overflow -> NumericalError at GruInference stage.
    {
        auto t = makeCanonicalTensors(1u, 2u, 4u, 0.0f);
        t[2].values[4] = 10.0f;           // bias_ih n0 -> positive h0
        t[2].values[5] = 10.0f;           // bias_ih n1 -> positive h1
        t[4].values[0] = 3.2e38f;         // ctc_proj.weight[0,0]
        t[4].values[1] = 3.2e38f;         // ctc_proj.weight[0,1] -> sums > FLT_MAX
        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);
        OlSttPipeline p;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(c.loadResult, c.weights.data(), c.weights.size()),
                      OlModelError::None);
        OlSttPipelineResult res;
        VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), res),
                      OlModelError::NumericalError);
        VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::GruInference);
        VOX_ASSERT_TRUE(res.text.empty());
        VOX_ASSERT_TRUE(res.tokenIds.empty());
    }

    // Decoder output token limit exceeded -> AllocationLimitExceeded at CtcDecode stage.
    {
        auto t = makeCanonicalTensors(1u, 2u, 4u, 0.0f);
        t[5].values = {-5.0f, -5.0f, 5.0f, -5.0f};  // always emits token 2 ("سلام")
        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);
        OlSttPipelineLimits lim;
        lim.decoderLimits.maxOutputTokens = 0u;
        OlSttPipeline p;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(c.loadResult, c.weights.data(), c.weights.size(), lim),
                      OlModelError::None);
        OlSttPipelineResult res;
        VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), res),
                      OlModelError::AllocationLimitExceeded);
        VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::CtcDecode);
        VOX_ASSERT_TRUE(res.text.empty());
    }

    // Decoder output text byte limit exceeded -> AllocationLimitExceeded at CtcDecode stage.
    {
        auto t = makeCanonicalTensors(1u, 2u, 4u, 0.0f);
        t[5].values = {-5.0f, -5.0f, 5.0f, -5.0f};  // "سلام" is 8 UTF-8 bytes
        auto c = buildSyntheticContainer(1u, 2u, vocab, 0u, t);
        OlSttPipelineLimits lim;
        lim.decoderLimits.maxOutputTextBytes = 4u;
        OlSttPipeline p;
        VOX_ASSERT_EQ(p.initializeFromLoadResult(c.loadResult, c.weights.data(), c.weights.size(), lim),
                      OlModelError::None);
        OlSttPipelineResult res;
        VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), res),
                      OlModelError::AllocationLimitExceeded);
        VOX_ASSERT_EQ(res.stage, OlSttPipelineStage::CtcDecode);
        VOX_ASSERT_TRUE(res.text.empty());
    }
    return true;
}

// --- 5. Cancellation, state reset, recovery, shutdown, UTF-8 output & determinism ---
bool testCancellationShutdownUtf8AndDeterminism() {
    const auto vocab = makeMultilingualVocab();
    const std::string expectedUrdu = "\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85";  // "سلام"

    // Synthetic model whose CTC bias deterministically selects token 2 ("سلام").
    auto t = makeCanonicalTensors(2u, 4u, 4u, 0.0f);
    t[9].values = {-2.0f, -1.0f, 6.0f, -0.5f};
    auto c = buildSyntheticContainer(2u, 4u, vocab, 0u, t);

    std::vector<int16_t> pcm(880u, 1000);  // produces 4 frames

    OlSttPipeline p;
    VOX_ASSERT_EQ(p.initializeFromContainerBytes(c.bytes.data(), c.bytes.size()),
                  OlModelError::None);

    // Baseline utterance.
    OlSttPipelineResult baseline;
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), baseline), OlModelError::None);
    VOX_ASSERT_EQ(baseline.stage, OlSttPipelineStage::None);
    VOX_ASSERT_EQ(baseline.featureFramesProduced, 4u);
    VOX_ASSERT_EQ(baseline.logitsFramesProcessed, 4u);
    VOX_ASSERT_EQ(baseline.tokenIds.size(), 1u);
    VOX_ASSERT_EQ(baseline.tokenIds[0], 2u);
    VOX_ASSERT_EQ(baseline.rawNonBlankFrames, 4u);
    VOX_ASSERT_EQ(baseline.collapsedDuplicates, 3u);
    VOX_ASSERT_EQ(baseline.text, expectedUrdu);
    VOX_ASSERT_TRUE(OlVocab::isValidUtf8(
        reinterpret_cast<const uint8_t*>(baseline.text.data()), baseline.text.size(), true));
    VOX_ASSERT_TRUE(!baseline.trustedOrAuthentic);
    VOX_ASSERT_TRUE(!baseline.productionReady);

    // Cancelled utterance returns Cancelled with empty output.
    std::atomic<bool> cancel{true};
    OlSttPipelineResult cancelled;
    cancelled.text = "stale";
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), cancelled, &cancel),
                  OlModelError::Cancelled);
    VOX_ASSERT_EQ(cancelled.stage, OlSttPipelineStage::Cancelled);
    VOX_ASSERT_TRUE(cancelled.text.empty());
    VOX_ASSERT_TRUE(cancelled.tokenIds.empty());
    VOX_ASSERT_EQ(cancelled.featureFramesProduced, 0u);

    // Subsequent valid utterance recovers cleanly and matches baseline deterministically.
    for (int run = 0; run < 3; ++run) {
        OlSttPipelineResult again;
        VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), again), OlModelError::None);
        VOX_ASSERT_EQ(again.tokenIds, baseline.tokenIds);
        VOX_ASSERT_EQ(again.text, baseline.text);
        VOX_ASSERT_EQ(again.featureFramesProduced, baseline.featureFramesProduced);
        VOX_ASSERT_EQ(again.logitsFramesProcessed, baseline.logitsFramesProcessed);
        VOX_ASSERT_EQ(again.rawNonBlankFrames, baseline.rawNonBlankFrames);
        VOX_ASSERT_EQ(again.collapsedDuplicates, baseline.collapsedDuplicates);
    }

    // Explicit reset succeeds while initialized.
    VOX_ASSERT_EQ(p.reset(), OlModelError::None);

    // Shutdown releases state and blocks further inference/reset until re-initialized.
    VOX_ASSERT_EQ(p.shutdown(), OlModelError::None);
    const OlSttPipelineStatus down = p.getStatus();
    VOX_ASSERT_TRUE(!down.initialized);
    VOX_ASSERT_TRUE(!down.containerStructurallyValid);
    VOX_ASSERT_TRUE(!down.authenticModel);
    VOX_ASSERT_TRUE(!down.productionReady);
    VOX_ASSERT_EQ(p.estimatedScratchBytes(), 0ULL);
    VOX_ASSERT_EQ(p.reset(), OlModelError::NotInitialized);
    OlSttPipelineResult afterDown;
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), afterDown),
                  OlModelError::NotInitialized);

    // Clean re-initialization after shutdown succeeds.
    VOX_ASSERT_EQ(p.initializeFromContainerBytes(c.bytes.data(), c.bytes.size()),
                  OlModelError::None);
    OlSttPipelineResult reinitRun;
    VOX_ASSERT_EQ(p.recognizeUtterance(pcm.data(), pcm.size(), reinitRun), OlModelError::None);
    VOX_ASSERT_EQ(reinitRun.text, baseline.text);
    return true;
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        bool (*fn)();
    };

    const TestCase cases[] = {
        {"testPipelineInitializationAndStatus", testPipelineInitializationAndStatus},
        {"testInvalidConfigVocabAndNormalization", testInvalidConfigVocabAndNormalization},
        {"testInvalidPcmAndFrontendFailures", testInvalidPcmAndFrontendFailures},
        {"testGruFailureAndDecoderFailure", testGruFailureAndDecoderFailure},
        {"testCancellationShutdownUtf8AndDeterminism", testCancellationShutdownUtf8AndDeterminism},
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
    std::printf("\nOlSttPipelineTest summary: %d passed, %d skipped, %d total.\n",
                passed, skipped, total);
    return 0;
}
