#include "OlModelExporter.h"

#include "OlGruCtcModel.h"
#include "OlModelLoader.h"
#include "OlVocab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>

namespace vox::trainer {

namespace {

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

void appendF32Le(std::vector<uint8_t>& buf, float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    appendU32Le(buf, bits);
}

void appendBytes(std::vector<uint8_t>& buf, const void* ptr, std::size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    buf.insert(buf.end(), p, p + n);
}

void writeU32LeAt(std::vector<uint8_t>& buf, std::size_t offset, uint32_t v) {
    buf[offset + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[offset + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    buf[offset + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    buf[offset + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void writeU64LeAt(std::vector<uint8_t>& buf, std::size_t offset, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf[offset + static_cast<std::size_t>(i)] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

struct PendingSection {
    vox::stt::format::OlSectionType type;
    uint32_t flags = vox::stt::format::kOlSectionFlagRequired;
    std::vector<uint8_t> payload;
    uint64_t offset = 0u;
    uint32_t crc32c = 0u;
};

struct TensorEntry {
    std::string name;
    uint32_t rank = 1u;
    std::array<uint32_t, 4> dims{};
    uint64_t dataOffset = 0u;
    uint64_t dataByteSize = 0u;
};

bool allFinite(const std::vector<float>& vec) noexcept {
    for (float v : vec) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool OlGruCtcModelParams::validateShapesAndFiniteness(std::string& outError) const {
    if (inputDim != vox::stt::kDefaultNumMelBins) {
        outError = "inputDim must equal 40 (VoxAcousticFrontend log-Mel).";
        return false;
    }
    if (hiddenDim == 0u || hiddenDim > vox::stt::kMaxGruHiddenDim) {
        outError = "hiddenDim out of range [1, 512].";
        return false;
    }
    if (numLayers == 0u || numLayers > vox::stt::kMaxGruNumLayers) {
        outError = "numLayers out of range [1, 4].";
        return false;
    }
    if (vocabSize == 0u || vocabSize > vox::stt::kMaxGruVocabSize) {
        outError = "vocabSize out of range [1, 4096].";
        return false;
    }
    if (blankTokenId >= vocabSize) {
        outError = "blankTokenId must be < vocabSize.";
        return false;
    }
    if (maxSequenceFrames == 0u || maxSequenceFrames > vox::stt::kMaxSequenceFrames) {
        outError = "maxSequenceFrames out of range [1, 1000].";
        return false;
    }
    if (maxCaptureSamples == 0u || maxCaptureSamples > vox::stt::kMaxCaptureSamples) {
        outError = "maxCaptureSamples out of range [1, 96000].";
        return false;
    }
    if (layers.size() != numLayers) {
        outError = "layers vector size mismatch with numLayers.";
        return false;
    }

    const std::size_t g3 = static_cast<std::size_t>(3u) * hiddenDim;
    for (uint32_t l = 0u; l < numLayers; ++l) {
        const auto& layer = layers[l];
        const uint32_t expectedIn = (l == 0u) ? inputDim : hiddenDim;
        if (layer.inputDim != expectedIn) {
            outError = "Layer inputDim mismatch at layer " + std::to_string(l);
            return false;
        }
        if (layer.weightIh.size() != g3 * expectedIn ||
            layer.weightHh.size() != g3 * hiddenDim ||
            layer.biasIh.size() != g3 ||
            layer.biasHh.size() != g3) {
            outError = "Layer tensor shape mismatch at layer " + std::to_string(l);
            return false;
        }
        if (!allFinite(layer.weightIh) || !allFinite(layer.weightHh) ||
            !allFinite(layer.biasIh) || !allFinite(layer.biasHh)) {
            outError = "Non-finite FP32 value detected in GRU layer " + std::to_string(l);
            return false;
        }
    }

    if (ctcWeight.size() != static_cast<std::size_t>(vocabSize) * hiddenDim ||
        ctcBias.size() != static_cast<std::size_t>(vocabSize)) {
        outError = "CTC projection tensor shape mismatch.";
        return false;
    }
    if (!allFinite(ctcWeight) || !allFinite(ctcBias)) {
        outError = "Non-finite FP32 value detected in CTC projection.";
        return false;
    }
    return true;
}

OlExportResult exportOlV1Model(
    const OlGruCtcModelParams& params,
    const BuiltVocabulary& vocab,
    const OlExportMetadata& meta
) {
    using namespace vox::stt;
    using namespace vox::stt::format;

    OlExportResult res;
    if (!params.validateShapesAndFiniteness(res.error)) {
        return res;
    }
    if (!vocab.ok || vocab.tokensById.size() != params.vocabSize ||
        vocab.blankTokenId != params.blankTokenId) {
        res.error = "Vocabulary is invalid or does not match model vocabSize/blankTokenId.";
        return res;
    }
    if (meta.modelName.empty() || meta.modelName.size() > kMaxModelNameBytes ||
        meta.modelVersion.empty() || meta.modelVersion.size() > kMaxModelVersionBytes ||
        meta.ownerTag.empty() || meta.ownerTag.size() > kMaxOwnerTagBytes ||
        meta.description.size() > kMaxModelDescriptionBytes) {
        res.error = "Metadata string length out of .ol v1 bounds.";
        return res;
    }
    if (meta.languageTags.empty() || meta.languageTags.size() > kMaxLanguageCount ||
        meta.defaultLanguageIndex >= meta.languageTags.size()) {
        res.error = "Invalid language tags or defaultLanguageIndex.";
        return res;
    }

    std::vector<PendingSection> sections;

    // 1. METADATA (0x0001)
    {
        PendingSection sec{OlSectionType::Metadata, kOlSectionFlagRequired, {}, 0u, 0u};
        appendU32Le(sec.payload, kOlMetadataPayloadVersionV1);
        appendU32Le(sec.payload, 0u);
        appendU32Le(sec.payload, static_cast<uint32_t>(meta.modelName.size()));
        appendU32Le(sec.payload, static_cast<uint32_t>(meta.modelVersion.size()));
        appendU32Le(sec.payload, static_cast<uint32_t>(meta.ownerTag.size()));
        appendU32Le(sec.payload, static_cast<uint32_t>(meta.description.size()));
        appendBytes(sec.payload, meta.modelName.data(), meta.modelName.size());
        appendBytes(sec.payload, meta.modelVersion.data(), meta.modelVersion.size());
        appendBytes(sec.payload, meta.ownerTag.data(), meta.ownerTag.size());
        appendBytes(sec.payload, meta.description.data(), meta.description.size());
        sections.push_back(std::move(sec));
    }

    // 2. FRONTEND_CONFIG (0x0002) — fixed 40 bytes matching VoxAcousticFrontend defaults
    {
        PendingSection sec{OlSectionType::FrontendConfig, kOlSectionFlagRequired, {}, 0u, 0u};
        appendU32Le(sec.payload, kOlFrontendConfigPayloadVersionV1);
        appendU32Le(sec.payload, static_cast<uint32_t>(kExpectedSampleRateHz));  // 16000
        appendU32Le(sec.payload, static_cast<uint32_t>(kExpectedChannels));      // 1
        appendU32Le(sec.payload, kDefaultFrontendFrameSamples);                  // 400
        appendU32Le(sec.payload, kDefaultFrontendHopSamples);                    // 160
        appendU32Le(sec.payload, kDefaultFrontendFftSize);                       // 512
        appendU32Le(sec.payload, kDefaultNumMelBins);                            // 40
        appendU32Le(sec.payload, kGruExpectedNormalizationMode);                 // 2 (StreamingCmvn)
        appendU32Le(sec.payload, params.maxCaptureSamples);
        appendU32Le(sec.payload, 0u);
        sections.push_back(std::move(sec));
    }

    // 3. MODEL_CONFIG (0x0003) — fixed 40 bytes
    {
        PendingSection sec{OlSectionType::ModelConfig, kOlSectionFlagRequired, {}, 0u, 0u};
        appendU32Le(sec.payload, kOlModelConfigPayloadVersionV1);
        appendU32Le(sec.payload, static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1));
        appendU32Le(sec.payload, static_cast<uint32_t>(OlWeightType::Float32));
        appendU32Le(sec.payload, params.inputDim);
        appendU32Le(sec.payload, params.hiddenDim);
        appendU32Le(sec.payload, params.numLayers);
        appendU32Le(sec.payload, params.vocabSize);
        appendU32Le(sec.payload, params.blankTokenId);
        appendU32Le(sec.payload, params.maxSequenceFrames);
        appendU32Le(sec.payload, 0u);
        sections.push_back(std::move(sec));
    }

    // 4. VOCABULARY (0x0004)
    {
        PendingSection sec{OlSectionType::Vocabulary, kOlSectionFlagRequired, {}, 0u, 0u};
        appendU32Le(sec.payload, kOlVocabPayloadVersionV1);
        appendU32Le(sec.payload, kOlVocabFlagUniqueTokens);
        appendU32Le(sec.payload, static_cast<uint32_t>(vocab.tokensById.size()));
        appendU32Le(sec.payload, vocab.blankTokenId);
        appendU32Le(sec.payload, 0u);
        appendU32Le(sec.payload, 0u);
        for (uint32_t id = 0u; id < static_cast<uint32_t>(vocab.tokensById.size()); ++id) {
            const std::string& tok = vocab.tokensById[id];
            appendU32Le(sec.payload, id);
            appendU16Le(sec.payload, static_cast<uint16_t>(tok.size()));
            appendU16Le(sec.payload, 0u);
            appendBytes(sec.payload, tok.data(), tok.size());
        }
        sections.push_back(std::move(sec));
    }

    // 5. LANGUAGE_CONFIG (0x0005)
    {
        PendingSection sec{OlSectionType::LanguageConfig, kOlSectionFlagRequired, {}, 0u, 0u};
        appendU32Le(sec.payload, kOlLanguageConfigPayloadVersionV1);
        appendU32Le(sec.payload, static_cast<uint32_t>(meta.languageTags.size()));
        appendU32Le(sec.payload, meta.defaultLanguageIndex);
        appendU32Le(sec.payload, 0u);
        for (const auto& tag : meta.languageTags) {
            appendU16Le(sec.payload, static_cast<uint16_t>(tag.size()));
            appendU16Le(sec.payload, 0u);
            appendBytes(sec.payload, tag.data(), tag.size());
        }
        sections.push_back(std::move(sec));
    }

    // 6. DECODER_CONFIG (0x0006) — optional fixed 16 bytes
    {
        PendingSection sec{OlSectionType::DecoderConfig, 0u, {}, 0u, 0u};
        appendU32Le(sec.payload, kOlDecoderConfigPayloadVersionV1);
        appendU32Le(sec.payload, 1u);  // greedy CTC
        appendU32Le(sec.payload, std::clamp<uint32_t>(meta.decoderBeamWidth, 1u, kMaxDecoderBeamWidth));
        appendU32Le(sec.payload, 0u);
        sections.push_back(std::move(sec));
    }

    // 7. WEIGHTS_INDEX (0x0007) & 8. WEIGHTS_DATA (0x0008)
    {
        std::vector<TensorEntry> entries;
        std::vector<uint8_t> weightsData;

        auto appendTensor1D = [&](const std::string& name, const std::vector<float>& vals) {
            TensorEntry e;
            e.name = name;
            e.rank = 1u;
            e.dims = {static_cast<uint32_t>(vals.size()), 0u, 0u, 0u};
            e.dataOffset = static_cast<uint64_t>(weightsData.size());
            e.dataByteSize = static_cast<uint64_t>(vals.size()) * 4ULL;
            for (float f : vals) {
                appendF32Le(weightsData, f);
            }
            entries.push_back(std::move(e));
        };

        auto appendTensor2D = [&](const std::string& name, uint32_t rows, uint32_t cols,
                                  const std::vector<float>& vals) {
            TensorEntry e;
            e.name = name;
            e.rank = 2u;
            e.dims = {rows, cols, 0u, 0u};
            e.dataOffset = static_cast<uint64_t>(weightsData.size());
            e.dataByteSize = static_cast<uint64_t>(vals.size()) * 4ULL;
            for (float f : vals) {
                appendF32Le(weightsData, f);
            }
            entries.push_back(std::move(e));
        };

        const uint32_t g3 = 3u * params.hiddenDim;
        for (uint32_t l = 0u; l < params.numLayers; ++l) {
            const auto& layer = params.layers[l];
            appendTensor2D(OlGruCtcModel::layerWeightIhName(l), g3, layer.inputDim, layer.weightIh);
            appendTensor2D(OlGruCtcModel::layerWeightHhName(l), g3, params.hiddenDim, layer.weightHh);
            appendTensor1D(OlGruCtcModel::layerBiasIhName(l), layer.biasIh);
            appendTensor1D(OlGruCtcModel::layerBiasHhName(l), layer.biasHh);
        }
        appendTensor2D(OlGruCtcModel::outputWeightName(), params.vocabSize, params.hiddenDim, params.ctcWeight);
        appendTensor1D(OlGruCtcModel::outputBiasName(), params.ctcBias);

        PendingSection idxSec{OlSectionType::WeightsIndex, kOlSectionFlagRequired, {}, 0u, 0u};
        appendU32Le(idxSec.payload, kOlWeightsIndexPayloadVersionV1);
        appendU32Le(idxSec.payload, static_cast<uint32_t>(entries.size()));
        appendU32Le(idxSec.payload, 0u);
        appendU32Le(idxSec.payload, 0u);
        for (const auto& e : entries) {
            appendU32Le(idxSec.payload, static_cast<uint32_t>(e.name.size()));
            appendU32Le(idxSec.payload, static_cast<uint32_t>(OlWeightType::Float32));
            appendU32Le(idxSec.payload, e.rank);
            appendU32Le(idxSec.payload, 0u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                appendU32Le(idxSec.payload, e.dims[d]);
            }
            appendU64Le(idxSec.payload, e.dataOffset);
            appendU64Le(idxSec.payload, e.dataByteSize);
            appendBytes(idxSec.payload, e.name.data(), e.name.size());
        }
        sections.push_back(std::move(idxSec));

        PendingSection dataSec{OlSectionType::WeightsData, kOlSectionFlagRequired, std::move(weightsData), 0u, 0u};
        sections.push_back(std::move(dataSec));
    }

    // 9. Optional DEV_NOTES_JSON (0x000A)
    if (!meta.devNotesJson.empty()) {
        if (meta.devNotesJson.size() > kMaxDevNotesBytes) {
            res.error = "DEV_NOTES_JSON exceeds kMaxDevNotesBytes.";
            return res;
        }
        PendingSection sec{OlSectionType::DevNotesJson, 0u, {}, 0u, 0u};
        appendBytes(sec.payload, meta.devNotesJson.data(), meta.devNotesJson.size());
        sections.push_back(std::move(sec));
    }

    // Layout section offsets with strict 64-byte alignment.
    uint64_t cursor = kOlSectionTableOffset + static_cast<uint64_t>(sections.size()) * kOlSectionEntrySize;
    for (auto& sec : sections) {
        if (!checkedAlignUpU64(cursor, kOlSectionAlignment, sec.offset)) {
            res.error = "Integer overflow aligning section offset.";
            return res;
        }
        sec.crc32c = integrity::computeCrc32c(sec.payload.data(), sec.payload.size());
        if (!checkedAddU64(sec.offset, static_cast<uint64_t>(sec.payload.size()), cursor)) {
            res.error = "Integer overflow computing total file size.";
            return res;
        }
    }

    const uint64_t totalFileSize = cursor;
    if (totalFileSize > kMaxModelFileSizeBytes) {
        res.error = "Exported .ol file exceeds kMaxModelFileSizeBytes.";
        return res;
    }

    std::vector<uint8_t> out(static_cast<std::size_t>(totalFileSize), 0u);
    // Fixed header [0x00..0x7F]
    std::memcpy(out.data() + kHdrOffMagic, kOlMagic.data(), kOlMagic.size());
    writeU32LeAt(out, kHdrOffVersion, kOlFormatVersionV1);
    writeU32LeAt(out, kHdrOffHeaderSize, static_cast<uint32_t>(kOlFixedHeaderSize));
    writeU32LeAt(out, kHdrOffArchId, static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1));
    const uint32_t modelFlags = meta.setTrainedValidatedInfoBit ? kOlModelFlagTrainedValidated : 0u;
    writeU32LeAt(out, kHdrOffModelFlags, modelFlags);
    writeU64LeAt(out, kHdrOffTotalFileSize, totalFileSize);
    writeU32LeAt(out, kHdrOffSectionCount, static_cast<uint32_t>(sections.size()));
    writeU32LeAt(out, kHdrOffSectionEntrySize, static_cast<uint32_t>(kOlSectionEntrySize));
    writeU64LeAt(out, kHdrOffSectionTableOffset, kOlSectionTableOffset);
    writeU64LeAt(out, kHdrOffTimestamp, meta.creationTimestampEpoch);
    // [0x58..0x7F] already zeroed.

    // Section table & payloads
    for (std::size_t i = 0u; i < sections.size(); ++i) {
        const auto& sec = sections[i];
        const std::size_t entryOff = static_cast<std::size_t>(kOlSectionTableOffset) +
                                     i * static_cast<std::size_t>(kOlSectionEntrySize);
        writeU32LeAt(out, entryOff + kSecOffType, static_cast<uint32_t>(sec.type));
        writeU32LeAt(out, entryOff + kSecOffFlags, sec.flags);
        writeU64LeAt(out, entryOff + kSecOffOffset, sec.offset);
        writeU64LeAt(out, entryOff + kSecOffSize, static_cast<uint64_t>(sec.payload.size()));
        writeU32LeAt(out, entryOff + kSecOffCrc32c, sec.crc32c);
        writeU32LeAt(out, entryOff + kSecOffReserved, 0u);
        if (!sec.payload.empty()) {
            std::memcpy(out.data() + static_cast<std::size_t>(sec.offset),
                        sec.payload.data(), sec.payload.size());
        }
    }

    // Header SHA-256 over [0x50, totalFileSize)
    const auto sha = integrity::computeSha256(
        out.data() + kOlHashStartOffset,
        out.size() - static_cast<std::size_t>(kOlHashStartOffset)
    );
    std::memcpy(out.data() + kHdrOffSha256, sha.data(), sha.size());

    // Round-trip verify with real OlModelLoader + OlGruCtcModel!
    const OlModelLoadResult loadRes = OlModelLoader::loadFromBytes(out.data(), out.size());
    if (!loadRes.structurallyValid || !loadRes.integrityChecksPassed || !loadRes.hasWeights) {
        res.error = "Round-trip OlModelLoader validation failed: " + loadRes.errorMessage;
        return res;
    }
    res.loaderRoundTripPassed = true;

    OlGruCtcModel model;
    const OlModelError gruErr = model.initialize(
        loadRes,
        out.data() + static_cast<std::size_t>(loadRes.weightsDataOffset),
        static_cast<std::size_t>(loadRes.weightsDataByteSize)
    );
    if (gruErr != OlModelError::None) {
        res.error = "Round-trip OlGruCtcModel::initialize failed: " + model.lastErrorMessage();
        return res;
    }
    res.gruInitRoundTripPassed = true;

    res.ok = true;
    res.totalFileSize = totalFileSize;
    res.headerSha256 = sha;
    res.fileBytes = std::move(out);
    return res;
}

bool writeFileAtomic(
    const std::string& outputPath,
    const std::vector<uint8_t>& bytes,
    std::string& outError
) {
    if (outputPath.empty()) {
        outError = "Output path is empty.";
        return false;
    }
    const std::string tmpPath = outputPath + ".tmp";
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        outError = "Failed creating temp file: " + tmpPath;
        return false;
    }
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    out.flush();
    if (!out.good()) {
        out.close();
        std::remove(tmpPath.c_str());
        outError = "Failed writing temp file: " + tmpPath;
        return false;
    }
    out.close();
    if (std::rename(tmpPath.c_str(), outputPath.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        outError = "Failed atomically moving temp file to: " + outputPath;
        return false;
    }
    return true;
}

}  // namespace vox::trainer
