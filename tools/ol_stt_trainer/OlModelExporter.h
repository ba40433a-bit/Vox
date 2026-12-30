#ifndef VOX_OL_TRAINER_MODEL_EXPORTER_H
#define VOX_OL_TRAINER_MODEL_EXPORTER_H

#include "OlDatasetManifest.h"
#include "OlModelFormat.h"
#include "OlSttTypes.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::trainer {

/**
 * In-memory canonical OlCtcRnnV1 FP32 weights.
 * Exact layout matches app/src/main/cpp/stt/OlGruCtcModel.h:
 *   - Gate order: [z, r, n] along row axis 0.
 *   - Row-major [outDim, inDim], separate bias_ih and bias_hh.
 *   - Reset applied after recurrent matmul.
 */
struct OlGruLayerParams {
    uint32_t inputDim = 0u;
    std::vector<float> weightIh;  // [3 * hiddenDim, inputDim]
    std::vector<float> weightHh;  // [3 * hiddenDim, hiddenDim]
    std::vector<float> biasIh;    // [3 * hiddenDim]
    std::vector<float> biasHh;    // [3 * hiddenDim]
};

struct OlGruCtcModelParams {
    uint32_t inputDim = vox::stt::kDefaultNumMelBins;  // 40
    uint32_t hiddenDim = 128u;
    uint32_t numLayers = 2u;
    uint32_t vocabSize = 0u;
    uint32_t blankTokenId = 0u;
    uint32_t maxSequenceFrames = 600u;
    uint32_t maxCaptureSamples = static_cast<uint32_t>(vox::stt::kMaxCaptureSamples);
    std::vector<OlGruLayerParams> layers;
    std::vector<float> ctcWeight;  // [vocabSize, hiddenDim]
    std::vector<float> ctcBias;    // [vocabSize]

    bool validateShapesAndFiniteness(std::string& outError) const;
};

struct OlExportMetadata {
    std::string modelName = "OL-Voice-CTC-GRU-v1";
    std::string modelVersion = "0.0.0-untrained";
    std::string ownerTag = "OL";
    std::string description = "Exported by OL-owned offline trainer.";
    std::vector<std::string> languageTags = {"ur", "ur-Latn", "en"};
    uint32_t defaultLanguageIndex = 0u;
    uint32_t decoderBeamWidth = 1u;
    uint64_t creationTimestampEpoch = 0u;
    std::string devNotesJson;
    /**
     * Strictly informational header bit. Must NEVER be set unless genuine human training
     * and speaker-separated evaluation are complete.
     */
    bool setTrainedValidatedInfoBit = false;
};

struct OlExportResult {
    bool ok = false;
    bool loaderRoundTripPassed = false;
    bool gruInitRoundTripPassed = false;
    std::string error;
    uint64_t totalFileSize = 0u;
    std::array<uint8_t, 32> headerSha256{};
    std::vector<uint8_t> fileBytes;
};

/**
 * Exports canonical OlCtcRnnV1 parameters into a structurally validated ".ol" v1 binary container
 * and immediately round-trips the output bytes through vox::stt::OlModelLoader::loadFromBytes
 * and vox::stt::OlGruCtcModel::initialize to prove 100% compatibility with the Android runtime.
 */
OlExportResult exportOlV1Model(
    const OlGruCtcModelParams& params,
    const BuiltVocabulary& vocab,
    const OlExportMetadata& meta
);

/** Writes bytes atomically to outputPath via a temp file + rename. */
bool writeFileAtomic(
    const std::string& outputPath,
    const std::vector<uint8_t>& bytes,
    std::string& outError
);

}  // namespace vox::trainer

#endif  // VOX_OL_TRAINER_MODEL_EXPORTER_H
