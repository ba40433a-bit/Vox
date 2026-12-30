#ifndef VOX_OL_TRAINER_GRU_CTC_TRAINER_H
#define VOX_OL_TRAINER_GRU_CTC_TRAINER_H

#include "OlDatasetManifest.h"
#include "OlModelExporter.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vox::trainer {

struct TrainingHyperparams {
    uint32_t hiddenDim = 128u;
    uint32_t numLayers = 2u;
    uint32_t epochs = 30u;
    float learningRate = 1.0e-3f;
    float minLearningRate = 1.0e-4f;
    float adamBeta1 = 0.9f;
    float adamBeta2 = 0.999f;
    float adamEps = 1.0e-8f;
    float gradClipNorm = 5.0f;
    uint64_t seed = 42026ULL;
    uint32_t patienceEpochs = 6u;
    uint32_t maxFramesPerUtterance = 600u;
    float minImprovement = 1.0e-4f;
};

struct PreparedUtteranceFeatures {
    std::string uttId;
    std::string speakerId;
    DatasetSplit split = DatasetSplit::Train;
    std::string languageTag;
    std::string normalizedTranscript;
    std::vector<uint32_t> targetTokenIds;
    uint32_t frameCount = 0u;
    std::vector<float> features;  // row-major [frameCount, 40] from VoxAcousticFrontend
};

struct LanguageEvalMetrics {
    std::size_t utterances = 0u;
    double meanCtcLoss = 0.0;
    std::size_t charEdits = 0u;
    std::size_t charRefLen = 0u;
    std::size_t wordEdits = 0u;
    std::size_t wordRefLen = 0u;

    double cer() const noexcept {
        return (charRefLen > 0u) ? (static_cast<double>(charEdits) / static_cast<double>(charRefLen)) : 0.0;
    }
    double wer() const noexcept {
        return (wordRefLen > 0u) ? (static_cast<double>(wordEdits) / static_cast<double>(wordRefLen)) : 0.0;
    }
};

struct SplitEvalMetrics {
    std::size_t utterances = 0u;
    double meanCtcLoss = 0.0;
    std::size_t charEdits = 0u;
    std::size_t charRefLen = 0u;
    std::size_t wordEdits = 0u;
    std::size_t wordRefLen = 0u;
    std::map<std::string, LanguageEvalMetrics> byLanguage;

    double cer() const noexcept {
        return (charRefLen > 0u) ? (static_cast<double>(charEdits) / static_cast<double>(charRefLen)) : 0.0;
    }
    double wer() const noexcept {
        return (wordRefLen > 0u) ? (static_cast<double>(wordEdits) / static_cast<double>(wordRefLen)) : 0.0;
    }
};

struct EpochMetrics {
    uint32_t epoch = 0u;
    float learningRate = 0.0f;
    double trainLoss = 0.0;
    SplitEvalMetrics valMetrics;
    bool overfittingWarning = false;
};

struct TrainerCheckpointMeta {
    uint32_t completedEpoch = 0u;
    uint64_t seed = 0u;
    uint64_t optimizerStep = 0u;
    double bestValLoss = 1.0e30;
    uint32_t epochsWithoutImprovement = 0u;
};

/**
 * Extracts exact 40-dim log-Mel StreamingCMVN features via VoxAcousticFrontend
 * (resetting state per utterance identically to OlSttPipeline).
 */
bool extractFeaturesForDataset(
    const DatasetValidationReport& dataset,
    const BuiltVocabulary& vocab,
    const WavValidationOptions& wavOptions,
    uint32_t maxFramesPerUtterance,
    std::vector<PreparedUtteranceFeatures>& outPrepared,
    std::string& outError
);

/**
 * Genuine OL-owned C++17 trainer for OlCtcRnnV1:
 *  - Exact OlGruCtcModel forward equations ([z, r, n], reset-after-matmul, bias_ih & bias_hh).
 *  - Numerically stable log-space CTC forward-backward loss and dL/dLogits.
 *  - Exact BPTT through CTC projection and all stacked GRU layers.
 *  - Global L2 gradient clipping + Adam optimizer + cosine LR schedule.
 *  - Deterministic seeded initialization, reproducible binary checkpoints, overfitting/NaN guards.
 *  - Real CER, WER, and per-language metrics via OlCtcDecoder greedy decode.
 */
class OlGruCtcTrainer final {
public:
    bool initialize(
        const TrainingHyperparams& hyperparams,
        uint32_t vocabSize,
        uint32_t blankTokenId,
        std::string& outError
    );

    bool saveCheckpoint(const std::string& path, std::string& outError) const;
    bool loadCheckpoint(const std::string& path, std::string& outError);

    /** Runs one deterministic training epoch over trainSamples. */
    bool trainEpoch(
        const std::vector<PreparedUtteranceFeatures>& trainSamples,
        uint32_t epochIndex,
        double& outMeanLoss,
        std::string& outError
    );

    /** Evaluates loss, CER, WER, and per-language breakdown on a split. */
    bool evaluateSplit(
        const std::vector<PreparedUtteranceFeatures>& samples,
        const BuiltVocabulary& vocab,
        SplitEvalMetrics& outMetrics,
        std::string& outError
    ) const;

    const OlGruCtcModelParams& params() const noexcept { return params_; }
    const TrainerCheckpointMeta& meta() const noexcept { return meta_; }
    void recordValidationLoss(double valLoss, float minImprovement, bool& outImproved, bool& outShouldStop);

private:
    struct LayerAdamState {
        std::vector<float> mWih, vWih;
        std::vector<float> mWhh, vWhh;
        std::vector<float> mBih, vBih;
        std::vector<float> mBhh, vBhh;
    };

    struct LayerGrad {
        std::vector<float> dWih;
        std::vector<float> dWhh;
        std::vector<float> dBih;
        std::vector<float> dBhh;
    };

    struct ForwardCache {
        // Per layer, per frame [T][H] plus gx, gh, z, r, n for exact BPTT
        std::vector<std::vector<float>> layerInputs;   // [L][T * inDim]
        std::vector<std::vector<float>> layerHidden;   // [L][T * H]
        std::vector<std::vector<float>> layerGx;       // [L][T * 3H]
        std::vector<std::vector<float>> layerGh;       // [L][T * 3H]
        std::vector<std::vector<float>> layerZ;        // [L][T * H]
        std::vector<std::vector<float>> layerR;        // [L][T * H]
        std::vector<std::vector<float>> layerN;        // [L][T * H]
        std::vector<float> logits;                     // [T * V]
    };

    void forwardSequence(
        const float* features,
        std::size_t frameCount,
        ForwardCache& cache
    ) const;

    bool computeCtcLossAndGrad(
        const float* logits,
        std::size_t frameCount,
        const std::vector<uint32_t>& targets,
        double& outLoss,
        std::vector<float>* outDLogits
    ) const;

    void backwardSequence(
        const ForwardCache& cache,
        std::size_t frameCount,
        const std::vector<float>& dLogits,
        std::vector<LayerGrad>& layerGrads,
        std::vector<float>& dCtcW,
        std::vector<float>& dCtcB
    ) const;

    float currentLearningRate(uint32_t epochIndex) const noexcept;
    void applyAdamUpdate(
        std::vector<LayerGrad>& layerGrads,
        std::vector<float>& dCtcW,
        std::vector<float>& dCtcB,
        float lr
    );

    TrainingHyperparams hp_{};
    OlGruCtcModelParams params_{};
    TrainerCheckpointMeta meta_{};
    std::vector<LayerAdamState> layerAdam_;
    std::vector<float> mCtcW_, vCtcW_;
    std::vector<float> mCtcB_, vCtcB_;
};

}  // namespace vox::trainer

#endif  // VOX_OL_TRAINER_GRU_CTC_TRAINER_H
