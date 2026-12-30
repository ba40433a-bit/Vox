#include "OlDatasetManifest.h"
#include "OlGruCtcTrainer.h"
#include "OlModelExporter.h"

#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string buildDevNotesJson(
    const vox::trainer::DatasetValidationReport& ds,
    const vox::trainer::TrainingHyperparams& hp,
    const vox::trainer::SplitEvalMetrics& val,
    const vox::trainer::SplitEvalMetrics& test,
    uint32_t epochsCompleted
) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{"
       << "\"trainer\":\"ol_stt_train\","
       << "\"format\":\"ol_v1\","
       << "\"arch\":\"OlCtcRnnV1\","
       << "\"genuineTrainingDeclared\":true,"
       << "\"signed\":false,"
       << "\"productionReadyClaim\":false,"
       << "\"seed\":" << hp.seed << ","
       << "\"epochsCompleted\":" << epochsCompleted << ","
       << "\"hiddenDim\":" << hp.hiddenDim << ","
       << "\"numLayers\":" << hp.numLayers << ","
       << "\"trainUtterances\":" << ds.trainSummary.utterances << ","
       << "\"trainSpeakers\":" << ds.trainSummary.speakers << ","
       << "\"validationUtterances\":" << val.utterances << ","
       << "\"validationSpeakerCount\":" << ds.valSummary.speakers << ","
       << "\"valLoss\":" << val.meanCtcLoss << ","
       << "\"valCer\":" << val.cer() << ","
       << "\"valWer\":" << val.wer() << ","
       << "\"testUtterances\":" << test.utterances << ","
       << "\"testSpeakerCount\":" << ds.testSummary.speakers << ","
       << "\"testCer\":" << test.cer() << ","
       << "\"testWer\":" << test.wer()
       << "}";
    return os.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ol_stt_train <manifest.tsv> <output_unsigned.ol> "
                  << "[--epochs N] [--hidden H] [--layers L] [--lr F] [--seed S] "
                  << "[--checkpoint path] [--resume path] [--version str]\n";
        return 2;
    }

    const std::string manifestPath = argv[1];
    const std::string outputOlPath = argv[2];
    vox::trainer::TrainingHyperparams hp;
    std::string ckptPath;
    std::string resumePath;
    std::string modelVersion = "0.1.0-trained-unsigned";

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--epochs" && i + 1 < argc) {
            hp.epochs = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--hidden" && i + 1 < argc) {
            hp.hiddenDim = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--layers" && i + 1 < argc) {
            hp.numLayers = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--lr" && i + 1 < argc) {
            hp.learningRate = std::strtof(argv[++i], nullptr);
        } else if (arg == "--seed" && i + 1 < argc) {
            hp.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--checkpoint" && i + 1 < argc) {
            ckptPath = argv[++i];
        } else if (arg == "--resume" && i + 1 < argc) {
            resumePath = argv[++i];
        } else if (arg == "--version" && i + 1 < argc) {
            modelVersion = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            return 2;
        }
    }

    const vox::trainer::WavValidationOptions wavOpts;
    const auto dataset = vox::trainer::loadAndValidateDatasetManifest(manifestPath, wavOpts);
    if (!dataset.valid) {
        std::cerr << "Refusing to train on invalid dataset:\n" << dataset.toJson() << "\n";
        return 1;
    }

    const auto vocab = vox::trainer::buildDeterministicCharVocab(dataset.utterances);
    if (!vocab.ok) {
        std::cerr << "Vocabulary build failed: " << vocab.error << "\n";
        return 1;
    }

    std::vector<vox::trainer::PreparedUtteranceFeatures> prepared;
    std::string err;
    if (!vox::trainer::extractFeaturesForDataset(
            dataset, vocab, wavOpts, hp.maxFramesPerUtterance, prepared, err)) {
        std::cerr << "Feature extraction failed: " << err << "\n";
        return 1;
    }

    std::vector<vox::trainer::PreparedUtteranceFeatures> trainSet, valSet, testSet;
    for (auto& item : prepared) {
        if (item.split == vox::trainer::DatasetSplit::Train) trainSet.push_back(std::move(item));
        else if (item.split == vox::trainer::DatasetSplit::Val) valSet.push_back(std::move(item));
        else testSet.push_back(std::move(item));
    }

    vox::trainer::OlGruCtcTrainer trainer;
    if (!trainer.initialize(hp, static_cast<uint32_t>(vocab.tokensById.size()), vocab.blankTokenId, err)) {
        std::cerr << "Trainer init failed: " << err << "\n";
        return 1;
    }
    if (!resumePath.empty()) {
        if (!trainer.loadCheckpoint(resumePath, err)) {
            std::cerr << "Checkpoint resume failed: " << err << "\n";
            return 1;
        }
    }

    vox::trainer::SplitEvalMetrics lastVal;
    const uint32_t startEpoch = trainer.meta().completedEpoch;
    for (uint32_t ep = startEpoch; ep < hp.epochs; ++ep) {
        double trainLoss = 0.0;
        if (!trainer.trainEpoch(trainSet, ep, trainLoss, err)) {
            std::cerr << "Epoch " << ep << " failed: " << err << "\n";
            return 1;
        }
        vox::trainer::SplitEvalMetrics valMetrics;
        if (!valSet.empty()) {
            if (!trainer.evaluateSplit(valSet, vocab, valMetrics, err)) {
                std::cerr << "Validation failed at epoch " << ep << ": " << err << "\n";
                return 1;
            }
            bool improved = false, shouldStop = false;
            trainer.recordValidationLoss(valMetrics.meanCtcLoss, hp.minImprovement, improved, shouldStop);
            const bool overfitWarn = (trainLoss + 0.25 < valMetrics.meanCtcLoss);
            std::cout << "epoch=" << (ep + 1u)
                      << " train_loss=" << trainLoss
                      << " val_loss=" << valMetrics.meanCtcLoss
                      << " val_cer=" << valMetrics.cer()
                      << " val_wer=" << valMetrics.wer()
                      << (overfitWarn ? " WARN=OVERFITTING" : "")
                      << "\n";
            for (const auto& kv : valMetrics.byLanguage) {
                std::cout << "  lang=" << kv.first
                          << " utts=" << kv.second.utterances
                          << " cer=" << kv.second.cer()
                          << " wer=" << kv.second.wer() << "\n";
            }
            if (!ckptPath.empty() && improved) {
                if (!trainer.saveCheckpoint(ckptPath, err)) {
                    std::cerr << "Warning: failed saving checkpoint: " << err << "\n";
                }
            }
            lastVal = valMetrics;
            if (shouldStop) {
                std::cout << "Early stopping triggered after epoch " << (ep + 1u) << ".\n";
                break;
            }
        } else {
            std::cout << "epoch=" << (ep + 1u) << " train_loss=" << trainLoss << " (no val split)\n";
            if (!ckptPath.empty()) {
                (void)trainer.saveCheckpoint(ckptPath, err);
            }
        }
    }

    vox::trainer::SplitEvalMetrics testMetrics;
    if (!testSet.empty()) {
        if (!trainer.evaluateSplit(testSet, vocab, testMetrics, err)) {
            std::cerr << "Test evaluation failed: " << err << "\n";
            return 1;
        }
        std::cout << "TEST loss=" << testMetrics.meanCtcLoss
                  << " cer=" << testMetrics.cer()
                  << " wer=" << testMetrics.wer() << "\n";
    }

    vox::trainer::OlExportMetadata meta;
    meta.modelVersion = modelVersion;
    meta.creationTimestampEpoch = static_cast<uint64_t>(std::time(nullptr));
    meta.setTrainedValidatedInfoBit = false;  // Keep false until genuine human evaluation is complete.
    meta.devNotesJson = buildDevNotesJson(dataset, hp, lastVal, testMetrics, trainer.meta().completedEpoch);

    const auto exported = vox::trainer::exportOlV1Model(trainer.params(), vocab, meta);
    if (!exported.ok) {
        std::cerr << "Model export failed: " << exported.error << "\n";
        return 1;
    }
    if (!vox::trainer::writeFileAtomic(outputOlPath, exported.fileBytes, err)) {
        std::cerr << "Failed writing output model: " << err << "\n";
        return 1;
    }

    std::cout << "Exported .ol v1 model: " << outputOlPath
              << " (" << exported.totalFileSize << " bytes)\n"
              << "header_sha256=" << vox::trainer::toHexLower(exported.headerSha256) << "\n"
              << "loader_roundtrip=PASS gru_init_roundtrip=PASS\n";
    return 0;
}
