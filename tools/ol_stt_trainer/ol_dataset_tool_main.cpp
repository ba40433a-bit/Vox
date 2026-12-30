#include "OlDatasetManifest.h"

#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ol_dataset_tool <manifest.tsv> [--report-json out.json] [--vocab-out out.tsv]\n";
        return 2;
    }

    const std::string manifestPath = argv[1];
    std::string reportPath;
    std::string vocabOutPath;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--report-json" && i + 1 < argc) {
            reportPath = argv[++i];
        } else if (arg == "--vocab-out" && i + 1 < argc) {
            vocabOutPath = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            return 2;
        }
    }

    const auto report = vox::trainer::loadAndValidateDatasetManifest(manifestPath);
    const std::string json = report.toJson();

    if (!reportPath.empty()) {
        std::ofstream out(reportPath, std::ios::trunc);
        if (!out.is_open()) {
            std::cerr << "Failed writing report JSON: " << reportPath << "\n";
            return 1;
        }
        out << json << "\n";
    } else {
        std::cout << json << "\n";
    }

    if (!report.valid) {
        std::cerr << "Dataset validation FAILED (see report for issues).\n";
        return 1;
    }

    if (!vocabOutPath.empty()) {
        const auto vocab = vox::trainer::buildDeterministicCharVocab(report.utterances);
        if (!vocab.ok) {
            std::cerr << "Vocab build FAILED: " << vocab.error << "\n";
            return 1;
        }
        std::ofstream vout(vocabOutPath, std::ios::trunc);
        if (!vout.is_open()) {
            std::cerr << "Failed writing vocab TSV: " << vocabOutPath << "\n";
            return 1;
        }
        for (std::size_t id = 0u; id < vocab.tokensById.size(); ++id) {
            vout << id << "\t" << vocab.tokensById[id] << "\n";
        }
        if (vocab.oovCodepointsInEval > 0u) {
            std::cerr << "WARNING: eval splits contain " << vocab.oovCodepointsInEval
                      << " OOV codepoints absent from train split.\n";
        }
    }

    return 0;
}
