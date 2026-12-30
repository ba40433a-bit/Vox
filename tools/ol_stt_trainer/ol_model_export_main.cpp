#include "OlGruCtcModel.h"
#include "OlModelExporter.h"
#include "OlModelLoader.h"
#include "OlWavReader.h"

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ol_model_export --verify <model.ol>\n";
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "--verify" && argc >= 3) {
        const std::string modelPath = argv[2];
        std::ifstream in(modelPath, std::ios::binary | std::ios::ate);
        if (!in.is_open()) {
            std::cerr << "Cannot open model file: " << modelPath << "\n";
            return 1;
        }
        const std::streamoff size = in.tellg();
        if (size <= 0) {
            std::cerr << "Model file is empty: " << modelPath << "\n";
            return 1;
        }
        std::vector<uint8_t> bytes(static_cast<std::size_t>(size));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
            std::cerr << "Failed reading model file.\n";
            return 1;
        }

        const auto loadRes = vox::stt::OlModelLoader::loadFromBytes(bytes.data(), bytes.size());
        if (!loadRes.structurallyValid || !loadRes.integrityChecksPassed) {
            std::cerr << "CONTAINER_INVALID: " << loadRes.errorMessage << "\n";
            return 1;
        }

        std::cout << "structurallyValid=true\n"
                  << "integrityChecksPassed=true\n"
                  << "hasWeights=" << (loadRes.hasWeights ? "true" : "false") << "\n"
                  << "hasIntegritySigSection=" << (loadRes.hasIntegritySigSection ? "true" : "false") << "\n"
                  << "flagTrainedValidatedPresent=" << (loadRes.flagTrainedValidatedPresent ? "true" : "false") << "\n"
                  << "productionReady=false\n"
                  << "modelName=" << loadRes.metadata.modelName << "\n"
                  << "modelVersion=" << loadRes.metadata.modelVersion << "\n"
                  << "hiddenDim=" << loadRes.modelConfig.hiddenDim << "\n"
                  << "numLayers=" << loadRes.modelConfig.numLayers << "\n"
                  << "vocabSize=" << loadRes.modelConfig.vocabSize << "\n"
                  << "header_sha256=" << vox::trainer::toHexLower(loadRes.sha256Digest) << "\n";

        if (loadRes.hasWeights) {
            vox::stt::OlGruCtcModel model;
            const auto gruErr = model.initialize(
                loadRes,
                bytes.data() + static_cast<std::size_t>(loadRes.weightsDataOffset),
                static_cast<std::size_t>(loadRes.weightsDataByteSize)
            );
            if (gruErr != vox::stt::OlModelError::None) {
                std::cerr << "GRU_INIT_FAILED: " << model.lastErrorMessage() << "\n";
                return 1;
            }
            std::cout << "gru_init=PASS\n";
        }
        return 0;
    }

    std::cerr << "Unknown command or missing argument.\n";
    return 2;
}
