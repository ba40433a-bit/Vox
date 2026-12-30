#ifndef VOX_OL_TRAINER_WAV_READER_H
#define VOX_OL_TRAINER_WAV_READER_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vox::trainer {

struct WavAudioStats {
    uint32_t sampleRateHz = 0;
    uint16_t channels = 0;
    uint16_t bitsPerSample = 0;
    std::size_t sampleCount = 0;
    double durationSeconds = 0.0;
    double rms = 0.0;
    double peakAbs = 0.0;
    double dcOffset = 0.0;
    std::size_t clippedSamples = 0;
    double clippedRatio = 0.0;
    bool isLikelySilent = false;
    bool isLikelyClipped = false;
    bool hasExcessDcOffset = false;
    std::array<uint8_t, 32> pcmSha256{};
};

struct WavReadResult {
    bool ok = false;
    std::string error;
    std::vector<int16_t> samples;
    WavAudioStats stats{};
};

struct WavValidationOptions {
    uint32_t expectedSampleRateHz = 16000u;
    uint16_t expectedChannels = 1u;
    uint16_t expectedBitsPerSample = 16u;
    double minDurationSeconds = 0.20;
    double maxDurationSeconds = 6.00;
    double minRms = 0.0025;
    double maxClippedRatio = 0.05;
    double maxAbsDcOffset = 0.05;
    uint64_t maxFileBytes = 4ULL * 1024ULL * 1024ULL;
};

/**
 * Strict, zero-dependency RIFF/WAVE PCM16 mono 16 kHz reader and integrity validator.
 * Rejects compressed formats, wrong sample rates/channels/bit depths, truncated chunks,
 * oversized files, silence-only recordings, severe clipping, and high DC offset.
 */
WavReadResult readAndValidateWavPcm16(
    const std::string& filePath,
    const WavValidationOptions& options = WavValidationOptions{}
);

/** Formats a 32-byte digest as lowercase hex string (64 chars). */
std::string toHexLower(const std::array<uint8_t, 32>& digest);

}  // namespace vox::trainer

#endif  // VOX_OL_TRAINER_WAV_READER_H
