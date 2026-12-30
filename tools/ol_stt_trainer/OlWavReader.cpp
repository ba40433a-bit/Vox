#include "OlWavReader.h"

#include "OlModelLoader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace vox::trainer {

namespace {

uint16_t readU16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) |
        static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u)
    );
}

uint32_t readU32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

int16_t readI16(const uint8_t* p) noexcept {
    const uint16_t raw = readU16(p);
    int16_t out = 0;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
}

}  // namespace

std::string toHexLower(const std::array<uint8_t, 32>& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : digest) {
        out.push_back(kHex[(b >> 4u) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

WavReadResult readAndValidateWavPcm16(
    const std::string& filePath,
    const WavValidationOptions& options
) {
    WavReadResult result;
    if (filePath.empty()) {
        result.error = "WAV path is empty.";
        return result;
    }

    std::ifstream in(filePath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        result.error = "Failed to open WAV file: " + filePath;
        return result;
    }

    const std::streamoff fileSizeOff = in.tellg();
    if (fileSizeOff < 44) {
        result.error = "WAV file too small (< 44 bytes): " + filePath;
        return result;
    }
    const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
    if (fileSize > options.maxFileBytes) {
        result.error = "WAV file exceeds maxFileBytes limit: " + filePath;
        return result;
    }

    std::vector<uint8_t> bytes(static_cast<std::size_t>(fileSize));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), fileSizeOff)) {
        result.error = "Failed reading WAV bytes: " + filePath;
        return result;
    }

    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        result.error = "Invalid RIFF/WAVE header: " + filePath;
        return result;
    }

    const uint32_t riffSize = readU32(bytes.data() + 4);
    if (static_cast<uint64_t>(riffSize) + 8ULL > fileSize) {
        result.error = "RIFF chunk size exceeds file length: " + filePath;
        return result;
    }

    bool hasFmt = false;
    bool hasData = false;
    uint16_t audioFormat = 0;
    uint16_t channels = 0;
    uint32_t sampleRate = 0;
    uint32_t byteRate = 0;
    uint16_t blockAlign = 0;
    uint16_t bitsPerSample = 0;
    std::size_t dataOffset = 0;
    std::size_t dataSize = 0;

    std::size_t offset = 12;
    const std::size_t riffEnd = static_cast<std::size_t>(riffSize) + 8u;
    while (offset + 8u <= riffEnd && offset + 8u <= bytes.size()) {
        const uint8_t* chunkId = bytes.data() + offset;
        const uint32_t chunkSize = readU32(bytes.data() + offset + 4u);
        const std::size_t payloadOffset = offset + 8u;
        if (chunkSize > bytes.size() - payloadOffset) {
            result.error = "Truncated WAV chunk: " + filePath;
            return result;
        }

        if (std::memcmp(chunkId, "fmt ", 4) == 0) {
            if (chunkSize < 16u) {
                result.error = "Invalid fmt chunk size: " + filePath;
                return result;
            }
            audioFormat = readU16(bytes.data() + payloadOffset + 0u);
            channels = readU16(bytes.data() + payloadOffset + 2u);
            sampleRate = readU32(bytes.data() + payloadOffset + 4u);
            byteRate = readU32(bytes.data() + payloadOffset + 8u);
            blockAlign = readU16(bytes.data() + payloadOffset + 12u);
            bitsPerSample = readU16(bytes.data() + payloadOffset + 14u);
            hasFmt = true;
        } else if (std::memcmp(chunkId, "data", 4) == 0) {
            if (hasData) {
                result.error = "Duplicate WAV data chunk rejected: " + filePath;
                return result;
            }
            dataOffset = payloadOffset;
            dataSize = chunkSize;
            hasData = true;
        }

        const std::size_t paddedSize = static_cast<std::size_t>(chunkSize) + (chunkSize & 1u);
        if (paddedSize > bytes.size() - payloadOffset) {
            break;
        }
        offset = payloadOffset + paddedSize;
    }

    if (!hasFmt || !hasData) {
        result.error = "WAV missing fmt or data chunk: " + filePath;
        return result;
    }
    if (audioFormat != 1u) {
        result.error = "Only uncompressed PCM (format=1) WAV is supported: " + filePath;
        return result;
    }
    if (sampleRate != options.expectedSampleRateHz ||
        channels != options.expectedChannels ||
        bitsPerSample != options.expectedBitsPerSample) {
        result.error = "WAV format mismatch (expected 16 kHz mono PCM16): " + filePath;
        return result;
    }
    const uint16_t expectedBlockAlign = static_cast<uint16_t>((channels * bitsPerSample) / 8u);
    if (blockAlign != expectedBlockAlign || byteRate != sampleRate * expectedBlockAlign) {
        result.error = "WAV blockAlign/byteRate mismatch: " + filePath;
        return result;
    }
    if (dataSize == 0u || (dataSize % 2u) != 0u) {
        result.error = "WAV data chunk empty or unaligned: " + filePath;
        return result;
    }

    const std::size_t sampleCount = dataSize / 2u;
    const double durationSec = static_cast<double>(sampleCount) / static_cast<double>(sampleRate);
    if (durationSec < options.minDurationSeconds || durationSec > options.maxDurationSeconds) {
        result.error = "WAV duration out of bounds (" + std::to_string(durationSec) + " s): " + filePath;
        return result;
    }

    result.samples.resize(sampleCount);
    double sum = 0.0;
    double sumSq = 0.0;
    double peak = 0.0;
    std::size_t clipped = 0u;
    constexpr double kScale = 1.0 / 32768.0;

    for (std::size_t i = 0; i < sampleCount; ++i) {
        const int16_t s = readI16(bytes.data() + dataOffset + (i * 2u));
        result.samples[i] = s;
        const double v = static_cast<double>(s) * kScale;
        sum += v;
        sumSq += v * v;
        const double av = std::fabs(v);
        if (av > peak) {
            peak = av;
        }
        if (s >= 32760 || s <= -32760) {
            ++clipped;
        }
    }

    const double mean = sum / static_cast<double>(sampleCount);
    const double rms = std::sqrt(sumSq / static_cast<double>(sampleCount));
    const double clipRatio = static_cast<double>(clipped) / static_cast<double>(sampleCount);

    WavAudioStats stats;
    stats.sampleRateHz = sampleRate;
    stats.channels = channels;
    stats.bitsPerSample = bitsPerSample;
    stats.sampleCount = sampleCount;
    stats.durationSeconds = durationSec;
    stats.rms = rms;
    stats.peakAbs = peak;
    stats.dcOffset = mean;
    stats.clippedSamples = clipped;
    stats.clippedRatio = clipRatio;
    stats.isLikelySilent = (rms < options.minRms);
    stats.isLikelyClipped = (clipRatio > options.maxClippedRatio);
    stats.hasExcessDcOffset = (std::fabs(mean) > options.maxAbsDcOffset);
    stats.pcmSha256 = vox::stt::integrity::computeSha256(bytes.data() + dataOffset, dataSize);

    if (stats.isLikelySilent) {
        result.error = "WAV rejected (silent or below RMS floor): " + filePath;
        result.stats = stats;
        result.samples.clear();
        return result;
    }
    if (stats.isLikelyClipped) {
        result.error = "WAV rejected (excessive clipping): " + filePath;
        result.stats = stats;
        result.samples.clear();
        return result;
    }
    if (stats.hasExcessDcOffset) {
        result.error = "WAV rejected (excessive DC offset): " + filePath;
        result.stats = stats;
        result.samples.clear();
        return result;
    }

    result.stats = stats;
    result.ok = true;
    return result;
}

}  // namespace vox::trainer
