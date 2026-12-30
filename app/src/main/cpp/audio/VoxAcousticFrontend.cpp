#include "VoxAcousticFrontend.h"
#include "VoxNativeLogger.h"
#include "VoxNoiseReducer.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vox::audio {

namespace {

constexpr float kPiF = 3.14159265358979323846f;
constexpr float kPcm16Scale = 1.0f / 32768.0f;
constexpr std::size_t kMinFftSize = 128;
constexpr std::size_t kMaxFftSize = 2048;
constexpr std::size_t kMinMelBins = 8;
constexpr std::size_t kMaxMelBins = 128;
constexpr std::size_t kMaxCmvnWindowFrames = 1000;

bool isPowerOfTwo(std::size_t value) noexcept {
    return value >= 2 && (value & (value - 1)) == 0;
}

double hzToMelHtk(double hz) noexcept {
    return 2595.0 * std::log10(1.0 + (hz / 700.0));
}

double melToHzHtk(double mel) noexcept {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

}  // namespace

float VoxAcousticConfig::effectiveHighFreqHz() const noexcept {
    const float nyquist = static_cast<float>(sampleRateHz) * 0.5f;
    return (highFreqHz <= 0.0f) ? nyquist : highFreqHz;
}

bool VoxAcousticConfig::isValid() const noexcept {
    const bool validRate =
        sampleRateHz == 8000 ||
        sampleRateHz == 16000 ||
        sampleRateHz == 32000 ||
        sampleRateHz == 48000;
    if (!validRate || channels != 1) {
        return false;
    }
    if (frameSamples < kMinFrameSamples || frameSamples > kMaxFrameSamples) {
        return false;
    }
    if (hopSamples == 0 || hopSamples > frameSamples) {
        return false;
    }
    if (!isPowerOfTwo(fftSize) || fftSize < kMinFftSize || fftSize > kMaxFftSize ||
        fftSize < frameSamples) {
        return false;
    }
    if (numMelBins < kMinMelBins || numMelBins > kMaxMelBins) {
        return false;
    }
    if (!std::isfinite(lowFreqHz) || !std::isfinite(highFreqHz) || lowFreqHz < 0.0f) {
        return false;
    }
    const float nyquist = static_cast<float>(sampleRateHz) * 0.5f;
    const float resolvedHigh = effectiveHighFreqHz();
    if (!std::isfinite(resolvedHigh) || resolvedHigh > nyquist + 1.0e-3f ||
        resolvedHigh <= lowFreqHz + 1.0f) {
        return false;
    }
    if (!std::isfinite(preEmphasis) || preEmphasis < 0.0f || preEmphasis > 0.99f) {
        return false;
    }
    if (!std::isfinite(logFloorEpsilon) || logFloorEpsilon < 1.0e-12f || logFloorEpsilon > 1.0f) {
        return false;
    }
    if (cmvnWindowFrames == 0 || cmvnWindowFrames > kMaxCmvnWindowFrames) {
        return false;
    }
    if (!std::isfinite(varianceFloor) || varianceFloor < 1.0e-8f || varianceFloor > 1.0f) {
        return false;
    }
    if (normalizationMode != VoxNormalizationMode::None &&
        normalizationMode != VoxNormalizationMode::PerFrameCmvn &&
        normalizationMode != VoxNormalizationMode::StreamingCmvn) {
        return false;
    }
    return true;
}

VoxAcousticFrontend::~VoxAcousticFrontend() {
    (void)shutdown();
}

VoxAcousticError VoxAcousticFrontend::initialize(const VoxAcousticConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (initialized_) {
        return VoxAcousticError::AlreadyInitialized;
    }
    if (!config.isValid()) {
        return VoxAcousticError::InvalidConfig;
    }

    config_ = config;
    spectrumBins_ = (config_.fftSize / 2) + 1;
    resolvedHighFreqHz_ = std::min(
        config_.effectiveHighFreqHz(),
        static_cast<float>(config_.sampleRateHz) * 0.5f
    );

    stagingBuffer_.assign(config_.frameSamples, 0.0f);
    window_.assign(config_.frameSamples, 0.0f);
    fftScratch_.assign(config_.fftSize, std::complex<float>(0.0f, 0.0f));
    powerScratch_.assign(spectrumBins_, 0.0f);
    logMelScratch_.assign(config_.numMelBins, 0.0f);

    if (config_.normalizationMode == VoxNormalizationMode::StreamingCmvn) {
        cmvnRing_.assign(config_.cmvnWindowFrames * config_.numMelBins, 0.0f);
        cmvnSum_.assign(config_.numMelBins, 0.0);
        cmvnSumSq_.assign(config_.numMelBins, 0.0);
    } else {
        std::vector<float>().swap(cmvnRing_);
        std::vector<double>().swap(cmvnSum_);
        std::vector<double>().swap(cmvnSumSq_);
    }

    if (!buildWindowAndFilterbankLocked()) {
        releaseBuffersLocked();
        return VoxAcousticError::InvalidConfig;
    }

    resetStreamingStateLocked();
    droppedOrInvalidCalls_ = 0;
    numericalErrors_ = 0;
    initialized_ = true;

    vox::native::VoxNativeLogger::log(
        vox::native::LogLevel::Info,
        "VoxAcousticFrontend initialized (periodic Hann + shared FFT + HTK log-Mel)."
    );
    return VoxAcousticError::None;
}

VoxAcousticError VoxAcousticFrontend::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return VoxAcousticError::NotInitialized;
    }
    resetStreamingStateLocked();
    return VoxAcousticError::None;
}

VoxAcousticError VoxAcousticFrontend::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return VoxAcousticError::NotInitialized;
    }
    releaseBuffersLocked();
    initialized_ = false;
    vox::native::VoxNativeLogger::log(
        vox::native::LogLevel::Info,
        "VoxAcousticFrontend shut down and buffers wiped."
    );
    return VoxAcousticError::None;
}

VoxAcousticError VoxAcousticFrontend::processPcm16(
    const int16_t* input,
    std::size_t sampleCount,
    float* output,
    std::size_t outputCapacity,
    VoxAcousticProcessResult& outResult
) {
    std::lock_guard<std::mutex> lock(mutex_);

    outResult = VoxAcousticProcessResult{};
    if (!initialized_) {
        return VoxAcousticError::NotInitialized;
    }

    if (input == nullptr || sampleCount == 0 || output == nullptr) {
        ++droppedOrInvalidCalls_;
        outResult.bufferedSamplesRemaining = queuedSamples_;
        outResult.totalFramesProduced = totalFramesProduced_;
        outResult.totalSamplesConsumed = totalSamplesConsumed_;
        return VoxAcousticError::InvalidBuffer;
    }

    const std::size_t maxFrames = computeMaxOutputFramesLocked(sampleCount);
    if (maxFrames > 0 && maxFrames > (outputCapacity / config_.numMelBins)) {
        ++droppedOrInvalidCalls_;
        outResult.bufferedSamplesRemaining = queuedSamples_;
        outResult.totalFramesProduced = totalFramesProduced_;
        outResult.totalSamplesConsumed = totalSamplesConsumed_;
        return VoxAcousticError::InsufficientCapacity;
    }

    const uint64_t initialFramesProduced = totalFramesProduced_;
    std::size_t framesWritten = 0;
    std::size_t srcIndex = 0;
    bool allFinite = true;

    while (srcIndex < sampleCount) {
        const std::size_t needed = config_.frameSamples - queuedSamples_;
        const std::size_t toCopy = std::min(needed, sampleCount - srcIndex);

        if (config_.preEmphasis > 0.0f) {
            const float coeff = config_.preEmphasis;
            for (std::size_t i = 0; i < toCopy; ++i) {
                const float raw = static_cast<float>(input[srcIndex + i]) * kPcm16Scale;
                const float preEmphasized = hasPrevRawSample_ ? (raw - coeff * prevRawSample_) : raw;
                prevRawSample_ = raw;
                hasPrevRawSample_ = true;
                stagingBuffer_[queuedSamples_ + i] = preEmphasized;
            }
        } else {
            for (std::size_t i = 0; i < toCopy; ++i) {
                const float raw = static_cast<float>(input[srcIndex + i]) * kPcm16Scale;
                stagingBuffer_[queuedSamples_ + i] = raw;
            }
            if (toCopy > 0) {
                prevRawSample_ = static_cast<float>(input[srcIndex + toCopy - 1]) * kPcm16Scale;
                hasPrevRawSample_ = true;
            }
        }

        queuedSamples_ += toCopy;
        srcIndex += toCopy;
        totalSamplesConsumed_ += static_cast<uint64_t>(toCopy);

        if (queuedSamples_ == config_.frameSamples) {
            float* frameOut = output + (framesWritten * config_.numMelBins);
            if (!extractSingleFrameLocked(frameOut)) {
                allFinite = false;
                ++numericalErrors_;
                std::fill_n(frameOut, config_.numMelBins, 0.0f);
                outResult.framesProduced = framesWritten;
                outResult.floatsWritten = framesWritten * config_.numMelBins;
                outResult.samplesConsumed = srcIndex;
                outResult.bufferedSamplesRemaining = queuedSamples_;
                outResult.totalFramesProduced = totalFramesProduced_;
                outResult.totalSamplesConsumed = totalSamplesConsumed_;
                outResult.hasFiniteOutputs = false;
                return VoxAcousticError::NumericalError;
            }

            ++framesWritten;
            ++totalFramesProduced_;

            const std::size_t remaining = config_.frameSamples - config_.hopSamples;
            if (remaining > 0) {
                std::copy_n(
                    stagingBuffer_.data() + config_.hopSamples,
                    remaining,
                    stagingBuffer_.data()
                );
            }
            queuedSamples_ = remaining;
        }
    }

    const uint64_t sampleRateU64 = static_cast<uint64_t>(config_.sampleRateHz);
    const uint64_t hopU64 = static_cast<uint64_t>(config_.hopSamples);

    outResult.framesProduced = framesWritten;
    outResult.floatsWritten = framesWritten * config_.numMelBins;
    outResult.samplesConsumed = srcIndex;
    outResult.bufferedSamplesRemaining = queuedSamples_;
    outResult.totalFramesProduced = totalFramesProduced_;
    outResult.totalSamplesConsumed = totalSamplesConsumed_;
    outResult.firstFrameTimestampUs = (framesWritten > 0)
        ? static_cast<int64_t>((initialFramesProduced * hopU64 * 1000000ULL) / sampleRateU64)
        : 0;
    outResult.lastFrameTimestampUs = (framesWritten > 0)
        ? static_cast<int64_t>(((totalFramesProduced_ - 1ULL) * hopU64 * 1000000ULL) / sampleRateU64)
        : 0;
    outResult.hasFiniteOutputs = allFinite;
    return VoxAcousticError::None;
}

bool VoxAcousticFrontend::isInitialized() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return initialized_;
}

VoxAcousticFeatureDimensions VoxAcousticFrontend::getFeatureDimensions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    VoxAcousticFeatureDimensions dims;
    if (!initialized_) {
        return dims;
    }
    dims.numMelBins = config_.numMelBins;
    dims.frameSamples = config_.frameSamples;
    dims.hopSamples = config_.hopSamples;
    dims.fftSize = config_.fftSize;
    dims.spectrumBins = spectrumBins_;
    dims.sampleRateHz = config_.sampleRateHz;
    dims.channels = config_.channels;
    dims.normalizationMode = config_.normalizationMode;
    return dims;
}

VoxAcousticDiagnostics VoxAcousticFrontend::getDiagnostics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    VoxAcousticDiagnostics diag;
    diag.initialized = initialized_;
    if (!initialized_) {
        return diag;
    }
    diag.sampleRateHz = config_.sampleRateHz;
    diag.frameSamples = config_.frameSamples;
    diag.hopSamples = config_.hopSamples;
    diag.fftSize = config_.fftSize;
    diag.numMelBins = config_.numMelBins;
    diag.lowFreqHz = config_.lowFreqHz;
    diag.highFreqHz = resolvedHighFreqHz_;
    diag.normalizationMode = config_.normalizationMode;
    diag.totalSamplesConsumed = totalSamplesConsumed_;
    diag.totalFramesProduced = totalFramesProduced_;
    diag.droppedOrInvalidCalls = droppedOrInvalidCalls_;
    diag.numericalErrors = numericalErrors_;
    diag.bufferedSamples = queuedSamples_;
    diag.activeFilterCount = filterSpans_.size();
    diag.minFilterWeightSum = minFilterWeightSum_;
    diag.maxFilterWeightSum = maxFilterWeightSum_;
    diag.preallocatedBytes =
        stagingBuffer_.capacity() * sizeof(float) +
        window_.capacity() * sizeof(float) +
        fftScratch_.capacity() * sizeof(std::complex<float>) +
        powerScratch_.capacity() * sizeof(float) +
        logMelScratch_.capacity() * sizeof(float) +
        filterSpans_.capacity() * sizeof(MelFilterSpan) +
        filterWeights_.capacity() * sizeof(float) +
        cmvnRing_.capacity() * sizeof(float) +
        cmvnSum_.capacity() * sizeof(double) +
        cmvnSumSq_.capacity() * sizeof(double);
    return diag;
}

std::size_t VoxAcousticFrontend::estimateMaxOutputFrames(std::size_t sampleCount) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return 0;
    }
    return computeMaxOutputFramesLocked(sampleCount);
}

bool VoxAcousticFrontend::copyMelFilterWeights(
    std::size_t melIndex,
    float* outWeights,
    std::size_t outCapacity
) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_ || outWeights == nullptr || melIndex >= filterSpans_.size() ||
        outCapacity < spectrumBins_) {
        return false;
    }
    std::fill_n(outWeights, spectrumBins_, 0.0f);
    const MelFilterSpan& span = filterSpans_[melIndex];
    for (std::size_t i = 0; i < span.binCount; ++i) {
        outWeights[span.startBin + i] = filterWeights_[span.weightsOffset + i];
    }
    return true;
}

bool VoxAcousticFrontend::buildWindowAndFilterbankLocked() {
    // Periodic Hann window matching VoxNoiseReducer spectral convention.
    for (std::size_t n = 0; n < config_.frameSamples; ++n) {
        const float w = 0.5f * (
            1.0f - std::cos((2.0f * kPiF * static_cast<float>(n)) / static_cast<float>(config_.frameSamples))
        );
        window_[n] = std::max(w, 0.0f);
    }

    const double melLow = hzToMelHtk(static_cast<double>(config_.lowFreqHz));
    const double melHigh = hzToMelHtk(static_cast<double>(resolvedHighFreqHz_));
    if (!std::isfinite(melLow) || !std::isfinite(melHigh) || melHigh <= melLow) {
        return false;
    }

    const std::size_t numMel = config_.numMelBins;
    std::vector<double> edgeHz(numMel + 2, 0.0);
    for (std::size_t m = 0; m < numMel + 2; ++m) {
        const double ratio = static_cast<double>(m) / static_cast<double>(numMel + 1);
        const double mel = melLow + ratio * (melHigh - melLow);
        edgeHz[m] = melToHzHtk(mel);
    }

    filterSpans_.clear();
    filterSpans_.resize(numMel);
    filterWeights_.clear();
    // Reserve upper bound conservatively only once during initialize().
    filterWeights_.reserve(numMel * 16);

    const double binSpacingHz =
        static_cast<double>(config_.sampleRateHz) / static_cast<double>(config_.fftSize);
    const std::size_t minAllowedBin = (config_.lowFreqHz > 0.0f) ? 1 : 0;

    float minSum = std::numeric_limits<float>::max();
    float maxSum = 0.0f;

    for (std::size_t m = 0; m < numMel; ++m) {
        const double leftHz = edgeHz[m];
        const double centerHz = edgeHz[m + 1];
        const double rightHz = edgeHz[m + 2];
        if (centerHz <= leftHz || rightHz <= centerHz) {
            return false;
        }

        std::size_t firstNonZero = spectrumBins_;
        std::size_t lastNonZero = 0;
        double rawSum = 0.0;

        // First scan active FFT bins for filter [m] evaluated continuously at bin center frequencies.
        std::vector<float> tempWeights;
        for (std::size_t k = 0; k < spectrumBins_; ++k) {
            const double binFreq = static_cast<double>(k) * binSpacingHz;
            double w = 0.0;
            if (binFreq > leftHz && binFreq < centerHz) {
                w = (binFreq - leftHz) / (centerHz - leftHz);
            } else if (binFreq >= centerHz && binFreq < rightHz) {
                w = (rightHz - binFreq) / (rightHz - centerHz);
            }
            if (w > 0.0) {
                if (firstNonZero == spectrumBins_) {
                    firstNonZero = k;
                }
                lastNonZero = k;
                rawSum += w;
            }
        }

        if (rawSum <= 1.0e-12 || firstNonZero > lastNonZero) {
            // Safeguard against narrow low-frequency triangles falling strictly between two FFT bins:
            // anchor to the closest FFT bin to centerHz within [minAllowedBin, spectrumBins_ - 1].
            std::size_t nearestBin = static_cast<std::size_t>(std::llround(centerHz / binSpacingHz));
            nearestBin = std::clamp(nearestBin, minAllowedBin, spectrumBins_ - 1);
            firstNonZero = nearestBin;
            lastNonZero = nearestBin;
            rawSum = 1.0;
            tempWeights.push_back(1.0f);
        } else {
            const std::size_t spanLen = (lastNonZero - firstNonZero) + 1;
            tempWeights.resize(spanLen, 0.0f);
            for (std::size_t i = 0; i < spanLen; ++i) {
                const std::size_t k = firstNonZero + i;
                const double binFreq = static_cast<double>(k) * binSpacingHz;
                double w = 0.0;
                if (binFreq > leftHz && binFreq < centerHz) {
                    w = (binFreq - leftHz) / (centerHz - leftHz);
                } else if (binFreq >= centerHz && binFreq < rightHz) {
                    w = (rightHz - binFreq) / (rightHz - centerHz);
                }
                tempWeights[i] = static_cast<float>(w);
            }
        }

        const double scale = config_.normalizeMelFilterWeights ? (1.0 / rawSum) : 1.0;
        double normalizedSum = 0.0;
        const std::size_t offset = filterWeights_.size();
        for (float w : tempWeights) {
            const float scaled = static_cast<float>(static_cast<double>(w) * scale);
            if (!std::isfinite(scaled) || scaled < 0.0f) {
                return false;
            }
            filterWeights_.push_back(scaled);
            normalizedSum += static_cast<double>(scaled);
        }

        if (normalizedSum <= 0.0 || !std::isfinite(normalizedSum)) {
            return false;
        }

        MelFilterSpan& span = filterSpans_[m];
        span.startBin = firstNonZero;
        span.binCount = tempWeights.size();
        span.weightsOffset = offset;
        span.weightSum = static_cast<float>(normalizedSum);

        minSum = std::min(minSum, span.weightSum);
        maxSum = std::max(maxSum, span.weightSum);
    }

    minFilterWeightSum_ = (numMel > 0) ? minSum : 0.0f;
    maxFilterWeightSum_ = (numMel > 0) ? maxSum : 0.0f;
    return true;
}

bool VoxAcousticFrontend::extractSingleFrameLocked(float* outFrame) noexcept {
    // 1. Apply window and zero-pad [frameSamples .. fftSize).
    for (std::size_t i = 0; i < config_.frameSamples; ++i) {
        fftScratch_[i] = std::complex<float>(stagingBuffer_[i] * window_[i], 0.0f);
    }
    for (std::size_t i = config_.frameSamples; i < config_.fftSize; ++i) {
        fftScratch_[i] = std::complex<float>(0.0f, 0.0f);
    }

    // 2. Reuse OL-owned stateless FFT (zero duplication).
    if (!VoxNoiseReducer::computeFft(fftScratch_.data(), config_.fftSize, false)) {
        return false;
    }

    // 3. Compute power spectrum |X[k]|^2 and validate finiteness.
    for (std::size_t k = 0; k < spectrumBins_; ++k) {
        const float re = fftScratch_[k].real();
        const float im = fftScratch_[k].imag();
        const float power = re * re + im * im;
        if (!std::isfinite(power) || power < 0.0f) {
            return false;
        }
        powerScratch_[k] = power;
    }

    // 4. Apply Mel filterbank energies + numerically stable natural log compression.
    const float eps = config_.logFloorEpsilon;
    for (std::size_t m = 0; m < config_.numMelBins; ++m) {
        const MelFilterSpan& span = filterSpans_[m];
        double energy = 0.0;
        for (std::size_t i = 0; i < span.binCount; ++i) {
            energy += static_cast<double>(powerScratch_[span.startBin + i]) *
                      static_cast<double>(filterWeights_[span.weightsOffset + i]);
        }
        const float clampedEnergy = static_cast<float>(std::max(0.0, energy));
        const float logEnergy = std::log(clampedEnergy + eps);
        if (!std::isfinite(logEnergy)) {
            return false;
        }
        logMelScratch_[m] = logEnergy;
    }

    // 5. Apply deterministic normalization and verify all outputs are finite.
    applyNormalizationLocked(logMelScratch_.data());
    for (std::size_t m = 0; m < config_.numMelBins; ++m) {
        if (!std::isfinite(logMelScratch_[m])) {
            return false;
        }
        outFrame[m] = logMelScratch_[m];
    }
    return true;
}

void VoxAcousticFrontend::applyNormalizationLocked(float* frame) noexcept {
    const std::size_t n = config_.numMelBins;
    if (config_.normalizationMode == VoxNormalizationMode::None || n == 0) {
        return;
    }

    if (config_.normalizationMode == VoxNormalizationMode::PerFrameCmvn) {
        double sum = 0.0;
        for (std::size_t m = 0; m < n; ++m) {
            sum += static_cast<double>(frame[m]);
        }
        const double mean = sum / static_cast<double>(n);

        double invStd = 1.0;
        if (config_.normalizeVariance) {
            double varSum = 0.0;
            for (std::size_t m = 0; m < n; ++m) {
                const double diff = static_cast<double>(frame[m]) - mean;
                varSum += diff * diff;
            }
            const double var = std::max(0.0, varSum / static_cast<double>(n));
            invStd = 1.0 / std::sqrt(var + static_cast<double>(config_.varianceFloor));
        }

        for (std::size_t m = 0; m < n; ++m) {
            frame[m] = static_cast<float>((static_cast<double>(frame[m]) - mean) * invStd);
        }
        return;
    }

    // Causal sliding-window CMVN across recent frames (per Mel bin).
    const std::size_t windowFrames = config_.cmvnWindowFrames;
    const std::size_t slotBase = cmvnRingHead_ * n;
    const bool evicting = (cmvnRingCount_ >= windowFrames);

    for (std::size_t m = 0; m < n; ++m) {
        const double x = static_cast<double>(frame[m]);
        if (evicting) {
            const double oldVal = static_cast<double>(cmvnRing_[slotBase + m]);
            cmvnSum_[m] -= oldVal;
            cmvnSumSq_[m] -= oldVal * oldVal;
        }
        cmvnRing_[slotBase + m] = frame[m];
        cmvnSum_[m] += x;
        cmvnSumSq_[m] += x * x;
    }

    cmvnRingHead_ = (cmvnRingHead_ + 1) % windowFrames;
    if (cmvnRingCount_ < windowFrames) {
        ++cmvnRingCount_;
    }

    const double countD = static_cast<double>(cmvnRingCount_);
    for (std::size_t m = 0; m < n; ++m) {
        const double x = static_cast<double>(frame[m]);
        const double mean = cmvnSum_[m] / countD;
        double invStd = 1.0;
        if (config_.normalizeVariance) {
            const double meanSq = cmvnSumSq_[m] / countD;
            const double var = std::max(0.0, meanSq - (mean * mean));
            invStd = 1.0 / std::sqrt(var + static_cast<double>(config_.varianceFloor));
        }
        frame[m] = static_cast<float>((x - mean) * invStd);
    }
}

void VoxAcousticFrontend::resetStreamingStateLocked() noexcept {
    std::fill(stagingBuffer_.begin(), stagingBuffer_.end(), 0.0f);
    std::fill(fftScratch_.begin(), fftScratch_.end(), std::complex<float>(0.0f, 0.0f));
    std::fill(powerScratch_.begin(), powerScratch_.end(), 0.0f);
    std::fill(logMelScratch_.begin(), logMelScratch_.end(), 0.0f);
    std::fill(cmvnRing_.begin(), cmvnRing_.end(), 0.0f);
    std::fill(cmvnSum_.begin(), cmvnSum_.end(), 0.0);
    std::fill(cmvnSumSq_.begin(), cmvnSumSq_.end(), 0.0);
    queuedSamples_ = 0;
    prevRawSample_ = 0.0f;
    hasPrevRawSample_ = false;
    cmvnRingHead_ = 0;
    cmvnRingCount_ = 0;
    totalSamplesConsumed_ = 0;
    totalFramesProduced_ = 0;
}

void VoxAcousticFrontend::releaseBuffersLocked() noexcept {
    resetStreamingStateLocked();

    auto wipeFloatVec = [](std::vector<float>& vec) noexcept {
        std::fill(vec.begin(), vec.end(), 0.0f);
        std::vector<float>().swap(vec);
    };
    auto wipeDoubleVec = [](std::vector<double>& vec) noexcept {
        std::fill(vec.begin(), vec.end(), 0.0);
        std::vector<double>().swap(vec);
    };

    wipeFloatVec(stagingBuffer_);
    wipeFloatVec(window_);
    std::fill(fftScratch_.begin(), fftScratch_.end(), std::complex<float>(0.0f, 0.0f));
    std::vector<std::complex<float>>().swap(fftScratch_);
    wipeFloatVec(powerScratch_);
    wipeFloatVec(logMelScratch_);
    filterSpans_.clear();
    std::vector<MelFilterSpan>().swap(filterSpans_);
    wipeFloatVec(filterWeights_);
    wipeFloatVec(cmvnRing_);
    wipeDoubleVec(cmvnSum_);
    wipeDoubleVec(cmvnSumSq_);

    spectrumBins_ = 0;
    resolvedHighFreqHz_ = 0.0f;
    minFilterWeightSum_ = 0.0f;
    maxFilterWeightSum_ = 0.0f;
}

std::size_t VoxAcousticFrontend::computeMaxOutputFramesLocked(std::size_t sampleCount) const noexcept {
    if (sampleCount == 0 || config_.frameSamples == 0 || config_.hopSamples == 0) {
        return 0;
    }
    const std::size_t totalQueued = queuedSamples_ + sampleCount;
    if (totalQueued < config_.frameSamples) {
        return 0;
    }
    return 1 + ((totalQueued - config_.frameSamples) / config_.hopSamples);
}

}  // namespace vox::audio
