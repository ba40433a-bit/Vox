#include "VoxNoiseReducer.h"

#include <algorithm>
#include <cmath>

namespace vox::audio {

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kEps = 1.0e-10f;
}  // namespace

VoxNoiseReducer::VoxNoiseReducer() {
    for (std::size_t i = 0; i < kFftSize; ++i) {
        // Sqrt-Hann window guarantees exact unity gain (w^2[n] + w^2[n+N/2] == 1.0) at 50% hop.
        const float hann =
            0.5f * (1.0f - std::cos((2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kFftSize)));
        window_[i] = std::sqrt(std::max(hann, 0.0f));
    }
    reset();
}

void VoxNoiseReducer::configure(int32_t sampleRateHz, const VoxNoiseReductionConfig& config) {
    sampleRateHz_ = sampleRateHz;
    config_.enabled = config.enabled;
    config_.strength = std::clamp(config.strength, 0.0f, 1.0f);
    config_.spectralFloor = std::clamp(config.spectralFloor, 0.04f, 0.25f);
    reset();
}

void VoxNoiseReducer::setEnabled(bool enabled) noexcept {
    config_.enabled = enabled;
}

void VoxNoiseReducer::setStrength(float strength) noexcept {
    config_.strength = std::clamp(strength, 0.0f, 1.0f);
    // Higher strength lowers the minimum gain floor gently without gating speech completely.
    config_.spectralFloor = std::clamp(0.22f - 0.16f * config_.strength, 0.04f, 0.25f);
}

void VoxNoiseReducer::reset() noexcept {
    analysisBuffer_.fill(0.0f);
    synthesisBuffer_.fill(0.0f);
    inputQueue_.fill(0.0f);
    outputQueue_.fill(0.0f);
    inputQueuePos_ = 0;
    outputQueuePos_ = 0;
    outputQueuePrimed_ = false;
    warmupFramesRemaining_ = 6;
    lastNoiseFloorRms_ = 0.002f;

    noisePsd_.fill(1.0e-5f);
    prevGain_.fill(1.0f);
    prevPostSnr_.fill(1.0f);
    gainScratch_.fill(1.0f);
    smoothedGain_.fill(1.0f);
    fftBuffer_.fill(std::complex<float>(0.0f, 0.0f));
}

void VoxNoiseReducer::process(const float* input, float* output, std::size_t count) noexcept {
    if (input == nullptr || output == nullptr || count == 0) {
        return;
    }

    if (!config_.enabled || config_.strength <= 0.001f) {
        for (std::size_t i = 0; i < count; ++i) {
            output[i] = std::clamp(input[i], -1.0f, 1.0f);
        }
        return;
    }

    for (std::size_t i = 0; i < count; ++i) {
        inputQueue_[inputQueuePos_++] = std::clamp(input[i], -1.0f, 1.0f);

        if (outputQueuePrimed_) {
            output[i] = std::clamp(outputQueue_[outputQueuePos_++], -1.0f, 1.0f);
        } else {
            // Emit clean silence during the causal STFT startup window so initial
            // samples are never emitted raw and then duplicated once OLA primes.
            output[i] = 0.0f;
        }

        if (inputQueuePos_ >= kFftHopSamples) {
            processHop();
            inputQueuePos_ = 0;
            outputQueuePos_ = 0;
            outputQueuePrimed_ = true;
        }
    }
}

void VoxNoiseReducer::processHop() noexcept {
    // Shift previous second half to the first half and append the new hop.
    std::copy_n(analysisBuffer_.data() + kFftHopSamples, kFftHopSamples, analysisBuffer_.data());
    std::copy_n(inputQueue_.data(), kFftHopSamples, analysisBuffer_.data() + kFftHopSamples);

    for (std::size_t i = 0; i < kFftSize; ++i) {
        fftBuffer_[i] = std::complex<float>(analysisBuffer_[i] * window_[i], 0.0f);
    }

    fft(fftBuffer_, false);

    // Estimate average SNR across the frame to steer noise-floor adaptation speed.
    float totalPower = 0.0f;
    float totalNoisePower = 0.0f;
    for (std::size_t k = 0; k < kNumBins; ++k) {
        const float re = fftBuffer_[k].real();
        const float im = fftBuffer_[k].imag();
        const float power = re * re + im * im;
        totalPower += power;
        totalNoisePower += noisePsd_[k];
    }
    const float frameSnr = totalPower / std::max(totalNoisePower, kEps);

    // Decision-directed Wiener gain parameters scaled by configurable strength.
    const float alphaDd = 0.94f;
    const float overSubBeta = 0.45f + 1.95f * config_.strength;
    const float minGain = config_.spectralFloor;

    float updatedNoiseSum = 0.0f;
    for (std::size_t k = 0; k < kNumBins; ++k) {
        const float re = fftBuffer_[k].real();
        const float im = fftBuffer_[k].imag();
        const float power = re * re + im * im;

        // Asymmetric noise floor tracker: fast down, cautious up (especially during speech).
        float noiseVal = noisePsd_[k];
        if (warmupFramesRemaining_ > 0) {
            const float w = 0.35f;
            noiseVal = (1.0f - w) * noiseVal + w * power;
        } else if (power < noiseVal) {
            noiseVal = 0.86f * noiseVal + 0.14f * power;
        } else if (frameSnr < 3.2f) {
            // Likely background noise or pause: adapt upward smoothly.
            noiseVal = 0.975f * noiseVal + 0.025f * power;
        } else {
            // Likely active speech: allow only minimal drift to track changing ambient floor.
            noiseVal = 0.9985f * noiseVal + 0.0015f * power;
        }
        noisePsd_[k] = std::max(noiseVal, kEps);
        updatedNoiseSum += noisePsd_[k];

        const float postSnr = std::min(power / noisePsd_[k], 1000.0f);
        const float cleanEst = std::max(postSnr - 1.0f, 0.0f);
        const float priorSnr =
            alphaDd * (prevGain_[k] * prevGain_[k] * prevPostSnr_[k]) + (1.0f - alphaDd) * cleanEst;

        const float wiener = priorSnr / (priorSnr + overSubBeta);
        const float clampedGain = std::clamp(wiener, minGain, 1.0f);

        gainScratch_[k] = clampedGain;
        prevPostSnr_[k] = postSnr;
    }

    if (warmupFramesRemaining_ > 0) {
        --warmupFramesRemaining_;
    }

    // 3-bin frequency smoothing + temporal smoothing to eliminate tonal musical noise.
    for (std::size_t k = 0; k < kNumBins; ++k) {
        const float left = (k > 0) ? gainScratch_[k - 1] : gainScratch_[k];
        const float right = (k + 1 < kNumBins) ? gainScratch_[k + 1] : gainScratch_[k];
        const float freqSmooth = 0.2f * left + 0.6f * gainScratch_[k] + 0.2f * right;
        const float blended = 0.35f * prevGain_[k] + 0.65f * freqSmooth;
        smoothedGain_[k] = std::clamp(blended, minGain, 1.0f);
        prevGain_[k] = smoothedGain_[k];
    }

    // Apply symmetric gain mask preserving conjugate symmetry for real-valued IFFT.
    fftBuffer_[0] *= smoothedGain_[0];
    fftBuffer_[kFftSize / 2] *= smoothedGain_[kFftSize / 2];
    for (std::size_t k = 1; k < kFftSize / 2; ++k) {
        const float g = smoothedGain_[k];
        fftBuffer_[k] *= g;
        fftBuffer_[kFftSize - k] *= g;
    }

    fft(fftBuffer_, true);

    // Overlap-add synthesis with periodic Hann window (already sums to ~1.0 at 50% hop).
    for (std::size_t i = 0; i < kFftSize; ++i) {
        synthesisBuffer_[i] += fftBuffer_[i].real() * window_[i];
    }

    std::copy_n(synthesisBuffer_.data(), kFftHopSamples, outputQueue_.data());
    std::copy_n(synthesisBuffer_.data() + kFftHopSamples, kFftHopSamples, synthesisBuffer_.data());
    std::fill_n(synthesisBuffer_.data() + kFftHopSamples, kFftHopSamples, 0.0f);

    // Convert tracked noise PSD back to approximate time-domain RMS.
    const float avgBinPower = updatedNoiseSum / static_cast<float>(kNumBins);
    lastNoiseFloorRms_ = std::sqrt(std::max(avgBinPower / static_cast<float>(kFftSize), 0.0f));
}

void VoxNoiseReducer::computePowerSpectrum(
    const float* frame,
    std::size_t frameLen,
    std::array<float, kNumBins>& outPower
) noexcept {
    std::array<std::complex<float>, kFftSize> buf{};
    if (frame == nullptr || frameLen == 0) {
        outPower.fill(0.0f);
        return;
    }

    const std::size_t n = std::min(frameLen, kFftSize);
    for (std::size_t i = 0; i < n; ++i) {
        const float w = 0.5f * (1.0f - std::cos((2.0f * kPi * static_cast<float>(i)) / static_cast<float>(n)));
        buf[i] = std::complex<float>(frame[i] * w, 0.0f);
    }

    fft(buf, false);

    for (std::size_t k = 0; k < kNumBins; ++k) {
        const float re = buf[k].real();
        const float im = buf[k].imag();
        outPower[k] = re * re + im * im;
    }
}

bool VoxNoiseReducer::computeFft(
    std::complex<float>* data,
    std::size_t fftSize,
    bool inverse
) noexcept {
    if (data == nullptr || fftSize < 2 || (fftSize & (fftSize - 1)) != 0) {
        return false;
    }

    // Bit-reversal permutation.
    std::size_t j = 0;
    for (std::size_t i = 1; i < fftSize; ++i) {
        std::size_t bit = fftSize >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }

    // Iterative Cooley-Tukey butterflies.
    for (std::size_t len = 2; len <= fftSize; len <<= 1) {
        const float angle = (inverse ? 2.0f : -2.0f) * kPi / static_cast<float>(len);
        const std::complex<float> wLen(std::cos(angle), std::sin(angle));
        const std::size_t half = len >> 1;
        for (std::size_t i = 0; i < fftSize; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (std::size_t k = 0; k < half; ++k) {
                const std::complex<float> u = data[i + k];
                const std::complex<float> v = data[i + k + half] * w;
                data[i + k] = u + v;
                data[i + k + half] = u - v;
                w *= wLen;
            }
        }
    }

    if (inverse) {
        const float invN = 1.0f / static_cast<float>(fftSize);
        for (std::size_t i = 0; i < fftSize; ++i) {
            data[i] *= invN;
        }
    }

    return true;
}

void VoxNoiseReducer::fft(std::array<std::complex<float>, kFftSize>& data, bool inverse) noexcept {
    (void)computeFft(data.data(), kFftSize, inverse);
}

}  // namespace vox::audio
