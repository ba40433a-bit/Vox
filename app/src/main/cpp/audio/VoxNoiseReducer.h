#ifndef VOX_NOISE_REDUCER_H
#define VOX_NOISE_REDUCER_H

#include "VoxAudioConfig.h"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vox::audio {

/**
 * Self-contained STFT decision-directed Wiener-gain noise reducer.
 *
 * Uses a 512-point Hann-windowed FFT with 50% overlap-add synthesis,
 * asymmetric per-bin noise-floor tracking, Ephraim-Malah decision-directed
 * a priori SNR estimation, and frequency/temporal gain smoothing to suppress
 * steady or slowly changing background noise while preserving speech clarity.
 */
class VoxNoiseReducer final {
public:
    static constexpr std::size_t kNumBins = (kFftSize / 2) + 1;

    VoxNoiseReducer();

    void configure(int32_t sampleRateHz, const VoxNoiseReductionConfig& config);
    void setEnabled(bool enabled) noexcept;
    void setStrength(float strength) noexcept;
    void reset() noexcept;

    bool isEnabled() const noexcept { return config_.enabled; }
    float strength() const noexcept { return config_.strength; }
    float lastNoiseFloorRms() const noexcept { return lastNoiseFloorRms_; }

    /**
     * Processes [count] normalized PCM samples in [-1.0, 1.0].
     * All internal buffers are pre-allocated; no heap allocation occurs here.
     */
    void process(const float* input, float* output, std::size_t count) noexcept;

    /**
     * Computes power spectrum (first kNumBins magnitudes squared) of a
     * Hann-windowed frame for shared reuse by VAD spectral analysis.
     */
    static void computePowerSpectrum(
        const float* frame,
        std::size_t frameLen,
        std::array<float, kNumBins>& outPower
    ) noexcept;

    /**
     * Stateless, thread-safe in-place radix-2 Cooley-Tukey FFT.
     *
     * @param data Complex buffer of length [fftSize].
     * @param fftSize Power-of-two transform size (>= 2).
     * @param inverse True for inverse FFT (scales output by 1 / fftSize).
     * @return false if [data] is null or [fftSize] is not a power of two >= 2.
     */
    static bool computeFft(
        std::complex<float>* data,
        std::size_t fftSize,
        bool inverse
    ) noexcept;

private:
    void processHop() noexcept;
    static void fft(std::array<std::complex<float>, kFftSize>& data, bool inverse) noexcept;

    VoxNoiseReductionConfig config_{};
    int32_t sampleRateHz_ = kDefaultSampleRateHz;
    uint32_t warmupFramesRemaining_ = 6;
    float lastNoiseFloorRms_ = 0.002f;

    std::array<float, kFftSize> window_{};
    std::array<float, kFftSize> analysisBuffer_{};
    std::array<float, kFftSize> synthesisBuffer_{};
    std::array<float, kFftHopSamples> inputQueue_{};
    std::array<float, kFftHopSamples> outputQueue_{};
    std::size_t inputQueuePos_ = 0;
    std::size_t outputQueuePos_ = 0;
    bool outputQueuePrimed_ = false;

    std::array<float, kNumBins> noisePsd_{};
    std::array<float, kNumBins> prevGain_{};
    std::array<float, kNumBins> prevPostSnr_{};
    std::array<float, kNumBins> gainScratch_{};
    std::array<float, kNumBins> smoothedGain_{};
    std::array<std::complex<float>, kFftSize> fftBuffer_{};
};

}  // namespace vox::audio

#endif  // VOX_NOISE_REDUCER_H
