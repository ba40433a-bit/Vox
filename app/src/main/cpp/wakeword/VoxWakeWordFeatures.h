#ifndef VOX_WAKE_WORD_FEATURES_H
#define VOX_WAKE_WORD_FEATURES_H

#include "VoxAcousticFrontend.h"
#include "VoxWakeWordConfig.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vox::wakeword {

/**
 * Original OL cepstral & symmetric-delta feature extractor built on VoxAcousticFrontend.
 *
 * Pipeline:
 *  1) 16 kHz mono PCM16 -> VoxAcousticFrontend (25 ms frame, 10 ms hop, 40 log-Mel, None norm)
 *  2) Orthonormal Type-II DCT (40 -> 16 cepstral coefficients c0..c15)
 *  3) Symmetric centered 5-frame regression (N = 2, explicit 20 ms look-ahead):
 *        delta_c[t] = ((c[t+1] - c[t-1]) + 2*(c[t+2] - c[t-2])) / 10
 *     with deterministic edge replication at startup (t=0,1) and flush (trailing 2 hops).
 *  4) Row-major 30-dim feature frames [c1..c15, delta_c1..delta_c15] + summary per frame.
 *  5) Utility to copy & normalize an active window using Cepstral Mean Subtraction (CMS).
 *
 * All buffers are preallocated in initialize() so processPcm16() and flushTrailing()
 * execute with zero heap allocations.
 */
class VoxWakeWordFeatures final {
public:
    VoxWakeWordFeatures() = default;
    ~VoxWakeWordFeatures();

    VoxWakeWordFeatures(const VoxWakeWordFeatures&) = delete;
    VoxWakeWordFeatures& operator=(const VoxWakeWordFeatures&) = delete;
    VoxWakeWordFeatures(VoxWakeWordFeatures&&) = delete;
    VoxWakeWordFeatures& operator=(VoxWakeWordFeatures&&) = delete;

    VoxWakeError initialize();
    VoxWakeError reset();
    VoxWakeError shutdown();

    bool isInitialized() const noexcept { return initialized_; }

    /**
     * Feeds up to arbitrary [sampleCount] mono PCM16 samples and appends emitted
     * 30-dim feature frames into the internal rolling ring (and optionally writes
     * contiguous normalized/raw feature frames to [outFeatures] up to [maxOutFrames]).
     *
     * Note: Because delta uses N=2 symmetric look-ahead, steady-state emission lags
     * static Mel frames by 2 hops (20 ms).
     */
    VoxWakeError processPcm16(
        const int16_t* pcm16,
        std::size_t sampleCount,
        float* outFeatures,
        std::size_t maxOutFrames,
        std::size_t& outFramesEmitted
    );

    /**
     * Flushes the final 2 buffered look-ahead frames at utterance end by clamping
     * missing future frames to the final observed static cepstral frame.
     */
    VoxWakeError flushTrailing(
        float* outFeatures,
        std::size_t maxOutFrames,
        std::size_t& outFramesEmitted
    );

    /**
     * Copies the trailing [requestedFrames] feature frames chronologically from the
     * rolling ring and applies active-window Cepstral Mean Subtraction (CMS) across
     * all 30 dimensions into [outNormalized] (capacity >= requestedFrames * kWakeFeatureDim).
     */
    bool copyRecentWindowWithCms(
        std::size_t requestedFrames,
        float* outNormalized,
        std::size_t outCapacityFloats,
        VoxWakeFeatureFrameSummary* outAggregatedSummary = nullptr
    ) const noexcept;

    std::size_t availableFeatureFrames() const noexcept { return ringCount_; }
    uint64_t totalFeatureFramesEmitted() const noexcept { return emittedFrames_; }
    std::size_t preallocatedBytes() const noexcept;

    // Exposed for deterministic numerical verification in native unit tests.
    const float* dctMatrixData() const noexcept { return dctMatrix_.data(); }

private:
    static constexpr std::size_t kSubChunkSamples = 320;
    static constexpr std::size_t kMaxSubChunkMelFrames = 8;
    static constexpr std::size_t kDeltaWindowFrames = (2 * kWakeDeltaRadius) + 1;  // 5

    void buildDctMatrixAndMelBandMap();
    void resetRingAndHistoryLocked() noexcept;
    void releaseBuffersLocked() noexcept;
    void ingestSingleMelFrameLocked(const float* mel40, VoxWakeFeatureFrameSummary& outSummary) noexcept;
    void emitFeatureAtHistoryIndexLocked(
        std::size_t histPosMinus2,
        std::size_t histPosMinus1,
        std::size_t histPos0,
        std::size_t histPosPlus1,
        std::size_t histPosPlus2,
        float* optionalOut,
        std::size_t& outIndex,
        std::size_t maxOutFrames
    ) noexcept;
    void pushRingFrameLocked(const float* feat30, const VoxWakeFeatureFrameSummary& summary) noexcept;

    bool initialized_ = false;
    vox::audio::VoxAcousticFrontend frontend_{};
    float logFloorEpsilon_ = 1.0e-6f;
    std::size_t speechLowMelBin_ = 4;
    std::size_t speechHighMelBin_ = 28;

    // Preallocated DCT matrix & sub-chunk scratch (zero heap allocation after initialize).
    std::vector<float> dctMatrix_;      // [16 x 40]
    std::vector<float> melScratch_;     // [8 x 40]
    std::vector<float> tempFeat30_;     // [30]

    // Circular 5-frame look-ahead buffer for static cepstra [c0..c15] and summaries.
    std::vector<float> cepstralHist_;                  // [5 x 16]
    std::vector<VoxWakeFeatureFrameSummary> summaryHist_;  // [5]
    uint64_t staticFramesTotal_ = 0;
    uint64_t emittedFrames_ = 0;

    // Rolling ring buffer of emitted 30-dim feature frames + per-frame acoustic summary.
    std::vector<float> featureRing_;                   // [kWakeFeatureRingFrames x 30]
    std::vector<VoxWakeFeatureFrameSummary> summaryRing_;  // [kWakeFeatureRingFrames]
    std::size_t ringHead_ = 0;
    std::size_t ringCount_ = 0;
};

}  // namespace vox::wakeword

#endif  // VOX_WAKE_WORD_FEATURES_H
