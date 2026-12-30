#include "VoxWakeWordFeatures.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vox::wakeword {

namespace {

constexpr float kPiF = 3.14159265358979323846f;
constexpr double kPiD = 3.14159265358979323846;

double hzToMelHtk(double hz) noexcept {
    return 2595.0 * std::log10(1.0 + (hz / 700.0));
}

double melToHzHtk(double mel) noexcept {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

}  // namespace

VoxWakeWordFeatures::~VoxWakeWordFeatures() {
    (void)shutdown();
}

VoxWakeError VoxWakeWordFeatures::initialize() {
    if (initialized_) {
        return VoxWakeError::AlreadyInitialized;
    }

    vox::audio::VoxAcousticConfig cfg;
    cfg.sampleRateHz = kWakeSampleRateHz;
    cfg.channels = kWakeChannels;
    cfg.frameSamples = kWakeFrontendFrameSamples;
    cfg.hopSamples = kWakeFrontendHopSamples;
    cfg.fftSize = kWakeFrontendFftSize;
    cfg.numMelBins = kWakeNumMelBins;
    cfg.lowFreqHz = 0.0f;
    cfg.highFreqHz = 0.0f;  // Nyquist (8000 Hz)
    cfg.preEmphasis = 0.0f;
    cfg.logFloorEpsilon = 1.0e-6f;
    cfg.normalizationMode = vox::audio::VoxNormalizationMode::None;

    const auto err = frontend_.initialize(cfg);
    if (err != vox::audio::VoxAcousticError::None) {
        return VoxWakeError::InvalidConfig;
    }
    logFloorEpsilon_ = cfg.logFloorEpsilon;

    dctMatrix_.assign(kWakeCepstralCoeffs * kWakeNumMelBins, 0.0f);
    melScratch_.assign(kMaxSubChunkMelFrames * kWakeNumMelBins, 0.0f);
    tempFeat30_.assign(kWakeFeatureDim, 0.0f);

    cepstralHist_.assign(kDeltaWindowFrames * kWakeCepstralCoeffs, 0.0f);
    summaryHist_.assign(kDeltaWindowFrames, VoxWakeFeatureFrameSummary{});

    featureRing_.assign(kWakeFeatureRingFrames * kWakeFeatureDim, 0.0f);
    summaryRing_.assign(kWakeFeatureRingFrames, VoxWakeFeatureFrameSummary{});

    buildDctMatrixAndMelBandMap();
    resetRingAndHistoryLocked();
    initialized_ = true;
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordFeatures::reset() {
    if (!initialized_) {
        return VoxWakeError::NotInitialized;
    }
    if (frontend_.reset() != vox::audio::VoxAcousticError::None) {
        return VoxWakeError::InternalError;
    }
    resetRingAndHistoryLocked();
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordFeatures::shutdown() {
    if (!initialized_) {
        return VoxWakeError::NotInitialized;
    }
    (void)frontend_.shutdown();
    releaseBuffersLocked();
    initialized_ = false;
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordFeatures::processPcm16(
    const int16_t* pcm16,
    std::size_t sampleCount,
    float* outFeatures,
    std::size_t maxOutFrames,
    std::size_t& outFramesEmitted
) {
    outFramesEmitted = 0;
    if (!initialized_) {
        return VoxWakeError::NotInitialized;
    }
    if (pcm16 == nullptr || sampleCount == 0 || sampleCount > 1000000U) {
        return VoxWakeError::InvalidBuffer;
    }
    if (maxOutFrames > 0 && outFeatures == nullptr) {
        return VoxWakeError::InvalidBuffer;
    }

    std::size_t offset = 0;
    while (offset < sampleCount) {
        const std::size_t chunkSamples = std::min(kSubChunkSamples, sampleCount - offset);
        vox::audio::VoxAcousticProcessResult melRes{};
        const auto feErr = frontend_.processPcm16(
            pcm16 + offset,
            chunkSamples,
            melScratch_.data(),
            melScratch_.size(),
            melRes
        );
        if (feErr != vox::audio::VoxAcousticError::None || !melRes.hasFiniteOutputs) {
            return VoxWakeError::InternalError;
        }

        for (std::size_t f = 0; f < melRes.framesProduced; ++f) {
            const float* mel40 = melScratch_.data() + (f * kWakeNumMelBins);
            VoxWakeFeatureFrameSummary summary{};
            ingestSingleMelFrameLocked(mel40, summary);

            // Place static cepstra into circular 5-frame look-ahead buffer.
            const std::size_t slot = static_cast<std::size_t>(staticFramesTotal_ % kDeltaWindowFrames);
            float* cepSlot = cepstralHist_.data() + (slot * kWakeCepstralCoeffs);
            for (std::size_t k = 0; k < kWakeCepstralCoeffs; ++k) {
                double acc = 0.0;
                const float* row = dctMatrix_.data() + (k * kWakeNumMelBins);
                for (std::size_t m = 0; m < kWakeNumMelBins; ++m) {
                    acc += static_cast<double>(row[m]) * static_cast<double>(mel40[m]);
                }
                const float val = static_cast<float>(acc);
                if (!std::isfinite(val)) {
                    return VoxWakeError::InternalError;
                }
                cepSlot[k] = val;
            }
            summary.logEnergy = cepSlot[0];
            summaryHist_[slot] = summary;
            ++staticFramesTotal_;

            // Once 3 frames exist ([0, 1, 2]), frame t = staticFramesTotal_ - 3 has
            // exact N=2 look-ahead (20 ms) available; startup left edge clamps to frame 0.
            if (staticFramesTotal_ >= (kWakeDeltaRadius + 1)) {
                const uint64_t centerGlobal = staticFramesTotal_ - 1U - kWakeDeltaRadius;
                const auto slotAt = [](uint64_t idx) noexcept -> std::size_t {
                    return static_cast<std::size_t>(idx % kDeltaWindowFrames);
                };
                const uint64_t gm2 = (centerGlobal >= 2U) ? (centerGlobal - 2U) : 0U;
                const uint64_t gm1 = (centerGlobal >= 1U) ? (centerGlobal - 1U) : 0U;
                const uint64_t gp1 = centerGlobal + 1U;
                const uint64_t gp2 = centerGlobal + 2U;
                emitFeatureAtHistoryIndexLocked(
                    slotAt(gm2),
                    slotAt(gm1),
                    slotAt(centerGlobal),
                    slotAt(gp1),
                    slotAt(gp2),
                    outFeatures,
                    outFramesEmitted,
                    maxOutFrames
                );
            }
        }

        offset += chunkSamples;
    }

    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordFeatures::flushTrailing(
    float* outFeatures,
    std::size_t maxOutFrames,
    std::size_t& outFramesEmitted
) {
    outFramesEmitted = 0;
    if (!initialized_) {
        return VoxWakeError::NotInitialized;
    }
    if (maxOutFrames > 0 && outFeatures == nullptr) {
        return VoxWakeError::InvalidBuffer;
    }
    if (emittedFrames_ >= staticFramesTotal_) {
        return VoxWakeError::None;
    }

    const uint64_t lastStatic = staticFramesTotal_ - 1U;
    const auto slotAt = [](uint64_t idx) noexcept -> std::size_t {
        return static_cast<std::size_t>(idx % kDeltaWindowFrames);
    };

    while (emittedFrames_ < staticFramesTotal_) {
        const uint64_t t = emittedFrames_;
        const uint64_t gm2 = (t >= 2U) ? (t - 2U) : 0U;
        const uint64_t gm1 = (t >= 1U) ? (t - 1U) : 0U;
        const uint64_t gp1 = std::min<uint64_t>(t + 1U, lastStatic);
        const uint64_t gp2 = std::min<uint64_t>(t + 2U, lastStatic);
        emitFeatureAtHistoryIndexLocked(
            slotAt(gm2),
            slotAt(gm1),
            slotAt(t),
            slotAt(gp1),
            slotAt(gp2),
            outFeatures,
            outFramesEmitted,
            maxOutFrames
        );
    }
    return VoxWakeError::None;
}

bool VoxWakeWordFeatures::copyRecentWindowWithCms(
    std::size_t requestedFrames,
    float* outNormalized,
    std::size_t outCapacityFloats,
    VoxWakeFeatureFrameSummary* outAggregatedSummary
) const noexcept {
    if (!initialized_ || outNormalized == nullptr || requestedFrames == 0 ||
        requestedFrames > ringCount_) {
        return false;
    }
    if (outCapacityFloats < requestedFrames * kWakeFeatureDim) {
        return false;
    }

    // Ring stores frames chronologically; oldest available is (head + cap - ringCount_) % cap.
    const std::size_t oldest = (ringHead_ + kWakeFeatureRingFrames - ringCount_) % kWakeFeatureRingFrames;
    const std::size_t startOffsetInAvailable = ringCount_ - requestedFrames;

    double mean[kWakeFeatureDim]{};
    double sumSpeechRatio = 0.0;
    double sumHighRatio = 0.0;
    double sumFlatness = 0.0;
    double sumLogEnergy = 0.0;

    for (std::size_t t = 0; t < requestedFrames; ++t) {
        const std::size_t ringIdx = (oldest + startOffsetInAvailable + t) % kWakeFeatureRingFrames;
        const float* src = featureRing_.data() + (ringIdx * kWakeFeatureDim);
        float* dst = outNormalized + (t * kWakeFeatureDim);
        for (std::size_t d = 0; d < kWakeFeatureDim; ++d) {
            const float v = src[d];
            if (!std::isfinite(v)) {
                return false;
            }
            dst[d] = v;
            mean[d] += static_cast<double>(v);
        }
        const auto& s = summaryRing_[ringIdx];
        sumLogEnergy += static_cast<double>(s.logEnergy);
        sumSpeechRatio += static_cast<double>(s.speechBandRatio);
        sumHighRatio += static_cast<double>(s.highBandRatio);
        sumFlatness += static_cast<double>(s.spectralFlatness);
    }

    const double invN = 1.0 / static_cast<double>(requestedFrames);
    for (std::size_t d = 0; d < kWakeFeatureDim; ++d) {
        mean[d] *= invN;
    }

    for (std::size_t t = 0; t < requestedFrames; ++t) {
        float* dst = outNormalized + (t * kWakeFeatureDim);
        for (std::size_t d = 0; d < kWakeFeatureDim; ++d) {
            dst[d] = static_cast<float>(static_cast<double>(dst[d]) - mean[d]);
        }
    }

    if (outAggregatedSummary != nullptr) {
        outAggregatedSummary->logEnergy = static_cast<float>(sumLogEnergy * invN);
        outAggregatedSummary->speechBandRatio = static_cast<float>(sumSpeechRatio * invN);
        outAggregatedSummary->highBandRatio = static_cast<float>(sumHighRatio * invN);
        outAggregatedSummary->spectralFlatness = static_cast<float>(sumFlatness * invN);
    }
    return true;
}

std::size_t VoxWakeWordFeatures::preallocatedBytes() const noexcept {
    const std::size_t ownBytes =
        dctMatrix_.capacity() * sizeof(float) +
        melScratch_.capacity() * sizeof(float) +
        tempFeat30_.capacity() * sizeof(float) +
        cepstralHist_.capacity() * sizeof(float) +
        summaryHist_.capacity() * sizeof(VoxWakeFeatureFrameSummary) +
        featureRing_.capacity() * sizeof(float) +
        summaryRing_.capacity() * sizeof(VoxWakeFeatureFrameSummary);
    return ownBytes + frontend_.getDiagnostics().preallocatedBytes;
}

void VoxWakeWordFeatures::buildDctMatrixAndMelBandMap() {
    const double invSqrtM = std::sqrt(1.0 / static_cast<double>(kWakeNumMelBins));
    const double sqrt2OverM = std::sqrt(2.0 / static_cast<double>(kWakeNumMelBins));

    for (std::size_t k = 0; k < kWakeCepstralCoeffs; ++k) {
        const double scale = (k == 0) ? invSqrtM : sqrt2OverM;
        float* row = dctMatrix_.data() + (k * kWakeNumMelBins);
        for (std::size_t m = 0; m < kWakeNumMelBins; ++m) {
            const double angle =
                (kPiD * static_cast<double>(k) * (static_cast<double>(m) + 0.5)) /
                static_cast<double>(kWakeNumMelBins);
            row[m] = static_cast<float>(scale * std::cos(angle));
        }
    }

    // Map Mel bin centers to speech band [300 Hz .. 3400 Hz] cleanly.
    const double melLow = hzToMelHtk(0.0);
    const double melHigh = hzToMelHtk(static_cast<double>(kWakeSampleRateHz) * 0.5);
    std::size_t firstSpeech = kWakeNumMelBins;
    std::size_t lastSpeech = 0;
    for (std::size_t m = 0; m < kWakeNumMelBins; ++m) {
        const double ratio = static_cast<double>(m + 1) / static_cast<double>(kWakeNumMelBins + 1);
        const double centerHz = melToHzHtk(melLow + ratio * (melHigh - melLow));
        if (centerHz >= 300.0 && centerHz <= 3400.0) {
            firstSpeech = std::min(firstSpeech, m);
            lastSpeech = std::max(lastSpeech, m);
        }
    }
    if (firstSpeech <= lastSpeech) {
        speechLowMelBin_ = firstSpeech;
        speechHighMelBin_ = lastSpeech;
    } else {
        speechLowMelBin_ = 4;
        speechHighMelBin_ = 28;
    }
    (void)kPiF;
}

void VoxWakeWordFeatures::resetRingAndHistoryLocked() noexcept {
    std::fill(melScratch_.begin(), melScratch_.end(), 0.0f);
    std::fill(tempFeat30_.begin(), tempFeat30_.end(), 0.0f);
    std::fill(cepstralHist_.begin(), cepstralHist_.end(), 0.0f);
    std::fill(summaryHist_.begin(), summaryHist_.end(), VoxWakeFeatureFrameSummary{});
    std::fill(featureRing_.begin(), featureRing_.end(), 0.0f);
    std::fill(summaryRing_.begin(), summaryRing_.end(), VoxWakeFeatureFrameSummary{});
    staticFramesTotal_ = 0;
    emittedFrames_ = 0;
    ringHead_ = 0;
    ringCount_ = 0;
}

void VoxWakeWordFeatures::releaseBuffersLocked() noexcept {
    resetRingAndHistoryLocked();
    auto wipeFloat = [](std::vector<float>& v) noexcept {
        std::fill(v.begin(), v.end(), 0.0f);
        std::vector<float>().swap(v);
    };
    wipeFloat(dctMatrix_);
    wipeFloat(melScratch_);
    wipeFloat(tempFeat30_);
    wipeFloat(cepstralHist_);
    std::fill(summaryHist_.begin(), summaryHist_.end(), VoxWakeFeatureFrameSummary{});
    std::vector<VoxWakeFeatureFrameSummary>().swap(summaryHist_);
    wipeFloat(featureRing_);
    std::fill(summaryRing_.begin(), summaryRing_.end(), VoxWakeFeatureFrameSummary{});
    std::vector<VoxWakeFeatureFrameSummary>().swap(summaryRing_);
}

void VoxWakeWordFeatures::ingestSingleMelFrameLocked(
    const float* mel40,
    VoxWakeFeatureFrameSummary& outSummary
) noexcept {
    constexpr double kLinEps = 1.0e-12;
    double totalEnergy = 0.0;
    double speechEnergy = 0.0;
    double highEnergy = 0.0;
    double speechLogSum = 0.0;
    std::size_t speechBins = 0;

    for (std::size_t m = 0; m < kWakeNumMelBins; ++m) {
        const double lin = std::max(0.0, std::exp(static_cast<double>(mel40[m])) -
                                             static_cast<double>(logFloorEpsilon_));
        totalEnergy += lin;
        if (m >= speechLowMelBin_ && m <= speechHighMelBin_) {
            speechEnergy += lin;
            speechLogSum += std::log(lin + kLinEps);
            ++speechBins;
        } else if (m > speechHighMelBin_) {
            highEnergy += lin;
        }
    }

    outSummary.speechBandRatio = static_cast<float>(speechEnergy / std::max(totalEnergy, kLinEps));
    outSummary.highBandRatio = static_cast<float>(highEnergy / std::max(totalEnergy, kLinEps));

    if (speechBins > 0 && speechEnergy > kLinEps) {
        const double geoMean = std::exp(speechLogSum / static_cast<double>(speechBins));
        const double arithMean = speechEnergy / static_cast<double>(speechBins);
        outSummary.spectralFlatness = static_cast<float>(std::clamp(geoMean / std::max(arithMean, kLinEps), 0.0, 1.0));
    } else {
        outSummary.spectralFlatness = 1.0f;
    }
}

void VoxWakeWordFeatures::emitFeatureAtHistoryIndexLocked(
    std::size_t histPosMinus2,
    std::size_t histPosMinus1,
    std::size_t histPos0,
    std::size_t histPosPlus1,
    std::size_t histPosPlus2,
    float* optionalOut,
    std::size_t& outIndex,
    std::size_t maxOutFrames
) noexcept {
    const float* cm2 = cepstralHist_.data() + (histPosMinus2 * kWakeCepstralCoeffs);
    const float* cm1 = cepstralHist_.data() + (histPosMinus1 * kWakeCepstralCoeffs);
    const float* c0 = cepstralHist_.data() + (histPos0 * kWakeCepstralCoeffs);
    const float* cp1 = cepstralHist_.data() + (histPosPlus1 * kWakeCepstralCoeffs);
    const float* cp2 = cepstralHist_.data() + (histPosPlus2 * kWakeCepstralCoeffs);

    // Pack [c1..c15, delta_c1..delta_c15] using symmetric N=2 regression (denom = 2*(1^2+2^2) = 10).
    for (std::size_t i = 0; i < kWakeStaticUsedDims; ++i) {
        const std::size_t k = i + 1;
        tempFeat30_[i] = c0[k];
        const float delta = ((cp1[k] - cm1[k]) + 2.0f * (cp2[k] - cm2[k])) * 0.1f;
        tempFeat30_[kWakeStaticUsedDims + i] = delta;
    }

    pushRingFrameLocked(tempFeat30_.data(), summaryHist_[histPos0]);
    if (optionalOut != nullptr && outIndex < maxOutFrames) {
        float* dst = optionalOut + (outIndex * kWakeFeatureDim);
        std::copy_n(tempFeat30_.data(), kWakeFeatureDim, dst);
        ++outIndex;
    }
    ++emittedFrames_;
}

void VoxWakeWordFeatures::pushRingFrameLocked(
    const float* feat30,
    const VoxWakeFeatureFrameSummary& summary
) noexcept {
    float* dst = featureRing_.data() + (ringHead_ * kWakeFeatureDim);
    std::copy_n(feat30, kWakeFeatureDim, dst);
    summaryRing_[ringHead_] = summary;
    ringHead_ = (ringHead_ + 1) % kWakeFeatureRingFrames;
    if (ringCount_ < kWakeFeatureRingFrames) {
        ++ringCount_;
    }
}

}  // namespace vox::wakeword
