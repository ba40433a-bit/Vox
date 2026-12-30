#ifndef VOX_WAKE_WORD_TEMPLATES_H
#define VOX_WAKE_WORD_TEMPLATES_H

#include "VoxWakeWordConfig.h"

#include <cstddef>
#include <string>
#include <vector>

namespace vox::wakeword {

/**
 * Immutable feature-sequence template for Stage-2 bounded subsequence DTW.
 * Contains 30-dim CMS-normalized [c1..c15, delta_c1..delta_c15] frames only (zero PCM).
 */
struct VoxWakeTemplate {
    VoxWakePhraseId phraseId = VoxWakePhraseId::None;
    bool isNegativeConfusable = false;
    std::size_t frameCount = 0;
    std::vector<float> features;  // [frameCount * kWakeFeatureDim]
    std::string label;

    bool isValid() const noexcept;
};

struct VoxWakeLocalEvalMetrics {
    float falseRejectRate = 1.0f;
    float falseAcceptRate = 1.0f;
    float minPositiveNegativeMargin = 0.0f;

    bool passedThresholds() const noexcept;
};

/**
 * Template-bank manager separating uncalibrated production default state
 * (NOT_CALIBRATED) from explicit Phase 4D validated medoid banks, local user-recorded
 * calibration banks (TestTemplatesOnly until independently verified), and isolated
 * automated test fixtures.
 */
class VoxWakeWordTemplateBank final {
public:
    VoxWakeWordTemplateBank() = default;

    void clear() noexcept;

    VoxWakeCalibrationStatus calibrationStatus() const noexcept { return calibrationStatus_; }
    bool isProductionReady() const noexcept {
        return calibrationStatus_ == VoxWakeCalibrationStatus::Validated && !positiveTemplates_.empty();
    }
    bool isEvaluationAllowed() const noexcept {
        return (calibrationStatus_ == VoxWakeCalibrationStatus::Validated ||
                calibrationStatus_ == VoxWakeCalibrationStatus::TestTemplatesOnly) &&
               !positiveTemplates_.empty();
    }

    /**
     * Installs an isolated automated-test template fixture.
     * Sets calibration status to TestTemplatesOnly (never Validated).
     */
    VoxWakeError installTestTemplateForTesting(const VoxWakeTemplate& tmpl);

    /**
     * Installs a bounded bank of user-recorded templates that passed local FAR/FRR
     * checks. Strictly sets calibration status to TestTemplatesOnly (NEVER Validated),
     * because local single-speaker self-evaluation does not prove independent
     * multi-speaker production accuracy.
     */
    VoxWakeError installLocalCalibratedTemplateBank(
        const std::vector<VoxWakeTemplate>& templates,
        const VoxWakeLocalEvalMetrics& metrics
    );

    /**
     * Reserved entry point for future Phase 4D human-validated medoid template banks.
     * Rejects empty banks, non-canonical phrase IDs, or non-finite values.
     */
    VoxWakeError installValidatedTemplateBank(const std::vector<VoxWakeTemplate>& templates);

    std::size_t positiveCount() const noexcept { return positiveTemplates_.size(); }
    std::size_t negativeCount() const noexcept { return negativeTemplates_.size(); }

    const std::vector<VoxWakeTemplate>& positiveTemplates() const noexcept {
        return positiveTemplates_;
    }
    const std::vector<VoxWakeTemplate>& negativeConfusableTemplates() const noexcept {
        return negativeTemplates_;
    }

    /**
     * Enforces canonical phrase allowlist ("Hey Vox" only).
     * Unapproved phrases ("Okay Vox", "Vox Listen") and hard negatives
     * ("Hey Box", "Hey Fox", "Okay Box", etc.) map to VoxWakePhraseId::None.
     */
    static bool isForbiddenHardNegativeToken(const char* utf8LowerOrMixed) noexcept;
    static VoxWakePhraseId phraseIdFromOrdinal(int32_t ordinal) noexcept;

private:
    VoxWakeCalibrationStatus calibrationStatus_ = VoxWakeCalibrationStatus::NotCalibrated;
    std::vector<VoxWakeTemplate> positiveTemplates_;
    std::vector<VoxWakeTemplate> negativeTemplates_;
};

}  // namespace vox::wakeword

#endif  // VOX_WAKE_WORD_TEMPLATES_H
