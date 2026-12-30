#include "VoxWakeWordTemplates.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace vox::wakeword {

namespace {

bool equalsAsciiCaseInsensitiveTrimmed(const char* input, const char* targetLower) noexcept {
    if (input == nullptr || targetLower == nullptr) {
        return false;
    }
    while (*input != '\0' && std::isspace(static_cast<unsigned char>(*input)) != 0) {
        ++input;
    }
    std::size_t len = std::strlen(input);
    while (len > 0 && std::isspace(static_cast<unsigned char>(input[len - 1])) != 0) {
        --len;
    }
    const std::size_t targetLen = std::strlen(targetLower);
    if (len != targetLen) {
        return false;
    }
    for (std::size_t i = 0; i < len; ++i) {
        const char ch = static_cast<char>(std::tolower(static_cast<unsigned char>(input[i])));
        if (ch != targetLower[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool VoxWakeTemplate::isValid() const noexcept {
    if (frameCount < kWakeMinPhraseFrames || frameCount > kWakeMaxPhraseFrames) {
        return false;
    }
    if (features.size() != frameCount * kWakeFeatureDim) {
        return false;
    }
    if (!isNegativeConfusable &&
        phraseId != VoxWakePhraseId::HeyVox) {
        return false;
    }
    if (!label.empty() && VoxWakeWordTemplateBank::isForbiddenHardNegativeToken(label.c_str()) &&
        !isNegativeConfusable) {
        return false;
    }
    for (float v : features) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

void VoxWakeWordTemplateBank::clear() noexcept {
    for (auto& t : positiveTemplates_) {
        std::fill(t.features.begin(), t.features.end(), 0.0f);
    }
    for (auto& t : negativeTemplates_) {
        std::fill(t.features.begin(), t.features.end(), 0.0f);
    }
    positiveTemplates_.clear();
    negativeTemplates_.clear();
    calibrationStatus_ = VoxWakeCalibrationStatus::NotCalibrated;
}

VoxWakeError VoxWakeWordTemplateBank::installTestTemplateForTesting(const VoxWakeTemplate& tmpl) {
    if (!tmpl.isValid()) {
        return VoxWakeError::InvalidConfig;
    }
    if (tmpl.isNegativeConfusable) {
        if (negativeTemplates_.size() >= kWakeMaxTemplatesPerBank) {
            return VoxWakeError::InvalidConfig;
        }
        negativeTemplates_.push_back(tmpl);
    } else {
        if (positiveTemplates_.size() >= kWakeMaxTemplatesPerBank) {
            return VoxWakeError::InvalidConfig;
        }
        positiveTemplates_.push_back(tmpl);
    }
    calibrationStatus_ = VoxWakeCalibrationStatus::TestTemplatesOnly;
    return VoxWakeError::None;
}

bool VoxWakeLocalEvalMetrics::passedThresholds() const noexcept {
    constexpr float kMaxFrr = 0.25f;
    constexpr float kMaxFar = 0.10f;
    constexpr float kMinMargin = 0.06f;
    return std::isfinite(falseRejectRate) &&
           std::isfinite(falseAcceptRate) &&
           std::isfinite(minPositiveNegativeMargin) &&
           falseRejectRate >= 0.0f && falseRejectRate <= kMaxFrr &&
           falseAcceptRate >= 0.0f && falseAcceptRate <= kMaxFar &&
           minPositiveNegativeMargin >= kMinMargin;
}

VoxWakeError VoxWakeWordTemplateBank::installLocalCalibratedTemplateBank(
    const std::vector<VoxWakeTemplate>& templates,
    const VoxWakeLocalEvalMetrics& metrics
) {
    if (!metrics.passedThresholds()) {
        return VoxWakeError::InvalidConfig;
    }
    if (templates.empty() || templates.size() > (kWakeMaxTemplatesPerBank * 2)) {
        return VoxWakeError::InvalidConfig;
    }

    std::vector<VoxWakeTemplate> nextPos;
    std::vector<VoxWakeTemplate> nextNeg;
    for (const auto& t : templates) {
        if (!t.isValid()) {
            return VoxWakeError::InvalidConfig;
        }
        if (t.isNegativeConfusable) {
            if (nextNeg.size() >= kWakeMaxTemplatesPerBank) {
                return VoxWakeError::InvalidConfig;
            }
            nextNeg.push_back(t);
        } else {
            if (nextPos.size() >= kWakeMaxTemplatesPerBank) {
                return VoxWakeError::InvalidConfig;
            }
            nextPos.push_back(t);
        }
    }
    // Local calibrated banks require both genuine positive and hard-negative templates.
    if (nextPos.empty() || nextNeg.empty()) {
        return VoxWakeError::InvalidConfig;
    }

    clear();
    positiveTemplates_ = std::move(nextPos);
    negativeTemplates_ = std::move(nextNeg);
    // Security rule: local self-evaluation NEVER marks the native engine Validated.
    calibrationStatus_ = VoxWakeCalibrationStatus::TestTemplatesOnly;
    return VoxWakeError::None;
}

VoxWakeError VoxWakeWordTemplateBank::installValidatedTemplateBank(
    const std::vector<VoxWakeTemplate>& templates
) {
    if (templates.empty() || templates.size() > (kWakeMaxTemplatesPerBank * 2)) {
        return VoxWakeError::InvalidConfig;
    }

    std::vector<VoxWakeTemplate> nextPos;
    std::vector<VoxWakeTemplate> nextNeg;
    for (const auto& t : templates) {
        if (!t.isValid()) {
            return VoxWakeError::InvalidConfig;
        }
        if (t.isNegativeConfusable) {
            if (nextNeg.size() >= kWakeMaxTemplatesPerBank) {
                return VoxWakeError::InvalidConfig;
            }
            nextNeg.push_back(t);
        } else {
            if (nextPos.size() >= kWakeMaxTemplatesPerBank) {
                return VoxWakeError::InvalidConfig;
            }
            nextPos.push_back(t);
        }
    }
    if (nextPos.empty()) {
        return VoxWakeError::InvalidConfig;
    }

    clear();
    positiveTemplates_ = std::move(nextPos);
    negativeTemplates_ = std::move(nextNeg);
    calibrationStatus_ = VoxWakeCalibrationStatus::Validated;
    return VoxWakeError::None;
}

bool VoxWakeWordTemplateBank::isForbiddenHardNegativeToken(const char* utf8LowerOrMixed) noexcept {
    static constexpr const char* kHardNegatives[] = {
        "hey box",
        "hey fox",
        "okay vox",
        "ok vox",
        "vox listen",
        "okay box",
        "ok box",
        "box listen",
        "a vox"
    };
    for (const char* neg : kHardNegatives) {
        if (equalsAsciiCaseInsensitiveTrimmed(utf8LowerOrMixed, neg)) {
            return true;
        }
    }
    return false;
}

VoxWakePhraseId VoxWakeWordTemplateBank::phraseIdFromOrdinal(int32_t ordinal) noexcept {
    switch (ordinal) {
        case 0:
            return VoxWakePhraseId::HeyVox;
        default:
            return VoxWakePhraseId::None;
    }
}

}  // namespace vox::wakeword
