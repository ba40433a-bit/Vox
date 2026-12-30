package com.vox.assistant.ol.wake

/**
 * Data models for the user-controlled OL Wake-Word recording & calibration workflow.
 *
 * Strictly aligned with `app/src/main/cpp/wakeword/VoxWakeWordConfig.h` geometry:
 * - 16 kHz mono PCM16, 400-sample frame (25 ms), 160-sample hop (10 ms)
 * - 30-dim CMS-normalized features [c1..c15, delta_c1..delta_c15]
 * - Phrase duration bounds: 30..140 frames (300..1400 ms)
 * - Hard-negative margin: >= 0.06f
 * - Max 16 positive + 16 negative templates per bank.
 *
 * IMPORTANT: Local calibration evaluation NEVER fabricates templates and NEVER
 * forces the native C++ wake-word engine to `VALIDATED` automatically. Native
 * always-listening remains strictly gated on a validated native template bank.
 */
enum class WakeCalibrationTarget(
    val ordinalCode: Int,
    val label: String,
    val isHardNegative: Boolean
) {
    HEY_VOX(0, "Hey Vox", false),
    HARD_NEGATIVE(-1, "Hard Negative (e.g. Hey Box / Hey Fox)", true)
}

enum class WakeRecordingCondition(val label: String) {
    QUIET_NEAR("Quiet (near mic)"),
    QUIET_MID("Quiet (arm's length)"),
    NOISY("Background noise"),
    FAST("Fast speech"),
    SLOW("Slow deliberate speech")
}

enum class WakeCalibrationStage(val label: String) {
    NOT_CALIBRATED("Not calibrated"),
    COLLECTING("Collecting recordings"),
    FAILED_QUALITY("Failed FAR/FRR quality checks"),
    EVALUATED_READY_FOR_NATIVE("Evaluated — awaiting native bank install"),
    INVALIDATED("Invalidated — re-record required")
}

data class WakeSampleQuality(
    val durationMs: Int,
    val frameCount: Int,
    val rms: Float,
    val snrDbEstimate: Float,
    val clippedRatio: Float,
    val absDcOffset: Float,
    val passed: Boolean,
    val failureReason: String? = null
)

data class WakeRecordedSampleMeta(
    val id: String,
    val target: WakeCalibrationTarget,
    val condition: WakeRecordingCondition,
    val recordedEpochMs: Long,
    val frameCount: Int,
    val rms: Float,
    val snrDbEstimate: Float
)

data class WakeCalibrationEvaluation(
    val evaluatedEpochMs: Long,
    val positiveCount: Int,
    val negativeCount: Int,
    val falseRejectRate: Float,
    val falseAcceptRate: Float,
    val minPositiveNegativeMargin: Float,
    val passedThresholds: Boolean,
    val summary: String
)

data class WakeCalibrationSummary(
    val status: WakeCalibrationStage = WakeCalibrationStage.NOT_CALIBRATED,
    val positiveSampleCount: Int = 0,
    val negativeSampleCount: Int = 0,
    val perTargetCounts: Map<WakeCalibrationTarget, Int> = emptyMap(),
    val lastEvaluation: WakeCalibrationEvaluation? = null,
    val samples: List<WakeRecordedSampleMeta> = emptyList()
)

sealed class WakeCalibrationCaptureResult {
    data class Accepted(
        val meta: WakeRecordedSampleMeta,
        val quality: WakeSampleQuality,
        val updatedSummary: WakeCalibrationSummary
    ) : WakeCalibrationCaptureResult()

    data class Rejected(
        val reason: String,
        val quality: WakeSampleQuality? = null
    ) : WakeCalibrationCaptureResult()
}
