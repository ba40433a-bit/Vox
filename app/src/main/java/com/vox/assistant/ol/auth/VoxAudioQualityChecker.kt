package com.vox.assistant.ol.auth

import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Configuration for acoustic quality gating prior to enrollment or speaker verification.
 */
data class AudioQualityConfig(
    val expectedSampleRateHz: Int = 16000,
    val minDurationSeconds: Float = 1.0f,
    val maxDurationSeconds: Float = 15.0f,
    val minRms: Float = 0.015f,
    val maxClippedRatio: Float = 0.015f,
    val maxDcOffset: Float = 0.10f,
    val minSnrDb: Float = 8.0f,
    val minActiveSpeechRatio: Float = 0.25f,
    val frameSamples: Int = 320 // 20 ms at 16 kHz
) {
    companion object {
        val ENROLLMENT_DEFAULT = AudioQualityConfig(
            minDurationSeconds = 1.2f,
            maxDurationSeconds = 12.0f,
            minRms = 0.02f,
            maxClippedRatio = 0.01f,
            maxDcOffset = 0.08f,
            minSnrDb = 11.0f,
            minActiveSpeechRatio = 0.35f
        )

        val VERIFICATION_DEFAULT = AudioQualityConfig(
            minDurationSeconds = 0.8f,
            maxDurationSeconds = 12.0f,
            minRms = 0.015f,
            maxClippedRatio = 0.015f,
            maxDcOffset = 0.10f,
            minSnrDb = 8.0f,
            minActiveSpeechRatio = 0.25f
        )
    }
}

/**
 * Pre-inference audio quality checker.
 * Rejects empty, short, silent, clipped, DC-corrupted, and excessively noisy samples.
 * Does not perform speaker verification and never logs raw audio samples.
 */
class VoxAudioQualityChecker(
    private val config: AudioQualityConfig = AudioQualityConfig.VERIFICATION_DEFAULT
) {
    fun evaluate(pcm16: ShortArray, sampleRateHz: Int): QualityCheckResult {
        if (sampleRateHz != config.expectedSampleRateHz) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.UNSUPPORTED_SAMPLE_RATE,
                detail = "Expected ${config.expectedSampleRateHz} Hz audio, received $sampleRateHz Hz."
            )
        }

        if (pcm16.isEmpty()) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.EMPTY_OR_TOO_SHORT,
                detail = "Audio sample is empty."
            )
        }

        val durationSec = pcm16.size.toFloat() / sampleRateHz.toFloat()
        if (durationSec < config.minDurationSeconds) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.EMPTY_OR_TOO_SHORT,
                detail = "Audio sample is too short (${formatTwoDecimals(durationSec)}s < ${formatTwoDecimals(config.minDurationSeconds)}s)."
            )
        }
        if (durationSec > config.maxDurationSeconds) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.TOO_LONG,
                detail = "Audio sample exceeds maximum duration (${formatTwoDecimals(config.maxDurationSeconds)}s)."
            )
        }

        var sum = 0.0
        var sumSq = 0.0
        var clippedCount = 0
        for (sample in pcm16) {
            val normalized = sample / 32768.0
            sum += normalized
            sumSq += normalized * normalized
            if (abs(sample.toInt()) >= CLIP_THRESHOLD_INT16) {
                clippedCount++
            }
        }

        val mean = (sum / pcm16.size).toFloat()
        if (abs(mean) > config.maxDcOffset) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.DC_OFFSET_CORRUPTED,
                detail = "Audio signal has excessive DC offset."
            )
        }

        val rms = sqrt(sumSq / pcm16.size).toFloat()
        if (!rms.isFinite() || rms < config.minRms) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.SILENT_OR_TOO_QUIET,
                detail = "Audio sample is silent or too quiet to verify."
            )
        }

        val clippedRatio = clippedCount.toFloat() / pcm16.size.toFloat()
        if (clippedRatio > config.maxClippedRatio) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.EXCESSIVE_CLIPPING,
                detail = "Audio sample is excessively clipped (${formatTwoDecimals(clippedRatio * 100f)}%)."
            )
        }

        // Frame-level RMS analysis for active speech ratio and robust noise-floor SNR estimate.
        val frameSize = config.frameSamples.coerceAtLeast(160)
        val frameCount = pcm16.size / frameSize
        if (frameCount < 4) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.EMPTY_OR_TOO_SHORT,
                detail = "Insufficient audio frames for quality evaluation."
            )
        }

        val frameRms = FloatArray(frameCount)
        for (f in 0 until frameCount) {
            val start = f * frameSize
            var fSumSq = 0.0
            for (i in start until start + frameSize) {
                val centered = (pcm16[i] / 32768.0) - mean
                fSumSq += centered * centered
            }
            frameRms[f] = sqrt(fSumSq / frameSize).toFloat()
        }

        val sorted = frameRms.copyOf().also { it.sort() }
        val noiseFloor = sorted[(frameCount * 0.15f).toInt().coerceIn(0, frameCount - 1)]
            .coerceAtLeast(1e-5f)
        val speechPeak = sorted[(frameCount * 0.90f).toInt().coerceIn(0, frameCount - 1)]
            .coerceAtLeast(1e-5f)

        val estimatedSnrDb = (20.0 * log10((speechPeak / noiseFloor).toDouble())).toFloat()
        val activityThreshold = maxOf(config.minRms * 0.9f, noiseFloor * 1.8f)
        var activeFrames = 0
        for (r in frameRms) {
            if (r >= activityThreshold) activeFrames++
        }
        val activeSpeechRatio = activeFrames.toFloat() / frameCount.toFloat()

        if (estimatedSnrDb < config.minSnrDb) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.EXCESSIVE_NOISE,
                detail = "Background noise is too high (SNR ${formatTwoDecimals(estimatedSnrDb)} dB < ${formatTwoDecimals(config.minSnrDb)} dB)."
            )
        }

        if (activeSpeechRatio < config.minActiveSpeechRatio) {
            return QualityCheckResult.Rejected(
                reason = QualityRejectionReason.SILENT_OR_TOO_QUIET,
                detail = "Insufficient active speech detected in sample."
            )
        }

        return QualityCheckResult.Accepted(
            durationSeconds = durationSec,
            rms = rms,
            estimatedSnrDb = estimatedSnrDb,
            clippedRatio = clippedRatio,
            activeSpeechRatio = activeSpeechRatio
        )
    }

    private fun formatTwoDecimals(value: Float): String =
        String.format(java.util.Locale.US, "%.2f", value)

    companion object {
        private const val CLIP_THRESHOLD_INT16: Int = 32440 // ~0.99 full scale
    }
}
