package com.vox.assistant.ol.auth

import java.util.Arrays

/**
 * Sensitivity tier for voice-initiated actions.
 *
 * [SENSITIVE] actions always require an explicit additional confirmation
 * or Android device-credential confirmation beyond voice verification.
 */
enum class CommandSensitivity {
    STANDARD,
    SENSITIVE
}

enum class QualityRejectionReason {
    EMPTY_OR_TOO_SHORT,
    TOO_LONG,
    UNSUPPORTED_SAMPLE_RATE,
    SILENT_OR_TOO_QUIET,
    EXCESSIVE_CLIPPING,
    DC_OFFSET_CORRUPTED,
    EXCESSIVE_NOISE
}

sealed interface QualityCheckResult {
    data class Accepted(
        val durationSeconds: Float,
        val rms: Float,
        val estimatedSnrDb: Float,
        val clippedRatio: Float,
        val activeSpeechRatio: Float
    ) : QualityCheckResult

    data class Rejected(
        val reason: QualityRejectionReason,
        val detail: String
    ) : QualityCheckResult
}

/**
 * Honest metadata contract describing the expected pretrained speaker-verification model.
 */
data class SpeakerModelSpec(
    val modelId: String,
    val displayName: String,
    val version: String,
    val architecture: String,
    val codeLicense: String,
    val checkpointLicenseNote: String,
    val sampleRateHz: Int,
    val featureType: String,
    val embeddingDimension: Int,
    val approximateFp32SizeMb: Float,
    val approximateInt8SizeMb: Float,
    val expectedFileName: String,
    val expectedSha256: String? = null,
    val isWeightsBundled: Boolean = false
)

sealed interface EmbeddingExtractionResult {
    data class Success(
        val embedding: FloatArray,
        val latencyMs: Float
    ) : EmbeddingExtractionResult {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is Success) return false
            return latencyMs == other.latencyMs && embedding.contentEquals(other.embedding)
        }

        override fun hashCode(): Int = 31 * embedding.contentHashCode() + latencyMs.hashCode()

        // Redact embedding values so biometric vectors are never accidentally logged.
        override fun toString(): String =
            "Success(embeddingDim=${embedding.size}, latencyMs=$latencyMs)"
    }

    data class ModelNotProvisioned(val reason: String) : EmbeddingExtractionResult
    data class InvalidAudio(val reason: String) : EmbeddingExtractionResult
    data class Failed(val reason: String) : EmbeddingExtractionResult
}

/**
 * Encrypted owner speaker identity representation.
 * Never holds raw enrollment audio and redacts embedding contents in [toString].
 */
data class VoxSpeakerProfile(
    val profileId: String,
    val schemaVersion: Int,
    val modelId: String,
    val modelVersion: String,
    val embeddingDim: Int,
    val enrolledSampleCount: Int,
    val consistencyScore: Float,
    val createdAtEpochMs: Long,
    val l2NormalizedEmbedding: FloatArray
) {
    fun wipe() {
        Arrays.fill(l2NormalizedEmbedding, 0f)
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is VoxSpeakerProfile) return false
        return profileId == other.profileId &&
            schemaVersion == other.schemaVersion &&
            modelId == other.modelId &&
            modelVersion == other.modelVersion &&
            embeddingDim == other.embeddingDim &&
            enrolledSampleCount == other.enrolledSampleCount &&
            consistencyScore == other.consistencyScore &&
            createdAtEpochMs == other.createdAtEpochMs &&
            l2NormalizedEmbedding.contentEquals(other.l2NormalizedEmbedding)
    }

    override fun hashCode(): Int {
        var result = profileId.hashCode()
        result = 31 * result + schemaVersion
        result = 31 * result + modelId.hashCode()
        result = 31 * result + modelVersion.hashCode()
        result = 31 * result + embeddingDim
        result = 31 * result + enrolledSampleCount
        result = 31 * result + consistencyScore.hashCode()
        result = 31 * result + createdAtEpochMs.hashCode()
        result = 31 * result + l2NormalizedEmbedding.contentHashCode()
        return result
    }

    // Never expose biometric embedding vectors in logs or stack traces.
    override fun toString(): String =
        "VoxSpeakerProfile(id=$profileId, schema=$schemaVersion, model=$modelId@$modelVersion, " +
            "dim=$embeddingDim, samples=$enrolledSampleCount, createdAt=$createdAtEpochMs)"
}

sealed interface ProfileLoadResult {
    data class Loaded(val profile: VoxSpeakerProfile) : ProfileLoadResult
    data object NotEnrolled : ProfileLoadResult
    data class Corrupted(val reason: String) : ProfileLoadResult
}

sealed interface EnrollmentState {
    data object Idle : EnrollmentState
    data class InProgress(
        val acceptedSamples: Int,
        val requiredSamples: Int
    ) : EnrollmentState

    data class Completed(
        val sampleCount: Int,
        val consistencyScore: Float
    ) : EnrollmentState

    data object Cancelled : EnrollmentState
    data class Failed(val reason: String) : EnrollmentState
}

sealed interface EnrollmentSampleResult {
    data class Accepted(
        val acceptedSamples: Int,
        val requiredSamples: Int,
        val consistencyWithPrevious: Float?
    ) : EnrollmentSampleResult

    data class Rejected(
        val reason: String,
        val acceptedSamples: Int,
        val requiredSamples: Int
    ) : EnrollmentSampleResult
}

sealed interface EnrollmentCompletionResult {
    data class Success(
        val profileId: String,
        val sampleCount: Int,
        val consistencyScore: Float
    ) : EnrollmentCompletionResult

    data class Failed(val reason: String) : EnrollmentCompletionResult
}

enum class SpoofCheckStatus {
    PASS,
    REJECTED,
    UNCERTAIN
}

data class SpoofCheckResult(
    val status: SpoofCheckStatus,
    val reason: String,
    val replayCorrelation: Float = 0f,
    val highFreqEnergyRatio: Float = -1f,
    val challengeVerified: Boolean = false
)

sealed interface VerificationDecision {
    data class Verified(
        val score: Float,
        val threshold: Float,
        val latencyMs: Float
    ) : VerificationDecision

    data class Rejected(
        val score: Float,
        val threshold: Float,
        val reason: String,
        val latencyMs: Float
    ) : VerificationDecision

    data class Uncertain(
        val score: Float,
        val threshold: Float,
        val reason: String,
        val latencyMs: Float
    ) : VerificationDecision

    data class ModelUnavailable(val reason: String) : VerificationDecision
    data object ProfileMissing : VerificationDecision
    data class ProfileCorrupted(val reason: String) : VerificationDecision
    data class QualityRejected(
        val reason: QualityRejectionReason,
        val detail: String
    ) : VerificationDecision
}

data class AudioChallenge(
    val challengeId: String,
    val challengePhrase: String,
    val nonceHex: String,
    val issuedAtEpochMs: Long,
    val expiresAtEpochMs: Long
)

sealed interface AuthenticationOutcome {
    data class Authorized(
        val sensitivity: CommandSensitivity,
        val verificationScore: Float,
        val verificationLatencyMs: Float,
        val additionalConfirmationVerified: Boolean
    ) : AuthenticationOutcome

    data class ConfirmationRequired(
        val sensitivity: CommandSensitivity,
        val reason: String,
        val verificationScore: Float
    ) : AuthenticationOutcome

    data class Denied(
        val code: DenialCode,
        val reason: String
    ) : AuthenticationOutcome
}

enum class DenialCode {
    AUDIO_MISSING,
    QUALITY_REJECTED,
    MODEL_UNAVAILABLE,
    PROFILE_MISSING,
    PROFILE_CORRUPTED,
    SPEAKER_REJECTED,
    SPEAKER_UNCERTAIN,
    SPOOF_REJECTED,
    SPOOF_UNCERTAIN,
    SENSITIVE_CONFIRMATION_REQUIRED,
    INVALID_OR_EXPIRED_TOKEN
}

/**
 * Single-use, short-lived authorization capability minted exclusively by
 * [VoxAuthorizationGate] and bound to a SHA-256 hash of one normalized command.
 */
class AuthorizationToken internal constructor(
    internal val tokenId: String,
    internal val normalizedCommandHash: String,
    internal val issuedAtNanos: Long,
    internal val expiresAtNanos: Long,
    val sensitivity: CommandSensitivity,
    val additionalConfirmationVerified: Boolean,
    internal val actionPlanDigest: String = ""
)
