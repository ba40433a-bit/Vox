package com.vox.assistant.ol.auth

import java.util.UUID

data class EnrollmentConfig(
    val requiredSamples: Int = 3,
    val maxSamples: Int = 5,
    val minPairwiseConsistency: Float = 0.60f,
    val minMeanConsistency: Float = 0.65f
)

/**
 * Explicit user-initiated multi-sample owner voice enrollment controller.
 *
 * Guarantees:
 * - Never enrolls automatically; requires explicit `userConsent = true`.
 * - Runs speech-quality gating and replay/anti-spoofing checks before accepting samples.
 * - Uses [SpeakerEmbeddingProvider] for genuine embedding extraction (fails closed when
 *   model weights are not provisioned).
 * - Verifies pairwise consistency across samples so mixed speakers are rejected.
 * - Never stores raw enrollment recordings.
 * - Zeroes temporary in-memory embedding vectors on completion, cancellation, or error.
 */
class VoxVoiceEnrollment(
    private val embeddingProvider: SpeakerEmbeddingProvider,
    private val profileStore: VoxVoiceProfileStore,
    private val qualityChecker: VoxAudioQualityChecker = VoxAudioQualityChecker(AudioQualityConfig.ENROLLMENT_DEFAULT),
    private val antiSpoofing: VoxAntiSpoofing = VoxAntiSpoofing(),
    private val config: EnrollmentConfig = EnrollmentConfig(),
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    private val lock = Any()
    private val collectedEmbeddings = mutableListOf<FloatArray>()
    private var consentGranted = false
    private var state: EnrollmentState = EnrollmentState.Idle

    fun getState(): EnrollmentState = synchronized(lock) { state }

    fun startEnrollment(userConsent: Boolean): EnrollmentState = synchronized(lock) {
        clearCollectedLocked()
        if (!userConsent) {
            consentGranted = false
            state = EnrollmentState.Failed("Explicit user consent is required to start voice enrollment.")
            return@synchronized state
        }
        if (!embeddingProvider.isModelAvailable()) {
            consentGranted = false
            state = EnrollmentState.Failed(
                "Speaker verification model (${embeddingProvider.modelSpec.expectedFileName}) is not provisioned."
            )
            return@synchronized state
        }
        consentGranted = true
        state = EnrollmentState.InProgress(acceptedSamples = 0, requiredSamples = config.requiredSamples)
        state
    }

    fun submitSample(pcm16: ShortArray, sampleRateHz: Int): EnrollmentSampleResult = synchronized(lock) {
        if (!consentGranted || state !is EnrollmentState.InProgress) {
            return@synchronized EnrollmentSampleResult.Rejected(
                reason = "No consented enrollment session is active.",
                acceptedSamples = collectedEmbeddings.size,
                requiredSamples = config.requiredSamples
            )
        }
        if (collectedEmbeddings.size >= config.maxSamples) {
            return@synchronized EnrollmentSampleResult.Rejected(
                reason = "Maximum enrollment sample limit reached. Finalize or cancel enrollment.",
                acceptedSamples = collectedEmbeddings.size,
                requiredSamples = config.requiredSamples
            )
        }

        // 1. Acoustic quality gating.
        when (val quality = qualityChecker.evaluate(pcm16, sampleRateHz)) {
            is QualityCheckResult.Rejected -> {
                return@synchronized EnrollmentSampleResult.Rejected(
                    reason = quality.detail,
                    acceptedSamples = collectedEmbeddings.size,
                    requiredSamples = config.requiredSamples
                )
            }
            is QualityCheckResult.Accepted -> Unit
        }

        // 2. Anti-replay / anti-spoofing gate (fail closed on REJECTED or UNCERTAIN).
        val spoof = antiSpoofing.evaluate(
            pcm16 = pcm16,
            sampleRateHz = sampleRateHz,
            requireChallenge = false,
            recordAcceptedFingerprint = true
        )
        if (spoof.status != SpoofCheckStatus.PASS) {
            return@synchronized EnrollmentSampleResult.Rejected(
                reason = "Enrollment sample rejected by integrity check: ${spoof.reason}",
                acceptedSamples = collectedEmbeddings.size,
                requiredSamples = config.requiredSamples
            )
        }

        // 3. Real embedding extraction.
        val extraction = embeddingProvider.extractEmbedding(pcm16, sampleRateHz)
        val rawEmbedding = when (extraction) {
            is EmbeddingExtractionResult.Success -> extraction.embedding
            is EmbeddingExtractionResult.ModelNotProvisioned -> {
                clearCollectedLocked()
                consentGranted = false
                state = EnrollmentState.Failed(extraction.reason)
                return@synchronized EnrollmentSampleResult.Rejected(
                    reason = extraction.reason,
                    acceptedSamples = 0,
                    requiredSamples = config.requiredSamples
                )
            }
            is EmbeddingExtractionResult.InvalidAudio -> {
                return@synchronized EnrollmentSampleResult.Rejected(
                    reason = extraction.reason,
                    acceptedSamples = collectedEmbeddings.size,
                    requiredSamples = config.requiredSamples
                )
            }
            is EmbeddingExtractionResult.Failed -> {
                return@synchronized EnrollmentSampleResult.Rejected(
                    reason = extraction.reason,
                    acceptedSamples = collectedEmbeddings.size,
                    requiredSamples = config.requiredSamples
                )
            }
        }

        val normalized = try {
            VoxSpeakerMath.l2Normalize(rawEmbedding)
        } finally {
            VoxSpeakerMath.wipe(rawEmbedding)
        }

        if (normalized == null || normalized.size != embeddingProvider.modelSpec.embeddingDimension) {
            VoxSpeakerMath.wipe(normalized)
            return@synchronized EnrollmentSampleResult.Rejected(
                reason = "Extracted speaker embedding is invalid or has unexpected dimension.",
                acceptedSamples = collectedEmbeddings.size,
                requiredSamples = config.requiredSamples
            )
        }

        // 4. Consistency check against previously accepted enrollment samples.
        var consistencyWithPrev: Float? = null
        if (collectedEmbeddings.isNotEmpty()) {
            var minSim = 1f
            var sumSim = 0.0
            for (existing in collectedEmbeddings) {
                val sim = VoxSpeakerMath.cosineSimilarity(existing, normalized)
                if (sim < minSim) minSim = sim
                sumSim += sim
            }
            val meanSim = (sumSim / collectedEmbeddings.size).toFloat()
            consistencyWithPrev = meanSim
            if (minSim < config.minPairwiseConsistency) {
                VoxSpeakerMath.wipe(normalized)
                return@synchronized EnrollmentSampleResult.Rejected(
                    reason = "Voice sample was inconsistent with earlier enrollment samples.",
                    acceptedSamples = collectedEmbeddings.size,
                    requiredSamples = config.requiredSamples
                )
            }
        }

        collectedEmbeddings.add(normalized)
        state = EnrollmentState.InProgress(
            acceptedSamples = collectedEmbeddings.size,
            requiredSamples = config.requiredSamples
        )
        EnrollmentSampleResult.Accepted(
            acceptedSamples = collectedEmbeddings.size,
            requiredSamples = config.requiredSamples,
            consistencyWithPrevious = consistencyWithPrev
        )
    }

    fun finalizeEnrollment(): EnrollmentCompletionResult = synchronized(lock) {
        if (!consentGranted || state !is EnrollmentState.InProgress) {
            return@synchronized EnrollmentCompletionResult.Failed("No active consented enrollment session.")
        }
        if (collectedEmbeddings.size < config.requiredSamples) {
            return@synchronized EnrollmentCompletionResult.Failed(
                "Need at least ${config.requiredSamples} accepted samples (have ${collectedEmbeddings.size})."
            )
        }

        var centroid: FloatArray? = null
        try {
            val pairStats = VoxSpeakerMath.pairwiseMinAndMeanSimilarity(collectedEmbeddings)
                ?: return@synchronized EnrollmentCompletionResult.Failed("Unable to verify enrollment consistency.")
            val (minPairSim, meanPairSim) = pairStats
            if (minPairSim < config.minPairwiseConsistency || meanPairSim < config.minMeanConsistency) {
                return@synchronized EnrollmentCompletionResult.Failed(
                    "Enrollment confidence is too low to safely create a voice profile."
                )
            }

            centroid = VoxSpeakerMath.computeCentroid(collectedEmbeddings)
                ?: return@synchronized EnrollmentCompletionResult.Failed("Failed to compute speaker centroid.")

            val profile = VoxSpeakerProfile(
                profileId = UUID.randomUUID().toString(),
                schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
                modelId = embeddingProvider.modelSpec.modelId,
                modelVersion = embeddingProvider.modelSpec.version,
                embeddingDim = centroid.size,
                enrolledSampleCount = collectedEmbeddings.size,
                consistencyScore = meanPairSim,
                createdAtEpochMs = clockMs(),
                l2NormalizedEmbedding = centroid
            )

            val saved = profileStore.saveProfile(profile)
            if (!saved) {
                state = EnrollmentState.Failed("Failed to persist encrypted voice profile.")
                return@synchronized EnrollmentCompletionResult.Failed("Failed to persist encrypted voice profile.")
            }

            val sampleCount = collectedEmbeddings.size
            state = EnrollmentState.Completed(sampleCount = sampleCount, consistencyScore = meanPairSim)
            EnrollmentCompletionResult.Success(
                profileId = profile.profileId,
                sampleCount = sampleCount,
                consistencyScore = meanPairSim
            )
        } finally {
            VoxSpeakerMath.wipe(centroid)
            clearCollectedLocked()
            consentGranted = false
        }
    }

    fun cancelEnrollment() = synchronized(lock) {
        clearCollectedLocked()
        consentGranted = false
        state = EnrollmentState.Cancelled
    }

    fun resetAndReenroll(userConsent: Boolean): EnrollmentState = synchronized(lock) {
        clearCollectedLocked()
        consentGranted = false
        profileStore.deleteProfile()
        antiSpoofing.clearReplayCache()
        startEnrollment(userConsent = userConsent)
    }

    private fun clearCollectedLocked() {
        for (emb in collectedEmbeddings) {
            VoxSpeakerMath.wipe(emb)
        }
        collectedEmbeddings.clear()
    }
}
