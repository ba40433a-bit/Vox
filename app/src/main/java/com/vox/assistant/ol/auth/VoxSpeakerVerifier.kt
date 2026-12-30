package com.vox.assistant.ol.auth

/**
 * Offline embedding-based speaker verification engine.
 *
 * Strictly fails closed when:
 * - No enrolled owner profile exists or profile is corrupted/tampered.
 * - Pretrained speaker-embedding model is not provisioned.
 * - Audio quality check fails (short, silent, clipped, DC offset, excessive noise).
 * - Model ID / embedding dimension mismatches the enrolled profile.
 * - Cosine similarity falls in the uncertain ambiguity band or below threshold.
 */
class VoxSpeakerVerifier(
    private val embeddingProvider: SpeakerEmbeddingProvider,
    private val profileStore: VoxVoiceProfileStore,
    private val qualityChecker: VoxAudioQualityChecker = VoxAudioQualityChecker(AudioQualityConfig.VERIFICATION_DEFAULT),
    similarityThreshold: Float = DEFAULT_SIMILARITY_THRESHOLD,
    ambiguityMargin: Float = DEFAULT_AMBIGUITY_MARGIN,
    private val nanoClock: () -> Long = { System.nanoTime() }
) {
    @Volatile
    var similarityThreshold: Float = similarityThreshold.coerceIn(MIN_THRESHOLD, MAX_THRESHOLD)
        set(value) {
            field = value.coerceIn(MIN_THRESHOLD, MAX_THRESHOLD)
        }

    @Volatile
    var ambiguityMargin: Float = ambiguityMargin.coerceIn(0.01f, 0.15f)
        set(value) {
            field = value.coerceIn(0.01f, 0.15f)
        }

    fun verify(pcm16: ShortArray, sampleRateHz: Int): VerificationDecision {
        val startNanos = nanoClock()

        val loadedProfile = when (val loadResult = profileStore.loadProfile()) {
            is ProfileLoadResult.NotEnrolled -> return VerificationDecision.ProfileMissing
            is ProfileLoadResult.Corrupted -> return VerificationDecision.ProfileCorrupted(loadResult.reason)
            is ProfileLoadResult.Loaded -> loadResult.profile
        }

        var candidateNormalized: FloatArray? = null
        try {
            if (!embeddingProvider.isModelAvailable()) {
                return VerificationDecision.ModelUnavailable(
                    "Speaker verification model (${embeddingProvider.modelSpec.expectedFileName}) is not provisioned."
                )
            }

            if (loadedProfile.modelId != embeddingProvider.modelSpec.modelId) {
                return VerificationDecision.ProfileCorrupted(
                    "Enrolled profile model (${loadedProfile.modelId}) does not match active model (${embeddingProvider.modelSpec.modelId})."
                )
            }

            when (val quality = qualityChecker.evaluate(pcm16, sampleRateHz)) {
                is QualityCheckResult.Rejected -> {
                    return VerificationDecision.QualityRejected(quality.reason, quality.detail)
                }
                is QualityCheckResult.Accepted -> Unit
            }

            val extraction = embeddingProvider.extractEmbedding(pcm16, sampleRateHz)
            val rawCandidate = when (extraction) {
                is EmbeddingExtractionResult.Success -> extraction.embedding
                is EmbeddingExtractionResult.ModelNotProvisioned -> {
                    return VerificationDecision.ModelUnavailable(extraction.reason)
                }
                is EmbeddingExtractionResult.InvalidAudio -> {
                    return VerificationDecision.QualityRejected(
                        QualityRejectionReason.EMPTY_OR_TOO_SHORT,
                        extraction.reason
                    )
                }
                is EmbeddingExtractionResult.Failed -> {
                    return VerificationDecision.Uncertain(
                        score = -1f,
                        threshold = similarityThreshold,
                        reason = "Speaker embedding extraction failed: ${extraction.reason}",
                        latencyMs = elapsedMs(startNanos)
                    )
                }
            }

            candidateNormalized = try {
                VoxSpeakerMath.l2Normalize(rawCandidate)
            } finally {
                VoxSpeakerMath.wipe(rawCandidate)
            }

            if (candidateNormalized == null || candidateNormalized.size != loadedProfile.embeddingDim) {
                return VerificationDecision.Uncertain(
                    score = -1f,
                    threshold = similarityThreshold,
                    reason = "Candidate embedding is invalid or dimension mismatches profile.",
                    latencyMs = elapsedMs(startNanos)
                )
            }

            val score = VoxSpeakerMath.cosineSimilarity(candidateNormalized, loadedProfile.l2NormalizedEmbedding)
            val threshold = similarityThreshold
            val margin = ambiguityMargin
            val latencyMs = elapsedMs(startNanos)

            return when {
                !score.isFinite() || score < threshold - margin -> {
                    VerificationDecision.Rejected(
                        score = score,
                        threshold = threshold,
                        reason = "Speaker identity did not match enrolled owner.",
                        latencyMs = latencyMs
                    )
                }
                score >= threshold + margin -> {
                    VerificationDecision.Verified(
                        score = score,
                        threshold = threshold,
                        latencyMs = latencyMs
                    )
                }
                else -> {
                    VerificationDecision.Uncertain(
                        score = score,
                        threshold = threshold,
                        reason = "Speaker verification score is ambiguous; failing closed.",
                        latencyMs = latencyMs
                    )
                }
            }
        } finally {
            VoxSpeakerMath.wipe(candidateNormalized)
            loadedProfile.wipe()
        }
    }

    private fun elapsedMs(startNanos: Long): Float =
        ((nanoClock() - startNanos).coerceAtLeast(0L) / 1_000_000f)

    companion object {
        const val DEFAULT_SIMILARITY_THRESHOLD = 0.75f
        const val DEFAULT_AMBIGUITY_MARGIN = 0.05f
        const val MIN_THRESHOLD = 0.55f
        const val MAX_THRESHOLD = 0.95f
    }
}
