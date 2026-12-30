package com.vox.assistant.ol.auth

import com.vox.assistant.ol.command.VoxCommandContextSnapshot
import com.vox.assistant.ol.command.VoxCommandParser
import java.util.Locale

/**
 * Central voice authentication orchestrator enforcing the mandatory sequence:
 *
 * 1. Audio presence check
 * 2. Audio quality check (via [VoxSpeakerVerifier])
 * 3. Offline embedding-based speaker verification ([VoxSpeakerVerifier])
 * 4. Anti-spoofing & replay detection ([VoxAntiSpoofing])
 * 5. Command sensitivity check — [CommandSensitivity.SENSITIVE] operations require
 *    additional explicit user or Android device-credential confirmation beyond voice alone.
 *
 * Never stores/types PINs or patterns and never bypasses the Android lock screen.
 */
class VoxAuthenticationManager(
    val enrollment: VoxVoiceEnrollment,
    val verifier: VoxSpeakerVerifier,
    val antiSpoofing: VoxAntiSpoofing,
    val profileStore: VoxVoiceProfileStore,
    val embeddingProvider: SpeakerEmbeddingProvider
) {
    fun classifyCommandSensitivity(
        rawPhrase: String,
        context: VoxCommandContextSnapshot = VoxCommandContextSnapshot()
    ): CommandSensitivity {
        val phrase = rawPhrase.trim().lowercase(Locale.ROOT)
        if (SENSITIVE_KEYWORDS.any { phrase.contains(it) }) {
            return CommandSensitivity.SENSITIVE
        }
        val sequence = VoxCommandParser.parseSequence(rawPhrase, context)
        return if (sequence.any { it.requiresExplicitConfirmation }) {
            CommandSensitivity.SENSITIVE
        } else {
            CommandSensitivity.STANDARD
        }
    }

    fun authenticateCommand(
        rawPhrase: String,
        pcm16: ShortArray?,
        sampleRateHz: Int = DEFAULT_SAMPLE_RATE_HZ,
        challengeId: String? = null,
        spokenChallengePhrase: String? = null,
        additionalConfirmationGranted: Boolean = false,
        context: VoxCommandContextSnapshot = VoxCommandContextSnapshot()
    ): AuthenticationOutcome {
        val sensitivity = classifyCommandSensitivity(rawPhrase, context)

        if (pcm16 == null || pcm16.isEmpty()) {
            return AuthenticationOutcome.Denied(
                code = DenialCode.AUDIO_MISSING,
                reason = "Voice verification audio is required before executing commands."
            )
        }

        // Step 1 & 2: Quality check + offline embedding-based speaker verification.
        val verification = verifier.verify(pcm16, sampleRateHz)
        val verifiedScore: Float
        val verifiedLatencyMs: Float
        when (verification) {
            is VerificationDecision.Verified -> {
                verifiedScore = verification.score
                verifiedLatencyMs = verification.latencyMs
            }
            is VerificationDecision.ProfileMissing -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.PROFILE_MISSING,
                    reason = "No owner voice profile is enrolled. Enroll your voice first."
                )
            }
            is VerificationDecision.ProfileCorrupted -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.PROFILE_CORRUPTED,
                    reason = verification.reason
                )
            }
            is VerificationDecision.ModelUnavailable -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.MODEL_UNAVAILABLE,
                    reason = verification.reason
                )
            }
            is VerificationDecision.QualityRejected -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.QUALITY_REJECTED,
                    reason = verification.detail
                )
            }
            is VerificationDecision.Uncertain -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.SPEAKER_UNCERTAIN,
                    reason = verification.reason
                )
            }
            is VerificationDecision.Rejected -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.SPEAKER_REJECTED,
                    reason = verification.reason
                )
            }
        }

        // Step 3: Anti-spoofing and replay defense (fail closed on REJECTED or UNCERTAIN).
        val requireChallenge = sensitivity == CommandSensitivity.SENSITIVE && challengeId != null
        val spoofResult = antiSpoofing.evaluate(
            pcm16 = pcm16,
            sampleRateHz = sampleRateHz,
            requireChallenge = requireChallenge,
            challengeId = challengeId,
            spokenChallengePhrase = spokenChallengePhrase,
            recordAcceptedFingerprint = true
        )
        when (spoofResult.status) {
            SpoofCheckStatus.PASS -> Unit
            SpoofCheckStatus.REJECTED -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.SPOOF_REJECTED,
                    reason = spoofResult.reason
                )
            }
            SpoofCheckStatus.UNCERTAIN -> {
                return AuthenticationOutcome.Denied(
                    code = DenialCode.SPOOF_UNCERTAIN,
                    reason = spoofResult.reason
                )
            }
        }

        // Step 4: Sensitive actions require additional confirmation beyond voice alone.
        if (sensitivity == CommandSensitivity.SENSITIVE && !additionalConfirmationGranted) {
            val actionPlanSummary = VoxCommandParser.describeSequenceForConfirmation(rawPhrase, context)
            return AuthenticationOutcome.ConfirmationRequired(
                sensitivity = sensitivity,
                reason = "Confirm actions: $actionPlanSummary. Additional on-device confirmation is required.",
                verificationScore = verifiedScore
            )
        }

        return AuthenticationOutcome.Authorized(
            sensitivity = sensitivity,
            verificationScore = verifiedScore,
            verificationLatencyMs = verifiedLatencyMs,
            additionalConfirmationVerified = additionalConfirmationGranted
        )
    }

    companion object {
        const val DEFAULT_SAMPLE_RATE_HZ = 16000

        private val SENSITIVE_KEYWORDS = arrayOf(
            "set alarm", "alarm", "wake me", "subah alarm", "alarm lagao",
            "wi-fi", "wifi", "wireless", "bluetooth", "open settings", "settings",
            "delete", "erase", "remove", "factory reset", "reset", "uninstall",
            "payment", "transfer", "send money", "checkout", "purchase", "buy", "password",
            "حذف", "مٹا", "ری سیٹ", "پاس ورڈ"
        )
    }
}
