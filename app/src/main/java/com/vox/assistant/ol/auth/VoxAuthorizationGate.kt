package com.vox.assistant.ol.auth

import android.content.Context
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxCommandContextSnapshot
import com.vox.assistant.ol.command.VoxCommandParser
import com.vox.assistant.ol.service.CommandExecutionResult
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

/**
 * Single mandatory authorization gate for every command-execution entry point.
 *
 * Guarantees:
 * - No command executes without passing [VoxAuthenticationManager].
 * - Mints short-lived, single-use [AuthorizationToken]s bound to the SHA-256 hash
 *   of the normalized command phrase.
 * - Fails closed when no profile exists, model is unprovisioned, verification fails
 *   or is uncertain, anti-spoofing fails or is uncertain, or a sensitive command lacks
 *   additional confirmation.
 * - Rejects forged, expired, reused, or mismatched tokens.
 */
data class PendingAuthorizationChallenge(
    val nonce: String,
    val rawPhrase: String,
    val reason: String,
    val sensitivity: CommandSensitivity,
    val issuedAtNanos: Long,
    val expiresAtNanos: Long,
    val actionPlanDigest: String = ""
)

class VoxAuthorizationGate(
    private val authManager: VoxAuthenticationManager,
    private val tokenTtlNanos: Long = DEFAULT_TOKEN_TTL_NANOS,
    private val pendingConfirmationTtlNanos: Long = DEFAULT_PENDING_CONFIRMATION_TTL_NANOS,
    private val nanoClock: () -> Long = { System.nanoTime() }
) {
    private val secureRandom = SecureRandom()
    private val activeTokens = ConcurrentHashMap<String, AuthorizationToken>()
    private val pendingConfirmations = ConcurrentHashMap<String, PendingAuthorizationChallenge>()

    @Volatile
    private var latestPendingNonce: String? = null

    fun authorizeAndExecute(
        context: Context,
        rawPhrase: String,
        pcm16: ShortArray?,
        sampleRateHz: Int = VoxAuthenticationManager.DEFAULT_SAMPLE_RATE_HZ,
        challengeId: String? = null,
        spokenChallengePhrase: String? = null,
        additionalConfirmationGranted: Boolean = false,
        contextSnapshot: VoxCommandContextSnapshot = VoxCommandContextSnapshot(),
        executor: (Context, String, AuthorizationToken) -> CommandExecutionResult
    ): CommandExecutionResult {
        val outcome = authManager.authenticateCommand(
            rawPhrase = rawPhrase,
            pcm16 = pcm16,
            sampleRateHz = sampleRateHz,
            challengeId = challengeId,
            spokenChallengePhrase = spokenChallengePhrase,
            additionalConfirmationGranted = additionalConfirmationGranted,
            context = contextSnapshot
        )

        val expectedPlanDigest = hashActionPlan(rawPhrase, contextSnapshot)
        return when (outcome) {
            is AuthenticationOutcome.Authorized -> {
                val token = mintToken(
                    rawPhrase = rawPhrase,
                    sensitivity = outcome.sensitivity,
                    additionalConfirmationVerified = outcome.additionalConfirmationVerified,
                    actionPlanDigest = expectedPlanDigest
                )
                try {
                    executor(context, rawPhrase, token)
                } finally {
                    // Always revoke token after execution attempt (single-use guarantee).
                    activeTokens.remove(token.tokenId)
                }
            }

            is AuthenticationOutcome.ConfirmationRequired -> {
                stagePendingConfirmation(
                    rawPhrase = rawPhrase,
                    reason = outcome.reason,
                    actionPlanDigest = expectedPlanDigest
                )
                CommandExecutionResult(
                    title = "Confirmation Required",
                    subtitle = outcome.reason,
                    spokenReply = "Please confirm this action on your device first",
                    succeeded = false
                )
            }

            is AuthenticationOutcome.Denied -> {
                CommandExecutionResult(
                    title = denialTitle(outcome.code),
                    subtitle = outcome.reason,
                    spokenReply = denialSpokenReply(outcome.code),
                    succeeded = false
                )
            }
        }
    }

    fun latestPendingChallenge(): PendingAuthorizationChallenge? {
        pruneExpiredPendingLocked()
        val nonce = latestPendingNonce ?: return null
        val item = pendingConfirmations[nonce] ?: return null
        val now = nanoClock()
        if (now > item.expiresAtNanos || now < item.issuedAtNanos) {
            pendingConfirmations.remove(nonce)
            if (latestPendingNonce == nonce) latestPendingNonce = null
            return null
        }
        return item
    }

    fun confirmPendingAndExecute(
        context: Context,
        nonce: String,
        expectedPhrase: String? = null,
        contextSnapshot: VoxCommandContextSnapshot = VoxCommandContextSnapshot(),
        executor: (Context, String, AuthorizationToken) -> CommandExecutionResult
    ): CommandExecutionResult {
        pruneExpiredPendingLocked()
        val challenge = pendingConfirmations.remove(nonce)
            ?: return CommandExecutionResult(
                title = "Confirmation Expired",
                subtitle = "No active confirmation request was found or it was already used.",
                spokenReply = "Please speak the command again to confirm",
                succeeded = false
            )
        if (latestPendingNonce == nonce) {
            latestPendingNonce = null
        }
        val now = nanoClock()
        if (now > challenge.expiresAtNanos || now < challenge.issuedAtNanos) {
            return CommandExecutionResult(
                title = "Confirmation Expired",
                subtitle = "Confirmation timed out. Please speak the command again.",
                spokenReply = "Confirmation timed out. Please repeat your command",
                succeeded = false
            )
        }
        if (expectedPhrase != null &&
            expectedPhrase.trim().lowercase(Locale.ROOT) != challenge.rawPhrase.trim().lowercase(Locale.ROOT)
        ) {
            return CommandExecutionResult(
                title = "Confirmation Rejected",
                subtitle = "Confirmed phrase did not match the pending command.",
                spokenReply = "Confirmation rejected",
                succeeded = false
            )
        }
        val parsed = VoxCommandParser.parseSequence(challenge.rawPhrase, contextSnapshot)
        if (parsed.isEmpty() || parsed.any { it.actionType == VoxActionType.UNKNOWN }) {
            return CommandExecutionResult(
                title = "Confirmation Rejected",
                subtitle = "Pending command contains unrecognized or ambiguous actions.",
                spokenReply = "Confirmation rejected",
                succeeded = false
            )
        }
        val currentPlanDigest = hashActionPlan(challenge.rawPhrase, contextSnapshot)
        if (challenge.actionPlanDigest.isNotEmpty() &&
            !constantTimeEquals(challenge.actionPlanDigest, currentPlanDigest)
        ) {
            return CommandExecutionResult(
                title = "Confirmation Rejected",
                subtitle = "Action context changed before confirmation. Please repeat the command.",
                spokenReply = "Confirmation rejected",
                succeeded = false
            )
        }
        val token = mintToken(
            rawPhrase = challenge.rawPhrase,
            sensitivity = challenge.sensitivity,
            additionalConfirmationVerified = true,
            actionPlanDigest = currentPlanDigest
        )
        return try {
            executor(context, challenge.rawPhrase, token)
        } finally {
            activeTokens.remove(token.tokenId)
        }
    }

    fun cancelPendingConfirmation(nonce: String? = null): Boolean {
        pruneExpiredPendingLocked()
        return if (nonce != null) {
            val removed = pendingConfirmations.remove(nonce) != null
            if (latestPendingNonce == nonce) latestPendingNonce = null
            removed
        } else {
            val hadAny = pendingConfirmations.isNotEmpty()
            pendingConfirmations.clear()
            latestPendingNonce = null
            hadAny
        }
    }

    fun clearPendingConfirmations() {
        pendingConfirmations.clear()
        latestPendingNonce = null
    }

    private fun stagePendingConfirmation(
        rawPhrase: String,
        reason: String,
        actionPlanDigest: String = hashActionPlan(rawPhrase)
    ): PendingAuthorizationChallenge {
        pruneExpiredPendingLocked()
        val nonceBytes = ByteArray(16)
        secureRandom.nextBytes(nonceBytes)
        val nonce = bytesToHex(nonceBytes)
        val now = nanoClock()
        val challenge = PendingAuthorizationChallenge(
            nonce = nonce,
            rawPhrase = rawPhrase,
            reason = reason,
            sensitivity = CommandSensitivity.SENSITIVE,
            issuedAtNanos = now,
            expiresAtNanos = now + pendingConfirmationTtlNanos,
            actionPlanDigest = actionPlanDigest
        )
        pendingConfirmations.clear()
        pendingConfirmations[nonce] = challenge
        latestPendingNonce = nonce
        return challenge
    }

    private fun pruneExpiredPendingLocked() {
        val now = nanoClock()
        val iterator = pendingConfirmations.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next().value
            if (now > entry.expiresAtNanos || now < entry.issuedAtNanos) {
                iterator.remove()
                if (latestPendingNonce == entry.nonce) {
                    latestPendingNonce = null
                }
            }
        }
    }

    /**
     * Atomically verifies and consumes a single-use authorization token for [rawPhrase]
     * and optional resolved [contextSnapshot].
     * Returns false for null, forged, expired, reused, or mismatched tokens.
     */
    fun consumeToken(
        token: AuthorizationToken?,
        rawPhrase: String,
        contextSnapshot: VoxCommandContextSnapshot = VoxCommandContextSnapshot()
    ): Boolean {
        if (token == null) return false
        val registered = activeTokens.remove(token.tokenId) ?: return false
        if (registered !== token) return false
        val now = nanoClock()
        if (now > token.expiresAtNanos || now < token.issuedAtNanos) {
            return false
        }
        val expectedHash = hashNormalizedCommand(rawPhrase)
        if (!constantTimeEquals(token.normalizedCommandHash, expectedHash)) {
            return false
        }
        if (token.actionPlanDigest.isNotEmpty()) {
            val expectedPlanDigest = hashActionPlan(rawPhrase, contextSnapshot)
            if (!constantTimeEquals(token.actionPlanDigest, expectedPlanDigest)) {
                return false
            }
        }
        return true
    }

    fun isTokenActive(token: AuthorizationToken): Boolean {
        val registered = activeTokens[token.tokenId] ?: return false
        return registered === token && nanoClock() <= token.expiresAtNanos
    }

    fun revokeAllTokens() {
        activeTokens.clear()
        clearPendingConfirmations()
    }

    internal fun mintToken(
        rawPhrase: String,
        sensitivity: CommandSensitivity,
        additionalConfirmationVerified: Boolean,
        actionPlanDigest: String = hashActionPlan(rawPhrase)
    ): AuthorizationToken {
        val idBytes = ByteArray(16)
        secureRandom.nextBytes(idBytes)
        val tokenId = bytesToHex(idBytes)
        val now = nanoClock()
        val token = AuthorizationToken(
            tokenId = tokenId,
            normalizedCommandHash = hashNormalizedCommand(rawPhrase),
            issuedAtNanos = now,
            expiresAtNanos = now + tokenTtlNanos,
            sensitivity = sensitivity,
            additionalConfirmationVerified = additionalConfirmationVerified,
            actionPlanDigest = actionPlanDigest
        )
        activeTokens[tokenId] = token
        return token
    }

    private fun hashNormalizedCommand(rawPhrase: String): String {
        val normalized = rawPhrase.trim().lowercase(Locale.ROOT)
        val md = MessageDigest.getInstance("SHA-256")
        return bytesToHex(md.digest(normalized.toByteArray(Charsets.UTF_8)))
    }

    internal fun hashActionPlan(
        rawPhrase: String,
        contextSnapshot: VoxCommandContextSnapshot = VoxCommandContextSnapshot()
    ): String {
        val sequence = VoxCommandParser.parseSequence(rawPhrase, contextSnapshot)
        val signature = VoxCommandParser.canonicalSequenceSignature(sequence)
        val md = MessageDigest.getInstance("SHA-256")
        return bytesToHex(md.digest(signature.toByteArray(Charsets.UTF_8)))
    }

    private fun constantTimeEquals(a: String, b: String): Boolean {
        val aBytes = a.toByteArray(Charsets.UTF_8)
        val bBytes = b.toByteArray(Charsets.UTF_8)
        return MessageDigest.isEqual(aBytes, bBytes)
    }

    private fun bytesToHex(bytes: ByteArray): String {
        val hex = CharArray(bytes.size * 2)
        val digits = "0123456789abcdef"
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            hex[i * 2] = digits[v ushr 4]
            hex[i * 2 + 1] = digits[v and 0x0F]
        }
        return String(hex)
    }

    private fun denialTitle(code: DenialCode): String = when (code) {
        DenialCode.PROFILE_MISSING -> "Voice Enrollment Required"
        DenialCode.PROFILE_CORRUPTED -> "Voice Profile Unavailable"
        DenialCode.MODEL_UNAVAILABLE -> "Verification Model Missing"
        DenialCode.AUDIO_MISSING -> "Voice Verification Required"
        DenialCode.QUALITY_REJECTED -> "Audio Quality Too Low"
        DenialCode.SPEAKER_REJECTED -> "Voice Not Recognized"
        DenialCode.SPEAKER_UNCERTAIN -> "Verification Uncertain"
        DenialCode.SPOOF_REJECTED -> "Replay Blocked"
        DenialCode.SPOOF_UNCERTAIN -> "Integrity Check Failed"
        DenialCode.SENSITIVE_CONFIRMATION_REQUIRED -> "Confirmation Required"
        DenialCode.INVALID_OR_EXPIRED_TOKEN -> "Authorization Expired"
    }

    private fun denialSpokenReply(code: DenialCode): String = when (code) {
        DenialCode.PROFILE_MISSING -> "Please enroll your voice before running protected commands"
        DenialCode.MODEL_UNAVAILABLE -> "Speaker verification model is not provisioned on this device"
        DenialCode.SPEAKER_REJECTED, DenialCode.SPEAKER_UNCERTAIN -> "Voice verification failed. Command blocked"
        DenialCode.SPOOF_REJECTED, DenialCode.SPOOF_UNCERTAIN -> "Audio could not be verified as live speech. Command blocked"
        else -> "Command blocked because voice authorization failed"
    }

    companion object {
        const val DEFAULT_TOKEN_TTL_NANOS: Long = 5_000_000_000L // 5 seconds
        const val DEFAULT_PENDING_CONFIRMATION_TTL_NANOS: Long = 20_000_000_000L // 20 seconds
    }
}

/**
 * Process-level holder used by [com.vox.assistant.ol.service.CommandExecutor]
 * to verify tokens regardless of entry point. Defaults to a strict unprovisioned
 * fail-closed instance if accessed before [com.vox.assistant.ol.VoxApplication.onCreate].
 */
object VoxAuthorizationGateRegistry {
    @Volatile
    private var activeGate: VoxAuthorizationGate? = null

    fun install(gate: VoxAuthorizationGate) {
        activeGate = gate
    }

    fun get(context: Context): VoxAuthorizationGate {
        activeGate?.let { return it }
        synchronized(this) {
            activeGate?.let { return it }
            val appCtx = context.applicationContext
            val provider = OlUnprovisionedSpeakerEmbeddingProvider(appCtx)
            val store = VoxVoiceProfileStore(appCtx)
            val antiSpoof = VoxAntiSpoofing()
            val enrollment = VoxVoiceEnrollment(provider, store, antiSpoofing = antiSpoof)
            val verifier = VoxSpeakerVerifier(provider, store)
            val manager = VoxAuthenticationManager(enrollment, verifier, antiSpoof, store, provider)
            val created = VoxAuthorizationGate(manager)
            activeGate = created
            return created
        }
    }

    internal fun resetForTesting() {
        activeGate = null
    }
}
