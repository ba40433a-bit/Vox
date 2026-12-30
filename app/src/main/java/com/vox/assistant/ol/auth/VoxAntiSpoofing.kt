package com.vox.assistant.ol.auth

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.ArrayDeque
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Signal-level replay / presentation-attack detection and unpredictable
 * challenge-response verification.
 *
 * Limitations (explicit):
 * - Software acoustic heuristics and replay caching reduce casual playback
 *   and exact/near-duplicate replay risk, but CANNOT guarantee protection
 *   against high-end speaker replays or advanced neural voice cloning/deepfakes.
 * - Callers MUST fail closed on both [SpoofCheckStatus.REJECTED] and
 *   [SpoofCheckStatus.UNCERTAIN].
 */
class VoxAntiSpoofing(
    private val maxRecentFingerprints: Int = DEFAULT_REPLAY_CACHE_SIZE,
    private val nearDuplicateCorrelationThreshold: Float = DEFAULT_NEAR_DUP_THRESHOLD,
    private val challengeTtlMs: Long = DEFAULT_CHALLENGE_TTL_MS,
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    private val lock = Any()
    private val secureRandom = SecureRandom()
    private val recentDigests = ArrayDeque<String>()
    private val recentEnvelopes = ArrayDeque<FloatArray>()
    private val activeChallenges = LinkedHashMap<String, AudioChallenge>()

    /**
     * Generates a fresh, unpredictable, single-use challenge phrase with a
     * strict expiry window. Never returns a fixed static phrase.
     */
    fun issueChallenge(): AudioChallenge = synchronized(lock) {
        purgeExpiredChallengesLocked()
        val now = clockMs()
        val idBytes = ByteArray(12)
        val nonceBytes = ByteArray(16)
        secureRandom.nextBytes(idBytes)
        secureRandom.nextBytes(nonceBytes)

        val words = Array(4) {
            CHALLENGE_VOCAB[secureRandom.nextInt(CHALLENGE_VOCAB.size)]
        }
        val challenge = AudioChallenge(
            challengeId = bytesToHex(idBytes),
            challengePhrase = words.joinToString(" "),
            nonceHex = bytesToHex(nonceBytes),
            issuedAtEpochMs = now,
            expiresAtEpochMs = now + challengeTtlMs
        )
        activeChallenges[challenge.challengeId] = challenge
        // Bound active challenges in memory.
        while (activeChallenges.size > MAX_ACTIVE_CHALLENGES) {
            val oldestKey = activeChallenges.entries.firstOrNull()?.key ?: break
            activeChallenges.remove(oldestKey)
        }
        challenge
    }

    /**
     * Verifies and atomically consumes a single-use challenge.
     * Fails closed if unknown, expired, reused, or phrase mismatch.
     */
    fun verifyAndConsumeChallenge(challengeId: String, spokenPhrase: String): Boolean =
        synchronized(lock) {
            purgeExpiredChallengesLocked()
            val challenge = activeChallenges.remove(challengeId) ?: return@synchronized false
            if (clockMs() > challenge.expiresAtEpochMs) {
                return@synchronized false
            }
            val expected = normalizePhrase(challenge.challengePhrase)
            val actual = normalizePhrase(spokenPhrase)
            if (expected.isEmpty() || actual.isEmpty()) return@synchronized false
            // Require exact token sequence containment of the unpredictable challenge.
            actual == expected || actual.contains(expected)
        }

    /**
     * Runs replay detection, acoustic anomaly checks, and optional challenge verification.
     * Returns [SpoofCheckStatus.PASS] only when all executed checks pass with clear margin.
     */
    fun evaluate(
        pcm16: ShortArray,
        sampleRateHz: Int,
        requireChallenge: Boolean = false,
        challengeId: String? = null,
        spokenChallengePhrase: String? = null,
        recordAcceptedFingerprint: Boolean = true
    ): SpoofCheckResult {
        if (pcm16.size < sampleRateHz / 2 || sampleRateHz <= 0) {
            return SpoofCheckResult(
                status = SpoofCheckStatus.UNCERTAIN,
                reason = "Insufficient audio length to assess presentation integrity."
            )
        }

        // 1. Optional unpredictable challenge-response check.
        var challengeVerified = false
        if (requireChallenge) {
            if (challengeId.isNullOrBlank() || spokenChallengePhrase.isNullOrBlank()) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.REJECTED,
                    reason = "Required anti-replay challenge response was missing."
                )
            }
            if (!verifyAndConsumeChallenge(challengeId, spokenChallengePhrase)) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.REJECTED,
                    reason = "Challenge response was invalid, expired, or already used."
                )
            }
            challengeVerified = true
        }

        // 2. Exact PCM digest replay detection (never stores raw audio).
        val digestHex = computePcmSha256(pcm16)
        val envelope = computeNormalizedEnvelope(pcm16, ENVELOPE_BINS)

        synchronized(lock) {
            if (recentDigests.contains(digestHex)) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.REJECTED,
                    reason = "Exact replayed audio submission detected.",
                    replayCorrelation = 1.0f,
                    challengeVerified = challengeVerified
                )
            }

            var maxCorr = 0f
            for (prev in recentEnvelopes) {
                val corr = VoxSpeakerMath.cosineSimilarity(envelope, prev)
                if (corr > maxCorr) maxCorr = corr
            }
            if (maxCorr >= nearDuplicateCorrelationThreshold) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.REJECTED,
                    reason = "Near-duplicate replayed audio envelope detected.",
                    replayCorrelation = maxCorr,
                    challengeVerified = challengeVerified
                )
            }

            // 3. Acoustic integrity checks (crest factor & high-frequency band balance).
            val crestFactor = computeCrestFactor(pcm16)
            if (!crestFactor.isFinite() || crestFactor < MIN_CREST_FACTOR) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.UNCERTAIN,
                    reason = "Audio dynamic range appears abnormally compressed or synthetic.",
                    replayCorrelation = maxCorr,
                    challengeVerified = challengeVerified
                )
            }

            val hfRatio = computeHighFrequencyRatio(pcm16, sampleRateHz)
            if (!hfRatio.isFinite()) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.UNCERTAIN,
                    reason = "Spectral integrity could not be verified.",
                    replayCorrelation = maxCorr,
                    highFreqEnergyRatio = -1f,
                    challengeVerified = challengeVerified
                )
            }
            if (hfRatio < MIN_HF_ENERGY_RATIO) {
                return SpoofCheckResult(
                    status = SpoofCheckStatus.UNCERTAIN,
                    reason = "Severe high-frequency roll-off detected (possible speaker playback).",
                    replayCorrelation = maxCorr,
                    highFreqEnergyRatio = hfRatio,
                    challengeVerified = challengeVerified
                )
            }

            if (recordAcceptedFingerprint) {
                recentDigests.addLast(digestHex)
                while (recentDigests.size > maxRecentFingerprints) {
                    recentDigests.removeFirst()
                }
                recentEnvelopes.addLast(envelope)
                while (recentEnvelopes.size > maxRecentFingerprints) {
                    recentEnvelopes.removeFirst()
                }
            }

            return SpoofCheckResult(
                status = SpoofCheckStatus.PASS,
                reason = "Signal replay and acoustic checks passed (limitations apply).",
                replayCorrelation = maxCorr,
                highFreqEnergyRatio = hfRatio,
                challengeVerified = challengeVerified
            )
        }
    }

    fun clearReplayCache() = synchronized(lock) {
        recentDigests.clear()
        recentEnvelopes.clear()
        activeChallenges.clear()
    }

    private fun purgeExpiredChallengesLocked() {
        val now = clockMs()
        val iterator = activeChallenges.entries.iterator()
        while (iterator.hasNext()) {
            if (now > iterator.next().value.expiresAtEpochMs) {
                iterator.remove()
            }
        }
    }

    private fun computePcmSha256(pcm16: ShortArray): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buffer = ByteBuffer.allocate(pcm16.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (sample in pcm16) {
            buffer.putShort(sample)
        }
        val bytes = buffer.array()
        val digest = md.digest(bytes)
        VoxSpeakerMath.wipe(bytes)
        return bytesToHex(digest)
    }

    private fun computeNormalizedEnvelope(pcm16: ShortArray, bins: Int): FloatArray {
        val envelope = FloatArray(bins)
        val step = (pcm16.size / bins).coerceAtLeast(1)
        for (b in 0 until bins) {
            val start = b * step
            val end = if (b == bins - 1) pcm16.size else minOf(pcm16.size, start + step)
            if (end <= start) continue
            var sumSq = 0.0
            for (i in start until end) {
                val v = pcm16[i] / 32768.0
                sumSq += v * v
            }
            envelope[b] = sqrt(sumSq / (end - start)).toFloat()
        }
        return VoxSpeakerMath.l2Normalize(envelope) ?: envelope
    }

    private fun computeCrestFactor(pcm16: ShortArray): Float {
        var peak = 0f
        var sumSq = 0.0
        for (s in pcm16) {
            val v = abs(s.toInt()) / 32768f
            if (v > peak) peak = v
            sumSq += (v * v).toDouble()
        }
        val rms = sqrt(sumSq / pcm16.size).toFloat()
        if (rms <= 1e-6f) return 0f
        return peak / rms
    }

    /**
     * Computes high-band (4 kHz..Nyquist*0.9) to speech-band (300 Hz..4 kHz) energy ratio
     * across evenly spaced Hann-windowed 256-sample DFT slices.
     */
    private fun computeHighFrequencyRatio(pcm16: ShortArray, sampleRateHz: Int): Float {
        val n = 256
        if (pcm16.size < n) return Float.NaN
        val maxSlices = 6
        val stride = ((pcm16.size - n) / maxSlices.coerceAtLeast(1)).coerceAtLeast(n)
        val window = FloatArray(n) { i ->
            (0.5 - 0.5 * cos(2.0 * PI * i / (n - 1))).toFloat()
        }

        val lowMinBin = ((300.0 * n) / sampleRateHz).toInt().coerceIn(1, n / 2 - 2)
        val splitBin = ((4000.0 * n) / sampleRateHz).toInt().coerceIn(lowMinBin + 1, n / 2 - 1)
        val highMaxBin = ((sampleRateHz * 0.45 * n) / sampleRateHz).toInt().coerceIn(splitBin + 1, n / 2)

        var speechBandEnergy = 0.0
        var highBandEnergy = 0.0

        var start = 0
        var slices = 0
        while (start + n <= pcm16.size && slices < maxSlices) {
            // Skip near-silent slices
            var sliceEnergy = 0.0
            for (i in 0 until n) {
                val x = (pcm16[start + i] / 32768.0) * window[i]
                sliceEnergy += x * x
            }
            if (sliceEnergy > 1e-4) {
                for (k in lowMinBin until highMaxBin) {
                    var re = 0.0
                    var im = 0.0
                    val omega = 2.0 * PI * k / n
                    for (i in 0 until n) {
                        val x = (pcm16[start + i] / 32768.0) * window[i]
                        re += x * cos(omega * i)
                        im -= x * sin(omega * i)
                    }
                    val magSq = re * re + im * im
                    if (k < splitBin) {
                        speechBandEnergy += magSq
                    } else {
                        highBandEnergy += magSq
                    }
                }
                slices++
            }
            start += stride
        }

        if (slices == 0 || speechBandEnergy <= 1e-12) return Float.NaN
        return (highBandEnergy / speechBandEnergy).toFloat()
    }

    private fun normalizePhrase(raw: String): String =
        raw.trim().lowercase(Locale.US).replace(Regex("[^a-z0-9\\s]"), "").replace(Regex("\\s+"), " ")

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

    companion object {
        const val DEFAULT_REPLAY_CACHE_SIZE = 32
        const val DEFAULT_NEAR_DUP_THRESHOLD = 0.992f
        const val DEFAULT_CHALLENGE_TTL_MS = 30_000L
        private const val MAX_ACTIVE_CHALLENGES = 16
        private const val ENVELOPE_BINS = 64
        private const val MIN_CREST_FACTOR = 1.35f
        private const val MIN_HF_ENERGY_RATIO = 0.0005f

        private val CHALLENGE_VOCAB = arrayOf(
            "amber", "bridge", "cedar", "cloud", "delta", "ember",
            "falcon", "forest", "harbor", "ivory", "lantern", "meadow",
            "north", "olive", "pebble", "quartz", "river", "silver",
            "timber", "valley", "willow", "zenith", "three", "seven"
        )
    }
}
