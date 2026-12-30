package com.vox.assistant.ol.service

import android.os.Build
import com.vox.assistant.ol.auth.VoxSpeakerMath
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

enum class VoxPcmRoutingMode {
    /**
     * API 33+ (Android 13+): single AudioRecord streams 16 kHz mono PCM16 into
     * the utterance buffer for OL speaker verification and OL-STT processing.
     */
    SHARED_PIPE_API33,

    /**
     * API 24–32 (Android 7.0–12L): accepts little-endian 16 kHz mono PCM16
     * buffers routed into the OL utterance session coordinator; strictly fails
     * closed if absent or incomplete.
     */
    BUFFERED_CAPTURE_API24_32,

    /**
     * Unsupported SDK version: always fails closed.
     */
    UNSUPPORTED
}

sealed interface UtteranceConsumptionResult {
    data class Ready(
        val sessionId: Long,
        val pcm16: ShortArray,
        val routingMode: VoxPcmRoutingMode,
        val ageMs: Long
    ) : UtteranceConsumptionResult {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is Ready) return false
            return sessionId == other.sessionId &&
                routingMode == other.routingMode &&
                ageMs == other.ageMs &&
                pcm16.contentEquals(other.pcm16)
        }

        override fun hashCode(): Int {
            var result = sessionId.hashCode()
            result = 31 * result + pcm16.contentHashCode()
            result = 31 * result + routingMode.hashCode()
            result = 31 * result + ageMs.hashCode()
            return result
        }

        override fun toString(): String =
            "Ready(sessionId=$sessionId, samples=${pcm16.size}, mode=$routingMode, ageMs=$ageMs)"
    }

    data class Rejected(val reason: String) : UtteranceConsumptionResult
}

/**
 * Thread-safe utterance session coordinator that binds captured PCM16 audio
 * strictly to a single capture/verification session ID.
 *
 * Prevents:
 * - Audio/text mismatch across overlapping or rapid requests.
 * - Stale audio reuse past [maxSessionAgeMs].
 * - Duplicate command authorization from repeated callbacks.
 * - Retained raw PCM16 memory after consume, cancel, timeout, or error.
 */
class VoxUtteranceSessionCoordinator(
    private val buffer: VoxUtteranceRingBuffer = VoxUtteranceRingBuffer(),
    private val maxSessionAgeMs: Long = DEFAULT_MAX_SESSION_AGE_MS,
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    private val lock = Any()
    private val sessionSequence = AtomicLong(0L)
    private val activeSessionId = AtomicLong(NO_SESSION)
    private val activeSessionConsumed = AtomicBoolean(true)

    @Volatile
    private var activeRoutingMode: VoxPcmRoutingMode = VoxPcmRoutingMode.UNSUPPORTED

    @Volatile
    private var activeSessionStartedAtMs: Long = 0L

    fun beginSession(
        sdkInt: Int = Build.VERSION.SDK_INT
    ): Long {
        val mode = selectRoutingMode(sdkInt)
        return beginSessionWithMode(mode)
    }

    fun beginSessionWithMode(mode: VoxPcmRoutingMode): Long = synchronized(lock) {
        buffer.clear()
        val id = sessionSequence.incrementAndGet()
        activeSessionId.set(id)
        activeRoutingMode = mode
        activeSessionStartedAtMs = clockMs()
        activeSessionConsumed.set(false)
        id
    }

    fun currentSessionId(): Long = activeSessionId.get()

    fun currentRoutingMode(): VoxPcmRoutingMode = activeRoutingMode

    fun availableSamples(): Int = buffer.availableSamples()

    fun appendPcm16(sessionId: Long, frame: ShortArray, sampleCount: Int): Boolean {
        if (sessionId <= NO_SESSION || sampleCount <= 0) return false
        return synchronized(lock) {
            if (!isSessionWritableLocked(sessionId)) return@synchronized false
            buffer.append(frame, sampleCount)
            true
        }
    }

    /**
     * Safely decodes little-endian 16 kHz mono PCM16 bytes and appends them
     * only if [sessionId] matches the active live session.
     */
    fun appendLePcm16Bytes(
        sessionId: Long,
        pcmBytes: ByteArray?,
        sampleRateHz: Int = VoxUtteranceRingBuffer.SAMPLE_RATE_HZ
    ): Boolean {
        if (pcmBytes == null || pcmBytes.isEmpty()) return false
        if (sampleRateHz != VoxUtteranceRingBuffer.SAMPLE_RATE_HZ) return false
        if (pcmBytes.size < 2 || pcmBytes.size > MAX_CHUNK_BYTES) return false
        if ((pcmBytes.size and 1) != 0) return false

        val sampleCount = pcmBytes.size / 2
        val decoded = ShortArray(sampleCount)
        return try {
            for (i in 0 until sampleCount) {
                val lo = pcmBytes[i * 2].toInt() and 0xFF
                val hi = pcmBytes[i * 2 + 1].toInt()
                decoded[i] = ((hi shl 8) or lo).toShort()
            }
            appendPcm16(sessionId, decoded, sampleCount)
        } finally {
            VoxSpeakerMath.wipe(decoded)
        }
    }

    fun consumeForRecognition(
        sessionId: Long,
        minSamples: Int
    ): UtteranceConsumptionResult = synchronized(lock) {
        if (sessionId <= NO_SESSION || sessionId != activeSessionId.get()) {
            return@synchronized UtteranceConsumptionResult.Rejected(
                "Stale or mismatched utterance session; audio rejected."
            )
        }
        if (!activeSessionConsumed.compareAndSet(false, true)) {
            return@synchronized UtteranceConsumptionResult.Rejected(
                "Duplicate utterance callback ignored."
            )
        }
        val mode = activeRoutingMode
        val ageMs = (clockMs() - activeSessionStartedAtMs).coerceAtLeast(0L)
        activeSessionId.set(NO_SESSION)

        if (mode == VoxPcmRoutingMode.UNSUPPORTED) {
            buffer.clear()
            return@synchronized UtteranceConsumptionResult.Rejected(
                "Audio authentication routing is unsupported on this Android version."
            )
        }
        if (ageMs > maxSessionAgeMs) {
            buffer.clear()
            return@synchronized UtteranceConsumptionResult.Rejected(
                "Captured utterance expired before verification; please speak again."
            )
        }
        val captured = buffer.snapshotAndClear(minSamples = minSamples)
            ?: return@synchronized UtteranceConsumptionResult.Rejected(
                if (mode == VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32) {
                    "Exact same-utterance PCM16 audio was incomplete on Android 7–12; command blocked for security."
                } else {
                    "Captured utterance audio was empty or too short for speaker verification."
                }
            )

        UtteranceConsumptionResult.Ready(
            sessionId = sessionId,
            pcm16 = captured,
            routingMode = mode,
            ageMs = ageMs
        )
    }

    fun cancelSession(sessionId: Long) = synchronized(lock) {
        if (sessionId > NO_SESSION && sessionId == activeSessionId.get()) {
            activeSessionId.set(NO_SESSION)
            activeSessionConsumed.set(true)
            buffer.clear()
        }
    }

    fun cancelAll() = synchronized(lock) {
        activeSessionId.set(NO_SESSION)
        activeSessionConsumed.set(true)
        buffer.clear()
    }

    private fun isSessionWritableLocked(sessionId: Long): Boolean {
        if (sessionId != activeSessionId.get() || activeSessionConsumed.get()) return false
        val ageMs = clockMs() - activeSessionStartedAtMs
        if (ageMs < 0L || ageMs > maxSessionAgeMs) {
            activeSessionId.set(NO_SESSION)
            activeSessionConsumed.set(true)
            buffer.clear()
            return false
        }
        return true
    }

    companion object {
        const val NO_SESSION = 0L
        const val DEFAULT_MAX_SESSION_AGE_MS = 15_000L
        private const val MAX_CHUNK_BYTES = 16000 * 2 * 6

        fun selectRoutingMode(sdkInt: Int): VoxPcmRoutingMode = when {
            sdkInt >= Build.VERSION_CODES.TIRAMISU -> VoxPcmRoutingMode.SHARED_PIPE_API33
            sdkInt >= Build.VERSION_CODES.N -> VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32
            else -> VoxPcmRoutingMode.UNSUPPORTED
        }
    }
}
