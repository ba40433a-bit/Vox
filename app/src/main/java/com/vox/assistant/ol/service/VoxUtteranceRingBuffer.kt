package com.vox.assistant.ol.service

import com.vox.assistant.ol.auth.VoxSpeakerMath

/**
 * Thread-safe bounded circular buffer for live 16 kHz mono PCM16 utterance audio
 * routed from [VoxAudioCaptureController] into [VoxCommandService] speaker
 * verification and anti-spoofing. In-memory only; zero-wiped on consume or clear.
 */
class VoxUtteranceRingBuffer(
    val capacitySamples: Int = DEFAULT_CAPACITY_SAMPLES
) {
    private val lock = Any()
    private val ring = ShortArray(capacitySamples.coerceAtLeast(320))
    private var writeIndex = 0
    private var count = 0

    fun append(frame: ShortArray, sampleCount: Int) {
        if (sampleCount <= 0) return
        val usable = minOf(sampleCount, frame.size)
        synchronized(lock) {
            if (usable >= ring.size) {
                val startOffset = usable - ring.size
                System.arraycopy(frame, startOffset, ring, 0, ring.size)
                writeIndex = 0
                count = ring.size
                return
            }
            val firstPart = minOf(usable, ring.size - writeIndex)
            System.arraycopy(frame, 0, ring, writeIndex, firstPart)
            val remaining = usable - firstPart
            if (remaining > 0) {
                System.arraycopy(frame, firstPart, ring, 0, remaining)
            }
            writeIndex = (writeIndex + usable) % ring.size
            count = minOf(ring.size, count + usable)
        }
    }

    fun availableSamples(): Int = synchronized(lock) { count }

    fun snapshotAndClear(minSamples: Int = 1): ShortArray? = synchronized(lock) {
        val result = if (count >= minSamples && count > 0) {
            val out = ShortArray(count)
            val startIndex = if (count < ring.size) 0 else writeIndex
            val firstPart = minOf(count, ring.size - startIndex)
            System.arraycopy(ring, startIndex, out, 0, firstPart)
            val remaining = count - firstPart
            if (remaining > 0) {
                System.arraycopy(ring, 0, out, firstPart, remaining)
            }
            out
        } else {
            null
        }
        VoxSpeakerMath.wipe(ring)
        writeIndex = 0
        count = 0
        result
    }

    fun clear() = synchronized(lock) {
        VoxSpeakerMath.wipe(ring)
        writeIndex = 0
        count = 0
    }

    companion object {
        const val SAMPLE_RATE_HZ = 16000
        const val DEFAULT_CAPACITY_SAMPLES = SAMPLE_RATE_HZ * 6 // 6 seconds = 192 KB
    }
}
