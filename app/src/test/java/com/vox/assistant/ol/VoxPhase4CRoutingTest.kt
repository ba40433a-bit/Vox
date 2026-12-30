package com.vox.assistant.ol

import android.content.Context
import com.vox.assistant.ol.auth.EmbeddingExtractionResult
import com.vox.assistant.ol.auth.OlUnprovisionedSpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.service.CommandExecutor
import com.vox.assistant.ol.service.OlSpeechRecognitionResult
import com.vox.assistant.ol.service.OlSpeechSynthesisResult
import com.vox.assistant.ol.service.UnavailableOlSpeechRecognizer
import com.vox.assistant.ol.service.UnavailableOlSpeechSynthesizer
import com.vox.assistant.ol.service.UtteranceConsumptionResult
import com.vox.assistant.ol.service.VoxPcmRoutingMode
import com.vox.assistant.ol.service.VoxUtteranceRingBuffer
import com.vox.assistant.ol.service.VoxUtteranceSessionCoordinator
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files

/**
 * Pure JVM JUnit 4 tests for session-bound PCM16 routing, API 24–32 / API 33+ branching,
 * stale/duplicate callback rejection, buffer wiping, and strict fail-closed behavior while
 * OL Custom Technology speaker/speech engines are pending implementation.
 */
class VoxPhase4CRoutingTest {

    private lateinit var tempDir: File
    private lateinit var appContext: Context

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_routing_test").toFile()
        appContext = TestJvmContext(tempDir)
        VoxAuthorizationGateRegistry.resetForTesting()
    }

    @After
    fun tearDown() {
        VoxAuthorizationGateRegistry.resetForTesting()
        tempDir.deleteRecursively()
    }

    @Test
    fun routing_mode_selects_api24_32_and_api33_plus_paths_accurately() {
        assertEquals(VoxPcmRoutingMode.UNSUPPORTED, VoxUtteranceSessionCoordinator.selectRoutingMode(23))
        assertEquals(VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32, VoxUtteranceSessionCoordinator.selectRoutingMode(24))
        assertEquals(VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32, VoxUtteranceSessionCoordinator.selectRoutingMode(28))
        assertEquals(VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32, VoxUtteranceSessionCoordinator.selectRoutingMode(31))
        assertEquals(VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32, VoxUtteranceSessionCoordinator.selectRoutingMode(32))
        assertEquals(VoxPcmRoutingMode.SHARED_PIPE_API33, VoxUtteranceSessionCoordinator.selectRoutingMode(33))
        assertEquals(VoxPcmRoutingMode.SHARED_PIPE_API33, VoxUtteranceSessionCoordinator.selectRoutingMode(36))
    }

    @Test
    fun session_coordinator_prevents_audio_text_mismatch_and_duplicate_callbacks() {
        var nowMs = 1_000L
        val buffer = VoxUtteranceRingBuffer(capacitySamples = 16000 * 2)
        val coordinator = VoxUtteranceSessionCoordinator(
            buffer = buffer,
            maxSessionAgeMs = 10_000L,
            clockMs = { nowMs }
        )

        val session1 = coordinator.beginSession(sdkInt = 33)
        val frame1 = ShortArray(8000) { (it % 100).toShort() }
        assertTrue(coordinator.appendPcm16(session1, frame1, frame1.size))

        val session2 = coordinator.beginSession(sdkInt = 33)
        assertEquals(0, coordinator.availableSamples())
        val frame2 = ShortArray(8000) { (500 + (it % 100)).toShort() }
        assertTrue(coordinator.appendPcm16(session2, frame2, frame2.size))

        assertFalse(coordinator.appendPcm16(session1, frame1, frame1.size))
        coordinator.cancelSession(session1)
        assertEquals(8000, coordinator.availableSamples())

        val staleConsume = coordinator.consumeForRecognition(session1, minSamples = 4000)
        assertTrue(staleConsume is UtteranceConsumptionResult.Rejected)
        assertEquals(8000, coordinator.availableSamples())

        val validConsume = coordinator.consumeForRecognition(session2, minSamples = 4000)
        assertTrue(validConsume is UtteranceConsumptionResult.Ready)
        val ready = validConsume as UtteranceConsumptionResult.Ready
        assertEquals(session2, ready.sessionId)
        assertEquals(VoxPcmRoutingMode.SHARED_PIPE_API33, ready.routingMode)
        assertArrayEquals(frame2, ready.pcm16)
        assertEquals(0, coordinator.availableSamples())

        val dupConsume = coordinator.consumeForRecognition(session2, minSamples = 4000)
        assertTrue(dupConsume is UtteranceConsumptionResult.Rejected)
    }

    @Test
    fun session_coordinator_rejects_expired_utterance_and_wipes_buffer() {
        var nowMs = 5_000L
        val buffer = VoxUtteranceRingBuffer(capacitySamples = 16000 * 2)
        val coordinator = VoxUtteranceSessionCoordinator(
            buffer = buffer,
            maxSessionAgeMs = 8_000L,
            clockMs = { nowMs }
        )

        val sessionId = coordinator.beginSession(sdkInt = 34)
        val frame = ShortArray(8000) { 1234 }
        assertTrue(coordinator.appendPcm16(sessionId, frame, frame.size))

        nowMs += 9_000L
        assertFalse(coordinator.appendPcm16(sessionId, frame, frame.size))
        assertEquals(0, coordinator.availableSamples())

        val expired = coordinator.consumeForRecognition(sessionId, minSamples = 1000)
        assertTrue(expired is UtteranceConsumptionResult.Rejected)
        assertEquals(0, coordinator.availableSamples())
    }

    @Test
    fun api24_32_buffer_decodes_le_pcm16_and_fails_closed_when_incomplete_or_malformed() {
        val coordinator = VoxUtteranceSessionCoordinator()
        val sessionId = coordinator.beginSession(sdkInt = 28)
        assertEquals(VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32, coordinator.currentRoutingMode())

        assertFalse(coordinator.appendLePcm16Bytes(sessionId, null))
        assertFalse(coordinator.appendLePcm16Bytes(sessionId, ByteArray(0)))
        assertFalse(coordinator.appendLePcm16Bytes(sessionId, byteArrayOf(0x01, 0x02, 0x03)))
        assertFalse(coordinator.appendLePcm16Bytes(sessionId, ByteArray(100), sampleRateHz = 8000))
        assertEquals(0, coordinator.availableSamples())

        val missingRes = coordinator.consumeForRecognition(sessionId, minSamples = 8000)
        assertTrue(missingRes is UtteranceConsumptionResult.Rejected)
        assertTrue((missingRes as UtteranceConsumptionResult.Rejected).reason.contains("Android 7–12"))

        val session2 = coordinator.beginSession(sdkInt = 31)
        val expected = ShortArray(8000) { i -> ((i * 7) % 10000 - 5000).toShort() }
        val bb = ByteBuffer.allocate(expected.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        expected.forEach { bb.putShort(it) }
        assertTrue(coordinator.appendLePcm16Bytes(session2, bb.array(), sampleRateHz = 16000))

        val ready = coordinator.consumeForRecognition(session2, minSamples = 8000)
        assertTrue(ready is UtteranceConsumptionResult.Ready)
        val readyData = ready as UtteranceConsumptionResult.Ready
        assertEquals(VoxPcmRoutingMode.BUFFERED_CAPTURE_API24_32, readyData.routingMode)
        assertArrayEquals(expected, readyData.pcm16)
        assertEquals(0, coordinator.availableSamples())
    }

    @Test
    fun unprovisioned_ol_engines_and_command_gate_fail_closed() {
        val textOnly = CommandExecutor.execute(appContext, "what time is it", pcm16 = null)
        assertFalse(textOnly.succeeded)

        val provider = OlUnprovisionedSpeakerEmbeddingProvider(appContext)
        assertFalse(provider.isModelAvailable())
        val audio = ShortArray(16000) { 1000 }
        val extract = provider.extractEmbedding(audio, 16000)
        assertTrue(extract is EmbeddingExtractionResult.ModelNotProvisioned)

        val stt = UnavailableOlSpeechRecognizer()
        assertFalse(stt.isAvailable())
        assertTrue(stt.recognize(audio, 16000, "en-US") is OlSpeechRecognitionResult.Unavailable)

        val tts = UnavailableOlSpeechSynthesizer()
        assertFalse(tts.isAvailable())
        assertTrue(tts.speak("hello", 0.8f, 1.0f, "en-US") is OlSpeechSynthesisResult.Unavailable)

        val coordinator = VoxUtteranceSessionCoordinator()
        val sId = coordinator.beginSession(sdkInt = 33)
        coordinator.appendPcm16(sId, audio, audio.size)
        assertTrue(coordinator.availableSamples() > 0)
        coordinator.cancelAll()
        assertEquals(0, coordinator.availableSamples())
    }
}
