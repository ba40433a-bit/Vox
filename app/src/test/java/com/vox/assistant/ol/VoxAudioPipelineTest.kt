package com.vox.assistant.ol

import com.vox.assistant.ol.VoxNativeBridge.AudioErrorCode
import com.vox.assistant.ol.VoxNativeBridge.CaptureState
import com.vox.assistant.ol.VoxNativeBridge.VadState
import com.vox.assistant.ol.service.VoxAudioCaptureController
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.file.Files

class VoxAudioPipelineTest {

    private lateinit var tempDir: File

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_audio_pipeline_test").toFile()
    }

    @After
    fun tearDown() {
        tempDir.deleteRecursively()
    }

    @Test
    fun audio_error_codes_match_native_contract() {
        assertEquals(AudioErrorCode.NONE, AudioErrorCode.fromNativeCode(0))
        assertEquals(AudioErrorCode.INVALID_CONFIG, AudioErrorCode.fromNativeCode(1))
        assertEquals(AudioErrorCode.ALREADY_INITIALIZED, AudioErrorCode.fromNativeCode(2))
        assertEquals(AudioErrorCode.NOT_INITIALIZED, AudioErrorCode.fromNativeCode(3))
        assertEquals(AudioErrorCode.INVALID_BUFFER, AudioErrorCode.fromNativeCode(4))
        assertEquals(AudioErrorCode.BUFFER_OVERFLOW, AudioErrorCode.fromNativeCode(5))
        assertEquals(AudioErrorCode.BUFFER_UNDERFLOW, AudioErrorCode.fromNativeCode(6))
        assertEquals(AudioErrorCode.INTERNAL_ERROR, AudioErrorCode.fromNativeCode(7))
        assertEquals(AudioErrorCode.INTERNAL_ERROR, AudioErrorCode.fromNativeCode(999))
    }

    @Test
    fun vad_state_mapping_and_activity_flags_are_exact() {
        assertEquals(VadState.SILENCE, VadState.fromNativeOrdinal(0))
        assertEquals(VadState.SPEECH_START, VadState.fromNativeOrdinal(1))
        assertEquals(VadState.SPEECH, VadState.fromNativeOrdinal(2))
        assertEquals(VadState.SPEECH_END, VadState.fromNativeOrdinal(3))
        assertEquals(VadState.UNKNOWN, VadState.fromNativeOrdinal(99))

        assertFalse(VadState.SILENCE.isSpeechActive)
        assertTrue(VadState.SPEECH_START.isSpeechActive)
        assertTrue(VadState.SPEECH.isSpeechActive)
        assertFalse(VadState.SPEECH_END.isSpeechActive)
    }

    @Test
    fun audio_bridge_validates_invalid_configs_and_buffers_safely() {
        assertEquals(
            AudioErrorCode.INVALID_CONFIG,
            VoxNativeBridge.initializeAudio(sampleRateHz = 12345, channels = 1, frameSamples = 320)
        )
        assertEquals(
            AudioErrorCode.INVALID_CONFIG,
            VoxNativeBridge.initializeAudio(sampleRateHz = 16000, channels = 2, frameSamples = 320)
        )
        assertEquals(
            AudioErrorCode.INVALID_CONFIG,
            VoxNativeBridge.initializeAudio(sampleRateHz = 16000, channels = 1, frameSamples = 16)
        )
        assertEquals(
            AudioErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureVad(sensitivity = 0.7f, minSpeechFrames = 0, hangoverFrames = 10)
        )

        val empty = ShortArray(0)
        assertEquals(AudioErrorCode.INVALID_BUFFER, VoxNativeBridge.submitPcm16Frame(empty).error)

        val frame = ShortArray(320)
        assertEquals(
            AudioErrorCode.INVALID_BUFFER,
            VoxNativeBridge.submitPcm16Frame(frame, sampleCount = 500).error
        )
        val tooSmallOut = ShortArray(100)
        assertEquals(
            AudioErrorCode.INVALID_BUFFER,
            VoxNativeBridge.submitPcm16Frame(frame, sampleCount = 320, denoisedOut = tooSmallOut).error
        )
    }

    @Test
    fun audio_bridge_handles_missing_so_safely_on_jvm_host() {
        assertEquals(AudioErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.initializeAudio())
        assertEquals(AudioErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.shutdownAudio())
        assertEquals(AudioErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.resetAudio())
        assertEquals(
            AudioErrorCode.LIBRARY_UNAVAILABLE,
            VoxNativeBridge.configureNoiseReduction(true, 0.7f)
        )
        assertEquals(
            AudioErrorCode.LIBRARY_UNAVAILABLE,
            VoxNativeBridge.setCaptureState(CaptureState.CAPTURING)
        )
        assertFalse(VoxNativeBridge.isAudioInitialized())
        assertEquals(VadState.UNKNOWN, VoxNativeBridge.getVadState())
        assertTrue(VoxNativeBridge.getAudioDiagnostics().contains("LIBRARY_UNAVAILABLE"))
    }

    @Test
    fun capture_controller_rejects_start_without_mic_permission() {
        val context = TestJvmContext(tempDir, micPermissionGranted = false)
        var lastError: String? = null
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = { telemetry ->
                if (telemetry.errorMessage != null) lastError = telemetry.errorMessage
            }
        )
        val started = controller.start()
        assertFalse("Should not start recording without RECORD_AUDIO permission", started)
        assertFalse(controller.isCapturing())
        assertTrue(lastError?.contains("permission", ignoreCase = true) == true)
        controller.stop()
    }

    @Test
    fun capture_controller_rejects_start_when_native_engine_not_initialized() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = FakeVoxNativeAudioApi(engineInitialized = false, audioInitialized = false)
        var lastError: String? = null
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = { if (it.errorMessage != null) lastError = it.errorMessage },
            onPcm16Frame = null,
            nativeAudio = fakeNative
        )

        assertFalse(controller.start())
        assertFalse(controller.isCapturing())
        assertEquals(0, fakeNative.initializeAudioCalls)
        assertTrue(lastError?.contains("VoxEngine", ignoreCase = true) == true)
    }

    @Test
    fun capture_controller_rejects_start_when_audio_init_fails_after_engine_ready() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = FakeVoxNativeAudioApi(
            engineInitialized = true,
            audioInitialized = false,
            initializeAudioResult = AudioErrorCode.NOT_INITIALIZED
        )
        var lastError: String? = null
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = { if (it.errorMessage != null) lastError = it.errorMessage },
            onPcm16Frame = null,
            nativeAudio = fakeNative
        )

        assertFalse(controller.start())
        assertEquals(1, fakeNative.initializeAudioCalls)
        assertTrue(lastError?.contains("NOT_INITIALIZED") == true)
    }

    @Test
    fun capture_controller_delivers_denoised_pcm16_using_reusable_buffer() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = FakeVoxNativeAudioApi(
            engineInitialized = true,
            audioInitialized = true,
            denoisedSampleTransform = { rawSample -> (rawSample / 4).toShort() }
        )
        val deliveredArrays = mutableListOf<ShortArray>()
        val deliveredSnapshots = mutableListOf<ShortArray>()
        val deliveredCounts = mutableListOf<Int>()
        val deliveredVadFlags = mutableListOf<Boolean>()
        val telemetries = mutableListOf<com.vox.assistant.ol.service.VoxAudioTelemetry>()

        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = { telemetries.add(it) },
            onPcm16Frame = { buffer, count, isSpeech ->
                deliveredArrays.add(buffer)
                deliveredSnapshots.add(buffer.copyOf(count))
                deliveredCounts.add(count)
                deliveredVadFlags.add(isSpeech)
            },
            nativeAudio = fakeNative
        )

        val rawFrame = ShortArray(320) { 4000 }
        assertTrue(controller.processCapturedFrame(rawFrame, 320))
        assertTrue(controller.processCapturedFrame(rawFrame, 320))

        assertEquals(2, deliveredSnapshots.size)
        assertEquals(320, deliveredCounts[0])
        assertEquals(320, deliveredCounts[1])
        assertTrue(deliveredVadFlags[0])
        // Reusable buffer identity must remain identical across frames (zero per-frame allocation)
        org.junit.Assert.assertSame(controller.currentDenoisedBufferRefForTesting(), deliveredArrays[0])
        org.junit.Assert.assertSame(deliveredArrays[0], deliveredArrays[1])
        // Downstream consumer receives denoised samples (1000), not raw samples (4000)
        assertEquals(1000.toShort(), deliveredSnapshots[0][0])
        assertEquals(1000.toShort(), deliveredSnapshots[1][319])
        assertEquals(0L, telemetries.last().droppedFrames)
        assertEquals(2L, telemetries.last().framesSubmitted)
    }

    @Test
    fun partial_native_buffering_does_not_emit_stale_buffer_or_drop_frame() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = FakeVoxNativeAudioApi(
            engineInitialized = true,
            audioInitialized = true,
            overrideOutcome = VoxNativeBridge.AudioFrameOutcome(
                error = AudioErrorCode.NONE,
                vadState = VadState.SILENCE,
                denoisedSamples = 0
            )
        )
        var listenerInvocations = 0
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = { _, _, _ -> listenerInvocations++ },
            nativeAudio = fakeNative
        )

        assertTrue(controller.processCapturedFrame(ShortArray(160) { 900 }, 160))
        assertEquals(0, listenerInvocations)
        assertEquals(0, fakeNative.recordedDroppedFrames)
    }

    @Test
    fun normal_silence_frames_do_not_increment_dropped_frame_counters() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = FakeVoxNativeAudioApi(
            engineInitialized = true,
            audioInitialized = true,
            vadStateToReturn = VadState.SILENCE,
            denoisedSampleTransform = { 0.toShort() }
        )
        val telemetries = mutableListOf<com.vox.assistant.ol.service.VoxAudioTelemetry>()
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = { telemetries.add(it) },
            onPcm16Frame = { _, _, _ -> },
            nativeAudio = fakeNative
        )

        val silence = ShortArray(320) { 0 }
        repeat(5) {
            assertTrue(controller.processCapturedFrame(silence, 320))
        }

        assertEquals(5L, telemetries.last().framesSubmitted)
        assertEquals(0L, telemetries.last().droppedFrames)
        assertEquals(0, fakeNative.recordedDroppedFrames)
    }

    @Test
    fun native_failure_and_out_of_bounds_output_fail_closed_and_wipe_buffer() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = FakeVoxNativeAudioApi(engineInitialized = true, audioInitialized = true)
        var listenerInvocations = 0
        val telemetries = mutableListOf<com.vox.assistant.ol.service.VoxAudioTelemetry>()
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = { telemetries.add(it) },
            onPcm16Frame = { _, _, _ -> listenerInvocations++ },
            nativeAudio = fakeNative
        )

        // Seed buffer with non-zero denoised output first.
        assertTrue(controller.processCapturedFrame(ShortArray(320) { 2000 }, 320))
        assertEquals(1, listenerInvocations)

        // Simulate recoverable native processing error: must wipe buffer, record drop, keep loop alive.
        fakeNative.overrideOutcome = VoxNativeBridge.AudioFrameOutcome(
            error = AudioErrorCode.INTERNAL_ERROR,
            vadState = VadState.UNKNOWN,
            denoisedSamples = 0
        )
        assertTrue(controller.processCapturedFrame(ShortArray(320) { 2000 }, 320))
        assertEquals(1, listenerInvocations)
        assertEquals(1, fakeNative.recordedDroppedFrames)
        assertEquals(1L, telemetries.last().droppedFrames)
        assertTrue(controller.currentDenoisedBufferRefForTesting().all { it == 0.toShort() })

        // Simulate out-of-bounds native sample count: must wipe buffer and record drop.
        fakeNative.overrideOutcome = VoxNativeBridge.AudioFrameOutcome(
            error = AudioErrorCode.NONE,
            vadState = VadState.SPEECH,
            denoisedSamples = controller.currentDenoisedBufferRefForTesting().size + 10
        )
        assertTrue(controller.processCapturedFrame(ShortArray(320) { 2000 }, 320))
        assertEquals(1, listenerInvocations)
        assertEquals(2, fakeNative.recordedDroppedFrames)
        assertEquals(2L, telemetries.last().droppedFrames)

        // Simulate native engine shutdown mid-capture: must return false to halt capture loop.
        fakeNative.overrideOutcome = VoxNativeBridge.AudioFrameOutcome(
            error = AudioErrorCode.NOT_INITIALIZED,
            vadState = VadState.UNKNOWN,
            denoisedSamples = 0
        )
        assertFalse(controller.processCapturedFrame(ShortArray(320) { 2000 }, 320))
        assertEquals(1, listenerInvocations)
    }

    private class FakeVoxNativeAudioApi(
        var engineInitialized: Boolean = true,
        var audioInitialized: Boolean = true,
        var initializeAudioResult: AudioErrorCode = AudioErrorCode.NONE,
        var vadStateToReturn: VadState = VadState.SPEECH,
        var overrideOutcome: VoxNativeBridge.AudioFrameOutcome? = null,
        val denoisedSampleTransform: (Short) -> Short = { it }
    ) : VoxNativeBridge.VoxNativeAudioApi {
        var initializeAudioCalls: Int = 0
        var recordedDroppedFrames: Int = 0

        override fun isEngineInitialized(): Boolean = engineInitialized
        override fun isAudioInitialized(): Boolean = audioInitialized

        override fun initializeAudio(
            sampleRateHz: Int,
            channels: Int,
            frameSamples: Int
        ): AudioErrorCode {
            initializeAudioCalls++
            if (initializeAudioResult == AudioErrorCode.NONE) {
                audioInitialized = true
            }
            return initializeAudioResult
        }

        override fun configureNoiseReduction(enabled: Boolean, strength: Float): AudioErrorCode =
            if (engineInitialized && audioInitialized) AudioErrorCode.NONE else AudioErrorCode.NOT_INITIALIZED

        override fun configureVad(
            sensitivity: Float,
            minSpeechFrames: Int,
            hangoverFrames: Int
        ): AudioErrorCode =
            if (engineInitialized && audioInitialized) AudioErrorCode.NONE else AudioErrorCode.NOT_INITIALIZED

        override fun setCaptureState(state: CaptureState): AudioErrorCode = AudioErrorCode.NONE

        override fun submitPcm16Frame(
            samples: ShortArray,
            sampleCount: Int,
            denoisedOut: ShortArray?
        ): VoxNativeBridge.AudioFrameOutcome {
            overrideOutcome?.let { return it }
            if (denoisedOut != null) {
                for (i in 0 until sampleCount) {
                    denoisedOut[i] = denoisedSampleTransform(samples[i])
                }
            }
            return VoxNativeBridge.AudioFrameOutcome(
                error = AudioErrorCode.NONE,
                vadState = vadStateToReturn,
                denoisedSamples = sampleCount
            )
        }

        override fun recordDroppedFrame(): AudioErrorCode {
            recordedDroppedFrames++
            return AudioErrorCode.NONE
        }

        override fun shutdownAudio(): AudioErrorCode {
            audioInitialized = false
            return AudioErrorCode.NONE
        }
    }
}

