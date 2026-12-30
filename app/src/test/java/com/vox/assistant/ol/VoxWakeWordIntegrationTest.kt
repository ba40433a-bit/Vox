package com.vox.assistant.ol

import android.app.Service
import com.vox.assistant.ol.VoxNativeBridge.AudioErrorCode
import com.vox.assistant.ol.VoxNativeBridge.AudioFrameOutcome
import com.vox.assistant.ol.VoxNativeBridge.CaptureState
import com.vox.assistant.ol.VoxNativeBridge.VadState
import com.vox.assistant.ol.VoxNativeBridge.VoxNativeAudioApi
import com.vox.assistant.ol.VoxNativeBridge.VoxNativeWakeWordApi
import com.vox.assistant.ol.VoxNativeBridge.WakeCalibrationStatus
import com.vox.assistant.ol.VoxNativeBridge.WakeErrorCode
import com.vox.assistant.ol.VoxNativeBridge.WakeWordTriggerEvent
import com.vox.assistant.ol.data.VoxPreferences
import com.vox.assistant.ol.data.WakePhraseOption
import com.vox.assistant.ol.service.VoxAudioCaptureController
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import com.vox.assistant.ol.service.VoxWakeWordController
import com.vox.assistant.ol.service.WakeWordAcceptedEvent
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.Executor

class VoxWakeWordIntegrationTest {

    private lateinit var tempDir: File

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_wake_integration_test").toFile()
    }

    @After
    fun tearDown() {
        tempDir.deleteRecursively()
    }

    @Test
    fun wake_bridge_validates_inputs_and_handles_missing_so_safely() {
        assertEquals(WakeCalibrationStatus.NOT_CALIBRATED, WakeCalibrationStatus.fromNativeOrdinal(0))
        assertEquals(WakeCalibrationStatus.TEST_TEMPLATES_ONLY, WakeCalibrationStatus.fromNativeOrdinal(1))
        assertEquals(WakeCalibrationStatus.VALIDATED, WakeCalibrationStatus.fromNativeOrdinal(2))
        assertEquals(WakeCalibrationStatus.NOT_CALIBRATED, WakeCalibrationStatus.fromNativeOrdinal(99))

        assertEquals(WakeErrorCode.NONE, WakeErrorCode.fromNativeCode(0))
        assertEquals(WakeErrorCode.NOT_CALIBRATED, WakeErrorCode.fromNativeCode(6))
        assertEquals(WakeErrorCode.INTERNAL_ERROR, WakeErrorCode.fromNativeCode(999))

        assertEquals(
            WakeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = -1, sensitivity = 0.8f)
        )
        assertEquals(
            WakeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = 1, sensitivity = 0.8f)
        )
        assertEquals(
            WakeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = 2, sensitivity = 0.8f)
        )
        assertEquals(
            WakeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = 3, sensitivity = 0.8f)
        )
        assertEquals(
            WakeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = 0, sensitivity = Float.NaN)
        )
        assertEquals(
            WakeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = 0, sensitivity = 0.8f, cooldownMs = 20000)
        )

        assertEquals(WakeErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.initializeWakeWord())
        assertEquals(WakeErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.shutdownWakeWord())
        assertEquals(WakeErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.resetWakeWord())
        assertEquals(
            WakeErrorCode.LIBRARY_UNAVAILABLE,
            VoxNativeBridge.configureWakeWord(enabled = true, phraseOrdinal = 0, sensitivity = 0.85f)
        )
        assertEquals(WakeErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.setWakeWordPaused(true))
        assertEquals(WakeCalibrationStatus.NOT_CALIBRATED, VoxNativeBridge.getWakeCalibrationStatus())
        val diag = VoxNativeBridge.getWakeDiagnostics()
        assertTrue(diag.contains("calibration=NOT_CALIBRATED"))
        assertTrue(diag.contains("LIBRARY_UNAVAILABLE"))
    }

    @Test
    fun canonical_phrase_mapping_only_accepts_approved_phrases() {
        assertEquals(listOf(WakePhraseOption.HEY_VOX), WakePhraseOption.entries)
        assertEquals(WakePhraseOption.HEY_VOX, WakePhraseOption.fromLabel("Okay Vox"))
        assertEquals(WakePhraseOption.HEY_VOX, WakePhraseOption.fromLabel("Vox Listen"))
        assertEquals(0, VoxWakeWordController.canonicalPhraseOrdinal(WakePhraseOption.HEY_VOX))

        assertEquals(WakePhraseOption.HEY_VOX, VoxWakeWordController.phraseFromCanonicalOrdinal(0))
        assertNull(VoxWakeWordController.phraseFromCanonicalOrdinal(1))
        assertNull(VoxWakeWordController.phraseFromCanonicalOrdinal(2))
        assertNull(VoxWakeWordController.phraseFromCanonicalOrdinal(-1))
        assertNull(VoxWakeWordController.phraseFromCanonicalOrdinal(3))
    }

    @Test
    fun production_controller_never_accepts_triggers_while_uncalibrated_or_test_only() {
        val fakeWakeApi = FakeWakeWordApi(calibrationStatus = WakeCalibrationStatus.TEST_TEMPLATES_ONLY)
        val executor = ManualQueueExecutor()
        val accepted = mutableListOf<WakeWordAcceptedEvent>()

        val controller = VoxWakeWordController(
            wakeApi = fakeWakeApi,
            dispatchExecutor = executor,
            onWakeAccepted = { accepted.add(it) },
            allowTestCalibrationForTesting = false
        )

        assertEquals(
            WakeErrorCode.NONE,
            controller.syncPreferences(VoxPreferences(alwaysListening = true, wakePhrase = WakePhraseOption.HEY_VOX))
        )

        controller.onFrameOutcome(
            AudioFrameOutcome(
                error = AudioErrorCode.NONE,
                vadState = VadState.SPEECH_START,
                denoisedSamples = 320,
                wakeTriggered = true,
                wakeTriggerEvent = WakeWordTriggerEvent(sequence = 1L, phraseOrdinal = 0, confidence = 0.92f)
            )
        )
        assertEquals(0, executor.pendingCount())
        assertTrue(accepted.isEmpty())

        fakeWakeApi.calibrationStatus = WakeCalibrationStatus.NOT_CALIBRATED
        controller.syncPreferences(VoxPreferences(alwaysListening = true, wakePhrase = WakePhraseOption.HEY_VOX))
        controller.onFrameOutcome(
            AudioFrameOutcome(
                error = AudioErrorCode.NONE,
                vadState = VadState.SPEECH,
                denoisedSamples = 320,
                wakeTriggered = true,
                wakeTriggerEvent = WakeWordTriggerEvent(sequence = 2L, phraseOrdinal = 0, confidence = 0.95f)
            )
        )
        assertEquals(0, executor.pendingCount())
        assertTrue(accepted.isEmpty())
    }

    @Test
    fun native_engine_enabled_only_when_validated_and_unsuppressed() {
        val fakeWakeApi = FakeWakeWordApi(calibrationStatus = WakeCalibrationStatus.NOT_CALIBRATED)
        val executor = ManualQueueExecutor()
        val controller = VoxWakeWordController(
            wakeApi = fakeWakeApi,
            dispatchExecutor = executor,
            onWakeAccepted = {},
            allowTestCalibrationForTesting = false
        )
        val enabledPrefs = VoxPreferences(alwaysListening = true, wakePhrase = WakePhraseOption.HEY_VOX)

        // 1. NOT_CALIBRATED must never enable native wake detection.
        assertEquals(WakeErrorCode.NONE, controller.syncPreferences(enabledPrefs))
        assertTrue(fakeWakeApi.initialized)
        assertFalse(fakeWakeApi.lastEnabled)
        controller.pause()
        assertTrue(fakeWakeApi.paused)
        assertEquals(WakeErrorCode.NONE, controller.resume())
        assertFalse(fakeWakeApi.paused)
        assertFalse(fakeWakeApi.lastEnabled)

        // 2. TEST_TEMPLATES_ONLY must never enable native wake detection.
        fakeWakeApi.calibrationStatus = WakeCalibrationStatus.TEST_TEMPLATES_ONLY
        assertEquals(WakeErrorCode.NONE, controller.syncPreferences(enabledPrefs))
        assertFalse(fakeWakeApi.lastEnabled)

        // Even with allowTestCalibrationForTesting = true, native engine stays disabled for TEST_TEMPLATES_ONLY.
        val testFlagApi = FakeWakeWordApi(calibrationStatus = WakeCalibrationStatus.TEST_TEMPLATES_ONLY)
        val testFlagController = VoxWakeWordController(
            wakeApi = testFlagApi,
            dispatchExecutor = ManualQueueExecutor(),
            onWakeAccepted = {},
            allowTestCalibrationForTesting = true
        )
        assertEquals(WakeErrorCode.NONE, testFlagController.syncPreferences(enabledPrefs))
        assertTrue(testFlagApi.initialized)
        assertFalse(testFlagApi.lastEnabled)

        // 3. VALIDATED permits native wake detection when all other safety conditions allow it.
        fakeWakeApi.calibrationStatus = WakeCalibrationStatus.VALIDATED
        assertEquals(WakeErrorCode.NONE, controller.syncPreferences(enabledPrefs))
        assertTrue(fakeWakeApi.lastEnabled)

        // 4. Paused state still disables native detection.
        assertEquals(WakeErrorCode.NONE, controller.pause())
        assertTrue(fakeWakeApi.paused)
        assertEquals(WakeErrorCode.NONE, controller.syncPreferences(enabledPrefs))
        assertFalse(fakeWakeApi.lastEnabled)
        assertEquals(WakeErrorCode.NONE, controller.resume())
        assertFalse(fakeWakeApi.paused)
        assertTrue(fakeWakeApi.lastEnabled)

        // 5. Command capture still disables native detection.
        controller.setCommandCaptureActive(true)
        assertFalse(fakeWakeApi.lastEnabled)
        controller.setCommandCaptureActive(false)
        assertTrue(fakeWakeApi.lastEnabled)

        // 6. TTS suppression still disables native detection.
        controller.setTtsSuppressing(true)
        assertFalse(fakeWakeApi.lastEnabled)
        controller.setTtsSuppressing(false)
        assertTrue(fakeWakeApi.lastEnabled)
    }

    @Test
    fun controller_dispatches_asynchronously_and_rejects_duplicates_stale_and_suppressed_events() {
        val fakeWakeApi = FakeWakeWordApi(calibrationStatus = WakeCalibrationStatus.VALIDATED)
        val executor = ManualQueueExecutor()
        val accepted = mutableListOf<WakeWordAcceptedEvent>()

        val controller = VoxWakeWordController(
            wakeApi = fakeWakeApi,
            dispatchExecutor = executor,
            onWakeAccepted = { accepted.add(it) },
            allowTestCalibrationForTesting = false
        )

        controller.syncPreferences(
            VoxPreferences(
                alwaysListening = true,
                wakePhrase = WakePhraseOption.HEY_VOX,
                sensitivity = 0.80f
            )
        )
        assertTrue(fakeWakeApi.initialized)
        assertEquals(0, fakeWakeApi.lastPhraseOrdinal)
        assertTrue(fakeWakeApi.lastEnabled)

        // Unapproved phrase ordinals (1/2) must be rejected when HEY_VOX=0 is active.
        controller.onFrameOutcome(triggerOutcome(sequence = 1L, phraseOrdinal = 1))
        controller.onFrameOutcome(triggerOutcome(sequence = 2L, phraseOrdinal = 2))
        assertEquals(0, executor.pendingCount())

        // Valid trigger queues asynchronously without blocking caller thread.
        controller.onFrameOutcome(triggerOutcome(sequence = 5L, phraseOrdinal = 0, confidence = 0.88f))
        assertEquals(1, executor.pendingCount())
        assertTrue("Dispatch must happen on executor, not caller thread", accepted.isEmpty())

        // Duplicate or older sequence must be rejected before queueing.
        controller.onFrameOutcome(triggerOutcome(sequence = 5L, phraseOrdinal = 0))
        controller.onFrameOutcome(triggerOutcome(sequence = 4L, phraseOrdinal = 0))
        assertEquals(1, executor.pendingCount())

        executor.drainAll()
        assertEquals(1, accepted.size)
        assertEquals(5L, accepted[0].sequence)
        assertEquals(WakePhraseOption.HEY_VOX, accepted[0].phrase)
        assertEquals(0.88f, accepted[0].confidence, 0.001f)

        // Pause invalidates queued trigger before execution if paused before executor runs.
        controller.onFrameOutcome(triggerOutcome(sequence = 6L, phraseOrdinal = 0))
        assertEquals(1, executor.pendingCount())
        controller.pause()
        assertTrue(fakeWakeApi.paused)
        executor.drainAll()
        assertEquals(1, accepted.size)

        // Trigger while command capture or TTS suppression is active must be rejected.
        controller.resume()
        assertFalse(fakeWakeApi.paused)
        controller.setCommandCaptureActive(true)
        assertFalse(fakeWakeApi.lastEnabled)
        controller.onFrameOutcome(triggerOutcome(sequence = 7L, phraseOrdinal = 0))
        executor.drainAll()
        assertEquals(1, accepted.size)

        controller.setCommandCaptureActive(false)
        controller.setTtsSuppressing(true)
        assertFalse(fakeWakeApi.lastEnabled)
        controller.onFrameOutcome(triggerOutcome(sequence = 8L, phraseOrdinal = 0))
        executor.drainAll()
        assertEquals(1, accepted.size)

        // Clearing suppression allows monotonically newer trigger to dispatch cleanly.
        controller.setTtsSuppressing(false)
        assertTrue(fakeWakeApi.lastEnabled)
        controller.onFrameOutcome(triggerOutcome(sequence = 9L, phraseOrdinal = 0, confidence = 0.91f))
        executor.drainAll()
        assertEquals(2, accepted.size)
        assertEquals(9L, accepted[1].sequence)
    }

    @Test
    fun service_coordinator_pause_and_resume_preserve_always_listening_and_gate_wake_triggers() {
        val host = FakeWakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 1))
        assertTrue(host.serviceRunningState)
        assertFalse(host.wakePausedState)

        // Pause wake monitoring: preserves alwaysListening = true and service running.
        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_PAUSE_WAKE, startId = 2))
        assertTrue(host.alwaysListeningState)
        assertTrue(host.serviceRunningState)
        assertTrue(host.wakePausedState)
        assertEquals(1, host.pauseWakeCalls)
        assertTrue(host.refreshNotificationCalls >= 2)

        // Wake word triggers must be ignored while paused.
        assertFalse(coordinator.onWakeWordDetected())
        assertFalse(host.commandListeningState)

        // Resume wake monitoring restores active listening.
        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_RESUME_WAKE, startId = 3))
        assertTrue(host.alwaysListeningState)
        assertTrue(host.serviceRunningState)
        assertFalse(host.wakePausedState)
        assertEquals(1, host.resumeWakeCalls)

        // Valid wake trigger while active enters single command listening and suppresses duplicate triggers.
        assertTrue(coordinator.onWakeWordDetected())
        assertTrue(host.commandListeningState)
        assertFalse(coordinator.onWakeWordDetected())

        // Finish command capture: stays in alwaysListening STICKY mode.
        val token = coordinator.currentAttemptTokenForTesting()
        assertTrue(coordinator.onSingleCommandRecognitionFinished(token))
        assertFalse(host.commandListeningState)
        assertTrue(host.serviceRunningState)

        // Explicit stop clears everything including alwaysListening and wakePaused.
        assertEquals(Service.START_NOT_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 4))
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        assertFalse(host.wakePausedState)
        assertFalse(coordinator.onWakeWordDetected())
    }

    @Test
    fun service_coordinator_resume_fails_closed_if_mic_permission_lost_or_stream_unavailable() {
        val host = FakeWakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = false
        )
        val coordinator = VoxForegroundServiceCoordinator(host)
        coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 10)
        coordinator.onStartCommand(VoxCommandService.ACTION_PAUSE_WAKE, startId = 11)

        host.resumeShouldSucceed = false
        val mode = coordinator.onStartCommand(VoxCommandService.ACTION_RESUME_WAKE, startId = 12)
        assertEquals(Service.START_NOT_STICKY, mode)
        assertFalse(host.serviceRunningState)
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertTrue(host.stoppedStartIds.contains(12))
    }

    @Test
    fun audio_capture_controller_forwards_only_wake_triggered_outcomes() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val outcomes = mutableListOf<AudioFrameOutcome>()
        var nextTrigger = false
        val fakeAudio = object : VoxNativeAudioApi {
            override fun isEngineInitialized(): Boolean = true
            override fun isAudioInitialized(): Boolean = true
            override fun initializeAudio(sampleRateHz: Int, channels: Int, frameSamples: Int): AudioErrorCode =
                AudioErrorCode.NONE
            override fun configureNoiseReduction(enabled: Boolean, strength: Float): AudioErrorCode =
                AudioErrorCode.NONE
            override fun configureVad(sensitivity: Float, minSpeechFrames: Int, hangoverFrames: Int): AudioErrorCode =
                AudioErrorCode.NONE
            override fun setCaptureState(state: CaptureState): AudioErrorCode = AudioErrorCode.NONE
            override fun submitPcm16Frame(
                samples: ShortArray,
                sampleCount: Int,
                denoisedOut: ShortArray?
            ): AudioFrameOutcome {
                if (denoisedOut != null) {
                    for (i in 0 until sampleCount) denoisedOut[i] = samples[i]
                }
                val event = if (nextTrigger) {
                    WakeWordTriggerEvent(sequence = 1L, phraseOrdinal = 0, confidence = 0.89f)
                } else {
                    null
                }
                return AudioFrameOutcome(
                    error = AudioErrorCode.NONE,
                    vadState = VadState.SPEECH,
                    denoisedSamples = sampleCount,
                    wakeTriggered = nextTrigger,
                    wakeTriggerEvent = event
                )
            }
            override fun recordDroppedFrame(): AudioErrorCode = AudioErrorCode.NONE
            override fun shutdownAudio(): AudioErrorCode = AudioErrorCode.NONE
        }

        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = { _, _, _ -> },
            nativeAudio = fakeAudio
        )
        controller.setWakeOutcomeListener { outcomes.add(it) }

        nextTrigger = false
        assertTrue(controller.processCapturedFrame(ShortArray(320) { 100 }, 320))
        assertTrue(outcomes.isEmpty())

        nextTrigger = true
        assertTrue(controller.processCapturedFrame(ShortArray(320) { 1000 }, 320))
        assertEquals(1, outcomes.size)
        assertEquals(1L, outcomes[0].wakeTriggerEvent?.sequence)
    }

    private fun triggerOutcome(
        sequence: Long,
        phraseOrdinal: Int,
        confidence: Float = 0.90f
    ): AudioFrameOutcome = AudioFrameOutcome(
        error = AudioErrorCode.NONE,
        vadState = VadState.SPEECH_START,
        denoisedSamples = 320,
        wakeTriggered = true,
        wakeTriggerEvent = WakeWordTriggerEvent(
            sequence = sequence,
            phraseOrdinal = phraseOrdinal,
            confidence = confidence
        )
    )

    private class ManualQueueExecutor : Executor {
        private val queue = ArrayDeque<Runnable>()

        override fun execute(command: Runnable) {
            queue.addLast(command)
        }

        fun pendingCount(): Int = queue.size

        fun drainAll() {
            while (queue.isNotEmpty()) {
                queue.removeFirst().run()
            }
        }
    }

    private class FakeWakeWordApi(
        var calibrationStatus: WakeCalibrationStatus = WakeCalibrationStatus.NOT_CALIBRATED
    ) : VoxNativeWakeWordApi {
        var initialized: Boolean = false
        var lastEnabled: Boolean = false
        var lastPhraseOrdinal: Int = 0
        var lastSensitivity: Float = 0.85f
        var paused: Boolean = false
        var resetCalls: Int = 0

        override fun initializeWakeWord(): WakeErrorCode {
            initialized = true
            return WakeErrorCode.NONE
        }

        override fun shutdownWakeWord(): WakeErrorCode {
            initialized = false
            paused = false
            return WakeErrorCode.NONE
        }

        override fun resetWakeWord(): WakeErrorCode {
            resetCalls++
            return if (initialized) WakeErrorCode.NONE else WakeErrorCode.NOT_INITIALIZED
        }

        override fun configureWakeWord(
            enabled: Boolean,
            phraseOrdinal: Int,
            sensitivity: Float,
            cooldownMs: Int
        ): WakeErrorCode {
            if (!initialized) return WakeErrorCode.NOT_INITIALIZED
            lastEnabled = enabled
            lastPhraseOrdinal = phraseOrdinal
            lastSensitivity = sensitivity
            return WakeErrorCode.NONE
        }

        override fun setWakeWordPaused(paused: Boolean): WakeErrorCode {
            if (!initialized) return WakeErrorCode.NOT_INITIALIZED
            this.paused = paused
            return WakeErrorCode.NONE
        }

        override fun getWakeCalibrationStatus(): WakeCalibrationStatus = calibrationStatus

        override fun getWakeDiagnostics(): String =
            "initialized=$initialized;enabled=$lastEnabled;paused=$paused;calibration=${calibrationStatus.name}"
    }

    private class FakeWakeServiceHost(
        var alwaysListeningState: Boolean = false,
        var micPermission: Boolean = true,
        var speechRecognizerAvailable: Boolean = false,
        var resumeShouldSucceed: Boolean = true,
        var wakeWordCalibrated: Boolean = true
    ) : VoxForegroundServiceHost {
        var serviceRunningState: Boolean = false
        var commandListeningState: Boolean = false
        var wakePausedState: Boolean = false
        var statusBannerState: String? = null
        var capturing: Boolean = false
        var pauseWakeCalls: Int = 0
        var resumeWakeCalls: Int = 0
        var refreshNotificationCalls: Int = 0
        var stopForegroundNotificationCalls: Int = 0
        val stoppedStartIds = mutableListOf<Int>()

        override fun promoteToForeground(): Boolean = micPermission
        override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState
        override fun setAlwaysListeningEnabled(enabled: Boolean) { alwaysListeningState = enabled }
        override fun hasMicPermission(): Boolean = micPermission
        override fun isSpeechRecognizerAvailable(): Boolean = speechRecognizerAvailable
        override fun isAudioCapturing(): Boolean = capturing
        override fun startAudioLevelMonitoring(): Boolean {
            capturing = true
            return true
        }
        override fun stopAudioCapture() { capturing = false }
        override fun cancelUtteranceSessions() {}
        override fun setServiceRunning(running: Boolean) { serviceRunningState = running }
        override fun setCommandListening(listening: Boolean) { commandListeningState = listening }
        override fun setStatusBanner(message: String?) { statusBannerState = message }
        override fun stopForegroundNotification() { stopForegroundNotificationCalls++ }
        override fun stopServiceSelf(startId: Int) { stoppedStartIds.add(startId) }
        override fun logWarning(message: String, error: Throwable?) {}
        override fun isWakeWordPaused(): Boolean = wakePausedState
        override fun pauseWakeWordMonitoring() {
            pauseWakeCalls++
            capturing = false
        }
        override fun resumeWakeWordMonitoring(): Boolean {
            resumeWakeCalls++
            if (!resumeShouldSucceed) return false
            capturing = true
            return true
        }
        override fun setWakeWordPausedState(paused: Boolean) { wakePausedState = paused }
        override fun refreshForegroundNotification() { refreshNotificationCalls++ }
        override fun isWakeWordCalibrated(): Boolean = wakeWordCalibrated
    }
}
