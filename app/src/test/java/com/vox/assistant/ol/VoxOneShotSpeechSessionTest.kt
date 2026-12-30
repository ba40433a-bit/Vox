package com.vox.assistant.ol

import android.app.Service
import com.vox.assistant.ol.VoxNativeBridge.VadState
import com.vox.assistant.ol.service.OlSpeechRecognitionResult
import com.vox.assistant.ol.service.OlSpeechRecognizer
import com.vox.assistant.ol.service.UnavailableOlSpeechRecognizer
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import com.vox.assistant.ol.service.VoxOneShotSpeechSessionOrchestrator
import com.vox.assistant.ol.service.VoxUtteranceRingBuffer
import com.vox.assistant.ol.service.VoxUtteranceSessionCoordinator
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * JVM unit tests for Phase 4B one-shot speech session orchestration using a fake
 * [OlSpeechRecognizer]. Does NOT claim real OL-STT speech recognition exists.
 */
class VoxOneShotSpeechSessionTest {

    private class ScheduledTask(
        val delayMs: Long,
        val action: () -> Unit,
        var cancelled: Boolean = false
    ) {
        fun cancel() {
            cancelled = true
        }

        fun fireIfActive() {
            if (!cancelled) {
                action()
            }
        }
    }

    private class FakeOlSpeechRecognizer(
        var available: Boolean = true,
        private val onRecognize: (ShortArray, Int, String) -> OlSpeechRecognitionResult = { _, _, _ ->
            OlSpeechRecognitionResult.Recognized("open settings")
        }
    ) : OlSpeechRecognizer {
        val recognizeCalls = AtomicInteger(0)
        val lastPcmRef = AtomicReference<ShortArray?>(null)
        val lastPcmCopy = AtomicReference<ShortArray?>(null)
        val lastSampleRate = AtomicInteger(0)
        val lastLocale = AtomicReference<String?>(null)
        val lastThreadName = AtomicReference<String?>(null)

        override fun isAvailable(): Boolean = available

        override fun recognize(
            pcm16: ShortArray,
            sampleRateHz: Int,
            localeTag: String
        ): OlSpeechRecognitionResult {
            recognizeCalls.incrementAndGet()
            lastPcmRef.set(pcm16)
            lastPcmCopy.set(pcm16.copyOf())
            lastSampleRate.set(sampleRateHz)
            lastLocale.set(localeTag)
            lastThreadName.set(Thread.currentThread().name)
            return onRecognize(pcm16, sampleRateHz, localeTag)
        }
    }

    private class TestRig(
        var alwaysListeningState: Boolean = false,
        var micPermission: Boolean = true,
        var wakeWordCalibrated: Boolean = false,
        var startCaptureResult: Boolean = true,
        var startCaptureError: Throwable? = null,
        val recognizer: OlSpeechRecognizer = FakeOlSpeechRecognizer(),
        val minRecognitionSamples: Int = 640,
        val recognitionExecutor: Executor = Executor { it.run() }
    ) {
        var nowMs: Long = 1_000L
        val buffer = VoxUtteranceRingBuffer(capacitySamples = 16000 * 6)
        val sessionCoordinator = VoxUtteranceSessionCoordinator(
            buffer = buffer,
            maxSessionAgeMs = 15_000L,
            clockMs = { nowMs }
        )
        val scheduledTasks = mutableListOf<ScheduledTask>()
        val transcriptEvents = mutableListOf<Triple<String, ShortArray, Int>>()
        val pcmDuringTranscript = mutableListOf<ShortArray>()
        val warnings = mutableListOf<String>()

        var promoteCalls = 0
        var startCaptureCalls = 0
        var stopCaptureCalls = 0
        var cancelSessionsCalls = 0
        var stopForegroundCalls = 0
        val stoppedStartIds = mutableListOf<Int>()

        var serviceRunningState = false
        var commandListeningState = false
        var wakePausedState = false
        var statusBannerState: String? = null
        var capturing = false
        var syncErrorDuringStart: String? = null

        lateinit var coordinator: VoxForegroundServiceCoordinator
        lateinit var orchestrator: VoxOneShotSpeechSessionOrchestrator

        init {
            orchestrator = VoxOneShotSpeechSessionOrchestrator(
                sessionCoordinator = sessionCoordinator,
                speechRecognizer = recognizer,
                recognitionExecutor = recognitionExecutor,
                timeoutScheduler = { delayMs, task ->
                    val entry = ScheduledTask(delayMs, task)
                    scheduledTasks.add(entry)
                    return@VoxOneShotSpeechSessionOrchestrator { entry.cancel() }
                },
                localeTagProvider = { "en-US" },
                isCaptureActive = { capturing },
                startCapture = {
                    startCaptureCalls++
                    syncErrorDuringStart?.let { orchestrator.onCaptureError(it) }
                    startCaptureError?.let { throw it }
                    if (startCaptureResult) {
                        capturing = true
                    }
                    startCaptureResult
                },
                onTranscriptReady = { transcript, pcm16, sampleRateHz ->
                    pcmDuringTranscript.add(pcm16.copyOf())
                    transcriptEvents.add(Triple(transcript, pcm16, sampleRateHz))
                },
                onSessionFinished = { attemptToken, errorMessage ->
                    coordinator.onSingleCommandRecognitionFinished(attemptToken, errorMessage)
                },
                logWarning = { message, _ -> warnings.add(message) },
                minRecognitionSamples = minRecognitionSamples,
                noSpeechTimeoutMs = 5_000L,
                maxUtteranceTimeoutMs = 8_000L,
                endOfSpeechSilenceMs = 700L,
                clockMs = { nowMs },
                testSdkInt = 33
            )
            coordinator = VoxForegroundServiceCoordinator(
                object : VoxForegroundServiceHost {
                    override fun promoteToForeground(): Boolean {
                        promoteCalls++
                        return micPermission
                    }

                    override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState
                    override fun setAlwaysListeningEnabled(enabled: Boolean) {
                        alwaysListeningState = enabled
                    }

                    override fun hasMicPermission(): Boolean = micPermission
                    override fun isSpeechRecognizerAvailable(): Boolean = recognizer.isAvailable()
                    override fun isAudioCapturing(): Boolean = capturing
                    override fun startAudioLevelMonitoring(): Boolean {
                        startCaptureCalls++
                        capturing = true
                        return true
                    }

                    override fun stopAudioCapture() {
                        stopCaptureCalls++
                        capturing = false
                    }

                    override fun cancelUtteranceSessions() {
                        cancelSessionsCalls++
                        orchestrator.cancelActiveSession(reason = null, notifyLifecycle = false)
                        sessionCoordinator.cancelAll()
                    }

                    override fun beginOneShotSpeechSession(attemptToken: Long): Boolean {
                        return orchestrator.beginSession(attemptToken)
                    }

                    override fun setServiceRunning(running: Boolean) {
                        serviceRunningState = running
                    }

                    override fun setCommandListening(listening: Boolean) {
                        commandListeningState = listening
                    }

                    override fun setStatusBanner(message: String?) {
                        statusBannerState = message
                    }

                    override fun stopForegroundNotification() {
                        stopForegroundCalls++
                    }

                    override fun stopServiceSelf(startId: Int) {
                        stoppedStartIds.add(startId)
                    }

                    override fun logWarning(message: String, error: Throwable?) {
                        warnings.add(message)
                    }

                    override fun isWakeWordPaused(): Boolean = wakePausedState
                    override fun setWakeWordPausedState(paused: Boolean) {
                        wakePausedState = paused
                    }

                    override fun isWakeWordCalibrated(): Boolean = wakeWordCalibrated
                }
            )
        }

        fun fireScheduledByDelay(delayMs: Long) {
            scheduledTasks.filter { !it.cancelled && it.delayMs == delayMs }.forEach { it.fireIfActive() }
        }
    }

    private fun makeSpeechFrame(seed: Int, count: Int = 320): ShortArray =
        ShortArray(count) { i -> ((seed * 100 + i) % 12000 + 500).toShort() }

    @Test
    fun listen_once_begins_single_session_routes_pcm16_recognizes_on_bg_thread_preserves_then_wipes() {
        val bgExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "TestRecognitionBg").apply { isDaemon = true }
        }
        try {
            val doneLatch = CountDownLatch(1)
            val fakeRecognizer = FakeOlSpeechRecognizer(
                available = true,
                onRecognize = { _, _, _ ->
                    OlSpeechRecognitionResult.Recognized("turn on flashlight")
                }
            )
            val rig = TestRig(
                alwaysListeningState = false,
                wakeWordCalibrated = false,
                recognizer = fakeRecognizer,
                minRecognitionSamples = 640,
                recognitionExecutor = Executor { runnable ->
                    bgExecutor.execute {
                        runnable.run()
                        doneLatch.countDown()
                    }
                }
            )

            assertEquals(Service.START_NOT_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 1))
            val session1 = rig.orchestrator.currentSessionIdForTesting()
            assertTrue(session1 > 0L)
            assertEquals(1, rig.promoteCalls)
            assertEquals(1, rig.startCaptureCalls)
            assertTrue(rig.commandListeningState)
            assertTrue(rig.capturing)

            // Duplicate ACTION_LISTEN_ONCE while active must not start a second session or AudioRecord.
            assertEquals(Service.START_NOT_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 2))
            assertEquals(session1, rig.orchestrator.currentSessionIdForTesting())
            assertEquals(1, rig.promoteCalls)
            assertEquals(1, rig.startCaptureCalls)

            val frame1 = makeSpeechFrame(1)
            val frame2 = makeSpeechFrame(2)
            rig.orchestrator.onPcm16Frame(frame1, frame1.size, isSpeechActive = true)
            rig.orchestrator.onPcm16Frame(frame2, frame2.size, isSpeechActive = true)
            assertEquals(640, rig.sessionCoordinator.availableSamples())

            // End-of-speech triggers exactly one recognition attempt off the caller thread.
            val callerThread = Thread.currentThread().name
            rig.orchestrator.onVadState(VadState.SPEECH_END)
            // Duplicate SPEECH_END must not trigger a second recognition call.
            rig.orchestrator.onVadState(VadState.SPEECH_END)

            assertTrue("Expected async recognition completion", doneLatch.await(3, TimeUnit.SECONDS))
            assertEquals(1, fakeRecognizer.recognizeCalls.get())
            assertEquals("TestRecognitionBg", fakeRecognizer.lastThreadName.get())
            assertTrue(fakeRecognizer.lastThreadName.get() != callerThread)
            assertEquals(16000, fakeRecognizer.lastSampleRate.get())
            assertEquals("en-US", fakeRecognizer.lastLocale.get())

            // Exact PCM16 must reach both recognizer and onTranscriptReady before wipe.
            val expectedPcm = frame1 + frame2
            assertArrayEquals(expectedPcm, fakeRecognizer.lastPcmCopy.get())
            assertEquals(1, rig.transcriptEvents.size)
            assertEquals("turn on flashlight", rig.transcriptEvents[0].first)
            assertArrayEquals(expectedPcm, rig.pcmDuringTranscript[0])

            // After completion, exact PCM16 buffer AND ring buffer must be wiped to all zeros.
            val deliveredRef = fakeRecognizer.lastPcmRef.get()!!
            assertTrue(deliveredRef.all { it == 0.toShort() })
            assertEquals(0, rig.sessionCoordinator.availableSamples())

            // Terminal cleanup completed.
            assertFalse(rig.orchestrator.isActiveForTesting())
            assertFalse(rig.commandListeningState)
            assertFalse(rig.serviceRunningState)
            assertFalse(rig.capturing)
            assertEquals(1, rig.stopForegroundCalls)
            assertEquals(listOf(2), rig.stoppedStartIds)
        } finally {
            bgExecutor.shutdownNow()
        }
    }

    @Test
    fun silence_hangover_triggers_end_of_speech_when_speech_end_edge_is_absent() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(recognizer = fakeRecognizer, minRecognitionSamples = 640)

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 3)
        val f1 = makeSpeechFrame(1)
        val f2 = makeSpeechFrame(2)
        rig.orchestrator.onPcm16Frame(f1, f1.size, isSpeechActive = true)
        rig.orchestrator.onPcm16Frame(f2, f2.size, isSpeechActive = true)

        // Silence starts -> schedules 700 ms hangover timer.
        val silence = ShortArray(320) { 0 }
        rig.orchestrator.onPcm16Frame(silence, silence.size, isSpeechActive = false)
        assertEquals(0, fakeRecognizer.recognizeCalls.get())

        // Advance clock past hangover and fire timer.
        rig.nowMs += 750L
        rig.fireScheduledByDelay(700L)

        assertEquals(1, fakeRecognizer.recognizeCalls.get())
        assertTrue(fakeRecognizer.lastPcmRef.get()!!.all { it == 0.toShort() })
        assertFalse(rig.capturing)
        assertEquals(1, rig.stopForegroundCalls)
    }

    @Test
    fun empty_or_insufficient_utterance_skips_recognizer_wipes_buffer_and_closes_session() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(recognizer = fakeRecognizer, minRecognitionSamples = 1600)

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 4)
        val shortFrame = makeSpeechFrame(3, count = 320)
        rig.orchestrator.onPcm16Frame(shortFrame, shortFrame.size, isSpeechActive = true)
        assertEquals(320, rig.sessionCoordinator.availableSamples())

        rig.orchestrator.onVadState(VadState.SPEECH_END)

        assertEquals(0, fakeRecognizer.recognizeCalls.get())
        assertEquals(0, rig.sessionCoordinator.availableSamples())
        assertTrue(rig.transcriptEvents.isEmpty())
        assertFalse(rig.capturing)
        assertFalse(rig.serviceRunningState)
        assertFalse(rig.commandListeningState)
        assertEquals(1, rig.stopForegroundCalls)
        assertNotNull(rig.statusBannerState)
    }

    @Test
    fun timeout_closes_session_wipes_audio_and_ignores_late_frames() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(recognizer = fakeRecognizer, minRecognitionSamples = 640)

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 5)
        val f1 = makeSpeechFrame(4)
        rig.orchestrator.onPcm16Frame(f1, f1.size, isSpeechActive = false)
        assertEquals(320, rig.sessionCoordinator.availableSamples())

        // Fire no-speech timeout (5000 ms).
        rig.fireScheduledByDelay(5_000L)

        assertEquals(0, fakeRecognizer.recognizeCalls.get())
        assertEquals(0, rig.sessionCoordinator.availableSamples())
        assertFalse(rig.orchestrator.isActiveForTesting())
        assertFalse(rig.capturing)
        assertFalse(rig.serviceRunningState)
        assertEquals(1, rig.stopForegroundCalls)
        assertEquals(VoxOneShotSpeechSessionOrchestrator.NO_SPEECH_TIMEOUT_MESSAGE, rig.statusBannerState)

        // Late frames after timeout must be dropped.
        rig.orchestrator.onPcm16Frame(f1, f1.size, isSpeechActive = true)
        assertEquals(0, rig.sessionCoordinator.availableSamples())
    }

    @Test
    fun max_utterance_timeout_closes_active_speech_session_and_wipes_audio() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(recognizer = fakeRecognizer, minRecognitionSamples = 640)

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 6)
        val f1 = makeSpeechFrame(5)
        rig.orchestrator.onPcm16Frame(f1, f1.size, isSpeechActive = true)
        assertEquals(320, rig.sessionCoordinator.availableSamples())

        rig.fireScheduledByDelay(8_000L)

        assertEquals(0, fakeRecognizer.recognizeCalls.get())
        assertEquals(0, rig.sessionCoordinator.availableSamples())
        assertFalse(rig.capturing)
        assertEquals(1, rig.stopForegroundCalls)
        assertEquals(VoxOneShotSpeechSessionOrchestrator.TIMEOUT_MESSAGE, rig.statusBannerState)
    }

    @Test
    fun user_cancellation_via_stop_closes_session_and_wipes_buffer() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(recognizer = fakeRecognizer, minRecognitionSamples = 640)

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 7)
        val f1 = makeSpeechFrame(6)
        rig.orchestrator.onPcm16Frame(f1, f1.size, isSpeechActive = true)
        assertEquals(320, rig.sessionCoordinator.availableSamples())

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 8)

        assertEquals(0, fakeRecognizer.recognizeCalls.get())
        assertEquals(0, rig.sessionCoordinator.availableSamples())
        assertFalse(rig.orchestrator.isActiveForTesting())
        assertFalse(rig.capturing)
        assertFalse(rig.serviceRunningState)
        assertFalse(rig.commandListeningState)
        assertEquals(1, rig.stopForegroundCalls)
        assertEquals(listOf(8), rig.stoppedStartIds)
    }

    @Test
    fun cancellation_mid_recognition_skips_transcript_callback_and_still_wipes_pcm16() {
        val bgExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "TestCancelMidRec").apply { isDaemon = true }
        }
        try {
            val enteredRecognize = CountDownLatch(1)
            val releaseRecognize = CountDownLatch(1)
            val doneLatch = CountDownLatch(1)
            val fakeRecognizer = FakeOlSpeechRecognizer(
                available = true,
                onRecognize = { _, _, _ ->
                    enteredRecognize.countDown()
                    releaseRecognize.await(2, TimeUnit.SECONDS)
                    OlSpeechRecognitionResult.Recognized("should be ignored")
                }
            )
            val rig = TestRig(
                recognizer = fakeRecognizer,
                minRecognitionSamples = 640,
                recognitionExecutor = Executor { runnable ->
                    bgExecutor.execute {
                        runnable.run()
                        doneLatch.countDown()
                    }
                }
            )

            rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 9)
            rig.orchestrator.onPcm16Frame(makeSpeechFrame(7), 320, isSpeechActive = true)
            rig.orchestrator.onPcm16Frame(makeSpeechFrame(8), 320, isSpeechActive = true)
            rig.orchestrator.onVadState(VadState.SPEECH_END)

            assertTrue(enteredRecognize.await(2, TimeUnit.SECONDS))
            // Cancel while recognize() is running.
            rig.orchestrator.cancelActiveSession("Cancelled by user")
            releaseRecognize.countDown()

            assertTrue(doneLatch.await(2, TimeUnit.SECONDS))
            assertTrue(rig.transcriptEvents.isEmpty())
            assertTrue(fakeRecognizer.lastPcmRef.get()!!.all { it == 0.toShort() })
            assertEquals(0, rig.sessionCoordinator.availableSamples())
            assertFalse(rig.capturing)
            assertEquals(1, rig.stopForegroundCalls)
        } finally {
            bgExecutor.shutdownNow()
        }
    }

    @Test
    fun unavailable_failed_throwing_and_blank_results_wipe_pcm16_and_release_resources() {
        val cases = listOf<Triple<String, OlSpeechRecognizer, String>>(
            Triple(
                "unavailable",
                FakeOlSpeechRecognizer(available = true) { _, _, _ ->
                    OlSpeechRecognitionResult.Unavailable("OL-STT not ready")
                },
                "OL-STT not ready"
            ),
            Triple(
                "failed",
                FakeOlSpeechRecognizer(available = true) { _, _, _ ->
                    OlSpeechRecognitionResult.Failed("Decode error")
                },
                "Decode error"
            ),
            Triple(
                "throwing",
                FakeOlSpeechRecognizer(available = true) { _, _, _ ->
                    throw IllegalStateException("Unexpected recognizer crash")
                },
                VoxOneShotSpeechSessionOrchestrator.RECOGNITION_FAILED_MESSAGE
            ),
            Triple(
                "blank",
                FakeOlSpeechRecognizer(available = true) { _, _, _ ->
                    OlSpeechRecognitionResult.Recognized("   ")
                },
                VoxOneShotSpeechSessionOrchestrator.EMPTY_TRANSCRIPT_MESSAGE
            )
        )

        for ((index, case) in cases.withIndex()) {
            val (label, recognizer, expectedBanner) = case
            val rig = TestRig(recognizer = recognizer, minRecognitionSamples = 640)
            rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 10 + index)
            rig.orchestrator.onPcm16Frame(makeSpeechFrame(10 + index), 320, isSpeechActive = true)
            rig.orchestrator.onPcm16Frame(makeSpeechFrame(20 + index), 320, isSpeechActive = true)
            rig.orchestrator.onVadState(VadState.SPEECH_END)

            val fake = recognizer as FakeOlSpeechRecognizer
            assertEquals("[$label] expected 1 recognize call", 1, fake.recognizeCalls.get())
            assertTrue("[$label] expected PCM16 wiped", fake.lastPcmRef.get()!!.all { it == 0.toShort() })
            assertEquals("[$label] expected ring buffer empty", 0, rig.sessionCoordinator.availableSamples())
            assertTrue("[$label] expected no transcript executed", rig.transcriptEvents.isEmpty())
            assertEquals("[$label] expected banner", expectedBanner, rig.statusBannerState)
            assertFalse("[$label] capture must stop", rig.capturing)
            assertFalse("[$label] service must stop", rig.serviceRunningState)
            assertEquals("[$label] foreground removed once", 1, rig.stopForegroundCalls)
        }
    }

    @Test
    fun stale_and_duplicate_callbacks_cannot_complete_a_later_session() {
        val queuedTask = AtomicReference<Runnable?>(null)
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(
            recognizer = fakeRecognizer,
            minRecognitionSamples = 640,
            recognitionExecutor = Executor { runnable -> queuedTask.set(runnable) }
        )

        // Start session 1 and queue recognition without running it yet.
        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 20)
        val token1 = rig.coordinator.currentAttemptTokenForTesting()
        val session1 = rig.orchestrator.currentSessionIdForTesting()
        rig.orchestrator.onPcm16Frame(makeSpeechFrame(1), 320, isSpeechActive = true)
        rig.orchestrator.onPcm16Frame(makeSpeechFrame(2), 320, isSpeechActive = true)
        rig.orchestrator.onVadState(VadState.SPEECH_END)
        val staleRunnable = queuedTask.getAndSet(null)
        assertNotNull(staleRunnable)

        // Cancel session 1 and start session 2.
        rig.orchestrator.cancelActiveSession("cancelled")
        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 21)
        val token2 = rig.coordinator.currentAttemptTokenForTesting()
        val session2 = rig.orchestrator.currentSessionIdForTesting()
        assertTrue(token2 > token1)
        assertTrue(session2 > session1)

        val s2Frame = makeSpeechFrame(9)
        rig.orchestrator.onPcm16Frame(s2Frame, s2Frame.size, isSpeechActive = true)
        assertEquals(320, rig.sessionCoordinator.availableSamples())

        // Stale runnable from session 1 must NOT invoke recognize() or affect session 2.
        staleRunnable!!.run()
        assertEquals(0, fakeRecognizer.recognizeCalls.get())
        assertTrue(rig.orchestrator.isActiveForTesting())
        assertEquals(session2, rig.orchestrator.currentSessionIdForTesting())
        assertEquals(320, rig.sessionCoordinator.availableSamples())
        assertTrue(rig.capturing)

        // Stale token completion must NOT stop session 2.
        assertFalse(rig.coordinator.onSingleCommandRecognitionFinished(token1, "stale error"))
        assertTrue(rig.commandListeningState)
        assertTrue(rig.capturing)

        // Stale sessionId append must be rejected.
        assertFalse(rig.sessionCoordinator.appendPcm16(session1, s2Frame, s2Frame.size))
        assertEquals(320, rig.sessionCoordinator.availableSamples())
    }

    @Test
    fun shutdown_closes_active_session_wipes_buffer_and_blocks_new_sessions() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(recognizer = fakeRecognizer, minRecognitionSamples = 640)

        rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 30)
        rig.orchestrator.onPcm16Frame(makeSpeechFrame(1), 320, isSpeechActive = true)
        assertEquals(320, rig.sessionCoordinator.availableSamples())

        rig.orchestrator.shutdown()

        assertEquals(0, fakeRecognizer.recognizeCalls.get())
        assertEquals(0, rig.sessionCoordinator.availableSamples())
        assertFalse(rig.orchestrator.isActiveForTesting())
        assertFalse(rig.capturing)
        assertFalse(rig.serviceRunningState)
        assertEquals(1, rig.stopForegroundCalls)
        assertEquals(VoxOneShotSpeechSessionOrchestrator.SHUTDOWN_MESSAGE, rig.statusBannerState)

        // Cannot begin a new session after shutdown.
        assertFalse(rig.orchestrator.beginSession(999L))
    }

    @Test
    fun always_listening_capture_is_reused_without_duplicate_start_and_preserved_after_completion() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(
            alwaysListeningState = true,
            wakeWordCalibrated = true,
            recognizer = fakeRecognizer,
            minRecognitionSamples = 640
        )

        assertEquals(Service.START_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 40))
        assertEquals(1, rig.startCaptureCalls)
        assertTrue(rig.capturing)

        // One-shot must reuse active AudioRecord and NOT open a second one.
        assertEquals(Service.START_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 41))
        assertEquals(1, rig.startCaptureCalls)

        rig.orchestrator.onPcm16Frame(makeSpeechFrame(1), 320, isSpeechActive = true)
        rig.orchestrator.onPcm16Frame(makeSpeechFrame(2), 320, isSpeechActive = true)
        rig.orchestrator.onVadState(VadState.SPEECH_END)

        assertEquals(1, fakeRecognizer.recognizeCalls.get())
        assertEquals(1, rig.transcriptEvents.size)
        assertTrue(fakeRecognizer.lastPcmRef.get()!!.all { it == 0.toShort() })
        assertTrue(rig.serviceRunningState)
        assertTrue(rig.capturing)
        assertEquals(0, rig.stopForegroundCalls)
    }

    @Test
    fun paused_wake_word_releases_one_shot_audio_record_upon_completion() {
        val fakeRecognizer = FakeOlSpeechRecognizer(available = true)
        val rig = TestRig(
            alwaysListeningState = true,
            wakeWordCalibrated = true,
            recognizer = fakeRecognizer,
            minRecognitionSamples = 640
        )

        assertEquals(Service.START_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 50))
        assertEquals(Service.START_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_PAUSE_WAKE, startId = 51))
        rig.capturing = false

        // Explicit Speak Command opens one-shot capture even while wake word is paused.
        assertEquals(Service.START_STICKY, rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 52))
        assertTrue(rig.capturing)

        rig.orchestrator.onPcm16Frame(makeSpeechFrame(1), 320, isSpeechActive = true)
        rig.orchestrator.onPcm16Frame(makeSpeechFrame(2), 320, isSpeechActive = true)
        rig.orchestrator.onVadState(VadState.SPEECH_END)

        // After completion, mic capture must be released because wake word is paused.
        assertFalse(rig.capturing)
        assertTrue(rig.stopCaptureCalls >= 1)
        assertTrue(rig.serviceRunningState)
        assertEquals(0, rig.stopForegroundCalls)
    }

    @Test
    fun production_unavailable_recognizer_never_opens_audio_record_and_tears_down_cleanly() {
        val prodRecognizer = UnavailableOlSpeechRecognizer()
        val rig = TestRig(
            alwaysListeningState = false,
            wakeWordCalibrated = false,
            recognizer = prodRecognizer
        )

        val result = rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 60)
        assertEquals(Service.START_NOT_STICKY, result)
        assertFalse(prodRecognizer.isAvailable())
        assertEquals(0, rig.startCaptureCalls)
        assertEquals(0L, rig.orchestrator.currentSessionIdForTesting())
        assertFalse(rig.capturing)
        assertFalse(rig.serviceRunningState)
        assertEquals(1, rig.stopForegroundCalls)
        assertEquals(listOf(60), rig.stoppedStartIds)
        assertEquals(VoxOneShotSpeechSessionOrchestrator.UNAVAILABLE_MESSAGE, rig.statusBannerState)
    }

    @Test
    fun sync_capture_error_and_start_failure_clean_up_once_without_orphan_notification() {
        val started = AtomicBoolean(false)
        val rig = TestRig(
            alwaysListeningState = false,
            wakeWordCalibrated = false,
            startCaptureResult = false,
            recognizer = FakeOlSpeechRecognizer(available = true)
        )
        rig.syncErrorDuringStart = "AudioRecord unavailable"

        val mode = rig.coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 70)
        assertEquals(Service.START_NOT_STICKY, mode)
        assertFalse(started.get())
        assertFalse(rig.orchestrator.isActiveForTesting())
        assertEquals(0, rig.sessionCoordinator.availableSamples())
        assertFalse(rig.capturing)
        assertFalse(rig.serviceRunningState)
        assertFalse(rig.commandListeningState)
        assertEquals(1, rig.stopForegroundCalls)
        assertEquals(listOf(70), rig.stoppedStartIds)
    }
}
