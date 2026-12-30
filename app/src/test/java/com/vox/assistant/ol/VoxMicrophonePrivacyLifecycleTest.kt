package com.vox.assistant.ol

import android.app.Service
import android.media.AudioRecord
import android.media.AudioRouting
import android.os.Handler
import com.vox.assistant.ol.VoxNativeBridge.AudioErrorCode
import com.vox.assistant.ol.VoxNativeBridge.CaptureState
import com.vox.assistant.ol.VoxNativeBridge.VadState
import com.vox.assistant.ol.service.VoxAudioCaptureController
import com.vox.assistant.ol.service.VoxAudioRecorderHandle
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import com.vox.assistant.ol.ui.PendingMicAction
import com.vox.assistant.ol.ui.VoxMicPermissionPolicy
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class VoxMicrophonePrivacyLifecycleTest {

    private lateinit var tempDir: File

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_mic_privacy_test").toFile()
    }

    @After
    fun tearDown() {
        tempDir.deleteRecursively()
    }

    @Test
    fun permission_grant_never_auto_starts_always_listening_but_preserves_speak_once() {
        assertEquals(
            PendingMicAction.NONE,
            VoxMicPermissionPolicy.resolveActionOnGrant(PendingMicAction.NONE)
        )
        assertEquals(
            PendingMicAction.NONE,
            VoxMicPermissionPolicy.resolveActionOnGrant(PendingMicAction.ENABLE_SERVICE)
        )
        assertEquals(
            PendingMicAction.SPEAK_ONCE,
            VoxMicPermissionPolicy.resolveActionOnGrant(PendingMicAction.SPEAK_ONCE)
        )
    }

    @Test
    fun not_calibrated_blocks_audio_record_start_and_tears_down_cleanly() {
        val host = PrivacyFakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            wakeWordCalibrated = false
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        val startMode = coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 1)
        assertEquals(Service.START_NOT_STICKY, startMode)
        assertEquals(0, host.startAudioCalls)
        assertFalse(host.isAudioCapturing())
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        assertEquals(1, host.stopForegroundCalls)
        assertEquals(listOf(1), host.stoppedStartIds)
        assertNotNull(host.statusBannerState)
        assertTrue(host.statusBannerState!!.contains("not calibrated", ignoreCase = true))
    }

    @Test
    fun not_calibrated_blocks_resume_wake_and_listen_once_finalization() {
        val host = PrivacyFakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            wakeWordCalibrated = false
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        val resumeMode = coordinator.onStartCommand(VoxCommandService.ACTION_RESUME_WAKE, startId = 2)
        assertEquals(Service.START_NOT_STICKY, resumeMode)
        assertEquals(0, host.resumeWakeCalls)
        assertEquals(0, host.startAudioCalls)
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)

        // Even if alwaysListening were somehow set back to true, listen-once finalize must not start capture.
        host.alwaysListeningState = true
        host.speechRecognizerAvailable = false
        val listenMode = coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 3)
        assertEquals(Service.START_NOT_STICKY, listenMode)
        assertEquals(0, host.startAudioCalls)
        assertFalse(host.isAudioCapturing())
        assertFalse(host.serviceRunningState)
    }

    @Test
    fun pause_fully_releases_audio_record_and_stops_worker_thread() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = StubNativeAudioApi()
        val createdRecorders = mutableListOf<FakeRecorderHandle>()
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = null,
            nativeAudio = fakeNative,
            recorderFactory = { _, _, _, _ ->
                FakeRecorderHandle().also { createdRecorders.add(it) }
            },
            minBufferSizeProvider = { _, _, _ -> 1280 }
        )

        assertTrue(controller.start())
        assertEquals(1, createdRecorders.size)
        val first = createdRecorders[0]
        assertTrue(first.startedLatch.await(2, TimeUnit.SECONDS))
        assertTrue(controller.isCapturing())
        assertFalse(controller.isPaused())

        controller.pause()
        assertFalse(controller.isCapturing())
        assertTrue(controller.isPaused())
        assertEquals(1, first.stopCalls.get())
        assertEquals(1, first.releaseCalls.get())
        assertTrue(first.released.get())

        controller.stop()
        assertFalse(controller.isPaused())
        assertFalse(controller.isCapturing())
    }

    @Test
    fun stop_releases_audio_record_even_when_recorder_stop_throws() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = StubNativeAudioApi()
        val createdRecorders = mutableListOf<FakeRecorderHandle>()
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = null,
            nativeAudio = fakeNative,
            recorderFactory = { _, _, _, _ ->
                FakeRecorderHandle(throwOnStop = IllegalStateException("stop failed")).also {
                    createdRecorders.add(it)
                }
            },
            minBufferSizeProvider = { _, _, _ -> 1280 }
        )

        assertTrue(controller.start())
        val recorder = createdRecorders[0]
        assertTrue(recorder.startedLatch.await(2, TimeUnit.SECONDS))

        controller.stop()
        assertFalse(controller.isCapturing())
        assertEquals(1, recorder.stopCalls.get())
        assertEquals(1, recorder.releaseCalls.get())
        assertTrue(recorder.released.get())

        // Coordinator ACTION_STOP must also clear always_listening, remove notification, and stop service.
        val host = PrivacyFakeServiceHost(alwaysListeningState = true, micPermission = true, wakeWordCalibrated = true)
        val coordinator = VoxForegroundServiceCoordinator(host)
        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 10))
        assertTrue(host.isAudioCapturing())

        assertEquals(Service.START_NOT_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 11))
        assertFalse(host.isAudioCapturing())
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        assertEquals(1, host.stopForegroundCalls)
        assertEquals(listOf(11), host.stoppedStartIds)
    }

    @Test
    fun resume_creates_fresh_recorder_and_prevents_duplicate_capture_sessions() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val fakeNative = StubNativeAudioApi()
        val createdRecorders = mutableListOf<FakeRecorderHandle>()
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = null,
            nativeAudio = fakeNative,
            recorderFactory = { _, _, _, _ ->
                FakeRecorderHandle().also { createdRecorders.add(it) }
            },
            minBufferSizeProvider = { _, _, _ -> 1280 }
        )

        assertTrue(controller.start())
        assertEquals(1, createdRecorders.size)
        assertTrue(createdRecorders[0].startedLatch.await(2, TimeUnit.SECONDS))

        // Duplicate start while capturing must fail safely and NOT allocate a second recorder.
        assertFalse(controller.start())
        assertEquals(1, createdRecorders.size)

        // Pause releases first recorder; resume allocates a fresh second recorder.
        controller.pause()
        assertEquals(1, createdRecorders[0].releaseCalls.get())

        assertTrue(controller.resume())
        assertEquals(2, createdRecorders.size)
        assertTrue(createdRecorders[1].startedLatch.await(2, TimeUnit.SECONDS))

        // Calling resume() again while already capturing must NOT create a duplicate recorder.
        assertFalse(controller.resume())
        assertEquals(2, createdRecorders.size)

        controller.stop()
        assertEquals(1, createdRecorders[1].releaseCalls.get())
    }

    @Test
    fun permission_revocation_mid_capture_releases_recorder_and_tears_down_service() {
        val micGranted = AtomicBoolean(true)
        val context = object : android.content.ContextWrapper(TestJvmContext(tempDir, micPermissionGranted = true)) {
            override fun getApplicationContext(): android.content.Context = this
            override fun checkSelfPermission(permission: String): Int {
                return if (permission == android.Manifest.permission.RECORD_AUDIO && micGranted.get()) {
                    android.content.pm.PackageManager.PERMISSION_GRANTED
                } else {
                    android.content.pm.PackageManager.PERMISSION_DENIED
                }
            }
        }
        val fakeNative = StubNativeAudioApi()
        val fatalLatch = CountDownLatch(1)
        var capturedReason: String? = null
        var capturedPermRevoked = false

        val host = PrivacyFakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            wakeWordCalibrated = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)
        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 20))

        lateinit var recorderRef: FakeRecorderHandle
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = null,
            nativeAudio = fakeNative,
            recorderFactory = { _, _, _, _ ->
                FakeRecorderHandle(
                    onReadBehavior = {
                        // Simulate OS revoking RECORD_AUDIO while capture loop is running.
                        micGranted.set(false)
                        throw SecurityException("RECORD_AUDIO revoked")
                    }
                ).also { recorderRef = it }
            },
            minBufferSizeProvider = { _, _, _ -> 1280 }
        )
        controller.setFatalCaptureErrorListener { reason, permissionRevoked ->
            capturedReason = reason
            capturedPermRevoked = permissionRevoked
            coordinator.onFatalCaptureFailure(reason, permissionRevoked)
            fatalLatch.countDown()
        }

        assertTrue(controller.start())
        assertTrue("Expected fatal capture callback on revocation", fatalLatch.await(3, TimeUnit.SECONDS))
        assertTrue(capturedPermRevoked)
        assertNotNull(capturedReason)
        assertTrue(recorderRef.released.get())
        assertFalse(controller.isCapturing())
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        assertEquals(1, host.stopForegroundCalls)
        assertEquals(listOf(20), host.stoppedStartIds)
    }

    @Test
    fun task_removed_tears_down_when_uncalibrated_paused_or_disabled() {
        val uncalibratedHost = PrivacyFakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            wakeWordCalibrated = false
        )
        val uncalibratedCoordinator = VoxForegroundServiceCoordinator(uncalibratedHost)
        uncalibratedCoordinator.onTaskRemovedCleanup()
        assertFalse(uncalibratedHost.alwaysListeningState)
        assertFalse(uncalibratedHost.serviceRunningState)

        val pausedHost = PrivacyFakeServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            wakeWordCalibrated = true
        )
        val pausedCoordinator = VoxForegroundServiceCoordinator(pausedHost)
        assertEquals(Service.START_STICKY, pausedCoordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 30))
        assertEquals(Service.START_STICKY, pausedCoordinator.onStartCommand(VoxCommandService.ACTION_PAUSE_WAKE, startId = 31))
        pausedCoordinator.onTaskRemovedCleanup()
        assertFalse(pausedHost.alwaysListeningState)
        assertFalse(pausedHost.serviceRunningState)
        assertEquals(1, pausedHost.stopForegroundCalls)
        assertEquals(listOf(31), pausedHost.stoppedStartIds)
    }

    @Test
    fun start_with_denied_permission_never_opens_recorder() {
        val context = TestJvmContext(tempDir, micPermissionGranted = false)
        val factoryCalls = AtomicInteger(0)
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = null,
            nativeAudio = StubNativeAudioApi(),
            recorderFactory = { _, _, _, _ ->
                factoryCalls.incrementAndGet()
                FakeRecorderHandle()
            },
            minBufferSizeProvider = { _, _, _ -> 1280 }
        )

        assertFalse(controller.start())
        assertEquals(0, factoryCalls.get())
        assertFalse(controller.isCapturing())
    }

    @Test
    fun duplicate_stop_and_pause_calls_release_recorder_only_once() {
        val context = TestJvmContext(tempDir, micPermissionGranted = true)
        val createdRecorders = mutableListOf<FakeRecorderHandle>()
        val controller = VoxAudioCaptureController(
            context = context,
            onTelemetry = {},
            onPcm16Frame = null,
            nativeAudio = StubNativeAudioApi(),
            recorderFactory = { _, _, _, _ ->
                FakeRecorderHandle().also { createdRecorders.add(it) }
            },
            minBufferSizeProvider = { _, _, _ -> 1280 }
        )

        assertTrue(controller.start())
        val recorder = createdRecorders[0]
        assertTrue(recorder.startedLatch.await(2, TimeUnit.SECONDS))

        controller.pause()
        controller.pause()
        controller.stop()
        controller.stop()

        assertEquals(1, recorder.stopCalls.get())
        assertEquals(1, recorder.releaseCalls.get())
        assertFalse(controller.isCapturing())
        assertFalse(controller.isPaused())
    }

    @Test
    fun duplicate_stop_and_fatal_failure_are_idempotent_and_stop_running_before_clearing_pref() {
        val eventOrder = mutableListOf<String>()
        val host = object : VoxForegroundServiceHost {
            var alwaysListeningState = true
            var serviceRunningState = false
            var stopForegroundCalls = 0
            val stoppedStartIds = mutableListOf<Int>()
            private var capturing = false

            override fun promoteToForeground(): Boolean = true
            override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState
            override fun setAlwaysListeningEnabled(enabled: Boolean) {
                alwaysListeningState = enabled
                if (!enabled) eventOrder.add("pref_false")
            }
            override fun hasMicPermission(): Boolean = true
            override fun isSpeechRecognizerAvailable(): Boolean = false
            override fun isAudioCapturing(): Boolean = capturing
            override fun startAudioLevelMonitoring(): Boolean {
                capturing = true
                return true
            }
            override fun stopAudioCapture() { capturing = false }
            override fun cancelUtteranceSessions() {}
            override fun setServiceRunning(running: Boolean) {
                serviceRunningState = running
                if (!running) eventOrder.add("running_false")
            }
            override fun setCommandListening(listening: Boolean) {}
            override fun setStatusBanner(message: String?) {}
            override fun stopForegroundNotification() { stopForegroundCalls++ }
            override fun stopServiceSelf(startId: Int) { stoppedStartIds.add(startId) }
            override fun logWarning(message: String, error: Throwable?) {}
            override fun isWakeWordCalibrated(): Boolean = true
        }
        val coordinator = VoxForegroundServiceCoordinator(host)

        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 50))
        assertEquals(Service.START_NOT_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 51))
        assertEquals(Service.START_NOT_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 52))
        assertFalse(coordinator.onFatalCaptureFailure("late failure", permissionRevoked = false))

        assertEquals(1, host.stopForegroundCalls)
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        val runningIdx = eventOrder.indexOf("running_false")
        val prefIdx = eventOrder.indexOf("pref_false")
        assertTrue("Expected serviceRunning=false before alwaysListening=false", runningIdx in 0 until prefIdx)
    }

    private class FakeRecorderHandle(
        private val throwOnStop: Throwable? = null,
        private val onReadBehavior: (() -> Int)? = null
    ) : VoxAudioRecorderHandle {
        val startedLatch = CountDownLatch(1)
        val stopCalls = AtomicInteger(0)
        val releaseCalls = AtomicInteger(0)
        val released = AtomicBoolean(false)
        @Volatile
        private var recording = false

        override val isInitialized: Boolean = true
        override val isRecording: Boolean
            get() = recording

        override fun startRecording() {
            recording = true
            startedLatch.countDown()
        }

        override fun read(buffer: ShortArray, offsetInShorts: Int, sizeInShorts: Int): Int {
            onReadBehavior?.let { return it() }
            if (!recording) return AudioRecord.ERROR_INVALID_OPERATION
            Thread.sleep(5L)
            return sizeInShorts
        }

        override fun stop() {
            stopCalls.incrementAndGet()
            recording = false
            throwOnStop?.let { throw it }
        }

        override fun release() {
            releaseCalls.incrementAndGet()
            recording = false
            released.set(true)
        }

        override fun addOnRoutingChangedListener(
            listener: AudioRouting.OnRoutingChangedListener,
            handler: Handler
        ) {}

        override fun removeOnRoutingChangedListener(
            listener: AudioRouting.OnRoutingChangedListener
        ) {}
    }

    private class StubNativeAudioApi : VoxNativeBridge.VoxNativeAudioApi {
        override fun isEngineInitialized(): Boolean = true
        override fun isAudioInitialized(): Boolean = true
        override fun initializeAudio(
            sampleRateHz: Int,
            channels: Int,
            frameSamples: Int
        ): AudioErrorCode = AudioErrorCode.NONE
        override fun configureNoiseReduction(enabled: Boolean, strength: Float): AudioErrorCode =
            AudioErrorCode.NONE
        override fun configureVad(
            sensitivity: Float,
            minSpeechFrames: Int,
            hangoverFrames: Int
        ): AudioErrorCode = AudioErrorCode.NONE
        override fun setCaptureState(state: CaptureState): AudioErrorCode = AudioErrorCode.NONE
        override fun submitPcm16Frame(
            samples: ShortArray,
            sampleCount: Int,
            denoisedOut: ShortArray?
        ): VoxNativeBridge.AudioFrameOutcome = VoxNativeBridge.AudioFrameOutcome(
            error = AudioErrorCode.NONE,
            vadState = VadState.SILENCE,
            denoisedSamples = sampleCount
        )
        override fun recordDroppedFrame(): AudioErrorCode = AudioErrorCode.NONE
        override fun shutdownAudio(): AudioErrorCode = AudioErrorCode.NONE
    }

    private class PrivacyFakeServiceHost(
        var alwaysListeningState: Boolean = false,
        var micPermission: Boolean = true,
        var speechRecognizerAvailable: Boolean = false,
        var wakeWordCalibrated: Boolean = false
    ) : VoxForegroundServiceHost {
        var startAudioCalls: Int = 0
        var resumeWakeCalls: Int = 0
        var stopForegroundCalls: Int = 0
        var serviceRunningState: Boolean = false
        var commandListeningState: Boolean = false
        var wakePausedState: Boolean = false
        var statusBannerState: String? = null
        val stoppedStartIds = mutableListOf<Int>()
        private var capturing: Boolean = false

        override fun promoteToForeground(): Boolean = micPermission
        override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState
        override fun setAlwaysListeningEnabled(enabled: Boolean) { alwaysListeningState = enabled }
        override fun hasMicPermission(): Boolean = micPermission
        override fun isSpeechRecognizerAvailable(): Boolean = speechRecognizerAvailable
        override fun isAudioCapturing(): Boolean = capturing
        override fun startAudioLevelMonitoring(): Boolean {
            startAudioCalls++
            capturing = true
            return true
        }
        override fun stopAudioCapture() { capturing = false }
        override fun cancelUtteranceSessions() {}
        override fun setServiceRunning(running: Boolean) { serviceRunningState = running }
        override fun setCommandListening(listening: Boolean) { commandListeningState = listening }
        override fun setStatusBanner(message: String?) { statusBannerState = message }
        override fun stopForegroundNotification() { stopForegroundCalls++ }
        override fun stopServiceSelf(startId: Int) { stoppedStartIds.add(startId) }
        override fun logWarning(message: String, error: Throwable?) {}
        override fun isWakeWordPaused(): Boolean = wakePausedState
        override fun pauseWakeWordMonitoring() { capturing = false }
        override fun resumeWakeWordMonitoring(): Boolean {
            resumeWakeCalls++
            capturing = true
            return true
        }
        override fun setWakeWordPausedState(paused: Boolean) { wakePausedState = paused }
        override fun isWakeWordCalibrated(): Boolean = wakeWordCalibrated
    }
}
