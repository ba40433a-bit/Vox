package com.vox.assistant.ol

import android.app.Service
import com.vox.assistant.ol.service.ContinuousSessionState
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoxCommandServiceCleanupTest {

    @Test
    fun listen_once_when_always_listening_disabled_and_recognizer_unavailable_tears_down_service() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = false
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        val startMode = coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 7)

        assertEquals(Service.START_NOT_STICKY, startMode)
        assertEquals(1, host.promoteToForegroundCalls)
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertEquals(listOf(7), host.stoppedStartIds)
        assertTrue(host.stopAudioCaptureCalls >= 1)
        assertTrue(host.cancelUtteranceSessionsCalls >= 1)
        assertFalse(host.serviceRunningState)
        assertFalse(host.commandListeningState)
        assertNotNull(host.statusBannerState)
    }

    @Test
    fun listen_once_when_always_listening_disabled_cleans_up_on_completion_and_deduplicates_cleanup() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        val startMode = coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 12)
        val token = coordinator.currentAttemptTokenForTesting()

        assertEquals(Service.START_NOT_STICKY, startMode)
        assertTrue(host.serviceRunningState)
        assertTrue(host.commandListeningState)
        assertEquals(0, host.stopForegroundNotificationCalls)
        assertTrue(host.stoppedStartIds.isEmpty())

        assertTrue(coordinator.onSingleCommandRecognitionFinished(token))
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertEquals(listOf(12), host.stoppedStartIds)
        assertFalse(host.serviceRunningState)
        assertFalse(host.commandListeningState)

        // Duplicate completion callback must be ignored and must not re-stop foreground/service.
        assertFalse(coordinator.onSingleCommandRecognitionFinished(token))
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertEquals(listOf(12), host.stoppedStartIds)
    }

    @Test
    fun listen_once_failure_or_timeout_cleans_up_and_reports_banner() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 21)
        val token = coordinator.currentAttemptTokenForTesting()

        assertTrue(coordinator.onSingleCommandRecognitionFinished(token, "Command listening timed out."))
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertEquals(listOf(21), host.stoppedStartIds)
        assertFalse(host.serviceRunningState)
        assertFalse(host.commandListeningState)
        assertEquals("Command listening timed out.", host.statusBannerState)
    }

    @Test
    fun listen_once_exception_during_setup_cleans_up_without_orphan_notification() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = true,
            throwOnRecognizerCheck = IllegalStateException("Recognizer init failure")
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        val startMode = coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 33)

        assertEquals(Service.START_NOT_STICKY, startMode)
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertEquals(listOf(33), host.stoppedStartIds)
        assertFalse(host.serviceRunningState)
        assertFalse(host.commandListeningState)
        assertTrue(host.warnings.isNotEmpty())
        assertEquals("Speech recognition failed to initialize.", host.statusBannerState)
    }

    @Test
    fun listen_once_preserves_always_listening_session_and_ignores_stale_attempt_tokens() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        assertEquals(
            Service.START_STICKY,
            coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 1)
        )
        assertTrue(host.serviceRunningState)
        assertEquals(1, host.startAudioLevelMonitoringCalls)

        coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 2)
        val token1 = coordinator.currentAttemptTokenForTesting()
        assertTrue(host.commandListeningState)

        assertTrue(coordinator.onSingleCommandRecognitionFinished(token1))
        assertFalse(host.commandListeningState)
        assertTrue(host.serviceRunningState)
        assertEquals(0, host.stopForegroundNotificationCalls)
        assertTrue(host.stoppedStartIds.isEmpty())

        // Start another listen-once attempt; stale token1 completion must not affect token2.
        coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 3)
        val token2 = coordinator.currentAttemptTokenForTesting()
        assertFalse(coordinator.onSingleCommandRecognitionFinished(token1))
        assertTrue(host.commandListeningState)

        assertTrue(coordinator.onSingleCommandRecognitionFinished(token2))
        assertFalse(host.commandListeningState)
        assertTrue(host.serviceRunningState)
        assertEquals(0, host.stopForegroundNotificationCalls)
    }

    @Test
    fun stop_action_and_null_restart_when_always_listening_disabled_stop_cleanly() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        val nullMode = coordinator.onStartCommand(null, startId = 40)
        assertEquals(Service.START_NOT_STICKY, nullMode)
        assertEquals(listOf(40), host.stoppedStartIds)
        assertEquals(0, host.promoteToForegroundCalls)

        host.alwaysListeningState = true
        coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 41)
        assertTrue(host.serviceRunningState)

        val stopMode = coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 42)
        assertEquals(Service.START_NOT_STICKY, stopMode)
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        assertEquals(1, host.stopForegroundNotificationCalls)
        assertEquals(listOf(40, 42), host.stoppedStartIds)
        assertTrue(host.wipeNativeBuffersCalls >= 2)
    }

    @Test
    fun off_vox_utterance_and_continuous_stop_immediately_wipe_native_buffers() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        coordinator.onStartCommand(VoxCommandService.ACTION_START_CONTINUOUS, startId = 51)
        val token = coordinator.currentAttemptTokenForTesting()
        assertEquals(0, host.wipeNativeBuffersCalls)

        coordinator.requestStopContinuousSessionFromUtterance()
        assertEquals(1, host.wipeNativeBuffersCalls)
        assertEquals(ContinuousSessionState.STOPPING, host.lastContinuousSessionState)
        assertTrue(coordinator.onSingleCommandRecognitionFinished(token))
        assertEquals(ContinuousSessionState.LISTENING_FOR_WAKE, host.lastContinuousSessionState)
    }

    @Test
    fun continuous_stop_without_always_listening_transitions_from_stopping_to_idle() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        coordinator.onStartCommand(VoxCommandService.ACTION_START_CONTINUOUS, startId = 52)
        val token = coordinator.currentAttemptTokenForTesting()
        coordinator.requestStopContinuousSessionFromUtterance()
        assertEquals(ContinuousSessionState.STOPPING, host.lastContinuousSessionState)
        assertTrue(coordinator.onSingleCommandRecognitionFinished(token))
        assertEquals(ContinuousSessionState.IDLE, host.lastContinuousSessionState)
        assertFalse(host.serviceRunningState)

        coordinator.onStartCommand(VoxCommandService.ACTION_START_CONTINUOUS, startId = 53)
        coordinator.onStartCommand(VoxCommandService.ACTION_STOP_CONTINUOUS, startId = 54)
        assertEquals(ContinuousSessionState.IDLE, host.lastContinuousSessionState)
        assertFalse(host.serviceRunningState)
    }

    @Test
    fun wake_prefix_stripping_handles_punctuation_and_preserves_payload_case() {
        assertEquals(
            "type Hello World",
            com.vox.assistant.ol.command.VoxLanguageNormalizer.stripWakePrefixPreservingCase(
                "Hey Vox, type Hello World"
            )
        )
        assertEquals(
            "Wi-Fi band kar do",
            com.vox.assistant.ol.command.VoxLanguageNormalizer.stripWakePrefixPreservingCase(
                "Hey box: Wi-Fi band kar do"
            )
        )
        assertEquals(
            "flashlight on",
            com.vox.assistant.ol.command.VoxLanguageNormalizer.stripWakePrefix("hey vox, flashlight on")
        )
    }

    @Test
    fun continuous_rearm_preserves_awaiting_confirmation_state_until_cleared() {
        val host = FakeForegroundServiceHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        coordinator.onStartCommand(VoxCommandService.ACTION_START_CONTINUOUS, startId = 61)
        val token1 = coordinator.currentAttemptTokenForTesting()
        host.awaitingConfirmationState = true

        assertTrue(coordinator.onSingleCommandRecognitionFinished(token1))
        assertEquals(ContinuousSessionState.AWAITING_CONFIRMATION, host.lastContinuousSessionState)

        val token2 = coordinator.currentAttemptTokenForTesting()
        host.awaitingConfirmationState = false
        assertTrue(coordinator.onSingleCommandRecognitionFinished(token2))
        assertEquals(ContinuousSessionState.CONTINUOUS_ACTIVE, host.lastContinuousSessionState)
    }

    private class FakeForegroundServiceHost(
        var alwaysListeningState: Boolean = false,
        var micPermission: Boolean = true,
        var speechRecognizerAvailable: Boolean = false,
        var throwOnRecognizerCheck: Throwable? = null,
        var wakeWordCalibrated: Boolean = true
    ) : VoxForegroundServiceHost {
        var promoteToForegroundCalls: Int = 0
        var startAudioLevelMonitoringCalls: Int = 0
        var stopAudioCaptureCalls: Int = 0
        var cancelUtteranceSessionsCalls: Int = 0
        var wipeNativeBuffersCalls: Int = 0
        var stopForegroundNotificationCalls: Int = 0
        val stoppedStartIds = mutableListOf<Int>()
        val warnings = mutableListOf<String>()

        var serviceRunningState: Boolean = false
        var commandListeningState: Boolean = false
        var statusBannerState: String? = null
        var awaitingConfirmationState: Boolean = false
        var lastContinuousSessionState: ContinuousSessionState = ContinuousSessionState.IDLE
        private var capturing: Boolean = false

        override fun promoteToForeground(): Boolean {
            promoteToForegroundCalls++
            return micPermission
        }

        override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState

        override fun setAlwaysListeningEnabled(enabled: Boolean) {
            alwaysListeningState = enabled
        }

        override fun hasMicPermission(): Boolean = micPermission

        override fun isSpeechRecognizerAvailable(): Boolean {
            throwOnRecognizerCheck?.let { throw it }
            return speechRecognizerAvailable
        }

        override fun isAudioCapturing(): Boolean = capturing

        override fun startAudioLevelMonitoring(): Boolean {
            startAudioLevelMonitoringCalls++
            capturing = true
            return true
        }

        override fun stopAudioCapture() {
            stopAudioCaptureCalls++
            capturing = false
        }

        override fun cancelUtteranceSessions() {
            cancelUtteranceSessionsCalls++
        }

        override fun wipeNativeAudioAndSpeechBuffers() {
            wipeNativeBuffersCalls++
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
            stopForegroundNotificationCalls++
        }

        override fun stopServiceSelf(startId: Int) {
            stoppedStartIds.add(startId)
        }

        override fun logWarning(message: String, error: Throwable?) {
            warnings.add(message)
        }

        override fun isWakeWordCalibrated(): Boolean = wakeWordCalibrated

        override fun isAwaitingConfirmation(): Boolean = awaitingConfirmationState

        override fun setContinuousSessionState(state: ContinuousSessionState) {
            lastContinuousSessionState = state
        }
    }
}
