package com.vox.assistant.ol

import android.app.Service
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import com.vox.assistant.ol.service.VoxForegroundServiceStartDispatcher
import com.vox.assistant.ol.service.VoxServiceStartAdapter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoxForegroundServiceSafetyTest {

    @Test
    fun start_and_listen_once_denied_without_mic_permission_leave_no_false_active_state() {
        val adapter = FakeStartAdapter(
            micPermission = false,
            alwaysListeningState = true,
            serviceRunningState = true,
            commandListeningState = true,
            wakePausedState = true
        )

        assertFalse(VoxForegroundServiceStartDispatcher.dispatchStartAlwaysListening(adapter))
        assertTrue(adapter.dispatchedForegroundActions.isEmpty())
        assertFalse(adapter.alwaysListeningState)
        assertFalse(adapter.serviceRunningState)
        assertFalse(adapter.commandListeningState)
        assertFalse(adapter.wakePausedState)
        assertNotNull(adapter.statusBannerState)

        adapter.alwaysListeningState = true
        adapter.commandListeningState = true
        adapter.serviceRunningState = false
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchTriggerListenOnce(adapter))
        assertTrue(adapter.dispatchedForegroundActions.isEmpty())
        assertFalse(adapter.alwaysListeningState)
        assertFalse(adapter.commandListeningState)
        assertFalse(adapter.serviceRunningState)
        assertNotNull(adapter.statusBannerState)
    }

    @Test
    fun security_exception_and_fgs_start_failure_roll_back_active_listening_state() {
        val secAdapter = FakeStartAdapter(
            micPermission = true,
            alwaysListeningState = true,
            throwOnStartForeground = SecurityException("Microphone FGS blocked")
        )
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchStartAlwaysListening(secAdapter))
        assertFalse(secAdapter.alwaysListeningState)
        assertFalse(secAdapter.serviceRunningState)
        assertFalse(secAdapter.commandListeningState)
        assertFalse(secAdapter.wakePausedState)
        assertTrue(secAdapter.statusBannerState?.contains("denied", ignoreCase = true) == true)
        assertEquals(1, secAdapter.warnings.size)

        // Simulate Android 12+ background restriction (ForegroundServiceStartNotAllowedException extends IllegalStateException).
        val bgAdapter = FakeStartAdapter(
            micPermission = true,
            alwaysListeningState = true,
            throwOnStartForeground = IllegalStateException("startForegroundService() not allowed due to background state")
        )
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchStartAlwaysListening(bgAdapter))
        assertFalse(bgAdapter.alwaysListeningState)
        assertFalse(bgAdapter.serviceRunningState)
        assertFalse(bgAdapter.commandListeningState)
        assertNotNull(bgAdapter.statusBannerState)
        assertEquals(1, bgAdapter.warnings.size)
    }

    @Test
    fun resume_wake_handles_missing_permission_stale_pref_and_start_exceptions() {
        val noMicAdapter = FakeStartAdapter(
            micPermission = false,
            alwaysListeningState = true,
            serviceRunningState = true,
            wakePausedState = true
        )
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchResumeWakeWord(noMicAdapter))
        assertTrue(noMicAdapter.dispatchedForegroundActions.isEmpty())
        assertFalse(noMicAdapter.alwaysListeningState)
        assertFalse(noMicAdapter.serviceRunningState)
        assertFalse(noMicAdapter.wakePausedState)
        assertNotNull(noMicAdapter.statusBannerState)

        val stalePrefAdapter = FakeStartAdapter(
            micPermission = true,
            alwaysListeningState = false,
            serviceInstanceActive = false,
            serviceRunningState = true,
            wakePausedState = true
        )
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchResumeWakeWord(stalePrefAdapter))
        assertTrue(stalePrefAdapter.dispatchedForegroundActions.isEmpty())
        assertFalse(stalePrefAdapter.wakePausedState)
        assertFalse(stalePrefAdapter.serviceRunningState)

        val blockedAdapter = FakeStartAdapter(
            micPermission = true,
            alwaysListeningState = true,
            serviceRunningState = true,
            wakePausedState = true,
            throwOnStartForeground = IllegalStateException("Background FGS start disallowed")
        )
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchResumeWakeWord(blockedAdapter))
        assertFalse(blockedAdapter.alwaysListeningState)
        assertFalse(blockedAdapter.serviceRunningState)
        assertFalse(blockedAdapter.wakePausedState)
        assertNotNull(blockedAdapter.statusBannerState)
        assertEquals(1, blockedAdapter.warnings.size)
    }

    @Test
    fun dispatcher_prevents_duplicate_starts_and_handles_pause_safely() {
        val runningAdapter = FakeStartAdapter(
            micPermission = true,
            alwaysListeningState = true,
            serviceRunningState = true,
            serviceInstanceActive = true,
            wakePausedState = false
        )
        assertTrue(VoxForegroundServiceStartDispatcher.dispatchStartAlwaysListening(runningAdapter))
        assertTrue(runningAdapter.dispatchedForegroundActions.isEmpty())

        runningAdapter.commandListeningState = true
        assertTrue(VoxForegroundServiceStartDispatcher.dispatchTriggerListenOnce(runningAdapter))
        assertTrue(runningAdapter.dispatchedForegroundActions.isEmpty())

        // Pause succeeds while running, and catches unexpected startService exceptions safely.
        assertTrue(VoxForegroundServiceStartDispatcher.dispatchPauseWakeWord(runningAdapter))
        assertEquals(listOf(VoxCommandService.ACTION_PAUSE_WAKE), runningAdapter.dispatchedServiceActions)

        val pauseThrowsAdapter = FakeStartAdapter(
            micPermission = true,
            serviceRunningState = true,
            serviceInstanceActive = true,
            throwOnStartService = IllegalStateException("Not allowed to start service")
        )
        assertFalse(VoxForegroundServiceStartDispatcher.dispatchPauseWakeWord(pauseThrowsAdapter))
        assertEquals(1, pauseThrowsAdapter.warnings.size)
    }

    @Test
    fun coordinator_blocks_permission_denied_stale_and_duplicate_starts_without_false_state() {
        // 1. Permission denied BEFORE promoteToForeground().
        val deniedHost = FakeCoordinatorHost(
            alwaysListeningState = true,
            micPermission = false,
            speechRecognizerAvailable = true
        )
        val deniedCoord = VoxForegroundServiceCoordinator(deniedHost)
        assertEquals(
            Service.START_NOT_STICKY,
            deniedCoord.onStartCommand(VoxCommandService.ACTION_START, startId = 1)
        )
        assertEquals(0, deniedHost.promoteCalls)
        assertFalse(deniedHost.alwaysListeningState)
        assertFalse(deniedHost.serviceRunningState)
        assertNotNull(deniedHost.statusBannerState)

        // 2. Stale ACTION_START when alwaysListening is already false.
        val staleHost = FakeCoordinatorHost(
            alwaysListeningState = false,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val staleCoord = VoxForegroundServiceCoordinator(staleHost)
        assertEquals(
            Service.START_NOT_STICKY,
            staleCoord.onStartCommand(VoxCommandService.ACTION_START, startId = 2)
        )
        assertEquals(0, staleHost.promoteCalls)
        assertFalse(staleHost.serviceRunningState)

        // 3. Duplicate ACTION_START preserves active session without restarting foreground/capture.
        val activeHost = FakeCoordinatorHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = true
        )
        val activeCoord = VoxForegroundServiceCoordinator(activeHost)
        assertEquals(
            Service.START_STICKY,
            activeCoord.onStartCommand(VoxCommandService.ACTION_START, startId = 3)
        )
        assertEquals(1, activeHost.promoteCalls)
        assertEquals(1, activeHost.startAudioCalls)

        assertEquals(
            Service.START_STICKY,
            activeCoord.onStartCommand(VoxCommandService.ACTION_START, startId = 4)
        )
        assertEquals(1, activeHost.promoteCalls)
        assertEquals(1, activeHost.startAudioCalls)
        assertTrue(activeHost.serviceRunningState)

        // 4. Duplicate ACTION_LISTEN_ONCE while single command active does not re-promote.
        assertEquals(
            Service.START_STICKY,
            activeCoord.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 5)
        )
        assertEquals(2, activeHost.promoteCalls)
        assertTrue(activeHost.commandListeningState)
        assertEquals(
            Service.START_STICKY,
            activeCoord.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 6)
        )
        assertEquals(2, activeHost.promoteCalls)

        // Complete listen-once cleanly and preserve always-listening.
        val token = activeCoord.currentAttemptTokenForTesting()
        assertTrue(activeCoord.onSingleCommandRecognitionFinished(token))
        assertFalse(activeHost.commandListeningState)
        assertTrue(activeHost.serviceRunningState)
    }

    @Test
    fun coordinator_pause_resume_stop_clean_up_properly_when_resume_fails() {
        val host = FakeCoordinatorHost(
            alwaysListeningState = true,
            micPermission = true,
            speechRecognizerAvailable = false
        )
        val coordinator = VoxForegroundServiceCoordinator(host)
        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 1))
        assertEquals(Service.START_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_PAUSE_WAKE, startId = 2))
        assertTrue(host.alwaysListeningState)
        assertTrue(host.wakePausedState)

        // Revoke mic permission before resume: must fail closed and clear alwaysListening.
        host.micPermission = false
        assertEquals(Service.START_NOT_STICKY, coordinator.onStartCommand(VoxCommandService.ACTION_RESUME_WAKE, startId = 3))
        assertFalse(host.alwaysListeningState)
        assertFalse(host.serviceRunningState)
        assertFalse(host.wakePausedState)
        assertNotNull(host.statusBannerState)
        assertEquals(1, host.stopForegroundCalls)
    }

    private class FakeStartAdapter(
        var micPermission: Boolean = true,
        var serviceRunningState: Boolean = false,
        var serviceInstanceActive: Boolean = false,
        var commandListeningState: Boolean = false,
        var wakePausedState: Boolean = false,
        var alwaysListeningState: Boolean = false,
        var throwOnStartForeground: Exception? = null,
        var throwOnStartService: Exception? = null
    ) : VoxServiceStartAdapter {
        var statusBannerState: String? = null
        val dispatchedForegroundActions = mutableListOf<String>()
        val dispatchedServiceActions = mutableListOf<String>()
        val warnings = mutableListOf<String>()

        override fun hasMicPermission(): Boolean = micPermission
        override fun isServiceRunning(): Boolean = serviceRunningState
        override fun isServiceInstanceActive(): Boolean = serviceInstanceActive
        override fun isCommandListening(): Boolean = commandListeningState
        override fun isWakeWordPaused(): Boolean = wakePausedState
        override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState
        override fun setAlwaysListeningEnabled(enabled: Boolean) { alwaysListeningState = enabled }
        override fun setServiceRunning(running: Boolean) { serviceRunningState = running }
        override fun setCommandListening(listening: Boolean) { commandListeningState = listening }
        override fun setWakeWordPaused(paused: Boolean) { wakePausedState = paused }
        override fun setStatusBanner(message: String?) { statusBannerState = message }
        override fun startForegroundServiceCompat(action: String) {
            throwOnStartForeground?.let { throw it }
            dispatchedForegroundActions.add(action)
        }
        override fun startServiceCompat(action: String) {
            throwOnStartService?.let { throw it }
            dispatchedServiceActions.add(action)
        }
        override fun logWarning(message: String, error: Throwable?) {
            warnings.add(message)
        }
    }

    private class FakeCoordinatorHost(
        var alwaysListeningState: Boolean = false,
        var micPermission: Boolean = true,
        var speechRecognizerAvailable: Boolean = false,
        var wakeWordCalibrated: Boolean = true
    ) : VoxForegroundServiceHost {
        var promoteCalls: Int = 0
        var startAudioCalls: Int = 0
        var stopForegroundCalls: Int = 0
        var serviceRunningState: Boolean = false
        var commandListeningState: Boolean = false
        var wakePausedState: Boolean = false
        var statusBannerState: String? = null
        private var capturing: Boolean = false

        override fun promoteToForeground(): Boolean {
            promoteCalls++
            return micPermission
        }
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
        override fun stopServiceSelf(startId: Int) {}
        override fun logWarning(message: String, error: Throwable?) {}
        override fun setWakeWordPausedState(paused: Boolean) { wakePausedState = paused }
        override fun isWakeWordCalibrated(): Boolean = wakeWordCalibrated
    }
}
