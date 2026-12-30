package com.vox.assistant.ol.service

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import com.vox.assistant.ol.BuildConfig
import com.vox.assistant.ol.MainActivity
import com.vox.assistant.ol.R
import com.vox.assistant.ol.VoxNativeBridge
import com.vox.assistant.ol.accessibility.VoxAccessibilityBridge
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.auth.VoxSpeakerMath
import com.vox.assistant.ol.command.VoxContextResolver
import com.vox.assistant.ol.command.VoxLanguageMode
import com.vox.assistant.ol.command.VoxLanguageNormalizer
import com.vox.assistant.ol.data.VoxRepository
import com.vox.assistant.ol.data.VoxSettingsStore
import com.vox.assistant.ol.security.AppIdentity
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

private object Api31ForegroundExceptionHelper {
    fun isStartNotAllowed(throwable: Throwable): Boolean {
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            throwable is android.app.ForegroundServiceStartNotAllowedException
    }
}

internal interface VoxServiceStartAdapter {
    fun hasMicPermission(): Boolean
    fun isServiceRunning(): Boolean
    fun isServiceInstanceActive(): Boolean
    fun isCommandListening(): Boolean
    fun isWakeWordPaused(): Boolean
    fun isAlwaysListeningEnabled(): Boolean
    fun setAlwaysListeningEnabled(enabled: Boolean)
    fun setServiceRunning(running: Boolean)
    fun setCommandListening(listening: Boolean)
    fun setWakeWordPaused(paused: Boolean)
    fun setStatusBanner(message: String?)
    fun startForegroundServiceCompat(action: String)
    fun startServiceCompat(action: String)
    fun logWarning(message: String, error: Throwable? = null)
}

internal object VoxForegroundServiceStartDispatcher {
    fun dispatchStartAlwaysListening(adapter: VoxServiceStartAdapter): Boolean {
        if (!adapter.hasMicPermission()) {
            rollbackAllActiveStates(
                adapter = adapter,
                banner = "Microphone permission required for background listening."
            )
            return false
        }
        if (adapter.isServiceRunning() &&
            adapter.isServiceInstanceActive() &&
            !adapter.isWakeWordPaused()
        ) {
            // Suppress redundant duplicate start when always-listening foreground service is already active.
            return true
        }
        return try {
            adapter.startForegroundServiceCompat(VoxCommandService.ACTION_START)
            true
        } catch (ex: SecurityException) {
            adapter.logWarning("Microphone foreground service permission denied on start.", ex)
            rollbackAllActiveStates(
                adapter = adapter,
                banner = "Background microphone permission was denied by the system."
            )
            false
        } catch (ex: Exception) {
            val message = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                Api31ForegroundExceptionHelper.isStartNotAllowed(ex)
            ) {
                adapter.logWarning("Android 12+ background foreground service start blocked (ACTION_START).", ex)
                "Android restricted starting background microphone automatically. Open Vox and try again."
            } else {
                adapter.logWarning("Failed to start VoxCommandService (ACTION_START).", ex)
                "Unable to start background microphone service."
            }
            rollbackAllActiveStates(adapter = adapter, banner = message)
            false
        }
    }

    fun dispatchTriggerListenOnce(adapter: VoxServiceStartAdapter): Boolean {
        if (!adapter.hasMicPermission()) {
            adapter.setCommandListening(false)
            if (!adapter.isServiceRunning() || !adapter.isServiceInstanceActive()) {
                rollbackAllActiveStates(
                    adapter = adapter,
                    banner = "Microphone permission required for voice commands."
                )
            } else {
                adapter.setAlwaysListeningEnabled(false)
                adapter.setStatusBanner("Microphone permission required for voice commands.")
            }
            return false
        }
        if (adapter.isCommandListening() && adapter.isServiceInstanceActive()) {
            return true
        }
        return try {
            adapter.startForegroundServiceCompat(VoxCommandService.ACTION_LISTEN_ONCE)
            true
        } catch (ex: SecurityException) {
            adapter.logWarning("Microphone foreground service permission denied on listen-once.", ex)
            rollbackAfterListenOnceFailure(
                adapter = adapter,
                banner = "Microphone command permission was denied by the system."
            )
            false
        } catch (ex: Exception) {
            val message = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                Api31ForegroundExceptionHelper.isStartNotAllowed(ex)
            ) {
                adapter.logWarning("Android 12+ background foreground service start blocked (ACTION_LISTEN_ONCE).", ex)
                "Android restricted starting microphone command listener automatically."
            } else {
                adapter.logWarning("Failed to start VoxCommandService (ACTION_LISTEN_ONCE).", ex)
                "Unable to start voice command listener."
            }
            rollbackAfterListenOnceFailure(adapter = adapter, banner = message)
            false
        }
    }

    fun dispatchPauseWakeWord(adapter: VoxServiceStartAdapter): Boolean {
        if (!adapter.isServiceRunning() || !adapter.isServiceInstanceActive()) {
            adapter.setWakeWordPaused(false)
            adapter.setServiceRunning(false)
            return false
        }
        return try {
            adapter.startServiceCompat(VoxCommandService.ACTION_PAUSE_WAKE)
            true
        } catch (ex: Exception) {
            adapter.logWarning("Failed to dispatch ACTION_PAUSE_WAKE", ex)
            false
        }
    }

    fun dispatchResumeWakeWord(adapter: VoxServiceStartAdapter): Boolean {
        if (!adapter.hasMicPermission()) {
            rollbackAllActiveStates(
                adapter = adapter,
                banner = "Microphone permission required to resume wake listening."
            )
            return false
        }
        if (!adapter.isAlwaysListeningEnabled()) {
            adapter.setWakeWordPaused(false)
            if (!adapter.isServiceInstanceActive()) {
                adapter.setServiceRunning(false)
            }
            return false
        }
        return try {
            adapter.startForegroundServiceCompat(VoxCommandService.ACTION_RESUME_WAKE)
            true
        } catch (ex: SecurityException) {
            adapter.logWarning("Microphone foreground service permission denied on resume.", ex)
            rollbackAllActiveStates(
                adapter = adapter,
                banner = "Background microphone permission was denied by the system."
            )
            false
        } catch (ex: Exception) {
            val message = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                Api31ForegroundExceptionHelper.isStartNotAllowed(ex)
            ) {
                adapter.logWarning("Android 12+ background foreground service start blocked (ACTION_RESUME_WAKE).", ex)
                "Android restricted resuming background microphone automatically."
            } else {
                adapter.logWarning("Failed to dispatch ACTION_RESUME_WAKE", ex)
                "Unable to resume background microphone service."
            }
            rollbackAllActiveStates(adapter = adapter, banner = message)
            false
        }
    }

    private fun rollbackAllActiveStates(adapter: VoxServiceStartAdapter, banner: String) {
        adapter.setCommandListening(false)
        adapter.setWakeWordPaused(false)
        adapter.setServiceRunning(false)
        adapter.setAlwaysListeningEnabled(false)
        adapter.setStatusBanner(banner)
    }

    private fun rollbackAfterListenOnceFailure(adapter: VoxServiceStartAdapter, banner: String) {
        adapter.setCommandListening(false)
        if (!adapter.isServiceRunning() || !adapter.isServiceInstanceActive()) {
            adapter.setWakeWordPaused(false)
            adapter.setServiceRunning(false)
            adapter.setAlwaysListeningEnabled(false)
        }
        adapter.setStatusBanner(banner)
    }
}

internal interface VoxForegroundServiceHost {
    fun promoteToForeground(): Boolean
    fun isAlwaysListeningEnabled(): Boolean
    fun setAlwaysListeningEnabled(enabled: Boolean)
    fun hasMicPermission(): Boolean
    fun isSpeechRecognizerAvailable(): Boolean
    fun isAudioCapturing(): Boolean
    fun startAudioLevelMonitoring(): Boolean
    fun stopAudioCapture()
    fun cancelUtteranceSessions()
    fun setServiceRunning(running: Boolean)
    fun setCommandListening(listening: Boolean)
    fun setStatusBanner(message: String?)
    fun stopForegroundNotification()
    fun stopServiceSelf(startId: Int)
    fun logWarning(message: String, error: Throwable? = null)
    fun isWakeWordPaused(): Boolean = false
    fun pauseWakeWordMonitoring() {}
    fun resumeWakeWordMonitoring(): Boolean = true
    fun syncWakeWordConfiguration() {}
    fun setWakeWordPausedState(paused: Boolean) {}
    fun refreshForegroundNotification() {}
    fun isWakeWordCalibrated(): Boolean = false
    fun beginOneShotSpeechSession(attemptToken: Long): Boolean = true
    fun isContinuousModeEnabled(): Boolean = false
    fun isAwaitingConfirmation(): Boolean = false
    fun setContinuousSessionState(state: ContinuousSessionState) {}
    fun clearSessionContext() {}
    fun wipeNativeAudioAndSpeechBuffers() {}
}

/**
 * Deterministic, thread-safe orchestrator for a single explicit Speak Command
 * utterance session.
 *
 * Guarantees:
 * - Binds each attempt to a unique (attemptToken, sessionId) pair.
 * - Routes eligible denoised PCM16 frames to the active session via [VoxUtteranceSessionCoordinator.appendPcm16].
 * - Detects end-of-speech via native [VoxNativeBridge.VadState.SPEECH_END], silence hangover, and capture timeouts.
 * - Consumes the completed utterance exactly once via [VoxUtteranceSessionCoordinator.consumeForRecognition].
 * - Dispatches [OlSpeechRecognizer.recognize] strictly on [recognitionExecutor], never on the main or audio thread.
 * - Preserves the exact PCM16 utterance through [onTranscriptReady] (speaker verification / authorization)
 *   and zero-wipes it in a finally block on every path (success, blank, unavailable, failed, cancelled, shutdown).
 * - Rejects stale/duplicate callbacks and prevents completing a newer session.
 */
internal class VoxOneShotSpeechSessionOrchestrator(
    private val sessionCoordinator: VoxUtteranceSessionCoordinator,
    private val speechRecognizer: OlSpeechRecognizer,
    private val recognitionExecutor: Executor,
    private val timeoutScheduler: (delayMs: Long, task: () -> Unit) -> (() -> Unit),
    private val localeTagProvider: () -> String,
    private val isCaptureActive: () -> Boolean,
    private val startCapture: () -> Boolean,
    private val onTranscriptReady: (transcript: String, pcm16: ShortArray, sampleRateHz: Int) -> Unit,
    private val onSessionFinished: (attemptToken: Long, errorMessage: String?) -> Unit,
    private val logWarning: (message: String, error: Throwable?) -> Unit = { _, _ -> },
    private val sampleRateHz: Int = VoxAudioCaptureController.SAMPLE_RATE_HZ,
    private val minRecognitionSamples: Int = DEFAULT_MIN_RECOGNITION_SAMPLES,
    private val noSpeechTimeoutMs: Long = DEFAULT_NO_SPEECH_TIMEOUT_MS,
    private val maxUtteranceTimeoutMs: Long = DEFAULT_MAX_UTTERANCE_TIMEOUT_MS,
    private val endOfSpeechSilenceMs: Long = DEFAULT_END_OF_SPEECH_SILENCE_MS,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    private val testSdkInt: Int? = null
) {
    private enum class SessionState {
        IDLE,
        STARTING,
        LISTENING,
        RECOGNIZING,
        SHUTDOWN
    }

    private val lock = Any()
    private var state: SessionState = SessionState.IDLE
    private var activeAttemptToken: Long = 0L
    private var activeSessionId: Long = VoxUtteranceSessionCoordinator.NO_SESSION
    private var activeLocaleTag: String = "en-US"
    private var speechDetected: Boolean = false
    private var lastSpeechTimeMs: Long = 0L
    private var noSpeechCancel: (() -> Unit)? = null
    private var maxUtteranceCancel: (() -> Unit)? = null
    private var silenceCancel: (() -> Unit)? = null

    fun beginSession(attemptToken: Long): Boolean {
        if (attemptToken <= 0L) return false
        val sessionId: Long
        val needStartCapture: Boolean
        synchronized(lock) {
            if (state == SessionState.SHUTDOWN) {
                return false
            }
            cancelTimersLocked()
            val previousSessionId = activeSessionId
            if (previousSessionId != VoxUtteranceSessionCoordinator.NO_SESSION) {
                sessionCoordinator.cancelSession(previousSessionId)
            }
            sessionId = if (testSdkInt != null) {
                sessionCoordinator.beginSession(sdkInt = testSdkInt)
            } else {
                sessionCoordinator.beginSession()
            }
            activeAttemptToken = attemptToken
            activeSessionId = sessionId
            activeLocaleTag = localeTagProvider().ifBlank { "en-US" }
            speechDetected = false
            lastSpeechTimeMs = 0L
            state = SessionState.STARTING
            needStartCapture = !isCaptureActive()
        }

        try {
            speechRecognizer.reset()
        } catch (t: Throwable) {
            logWarning("Failed to reset speech recognizer before new session.", t)
        }

        val captureReady = if (needStartCapture) {
            try {
                startCapture()
            } catch (t: Throwable) {
                logWarning("Failed to start one-shot command audio capture.", t)
                false
            }
        } else {
            true
        }

        synchronized(lock) {
            if (state != SessionState.STARTING ||
                activeAttemptToken != attemptToken ||
                activeSessionId != sessionId
            ) {
                // Cancelled, errored synchronously during startCapture, or shut down.
                sessionCoordinator.cancelSession(sessionId)
                return false
            }
            if (!captureReady) {
                clearActiveLocked()
                sessionCoordinator.cancelSession(sessionId)
                return false
            }
            state = SessionState.LISTENING
            noSpeechCancel = scheduleSafely(noSpeechTimeoutMs) {
                onNoSpeechTimeout(attemptToken, sessionId)
            }
            maxUtteranceCancel = scheduleSafely(maxUtteranceTimeoutMs) {
                onMaxUtteranceTimeout(attemptToken, sessionId)
            }
            return true
        }
    }

    fun onPcm16Frame(frame: ShortArray, sampleCount: Int, isSpeechActive: Boolean) {
        if (sampleCount <= 0) return
        var triggerRecognition: RecognitionDispatch? = null
        var timeoutFinishAttempt: Long = 0L
        var timeoutFinishSession: Long = VoxUtteranceSessionCoordinator.NO_SESSION

        synchronized(lock) {
            if (state != SessionState.LISTENING) return
            val sessionId = activeSessionId
            if (sessionId == VoxUtteranceSessionCoordinator.NO_SESSION) return

            val appended = sessionCoordinator.appendPcm16(sessionId, frame, sampleCount)
            if (!appended) {
                // Session expired or was closed inside VoxUtteranceSessionCoordinator.
                timeoutFinishAttempt = activeAttemptToken
                timeoutFinishSession = sessionId
                cancelTimersLocked()
                clearActiveLocked()
                sessionCoordinator.cancelSession(sessionId)
            } else {
                val nowMs = clockMs()
                if (isSpeechActive) {
                    speechDetected = true
                    lastSpeechTimeMs = nowMs
                    noSpeechCancel?.invoke()
                    noSpeechCancel = null
                    silenceCancel?.invoke()
                    silenceCancel = null
                } else if (speechDetected) {
                    if (nowMs - lastSpeechTimeMs >= endOfSpeechSilenceMs) {
                        triggerRecognition = transitionToRecognizingLocked()
                    } else if (silenceCancel == null) {
                        val remainingMs = (endOfSpeechSilenceMs - (nowMs - lastSpeechTimeMs)).coerceAtLeast(1L)
                        val tokenSnapshot = activeAttemptToken
                        silenceCancel = scheduleSafely(remainingMs) {
                            onSilenceHangoverTimeout(tokenSnapshot, sessionId)
                        }
                    }
                }
            }
        }

        if (timeoutFinishAttempt > 0L) {
            sessionCoordinator.cancelSession(timeoutFinishSession)
            onSessionFinished(timeoutFinishAttempt, TIMEOUT_MESSAGE)
            return
        }
        triggerRecognition?.let { submitRecognition(it) }
    }

    fun onVadState(vadState: VoxNativeBridge.VadState) {
        val dispatch: RecognitionDispatch?
        synchronized(lock) {
            if (state != SessionState.LISTENING) return
            when (vadState) {
                VoxNativeBridge.VadState.SPEECH_START,
                VoxNativeBridge.VadState.SPEECH -> {
                    speechDetected = true
                    lastSpeechTimeMs = clockMs()
                    noSpeechCancel?.invoke()
                    noSpeechCancel = null
                    silenceCancel?.invoke()
                    silenceCancel = null
                    dispatch = null
                }
                VoxNativeBridge.VadState.SPEECH_END -> {
                    dispatch = if (speechDetected || sessionCoordinator.availableSamples() > 0) {
                        transitionToRecognizingLocked()
                    } else {
                        null
                    }
                }
                VoxNativeBridge.VadState.SILENCE,
                VoxNativeBridge.VadState.UNKNOWN -> {
                    dispatch = null
                }
            }
        }
        dispatch?.let { submitRecognition(it) }
    }

    fun onCaptureError(reason: String) {
        val finishAttempt: Long
        val sessionIdToCancel: Long
        synchronized(lock) {
            when (state) {
                SessionState.STARTING -> {
                    cancelTimersLocked()
                    sessionIdToCancel = activeSessionId
                    clearActiveLocked()
                    finishAttempt = 0L // Caller of beginSession() will finalize once.
                }
                SessionState.LISTENING -> {
                    cancelTimersLocked()
                    finishAttempt = activeAttemptToken
                    sessionIdToCancel = activeSessionId
                    clearActiveLocked()
                }
                else -> {
                    return
                }
            }
        }
        if (sessionIdToCancel != VoxUtteranceSessionCoordinator.NO_SESSION) {
            sessionCoordinator.cancelSession(sessionIdToCancel)
        }
        if (finishAttempt > 0L) {
            onSessionFinished(finishAttempt, reason)
        }
    }

    fun cancelActiveSession(reason: String? = CANCELLED_MESSAGE, notifyLifecycle: Boolean = true) {
        val finishAttempt: Long
        val sessionIdToCancel: Long
        synchronized(lock) {
            if (state == SessionState.IDLE || state == SessionState.SHUTDOWN) {
                return
            }
            cancelTimersLocked()
            finishAttempt = if (notifyLifecycle) activeAttemptToken else 0L
            sessionIdToCancel = activeSessionId
            clearActiveLocked()
        }
        if (sessionIdToCancel != VoxUtteranceSessionCoordinator.NO_SESSION) {
            sessionCoordinator.cancelSession(sessionIdToCancel)
        }
        try {
            speechRecognizer.cancel()
        } catch (t: Throwable) {
            logWarning("Error cancelling speech recognizer for active session.", t)
        }
        if (finishAttempt > 0L) {
            onSessionFinished(finishAttempt, reason)
        }
    }

    fun shutdown() {
        val finishAttempt: Long
        val sessionIdToCancel: Long
        synchronized(lock) {
            if (state == SessionState.SHUTDOWN) return
            cancelTimersLocked()
            finishAttempt = activeAttemptToken
            sessionIdToCancel = activeSessionId
            clearActiveLocked()
            state = SessionState.SHUTDOWN
        }
        if (sessionIdToCancel != VoxUtteranceSessionCoordinator.NO_SESSION) {
            sessionCoordinator.cancelSession(sessionIdToCancel)
        }
        sessionCoordinator.cancelAll()
        try {
            speechRecognizer.cancel()
        } catch (t: Throwable) {
            logWarning("Error cancelling speech recognizer during shutdown.", t)
        }
        if (finishAttempt > 0L) {
            onSessionFinished(finishAttempt, SHUTDOWN_MESSAGE)
        }
    }

    internal fun currentSessionIdForTesting(): Long = synchronized(lock) { activeSessionId }

    internal fun isActiveForTesting(): Boolean =
        synchronized(lock) { state == SessionState.STARTING || state == SessionState.LISTENING || state == SessionState.RECOGNIZING }

    private fun onNoSpeechTimeout(attemptToken: Long, sessionId: Long) {
        val matched: Boolean
        synchronized(lock) {
            if (state != SessionState.LISTENING ||
                activeAttemptToken != attemptToken ||
                activeSessionId != sessionId ||
                speechDetected
            ) {
                return
            }
            cancelTimersLocked()
            clearActiveLocked()
            matched = true
        }
        if (matched) {
            sessionCoordinator.cancelSession(sessionId)
            onSessionFinished(attemptToken, NO_SPEECH_TIMEOUT_MESSAGE)
        }
    }

    private fun onMaxUtteranceTimeout(attemptToken: Long, sessionId: Long) {
        val matched: Boolean
        synchronized(lock) {
            if (state != SessionState.LISTENING ||
                activeAttemptToken != attemptToken ||
                activeSessionId != sessionId
            ) {
                return
            }
            cancelTimersLocked()
            clearActiveLocked()
            matched = true
        }
        if (matched) {
            sessionCoordinator.cancelSession(sessionId)
            onSessionFinished(attemptToken, TIMEOUT_MESSAGE)
        }
    }

    private fun onSilenceHangoverTimeout(attemptToken: Long, sessionId: Long) {
        val dispatch: RecognitionDispatch?
        synchronized(lock) {
            silenceCancel = null
            if (state != SessionState.LISTENING ||
                activeAttemptToken != attemptToken ||
                activeSessionId != sessionId ||
                !speechDetected
            ) {
                return
            }
            val elapsedMs = clockMs() - lastSpeechTimeMs
            if (elapsedMs < endOfSpeechSilenceMs) {
                val remainingMs = (endOfSpeechSilenceMs - elapsedMs).coerceAtLeast(1L)
                silenceCancel = scheduleSafely(remainingMs) {
                    onSilenceHangoverTimeout(attemptToken, sessionId)
                }
                return
            }
            dispatch = transitionToRecognizingLocked()
        }
        dispatch?.let { submitRecognition(it) }
    }

    private fun transitionToRecognizingLocked(): RecognitionDispatch? {
        val sessionId = activeSessionId
        val attemptToken = activeAttemptToken
        if (sessionId == VoxUtteranceSessionCoordinator.NO_SESSION || attemptToken <= 0L) {
            return null
        }
        cancelTimersLocked()
        state = SessionState.RECOGNIZING
        return RecognitionDispatch(
            attemptToken = attemptToken,
            sessionId = sessionId,
            localeTag = activeLocaleTag
        )
    }

    private fun submitRecognition(dispatch: RecognitionDispatch) {
        try {
            recognitionExecutor.execute {
                executeRecognition(dispatch)
            }
        } catch (t: Throwable) {
            logWarning("Failed to dispatch one-shot speech recognition.", t)
            sessionCoordinator.cancelSession(dispatch.sessionId)
            finishIfMatching(dispatch.attemptToken, dispatch.sessionId, RECOGNITION_DISPATCH_FAILED_MESSAGE)
        }
    }

    private fun executeRecognition(dispatch: RecognitionDispatch) {
        if (!isMatchingRecognizing(dispatch.attemptToken, dispatch.sessionId)) {
            sessionCoordinator.cancelSession(dispatch.sessionId)
            return
        }

        val consumption = sessionCoordinator.consumeForRecognition(
            sessionId = dispatch.sessionId,
            minSamples = minRecognitionSamples
        )
        val ready = when (consumption) {
            is UtteranceConsumptionResult.Ready -> consumption
            is UtteranceConsumptionResult.Rejected -> {
                finishIfMatching(dispatch.attemptToken, dispatch.sessionId, consumption.reason)
                return
            }
        }

        val pcm16 = ready.pcm16
        try {
            if (!isMatchingRecognizing(dispatch.attemptToken, dispatch.sessionId)) {
                return
            }

            val result = speechRecognizer.recognize(
                pcm16 = pcm16,
                sampleRateHz = sampleRateHz,
                localeTag = dispatch.localeTag
            )

            if (!isMatchingRecognizing(dispatch.attemptToken, dispatch.sessionId)) {
                return
            }

            when (result) {
                is OlSpeechRecognitionResult.Recognized -> {
                    val transcript = result.transcript.trim()
                    if (transcript.isEmpty()) {
                        finishIfMatching(
                            dispatch.attemptToken,
                            dispatch.sessionId,
                            EMPTY_TRANSCRIPT_MESSAGE
                        )
                    } else {
                        onTranscriptReady(transcript, pcm16, sampleRateHz)
                        finishIfMatching(dispatch.attemptToken, dispatch.sessionId, null)
                    }
                }

                is OlSpeechRecognitionResult.Unavailable -> {
                    finishIfMatching(
                        dispatch.attemptToken,
                        dispatch.sessionId,
                        result.reason.ifBlank { UNAVAILABLE_MESSAGE }
                    )
                }

                is OlSpeechRecognitionResult.Failed -> {
                    finishIfMatching(
                        dispatch.attemptToken,
                        dispatch.sessionId,
                        result.reason.ifBlank { RECOGNITION_FAILED_MESSAGE }
                    )
                }
            }
        } catch (t: Throwable) {
            logWarning("One-shot speech recognition failed for session ${dispatch.sessionId}.", t)
            finishIfMatching(dispatch.attemptToken, dispatch.sessionId, RECOGNITION_FAILED_MESSAGE)
        } finally {
            VoxSpeakerMath.wipe(pcm16)
            synchronized(lock) {
                if (state == SessionState.RECOGNIZING &&
                    activeAttemptToken == dispatch.attemptToken &&
                    activeSessionId == dispatch.sessionId
                ) {
                    clearActiveLocked()
                }
            }
        }
    }

    private fun isMatchingRecognizing(attemptToken: Long, sessionId: Long): Boolean {
        synchronized(lock) {
            return state == SessionState.RECOGNIZING &&
                activeAttemptToken == attemptToken &&
                activeSessionId == sessionId
        }
    }

    private fun finishIfMatching(attemptToken: Long, sessionId: Long, errorMessage: String?) {
        val shouldNotify: Boolean
        synchronized(lock) {
            if (state == SessionState.RECOGNIZING &&
                activeAttemptToken == attemptToken &&
                activeSessionId == sessionId
            ) {
                clearActiveLocked()
                shouldNotify = true
            } else {
                shouldNotify = false
            }
        }
        if (shouldNotify) {
            onSessionFinished(attemptToken, errorMessage)
        }
    }

    private fun scheduleSafely(delayMs: Long, task: () -> Unit): () -> Unit {
        return try {
            timeoutScheduler(delayMs.coerceAtLeast(1L), task)
        } catch (t: Throwable) {
            logWarning("Failed to schedule speech session timeout.", t)
            return {}
        }
    }

    private fun cancelTimersLocked() {
        noSpeechCancel?.invoke()
        noSpeechCancel = null
        maxUtteranceCancel?.invoke()
        maxUtteranceCancel = null
        silenceCancel?.invoke()
        silenceCancel = null
    }

    private fun clearActiveLocked() {
        activeAttemptToken = 0L
        activeSessionId = VoxUtteranceSessionCoordinator.NO_SESSION
        speechDetected = false
        lastSpeechTimeMs = 0L
        if (state != SessionState.SHUTDOWN) {
            state = SessionState.IDLE
        }
    }

    private data class RecognitionDispatch(
        val attemptToken: Long,
        val sessionId: Long,
        val localeTag: String
    )

    companion object {
        const val DEFAULT_MIN_RECOGNITION_SAMPLES = 3200 // 200 ms at 16 kHz
        const val DEFAULT_NO_SPEECH_TIMEOUT_MS = 5_000L
        const val DEFAULT_MAX_UTTERANCE_TIMEOUT_MS = 8_000L
        const val DEFAULT_END_OF_SPEECH_SILENCE_MS = 700L

        const val UNAVAILABLE_MESSAGE =
            "Built-in offline speech engine is currently unavailable."
        const val NO_SPEECH_TIMEOUT_MESSAGE =
            "No speech detected. Command listening timed out."
        const val TIMEOUT_MESSAGE = "Command listening timed out."
        const val CANCELLED_MESSAGE = "Command listening cancelled."
        const val SHUTDOWN_MESSAGE = "Voice service shut down."
        const val EMPTY_TRANSCRIPT_MESSAGE = "No speech recognized. Please try again."
        const val RECOGNITION_FAILED_MESSAGE = "Speech recognition failed."
        const val RECOGNITION_DISPATCH_FAILED_MESSAGE =
            "Speech recognition could not be dispatched."
    }
}

/**
 * Thread-safe deterministic coordinator for [VoxCommandService] start, one-time
 * recognition, stop, timeout, cancellation, and exception cleanup paths.
 *
 * Prevents orphaned foreground notifications when [VoxCommandService.ACTION_LISTEN_ONCE]
 * completes or fails while `alwaysListening == false`, while preserving an active
 * `alwaysListening` session and guarding against duplicate cleanup or stale callbacks.
 */
internal class VoxForegroundServiceCoordinator(
    private val host: VoxForegroundServiceHost
) {
    private val lock = Any()
    private var latestStartId: Int = -1
    private var listenOnceAttemptSeq: Long = 0L
    private var singleCommandActive: Boolean = false
    private var continuousSessionActive: Boolean = false
    private var stopContinuousRequested: Boolean = false
    private var consecutiveTransientErrors: Int = 0
    private var alwaysListeningSessionActive: Boolean = false
    private var wakePaused: Boolean = false
    private var foregroundPromoted: Boolean = false
    private var stoppedExplicitly: Boolean = false

    fun onStartCommand(action: String?, startId: Int): Int {
        synchronized(lock) {
            latestStartId = startId
            return when (action) {
                VoxCommandService.ACTION_STOP -> handleStopLocked(startId)
                VoxCommandService.ACTION_STOP_CONTINUOUS -> handleStopContinuousLocked(startId)
                VoxCommandService.ACTION_START_CONTINUOUS -> handleStartContinuousLocked(startId)
                VoxCommandService.ACTION_PAUSE_WAKE -> handlePauseWakeLocked(startId)
                VoxCommandService.ACTION_RESUME_WAKE -> handleResumeWakeLocked(startId)
                VoxCommandService.ACTION_LISTEN_ONCE -> handleListenOnceLocked(startId)
                VoxCommandService.ACTION_START -> handleAlwaysListeningStartLocked(startId)
                null -> {
                    if (!host.isAlwaysListeningEnabled()) {
                        handleStopLocked(startId)
                    } else {
                        handleAlwaysListeningStartLocked(startId)
                    }
                }
                else -> handleAlwaysListeningStartLocked(startId)
            }
        }
    }

    fun onWakeWordDetected(): Boolean {
        synchronized(lock) {
            if (stoppedExplicitly || !alwaysListeningSessionActive || wakePaused || singleCommandActive) {
                return false
            }
            if (!host.hasMicPermission() ||
                !host.isAlwaysListeningEnabled() ||
                !host.isWakeWordCalibrated()
            ) {
                return false
            }
            if (host.isContinuousModeEnabled()) {
                continuousSessionActive = true
                stopContinuousRequested = false
                consecutiveTransientErrors = 0
                host.setContinuousSessionState(ContinuousSessionState.CONTINUOUS_ACTIVE)
            }
            handleListenOnceLocked(latestStartId)
            return true
        }
    }

    fun requestStopContinuousSessionFromUtterance() {
        synchronized(lock) {
            stopContinuousRequested = true
            continuousSessionActive = false
            host.setContinuousSessionState(ContinuousSessionState.STOPPING)
            host.clearSessionContext()
            try {
                host.wipeNativeAudioAndSpeechBuffers()
            } catch (t: Throwable) {
                host.logWarning("Error wiping native buffers during utterance session stop.", t)
            }
        }
    }

    fun isContinuousSessionActive(): Boolean = synchronized(lock) { continuousSessionActive }

    fun onSingleCommandRecognitionFinished(
        attemptToken: Long,
        errorMessage: String? = null
    ): Boolean {
        synchronized(lock) {
            if (!singleCommandActive || attemptToken != listenOnceAttemptSeq) {
                return false
            }
            singleCommandActive = false
            host.setCommandListening(false)

            if (stopContinuousRequested) {
                stopContinuousRequested = false
                continuousSessionActive = false
                consecutiveTransientErrors = 0
                host.clearSessionContext()
                host.setStatusBanner("Continuous voice session stopped.")
                finalizeListenOnceLocked(latestStartId)
                return true
            }

            if (continuousSessionActive && !stoppedExplicitly) {
                val isBenignSilence = errorMessage == null ||
                    errorMessage == VoxOneShotSpeechSessionOrchestrator.NO_SPEECH_TIMEOUT_MESSAGE ||
                    errorMessage == VoxOneShotSpeechSessionOrchestrator.EMPTY_TRANSCRIPT_MESSAGE
                val isTransientError = errorMessage == VoxOneShotSpeechSessionOrchestrator.TIMEOUT_MESSAGE ||
                    errorMessage == VoxOneShotSpeechSessionOrchestrator.RECOGNITION_FAILED_MESSAGE

                val canContinue = host.hasMicPermission() && host.isSpeechRecognizerAvailable()
                if (canContinue && isBenignSilence) {
                    consecutiveTransientErrors = 0
                    if (errorMessage != null && errorMessage != VoxOneShotSpeechSessionOrchestrator.NO_SPEECH_TIMEOUT_MESSAGE) {
                        host.setStatusBanner(errorMessage)
                    } else {
                        host.setStatusBanner(null)
                    }
                    return reArmContinuousUtteranceLocked()
                }
                if (canContinue && isTransientError && consecutiveTransientErrors < MAX_CONTINUOUS_TRANSIENT_ERRORS) {
                    consecutiveTransientErrors++
                    host.setStatusBanner(errorMessage)
                    return reArmContinuousUtteranceLocked()
                }

                // Fatal error, permission loss, unavailable STT, or bounded retries exhausted: stop safely.
                continuousSessionActive = false
                consecutiveTransientErrors = 0
                host.clearSessionContext()
                host.setContinuousSessionState(ContinuousSessionState.ERROR_STOPPED)
                host.setStatusBanner(errorMessage ?: "Continuous session stopped safely.")
                finalizeListenOnceLocked(latestStartId, preserveErrorState = true)
                return true
            }

            if (errorMessage != null) {
                host.setStatusBanner(errorMessage)
            }
            finalizeListenOnceLocked(latestStartId)
            return true
        }
    }

    private fun handleStartContinuousLocked(startId: Int): Int {
        if (!host.hasMicPermission()) {
            continuousSessionActive = false
            host.setContinuousSessionState(ContinuousSessionState.ERROR_STOPPED)
            host.setStatusBanner("Microphone permission required for continuous voice commands.")
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }
        if (continuousSessionActive && singleCommandActive && foregroundPromoted) {
            return if (shouldPreserveAlwaysListeningLocked()) Service.START_STICKY else Service.START_NOT_STICKY
        }
        stoppedExplicitly = false
        stopContinuousRequested = false
        consecutiveTransientErrors = 0
        continuousSessionActive = true
        host.setContinuousSessionState(ContinuousSessionState.CONTINUOUS_ACTIVE)
        val resultMode = handleListenOnceLocked(startId)
        if (!singleCommandActive) {
            continuousSessionActive = false
            host.clearSessionContext()
            host.setContinuousSessionState(
                if (host.isSpeechRecognizerAvailable()) ContinuousSessionState.ERROR_STOPPED
                else ContinuousSessionState.IDLE
            )
        } else {
            host.refreshForegroundNotification()
        }
        return resultMode
    }

    private fun handleStopContinuousLocked(startId: Int): Int {
        continuousSessionActive = false
        stopContinuousRequested = false
        consecutiveTransientErrors = 0
        singleCommandActive = false
        listenOnceAttemptSeq++
        host.setContinuousSessionState(ContinuousSessionState.STOPPING)
        host.setCommandListening(false)
        host.clearSessionContext()
        try {
            host.cancelUtteranceSessions()
        } catch (t: Throwable) {
            host.logWarning("Error cancelling utterance sessions during continuous stop.", t)
        }
        try {
            host.wipeNativeAudioAndSpeechBuffers()
        } catch (t: Throwable) {
            host.logWarning("Error wiping native buffers during continuous stop.", t)
        }
        host.setStatusBanner("Continuous voice session stopped.")
        return finalizeListenOnceLocked(startId)
    }

    private fun reArmContinuousUtteranceLocked(): Boolean {
        val nextToken = ++listenOnceAttemptSeq
        singleCommandActive = true
        host.setContinuousSessionState(
            if (host.isAwaitingConfirmation()) ContinuousSessionState.AWAITING_CONFIRMATION
            else ContinuousSessionState.CONTINUOUS_ACTIVE
        )
        host.setCommandListening(true)
        val started = try {
            host.beginOneShotSpeechSession(nextToken)
        } catch (t: Throwable) {
            host.logWarning("Failed to re-arm continuous command utterance.", t)
            false
        }
        if (!started) {
            singleCommandActive = false
            continuousSessionActive = false
            consecutiveTransientErrors = 0
            host.setCommandListening(false)
            host.clearSessionContext()
            host.setContinuousSessionState(ContinuousSessionState.ERROR_STOPPED)
            host.setStatusBanner("Unable to continue listening. Microphone session stopped.")
            finalizeListenOnceLocked(latestStartId, preserveErrorState = true)
            return false
        }
        host.refreshForegroundNotification()
        return true
    }

    companion object {
        private const val MAX_CONTINUOUS_TRANSIENT_ERRORS = 3
    }

    private fun handleAlwaysListeningStartLocked(startId: Int): Int {
        if (!host.hasMicPermission()) {
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            host.setStatusBanner("Microphone permission required for background listening.")
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        if (!host.isAlwaysListeningEnabled()) {
            // Stale ACTION_START intent delivered after always-listening was turned off.
            alwaysListeningSessionActive = false
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        if (alwaysListeningSessionActive &&
            foregroundPromoted &&
            !wakePaused &&
            !singleCommandActive &&
            host.isWakeWordCalibrated() &&
            host.isAudioCapturing()
        ) {
            // Duplicate ACTION_START while already capturing cleanly: preserve session & sequence.
            host.syncWakeWordConfiguration()
            host.setServiceRunning(true)
            host.setStatusBanner(null)
            host.refreshForegroundNotification()
            return Service.START_STICKY
        }

        stoppedExplicitly = false
        singleCommandActive = false
        wakePaused = false
        listenOnceAttemptSeq++

        val promoted = try {
            host.promoteToForeground()
        } catch (t: Throwable) {
            host.logWarning("Failed to promote always-listening service to foreground.", t)
            false
        }

        if (!promoted) {
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        foregroundPromoted = true
        host.setWakeWordPausedState(false)
        host.syncWakeWordConfiguration()

        if (!host.isWakeWordCalibrated()) {
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            host.setStatusBanner("Wake engine is not calibrated yet — background microphone remains off.")
            teardownServiceLocked(startId, removeForeground = true)
            return Service.START_NOT_STICKY
        }

        val monitorStarted = try {
            host.isAudioCapturing() || host.startAudioLevelMonitoring()
        } catch (t: Throwable) {
            host.logWarning("Failed to start background audio monitoring.", t)
            host.setStatusBanner("Unable to start background microphone monitoring.")
            false
        }

        if (!monitorStarted || !host.hasMicPermission()) {
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            teardownServiceLocked(startId, removeForeground = true)
            return Service.START_NOT_STICKY
        }

        alwaysListeningSessionActive = true
        host.setServiceRunning(true)
        host.setContinuousSessionState(ContinuousSessionState.LISTENING_FOR_WAKE)
        host.setStatusBanner(null)
        host.refreshForegroundNotification()
        return Service.START_STICKY
    }

    private fun handlePauseWakeLocked(startId: Int): Int {
        if (!alwaysListeningSessionActive && !host.isAlwaysListeningEnabled()) {
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }
        wakePaused = true
        host.pauseWakeWordMonitoring()
        host.setWakeWordPausedState(true)
        host.refreshForegroundNotification()
        return Service.START_STICKY
    }

    private fun handleResumeWakeLocked(startId: Int): Int {
        stoppedExplicitly = false
        if (!host.isAlwaysListeningEnabled() || !host.hasMicPermission()) {
            wakePaused = false
            host.setWakeWordPausedState(false)
            if (!host.hasMicPermission()) {
                host.setAlwaysListeningEnabled(false)
                host.setStatusBanner("Microphone permission required for background listening.")
            }
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        if (!foregroundPromoted) {
            val promoted = try {
                host.promoteToForeground()
            } catch (t: Throwable) {
                host.logWarning("Failed to re-promote service to foreground on resume.", t)
                false
            }
            if (!promoted) {
                alwaysListeningSessionActive = false
                host.setAlwaysListeningEnabled(false)
                teardownServiceLocked(startId, removeForeground = false)
                return Service.START_NOT_STICKY
            }
            foregroundPromoted = true
        }

        wakePaused = false
        host.setWakeWordPausedState(false)
        host.syncWakeWordConfiguration()

        if (!host.isWakeWordCalibrated()) {
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            host.setStatusBanner("Wake engine is not calibrated yet — background microphone remains off.")
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        val resumed = try {
            host.resumeWakeWordMonitoring()
        } catch (t: Throwable) {
            host.logWarning("Failed to resume wake monitoring.", t)
            false
        }
        if (!resumed || !host.hasMicPermission()) {
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            host.setStatusBanner("Microphone stream unavailable; wake listening stopped.")
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        alwaysListeningSessionActive = true
        host.setServiceRunning(true)
        host.setStatusBanner(null)
        host.refreshForegroundNotification()
        return Service.START_STICKY
    }

    private fun handleListenOnceLocked(startId: Int): Int {
        if (!host.hasMicPermission()) {
            singleCommandActive = false
            alwaysListeningSessionActive = false
            host.setCommandListening(false)
            host.setAlwaysListeningEnabled(false)
            host.setStatusBanner("Microphone permission required for voice commands.")
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        if (singleCommandActive && foregroundPromoted) {
            return if (shouldPreserveAlwaysListeningLocked()) {
                Service.START_STICKY
            } else {
                Service.START_NOT_STICKY
            }
        }

        stoppedExplicitly = false
        val attemptToken = ++listenOnceAttemptSeq
        singleCommandActive = true

        val promoted = try {
            host.promoteToForeground()
        } catch (t: Throwable) {
            host.logWarning("Failed to promote single-command service to foreground.", t)
            false
        }

        if (!promoted) {
            singleCommandActive = false
            host.setCommandListening(false)
            if (shouldPreserveAlwaysListeningLocked()) {
                host.setServiceRunning(true)
                return Service.START_STICKY
            }
            alwaysListeningSessionActive = false
            teardownServiceLocked(startId, removeForeground = foregroundPromoted)
            return Service.START_NOT_STICKY
        }

        foregroundPromoted = true
        host.setServiceRunning(true)

        val recognizerReady = try {
            host.isSpeechRecognizerAvailable()
        } catch (t: Throwable) {
            host.logWarning("Error checking speech recognizer availability.", t)
            singleCommandActive = false
            host.setCommandListening(false)
            host.cancelUtteranceSessions()
            host.setStatusBanner("Speech recognition failed to initialize.")
            return finalizeListenOnceLocked(startId)
        }

        if (!recognizerReady) {
            singleCommandActive = false
            host.setCommandListening(false)
            host.cancelUtteranceSessions()
            host.setStatusBanner(
                VoxOneShotSpeechSessionOrchestrator.UNAVAILABLE_MESSAGE
            )
            return finalizeListenOnceLocked(startId)
        }

        host.setCommandListening(true)
        val sessionStarted = try {
            host.beginOneShotSpeechSession(attemptToken)
        } catch (t: Throwable) {
            host.logWarning("Failed to start one-shot speech session.", t)
            host.setStatusBanner("Unable to start voice command capture.")
            false
        }
        if (!sessionStarted) {
            singleCommandActive = false
            host.setCommandListening(false)
            host.cancelUtteranceSessions()
            return finalizeListenOnceLocked(startId)
        }
        return if (shouldPreserveAlwaysListeningLocked()) {
            Service.START_STICKY
        } else {
            Service.START_NOT_STICKY
        }
    }

    private fun handleStopLocked(startId: Int): Int {
        stoppedExplicitly = true
        alwaysListeningSessionActive = false
        continuousSessionActive = false
        stopContinuousRequested = false
        consecutiveTransientErrors = 0
        wakePaused = false
        singleCommandActive = false
        listenOnceAttemptSeq++
        host.setWakeWordPausedState(false)
        host.clearSessionContext()
        try {
            host.wipeNativeAudioAndSpeechBuffers()
        } catch (t: Throwable) {
            host.logWarning("Error wiping native buffers during service stop.", t)
        }
        host.setContinuousSessionState(ContinuousSessionState.IDLE)
        teardownServiceLocked(startId, removeForeground = foregroundPromoted)
        host.setAlwaysListeningEnabled(false)
        return Service.START_NOT_STICKY
    }

    private fun finalizeListenOnceLocked(startId: Int, preserveErrorState: Boolean = false): Int {
        if (shouldPreserveAlwaysListeningLocked()) {
            alwaysListeningSessionActive = true
            host.setServiceRunning(true)
            if (wakePaused) {
                try {
                    host.stopAudioCapture()
                } catch (t: Throwable) {
                    host.logWarning("Failed to stop one-shot capture while wake word is paused.", t)
                }
                host.setContinuousSessionState(ContinuousSessionState.IDLE)
                host.refreshForegroundNotification()
                return Service.START_STICKY
            }
            val resumed = try {
                host.isAudioCapturing() || host.startAudioLevelMonitoring()
            } catch (t: Throwable) {
                host.logWarning("Failed to resume always-listening audio monitor.", t)
                false
            }
            if (resumed) {
                host.setContinuousSessionState(ContinuousSessionState.LISTENING_FOR_WAKE)
                host.refreshForegroundNotification()
                return Service.START_STICKY
            }
            alwaysListeningSessionActive = false
            host.setAlwaysListeningEnabled(false)
            host.setStatusBanner("Background microphone monitor could not be resumed.")
        }

        alwaysListeningSessionActive = false
        teardownServiceLocked(
            startId = startId,
            removeForeground = foregroundPromoted,
            preserveErrorState = preserveErrorState
        )
        return Service.START_NOT_STICKY
    }

    fun onFatalCaptureFailure(reason: String, permissionRevoked: Boolean): Boolean {
        synchronized(lock) {
            if (stoppedExplicitly &&
                !foregroundPromoted &&
                !alwaysListeningSessionActive &&
                !singleCommandActive
            ) {
                return false
            }
            stoppedExplicitly = true
            alwaysListeningSessionActive = false
            singleCommandActive = false
            wakePaused = false
            listenOnceAttemptSeq++
            host.setWakeWordPausedState(false)
            host.setStatusBanner(reason)
            if (permissionRevoked) {
                host.logWarning("Capture torn down after RECORD_AUDIO revocation: $reason")
            } else {
                host.logWarning("Capture torn down after fatal capture error: $reason")
            }
            teardownServiceLocked(latestStartId, removeForeground = foregroundPromoted)
            host.setAlwaysListeningEnabled(false)
            return true
        }
    }

    fun onTaskRemovedCleanup() {
        synchronized(lock) {
            if (!host.isAlwaysListeningEnabled() ||
                !host.hasMicPermission() ||
                !host.isWakeWordCalibrated() ||
                wakePaused
            ) {
                stoppedExplicitly = true
                alwaysListeningSessionActive = false
                singleCommandActive = false
                wakePaused = false
                listenOnceAttemptSeq++
                host.setWakeWordPausedState(false)
                teardownServiceLocked(latestStartId, removeForeground = foregroundPromoted)
                host.setAlwaysListeningEnabled(false)
            }
        }
    }

    private fun shouldPreserveAlwaysListeningLocked(): Boolean {
        return !stoppedExplicitly &&
            host.isAlwaysListeningEnabled() &&
            host.hasMicPermission() &&
            host.isWakeWordCalibrated()
    }

    private fun teardownServiceLocked(
        startId: Int,
        removeForeground: Boolean,
        preserveErrorState: Boolean = false
    ) {
        singleCommandActive = false
        continuousSessionActive = false
        stopContinuousRequested = false
        consecutiveTransientErrors = 0
        alwaysListeningSessionActive = false
        wakePaused = false
        host.setCommandListening(false)
        host.setWakeWordPausedState(false)
        host.clearSessionContext()
        try {
            host.stopAudioCapture()
        } catch (t: Throwable) {
            host.logWarning("Error stopping audio capture during service cleanup.", t)
        }
        try {
            host.cancelUtteranceSessions()
        } catch (t: Throwable) {
            host.logWarning("Error cancelling utterance sessions during service cleanup.", t)
        }
        try {
            host.wipeNativeAudioAndSpeechBuffers()
        } catch (t: Throwable) {
            host.logWarning("Error wiping native buffers during service teardown.", t)
        }
        if (removeForeground) {
            try {
                host.stopForegroundNotification()
            } catch (t: Throwable) {
                host.logWarning("Error removing foreground notification.", t)
            }
            foregroundPromoted = false
        }
        if (!preserveErrorState) {
            host.setContinuousSessionState(ContinuousSessionState.IDLE)
        }
        host.setServiceRunning(false)
        host.stopServiceSelf(startId)
    }

    internal fun currentAttemptTokenForTesting(): Long = synchronized(lock) { listenOnceAttemptSeq }
}

class VoxCommandService : Service() {

    private val ioExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "VoxCommandServiceIO").apply { isDaemon = true }
    }
    private val wakeDispatchExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "VoxWakeDispatch").apply { isDaemon = true }
    }
    private val speechTimeoutScheduler: ScheduledExecutorService =
        Executors.newSingleThreadScheduledExecutor { runnable ->
            Thread(runnable, "VoxSpeechTimeout").apply { isDaemon = true }
        }

    private lateinit var repository: VoxRepository
    private lateinit var ttsManager: VoxTtsManager
    private lateinit var speechRecognizer: OlSpeechRecognizer
    private lateinit var audioCaptureController: VoxAudioCaptureController
    private lateinit var wakeWordController: VoxWakeWordController
    private lateinit var lifecycleCoordinator: VoxForegroundServiceCoordinator
    internal lateinit var speechSessionOrchestrator: VoxOneShotSpeechSessionOrchestrator
    private var prefsUnsubscribe: (() -> Unit)? = null
    internal val utteranceBuffer = VoxUtteranceRingBuffer()
    internal val sessionCoordinator = VoxUtteranceSessionCoordinator(utteranceBuffer)
    internal val contextResolver = VoxContextResolver()

    private var peakSessionLevel: Float = 0f

    override fun onCreate() {
        super.onCreate()
        activeServiceInstance = true
        VoxNativeBridge.initialize(
            appId = AppIdentity.APPLICATION_ID,
            engineName = AppIdentity.RESERVED_NATIVE_ENGINE_NAME,
            enableDebugLogging = BuildConfig.DEBUG
        )
        repository = VoxRepository(this)
        ttsManager = VoxTtsManager(this)
        VoxAccessibilityBridge.setForegroundAppListener { pkg ->
            contextResolver.updateForegroundApp(pkg)
            VoxRuntimeState.setActiveForegroundApp(pkg)
        }
        speechRecognizer = VoxBuiltInSpeechRecognizer(
            appFilesDir = filesDir,
            openBundledAsset = {
                try {
                    assets.open(VoxBundledWhisperProvisioner.BUNDLED_ASSET_PATH)
                } catch (_: Throwable) {
                    null
                }
            }
        )
        ioExecutor.execute {
            try {
                (speechRecognizer as? VoxBuiltInSpeechRecognizer)?.ensureReady()
            } catch (t: Throwable) {
                Log.w(TAG, "Background warm-up of built-in speech engine failed", t)
            }
        }
        wakeWordController = VoxWakeWordController(
            wakeApi = VoxNativeBridge.wakeWordApi,
            dispatchExecutor = wakeDispatchExecutor,
            onWakeAccepted = { _ ->
                // Trigger arrives asynchronously off VoxAudioCaptureThread; opens command capture only.
                lifecycleCoordinator.onWakeWordDetected()
            },
            onSnapshotChanged = { snapshot ->
                VoxRuntimeState.setWakeWordPaused(snapshot.paused)
                VoxRuntimeState.setWakeCalibrationStatus(snapshot.calibrationStatus.name)
            }
        )
        ttsManager.setOnSpeakingStateChanged { speaking ->
            wakeWordController.setTtsSuppressing(speaking)
        }
        speechSessionOrchestrator = VoxOneShotSpeechSessionOrchestrator(
            sessionCoordinator = sessionCoordinator,
            speechRecognizer = speechRecognizer,
            recognitionExecutor = ioExecutor,
            timeoutScheduler = { delayMs, task ->
                val future = speechTimeoutScheduler.schedule(
                    task,
                    delayMs.coerceAtLeast(1L),
                    TimeUnit.MILLISECONDS
                )
                return@VoxOneShotSpeechSessionOrchestrator { future.cancel(false) }
            },
            localeTagProvider = { repository.preferences.value.offlineLanguage.localeTag },
            isCaptureActive = { audioCaptureController.isCapturing() },
            startCapture = { startOneShotCommandCapture() },
            onTranscriptReady = { transcript, pcm16, sampleRateHz ->
                handleRecognizedPhrase(
                    spoken = transcript,
                    verificationPcm16 = pcm16,
                    sampleRateHz = sampleRateHz
                )
            },
            onSessionFinished = { attemptToken, errorMessage ->
                lifecycleCoordinator.onSingleCommandRecognitionFinished(attemptToken, errorMessage)
            },
            logWarning = { message, error ->
                if (error != null) {
                    Log.w(TAG, message, error)
                } else {
                    Log.w(TAG, message)
                }
            }
        )
        audioCaptureController = VoxAudioCaptureController(
            context = this,
            onTelemetry = { telemetry ->
                VoxRuntimeState.setAudioLevel(telemetry.normalizedLevel)
                if (telemetry.normalizedLevel > peakSessionLevel) {
                    peakSessionLevel = telemetry.normalizedLevel
                }
                if (telemetry.errorMessage != null) {
                    VoxRuntimeState.setStatusBanner(telemetry.errorMessage)
                    speechSessionOrchestrator.onCaptureError(telemetry.errorMessage)
                } else {
                    speechSessionOrchestrator.onVadState(telemetry.vadState)
                    if (telemetry.vadState.isSpeechActive && !VoxRuntimeState.isCommandListening.value) {
                        VoxRuntimeState.setDistanceNote(
                            SystemStatusHelper.estimateDistanceNote(telemetry.normalizedLevel)
                        )
                    }
                }
            },
            onPcm16Frame = { frame, count, isSpeechActive ->
                speechSessionOrchestrator.onPcm16Frame(frame, count, isSpeechActive)
            }
        )
        audioCaptureController.setWakeOutcomeListener { outcome ->
            wakeWordController.onFrameOutcome(outcome)
        }
        audioCaptureController.setFatalCaptureErrorListener { reason, permissionRevoked ->
            lifecycleCoordinator.onFatalCaptureFailure(reason, permissionRevoked)
        }
        lifecycleCoordinator = VoxForegroundServiceCoordinator(
            object : VoxForegroundServiceHost {
                override fun promoteToForeground(): Boolean = this@VoxCommandService.promoteToForeground()
                override fun isAlwaysListeningEnabled(): Boolean = repository.preferences.value.alwaysListening
                override fun setAlwaysListeningEnabled(enabled: Boolean) {
                    repository.settingsStore.updateAlwaysListening(enabled)
                }
                override fun hasMicPermission(): Boolean = this@VoxCommandService.hasMicPermission()
                override fun isSpeechRecognizerAvailable(): Boolean = speechRecognizer.isAvailable()
                override fun isAudioCapturing(): Boolean = audioCaptureController.isCapturing()
                override fun startAudioLevelMonitoring(): Boolean =
                    this@VoxCommandService.startAudioLevelMonitoring()
                override fun stopAudioCapture() = audioCaptureController.stop()
                override fun cancelUtteranceSessions() {
                    speechSessionOrchestrator.cancelActiveSession(reason = null, notifyLifecycle = false)
                    sessionCoordinator.cancelAll()
                }
                override fun beginOneShotSpeechSession(attemptToken: Long): Boolean {
                    peakSessionLevel = 0f
                    return speechSessionOrchestrator.beginSession(attemptToken)
                }
                override fun setServiceRunning(running: Boolean) =
                    VoxRuntimeState.setServiceRunning(running)
                override fun setCommandListening(listening: Boolean) {
                    VoxRuntimeState.setCommandListening(listening)
                    wakeWordController.setCommandCaptureActive(listening)
                }
                override fun setStatusBanner(message: String?) =
                    VoxRuntimeState.setStatusBanner(message)
                override fun stopForegroundNotification() {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                        stopForeground(STOP_FOREGROUND_REMOVE)
                    } else {
                        @Suppress("DEPRECATION")
                        stopForeground(true)
                    }
                }
                override fun stopServiceSelf(startId: Int) {
                    if (startId > 0) {
                        if (!stopSelfResult(startId)) {
                            stopSelf()
                        }
                    } else {
                        stopSelf()
                    }
                }
                override fun logWarning(message: String, error: Throwable?) {
                    if (error != null) {
                        Log.w(TAG, message, error)
                    } else {
                        Log.w(TAG, message)
                    }
                }
                override fun isWakeWordPaused(): Boolean = wakeWordController.snapshot().paused
                override fun pauseWakeWordMonitoring() {
                    wakeWordController.pause()
                    audioCaptureController.pause()
                }
                override fun resumeWakeWordMonitoring(): Boolean {
                    if (!hasMicPermission() || !isWakeWordCalibrated()) {
                        return false
                    }
                    val resumedCapture = when {
                        audioCaptureController.isCapturing() -> true
                        audioCaptureController.isPaused() -> audioCaptureController.resume()
                        else -> startAudioLevelMonitoring()
                    }
                    if (!resumedCapture) {
                        return false
                    }
                    wakeWordController.resume()
                    return true
                }
                override fun syncWakeWordConfiguration() {
                    wakeWordController.syncPreferences(repository.preferences.value)
                }
                override fun setWakeWordPausedState(paused: Boolean) {
                    VoxRuntimeState.setWakeWordPaused(paused)
                }
                override fun refreshForegroundNotification() {
                    val manager = getSystemService(NotificationManager::class.java) ?: return
                    manager.notify(NOTIFICATION_ID, buildNotification())
                }
                override fun isWakeWordCalibrated(): Boolean =
                    wakeWordController.snapshot().calibrationStatus ==
                        VoxNativeBridge.WakeCalibrationStatus.VALIDATED
                override fun isContinuousModeEnabled(): Boolean = true
                override fun isAwaitingConfirmation(): Boolean =
                    VoxRuntimeState.pendingConfirmation.value != null
                override fun setContinuousSessionState(state: ContinuousSessionState) {
                    VoxRuntimeState.setContinuousSessionState(state)
                }
                override fun clearSessionContext() {
                    contextResolver.clear()
                }
                override fun wipeNativeAudioAndSpeechBuffers() {
                    this@VoxCommandService.wipeNativeAudioAndSpeechBuffers()
                }
            }
        )
        prefsUnsubscribe = repository.preferences.observe(notifyImmediately = false) { prefs ->
            if (activeServiceInstance && VoxRuntimeState.isServiceRunning.value) {
                wakeWordController.syncPreferences(prefs)
                if (audioCaptureController.isCapturing() || audioCaptureController.isPaused()) {
                    audioCaptureController.updateParameters(
                        noiseReductionEnabled = true,
                        noiseReductionStrength = 0.65f,
                        vadSensitivity = prefs.sensitivity
                    )
                }
                getSystemService(NotificationManager::class.java)?.notify(
                    NOTIFICATION_ID,
                    buildNotification()
                )
            }
        }
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_RELOAD_STT_MODEL) {
            ioExecutor.execute {
                try {
                    (speechRecognizer as? VoxBuiltInSpeechRecognizer)?.ensureReady()
                } catch (t: Throwable) {
                    Log.w(TAG, "Failed refreshing built-in speech engine in service", t)
                }
            }
            return if (VoxRuntimeState.isServiceRunning.value) START_STICKY else START_NOT_STICKY
        }
        return lifecycleCoordinator.onStartCommand(intent?.action, startId)
    }

    private fun wipeNativeAudioAndSpeechBuffers() {
        try {
            VoxNativeBridge.resetAudio()
        } catch (_: Throwable) {
        }
        try {
            VoxNativeBridge.resetWakeWord()
        } catch (_: Throwable) {
        }
        try {
            speechRecognizer.reset()
        } catch (_: Throwable) {
        }
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        lifecycleCoordinator.onTaskRemovedCleanup()
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        VoxAccessibilityBridge.setForegroundAppListener(null)
        contextResolver.clear()
        prefsUnsubscribe?.invoke()
        prefsUnsubscribe = null
        try {
            audioCaptureController.setFatalCaptureErrorListener(null)
            audioCaptureController.stop()
        } catch (t: Throwable) {
            Log.w(TAG, "Error stopping audio capture in onDestroy", t)
        }
        try {
            wakeWordController.shutdown()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down wake-word controller in onDestroy", t)
        }
        try {
            speechSessionOrchestrator.shutdown()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down speech session orchestrator in onDestroy", t)
        }
        try {
            sessionCoordinator.cancelAll()
        } catch (t: Throwable) {
            Log.w(TAG, "Error cancelling sessions in onDestroy", t)
        }
        try {
            VoxNativeBridge.shutdownAudio()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down native audio processor in onDestroy", t)
        }
        try {
            speechRecognizer.shutdown()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down speech recognizer in onDestroy", t)
        }
        try {
            ttsManager.shutdown()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down TTS manager in onDestroy", t)
        }
        try {
            speechTimeoutScheduler.shutdownNow()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down speech timeout scheduler in onDestroy", t)
        }
        try {
            wakeDispatchExecutor.shutdownNow()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down wake dispatch executor in onDestroy", t)
        }
        try {
            ioExecutor.shutdownNow()
        } catch (t: Throwable) {
            Log.w(TAG, "Error shutting down IO executor in onDestroy", t)
        }
        activeServiceInstance = false
        VoxRuntimeState.setWakeWordPaused(false)
        VoxRuntimeState.setCommandListening(false)
        VoxRuntimeState.setServiceRunning(false)
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun hasMicPermission(): Boolean {
        return checkSelfPermission(
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun promoteToForeground(): Boolean {
        if (!hasMicPermission()) {
            VoxRuntimeState.setStatusBanner("Microphone permission required for background listening.")
            return false
        }

        val notification = buildNotification()
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        } catch (sec: SecurityException) {
            Log.w(TAG, "Foreground microphone start blocked by SecurityException", sec)
            VoxRuntimeState.setStatusBanner("Background microphone start was blocked by the system.")
            false
        } catch (ex: Exception) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                Api31ForegroundExceptionHelper.isStartNotAllowed(ex)
            ) {
                Log.w(TAG, "Android 12+ foreground service start not allowed from background", ex)
                VoxRuntimeState.setStatusBanner("Android restricted starting background microphone automatically.")
            } else {
                Log.w(TAG, "Failed to promote VoxCommandService to foreground", ex)
                VoxRuntimeState.setStatusBanner("Unable to start foreground voice notification.")
            }
            false
        }
    }

    private fun startAudioLevelMonitoring(): Boolean {
        val prefs = repository.preferences.value
        wakeWordController.syncPreferences(prefs)
        if (!hasMicPermission()) {
            VoxRuntimeState.setStatusBanner("Microphone permission required for background listening.")
            return false
        }
        if (wakeWordController.snapshot().calibrationStatus !=
            VoxNativeBridge.WakeCalibrationStatus.VALIDATED
        ) {
            VoxRuntimeState.setStatusBanner(
                "Wake engine is not calibrated yet — background microphone remains off."
            )
            return false
        }
        return audioCaptureController.start(
            noiseReductionEnabled = true,
            noiseReductionStrength = 0.65f,
            vadSensitivity = prefs.sensitivity
        )
    }

    /**
     * Explicit user-initiated one-shot Speak Command capture path.
     *
     * Distinct from [startAudioLevelMonitoring]: does not enable Always Listening
     * or wake-word monitoring, reuses any active capture session to prevent
     * duplicate AudioRecord instances, and still strictly enforces RECORD_AUDIO.
     */
    private fun startOneShotCommandCapture(): Boolean {
        val prefs = repository.preferences.value
        if (!hasMicPermission()) {
            VoxRuntimeState.setStatusBanner("Microphone permission required for voice commands.")
            return false
        }
        if (audioCaptureController.isCapturing()) {
            return true
        }
        return audioCaptureController.start(
            noiseReductionEnabled = true,
            noiseReductionStrength = 0.65f,
            vadSensitivity = prefs.sensitivity
        )
    }

    internal fun handleRecognizedPhrase(
        spoken: String,
        verificationPcm16: ShortArray? = null,
        sampleRateHz: Int = 16000,
        additionalConfirmationGranted: Boolean = false
    ): CommandExecutionResult {
        val prefs = repository.preferences.value
        val languageMode = VoxLanguageMode.fromLocaleTag(prefs.offlineLanguage.localeTag)

        // Stopping the microphone ("Off Vox" / equivalent) always succeeds immediately
        // without blocking on missing speaker-verification models.
        if (VoxLanguageNormalizer.isSessionStopPhrase(spoken)) {
            VoxAuthorizationGateRegistry.get(this).clearPendingConfirmations()
            VoxRuntimeState.setPendingConfirmation(null)
            lifecycleCoordinator.requestStopContinuousSessionFromUtterance()
            contextResolver.clear()
            val stopResult = CommandExecutionResult(
                title = "Session Stopped",
                subtitle = "Continuous voice session ended by voice command.",
                spokenReply = "Vox session stopped",
                succeeded = true
            )
            VoxRuntimeState.showOverlay(
                PillOverlayState(
                    title = stopResult.title,
                    subtitle = stopResult.subtitle,
                    distanceNote = "Session ended",
                    succeeded = true
                )
            )
            if (prefs.voiceReplyEnabled) {
                ttsManager.speak(
                    text = stopResult.spokenReply,
                    volume = prefs.replyVolume,
                    speechRate = prefs.speechRate,
                    localeTag = prefs.offlineLanguage.localeTag
                )
            }
            ioExecutor.execute {
                repository.logCommand(
                    spokenPhrase = spoken,
                    actionTitle = stopResult.title,
                    resultDetail = stopResult.subtitle,
                    distanceNote = "Session ended",
                    succeeded = true
                )
            }
            return stopResult
        }

        if (lifecycleCoordinator.isContinuousSessionActive()) {
            VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.PROCESSING_COMMAND)
        }

        val cleaned = VoxLanguageNormalizer.stripWakePrefix(
            VoxLanguageNormalizer.normalizeForMatching(spoken)
        )
        val commandText = if (cleaned.isNotBlank()) {
            // Preserve original casing for payload actions (e.g. "Hey Vox, type Hello World").
            VoxLanguageNormalizer.stripWakePrefixPreservingCase(
                raw = spoken,
                extraPrefixes = prefs.wakePhrase.triggerTokens
            ).ifBlank { spoken }
        } else {
            spoken
        }

        // Recognized text alone NEVER authorizes execution: verificationPcm16 must come from
        // actual AudioRecord PCM16 capture and pass the OL speaker-verification & anti-spoofing gate.
        val gate = VoxAuthorizationGateRegistry.get(this)
        val activePending = gate.latestPendingChallenge()
        if (activePending != null && VoxLanguageNormalizer.isCancellationPhrase(spoken)) {
            gate.cancelPendingConfirmation(activePending.nonce)
            VoxRuntimeState.setPendingConfirmation(null)
            if (lifecycleCoordinator.isContinuousSessionActive()) {
                VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.CONTINUOUS_ACTIVE)
            }
            val cancelResult = CommandExecutionResult(
                title = "Action Cancelled",
                subtitle = "Pending action '${activePending.rawPhrase}' was cancelled.",
                spokenReply = "Cancelled",
                succeeded = false
            )
            VoxRuntimeState.showOverlay(
                PillOverlayState(
                    title = cancelResult.title,
                    subtitle = cancelResult.subtitle,
                    distanceNote = "Cancelled",
                    succeeded = false
                )
            )
            if (prefs.voiceReplyEnabled) {
                ttsManager.speak(
                    text = cancelResult.spokenReply,
                    volume = prefs.replyVolume,
                    speechRate = prefs.speechRate,
                    localeTag = prefs.offlineLanguage.localeTag
                )
            }
            ioExecutor.execute {
                repository.logCommand(
                    spokenPhrase = spoken,
                    actionTitle = cancelResult.title,
                    resultDetail = cancelResult.subtitle,
                    distanceNote = "Cancelled",
                    succeeded = false
                )
            }
            return cancelResult
        }

        if (activePending != null && VoxLanguageNormalizer.isConfirmationPhrase(spoken)) {
            // Security invariant: sensitive actions always require physical on-device confirmation,
            // never voice-only confirmation, while preserving the active confirmation card.
            VoxRuntimeState.setPendingConfirmation(
                PendingConfirmationUi(
                    nonce = activePending.nonce,
                    spokenPhrase = activePending.rawPhrase,
                    reason = activePending.reason
                )
            )
            if (lifecycleCoordinator.isContinuousSessionActive()) {
                VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.AWAITING_CONFIRMATION)
            }
            val confirmPrompt = CommandExecutionResult(
                title = "Confirmation Required",
                subtitle = "Tap Confirm on your device to execute '${activePending.rawPhrase}', or say Cancel.",
                spokenReply = "Please tap confirm on your device, or say cancel",
                succeeded = false
            )
            VoxRuntimeState.showOverlay(
                PillOverlayState(
                    title = confirmPrompt.title,
                    subtitle = confirmPrompt.subtitle,
                    distanceNote = "Confirmation needed",
                    succeeded = false
                )
            )
            if (prefs.voiceReplyEnabled) {
                ttsManager.speak(
                    text = confirmPrompt.spokenReply,
                    volume = prefs.replyVolume,
                    speechRate = prefs.speechRate,
                    localeTag = prefs.offlineLanguage.localeTag
                )
            }
            return confirmPrompt
        }

        val result = gate.authorizeAndExecute(
            context = this,
            rawPhrase = commandText,
            pcm16 = verificationPcm16,
            sampleRateHz = sampleRateHz,
            additionalConfirmationGranted = additionalConfirmationGranted,
            contextSnapshot = contextResolver.snapshot()
        ) { ctx, phrase, token ->
            CommandExecutor.executeWithToken(
                context = ctx,
                rawPhrase = phrase,
                token = token,
                contextResolver = contextResolver,
                languageMode = languageMode
            )
        }
        val distanceNote = when {
            result.succeeded -> {
                VoxRuntimeState.setPendingConfirmation(null)
                if (lifecycleCoordinator.isContinuousSessionActive()) {
                    VoxRuntimeState.incrementSessionCommandCount()
                }
                SystemStatusHelper.estimateDistanceNote(peakSessionLevel.coerceAtLeast(0.25f))
            }
            result.title == "Confirmation Required" -> {
                val staged = gate.latestPendingChallenge()
                VoxRuntimeState.setPendingConfirmation(
                    staged?.let {
                        PendingConfirmationUi(
                            nonce = it.nonce,
                            spokenPhrase = it.rawPhrase,
                            reason = it.reason
                        )
                    }
                )
                if (lifecycleCoordinator.isContinuousSessionActive()) {
                    VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.AWAITING_CONFIRMATION)
                }
                "Confirmation needed"
            }
            else -> {
                val stillPending = gate.latestPendingChallenge()
                VoxRuntimeState.setPendingConfirmation(
                    stillPending?.let {
                        PendingConfirmationUi(
                            nonce = it.nonce,
                            spokenPhrase = it.rawPhrase,
                            reason = it.reason
                        )
                    }
                )
                "Auth blocked"
            }
        }

        VoxRuntimeState.showOverlay(
            PillOverlayState(
                title = result.title,
                subtitle = result.subtitle,
                distanceNote = distanceNote,
                succeeded = result.succeeded
            )
        )

        if (prefs.voiceReplyEnabled) {
            ttsManager.speak(
                text = result.spokenReply,
                volume = prefs.replyVolume,
                speechRate = prefs.speechRate,
                localeTag = prefs.offlineLanguage.localeTag
            )
        }

        ioExecutor.execute {
            repository.logCommand(
                spokenPhrase = commandText,
                actionTitle = result.title,
                resultDetail = result.subtitle,
                distanceNote = distanceNote,
                succeeded = result.succeeded
            )
        }
        return result
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.notification_channel_name),
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = getString(R.string.notification_channel_description)
                setShowBadge(false)
            }
            getSystemService(NotificationManager::class.java)?.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(): Notification {
        val openAppIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentPendingIntent = PendingIntent.getActivity(
            this,
            0,
            openAppIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val snapshot = wakeWordController.snapshot()
        val isPaused = snapshot.paused
        val contentText = when {
            lifecycleCoordinator.isContinuousSessionActive() ->
                getString(R.string.notification_text_continuous)
            isPaused -> getString(R.string.notification_text_paused)
            snapshot.calibrationStatus != VoxNativeBridge.WakeCalibrationStatus.VALIDATED ->
                getString(R.string.notification_text_not_calibrated)
            else -> getString(R.string.notification_text_listening)
        }

        val toggleActionIntent = Intent(this, VoxCommandService::class.java).apply {
            action = if (isPaused) ACTION_RESUME_WAKE else ACTION_PAUSE_WAKE
        }
        val togglePendingIntent = PendingIntent.getService(
            this,
            2,
            toggleActionIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val toggleLabel = getString(
            if (isPaused) R.string.notification_action_resume else R.string.notification_action_pause
        )

        val stopIntent = Intent(this, VoxCommandService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPendingIntent = PendingIntent.getService(
            this,
            1,
            stopIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this).setPriority(Notification.PRIORITY_LOW)
        }

        return builder
            .setSmallIcon(R.drawable.ic_stat_vox)
            .setContentTitle(getString(R.string.notification_title))
            .setContentText(contentText)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(contentPendingIntent)
            .addAction(
                Notification.Action.Builder(
                    null,
                    toggleLabel,
                    togglePendingIntent
                ).build()
            )
            .addAction(
                Notification.Action.Builder(
                    null,
                    getString(R.string.notification_action_stop),
                    stopPendingIntent
                ).build()
            )
            .build()
    }

    companion object {
        private const val TAG = "VoxCommandService"
        private const val CHANNEL_ID = "vox_offline_service_channel"
        private const val NOTIFICATION_ID = 4107

        @Volatile
        private var activeServiceInstance: Boolean = false

        const val ACTION_START = "com.vox.assistant.ol.action.VOX_START"
        const val ACTION_STOP = "com.vox.assistant.ol.action.VOX_STOP"
        const val ACTION_PAUSE_WAKE = "com.vox.assistant.ol.action.VOX_PAUSE_WAKE"
        const val ACTION_RESUME_WAKE = "com.vox.assistant.ol.action.VOX_RESUME_WAKE"
        const val ACTION_LISTEN_ONCE = "com.vox.assistant.ol.action.VOX_LISTEN_ONCE"
        const val ACTION_START_CONTINUOUS = "com.vox.assistant.ol.action.VOX_START_CONTINUOUS"
        const val ACTION_STOP_CONTINUOUS = "com.vox.assistant.ol.action.VOX_STOP_CONTINUOUS"
        const val ACTION_RELOAD_STT_MODEL = "com.vox.assistant.ol.action.VOX_RELOAD_STT_MODEL"

        fun reloadSttModel(context: Context): Boolean {
            if (!activeServiceInstance) return false
            val appContext = context.applicationContext ?: context
            val intent = Intent(appContext, VoxCommandService::class.java).apply {
                action = ACTION_RELOAD_STT_MODEL
            }
            return try {
                appContext.startService(intent)
                true
            } catch (ex: Exception) {
                Log.w(TAG, "Failed to request STT model reload on active service", ex)
                false
            }
        }

        fun startService(context: Context): Boolean {
            return VoxForegroundServiceStartDispatcher.dispatchStartAlwaysListening(
                createStartAdapter(context)
            )
        }

        fun stopService(context: Context) {
            val appContext = context.applicationContext ?: context
            VoxSettingsStore.getInstance(appContext).updateAlwaysListening(false)
            try {
                context.stopService(Intent(context, VoxCommandService::class.java))
            } catch (ex: Exception) {
                Log.w(TAG, "Failed to stop VoxCommandService via context.stopService", ex)
            }
        }

        fun pauseWakeWord(context: Context): Boolean {
            return VoxForegroundServiceStartDispatcher.dispatchPauseWakeWord(
                createStartAdapter(context)
            )
        }

        fun resumeWakeWord(context: Context): Boolean {
            return VoxForegroundServiceStartDispatcher.dispatchResumeWakeWord(
                createStartAdapter(context)
            )
        }

        fun triggerListenOnce(context: Context): Boolean {
            return VoxForegroundServiceStartDispatcher.dispatchTriggerListenOnce(
                createStartAdapter(context)
            )
        }

        fun startContinuousSession(context: Context): Boolean {
            val appContext = context.applicationContext ?: context
            if (appContext.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                VoxRuntimeState.setStatusBanner("Microphone permission required for continuous voice commands.")
                return false
            }
            val intent = Intent(appContext, VoxCommandService::class.java).apply {
                action = ACTION_START_CONTINUOUS
            }
            return try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    appContext.startForegroundService(intent)
                } else {
                    appContext.startService(intent)
                }
                true
            } catch (ex: Exception) {
                Log.w(TAG, "Failed to start continuous command session", ex)
                VoxRuntimeState.setStatusBanner("Unable to start continuous voice session.")
                false
            }
        }

        fun stopContinuousSession(context: Context): Boolean {
            if (!activeServiceInstance) {
                VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.IDLE)
                return true
            }
            val appContext = context.applicationContext ?: context
            val intent = Intent(appContext, VoxCommandService::class.java).apply {
                action = ACTION_STOP_CONTINUOUS
            }
            return try {
                appContext.startService(intent)
                true
            } catch (ex: Exception) {
                Log.w(TAG, "Failed to stop continuous command session", ex)
                false
            }
        }

        private fun createStartAdapter(context: Context): VoxServiceStartAdapter {
            val appContext = context.applicationContext ?: context
            return object : VoxServiceStartAdapter {
                override fun hasMicPermission(): Boolean {
                    return appContext.checkSelfPermission(
                        Manifest.permission.RECORD_AUDIO
                    ) == PackageManager.PERMISSION_GRANTED
                }

                override fun isServiceRunning(): Boolean = VoxRuntimeState.isServiceRunning.value
                override fun isServiceInstanceActive(): Boolean = activeServiceInstance
                override fun isCommandListening(): Boolean = VoxRuntimeState.isCommandListening.value
                override fun isWakeWordPaused(): Boolean = VoxRuntimeState.isWakeWordPaused.value
                override fun isAlwaysListeningEnabled(): Boolean =
                    VoxSettingsStore.getInstance(appContext).preferences.value.alwaysListening

                override fun setAlwaysListeningEnabled(enabled: Boolean) {
                    VoxSettingsStore.getInstance(appContext).updateAlwaysListening(enabled)
                }

                override fun setServiceRunning(running: Boolean) {
                    VoxRuntimeState.setServiceRunning(running)
                }

                override fun setCommandListening(listening: Boolean) {
                    VoxRuntimeState.setCommandListening(listening)
                }

                override fun setWakeWordPaused(paused: Boolean) {
                    VoxRuntimeState.setWakeWordPaused(paused)
                }

                override fun setStatusBanner(message: String?) {
                    VoxRuntimeState.setStatusBanner(message)
                }

                override fun startForegroundServiceCompat(action: String) {
                    val intent = Intent(appContext, VoxCommandService::class.java).apply {
                        this.action = action
                    }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        appContext.startForegroundService(intent)
                    } else {
                        appContext.startService(intent)
                    }
                }

                override fun startServiceCompat(action: String) {
                    val intent = Intent(appContext, VoxCommandService::class.java).apply {
                        this.action = action
                    }
                    appContext.startService(intent)
                }

                override fun logWarning(message: String, error: Throwable?) {
                    if (error != null) {
                        Log.w(TAG, message, error)
                    } else {
                        Log.w(TAG, message)
                    }
                }
            }
        }
    }
}
