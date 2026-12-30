package com.vox.assistant.ol.service

import com.vox.assistant.ol.VoxNativeBridge
import com.vox.assistant.ol.VoxNativeBridge.AudioFrameOutcome
import com.vox.assistant.ol.VoxNativeBridge.VoxNativeWakeWordApi
import com.vox.assistant.ol.VoxNativeBridge.WakeCalibrationStatus
import com.vox.assistant.ol.VoxNativeBridge.WakeErrorCode
import com.vox.assistant.ol.VoxNativeBridge.WakeWordTriggerEvent
import com.vox.assistant.ol.data.VoxPreferences
import com.vox.assistant.ol.data.WakePhraseOption
import java.util.concurrent.Executor

data class WakeWordAcceptedEvent(
    val sequence: Long,
    val phrase: WakePhraseOption,
    val confidence: Float
)

data class WakeWordControllerSnapshot(
    val initialized: Boolean,
    val alwaysListening: Boolean,
    val paused: Boolean,
    val commandCaptureActive: Boolean,
    val ttsSuppressing: Boolean,
    val calibrationStatus: WakeCalibrationStatus
)

/**
 * Thread-safe, JVM-testable coordinator for OL Wake Word lifecycle, async trigger
 * dispatch, duplicate/stale sequence rejection, pause/resume (independent of
 * [VoxPreferences.alwaysListening]), command lockout, and TTS echo suppression.
 *
 * Audio-thread guarantee: [onFrameOutcome] never blocks on downstream speech
 * recognition, UI, or AudioRecord stop/join operations; accepted triggers dispatch
 * asynchronously on [dispatchExecutor].
 *
 * Security guarantee: Wake detection NEVER authorizes or executes commands; it
 * solely signals readiness to begin a command capture session.
 */
internal class VoxWakeWordController(
    private val wakeApi: VoxNativeWakeWordApi = VoxNativeBridge.wakeWordApi,
    private val dispatchExecutor: Executor,
    private val onWakeAccepted: (WakeWordAcceptedEvent) -> Unit,
    private val onSnapshotChanged: ((WakeWordControllerSnapshot) -> Unit)? = null,
    private val allowTestCalibrationForTesting: Boolean = false
) {
    private val lock = Any()

    private var initialized: Boolean = false
    private var alwaysListeningEnabled: Boolean = false
    private var paused: Boolean = false
    private var commandCaptureActive: Boolean = false
    private var ttsSuppressing: Boolean = false
    private var activePhrase: WakePhraseOption = WakePhraseOption.HEY_VOX
    private var sensitivity: Float = 0.85f
    private var calibrationStatus: WakeCalibrationStatus = WakeCalibrationStatus.NOT_CALIBRATED

    private var lastQueuedSequence: Long = 0L
    private var lastDispatchedSequence: Long = 0L

    fun syncPreferences(preferences: VoxPreferences): WakeErrorCode {
        val snapshot: WakeWordControllerSnapshot
        val err: WakeErrorCode
        synchronized(lock) {
            alwaysListeningEnabled = preferences.alwaysListening
            activePhrase = preferences.wakePhrase
            sensitivity = preferences.sensitivity.coerceIn(0.2f, 1.0f)

            if (!initialized && alwaysListeningEnabled) {
                val initErr = wakeApi.initializeWakeWord()
                if (initErr == WakeErrorCode.NONE || initErr == WakeErrorCode.ALREADY_INITIALIZED) {
                    initialized = true
                } else {
                    snapshot = snapshotLocked()
                    onSnapshotChanged?.invoke(snapshot)
                    return initErr
                }
            }

            calibrationStatus = if (initialized) {
                wakeApi.getWakeCalibrationStatus()
            } else {
                WakeCalibrationStatus.NOT_CALIBRATED
            }

            err = if (initialized) {
                val nativeEnabled = shouldNativeEngineBeEnabledLocked()
                wakeApi.configureWakeWord(
                    enabled = nativeEnabled,
                    phraseOrdinal = canonicalPhraseOrdinal(activePhrase),
                    sensitivity = sensitivity
                )
            } else {
                WakeErrorCode.NONE
            }
            snapshot = snapshotLocked()
        }
        onSnapshotChanged?.invoke(snapshot)
        return err
    }

    fun pause(): WakeErrorCode {
        val snapshot: WakeWordControllerSnapshot
        val err: WakeErrorCode
        synchronized(lock) {
            paused = true
            err = if (initialized) {
                wakeApi.setWakeWordPaused(true)
            } else {
                WakeErrorCode.NONE
            }
            snapshot = snapshotLocked()
        }
        onSnapshotChanged?.invoke(snapshot)
        return err
    }

    fun resume(): WakeErrorCode {
        val snapshot: WakeWordControllerSnapshot
        val err: WakeErrorCode
        synchronized(lock) {
            paused = false
            err = if (initialized) {
                val pauseErr = wakeApi.setWakeWordPaused(false)
                if (pauseErr == WakeErrorCode.NONE) {
                    wakeApi.configureWakeWord(
                        enabled = shouldNativeEngineBeEnabledLocked(),
                        phraseOrdinal = canonicalPhraseOrdinal(activePhrase),
                        sensitivity = sensitivity
                    )
                } else {
                    pauseErr
                }
            } else {
                WakeErrorCode.NONE
            }
            snapshot = snapshotLocked()
        }
        onSnapshotChanged?.invoke(snapshot)
        return err
    }

    fun setCommandCaptureActive(active: Boolean) {
        val snapshot: WakeWordControllerSnapshot
        synchronized(lock) {
            if (commandCaptureActive == active) return
            commandCaptureActive = active
            if (initialized) {
                wakeApi.configureWakeWord(
                    enabled = shouldNativeEngineBeEnabledLocked(),
                    phraseOrdinal = canonicalPhraseOrdinal(activePhrase),
                    sensitivity = sensitivity
                )
                if (!active) {
                    wakeApi.resetWakeWord()
                }
            }
            snapshot = snapshotLocked()
        }
        onSnapshotChanged?.invoke(snapshot)
    }

    fun setTtsSuppressing(suppressing: Boolean) {
        val snapshot: WakeWordControllerSnapshot
        synchronized(lock) {
            if (ttsSuppressing == suppressing) return
            ttsSuppressing = suppressing
            if (initialized) {
                wakeApi.configureWakeWord(
                    enabled = shouldNativeEngineBeEnabledLocked(),
                    phraseOrdinal = canonicalPhraseOrdinal(activePhrase),
                    sensitivity = sensitivity
                )
                if (!suppressing) {
                    wakeApi.resetWakeWord()
                }
            }
            snapshot = snapshotLocked()
        }
        onSnapshotChanged?.invoke(snapshot)
    }

    fun shutdown(): WakeErrorCode {
        val snapshot: WakeWordControllerSnapshot
        val err: WakeErrorCode
        synchronized(lock) {
            paused = false
            commandCaptureActive = false
            ttsSuppressing = false
            alwaysListeningEnabled = false
            lastQueuedSequence = 0L
            lastDispatchedSequence = 0L
            err = if (initialized) {
                initialized = false
                wakeApi.shutdownWakeWord()
            } else {
                WakeErrorCode.NONE
            }
            calibrationStatus = WakeCalibrationStatus.NOT_CALIBRATED
            snapshot = snapshotLocked()
        }
        onSnapshotChanged?.invoke(snapshot)
        return err
    }

    fun snapshot(): WakeWordControllerSnapshot = synchronized(lock) { snapshotLocked() }

    /**
     * Non-blocking audio-worker entry point. Rejects uncalibrated/suppressed/stale
     * triggers immediately and dispatches valid triggers asynchronously on [dispatchExecutor].
     */
    fun onFrameOutcome(outcome: AudioFrameOutcome) {
        if (!outcome.wakeTriggered) return
        val event = outcome.wakeTriggerEvent ?: return

        val queued = synchronized(lock) {
            if (!isEventEligibleLocked(event) || event.sequence <= lastQueuedSequence) {
                return@synchronized false
            }
            lastQueuedSequence = event.sequence
            true
        }
        if (!queued) return

        dispatchExecutor.execute {
            val accepted: WakeWordAcceptedEvent? = synchronized(lock) {
                if (!isEventEligibleLocked(event) || event.sequence <= lastDispatchedSequence) {
                    null
                } else {
                    val phrase = phraseFromCanonicalOrdinal(event.phraseOrdinal) ?: return@synchronized null
                    lastDispatchedSequence = event.sequence
                    WakeWordAcceptedEvent(
                        sequence = event.sequence,
                        phrase = phrase,
                        confidence = event.confidence.coerceIn(0f, 1f)
                    )
                }
            }
            if (accepted != null) {
                onWakeAccepted(accepted)
            }
        }
    }

    private fun isEventEligibleLocked(event: WakeWordTriggerEvent): Boolean {
        if (!initialized || !alwaysListeningEnabled || paused || commandCaptureActive || ttsSuppressing) {
            return false
        }
        if (!isCalibrationPermittedLocked()) {
            return false
        }
        if (event.sequence <= 0L) return false
        val phrase = phraseFromCanonicalOrdinal(event.phraseOrdinal) ?: return false
        return phrase == activePhrase
    }

    private fun isCalibrationPermittedLocked(): Boolean {
        return calibrationStatus == WakeCalibrationStatus.VALIDATED ||
            (allowTestCalibrationForTesting && calibrationStatus == WakeCalibrationStatus.TEST_TEMPLATES_ONLY)
    }

    private fun shouldNativeEngineBeEnabledLocked(): Boolean {
        return alwaysListeningEnabled &&
            !paused &&
            !commandCaptureActive &&
            !ttsSuppressing &&
            calibrationStatus == WakeCalibrationStatus.VALIDATED
    }

    private fun snapshotLocked(): WakeWordControllerSnapshot = WakeWordControllerSnapshot(
        initialized = initialized,
        alwaysListening = alwaysListeningEnabled,
        paused = paused,
        commandCaptureActive = commandCaptureActive,
        ttsSuppressing = ttsSuppressing,
        calibrationStatus = calibrationStatus
    )

    companion object {
        fun canonicalPhraseOrdinal(phrase: WakePhraseOption): Int = when (phrase) {
            WakePhraseOption.HEY_VOX -> 0
        }

        fun phraseFromCanonicalOrdinal(ordinal: Int): WakePhraseOption? = when (ordinal) {
            0 -> WakePhraseOption.HEY_VOX
            else -> null
        }
    }
}
