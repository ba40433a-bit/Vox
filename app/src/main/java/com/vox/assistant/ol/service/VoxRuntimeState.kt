package com.vox.assistant.ol.service

import com.vox.assistant.ol.data.MutableVoxState
import com.vox.assistant.ol.data.VoxState

data class PillOverlayState(
    val id: Long = System.currentTimeMillis(),
    val title: String,
    val subtitle: String,
    val distanceNote: String,
    val succeeded: Boolean = true
)

enum class ContinuousSessionState(val displayLabel: String) {
    IDLE("Idle"),
    LISTENING_FOR_WAKE("Listening for Wake"),
    CONTINUOUS_ACTIVE("Continuous Session Active"),
    PROCESSING_COMMAND("Processing Command"),
    AWAITING_CONFIRMATION("Awaiting Confirmation"),
    STOPPING("Stopping Session"),
    ERROR_STOPPED("Stopped on Error")
}

data class PendingConfirmationUi(
    val nonce: String,
    val spokenPhrase: String,
    val reason: String
)

object VoxRuntimeState {
    private val _isServiceRunning = MutableVoxState(false)
    val isServiceRunning: VoxState<Boolean> = _isServiceRunning.asVoxState()

    private val _isCommandListening = MutableVoxState(false)
    val isCommandListening: VoxState<Boolean> = _isCommandListening.asVoxState()

    private val _continuousSessionState = MutableVoxState(ContinuousSessionState.IDLE)
    val continuousSessionState: VoxState<ContinuousSessionState> = _continuousSessionState.asVoxState()

    private val _activeSessionCommandCount = MutableVoxState(0)
    val activeSessionCommandCount: VoxState<Int> = _activeSessionCommandCount.asVoxState()

    private val _activeForegroundApp = MutableVoxState<String?>(null)
    val activeForegroundApp: VoxState<String?> = _activeForegroundApp.asVoxState()

    private val _audioLevel = MutableVoxState(0f)
    val audioLevel: VoxState<Float> = _audioLevel.asVoxState()

    private val _estimatedDistanceNote = MutableVoxState("Near-field mic")
    val estimatedDistanceNote: VoxState<String> = _estimatedDistanceNote.asVoxState()

    private val _activeOverlay = MutableVoxState<PillOverlayState?>(null)
    val activeOverlay: VoxState<PillOverlayState?> = _activeOverlay.asVoxState()

    private val _statusBanner = MutableVoxState<String?>(null)
    val statusBanner: VoxState<String?> = _statusBanner.asVoxState()

    private val _pendingConfirmation = MutableVoxState<PendingConfirmationUi?>(null)
    val pendingConfirmation: VoxState<PendingConfirmationUi?> = _pendingConfirmation.asVoxState()

    private val _isTorchOn = MutableVoxState(false)
    val isTorchOn: VoxState<Boolean> = _isTorchOn.asVoxState()

    private val _isWakeWordPaused = MutableVoxState(false)
    val isWakeWordPaused: VoxState<Boolean> = _isWakeWordPaused.asVoxState()

    private val _wakeCalibrationStatus = MutableVoxState("NOT_CALIBRATED")
    val wakeCalibrationStatus: VoxState<String> = _wakeCalibrationStatus.asVoxState()

    fun setServiceRunning(running: Boolean) {
        _isServiceRunning.value = running
        if (!running) {
            _audioLevel.value = 0f
            _isCommandListening.value = false
            _isWakeWordPaused.value = false
            _pendingConfirmation.value = null
            if (_continuousSessionState.value != ContinuousSessionState.ERROR_STOPPED) {
                _continuousSessionState.value = ContinuousSessionState.IDLE
            }
            _activeSessionCommandCount.value = 0
        }
    }

    fun setCommandListening(listening: Boolean) {
        _isCommandListening.value = listening
    }

    fun setContinuousSessionState(state: ContinuousSessionState) {
        _continuousSessionState.value = state
        if (state == ContinuousSessionState.IDLE ||
            state == ContinuousSessionState.STOPPING ||
            state == ContinuousSessionState.ERROR_STOPPED
        ) {
            _activeSessionCommandCount.value = 0
            _pendingConfirmation.value = null
        }
    }

    fun incrementSessionCommandCount() {
        _activeSessionCommandCount.value = _activeSessionCommandCount.value + 1
    }

    fun setActiveForegroundApp(packageName: String?) {
        _activeForegroundApp.value = packageName
    }

    fun setWakeWordPaused(paused: Boolean) {
        _isWakeWordPaused.value = paused
    }

    fun setWakeCalibrationStatus(status: String) {
        _wakeCalibrationStatus.value = status
    }

    fun setAudioLevel(level: Float) {
        _audioLevel.value = level.coerceIn(0f, 1f)
    }

    fun setDistanceNote(note: String) {
        _estimatedDistanceNote.value = note
    }

    fun showOverlay(overlay: PillOverlayState) {
        _activeOverlay.value = overlay
    }

    fun dismissOverlay() {
        _activeOverlay.value = null
    }

    fun setStatusBanner(message: String?) {
        _statusBanner.value = message
    }

    fun setPendingConfirmation(pending: PendingConfirmationUi?) {
        _pendingConfirmation.value = pending
    }

    fun setTorchOn(on: Boolean) {
        _isTorchOn.value = on
    }
}
