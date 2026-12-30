package com.vox.assistant.ol.ui

import android.app.Application
import android.os.Handler
import android.os.Looper
import com.vox.assistant.ol.VoxApplication
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.data.CommandLogEntity
import com.vox.assistant.ol.data.MutableVoxState
import com.vox.assistant.ol.data.OfflineLanguageOption
import com.vox.assistant.ol.data.VoxPreferences
import com.vox.assistant.ol.data.VoxRepository
import com.vox.assistant.ol.data.VoxState
import com.vox.assistant.ol.data.WakePhraseOption
import com.vox.assistant.ol.service.CommandExecutionResult
import com.vox.assistant.ol.service.CommandExecutor
import com.vox.assistant.ol.service.ContinuousSessionState
import com.vox.assistant.ol.service.DeviceCapabilities
import com.vox.assistant.ol.service.OlSpeechSynthesisResult
import com.vox.assistant.ol.service.PendingConfirmationUi
import com.vox.assistant.ol.service.PillOverlayState
import com.vox.assistant.ol.service.SystemStatusHelper
import com.vox.assistant.ol.service.VoxBuiltInSpeechRecognizer
import com.vox.assistant.ol.service.VoxBundledWhisperProvisioner
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxRuntimeState
import com.vox.assistant.ol.service.VoxTtsManager

enum class VoxScreen { SPLASH, HOME, SETTINGS }

class VoxViewModel(application: Application) {
    private val appContext = application.applicationContext
    private val repository = (application as? VoxApplication)?.repository ?: VoxRepository(appContext)
    private val sttRecognizer = VoxBuiltInSpeechRecognizer(
        appFilesDir = appContext.filesDir,
        openBundledAsset = {
            try {
                appContext.assets.open(VoxBundledWhisperProvisioner.BUNDLED_ASSET_PATH)
            } catch (_: Throwable) {
                null
            }
        }
    )
    private val ttsManager = VoxTtsManager(appContext)
    private val mainHandler: Handler? = try {
        Handler(Looper.getMainLooper())
    } catch (_: Throwable) {
        null
    }

    private var dismissRunnable: Runnable? = null

    val preferences: VoxState<VoxPreferences> = repository.preferences
    val recentLogs: VoxState<List<CommandLogEntity>> = repository.recentLogs

    val isServiceRunning: VoxState<Boolean> = VoxRuntimeState.isServiceRunning
    val isCommandListening: VoxState<Boolean> = VoxRuntimeState.isCommandListening
    val continuousSessionState: VoxState<ContinuousSessionState> = VoxRuntimeState.continuousSessionState
    val activeSessionCommandCount: VoxState<Int> = VoxRuntimeState.activeSessionCommandCount
    val audioLevel: VoxState<Float> = VoxRuntimeState.audioLevel
    val activeOverlay: VoxState<PillOverlayState?> = VoxRuntimeState.activeOverlay
    val statusBanner: VoxState<String?> = VoxRuntimeState.statusBanner
    val pendingConfirmation: VoxState<PendingConfirmationUi?> = VoxRuntimeState.pendingConfirmation
    val isTorchOn: VoxState<Boolean> = VoxRuntimeState.isTorchOn

    private val _capabilities = MutableVoxState(
        SystemStatusHelper.inspect(appContext, speechRecognizer = sttRecognizer)
    )
    val capabilities: VoxState<DeviceCapabilities> = _capabilities.asVoxState()

    private val overlayUnsubscribe: () -> Unit

    init {
        refreshCapabilities()
        overlayUnsubscribe = VoxRuntimeState.activeOverlay.observe(notifyImmediately = false) { overlay ->
            if (overlay != null) {
                scheduleOverlayAutoDismiss(overlay.id)
            }
        }
    }

    fun refreshCapabilities() {
        val current = SystemStatusHelper.inspect(appContext, speechRecognizer = sttRecognizer)
        _capabilities.value = current
        if (!current.hasMicPermission && isServiceRunning.value) {
            VoxCommandService.stopService(appContext)
            repository.settingsStore.updateAlwaysListening(false)
        }
    }

    fun setAlwaysListening(enabled: Boolean) {
        val caps = SystemStatusHelper.inspect(appContext, speechRecognizer = sttRecognizer)
        _capabilities.value = caps
        if (enabled && !caps.hasMicPermission) {
            VoxRuntimeState.setStatusBanner("Grant microphone permission to enable always listening.")
            repository.settingsStore.updateAlwaysListening(false)
            return
        }

        repository.settingsStore.updateAlwaysListening(enabled)
        if (enabled) {
            VoxRuntimeState.setStatusBanner(null)
            VoxCommandService.startService(appContext)
        } else {
            VoxCommandService.stopService(appContext)
        }
    }

    fun updateSensitivity(value: Float) {
        repository.settingsStore.updateSensitivity(value)
    }

    fun updateWakePhrase(option: WakePhraseOption) {
        repository.settingsStore.updateWakePhrase(option)
    }

    fun updateOfflineLanguage(option: OfflineLanguageOption) {
        repository.settingsStore.updateOfflineLanguage(option)
    }

    fun getWakeCalibrationSummary(): com.vox.assistant.ol.wake.WakeCalibrationSummary {
        return com.vox.assistant.ol.wake.VoxWakeCalibrationManager.loadSummary(appContext.filesDir)
    }

    fun getBuiltInSpeechStatus(): VoxBundledWhisperProvisioner.ProvisionResult {
        return VoxBundledWhisperProvisioner.inspectProvisionedModelFast(appContext.filesDir)
    }

    fun getBuiltInSpeechEngineDetail(): String {
        return sttRecognizer.getReadinessDetail()
    }

    fun recordWakeCalibrationSample(
        target: com.vox.assistant.ol.wake.WakeCalibrationTarget,
        condition: com.vox.assistant.ol.wake.WakeRecordingCondition,
        onComplete: (com.vox.assistant.ol.wake.WakeCalibrationCaptureResult) -> Unit
    ) {
        Thread {
            val result = com.vox.assistant.ol.wake.VoxWakeCalibrationManager.recordAndEnrollSample(
                context = appContext,
                target = target,
                condition = condition
            )
            val post = {
                refreshCapabilities()
                onComplete(result)
            }
            mainHandler?.post(post) ?: post()
        }.start()
    }

    fun evaluateWakeCalibration(
        activePhrase: com.vox.assistant.ol.wake.WakeCalibrationTarget =
            com.vox.assistant.ol.wake.WakeCalibrationTarget.HEY_VOX
    ): com.vox.assistant.ol.wake.WakeCalibrationSummary {
        val summary = com.vox.assistant.ol.wake.VoxWakeCalibrationManager.evaluateCalibration(
            appContext.filesDir,
            activePhrase
        )
        refreshCapabilities()
        return summary
    }

    fun installEvaluatedWakeBank(
        activePhrase: com.vox.assistant.ol.wake.WakeCalibrationTarget =
            com.vox.assistant.ol.wake.WakeCalibrationTarget.HEY_VOX
    ): com.vox.assistant.ol.wake.VoxWakeCalibrationManager.NativeBankInstallResult {
        val result = com.vox.assistant.ol.wake.VoxWakeCalibrationManager.installEvaluatedBankIntoNative(
            appContext.filesDir,
            activePhrase
        )
        refreshCapabilities()
        return result
    }

    fun resetWakeCalibration(): com.vox.assistant.ol.wake.WakeCalibrationSummary {
        val summary = com.vox.assistant.ol.wake.VoxWakeCalibrationManager.invalidateAndReset(appContext.filesDir)
        refreshCapabilities()
        return summary
    }

    fun updateVoiceReplyEnabled(enabled: Boolean) {
        repository.settingsStore.updateVoiceReplyEnabled(enabled)
    }

    fun updateReplyVolume(volume: Float) {
        repository.settingsStore.updateReplyVolume(volume)
    }

    fun updateSpeechRate(rate: Float) {
        repository.settingsStore.updateSpeechRate(rate)
    }

    fun triggerVoiceCommand() {
        val caps = SystemStatusHelper.inspect(appContext, speechRecognizer = sttRecognizer)
        _capabilities.value = caps
        if (!caps.hasMicPermission) {
            VoxRuntimeState.setStatusBanner("Microphone permission is needed for voice commands.")
            return
        }
        VoxRuntimeState.setStatusBanner(null)
        VoxCommandService.triggerListenOnce(appContext)
    }

    fun startContinuousSession() {
        val caps = SystemStatusHelper.inspect(appContext, speechRecognizer = sttRecognizer)
        _capabilities.value = caps
        if (!caps.hasMicPermission) {
            VoxRuntimeState.setStatusBanner("Microphone permission is needed for continuous voice commands.")
            return
        }
        VoxRuntimeState.setStatusBanner(null)
        VoxCommandService.startContinuousSession(appContext)
    }

    fun stopContinuousSession() {
        VoxAuthorizationGateRegistry.get(appContext).clearPendingConfirmations()
        VoxRuntimeState.setPendingConfirmation(null)
        VoxCommandService.stopContinuousSession(appContext)
    }

    fun executeQuickCommand(phrase: String) {
        executeQuickCommand(
            phrase = phrase,
            verificationPcm16 = null,
            sampleRateHz = 16000,
            additionalConfirmationGranted = false
        )
    }

    fun executeQuickCommand(
        phrase: String,
        verificationPcm16: ShortArray?,
        sampleRateHz: Int = 16000,
        additionalConfirmationGranted: Boolean = false
    ) {
        val gate = VoxAuthorizationGateRegistry.get(appContext)
        val result: CommandExecutionResult = gate.authorizeAndExecute(
            context = appContext,
            rawPhrase = phrase,
            pcm16 = verificationPcm16,
            sampleRateHz = sampleRateHz,
            additionalConfirmationGranted = additionalConfirmationGranted,
            executor = CommandExecutor::executeWithToken
        )
        if (result.title == "Confirmation Required") {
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
        } else {
            VoxRuntimeState.setPendingConfirmation(null)
        }
        presentCommandOutcome(phrase, result)
    }

    fun confirmPendingAction() {
        val pending = VoxRuntimeState.pendingConfirmation.value ?: return
        VoxRuntimeState.setPendingConfirmation(null)
        val gate = VoxAuthorizationGateRegistry.get(appContext)
        val result = gate.confirmPendingAndExecute(
            context = appContext,
            nonce = pending.nonce,
            expectedPhrase = pending.spokenPhrase,
            executor = CommandExecutor::executeWithToken
        )
        if (VoxRuntimeState.continuousSessionState.value == ContinuousSessionState.AWAITING_CONFIRMATION) {
            VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.CONTINUOUS_ACTIVE)
        }
        presentCommandOutcome(pending.spokenPhrase, result)
    }

    fun cancelPendingAction() {
        val pending = VoxRuntimeState.pendingConfirmation.value
        VoxRuntimeState.setPendingConfirmation(null)
        VoxAuthorizationGateRegistry.get(appContext).cancelPendingConfirmation(pending?.nonce)
        if (VoxRuntimeState.continuousSessionState.value == ContinuousSessionState.AWAITING_CONFIRMATION) {
            VoxRuntimeState.setContinuousSessionState(ContinuousSessionState.CONTINUOUS_ACTIVE)
        }
        VoxRuntimeState.showOverlay(
            PillOverlayState(
                title = "Action Cancelled",
                subtitle = "Pending confirmation was cancelled.",
                distanceNote = "Cancelled",
                succeeded = false
            )
        )
    }

    private fun presentCommandOutcome(phrase: String, result: CommandExecutionResult) {
        val distanceNote = when {
            result.succeeded -> "Verified owner"
            result.title == "Confirmation Required" -> "Confirmation needed"
            else -> "Auth blocked"
        }

        VoxRuntimeState.setStatusBanner(null)
        VoxRuntimeState.showOverlay(
            PillOverlayState(
                title = result.title,
                subtitle = result.subtitle,
                distanceNote = distanceNote,
                succeeded = result.succeeded
            )
        )

        val prefs = preferences.value
        if (prefs.voiceReplyEnabled) {
            ttsManager.speak(
                text = result.spokenReply,
                volume = prefs.replyVolume,
                speechRate = prefs.speechRate,
                localeTag = prefs.offlineLanguage.localeTag
            )
        }

        repository.logCommand(
            spokenPhrase = phrase,
            actionTitle = result.title,
            resultDetail = result.subtitle,
            distanceNote = distanceNote,
            succeeded = result.succeeded
        )
    }

    fun testVoiceFeedback() {
        val prefs = preferences.value
        val result = ttsManager.speak(
            text = "Vox offline voice feedback is ready.",
            volume = prefs.replyVolume,
            speechRate = prefs.speechRate,
            localeTag = prefs.offlineLanguage.localeTag
        )
        when (result) {
            is OlSpeechSynthesisResult.Spoken -> {
                VoxRuntimeState.showOverlay(
                    PillOverlayState(
                        title = "Voice Feedback",
                        subtitle = "Played at ${(prefs.replyVolume * 100).toInt()}% volume • ${prefs.speechRate}x",
                        distanceNote = prefs.offlineLanguage.label,
                        succeeded = true
                    )
                )
            }
            is OlSpeechSynthesisResult.Unavailable -> {
                VoxRuntimeState.showOverlay(
                    PillOverlayState(
                        title = "Voice Feedback Unavailable",
                        subtitle = result.reason,
                        distanceNote = "Awaiting OL-TTS",
                        succeeded = false
                    )
                )
            }
        }
    }

    fun openAccessibilitySettings() {
        SystemStatusHelper.openAccessibilitySettings(appContext)
    }

    fun openBatteryOptimizationSettings() {
        SystemStatusHelper.openBatteryOptimizationSettings(appContext)
    }

    fun openAppDetailsSettings() {
        SystemStatusHelper.openAppDetailsSettings(appContext)
    }

    fun clearHistory() {
        repository.clearLogs()
    }

    fun dismissOverlay() {
        cancelOverlayDismiss()
        VoxRuntimeState.dismissOverlay()
    }

    fun dismissBanner() {
        VoxRuntimeState.setStatusBanner(null)
    }

    private fun scheduleOverlayAutoDismiss(overlayId: Long) {
        cancelOverlayDismiss()
        val handler = mainHandler ?: return
        val runnable = Runnable {
            if (VoxRuntimeState.activeOverlay.value?.id == overlayId) {
                VoxRuntimeState.dismissOverlay()
            }
        }
        dismissRunnable = runnable
        handler.postDelayed(runnable, 3600L)
    }

    private fun cancelOverlayDismiss() {
        dismissRunnable?.let { mainHandler?.removeCallbacks(it) }
        dismissRunnable = null
    }

    fun onCleared() {
        overlayUnsubscribe()
        cancelOverlayDismiss()
        ttsManager.shutdown()
    }
}
