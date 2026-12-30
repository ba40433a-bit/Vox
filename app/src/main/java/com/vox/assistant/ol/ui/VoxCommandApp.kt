package com.vox.assistant.ol.ui

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import com.vox.assistant.ol.service.ContinuousSessionState
import com.vox.assistant.ol.service.VoxBundledWhisperProvisioner
import com.vox.assistant.ol.ui.components.FloatingPillOverlayView
import com.vox.assistant.ol.ui.screens.HomeDashboardView
import com.vox.assistant.ol.ui.screens.SettingsScreenView
import com.vox.assistant.ol.ui.screens.SplashScreenView
import com.vox.assistant.ol.ui.theme.VoxColors
import com.vox.assistant.ol.ui.theme.VoxUi

internal enum class PendingMicAction { NONE, ENABLE_SERVICE, SPEAK_ONCE }

internal object VoxMicPermissionPolicy {
    /**
     * Granting RECORD_AUDIO must never automatically enable Always Listening or
     * start background microphone capture. Only explicit one-shot Speak Command
     * requests continue automatically after permission is granted.
     */
    fun resolveActionOnGrant(pendingAction: PendingMicAction): PendingMicAction {
        return when (pendingAction) {
            PendingMicAction.SPEAK_ONCE -> PendingMicAction.SPEAK_ONCE
            PendingMicAction.ENABLE_SERVICE,
            PendingMicAction.NONE -> PendingMicAction.NONE
        }
    }
}

class VoxCommandController(
    private val activity: Activity,
    private val viewModel: VoxViewModel,
    private val onScreenChanged: (VoxScreen) -> Unit = {}
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private var currentScreen = VoxScreen.SPLASH
    private var pendingMicAction = PendingMicAction.NONE
    private var destroyed = false

    val rootView: FrameLayout = FrameLayout(activity).apply {
        setBackgroundColor(VoxColors.Background)
    }

    private var statusInsetTop = 0
    private var navInsetBottom = 0

    private val splashView = SplashScreenView(activity)
    private val homeView = HomeDashboardView(
        context = activity,
        onToggleAlwaysListening = { enable ->
            if (enable && !viewModel.capabilities.value.hasMicPermission) {
                requestMicWithAction(PendingMicAction.NONE)
            } else {
                viewModel.setAlwaysListening(enable)
            }
        },
        onSensitivityChange = viewModel::updateSensitivity,
        onRequestMicPermission = { requestMicWithAction(PendingMicAction.NONE) },
        onSpeakCommand = {
            if (!viewModel.capabilities.value.hasMicPermission) {
                requestMicWithAction(PendingMicAction.SPEAK_ONCE)
            } else if (viewModel.continuousSessionState.value == ContinuousSessionState.CONTINUOUS_ACTIVE ||
                viewModel.continuousSessionState.value == ContinuousSessionState.PROCESSING_COMMAND ||
                viewModel.continuousSessionState.value == ContinuousSessionState.AWAITING_CONFIRMATION
            ) {
                viewModel.stopContinuousSession()
            } else {
                viewModel.startContinuousSession()
            }
        },
        onQuickCommand = viewModel::executeQuickCommand,
        onConfirmPending = viewModel::confirmPendingAction,
        onCancelPending = viewModel::cancelPendingAction,
        onClearLogs = viewModel::clearHistory,
        onDismissBanner = viewModel::dismissBanner,
        onOpenAccessibilitySettings = viewModel::openAccessibilitySettings,
        onOpenSettings = { showScreen(VoxScreen.SETTINGS) }
    )
    private val settingsView = SettingsScreenView(
        context = activity,
        onToggleWakeWord = { enable ->
            if (enable && !viewModel.capabilities.value.hasMicPermission) {
                requestMicWithAction(PendingMicAction.NONE)
            } else {
                viewModel.setAlwaysListening(enable)
            }
        },
        onSensitivityChange = viewModel::updateSensitivity,
        onWakePhraseChange = viewModel::updateWakePhrase,
        onOfflineLanguageChange = viewModel::updateOfflineLanguage,
        onVoiceReplyToggle = viewModel::updateVoiceReplyEnabled,
        onReplyVolumeChange = viewModel::updateReplyVolume,
        onSpeechRateChange = viewModel::updateSpeechRate,
        onTestVoiceFeedback = viewModel::testVoiceFeedback,
        onOpenAccessibilitySettings = viewModel::openAccessibilitySettings,
        onOpenBatterySettings = viewModel::openBatteryOptimizationSettings,
        onOpenAppSettings = viewModel::openAppDetailsSettings,
        onRequestMicPermission = { requestMicWithAction(PendingMicAction.NONE) },
        onClearHistory = viewModel::clearHistory,
        onBack = { showScreen(VoxScreen.HOME) },
        onOpenWakeCalibration = { showWakeCalibrationDialog() },
        onOpenModelStatus = { showModelStatusDialog() }
    )

    private val overlayContainer = FrameLayout(activity).apply {
        visibility = View.GONE
    }
    private val overlayView = FloatingPillOverlayView(activity, onDismiss = viewModel::dismissOverlay)

    private val unsubscribers = mutableListOf<() -> Unit>()

    private val splashTimeoutRunnable = Runnable {
        if (!destroyed && currentScreen == VoxScreen.SPLASH) {
            showScreen(VoxScreen.HOME)
        }
    }

    init {
        val fullParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT
        )
        rootView.addView(splashView, fullParams)
        rootView.addView(homeView.apply { visibility = View.GONE }, fullParams)
        rootView.addView(settingsView.apply { visibility = View.GONE }, fullParams)

        overlayContainer.addView(
            overlayView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.CENTER_HORIZONTAL
            )
        )
        rootView.addView(overlayContainer, fullParams)

        rootView.setOnApplyWindowInsetsListener { _, insets ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val sys = insets.getInsets(android.view.WindowInsets.Type.systemBars())
                statusInsetTop = sys.top
                navInsetBottom = sys.bottom
            } else {
                @Suppress("DEPRECATION")
                statusInsetTop = insets.systemWindowInsetTop
                @Suppress("DEPRECATION")
                navInsetBottom = insets.systemWindowInsetBottom
            }
            applyInsets()
            insets
        }

        val renderOnUi = {
            if (!destroyed) {
                mainHandler.post { renderAll() }
            }
        }
        unsubscribers += viewModel.preferences.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.capabilities.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.isServiceRunning.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.isCommandListening.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.continuousSessionState.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.activeSessionCommandCount.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.audioLevel.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.activeOverlay.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.statusBanner.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.pendingConfirmation.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.isTorchOn.observe(notifyImmediately = false) { renderOnUi() }
        unsubscribers += viewModel.recentLogs.observe(notifyImmediately = false) { renderOnUi() }

        renderAll()
        mainHandler.postDelayed(splashTimeoutRunnable, 1400L)
    }

    fun getCurrentScreen(): VoxScreen = currentScreen

    fun handleBack(): Boolean {
        if (currentScreen == VoxScreen.SETTINGS) {
            showScreen(VoxScreen.HOME)
            return true
        }
        return false
    }

    fun onPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        if (requestCode != REQUEST_CODE_PERMISSIONS) return
        viewModel.refreshCapabilities()
        val micIndex = permissions.indexOf(Manifest.permission.RECORD_AUDIO)
        val micGranted = micIndex >= 0 && grantResults.getOrNull(micIndex) == PackageManager.PERMISSION_GRANTED
        if (micGranted) {
            when (VoxMicPermissionPolicy.resolveActionOnGrant(pendingMicAction)) {
                PendingMicAction.SPEAK_ONCE -> viewModel.triggerVoiceCommand()
                PendingMicAction.ENABLE_SERVICE,
                PendingMicAction.NONE -> Unit
            }
        } else {
            viewModel.setAlwaysListening(false)
        }
        pendingMicAction = PendingMicAction.NONE
    }

    fun destroy() {
        destroyed = true
        mainHandler.removeCallbacks(splashTimeoutRunnable)
        unsubscribers.forEach { it() }
        unsubscribers.clear()
    }

    private fun showScreen(target: VoxScreen) {
        if (currentScreen == target) return
        currentScreen = target
        splashView.visibility = if (target == VoxScreen.SPLASH) View.VISIBLE else View.GONE
        homeView.visibility = if (target == VoxScreen.HOME) View.VISIBLE else View.GONE
        settingsView.visibility = if (target == VoxScreen.SETTINGS) View.VISIBLE else View.GONE
        renderAll()
        onScreenChanged(target)
    }

    private fun requestMicWithAction(action: PendingMicAction) {
        pendingMicAction = action
        val requested = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            arrayOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS)
        } else {
            arrayOf(Manifest.permission.RECORD_AUDIO)
        }
        activity.requestPermissions(requested, REQUEST_CODE_PERMISSIONS)
    }

    private fun applyInsets() {
        rootView.setPadding(0, statusInsetTop, 0, navInsetBottom)
        val overlayLp = overlayView.layoutParams as FrameLayout.LayoutParams
        overlayLp.topMargin = VoxUi.dp(activity, 12f)
        overlayLp.width = FrameLayout.LayoutParams.MATCH_PARENT
        overlayView.layoutParams = overlayLp
    }

    private fun renderAll() {
        if (destroyed) return
        val prefs = viewModel.preferences.value
        val caps = viewModel.capabilities.value
        val running = viewModel.isServiceRunning.value
        val listening = viewModel.isCommandListening.value
        val sessionState = viewModel.continuousSessionState.value
        val sessionCount = viewModel.activeSessionCommandCount.value
        val level = viewModel.audioLevel.value
        val torch = viewModel.isTorchOn.value
        val banner = viewModel.statusBanner.value
        val pendingConfirm = viewModel.pendingConfirmation.value
        val logs = viewModel.recentLogs.value

        homeView.render(
            preferences = prefs,
            capabilities = caps,
            isServiceRunning = running,
            isCommandListening = listening,
            continuousSessionState = sessionState,
            sessionCommandCount = sessionCount,
            audioLevel = level,
            isTorchOn = torch,
            statusBanner = banner,
            pendingConfirmation = pendingConfirm,
            recentLogs = logs
        )
        settingsView.render(
            preferences = prefs,
            capabilities = caps,
            isServiceRunning = running,
            logCount = logs.size
        )

        val overlay = viewModel.activeOverlay.value
        if (overlay != null && currentScreen != VoxScreen.SPLASH) {
            overlayContainer.visibility = View.VISIBLE
            overlayView.bind(
                title = overlay.title,
                subtitle = overlay.subtitle,
                distanceNote = overlay.distanceNote,
                succeeded = overlay.succeeded
            )
        } else {
            overlayContainer.visibility = View.GONE
        }
    }

    private fun showWakeCalibrationDialog() {
        val summary = viewModel.getWakeCalibrationSummary()
        val msg = buildString {
            append("Status: ").append(summary.status.label).append("\n\n")
            append("Recordings stored locally (features only; raw PCM wiped immediately):\n")
            com.vox.assistant.ol.wake.WakeCalibrationTarget.entries.forEach { target ->
                val count = summary.perTargetCounts[target] ?: 0
                append("• ").append(target.label).append(": ").append(count).append('\n')
            }
            summary.lastEvaluation?.let { ev ->
                append("\nLast Evaluation:\n").append(ev.summary).append('\n')
            }
            append("\nNote: Always-listening remains gated until a validated native template bank is installed.")
        }

        android.app.AlertDialog.Builder(activity)
            .setTitle("Wake-Word Calibration")
            .setMessage(msg)
            .setPositiveButton("Record Sample") { _, _ ->
                if (!viewModel.capabilities.value.hasMicPermission) {
                    requestMicWithAction(PendingMicAction.NONE)
                } else {
                    showPickCalibrationTargetDialog()
                }
            }
            .setNeutralButton("Evaluate") { _, _ ->
                val evaluated = viewModel.evaluateWakeCalibration()
                val evalMsg = evaluated.lastEvaluation?.summary ?: "Evaluation complete."
                val builder = android.app.AlertDialog.Builder(activity)
                    .setTitle("Calibration Evaluation")
                    .setMessage(evalMsg)
                    .setPositiveButton("OK", null)
                if (evaluated.status == com.vox.assistant.ol.wake.WakeCalibrationStage.EVALUATED_READY_FOR_NATIVE) {
                    builder.setNeutralButton("Install (Test Mode)") { _, _ ->
                        val installRes = viewModel.installEvaluatedWakeBank()
                        val text = when (installRes) {
                            is com.vox.assistant.ol.wake.VoxWakeCalibrationManager.NativeBankInstallResult.InstalledAsTestTemplates ->
                                installRes.message
                            is com.vox.assistant.ol.wake.VoxWakeCalibrationManager.NativeBankInstallResult.Rejected ->
                                installRes.reason
                        }
                        android.app.AlertDialog.Builder(activity)
                            .setTitle("Native Wake Bank")
                            .setMessage(text)
                            .setPositiveButton("OK", null)
                            .show()
                    }
                }
                builder.show()
            }
            .setNegativeButton("Reset") { _, _ ->
                viewModel.resetWakeCalibration()
                android.widget.Toast.makeText(
                    activity,
                    "Wake-word calibration invalidated and wiped.",
                    android.widget.Toast.LENGTH_SHORT
                ).show()
            }
            .show()
    }

    private fun showPickCalibrationTargetDialog() {
        val targets = com.vox.assistant.ol.wake.WakeCalibrationTarget.entries.toTypedArray()
        val labels = targets.map { it.label }.toTypedArray()
        android.app.AlertDialog.Builder(activity)
            .setTitle("Choose Phrase to Record")
            .setItems(labels) { _, which ->
                val target = targets[which]
                showPickCalibrationConditionDialog(target)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showPickCalibrationConditionDialog(target: com.vox.assistant.ol.wake.WakeCalibrationTarget) {
        val conditions = com.vox.assistant.ol.wake.WakeRecordingCondition.entries.toTypedArray()
        val labels = conditions.map { it.label }.toTypedArray()
        android.app.AlertDialog.Builder(activity)
            .setTitle("Condition for ${target.label}")
            .setItems(labels) { _, which ->
                val cond = conditions[which]
                android.widget.Toast.makeText(
                    activity,
                    "Speak '${target.label}' now (1.7 s capture)...",
                    android.widget.Toast.LENGTH_SHORT
                ).show()
                viewModel.recordWakeCalibrationSample(target, cond) { res ->
                    if (destroyed) return@recordWakeCalibrationSample
                    val title = when (res) {
                        is com.vox.assistant.ol.wake.WakeCalibrationCaptureResult.Accepted -> "Sample Accepted"
                        is com.vox.assistant.ol.wake.WakeCalibrationCaptureResult.Rejected -> "Sample Rejected"
                    }
                    val body = when (res) {
                        is com.vox.assistant.ol.wake.WakeCalibrationCaptureResult.Accepted ->
                            "Saved ${res.meta.target.label} (${res.quality.durationMs} ms, ${res.meta.frameCount} frames, SNR ~${"%.1f".format(res.quality.snrDbEstimate)} dB). Raw audio wiped."
                        is com.vox.assistant.ol.wake.WakeCalibrationCaptureResult.Rejected -> res.reason
                    }
                    android.app.AlertDialog.Builder(activity)
                        .setTitle(title)
                        .setMessage(body)
                        .setPositiveButton("OK", null)
                        .show()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showModelStatusDialog() {
        val status = viewModel.getBuiltInSpeechStatus()
        val caps = viewModel.capabilities.value
        val msg = buildString {
            append("Engine: Built-in Offline whisper.cpp v1.9.6 (MIT)\n")
            append("Model: ").append(VoxBundledWhisperProvisioner.MODEL_DISPLAY_NAME).append('\n')
            append("Languages: Urdu (ur), English (en), Mixed Urdu-English (auto)\n")
            append("Offline Only: Yes (no internet, no manual download or import)\n")
            append("Asset Size: ").append(VoxBundledWhisperProvisioner.EXPECTED_SIZE_BYTES).append(" bytes\n")
            append("Storage Status: ").append(status.status.name).append('\n')
            append("Detail: ").append(status.detail).append("\n\n")
            append("APK Integrity: ").append(caps.apkIntegrityDetail).append("\n\n")
            append("Speaker Verification: ").append(caps.speakerReadinessDetail)
        }
        android.app.AlertDialog.Builder(activity)
            .setTitle("Built-in Speech Engine")
            .setMessage(msg)
            .setPositiveButton("OK", null)
            .show()
    }

    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 4101
    }
}
