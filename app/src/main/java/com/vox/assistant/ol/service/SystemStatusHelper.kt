package com.vox.assistant.ol.service

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import com.vox.assistant.ol.accessibility.VoxAccessibilityBridge
import com.vox.assistant.ol.security.AppIntegrityContract
import com.vox.assistant.ol.security.SignatureVerificationResult
import java.io.File

data class DeviceCapabilities(
    val hasMicPermission: Boolean = false,
    val hasNotificationPermission: Boolean = true,
    val isOnDeviceSpeechAvailable: Boolean = false,
    val isAnySpeechAvailable: Boolean = false,
    val speechSynthesisAvailable: Boolean = false,
    val speechEngineLabel: String = "Built-in Whisper",
    val isBatteryUnrestricted: Boolean = false,
    val hasFlashlight: Boolean = false,
    val isAccessibilityEnabled: Boolean = false,
    val isAccessibilityConnected: Boolean = false,
    val accessibilityStatusLabel: String = "Disabled",
    val sttReadinessDetail: String = "Built-in offline speech engine initializing automatically.",
    val wakeReadinessDetail: String = "NOT_CALIBRATED — validated wake templates required",
    val speakerReadinessDetail: String = "Unprovisioned — OL speaker model weights missing",
    val apkSignatureVerified: Boolean = false,
    val apkIntegrityDetail: String = "APK signature status not yet inspected"
)

object SystemStatusHelper {
    fun inspect(
        context: Context,
        speechRecognizer: OlSpeechRecognizer = UnavailableOlSpeechRecognizer(),
        speechSynthesizer: OlSpeechSynthesizer = UnavailableOlSpeechSynthesizer()
    ): DeviceCapabilities {
        val micGranted = context.checkSelfPermission(
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED

        val notifGranted = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            context.checkSelfPermission(
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
        } else {
            true
        }

        val olSpeechReady = speechRecognizer.isAvailable()
        val olTtsReady = speechSynthesizer.isAvailable()
        val provisioned = VoxBundledWhisperProvisioner.inspectProvisionedModelFast(context.filesDir)
        val sttDetail = when {
            olSpeechReady && provisioned.isReady -> provisioned.detail
            olSpeechReady -> "Built-in Whisper Base Multilingual (q5_1, MIT) bundled — unpacks automatically on first use."
            speechRecognizer is VoxBuiltInSpeechRecognizer -> speechRecognizer.getReadinessDetail()
            else -> "Offline speech recognizer is unavailable."
        }

        val wakeStatus = VoxRuntimeState.wakeCalibrationStatus.value
        val wakeProfile = com.vox.assistant.ol.wake.VoxWakeCalibrationManager.loadSummary(context.filesDir)
        val wakeDetail = when (wakeStatus) {
            "VALIDATED" -> "Validated native wake-word template bank loaded"
            "TEST_TEMPLATES_ONLY" -> "Test templates only — not calibrated for production"
            else -> when (wakeProfile.status) {
                com.vox.assistant.ol.wake.WakeCalibrationStage.EVALUATED_READY_FOR_NATIVE ->
                    "Local recordings evaluated (${wakeProfile.positiveSampleCount} pos / ${wakeProfile.negativeSampleCount} neg) — awaiting native bank install"
                com.vox.assistant.ol.wake.WakeCalibrationStage.FAILED_QUALITY ->
                    "Local calibration failed FAR/FRR quality checks — re-record"
                com.vox.assistant.ol.wake.WakeCalibrationStage.COLLECTING ->
                    "Calibration in progress (${wakeProfile.positiveSampleCount} pos / ${wakeProfile.negativeSampleCount} neg)"
                else -> "Not calibrated — record real wake phrases & hard negatives"
            }
        }

        val speakerModelFile = File(context.filesDir, "models/ol_speaker_model.bin")
        val speakerDetail = if (speakerModelFile.exists()) {
            "Speaker model present, awaiting verified OL embedding runtime (fail closed)"
        } else {
            "Unavailable — OL speaker embedding model not provisioned (protected commands fail closed)"
        }

        val apkIntegrity = AppIntegrityContract.inspectApkIntegrity(context)

        val a11yStatus = VoxAccessibilityBridge.inspectStatus(context)
        val a11yLabel = when {
            a11yStatus.serviceConnected && a11yStatus.protectedSurfaceActive -> "Locked"
            a11yStatus.serviceConnected -> "Connected"
            a11yStatus.enabledInSettings -> "Reconnecting"
            else -> "Disabled"
        }

        val batteryUnrestricted = try {
            val powerManager = context.getSystemService(PowerManager::class.java)
            powerManager?.isIgnoringBatteryOptimizations(context.packageName) ?: false
        } catch (_: Exception) {
            false
        }

        val hasFlash = findTorchCameraId(context) != null

        return DeviceCapabilities(
            hasMicPermission = micGranted,
            hasNotificationPermission = notifGranted,
            isOnDeviceSpeechAvailable = olSpeechReady,
            isAnySpeechAvailable = olSpeechReady,
            speechSynthesisAvailable = olTtsReady,
            speechEngineLabel = if (olSpeechReady) "Built-in Whisper" else "Speech Unavailable",
            isBatteryUnrestricted = batteryUnrestricted,
            hasFlashlight = hasFlash,
            isAccessibilityEnabled = a11yStatus.enabledInSettings,
            isAccessibilityConnected = a11yStatus.serviceConnected,
            accessibilityStatusLabel = a11yLabel,
            sttReadinessDetail = sttDetail,
            wakeReadinessDetail = wakeDetail,
            speakerReadinessDetail = speakerDetail,
            apkSignatureVerified = apkIntegrity.verificationResult is SignatureVerificationResult.Verified,
            apkIntegrityDetail = apkIntegrity.detail
        )
    }

    fun findTorchCameraId(context: Context): String? {
        return try {
            val cameraManager = context.getSystemService(CameraManager::class.java) ?: return null
            cameraManager.cameraIdList.firstOrNull { id ->
                val chars = cameraManager.getCameraCharacteristics(id)
                chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            }
        } catch (_: Exception) {
            null
        }
    }

    fun openAccessibilitySettings(context: Context) {
        VoxAccessibilityBridge.openAccessibilitySettings(context)
    }

    fun openBatteryOptimizationSettings(context: Context) {
        val intent = Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        try {
            context.startActivity(intent)
        } catch (_: Exception) {
            openAppDetailsSettings(context)
        }
    }

    fun openAppDetailsSettings(context: Context) {
        val intent = Intent(
            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
            Uri.fromParts("package", context.packageName, null)
        ).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        try {
            context.startActivity(intent)
        } catch (_: Exception) {
            // Safely ignore if settings activity is unavailable
        }
    }

    fun estimateDistanceNote(peakAmplitude: Float): String {
        return when {
            peakAmplitude >= 0.55f -> "Heard from ~2 ft away"
            peakAmplitude >= 0.30f -> "Heard from ~6 ft away"
            peakAmplitude >= 0.14f -> "Heard from ~12 ft away"
            else -> "Near-field capture"
        }
    }
}
