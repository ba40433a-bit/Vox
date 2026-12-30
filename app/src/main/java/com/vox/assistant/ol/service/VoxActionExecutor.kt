package com.vox.assistant.ol.service

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.provider.AlarmClock
import android.provider.Settings
import android.view.KeyEvent
import com.vox.assistant.ol.accessibility.VoxAccessibilityBridge
import com.vox.assistant.ol.accessibility.VoxUiActionResult
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxContextResolver
import com.vox.assistant.ol.command.VoxFlashlightAction
import com.vox.assistant.ol.command.VoxLanguageNormalizer
import com.vox.assistant.ol.command.VoxMediaAction
import com.vox.assistant.ol.command.VoxParsedCommand
import com.vox.assistant.ol.command.VoxScrollDirection
import com.vox.assistant.ol.command.VoxSystemSettingTarget
import com.vox.assistant.ol.command.VoxVolumeAction
import com.vox.assistant.ol.command.VoxVolumeStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Unified, reusable, app-independent offline action executor.
 *
 * Strictly invoked ONLY after [com.vox.assistant.ol.auth.VoxAuthorizationGate]
 * verifies and consumes a single-use authorization token.
 *
 * Routes actions cleanly through:
 * - Permitted Android OS APIs (AudioManager, CameraManager, BatteryManager)
 * - Safe Android Intents (PackageManager launcher, Settings panels, AlarmClock,
 *   ACTION_DIAL, ACTION_SENDTO — never CALL_PHONE or SEND_SMS)
 * - User-enabled [com.vox.assistant.ol.accessibility.VoxAccessibilityService]
 *   for cross-app UI inspection, taps, text editing, scrolling, gestures, and
 *   global navigation.
 */
object VoxActionExecutor {

    fun execute(
        context: Context,
        parsed: VoxParsedCommand,
        contextResolver: VoxContextResolver? = null,
        additionalConfirmationVerified: Boolean = false
    ): CommandExecutionResult {
        val result = when (parsed.actionType) {
            VoxActionType.SESSION_STOP -> CommandExecutionResult(
                title = "Session Stopped",
                subtitle = "Continuous voice session ended.",
                spokenReply = "Vox session stopped",
                succeeded = true
            )

            VoxActionType.CANCEL_PENDING -> {
                contextResolver?.clearPendingConfirmation()
                CommandExecutionResult(
                    title = "Action Cancelled",
                    subtitle = "Pending confirmation was cancelled.",
                    spokenReply = "Cancelled",
                    succeeded = true
                )
            }

            VoxActionType.CONFIRM_PENDING -> {
                val pending = contextResolver?.consumePendingConfirmation()
                if (pending == null) {
                    CommandExecutionResult(
                        title = "Nothing to Confirm",
                        subtitle = "No pending action is awaiting confirmation.",
                        spokenReply = "There is nothing waiting to confirm",
                        succeeded = false
                    )
                } else if (!additionalConfirmationVerified) {
                    CommandExecutionResult(
                        title = "Confirmation Required",
                        subtitle = "Confirm this action directly on your device.",
                        spokenReply = "Please confirm this action on your device",
                        succeeded = false
                    )
                } else {
                    execute(context, pending.command, contextResolver, additionalConfirmationVerified = true)
                }
            }

            VoxActionType.REPEAT_LAST -> CommandExecutionResult(
                title = "No Previous Action",
                subtitle = "No command has run yet in this session.",
                spokenReply = "There is no previous command to repeat",
                succeeded = false
            )

            VoxActionType.FLASHLIGHT -> {
                when (parsed.flashlightAction ?: VoxFlashlightAction.TOGGLE) {
                    VoxFlashlightAction.ON -> toggleTorch(context, enabled = true)
                    VoxFlashlightAction.OFF -> toggleTorch(context, enabled = false)
                    VoxFlashlightAction.TOGGLE -> toggleTorch(context, enabled = !VoxRuntimeState.isTorchOn.value)
                }
            }

            VoxActionType.ALARM_SET -> setAlarm(context, parsed.timeHour ?: 7, parsed.timeMinute ?: 0)
            VoxActionType.TIMER_SET -> setTimer(context, parsed.numericValue ?: 60)

            VoxActionType.VOLUME_ADJUST -> adjustVolume(
                context = context,
                stream = parsed.volumeStream,
                action = parsed.volumeAction ?: VoxVolumeAction.RAISE,
                percent = parsed.numericValue
            )

            VoxActionType.MEDIA_CONTROL -> dispatchMediaAction(
                context = context,
                action = parsed.mediaAction ?: VoxMediaAction.PLAY_PAUSE
            )

            VoxActionType.SYSTEM_SETTINGS -> openSystemSetting(
                context = context,
                target = parsed.settingTarget ?: VoxSystemSettingTarget.GENERAL
            )

            VoxActionType.OPEN_APP -> launchInstalledApp(
                context = context,
                appQuery = parsed.appQuery.orEmpty()
            )

            VoxActionType.DIAL_NUMBER -> openDialer(context, parsed.phoneNumber.orEmpty())
            VoxActionType.COMPOSE_MESSAGE -> openMessageComposer(
                context = context,
                phoneNumber = parsed.phoneNumber.orEmpty(),
                body = parsed.messageBody
            )

            VoxActionType.QUERY_TIME -> {
                val formatted = SimpleDateFormat("h:mm a", Locale.getDefault()).format(Date())
                CommandExecutionResult(
                    title = "Current Time",
                    subtitle = formatted,
                    spokenReply = "It is $formatted",
                    succeeded = true
                )
            }

            VoxActionType.QUERY_DATE -> {
                val formatted = SimpleDateFormat("EEEE, MMMM d, yyyy", Locale.getDefault()).format(Date())
                CommandExecutionResult(
                    title = "Current Date",
                    subtitle = formatted,
                    spokenReply = "Today is $formatted",
                    succeeded = true
                )
            }

            VoxActionType.QUERY_BATTERY -> readBatteryStatus(context)
            VoxActionType.QUERY_DEVICE_STATUS -> readDeviceStatus(context)

            VoxActionType.NAVIGATE_GLOBAL -> mapUiResult(
                title = "Navigation",
                result = VoxAccessibilityBridge.performGlobalNavigation(
                    parsed.globalNavigation ?: return unknownResult()
                )
            )

            VoxActionType.UI_CLICK -> {
                val label = parsed.targetLabel.orEmpty()
                if (label.isBlank()) {
                    CommandExecutionResult(
                        title = "Target Needed",
                        subtitle = "Specify which button or item to click.",
                        spokenReply = "Please say which item to click",
                        succeeded = false
                    )
                } else {
                    mapUiResult("UI Control", VoxAccessibilityBridge.clickTarget(label, longClick = false))
                }
            }

            VoxActionType.UI_LONG_PRESS -> {
                val label = parsed.targetLabel.orEmpty()
                if (label.isBlank()) {
                    CommandExecutionResult(
                        title = "Target Needed",
                        subtitle = "Specify which item to long-press.",
                        spokenReply = "Please say which item to hold",
                        succeeded = false
                    )
                } else {
                    mapUiResult("UI Control", VoxAccessibilityBridge.clickTarget(label, longClick = true))
                }
            }

            VoxActionType.UI_FOCUS -> {
                val label = parsed.targetLabel.orEmpty()
                if (label.isBlank()) {
                    CommandExecutionResult(
                        title = "Target Needed",
                        subtitle = "Specify which field or control to focus.",
                        spokenReply = "Please say which field to focus",
                        succeeded = false
                    )
                } else {
                    mapUiResult("UI Control", VoxAccessibilityBridge.focusTarget(label))
                }
            }

            VoxActionType.UI_INPUT_TEXT -> {
                val payload = parsed.textPayload.orEmpty()
                if (payload.isEmpty()) {
                    CommandExecutionResult(
                        title = "Text Needed",
                        subtitle = "No text was provided to type.",
                        spokenReply = "Please say what text to enter",
                        succeeded = false
                    )
                } else {
                    mapUiResult(
                        "Text Input",
                        VoxAccessibilityBridge.setText(payload, targetLabel = parsed.targetLabel, append = false)
                    )
                }
            }

            VoxActionType.UI_APPEND_TEXT -> {
                val payload = parsed.textPayload.orEmpty()
                mapUiResult(
                    "Text Input",
                    VoxAccessibilityBridge.setText(payload, targetLabel = parsed.targetLabel, append = true)
                )
            }

            VoxActionType.UI_CLEAR_TEXT -> mapUiResult(
                "Text Input",
                VoxAccessibilityBridge.clearText(targetLabel = parsed.targetLabel)
            )

            VoxActionType.UI_SELECT_TEXT -> mapUiResult("Text Edit", VoxAccessibilityBridge.selectAll())
            VoxActionType.UI_COPY -> mapUiResult("Clipboard", VoxAccessibilityBridge.copy())
            VoxActionType.UI_PASTE -> mapUiResult("Clipboard", VoxAccessibilityBridge.paste())
            VoxActionType.UI_CUT -> mapUiResult("Clipboard", VoxAccessibilityBridge.cut())

            VoxActionType.UI_SCROLL -> mapUiResult(
                "Scroll",
                VoxAccessibilityBridge.scroll(parsed.scrollDirection ?: VoxScrollDirection.DOWN)
            )

            VoxActionType.UI_SWIPE -> mapUiResult(
                "Swipe",
                VoxAccessibilityBridge.swipe(parsed.scrollDirection ?: VoxScrollDirection.DOWN)
            )

            VoxActionType.UI_READ_SCREEN -> mapUiResult(
                "Screen Summary",
                VoxAccessibilityBridge.summarizeScreen()
            )

            VoxActionType.UNKNOWN -> unknownResult()
        }

        if (result.succeeded) {
            contextResolver?.recordExecutedCommand(parsed)
        }
        return result
    }

    private fun unknownResult(): CommandExecutionResult = CommandExecutionResult(
        title = "Command Not Matched",
        subtitle = "Try opening apps, scrolling, clicking labels, settings, media, volume, alarm, time, or battery.",
        spokenReply = "Sorry, I didn't recognize that offline command",
        succeeded = false
    )

    private fun mapUiResult(title: String, result: VoxUiActionResult): CommandExecutionResult =
        when (result) {
            is VoxUiActionResult.Succeeded -> CommandExecutionResult(
                title = title,
                subtitle = result.summary,
                spokenReply = result.summary,
                succeeded = true
            )
            is VoxUiActionResult.Unavailable -> CommandExecutionResult(
                title = "Accessibility Required",
                subtitle = result.reason,
                spokenReply = "Enable Vox Accessibility Control in Android settings first",
                succeeded = false
            )
            is VoxUiActionResult.TargetNotFound -> CommandExecutionResult(
                title = "Control Not Found",
                subtitle = "Could not find \"${result.target}\" on the current screen.",
                spokenReply = "I could not find ${result.target} on this screen",
                succeeded = false
            )
            is VoxUiActionResult.AmbiguousTarget -> CommandExecutionResult(
                title = "Ambiguous Target",
                subtitle = "Multiple matches for \"${result.target}\": ${result.candidates.joinToString(", ")}. Be more specific.",
                spokenReply = "Multiple controls matched ${result.target}. Please be more specific",
                succeeded = false
            )
            is VoxUiActionResult.ProtectedSurface -> CommandExecutionResult(
                title = "Protected Surface",
                subtitle = result.reason,
                spokenReply = "That screen is protected and cannot be controlled",
                succeeded = false
            )
            is VoxUiActionResult.Failed -> CommandExecutionResult(
                title = "$title Failed",
                subtitle = result.reason,
                spokenReply = result.reason,
                succeeded = false
            )
        }

    private fun launchInstalledApp(context: Context, appQuery: String): CommandExecutionResult {
        val normQuery = resolveAppQueryAlias(appQuery)
        if (normQuery.isEmpty()) {
            return CommandExecutionResult(
                title = "App Name Needed",
                subtitle = "Say which app to open.",
                spokenReply = "Please say which app to open",
                succeeded = false
            )
        }

        val pm = context.packageManager
        val launcherIntent = Intent(Intent.ACTION_MAIN).apply {
            addCategory(Intent.CATEGORY_LAUNCHER)
        }
        val candidates = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.queryIntentActivities(launcherIntent, PackageManager.ResolveInfoFlags.of(0L))
            } else {
                @Suppress("DEPRECATION")
                pm.queryIntentActivities(launcherIntent, 0)
            }
        } catch (_: Exception) {
            emptyList()
        }

        if (candidates.isEmpty()) {
            return CommandExecutionResult(
                title = "App Lookup Unavailable",
                subtitle = "Android did not return launchable apps for \"$appQuery\".",
                spokenReply = "Could not query installed apps",
                succeeded = false
            )
        }

        val installed = candidates.mapNotNull { info ->
            val pkg = info.activityInfo?.packageName ?: return@mapNotNull null
            val label = info.loadLabel(pm)?.toString()?.trim().orEmpty()
            if (label.isEmpty()) return@mapNotNull null
            InstalledAppCandidate(packageName = pkg, label = label)
        }

        val chosen = when (val resolution = selectTargetApp(installed, appQuery)) {
            AppResolutionResult.EmptyQuery -> return CommandExecutionResult(
                title = "App Name Needed",
                subtitle = "Say which app to open.",
                spokenReply = "Please say which app to open",
                succeeded = false
            )
            is AppResolutionResult.GenericQuery -> return CommandExecutionResult(
                title = "Specific App Needed",
                subtitle = "Please name the exact app instead of \"${resolution.query}\".",
                spokenReply = "Please say the exact app name",
                succeeded = false
            )
            AppResolutionResult.NotFound -> return CommandExecutionResult(
                title = "App Not Found",
                subtitle = "No installed launchable app matched \"$appQuery\".",
                spokenReply = "I could not find an app named $appQuery",
                succeeded = false
            )
            is AppResolutionResult.Ambiguous -> return CommandExecutionResult(
                title = "Multiple Apps Matched",
                subtitle = "Matches for \"$appQuery\": ${resolution.labels.joinToString(", ")}. Please be more specific.",
                spokenReply = "Multiple apps matched $appQuery",
                succeeded = false
            )
            is AppResolutionResult.Resolved -> resolution.candidate
        }

        val launchIntent = pm.getLaunchIntentForPackage(chosen.packageName)?.apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        } ?: return CommandExecutionResult(
            title = "App Unavailable",
            subtitle = "Android cannot launch ${chosen.label}.",
            spokenReply = "Unable to open ${chosen.label}",
            succeeded = false
        )

        return try {
            context.startActivity(launchIntent)
            CommandExecutionResult(
                title = "App Opened",
                subtitle = "Opened ${chosen.label}",
                spokenReply = "Opening ${chosen.label}",
                succeeded = true
            )
        } catch (_: Exception) {
            CommandExecutionResult(
                title = "Launch Blocked",
                subtitle = "Android blocked opening ${chosen.label}.",
                spokenReply = "Could not open ${chosen.label}",
                succeeded = false
            )
        }
    }

    private fun openSystemSetting(context: Context, target: VoxSystemSettingTarget): CommandExecutionResult {
        val (action, title, subtitle) = when (target) {
            VoxSystemSettingTarget.WIFI -> Triple(
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) Settings.Panel.ACTION_WIFI else Settings.ACTION_WIFI_SETTINGS,
                "Wi-Fi Panel",
                "Opened Wi-Fi settings"
            )
            VoxSystemSettingTarget.BLUETOOTH -> Triple(Settings.ACTION_BLUETOOTH_SETTINGS, "Bluetooth", "Opened Bluetooth settings")
            VoxSystemSettingTarget.INTERNET -> Triple(
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) Settings.Panel.ACTION_INTERNET_CONNECTIVITY else Settings.ACTION_WIRELESS_SETTINGS,
                "Internet Panel",
                "Opened internet settings"
            )
            VoxSystemSettingTarget.SOUND -> Triple(
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) Settings.Panel.ACTION_VOLUME else Settings.ACTION_SOUND_SETTINGS,
                "Sound Settings",
                "Opened sound settings"
            )
            VoxSystemSettingTarget.DISPLAY -> Triple(Settings.ACTION_DISPLAY_SETTINGS, "Display Settings", "Opened display settings")
            VoxSystemSettingTarget.BATTERY -> Triple(Settings.ACTION_BATTERY_SAVER_SETTINGS, "Battery Settings", "Opened battery settings")
            VoxSystemSettingTarget.ACCESSIBILITY -> Triple(Settings.ACTION_ACCESSIBILITY_SETTINGS, "Accessibility", "Opened Accessibility settings")
            VoxSystemSettingTarget.LOCATION -> Triple(Settings.ACTION_LOCATION_SOURCE_SETTINGS, "Location", "Opened location settings")
            VoxSystemSettingTarget.AIRPLANE -> Triple(Settings.ACTION_AIRPLANE_MODE_SETTINGS, "Airplane Mode", "Opened airplane mode settings")
            VoxSystemSettingTarget.DND -> Triple(Settings.ACTION_NOTIFICATION_POLICY_ACCESS_SETTINGS, "Do Not Disturb", "Opened Do Not Disturb settings")
            VoxSystemSettingTarget.APPS -> Triple(Settings.ACTION_APPLICATION_SETTINGS, "Apps Settings", "Opened installed apps settings")
            VoxSystemSettingTarget.STORAGE -> Triple(Settings.ACTION_INTERNAL_STORAGE_SETTINGS, "Storage", "Opened storage settings")
            VoxSystemSettingTarget.DATE_TIME -> Triple(Settings.ACTION_DATE_SETTINGS, "Date & Time", "Opened date and time settings")
            VoxSystemSettingTarget.SECURITY -> Triple(Settings.ACTION_SECURITY_SETTINGS, "Security Settings", "Opened security settings")
            VoxSystemSettingTarget.GENERAL -> Triple(Settings.ACTION_SETTINGS, "System Settings", "Opened device settings")
        }
        return startIntentSafe(context, Intent(action), title, subtitle)
    }

    private fun openDialer(context: Context, phoneNumber: String): CommandExecutionResult {
        if (phoneNumber.isBlank()) {
            return CommandExecutionResult(
                title = "Phone Number Needed",
                subtitle = "No phone number detected.",
                spokenReply = "Please say a phone number",
                succeeded = false
            )
        }
        val intent = Intent(Intent.ACTION_DIAL, Uri.parse("tel:${Uri.encode(phoneNumber)}"))
        return startIntentSafe(
            context,
            intent,
            "Dialer Opened",
            "Ready to call $phoneNumber (tap call to confirm)"
        )
    }

    private fun openMessageComposer(
        context: Context,
        phoneNumber: String,
        body: String?
    ): CommandExecutionResult {
        if (phoneNumber.isBlank()) {
            return CommandExecutionResult(
                title = "Recipient Needed",
                subtitle = "No phone number detected.",
                spokenReply = "Please say who to message",
                succeeded = false
            )
        }
        val intent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:${Uri.encode(phoneNumber)}")).apply {
            if (!body.isNullOrBlank()) {
                putExtra("sms_body", body)
            }
        }
        return startIntentSafe(
            context,
            intent,
            "Message Ready",
            "Opened composer for $phoneNumber (tap send to confirm)"
        )
    }

    private fun dispatchMediaAction(context: Context, action: VoxMediaAction): CommandExecutionResult {
        val keyCode = when (action) {
            VoxMediaAction.PLAY_PAUSE -> KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE
            VoxMediaAction.PLAY -> KeyEvent.KEYCODE_MEDIA_PLAY
            VoxMediaAction.PAUSE -> KeyEvent.KEYCODE_MEDIA_PAUSE
            VoxMediaAction.NEXT -> KeyEvent.KEYCODE_MEDIA_NEXT
            VoxMediaAction.PREVIOUS -> KeyEvent.KEYCODE_MEDIA_PREVIOUS
            VoxMediaAction.STOP -> KeyEvent.KEYCODE_MEDIA_STOP
        }
        return try {
            val am = context.getSystemService(AudioManager::class.java)
                ?: return CommandExecutionResult("Media Unavailable", "Audio service unavailable", "Media controls unavailable", false)
            am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
            am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
            val label = action.name.lowercase().replace('_', ' ')
            CommandExecutionResult("Media Control", "Sent media $label", "Media $label", true)
        } catch (_: Exception) {
            CommandExecutionResult("Media Blocked", "Active media session unavailable", "Could not control media playback", false)
        }
    }

    private fun adjustVolume(
        context: Context,
        stream: VoxVolumeStream,
        action: VoxVolumeAction,
        percent: Int?
    ): CommandExecutionResult {
        val androidStream = when (stream) {
            VoxVolumeStream.MUSIC -> AudioManager.STREAM_MUSIC
            VoxVolumeStream.RING -> AudioManager.STREAM_RING
            VoxVolumeStream.ALARM -> AudioManager.STREAM_ALARM
            VoxVolumeStream.NOTIFICATION -> AudioManager.STREAM_NOTIFICATION
            VoxVolumeStream.CALL -> AudioManager.STREAM_VOICE_CALL
        }
        val streamLabel = stream.name.lowercase()
        return try {
            val audioManager = context.getSystemService(AudioManager::class.java)
                ?: return CommandExecutionResult("Volume Unavailable", "Audio manager unavailable", "Unable to adjust volume", false)
            if (action == VoxVolumeAction.SET_PERCENT && percent != null) {
                val maxVol = audioManager.getStreamMaxVolume(androidStream)
                val targetVol = ((maxVol * percent.coerceIn(0, 100)) / 100f).toInt().coerceIn(0, maxVol)
                audioManager.setStreamVolume(androidStream, targetVol, AudioManager.FLAG_SHOW_UI)
                CommandExecutionResult(
                    title = "Command Executed",
                    subtitle = "$streamLabel volume set to $percent%",
                    spokenReply = "$streamLabel volume set to $percent percent",
                    succeeded = true
                )
            } else {
                val direction = when (action) {
                    VoxVolumeAction.RAISE -> AudioManager.ADJUST_RAISE
                    VoxVolumeAction.LOWER -> AudioManager.ADJUST_LOWER
                    VoxVolumeAction.MUTE -> AudioManager.ADJUST_MUTE
                    VoxVolumeAction.UNMUTE -> AudioManager.ADJUST_UNMUTE
                    VoxVolumeAction.SET_PERCENT -> AudioManager.ADJUST_SAME
                }
                audioManager.adjustStreamVolume(androidStream, direction, AudioManager.FLAG_SHOW_UI)
                val subtitle = when (action) {
                    VoxVolumeAction.RAISE -> "Volume increased"
                    VoxVolumeAction.LOWER -> "Volume decreased"
                    VoxVolumeAction.MUTE -> "Audio muted"
                    VoxVolumeAction.UNMUTE -> "Audio unmuted"
                    VoxVolumeAction.SET_PERCENT -> "Volume unchanged"
                }
                CommandExecutionResult("Command Executed", subtitle, subtitle, true)
            }
        } catch (_: Exception) {
            CommandExecutionResult(
                title = "Volume Control Blocked",
                subtitle = "Check Do Not Disturb settings",
                spokenReply = "Unable to adjust volume",
                succeeded = false
            )
        }
    }

    private fun toggleTorch(context: Context, enabled: Boolean): CommandExecutionResult {
        val cameraId = SystemStatusHelper.findTorchCameraId(context)
            ?: return CommandExecutionResult(
                title = "Flashlight Unavailable",
                subtitle = "No camera flash hardware detected",
                spokenReply = "This device has no flashlight hardware",
                succeeded = false
            )
        return try {
            val cameraManager = context.getSystemService(CameraManager::class.java)
            cameraManager?.setTorchMode(cameraId, enabled)
            VoxRuntimeState.setTorchOn(enabled)
            val stateLabel = if (enabled) "on" else "off"
            CommandExecutionResult(
                title = "Command Executed",
                subtitle = "Flashlight turned $stateLabel",
                spokenReply = "Flashlight turned $stateLabel",
                succeeded = true
            )
        } catch (e: Exception) {
            CommandExecutionResult(
                title = "Flashlight Error",
                subtitle = e.localizedMessage ?: "Camera flash is busy",
                spokenReply = "Unable to toggle flashlight right now",
                succeeded = false
            )
        }
    }

    private fun setAlarm(context: Context, hour: Int, minute: Int): CommandExecutionResult {
        val safeHour = hour.coerceIn(0, 23)
        val safeMin = minute.coerceIn(0, 59)
        val h12 = when {
            safeHour == 0 -> 12
            safeHour > 12 -> safeHour - 12
            else -> safeHour
        }
        val suffix = if (safeHour >= 12) "PM" else "AM"
        val displayLabel = String.format(Locale.getDefault(), "%d:%02d %s", h12, safeMin, suffix)

        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, safeHour)
            putExtra(AlarmClock.EXTRA_MINUTES, safeMin)
            putExtra(AlarmClock.EXTRA_MESSAGE, "Vox Alarm")
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            CommandExecutionResult(
                title = "Command Executed",
                subtitle = "Alarm set for $displayLabel",
                spokenReply = "Alarm set for $displayLabel",
                succeeded = true
            )
        } catch (_: Exception) {
            CommandExecutionResult(
                title = "Clock App Needed",
                subtitle = "No clock handler available for $displayLabel",
                spokenReply = "No alarm app found on this device",
                succeeded = false
            )
        }
    }

    private fun setTimer(context: Context, durationSeconds: Int): CommandExecutionResult {
        val safeSeconds = durationSeconds.coerceIn(1, 86_400)
        val intent = Intent(AlarmClock.ACTION_SET_TIMER).apply {
            putExtra(AlarmClock.EXTRA_LENGTH, safeSeconds)
            putExtra(AlarmClock.EXTRA_MESSAGE, "Vox Timer")
            putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val label = if (safeSeconds >= 60 && safeSeconds % 60 == 0) {
            "${safeSeconds / 60} min"
        } else {
            "$safeSeconds sec"
        }
        return startIntentSafe(context, intent, "Timer Opened", "Timer prepared for $label")
    }

    private fun readBatteryStatus(context: Context): CommandExecutionResult {
        val batteryManager = context.getSystemService(BatteryManager::class.java)
        val pct = batteryManager?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: -1
        return if (pct in 0..100) {
            CommandExecutionResult(
                title = "Battery Status",
                subtitle = "$pct% remaining",
                spokenReply = "Battery is at $pct percent",
                succeeded = true
            )
        } else {
            CommandExecutionResult(
                title = "Battery Status",
                subtitle = "Unable to read battery level",
                spokenReply = "Battery level is unavailable",
                succeeded = false
            )
        }
    }

    private fun readDeviceStatus(context: Context): CommandExecutionResult {
        val batteryManager = context.getSystemService(BatteryManager::class.java)
        val pct = batteryManager?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: -1
        val a11y = VoxAccessibilityBridge.inspectStatus(context)
        val appText = a11y.foregroundPackage ?: "unknown app"
        val batteryText = if (pct in 0..100) "$pct%" else "unavailable"
        val a11yText = if (a11y.serviceConnected) "on" else "off"
        val summary = "Foreground: $appText • Battery: $batteryText • Accessibility: $a11yText"
        return CommandExecutionResult(
            title = "Device Status",
            subtitle = summary,
            spokenReply = "Battery is $batteryText and accessibility is $a11yText",
            succeeded = true
        )
    }

    private fun startIntentSafe(
        context: Context,
        intent: Intent,
        title: String,
        subtitle: String
    ): CommandExecutionResult {
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return try {
            context.startActivity(intent)
            CommandExecutionResult(
                title = title,
                subtitle = subtitle,
                spokenReply = subtitle,
                succeeded = true
            )
        } catch (_: Exception) {
            CommandExecutionResult(
                title = title,
                subtitle = "Required app or settings screen is unavailable on this device.",
                spokenReply = "Could not open that screen on this device",
                succeeded = false
            )
        }
    }

    internal fun resolveAppQueryAlias(raw: String): String {
        val norm = VoxLanguageNormalizer.normalizeForMatching(raw)
        return URDU_APP_ALIASES[norm] ?: norm
    }

    internal data class InstalledAppCandidate(
        val packageName: String,
        val label: String
    )

    internal sealed interface AppResolutionResult {
        data class Resolved(val candidate: InstalledAppCandidate) : AppResolutionResult
        data object EmptyQuery : AppResolutionResult
        data class GenericQuery(val query: String) : AppResolutionResult
        data object NotFound : AppResolutionResult
        data class Ambiguous(val labels: List<String>) : AppResolutionResult
    }

    internal fun selectTargetApp(
        candidates: List<InstalledAppCandidate>,
        appQuery: String
    ): AppResolutionResult {
        val normQuery = resolveAppQueryAlias(appQuery)
        if (normQuery.isEmpty()) return AppResolutionResult.EmptyQuery
        if (normQuery in GENERIC_APP_QUERIES) return AppResolutionResult.GenericQuery(appQuery)

        val queryTokens = normQuery.split(' ').filter { it.isNotBlank() }
        if (queryTokens.isEmpty()) return AppResolutionResult.EmptyQuery
        val queryTokenSet = queryTokens.toSet()

        data class AppMatch(val candidate: InstalledAppCandidate, val score: Int)
        val matches = candidates.mapNotNull { candidate ->
            val normLabel = VoxLanguageNormalizer.normalizeForMatching(candidate.label)
            if (normLabel.isEmpty()) return@mapNotNull null
            if (normLabel == normQuery) {
                return@mapNotNull AppMatch(candidate, 100)
            }
            val labelTokens = normLabel.split(' ').filter { it.isNotBlank() }
            val hasUnrequestedQualifier = labelTokens.any {
                it in THIRD_PARTY_UTILITY_QUALIFIERS && it !in queryTokenSet
            }
            if (hasUnrequestedQualifier) {
                return@mapNotNull null
            }

            val score = when {
                normLabel.startsWith("$normQuery ") && labelTokens.size <= queryTokens.size + 2 -> 90
                labelTokens.size in queryTokens.size..(queryTokens.size + 1) &&
                    labelTokens.takeLast(queryTokens.size) == queryTokens -> 85
                labelTokens.size <= queryTokens.size + 1 &&
                    containsContiguousTokens(labelTokens, queryTokens) -> 80
                else -> 0
            }
            if (score >= 80) AppMatch(candidate, score) else null
        }.distinctBy { it.candidate.packageName }.sortedByDescending { it.score }

        if (matches.isEmpty()) return AppResolutionResult.NotFound
        val topScore = matches.first().score
        val close = matches.filter { topScore - it.score <= 6 }
        if (close.size > 1) {
            return AppResolutionResult.Ambiguous(close.take(4).map { it.candidate.label })
        }
        return AppResolutionResult.Resolved(close.first().candidate)
    }

    private fun containsContiguousTokens(haystack: List<String>, needle: List<String>): Boolean {
        if (needle.isEmpty() || haystack.size < needle.size) return false
        for (start in 0..(haystack.size - needle.size)) {
            if (haystack.subList(start, start + needle.size) == needle) {
                return true
            }
        }
        return false
    }

    private val GENERIC_APP_QUERIES = setOf(
        "app", "application", "apps", "program", "software", "tool", "utility", "ایپ"
    )

    private val THIRD_PARTY_UTILITY_QUALIFIERS = setOf(
        "for", "saver", "cleaner", "helper", "downloader", "backup",
        "fake", "prank", "clone", "status", "sticker", "tracker",
        "blocker", "booster", "viewer", "companion"
    )

    private val URDU_APP_ALIASES: Map<String, String> = mapOf(
        "واٹس ایپ" to "whatsapp",
        "واٹس ایپ ایپ" to "whatsapp",
        "واٹساپ" to "whatsapp",
        "یوٹیوب" to "youtube",
        "یو ٹیوب" to "youtube",
        "کیمرہ" to "camera",
        "کیمره" to "camera",
        "سیٹنگز" to "settings",
        "سیٹنگ" to "settings",
        "فون" to "phone",
        "کیلکولیٹر" to "calculator",
        "گیلری" to "gallery",
        "گالری" to "gallery",
        "کروم" to "chrome",
        "میسجز" to "messages",
        "میسج" to "messages",
        "جی میل" to "gmail",
        "میپس" to "maps",
        "گوگل میپس" to "maps",
        "کلاک" to "clock",
        "گھڑی" to "clock",
        "کیلنڈر" to "calendar",
        "نوٹس" to "notes"
    )
}
